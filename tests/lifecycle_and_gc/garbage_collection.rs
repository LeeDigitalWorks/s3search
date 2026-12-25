use async_trait::async_trait;
use bytes::Bytes;
use s3search::{
    Error, Result,
    engine::{Engine, Principal},
    metadata::{
        Metadata, PublishManifestRequest, RetirementRequest, memory::MemoryMetadata,
        object::ObjectMetadata,
    },
    model::*,
    storage::{BlobStore, ObjectStoreBlob},
};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
use tokio::sync::Semaphore;

use crate::read_gate::ReadGate;

fn id() -> IndexId {
    IndexId {
        tenant: "synthetic".into(),
        index: "garbage_collection".into(),
    }
}
fn principal() -> Principal {
    Principal::local("synthetic".into()).unwrap()
}
fn schema() -> IndexSchema {
    IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    }
}
fn put(key: &str, text: Option<&str>, x: f32) -> Mutation {
    Mutation::Upsert {
        document: Document {
            key: key.into(),
            text: text.map(str::to_owned),
            vector: vec![x, 0.],
            metadata: Default::default(),
        },
    }
}
struct GateBlobs {
    inner: ObjectStoreBlob,
    block_checkpoint: AtomicBool,
    read_gate: ReadGate,
    entered: Semaphore,
    release: Semaphore,
    reads: AtomicUsize,
    canonical_reads: AtomicUsize,
    deletes: AtomicUsize,
    lose_delete_ack: AtomicBool,
    fail_checkpoint: AtomicBool,
    slow_deletes: AtomicBool,
    deletion_delay_seconds: AtomicUsize,
}
impl GateBlobs {
    fn new(inner: ObjectStoreBlob) -> Self {
        Self {
            inner,
            block_checkpoint: AtomicBool::new(false),
            read_gate: ReadGate::new(),
            entered: Semaphore::new(0),
            release: Semaphore::new(0),
            reads: AtomicUsize::new(0),
            canonical_reads: AtomicUsize::new(0),
            deletes: AtomicUsize::new(0),
            lose_delete_ack: AtomicBool::new(false),
            fail_checkpoint: AtomicBool::new(false),
            slow_deletes: AtomicBool::new(false),
            deletion_delay_seconds: AtomicUsize::new(1),
        }
    }
}
#[async_trait]
impl BlobStore for GateBlobs {
    async fn delete(&self, id: &IndexId, reference: &ObjectRef) -> Result<()> {
        if self.slow_deletes.load(Ordering::SeqCst) {
            tokio::time::sleep(std::time::Duration::from_secs(
                self.deletion_delay_seconds.load(Ordering::SeqCst) as u64,
            ))
            .await;
        }
        self.deletes.fetch_add(1, Ordering::SeqCst);
        self.inner.delete(id, reference).await?;
        if self.lose_delete_ack.swap(false, Ordering::SeqCst) {
            return Err(Error::UnknownOutcome);
        }
        Ok(())
    }

    async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
        if key.contains("/checkpoints/") && self.fail_checkpoint.swap(false, Ordering::SeqCst) {
            return Err(Error::Dependency(
                "injected checkpoint upload failure".into(),
            ));
        }
        if key.contains("/checkpoints/") && self.block_checkpoint.swap(false, Ordering::SeqCst) {
            self.entered.add_permits(1);
            self.release.acquire().await.unwrap().forget();
        }
        self.inner.put(key, bytes).await
    }
    async fn get(&self, r: &ObjectRef) -> Result<Bytes> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        if r.key.contains("/records/") || r.key.contains("/packed-records/") {
            self.canonical_reads.fetch_add(1, Ordering::SeqCst);
        }
        self.read_gate.pause_if_armed().await;
        self.inner.get(r).await
    }
}
async fn fixture() -> (
    Arc<Engine>,
    Arc<MemoryMetadata>,
    Arc<GateBlobs>,
    Arc<FakeClock>,
    WriterToken,
) {
    let clock = Arc::new(FakeClock(
        std::sync::atomic::AtomicU64::new(1_000),
        tokio::time::Instant::now(),
    ));
    let metadata = Arc::new(MemoryMetadata::with_clock(clock.clone()));
    let blobs = Arc::new(GateBlobs::new(ObjectStoreBlob::new(Arc::new(
        object_store::memory::InMemory::new(),
    ))));
    let engine = Arc::new(Engine::new(metadata.clone(), blobs.clone()));
    engine
        .create_index(&principal(), &id(), &schema())
        .await
        .unwrap();
    let writer = engine
        .claim_writer(&principal(), &id(), "writer")
        .await
        .unwrap();
    (engine, metadata, blobs, clock, writer)
}

struct FakeClock(std::sync::atomic::AtomicU64, tokio::time::Instant);
impl s3search::metadata::Clock for FakeClock {
    fn now_ms(&self) -> Result<u64> {
        let elapsed = u64::try_from(
            tokio::time::Instant::now()
                .duration_since(self.1)
                .as_millis(),
        )
        .map_err(|_| Error::Capacity("test clock duration".into()))?;
        self.0
            .load(Ordering::SeqCst)
            .checked_add(elapsed)
            .ok_or_else(|| Error::Capacity("test clock duration".into()))
    }
}

impl s3v_commit::Clock for FakeClock {
    fn now_ms(&self) -> s3v_commit::Result<u64> {
        s3search::metadata::Clock::now_ms(self)
            .map_err(|error| s3v_commit::CommitError::Inspection(Box::new(error)))
    }
}

#[tokio::test(start_paused = true)]
async fn compaction_restores_capacity_and_receipts_survive_physical_wal_deletion() {
    let (engine, metadata, _, _, writer) = fixture().await;
    let mut original = None;
    for n in 0..MAX_WAL_BATCHES {
        let token = engine
            .apply(
                &principal(),
                &id(),
                &writer,
                &format!("write_{n}"),
                vec![put("a", Some("apple"), n as f32)],
            )
            .await
            .unwrap();
        if n == 0 {
            original = Some(token);
        }
    }
    assert!(matches!(
        engine
            .apply(
                &principal(),
                &id(),
                &writer,
                "overflow",
                vec![put("b", None, 1.)]
            )
            .await,
        Err(Error::Capacity(_))
    ));
    engine
        .worker_tick(&principal(), &id(), "worker")
        .await
        .unwrap();
    let ticket = engine
        .compact(&principal(), &id(), &ticket_id("compact_1"))
        .await
        .unwrap();
    assert_eq!(ticket.wal_floor, 256);
    assert_eq!(ticket.objects.len(), 256);
    assert_eq!(metadata.snapshot(&id()).await.unwrap().wal.len(), 0);
    let receipt = engine
        .apply(
            &principal(),
            &id(),
            &writer,
            "write_0",
            vec![put("a", Some("apple"), 0.)],
        )
        .await
        .unwrap();
    assert_eq!(Some(receipt), original);
    assert!(matches!(
        engine
            .apply(
                &principal(),
                &id(),
                &writer,
                "write_0",
                vec![put("a", Some("changed"), 0.)]
            )
            .await,
        Err(Error::IdempotencyConflict)
    ));
    let deleted = engine
        .delete_retired(&principal(), &id(), &ticket_id("compact_1"))
        .await
        .unwrap();
    assert!(deleted.completed);
    let token = engine
        .apply(
            &principal(),
            &id(),
            &writer,
            "after",
            vec![put("b", Some("pear"), 2.)],
        )
        .await
        .unwrap();
    assert_eq!(token.last_sequence, 257);
    let records = engine.read(&principal(), &id()).await.unwrap();
    assert_eq!(records.records.len(), 2);
    assert_eq!(records.records["a"].document.vector[0], 255.);
    assert_eq!(
        engine
            .lexical_search(&principal(), &id(), "apple", 10, None)
            .await
            .unwrap()
            .hits[0]
            .key,
        "a"
    );
    assert_eq!(
        engine
            .hybrid_search(&principal(), &id(), &[0., 0.], "pear", 10, None)
            .await
            .unwrap()
            .hits
            .len(),
        2
    );
    assert!(
        engine
            .worker_tick(&principal(), &id(), "other_worker")
            .await
            .unwrap()
            .manifest
            .is_some()
    );
    let job = engine
        .run_job(&principal(), &id(), "worker_0_256", "cold_worker")
        .await
        .unwrap();
    assert_eq!(job.indexed_through, 256);
}

#[tokio::test(start_paused = true)]
async fn occupied_reader_and_pending_job_protect_old_files_during_compaction() {
    let (engine, metadata, blobs, clock, writer) = fixture().await;
    engine
        .apply(
            &principal(),
            &id(),
            &writer,
            "first",
            vec![put("a", Some("apple"), 1.)],
        )
        .await
        .unwrap();
    let old = engine
        .checkpoint(&principal(), &id(), &writer, 0)
        .await
        .unwrap();
    let pin = engine
        .pin_snapshot(
            &principal(),
            &id(),
            &uuid::Uuid::new_v4().to_string(),
            PinKind::Checkpoint,
            std::time::Duration::from_secs(120),
        )
        .await
        .unwrap();
    engine
        .enqueue_job(&principal(), &id(), "pending")
        .await
        .unwrap();
    engine
        .apply(
            &principal(),
            &id(),
            &writer,
            "second",
            vec![put("a", Some("pear"), 2.)],
        )
        .await
        .unwrap();
    engine
        .checkpoint(&principal(), &id(), &writer, 1)
        .await
        .unwrap();
    clock.0.store(500_000, Ordering::SeqCst);
    let ticket = engine
        .compact(&principal(), &id(), &ticket_id("pinned_compact"))
        .await
        .unwrap();
    assert_eq!(ticket.wal_floor, 1);
    assert!(
        engine
            .retire_manifests(&principal(), &id(), &ticket_id("blocked"), &[1])
            .await
            .is_err()
    );
    assert_eq!(blobs.deletes.load(Ordering::SeqCst), 0);
    engine
        .release_pin(&principal(), &id(), &pin.token)
        .await
        .unwrap();
    assert!(
        engine
            .retire_manifests(&principal(), &id(), &ticket_id("still_pending"), &[1])
            .await
            .is_err()
    );
    assert!(matches!(
        engine
            .run_job(&principal(), &id(), "pending", "worker")
            .await,
        Err(Error::GenerationConflict)
    ));
    let retirement = engine
        .retire_manifests(&principal(), &id(), &ticket_id("old_manifest"), &[1])
        .await
        .unwrap();
    assert!(retirement.objects.contains(&old.object));
    engine
        .delete_retired(&principal(), &id(), &ticket_id("old_manifest"))
        .await
        .unwrap();
    assert!(matches!(
        blobs.inner.get(&old.object).await,
        Err(Error::Corrupt(message)) if message == "committed object is missing"
    ));
    let ticket = engine
        .compact(&principal(), &id(), &ticket_id("unpinned_compact"))
        .await
        .unwrap();
    assert_eq!(ticket.wal_floor, 2);
    assert_eq!(metadata.snapshot(&id()).await.unwrap().cursor, 2);
    assert_eq!(
        engine.read(&principal(), &id()).await.unwrap().records["a"]
            .document
            .vector[0],
        2.
    );
}

#[tokio::test(start_paused = true)]
async fn vector_checkpoint_loads_only_the_page_changed_by_wal() {
    let (legacy, metadata, blobs, _, writer) = fixture().await;
    for start in [0, 16, 32] {
        legacy
            .apply(
                &principal(),
                &id(),
                &writer,
                &format!("batch_{start}"),
                (start..start + 16)
                    .map(|n| {
                        put(
                            &format!("key_{n:02}"),
                            Some(&format!("apple {}", "x".repeat(50_000))),
                            n as f32,
                        )
                    })
                    .collect(),
            )
            .await
            .unwrap();
    }
    let original = legacy
        .checkpoint(&principal(), &id(), &writer, 0)
        .await
        .unwrap();
    let engine = Engine::new(metadata.clone(), blobs.clone()).with_vector_only_checkpoints(true);
    engine
        .apply(
            &principal(),
            &id(),
            &writer,
            "changed",
            vec![
                put("key_01", Some("pear"), 100.),
                Mutation::Delete {
                    key: "key_02".into(),
                },
                put("early", Some("pear"), 99.),
                Mutation::Delete {
                    key: "missing_after_last".into(),
                },
            ],
        )
        .await
        .unwrap();
    let expected = legacy.read(&principal(), &id()).await.unwrap();
    let before = blobs.canonical_reads.load(Ordering::SeqCst);
    let next = engine
        .worker_tick(&principal(), &id(), "worker")
        .await
        .unwrap()
        .manifest
        .unwrap();
    assert_eq!(blobs.canonical_reads.load(Ordering::SeqCst) - before, 1);
    let refs = async |manifest: &ManifestRef| {
        s3search::checkpoint::checkpoint_references(
            blobs.as_ref(),
            &id(),
            &schema(),
            manifest.indexed_through,
            &manifest.object,
        )
        .await
        .unwrap()
    };
    let old = refs(&original).await;
    let new = refs(&next).await;
    assert_eq!(
        old.iter()
            .filter(|reference| reference.key.contains("/records/"))
            .count(),
        3
    );
    assert_eq!(
        new.iter()
            .filter(|reference| old.contains(reference))
            .count(),
        2
    );
    assert!(
        new.iter()
            .all(|reference| !reference.key.contains("/text/"))
    );
    let ticket = ticket_id("vector-old-generation");
    let retirement = engine
        .retire_manifests(&principal(), &id(), &ticket, &[1])
        .await
        .unwrap();
    assert!(retirement.objects.contains(&original.object));
    assert!(
        retirement
            .objects
            .iter()
            .all(|object| !new.contains(object))
    );
    engine
        .delete_retired(&principal(), &id(), &ticket)
        .await
        .unwrap();
    let cold = Engine::new(metadata, blobs.clone());
    assert_eq!(
        cold.read(&principal(), &id()).await.unwrap().records,
        expected.records
    );
    let lexical = cold
        .lexical_search(&principal(), &id(), "pear", 5, None)
        .await
        .unwrap();
    let keys: std::collections::BTreeSet<_> =
        lexical.hits.iter().map(|hit| hit.key.as_str()).collect();
    assert_eq!(keys, std::collections::BTreeSet::from(["early", "key_01"]));
    engine
        .apply(
            &principal(),
            &id(),
            &writer,
            "absent",
            vec![Mutation::Delete {
                key: "missing_after_last".into(),
            }],
        )
        .await
        .unwrap();
    let before = blobs.canonical_reads.load(Ordering::SeqCst);
    let third = engine
        .checkpoint(&principal(), &id(), &writer, 2)
        .await
        .unwrap();
    assert_eq!(blobs.canonical_reads.load(Ordering::SeqCst), before);
    assert!(
        refs(&third)
            .await
            .iter()
            .skip(1)
            .all(|object| new.contains(object))
    );
}

#[tokio::test(start_paused = true)]
async fn packed_checkpoint_reopens_above_legacy_canonical_limit() {
    let (_, metadata, blobs, _, _) = fixture().await;
    let engine = Engine::new(metadata.clone(), blobs.clone()).with_vector_only_checkpoints(true);
    let principal = principal();
    let mut id = id();
    id.index = "packed".into();
    let schema = IndexSchema {
        dimension: 4096,
        ..schema()
    };
    engine.create_index(&principal, &id, &schema).await.unwrap();
    let writer = engine
        .claim_writer(&principal, &id, "writer")
        .await
        .unwrap();
    let vector = vec![1.25; schema.dimension];
    for batch in 0..72 {
        engine
            .apply(
                &principal,
                &id,
                &writer,
                &format!("batch_{batch}"),
                (0..32)
                    .map(|row| Mutation::Upsert {
                        document: Document {
                            key: format!("{:05}", batch * 32 + row),
                            vector: vector.clone(),
                            metadata: Default::default(),
                            text: None,
                        },
                    })
                    .collect(),
            )
            .await
            .unwrap();
        if batch % 8 == 7 {
            engine
                .checkpoint(&principal, &id, &writer, batch / 8)
                .await
                .unwrap();
            engine
                .compact(&principal, &id, &ticket_id(&format!("wal_{batch}")))
                .await
                .unwrap();
        }
    }
    let snapshot = metadata.snapshot(&id).await.unwrap();
    let manifest = snapshot.manifest.unwrap();
    let objects = s3search::checkpoint::checkpoint_references(
        blobs.as_ref(),
        &id,
        &schema,
        manifest.indexed_through,
        &manifest.object,
    )
    .await
    .unwrap();
    assert!(objects.len() > s3search::checkpoint::MAX_RECORD_PAGES + 1);
    let mut page_bytes = 0;
    for page in &objects[1..] {
        assert!(page.key.contains("/packed-records/"));
        page_bytes += blobs.get(page).await.unwrap().len() as u64;
    }
    assert!(page_bytes > s3search::checkpoint::MAX_CANONICAL_BYTES);
    let reopened = Engine::new(metadata, blobs);
    let snapshot = reopened.read(&principal, &id).await.unwrap();
    assert_eq!(snapshot.records.len(), 2304);
    assert_eq!(snapshot.records["02303"].document.vector, vector);
    let result = reopened
        .search(&principal, &id, &vector, 1, None)
        .await
        .unwrap();
    assert_eq!(result.hits[0].key, "00000");
}

#[tokio::test(start_paused = true)]
async fn closed_index_reclaims_inherited_page_after_its_last_pin_is_released() {
    let (legacy, metadata, blobs, _, writer) = fixture().await;
    let engine = Engine::new(metadata.clone(), blobs.clone()).with_vector_only_checkpoints(true);
    let principal = principal();
    let id = id();
    engine
        .apply(&principal, &id, &writer, "first", vec![put("a", None, 1.)])
        .await
        .unwrap();
    let first = legacy
        .checkpoint(&principal, &id, &writer, 0)
        .await
        .unwrap();
    engine
        .apply(
            &principal,
            &id,
            &writer,
            "delete-absent",
            vec![Mutation::Delete {
                key: "absent".into(),
            }],
        )
        .await
        .unwrap();
    let second = engine
        .checkpoint(&principal, &id, &writer, 1)
        .await
        .unwrap();
    let refs = async |manifest: &ManifestRef| {
        s3search::checkpoint::checkpoint_references(
            blobs.as_ref(),
            &id,
            &schema(),
            manifest.indexed_through,
            &manifest.object,
        )
        .await
        .unwrap()
    };
    let first_refs = refs(&first).await;
    let second_refs = refs(&second).await;
    let inherited = first_refs
        .iter()
        .find(|object| object.key.contains("/records/") && second_refs.contains(object))
        .expect("second checkpoint should reuse the first checkpoint's canonical page");
    let pin = engine
        .pin_snapshot(
            &principal,
            &id,
            &uuid::Uuid::new_v4().to_string(),
            PinKind::Checkpoint,
            std::time::Duration::from_secs(120),
        )
        .await
        .unwrap();
    metadata.retire_resource(&id).await.unwrap();

    // Single-inspect WAL-first cycle retires uncheckpointed WAL first, then
    // subsequent cycles drain WAL and batch eligible unpinned manifests.
    let mut cleanup = engine.retired_worker_cycle(&principal, &id).await.unwrap();
    if cleanup.remaining_generations > 1 {
        assert!(!cleanup.completed);
        assert_eq!(cleanup.protected_pins, 1);
        cleanup = engine.retired_worker_cycle(&principal, &id).await.unwrap();
    }
    assert!(!cleanup.completed);
    assert_eq!(cleanup.protected_pins, 1);
    assert_eq!(cleanup.remaining_generations, 1);
    for _ in 0..cleanup.pending_tickets {
        cleanup = engine.retired_worker_cycle(&principal, &id).await.unwrap();
    }
    assert_eq!(cleanup.pending_tickets, 0);
    assert!(matches!(
        blobs.get(&first.object).await,
        Err(Error::Corrupt(message)) if message == "committed object is missing"
    ));
    assert!(blobs.get(inherited).await.is_ok());

    engine
        .release_pin(&principal, &id, &pin.token)
        .await
        .unwrap();
    let view = metadata.retired_lifecycle_view(&id).await.unwrap();
    assert!(matches!(
        metadata
            .retire_closed_manifests(s3search::metadata::RetirementRequest {
                id: &id,
                ticket_id: &uuid::Uuid::new_v4().to_string(),
                expected_revision: view.revision,
                generations: &[second.generation],
                objects: &second_refs,
            })
            .await,
        Err(Error::Invalid(_))
    ));

    let mut cleanup = engine.retired_worker_cycle(&principal, &id).await.unwrap();
    for _ in 0..8 {
        if cleanup.completed {
            break;
        }
        cleanup = engine.retired_worker_cycle(&principal, &id).await.unwrap();
    }
    assert!(cleanup.completed);
    for object in first_refs.iter().chain(&second_refs) {
        assert!(
            matches!(
                blobs.get(object).await,
                Err(Error::Corrupt(message)) if message == "committed object is missing"
            ),
            "object still exists: {}",
            object.key
        );
    }
}

#[tokio::test(start_paused = true)]
async fn reused_canonical_page_survives_retirement_until_last_reference() {
    let (legacy, metadata, blobs, _, writer) = fixture().await;
    let engine = Engine::new(metadata.clone(), blobs.clone()).with_reusable_checkpoint_pages(true);
    engine
        .apply(
            &principal(),
            &id(),
            &writer,
            "first",
            vec![put("a", None, 1.)],
        )
        .await
        .unwrap();
    let first = legacy
        .checkpoint(&principal(), &id(), &writer, 0)
        .await
        .unwrap();
    engine
        .apply(
            &principal(),
            &id(),
            &writer,
            "delete-absent",
            vec![Mutation::Delete {
                key: "absent".into(),
            }],
        )
        .await
        .unwrap();
    let before = blobs.canonical_reads.load(Ordering::SeqCst);
    let second = engine
        .checkpoint(&principal(), &id(), &writer, 1)
        .await
        .unwrap();
    assert_eq!(blobs.canonical_reads.load(Ordering::SeqCst) - before, 1);
    assert!(second.indexed_through > first.indexed_through);
    let closure = async |manifest: &ManifestRef| {
        s3search::checkpoint::checkpoint_references(
            blobs.as_ref(),
            &id(),
            &schema(),
            manifest.indexed_through,
            &manifest.object,
        )
        .await
        .unwrap()
    };
    let first_objects = closure(&first).await;
    let shared = first_objects
        .iter()
        .find(|object| object.key.contains("/records/"))
        .unwrap();
    assert!(closure(&second).await.contains(shared));
    let (restored, _) = s3search::checkpoint::load_checkpoint(
        blobs.as_ref(),
        &id(),
        &schema(),
        second.indexed_through,
        &second.object,
    )
    .await
    .unwrap();
    assert_eq!(restored["a"].sequence, 1);
    let old_ticket = ticket_id("first-generation");
    let first_retirement = engine
        .retire_manifests(&principal(), &id(), &old_ticket, &[1])
        .await
        .unwrap();
    assert!(first_retirement.objects.contains(&first.object));
    assert!(!first_retirement.objects.contains(shared));
    engine
        .delete_retired(&principal(), &id(), &old_ticket)
        .await
        .unwrap();
    let cold = Engine::new(metadata.clone(), blobs.clone()).with_reusable_checkpoint_pages(true);
    assert_eq!(
        cold.read(&principal(), &id()).await.unwrap().records["a"]
            .document
            .vector[0],
        1.
    );

    cold.apply(
        &principal(),
        &id(),
        &writer,
        "replace",
        vec![put("a", None, 2.)],
    )
    .await
    .unwrap();
    let third = cold
        .worker_tick(&principal(), &id(), "worker")
        .await
        .unwrap()
        .manifest
        .unwrap();
    assert!(!closure(&third).await.contains(shared));
    let second_ticket = ticket_id("second-generation");
    let retirement = cold
        .retire_manifests(&principal(), &id(), &second_ticket, &[2])
        .await
        .unwrap();
    assert!(retirement.objects.contains(shared));
    cold.delete_retired(&principal(), &id(), &second_ticket)
        .await
        .unwrap();
    assert!(matches!(blobs.get(shared).await, Err(Error::Corrupt(_))));
    assert_eq!(
        cold.read(&principal(), &id()).await.unwrap().records["a"]
            .document
            .vector[0],
        2.
    );
}

#[tokio::test(start_paused = true)]
async fn native_retirement_fences_shared_pages_and_republication_after_reopen() {
    native_retirement_fences_shared_pages(false).await;
}

#[tokio::test(start_paused = true)]
async fn paged_retirement_fences_shared_pages_and_republication_after_reopen() {
    native_retirement_fences_shared_pages(true).await;
}

async fn native_retirement_fences_shared_pages(paged: bool) {
    let backend = Arc::new(object_store::memory::InMemory::new());
    let blobs = Arc::new(GateBlobs::new(ObjectStoreBlob::new(backend.clone())));
    let clock = Arc::new(FakeClock(
        std::sync::atomic::AtomicU64::new(1_000),
        tokio::time::Instant::now(),
    ));
    let reopen = || {
        Arc::new(
            ObjectMetadata::new(backend.clone(), "native_reclaim", None)
                .unwrap()
                .with_retirement_pages(paged)
                .with_clock(clock.clone())
                .with_checkpoint_retention_store(blobs.clone()),
        )
    };
    let metadata = reopen();
    let engine = Engine::new(metadata.clone(), blobs.clone()).with_reusable_checkpoint_pages(true);
    let id = id();
    let principal = principal();
    engine
        .create_index(&principal, &id, &schema())
        .await
        .unwrap();
    let writer = engine
        .claim_writer(&principal, &id, "writer")
        .await
        .unwrap();
    engine
        .apply(&principal, &id, &writer, "first", vec![put("a", None, 1.)])
        .await
        .unwrap();
    let first = engine
        .checkpoint(&principal, &id, &writer, 0)
        .await
        .unwrap();
    engine
        .apply(
            &principal,
            &id,
            &writer,
            "unrelated-delete",
            vec![Mutation::Delete {
                key: "absent".into(),
            }],
        )
        .await
        .unwrap();
    let second = engine
        .checkpoint(&principal, &id, &writer, 1)
        .await
        .unwrap();
    let mut second_body: serde_json::Value =
        serde_json::from_slice(&blobs.get(&second.object).await.unwrap()).unwrap();
    let shared: ObjectRef =
        serde_json::from_value(second_body["records_pages"][0].clone()).unwrap();
    assert!(
        shared
            .key
            .starts_with(first.object.key.strip_suffix("manifest").unwrap())
    );
    let view = metadata.lifecycle_view(&id).await.unwrap();
    let mut forged = s3search::lifecycle::prepare_retirement(blobs.as_ref(), &id, &view, &[1])
        .await
        .unwrap();
    forged.push(shared.clone());
    forged.sort_by(|left, right| left.key.cmp(&right.key));
    assert!(matches!(
        metadata
            .retire_manifests(RetirementRequest {
                id: &id,
                ticket_id: &ticket_id("forged"),
                expected_revision: view.revision,
                generations: &[1],
                objects: &forged,
            })
            .await,
        Err(Error::GenerationConflict)
    ));
    let first_ticket = ticket_id("native-first");
    let first_retirement = engine
        .retire_manifests(&principal, &id, &first_ticket, &[1])
        .await
        .unwrap();
    assert!(!first_retirement.objects.contains(&shared));
    engine
        .delete_retired(&principal, &id, &first_ticket)
        .await
        .unwrap();
    assert!(blobs.get(&shared).await.is_ok());

    let point = ticket_id("native-hold");
    metadata.capture_recovery_hold(&id, &point).await.unwrap();
    let active = reopen();
    let active_engine =
        Engine::new(active.clone(), blobs.clone()).with_reusable_checkpoint_pages(true);
    let writer = active_engine
        .claim_writer(&principal, &id, "successor")
        .await
        .unwrap();
    active_engine
        .apply(
            &principal,
            &id,
            &writer,
            "replace",
            vec![put("a", None, 2.)],
        )
        .await
        .unwrap();
    let third = active_engine
        .checkpoint(&principal, &id, &writer, 2)
        .await
        .unwrap();
    let second_ticket = ticket_id("native-second");
    assert!(matches!(
        active_engine
            .retire_manifests(&principal, &id, &second_ticket, &[2])
            .await,
        Err(Error::RecoveryProtected)
    ));
    assert!(active.validate_recovery_hold(&id, &point).await.is_ok());
    assert!(blobs.get(&shared).await.is_ok());
    active.release_recovery_hold(&id, &point).await.unwrap();

    // A staged manifest still references the formerly shared page. The Root
    // CAS must fence it if retirement wins, even after a cleaner completes.
    second_body["indexed_through"] = third.indexed_through.into();
    second_body["text_files"] = serde_json::json!([]);
    let staged_key = format!(
        "v1/tenants/{}/indexes/{}/checkpoints/{}/manifest",
        id.tenant,
        id.index,
        uuid::Uuid::new_v4()
    );
    let staged = ManifestRef {
        format_version: FORMAT_VERSION,
        generation: 4,
        indexed_through: third.indexed_through,
        object: blobs
            .put(
                &staged_key,
                Bytes::from(serde_json::to_vec(&second_body).unwrap()),
            )
            .await
            .unwrap(),
    };
    assert!(
        s3search::checkpoint::checkpoint_references(
            blobs.as_ref(),
            &id,
            &schema(),
            staged.indexed_through,
            &staged.object,
        )
        .await
        .unwrap()
        .contains(&shared)
    );
    let publisher = reopen();
    blobs.read_gate.arm();
    let publishing = tokio::spawn({
        let id = id.clone();
        let writer = writer.clone();
        let staged = staged.clone();
        async move {
            publisher
                .publish_manifest(PublishManifestRequest {
                    id: &id,
                    writer: &writer,
                    expected_generation: 3,
                    manifest: &staged,
                })
                .await
        }
    });
    blobs.read_gate.entered.acquire().await.unwrap().forget();
    let ticket = active_engine
        .retire_manifests(&principal, &id, &second_ticket, &[2])
        .await
        .unwrap();
    assert!(ticket.objects.contains(&shared));
    blobs.read_gate.resume.add_permits(1);
    let result = publishing.await.unwrap();
    assert!(
        matches!(result, Err(Error::GenerationConflict)),
        "{result:?}"
    );
    blobs.lose_delete_ack.store(true, Ordering::SeqCst);
    assert!(matches!(
        active_engine
            .delete_retired(&principal, &id, &second_ticket)
            .await,
        Err(Error::UnknownOutcome)
    ));
    drop(active_engine);
    drop(active);
    let cold = reopen();
    let cold_engine = Engine::new(cold.clone(), blobs.clone());
    assert!(
        cold_engine
            .delete_retired(&principal, &id, &second_ticket)
            .await
            .unwrap()
            .completed
    );
    assert!(matches!(
        cold.publish_manifest(PublishManifestRequest {
            id: &id,
            writer: &writer,
            expected_generation: 3,
            manifest: &staged,
        })
        .await,
        Err(Error::GenerationConflict)
    ));
    assert!(matches!(blobs.get(&shared).await, Err(Error::Corrupt(_))));
    let selected = cold_engine.read(&principal, &id).await.unwrap();
    assert_eq!(selected.records["a"].document.vector[0], 2.);
}

#[tokio::test(start_paused = true)]
async fn cancelled_grace_and_lost_delete_ack_leave_retryable_ticket() {
    let (engine, metadata, blobs, _, writer) = fixture().await;
    engine
        .checkpoint(&principal(), &id(), &writer, 0)
        .await
        .unwrap();
    engine
        .checkpoint(&principal(), &id(), &writer, 1)
        .await
        .unwrap();
    let ticket = engine
        .retire_manifests(&principal(), &id(), &ticket_id("retire"), &[1])
        .await
        .unwrap();
    let task = tokio::spawn({
        let engine = engine.clone();
        async move {
            engine
                .delete_retired(&principal(), &id(), &ticket_id("retire"))
                .await
        }
    });
    tokio::task::yield_now().await;
    tokio::time::advance(std::time::Duration::from_secs(29)).await;
    assert_eq!(blobs.deletes.load(Ordering::SeqCst), 0);
    task.abort();
    assert!(matches!(task.await, Err(error) if error.is_cancelled()));
    assert!(
        !metadata
            .retirement_ticket(&id(), &ticket_id("retire"))
            .await
            .unwrap()
            .completed
    );
    blobs.lose_delete_ack.store(true, Ordering::SeqCst);
    assert!(matches!(
        engine
            .delete_retired(&principal(), &id(), &ticket_id("retire"))
            .await,
        Err(Error::UnknownOutcome)
    ));
    assert!(
        !metadata
            .retirement_ticket(&id(), &ticket_id("retire"))
            .await
            .unwrap()
            .completed
    );
    let cold = Engine::new(metadata.clone(), blobs.clone());
    assert!(
        cold.delete_retired(&principal(), &id(), &ticket_id("retire"))
            .await
            .unwrap()
            .completed
    );
    assert!(
        cold.delete_retired(&principal(), &id(), &ticket_id("retire"))
            .await
            .unwrap()
            .completed
    );
    assert_eq!(
        cold.retire_manifests(&principal(), &id(), &ticket_id("retire"), &[1])
            .await
            .unwrap()
            .objects,
        ticket.objects
    );
    assert!(matches!(
        cold.retire_manifests(&principal(), &id(), &ticket_id("retire"), &[2])
            .await,
        Err(Error::IdempotencyConflict)
    ));
    assert_eq!(cold.read(&principal(), &id()).await.unwrap().cursor, 0);
}

#[tokio::test]
async fn worker_idle_restart_and_busy_claim_are_bounded() {
    let (engine, metadata, _, clock, writer) = fixture().await;
    assert!(
        engine
            .worker_tick(&principal(), &id(), "worker")
            .await
            .unwrap()
            .job_id
            .is_none()
    );
    engine
        .apply(
            &principal(),
            &id(),
            &writer,
            "first",
            vec![put("a", None, 1.)],
        )
        .await
        .unwrap();
    engine
        .enqueue_job(&principal(), &id(), "job")
        .await
        .unwrap();
    metadata
        .claim_job(&id(), "job", "crashed", std::time::Duration::from_secs(30))
        .await
        .unwrap();
    assert!(
        engine
            .worker_tick(&principal(), &id(), "replacement")
            .await
            .unwrap()
            .busy
    );
    clock.0.store(31_000, Ordering::SeqCst);
    assert_eq!(
        engine
            .worker_tick(&principal(), &id(), "replacement")
            .await
            .unwrap()
            .manifest
            .unwrap()
            .indexed_through,
        1
    );
    assert!(
        engine
            .worker_tick(&principal(), &id(), "replacement")
            .await
            .unwrap()
            .job_id
            .is_none()
    );
}

fn ticket_id(label: &str) -> String {
    let digest = s3search::engine::hex_digest(label.as_bytes());
    uuid::Uuid::parse_str(&format!(
        "{}-{}-{}-{}-{}",
        &digest[..8],
        &digest[8..12],
        &digest[12..16],
        &digest[16..20],
        &digest[20..32]
    ))
    .unwrap()
    .to_string()
}

#[tokio::test(start_paused = true)]
async fn failed_worker_attempt_retries_same_input_and_cleanup_remains_live() {
    let (engine, metadata, blobs, _, writer) = fixture().await;
    engine
        .apply(
            &principal(),
            &id(),
            &writer,
            "first",
            vec![put("a", Some("apple"), 1.)],
        )
        .await
        .unwrap();
    blobs.fail_checkpoint.store(true, Ordering::SeqCst);
    assert!(
        matches!(engine.worker_cycle(&principal(), &id(), "worker").await, Err(Error::Dependency(message)) if message == "injected checkpoint upload failure")
    );
    assert!(
        metadata
            .lifecycle_view(&id())
            .await
            .unwrap()
            .jobs
            .is_empty(),
        "failed attempt archived by cleanup despite indexing error"
    );
    let result = engine
        .worker_cycle(&principal(), &id(), "worker")
        .await
        .unwrap();
    assert_ne!(result.job_id.as_deref(), Some("worker_0_1"));
    assert_eq!(result.manifest.unwrap().indexed_through, 1);
    assert_eq!(metadata.snapshot(&id()).await.unwrap().wal_floor, 1);
}

#[tokio::test(start_paused = true)]
async fn cancelled_reader_leaves_no_state_for_compaction() {
    let (_, metadata, blobs, _, writer) = fixture().await;
    let engine = Arc::new(Engine::new(metadata.clone(), blobs.clone()));
    engine
        .apply(
            &principal(),
            &id(),
            &writer,
            "first",
            vec![put("a", None, 1.)],
        )
        .await
        .unwrap();
    blobs.read_gate.arm();
    let read = tokio::spawn({
        let engine = engine.clone();
        async move { engine.read(&principal(), &id()).await }
    });
    blobs.read_gate.entered.acquire().await.unwrap().forget();
    assert!(
        metadata
            .lifecycle_view(&id())
            .await
            .unwrap()
            .pins
            .is_empty()
    );
    read.abort();
    assert!(matches!(read.await, Err(error) if error.is_cancelled()));
    engine
        .worker_cycle(&principal(), &id(), "worker")
        .await
        .unwrap();
    assert_eq!(metadata.snapshot(&id()).await.unwrap().wal_floor, 1);
}

#[tokio::test(start_paused = true)]
async fn vector_query_deadline_cancels_snapshot_io_without_a_pin() {
    use std::time::Duration;

    let (_, metadata, blobs, _, writer) = fixture().await;
    let engine = Arc::new(Engine::new(metadata.clone(), blobs.clone()));
    engine
        .apply(
            &principal(),
            &id(),
            &writer,
            "write",
            vec![put("a", None, 1.)],
        )
        .await
        .unwrap();
    blobs.read_gate.arm();
    let query = tokio::spawn({
        let engine = engine.clone();
        async move { engine.search(&principal(), &id(), &[1., 0.], 1, None).await }
    });
    blobs.read_gate.entered.acquire().await.unwrap().forget();
    let reads = blobs.reads.load(Ordering::SeqCst);
    assert!(
        metadata
            .lifecycle_view(&id())
            .await
            .unwrap()
            .pins
            .is_empty()
    );
    tokio::time::advance(Duration::from_secs(30)).await;
    assert!(matches!(
        query.await.unwrap(),
        Err(Error::Dependency(message)) if message == "query deadline exceeded"
    ));
    blobs.read_gate.resume.add_permits(1);
    tokio::time::timeout(Duration::from_secs(1), async {
        while !metadata
            .lifecycle_view(&id())
            .await
            .unwrap()
            .pins
            .is_empty()
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(blobs.reads.load(Ordering::SeqCst), reads);
    assert_eq!(
        engine
            .search(&principal(), &id(), &[1., 0.], 1, None)
            .await
            .unwrap()
            .hits[0]
            .key,
        "a"
    );
}

#[tokio::test(start_paused = true)]
async fn cleanup_deadline_persists_progress_instead_of_restarting_prefix_forever() {
    let (engine, metadata, blobs, _, writer) = fixture().await;
    for n in 0..110 {
        engine
            .apply(
                &principal(),
                &id(),
                &writer,
                &format!("write_{n}"),
                vec![put("a", None, n as f32)],
            )
            .await
            .unwrap();
    }
    engine
        .worker_tick(&principal(), &id(), "worker")
        .await
        .unwrap();
    let ticket = ticket_id("slow_compact");
    engine.compact(&principal(), &id(), &ticket).await.unwrap();
    blobs.slow_deletes.store(true, Ordering::SeqCst);
    blobs.deletion_delay_seconds.store(10, Ordering::SeqCst);
    assert!(matches!(
        engine.delete_retired(&principal(), &id(), &ticket).await,
        Err(Error::UnknownOutcome)
    ));
    let saved = metadata.retirement_ticket(&id(), &ticket).await.unwrap();
    assert!(saved.next_object > 0 && saved.next_object < saved.objects.len());
    let first_count = blobs.deletes.load(Ordering::SeqCst);
    let cold = Engine::new(metadata.clone(), blobs.clone());
    assert!(
        cold.delete_retired(&principal(), &id(), &ticket)
            .await
            .unwrap()
            .completed
    );
    assert_eq!(
        blobs.deletes.load(Ordering::SeqCst) - first_count,
        saved.objects.len() - saved.next_object,
        "confirmed prefix was skipped after restart"
    );
    assert!(first_count < 110);
    assert_eq!(
        cold.read(&principal(), &id()).await.unwrap().records["a"]
            .document
            .vector[0],
        109.
    );
}

#[tokio::test]
async fn compact_ticket_retry_survives_new_writes_and_retirement_set_order_is_normalized() {
    let (engine, _, _, _, writer) = fixture().await;
    engine
        .apply(
            &principal(),
            &id(),
            &writer,
            "first",
            vec![put("a", None, 1.)],
        )
        .await
        .unwrap();
    engine
        .worker_tick(&principal(), &id(), "worker")
        .await
        .unwrap();
    let first = engine
        .compact(&principal(), &id(), &ticket_id("stable"))
        .await
        .unwrap();
    engine
        .apply(
            &principal(),
            &id(),
            &writer,
            "second",
            vec![put("b", None, 2.)],
        )
        .await
        .unwrap();
    assert_eq!(
        engine
            .compact(&principal(), &id(), &ticket_id("stable"))
            .await
            .unwrap(),
        first
    );
    engine
        .checkpoint(&principal(), &id(), &writer, 1)
        .await
        .unwrap();
    engine
        .checkpoint(&principal(), &id(), &writer, 2)
        .await
        .unwrap();
    let retired = engine
        .retire_manifests(&principal(), &id(), &ticket_id("set"), &[2, 1])
        .await
        .unwrap();
    assert_eq!(retired.generations, vec![1, 2]);
    assert_eq!(
        engine
            .retire_manifests(&principal(), &id(), &ticket_id("set"), &[1, 2])
            .await
            .unwrap(),
        retired
    );
}

#[tokio::test]
async fn configured_admission_rejects_excess_work_and_recovers_after_cancel() {
    use s3search::engine::EngineLimits;
    let (original, metadata, blobs, _, writer) = fixture().await;
    original
        .apply(
            &principal(),
            &id(),
            &writer,
            "first",
            vec![put("a", None, 1.)],
        )
        .await
        .unwrap();
    for (name, limits, valid) in [
        (
            "below",
            EngineLimits {
                operations: 0,
                cpu_tasks: 1,
                background_operations: 1,
            },
            false,
        ),
        (
            "minimum",
            EngineLimits {
                operations: 1,
                cpu_tasks: 1,
                background_operations: 1,
            },
            true,
        ),
        (
            "maximum",
            EngineLimits {
                operations: 1024,
                cpu_tasks: 256,
                background_operations: 256,
            },
            true,
        ),
        (
            "above_operations",
            EngineLimits {
                operations: 1025,
                cpu_tasks: 256,
                background_operations: 1,
            },
            false,
        ),
        (
            "above_cpu",
            EngineLimits {
                operations: 256,
                cpu_tasks: 257,
                background_operations: 1,
            },
            false,
        ),
        (
            "background_exceeds_cpu",
            EngineLimits {
                operations: 16,
                cpu_tasks: 1,
                background_operations: 2,
            },
            false,
        ),
    ] {
        let constructed = Engine::with_limits(metadata.clone(), blobs.clone(), limits);
        assert_eq!(constructed.is_ok(), valid, "{name}");
        if !valid {
            assert!(matches!(constructed, Err(Error::Invalid(_))), "{name}");
        }
    }
    let engine = Arc::new(
        Engine::with_limits(
            metadata.clone(),
            blobs.clone(),
            EngineLimits {
                operations: 1,
                cpu_tasks: 1,
                background_operations: 1,
            },
        )
        .unwrap(),
    );
    blobs.read_gate.arm();
    let read = tokio::spawn({
        let engine = engine.clone();
        async move { engine.read(&principal(), &id()).await }
    });
    blobs.read_gate.entered.acquire().await.unwrap().forget();
    assert!(
        matches!(engine.read(&principal(), &id()).await, Err(Error::Capacity(message)) if message == "concurrent operations")
    );
    read.abort();
    assert!(matches!(read.await, Err(error) if error.is_cancelled()));
    assert_eq!(
        engine
            .read(&principal(), &id())
            .await
            .unwrap()
            .records
            .len(),
        1
    );
}

#[tokio::test(start_paused = true)]
async fn closed_cleanup_drains_a_full_queue_with_one_grace_period() {
    let (engine, metadata, _, _, writer) = fixture().await;
    engine
        .checkpoint(&principal(), &id(), &writer, 0)
        .await
        .unwrap();
    let cap = s3v_commit::MAX_PENDING_RETIREMENT_TICKETS;
    for generation in 1..=cap as u64 {
        engine
            .checkpoint(&principal(), &id(), &writer, generation)
            .await
            .unwrap();
        engine
            .retire_manifests(
                &principal(),
                &id(),
                &ticket_id(&format!("closed_pending_{generation}")),
                &[generation],
            )
            .await
            .unwrap();
    }
    metadata.retire_resource(&id()).await.unwrap();
    let deadline = metadata
        .retirement_grace(&id(), &ticket_id("closed_pending_1"))
        .await
        .unwrap();
    let now = metadata.clock_now_ms().unwrap();
    let started = tokio::time::Instant::now();
    let state = engine
        .retired_worker_cycle(&principal(), &id())
        .await
        .unwrap();
    // Drain-first may replenish up to one ticket for the remaining generation
    // after freeing slots in the same cycle.
    assert_eq!(
        state.pending_tickets + state.remaining_generations,
        cap - 15
    );
    assert!(state.remaining_generations <= 1);
    let grace = std::time::Duration::from_millis(deadline - now);
    let elapsed = started.elapsed();
    assert!(
        elapsed >= grace && elapsed < grace + std::time::Duration::from_secs(2),
        "expected one grace period ({grace:?}) plus bounded maintenance I/O pacing, got {elapsed:?}"
    );
    assert_eq!(
        metadata
            .retirement_grace(&id(), &ticket_id("closed_pending_1"))
            .await
            .unwrap(),
        deadline,
        "the first ticket keeps one absolute deadline across the whole queue drain"
    );
}

#[tokio::test(start_paused = true)]
async fn closed_cleanup_batches_generations_while_preserving_a_pinned_shared_page() {
    let (_, metadata, blobs, _, writer) = fixture().await;
    let engine = Engine::new(metadata.clone(), blobs.clone()).with_vector_only_checkpoints(true);
    let principal = principal();
    let id = id();
    engine
        .apply(&principal, &id, &writer, "first", vec![put("a", None, 1.)])
        .await
        .unwrap();
    let first = engine
        .checkpoint(&principal, &id, &writer, 0)
        .await
        .unwrap();
    let refs = s3search::checkpoint::checkpoint_references(
        blobs.as_ref(),
        &id,
        &schema(),
        first.indexed_through,
        &first.object,
    )
    .await
    .unwrap();
    assert_eq!(refs.len(), 2);
    for generation in 1..9 {
        engine
            .checkpoint(&principal, &id, &writer, generation)
            .await
            .unwrap();
    }
    let pin = engine
        .pin_snapshot(
            &principal,
            &id,
            &uuid::Uuid::new_v4().to_string(),
            PinKind::Checkpoint,
            std::time::Duration::from_secs(120),
        )
        .await
        .unwrap();
    metadata.retire_resource(&id).await.unwrap();
    // Single-inspect WAL-first cycle retires WAL before batching unpinned manifests.
    let mut state = engine.retired_worker_cycle(&principal, &id).await.unwrap();
    if state.remaining_generations > 1 {
        assert!(!state.completed);
        assert_eq!(state.protected_pins, 1);
        state = engine.retired_worker_cycle(&principal, &id).await.unwrap();
    }
    assert_eq!(state.remaining_generations, 1);
    assert_eq!(state.protected_pins, 1);
    assert!(blobs.get(&refs[1]).await.is_ok());
    engine
        .release_pin(&principal, &id, &pin.token)
        .await
        .unwrap();
    let mut completed = false;
    for _ in 0..8 {
        completed = engine
            .retired_worker_cycle(&principal, &id)
            .await
            .unwrap()
            .completed;
        if completed {
            break;
        }
    }
    assert!(completed);
    assert!(matches!(blobs.get(&refs[1]).await, Err(Error::Corrupt(_))));
}

#[tokio::test(start_paused = true)]
async fn retirement_splits_a_large_selection_into_durable_tickets() {
    let (engine, metadata, blobs, _, writer) = fixture().await;
    for generation in 0..100 {
        engine
            .checkpoint(&principal(), &id(), &writer, generation)
            .await
            .unwrap();
    }
    let view = metadata.lifecycle_view(&id()).await.unwrap();
    let generations: Vec<_> = (1..100).collect();
    let expected =
        s3search::lifecycle::prepare_retirement(blobs.as_ref(), &id(), &view, &generations)
            .await
            .unwrap();
    assert!(expected.len() > 256);
    let idempotency_key = ticket_id("split-retirement");
    let first = engine
        .retire_manifests(&principal(), &id(), &idempotency_key, &generations)
        .await
        .unwrap();
    assert_eq!(first.ticket_id, idempotency_key);
    let after = metadata.lifecycle_view(&id()).await.unwrap();
    assert_eq!(after.retained_manifests.len(), 1);
    assert!(after.pending_tickets.len() > 1);
    assert!(
        after
            .pending_tickets
            .iter()
            .all(|ticket| { ticket.objects.len() <= 256 && ticket.revision == first.revision })
    );
    let mut actual: Vec<_> = after
        .pending_tickets
        .iter()
        .flat_map(|ticket| ticket.objects.iter().cloned())
        .collect();
    actual.sort_by(|a, b| a.key.cmp(&b.key));
    assert_eq!(actual, expected);
    let cold = Engine::new(metadata.clone(), blobs.clone());
    assert_eq!(
        cold.retire_manifests(&principal(), &id(), &idempotency_key, &generations)
            .await
            .unwrap(),
        first
    );
    while cold
        .delete_one_pending(&principal(), &id())
        .await
        .unwrap()
        .is_some()
    {}
    assert_eq!(blobs.deletes.load(Ordering::SeqCst), expected.len());
    assert!(
        cold.read(&principal(), &id())
            .await
            .unwrap()
            .records
            .is_empty()
    );
}

#[tokio::test(start_paused = true)]
async fn worker_retires_one_generation_when_backlog_exceeds_one_ticket_budget() {
    let (engine, metadata, _, _, writer) = fixture().await;
    for generation in 0..200 {
        engine
            .checkpoint(&principal(), &id(), &writer, generation)
            .await
            .unwrap();
    }
    let report = engine.gc_plan(&principal(), &id()).await.unwrap();
    assert!(
        report.candidates.len() > 256,
        "fixture exceeds a single ticket budget"
    );
    engine
        .worker_cycle(&principal(), &id(), "worker")
        .await
        .unwrap();
    let view = metadata.lifecycle_view(&id()).await.unwrap();
    assert_eq!(view.retained_manifests.len(), 199);
    assert!(
        view.retained_manifests
            .iter()
            .all(|manifest| manifest.generation != 1)
    );
    assert!(view.pending_tickets.is_empty());
}

#[tokio::test(start_paused = true)]
async fn scheduled_ticket_priority_reserves_the_freed_slot_until_covered_wal_advances() {
    let (engine, metadata, blobs, _, writer) = fixture().await;
    let id = id();
    let principal = principal();
    engine
        .checkpoint(&principal, &id, &writer, 0)
        .await
        .unwrap();
    let cap = s3v_commit::MAX_PENDING_RETIREMENT_TICKETS;
    let next_gen = cap as u64 + 1;
    let mut ids = Vec::new();
    for generation in 1..=cap as u64 {
        engine
            .checkpoint(&principal, &id, &writer, generation)
            .await
            .unwrap();
        ids.push(ticket_id(&format!("held_{generation}")));
        engine
            .retire_manifests(&principal, &id, ids.last().unwrap(), &[generation])
            .await
            .unwrap();
    }
    let ack = engine
        .apply(
            &principal,
            &id,
            &writer,
            "cover_me",
            vec![put("recent", None, 1.)],
        )
        .await
        .unwrap();
    engine
        .checkpoint(&principal, &id, &writer, next_gen)
        .await
        .unwrap();
    assert_eq!(
        metadata
            .lifecycle_view(&id)
            .await
            .unwrap()
            .pending_tickets
            .len(),
        cap
    );
    engine
        .delete_retired(&principal, &id, &ids[0])
        .await
        .unwrap();
    let freed = metadata.lifecycle_view(&id).await.unwrap();
    assert_eq!(freed.pending_tickets.len(), cap - 1);
    let objects = s3search::lifecycle::prepare_retirement(blobs.as_ref(), &id, &freed, &[next_gen])
        .await
        .unwrap();
    let request_id = ticket_id("racing_manifest");
    let request = RetirementRequest {
        id: &id,
        ticket_id: &request_id,
        generations: &[next_gen],
        objects: &objects,
        expected_revision: freed.revision,
    };
    assert!(
        matches!(metadata.retire_manifests_with_wal_priority(request).await,
        Err(Error::Capacity(reason)) if reason == s3v_commit::WAL_TICKET_RESERVED)
    );
    assert_eq!(
        metadata.lifecycle_view(&id).await.unwrap().revision,
        freed.revision
    );
    let wal = engine
        .compact_if_needed(&principal, &id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(wal.wal_floor, ack.last_sequence);
    assert_eq!(
        metadata
            .lifecycle_view(&id)
            .await
            .unwrap()
            .pending_tickets
            .len(),
        cap
    );
    engine
        .delete_retired(&principal, &id, &ids[1])
        .await
        .unwrap();
    // A stale manifest cannot claim the slot. Once the WAL floor has caught up
    // the next fresh proposal can use all MAX_PENDING_RETIREMENT_TICKETS again.
    assert!(matches!(
        metadata.retire_manifests_with_wal_priority(request).await,
        Err(Error::GenerationConflict)
    ));
    let after = metadata.lifecycle_view(&id).await.unwrap();
    let done = metadata
        .retire_manifests_with_wal_priority(RetirementRequest {
            expected_revision: after.revision,
            ..request
        })
        .await
        .unwrap();
    assert_eq!(done.generations, [next_gen]);
    assert_eq!(
        metadata
            .lifecycle_view(&id)
            .await
            .unwrap()
            .pending_tickets
            .len(),
        cap
    );
    assert_eq!(
        engine.read(&principal, &id).await.unwrap().records["recent"].sequence,
        ack.last_sequence
    );
}

#[tokio::test(start_paused = true)]
async fn scheduled_ticket_priority_groups_hot_checkpoints_and_flushes_an_idle_partial_group() {
    let (_, metadata, blobs, _, _) = fixture().await;
    let engine = Engine::new(metadata.clone(), blobs).with_wal_ticket_priority(true);
    let principal = principal();
    let id = id();
    for generation in 1..=6 {
        let writer = engine
            .claim_writer(&principal, &id, "worker")
            .await
            .unwrap();
        let request = format!("write_{generation}");
        engine
            .apply(
                &principal,
                &id,
                &writer,
                &request,
                vec![put(&request, None, 1.)],
            )
            .await
            .unwrap();
        let tick = engine
            .worker_cycle(&principal, &id, "worker")
            .await
            .unwrap();
        assert_eq!(tick.manifest.unwrap().generation, generation);
        let view = metadata.lifecycle_view(&id).await.unwrap();
        let retained: Vec<_> = view
            .retained_manifests
            .iter()
            .map(|m| m.generation)
            .collect();
        assert_eq!(
            retained,
            if generation <= 4 {
                (1..=generation).collect::<Vec<_>>()
            } else {
                (5..=generation).collect()
            }
        );
        if generation == 5 {
            assert!(
                view.pending_tickets
                    .iter()
                    .any(|ticket| ticket.generations == [1, 2, 3, 4])
            );
        }
    }
    let idle = engine
        .worker_cycle(&principal, &id, "worker")
        .await
        .unwrap();
    assert!(idle.manifest.is_none());
    assert_eq!(
        metadata
            .lifecycle_view(&id)
            .await
            .unwrap()
            .retained_manifests
            .len(),
        1
    );
    assert_eq!(engine.read(&principal, &id).await.unwrap().records.len(), 6);
}

#[tokio::test(start_paused = true)]
async fn full_ticket_queue_still_drains_during_compaction_backpressure() {
    let (engine, metadata, _, _, writer) = fixture().await;
    engine
        .checkpoint(&principal(), &id(), &writer, 0)
        .await
        .unwrap();
    let cap = s3v_commit::MAX_PENDING_RETIREMENT_TICKETS;
    let mut earliest = String::new();
    for generation in 1..=cap as u64 {
        engine
            .checkpoint(&principal(), &id(), &writer, generation)
            .await
            .unwrap();
        let ticket = ticket_id(&format!("pending_{generation}"));
        engine
            .retire_manifests(&principal(), &id(), &ticket, &[generation])
            .await
            .unwrap();
        if generation == 1 {
            earliest = ticket;
        }
    }
    assert_eq!(
        metadata
            .lifecycle_view(&id())
            .await
            .unwrap()
            .pending_tickets
            .len(),
        cap
    );
    engine
        .apply(
            &principal(),
            &id(),
            &writer,
            "first",
            vec![put("a", None, 1.)],
        )
        .await
        .unwrap();
    engine
        .checkpoint(&principal(), &id(), &writer, cap as u64 + 1)
        .await
        .unwrap();
    assert!(
        matches!(engine.worker_cycle(&principal(), &id(), "worker").await, Err(Error::Capacity(message)) if message == s3v_commit::PENDING_RETIREMENT_CAPACITY)
    );
    assert!(
        metadata
            .retirement_ticket(&id(), &earliest)
            .await
            .unwrap()
            .completed
    );
    assert_eq!(
        metadata
            .lifecycle_view(&id())
            .await
            .unwrap()
            .pending_tickets
            .len(),
        cap - 1
    );
    assert_eq!(
        engine
            .read(&principal(), &id())
            .await
            .unwrap()
            .records
            .len(),
        1
    );
}

#[tokio::test(start_paused = true)]
async fn wal_compaction_continues_above_legacy_64_ticket_mark_and_caps_at_256() {
    let (engine, metadata, _, _, writer) = fixture().await;
    let principal = principal();
    let id = id();
    let cap = s3v_commit::MAX_PENDING_RETIREMENT_TICKETS;
    assert_eq!(cap, 256);

    engine
        .checkpoint(&principal, &id, &writer, 0)
        .await
        .unwrap();
    for generation in 1..=72_u64 {
        engine
            .checkpoint(&principal, &id, &writer, generation)
            .await
            .unwrap();
        engine
            .retire_manifests(
                &principal,
                &id,
                &ticket_id(&format!("grace_{generation}")),
                &[generation],
            )
            .await
            .unwrap();
    }
    assert_eq!(
        metadata
            .lifecycle_view(&id)
            .await
            .unwrap()
            .pending_tickets
            .len(),
        72
    );

    let ack = engine
        .apply(&principal, &id, &writer, "w73", vec![put("k73", None, 1.)])
        .await
        .unwrap();
    engine
        .checkpoint(&principal, &id, &writer, 73)
        .await
        .unwrap();
    let compacted = engine
        .compact_if_needed(&principal, &id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(compacted.wal_floor, ack.last_sequence);
    assert_eq!(
        metadata
            .lifecycle_view(&id)
            .await
            .unwrap()
            .pending_tickets
            .len(),
        73
    );

    for generation in 74..=(cap as u64) {
        engine
            .checkpoint(&principal, &id, &writer, generation)
            .await
            .unwrap();
        engine
            .retire_manifests(
                &principal,
                &id,
                &ticket_id(&format!("grace_{generation}")),
                &[generation],
            )
            .await
            .unwrap();
    }
    assert_eq!(
        metadata
            .lifecycle_view(&id)
            .await
            .unwrap()
            .pending_tickets
            .len(),
        cap
    );

    engine
        .checkpoint(&principal, &id, &writer, cap as u64 + 1)
        .await
        .unwrap();
    let blocked = engine
        .retire_manifests(
            &principal,
            &id,
            &ticket_id("grace_overflow"),
            &[cap as u64 + 1],
        )
        .await
        .unwrap_err();
    assert!(
        matches!(blocked, Error::Capacity(ref reason) if reason == s3v_commit::PENDING_RETIREMENT_CAPACITY)
    );
}
