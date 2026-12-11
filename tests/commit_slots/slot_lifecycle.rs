use async_trait::async_trait;
use bytes::Bytes;
use s3search::{
    engine::{Engine, Principal},
    metadata::{Metadata, object::ObjectMetadata},
    model::*,
    storage::{BlobStore, ObjectStoreBlob},
};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use tokio::sync::Semaphore;

use crate::support::object_coordinator::Fixture;

struct DeadlineClock(u64);

impl s3v_commit::Clock for DeadlineClock {
    fn now_ms(&self) -> Result<u64, s3v_commit::CommitError> {
        Ok(self.0)
    }
}

async fn cleanup_at_deadline(
    backend: Arc<dyn object_store::ObjectStore>,
    namespace: &str,
    principal: &Principal,
    id: &IndexId,
    ticket_id: &str,
) {
    let metadata = ObjectMetadata::new(backend.clone(), namespace, None).unwrap();
    let deadline = metadata.retirement_grace(id, ticket_id).await.unwrap();
    assert!(deadline > 0);
    let cleaner = Engine::new(
        Arc::new(metadata.with_clock(Arc::new(DeadlineClock(deadline)))),
        Arc::new(ObjectStoreBlob::new(backend)),
    );
    cleaner
        .delete_retired(principal, id, ticket_id)
        .await
        .unwrap();
}

struct Gate {
    inner: ObjectStoreBlob,
    block: AtomicBool,
    entered: Semaphore,
    resume: Semaphore,
}

#[async_trait]
impl BlobStore for Gate {
    async fn put(&self, key: &str, bytes: Bytes) -> s3search::Result<ObjectRef> {
        self.inner.put(key, bytes).await
    }

    async fn get(&self, reference: &ObjectRef) -> s3search::Result<Bytes> {
        if reference.key.contains("/wal/slots/") && self.block.swap(false, Ordering::SeqCst) {
            self.entered.add_permits(1);
            self.resume.acquire().await.unwrap().forget();
        }
        self.inner.get(reference).await
    }

    async fn delete(&self, id: &IndexId, reference: &ObjectRef) -> s3search::Result<()> {
        self.inner.delete(id, reference).await
    }
}

fn index() -> IndexId {
    IndexId {
        tenant: "synthetic".into(),
        index: "protected-slot-reader".into(),
    }
}

fn principal() -> Principal {
    Principal::local("synthetic".into()).unwrap()
}

fn near_vector() -> Mutation {
    upsert("near", [1.0, 0.0])
}

fn upsert(key: &str, vector: [f32; 2]) -> Mutation {
    Mutation::Upsert {
        document: Document {
            key: key.into(),
            vector: vector.into(),
            metadata: Default::default(),
            text: None,
        },
    }
}

#[tokio::test(start_paused = true)]
async fn reader_finishes_selected_cut_without_conditional_writes() {
    let fixture = Fixture::new("reader_root_contention").await;
    let id = &fixture.id;
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let metadata = fixture.slots();
    let gate = Arc::new(Gate {
        inner: ObjectStoreBlob::new(fixture.store.clone()),
        block: AtomicBool::new(false),
        entered: Semaphore::new(0),
        resume: Semaphore::new(0),
    });
    let reader = Arc::new(Engine::new(metadata.clone(), gate.clone()));
    let second_reader = Engine::new(fixture.slots(), gate.clone());
    let publisher = Engine::new(
        fixture.slots(),
        Arc::new(ObjectStoreBlob::new(fixture.store.clone())),
    );
    publisher
        .create_index(
            &principal,
            id,
            &crate::support::object_coordinator::schema(),
        )
        .await
        .unwrap();
    let writer = publisher
        .claim_writer(&principal, id, "writer")
        .await
        .unwrap();
    publisher
        .apply(&principal, id, &writer, "put-near", vec![near_vector()])
        .await
        .unwrap();

    gate.block.store(true, Ordering::SeqCst);
    let paused = tokio::spawn({
        let reader = reader.clone();
        let id = id.clone();
        let principal = principal.clone();
        async move { reader.search(&principal, &id, &[0.0, 0.0], 1, None).await }
    });
    gate.entered.acquire().await.unwrap().forget();
    assert!(metadata.lifecycle_view(id).await.unwrap().pins.is_empty());
    publisher
        .apply(
            &principal,
            id,
            &writer,
            "delete-near",
            vec![Mutation::Delete { key: "near".into() }],
        )
        .await
        .unwrap();
    let current = second_reader
        .search(&principal, id, &[0.0, 0.0], 1, None)
        .await
        .unwrap();
    assert!(current.hits.is_empty());

    let conflicting_until = tokio::time::Instant::now() + Duration::from_millis(60);
    fixture
        .store
        .reject_conditional_puts_until("slot-control", conflicting_until);
    let rejected = fixture.store.stats().conditional_rejections;
    gate.resume.add_permits(1);
    let captured = paused.await.unwrap().unwrap();
    assert_eq!(captured.hits.len(), 1);
    assert_eq!(captured.hits[0].key, "near");
    assert_eq!(fixture.store.stats().conditional_rejections, rejected);
    assert!(
        second_reader
            .search(&principal, id, &[0.0, 0.0], 1, None)
            .await
            .unwrap()
            .hits
            .is_empty()
    );
    assert_eq!(fixture.store.stats().conditional_rejections, rejected);
}

#[tokio::test(start_paused = true)]
async fn fresh_snapshots_preserve_post_ack_reads_on_both_replicas() {
    let fixture = Fixture::new("warm_vector_pin").await;
    let id = &fixture.id;
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let blobs = Arc::new(ObjectStoreBlob::new(fixture.store.clone()));
    let reader = || Engine::new(fixture.slots(), blobs.clone());
    let first = reader();
    let second = reader();
    let publisher = Engine::new(fixture.slots(), blobs);
    publisher
        .create_index(
            &principal,
            id,
            &crate::support::object_coordinator::schema(),
        )
        .await
        .unwrap();
    let writer = publisher
        .claim_writer(&principal, id, "writer")
        .await
        .unwrap();
    for (request, change, expected_key) in [
        ("put-near", near_vector(), Some("near")),
        ("overwrite-near", upsert("near", [0.0, 1.0]), Some("near")),
        ("delete-near", Mutation::Delete { key: "near".into() }, None),
    ] {
        let applied = publisher
            .apply(&principal, id, &writer, request, vec![change])
            .await
            .unwrap();
        for reader in [&first, &second] {
            let current = reader
                .search(&principal, id, &[0.0, 0.0], 1, None)
                .await
                .unwrap();
            assert_eq!(current.cursor, applied.last_sequence);
            assert_eq!(
                current.hits.first().map(|hit| hit.key.as_str()),
                expected_key
            );
            if let Some(hit) = current.hits.first() {
                assert_eq!(hit.sequence, applied.last_sequence);
            }
        }
    }

    assert!(
        fixture
            .slots()
            .lifecycle_view(id)
            .await
            .unwrap()
            .pins
            .is_empty()
    );
    let updates = fixture.store.stats().updates;
    assert!(
        first
            .search(&principal, id, &[0.0, 0.0], 1, None)
            .await
            .unwrap()
            .hits
            .is_empty()
    );
    assert_eq!(fixture.store.stats().updates, updates);

    // A later read still performs no conditional writes.
    tokio::time::sleep(Duration::from_secs(1)).await;
    let updates = fixture.store.stats().updates;
    first
        .search(&principal, id, &[0.0, 0.0], 1, None)
        .await
        .unwrap();
    assert_eq!(fixture.store.stats().updates, updates);
}

#[tokio::test]
async fn protected_slot_query_survives_delete_compaction_and_reclamation() {
    let backend = Arc::new(object_store::memory::InMemory::new());
    let metadata = Arc::new(ObjectMetadata::new(backend.clone(), "slot_reader", None).unwrap());
    metadata.verify_provider("synthetic").await.unwrap();
    let gate = Arc::new(Gate {
        inner: ObjectStoreBlob::new(backend.clone()),
        block: AtomicBool::new(false),
        entered: Semaphore::new(0),
        resume: Semaphore::new(0),
    });
    let engine =
        Arc::new(Engine::new(metadata.clone(), gate.clone()).with_vector_only_checkpoints(true));
    let id = index();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    let principal = principal();
    engine.create_index(&principal, &id, &schema).await.unwrap();
    let writer = engine
        .claim_writer(&principal, &id, "writer")
        .await
        .unwrap();
    engine
        .apply(
            &principal,
            &id,
            &writer,
            "visible-write",
            vec![near_vector()],
        )
        .await
        .unwrap();
    let (_, _, digest) =
        s3v_ingest::prepare_batch(&id, &schema, "visible-write", vec![near_vector()])
            .unwrap()
            .into_parts();

    gate.block.store(true, Ordering::SeqCst);
    let paused = tokio::spawn({
        let engine = engine.clone();
        let id = id.clone();
        let principal = principal.clone();
        async move { engine.search(&principal, &id, &[0.0, 0.0], 2, None).await }
    });
    tokio::time::timeout(Duration::from_secs(10), gate.entered.acquire())
        .await
        .expect("query did not reach immutable WAL read")
        .unwrap()
        .forget();
    let protected = metadata.lifecycle_view(&id).await.unwrap();
    assert!(protected.pins.is_empty());
    let old_wal = metadata.snapshot(&id).await.unwrap().wal[0].object.clone();

    engine
        .apply(
            &principal,
            &id,
            &writer,
            "later-delete",
            vec![Mutation::Delete { key: "near".into() }],
        )
        .await
        .unwrap();
    let fresh = engine
        .search(&principal, &id, &[0.0, 0.0], 2, None)
        .await
        .unwrap();
    assert!(fresh.hits.is_empty());

    let checkpoint = engine
        .checkpoint(&principal, &id, &writer, 0)
        .await
        .unwrap();
    assert_eq!(checkpoint.indexed_through, 2);
    let ticket = engine
        .compact(&principal, &id, &uuid::Uuid::new_v4().to_string())
        .await
        .unwrap();
    assert!(ticket.objects.contains(&old_wal));
    assert!(metadata.lifecycle_view(&id).await.unwrap().pins.is_empty());

    gate.resume.add_permits(1);
    let original = tokio::time::timeout(Duration::from_secs(15), paused)
        .await
        .expect("protected query did not resume")
        .unwrap()
        .unwrap();
    assert_eq!(original.hits.len(), 1);
    assert_eq!(original.hits[0].key, "near");

    cleanup_at_deadline(
        backend.clone(),
        "slot_reader",
        &principal,
        &id,
        &ticket.ticket_id,
    )
    .await;
    assert!(ObjectStoreBlob::new(backend).get(&old_wal).await.is_err());
    assert!(
        metadata
            .lookup_request(&id, "visible-write", &digest)
            .await
            .unwrap()
            .is_some()
    );
    assert!(metadata.snapshot(&id).await.unwrap().slot_cut.is_some());
}

#[tokio::test]
async fn sparse_root_replays_replacements_deletes_and_fence_only_suffixes_on_restart() {
    let fixture = Fixture::new("sparse_root_replay").await;
    let backend = fixture.store.clone();
    let metadata = fixture.slots();
    let gate = Arc::new(Gate {
        inner: ObjectStoreBlob::new(backend.clone()),
        block: AtomicBool::new(false),
        entered: Semaphore::new(0),
        resume: Semaphore::new(0),
    });
    let engine =
        Arc::new(Engine::new(metadata.clone(), gate.clone()).with_vector_only_checkpoints(true));
    let id = index();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    let principal = principal();
    engine.create_index(&principal, &id, &schema).await.unwrap();
    let writer = engine
        .claim_writer(&principal, &id, "writer")
        .await
        .unwrap();
    engine
        .apply(&principal, &id, &writer, "initial", vec![near_vector()])
        .await
        .unwrap();
    let initial_wal = metadata.snapshot(&id).await.unwrap().wal[0].object.clone();

    // The blocked reader selected the immutable cut at sequence 1.
    gate.block.store(true, Ordering::SeqCst);
    let paused = tokio::spawn({
        let engine = engine.clone();
        let id = id.clone();
        let principal = principal.clone();
        async move { engine.search(&principal, &id, &[0.0, 0.0], 2, None).await }
    });
    tokio::time::timeout(Duration::from_secs(10), gate.entered.acquire())
        .await
        .expect("the protected replay must reach immutable WAL")
        .unwrap()
        .forget();
    let protected = metadata.lifecycle_view(&id).await.unwrap();
    assert!(protected.pins.is_empty());

    // Checkpoint exactly after a same-key replacement, then append a second
    // key and a tombstone. The original reader must retain its original view.
    engine
        .apply(
            &principal,
            &id,
            &writer,
            "replacement",
            vec![upsert("near", [3.0, 4.0])],
        )
        .await
        .unwrap();
    let replacement_wal = metadata
        .snapshot(&id)
        .await
        .unwrap()
        .wal
        .iter()
        .find(|wal| wal.request_id == "replacement")
        .unwrap()
        .object
        .clone();
    let checkpoint = engine
        .checkpoint(&principal, &id, &writer, 0)
        .await
        .unwrap();
    assert_eq!(checkpoint.indexed_through, 2);
    engine
        .apply(
            &principal,
            &id,
            &writer,
            "far",
            vec![upsert("far", [0.0, 2.0])],
        )
        .await
        .unwrap();
    engine
        .apply(
            &principal,
            &id,
            &writer,
            "delete-near",
            vec![Mutation::Delete { key: "near".into() }],
        )
        .await
        .unwrap();

    // A tentative physical payload is present, but its Root is rejected. The
    // takeover may advance past it only as unselected physical evidence.
    let (tentative, _, tentative_digest) = s3v_ingest::prepare_batch(
        &id,
        &schema,
        "tentative-write",
        vec![upsert("tentative", [8.0, 8.0])],
    )
    .unwrap()
    .into_parts();
    fixture.store.fail_path_put("/slot-control/", false);
    assert!(matches!(
        metadata
            .commit_slot(&id, &writer, &tentative, &tentative_digest, &[])
            .await,
        Err(s3search::Error::UnknownOutcome)
    ));
    assert_eq!(metadata.snapshot(&id).await.unwrap().cursor, 4);
    let takeover = fixture.slots();
    takeover.claim_writer(&id, "takeover").await.unwrap();
    let after_takeover = takeover.snapshot(&id).await.unwrap();
    assert_eq!(after_takeover.cursor, 4);
    assert_eq!(after_takeover.wal.len(), 4);
    assert_eq!(after_takeover.slot_cut.unwrap().terminal_slot, 8);
    assert!(
        after_takeover
            .wal
            .iter()
            .all(|wal| wal.request_id != "tentative-write")
    );

    // Compaction advances the floor while the original read uses its selected WAL.
    let ticket = engine
        .compact(&principal, &id, &uuid::Uuid::new_v4().to_string())
        .await
        .unwrap();
    let compacted = metadata.snapshot(&id).await.unwrap();
    assert_eq!(compacted.cursor, 4);
    assert_eq!(compacted.wal_floor, 2);
    assert_eq!(compacted.wal.len(), 2);
    let reopened = fixture.slots();
    let replay = Engine::new(reopened.clone(), gate.clone()).with_vector_only_checkpoints(true);
    let current = replay.read(&principal, &id).await.unwrap();
    assert_eq!(current.cursor, 4);
    assert_eq!(current.records.len(), 1);
    assert_eq!(current.records["far"].document.vector, vec![0.0, 2.0]);
    assert_eq!(current.records["far"].sequence, 3);
    assert!(!current.records.contains_key("near"));

    // Extend the compacted cut with a fence alone, then reload both its logical
    // frontier and the same checkpoint-tail contents through a fresh runtime.
    let suffix = fixture.slots();
    suffix.claim_writer(&id, "fence-only").await.unwrap();
    let selected = suffix.snapshot(&id).await.unwrap();
    assert_eq!(selected.cursor, 4);
    assert_eq!(selected.wal.len(), 2);
    assert_eq!(selected.slot_cut.unwrap().terminal_slot, 9);
    let suffix_replay =
        Engine::new(suffix.clone(), gate.clone()).with_vector_only_checkpoints(true);
    assert_eq!(
        suffix_replay.read(&principal, &id).await.unwrap().records,
        current.records
    );

    gate.resume.add_permits(1);
    let historical = tokio::time::timeout(Duration::from_secs(15), paused)
        .await
        .expect("the older protected read must resume")
        .unwrap()
        .unwrap();
    assert_eq!(historical.hits.len(), 1);
    assert_eq!(historical.hits[0].key, "near");
    assert_eq!(historical.hits[0].sequence, 1);
    // Physical cleanup may now finish after the retention deadline.
    assert!(ticket.objects.contains(&initial_wal));
    assert!(ticket.objects.contains(&replacement_wal));
    cleanup_at_deadline(
        backend.clone(),
        &fixture.namespace,
        &principal,
        &id,
        &ticket.ticket_id,
    )
    .await;
    assert!(
        ObjectStoreBlob::new(backend.clone())
            .get(&initial_wal)
            .await
            .is_err()
    );
    assert!(
        ObjectStoreBlob::new(backend.clone())
            .get(&replacement_wal)
            .await
            .is_err()
    );
    let final_metadata = fixture.slots();
    let retained = final_metadata.snapshot(&id).await.unwrap();
    assert_eq!(retained.cursor, 4);
    assert_eq!(retained.wal_floor, 2);
    assert_eq!(
        retained
            .wal
            .iter()
            .map(|wal| (wal.request_id.as_str(), wal.slot))
            .collect::<Vec<_>>(),
        vec![("far", Some(5)), ("delete-near", Some(6))]
    );
    let final_replay =
        Arc::new(Engine::new(final_metadata.clone(), gate).with_vector_only_checkpoints(true));
    assert_eq!(
        final_replay.read(&principal, &id).await.unwrap().records,
        current.records
    );
    let (_, _, initial_digest) =
        s3v_ingest::prepare_batch(&id, &schema, "initial", vec![near_vector()])
            .unwrap()
            .into_parts();
    assert!(
        final_metadata
            .lookup_request(&id, "initial", &initial_digest)
            .await
            .unwrap()
            .is_some()
    );
}
