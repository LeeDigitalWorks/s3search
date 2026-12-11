use async_trait::async_trait;
use bytes::Bytes;
use object_store::memory::InMemory;
use s3search::{
    Error, Result,
    checkpoint::save_checkpoint,
    model::*,
    resource_lifecycle::{plan_closed_retirement, prepare_closed_retirement},
    storage::{BlobStore, ObjectStoreBlob, checksum},
    text::{TextArchive, TextFile},
};
use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};
fn id() -> IndexId {
    IndexId {
        tenant: "synthetic".into(),
        index: "closed".into(),
    }
}
fn schema() -> IndexSchema {
    IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    }
}
struct Store {
    inner: ObjectStoreBlob,
    reads: AtomicUsize,
}
#[async_trait]
impl BlobStore for Store {
    async fn put(&self, k: &str, b: Bytes) -> Result<ObjectRef> {
        self.inner.put(k, b).await
    }
    async fn get(&self, r: &ObjectRef) -> Result<Bytes> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        self.inner.get(r).await
    }
}
async fn fixture() -> (Store, LifecycleView) {
    let store = Store {
        inner: ObjectStoreBlob::new(Arc::new(InMemory::new())),
        reads: AtomicUsize::new(0),
    };
    let mut manifests = vec![];
    for generation in 1..=2 {
        let archive = TextArchive {
            format_version: 1,
            files: vec![TextFile {
                name: "segment.store".into(),
                bytes: vec![generation as u8],
            }],
        };
        let object = save_checkpoint(&store, &id(), &schema(), 0, &BTreeMap::new(), &archive)
            .await
            .unwrap();
        manifests.push(ManifestRef {
            format_version: 1,
            generation,
            indexed_through: 0,
            object,
        });
    }
    let mut wal = vec![];
    for sequence in 1..=3 {
        let key = format!(
            "v1/tenants/synthetic/indexes/closed/wal/{}",
            uuid::Uuid::new_v4()
        );
        wal.push(WalRef {
            object: store
                .put(&key, Bytes::from_static(b"synthetic"))
                .await
                .unwrap(),
            token: CommitToken {
                first_sequence: sequence,
                last_sequence: sequence,
            },
            request_id: format!("write_{sequence}"),
            digest: checksum(b"synthetic"),
            slot: None,
        });
    }
    let view = LifecycleView {
        revision: 1,
        pending_tickets: vec![],
        current: Snapshot {
            schema: schema(),
            cursor: 3,
            wal_floor: 0,
            wal,
            manifest: Some(manifests[1].clone()),
            slot_cut: None,
        },
        retained_manifests: manifests,
        jobs: vec![],
        pins: vec![],
    };
    (store, view)
}
#[tokio::test]
async fn closed_current_and_uncheckpointed_tail_are_eligible() {
    let (store, view) = fixture().await;
    let plan = plan_closed_retirement(&store, &id(), &view).await.unwrap();
    assert_eq!(plan.eligible_generations, vec![1, 2]);
    assert_eq!(plan.wal_through, 3);
    assert!(plan.protected.is_empty());
    assert!(!plan.completed);
    let refs = prepare_closed_retirement(&store, &id(), &view, 2)
        .await
        .unwrap();
    assert_eq!(refs.len(), 2);
    assert!(refs.contains(&view.current.manifest.as_ref().unwrap().object));
}
#[tokio::test]
async fn occupied_checkpoint_pin_protects_old_root_and_tail_without_clock_expiry() {
    let (store, mut view) = fixture().await;
    let mut captured = view.current.clone();
    captured.manifest = Some(view.retained_manifests[0].clone());
    view.pins.push(SnapshotPin {
        token: PinToken {
            index: id(),
            pin_id: uuid::Uuid::new_v4().to_string(),
            slot: 0,
            epoch: 1,
            kind: PinKind::Checkpoint,
            expires_at_ms: 1,
        },
        snapshot: captured,
    });
    let plan = plan_closed_retirement(&store, &id(), &view).await.unwrap();
    assert_eq!(plan.eligible_generations, vec![2]);
    assert_eq!(plan.wal_through, 0);
    assert_eq!(plan.protected.len(), 5);
    store.reads.store(0, Ordering::SeqCst);
    assert!(matches!(
        prepare_closed_retirement(&store, &id(), &view, 1).await,
        Err(Error::GenerationConflict)
    ));
    assert_eq!(store.reads.load(Ordering::SeqCst), 0);
    view.pins.clear();
    assert_eq!(
        plan_closed_retirement(&store, &id(), &view)
            .await
            .unwrap()
            .wal_through,
        3
    );
}
#[tokio::test]
async fn shared_namespace_is_left_for_last_surviving_generation() {
    let (store, mut view) = fixture().await;
    view.retained_manifests[0].object = view.retained_manifests[1].object.clone();
    assert!(
        prepare_closed_retirement(&store, &id(), &view, 1)
            .await
            .unwrap()
            .is_empty()
    );
    view.retained_manifests.remove(0);
    assert_eq!(
        prepare_closed_retirement(&store, &id(), &view, 2)
            .await
            .unwrap()
            .len(),
        2
    );
}
#[tokio::test]
async fn retired_manifest_is_not_fetched_and_closed_empty_pointer_is_valid() {
    let (store, mut view) = fixture().await;
    let refs = prepare_closed_retirement(&store, &id(), &view, 2)
        .await
        .unwrap();
    for reference in &refs {
        store.inner.delete(&id(), reference).await.unwrap();
    }
    view.revision = 2;
    view.current.manifest = None;
    view.retained_manifests.pop();
    view.pending_tickets.push(RetirementTicket {
        kind: RetirementKind::Manifests,
        ticket_id: uuid::Uuid::new_v4().to_string(),
        index: id(),
        revision: 2,
        wal_floor: 0,
        generations: vec![2],
        objects: refs,
        next_object: 0,
        completed: false,
    });
    store.reads.store(0, Ordering::SeqCst);
    let plan = plan_closed_retirement(&store, &id(), &view).await.unwrap();
    assert_eq!(plan.eligible_generations, vec![1]);
    assert_eq!(store.reads.load(Ordering::SeqCst), 1);
    assert_eq!(plan.pending_ticket_ids.len(), 1);
    // Closed WAL can be pruned beyond the last checkpoint; there is no read authority.
    view.current.wal.clear();
    view.current.wal_floor = 3;
    assert!(plan_closed_retirement(&store, &id(), &view).await.is_ok());
    view.retained_manifests.clear();
    view.pending_tickets.clear();
    assert!(
        plan_closed_retirement(&store, &id(), &view)
            .await
            .unwrap()
            .completed
    );
}
#[tokio::test]
async fn malformed_views_fail_before_object_io() {
    let (store, view) = fixture().await;
    for case in [
        "cross_scope",
        "duplicate_generation",
        "ticket_overlap",
        "floor",
        "pin_id",
        "pin_scope",
        "active_job",
    ] {
        let mut bad = view.clone();
        match case {
            "cross_scope" => {
                bad.retained_manifests[0].object.key = bad.retained_manifests[0]
                    .object
                    .key
                    .replace("/synthetic/", "/other/")
            }
            "duplicate_generation" => bad.retained_manifests[1].generation = 1,
            "ticket_overlap" => bad.pending_tickets.push(RetirementTicket {
                kind: RetirementKind::Manifests,
                ticket_id: uuid::Uuid::new_v4().to_string(),
                index: id(),
                revision: 1,
                wal_floor: 0,
                generations: vec![99],
                objects: vec![bad.retained_manifests[0].object.clone()],
                next_object: 0,
                completed: false,
            }),
            "floor" => bad.current.wal_floor = 4,
            "pin_id" | "pin_scope" => {
                let mut token = PinToken {
                    index: id(),
                    pin_id: uuid::Uuid::new_v4().to_string(),
                    slot: 0,
                    epoch: 1,
                    kind: PinKind::Reader,
                    expires_at_ms: 1,
                };
                if case == "pin_id" {
                    token.pin_id = "not_uuid".into();
                } else {
                    token.index.tenant = "other".into();
                }
                bad.pins.push(SnapshotPin {
                    token,
                    snapshot: bad.current.clone(),
                });
            }
            "active_job" => bad.jobs.push(JobView {
                record: JobRecord {
                    job_id: "queued".into(),
                    phase: JobPhase::Queued,
                    base: JobBase {
                        schema: schema(),
                        cursor: 3,
                        manifest: bad.current.manifest.clone(),
                        expected_generation: 2,
                        slot_cut: None,
                    },
                    claim: None,
                    completed: None,
                    failure: None,
                },
                snapshot: Some(bad.current.clone()),
            }),
            _ => unreachable!(),
        }
        store.reads.store(0, Ordering::SeqCst);
        assert!(
            matches!(
                plan_closed_retirement(&store, &id(), &bad).await,
                Err(Error::Corrupt(_))
            ),
            "{case}"
        );
        assert_eq!(store.reads.load(Ordering::SeqCst), 0, "{case}");
    }
}
#[tokio::test]
async fn corrupt_remaining_header_fails_closed_without_deleting_other_roots() {
    let (store, view) = fixture().await;
    store
        .inner
        .delete(&id(), &view.retained_manifests[0].object)
        .await
        .unwrap();
    assert!(matches!(
        plan_closed_retirement(&store, &id(), &view).await,
        Err(Error::Corrupt(_))
    ));
    assert!(
        store
            .inner
            .get(&view.retained_manifests[1].object)
            .await
            .is_ok()
    );
}

struct BlockedStore {
    inner: Arc<Store>,
    entered: tokio::sync::Semaphore,
    release: tokio::sync::Semaphore,
}
#[async_trait]
impl BlobStore for BlockedStore {
    async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
        self.inner.put(key, bytes).await
    }
    async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
        self.entered.add_permits(1);
        self.release.acquire().await.unwrap().forget();
        self.inner.get(reference).await
    }
}
#[tokio::test]
async fn cancellation_while_fetching_headers_leaves_all_committed_objects_intact() {
    let (store, view) = fixture().await;
    let store = Arc::new(store);
    let blocked = Arc::new(BlockedStore {
        inner: store.clone(),
        entered: tokio::sync::Semaphore::new(0),
        release: tokio::sync::Semaphore::new(0),
    });
    let task = tokio::spawn({
        let blocked = blocked.clone();
        let view = view.clone();
        async move { prepare_closed_retirement(blocked.as_ref(), &id(), &view, 2).await }
    });
    blocked.entered.acquire().await.unwrap().forget();
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    for manifest in &view.retained_manifests {
        assert!(store.get(&manifest.object).await.is_ok());
    }
    for wal in &view.current.wal {
        assert!(store.get(&wal.object).await.is_ok());
    }
    assert_eq!(
        plan_closed_retirement(store.as_ref(), &id(), &view)
            .await
            .unwrap()
            .eligible_generations,
        vec![1, 2]
    );
}

#[tokio::test]
async fn closed_view_cardinality_limits_reject_before_fetch() {
    let (store, view) = fixture().await;
    for case in ["generations", "pins", "jobs", "tickets"] {
        let mut bad = view.clone();
        match case {
            "generations" => bad.retained_manifests = vec![view.retained_manifests[0].clone(); 257],
            "pins" => {
                bad.pins = vec![
                    SnapshotPin {
                        token: PinToken {
                            index: id(),
                            pin_id: uuid::Uuid::new_v4().to_string(),
                            slot: 0,
                            epoch: 1,
                            kind: PinKind::Checkpoint,
                            expires_at_ms: 1
                        },
                        snapshot: view.current.clone()
                    };
                    129
                ]
            }
            "jobs" => {
                bad.jobs = vec![
                    JobView {
                        record: JobRecord {
                            job_id: "terminal".into(),
                            phase: JobPhase::Failed,
                            base: JobBase {
                                schema: schema(),
                                cursor: 3,
                                manifest: view.current.manifest.clone(),
                                expected_generation: 2,
                                slot_cut: None
                            },
                            claim: None,
                            completed: None,
                            failure: Some(JobFailure::Dependency)
                        },
                        snapshot: None
                    };
                    65
                ]
            }
            "tickets" => {
                bad.pending_tickets = vec![
                    RetirementTicket {
                        kind: RetirementKind::Manifests,
                        ticket_id: uuid::Uuid::new_v4().to_string(),
                        index: id(),
                        revision: 1,
                        wal_floor: 0,
                        generations: vec![99],
                        objects: vec![view.retained_manifests[0].object.clone()],
                        next_object: 0,
                        completed: false
                    };
                    65
                ]
            }
            _ => unreachable!(),
        }
        store.reads.store(0, Ordering::SeqCst);
        assert!(
            matches!(
                plan_closed_retirement(&store, &id(), &bad).await,
                Err(Error::Corrupt(_))
            ),
            "{case}"
        );
        assert_eq!(store.reads.load(Ordering::SeqCst), 0, "{case}");
    }
}

struct ActiveMetadata {
    reap_calls: AtomicUsize,
}
#[async_trait]
impl s3search::metadata::Metadata for ActiveMetadata {
    async fn create_index(&self, _: &IndexId, _: &IndexSchema) -> Result<()> {
        panic!("unexpected mutation")
    }
    async fn schema(&self, _: &IndexId) -> Result<IndexSchema> {
        panic!("unexpected schema I/O")
    }
    async fn claim_writer(&self, _: &IndexId, _: &str) -> Result<WriterToken> {
        panic!("unexpected writer mutation")
    }
    async fn lookup_request(&self, _: &IndexId, _: &str, _: &str) -> Result<Option<CommitToken>> {
        panic!("unexpected request I/O")
    }
    async fn snapshot(&self, _: &IndexId) -> Result<Snapshot> {
        panic!("unexpected snapshot I/O")
    }
    async fn commit(&self, _: s3search::metadata::CommitRequest<'_>) -> Result<CommitToken> {
        panic!("unexpected commit mutation")
    }
    async fn reap_expired_readers(&self, _: &IndexId) -> Result<usize> {
        self.reap_calls.fetch_add(1, Ordering::SeqCst);
        Ok(0)
    }
}
#[tokio::test]
async fn explicit_cleanup_of_active_index_rejects_before_reaping_mutates_metadata() {
    let metadata = Arc::new(ActiveMetadata {
        reap_calls: AtomicUsize::new(0),
    });
    let engine = s3search::engine::Engine::new(
        metadata.clone(),
        Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new()))),
    );
    let principal = s3search::engine::Principal::local("synthetic".into()).unwrap();
    assert!(matches!(
        engine.retired_worker_cycle(&principal, &id()).await,
        Err(Error::Invalid(_))
    ));
    assert_eq!(
        metadata.reap_calls.load(Ordering::SeqCst),
        0,
        "live resource cleanup must have no mutating metadata calls"
    );
}
#[tokio::test]
async fn worker_routes_closed_index_to_cleanup_and_emits_observable_metric() {
    use s3search::{
        engine::{Engine, Principal},
        metadata::{Metadata, memory::MemoryMetadata},
        metrics::MetricsServer,
    };
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let metadata = Arc::new(MemoryMetadata::default());
    metadata.create_index(&id(), &schema()).await.unwrap();
    metadata.retire_resource(&id()).await.unwrap();
    let engine = Engine::new(
        metadata,
        Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new()))),
    );
    let principal = Principal::local("synthetic".into()).unwrap();
    let result = engine
        .worker_cycle(&principal, &id(), "synthetic_worker")
        .await
        .unwrap();
    assert!(!result.busy);
    assert!(result.retirement.unwrap().completed);
    assert!(result.job_id.is_none());
    let exporter = MetricsServer::bind("127.0.0.1:0".parse().unwrap(), engine.metrics())
        .await
        .unwrap();
    let body = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        let mut socket = tokio::net::TcpStream::connect(exporter.local_addr())
            .await
            .unwrap();
        socket
            .write_all(b"GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .await
            .unwrap();
        let mut bytes = Vec::new();
        socket.read_to_end(&mut bytes).await.unwrap();
        String::from_utf8(bytes).unwrap()
    })
    .await
    .unwrap();
    assert!(
        body.contains("s3search_operations_total{operation=\"resource_cleanup\",outcome=\"ok\"} 1"),
        "closed cleanup metric missing"
    );
    exporter.shutdown().await.unwrap();
}
