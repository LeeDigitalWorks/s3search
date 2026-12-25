use super::*;
use crate::object_coordinator::{Fixture, schema};
use crate::{
    metadata::{Metadata, object::ObjectMetadata},
    model::Mutation,
    storage::{BlobStore, ImmutableIoBudget, ObjectStoreBlob, PreparedBlob},
};
use async_trait::async_trait;
use bytes::Bytes;
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

#[derive(Clone, Copy)]
enum Interference {
    Deadline,
    DependencyFailure,
}

#[derive(Clone)]
struct BeforeOwnedIo {
    key: String,
    entered: Arc<tokio::sync::Notify>,
    release: Arc<tokio::sync::Notify>,
}

struct ReadGate {
    inner: ObjectStoreBlob,
    blocked_index: std::sync::Mutex<String>,
    interference: Interference,
    paused: AtomicBool,
    read_count: AtomicU64,
    before_owned: std::sync::Mutex<Option<BeforeOwnedIo>>,
    pending_pressure: std::sync::Mutex<Option<(String, u32)>>,
}

impl ReadGate {
    fn hold_before_inner_get(&self, key: &str) -> BeforeOwnedIo {
        let hold = BeforeOwnedIo {
            key: key.into(),
            entered: Arc::new(tokio::sync::Notify::new()),
            release: Arc::new(tokio::sync::Notify::new()),
        };
        let mut target = self.before_owned.lock().unwrap();
        assert!(
            target.is_none(),
            "only one pre-admission appointment may be active"
        );
        *target = Some(hold.clone());
        drop(target);
        hold
    }

    async fn wait_before_inner_get(&self, key: &str) {
        let hold = {
            let mut target = self.before_owned.lock().unwrap();
            if target.as_ref().is_some_and(|hold| hold.key == key) {
                target.take()
            } else {
                None
            }
        };
        if let Some(hold) = hold {
            hold.entered.notify_one();
            hold.release.notified().await;
        }
    }

    fn pause_for(&self, id: &IndexId) {
        *self.blocked_index.lock().unwrap() = id.index.clone();
        self.paused.store(true, Ordering::SeqCst);
    }
}

#[async_trait]
impl BlobStore for ReadGate {
    async fn put(&self, key: &str, bytes: Bytes) -> crate::Result<crate::model::ObjectRef> {
        self.inner.put(key, bytes).await
    }

    async fn get(&self, reference: &crate::model::ObjectRef) -> crate::Result<Bytes> {
        let blocked = self.paused.load(Ordering::SeqCst)
            && reference
                .key
                .contains(self.blocked_index.lock().unwrap().as_str());
        if blocked {
            self.read_count.fetch_add(1, Ordering::SeqCst);
            match self.interference {
                Interference::Deadline => std::future::pending().await,
                Interference::DependencyFailure => Err(Error::Dependency(
                    "injected checkpoint storage read failure".into(),
                )),
            }
        } else {
            self.wait_before_inner_get(&reference.key).await;
            let pressure = {
                let mut plan = self.pending_pressure.lock().unwrap();
                plan.take_if(|(key, _)| *key == reference.key)
            };
            let _held = pressure.map(|(_, permits)| {
                self.inner
                    .io_budget()
                    .pending_owner()
                    .try_acquire_many_owned(permits)
                    .unwrap()
            });
            self.inner.get(reference).await
        }
    }
    async fn prepare_put(&self, key: &str, payload: Bytes) -> crate::Result<PreparedBlob> {
        self.inner.prepare_put(key, payload).await
    }

    async fn put_prepared(&self, prepared: PreparedBlob) -> crate::Result<crate::model::ObjectRef> {
        self.inner.put_prepared(prepared).await
    }

    async fn delete(&self, id: &IndexId, reference: &crate::model::ObjectRef) -> crate::Result<()> {
        self.inner.delete(id, reference).await
    }
}

struct ManualClock(AtomicU64);
impl s3v_commit::Clock for ManualClock {
    fn now_ms(&self) -> s3v_commit::Result<u64> {
        Ok(self.0.load(Ordering::SeqCst))
    }
}

#[tokio::test]
async fn assigned_maintenance_skips_inline_work_until_worker_publishes() {
    let fixture = Fixture::new("assigned_maintenance").await;
    let metadata =
        Arc::new(ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None).unwrap());
    let blobs = Arc::new(ObjectStoreBlob::new(fixture.store.clone()));
    let id = &fixture.id;
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let writer_engine = Engine::new(metadata.clone(), blobs.clone())
        .with_delegated_maintenance([id.clone()].into_iter().collect());
    writer_engine
        .create_index(&principal, id, &schema())
        .await
        .unwrap();
    let writer = writer_engine
        .claim_writer(&principal, id, "writer")
        .await
        .unwrap();
    writer_engine
        .apply(
            &principal,
            id,
            &writer,
            "before",
            vec![Mutation::Delete { key: "a".into() }],
        )
        .await
        .unwrap();
    let inline = writer_engine
        .worker_cycle(&principal, id, "inline")
        .await
        .unwrap();
    assert!(inline.job_id.is_none());
    assert!(
        metadata
            .lifecycle_view(id)
            .await
            .unwrap()
            .current
            .manifest
            .is_none()
    );

    let worker = Engine::new(metadata, blobs).with_compaction_worker_claims(true);
    let checkpoint = worker
        .worker_tick(&principal, id, "maintenance-worker")
        .await
        .unwrap();
    assert_eq!(checkpoint.manifest.unwrap().indexed_through, 1);
    writer_engine
        .maintenance_cycle(&principal, id)
        .await
        .unwrap();
    assert!(
        worker
            .compact_if_needed(&principal, id)
            .await
            .unwrap()
            .is_some()
    );
    assert!(
        worker
            .compact_if_needed(&principal, id)
            .await
            .unwrap()
            .is_none()
    );
    let next = writer_engine
        .apply(
            &principal,
            id,
            &writer,
            "after",
            vec![Mutation::Delete { key: "a".into() }],
        )
        .await
        .unwrap();
    assert_eq!(next.last_sequence, 2);
}

#[tokio::test(start_paused = true)]
async fn cleanup_quiesce_interrupts_grace_and_drains_an_active_delete() {
    let fixture = Fixture::new("cleanup_quiesce").await;
    let clock = Arc::new(ManualClock(AtomicU64::new(1_000)));
    let metadata = Arc::new(
        ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None)
            .unwrap()
            .with_clock(clock.clone()),
    );
    let blobs = Arc::new(ObjectStoreBlob::new(fixture.store.clone()));
    let engine = Engine::new(metadata.clone(), blobs.clone());
    let id = &fixture.id;
    let principal = Principal::local(id.tenant.clone()).unwrap();
    engine
        .create_index(&principal, id, &schema())
        .await
        .unwrap();
    let writer = engine.claim_writer(&principal, id, "writer").await.unwrap();
    engine
        .apply(
            &principal,
            id,
            &writer,
            "retire-me",
            vec![Mutation::Delete { key: "a".into() }],
        )
        .await
        .unwrap();
    engine.checkpoint(&principal, id, &writer, 0).await.unwrap();
    let ticket = engine
        .compact(&principal, id, &uuid::Uuid::new_v4().to_string())
        .await
        .unwrap();
    assert_eq!(ticket.objects.len(), 1);
    let deadline = metadata
        .retirement_grace(id, &ticket.ticket_id)
        .await
        .unwrap();
    assert!(deadline > clock.0.load(Ordering::SeqCst));

    let (stop, stopped) = watch::channel(false);
    let mut draining = Box::pin(engine.drain_pending_batch(&principal, id, false, Some(&stopped)));
    assert!(futures::poll!(draining.as_mut()).is_pending());
    stop.send(true).unwrap();
    assert_eq!(
        tokio::time::timeout(Duration::from_millis(1), draining)
            .await
            .expect("quiesce must interrupt the outstanding grace wait")
            .unwrap(),
        0,
    );
    assert_eq!(
        metadata
            .retirement_ticket(id, &ticket.ticket_id)
            .await
            .unwrap(),
        ticket
    );
    assert_eq!(
        metadata
            .retirement_grace(id, &ticket.ticket_id)
            .await
            .unwrap(),
        deadline
    );
    blobs.get(&ticket.objects[0]).await.unwrap();

    clock.0.store(deadline, Ordering::SeqCst);
    let hold = fixture.store.hold_next_delete();
    let (stop, stopped) = watch::channel(false);
    let mut draining = Box::pin(engine.drain_pending_batch(&principal, id, false, Some(&stopped)));
    tokio::select! {
        _ = hold.entered.notified() => {}
        _ = draining.as_mut() => panic!("delete must block at its provider boundary"),
        _ = tokio::time::sleep(Duration::from_secs(1)) => panic!("delete did not start"),
    }
    stop.send(true).unwrap();
    assert!(futures::poll!(draining.as_mut()).is_pending());
    hold.release();
    assert_eq!(draining.await.unwrap(), 1);
    assert!(
        metadata
            .retirement_ticket(id, &ticket.ticket_id)
            .await
            .unwrap()
            .completed
    );
}

struct Composition {
    _fixture: Fixture,
    clock: Arc<ManualClock>,
    metadata: Arc<ObjectMetadata>,
    catalog: Arc<crate::catalog::ObjectCatalog>,
    engine: Arc<Engine>,
    principal: Principal,
    blocked: IndexId,
    healthy: IndexId,
    gate: Arc<ReadGate>,
    immutable_io: Option<ImmutableIoBudget>,
}

struct QuietCase {
    principal: Principal,
    id: IndexId,
    cursor: u64,
    wal: crate::model::ObjectRef,
}

fn one_uncheckpointed_wal(snapshot: &crate::model::Snapshot) -> crate::model::ObjectRef {
    assert!(snapshot.manifest.is_none());
    assert_eq!(snapshot.wal.len(), 1);
    snapshot.wal[0].object.clone()
}

async fn composition(
    interference: Option<Interference>,
    concurrency: Option<usize>,
) -> Composition {
    composition_with_reserve(interference, concurrency, false).await
}

async fn composition_with_reserve(
    interference: Option<Interference>,
    concurrency: Option<usize>,
    reserve: bool,
) -> Composition {
    let fixture = Fixture::new("maintenance_checkpoint_progress").await;
    let clock = Arc::new(ManualClock(AtomicU64::new(1_000)));
    let immutable_io = concurrency.map(|limit| {
        ImmutableIoBudget::with_checkpoint_wal_reserve(limit, reserve)
            .expect("valid test I/O capacity")
    });
    let mut metadata = ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None)
        .unwrap()
        .with_clock(clock.clone());
    if let Some(budget) = &immutable_io {
        metadata = metadata.with_shared_immutable_io_budget(budget);
    }
    let metadata = Arc::new(metadata);
    let catalog = Arc::new(fixture.catalog(metadata.clone()));
    let principal = Principal::local("tenant".into()).unwrap();
    catalog
        .create_bucket("tenant", "maintenance")
        .await
        .unwrap();
    let blocked = catalog
        .create_index("tenant", "maintenance", "a-blocked", &schema())
        .await
        .unwrap()
        .id;
    let healthy = catalog
        .create_index("tenant", "maintenance", "b-healthy", &schema())
        .await
        .unwrap()
        .id;
    let inner = if let Some(limit) = concurrency {
        let store =
            ObjectStoreBlob::with_limits(fixture.store.clone(), limit, Duration::from_secs(30))
                .unwrap()
                .with_shared_io_budget(immutable_io.as_ref().unwrap());
        assert!(metadata.shares_slot_io_budget_with_store(&store));
        store
    } else {
        ObjectStoreBlob::new(fixture.store.clone())
    };
    let gate = Arc::new(ReadGate {
        inner,
        blocked_index: std::sync::Mutex::new(blocked.index.clone()),
        interference: interference.unwrap_or(Interference::Deadline),
        paused: AtomicBool::new(interference.is_some()),
        read_count: AtomicU64::new(0),
        before_owned: std::sync::Mutex::new(None),
        pending_pressure: std::sync::Mutex::new(None),
    });
    let engine =
        Arc::new(Engine::new(metadata.clone(), gate.clone()).with_vector_only_checkpoints(true));
    for (id, request) in [(&blocked, "blocked-write"), (&healthy, "healthy-write")] {
        let writer = engine
            .claim_writer(&principal, id, "maintenance-worker")
            .await
            .unwrap();
        engine
            .apply(
                &principal,
                id,
                &writer,
                request,
                vec![Mutation::Upsert {
                    document: crate::model::Document {
                        key: "document".into(),
                        vector: vec![1.0, 0.0],
                        metadata: Default::default(),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();
    }
    Composition {
        _fixture: fixture,
        clock,
        metadata,
        catalog,
        engine,
        principal,
        blocked,
        healthy,
        gate,
        immutable_io,
    }
}

async fn quiet_case(case: &Composition) -> QuietCase {
    let principal = Principal::local("quiet-tenant".into()).unwrap();
    case.catalog
        .create_bucket(principal.tenant(), "maintenance")
        .await
        .unwrap();
    let id = case
        .catalog
        .create_index(principal.tenant(), "maintenance", "quiet-index", &schema())
        .await
        .unwrap()
        .id;
    // Use one writer owner for both the initial record and the later real
    // scheduler pass. The writer is not a whole-query or whole-pass lease.
    let writer = case
        .engine
        .claim_writer(&principal, &id, "quiet-progress-worker")
        .await
        .unwrap();
    case.engine
        .apply(
            &principal,
            &id,
            &writer,
            "quiet-fixture-write",
            vec![Mutation::Upsert {
                document: crate::model::Document {
                    key: "quiet-document".into(),
                    vector: vec![1.0, 0.0],
                    metadata: Default::default(),
                    text: None,
                },
            }],
        )
        .await
        .unwrap();
    let snapshot = case.metadata.snapshot(&id).await.unwrap();
    let wal = one_uncheckpointed_wal(&snapshot);
    QuietCase {
        principal,
        id,
        cursor: snapshot.cursor,
        wal,
    }
}

fn spawn_hot_read(
    case: &Composition,
    reference: &crate::model::ObjectRef,
) -> tokio::task::JoinHandle<crate::Result<Bytes>> {
    let gate = case.gate.clone();
    let reference = reference.clone();
    tokio::spawn(async move { gate.get(&reference).await })
}

fn stopped() -> watch::Receiver<bool> {
    watch::channel(false).1
}

fn maintenance_progress(metrics: &crate::metrics::Metrics, kind: MaintenanceKind) -> i64 {
    let text = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
    let prefix = format!(
        "s3search_maintenance_last_successful_item_unix_ms{{kind=\"{}\"}}",
        kind.label()
    );
    text.lines()
        .find(|line| line.starts_with(&prefix))
        .and_then(|line| line.rsplit_once(' '))
        .unwrap()
        .1
        .parse()
        .unwrap()
}

async fn wait_for_pending_availability(
    budget: &ImmutableIoBudget,
    expected: usize,
) -> std::result::Result<(), tokio::time::error::Elapsed> {
    tokio::time::timeout(
        Duration::from_secs(2),
        futures::future::poll_fn(|context| {
            if budget.pending_owner().available_permits() == expected {
                std::task::Poll::Ready(())
            } else {
                context.waker().wake_by_ref();
                std::task::Poll::Pending
            }
        }),
    )
    .await
}

async fn wait_for_pending_exhaustion(budget: &ImmutableIoBudget) {
    wait_for_pending_availability(budget, 0)
        .await
        .expect("maintenance must consume the last pending admission");
}

async fn quiet_io_between_bounded_hot_reads<Q>(
    case: &Composition,
    quiet: &QuietCase,
    hot: &[crate::model::ObjectRef; 2],
    phase: &'static str,
    operation: Q,
) -> Q::Output
where
    Q: Future + Send + 'static,
    Q::Output: Send + 'static,
{
    let budget = case.immutable_io.as_ref().unwrap().clone();
    assert_eq!(budget.capacity(), (1, 2));
    assert!(!budget.includes_raw_reads());
    assert_eq!(budget.active_owner().available_permits(), 1);
    assert_eq!(budget.pending_owner().available_permits(), 2);

    // The outer appointment establishes intent before the real adapter's
    // pending/active acquisition. The provider hold later proves actual
    // active ownership and a cold read of this exact immutable WAL object.
    let appointment = case.gate.hold_before_inner_get(&quiet.wal.key);
    let mut operation = tokio::spawn(operation);
    tokio::time::timeout(Duration::from_secs(2), async {
        tokio::select! {
            _ = appointment.entered.notified() => {}
            _ = &mut operation => panic!("{phase}: quiet work completed before the intended WAL")
        }
    })
    .await
    .unwrap_or_else(|_| panic!("{phase}: quiet work must reach its WAL before owned admission"));

    let first_hold = case
        ._fixture
        .store
        .hold_get_at(object_store::path::Path::from(hot[0].key.clone()), 0);
    let mut first = spawn_hot_read(case, &hot[0]);
    tokio::time::timeout(Duration::from_secs(2), async {
        tokio::select! {
            _ = first_hold.entered.notified() => {}
            result = &mut first => panic!("{phase}: first hot read ended before its provider gate: {result:?}")
        }
    })
    .await
    .unwrap_or_else(|_| panic!("{phase}: first hot read must enter its provider gate"));
    assert_eq!(budget.active_owner().available_permits(), 0);
    assert_eq!(budget.pending_owner().available_permits(), 1);

    // While the first hot read owns the only active permit, allow precisely
    // the already-observed quiet WAL operation to consume pending capacity.
    let quiet_hold = case
        ._fixture
        .store
        .hold_get_at(object_store::path::Path::from(quiet.wal.key.clone()), 0);
    appointment.release.notify_one();
    wait_for_pending_exhaustion(&budget).await;
    assert!(
        !operation.is_finished(),
        "{phase}: quiet work must be waiting for active ownership"
    );
    assert_eq!(budget.active_owner().available_permits(), 0);

    let calls_before_rejection = case._fixture.store.stats().get_calls;
    let overflow = case.gate.get(&hot[1]).await.unwrap_err();
    assert!(
        matches!(
            overflow,
            Error::Capacity(message) if message == "storage pending operation limit"
        ),
        "{phase}: another hot read must preserve typed pending-capacity rejection"
    );
    assert_eq!(
        case._fixture.store.stats().get_calls,
        calls_before_rejection,
        "{phase}: rejected work must not perform another provider GET"
    );

    first_hold.release();
    tokio::time::timeout(Duration::from_secs(2), first)
        .await
        .unwrap_or_else(|_| panic!("{phase}: first hot read must finish"))
        .unwrap()
        .unwrap();
    tokio::time::timeout(Duration::from_secs(2), async {
        tokio::select! {
            _ = quiet_hold.entered.notified() => {}
            _ = &mut operation => panic!("{phase}: quiet work completed without its exact provider entry")
        }
    })
    .await
    .unwrap_or_else(|_| panic!("{phase}: quiet WAL must enter its provider hold after active release"));
    assert_eq!(budget.active_owner().available_permits(), 0);
    assert_eq!(budget.pending_owner().available_permits(), 1);

    // Offer the next hot read while quiet owns active capacity inside its
    // provider hold. It must also have exact, bounded physical progress.
    let second_hold = case
        ._fixture
        .store
        .hold_get_at(object_store::path::Path::from(hot[1].key.clone()), 0);
    let mut second = spawn_hot_read(case, &hot[1]);
    wait_for_pending_exhaustion(&budget).await;
    assert_eq!(budget.active_owner().available_permits(), 0);
    assert!(
        !second.is_finished(),
        "{phase}: next hot read must still wait"
    );

    quiet_hold.release();
    tokio::time::timeout(Duration::from_secs(2), async {
        tokio::select! {
            _ = second_hold.entered.notified() => {}
            result = &mut second => panic!("{phase}: next hot read ended before its provider gate: {result:?}")
        }
    })
    .await
    .unwrap_or_else(|_| panic!("{phase}: next hot read must enter its actual provider gate"));
    second_hold.release();

    // Later Root pin/finish work may itself need storage. Do not hold an
    // outer I/O permit across it; release ownership and join all real tasks.
    let quiet_result = tokio::time::timeout(Duration::from_secs(2), operation)
        .await
        .unwrap_or_else(|_| panic!("{phase}: quiet operation must complete"))
        .unwrap();
    tokio::time::timeout(Duration::from_secs(2), second)
        .await
        .unwrap_or_else(|_| panic!("{phase}: later hot operation must complete"))
        .unwrap()
        .unwrap();
    assert_eq!(budget.active_owner().available_permits(), 1);
    assert_eq!(budget.pending_owner().available_permits(), 2);
    quiet_result
}

struct CompletionMetadata {
    inner: Arc<ObjectMetadata>,
    blocked: std::sync::Mutex<Option<(IndexId, Interference)>>,
    create_hook: std::sync::Mutex<
        Option<(
            tokio::sync::oneshot::Sender<IndexId>,
            tokio::sync::oneshot::Receiver<()>,
        )>,
    >,
}
impl CompletionMetadata {
    fn block(&self, id: IndexId, interference: Interference) {
        *self.blocked.lock().unwrap() = Some((id, interference));
    }
    fn clear(&self) {
        *self.blocked.lock().unwrap() = None;
    }
}
fn test_metadata_error(error: Error) -> s3v_catalog::MetadataError {
    match error {
        Error::NotFound => Box::new(s3v_catalog::CatalogError::NotFound),
        Error::Invalid(message) => Box::new(s3v_catalog::CatalogError::Invalid(message)),
        other => Box::new(other),
    }
}
#[async_trait]
impl s3v_catalog::CatalogMetadata for CompletionMetadata {
    async fn create_index(
        &self,
        id: &IndexId,
        schema: &crate::model::IndexSchema,
    ) -> std::result::Result<(), s3v_catalog::MetadataError> {
        let hook = self.create_hook.lock().unwrap().take();
        if let Some((entered, release)) = hook {
            let _ = entered.send(id.clone());
            let _ = release.await;
        }
        Metadata::create_index(self.inner.as_ref(), id, schema)
            .await
            .map_err(test_metadata_error)
    }
    async fn retire_resource(
        &self,
        id: &IndexId,
    ) -> std::result::Result<crate::model::ResourceRetirement, s3v_catalog::MetadataError> {
        Metadata::retire_resource(self.inner.as_ref(), id)
            .await
            .map_err(test_metadata_error)
    }
    async fn retired_lifecycle_view(
        &self,
        id: &IndexId,
    ) -> std::result::Result<crate::model::LifecycleView, s3v_catalog::MetadataError> {
        let blocked = self
            .blocked
            .lock()
            .unwrap()
            .as_ref()
            .filter(|(blocked, _)| blocked == id)
            .map(|(_, interference)| *interference);
        match blocked {
            Some(Interference::Deadline) => std::future::pending().await,
            Some(Interference::DependencyFailure) => Err(Box::new(Error::Dependency(
                "injected retirement completion read failure".into(),
            ))
                as s3v_catalog::MetadataError),
            None => Metadata::retired_lifecycle_view(self.inner.as_ref(), id)
                .await
                .map_err(test_metadata_error),
        }
    }
    async fn fence_rebalance_epoch(
        &self,
        id: &IndexId,
        owner: &str,
        fence_epoch: u64,
    ) -> std::result::Result<(), s3v_catalog::MetadataError> {
        Metadata::fence_rebalance_epoch(self.inner.as_ref(), id, owner, fence_epoch)
            .await
            .map(|_| ())
            .map_err(test_metadata_error)
    }
}

struct RetirementComposition {
    _fixture: Fixture,
    clock: Arc<ManualClock>,
    engine: Engine,
    catalog: Arc<dyn Catalog>,
    principal: Principal,
    records: Vec<crate::catalog::IndexRecord>,
    completions: Arc<CompletionMetadata>,
    gate: Arc<ReadGate>,
}
async fn retirement_case(
    count: usize,
    worker_blocked: Option<(usize, Interference)>,
) -> RetirementComposition {
    let fixture = Fixture::new("maintenance_retirement_progress").await;
    let clock = Arc::new(ManualClock(AtomicU64::new(1_000)));
    let metadata = Arc::new(
        ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None)
            .unwrap()
            .with_clock(clock.clone())
            .with_checkpoint_retention_store(Arc::new(ObjectStoreBlob::new(fixture.store.clone()))),
    );
    let completions = Arc::new(CompletionMetadata {
        inner: metadata.clone(),
        blocked: std::sync::Mutex::new(None),
        create_hook: std::sync::Mutex::new(None),
    });
    let catalog = Arc::new(
        s3v_catalog::ObjectCatalog::new(
            fixture.store.clone(),
            &fixture.namespace,
            None,
            completions.clone(),
        )
        .unwrap()
        .with_clock(clock.clone()),
    );
    let principal = Principal::local("tenant".into()).unwrap();
    catalog
        .create_bucket("tenant", "maintenance")
        .await
        .unwrap();
    let mut records = Vec::new();
    for number in 0..count {
        let record = catalog
            .create_index(
                "tenant",
                "maintenance",
                &format!("retired-{number:03}"),
                &schema(),
            )
            .await
            .unwrap();
        records.push(record);
    }
    records.sort_by(|left, right| left.id.index.cmp(&right.id.index));
    let gate = Arc::new(ReadGate {
        inner: ObjectStoreBlob::new(fixture.store.clone()),
        blocked_index: std::sync::Mutex::new(
            worker_blocked
                .map(|(index, _)| records[index].id.index.clone())
                .unwrap_or_else(|| "not-an-index-id".into()),
        ),
        interference: worker_blocked
            .map(|(_, interference)| interference)
            .unwrap_or(Interference::DependencyFailure),
        paused: AtomicBool::new(false),
        read_count: AtomicU64::new(0),
        before_owned: std::sync::Mutex::new(None),
        pending_pressure: std::sync::Mutex::new(None),
    });
    let engine = Engine::new(metadata, gate.clone()).with_vector_only_checkpoints(true);
    if worker_blocked.is_some() {
        // A real retained checkpoint makes closed-retirement planning read
        // immutable objects through the gate. Empty indexes return early.
        for record in &records {
            let writer = engine
                .claim_writer(&principal, &record.id, "maintenance-retirement-writer")
                .await
                .unwrap();
            engine
                .apply(
                    &principal,
                    &record.id,
                    &writer,
                    &format!("retirement-write-{}", record.name),
                    vec![Mutation::Upsert {
                        document: crate::model::Document {
                            key: "document".into(),
                            vector: vec![1.0, 0.0],
                            metadata: Default::default(),
                            text: None,
                        },
                    }],
                )
                .await
                .unwrap();
            let tick = engine
                .open_worker_cycle(
                    &principal,
                    &record.id,
                    "maintenance-retirement-writer",
                    Some(CheckpointCadence {
                        min_batches: 1,
                        flush: false,
                    }),
                )
                .await
                .unwrap()
                .unwrap();
            assert_eq!(tick.manifest.unwrap().indexed_through, 1);
        }
    }
    for record in &records {
        catalog
            .guarded_delete_index("tenant", "maintenance", &record.name, &record.id)
            .await
            .unwrap();
    }
    gate.paused.store(true, Ordering::SeqCst);
    RetirementComposition {
        _fixture: fixture,
        clock,
        engine,
        catalog,
        principal,
        records,
        completions,
        gate,
    }
}

fn retirement_budget(items: usize) -> MaintenanceBudget {
    MaintenanceBudget {
        items,
        catalog_pages: 8,
        item_timeout: Duration::from_millis(50),
        pass_timeout: Duration::from_secs(5),
    }
}
async fn run_retirement(scheduler: &mut MaintenanceScheduler, composition: &RetirementComposition) {
    tokio::time::timeout(
        Duration::from_secs(5),
        scheduler.maintain_retired(
            &composition.engine,
            composition.catalog.as_ref(),
            &composition.principal,
            &stopped(),
        ),
    )
    .await
    .expect("retirement pass remains bounded")
    .expect("catalog enumeration stays available");
}
async fn advance_retirement_grace(composition: &RetirementComposition) {
    for record in &composition.records {
        let view =
            Metadata::retired_lifecycle_view(composition.completions.inner.as_ref(), &record.id)
                .await
                .unwrap();
        for ticket in view.pending_tickets {
            let deadline = composition
                .completions
                .inner
                .retirement_grace(&record.id, &ticket.ticket_id)
                .await
                .unwrap();
            composition.clock.0.fetch_max(deadline, Ordering::SeqCst);
        }
    }
}
async fn retired_ids(catalog: &dyn Catalog) -> Vec<String> {
    let page = catalog
        .list_retired_indexes("tenant", ListRequest::default())
        .await
        .unwrap();
    assert!(page.next_token.is_none());
    page.items
        .into_iter()
        .map(|record| record.id.index)
        .collect()
}

#[tokio::test(start_paused = true)]
async fn retirement_completion_is_not_starved_by_a_full_work_budget() {
    let composition = retirement_case(1, None).await;
    let mut scheduler = MaintenanceScheduler {
        budget: retirement_budget(1),
        ..MaintenanceScheduler::default()
    };
    for _ in 0..3 {
        run_retirement(&mut scheduler, &composition).await;
    }
    assert!(
        retired_ids(composition.catalog.as_ref()).await.is_empty(),
        "the catalog completion must not be deferred until after the next full scan"
    );
}

#[tokio::test(start_paused = true)]
async fn retirement_completion_failure_does_not_block_an_independent_resource() {
    for interference in [Interference::Deadline, Interference::DependencyFailure] {
        let composition = retirement_case(2, None).await;
        composition
            .completions
            .block(composition.records[0].id.clone(), interference);
        let mut scheduler = MaintenanceScheduler {
            budget: retirement_budget(3),
            ..MaintenanceScheduler::default()
        };
        run_retirement(&mut scheduler, &composition).await;
        assert_eq!(
            retired_ids(composition.catalog.as_ref()).await,
            vec![composition.records[0].id.index.clone()]
        );
        composition.completions.clear();
        for _ in 0..3 {
            run_retirement(&mut scheduler, &composition).await;
        }
        assert!(retired_ids(composition.catalog.as_ref()).await.is_empty());
    }
}

#[tokio::test(start_paused = true)]
async fn retirement_worker_fault_does_not_block_an_independent_resource() {
    for interference in [Interference::Deadline, Interference::DependencyFailure] {
        let composition = retirement_case(2, Some((0, interference))).await;
        let mut scheduler = MaintenanceScheduler {
            budget: retirement_budget(3),
            ..MaintenanceScheduler::default()
        };
        run_retirement(&mut scheduler, &composition).await;
        assert_eq!(composition.gate.read_count.load(Ordering::SeqCst), 1);
        for _ in 0..3 {
            advance_retirement_grace(&composition).await;
            run_retirement(&mut scheduler, &composition).await;
        }
        assert_eq!(
            retired_ids(composition.catalog.as_ref()).await,
            vec![composition.records[0].id.index.clone()]
        );
        assert!(composition.gate.read_count.load(Ordering::SeqCst) > 0);
        composition.gate.paused.store(false, Ordering::SeqCst);
        for _ in 0..3 {
            advance_retirement_grace(&composition).await;
            run_retirement(&mut scheduler, &composition).await;
        }
        assert!(retired_ids(composition.catalog.as_ref()).await.is_empty());
    }
}

#[tokio::test(start_paused = true)]
async fn maintenance_closes_and_drains_late_activated_aborted_secondary_shard() {
    let fixture = Fixture::new("maintenance_late_activated_orphan").await;
    let clock = Arc::new(ManualClock(AtomicU64::new(1_000)));
    let blobs = Arc::new(ObjectStoreBlob::new(fixture.store.clone()));
    let metadata = Arc::new(
        ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None)
            .unwrap()
            .with_clock(clock.clone())
            .with_checkpoint_retention_store(blobs.clone()),
    );
    let completions_a = Arc::new(CompletionMetadata {
        inner: metadata.clone(),
        blocked: std::sync::Mutex::new(None),
        create_hook: std::sync::Mutex::new(None),
    });
    let completions_b = Arc::new(CompletionMetadata {
        inner: metadata.clone(),
        blocked: std::sync::Mutex::new(None),
        create_hook: std::sync::Mutex::new(None),
    });
    let catalog_a = Arc::new(
        s3v_catalog::ObjectCatalog::new(
            fixture.store.clone(),
            &fixture.namespace,
            None,
            completions_a.clone(),
        )
        .unwrap()
        .with_clock(clock.clone())
        .with_bucket_pool((0..8).map(|i| format!("pool-{i}")).collect()),
    );
    let catalog_b = Arc::new(
        s3v_catalog::ObjectCatalog::new(
            fixture.store.clone(),
            &fixture.namespace,
            None,
            completions_b,
        )
        .unwrap()
        .with_clock(clock)
        .with_bucket_pool((0..8).map(|i| format!("pool-{i}")).collect()),
    );
    let engine = Engine::new(metadata.clone(), blobs);
    let principal = Principal::local("tenant".into()).unwrap();
    catalog_a
        .create_bucket("tenant", "maintenance")
        .await
        .unwrap();
    let index_schema = schema();
    let v1 = catalog_a
        .create_sharded_index_with_virtual_partitions(
            "tenant",
            "maintenance",
            "idx",
            &index_schema,
            Vec::new(),
            2,
            8,
            s3v_format::ShardRouting::KeyHash,
        )
        .await
        .unwrap();
    let plan = v1
        .virtual_partition_map
        .as_ref()
        .unwrap()
        .plan_expand(4)
        .unwrap();

    // Pause delayed shard activation right before physical creation.
    let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
    let (release_tx, release_rx) = tokio::sync::oneshot::channel();
    *completions_a.create_hook.lock().unwrap() = Some((entered_tx, release_rx));
    let prepare_task = tokio::spawn({
        let catalog_a = Arc::clone(&catalog_a);
        async move {
            catalog_a
                .prepare_index_rebalance("tenant", "maintenance", "idx", 1, "tok-maint", &plan)
                .await
        }
    });
    let orphan = tokio::time::timeout(Duration::from_secs(5), entered_rx)
        .await
        .expect("create_index hook timed out")
        .unwrap();

    // Abort establishes durable tombstones + secondary receipts; maintenance drains receipts to empty
    // BEFORE delayed create_index resumes.
    catalog_b
        .abort_index_rebalance("tenant", "maintenance", "idx", 1, "tok-maint", None)
        .await
        .unwrap();
    let mut scheduler = MaintenanceScheduler {
        budget: retirement_budget(8),
        ..MaintenanceScheduler::default()
    };
    let mut retired_before = retired_ids(catalog_b.as_ref()).await;
    retired_before.sort();
    assert!(retired_before.contains(&orphan.index));

    for _ in 0..4 {
        scheduler
            .maintain_retired(&engine, catalog_b.as_ref(), &principal, &stopped())
            .await
            .unwrap();
    }
    assert!(
        retired_ids(catalog_b.as_ref()).await.is_empty(),
        "maintenance must clear drained secondary shard retirement receipts"
    );

    // Delayed activation resumes after maintenance finished: tombstone blocks activation permanently.
    let _ = release_tx.send(());
    let err = prepare_task.await.unwrap().unwrap_err();
    assert!(matches!(err, s3v_catalog::CatalogError::Conflict));
    assert!(
        Metadata::retired_lifecycle_view(metadata.as_ref(), &orphan)
            .await
            .is_ok(),
        "closed tombstone must block late-activated aborted secondary shard after maintenance"
    );
    assert!(matches!(
        Metadata::claim_writer(metadata.as_ref(), &orphan, "late-writer").await,
        Err(Error::NotFound)
    ));
    assert!(matches!(
        Metadata::create_index(metadata.as_ref(), &orphan, &index_schema).await,
        Err(Error::NotFound)
    ));
}

#[tokio::test(start_paused = true)]
async fn slow_index_does_not_stop_an_independent_checkpoint() {
    for interference in [Interference::Deadline, Interference::DependencyFailure] {
        let case = composition(Some(interference), None).await;
        let foreground_active = Arc::new(AtomicBool::new(true));
        let foreground_count = Arc::new(AtomicU64::new(0));
        let (started, foreground_started) = tokio::sync::oneshot::channel();
        let foreground = tokio::spawn({
            let active = foreground_active.clone();
            let count = foreground_count.clone();
            let engine = case.engine.clone();
            let principal = case.principal.clone();
            let id = case.healthy.clone();
            async move {
                started.send(()).unwrap();
                while active.load(Ordering::SeqCst) {
                    let result = engine
                        .search(&principal, &id, &[1.0, 0.0], 1, None)
                        .await
                        .unwrap();
                    assert_eq!(result.hits.len(), 1);
                    count.fetch_add(1, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            }
        });
        foreground_started.await.unwrap();
        let mut scheduler = MaintenanceScheduler {
            budget: MaintenanceBudget {
                items: 4,
                catalog_pages: 8,
                item_timeout: Duration::from_millis(50),
                pass_timeout: Duration::from_secs(5),
            },
            ..MaintenanceScheduler::default()
        };
        tokio::time::timeout(
            Duration::from_secs(5),
            scheduler.maintain_active(
                &case.engine,
                case.catalog.as_ref(),
                &case.principal,
                ActiveWork::Index {
                    writer_owner: "maintenance-worker",
                    cadence: CheckpointCadence {
                        min_batches: 1,
                        flush: false,
                    },
                },
                &stopped(),
            ),
        )
        .await
        .expect("bounded maintenance must finish")
        .expect("the independent checkpoint must publish");
        foreground_active.store(false, Ordering::SeqCst);
        tokio::time::timeout(Duration::from_secs(5), foreground)
            .await
            .expect("foreground must be cancellable")
            .unwrap();
        assert!(foreground_count.load(Ordering::SeqCst) > 0);
        assert_eq!(case.gate.read_count.load(Ordering::SeqCst), 1);

        let healthy = case.metadata.snapshot(&case.healthy).await.unwrap();
        assert_eq!(
            healthy
                .manifest
                .expect("healthy publication")
                .indexed_through,
            1
        );
        let blocked = case.metadata.lifecycle_view(&case.blocked).await.unwrap();
        assert!(blocked.current.manifest.is_none());
        match interference {
            Interference::Deadline => assert_eq!(
                blocked.jobs[0].record.phase,
                crate::model::JobPhase::Running
            ),
            Interference::DependencyFailure => {
                assert_eq!(blocked.jobs[0].record.phase, crate::model::JobPhase::Failed)
            }
        }

        case.gate.paused.store(false, Ordering::SeqCst);
        // Expire the interrupted job's claim without advancing real time.
        // The next passes may wrap before revisiting the earlier index.
        case.clock.0.fetch_add(121_000, Ordering::SeqCst);
        for _ in 0..3 {
            tokio::time::timeout(
                Duration::from_secs(5),
                scheduler.maintain_active(
                    &case.engine,
                    case.catalog.as_ref(),
                    &case.principal,
                    ActiveWork::Index {
                        writer_owner: "maintenance-worker",
                        cadence: CheckpointCadence {
                            min_batches: 1,
                            flush: false,
                        },
                    },
                    &stopped(),
                ),
            )
            .await
            .expect("retry remains bounded")
            .expect("retry reaches the restored index");
        }
        let retried = case.metadata.snapshot(&case.blocked).await.unwrap();
        assert_eq!(
            retried
                .manifest
                .expect("released index publishes")
                .indexed_through,
            1
        );
    }
}

#[tokio::test]
async fn item_progress_is_visible_while_a_later_item_blocks_the_pass() {
    let case = composition(None, None).await;
    // The preceding index can finish, while this later immutable WAL read
    // enters the real provider gate and leaves the overall pass in flight.
    case.gate.pause_for(&case.healthy);
    let metrics = case.engine.metrics();
    assert_eq!(maintenance_progress(&metrics, MaintenanceKind::Indexing), 0);
    let engine = case.engine.clone();
    let catalog = case.catalog.clone();
    let principal = case.principal.clone();
    let pass = tokio::spawn(async move {
        MaintenanceScheduler {
            budget: MaintenanceBudget {
                items: 4,
                catalog_pages: 8,
                item_timeout: Duration::from_secs(5),
                pass_timeout: Duration::from_secs(20),
            },
            ..MaintenanceScheduler::default()
        }
        .maintain_active(
            &engine,
            catalog.as_ref(),
            &principal,
            ActiveWork::Index {
                writer_owner: "maintenance-worker",
                cadence: CheckpointCadence {
                    min_batches: 1,
                    flush: false,
                },
            },
            &stopped(),
        )
        .await
    });

    let observed = tokio::time::timeout(Duration::from_secs(2), async {
        futures::future::poll_fn(|context| {
            let timestamp = maintenance_progress(&metrics, MaintenanceKind::Indexing);
            if timestamp > 0 {
                std::task::Poll::Ready(timestamp)
            } else {
                context.waker().wake_by_ref();
                std::task::Poll::Pending
            }
        })
        .await
    })
    .await
    .expect("item progress must arrive before the blocked item deadline");
    tokio::time::timeout(Duration::from_secs(2), async {
        futures::future::poll_fn(|context| {
            if case.gate.read_count.load(Ordering::SeqCst) == 0 {
                context.waker().wake_by_ref();
                std::task::Poll::Pending
            } else {
                std::task::Poll::Ready(())
            }
        })
        .await
    })
    .await
    .expect("the later item must actually enter the provider gate");
    assert!(
        !pass.is_finished(),
        "the later item must still hold the pass"
    );

    // This does not claim provider cancellation. The later item's own
    // five-second deadline must still expire before pass observation.
    case.gate.paused.store(false, Ordering::SeqCst);
    tokio::time::timeout(Duration::from_secs(10), pass)
        .await
        .expect("the bounded maintenance pass must finish")
        .unwrap()
        .unwrap();
    assert_eq!(
        maintenance_progress(&case.engine.metrics(), MaintenanceKind::Indexing),
        observed,
        "a later timeout and pass-end reporting must not overwrite item progress"
    );
    let text = String::from_utf8(case.engine.metrics().encode_for_test().unwrap()).unwrap();
    assert!(text.contains(
        "s3search_maintenance_item_observations_total{kind=\"indexing\",outcome=\"succeeded\"} 1\n"
    ));
    assert!(text.contains(
        "s3search_maintenance_item_observations_total{kind=\"indexing\",outcome=\"timeout\"} 1\n"
    ));
}

#[tokio::test(start_paused = true)]
async fn query_and_checkpoint_progress_under_shared_io_contention() {
    let case = composition(None, Some(1)).await;
    let budget = case.immutable_io.as_ref().unwrap().clone();
    assert_eq!(budget.active_owner().available_permits(), 1);
    assert_eq!(budget.pending_owner().available_permits(), 2);
    let scheduler = MaintenanceScheduler {
        budget: MaintenanceBudget {
            items: 2,
            catalog_pages: 32,
            item_timeout: Duration::from_secs(5),
            pass_timeout: Duration::from_secs(30),
        },
        ..MaintenanceScheduler::default()
    };

    for round in 1..=3_u64 {
        let writer = case
            .engine
            .claim_writer(&case.principal, &case.healthy, "maintenance-worker")
            .await
            .unwrap();
        case.engine
            .apply(
                &case.principal,
                &case.healthy,
                &writer,
                &format!("healthy-shared-io-{round}"),
                vec![Mutation::Upsert {
                    document: crate::model::Document {
                        key: format!("document-{round}"),
                        vector: vec![1.0, 0.0],
                        metadata: Default::default(),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();
        let snapshot = case.metadata.snapshot(&case.healthy).await.unwrap();
        let expected_frontier = snapshot.cursor;
        let fresh_wal = snapshot.wal.last().unwrap().object.clone();
        let held = case
            ._fixture
            .store
            .hold_get_at(object_store::path::Path::from(fresh_wal.key), 0);

        let query_engine = case.engine.clone();
        let query_principal = case.principal.clone();
        let query_id = case.healthy.clone();
        let query = tokio::spawn(async move {
            let started = Instant::now();
            let result = query_engine
                .search(&query_principal, &query_id, &[1.0, 0.0], 1, None)
                .await;
            (started.elapsed(), result)
        });
        tokio::time::timeout(Duration::from_secs(2), held.entered.notified())
            .await
            .expect("query must reach the budgeted provider gate");
        assert_eq!(budget.active_owner().available_permits(), 0);
        assert_eq!(budget.pending_owner().available_permits(), 1);

        let mut maintenance = Box::pin(async {
            let started = Instant::now();
            let result = scheduler
                .bounded(
                    started + scheduler.budget.pass_timeout,
                    case.engine.open_worker_cycle(
                        &case.principal,
                        &case.healthy,
                        "maintenance-worker",
                        Some(CheckpointCadence {
                            min_batches: 1,
                            flush: false,
                        }),
                    ),
                )
                .await;
            (started.elapsed(), result)
        });
        assert!(
            futures::poll!(&mut maintenance).is_pending(),
            "wave {round}: maintenance must wait for the query's active permit"
        );
        wait_for_pending_exhaustion(&budget).await;

        let overflow = case.metadata.snapshot(&case.blocked).await.unwrap_err();
        assert!(
            matches!(
                overflow,
                Error::Capacity(message) if message == "storage pending operation limit"
            ),
            "another Root read must retain pending-capacity identity"
        );
        assert_eq!(budget.active_owner().available_permits(), 0);
        assert_eq!(budget.pending_owner().available_permits(), 0);

        held.release();
        let (query_outcome, maintenance_outcome) = tokio::time::timeout(
            Duration::from_secs(2),
            futures::future::join(query, maintenance),
        )
        .await
        .unwrap_or_else(|_| panic!("wave {round} must make bounded progress"));
        let (query_elapsed, query_result) = query_outcome.unwrap();
        assert_eq!(query_result.unwrap().hits.len(), 1);
        let (maintenance_elapsed, maintenance_result) = maintenance_outcome;
        let tick = maintenance_result
            .expect("bounded checkpoint deadline")
            .expect("checkpoint worker succeeds")
            .expect("healthy index is open");
        assert_eq!(
            tick.manifest
                .expect("checkpoint result publication")
                .indexed_through,
            expected_frontier
        );
        assert!(query_elapsed < Duration::from_secs(30));
        assert!(maintenance_elapsed < Duration::from_secs(30));

        let healthy = case.metadata.snapshot(&case.healthy).await.unwrap();
        assert_eq!(
            healthy
                .manifest
                .expect("healthy checkpoint publication")
                .indexed_through,
            expected_frontier
        );
        let blocked = case.metadata.snapshot(&case.blocked).await.unwrap();
        assert!(blocked.manifest.is_none());
        assert_eq!(budget.active_owner().available_permits(), 1);
        assert_eq!(budget.pending_owner().available_permits(), 2);
    }
}

#[tokio::test(start_paused = true)]
async fn quiet_query_progresses_after_hot_waiters_cancel_and_expire() {
    let case = composition(None, Some(1)).await;
    let quiet = quiet_case(&case).await;
    let hot = [
        one_uncheckpointed_wal(&case.metadata.snapshot(&case.blocked).await.unwrap()),
        one_uncheckpointed_wal(&case.metadata.snapshot(&case.healthy).await.unwrap()),
    ];
    let budget = case.immutable_io.as_ref().unwrap().clone();
    assert_eq!(budget.capacity(), (1, 2));
    assert!(!budget.includes_raw_reads());
    assert_eq!(budget.active_owner().available_permits(), 1);
    assert_eq!(budget.pending_owner().available_permits(), 2);

    // Keep the real quiet query immediately before its owned WAL read while
    // two different local hot-waiter outcomes restore pending admission.
    let appointment = case.gate.hold_before_inner_get(&quiet.wal.key);
    let engine = case.engine.clone();
    let principal = quiet.principal.clone();
    let id = quiet.id.clone();
    let mut operation =
        tokio::spawn(async move { engine.search(&principal, &id, &[1.0, 0.0], 1, None).await });
    tokio::time::timeout(Duration::from_secs(2), async {
        tokio::select! {
            _ = appointment.entered.notified() => {}
            _ = &mut operation => panic!("quiet query completed before its intended WAL")
        }
    })
    .await
    .expect("quiet query must reach its WAL before owned admission");

    let first_hold = case
        ._fixture
        .store
        .hold_get_at(object_store::path::Path::from(hot[0].key.clone()), 0);
    let mut first = spawn_hot_read(&case, &hot[0]);
    tokio::time::timeout(Duration::from_secs(2), async {
        tokio::select! {
            _ = first_hold.entered.notified() => {}
            result = &mut first => panic!("hot provider holder ended before its gate: {result:?}")
        }
    })
    .await
    .expect("the hot provider holder must enter its exact gate");
    assert_eq!(budget.active_owner().available_permits(), 0);
    assert_eq!(budget.pending_owner().available_permits(), 1);
    let reads_before_waiters = case._fixture.store.stats().get_calls;

    // The hot waiter shares the sole remaining pending admission. Aborting
    // the task is local cancellation; await actual task destruction before
    // checking its guard releases rather than assuming abort has drained it.
    let cancelled = spawn_hot_read(&case, &hot[1]);
    wait_for_pending_exhaustion(&budget).await;
    assert_eq!(budget.active_owner().available_permits(), 0);
    assert!(!cancelled.is_finished());
    cancelled.abort();
    let cancellation = cancelled.await.unwrap_err();
    assert!(cancellation.is_cancelled());
    assert_eq!(budget.pending_owner().available_permits(), 1);
    assert_eq!(
        case._fixture.store.stats().get_calls,
        reads_before_waiters,
        "the cancelled hot waiter must not reach a provider"
    );

    // A separate adapter supplies its own short deadline while sharing the
    // same owner. Advancing only that deadline cannot expire the later quiet
    // query's ordinary 30-second immutable-read deadline or its pending work.
    let short_deadline =
        ObjectStoreBlob::with_limits(case._fixture.store.clone(), 1, Duration::from_secs(1))
            .unwrap()
            .with_shared_io_budget(&budget);
    assert!(short_deadline.shares_io_budget(&budget));
    let reference = hot[1].clone();
    let expiring = tokio::spawn(async move { short_deadline.get(&reference).await });
    wait_for_pending_exhaustion(&budget).await;
    assert!(!expiring.is_finished());
    tokio::time::advance(Duration::from_secs(1)).await;
    let error = tokio::time::timeout(Duration::from_secs(2), expiring)
        .await
        .expect("short-lived hot waiter must observe its deadline")
        .unwrap()
        .unwrap_err();
    assert!(matches!(
        error,
        Error::Capacity(message) if message == "object read admission exhausted"
    ));
    assert_eq!(budget.active_owner().available_permits(), 0);
    assert_eq!(budget.pending_owner().available_permits(), 1);
    assert_eq!(
        case._fixture.store.stats().get_calls,
        reads_before_waiters,
        "the expired hot waiter must not reach a provider"
    );

    // Quiet is now the only waiter that can consume pending admission. The
    // direct pending-to-active path plus no provider entry distinguishes
    // actual active waiting from merely observing whole-process capacity.
    let quiet_hold = case
        ._fixture
        .store
        .hold_get_at(object_store::path::Path::from(quiet.wal.key.clone()), 0);
    appointment.release.notify_one();
    wait_for_pending_exhaustion(&budget).await;
    assert_eq!(budget.active_owner().available_permits(), 0);
    assert!(!operation.is_finished());
    assert_eq!(case._fixture.store.stats().get_calls, reads_before_waiters);

    // Once the provider-held hot read releases active ownership, this exact
    // quiet WAL must enter the provider before its later Root work completes.
    first_hold.release();
    tokio::time::timeout(Duration::from_secs(2), async {
        tokio::select! {
            _ = quiet_hold.entered.notified() => {}
            _ = &mut operation => panic!("quiet query completed without its exact provider entry")
        }
    })
    .await
    .expect("quiet WAL must enter its provider after the hot owner releases");
    assert_eq!(budget.active_owner().available_permits(), 0);
    assert_eq!(budget.pending_owner().available_permits(), 1);
    tokio::time::timeout(Duration::from_secs(2), first)
        .await
        .expect("the first hot read must finish")
        .unwrap()
        .unwrap();
    quiet_hold.release();

    let result = tokio::time::timeout(Duration::from_secs(2), operation)
        .await
        .expect("the quiet query must finish after its provider release")
        .unwrap()
        .unwrap();
    assert_eq!(result.cursor, quiet.cursor);
    assert_eq!(result.hits.len(), 1);
    assert_eq!(result.hits[0].key.as_str(), "quiet-document");
    assert_eq!(budget.active_owner().available_permits(), 1);
    assert_eq!(budget.pending_owner().available_permits(), 2);
}

#[tokio::test(start_paused = true)]
async fn quiet_query_progresses_while_hot_waiters_cancel_and_expire() {
    let case = composition(None, Some(2)).await;
    let quiet = quiet_case(&case).await;
    let hot = [
        one_uncheckpointed_wal(&case.metadata.snapshot(&case.blocked).await.unwrap()),
        one_uncheckpointed_wal(&case.metadata.snapshot(&case.healthy).await.unwrap()),
    ];
    let budget = case.immutable_io.as_ref().unwrap().clone();
    assert_eq!(budget.capacity(), (2, 4));
    assert!(!budget.includes_raw_reads());
    assert_eq!(budget.active_owner().available_permits(), 2);
    assert_eq!(budget.pending_owner().available_permits(), 4);
    assert!(
        case.metadata
            .shares_slot_io_budget_with_store(&case.gate.inner)
    );

    // Preserve quiet's real WAL appointment while two hot providers own
    // active capacity. Each provider hold can be installed only after the
    // preceding exact path has entered and removed TestStore's registration.
    let appointment = case.gate.hold_before_inner_get(&quiet.wal.key);
    let engine = case.engine.clone();
    let principal = quiet.principal.clone();
    let id = quiet.id.clone();
    let mut operation =
        tokio::spawn(async move { engine.search(&principal, &id, &[1.0, 0.0], 1, None).await });
    tokio::time::timeout(Duration::from_secs(2), async {
        tokio::select! {
            _ = appointment.entered.notified() => {}
            _ = &mut operation => panic!("quiet query completed before its intended WAL")
        }
    })
    .await
    .expect("quiet query must reach its WAL before owned admission");
    let mut holders = Vec::with_capacity(2);
    for (ordinal, reference) in hot.iter().enumerate() {
        let hold = case
            ._fixture
            .store
            .hold_get_at(object_store::path::Path::from(reference.key.clone()), 0);
        let mut holder = spawn_hot_read(&case, reference);
        tokio::time::timeout(Duration::from_secs(2), async {
            tokio::select! {
                _ = hold.entered.notified() => {}
                result = &mut holder => panic!("hot provider holder {ordinal} ended before its gate: {result:?}")
            }
        })
        .await
        .expect("the exact hot WAL must enter its provider hold");
        assert_eq!(budget.active_owner().available_permits(), 1 - ordinal);
        assert_eq!(budget.pending_owner().available_permits(), 3 - ordinal);
        holders.push((hold, holder));
    }
    let mut holders = holders.into_iter();
    let (first_hold, first) = holders.next().unwrap();
    let (second_hold, second) = holders.next().unwrap();
    let quiet_hold = case
        ._fixture
        .store
        .hold_get_at(object_store::path::Path::from(quiet.wal.key.clone()), 0);

    // Quiet now acquires pending and waits for active ownership while both
    // real providers remain held. P=1, not just exhaustion of all permits,
    // identifies the known intermediate ownership in this fixture.
    appointment.release.notify_one();
    wait_for_pending_availability(&budget, 1)
        .await
        .expect("quiet must acquire queued admission before a hot waiter arrives");
    assert_eq!(budget.active_owner().available_permits(), 0);
    assert!(!operation.is_finished());
    let reads_before_waiters = case._fixture.store.stats().get_calls;

    // A later hot waiter can share the last pending slot behind quiet. It
    // cannot enter a provider while both original holders remain blocked.
    let cancelled = spawn_hot_read(&case, &hot[1]);
    wait_for_pending_exhaustion(&budget).await;
    assert_eq!(budget.active_owner().available_permits(), 0);
    assert!(!cancelled.is_finished());
    cancelled.abort();
    let cancellation = cancelled.await.unwrap_err();
    assert!(cancellation.is_cancelled());
    assert_eq!(budget.pending_owner().available_permits(), 1);
    assert_eq!(budget.active_owner().available_permits(), 0);
    assert!(!operation.is_finished());
    assert_eq!(
        case._fixture.store.stats().get_calls,
        reads_before_waiters,
        "the cancelled hot waiter must not reach a provider"
    );

    // Expire another waiter under the same shared owner. Quiet still owns
    // pending admission and is still waiting; only this adapter is shortened.
    let short_deadline =
        ObjectStoreBlob::with_limits(case._fixture.store.clone(), 2, Duration::from_secs(1))
            .unwrap()
            .with_shared_io_budget(&budget);
    assert!(short_deadline.shares_io_budget(&budget));
    let reference = hot[1].clone();
    let expiring = tokio::spawn(async move { short_deadline.get(&reference).await });
    wait_for_pending_exhaustion(&budget).await;
    assert!(!expiring.is_finished());
    tokio::time::advance(Duration::from_secs(1)).await;
    let error = tokio::time::timeout(Duration::from_secs(2), expiring)
        .await
        .expect("the short hot waiter must observe its deadline")
        .unwrap()
        .unwrap_err();
    assert!(matches!(
        error,
        Error::Capacity(message) if message == "object read admission exhausted"
    ));
    assert_eq!(budget.active_owner().available_permits(), 0);
    assert_eq!(budget.pending_owner().available_permits(), 1);
    assert!(!operation.is_finished());
    assert_eq!(
        case._fixture.store.stats().get_calls,
        reads_before_waiters,
        "the expired hot waiter must not reach a provider"
    );

    // Quiet is the only remaining active waiter. Its exact provider entry
    // proves that release of active capacity admits the real WAL operation.
    first_hold.release();
    tokio::time::timeout(Duration::from_secs(2), async {
        tokio::select! {
            _ = quiet_hold.entered.notified() => {}
            _ = &mut operation => panic!("quiet query completed without its exact provider entry")
        }
    })
    .await
    .expect("quiet must enter its real provider hold after active release");
    assert_eq!(budget.active_owner().available_permits(), 0);
    // Active release can precede return/drop of the first get's pending
    // guard. Join the released holder before asserting exact pending counts.
    tokio::time::timeout(Duration::from_secs(2), first)
        .await
        .expect("the released hot holder must finish")
        .unwrap()
        .unwrap();
    assert_eq!(budget.pending_owner().available_permits(), 2);

    // The second provider remains held during quiet's read. Release and join
    // it before quiet, then leave no active or pending permits behind.
    second_hold.release();
    tokio::time::timeout(Duration::from_secs(2), second)
        .await
        .expect("the second hot holder must finish")
        .unwrap()
        .unwrap();
    assert_eq!(budget.active_owner().available_permits(), 1);
    assert_eq!(budget.pending_owner().available_permits(), 3);
    quiet_hold.release();
    let result = tokio::time::timeout(Duration::from_secs(2), operation)
        .await
        .expect("the quiet query must finish after its provider release")
        .unwrap()
        .unwrap();
    assert_eq!(result.cursor, quiet.cursor);
    assert_eq!(result.hits.len(), 1);
    assert_eq!(result.hits[0].key.as_str(), "quiet-document");
    assert_eq!(budget.active_owner().available_permits(), 2);
    assert_eq!(budget.pending_owner().available_permits(), 4);
}

#[tokio::test(start_paused = true)]
async fn quiet_tenant_query_and_scheduler_checkpoint_progress_under_bounded_hot_immutable_reads() {
    let case = composition(None, Some(1)).await;
    assert!(
        case.metadata
            .shares_slot_io_budget_with_store(&case.gate.inner)
    );
    let quiet = quiet_case(&case).await;
    let calls_before_unauthorized = case._fixture.store.stats().get_calls;
    assert!(matches!(
        case.engine
            .search(&quiet.principal, &case.healthy, &[1.0, 0.0], 1, None)
            .await,
        Err(Error::Unauthorized)
    ));
    assert_eq!(
        case._fixture.store.stats().get_calls,
        calls_before_unauthorized,
        "tenant authorization must precede metadata or object reads"
    );

    let hot = [
        one_uncheckpointed_wal(&case.metadata.snapshot(&case.blocked).await.unwrap()),
        one_uncheckpointed_wal(&case.metadata.snapshot(&case.healthy).await.unwrap()),
    ];

    {
        let engine = case.engine.clone();
        let principal = quiet.principal.clone();
        let id = quiet.id.clone();
        let result = quiet_io_between_bounded_hot_reads(&case, &quiet, &hot, "query", async move {
            engine.search(&principal, &id, &[1.0, 0.0], 1, None).await
        })
        .await
        .unwrap();
        assert_eq!(result.cursor, quiet.cursor);
        assert_eq!(
            result.hits.len(),
            1,
            "quiet query must retrieve its own document through the owned WAL read"
        );
        assert_eq!(result.hits[0].key.as_str(), "quiet-document");
    }
    let after_query = case.metadata.snapshot(&quiet.id).await.unwrap();
    assert!(
        after_query.manifest.is_none(),
        "a read-only query must not publish a checkpoint"
    );

    let engine = case.engine.clone();
    let catalog = case.catalog.clone();
    let principal = quiet.principal.clone();
    quiet_io_between_bounded_hot_reads(&case, &quiet, &hot, "scheduler", async move {
        let mut scheduler = MaintenanceScheduler {
            budget: MaintenanceBudget {
                items: 2,
                catalog_pages: 8,
                item_timeout: Duration::from_secs(5),
                pass_timeout: Duration::from_secs(30),
            },
            ..MaintenanceScheduler::default()
        };
        scheduler
            .maintain_active(
                &engine,
                catalog.as_ref(),
                &principal,
                ActiveWork::Index {
                    writer_owner: "quiet-progress-worker",
                    cadence: CheckpointCadence {
                        min_batches: 1,
                        flush: false,
                    },
                },
                &stopped(),
            )
            .await
    })
    .await
    .unwrap();

    let checkpoint = case.metadata.snapshot(&quiet.id).await.unwrap();
    let manifest = checkpoint
        .manifest
        .expect("quiet must publish a real checkpoint");
    assert_eq!(manifest.generation, 1);
    assert_eq!(manifest.indexed_through, quiet.cursor);
    assert_eq!(checkpoint.cursor, quiet.cursor);
    for id in [&case.blocked, &case.healthy] {
        assert!(
            case.metadata.snapshot(id).await.unwrap().manifest.is_none(),
            "a quiet-tenant scheduler must not publish a hot index"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn empty_bucket_scans_are_bounded_and_continue_after_the_cursor() {
    let fixture = Fixture::new("maintenance_empty_catalog").await;
    let metadata = fixture.slots();
    let catalog = fixture.catalog(metadata.clone());
    let engine = Engine::new(
        metadata,
        Arc::new(ObjectStoreBlob::new(fixture.store.clone())),
    );
    let principal = Principal::local("tenant".into()).unwrap();
    for bucket in ["bucket-a", "bucket-b", "bucket-c"] {
        catalog.create_bucket("tenant", bucket).await.unwrap();
    }
    let direct = catalog
        .list_buckets(
            "tenant",
            ListRequest {
                prefix: "bucket-",
                max_results: CATALOG_PAGE,
                next_token: None,
            },
        )
        .await
        .unwrap();
    assert_eq!(direct.items.len(), 3);
    let mut scheduler = MaintenanceScheduler {
        budget: MaintenanceBudget {
            items: 2,
            catalog_pages: 6,
            item_timeout: Duration::from_millis(10),
            pass_timeout: Duration::from_secs(1),
        },
        ..MaintenanceScheduler::default()
    };
    for (pass, expected_last) in [(1, Some("bucket-b")), (2, None), (3, Some("bucket-b"))] {
        let reads_before = fixture.store.stats().get_calls;
        tokio::time::timeout(
            Duration::from_secs(1),
            scheduler.maintain_active(
                &engine,
                &catalog,
                &principal,
                ActiveWork::Delete,
                &stopped(),
            ),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(
            scheduler.active.bucket.as_deref(),
            expected_last,
            "pass {pass}: cursor progression"
        );
        let reads = fixture.store.stats().get_calls - reads_before;
        assert!(
            reads <= 2 * scheduler.budget.items + 2,
            "pass {pass} performed {reads} reads with a two-entry visit budget"
        );
    }
}

async fn run_active_report(
    scheduler: &mut MaintenanceScheduler,
    engine: &Engine,
    catalog: &dyn Catalog,
    principal: &Principal,
) -> MaintenanceReport {
    let started = Instant::now();
    let deadline = started + scheduler.budget.pass_timeout;
    let mut report = MaintenanceReport::default();
    tokio::time::timeout(
        Duration::from_secs(5),
        scheduler.visit_active(
            MaintenanceContext {
                engine,
                catalog,
                principal,
            },
            ActiveWork::Delete,
            &stopped(),
            deadline,
            started,
            &mut report,
        ),
    )
    .await
    .expect("active catalog pass remains bounded")
    .expect("catalog enumeration stays available");
    report
}

#[tokio::test]
async fn protected_checkpoint_get_completes_when_foreground_owns_general_pending() {
    for reserve in [false, true] {
        let case = composition_with_reserve(None, Some(8), reserve).await;
        let budget = case.immutable_io.as_ref().unwrap();
        let wal = one_uncheckpointed_wal(&case.metadata.snapshot(&case.blocked).await.unwrap());
        *case.gate.pending_pressure.lock().unwrap() =
            Some((wal.key, budget.pending_owner().available_permits() as u32));
        let work = case
            .engine
            .worker_tick(&case.principal, &case.blocked, "maintenance-worker")
            .await;
        if reserve {
            assert_eq!(work.unwrap().manifest.unwrap().indexed_through, 1);
            assert_eq!(budget.checkpoint_wal_grants().1, 1);
        } else {
            assert!(
                matches!(work, Err(Error::Capacity(reason)) if reason == "storage pending operation limit")
            );
            assert!(
                case.metadata
                    .snapshot(&case.blocked)
                    .await
                    .unwrap()
                    .manifest
                    .is_none()
            );
        }
        assert!(case.gate.pending_pressure.lock().unwrap().is_none());
        assert_eq!(budget.available_pending(), 16);
        let quiet = case
            .engine
            .worker_tick(&case.principal, &case.healthy, "maintenance-worker")
            .await
            .unwrap();
        assert_eq!(quiet.manifest.unwrap().indexed_through, 1);
        for id in [&case.blocked, &case.healthy] {
            let read = case.engine.read(&case.principal, id).await.unwrap();
            assert_eq!(read.records["document"].sequence, 1);
            assert_eq!(read.records["document"].document.vector, [1.0, 0.0]);
        }
    }
}

#[tokio::test]
async fn unconfirmed_checkpoint_failure_reconciles_durable_epoch_after_append() {
    use crate::model::{JobFailure, JobPhase};
    use s3v_format::layout::{CoordinationKind, coordination_context};

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Outcome {
        Conflict,
        AppliedResponseLost,
        Successor,
    }
    for outcome in [
        Outcome::Conflict,
        Outcome::AppliedResponseLost,
        Outcome::Successor,
    ] {
        let mut case = composition(None, Some(8)).await;
        let engine = Arc::try_unwrap(case.engine).ok().unwrap();
        case.engine = Arc::new(engine.with_unconfirmed_checkpoint_recovery(true));
        let id = &case.blocked;
        let writer = case
            .engine
            .claim_writer(&case.principal, id, "maintenance-worker")
            .await
            .unwrap();
        case.metadata
            .enqueue_scheduled_job(id, "base", 0)
            .await
            .unwrap();
        let wal = one_uncheckpointed_wal(&case.metadata.snapshot(id).await.unwrap());
        let permits = case.immutable_io.as_ref().unwrap().capacity().1 as u32;
        *case.gate.pending_pressure.lock().unwrap() = Some((wal.key, permits));
        let store = &case._fixture.store;
        let key = coordination_context(&case._fixture.namespace, id, CoordinationKind::SlotControl)
            .unwrap()
            .object_key;
        // The first control update claims the job. Hold the attempt to record
        // its failed build before CAS, then make a real append win that exact CAS.
        let first = store.hold_update_after(key.clone().into(), 1);
        let tick = || {
            case.engine
                .worker_tick(&case.principal, id, "maintenance-worker")
        };
        let mut original = Box::pin(tick());
        tokio::time::timeout(Duration::from_secs(5), async {
            tokio::select! {
                _ = first.entered.notified() => (),
                _ = &mut original => panic!("expected failed build's first update"),
            }
            let ack = case.engine.apply(&case.principal,id,&writer,"during",
                vec![Mutation::Upsert { document: crate::model::Document {
                    key:"document".into(), vector:vec![0.,1.], metadata:Default::default(), text:None,
                }}]).await.unwrap();
            let read = case.engine.read(&case.principal,id).await.unwrap();
            assert_eq!(read.records["document"].sequence, ack.last_sequence);
            assert_eq!(read.records["document"].document.vector, [0.,1.]);
            let retry = store.hold_next_update(key.clone().into());
            let rejections = store.stats().conditional_rejections;
            first.release();
            tokio::select! {
                _ = retry.entered.notified() => (),
                _ = &mut original => panic!("expected reload after competing append"),
            }
            assert_eq!(store.stats().conditional_rejections, rejections + 1);
            match outcome {
                Outcome::AppliedResponseLost => store.lose_path_put_response_with_read_outage(&key,0,2),
                _ => store.reject_conditional_puts_at(&key,7),
            }
            retry.release();
            assert!(matches!(original.await, Err(Error::Capacity(reason)) if reason == "storage pending operation limit"));
            assert!(store.all_counted_rejections_consumed());
            store.clear_read_faults();
            let before = case.metadata.job(id, "base").await.unwrap();
            let claim = before.claim.as_ref().unwrap();
            assert!(case.clock.0.load(Ordering::SeqCst) < claim.expires_at_ms);
            assert_eq!(before.phase, if outcome == Outcome::AppliedResponseLost { JobPhase::Failed } else { JobPhase::Running });
            if outcome == Outcome::Successor {
                case.clock.0.store(claim.expires_at_ms + 1, Ordering::SeqCst);
                let successor = case.metadata.claim_job(id,"base","replacement",Duration::from_secs(120)).await.unwrap();
                assert!(successor.token.epoch > claim.epoch);
                assert!(tick().await.unwrap().busy);
                assert_eq!(case.metadata.job(id,"base").await.unwrap(),successor.record);
            } else {
                assert_eq!(tick().await.unwrap().manifest.unwrap().indexed_through,ack.last_sequence);
                let observed = case.metadata.job(id,"base").await.unwrap();
                assert_eq!(observed.phase,JobPhase::Failed);
                assert_eq!(observed.failure,Some(JobFailure::Capacity));
                if outcome == Outcome::AppliedResponseLost { assert_eq!(observed, before); }
            }
            assert_eq!(case.metadata.audit_request_receipt(id,"during").await.unwrap(),Some(ack));
        }).await.expect("bounded failure-record reconciliation");
    }
}

#[tokio::test]
async fn checkpoint_publication_reload_recovers_before_claim_expiry() {
    use crate::model::{JobFailure, JobPhase};
    use s3v_format::layout::{CoordinationKind, coordination_context};
    for repair in [false, true] {
        let mut case = composition(None, Some(8)).await;
        let engine = Arc::try_unwrap(case.engine).ok().unwrap();
        case.engine = Arc::new(engine.with_checkpoint_failure_recovery(repair));
        let id = &case.blocked;
        let tick = || {
            case.engine
                .worker_tick(&case.principal, id, "maintenance-worker")
        };
        let writer = case
            .engine
            .claim_writer(&case.principal, id, "maintenance-worker")
            .await
            .unwrap();
        case.metadata
            .enqueue_scheduled_job(id, "base", 0)
            .await
            .unwrap();
        let key = coordination_context(&case._fixture.namespace, id, CoordinationKind::SlotControl)
            .unwrap()
            .object_key;
        // The first update claims the job. Hold the second after output upload.
        let hold = case._fixture.store.hold_update_after(key.into(), 1);
        let mut publishing = Box::pin(tick());
        tokio::select! {
            _ = hold.entered.notified() => (),
            _ = &mut publishing => panic!("checkpoint bypassed selection hold"),
            _ = tokio::time::sleep(Duration::from_secs(5)) => panic!("checkpoint did not attempt selection"),
        }
        let ack = case
            .engine
            .apply(
                &case.principal,
                id,
                &writer,
                "during",
                vec![Mutation::Upsert {
                    document: crate::model::Document {
                        key: "document".into(),
                        vector: vec![0., 1.],
                        metadata: Default::default(),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();
        let pending = case.immutable_io.as_ref().unwrap().pending_owner();
        let held = pending.try_acquire_many(16).unwrap();
        let before = case._fixture.store.stats();
        hold.release();
        assert!(
            matches!(publishing.await, Err(Error::Capacity(reason)) if reason == "storage pending operation limit")
        );
        let after = case._fixture.store.stats();
        assert_eq!(
            after.conditional_rejections,
            before.conditional_rejections + 1
        );
        drop(held);
        let original = case.metadata.job(id, "base").await.unwrap();
        assert_eq!(original.phase, JobPhase::Running);
        assert!(case.metadata.snapshot(id).await.unwrap().manifest.is_none());
        let expires = original.claim.as_ref().unwrap().expires_at_ms;
        case.clock.0.fetch_add(5000, Ordering::SeqCst);
        assert!(case.clock.0.load(Ordering::SeqCst) < expires);
        let next = tick().await.unwrap();
        if repair {
            assert_eq!(next.manifest.unwrap().indexed_through, ack.last_sequence);
            let old = case.metadata.job(id, "base").await.unwrap();
            assert_eq!(old.phase, JobPhase::Failed);
            assert_eq!(old.failure, Some(JobFailure::Capacity));
        } else {
            assert!(next.busy);
            assert_eq!(case.metadata.job(id, "base").await.unwrap(), original);
            assert!(case.metadata.snapshot(id).await.unwrap().manifest.is_none());
        }
        assert_eq!(ack.last_sequence, 2);
        assert_eq!(
            case.metadata
                .audit_request_receipt(id, "during")
                .await
                .unwrap(),
            Some(ack.clone())
        );
        let read = case.engine.read(&case.principal, id).await.unwrap();
        assert_eq!(read.records["document"].sequence, ack.last_sequence);
        assert_eq!(read.records["document"].document.vector, [0., 1.]);
        assert_eq!(pending.available_permits(), 16);
    }
}

#[tokio::test]
async fn targeted_revisit_uses_a_spare_item_and_preserves_catalog_progress() {
    for (enabled, items, expected_watermark, peer_visited) in [
        (false, 2, 1, true),
        (true, 1, 1, false),
        (true, 2, 2, false),
        (true, 4, 2, true),
    ] {
        let case = composition(None, None).await;
        let wal = one_uncheckpointed_wal(&case.metadata.snapshot(&case.blocked).await.unwrap());
        let gate = case.gate.hold_before_inner_get(&wal.key);
        let append = |id: IndexId| {
            let case = &case;
            async move {
                let writer = case
                    .engine
                    .claim_writer(&case.principal, &id, "maintenance-worker")
                    .await
                    .unwrap();
                let ack = case
                    .engine
                    .apply(
                        &case.principal,
                        &id,
                        &writer,
                        "during-build",
                        vec![Mutation::Delete {
                            key: "document".into(),
                        }],
                    )
                    .await
                    .unwrap();
                assert_eq!(ack.last_sequence, 2);
            }
        };
        let mut scheduler = MaintenanceScheduler {
            revisit_after_checkpoint: enabled,
            ..Default::default()
        };
        scheduler.limit_directory_slice(items);
        let work = ActiveWork::Index {
            writer_owner: "maintenance-worker",
            cadence: CheckpointCadence {
                min_batches: 1,
                flush: false,
            },
        };
        let stop = stopped();
        let pass = scheduler.maintain_active(
            &case.engine,
            case.catalog.as_ref(),
            &case.principal,
            work,
            &stop,
        );
        tokio::time::timeout(Duration::from_secs(5), async {
            tokio::pin!(pass);
            tokio::select! {
                _ = gate.entered.notified() => (),
                result = &mut pass => panic!("expected checkpoint WAL read, got {result:?}"),
            }
            append(case.blocked.clone()).await;
            let peer_gate = if peer_visited {
                let wal =
                    one_uncheckpointed_wal(&case.metadata.snapshot(&case.healthy).await.unwrap());
                Some(case.gate.hold_before_inner_get(&wal.key))
            } else {
                None
            };
            gate.release.notify_one();
            if let Some(gate) = peer_gate {
                tokio::select! {
                    _ = gate.entered.notified() => (),
                    result = &mut pass => panic!("expected peer checkpoint, got {result:?}"),
                }
                append(case.healthy.clone()).await;
                gate.release.notify_one();
            }
            pass.await.unwrap();
        })
        .await
        .expect("bounded concurrent checkpoint and append");
        let snapshot = case.metadata.snapshot(&case.blocked).await.unwrap();
        assert_eq!(snapshot.cursor, 2);
        assert_eq!(
            snapshot.manifest.unwrap().indexed_through,
            expected_watermark
        );
        let peer = case.metadata.snapshot(&case.healthy).await.unwrap();
        assert_eq!(peer.manifest.is_some(), peer_visited);
        if peer_visited {
            assert_eq!(peer.cursor, 2);
            assert_eq!(peer.manifest.unwrap().indexed_through, 1);
        } else {
            let mut resumed =
                MaintenanceScheduler::from_hint("tenant", &scheduler.hint().unwrap()).unwrap();
            resumed.limit_directory_slice(1);
            resumed
                .maintain_active(
                    &case.engine,
                    case.catalog.as_ref(),
                    &case.principal,
                    work,
                    &stop,
                )
                .await
                .unwrap();
            assert_eq!(
                case.metadata
                    .snapshot(&case.healthy)
                    .await
                    .unwrap()
                    .manifest
                    .unwrap()
                    .indexed_through,
                1
            );
        }
    }
}

#[tokio::test]
async fn checkpoint_retry_revisits_a_refused_wal_once_and_preserves_peer_progress() {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum FailureRecord {
        Available,
        Blocked,
        Repair,
        ReplacementClaimed,
        OriginalExpired,
    }
    use FailureRecord::*;
    for (retry, failed_visits, reserved_pending, failure_record) in [
        (false, 1, 0, Available),
        (true, 1, 0, Available),
        (true, 2, 0, Available),
        (false, 1, 1, Available),
        (true, 1, 0, Blocked),
        (true, 1, 0, Repair),
        (true, 1, 0, ReplacementClaimed),
        (true, 1, 0, OriginalExpired),
    ] {
        let hold_through_pass = failure_record != Available;
        let repair = matches!(
            failure_record,
            Repair | ReplacementClaimed | OriginalExpired
        );
        let mut case = composition(None, Some(8)).await;
        if repair {
            let engine = Arc::try_unwrap(case.engine).ok().unwrap();
            case.engine = Arc::new(engine.with_checkpoint_failure_recovery(true));
        }
        let mut replacement = None;
        let wal = one_uncheckpointed_wal(&case.metadata.snapshot(&case.blocked).await.unwrap());
        let budget = case.immutable_io.as_ref().unwrap();
        let pending = budget.pending_owner();
        let capacity = pending.available_permits();
        let mut scheduler = MaintenanceScheduler::default();
        let mut watermarks = Vec::new();
        for visit in 1..=3 {
            case.clock.0.fetch_add(5000, Ordering::SeqCst);
            scheduler.limit_directory_slice(1);
            scheduler.retry_index_on_storage_pressure = retry;
            let stop = stopped();
            let engine = case.engine.as_ref();
            let catalog = case.catalog.as_ref();
            let principal = &case.principal;
            let pass = scheduler.maintain_active(
                engine,
                catalog,
                principal,
                ActiveWork::Index {
                    writer_owner: "maintenance-worker",
                    cadence: CheckpointCadence {
                        min_batches: 1,
                        flush: false,
                    },
                },
                &stop,
            );
            let pass = crate::read_trace::traced_maintenance("indexing", async {
                pass.await.unwrap();
                true
            });
            if visit <= failed_visits && hold_through_pass {
                let gate = case.gate.hold_before_inner_get(&wal.key);
                let mut pass = Box::pin(pass);
                tokio::time::timeout(Duration::from_secs(5), async {
                    tokio::select! {
                        _ = gate.entered.notified() => (),
                        result = &mut pass => panic!("checkpoint did not reach held WAL: {result:?}"),
                    }
                    let held = pending.try_acquire_many((capacity - reserved_pending) as u32).unwrap();
                    gate.release.notify_one();
                    assert!(pass.await);
                    drop(held);
                }).await.expect("bounded checkpoint visit");
            } else {
                if visit <= failed_visits {
                    *case.gate.pending_pressure.lock().unwrap() =
                        Some((wal.key.clone(), (capacity - reserved_pending) as u32));
                }
                assert!(Box::pin(pass).await);
                assert!(
                    case.gate.pending_pressure.lock().unwrap().is_none(),
                    "target WAL was not read"
                );
            }
            assert_eq!(pending.available_permits(), capacity);
            let mut row = [0; 2];
            for (ordinal, id) in [&case.blocked, &case.healthy].into_iter().enumerate() {
                let cut = case.metadata.snapshot(id).await.unwrap();
                assert_eq!(cut.cursor, 1);
                row[ordinal] = cut.manifest.map_or(0, |manifest| manifest.indexed_through);
                let read = case.engine.read(principal, id).await.unwrap();
                assert_eq!(read.records["document"].sequence, 1);
                assert_eq!(read.records["document"].document.vector, [1.0, 0.0]);
            }
            if hold_through_pass && visit == 1 {
                let job = case
                    .metadata
                    .job(&case.blocked, "worker_0_1")
                    .await
                    .unwrap();
                let claim = job.claim.unwrap();
                assert_eq!(job.phase, crate::model::JobPhase::Running);
                assert!(claim.expires_at_ms > case.clock.0.load(Ordering::SeqCst) + 10000);
                if matches!(failure_record, ReplacementClaimed | OriginalExpired) {
                    case.clock
                        .0
                        .store(claim.expires_at_ms + 1, Ordering::SeqCst);
                }
                if failure_record == ReplacementClaimed {
                    let claimed = case
                        .metadata
                        .claim_job(
                            &case.blocked,
                            &job.job_id,
                            "replacement",
                            Duration::from_secs(120),
                        )
                        .await
                        .unwrap();
                    assert!(claimed.token.epoch > claim.epoch);
                    replacement = Some(claimed.record);
                }
            }
            if visit == 2 && repair {
                let job = case
                    .metadata
                    .job(&case.blocked, "worker_0_1")
                    .await
                    .unwrap();
                if let Some(expected) = &replacement {
                    assert_eq!(&job, expected);
                } else if failure_record == OriginalExpired {
                    assert_eq!(job.phase, crate::model::JobPhase::Completed);
                } else {
                    assert_eq!(job.failure, Some(crate::model::JobFailure::Capacity));
                    assert_eq!(job.phase, crate::model::JobPhase::Failed);
                }
            }
            watermarks.push(row);
            scheduler =
                MaintenanceScheduler::from_hint("tenant", &scheduler.hint().unwrap()).unwrap();
        }
        eprintln!(
            "checkpoint resumption retry={retry} pressure_visits={failed_visits} headroom={reserved_pending} hold_through_pass={hold_through_pass} record={failure_record:?} watermarks={watermarks:?}"
        );
        let expected = match (reserved_pending, retry, failed_visits, hold_through_pass) {
            (1, _, _, false) => [[1, 0], [1, 1], [1, 1]],
            (0, false, _, false) => [[0, 0], [0, 1], [1, 1]],
            (0, true, 1, true) if repair && failure_record != ReplacementClaimed => {
                [[0, 0], [1, 0], [1, 1]]
            }
            (0, true, 1, true) => [[0, 0], [0, 0], [0, 1]],
            (0, true, 1, false) => [[0, 0], [1, 0], [1, 1]],
            (0, true, 2, false) => [[0, 0], [0, 0], [0, 1]],
            _ => unreachable!(),
        };
        assert_eq!(watermarks, expected);
        if hold_through_pass && !repair {
            let view = case.metadata.lifecycle_view(&case.blocked).await.unwrap();
            let job = &view.jobs[0].record;
            assert_eq!(job.phase, crate::model::JobPhase::Running);
            let expiry = job.claim.as_ref().unwrap().expires_at_ms;
            assert!(expiry > case.clock.0.load(Ordering::SeqCst));
            case.clock.0.store(expiry + 1, Ordering::SeqCst);
            scheduler.limit_directory_slice(1);
            Box::pin(scheduler.maintain_active(
                &case.engine,
                case.catalog.as_ref(),
                &case.principal,
                ActiveWork::Index {
                    writer_owner: "maintenance-worker",
                    cadence: CheckpointCadence {
                        min_batches: 1,
                        flush: false,
                    },
                },
                &stopped(),
            ))
            .await
            .unwrap();
            let snapshot = case.metadata.snapshot(&case.blocked).await.unwrap();
            assert_eq!(snapshot.manifest.unwrap().indexed_through, 1);
        }
    }
}

#[test]
fn checkpoint_cursor_reads_existing_hints_and_rejects_impossible_retries() {
    let legacy =
        br#"[1,{"bucket":"maintenance-test","index":"a-blocked","bucket_done":false},null]"#;
    let scheduler = MaintenanceScheduler::from_hint("tenant", legacy).unwrap();
    assert!(!scheduler.active.retry_index);
    assert_eq!(scheduler.hint().unwrap(), legacy);
    for invalid in [
        r#"[1,{"bucket":null,"index":"a-blocked","bucket_done":false,"retry_index":true},null]"#,
        r#"[1,{"bucket":"maintenance-test","index":null,"bucket_done":false,"retry_index":true},null]"#,
        r#"[1,{"bucket":"maintenance-test","index":"a-blocked","bucket_done":true,"retry_index":true},null]"#,
    ] {
        assert!(MaintenanceScheduler::from_hint("tenant", invalid.as_bytes()).is_err());
    }
}

#[tokio::test]
async fn directory_slice_bounds_hot_lag_under_fixed_arrivals() {
    // A logical visit every five seconds, ten four-vector puts between
    // visits. No sleeps or provider latency enter this scheduling test.
    let mut peaks = Vec::new();
    for items in [1, 4] {
        let case = composition(None, None).await;
        for n in 0..5 {
            case.catalog
                .create_index("tenant", "maintenance", &format!("a-extra-{n}"), &schema())
                .await
                .unwrap();
        }
        let writer = case
            .engine
            .claim_writer(&case.principal, &case.healthy, "maintenance-worker")
            .await
            .unwrap();
        let mut scheduler = MaintenanceScheduler::default();
        let mut peak = 0;
        let mut published = Vec::new();
        let mut sequence = 1;
        for visit in 1..=14 {
            for batch in 0..10 {
                let docs = (0..4)
                    .map(|i| Mutation::Upsert {
                        document: crate::model::Document {
                            key: format!("v-{}", sequence + i + 1),
                            vector: vec![i as f32, 1.0],
                            text: None,
                            metadata: Default::default(),
                        },
                    })
                    .collect();
                let ack = case
                    .engine
                    .apply(
                        &case.principal,
                        &case.healthy,
                        &writer,
                        &format!("put-{visit}-{batch}"),
                        docs,
                    )
                    .await
                    .unwrap();
                sequence += 4;
                assert_eq!(ack.last_sequence, sequence);
            }
            let before = case.metadata.snapshot(&case.healthy).await.unwrap();
            let watermark = before.manifest.as_ref().map_or(0, |m| m.indexed_through);
            peak = peak.max(
                before
                    .wal
                    .iter()
                    .filter(|b| b.token.last_sequence > watermark)
                    .count(),
            );
            scheduler.limit_directory_slice(items);
            scheduler
                .maintain_active(
                    &case.engine,
                    case.catalog.as_ref(),
                    &case.principal,
                    ActiveWork::Index {
                        writer_owner: "maintenance-worker",
                        cadence: CheckpointCadence {
                            min_batches: 1,
                            flush: false,
                        },
                    },
                    &stopped(),
                )
                .await
                .unwrap();
            scheduler =
                MaintenanceScheduler::from_hint("tenant", &scheduler.hint().unwrap()).unwrap();
            let after = case.metadata.snapshot(&case.healthy).await.unwrap();
            if after
                .manifest
                .as_ref()
                .is_some_and(|m| m.indexed_through == sequence)
            {
                published.push(visit);
            }
        }
        let read = case
            .engine
            .read(&case.principal, &case.healthy)
            .await
            .unwrap();
        assert_eq!(read.records.len(), sequence as usize);
        for seq in 2..=sequence {
            let record = &read.records[&format!("v-{seq}")];
            assert_eq!(record.sequence, seq);
            assert_eq!(record.document.vector, [((seq - 2) % 4) as f32, 1.0]);
        }
        assert!(!published.is_empty());
        eprintln!(
            "directory lag: items={items} peak_batches={peak} published_visits={published:?} reconciled={sequence}"
        );
        peaks.push(peak);
    }
    assert!(peaks[0] >= 64 && peaks[1] < 64, "peak batches {peaks:?}");
}

#[tokio::test]
async fn directory_index_slice_publishes_the_last_ack_across_persisted_visits() {
    for items in [1, 4] {
        let case = composition(None, None).await;
        let mut scheduler = MaintenanceScheduler::default();
        let (_stop, stopped) = watch::channel(false);
        for visit in 1..=2 {
            scheduler.limit_directory_slice(items);
            // Exercise the trace scope used by the directory indexing worker.
            crate::read_trace::traced_maintenance("indexing", async {
                scheduler
                    .maintain_active(
                        &case.engine,
                        case.catalog.as_ref(),
                        &case.principal,
                        ActiveWork::Index {
                            writer_owner: "maintenance-worker",
                            cadence: CheckpointCadence {
                                min_batches: 1,
                                flush: false,
                            },
                        },
                        &stopped,
                    )
                    .await
                    .unwrap();
                true
            })
            .await;
            let snapshot = case.metadata.snapshot(&case.healthy).await.unwrap();
            assert_eq!(snapshot.cursor, 1);
            if let Some(manifest) = snapshot.manifest {
                assert_eq!(manifest.indexed_through, 1);
                assert_eq!(visit, if items == 1 { 2 } else { 1 });
                let read = case
                    .engine
                    .read(&case.principal, &case.healthy)
                    .await
                    .unwrap();
                assert_eq!(read.records["document"].sequence, 1);
                break;
            }
            assert_eq!(visit, 1);
            scheduler = MaintenanceScheduler::from_hint(
                case.principal.tenant(),
                &scheduler.hint().unwrap(),
            )
            .unwrap();
        }
    }
}

#[tokio::test(start_paused = true)]
async fn multiple_buckets_share_one_listing_per_page_in_a_pass() {
    let fixture = Fixture::new("bucket_page_reads").await;
    let metadata = fixture.slots();
    let catalog = fixture.catalog(metadata.clone());
    let engine = Engine::new(
        metadata,
        Arc::new(ObjectStoreBlob::new(fixture.store.clone())),
    );
    let principal = Principal::local("tenant".into()).unwrap();
    for i in 0..6 {
        catalog
            .create_bucket("tenant", &format!("bucket-{i}"))
            .await
            .unwrap();
    }
    let mut scheduler = MaintenanceScheduler::default();
    let report = run_active_report(&mut scheduler, &engine, &catalog, &principal).await;
    assert_eq!(report.empty_buckets, 6);
    assert_eq!(report.list_pages, 7);
    assert!(scheduler.active.bucket.is_none());
}

#[tokio::test(start_paused = true)]
async fn paginated_catalog_visits_every_index_and_wraps_for_a_behind_cursor_insert() {
    let fixture = Fixture::new("maintenance_catalog_pagination").await;
    let metadata = fixture.slots();
    let catalog = fixture.catalog(metadata.clone());
    let engine = Engine::new(
        metadata,
        Arc::new(ObjectStoreBlob::new(fixture.store.clone())),
    );
    let principal = Principal::local("tenant".into()).unwrap();
    catalog
        .create_bucket("tenant", "maintenance")
        .await
        .unwrap();
    for number in 0..CATALOG_PAGE + 3 {
        catalog
            .create_index(
                "tenant",
                "maintenance",
                &format!("entry-{number:03}"),
                &schema(),
            )
            .await
            .unwrap();
    }
    let mut scheduler = MaintenanceScheduler {
        budget: MaintenanceBudget {
            items: 5,
            catalog_pages: 16,
            item_timeout: Duration::from_secs(1),
            pass_timeout: Duration::from_secs(5),
        },
        ..MaintenanceScheduler::default()
    };
    let initial = run_active_report(&mut scheduler, &engine, &catalog, &principal).await;
    assert_eq!(initial.visited, 5);
    assert_eq!(initial.succeeded, 5);
    assert_eq!(initial.failed, 0);
    assert_eq!(scheduler.active.index.as_deref(), Some("entry-004"));

    catalog
        .create_index("tenant", "maintenance", "entry-000-a", &schema())
        .await
        .unwrap();
    scheduler.budget.items = 2 * CATALOG_PAGE;
    let mut attempts = initial.succeeded;
    let mut visits = initial.visited;
    let mut covered_after_wrap = false;
    for _ in 0..3 {
        let reads_before = fixture.store.stats().get_calls;
        let report = run_active_report(&mut scheduler, &engine, &catalog, &principal).await;
        let reads = fixture.store.stats().get_calls - reads_before;
        assert!(report.list_pages <= scheduler.budget.catalog_pages);
        assert!(report.visited <= scheduler.budget.items);
        assert_eq!(report.failed, 0);
        assert_eq!(report.timed_out, 0);
        assert_eq!(report.succeeded, report.visited);
        // This fixture's no-ticket native cleanup path charges eight
        // authenticated lifecycle reads per visit, plus catalog reads.
        // Count these without conflating them with provider RPC quotas.
        assert!(
            reads <= report.list_pages + 8 * report.visited,
            "catalog pass used {reads} object reads: {report:?}"
        );
        attempts += report.attempted;
        visits += report.visited;
        if report.visited == CATALOG_PAGE + 4 {
            assert!(scheduler.active.bucket.is_none());
            covered_after_wrap = true;
            break;
        }
    }
    assert!(
        covered_after_wrap,
        "the wrapped walk must visit all 104 indexes"
    );
    assert_eq!(attempts, visits);
    assert_eq!(
        visits,
        initial.visited + (CATALOG_PAGE + 3 - 5) + (CATALOG_PAGE + 4)
    );
}

#[tokio::test(start_paused = true)]
async fn cursor_wrap_includes_an_index_inserted_behind_the_old_cursor() {
    let fixture = Fixture::new("maintenance_cursor_wrap").await;
    let metadata = fixture.slots();
    let catalog = Arc::new(fixture.catalog(metadata.clone()));
    let engine = Arc::new(
        Engine::new(
            metadata.clone(),
            Arc::new(ObjectStoreBlob::new(fixture.store.clone())),
        )
        .with_vector_only_checkpoints(true),
    );
    let principal = Principal::local("tenant".into()).unwrap();
    catalog
        .create_bucket("tenant", "maintenance")
        .await
        .unwrap();
    for name in ["a-first", "b-next", "z-last"] {
        let index = catalog
            .create_index("tenant", "maintenance", name, &schema())
            .await
            .unwrap()
            .id;
        let writer = engine
            .claim_writer(&principal, &index, "maintenance-worker")
            .await
            .unwrap();
        engine
            .apply(
                &principal,
                &index,
                &writer,
                name,
                vec![Mutation::Upsert {
                    document: crate::model::Document {
                        key: "document".into(),
                        vector: vec![1.0, 0.0],
                        metadata: Default::default(),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();
    }
    let mut scheduler = MaintenanceScheduler {
        budget: MaintenanceBudget {
            items: 4,
            catalog_pages: 8,
            item_timeout: Duration::from_secs(2),
            pass_timeout: Duration::from_secs(5),
        },
        ..MaintenanceScheduler::default()
    };
    let work = ActiveWork::Index {
        writer_owner: "maintenance-worker",
        cadence: CheckpointCadence {
            min_batches: 1,
            flush: false,
        },
    };
    scheduler
        .maintain_active(&engine, catalog.as_ref(), &principal, work, &stopped())
        .await
        .unwrap();

    // This name sorts before the old b-next cursor. It need not appear in
    // that immediately resumed slice, but the following wrap must include it.
    let late = catalog
        .create_index("tenant", "maintenance", "aa-late", &schema())
        .await
        .unwrap()
        .id;
    let writer = engine
        .claim_writer(&principal, &late, "maintenance-worker")
        .await
        .unwrap();
    engine
        .apply(
            &principal,
            &late,
            &writer,
            "late-write",
            vec![Mutation::Upsert {
                document: crate::model::Document {
                    key: "document".into(),
                    vector: vec![1.0, 0.0],
                    metadata: Default::default(),
                    text: None,
                },
            }],
        )
        .await
        .unwrap();
    for _ in 0..3 {
        tokio::time::timeout(
            Duration::from_secs(5),
            scheduler.maintain_active(&engine, catalog.as_ref(), &principal, work, &stopped()),
        )
        .await
        .expect("bounded resumed walk")
        .unwrap();
    }
    assert!(
        metadata.snapshot(&late).await.unwrap().manifest.is_some(),
        "a later catalog walk must reach the insertion behind the old cursor"
    );
}

#[tokio::test]
async fn orphan_scanner_reclaims_aged_abandoned_uploads_and_protects_live_young_and_truncated() {
    use crate::storage::{BlobStore, ORPHAN_GRACE_MS};
    use futures::StreamExt;
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
        ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult, path::Path,
    };
    use s3v_format::layout::{request_coordination_context, request_member_context, slot_key};

    let fixture = Fixture::new("orphan_scanner").await;
    let id = fixture.id.clone();
    let metadata =
        Arc::new(ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None).unwrap());
    metadata.create_index(&id, &schema()).await.unwrap();
    let engine = Engine::new(
        metadata.clone(),
        Arc::new(ObjectStoreBlob::new(fixture.store.clone())),
    );
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let writer = engine
        .claim_writer(&principal, &id, "orphan-writer")
        .await
        .unwrap();
    engine
        .apply(
            &principal,
            &id,
            &writer,
            "live-request-01",
            vec![Mutation::Upsert {
                document: crate::model::Document {
                    key: "doc-live".into(),
                    vector: vec![1.0, 0.0],
                    metadata: Default::default(),
                    text: None,
                },
            }],
        )
        .await
        .unwrap();
    let cp = engine
        .checkpoint(&principal, &id, &writer, 0)
        .await
        .unwrap();

    let blobs = Arc::new(ObjectStoreBlob::new(fixture.store.clone()));
    let scanner = OrphanScanner::new(blobs.clone(), metadata.clone(), &fixture.namespace)
        .unwrap()
        .with_max_listed_per_prefix(64);

    // Stage abandoned pre-CAS WAL, checkpoint, and Planned request + member locator objects.
    let orphan_wal_key = slot_key(&id, 999).unwrap();
    let orphan_wal_ref = blobs
        .put(&orphan_wal_key, Bytes::from_static(b"abandoned-wal"))
        .await
        .unwrap();

    let orphan_cp_uuid = uuid::Uuid::new_v4();
    let orphan_cp_key = format!(
        "v1/tenants/{}/indexes/{}/checkpoints/{orphan_cp_uuid}/packed-records/0",
        id.tenant, id.index
    );
    let orphan_cp_ref = blobs
        .put(&orphan_cp_key, Bytes::from_static(b"abandoned-cp"))
        .await
        .unwrap();

    let abandoned_req = uuid::Uuid::new_v4().to_string();
    let abandoned_req_key = request_coordination_context(&fixture.namespace, &id, &abandoned_req)
        .unwrap()
        .object_key;
    let planned = s3v_proto::RequestRecord {
        request_record_version: s3v_proto::REQUEST_RECORD_VERSION,
        index: id.clone(),
        request_id: abandoned_req.clone(),
        batch_digest: "a".repeat(64),
        decision: s3v_proto::RequestDecision::Planned {
            plan: s3v_proto::SlotPlan {
                header: s3v_proto::SlotHeader {
                    slot_format_version: s3v_proto::SLOT_FORMAT_VERSION,
                    index: id.clone(),
                    slot: 999,
                    kind: s3v_proto::SlotKind::Data,
                    epoch: 1,
                    owner: "orphan-writer".into(),
                    attempt_id: uuid::Uuid::new_v4().to_string(),
                },
                schema_version: schema().version,
                request_id: abandoned_req.clone(),
                batch_digest: "a".repeat(64),
                token: s3v_proto::CommitToken {
                    first_sequence: 999,
                    last_sequence: 999,
                },
            },
        },
    };
    let planned_bytes = s3v_format::slot::encode_request(&planned, &id, &schema()).unwrap();
    let cond = s3v_objstore::ConditionalState::new(
        fixture.store.clone(),
        &fixture.namespace,
        None::<std::sync::Arc<crate::crypto::EnvelopeCodec>>,
    )
    .unwrap();
    assert!(
        cond.write_request(&id, &abandoned_req, None, planned_bytes)
            .await
            .unwrap()
    );

    let abandoned_member = uuid::Uuid::new_v4().to_string();
    let abandoned_member_key = request_member_context(&fixture.namespace, &id, &abandoned_member)
        .unwrap()
        .object_key;
    let member_bytes = Bytes::from(
        serde_json::to_vec(&serde_json::json!({
            "format": 1,
            "index": id,
            "request_id": abandoned_member,
            "batch_digest": "b".repeat(64),
            "group_id": abandoned_req,
            "group_digest": "a".repeat(64),
        }))
        .unwrap(),
    );
    assert!(
        cond.write_request_member(&id, &abandoned_member, None, member_bytes)
            .await
            .unwrap()
    );

    let first_meta = fixture
        .store
        .head(&Path::from(slot_key(&id, 1).unwrap()))
        .await
        .unwrap();
    let earliest_ms: u64 = first_meta
        .last_modified
        .timestamp_millis()
        .try_into()
        .unwrap();
    let last_meta = fixture
        .store
        .head(&Path::from(abandoned_member_key.clone()))
        .await
        .unwrap();
    let latest_ms: u64 = last_meta
        .last_modified
        .timestamp_millis()
        .try_into()
        .unwrap();
    let young_now_ms = earliest_ms + ORPHAN_GRACE_MS - 1;
    let aged_now_ms = latest_ms + ORPHAN_GRACE_MS + 60_000;

    // 1. Younger than ORPHAN_GRACE => zero deletions.
    let young_report = scanner.scan_index(&id, young_now_ms).await.unwrap();
    assert_eq!(young_report.deleted, 0);
    assert!(young_report.skipped_young >= 4);
    assert!(blobs.get(&orphan_wal_ref).await.is_ok());

    // 2. Paginated single-entry pass => truncated=true, protects live slot, advances cursor without deleting yet.
    let truncated_scanner = OrphanScanner::new(blobs.clone(), metadata.clone(), &fixture.namespace)
        .unwrap()
        .with_max_listed_per_prefix(1);
    let truncated_report = truncated_scanner
        .scan_index(&id, aged_now_ms)
        .await
        .unwrap();
    assert!(truncated_report.truncated);
    assert_eq!(truncated_report.deleted, 0);
    assert_eq!(truncated_report.scanned, 1);
    assert!(blobs.get(&orphan_wal_ref).await.is_ok());

    // 3. Errored listing => Err, zero deletions, and cursor stays unadvanced.
    #[derive(Debug)]
    struct FailListStore {
        inner: Arc<crate::object_coordinator::TestStore>,
        fail: AtomicBool,
    }
    impl std::fmt::Display for FailListStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "FailListStore")
        }
    }
    #[async_trait]
    impl ObjectStore for FailListStore {
        async fn put_opts(
            &self,
            l: &Path,
            p: PutPayload,
            o: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.inner.put_opts(l, p, o).await
        }
        async fn put_multipart_opts(
            &self,
            l: &Path,
            o: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(l, o).await
        }
        async fn get_opts(&self, l: &Path, o: GetOptions) -> object_store::Result<GetResult> {
            self.inner.get_opts(l, o).await
        }
        fn delete_stream(
            &self,
            locs: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locs)
        }
        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            if self.fail.load(Ordering::SeqCst) {
                futures::stream::once(async {
                    Err(object_store::Error::Generic {
                        store: "FailListStore",
                        source: Box::new(std::io::Error::other("injected list failure")),
                    })
                })
                .boxed()
            } else {
                self.inner.list(prefix)
            }
        }
        async fn list_with_delimiter(&self, p: Option<&Path>) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(p).await
        }
        async fn copy_opts(&self, f: &Path, t: &Path, o: CopyOptions) -> object_store::Result<()> {
            self.inner.copy_opts(f, t, o).await
        }
    }
    let fail_store = Arc::new(FailListStore {
        inner: fixture.store.clone(),
        fail: AtomicBool::new(false),
    });
    let err_blobs = Arc::new(ObjectStoreBlob::new(fail_store.clone()));
    let err_scanner = OrphanScanner::new(err_blobs, metadata.clone(), &fixture.namespace)
        .unwrap()
        .with_max_listed_per_prefix(1);
    // Advance one page cleanly (live slot 1), then inject list failure on pass 2.
    let pre_err = err_scanner.scan_index(&id, aged_now_ms).await.unwrap();
    assert!(pre_err.truncated);
    assert_eq!(pre_err.deleted, 0);
    let cursor_before_err = err_scanner.load_cursor(&id);
    assert_ne!(cursor_before_err, OrphanScanCursor::default());
    fail_store.fail.store(true, Ordering::SeqCst);
    assert!(err_scanner.scan_index(&id, aged_now_ms).await.is_err());
    assert_eq!(err_scanner.load_cursor(&id), cursor_before_err);
    assert!(blobs.get(&orphan_wal_ref).await.is_ok());

    // 4. Recovery hold blocks orphan deletion cleanly.
    let hold_id = uuid::Uuid::new_v4().to_string();
    metadata.capture_recovery_hold(&id, &hold_id).await.unwrap();
    assert!(matches!(
        scanner.scan_index(&id, aged_now_ms).await,
        Err(Error::RecoveryProtected)
    ));
    assert!(blobs.get(&orphan_wal_ref).await.is_ok());
    metadata.release_recovery_hold(&id, &hold_id).await.unwrap();

    // 5. Complete aged scan reclaims ONLY the 4 abandoned objects while keeping active manifest,
    // live WAL, and live Committed request receipt intact!
    let report = scanner.scan_index(&id, aged_now_ms).await.unwrap();
    assert!(!report.truncated);
    assert_eq!(report.deleted, 4);
    assert!(blobs.get(&orphan_wal_ref).await.is_err());
    assert!(blobs.get(&orphan_cp_ref).await.is_err());
    assert!(
        fixture
            .store
            .head(&Path::from(abandoned_req_key))
            .await
            .is_err()
    );
    assert!(
        fixture
            .store
            .head(&Path::from(abandoned_member_key))
            .await
            .is_err()
    );
    assert!(blobs.get(&cp.object).await.is_ok());
    for slot_seq in 1..=3 {
        assert!(
            fixture
                .store
                .head(&Path::from(slot_key(&id, slot_seq).unwrap()))
                .await
                .is_ok()
        );
    }
    let live_req_key = request_coordination_context(&fixture.namespace, &id, "live-request-01")
        .unwrap()
        .object_key;
    assert!(fixture.store.head(&Path::from(live_req_key)).await.is_ok());
}

#[tokio::test]
async fn orphan_scanner_preserves_cross_uuid_reused_checkpoint_pages_and_deletes_true_orphans() {
    use crate::object_coordinator::TestStore;
    use crate::storage::ORPHAN_GRACE_MS;
    use object_store::{ObjectStoreExt, path::Path};

    let fixture = Fixture::new("orphan_cross_uuid_reuse").await;
    let id = fixture.id.clone();
    let clock = Arc::new(ManualClock(AtomicU64::new(1_000)));
    let blobs = Arc::new(ObjectStoreBlob::new(fixture.store.clone()));
    let metadata = Arc::new(
        ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None)
            .unwrap()
            .with_clock(clock.clone())
            .with_checkpoint_retention_store(blobs.clone()),
    );
    let engine = Engine::new(metadata.clone(), blobs.clone())
        .with_vector_only_checkpoints(true)
        .with_publication_base_reuse();
    let principal = Principal::local(id.tenant.clone()).unwrap();
    engine
        .create_index(&principal, &id, &schema())
        .await
        .unwrap();
    let writer = engine
        .claim_writer(&principal, &id, "orphan-reuse-writer")
        .await
        .unwrap();

    engine
        .apply(
            &principal,
            &id,
            &writer,
            "seed-doc",
            vec![Mutation::Upsert {
                document: crate::model::Document {
                    key: "doc-live".into(),
                    vector: vec![1.0, 0.0],
                    metadata: Default::default(),
                    text: None,
                },
            }],
        )
        .await
        .unwrap();
    let cp1 = engine
        .checkpoint(&principal, &id, &writer, 0)
        .await
        .unwrap();
    let cp1_refs = crate::checkpoint::checkpoint_references(
        blobs.as_ref(),
        &id,
        &schema(),
        cp1.indexed_through,
        &cp1.object,
    )
    .await
    .unwrap();
    let shared_page = cp1_refs
        .iter()
        .find(|obj| obj.key.contains("/packed-records/"))
        .expect("vector-only checkpoint writes packed-records")
        .clone();

    // Advance sequence with a no-op delete so checkpoint #2 writes a new UUID manifest
    // that reuses checkpoint #1's packed-records page across checkpoint UUID directories.
    engine
        .apply(
            &principal,
            &id,
            &writer,
            "absent-delete",
            vec![Mutation::Delete {
                key: "absent-doc".into(),
            }],
        )
        .await
        .unwrap();
    let cp2 = engine
        .checkpoint(&principal, &id, &writer, cp1.generation)
        .await
        .unwrap();
    let cp2_refs = crate::checkpoint::checkpoint_references(
        blobs.as_ref(),
        &id,
        &schema(),
        cp2.indexed_through,
        &cp2.object,
    )
    .await
    .unwrap();
    assert!(
        cp2_refs.contains(&shared_page),
        "checkpoint #2 must reuse checkpoint #1 packed-records page"
    );

    // Stage an aged genuine orphan under checkpoint #1's UUID prefix, then retire & delete cp1's manifest.
    let cp1_prefix = cp1
        .object
        .key
        .strip_suffix("manifest")
        .expect("manifest suffix");
    let true_orphan_key = format!("{cp1_prefix}packed-records/999");
    let true_orphan_ref = blobs
        .put(&true_orphan_key, Bytes::from_static(b"genuine-orphan"))
        .await
        .unwrap();

    let ticket = uuid::Uuid::new_v4().to_string();
    let retired = engine
        .retire_manifests(&principal, &id, &ticket, &[cp1.generation])
        .await
        .unwrap();
    assert!(retired.objects.contains(&cp1.object));
    assert!(!retired.objects.contains(&shared_page));
    let _ = metadata.retirement_grace(&id, &ticket).await.unwrap();
    clock.0.fetch_add(1_000_000, Ordering::SeqCst);
    engine
        .delete_retired(&principal, &id, &ticket)
        .await
        .unwrap();
    assert!(blobs.get(&cp1.object).await.is_err());

    let orphan_meta = fixture
        .store
        .head(&Path::from(true_orphan_key))
        .await
        .unwrap();
    let orphan_ms: u64 = orphan_meta
        .last_modified
        .timestamp_millis()
        .try_into()
        .unwrap();
    let aged_now_ms = orphan_ms + ORPHAN_GRACE_MS + 60_000;

    let scanner = OrphanScanner::new(blobs.clone(), metadata.clone(), &fixture.namespace).unwrap();
    let report = scanner.scan_index(&id, aged_now_ms).await.unwrap();
    assert_eq!(report.deleted, 1);
    assert!(blobs.get(&true_orphan_ref).await.is_err());
    assert!(
        blobs.get(&shared_page).await.is_ok(),
        "reused cross-UUID packed-records page must survive orphan scan"
    );
    let loaded = engine.read(&principal, &id).await.unwrap();
    assert_eq!(loaded.records["doc-live"].document.vector, vec![1.0, 0.0]);
    let _: Arc<TestStore> = fixture.store;
}

#[tokio::test]
async fn orphan_scanner_fails_closed_when_protected_manifest_unreadable() {
    use crate::storage::ORPHAN_GRACE_MS;
    use object_store::{ObjectStoreExt, path::Path};

    let fixture = Fixture::new("orphan_fail_closed").await;
    let id = fixture.id.clone();
    let blobs = Arc::new(ObjectStoreBlob::new(fixture.store.clone()));
    let metadata =
        Arc::new(ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None).unwrap());
    let engine = Engine::new(metadata.clone(), blobs.clone()).with_vector_only_checkpoints(true);
    let principal = Principal::local(id.tenant.clone()).unwrap();
    engine
        .create_index(&principal, &id, &schema())
        .await
        .unwrap();
    let writer = engine
        .claim_writer(&principal, &id, "orphan-fail-writer")
        .await
        .unwrap();

    engine
        .apply(
            &principal,
            &id,
            &writer,
            "seed-doc",
            vec![Mutation::Upsert {
                document: crate::model::Document {
                    key: "doc-live".into(),
                    vector: vec![1.0, 0.0],
                    metadata: Default::default(),
                    text: None,
                },
            }],
        )
        .await
        .unwrap();
    let cp = engine
        .checkpoint(&principal, &id, &writer, 0)
        .await
        .unwrap();

    let orphan_cp_key = format!(
        "v1/tenants/{}/indexes/{}/checkpoints/{}/packed-records/0",
        id.tenant,
        id.index,
        uuid::Uuid::new_v4()
    );
    let orphan_cp_ref = blobs
        .put(&orphan_cp_key, Bytes::from_static(b"aged-orphan"))
        .await
        .unwrap();
    let orphan_meta = fixture
        .store
        .head(&Path::from(orphan_cp_key.clone()))
        .await
        .unwrap();
    let orphan_ms: u64 = orphan_meta
        .last_modified
        .timestamp_millis()
        .try_into()
        .unwrap();
    let aged_now_ms = orphan_ms + ORPHAN_GRACE_MS + 60_000;

    // Make the active manifest unreadable; OrphanScanner must abort with zero deletions.
    fixture
        .store
        .delete(&Path::from(cp.object.key.clone()))
        .await
        .unwrap();

    let scanner = OrphanScanner::new(blobs.clone(), metadata.clone(), &fixture.namespace).unwrap();
    let result = scanner.scan_index(&id, aged_now_ms).await;
    assert!(result.is_err());
    assert!(
        blobs.get(&orphan_cp_ref).await.is_ok(),
        "fail-closed scan must not delete aged candidates when protected manifest cannot be read"
    );
}

#[tokio::test]
async fn orphan_scanner_aborts_mid_scan_on_stop() {
    use crate::storage::ORPHAN_GRACE_MS;
    use futures::StreamExt;
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
        ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult, path::Path,
    };
    use std::sync::atomic::AtomicUsize;

    let fixture = Fixture::new("orphan_stop_mid_scan").await;
    let id = fixture.id.clone();
    let blobs = Arc::new(ObjectStoreBlob::new(fixture.store.clone()));
    let metadata =
        Arc::new(ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None).unwrap());
    let engine = Engine::new(metadata.clone(), blobs.clone()).with_vector_only_checkpoints(true);
    let principal = Principal::local(id.tenant.clone()).unwrap();
    engine
        .create_index(&principal, &id, &schema())
        .await
        .unwrap();
    let writer = engine
        .claim_writer(&principal, &id, "orphan-stop-writer")
        .await
        .unwrap();

    for (seq, req_id) in [(1usize, "req-1"), (2usize, "req-2")] {
        engine
            .apply(
                &principal,
                &id,
                &writer,
                req_id,
                vec![Mutation::Upsert {
                    document: crate::model::Document {
                        key: format!("doc-{seq}"),
                        vector: vec![seq as f32, 0.0],
                        metadata: Default::default(),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();
        engine
            .checkpoint(&principal, &id, &writer, (seq - 1) as u64)
            .await
            .unwrap();
    }

    let orphan_one_key = format!(
        "v1/tenants/{}/indexes/{}/checkpoints/{}/packed-records/0",
        id.tenant,
        id.index,
        uuid::Uuid::new_v4()
    );
    let orphan_two_key = format!(
        "v1/tenants/{}/indexes/{}/checkpoints/{}/packed-records/0",
        id.tenant,
        id.index,
        uuid::Uuid::new_v4()
    );
    let orphan_one_ref = blobs
        .put(&orphan_one_key, Bytes::from_static(b"orphan-1"))
        .await
        .unwrap();
    let orphan_two_ref = blobs
        .put(&orphan_two_key, Bytes::from_static(b"orphan-2"))
        .await
        .unwrap();
    let orphan_meta = fixture
        .store
        .head(&Path::from(orphan_two_key))
        .await
        .unwrap();
    let orphan_ms: u64 = orphan_meta
        .last_modified
        .timestamp_millis()
        .try_into()
        .unwrap();
    let aged_now_ms = orphan_ms + ORPHAN_GRACE_MS + 60_000;

    #[derive(Debug)]
    struct StopTriggerStore {
        inner: Arc<crate::object_coordinator::TestStore>,
        manifest_reads: AtomicUsize,
        delete_calls: AtomicUsize,
        stop_on_manifest_read: AtomicBool,
        stop_on_delete: AtomicBool,
        stop_tx: std::sync::Mutex<Option<watch::Sender<bool>>>,
    }
    impl std::fmt::Display for StopTriggerStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "StopTriggerStore")
        }
    }
    #[async_trait]
    impl ObjectStore for StopTriggerStore {
        async fn put_opts(
            &self,
            l: &Path,
            p: PutPayload,
            o: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.inner.put_opts(l, p, o).await
        }
        async fn put_multipart_opts(
            &self,
            l: &Path,
            o: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(l, o).await
        }
        async fn get_opts(&self, l: &Path, o: GetOptions) -> object_store::Result<GetResult> {
            if l.as_ref().contains("/checkpoints/") && l.as_ref().ends_with("/manifest") {
                self.manifest_reads.fetch_add(1, Ordering::SeqCst);
                if self.stop_on_manifest_read.load(Ordering::SeqCst)
                    && let Some(tx) = self.stop_tx.lock().unwrap().as_ref()
                {
                    let _ = tx.send(true);
                }
            }
            self.inner.get_opts(l, o).await
        }
        fn delete_stream(
            &self,
            locs: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.delete_calls.fetch_add(1, Ordering::SeqCst);
            if self.stop_on_delete.load(Ordering::SeqCst)
                && let Some(tx) = self.stop_tx.lock().unwrap().as_ref()
            {
                let _ = tx.send(true);
            }
            self.inner.delete_stream(locs)
        }
        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix).boxed()
        }
        async fn list_with_delimiter(&self, p: Option<&Path>) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(p).await
        }
        async fn copy_opts(&self, f: &Path, t: &Path, o: CopyOptions) -> object_store::Result<()> {
            self.inner.copy_opts(f, t, o).await
        }
    }

    let (stop_tx1, stop_rx1) = watch::channel(false);
    let trigger_store = Arc::new(StopTriggerStore {
        inner: fixture.store.clone(),
        manifest_reads: AtomicUsize::new(0),
        delete_calls: AtomicUsize::new(0),
        stop_on_manifest_read: AtomicBool::new(true),
        stop_on_delete: AtomicBool::new(false),
        stop_tx: std::sync::Mutex::new(Some(stop_tx1)),
    });
    let trigger_blobs = Arc::new(ObjectStoreBlob::new(trigger_store.clone()));
    let scanner = OrphanScanner::new(trigger_blobs, metadata, &fixture.namespace).unwrap();

    // 1. Stop signaled during manifest-read loop: aborts before reading manifest #2 with 0 deletions.
    let report1 = scanner
        .scan_index_with_stop(&id, aged_now_ms, Some(&stop_rx1))
        .await
        .unwrap();
    assert_eq!(report1.deleted, 0);
    assert_eq!(trigger_store.manifest_reads.load(Ordering::SeqCst), 1);
    assert_eq!(trigger_store.delete_calls.load(Ordering::SeqCst), 0);
    assert!(blobs.get(&orphan_one_ref).await.is_ok());
    assert!(blobs.get(&orphan_two_ref).await.is_ok());

    // 2. Stop signaled during aged-delete loop: deletes first orphan, then breaks before second.
    let (stop_tx2, stop_rx2) = watch::channel(false);
    trigger_store.manifest_reads.store(0, Ordering::SeqCst);
    trigger_store.delete_calls.store(0, Ordering::SeqCst);
    trigger_store
        .stop_on_manifest_read
        .store(false, Ordering::SeqCst);
    trigger_store.stop_on_delete.store(true, Ordering::SeqCst);
    *trigger_store.stop_tx.lock().unwrap() = Some(stop_tx2);

    let report2 = scanner
        .scan_index_with_stop(&id, aged_now_ms, Some(&stop_rx2))
        .await
        .unwrap();
    assert_eq!(report2.deleted, 1);
    assert_eq!(trigger_store.manifest_reads.load(Ordering::SeqCst), 2);
    assert_eq!(trigger_store.delete_calls.load(Ordering::SeqCst), 1);
    let remaining = usize::from(blobs.get(&orphan_one_ref).await.is_ok())
        + usize::from(blobs.get(&orphan_two_ref).await.is_ok());
    assert_eq!(remaining, 1);
}

#[tokio::test]
async fn orphan_scanner_protects_format_16_tree_manifest_closures_and_fails_closed_on_corrupt_record_dir()
 {
    use crate::{
        checkpoint::{
            BuildCentroidTrainingBudget, BuildPageBudget, CentroidBuild, CompactEncoding,
            checkpoint_references, save_vector_checkpoint_with_options,
        },
        metadata::PublishManifestRequest,
        metrics::Metrics,
        model::{Document, FORMAT_VERSION, IndexSchema, ManifestRef, Metric, Snapshot},
        storage::ORPHAN_GRACE_MS,
    };
    use object_store::{ObjectStoreExt, path::Path};
    use std::collections::{BTreeMap, BTreeSet};

    let fixture = Fixture::new("orphan_format_16").await;
    let id = fixture.id.clone();
    let clock = Arc::new(ManualClock(AtomicU64::new(1_000)));
    let blobs = Arc::new(ObjectStoreBlob::new(fixture.store.clone()));
    let metadata = Arc::new(
        ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None)
            .unwrap()
            .with_clock(clock.clone())
            .with_checkpoint_retention_store(blobs.clone()),
    );
    let engine = Engine::new(metadata.clone(), blobs.clone());
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let schema_4d = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Euclidean,
    };
    engine
        .create_index(&principal, &id, &schema_4d)
        .await
        .unwrap();
    let writer = engine
        .claim_writer(&principal, &id, "fmt16-writer")
        .await
        .unwrap();

    let mut records = BTreeMap::new();
    for batch_idx in 0..4usize {
        let mut mutations = Vec::with_capacity(256);
        for offset in 0..256usize {
            let i = batch_idx * 256 + offset;
            let key = format!("doc-{i:04}");
            let doc = Document {
                key: key.clone(),
                vector: vec![(i % 8) as f32, 1.0, 0.5, 0.25],
                text: Some(format!("tree manifest doc {i}")),
                metadata: BTreeMap::from([("group".into(), serde_json::json!(i % 8))]),
            };
            records.insert(
                key,
                crate::model::VersionedDocument {
                    sequence: (i + 1) as u64,
                    document: doc.clone(),
                },
            );
            mutations.push(Mutation::Upsert { document: doc });
        }
        engine
            .apply(
                &principal,
                &id,
                &writer,
                &format!("batch-{batch_idx}"),
                mutations,
            )
            .await
            .unwrap();
    }

    let budget = BuildPageBudget::new(64 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let make_centroids = || CentroidBuild {
        cpu: Arc::new(tokio::sync::Semaphore::new(2)),
        training_budget: BuildCentroidTrainingBudget::new(
            64 * 1024 * 1024,
            Arc::new(Metrics::default()),
        )
        .unwrap(),
        encoding: Some(CompactEncoding::Int8),
        local_rerank: true,
        bundle_profile: None,
        scaled: None,
        hierarchical_ivf: None,
    };

    let snap1 = Snapshot {
        cursor: 1024,
        schema: schema_4d.clone(),
        wal_floor: 0,
        slot_cut: None,
        manifest: None,
        wal: vec![],
    };
    let cp1_obj = save_vector_checkpoint_with_options(
        blobs.as_ref(),
        &id,
        &snap1,
        &BTreeSet::new(),
        records,
        &budget,
        Some(make_centroids()),
        true,
    )
    .await
    .unwrap()
    .expect("format 16 cp1");
    let cp1 = ManifestRef {
        format_version: FORMAT_VERSION,
        generation: 1,
        indexed_through: 1024,
        object: cp1_obj,
    };
    metadata
        .publish_manifest(PublishManifestRequest {
            id: &id,
            writer: &writer,
            expected_generation: 0,
            manifest: &cp1,
        })
        .await
        .unwrap();

    // Advance sequence with a no-op delete and emit delta Format 16 cp2 reusing cp1's packed-records/0.
    engine
        .apply(
            &principal,
            &id,
            &writer,
            "noop-delete",
            vec![Mutation::Delete {
                key: "absent-doc".into(),
            }],
        )
        .await
        .unwrap();
    let snap2 = Snapshot {
        cursor: 1025,
        schema: schema_4d.clone(),
        wal_floor: 0,
        slot_cut: None,
        manifest: Some(cp1.clone()),
        wal: vec![],
    };
    let cp2_obj = save_vector_checkpoint_with_options(
        blobs.as_ref(),
        &id,
        &snap2,
        &BTreeSet::new(),
        BTreeMap::new(),
        &budget,
        Some(make_centroids()),
        true,
    )
    .await
    .unwrap()
    .expect("format 16 cp2");
    let cp2 = ManifestRef {
        format_version: FORMAT_VERSION,
        generation: 2,
        indexed_through: 1025,
        object: cp2_obj,
    };
    metadata
        .publish_manifest(PublishManifestRequest {
            id: &id,
            writer: &writer,
            expected_generation: 1,
            manifest: &cp2,
        })
        .await
        .unwrap();

    // Verify cp2 Format 16 closure spans record-dir, centroid-dir, compact-centroids, lexical packs,
    // and cross-UUID packed-records/0 from cp1.
    let cp2_refs = checkpoint_references(blobs.as_ref(), &id, &schema_4d, 1025, &cp2.object)
        .await
        .unwrap();
    let shared_record_page = cp2_refs
        .iter()
        .find(|r| r.key.contains("/packed-records/0"))
        .expect("format 16 packed-records/0")
        .clone();
    let cp1_prefix = cp1.object.key.strip_suffix("manifest").unwrap();
    assert!(
        shared_record_page.key.starts_with(cp1_prefix),
        "cp2 must reuse cp1's packed-records/0 across UUID dirs"
    );
    let record_dir_ref = cp2_refs
        .iter()
        .find(|r| r.key.contains("/record-dir/0"))
        .expect("format 16 record-dir/0")
        .clone();
    assert!(cp2_refs.iter().any(|r| r.key.contains("/centroid-dir/0")));
    assert!(
        cp2_refs
            .iter()
            .any(|r| r.key.contains("/compact-centroids/"))
    );
    #[cfg(feature = "lexical-search")]
    assert!(
        cp2_refs
            .iter()
            .any(|r| r.key.contains("/lexical/packs/0/members"))
    );

    // Retire and delete cp1's manifest so cp1_prefix is no longer in protected_cp_prefixes.
    let ticket = uuid::Uuid::new_v4().to_string();
    engine
        .retire_manifests(&principal, &id, &ticket, &[cp1.generation])
        .await
        .unwrap();
    let _ = metadata.retirement_grace(&id, &ticket).await.unwrap();
    clock.0.fetch_add(1_000_000, Ordering::SeqCst);
    engine
        .delete_retired(&principal, &id, &ticket)
        .await
        .unwrap();
    assert!(blobs.get(&cp1.object).await.is_err());

    // Stage two aged genuine orphans (one under cp1_prefix, one under an unreferenced UUID).
    let orphan_cp1 = blobs
        .put(
            &format!("{cp1_prefix}packed-records/999"),
            Bytes::from_static(b"orphan-in-cp1"),
        )
        .await
        .unwrap();
    let orphan_other = blobs
        .put(
            &format!(
                "v1/tenants/{}/indexes/{}/checkpoints/{}/packed-records/0",
                id.tenant,
                id.index,
                uuid::Uuid::new_v4()
            ),
            Bytes::from_static(b"orphan-other"),
        )
        .await
        .unwrap();
    let orphan_meta = fixture
        .store
        .head(&Path::from(orphan_other.key.clone()))
        .await
        .unwrap();
    let orphan_ms: u64 = orphan_meta
        .last_modified
        .timestamp_millis()
        .try_into()
        .unwrap();
    let aged_now_ms = orphan_ms + ORPHAN_GRACE_MS + 60_000;

    // Complete scan protects every Format 16 leaf + directory chunk while deleting only the 2 orphans.
    let scanner = OrphanScanner::new(blobs.clone(), metadata.clone(), &fixture.namespace).unwrap();
    let report = scanner.scan_index(&id, aged_now_ms).await.unwrap();
    assert_eq!(report.deleted, 2);
    assert!(blobs.get(&orphan_cp1).await.is_err());
    assert!(blobs.get(&orphan_other).await.is_err());
    for protected in &cp2_refs {
        assert!(
            blobs.get(protected).await.is_ok(),
            "Format 16 closure object {} must survive orphan scan",
            protected.key
        );
    }

    // Corrupt/delete cp2's record-dir/0 chunk with a fresh aged orphan present: scan must fail closed (deleted = 0).
    let survivor_orphan = blobs
        .put(
            &format!(
                "v1/tenants/{}/indexes/{}/checkpoints/{}/packed-records/0",
                id.tenant,
                id.index,
                uuid::Uuid::new_v4()
            ),
            Bytes::from_static(b"must-survive"),
        )
        .await
        .unwrap();
    let survivor_meta = fixture
        .store
        .head(&Path::from(survivor_orphan.key.clone()))
        .await
        .unwrap();
    let survivor_ms: u64 = survivor_meta
        .last_modified
        .timestamp_millis()
        .try_into()
        .unwrap();
    fixture
        .store
        .delete(&Path::from(record_dir_ref.key))
        .await
        .unwrap();

    let failed = scanner
        .scan_index(&id, survivor_ms + ORPHAN_GRACE_MS + 60_000)
        .await;
    assert!(
        failed.is_err(),
        "missing record-dir chunk must abort OrphanScanner fail-closed"
    );
    assert!(
        blobs.get(&survivor_orphan).await.is_ok(),
        "fail-closed scan must not delete any orphan when record-dir chunk is unreadable"
    );
}

#[tokio::test]
async fn orphan_scanner_protects_format_16_hierarchical_ivf_and_fails_closed_on_missing_l1_dir() {
    use crate::{
        checkpoint::{
            BuildCentroidTrainingBudget, BuildPageBudget, CentroidBuild, CompactEncoding,
            HierarchicalBuildConfig, checkpoint_references, save_vector_checkpoint_with_options,
        },
        metadata::PublishManifestRequest,
        metrics::Metrics,
        model::{Document, FORMAT_VERSION, IndexSchema, ManifestRef, Metric, Snapshot},
        storage::ORPHAN_GRACE_MS,
    };
    use object_store::{ObjectStoreExt, path::Path};
    use std::collections::{BTreeMap, BTreeSet};

    let fixture = Fixture::new("orphan_hier_ivf").await;
    let id = fixture.id.clone();
    let clock = Arc::new(ManualClock(AtomicU64::new(1_000)));
    let blobs = Arc::new(ObjectStoreBlob::new(fixture.store.clone()));
    let metadata = Arc::new(
        ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None)
            .unwrap()
            .with_clock(clock.clone())
            .with_checkpoint_retention_store(blobs.clone()),
    );
    let engine = Engine::new(metadata.clone(), blobs.clone());
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    engine.create_index(&principal, &id, &schema).await.unwrap();
    let writer = engine
        .claim_writer(&principal, &id, "hier-orphan-writer")
        .await
        .unwrap();

    let mut records = BTreeMap::new();
    let mut mutations = Vec::with_capacity(256);
    for i in 0..256usize {
        let mut vec = vec![0.05_f32; schema.dimension];
        vec[i % schema.dimension] = 1.0 + (i % 4) as f32 * 0.1;
        let key = format!("ho-{i:04}");
        let doc = Document {
            key: key.clone(),
            vector: vec,
            text: None,
            metadata: BTreeMap::from([("group".into(), serde_json::json!(i % 4))]),
        };
        records.insert(
            key,
            crate::model::VersionedDocument {
                sequence: (i + 1) as u64,
                document: doc.clone(),
            },
        );
        mutations.push(Mutation::Upsert { document: doc });
    }
    engine
        .apply(&principal, &id, &writer, "batch-hier", mutations)
        .await
        .unwrap();

    let budget = BuildPageBudget::new(32 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let training_budget =
        BuildCentroidTrainingBudget::new(32 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let options = s3v_index::HierarchicalTrainingOptions {
        l0_clusters: 4,
        l1_per_l0: 4,
        samples_per_centroid: 16,
        ..s3v_index::HierarchicalTrainingOptions::default()
    };
    let centroids = CentroidBuild {
        cpu: Arc::new(tokio::sync::Semaphore::new(2)),
        training_budget,
        encoding: Some(CompactEncoding::Int8),
        local_rerank: true,
        bundle_profile: None,
        scaled: None,
        hierarchical_ivf: Some(HierarchicalBuildConfig {
            options,
            spill_dir: None,
            max_l1_delta_segments: 0,
            columnar_rerank: None,
            write_l0_filter_hints: false,
            allow_text_delta_segments: false,
        }),
    };
    let snap = Snapshot {
        cursor: 256,
        schema: schema.clone(),
        wal_floor: 0,
        slot_cut: None,
        manifest: None,
        wal: vec![],
    };
    let cp_obj = save_vector_checkpoint_with_options(
        blobs.as_ref(),
        &id,
        &snap,
        &BTreeSet::new(),
        records,
        &budget,
        Some(centroids),
        true,
    )
    .await
    .unwrap()
    .expect("hierarchical Format 16 manifest");
    let manifest_ref = ManifestRef {
        format_version: FORMAT_VERSION,
        generation: 1,
        indexed_through: 256,
        object: cp_obj,
    };
    metadata
        .publish_manifest(PublishManifestRequest {
            id: &id,
            writer: &writer,
            expected_generation: 0,
            manifest: &manifest_ref,
        })
        .await
        .unwrap();

    let cp_refs = checkpoint_references(blobs.as_ref(), &id, &schema, 256, &manifest_ref.object)
        .await
        .unwrap();
    let l1_dir_ref = cp_refs
        .iter()
        .find(|r| r.key.contains("/l1-dir/0"))
        .expect("hierarchical l1-dir/0")
        .clone();
    assert!(cp_refs.iter().any(|r| r.key.contains("/l0-centers/")));
    assert!(cp_refs.iter().any(|r| r.key.contains("/l1-centers/")));
    assert!(cp_refs.iter().any(|r| r.key.contains("/l1-postings/")));
    assert!(cp_refs.iter().any(|r| r.key.contains("/l1-rerank/")));

    let orphan_cp = format!(
        "v1/tenants/{}/indexes/{}/checkpoints/{}/l1-dir/99",
        id.tenant,
        id.index,
        uuid::Uuid::new_v4()
    );
    let orphan_ref = blobs
        .put(&orphan_cp, Bytes::from_static(b"orphan-hier"))
        .await
        .unwrap();
    let meta = fixture
        .store
        .head(&Path::from(orphan_ref.key.clone()))
        .await
        .unwrap();
    let orphan_ms: u64 = meta.last_modified.timestamp_millis().try_into().unwrap();

    let scanner = OrphanScanner::new(blobs.clone(), metadata.clone(), &fixture.namespace).unwrap();
    let report = scanner
        .scan_index(&id, orphan_ms + ORPHAN_GRACE_MS + 60_000)
        .await
        .unwrap();
    assert_eq!(report.deleted, 1);
    assert!(blobs.get(&orphan_ref).await.is_err());
    for protected in &cp_refs {
        assert!(
            blobs.get(protected).await.is_ok(),
            "hierarchical Format 16 closure object {} must survive orphan scan",
            protected.key
        );
    }

    // Remove l1-dir/0 and place a fresh aged orphan: scanner must abort fail-closed (deleted = 0).
    let survivor_orphan = blobs
        .put(
            &format!(
                "v1/tenants/{}/indexes/{}/checkpoints/{}/packed-records/0",
                id.tenant,
                id.index,
                uuid::Uuid::new_v4()
            ),
            Bytes::from_static(b"must-survive"),
        )
        .await
        .unwrap();
    let survivor_meta = fixture
        .store
        .head(&Path::from(survivor_orphan.key.clone()))
        .await
        .unwrap();
    let survivor_ms: u64 = survivor_meta
        .last_modified
        .timestamp_millis()
        .try_into()
        .unwrap();
    fixture
        .store
        .delete(&Path::from(l1_dir_ref.key))
        .await
        .unwrap();

    assert!(
        scanner
            .scan_index(&id, survivor_ms + ORPHAN_GRACE_MS + 60_000)
            .await
            .is_err()
    );
    assert!(blobs.get(&survivor_orphan).await.is_ok());
}

#[tokio::test]
async fn orphan_scanner_protects_format_16_l1_delta_segments_and_reused_l2_across_uuids() {
    use crate::{
        checkpoint::{
            BuildCentroidTrainingBudget, BuildPageBudget, CentroidBuild, CompactEncoding,
            HierarchicalBuildConfig, checkpoint_references, save_vector_checkpoint_with_options,
        },
        metadata::PublishManifestRequest,
        metrics::Metrics,
        model::{
            Document, FORMAT_VERSION, IndexSchema, ManifestRef, Metric, Snapshot, VersionedDocument,
        },
        storage::ORPHAN_GRACE_MS,
    };
    use object_store::{ObjectStoreExt, path::Path};
    use std::collections::{BTreeMap, BTreeSet};

    let fixture = Fixture::new("orphan_hier_l1_deltas").await;
    let id = fixture.id.clone();
    let clock = Arc::new(ManualClock(AtomicU64::new(1_000)));
    let blobs = Arc::new(ObjectStoreBlob::new(fixture.store.clone()));
    let metadata = Arc::new(
        ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None)
            .unwrap()
            .with_clock(clock.clone())
            .with_checkpoint_retention_store(blobs.clone()),
    );
    let engine = Engine::new(metadata.clone(), blobs.clone());
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    engine.create_index(&principal, &id, &schema).await.unwrap();
    let writer = engine
        .claim_writer(&principal, &id, "hier-l1-orphan-writer")
        .await
        .unwrap();

    let mut records = BTreeMap::new();
    let mut mutations = Vec::with_capacity(96);
    for i in 1..=96u64 {
        let key = format!("dk-{i:04}");
        let mut vector = vec![0.1f32; 8];
        vector[(i as usize) % 8] = 1.0 + (i as f32) * 0.01;
        let doc = Document {
            key: key.clone(),
            vector,
            metadata: BTreeMap::new(),
            text: None,
        };
        records.insert(
            key,
            VersionedDocument {
                sequence: i,
                document: doc.clone(),
            },
        );
        mutations.push(Mutation::Upsert { document: doc });
    }
    engine
        .apply(&principal, &id, &writer, "batch-l2", mutations)
        .await
        .unwrap();

    let budget = BuildPageBudget::new(16 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let training_budget =
        BuildCentroidTrainingBudget::new(16 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let options = s3v_index::HierarchicalTrainingOptions {
        l0_clusters: 4,
        l1_per_l0: 4,
        samples_per_centroid: 16,
        ..s3v_index::HierarchicalTrainingOptions::default()
    };
    let make_centroids = || CentroidBuild {
        cpu: Arc::new(tokio::sync::Semaphore::new(2)),
        training_budget: training_budget.clone(),
        encoding: Some(CompactEncoding::RaBitQ),
        local_rerank: true,
        bundle_profile: None,
        scaled: None,
        hierarchical_ivf: Some(HierarchicalBuildConfig {
            options,
            spill_dir: None,
            max_l1_delta_segments: 4,
            columnar_rerank: None,
            write_l0_filter_hints: false,
            allow_text_delta_segments: false,
        }),
    };

    // Publish L2 base Format 16 checkpoint (cursor = 96).
    let cp1_obj = save_vector_checkpoint_with_options(
        blobs.as_ref(),
        &id,
        &Snapshot {
            cursor: 96,
            schema: schema.clone(),
            wal_floor: 0,
            slot_cut: None,
            manifest: None,
            wal: vec![],
        },
        &BTreeSet::new(),
        records,
        &budget,
        Some(make_centroids()),
        true,
    )
    .await
    .unwrap()
    .expect("base format 16 checkpoint");
    let cp1_manifest = ManifestRef {
        format_version: FORMAT_VERSION,
        generation: 1,
        indexed_through: 96,
        object: cp1_obj,
    };
    metadata
        .publish_manifest(PublishManifestRequest {
            id: &id,
            writer: &writer,
            expected_generation: 0,
            manifest: &cp1_manifest,
        })
        .await
        .unwrap();

    // Advance catalog cursor beyond 96 and publish L1 delta checkpoint referencing cp1's L2.
    let mut delta_mutations = vec![
        Mutation::Delete {
            key: "dk-0001".into(),
        },
        Mutation::Upsert {
            document: Document {
                key: "dk-0200".into(),
                vector: vec![0.9, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        },
    ];
    for seq in 99..=100u64 {
        let key = format!("dk-020{seq}");
        delta_mutations.push(Mutation::Upsert {
            document: Document {
                key,
                vector: vec![0.3; 8],
                metadata: BTreeMap::new(),
                text: None,
            },
        });
    }
    engine
        .apply(&principal, &id, &writer, "batch-l1-delta", delta_mutations)
        .await
        .unwrap();
    let d_changed = BTreeSet::from(["dk-0001".into(), "dk-0200".into()]);
    let d_upserts = BTreeMap::from([(
        "dk-0200".into(),
        VersionedDocument {
            sequence: 98,
            document: Document {
                key: "dk-0200".into(),
                vector: vec![0.9, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        },
    )]);
    let cp2_obj = save_vector_checkpoint_with_options(
        blobs.as_ref(),
        &id,
        &Snapshot {
            cursor: 100,
            schema: schema.clone(),
            wal_floor: 0,
            slot_cut: None,
            manifest: Some(cp1_manifest),
            wal: vec![],
        },
        &d_changed,
        d_upserts,
        &budget,
        Some(make_centroids()),
        true,
    )
    .await
    .unwrap()
    .expect("l1 delta format 16 checkpoint");
    let cp2_manifest = ManifestRef {
        format_version: FORMAT_VERSION,
        generation: 2,
        indexed_through: 100,
        object: cp2_obj.clone(),
    };
    metadata
        .publish_manifest(PublishManifestRequest {
            id: &id,
            writer: &writer,
            expected_generation: 1,
            manifest: &cp2_manifest,
        })
        .await
        .unwrap();

    let cp2_refs = checkpoint_references(blobs.as_ref(), &id, &schema, 100, &cp2_obj)
        .await
        .unwrap();
    let tomb_ref = cp2_refs
        .iter()
        .find(|r| r.key.contains("/l1-deltas/0/tombstones"))
        .expect("l1 delta tombstone reference")
        .clone();
    assert!(
        cp2_refs
            .iter()
            .any(|r| r.key.contains("/l1-deltas/0/records/0"))
    );
    assert!(cp2_refs.iter().any(|r| r.key.contains("/l0-centers/0")));
    assert!(cp2_refs.iter().any(|r| r.key.contains("/record-dir/0")));

    // Plant an aged unreferenced orphan in another UUID prefix.
    let orphan_ref = blobs
        .put(
            &format!(
                "v1/tenants/{}/indexes/{}/checkpoints/{}/l1-deltas/0/records/0",
                id.tenant,
                id.index,
                uuid::Uuid::new_v4()
            ),
            Bytes::from_static(b"orphan-delta-page"),
        )
        .await
        .unwrap();
    let meta = fixture
        .store
        .head(&Path::from(orphan_ref.key.clone()))
        .await
        .unwrap();
    let orphan_ms: u64 = meta.last_modified.timestamp_millis().try_into().unwrap();

    let scanner = OrphanScanner::new(blobs.clone(), metadata.clone(), &fixture.namespace).unwrap();
    let report = scanner
        .scan_index(&id, orphan_ms + ORPHAN_GRACE_MS + 60_000)
        .await
        .unwrap();
    assert_eq!(report.deleted, 1);
    assert!(blobs.get(&orphan_ref).await.is_err());
    for protected in &cp2_refs {
        assert!(
            blobs.get(protected).await.is_ok(),
            "L1 delta + L2 reused closure object {} must survive orphan scan",
            protected.key
        );
    }

    // Corrupt by deleting the delta tombstone object with an aged orphan present: scan stays fail-safe.
    let survivor_orphan = blobs
        .put(
            &format!(
                "v1/tenants/{}/indexes/{}/checkpoints/{}/l1-deltas/0/records/1",
                id.tenant,
                id.index,
                uuid::Uuid::new_v4()
            ),
            Bytes::from_static(b"must-survive"),
        )
        .await
        .unwrap();
    let survivor_meta = fixture
        .store
        .head(&Path::from(survivor_orphan.key.clone()))
        .await
        .unwrap();
    let survivor_ms: u64 = survivor_meta
        .last_modified
        .timestamp_millis()
        .try_into()
        .unwrap();
    fixture
        .store
        .delete(&Path::from(tomb_ref.key))
        .await
        .unwrap();
    assert!(
        crate::checkpoint::load_checkpoint_with_optional_text(
            blobs.as_ref(),
            &id,
            &schema,
            100,
            &cp2_obj,
        )
        .await
        .is_err(),
        "missing l1 delta tombstone blob must fail closed on read"
    );

    // Corrupt by deleting l1-dir/0 with an aged orphan present: scanner must abort fail-closed.
    let l1_dir_ref = cp2_refs
        .iter()
        .find(|r| r.key.contains("/l1-dir/0"))
        .expect("l1-dir/0 reference")
        .clone();
    fixture
        .store
        .delete(&Path::from(l1_dir_ref.key))
        .await
        .unwrap();
    assert!(
        scanner
            .scan_index(&id, survivor_ms + ORPHAN_GRACE_MS + 60_000)
            .await
            .is_err()
    );
    assert!(blobs.get(&survivor_orphan).await.is_ok());
}

#[tokio::test(start_paused = true)]
async fn active_indexing_budget_tracks_hierarchical_ivf_deadline_and_preserves_short_budgets() {
    use crate::model::{Document, FORMAT_VERSION, IndexSchema, Metric};
    use std::collections::BTreeMap;

    struct SlowManifestPutBlob {
        inner: Arc<dyn BlobStore>,
        delay: Duration,
    }

    #[async_trait]
    impl BlobStore for SlowManifestPutBlob {
        async fn put(&self, key: &str, bytes: Bytes) -> crate::Result<crate::model::ObjectRef> {
            if key.ends_with("/manifest") {
                tokio::time::sleep(self.delay).await;
            }
            self.inner.put(key, bytes).await
        }

        async fn get(&self, reference: &crate::model::ObjectRef) -> crate::Result<Bytes> {
            self.inner.get(reference).await
        }

        async fn prepare_put(&self, key: &str, payload: Bytes) -> crate::Result<PreparedBlob> {
            if key.ends_with("/manifest") {
                tokio::time::sleep(self.delay).await;
            }
            self.inner.prepare_put(key, payload).await
        }

        async fn put_prepared(
            &self,
            prepared: PreparedBlob,
        ) -> crate::Result<crate::model::ObjectRef> {
            self.inner.put_prepared(prepared).await
        }

        async fn delete(
            &self,
            id: &IndexId,
            reference: &crate::model::ObjectRef,
        ) -> crate::Result<()> {
            self.inner.delete(id, reference).await
        }
    }

    let fixture = Fixture::new("maintenance_hier_budget").await;
    let metadata = fixture.slots();
    let catalog = fixture.catalog(metadata.clone());
    let base_store: Arc<dyn BlobStore> = Arc::new(ObjectStoreBlob::new(fixture.store.clone()));
    let slow_store: Arc<dyn BlobStore> = Arc::new(SlowManifestPutBlob {
        inner: base_store.clone(),
        delay: Duration::from_secs(45),
    });

    let hier_options = s3v_index::HierarchicalTrainingOptions {
        target_posting_bytes: 1024,
        l0_clusters: 2,
        l1_per_l0: 2,
        samples_per_centroid: 16,
        max_distance_coordinates: 1_000_000,
        seed: 7,
        ..Default::default()
    };
    let hier_engine = Engine::new(metadata.clone(), slow_store.clone())
        .with_hierarchical_ivf(hier_options)
        .unwrap();
    assert_eq!(
        hier_engine.indexing_item_timeout(),
        Duration::from_secs(300)
    );

    let index_work = ActiveWork::Index {
        writer_owner: "hier-maint",
        cadence: CheckpointCadence {
            min_batches: 1,
            flush: false,
        },
    };
    let default_sched = MaintenanceScheduler::default();
    let eff_default = default_sched.effective_active_budget(&hier_engine, index_work);
    assert_eq!(eff_default.item_timeout, Duration::from_secs(310));
    assert_eq!(eff_default.pass_timeout, Duration::from_secs(325));
    let eff_delete = default_sched.effective_active_budget(&hier_engine, ActiveWork::Delete);
    assert_eq!(eff_delete.item_timeout, Duration::from_secs(30));
    assert_eq!(eff_delete.pass_timeout, Duration::from_secs(90));

    let mut dir_sched = MaintenanceScheduler::default();
    dir_sched.limit_directory_slice(1);
    let eff_dir = dir_sched.effective_active_budget(&hier_engine, index_work);
    assert_eq!(eff_dir.item_timeout, Duration::from_secs(310));
    assert_eq!(eff_dir.pass_timeout, Duration::from_secs(325));

    let mut short_sched = MaintenanceScheduler {
        budget: MaintenanceBudget {
            items: 2,
            catalog_pages: 4,
            item_timeout: Duration::from_secs(5),
            pass_timeout: Duration::from_secs(20),
        },
        ..MaintenanceScheduler::default()
    };
    let eff_short = short_sched.effective_active_budget(&hier_engine, index_work);
    assert_eq!(eff_short.item_timeout, Duration::from_secs(5));
    assert_eq!(eff_short.pass_timeout, Duration::from_secs(20));

    let tenant = "tenant";
    let principal = Principal::local(tenant.into()).unwrap();
    catalog.create_bucket(tenant, "b-hier").await.unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Euclidean,
    };
    let idx_ok = catalog
        .create_index(tenant, "b-hier", "idx-ok", &schema)
        .await
        .unwrap();
    let writer_ok = hier_engine
        .ensure_api_writer(&principal, &idx_ok.id, "w")
        .await
        .unwrap();
    let docs: Vec<_> = (0..8)
        .map(|i| Mutation::Upsert {
            document: Document {
                key: format!("k-{i}"),
                vector: vec![i as f32, 0.0, 0.0, 1.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        })
        .collect();
    hier_engine
        .apply(&principal, &idx_ok.id, &writer_ok, "seed-ok", docs.clone())
        .await
        .unwrap();

    // Short custom budget (<30s) still times out at 5s before the 45s manifest upload finishes.
    short_sched
        .maintain_active(&hier_engine, &catalog, &principal, index_work, &stopped())
        .await
        .unwrap();
    assert!(
        metadata
            .snapshot(&idx_ok.id)
            .await
            .unwrap()
            .manifest
            .is_none(),
        "short custom item_timeout (<30s) must remain unchanged"
    );

    // Separate clean index: default / directory-sliced scheduler honors >= 300s indexing budget and publishes at 45s.
    let fixture_ok = Fixture::new("maintenance_hier_budget_ok").await;
    let metadata_ok = fixture_ok.slots();
    let catalog_ok = fixture_ok.catalog(metadata_ok.clone());
    let base_store_ok: Arc<dyn BlobStore> =
        Arc::new(ObjectStoreBlob::new(fixture_ok.store.clone()));
    let slow_store_ok: Arc<dyn BlobStore> = Arc::new(SlowManifestPutBlob {
        inner: base_store_ok,
        delay: Duration::from_secs(45),
    });
    let hier_engine_ok = Engine::new(metadata_ok.clone(), slow_store_ok)
        .with_hierarchical_ivf(hier_options)
        .unwrap();
    catalog_ok.create_bucket(tenant, "b-hier").await.unwrap();
    let idx_dir = catalog_ok
        .create_index(tenant, "b-hier", "idx-dir", &schema)
        .await
        .unwrap();
    let writer_dir = hier_engine_ok
        .ensure_api_writer(&principal, &idx_dir.id, "w")
        .await
        .unwrap();
    hier_engine_ok
        .apply(&principal, &idx_dir.id, &writer_dir, "seed-dir", docs)
        .await
        .unwrap();

    dir_sched
        .maintain_active(
            &hier_engine_ok,
            &catalog_ok,
            &principal,
            index_work,
            &stopped(),
        )
        .await
        .unwrap();
    let published = metadata_ok.snapshot(&idx_dir.id).await.unwrap();
    let manifest = published
        .manifest
        .expect("hierarchical_ivf indexing must complete across 45s manifest put");
    assert_eq!(manifest.generation, 1);
    assert_eq!(manifest.indexed_through, published.cursor);
}

#[test]
fn sharded_maintenance_cursor_validates_next_shard_hints() {
    let valid =
        br#"[1,{"bucket":"maintenance-test","index":"idx-16","bucket_done":false,"next_shard":8},null]"#;
    let scheduler = MaintenanceScheduler::from_hint("tenant", valid).unwrap();
    assert_eq!(scheduler.active.next_shard, Some(8));
    assert_eq!(scheduler.hint().unwrap(), valid);

    let zero_shard =
        br#"[1,{"bucket":"maintenance-test","index":"idx-16","bucket_done":false,"retry_index":true,"next_shard":0},null]"#;
    let retrying = MaintenanceScheduler::from_hint("tenant", zero_shard).unwrap();
    assert!(retrying.active.retry_index);
    assert_eq!(retrying.active.next_shard, Some(0));

    let max = s3v_format::sharding::MAX_LOGICAL_SHARDS;
    let out_of_bounds = format!(
        r#"[1,{{"bucket":"maintenance-test","index":"idx-16","bucket_done":false,"next_shard":{max}}},null]"#
    );
    for invalid in [
        out_of_bounds.as_str(),
        r#"[1,{"bucket":null,"index":"idx-16","bucket_done":false,"next_shard":1},null]"#,
        r#"[1,{"bucket":"maintenance-test","index":null,"bucket_done":false,"next_shard":1},null]"#,
        r#"[1,{"bucket":"maintenance-test","index":"idx-16","bucket_done":true,"next_shard":1},null]"#,
    ] {
        assert!(
            MaintenanceScheduler::from_hint("tenant", invalid.as_bytes()).is_err(),
            "expected invalid cursor hint to fail: {invalid}"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn sharded_maintenance_checkpoints_and_cleans_all_16_shards_across_budgeted_passes() {
    use crate::catalog::Catalog;
    use crate::model::{Document, FORMAT_VERSION, IndexSchema, Metric};
    use object_store::ObjectStore;
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::Mutex;

    #[derive(Debug)]
    struct ListSpyStore {
        inner: Arc<dyn ObjectStore>,
        listed_shards: Arc<Mutex<BTreeSet<String>>>,
    }

    impl std::fmt::Display for ListSpyStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "ListSpyStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for ListSpyStore {
        async fn put_opts(
            &self,
            location: &object_store::path::Path,
            payload: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }
        async fn put_multipart_opts(
            &self,
            location: &object_store::path::Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }
        async fn get_opts(
            &self,
            location: &object_store::path::Path,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            self.inner.get_opts(location, options).await
        }
        async fn get_ranges(
            &self,
            location: &object_store::path::Path,
            ranges: &[std::ops::Range<u64>],
        ) -> object_store::Result<Vec<bytes::Bytes>> {
            self.inner.get_ranges(location, ranges).await
        }
        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<
                'static,
                object_store::Result<object_store::path::Path>,
            >,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
        {
            self.inner.delete_stream(locations)
        }
        fn list(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            if let Some(path) = prefix {
                let parts: Vec<&str> = path.as_ref().split('/').collect();
                if let ["v1", "tenants", _t, "indexes", shard_id, ..] = parts.as_slice() {
                    self.listed_shards
                        .lock()
                        .unwrap()
                        .insert((*shard_id).to_owned());
                }
            }
            self.inner.list(prefix)
        }
        fn list_with_offset(
            &self,
            prefix: Option<&object_store::path::Path>,
            offset: &object_store::path::Path,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.inner.list_with_offset(prefix, offset)
        }
        async fn list_with_delimiter(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }
        async fn copy_opts(
            &self,
            from: &object_store::path::Path,
            to: &object_store::path::Path,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }
    }

    let fixture = Fixture::new("maintenance_sharded_k16").await;
    let clock = Arc::new(ManualClock(AtomicU64::new(1_000)));
    let metadata = Arc::new(
        ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None)
            .unwrap()
            .with_clock(clock.clone()),
    );
    let catalog = fixture.catalog(metadata.clone());
    let listed_shards = Arc::new(Mutex::new(BTreeSet::new()));
    let spy_store: Arc<dyn ObjectStore> = Arc::new(ListSpyStore {
        inner: fixture.store.clone(),
        listed_shards: listed_shards.clone(),
    });
    let blobs = Arc::new(ObjectStoreBlob::new(spy_store));
    let engine = Engine::new(metadata.clone(), blobs.clone());
    let scanner = Arc::new(
        OrphanScanner::new(blobs, metadata.clone(), &fixture.namespace)
            .unwrap()
            .with_max_listed_per_prefix(64),
    );

    let tenant = "tenant";
    let principal = Principal::local(tenant.into()).unwrap();
    catalog.create_bucket(tenant, "b-sharded").await.unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Euclidean,
    };
    let record = catalog
        .create_sharded_index(tenant, "b-sharded", "idx-16", &schema, Vec::new(), 16)
        .await
        .unwrap();
    let shards = record.effective_shards();
    assert_eq!(shards.len(), 16);

    for (shard_pos, shard_id) in shards.iter().enumerate() {
        let writer = engine
            .ensure_api_writer(&principal, shard_id, "maint-worker")
            .await
            .unwrap();
        let docs = vec![
            Mutation::Upsert {
                document: Document {
                    key: format!("s{shard_pos:02}-a"),
                    vector: vec![shard_pos as f32, 1.0, 0.0, 0.0],
                    metadata: BTreeMap::new(),
                    text: None,
                },
            },
            Mutation::Upsert {
                document: Document {
                    key: format!("s{shard_pos:02}-b"),
                    vector: vec![shard_pos as f32, 0.0, 1.0, 0.0],
                    metadata: BTreeMap::new(),
                    text: None,
                },
            },
        ];
        engine
            .apply(
                &principal,
                shard_id,
                &writer,
                &format!("seed-{shard_pos}"),
                docs,
            )
            .await
            .unwrap();
    }

    let index_work = ActiveWork::Index {
        writer_owner: "maint-worker",
        cadence: CheckpointCadence {
            min_batches: 1,
            flush: false,
        },
    };
    let budget = MaintenanceBudget {
        items: 8,
        catalog_pages: 4,
        item_timeout: Duration::from_secs(30),
        pass_timeout: Duration::from_secs(60),
    };

    // Pass 1 (`budget.items = 8`): checkpoints shards 0..8 and yields WorkLimit with next_shard=Some(8).
    let mut scheduler = MaintenanceScheduler {
        budget,
        orphan_scanner: Some(scanner.clone()),
        ..MaintenanceScheduler::default()
    };
    let mut report1 = MaintenanceReport::default();
    let started1 = Instant::now();
    let outcome1 = scheduler
        .visit_active(
            MaintenanceContext {
                engine: &engine,
                catalog: &catalog,
                principal: &principal,
            },
            index_work,
            &stopped(),
            started1 + budget.pass_timeout,
            started1,
            &mut report1,
        )
        .await
        .unwrap();
    assert!(matches!(outcome1, MaintenanceOutcome::WorkLimit));
    assert_eq!(report1.visited, 8);
    assert_eq!(report1.succeeded, 8);
    assert_eq!(scheduler.active.index.as_deref(), Some("idx-16"));
    assert_eq!(scheduler.active.next_shard, Some(8));

    for shard_id in &shards[..8] {
        assert!(
            metadata
                .snapshot(shard_id)
                .await
                .unwrap()
                .manifest
                .is_some()
        );
    }
    for shard_id in &shards[8..] {
        assert!(
            metadata
                .snapshot(shard_id)
                .await
                .unwrap()
                .manifest
                .is_none()
        );
    }

    // Round-trip cursor via hint()/from_hint() before Pass 2.
    let hint = scheduler.hint().unwrap();
    let mut resumed = MaintenanceScheduler::from_hint(tenant, &hint).unwrap();
    resumed.budget = budget;
    resumed.orphan_scanner = Some(scanner.clone());
    let mut report2 = MaintenanceReport::default();
    let started2 = Instant::now();
    let outcome2 = resumed
        .visit_active(
            MaintenanceContext {
                engine: &engine,
                catalog: &catalog,
                principal: &principal,
            },
            index_work,
            &stopped(),
            started2 + budget.pass_timeout,
            started2,
            &mut report2,
        )
        .await
        .unwrap();
    assert!(matches!(outcome2, MaintenanceOutcome::EndOfCatalog));
    assert_eq!(report2.visited, 8);
    assert_eq!(report2.succeeded, 8);
    assert_eq!(resumed.active.next_shard, None);
    assert_eq!(resumed.active.index, None);

    for shard_id in shards {
        let snap = metadata.snapshot(shard_id).await.unwrap();
        let manifest = snap
            .manifest
            .expect("every shard 0..16 must be checkpointed");
        assert_eq!(manifest.indexed_through, snap.cursor);
    }

    // Advance the metadata clock past every shard's retirement grace deadline so ticket
    // drains complete immediately, then run ActiveWork::Delete across 2 budgeted passes
    // (`items = 8`) to drain tickets across all 16 shards, followed by 2 budgeted passes
    // to orphan-scan all 16 shards.
    for shard_id in shards {
        let view = metadata.lifecycle_view(shard_id).await.unwrap();
        for ticket in view.pending_tickets {
            let deadline = metadata
                .retirement_grace(shard_id, &ticket.ticket_id)
                .await
                .unwrap();
            clock.0.fetch_max(deadline, Ordering::SeqCst);
        }
    }
    for cycle in 0..2usize {
        listed_shards.lock().unwrap().clear();
        let mut del_sched1 = MaintenanceScheduler {
            budget,
            orphan_scanner: Some(scanner.clone()),
            ..MaintenanceScheduler::default()
        };
        let mut del_report1 = MaintenanceReport::default();
        let del_started1 = Instant::now();
        let del_outcome1 = del_sched1
            .visit_active(
                MaintenanceContext {
                    engine: &engine,
                    catalog: &catalog,
                    principal: &principal,
                },
                ActiveWork::Delete,
                &stopped(),
                del_started1 + budget.pass_timeout,
                del_started1,
                &mut del_report1,
            )
            .await
            .unwrap();
        assert!(
            matches!(del_outcome1, MaintenanceOutcome::WorkLimit),
            "delete cycle {cycle} pass 1 expected WorkLimit, got {del_outcome1:?}"
        );
        assert_eq!(del_report1.visited, 8);
        assert_eq!(del_sched1.active.next_shard, Some(8));

        let del_hint = del_sched1.hint().unwrap();
        let mut del_sched2 = MaintenanceScheduler::from_hint(tenant, &del_hint).unwrap();
        del_sched2.budget = budget;
        del_sched2.orphan_scanner = Some(scanner.clone());
        let mut del_report2 = MaintenanceReport::default();
        let del_started2 = Instant::now();
        let del_outcome2 = del_sched2
            .visit_active(
                MaintenanceContext {
                    engine: &engine,
                    catalog: &catalog,
                    principal: &principal,
                },
                ActiveWork::Delete,
                &stopped(),
                del_started2 + budget.pass_timeout,
                del_started2,
                &mut del_report2,
            )
            .await
            .unwrap();
        assert!(
            matches!(del_outcome2, MaintenanceOutcome::EndOfCatalog),
            "delete cycle {cycle} pass 2 expected EndOfCatalog, got {del_outcome2:?}"
        );
        assert_eq!(del_report2.visited, 8);
    }

    let expected_shard_ids: BTreeSet<String> = shards.iter().map(|id| id.index.clone()).collect();
    assert_eq!(*listed_shards.lock().unwrap(), expected_shard_ids);
}

#[tokio::test]
async fn orphan_scanner_paginated_multipass_protects_live_young_and_respects_delete_budget() {
    use crate::storage::{BlobStore, ORPHAN_GRACE_MS};
    use futures::StreamExt;
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
        ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult, path::Path,
    };

    #[derive(Debug)]
    struct TimestampOrFailListStore {
        inner: Arc<crate::object_coordinator::TestStore>,
        young_marker: String,
        shift: Duration,
        fail_after_lists: std::sync::Mutex<Option<usize>>,
    }

    impl TimestampOrFailListStore {
        fn adjust(&self, mut meta: ObjectMeta) -> ObjectMeta {
            if !meta.location.as_ref().contains(&self.young_marker) {
                meta.last_modified -= self.shift;
            }
            meta
        }
    }

    impl std::fmt::Display for TimestampOrFailListStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "TimestampOrFailListStore")
        }
    }

    #[async_trait]
    impl ObjectStore for TimestampOrFailListStore {
        async fn put_opts(
            &self,
            l: &Path,
            p: PutPayload,
            o: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.inner.put_opts(l, p, o).await
        }
        async fn put_multipart_opts(
            &self,
            l: &Path,
            o: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(l, o).await
        }
        async fn get_opts(&self, l: &Path, o: GetOptions) -> object_store::Result<GetResult> {
            let mut res = self.inner.get_opts(l, o).await?;
            res.meta = self.adjust(res.meta);
            Ok(res)
        }
        fn delete_stream(
            &self,
            locs: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locs)
        }
        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            let should_fail = {
                let mut guard = self.fail_after_lists.lock().unwrap();
                match *guard {
                    Some(0) => true,
                    Some(ref mut rem) => {
                        *rem -= 1;
                        false
                    }
                    None => false,
                }
            };
            if should_fail {
                return futures::stream::once(async {
                    Err(object_store::Error::Generic {
                        store: "TimestampOrFailListStore",
                        source: Box::new(std::io::Error::other("injected paginated list error")),
                    })
                })
                .boxed();
            }
            let young_marker = self.young_marker.clone();
            let shift = self.shift;
            self.inner
                .list(prefix)
                .map(move |item| {
                    item.map(|mut meta| {
                        if !meta.location.as_ref().contains(&young_marker) {
                            meta.last_modified -= shift;
                        }
                        meta
                    })
                })
                .boxed()
        }
        async fn list_with_delimiter(&self, p: Option<&Path>) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(p).await
        }
        async fn copy_opts(&self, f: &Path, t: &Path, o: CopyOptions) -> object_store::Result<()> {
            self.inner.copy_opts(f, t, o).await
        }
    }

    for (case_name, max_listed, max_deletes) in [
        ("page_1_full_deletes", 1usize, 256usize),
        ("page_3_full_deletes", 3usize, 256usize),
        ("page_5_delete_cap_1_mid_page", 5usize, 1usize),
    ] {
        let fixture = Fixture::new("orphan_paginated").await;
        let id = fixture.id.clone();
        let young_uuid = uuid::Uuid::new_v4().to_string();
        let shift = Duration::from_millis(ORPHAN_GRACE_MS + 60_000);
        let wrapped_store = Arc::new(TimestampOrFailListStore {
            inner: fixture.store.clone(),
            young_marker: young_uuid.clone(),
            shift,
            fail_after_lists: std::sync::Mutex::new(None),
        });
        let blobs = Arc::new(ObjectStoreBlob::new(wrapped_store.clone()));
        let metadata =
            Arc::new(ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None).unwrap());
        let engine =
            Engine::new(metadata.clone(), blobs.clone()).with_vector_only_checkpoints(true);
        let principal = Principal::local(id.tenant.clone()).unwrap();
        engine
            .create_index(&principal, &id, &schema())
            .await
            .unwrap();
        let writer = engine
            .claim_writer(&principal, &id, "paginated-orphan-writer")
            .await
            .unwrap();
        engine
            .apply(
                &principal,
                &id,
                &writer,
                "seed-req",
                vec![Mutation::Upsert {
                    document: crate::model::Document {
                        key: "doc-live".into(),
                        vector: vec![1.0, 0.0],
                        metadata: Default::default(),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();
        let cp = engine
            .checkpoint(&principal, &id, &writer, 0)
            .await
            .unwrap();

        // Stage 11 aged checkpoint orphans + 2 young checkpoint orphans (>10 checkpoint objects total).
        let mut aged_orphans = Vec::new();
        for i in 0..11usize {
            let key = format!(
                "v1/tenants/{}/indexes/{}/checkpoints/{}/packed-records/{i}",
                id.tenant,
                id.index,
                uuid::Uuid::new_v4()
            );
            aged_orphans.push(
                blobs
                    .put(&key, Bytes::from(format!("aged-orphan-{i}")))
                    .await
                    .unwrap(),
            );
        }
        let mut young_orphans = Vec::new();
        for i in 0..2usize {
            let key = format!(
                "v1/tenants/{}/indexes/{}/checkpoints/{young_uuid}/packed-records/{i}",
                id.tenant, id.index
            );
            young_orphans.push(
                blobs
                    .put(&key, Bytes::from(format!("young-orphan-{i}")))
                    .await
                    .unwrap(),
            );
        }

        let now_ms = u64::try_from(
            fixture
                .store
                .head(&Path::from(young_orphans[0].key.clone()))
                .await
                .unwrap()
                .last_modified
                .timestamp_millis(),
        )
        .unwrap();

        let scanner = OrphanScanner::new(blobs.clone(), metadata.clone(), &fixture.namespace)
            .unwrap()
            .with_max_listed_per_prefix(max_listed)
            .with_max_deletes_per_scan(max_deletes);

        // Inject a list failure mid-cycle after pass1: must Err without advancing cursor.
        let pass1 = scanner.scan_index(&id, now_ms).await.unwrap();
        assert!(pass1.truncated, "{case_name}: pass1 must be truncated");
        let cursor_before_fail = scanner.load_cursor(&id);
        *wrapped_store.fail_after_lists.lock().unwrap() = Some(0);
        let err = scanner.scan_index(&id, now_ms).await;
        assert!(
            err.is_err(),
            "{case_name}: injected list error must fail closed"
        );
        assert_eq!(
            scanner.load_cursor(&id),
            cursor_before_fail,
            "{case_name}: list error must not advance cursor"
        );
        *wrapped_store.fail_after_lists.lock().unwrap() = None;

        // Resume across passes until the full 4-prefix cycle wraps back to (0, None).
        let mut total_deleted = pass1.deleted;
        let mut passes = 1usize;
        let mut finished = false;
        for _ in 0..64 {
            let report = scanner.scan_index(&id, now_ms).await.unwrap();
            total_deleted += report.deleted;
            passes += 1;
            assert!(
                report.deleted <= max_deletes,
                "{case_name}: exceeded max_deletes_per_scan"
            );
            if !report.truncated {
                finished = true;
                break;
            }
            assert_ne!(
                scanner.load_cursor(&id),
                OrphanScanCursor::default(),
                "{case_name}: truncated pass should preserve non-initial cursor"
            );
        }
        assert!(finished, "{case_name}: paginated scan must complete cycle");
        assert!(passes >= 2, "{case_name}: expected multi-pass pagination");
        assert_eq!(
            scanner.load_cursor(&id),
            OrphanScanCursor::default(),
            "{case_name}: completed cycle must wrap cursor to (0, None)"
        );
        assert_eq!(
            total_deleted,
            aged_orphans.len(),
            "{case_name}: must reclaim all 11 aged orphans without skipping mid-page"
        );

        for orphan in &aged_orphans {
            assert!(
                blobs.get(orphan).await.is_err(),
                "{case_name}: aged orphan {} should be deleted",
                orphan.key
            );
        }
        for young in &young_orphans {
            assert!(
                blobs.get(young).await.is_ok(),
                "{case_name}: young orphan {} must survive",
                young.key
            );
        }
        assert!(
            blobs.get(&cp.object).await.is_ok(),
            "{case_name}: live checkpoint manifest must survive"
        );
        let live_doc = engine.read(&principal, &id).await.unwrap();
        assert_eq!(live_doc.records["doc-live"].document.vector, vec![1.0, 0.0]);
    }
}

#[test]
fn orphan_scanner_cursor_map_stays_bounded() {
    let store = Arc::new(crate::object_coordinator::TestStore::new());
    let blobs = Arc::new(ObjectStoreBlob::new(store.clone()));
    let metadata = Arc::new(ObjectMetadata::new(store, "ns", None).unwrap());
    let scanner = OrphanScanner::new(blobs, metadata, "ns").unwrap();

    for i in 0..(MAX_ORPHAN_SCAN_CURSORS + 128) {
        let id = IndexId {
            tenant: "t".into(),
            index: format!("idx-{i}"),
        };
        scanner.store_cursor(
            &id,
            OrphanScanCursor {
                prefix_idx: 1,
                after_key: Some(format!("k-{i}")),
            },
        );
    }
    assert_eq!(scanner.cursors.lock().len(), MAX_ORPHAN_SCAN_CURSORS);
}

#[tokio::test]
async fn orphan_scanner_protects_hierarchical_posting_filters_and_reclaims_aged_filter_orphan() {
    use crate::{
        checkpoint::{
            BuildCentroidTrainingBudget, BuildPageBudget, CentroidBuild, CompactEncoding,
            HierarchicalBuildConfig, checkpoint_references, save_vector_checkpoint_with_options,
        },
        metadata::PublishManifestRequest,
        metrics::Metrics,
        model::{Document, FORMAT_VERSION, IndexSchema, ManifestRef, Metric, Snapshot},
        storage::ORPHAN_GRACE_MS,
    };
    use object_store::{ObjectStoreExt, path::Path};
    use std::collections::{BTreeMap, BTreeSet};

    let fixture = Fixture::new("orphan_hier_pf").await;
    let id = fixture.id.clone();
    let clock = Arc::new(ManualClock(AtomicU64::new(1_000)));
    let blobs = Arc::new(ObjectStoreBlob::new(fixture.store.clone()));
    let metadata = Arc::new(
        ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None)
            .unwrap()
            .with_clock(clock.clone())
            .with_checkpoint_retention_store(blobs.clone()),
    );
    let engine = Engine::new(metadata.clone(), blobs.clone());
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 32,
        metric: Metric::Cosine,
    };
    engine.create_index(&principal, &id, &schema).await.unwrap();
    let writer = engine
        .claim_writer(&principal, &id, "hier-pf-orphan-writer")
        .await
        .unwrap();

    let mut records = BTreeMap::new();
    let mut mutations = Vec::with_capacity(256);
    for i in 0..256usize {
        let mut vec = vec![0.05_f32; schema.dimension];
        vec[i % schema.dimension] = 1.0 + (i % 4) as f32 * 0.1;
        let key = format!("pf-{i:04}");
        let doc = Document {
            key: key.clone(),
            vector: vec,
            text: None,
            metadata: BTreeMap::from([
                ("group".into(), serde_json::json!(i % 4)),
                (
                    "tier".into(),
                    serde_json::json!(if i % 5 == 0 { "gold" } else { "std" }),
                ),
            ]),
        };
        records.insert(
            key,
            crate::model::VersionedDocument {
                sequence: (i + 1) as u64,
                document: doc.clone(),
            },
        );
        mutations.push(Mutation::Upsert { document: doc });
    }
    engine
        .apply(&principal, &id, &writer, "batch-hier-pf", mutations)
        .await
        .unwrap();

    let budget = BuildPageBudget::new(32 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let training_budget =
        BuildCentroidTrainingBudget::new(32 * 1024 * 1024, Arc::new(Metrics::default())).unwrap();
    let options = s3v_index::HierarchicalTrainingOptions {
        l0_clusters: 4,
        l1_per_l0: 2,
        samples_per_centroid: 16,
        colocated_max_bytes: None,
        ..s3v_index::HierarchicalTrainingOptions::default()
    };
    let centroids = CentroidBuild {
        cpu: Arc::new(tokio::sync::Semaphore::new(2)),
        training_budget,
        encoding: Some(CompactEncoding::ExRaBitQ4),
        local_rerank: true,
        bundle_profile: None,
        scaled: None,
        hierarchical_ivf: Some(HierarchicalBuildConfig {
            options,
            spill_dir: None,
            max_l1_delta_segments: 0,
            columnar_rerank: Some(s3v_format::VectorStoragePrecision::F16),
            write_l0_filter_hints: false,
            allow_text_delta_segments: false,
        }),
    };
    let snap = Snapshot {
        cursor: 256,
        schema: schema.clone(),
        wal_floor: 0,
        slot_cut: None,
        manifest: None,
        wal: vec![],
    };
    let cp_obj = save_vector_checkpoint_with_options(
        blobs.as_ref(),
        &id,
        &snap,
        &BTreeSet::new(),
        records,
        &budget,
        Some(centroids),
        true,
    )
    .await
    .unwrap()
    .expect("hierarchical checkpoint with posting filters");
    let manifest_ref = ManifestRef {
        format_version: FORMAT_VERSION,
        generation: 1,
        indexed_through: 256,
        object: cp_obj,
    };
    metadata
        .publish_manifest(PublishManifestRequest {
            id: &id,
            writer: &writer,
            expected_generation: 0,
            manifest: &manifest_ref,
        })
        .await
        .unwrap();

    let cp_refs = checkpoint_references(blobs.as_ref(), &id, &schema, 256, &manifest_ref.object)
        .await
        .unwrap();
    let filter_refs: Vec<_> = cp_refs
        .iter()
        .filter(|r| r.key.contains("/l1-filters/"))
        .collect();
    assert!(
        !filter_refs.is_empty(),
        "checkpoint_references must cover live l1-filters objects"
    );

    let orphan_filter_key = format!(
        "v1/tenants/{}/indexes/{}/checkpoints/{}/l1-filters/99",
        id.tenant,
        id.index,
        uuid::Uuid::new_v4()
    );
    let orphan_ref = blobs
        .put(&orphan_filter_key, Bytes::from_static(b"orphan-filter"))
        .await
        .unwrap();
    let meta = fixture
        .store
        .head(&Path::from(orphan_ref.key.clone()))
        .await
        .unwrap();
    let orphan_ms: u64 = meta.last_modified.timestamp_millis().try_into().unwrap();

    let scanner = OrphanScanner::new(blobs.clone(), metadata.clone(), &fixture.namespace).unwrap();
    let report = scanner
        .scan_index(&id, orphan_ms + ORPHAN_GRACE_MS + 60_000)
        .await
        .unwrap();
    assert_eq!(report.deleted, 1);
    assert!(blobs.get(&orphan_ref).await.is_err());
    for protected in &filter_refs {
        assert!(
            blobs.get(protected).await.is_ok(),
            "live posting filter {} must survive orphan scan",
            protected.key
        );
    }
}

#[tokio::test]
async fn dirty_compaction_inline_drains_pending_retirement_tickets() {
    let cadence = CheckpointCadence {
        min_batches: 1,
        flush: false,
    };

    // Part A: when grace deadlines have elapsed, dirty-shard compactions inline-drain
    // accumulated tickets instead of letting pending_tickets grow monotonically.
    let fixture = Fixture::new("dirty-ticket-drain-expired").await;
    let clock = Arc::new(ManualClock(AtomicU64::new(1_000)));
    let blobs = Arc::new(ObjectStoreBlob::new(fixture.store.clone()));
    let metadata = Arc::new(
        ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None)
            .unwrap()
            .with_clock(clock.clone())
            .with_prompt_retirement_grace(true)
            .with_checkpoint_retention_store(blobs.clone()),
    );
    let id = fixture.id.clone();
    let s = schema();
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let engine = Engine::new(metadata.clone(), blobs.clone()).with_vector_only_checkpoints(true);
    engine.create_index(&principal, &id, &s).await.unwrap();
    let writer = engine
        .claim_writer(&principal, &id, "dirty-drain-writer")
        .await
        .unwrap();
    for step in 0..12u64 {
        engine
            .apply(
                &principal,
                &id,
                &writer,
                &format!("dirty-write-{step}"),
                vec![Mutation::Upsert {
                    document: crate::model::Document {
                        key: format!("doc-{step}"),
                        vector: vec![1.0, (step as f32) * 0.01],
                        metadata: Default::default(),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();
        let existing = metadata.lifecycle_view(&id).await.unwrap();
        for ticket in &existing.pending_tickets {
            let deadline = metadata
                .retirement_grace(&id, &ticket.ticket_id)
                .await
                .unwrap();
            clock.0.fetch_max(deadline, Ordering::SeqCst);
        }
        let (tick, _) = engine
            .open_worker_cycle_observed(&principal, &id, "dirty-drain-writer", Some(cadence))
            .await
            .unwrap();
        assert!(tick.unwrap().manifest.is_some());
    }
    let view = metadata.lifecycle_view(&id).await.unwrap();
    assert!(
        view.pending_tickets.len() < 8,
        "dirty compaction must inline-drain expired pending retirement tickets, saw {}",
        view.pending_tickets.len()
    );

    // Part B: young tickets whose grace deadline has NOT elapsed must NOT block
    // dirty-shard compaction; the cycle completes promptly and leaves them pending.
    let young_fixture = Fixture::new("dirty-ticket-drain-young").await;
    let young_clock = Arc::new(ManualClock(AtomicU64::new(1_000)));
    let young_blobs = Arc::new(ObjectStoreBlob::new(young_fixture.store.clone()));
    let young_metadata = Arc::new(
        ObjectMetadata::new(young_fixture.store.clone(), &young_fixture.namespace, None)
            .unwrap()
            .with_clock(young_clock.clone())
            .with_prompt_retirement_grace(true)
            .with_checkpoint_retention_store(young_blobs.clone()),
    );
    let young_id = young_fixture.id.clone();
    let young_engine =
        Engine::new(young_metadata.clone(), young_blobs.clone()).with_vector_only_checkpoints(true);
    young_engine
        .create_index(&principal, &young_id, &s)
        .await
        .unwrap();
    let young_writer = young_engine
        .claim_writer(&principal, &young_id, "dirty-young-writer")
        .await
        .unwrap();
    let started = std::time::Instant::now();
    for step in 0..6u64 {
        young_engine
            .apply(
                &principal,
                &young_id,
                &young_writer,
                &format!("young-write-{step}"),
                vec![Mutation::Upsert {
                    document: crate::model::Document {
                        key: format!("young-doc-{step}"),
                        vector: vec![1.0, (step as f32) * 0.01],
                        metadata: Default::default(),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();
        let (tick, _) = tokio::time::timeout(
            std::time::Duration::from_secs(3),
            young_engine.open_worker_cycle_observed(
                &principal,
                &young_id,
                "dirty-young-writer",
                Some(cadence),
            ),
        )
        .await
        .expect("dirty compaction must not block waiting on young retirement grace")
        .unwrap();
        assert!(tick.unwrap().manifest.is_some());
    }
    assert!(
        started.elapsed() < std::time::Duration::from_secs(5),
        "young-ticket dirty compactions took {:?}, expected prompt return",
        started.elapsed()
    );
    let young_view = young_metadata.lifecycle_view(&young_id).await.unwrap();
    assert!(
        !young_view.pending_tickets.is_empty(),
        "young tickets whose grace has not elapsed must remain pending"
    );
}

#[derive(Debug)]
struct CountingGetObjectStore {
    inner: Arc<dyn object_store::ObjectStore>,
    get_calls: AtomicU64,
    put_calls: AtomicU64,
    put_bytes: AtomicU64,
}

impl CountingGetObjectStore {
    fn new(inner: Arc<dyn object_store::ObjectStore>) -> Self {
        Self {
            inner,
            get_calls: AtomicU64::new(0),
            put_calls: AtomicU64::new(0),
            put_bytes: AtomicU64::new(0),
        }
    }

    fn take_gets(&self) -> u64 {
        self.get_calls.swap(0, Ordering::SeqCst)
    }

    fn take_puts(&self) -> u64 {
        self.put_calls.swap(0, Ordering::SeqCst)
    }

    fn take_put_bytes(&self) -> u64 {
        self.put_bytes.swap(0, Ordering::SeqCst)
    }
}

impl std::fmt::Display for CountingGetObjectStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CountingGetObjectStore")
    }
}

#[async_trait]
impl object_store::ObjectStore for CountingGetObjectStore {
    async fn put_opts(
        &self,
        location: &object_store::path::Path,
        payload: object_store::PutPayload,
        opts: object_store::PutOptions,
    ) -> object_store::Result<object_store::PutResult> {
        let len = payload.content_length() as u64;
        let res = self.inner.put_opts(location, payload, opts).await?;
        self.put_calls.fetch_add(1, Ordering::SeqCst);
        self.put_bytes.fetch_add(len, Ordering::SeqCst);
        Ok(res)
    }

    async fn put_multipart_opts(
        &self,
        location: &object_store::path::Path,
        opts: object_store::PutMultipartOptions,
    ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &object_store::path::Path,
        opts: object_store::GetOptions,
    ) -> object_store::Result<object_store::GetResult> {
        let is_head = opts.head;
        let res = self.inner.get_opts(location, opts).await?;
        if !is_head {
            self.get_calls.fetch_add(1, Ordering::SeqCst);
        }
        Ok(res)
    }

    async fn get_ranges(
        &self,
        location: &object_store::path::Path,
        ranges: &[std::ops::Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        self.get_calls.fetch_add(1, Ordering::SeqCst);
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<
            'static,
            object_store::Result<object_store::path::Path>,
        >,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> object_store::Result<object_store::ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &object_store::path::Path,
        to: &object_store::path::Path,
        opts: object_store::CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, opts).await
    }
}

/// Accelerated regression test reproducing the 8-hour `1.5.61` soak retirement-ticket
/// backlog in seconds via `ManualClock` and verifying that `1.5.62` keeps pending
/// tickets, retained manifests, lifecycle jobs, and query GET counts strictly bounded
/// both during sustained dirty compaction and after recovering from a deep backlog.
#[tokio::test]
async fn accelerated_dirty_compaction_prevents_and_recovers_retirement_ticket_backlog() {
    let cadence = CheckpointCadence {
        min_batches: 1,
        flush: false,
    };
    let s = schema();

    // Part A: 40 accelerated dirty-compaction cycles with grace deadlines elapsed.
    let fixture = Fixture::new("accel-ticket-backlog-steady").await;
    let counted = Arc::new(CountingGetObjectStore::new(fixture.store.clone()));
    let clock = Arc::new(ManualClock(AtomicU64::new(1_000)));
    let blobs = Arc::new(ObjectStoreBlob::new(counted.clone()));
    let metadata = Arc::new(
        ObjectMetadata::new(counted.clone(), &fixture.namespace, None)
            .unwrap()
            .with_clock(clock.clone())
            .with_prompt_retirement_grace(true)
            .with_checkpoint_retention_store(blobs.clone()),
    );
    let id = fixture.id.clone();
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let engine = Engine::new(metadata.clone(), blobs.clone()).with_vector_only_checkpoints(true);
    engine.create_index(&principal, &id, &s).await.unwrap();
    let writer = engine
        .claim_writer(&principal, &id, "accel-steady-writer")
        .await
        .unwrap();

    let mut max_pending = 0usize;
    let mut max_retained_manifests = 0usize;
    let mut max_jobs = 0usize;
    let mut query_gets = Vec::with_capacity(40);
    for step in 0..40u64 {
        engine
            .apply(
                &principal,
                &id,
                &writer,
                &format!("accel-steady-write-{step}"),
                vec![Mutation::Upsert {
                    document: crate::model::Document {
                        key: format!("doc-{step}"),
                        vector: vec![1.0, (step as f32) * 0.01],
                        metadata: Default::default(),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();
        let existing = metadata.lifecycle_view(&id).await.unwrap();
        for ticket in &existing.pending_tickets {
            let deadline = metadata
                .retirement_grace(&id, &ticket.ticket_id)
                .await
                .unwrap();
            clock.0.fetch_max(deadline, Ordering::SeqCst);
        }
        let (tick, _) = tokio::time::timeout(
            Duration::from_secs(5),
            engine.open_worker_cycle_observed(
                &principal,
                &id,
                "accel-steady-writer",
                Some(cadence),
            ),
        )
        .await
        .expect("accelerated steady dirty compaction timed out")
        .unwrap();
        assert!(tick.unwrap().manifest.is_some());

        let view = metadata.lifecycle_view(&id).await.unwrap();
        max_pending = max_pending.max(view.pending_tickets.len());
        max_retained_manifests = max_retained_manifests.max(view.retained_manifests.len());
        max_jobs = max_jobs.max(view.jobs.len());
        assert!(
            view.pending_tickets.len() <= 8,
            "step {step}: pending_tickets grew to {} (expected <= 8)",
            view.pending_tickets.len()
        );

        let _ = counted.take_gets();
        let res = engine
            .search(&principal, &id, &[1.0, (step as f32) * 0.01], 1, None)
            .await
            .unwrap();
        assert!(
            !res.hits.is_empty(),
            "step {step}: expected committed document in search results"
        );
        query_gets.push(counted.take_gets());
    }
    assert!(
        max_retained_manifests < 24,
        "retained_manifests drifted unboundedly: max={max_retained_manifests}"
    );
    assert!(
        max_jobs < 24,
        "lifecycle jobs drifted unboundedly: max={max_jobs}"
    );
    let early_avg: u64 = query_gets[4..10].iter().sum::<u64>() / 6;
    let late_avg: u64 = query_gets[34..40].iter().sum::<u64>() / 6;
    assert!(
        late_avg <= early_avg + 2,
        "query GET count drifted with churn: early_avg={early_avg} late_avg={late_avg}"
    );
    let final_view = metadata.lifecycle_view(&id).await.unwrap();
    assert!(
        final_view.pending_tickets.len() < 8,
        "final pending_tickets={}",
        final_view.pending_tickets.len()
    );

    // Part B: Intentionally build a deep backlog with frozen clock, then advance grace
    // and verify dirty-shard compactions recover promptly in <= 4 cycles.
    let rec_fixture = Fixture::new("accel-ticket-backlog-recovery").await;
    let rec_clock = Arc::new(ManualClock(AtomicU64::new(1_000)));
    let rec_blobs = Arc::new(ObjectStoreBlob::new(rec_fixture.store.clone()));
    let rec_metadata = Arc::new(
        ObjectMetadata::new(rec_fixture.store.clone(), &rec_fixture.namespace, None)
            .unwrap()
            .with_clock(rec_clock.clone())
            .with_prompt_retirement_grace(true)
            .with_checkpoint_retention_store(rec_blobs.clone()),
    );
    let rec_id = rec_fixture.id.clone();
    let rec_engine =
        Engine::new(rec_metadata.clone(), rec_blobs.clone()).with_vector_only_checkpoints(true);
    rec_engine
        .create_index(&principal, &rec_id, &s)
        .await
        .unwrap();
    let rec_writer = rec_engine
        .claim_writer(&principal, &rec_id, "accel-recovery-writer")
        .await
        .unwrap();
    for step in 0..24u64 {
        rec_engine
            .apply(
                &principal,
                &rec_id,
                &rec_writer,
                &format!("accel-backlog-write-{step}"),
                vec![Mutation::Upsert {
                    document: crate::model::Document {
                        key: format!("backlog-doc-{step}"),
                        vector: vec![1.0, (step as f32) * 0.01],
                        metadata: Default::default(),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();
        let (tick, _) = tokio::time::timeout(
            Duration::from_secs(3),
            rec_engine.open_worker_cycle_observed(
                &principal,
                &rec_id,
                "accel-recovery-writer",
                Some(cadence),
            ),
        )
        .await
        .expect("frozen-clock dirty compaction must not block on young tickets")
        .unwrap();
        assert!(tick.unwrap().manifest.is_some());
    }
    let before_recovery = rec_metadata.lifecycle_view(&rec_id).await.unwrap();
    assert!(
        before_recovery.pending_tickets.len() >= 16,
        "expected deep frozen-clock backlog >= 16 tickets, saw {}",
        before_recovery.pending_tickets.len()
    );

    // Advance clock past every pending ticket's grace deadline.
    for ticket in &before_recovery.pending_tickets {
        let deadline = rec_metadata
            .retirement_grace(&rec_id, &ticket.ticket_id)
            .await
            .unwrap();
        rec_clock.0.fetch_max(deadline, Ordering::SeqCst);
    }
    let before_ids: std::collections::HashSet<String> = before_recovery
        .pending_tickets
        .iter()
        .map(|t| t.ticket_id.clone())
        .collect();
    for step in 24..28u64 {
        rec_engine
            .apply(
                &principal,
                &rec_id,
                &rec_writer,
                &format!("accel-recover-write-{step}"),
                vec![Mutation::Upsert {
                    document: crate::model::Document {
                        key: format!("recover-doc-{step}"),
                        vector: vec![1.0, (step as f32) * 0.01],
                        metadata: Default::default(),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();
        let (tick, _) = tokio::time::timeout(
            Duration::from_secs(3),
            rec_engine.open_worker_cycle_observed(
                &principal,
                &rec_id,
                "accel-recovery-writer",
                Some(cadence),
            ),
        )
        .await
        .expect("backlog recovery dirty compaction timed out")
        .unwrap();
        assert!(tick.unwrap().manifest.is_some());
    }
    let after_recovery = rec_metadata.lifecycle_view(&rec_id).await.unwrap();
    let stale_remaining = after_recovery
        .pending_tickets
        .iter()
        .filter(|t| before_ids.contains(&t.ticket_id))
        .count();
    assert_eq!(
        stale_remaining,
        0,
        "all {} pre-existing expired tickets must drain within 4 cycles, {} remained",
        before_ids.len(),
        stale_remaining
    );
    assert!(
        after_recovery.pending_tickets.len() <= 8,
        "deep backlog must recover to <= 8 pending tickets (newly minted young tickets only) in <= 4 cycles, saw {} (before={})",
        after_recovery.pending_tickets.len(),
        before_recovery.pending_tickets.len()
    );
    assert!(
        after_recovery.retained_manifests.len() <= before_recovery.retained_manifests.len(),
        "retained_manifests grew during recovery: before={} after={}",
        before_recovery.retained_manifests.len(),
        after_recovery.retained_manifests.len()
    );
    let rec_res = rec_engine
        .search(&principal, &rec_id, &[1.0, 0.27], 1, None)
        .await
        .unwrap();
    assert!(!rec_res.hits.is_empty());
}

#[tokio::test(start_paused = true)]
async fn retired_worker_cycle_stops_cleanly_at_soft_deadline_without_cancelling() {
    let composition = retirement_case(1, None).await;
    let id = &composition.records[0].id;
    let principal = &composition.principal;

    // Already-expired soft_deadline returns Ok(completed: false) instead of timing out/cancelling.
    let expired = tokio::time::Instant::now();
    let res = composition
        .engine
        .retired_worker_cycle_with_deadline(principal, id, None, Some(expired))
        .await
        .expect("expired soft deadline must return clean partial result, not timeout");
    assert!(
        !res.completed,
        "expired soft deadline must report incomplete"
    );

    // Generous soft_deadline completes cleanly.
    let generous = tokio::time::Instant::now() + Duration::from_secs(60);
    let done = composition
        .engine
        .retired_worker_cycle_with_deadline(principal, id, None, Some(generous))
        .await
        .expect("generous soft deadline must finish cleanly");
    assert!(done.pending_tickets == 0 || !done.completed);
}

#[tokio::test(start_paused = true)]
async fn accelerated_trickle_compaction_amplification_and_retirement_drain() {
    use crate::resource_policy::ResourcePolicy;

    async fn run_trickle_scenario(
        label: &str,
        small_wal_age_limit: Duration,
    ) -> (usize, u64, u64, usize) {
        let fixture = Fixture::new(label).await;
        let counted = Arc::new(CountingGetObjectStore::new(fixture.store.clone()));
        let clock = Arc::new(ManualClock(AtomicU64::new(1_000)));
        let blobs = Arc::new(ObjectStoreBlob::new(counted.clone()));
        let metadata = Arc::new(
            ObjectMetadata::new(counted.clone(), &fixture.namespace, None)
                .unwrap()
                .with_clock(clock.clone())
                .with_prompt_retirement_grace(true)
                .with_checkpoint_retention_store(blobs.clone()),
        );
        let id = fixture.id.clone();
        let principal = Principal::local(id.tenant.clone()).unwrap();
        let mut policy = ResourcePolicy::default();
        policy.compaction.small_wal_age_limit = small_wal_age_limit;
        let engine = Engine::new(metadata.clone(), blobs.clone())
            .with_vector_only_checkpoints(true)
            .with_resource_policy(policy);
        let s = schema();
        engine.create_index(&principal, &id, &s).await.unwrap();
        let writer = engine
            .claim_writer(&principal, &id, "trickle-amp-writer")
            .await
            .unwrap();

        // Seed initial document and materialize the baseline checkpoint (step 0).
        engine
            .apply(
                &principal,
                &id,
                &writer,
                "trickle-seed-0",
                vec![Mutation::Upsert {
                    document: crate::model::Document {
                        key: "seed-doc-0".into(),
                        vector: vec![1.0, 0.0],
                        metadata: Default::default(),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();
        let seed_tick = engine
            .open_worker_cycle_observed(
                &principal,
                &id,
                "trickle-amp-writer",
                Some(CheckpointCadence {
                    min_batches: 16,
                    flush: true,
                }),
            )
            .await
            .unwrap()
            .0
            .unwrap();
        assert!(seed_tick.manifest.is_some());

        // Reset counters after seed so we measure only the 40 trickle steps.
        let _ = counted.take_puts();
        let _ = counted.take_put_bytes();

        let cadence = CheckpointCadence {
            min_batches: 16,
            flush: false,
        };
        let mut compactions = 0usize;
        for step in 1..=40u64 {
            engine
                .apply(
                    &principal,
                    &id,
                    &writer,
                    &format!("trickle-write-{step}"),
                    vec![Mutation::Upsert {
                        document: crate::model::Document {
                            key: format!("trickle-doc-{step}"),
                            vector: vec![1.0, (step as f32) * 0.01],
                            metadata: Default::default(),
                            text: None,
                        },
                    }],
                )
                .await
                .unwrap();

            let existing = metadata.lifecycle_view(&id).await.unwrap();
            for ticket in &existing.pending_tickets {
                let deadline = metadata
                    .retirement_grace(&id, &ticket.ticket_id)
                    .await
                    .unwrap();
                clock.0.fetch_max(deadline, Ordering::SeqCst);
            }

            tokio::time::advance(Duration::from_secs(16)).await;

            let (tick, _) = engine
                .open_worker_cycle_observed(&principal, &id, "trickle-amp-writer", Some(cadence))
                .await
                .unwrap();
            if tick.and_then(|t| t.manifest).is_some() {
                compactions += 1;
            }
        }

        let put_calls = counted.take_puts();
        let put_bytes = counted.take_put_bytes();
        let final_view = metadata.lifecycle_view(&id).await.unwrap();

        let early = engine
            .search(&principal, &id, &[1.0, 0.0], 5, None)
            .await
            .unwrap();
        assert!(
            !early.hits.is_empty(),
            "{label}: early document must remain searchable"
        );
        let latest = engine
            .search(&principal, &id, &[1.0, 0.40], 5, None)
            .await
            .unwrap();
        assert!(
            !latest.hits.is_empty(),
            "{label}: latest document must be searchable"
        );

        (
            compactions,
            put_calls,
            put_bytes,
            final_view.pending_tickets.len(),
        )
    }

    // Part A: Compaction amplification A/B reproduction (legacy 15s vs Wave 36G 180s).
    let (legacy_compactions, legacy_puts, legacy_put_bytes, legacy_pending) =
        run_trickle_scenario("accel_amp_legacy_15s", Duration::from_secs(15)).await;
    let (wave36g_compactions, wave36g_puts, wave36g_put_bytes, wave36g_pending) =
        run_trickle_scenario(
            "accel_amp_wave36g_180s",
            crate::resource_policy::CompactionPolicy::default().small_wal_age_limit,
        )
        .await;
    eprintln!(
        "trickle A/B: legacy=(compactions={legacy_compactions}, puts={legacy_puts}, bytes={legacy_put_bytes}, pending={legacy_pending}) wave36g=(compactions={wave36g_compactions}, puts={wave36g_puts}, bytes={wave36g_put_bytes}, pending={wave36g_pending})"
    );

    assert!(
        legacy_compactions >= 18,
        "legacy 15s policy must reproduce continuous trickle compaction loop, got {legacy_compactions}"
    );
    assert!(
        wave36g_compactions >= 1,
        "Wave 36G policy must still compact eventually under trickle load"
    );
    assert!(
        wave36g_compactions <= legacy_compactions / 4,
        "expected Wave 36G compactions ({wave36g_compactions}) <= legacy/4 ({legacy_compactions}/4)"
    );
    assert!(
        wave36g_put_bytes * 2 < legacy_put_bytes,
        "expected Wave 36G put_bytes ({wave36g_put_bytes}) * 2 < legacy ({legacy_put_bytes})"
    );
    assert!(
        wave36g_puts * 2 < legacy_puts,
        "expected Wave 36G puts ({wave36g_puts}) * 2 < legacy ({legacy_puts})"
    );
    assert!(
        legacy_pending <= 8 && wave36g_pending <= 8,
        "pending_tickets exceeded bound: legacy={legacy_pending} wave36g={wave36g_pending}"
    );

    // Part B: Multi-pass retirement drain over 2 indexes with real retained checkpoints
    // using default MaintenanceBudget (30s/90s so effective_retirement_budget activates).
    let fixture = Fixture::new("accel_retirement_drain_zero_timeout").await;
    let clock = Arc::new(ManualClock(AtomicU64::new(1_000)));
    let blobs = Arc::new(ObjectStoreBlob::new(fixture.store.clone()));
    let metadata = Arc::new(
        ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None)
            .unwrap()
            .with_clock(clock.clone())
            .with_prompt_retirement_grace(true)
            .with_checkpoint_retention_store(blobs.clone()),
    );
    let completions = Arc::new(CompletionMetadata {
        inner: metadata.clone(),
        blocked: std::sync::Mutex::new(None),
        create_hook: std::sync::Mutex::new(None),
    });
    let catalog = Arc::new(
        s3v_catalog::ObjectCatalog::new(
            fixture.store.clone(),
            &fixture.namespace,
            None,
            completions,
        )
        .unwrap()
        .with_clock(clock.clone()),
    );
    let principal = Principal::local("tenant".into()).unwrap();
    catalog
        .create_bucket("tenant", "maintenance")
        .await
        .unwrap();
    let metrics = Arc::new(crate::metrics::Metrics::default());
    let engine = Engine::with_metrics(metadata.clone(), blobs.clone(), metrics.clone())
        .with_vector_only_checkpoints(true);
    let mut records = Vec::new();
    for number in 0..2 {
        let record = catalog
            .create_index(
                "tenant",
                "maintenance",
                &format!("drain-{number:02}"),
                &schema(),
            )
            .await
            .unwrap();
        let writer = engine
            .claim_writer(&principal, &record.id, "drain-writer")
            .await
            .unwrap();
        engine
            .apply(
                &principal,
                &record.id,
                &writer,
                &format!("drain-write-{number}"),
                vec![Mutation::Upsert {
                    document: crate::model::Document {
                        key: format!("drain-doc-{number}"),
                        vector: vec![1.0, 0.0],
                        metadata: Default::default(),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();
        let tick = engine
            .open_worker_cycle(
                &principal,
                &record.id,
                "drain-writer",
                Some(CheckpointCadence {
                    min_batches: 1,
                    flush: false,
                }),
            )
            .await
            .unwrap()
            .unwrap();
        assert_eq!(tick.manifest.unwrap().indexed_through, 1);
        catalog
            .guarded_delete_index("tenant", "maintenance", &record.name, &record.id)
            .await
            .unwrap();
        records.push(record);
    }

    for record in &records {
        let view = Metadata::retired_lifecycle_view(metadata.as_ref(), &record.id)
            .await
            .unwrap();
        for ticket in &view.pending_tickets {
            let deadline = metadata
                .retirement_grace(&record.id, &ticket.ticket_id)
                .await
                .unwrap();
            clock.0.fetch_max(deadline, Ordering::SeqCst);
        }
    }

    let mut scheduler = MaintenanceScheduler::default();
    let (_stop_tx, stop_rx) = watch::channel(false);
    for _ in 0..8 {
        if retired_ids(catalog.as_ref()).await.is_empty() {
            break;
        }
        scheduler
            .maintain_retired(&engine, catalog.as_ref(), &principal, &stop_rx)
            .await
            .expect("retirement pass must succeed without timeout");
        for record in &records {
            if let Ok(view) = Metadata::retired_lifecycle_view(metadata.as_ref(), &record.id).await
            {
                for ticket in &view.pending_tickets {
                    if let Ok(deadline) = metadata
                        .retirement_grace(&record.id, &ticket.ticket_id)
                        .await
                    {
                        clock.0.fetch_max(deadline, Ordering::SeqCst);
                    }
                }
            }
        }
    }
    assert!(
        retired_ids(catalog.as_ref()).await.is_empty(),
        "both retired indexes with real checkpoints must drain cleanly within 8 passes"
    );
    let rendered = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
    let timeout_line = rendered
        .lines()
        .find(|line| {
            line.starts_with(
                "s3search_maintenance_item_observations_total{kind=\"retirement\",outcome=\"timeout\"} ",
            )
        });
    let timeout_count = timeout_line
        .and_then(|line| line.rsplit(' ').next())
        .unwrap_or("0");
    assert_eq!(
        timeout_count, "0",
        "expected zero retirement timeout observations, saw: {timeout_line:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn active_cleanup_defers_young_retirement_ticket_with_zero_timeouts() {
    let fixture = Fixture::new("active_cleanup_defer_young").await;
    let clock = Arc::new(ManualClock(AtomicU64::new(1_000)));
    let blobs = Arc::new(ObjectStoreBlob::new(fixture.store.clone()));
    let metadata = Arc::new(
        ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None)
            .unwrap()
            .with_clock(clock.clone())
            .with_prompt_retirement_grace(true)
            .with_checkpoint_retention_store(blobs.clone()),
    );
    let completions = Arc::new(CompletionMetadata {
        inner: metadata.clone(),
        blocked: std::sync::Mutex::new(None),
        create_hook: std::sync::Mutex::new(None),
    });
    let catalog = Arc::new(
        s3v_catalog::ObjectCatalog::new(
            fixture.store.clone(),
            &fixture.namespace,
            None,
            completions,
        )
        .unwrap()
        .with_clock(clock.clone()),
    );
    let principal = Principal::local("tenant".into()).unwrap();
    catalog
        .create_bucket("tenant", "cleanup-bucket")
        .await
        .unwrap();
    let record = catalog
        .create_index("tenant", "cleanup-bucket", "young-ticket-idx", &schema())
        .await
        .unwrap();
    let metrics = Arc::new(crate::metrics::Metrics::default());
    let engine = Engine::with_metrics(metadata.clone(), blobs.clone(), metrics.clone())
        .with_vector_only_checkpoints(true);
    let writer = engine
        .claim_writer(&principal, &record.id, "cleanup-writer")
        .await
        .unwrap();
    engine
        .apply(
            &principal,
            &record.id,
            &writer,
            "cleanup-seed-1",
            vec![Mutation::Upsert {
                document: crate::model::Document {
                    key: "doc-1".into(),
                    vector: vec![1.0, 0.0],
                    metadata: Default::default(),
                    text: None,
                },
            }],
        )
        .await
        .unwrap();
    engine
        .checkpoint(&principal, &record.id, &writer, 0)
        .await
        .unwrap();
    let ticket = engine
        .compact(&principal, &record.id, &uuid::Uuid::new_v4().to_string())
        .await
        .unwrap();
    let grace_deadline = metadata
        .retirement_grace(&record.id, &ticket.ticket_id)
        .await
        .unwrap();
    assert!(
        grace_deadline > clock.0.load(Ordering::SeqCst),
        "test requires an active unelapsed grace period"
    );

    let mut scheduler = MaintenanceScheduler::default();
    let (_stop_tx, stop_rx) = watch::channel(false);
    scheduler
        .maintain_active(
            &engine,
            catalog.as_ref(),
            &principal,
            ActiveWork::Delete,
            &stop_rx,
        )
        .await
        .expect("active cleanup must defer young tickets cleanly instead of timing out");

    let rendered = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
    let timeout_count = rendered
        .lines()
        .find(|line| {
            line.starts_with(
                "s3search_maintenance_item_observations_total{kind=\"cleanup\",outcome=\"timeout\"} ",
            )
        })
        .and_then(|line| line.rsplit(' ').next())
        .unwrap_or("0");
    let succeeded_count: u64 = rendered
        .lines()
        .find(|line| {
            line.starts_with(
                "s3search_maintenance_item_observations_total{kind=\"cleanup\",outcome=\"succeeded\"} ",
            )
        })
        .and_then(|line| line.rsplit(' ').next())
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    assert_eq!(
        timeout_count, "0",
        "expected zero cleanup timeout observations, rendered={rendered}"
    );
    assert!(
        succeeded_count >= 1,
        "expected >= 1 cleanup success observation, got {succeeded_count}"
    );

    // Structured drain outcome must distinguish deferral from an empty queue.
    let soft = tokio::time::Instant::now() + Duration::from_secs(10);
    let deferred = engine
        .drain_active_cleanup_batch_with_deadline(&principal, &record.id, Some(&stop_rx), soft)
        .await
        .unwrap();
    assert!(!deferred.queue_clear);
    assert!(deferred.deferred_grace);
    assert_eq!(deferred.drained, 0);

    clock.0.fetch_max(grace_deadline, Ordering::SeqCst);
    let drained = engine
        .drain_active_cleanup_batch_with_deadline(&principal, &record.id, Some(&stop_rx), soft)
        .await
        .unwrap();
    assert!(drained.queue_clear);
    assert!(!drained.deferred_grace);
    assert_eq!(drained.drained, 1);
}

#[tokio::test]
async fn global_tree_orphan_scanner_resumes_cursor_past_protected_prefix() {
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
        ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult, path::Path,
    };

    #[derive(Debug)]
    struct AgedStore {
        inner: Arc<object_store::memory::InMemory>,
        shift: Duration,
    }
    impl AgedStore {
        fn shift_meta(&self, mut meta: ObjectMeta) -> ObjectMeta {
            meta.last_modified -= self.shift;
            meta
        }
    }
    impl std::fmt::Display for AgedStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "AgedStore")
        }
    }
    #[async_trait]
    impl ObjectStore for AgedStore {
        async fn put_opts(
            &self,
            l: &Path,
            p: PutPayload,
            o: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.inner.put_opts(l, p, o).await
        }
        async fn put_multipart_opts(
            &self,
            l: &Path,
            o: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(l, o).await
        }
        async fn get_opts(&self, l: &Path, o: GetOptions) -> object_store::Result<GetResult> {
            let mut res = self.inner.get_opts(l, o).await?;
            res.meta = self.shift_meta(res.meta);
            Ok(res)
        }
        fn delete_stream(
            &self,
            locs: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locs)
        }
        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            let shift = self.shift;
            futures::StreamExt::boxed(futures::StreamExt::map(
                self.inner.list(prefix),
                move |item| {
                    item.map(|mut meta| {
                        meta.last_modified -= shift;
                        meta
                    })
                },
            ))
        }
        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            let mut res = self.inner.list_with_delimiter(prefix).await?;
            res.objects = res
                .objects
                .into_iter()
                .map(|m| self.shift_meta(m))
                .collect();
            Ok(res)
        }
        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            opts: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, opts).await
        }
    }

    let inner = Arc::new(object_store::memory::InMemory::new());
    let store = Arc::new(AgedStore {
        inner,
        shift: Duration::from_secs(24 * 60 * 60),
    });
    let blobs = Arc::new(ObjectStoreBlob::new(store.clone()));
    let check_store = store.clone();
    let metadata = Arc::new(ObjectMetadata::new(store, "gt-cursor-ns", None).unwrap());
    let logical_id = IndexId {
        tenant: "tenant".into(),
        index: "logical-gt".into(),
    };
    let base = "v1/tenants/tenant/global-trees/logical-gt";
    for protected in ["000-keep-1", "000-keep-2", "000-keep-3"] {
        blobs
            .put(&format!("{base}/{protected}"), Bytes::from_static(b"keep"))
            .await
            .unwrap();
    }
    let orphan_key = format!("{base}/ffffffff-ffff-4fff-8fff-ffffffffffff/manifest");
    blobs
        .put(&orphan_key, Bytes::from_static(b"stale"))
        .await
        .unwrap();

    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64;
    let scanner = OrphanScanner::new(blobs.clone(), metadata, "gt-cursor-ns")
        .unwrap()
        .with_max_listed_per_prefix(2)
        .with_max_deletes_per_scan(10);

    let pass1 = scanner
        .scan_global_tree_orphans(&logical_id, now_ms)
        .await
        .unwrap();
    assert!(pass1.truncated, "pass 1 must truncate at max_listed=2");
    assert_eq!(pass1.deleted, 0);
    assert!(pass1.next_after.is_some());
    let orphan_path = Path::from(orphan_key.as_str());
    assert!(check_store.head(&orphan_path).await.is_ok());

    let pass2 = scanner
        .scan_global_tree_orphans(&logical_id, now_ms)
        .await
        .unwrap();
    assert_eq!(
        pass2.deleted, 1,
        "pass 2 must resume past protected prefix and delete orphan: {pass2:?}"
    );
    assert!(
        check_store.head(&orphan_path).await.is_err(),
        "orphan must be deleted"
    );
}

#[tokio::test]
async fn global_tree_orphan_scanner_clears_cursor_on_error_and_surfaces_inner_timeout() {
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
        PutMultipartOptions, PutOptions, PutPayload, PutResult, path::Path,
    };

    #[derive(Debug)]
    struct FailingListStore {
        fail: std::sync::atomic::AtomicBool,
        delay: std::sync::atomic::AtomicBool,
    }
    impl std::fmt::Display for FailingListStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "FailingListStore")
        }
    }
    #[async_trait]
    impl ObjectStore for FailingListStore {
        async fn put_opts(
            &self,
            _: &Path,
            _: PutPayload,
            _: PutOptions,
        ) -> object_store::Result<PutResult> {
            unimplemented!()
        }
        async fn put_multipart_opts(
            &self,
            _: &Path,
            _: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            unimplemented!()
        }
        async fn get_opts(&self, _: &Path, _: GetOptions) -> object_store::Result<GetResult> {
            if self.delay.load(std::sync::atomic::Ordering::SeqCst) {
                tokio::time::sleep(Duration::from_secs(5)).await;
            }
            Err(object_store::Error::Generic {
                store: "FailingListStore",
                source: "injected get failure".into(),
            })
        }
        fn delete_stream(
            &self,
            locs: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            locs
        }
        fn list(
            &self,
            _: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            if self.delay.load(std::sync::atomic::Ordering::SeqCst) {
                return futures::StreamExt::boxed(futures::stream::once(async {
                    tokio::time::sleep(Duration::from_secs(5)).await;
                    Err(object_store::Error::Generic {
                        store: "FailingListStore",
                        source: "delayed".into(),
                    })
                }));
            }
            if self.fail.load(std::sync::atomic::Ordering::SeqCst) {
                return futures::StreamExt::boxed(futures::stream::once(async {
                    Err(object_store::Error::Generic {
                        store: "FailingListStore",
                        source: "injected list failure".into(),
                    })
                }));
            }
            futures::StreamExt::boxed(futures::stream::empty())
        }
        async fn list_with_delimiter(&self, _: Option<&Path>) -> object_store::Result<ListResult> {
            if self.delay.load(std::sync::atomic::Ordering::SeqCst) {
                tokio::time::sleep(Duration::from_secs(5)).await;
            }
            if self.fail.load(std::sync::atomic::Ordering::SeqCst) {
                return Err(object_store::Error::Generic {
                    store: "FailingListStore",
                    source: "injected list_with_delimiter failure".into(),
                });
            }
            Ok(ListResult {
                common_prefixes: vec![],
                objects: vec![],
                extensions: Default::default(),
            })
        }
        async fn copy_opts(&self, _: &Path, _: &Path, _: CopyOptions) -> object_store::Result<()> {
            unimplemented!()
        }
    }

    let raw_store = Arc::new(FailingListStore {
        fail: std::sync::atomic::AtomicBool::new(true),
        delay: std::sync::atomic::AtomicBool::new(false),
    });
    let store: Arc<dyn ObjectStore> = raw_store.clone();
    let blobs = Arc::new(ObjectStoreBlob::new(store.clone()));
    let metadata = Arc::new(ObjectMetadata::new(store, "gt-err-ns", None).unwrap());
    let logical_id = IndexId {
        tenant: "tenant".into(),
        index: "logical-gt-err".into(),
    };
    let scanner = OrphanScanner::new(blobs, metadata, "gt-err-ns")
        .unwrap()
        .with_scan_timeout(Duration::from_millis(50));

    // Seed cursor, then trigger scan error: cursor must be cleared.
    scanner
        .global_tree_cursors
        .lock()
        .insert(logical_id.clone(), "v1/tenants/tenant/stale-cursor".into());
    let err = scanner
        .scan_global_tree_orphans_with_deadline(
            &logical_id,
            1_000_000,
            Instant::now() + Duration::from_secs(5),
        )
        .await;
    assert!(err.is_err(), "expected list failure to propagate");
    assert!(
        !scanner.global_tree_cursors.lock().contains_key(&logical_id),
        "cursor must be cleared on scan error"
    );

    // Seed cursor, then trigger inner scan_timeout (shorter than caller deadline):
    // must return Ok(None) (not Err(Dependency)) and clear the cursor.
    raw_store
        .fail
        .store(false, std::sync::atomic::Ordering::SeqCst);
    raw_store
        .delay
        .store(true, std::sync::atomic::Ordering::SeqCst);
    scanner
        .global_tree_cursors
        .lock()
        .insert(logical_id.clone(), "v1/tenants/tenant/stale-cursor".into());
    let timed_out = scanner
        .scan_global_tree_orphans_with_deadline(
            &logical_id,
            1_000_000,
            Instant::now() + Duration::from_secs(5),
        )
        .await
        .unwrap();
    assert!(
        timed_out.is_none(),
        "inner scan_timeout must return Ok(None) so ActiveWork::Delete counts OrphanTimedOut"
    );
    assert!(
        !scanner.global_tree_cursors.lock().contains_key(&logical_id),
        "cursor must be cleared on inner timeout"
    );
}

#[tokio::test(start_paused = true)]
async fn maintenance_io_limiter_throttles_background_without_throttling_foreground_writes() {
    use crate::engine::EngineLimits;
    use crate::metrics::Metrics;
    use crate::model::{Document, Mutation};
    use crate::quota::{ReservedBlobStore, UploadClass};
    use crate::resource_policy::{MaintenanceIoPolicy, ResourcePolicy};
    use crate::storage::BlobStore;

    let store: Arc<dyn object_store::ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    let blobs = Arc::new(ObjectStoreBlob::new(store.clone()));
    let metadata = Arc::new(
        ObjectMetadata::new(store, "maint-io-ns", None)
            .unwrap()
            .with_checkpoint_retention_store(blobs.clone()),
    );
    let metrics = Arc::new(Metrics::default());
    let policy = ResourcePolicy {
        maintenance_io: MaintenanceIoPolicy {
            enabled: true,
            base_upload_bytes_per_sec: 200,
            min_upload_bytes_per_sec: 50,
            base_ops_per_sec: 100,
            min_ops_per_sec: 20,
            burst_window: Duration::from_secs(1),
        },
        ..Default::default()
    };
    let engine = Engine::with_limits_and_metrics(
        metadata.clone(),
        blobs.clone(),
        EngineLimits::default(),
        metrics.clone(),
    )
    .unwrap()
    .with_resource_policy(policy)
    .with_vector_only_checkpoints(true);

    let id = IndexId {
        tenant: "tenant-io".into(),
        index: "idx-io".into(),
    };
    let principal = Principal::local("tenant-io".to_string()).unwrap();
    engine
        .create_index(&principal, &id, &schema())
        .await
        .unwrap();

    // Foreground write ReservedBlobStore ignores maintenance limiter even when attached.
    let fg_store = ReservedBlobStore::new(
        blobs.clone(),
        metadata.clone(),
        id.clone(),
        UploadClass::Write,
    )
    .with_maintenance_io_limiter(engine.maintenance_io_limiter().clone());
    let t_fg = Instant::now();
    for _ in 0..5 {
        let key = s3v_format::layout::wal_key(&id, uuid::Uuid::new_v4()).unwrap();
        fg_store
            .put(&key, Bytes::from(vec![b'x'; 2_000]))
            .await
            .unwrap();
    }
    assert_eq!(t_fg.elapsed(), Duration::ZERO);
    assert_eq!(fg_store.uploaded_objects(), 5);
    assert!(fg_store.uploaded_bytes() >= 10_000);

    // Foreground apply is never maintenance-throttled.
    let writer = engine.claim_writer(&principal, &id, "w-io").await.unwrap();
    let t_apply = Instant::now();
    engine
        .apply(
            &principal,
            &id,
            &writer,
            "io-write-1",
            vec![Mutation::Upsert {
                document: Document {
                    key: "doc-1".into(),
                    vector: vec![1.0, 0.0],
                    metadata: Default::default(),
                    text: None,
                },
            }],
        )
        .await
        .unwrap();
    assert_eq!(t_apply.elapsed(), Duration::ZERO);

    // Background checkpoint build runs through UploadClass::Maintenance and hits limiter.
    let (_stop, stopped) = watch::channel(false);
    let t_cp = Instant::now();
    engine
        .open_worker_cycle(
            &principal,
            &id,
            "maintenance-io-writer",
            Some(CheckpointCadence {
                min_batches: 1,
                flush: true,
            }),
        )
        .await
        .unwrap();
    assert!(
        t_cp.elapsed() > Duration::ZERO,
        "background checkpoint upload must be paced by tight MaintenanceIoPolicy"
    );

    let rendered = metrics.render_prometheus_text().unwrap();
    assert!(
        rendered.contains("s3search_maintenance_io_throttled_total{kind=\"upload\"}"),
        "expected upload throttle metric in:\n{rendered}"
    );
    assert!(
        rendered.contains("s3search_checkpoint_builds_total{"),
        "expected checkpoint build attribution metric"
    );
    assert!(
        rendered.contains("s3search_checkpoint_logical_wal_bytes_total{"),
        "expected logical WAL bytes metric"
    );
    assert!(
        rendered.contains("s3search_checkpoint_physical_upload_bytes_total{"),
        "expected physical upload bytes metric"
    );
    assert!(
        rendered.contains("s3search_checkpoint_physical_upload_objects_total{"),
        "expected physical upload objects metric"
    );
    let _ = stopped;
}

#[tokio::test(start_paused = true)]
async fn orphan_scanner_soft_deadline_persists_partial_shard_cursor() {
    use crate::object_coordinator::TestStore;
    use crate::storage::ORPHAN_GRACE_MS;
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
        ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult, path::Path,
    };

    #[derive(Debug)]
    struct ClockAdvanceOnDeleteStore {
        inner: Arc<TestStore>,
        advance_next_delete: Arc<AtomicBool>,
        advance_by: Duration,
    }
    impl std::fmt::Display for ClockAdvanceOnDeleteStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "ClockAdvanceOnDeleteStore")
        }
    }
    #[async_trait]
    impl ObjectStore for ClockAdvanceOnDeleteStore {
        async fn put_opts(
            &self,
            l: &Path,
            p: PutPayload,
            o: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.inner.put_opts(l, p, o).await
        }
        async fn put_multipart_opts(
            &self,
            l: &Path,
            o: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(l, o).await
        }
        async fn get_opts(&self, l: &Path, o: GetOptions) -> object_store::Result<GetResult> {
            self.inner.get_opts(l, o).await
        }
        fn delete_stream(
            &self,
            locs: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            let inner = self.inner.delete_stream(locs);
            let advance = self.advance_next_delete.clone();
            let step = self.advance_by;
            futures::StreamExt::boxed(futures::StreamExt::then(inner, move |item| {
                let advance = advance.clone();
                async move {
                    if let Ok(ref path) = item
                        && path.as_ref().contains("/checkpoints/")
                        && advance
                            .compare_exchange(true, false, Ordering::SeqCst, Ordering::SeqCst)
                            .is_ok()
                    {
                        tokio::time::advance(step).await;
                    }
                    item
                }
            }))
        }
        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }
        async fn list_with_delimiter(&self, p: Option<&Path>) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(p).await
        }
        async fn copy_opts(&self, f: &Path, t: &Path, o: CopyOptions) -> object_store::Result<()> {
            self.inner.copy_opts(f, t, o).await
        }
    }

    let fixture = Fixture::new("orphan_soft_deadline_cursor").await;
    let id = fixture.id.clone();
    let base_blobs = Arc::new(ObjectStoreBlob::new(fixture.store.clone()));
    let metadata =
        Arc::new(ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None).unwrap());
    let engine =
        Engine::new(metadata.clone(), base_blobs.clone()).with_vector_only_checkpoints(true);
    let principal = Principal::local(id.tenant.clone()).unwrap();
    engine
        .create_index(&principal, &id, &schema())
        .await
        .unwrap();

    let orphan_uuid = "11111111-1111-4111-8111-111111111111";
    let mut keys = Vec::new();
    for i in 0..3 {
        let key = format!(
            "v1/tenants/{}/indexes/{}/checkpoints/{orphan_uuid}/packed-records/{i}",
            id.tenant, id.index
        );
        base_blobs
            .put(&key, Bytes::from_static(b"orphan"))
            .await
            .unwrap();
        keys.push(key);
    }
    let last_meta = fixture
        .store
        .head(&Path::from(keys[2].as_str()))
        .await
        .unwrap();
    let last_ms: u64 = last_meta
        .last_modified
        .timestamp_millis()
        .try_into()
        .unwrap();
    let aged_now_ms = last_ms + ORPHAN_GRACE_MS + 60_000;

    let advance_next_delete = Arc::new(AtomicBool::new(true));
    let wrapped_store: Arc<dyn object_store::ObjectStore> = Arc::new(ClockAdvanceOnDeleteStore {
        inner: fixture.store.clone(),
        advance_next_delete: advance_next_delete.clone(),
        advance_by: Duration::from_secs(8),
    });
    let wrapped_blobs = Arc::new(ObjectStoreBlob::new(wrapped_store));
    let scanner = OrphanScanner::new(wrapped_blobs, metadata, &fixture.namespace)
        .unwrap()
        .with_scan_timeout(Duration::from_secs(10));
    scanner.store_cursor(
        &id,
        OrphanScanCursor {
            prefix_idx: 1,
            after_key: None,
        },
    );

    let pass1 = scanner
        .scan_index_with_deadline(
            &id,
            aged_now_ms,
            None,
            Instant::now() + Duration::from_secs(10),
        )
        .await
        .unwrap()
        .expect("soft deadline must return Ok(Some(report)), not hard timeout Ok(None)");
    assert!(
        pass1.truncated,
        "pass 1 must truncate at soft deadline: {pass1:?}"
    );
    assert_eq!(
        pass1.deleted, 1,
        "pass 1 must delete exactly 1 key before soft deadline"
    );

    let saved = scanner.load_cursor(&id);
    assert_eq!(
        saved.prefix_idx, 1,
        "cursor must stay on PrefixKind::Checkpoints"
    );
    assert_eq!(
        saved.after_key.as_deref(),
        Some(keys[0].as_str()),
        "cursor must preserve last deleted key instead of resetting to None"
    );

    let pass2 = scanner
        .scan_index_with_deadline(
            &id,
            aged_now_ms,
            None,
            Instant::now() + Duration::from_secs(10),
        )
        .await
        .unwrap()
        .expect("pass 2 must complete cleanly");
    assert!(!pass2.truncated, "pass 2 must finish scanning: {pass2:?}");
    assert_eq!(
        pass2.deleted, 2,
        "pass 2 must delete the remaining 2 orphans"
    );
    assert_eq!(
        scanner.load_cursor(&id),
        OrphanScanCursor::default(),
        "cursor must clear once full scan completes"
    );
    for key in &keys {
        assert!(fixture.store.head(&Path::from(key.as_str())).await.is_err());
    }
}

#[tokio::test]
async fn orphan_scanner_caches_checkpoint_references_across_pages_in_single_pass() {
    use crate::object_coordinator::TestStore;
    use crate::storage::ORPHAN_GRACE_MS;
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
        ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult, path::Path,
    };

    #[derive(Debug)]
    struct ManifestGetCountingStore {
        inner: Arc<TestStore>,
        manifest_key: String,
        checkpoint_list_prefix: String,
        manifest_gets: Arc<AtomicU64>,
        checkpoint_lists: Arc<AtomicU64>,
    }
    impl std::fmt::Display for ManifestGetCountingStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "ManifestGetCountingStore")
        }
    }
    #[async_trait]
    impl ObjectStore for ManifestGetCountingStore {
        async fn put_opts(
            &self,
            l: &Path,
            p: PutPayload,
            o: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.inner.put_opts(l, p, o).await
        }
        async fn put_multipart_opts(
            &self,
            l: &Path,
            o: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(l, o).await
        }
        async fn get_opts(&self, l: &Path, o: GetOptions) -> object_store::Result<GetResult> {
            if !o.head && l.as_ref() == self.manifest_key.as_str() {
                self.manifest_gets.fetch_add(1, Ordering::SeqCst);
            }
            self.inner.get_opts(l, o).await
        }
        fn delete_stream(
            &self,
            locs: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locs)
        }
        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            if prefix.is_some_and(|p| p.as_ref().starts_with(self.checkpoint_list_prefix.as_str()))
            {
                self.checkpoint_lists.fetch_add(1, Ordering::SeqCst);
            }
            self.inner.list(prefix)
        }
        async fn list_with_delimiter(&self, p: Option<&Path>) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(p).await
        }
        async fn copy_opts(&self, f: &Path, t: &Path, o: CopyOptions) -> object_store::Result<()> {
            self.inner.copy_opts(f, t, o).await
        }
    }

    let fixture = Fixture::new("orphan_manifest_ref_cache").await;
    let id = fixture.id.clone();
    let blobs = Arc::new(ObjectStoreBlob::new(fixture.store.clone()));
    let metadata =
        Arc::new(ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None).unwrap());
    let engine = Engine::new(metadata.clone(), blobs.clone()).with_vector_only_checkpoints(true);
    let principal = Principal::local(id.tenant.clone()).unwrap();
    engine
        .create_index(&principal, &id, &schema())
        .await
        .unwrap();
    let writer = engine
        .claim_writer(&principal, &id, "orphan-cache-writer")
        .await
        .unwrap();
    engine
        .apply(
            &principal,
            &id,
            &writer,
            "seed-cache",
            vec![Mutation::Upsert {
                document: crate::model::Document {
                    key: "doc-live".into(),
                    vector: vec![1.0, 0.0],
                    metadata: Default::default(),
                    text: None,
                },
            }],
        )
        .await
        .unwrap();
    let cp = engine
        .checkpoint(&principal, &id, &writer, 0)
        .await
        .unwrap();

    // Split 260 aged orphans across low and high UUIDs so both 256-entry pages contain aged candidates.
    let uuid_low = "00000000-0000-4000-8000-000000000001";
    let uuid_high = "ffffffff-ffff-4fff-8fff-ffffffffffff";
    let mut last_key = String::new();
    for (uuid, count) in [(uuid_low, 130usize), (uuid_high, 130usize)] {
        for i in 0..count {
            let key = format!(
                "v1/tenants/{}/indexes/{}/checkpoints/{uuid}/packed-records/{i}",
                id.tenant, id.index
            );
            blobs
                .put(&key, Bytes::from_static(b"orphan"))
                .await
                .unwrap();
            last_key = key;
        }
    }
    let last_meta = fixture
        .store
        .head(&Path::from(last_key.as_str()))
        .await
        .unwrap();
    let last_ms: u64 = last_meta
        .last_modified
        .timestamp_millis()
        .try_into()
        .unwrap();
    let aged_now_ms = last_ms + ORPHAN_GRACE_MS + 60_000;

    let manifest_gets = Arc::new(AtomicU64::new(0));
    let checkpoint_lists = Arc::new(AtomicU64::new(0));
    let counting_store: Arc<dyn object_store::ObjectStore> = Arc::new(ManifestGetCountingStore {
        inner: fixture.store.clone(),
        manifest_key: cp.object.key.clone(),
        checkpoint_list_prefix: format!(
            "v1/tenants/{}/indexes/{}/checkpoints",
            id.tenant, id.index
        ),
        manifest_gets: manifest_gets.clone(),
        checkpoint_lists: checkpoint_lists.clone(),
    });
    let counting_blobs = Arc::new(ObjectStoreBlob::new(counting_store));
    let scanner = OrphanScanner::new(counting_blobs, metadata, &fixture.namespace)
        .unwrap()
        .with_max_listed_per_prefix(512)
        .with_max_deletes_per_scan(512);

    let report = scanner.scan_index(&id, aged_now_ms).await.unwrap();
    assert!(
        !report.truncated,
        "single pass should finish all 260 orphans: {report:?}"
    );
    assert_eq!(report.deleted, 260);
    assert!(
        checkpoint_lists.load(Ordering::SeqCst) >= 2,
        "expected multi-page checkpoint listing (lists={})",
        checkpoint_lists.load(Ordering::SeqCst)
    );
    assert_eq!(
        manifest_gets.load(Ordering::SeqCst),
        1,
        "checkpoint manifest must be read at most once across pages in a single pass"
    );
    assert!(
        blobs.get(&cp.object).await.is_ok(),
        "live checkpoint manifest must remain intact"
    );
}

#[tokio::test(start_paused = true)]
async fn orphan_scanner_unordered_listing_does_not_skip_entries_at_soft_deadline() {
    use crate::object_coordinator::TestStore;
    use crate::storage::ORPHAN_GRACE_MS;
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
        ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult, path::Path,
    };

    #[derive(Debug)]
    struct UnorderedAdvanceOnKeyStore {
        inner: Arc<TestStore>,
        order: Arc<Vec<String>>,
        advance_on_key: Arc<String>,
        advance_once: Arc<AtomicBool>,
        advance_by: Duration,
    }
    impl std::fmt::Display for UnorderedAdvanceOnKeyStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "UnorderedAdvanceOnKeyStore")
        }
    }
    #[async_trait]
    impl ObjectStore for UnorderedAdvanceOnKeyStore {
        async fn put_opts(
            &self,
            l: &Path,
            p: PutPayload,
            o: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.inner.put_opts(l, p, o).await
        }
        async fn put_multipart_opts(
            &self,
            l: &Path,
            o: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(l, o).await
        }
        async fn get_opts(&self, l: &Path, o: GetOptions) -> object_store::Result<GetResult> {
            self.inner.get_opts(l, o).await
        }
        fn delete_stream(
            &self,
            locs: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            let inner = self.inner.delete_stream(locs);
            let target = self.advance_on_key.clone();
            let advance = self.advance_once.clone();
            let step = self.advance_by;
            futures::StreamExt::boxed(futures::StreamExt::then(inner, move |item| {
                let target = target.clone();
                let advance = advance.clone();
                async move {
                    if item
                        .as_ref()
                        .ok()
                        .is_some_and(|path| path.as_ref() == target.as_str())
                        && advance
                            .compare_exchange(true, false, Ordering::SeqCst, Ordering::SeqCst)
                            .is_ok()
                    {
                        tokio::time::advance(step).await;
                    }
                    item
                }
            }))
        }
        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            let inner = self.inner.clone();
            let prefix = prefix.cloned();
            let order = self.order.clone();
            futures::StreamExt::boxed(futures::StreamExt::flatten(futures::stream::once(
                async move {
                    let items: Vec<object_store::Result<ObjectMeta>> =
                        futures::StreamExt::collect(inner.list(prefix.as_ref())).await;
                    let mut ok_items = Vec::new();
                    let mut err_items = Vec::new();
                    for item in items {
                        match item {
                            Ok(meta) => ok_items.push(meta),
                            Err(err) => err_items.push(Err(err)),
                        }
                    }
                    ok_items.sort_by_key(|m| {
                        order
                            .iter()
                            .position(|k| k == m.location.as_ref())
                            .unwrap_or(usize::MAX)
                    });
                    let mut out: Vec<object_store::Result<ObjectMeta>> =
                        ok_items.into_iter().map(Ok).collect();
                    out.extend(err_items);
                    futures::stream::iter(out)
                },
            )))
        }
        async fn list_with_delimiter(&self, p: Option<&Path>) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(p).await
        }
        async fn copy_opts(&self, f: &Path, t: &Path, o: CopyOptions) -> object_store::Result<()> {
            self.inner.copy_opts(f, t, o).await
        }
    }

    let fixture = Fixture::new("orphan_unordered_listing").await;
    let id = fixture.id.clone();
    let base_blobs = Arc::new(ObjectStoreBlob::new(fixture.store.clone()));
    let metadata =
        Arc::new(ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None).unwrap());
    let engine =
        Engine::new(metadata.clone(), base_blobs.clone()).with_vector_only_checkpoints(true);
    let principal = Principal::local(id.tenant.clone()).unwrap();
    engine
        .create_index(&principal, &id, &schema())
        .await
        .unwrap();

    let key_a = format!(
        "v1/tenants/{}/indexes/{}/checkpoints/00000000-0000-4000-8000-000000000001/packed-records/a",
        id.tenant, id.index
    );
    let key_b = format!(
        "v1/tenants/{}/indexes/{}/checkpoints/11111111-1111-4111-8111-111111111111/packed-records/b",
        id.tenant, id.index
    );
    let key_z = format!(
        "v1/tenants/{}/indexes/{}/checkpoints/ffffffff-ffff-4fff-8fff-ffffffffffff/packed-records/z",
        id.tenant, id.index
    );
    for key in [&key_a, &key_b, &key_z] {
        base_blobs
            .put(key, Bytes::from_static(b"orphan"))
            .await
            .unwrap();
    }
    let last_meta = fixture
        .store
        .head(&Path::from(key_z.as_str()))
        .await
        .unwrap();
    let last_ms: u64 = last_meta
        .last_modified
        .timestamp_millis()
        .try_into()
        .unwrap();
    let aged_now_ms = last_ms + ORPHAN_GRACE_MS + 60_000;

    // Return keys in unordered sequence: a, z, b; hit soft deadline right after deleting z.
    let wrapped_store: Arc<dyn object_store::ObjectStore> = Arc::new(UnorderedAdvanceOnKeyStore {
        inner: fixture.store.clone(),
        order: Arc::new(vec![key_a.clone(), key_z.clone(), key_b.clone()]),
        advance_on_key: Arc::new(key_z.clone()),
        advance_once: Arc::new(AtomicBool::new(true)),
        advance_by: Duration::from_secs(8),
    });
    let scanner = OrphanScanner::new(
        Arc::new(ObjectStoreBlob::new(wrapped_store)),
        metadata,
        &fixture.namespace,
    )
    .unwrap()
    .with_scan_timeout(Duration::from_secs(10));
    scanner.store_cursor(
        &id,
        OrphanScanCursor {
            prefix_idx: 1,
            after_key: None,
        },
    );

    let pass1 = scanner
        .scan_index_with_deadline(
            &id,
            aged_now_ms,
            None,
            Instant::now() + Duration::from_secs(10),
        )
        .await
        .unwrap()
        .expect("soft deadline must return Ok(Some(report))");
    assert!(
        pass1.truncated,
        "pass 1 must truncate at soft deadline: {pass1:?}"
    );
    assert_eq!(
        pass1.deleted, 2,
        "pass 1 should delete a and z before soft deadline"
    );
    let saved = scanner.load_cursor(&id);
    assert_eq!(
        saved.prefix_idx, 1,
        "cursor must stay on PrefixKind::Checkpoints"
    );
    assert_eq!(
        saved.after_key, None,
        "unordered page (a, z, b) must never persist advancing interior cursor at z"
    );

    let pass2 = scanner
        .scan_index_with_deadline(
            &id,
            aged_now_ms,
            None,
            Instant::now() + Duration::from_secs(10),
        )
        .await
        .unwrap()
        .expect("pass 2 must complete cleanly");
    assert!(!pass2.truncated, "pass 2 must finish scanning: {pass2:?}");
    assert_eq!(pass2.deleted, 1, "pass 2 must delete b without skipping it");
    assert_eq!(scanner.load_cursor(&id), OrphanScanCursor::default());
    for key in [&key_a, &key_b, &key_z] {
        assert!(fixture.store.head(&Path::from(key.as_str())).await.is_err());
    }
}

#[tokio::test]
async fn orphan_scanner_clears_seeded_cursor_on_error_and_hard_timeout() {
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
        PutMultipartOptions, PutOptions, PutPayload, PutResult, path::Path,
    };

    #[derive(Debug)]
    struct FailingListStore {
        fail: AtomicBool,
        delay: AtomicBool,
    }
    impl std::fmt::Display for FailingListStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "FailingListStore")
        }
    }
    #[async_trait]
    impl ObjectStore for FailingListStore {
        async fn put_opts(
            &self,
            _: &Path,
            _: PutPayload,
            _: PutOptions,
        ) -> object_store::Result<PutResult> {
            unimplemented!()
        }
        async fn put_multipart_opts(
            &self,
            _: &Path,
            _: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            unimplemented!()
        }
        async fn get_opts(&self, _: &Path, _: GetOptions) -> object_store::Result<GetResult> {
            if self.delay.load(Ordering::SeqCst) {
                tokio::time::sleep(Duration::from_secs(5)).await;
            }
            Err(object_store::Error::Generic {
                store: "FailingListStore",
                source: "injected get failure".into(),
            })
        }
        fn delete_stream(
            &self,
            locs: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            locs
        }
        fn list(
            &self,
            _: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            if self.delay.load(Ordering::SeqCst) {
                return futures::StreamExt::boxed(futures::stream::once(async {
                    tokio::time::sleep(Duration::from_secs(5)).await;
                    Err(object_store::Error::Generic {
                        store: "FailingListStore",
                        source: "delayed".into(),
                    })
                }));
            }
            if self.fail.load(Ordering::SeqCst) {
                return futures::StreamExt::boxed(futures::stream::once(async {
                    Err(object_store::Error::Generic {
                        store: "FailingListStore",
                        source: "injected list failure".into(),
                    })
                }));
            }
            futures::StreamExt::boxed(futures::stream::empty())
        }
        async fn list_with_delimiter(&self, _: Option<&Path>) -> object_store::Result<ListResult> {
            unimplemented!()
        }
        async fn copy_opts(&self, _: &Path, _: &Path, _: CopyOptions) -> object_store::Result<()> {
            unimplemented!()
        }
    }

    let raw_store = Arc::new(FailingListStore {
        fail: AtomicBool::new(true),
        delay: AtomicBool::new(false),
    });
    let store: Arc<dyn ObjectStore> = raw_store.clone();
    let blobs = Arc::new(ObjectStoreBlob::new(store.clone()));
    let metadata = Arc::new(ObjectMetadata::new(store, "shard-err-ns", None).unwrap());
    let id = IndexId {
        tenant: "tenant".into(),
        index: "shard-err".into(),
    };
    let scanner = OrphanScanner::new(blobs, metadata, "shard-err-ns")
        .unwrap()
        .with_scan_timeout(Duration::from_millis(50));

    // Seed cursor, then trigger scan error: cursor must be preserved for safe retry.
    let seeded_err_cursor = OrphanScanCursor {
        prefix_idx: 1,
        after_key: Some("v1/tenants/tenant/stale-cursor".into()),
    };
    scanner
        .cursors
        .lock()
        .insert(id.clone(), seeded_err_cursor.clone());
    let err = scanner
        .scan_index_with_deadline(
            &id,
            1_000_000,
            None,
            Instant::now() + Duration::from_secs(5),
        )
        .await;
    assert!(err.is_err(), "expected list failure to propagate");
    assert_eq!(
        scanner.load_cursor(&id),
        seeded_err_cursor,
        "shard cursor must be preserved on transient list/read error"
    );

    // Seed cursor, then trigger hard timeout: must return Ok(None) and clear cursor.
    raw_store.fail.store(false, Ordering::SeqCst);
    raw_store.delay.store(true, Ordering::SeqCst);
    scanner.cursors.lock().insert(
        id.clone(),
        OrphanScanCursor {
            prefix_idx: 1,
            after_key: Some("v1/tenants/tenant/stale-cursor".into()),
        },
    );
    let timed_out = scanner
        .scan_index_with_deadline(
            &id,
            1_000_000,
            None,
            Instant::now() + Duration::from_secs(5),
        )
        .await
        .unwrap();
    assert!(timed_out.is_none(), "hard timeout must return Ok(None)");
    assert!(
        !scanner.cursors.lock().contains_key(&id),
        "shard cursor must be cleared on hard timeout"
    );
}
