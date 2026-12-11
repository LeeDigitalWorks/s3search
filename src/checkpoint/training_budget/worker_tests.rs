use super::*;
use crate::{
    checkpoint,
    checkpoint::training_budget::{TrainingGate, TrainingGateControl, TrainingWorkerEvent},
    engine::{Engine, EngineLimits, Principal},
    metadata::{Metadata, memory::MemoryMetadata},
    model::*,
    storage::{BlobStore, ObjectStoreBlob},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
    time::Duration,
};
use tokio::sync::Semaphore;

struct Fixture {
    schema: IndexSchema,
    records: BTreeMap<String, VersionedDocument>,
}

fn fixture() -> Fixture {
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    let records = (0..1024)
        .map(|ordinal| {
            let key = format!("record-{ordinal:04}");
            (
                key.clone(),
                VersionedDocument {
                    sequence: ordinal + 1,
                    document: Document {
                        key,
                        vector: vec![ordinal as f32, ordinal as f32 * 0.25 + 0.25],
                        text: None,
                        metadata: BTreeMap::new(),
                    },
                },
            )
        })
        .collect();
    Fixture { schema, records }
}

struct RecordingStore {
    inner: ObjectStoreBlob,
    puts: tokio::sync::Mutex<Vec<String>>,
    started: tokio::sync::Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
    release: tokio::sync::Mutex<Option<tokio::sync::oneshot::Receiver<()>>>,
}

#[async_trait::async_trait]
impl crate::storage::BlobStore for RecordingStore {
    async fn put(&self, key: &str, bytes: bytes::Bytes) -> Result<ObjectRef> {
        self.puts.lock().await.push(key.to_owned());
        if let Some(started) = self.started.lock().await.take() {
            started.send(()).unwrap();
            let release = self.release.lock().await.take().unwrap();
            release.await.unwrap();
        }
        self.inner.put(key, bytes).await
    }

    async fn get(&self, reference: &ObjectRef) -> Result<bytes::Bytes> {
        self.inner.get(reference).await
    }
}

impl RecordingStore {
    fn memory() -> Arc<Self> {
        Arc::new(Self {
            inner: ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new())),
            puts: tokio::sync::Mutex::new(Vec::new()),
            started: tokio::sync::Mutex::new(None),
            release: tokio::sync::Mutex::new(None),
        })
    }
}

fn gated_budget(
    count: usize,
    dimension: usize,
) -> (BuildCentroidTrainingBudget, TrainingGateControl) {
    let capacity = s3v_index::training_charge(count, dimension).unwrap();
    let mut budget =
        BuildCentroidTrainingBudget::new(capacity as u64, Arc::new(Metrics::default())).unwrap();
    let (gate, control) = TrainingGate::channel();
    budget.set_worker_gate(gate);
    (budget, control)
}

type BuildFuture = futures::future::BoxFuture<'static, Result<ObjectRef>>;

#[derive(Clone, Copy)]
enum BuilderKind {
    Full,
    VectorOnly,
}

fn start_build(
    store: Arc<RecordingStore>,
    budget: BuildCentroidTrainingBudget,
    schema: IndexSchema,
    records: BTreeMap<String, VersionedDocument>,
    cpu: Arc<Semaphore>,
    kind: BuilderKind,
    fail_worker: bool,
) -> BuildFuture {
    if fail_worker {
        budget.fail_worker_for_test();
    }
    let id = IndexId {
        tenant: "synthetic".into(),
        index: "training-worker".into(),
    };
    let cursor = records.len() as u64;
    let build = checkpoint::CentroidBuild {
        cpu,
        training_budget: budget,
        encoding: None,
        local_rerank: false,
        bundle_profile: None,
        scaled: None,
        hierarchical_ivf: None,
    };
    match kind {
        BuilderKind::Full => {
            let archive = crate::text::TextArchive {
                format_version: 1,
                files: vec![],
            };
            Box::pin(async move {
                checkpoint::save_centroid_checkpoint(
                    store.as_ref(),
                    &id,
                    &schema,
                    cursor,
                    &records,
                    &archive,
                    build,
                )
                .await
            })
        }
        BuilderKind::VectorOnly => Box::pin(async move {
            let snapshot = Snapshot {
                schema,
                cursor,
                wal_floor: 0,
                manifest: None,
                slot_cut: None,
                wal: vec![],
            };
            let changed = BTreeSet::new();
            let page_budget = checkpoint::BuildPageBudget::default();
            Ok(checkpoint::save_vector_checkpoint(
                store.as_ref(),
                &id,
                &snapshot,
                &changed,
                records,
                &page_budget,
                Some(build),
            )
            .await?
            .expect("eligible vector-only fixture must produce a checkpoint"))
        }),
    }
}

async fn wait_for_worker(
    control: TrainingGateControl,
    expected: TrainingWorkerEvent,
    work: Option<&mut BuildFuture>,
) -> TrainingGateControl {
    let waiter = tokio::task::spawn_blocking(move || {
        let actual = control
            .events
            .recv_timeout(Duration::from_secs(5))
            .unwrap_or_else(|error| panic!("training worker must reach {expected:?}: {error}"));
        assert_eq!(actual, expected);
        control
    });
    match work {
        Some(work) => {
            tokio::select! {
                control = waiter => control.unwrap(),
                result = work => panic!("worker must not finish while gated at {expected:?}: {result:?}"),
            }
        }
        None => waiter.await.unwrap(),
    }
}

async fn advance_worker(
    control: TrainingGateControl,
    expected: TrainingWorkerEvent,
    work: Option<&mut BuildFuture>,
) -> TrainingGateControl {
    control.release.send(()).unwrap();
    wait_for_worker(control, expected, work).await
}

async fn finish_reserved_build(
    mut control: TrainingGateControl,
    mut work: BuildFuture,
) -> (TrainingGateControl, Result<ObjectRef>) {
    control = advance_worker(control, TrainingWorkerEvent::Planned, Some(&mut work)).await;
    control = advance_worker(
        control,
        TrainingWorkerEvent::ReservationReleased,
        Some(&mut work),
    )
    .await;
    control.release.send(()).unwrap();
    let result = work.await;
    (control, result)
}

async fn finish_gated_build(
    control: TrainingGateControl,
    mut work: BuildFuture,
) -> (TrainingGateControl, Result<ObjectRef>) {
    let control = wait_for_worker(control, TrainingWorkerEvent::Reserved, Some(&mut work)).await;
    finish_reserved_build(control, work).await
}

async fn assert_no_checkpoint_publication(store: &RecordingStore, kind: BuilderKind) {
    let puts = store.puts.lock().await;
    assert!(
        puts.iter().all(|key| {
            !key.ends_with("/manifest")
                && !key.split('/').any(|component| {
                    matches!(
                        component,
                        "centroids" | "packed-centroids" | "compact-centroids"
                    )
                })
        }),
        "cancelled planning must not upload any checkpoint authority: {puts:?}"
    );
    if matches!(kind, BuilderKind::Full) {
        assert!(
            puts.is_empty(),
            "full-builder workers precede every upload: {puts:?}"
        );
    }
}

fn engine_with_training_budget(
    store: Arc<RecordingStore>,
    metrics: Arc<Metrics>,
    capacity: u64,
) -> Engine {
    Engine::with_limits_and_metrics(
        Arc::new(MemoryMetadata::new()),
        store,
        EngineLimits {
            cpu_tasks: 1,
            background_operations: 1,
            ..EngineLimits::default()
        },
        metrics,
    )
    .unwrap()
    .with_centroid_training_budget(capacity)
    .unwrap()
}

async fn assert_same_training_build(
    store: &RecordingStore,
    schema: &IndexSchema,
    cursor: u64,
    first: &ObjectRef,
    second: &ObjectRef,
) {
    let id = IndexId {
        tenant: "synthetic".into(),
        index: "training-worker".into(),
    };
    let first = checkpoint::read_manifest(store, &id, schema, cursor, first)
        .await
        .unwrap();
    let second = checkpoint::read_manifest(store, &id, schema, cursor, second)
        .await
        .unwrap();
    assert_eq!(first.format_version, second.format_version);
    assert_eq!(first.indexed_through, second.indexed_through);
    assert!(first.record_page_ranges == second.record_page_ranges);
    assert_eq!(first.page_watermarks, second.page_watermarks);
    assert!(first.text_files.is_empty() && second.text_files.is_empty());
    let first_clusters = first.centroids.as_ref().unwrap();
    let second_clusters = second.centroids.as_ref().unwrap();
    assert!(!first_clusters.is_empty());
    assert_eq!(first_clusters.len(), second_clusters.len());
    let mut page_pairs = vec![(&first.records_pages, &second.records_pages)];
    for (first, second) in first_clusters.iter().zip(second_clusters) {
        let first_bits = first
            .center
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>();
        let second_bits = second
            .center
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>();
        assert_eq!(first_bits, second_bits);
        assert_eq!(first.filter_terms, second.filter_terms);
        assert_eq!(first.filter_hints, second.filter_hints);
        page_pairs.extend([
            (&first.pages, &second.pages),
            (&first.rerank_pages, &second.rerank_pages),
        ]);
    }
    for (first_pages, second_pages) in page_pairs {
        assert_eq!(first_pages.len(), second_pages.len());
        for (first, second) in first_pages.iter().zip(second_pages) {
            // Object keys have fresh prefixes. Compare their checksums, lengths
            // and actual bytes rather than treating generated keys as content.
            assert_eq!((&first.sha256, first.bytes), (&second.sha256, second.bytes));
            assert_eq!(
                store.get(first).await.unwrap(),
                store.get(second).await.unwrap()
            );
        }
    }
}

#[tokio::test]
async fn competing_builders_reject_and_recover_after_release() {
    let Fixture { schema, records } = fixture();
    let capacity = s3v_index::training_charge(records.len(), schema.dimension).unwrap();
    let (budget, control) = gated_budget(records.len(), schema.dimension);
    let cpu = Arc::new(Semaphore::new(2));
    let store = RecordingStore::memory();
    let mut first = start_build(
        store.clone(),
        budget.clone(),
        schema.clone(),
        records.clone(),
        cpu.clone(),
        BuilderKind::Full,
        false,
    );
    let control = wait_for_worker(control, TrainingWorkerEvent::Reserved, Some(&mut first)).await;
    assert_eq!(budget.available_bytes(), 0);
    assert!(store.puts.lock().await.is_empty());

    let error = start_build(
        store.clone(),
        budget.clone(),
        schema.clone(),
        records.clone(),
        cpu.clone(),
        BuilderKind::Full,
        false,
    )
    .await
    .unwrap_err();
    assert!(matches!(error, Error::Capacity(message) if message == TRAINING_BUDGET_ERROR));
    assert!(store.puts.lock().await.is_empty());

    assert_eq!(cpu.available_permits(), 1);
    let (control, first_manifest) = finish_reserved_build(control, first).await;
    let first_manifest = first_manifest.unwrap();
    assert_eq!(budget.available_bytes(), capacity);
    assert!(
        store
            .puts
            .lock()
            .await
            .iter()
            .any(|key| key.contains("/centroids/"))
    );

    let recovered = start_build(
        store.clone(),
        budget.clone(),
        schema.clone(),
        records,
        cpu,
        BuilderKind::Full,
        false,
    );
    let (_control, recovered) = finish_gated_build(control, recovered).await;
    let recovered = recovered.unwrap();
    assert_eq!(budget.available_bytes(), capacity);
    assert_same_training_build(&store, &schema, 1024, &first_manifest, &recovered).await;
}

#[tokio::test]
async fn cancellation_before_worker_creates_no_training_reservation() {
    let Fixture { schema, records } = fixture();
    let (budget, control) = gated_budget(records.len(), schema.dimension);
    let store = RecordingStore::memory();
    let (put_started_tx, put_started) = tokio::sync::oneshot::channel();
    let (put_release_tx, put_release) = tokio::sync::oneshot::channel();
    *store.started.lock().await = Some(put_started_tx);
    *store.release.lock().await = Some(put_release);
    let id = IndexId {
        tenant: "synthetic".into(),
        index: "before-worker".into(),
    };
    let snapshot = Snapshot {
        schema,
        cursor: records.len() as u64,
        wal_floor: 0,
        manifest: None,
        slot_cut: None,
        wal: vec![],
    };
    let page_budget = checkpoint::BuildPageBudget::default();
    let build = checkpoint::CentroidBuild {
        cpu: Arc::new(Semaphore::new(1)),
        training_budget: budget.clone(),
        encoding: None,
        local_rerank: false,
        bundle_profile: None,
        scaled: None,
        hierarchical_ivf: None,
    };
    let changed = BTreeSet::new();
    let mut work = Box::pin(checkpoint::save_vector_checkpoint(
        store.as_ref(),
        &id,
        &snapshot,
        &changed,
        records,
        &page_budget,
        Some(build),
    ));
    tokio::select! {
        _ = put_started => {}
        result = &mut work => panic!("upload must still be gated: {result:?}"),
    }
    assert!(matches!(
        control.events.try_recv(),
        Err(std::sync::mpsc::TryRecvError::Empty)
    ));
    drop(work);
    assert!(matches!(
        control.events.try_recv(),
        Err(std::sync::mpsc::TryRecvError::Empty)
    ));
    assert!(put_release_tx.send(()).is_err());
}

async fn check_detached_worker_cleanup(kind: BuilderKind, fail_worker: bool) {
    let Fixture { schema, records } = fixture();
    let capacity = s3v_index::training_charge(records.len(), schema.dimension).unwrap();
    let (budget, control) = gated_budget(records.len(), schema.dimension);
    let cpu = Arc::new(Semaphore::new(1));
    let store = RecordingStore::memory();
    let mut work = start_build(
        store.clone(),
        budget.clone(),
        schema.clone(),
        records.clone(),
        cpu.clone(),
        kind,
        fail_worker,
    );
    let mut control =
        wait_for_worker(control, TrainingWorkerEvent::Reserved, Some(&mut work)).await;
    assert_eq!(budget.available_bytes(), 0);
    assert_eq!(cpu.available_permits(), 0);
    drop(work);
    assert_eq!(budget.available_bytes(), 0);
    assert_eq!(cpu.available_permits(), 0);

    // The real planner has finished, but its reservation must still be held.
    control = advance_worker(control, TrainingWorkerEvent::Planned, None).await;
    assert_eq!(budget.available_bytes(), 0);
    assert_eq!(cpu.available_permits(), 0);
    assert_no_checkpoint_publication(&store, kind).await;

    // The next gate follows the reservation drop and still retains the CPU
    // permit inside the detached worker. This distinguishes cleanup ordering
    // from eventual release after the worker returns.
    control = advance_worker(control, TrainingWorkerEvent::ReservationReleased, None).await;
    assert_eq!(budget.available_bytes(), capacity);
    assert_eq!(cpu.available_permits(), 0);
    assert_no_checkpoint_publication(&store, kind).await;
    control.release.send(()).unwrap();
    let permit = tokio::time::timeout(Duration::from_secs(5), cpu.clone().acquire_owned())
        .await
        .expect("detached planner must finish")
        .unwrap();
    drop(permit);
    assert_eq!(budget.available_bytes(), capacity);
    assert_no_checkpoint_publication(&store, kind).await;

    if fail_worker {
        let invalid = start_build(store, budget.clone(), schema, records, cpu, kind, true);
        let (_control, error) = finish_gated_build(control, invalid).await;
        assert!(
            matches!(error, Err(Error::Dependency(message)) if message == "injected training worker failure")
        );
        assert_eq!(budget.available_bytes(), capacity);
    }
}

#[tokio::test]
async fn cancelled_successful_full_worker_releases_training_before_cpu() {
    check_detached_worker_cleanup(BuilderKind::Full, false).await;
}

#[tokio::test]
async fn cancelled_failing_full_worker_releases_training_before_cpu() {
    check_detached_worker_cleanup(BuilderKind::Full, true).await;
}

#[tokio::test]
async fn cancelled_successful_vector_only_worker_releases_training_before_cpu() {
    check_detached_worker_cleanup(BuilderKind::VectorOnly, false).await;
}

#[tokio::test]
async fn cancelled_failing_vector_only_worker_releases_training_before_cpu() {
    check_detached_worker_cleanup(BuilderKind::VectorOnly, true).await;
}

async fn check_training_budget_replacement(
    kind: BuilderKind,
    fail_worker: bool,
    candidate: Option<u64>,
) {
    let Fixture { schema, records } = fixture();
    let capacity = s3v_index::training_charge(records.len(), schema.dimension).unwrap();
    let candidate = candidate.unwrap_or(capacity as u64 + 1);
    let metrics = Arc::new(Metrics::default());
    let store = RecordingStore::memory();
    let engine = engine_with_training_budget(store.clone(), metrics.clone(), capacity as u64);
    let mut worker_budget = engine.centroid_training_budget().clone();
    let (gate, control) = TrainingGate::channel();
    worker_budget.set_worker_gate(gate);
    let budget = engine.centroid_training_budget().clone();
    assert!(budget.shares_budget_with(&worker_budget));
    let cpu = engine.cpu_owner().clone();
    let mut work = start_build(
        store.clone(),
        worker_budget,
        schema.clone(),
        records.clone(),
        cpu.clone(),
        kind,
        fail_worker,
    );
    let mut control =
        wait_for_worker(control, TrainingWorkerEvent::Reserved, Some(&mut work)).await;
    assert_eq!(budget.available_bytes(), 0);
    assert_eq!(cpu.available_permits(), 0);

    // Dropping the caller's future must not release the detached real worker's
    // training reservation. Do not attribute it a success or error result.
    drop(work);
    assert_eq!(budget.available_bytes(), 0);
    assert_eq!(cpu.available_permits(), 0);

    // The independent page owner remains replaceable while training is live.
    // Retain the ungated clone to assert identity across both consumed builders.
    let engine = engine
        .with_checkpoint_page_budget(checkpoint::DEFAULT_PAGE_BUDGET_BYTES)
        .unwrap();
    assert!(budget.shares_budget_with(engine.centroid_training_budget()));
    let before = metrics.encode_for_test().unwrap();
    let error = engine
        .with_centroid_training_budget(candidate)
        .err()
        .unwrap();
    assert!(
        matches!(error, Error::Invalid(message) if message == "centroid training budget replacement has live reservations")
    );
    assert_eq!(budget.capacity_bytes(), capacity as u64);
    assert_eq!(budget.available_bytes(), 0);
    assert_eq!(cpu.available_permits(), 0);
    assert_eq!(metrics.encode_for_test().unwrap(), before);

    control = advance_worker(control, TrainingWorkerEvent::Planned, None).await;
    assert_eq!(budget.available_bytes(), 0);
    assert_eq!(cpu.available_permits(), 0);
    assert_no_checkpoint_publication(&store, kind).await;
    control = advance_worker(control, TrainingWorkerEvent::ReservationReleased, None).await;
    assert_eq!(budget.available_bytes(), capacity);
    assert_eq!(cpu.available_permits(), 0);
    assert_no_checkpoint_publication(&store, kind).await;
    let final_metrics = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
    assert!(
        final_metrics
            .contains("s3search_build_centroid_training_bytes{kind=\"reserved_bytes\"} 0\n")
    );
    assert!(
        final_metrics.contains(
            "s3search_build_centroid_training_reservations_total{outcome=\"admitted\"} 1\n"
        )
    );
    control.release.send(()).unwrap();
    let permit = tokio::time::timeout(Duration::from_secs(5), cpu.clone().acquire_owned())
        .await
        .expect("the detached training worker must finish")
        .unwrap();
    drop(permit);
    assert_eq!(budget.available_bytes(), capacity);
    assert_no_checkpoint_publication(&store, kind).await;
}

#[tokio::test]
async fn training_budget_replacement_fences_detached_workers() {
    for kind in [BuilderKind::Full, BuilderKind::VectorOnly] {
        for fail_worker in [false, true] {
            for candidate in [None, Some(0)] {
                check_training_budget_replacement(kind, fail_worker, candidate).await;
            }
        }
    }
}

#[tokio::test]
async fn training_budget_replacement_recovers_after_drain() {
    let Fixture { schema, records } = fixture();
    let cursor = records.len() as u64;
    let capacity = s3v_index::training_charge(records.len(), schema.dimension).unwrap();
    let metrics = Arc::new(Metrics::default());
    let store = RecordingStore::memory();
    let engine = engine_with_training_budget(store.clone(), metrics.clone(), capacity as u64);
    let previous = engine.centroid_training_budget().clone();
    let first = start_build(
        store.clone(),
        previous.clone(),
        schema.clone(),
        records.clone(),
        engine.cpu_owner().clone(),
        BuilderKind::Full,
        false,
    )
    .await
    .unwrap();
    assert_eq!(previous.available_bytes(), capacity);
    assert_eq!(engine.cpu_owner().available_permits(), 1);

    let engine = engine
        .with_centroid_training_budget(capacity as u64 + 1)
        .unwrap();
    let replacement = engine.centroid_training_budget().clone();
    assert!(!previous.shares_budget_with(&replacement));
    assert_eq!(replacement.capacity_bytes(), capacity as u64 + 1);
    let second = start_build(
        store.clone(),
        replacement.clone(),
        schema.clone(),
        records,
        engine.cpu_owner().clone(),
        BuilderKind::Full,
        false,
    )
    .await
    .unwrap();
    assert_eq!(replacement.available_bytes(), capacity + 1);
    assert_eq!(engine.cpu_owner().available_permits(), 1);
    assert_same_training_build(&store, &schema, cursor, &first, &second).await;

    for capacity in [0, MAX_TRAINING_BUDGET_BYTES + 1] {
        let error = engine_with_training_budget(
            store.clone(),
            metrics.clone(),
            DEFAULT_TRAINING_BUDGET_BYTES,
        )
        .with_centroid_training_budget(capacity)
        .err()
        .unwrap();
        assert!(
            matches!(error, Error::Invalid(message) if message == "centroid training budget must be 1 byte..4 GiB")
        );
    }
}

#[tokio::test]
async fn training_pressure_preserves_manifest_and_recovers_with_fresh_job() {
    let Fixture { schema, records } = fixture();
    let metadata = Arc::new(MemoryMetadata::new());
    let store = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
        object_store::memory::InMemory::new(),
    )));
    let id = IndexId {
        tenant: "synthetic".into(),
        index: "training-job".into(),
    };
    metadata.create_index(&id, &schema).await.unwrap();
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let engine = Engine::new(metadata.clone(), store.clone()).with_centroid_blocks(true);
    let writer = engine
        .ensure_api_writer(&principal, &id, "training-writer")
        .await
        .unwrap();
    let documents: Vec<_> = records
        .into_values()
        .map(|record| Mutation::Upsert {
            document: record.document,
        })
        .collect();
    for (batch, mutations) in documents.chunks(256).enumerate() {
        engine
            .apply(
                &principal,
                &id,
                &writer,
                &format!("training-write-{batch}"),
                mutations.to_vec(),
            )
            .await
            .unwrap();
    }
    let baseline = engine
        .checkpoint(&principal, &id, &writer, 0)
        .await
        .unwrap();
    assert_eq!(
        metadata.snapshot(&id).await.unwrap().manifest,
        Some(baseline.clone())
    );

    let mut pressured = Engine::new(metadata.clone(), store.clone())
        .with_centroid_blocks(true)
        .with_centroid_training_budget(1)
        .unwrap();
    pressured
        .enqueue_job(&principal, &id, "training-pressure")
        .await
        .unwrap();
    let error = pressured
        .run_job(&principal, &id, "training-pressure", "pressure-worker")
        .await
        .unwrap_err();
    assert!(matches!(error, Error::Capacity(message) if message == TRAINING_BUDGET_ERROR));
    let job = metadata.job(&id, "training-pressure").await.unwrap();
    assert_eq!(job.phase, JobPhase::Failed);
    assert_eq!(job.failure, Some(JobFailure::Capacity));
    assert_eq!(
        metadata.snapshot(&id).await.unwrap().manifest,
        Some(baseline.clone())
    );
    assert_eq!(
        pressured.centroid_training_budget().available_bytes(),
        pressured.centroid_training_budget().capacity_bytes() as usize
    );

    pressured = pressured
        .with_centroid_training_budget(DEFAULT_TRAINING_BUDGET_BYTES)
        .unwrap();
    pressured
        .enqueue_job(&principal, &id, "training-recovery")
        .await
        .unwrap();
    let recovered = pressured
        .run_job(&principal, &id, "training-recovery", "recovery-worker")
        .await
        .unwrap();
    assert_eq!(recovered.generation, baseline.generation + 1);
    assert_eq!(
        metadata.snapshot(&id).await.unwrap().manifest,
        Some(recovered)
    );
    assert_eq!(
        metadata.job(&id, "training-pressure").await.unwrap().phase,
        JobPhase::Failed
    );
}
