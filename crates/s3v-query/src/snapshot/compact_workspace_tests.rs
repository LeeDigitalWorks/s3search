use super::{cache_tests::NoopFactory, compact_workspace::*, *};
use bytes::Bytes;
use s3v_index::{Encoding, centroid_blocks::Cluster};
use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};

#[derive(Default)]
struct WorkspaceObserver {
    capacity: AtomicUsize,
    reserved: AtomicI64,
    admitted: AtomicUsize,
    rejected: AtomicUsize,
}

impl SnapshotObserver for WorkspaceObserver {
    fn observe_checkpoint_load(&self, _: &'static str) {}
    fn observe_centroid_page_lookup(&self, _: bool) {}
    fn observe_centroid_page_read(&self, _: usize) {}
    fn observe_compact_page_read(&self, _: &'static str) {}
    fn observe_filtered_page_lookup(&self, _: bool) {}
    fn observe_centroid_query_route(&self, _: &'static str) {}

    fn set_compact_workspace_gauge(&self, kind: &'static str, value: usize) {
        assert_eq!(kind, "capacity_bytes");
        self.capacity.store(value, Ordering::SeqCst);
    }

    fn adjust_compact_workspace_reserved(&self, delta: i64) {
        self.reserved.fetch_add(delta, Ordering::SeqCst);
    }

    fn observe_compact_workspace(&self, outcome: &'static str) {
        match outcome {
            "admitted" => self.admitted.fetch_add(1, Ordering::SeqCst),
            "rejected" => self.rejected.fetch_add(1, Ordering::SeqCst),
            _ => unreachable!(),
        };
    }
}

#[test]
fn charge_layout_is_checked_and_reservations_release_exactly_once() {
    let observer = Arc::new(WorkspaceObserver::default());
    for capacity in [0, MAX_COMPACT_WORKSPACE_BYTES + 1, usize::MAX] {
        assert!(SharedCompactWorkspaceBudget::with_capacity(capacity, observer.clone()).is_err());
    }
    assert_eq!(candidate_charge(0).unwrap(), 0);
    assert_eq!(selected_record_charge(0, 2).unwrap(), 0);
    assert_eq!(
        candidate_charge(1).unwrap(),
        size_of::<CompactCandidate>()
            + compact_search::COMPACT_HEAP_ENTRY_BYTES
            + s3v_filter::MAX_ID_BYTES
            + size_of::<Vec<CompactCandidate>>()
            + size_of::<(usize, Option<ObjectRef>, Vec<CompactCandidate>)>()
            + size_of::<u64>()
    );
    assert_eq!(
        selected_record_charge(2, 2).unwrap(),
        2 * (size_of::<VersionedDocument>()
            + s3v_filter::MAX_ID_BYTES
            + 2 * size_of::<f32>()
            + s3v_format::MAX_TEXT_BYTES
            + s3v_filter::MAX_METADATA_BYTES)
    );
    assert!(candidate_charge(usize::MAX).is_err());
    assert!(selected_record_charge(usize::MAX, 2).is_err());
    assert!(selected_record_charge(usize::MAX, s3v_format::MAX_DIMENSION).is_err());
    let stats = packed_page_stats();
    let expected_page = stats.record_count * size_of::<VersionedDocument>()
        + stats.record_count * 2 * size_of::<f32>()
        + stats.header_bytes * 2
        + s3v_filter::MAX_ID_BYTES;
    assert_eq!(
        page_charge(stats, 2, CompactPageKind::Canonical).unwrap(),
        expected_page
    );
    assert_eq!(
        page_charge(stats, 2, CompactPageKind::LocalRerank).unwrap(),
        expected_page - s3v_filter::MAX_ID_BYTES
    );
    assert!(
        page_charge(
            PageStats {
                record_count: usize::MAX,
                header_bytes: usize::MAX,
            },
            2,
            CompactPageKind::Canonical
        )
        .is_err()
    );
    let json = canonical_page_stats();
    assert_eq!(json.record_count, 3);
    assert_eq!(
        canonical_page_charge(json, 2).unwrap(),
        json.record_count * size_of::<VersionedDocument>()
            + json.record_count * 2 * size_of::<f32>()
            + json.encoded_bytes * 2
            + s3v_filter::MAX_ID_BYTES
    );
    assert!(
        canonical_page_charge(
            CanonicalStats {
                record_count: 1,
                encoded_bytes: usize::MAX,
            },
            2,
        )
        .is_err()
    );
    for dimension in [0, s3v_format::MAX_DIMENSION + 1, usize::MAX] {
        assert!(selected_record_charge(1, dimension).is_err());
        assert!(page_charge(stats, dimension, CompactPageKind::Canonical).is_err());
        assert!(canonical_page_charge(json, dimension).is_err());
    }

    let owner = SharedCompactWorkspaceBudget::with_capacity(12, observer.clone()).unwrap();
    assert!(owner.shares_budget_with(&owner.clone()));
    assert!(matches!(
        owner.candidates(0),
        Err(Error::Invalid(message)) if message == "compact ANN candidate limit must be positive"
    ));
    assert_eq!(owner.capacity_bytes(), 12);
    assert_eq!(observer.capacity.load(Ordering::SeqCst), 12);
    let first = owner.try_reserve(6).unwrap();
    assert_eq!(owner.reserved_bytes(), 6);
    assert!(matches!(
        owner.try_reserve(7),
        Err(Error::Capacity(message)) if message == COMPACT_WORKSPACE_ERROR
    ));
    assert!(matches!(
        owner.try_reserve(u32::MAX as usize + 1),
        Err(Error::Capacity(message)) if message == COMPACT_WORKSPACE_ERROR
    ));
    let second = owner.clone().try_reserve(6).unwrap();
    drop(first);
    assert_eq!(owner.reserved_bytes(), 6);
    drop(second);
    assert_eq!(owner.reserved_bytes(), 0);
    assert_eq!(observer.reserved.load(Ordering::SeqCst), 0);
    assert_eq!(observer.admitted.load(Ordering::SeqCst), 2);
    assert_eq!(observer.rejected.load(Ordering::SeqCst), 2);
}

fn records() -> Records {
    ["zero", "one", "two"]
        .into_iter()
        .enumerate()
        .map(|(ordinal, key)| {
            let key = key.to_owned();
            let document = Document {
                key: key.clone(),
                vector: vec![ordinal as f32, 0.0],
                text: (ordinal == 0).then(|| "synthetic text".into()),
                metadata: if ordinal == 0 {
                    BTreeMap::from([("label".into(), serde_json::json!("alpha"))])
                } else {
                    BTreeMap::new()
                },
            };
            s3v_format::validate_document(
                &IndexSchema {
                    version: 1,
                    dimension: 2,
                    metric: Metric::Euclidean,
                },
                &document,
            )
            .unwrap();
            (
                key,
                VersionedDocument {
                    sequence: ordinal as u64 + 1,
                    document,
                },
            )
        })
        .collect()
}

fn canonical_page_stats() -> CanonicalStats {
    let index = IndexId {
        tenant: "synthetic".into(),
        index: "compact-workspace".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    let page = s3v_format::checkpoint::encode_canonical_pages(&index, &schema, 3, &records(), &[])
        .unwrap()
        .pop()
        .unwrap()
        .0;
    s3v_format::checkpoint::inspect_canonical_page(&page, &index, &schema, 3).unwrap()
}

fn packed_page_stats() -> PageStats {
    let index = IndexId {
        tenant: "synthetic".into(),
        index: "compact-workspace".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    let page = s3v_format::checkpoint::encode_packed_pages(&index, &schema, 3, records().values())
        .unwrap()
        .pop()
        .unwrap()
        .0;
    s3v_format::checkpoint::inspect_packed_records(&page, &index, &schema, 3).unwrap()
}

struct CompactBatch {
    payload: Bytes,
    missing_selected: bool,
}

impl CompactBatch {
    fn new(records: &Records) -> Self {
        Self {
            payload: s3v_index::compact_candidates::encode(
                Encoding::Int8,
                &[0.0, 0.0],
                2,
                records.values().map(|record| (0, record)),
            )
            .unwrap(),
            missing_selected: false,
        }
    }
}

impl ProtectedCandidateBatch for CompactBatch {
    fn frames(&self, member: usize) -> Result<Vec<(usize, CandidateFrame<'_>)>> {
        assert_eq!(member, 0);
        if self.missing_selected {
            return Ok(Vec::new());
        }
        Ok(vec![(
            0,
            CandidateFrame::from_plaintext(&self.payload, Encoding::Int8),
        )])
    }
}

struct CompactView {
    batch: Arc<CompactBatch>,
    records: Records,
    sequence_disagreement: bool,
    candidate_reads: AtomicUsize,
    rerank_reads: AtomicUsize,
    materialized_records: AtomicUsize,
    page_read_gate: std::sync::Mutex<
        Option<(
            tokio::sync::oneshot::Sender<()>,
            tokio::sync::oneshot::Receiver<()>,
        )>,
    >,
}

#[async_trait::async_trait]
impl ProtectedCheckpointView for CompactView {
    fn packed(&self) -> bool {
        false
    }
    fn page_count(&self) -> usize {
        1
    }
    fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
        unreachable!()
    }
    fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
        unreachable!()
    }
    fn clusters(&self) -> Option<&[Cluster]> {
        None
    }
    fn compact_encoding(&self) -> Option<Encoding> {
        Some(Encoding::Int8)
    }
    async fn read_page(&self, _: SnapshotReadRef<'_>, ordinal: usize) -> Result<Records> {
        assert_eq!(ordinal, 0);
        self.rerank_reads.fetch_add(1, Ordering::SeqCst);
        Ok(self.records.clone())
    }
    async fn read_centroid_page(
        &self,
        _: SnapshotReadRef<'_>,
        _: &ObjectRef,
    ) -> Result<CentroidPageData> {
        unreachable!()
    }
    async fn read_centroid_page_with_budget(
        &self,
        _: SnapshotReadRef<'_>,
        _: &ObjectRef,
        _: &SharedDecodedCentroidPageBudget,
    ) -> Result<CentroidPageData> {
        unreachable!()
    }
    async fn read_rerank_page(
        &self,
        _: SnapshotReadRef<'_>,
        _: &ObjectRef,
    ) -> Result<Vec<VersionedDocument>> {
        unreachable!()
    }
    async fn read_page_with_workspace(
        &self,
        _: SnapshotReadRef<'_>,
        ordinal: usize,
        workspace: &SharedCompactWorkspaceBudget,
    ) -> Result<CompactPageRecords> {
        assert_eq!(ordinal, 0);
        self.rerank_reads.fetch_add(1, Ordering::SeqCst);
        let reservation =
            workspace.retain_page_records(packed_page_stats(), 2, CompactPageKind::Canonical)?;
        self.materialized_records
            .fetch_add(self.records.len(), Ordering::SeqCst);
        let mut records = self.records.clone();
        if self.sequence_disagreement {
            records.get_mut("zero").unwrap().sequence = u64::MAX;
        }
        let page = CompactPageRecords::new(records, reservation);
        let gate = self.page_read_gate.lock().unwrap().take();
        if let Some((started, resume)) = gate {
            started.send(()).unwrap();
            resume.await.unwrap();
        }
        Ok(page)
    }

    async fn read_rerank_page_with_workspace(
        &self,
        _: SnapshotReadRef<'_>,
        _: &ObjectRef,
        _: &SharedCompactWorkspaceBudget,
    ) -> Result<CompactPageRecords> {
        unreachable!()
    }

    async fn read_candidate_batch(
        &self,
        _: SnapshotReadRef<'_>,
        reference: &ObjectRef,
        encoding: Encoding,
    ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
        assert_eq!(reference.key, "candidate");
        assert_eq!(encoding, Encoding::Int8);
        self.candidate_reads.fetch_add(1, Ordering::SeqCst);
        Ok(self.batch.clone())
    }
}

struct NoopRead;

#[async_trait::async_trait]
impl SnapshotRead for NoopRead {
    async fn get(&self, _: &ObjectRef) -> Result<Bytes> {
        unreachable!()
    }
}

struct Fixture {
    cache: SnapshotCache,
    checkpoint: CompactView,
    cluster: Cluster,
    key: CheckpointKey,
    cpu: Arc<Semaphore>,
    observer: Arc<WorkspaceObserver>,
}

type WorkspaceFuture<'a> =
    futures::future::BoxFuture<'a, Result<(Vec<crate::SearchHit>, Arc<Records>)>>;

impl Fixture {
    fn new() -> Self {
        let records = records();
        let index = IndexId {
            tenant: "synthetic".into(),
            index: "compact-workspace".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        Self {
            cache: SnapshotCache::new(1024 * 1024, Arc::new(NoopFactory), Arc::new(UnitObserver)),
            checkpoint: CompactView {
                batch: Arc::new(CompactBatch::new(&records)),
                records,
                sequence_disagreement: false,
                candidate_reads: AtomicUsize::new(0),
                rerank_reads: AtomicUsize::new(0),
                materialized_records: AtomicUsize::new(0),
                page_read_gate: std::sync::Mutex::new(None),
            },
            cluster: Cluster {
                center: vec![0.0, 0.0],
                pages: vec![ObjectRef {
                    key: "candidate".into(),
                    bytes: 1,
                    sha256: String::new(),
                }],
                encoding: Some(Encoding::Int8),
                rerank_pages: Vec::new(),
                filter_terms: None,
                filter_hints: None,
                colocated_rerank: false,
                columnar_rerank_meta: Vec::new(),
                posting_row_offsets: Vec::new(),
                rerank_range_descriptors: Vec::new(),
            },
            key: CheckpointKey::new(
                index,
                schema,
                ManifestRef {
                    format_version: 1,
                    generation: 1,
                    indexed_through: 3,
                    object: ObjectRef {
                        key: "manifest".into(),
                        bytes: 1,
                        sha256: String::new(),
                    },
                },
            ),
            cpu: Arc::new(Semaphore::new(1)),
            observer: Arc::new(WorkspaceObserver::default()),
        }
    }

    fn budget(&self, capacity: usize) -> SharedCompactWorkspaceBudget {
        SharedCompactWorkspaceBudget::with_capacity(capacity, self.observer.clone()).unwrap()
    }

    fn shared_budget(
        &mut self,
        capacity: usize,
    ) -> (
        Arc<SharedAnnQueryWorkspaceBudget>,
        SharedCompactWorkspaceBudget,
    ) {
        let owner = Arc::new(SharedAnnQueryWorkspaceBudget::with_capacity(capacity).unwrap());
        let compact =
            SharedCompactWorkspaceBudget::with_shared_budget(owner.clone(), self.observer.clone());
        let scratch = SharedCentroidPageScratchBudget::with_shared_budget(
            owner.clone(),
            Arc::new(UnitObserver),
        );
        self.cache
            .set_centroid_page_scratch_budget(scratch)
            .unwrap();
        (owner, compact)
    }

    fn pre_page_charge() -> usize {
        candidate_charge(3).unwrap() + selected_record_charge(3, 2).unwrap()
    }

    fn full_charge() -> usize {
        Self::pre_page_charge()
            + page_charge(packed_page_stats(), 2, CompactPageKind::Canonical).unwrap()
    }

    fn without_selected_frame() -> Self {
        let mut fixture = Self::new();
        let payload = fixture.checkpoint.batch.payload.clone();
        fixture.checkpoint.batch = Arc::new(CompactBatch {
            payload,
            missing_selected: true,
        });
        fixture
    }

    fn arm_page_read_gate(
        &self,
    ) -> (
        tokio::sync::oneshot::Receiver<()>,
        tokio::sync::oneshot::Sender<()>,
    ) {
        let (started, reached) = tokio::sync::oneshot::channel();
        let (release, resume) = tokio::sync::oneshot::channel();
        *self.checkpoint.page_read_gate.lock().unwrap() = Some((started, resume));
        (reached, release)
    }

    fn work<'a>(&'a self, budget: &'a SharedCompactWorkspaceBudget) -> WorkspaceFuture<'a> {
        Box::pin(async {
            let store = NoopRead;
            let clusters = [&self.cluster];
            let changed = BTreeSet::<&str>::new();
            search_compact_pages(
                &store,
                &self.cache,
                self.cpu.clone(),
                budget,
                &self.key,
                &self.checkpoint,
                Encoding::Int8,
                &clusters,
                crate::CentroidQuery {
                    vector: &[0.0, 0.0],
                    top_k: 2,
                    probes: 1,
                    filter: None,
                },
                Some(3),
                Records::new(),
                &changed,
            )
            .await
        })
    }
}

async fn wait_for_workspace(
    control: CompactWorkspaceControl,
    expected: CompactWorkspaceEvent,
    work: Option<&mut WorkspaceFuture<'_>>,
) -> CompactWorkspaceControl {
    let waiting = tokio::task::spawn_blocking(move || {
        let actual = control
            .events
            .recv_timeout(Duration::from_secs(5))
            .unwrap_or_else(|error| panic!("compact workspace must reach {expected:?}: {error}"));
        assert_eq!(actual, expected);
        control
    });
    match work {
        Some(work) => {
            tokio::select! {
                control = waiting => control.unwrap(),
                _ = work => panic!("compact query finished before {expected:?}"),
            }
        }
        None => waiting.await.unwrap(),
    }
}

async fn advance_workspace(
    control: CompactWorkspaceControl,
    expected: CompactWorkspaceEvent,
    work: Option<&mut WorkspaceFuture<'_>>,
) -> CompactWorkspaceControl {
    control.release.send(()).unwrap();
    wait_for_workspace(control, expected, work).await
}

async fn cpu_permit(cpu: &Arc<Semaphore>) -> tokio::sync::OwnedSemaphorePermit {
    tokio::time::timeout(Duration::from_secs(5), cpu.clone().acquire_owned())
        .await
        .expect("workspace worker must return its CPU permit")
        .unwrap()
}

#[tokio::test]
async fn successful_worker_hands_off_candidates_and_releases_after_rerank() {
    let fixture = Fixture::new();
    let budget = fixture.budget(Fixture::full_charge());
    let (gate, control) = CompactWorkspaceGate::channel();
    let mut budget = budget;
    budget.set_workspace_gate(gate);
    let (reached, release) = budget.arm_rerank_read_gate();
    let mut work = fixture.work(&budget);
    let control =
        wait_for_workspace(control, CompactWorkspaceEvent::Scored(3), Some(&mut work)).await;
    assert_eq!(budget.reserved_bytes(), candidate_charge(3).unwrap());
    assert_eq!(fixture.cpu.available_permits(), 0);

    // Keep the query itself unpolled until the worker has returned its CPU.
    // Its reply can then become ready without also admitting rerank records.
    let control = advance_workspace(control, CompactWorkspaceEvent::WorkerReturned, None).await;
    let permit = cpu_permit(&fixture.cpu).await;
    // The intermediate worker's CPU is released, but its candidate state must
    // remain alive for the subsequent full-precision reads in the query future.
    assert_eq!(budget.reserved_bytes(), candidate_charge(3).unwrap());
    drop(permit);
    drop(control);

    tokio::select! {
        result = reached => result.unwrap(),
        _ = &mut work => panic!("query must pause after rerank admission and before full-page reads"),
    }
    assert_eq!(budget.reserved_bytes(), Fixture::pre_page_charge());
    assert_eq!(fixture.checkpoint.rerank_reads.load(Ordering::SeqCst), 0);
    assert_eq!(fixture.cpu.available_permits(), 1);
    release.send(()).unwrap();

    let (hits, documents) = work.await.unwrap();
    assert_eq!(
        hits.iter().map(|hit| hit.key.as_str()).collect::<Vec<_>>(),
        ["zero", "one"]
    );
    assert_eq!(documents.len(), 2);
    assert_eq!(documents["zero"].document.metadata["label"], "alpha");
    // Returned records are terminal owned values, not a claimed lease on the
    // ended workspace. They remain valid after both private guards drain.
    assert_eq!(budget.reserved_bytes(), 0);
    assert_eq!(fixture.cpu.available_permits(), 1);
    assert_eq!(fixture.checkpoint.candidate_reads.load(Ordering::SeqCst), 1);
    assert_eq!(fixture.checkpoint.rerank_reads.load(Ordering::SeqCst), 1);
    assert_eq!(fixture.observer.reserved.load(Ordering::SeqCst), 0);
    assert_eq!(fixture.observer.admitted.load(Ordering::SeqCst), 3);
}

async fn check_detached_or_failing_worker_cleanup(fail: bool, cancel: bool) {
    let fixture = Fixture::new();
    let (gate, control) = CompactWorkspaceGate::channel();
    control.fail.store(fail, Ordering::SeqCst);
    let mut budget = fixture.budget(Fixture::full_charge());
    budget.set_workspace_gate(gate);
    let mut work = fixture.work(&budget);
    let control =
        wait_for_workspace(control, CompactWorkspaceEvent::Scored(3), Some(&mut work)).await;
    assert_eq!(budget.reserved_bytes(), candidate_charge(3).unwrap());
    assert_eq!(fixture.cpu.available_permits(), 0);
    if cancel {
        drop(work);
        assert_eq!(budget.reserved_bytes(), candidate_charge(3).unwrap());
        assert_eq!(fixture.cpu.available_permits(), 0);
        let control =
            advance_workspace(control, CompactWorkspaceEvent::WorkspaceReleased, None).await;
        assert_eq!(budget.reserved_bytes(), 0);
        assert_eq!(fixture.cpu.available_permits(), 0);
        assert_eq!(fixture.checkpoint.rerank_reads.load(Ordering::SeqCst), 0);
        control.release.send(()).unwrap();
        let permit = cpu_permit(&fixture.cpu).await;
        drop(permit);
        drop(control);
        assert_eq!(budget.reserved_bytes(), 0);
        assert_eq!(fixture.observer.reserved.load(Ordering::SeqCst), 0);
        return;
    }

    let control = advance_workspace(
        control,
        CompactWorkspaceEvent::WorkspaceReleased,
        Some(&mut work),
    )
    .await;
    assert_eq!(budget.reserved_bytes(), 0);
    assert_eq!(fixture.cpu.available_permits(), 0);
    assert_eq!(fixture.checkpoint.rerank_reads.load(Ordering::SeqCst), 0);
    control.release.send(()).unwrap();
    let result = work.await;
    assert!(matches!(
        result,
        Err(Error::Dependency(message)) if message == "injected compact ANN scoring failure"
    ));
    let permit = cpu_permit(&fixture.cpu).await;
    drop(permit);
    assert_eq!(fixture.cpu.available_permits(), 1);
    drop(control);
    assert_eq!(budget.reserved_bytes(), 0);
    assert_eq!(fixture.observer.reserved.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn cancelled_successful_worker_releases_unsent_candidates_before_cpu() {
    check_detached_or_failing_worker_cleanup(false, true).await;
}

#[tokio::test]
async fn cancelled_failing_worker_releases_candidates_before_cpu() {
    check_detached_or_failing_worker_cleanup(true, true).await;
}

#[tokio::test]
async fn failing_worker_releases_candidates_before_returning_error_or_cpu() {
    check_detached_or_failing_worker_cleanup(true, false).await;
}

#[tokio::test]
async fn missing_candidate_frame_preserves_corruption_and_releases_workspace() {
    let fixture = Fixture::without_selected_frame();
    let budget = fixture.budget(Fixture::full_charge());
    let result = fixture.work(&budget).await;
    assert!(matches!(
        result,
        Err(Error::Corrupt(message)) if message == "candidate bundle missing selected centroid"
    ));
    assert_eq!(budget.reserved_bytes(), 0);
    assert_eq!(fixture.checkpoint.candidate_reads.load(Ordering::SeqCst), 1);
    assert_eq!(fixture.checkpoint.rerank_reads.load(Ordering::SeqCst), 0);
    let permit = cpu_permit(&fixture.cpu).await;
    drop(permit);
    assert_eq!(fixture.cpu.available_permits(), 1);
    assert_eq!(fixture.observer.reserved.load(Ordering::SeqCst), 0);
    assert_eq!(fixture.observer.admitted.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn cancellation_before_worker_start_releases_candidate_workspace() {
    let mut fixture = Fixture::new();
    fixture
        .cache
        .set_centroid_scoring_cpu_wait(std::time::Duration::from_secs(1));
    let cpu = fixture.cpu.clone().try_acquire_owned().unwrap();
    let budget = fixture.budget(Fixture::full_charge());
    let mut work = fixture.work(&budget);
    assert!(futures::poll!(&mut work).is_pending());
    assert_eq!(fixture.checkpoint.candidate_reads.load(Ordering::SeqCst), 1);
    assert_eq!(fixture.checkpoint.rerank_reads.load(Ordering::SeqCst), 0);
    assert_eq!(budget.reserved_bytes(), candidate_charge(3).unwrap());
    assert_eq!(fixture.cpu.available_permits(), 0);
    drop(work);
    assert_eq!(budget.reserved_bytes(), 0);
    drop(cpu);
    assert_eq!(fixture.cpu.available_permits(), 1);
    assert_eq!(fixture.observer.reserved.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn candidate_and_selected_rerank_pressure_are_bounded_and_recover() {
    let fixture = Fixture::new();
    let too_small = fixture.budget(candidate_charge(3).unwrap() - 1);
    assert!(matches!(
        fixture.work(&too_small).await,
        Err(Error::Capacity(message)) if message == COMPACT_WORKSPACE_ERROR
    ));
    assert_eq!(too_small.reserved_bytes(), 0);
    assert_eq!(fixture.checkpoint.candidate_reads.load(Ordering::SeqCst), 0);
    assert_eq!(fixture.cpu.available_permits(), 1);

    // The selected-record charge is admitted after real candidate scoring and
    // before canonical rerank reads. Its failure cannot retain a private heap.
    let selected_short =
        fixture.budget(candidate_charge(3).unwrap() + selected_record_charge(3, 2).unwrap() - 1);
    assert!(matches!(
        fixture.work(&selected_short).await,
        Err(Error::Capacity(message)) if message == COMPACT_WORKSPACE_ERROR
    ));
    assert_eq!(fixture.checkpoint.candidate_reads.load(Ordering::SeqCst), 1);
    assert_eq!(fixture.checkpoint.rerank_reads.load(Ordering::SeqCst), 0);
    assert_eq!(selected_short.reserved_bytes(), 0);
    assert_eq!(fixture.cpu.available_permits(), 1);

    let source_short = fixture.budget(Fixture::full_charge() - 1);
    assert!(matches!(
        fixture.work(&source_short).await,
        Err(Error::Capacity(message)) if message == COMPACT_WORKSPACE_ERROR
    ));
    assert_eq!(fixture.checkpoint.candidate_reads.load(Ordering::SeqCst), 2);
    assert_eq!(fixture.checkpoint.rerank_reads.load(Ordering::SeqCst), 1);
    assert_eq!(
        fixture
            .checkpoint
            .materialized_records
            .load(Ordering::SeqCst),
        0
    );
    assert_eq!(source_short.reserved_bytes(), 0);
    assert_eq!(fixture.cpu.available_permits(), 1);

    let budget = fixture.budget(Fixture::full_charge());
    let held = budget.try_reserve(Fixture::full_charge()).unwrap();
    assert!(matches!(
        fixture.work(&budget).await,
        Err(Error::Capacity(message)) if message == COMPACT_WORKSPACE_ERROR
    ));
    assert_eq!(fixture.checkpoint.candidate_reads.load(Ordering::SeqCst), 2);
    assert_eq!(fixture.cpu.available_permits(), 1);
    drop(held);
    let (hits, _) = fixture.work(&budget).await.unwrap();
    assert_eq!(
        hits.iter().map(|hit| hit.key.as_str()).collect::<Vec<_>>(),
        ["zero", "one"]
    );
    assert_eq!(budget.reserved_bytes(), 0);
    assert_eq!(fixture.observer.reserved.load(Ordering::SeqCst), 0);
    assert_eq!(fixture.cpu.available_permits(), 1);
}

#[tokio::test]
async fn shared_worker_handoff_preserves_results_and_drains_workspace() {
    let mut fixture = Fixture::new();
    let (owner, mut budget) = fixture.shared_budget(Fixture::full_charge());
    let (gate, control) = CompactWorkspaceGate::channel();
    budget.set_workspace_gate(gate);
    let (reached, release) = budget.arm_rerank_read_gate();
    let mut work = fixture.work(&budget);
    let control =
        wait_for_workspace(control, CompactWorkspaceEvent::Scored(3), Some(&mut work)).await;
    assert!(budget.has_shared_budget());
    assert!(budget.shares_ann_query_workspace_budget(&owner));
    assert_eq!(owner.reserved_bytes(), candidate_charge(3).unwrap());
    assert_eq!(budget.reserved_bytes(), owner.reserved_bytes());
    let control = advance_workspace(control, CompactWorkspaceEvent::WorkerReturned, None).await;
    let cpu = cpu_permit(&fixture.cpu).await;
    // Returning worker CPU does not drop candidate workspace still needed by
    // the query's rerank stage or acquire a second aggregate reservation.
    assert_eq!(owner.reserved_bytes(), candidate_charge(3).unwrap());
    drop(cpu);
    drop(control);
    tokio::select! {
        result = reached => result.unwrap(),
        result = &mut work => panic!("query completed before its rerank read: {result:?}"),
    }
    assert_eq!(owner.reserved_bytes(), Fixture::pre_page_charge());
    assert_eq!(fixture.checkpoint.rerank_reads.load(Ordering::SeqCst), 0);
    release.send(()).unwrap();
    let (hits, records) = work.await.unwrap();
    assert_eq!(
        hits.iter().map(|hit| hit.key.as_str()).collect::<Vec<_>>(),
        ["zero", "one"]
    );
    assert_eq!(records.len(), 2);
    assert_eq!(records["zero"].document.metadata["label"], "alpha");
    assert_eq!(owner.reserved_bytes(), 0);
    assert_eq!(fixture.observer.reserved.load(Ordering::SeqCst), 0);
    assert_eq!(fixture.observer.admitted.load(Ordering::SeqCst), 3);
    assert_eq!(fixture.cpu.available_permits(), 1);
}

#[tokio::test]
async fn shared_cancellation_reclaims_compact_without_erasing_scratch() {
    let mut fixture = Fixture::new();
    let (owner, budget) = fixture.shared_budget(Fixture::full_charge() + 1);
    let scratch =
        SharedCentroidPageScratchBudget::with_shared_budget(owner.clone(), Arc::new(UnitObserver));
    let other = scratch.try_reserve(1).unwrap();
    let (reached, release) = fixture.arm_page_read_gate();
    let mut work = fixture.work(&budget);
    tokio::select! {
        result = reached => result.unwrap(),
        result = &mut work => panic!("query completed while its guarded page was gated: {result:?}"),
    }
    assert_eq!(owner.reserved_bytes(), Fixture::full_charge() + 1);
    assert_eq!(
        fixture.observer.reserved.load(Ordering::SeqCst),
        Fixture::full_charge() as i64
    );
    assert_eq!(fixture.checkpoint.rerank_reads.load(Ordering::SeqCst), 1);
    drop(work);
    drop(release);
    // Cancellation can detach cleanup. Bound the wait for that worker to destroy
    // its private pages before their reservation and then release CPU.
    let cpu = cpu_permit(&fixture.cpu).await;
    drop(cpu);
    assert_eq!(owner.reserved_bytes(), 1);
    assert_eq!(fixture.observer.reserved.load(Ordering::SeqCst), 0);
    drop(other);
    assert_eq!(owner.reserved_bytes(), 0);
}

#[tokio::test]
async fn cancellation_after_page_materialization_drains_all_private_workspace() {
    let fixture = Fixture::new();
    let budget = fixture.budget(Fixture::full_charge());
    let (reached, release) = fixture.arm_page_read_gate();
    let mut work = fixture.work(&budget);
    tokio::select! {
        result = reached => result.unwrap(),
        _ = &mut work => panic!("query completed while its guarded page was gated"),
    }
    assert_eq!(budget.reserved_bytes(), Fixture::full_charge());
    assert_eq!(fixture.observer.admitted.load(Ordering::SeqCst), 3);
    assert_eq!(fixture.checkpoint.rerank_reads.load(Ordering::SeqCst), 1);
    assert_eq!(
        fixture
            .checkpoint
            .materialized_records
            .load(Ordering::SeqCst),
        3
    );
    drop(work);
    drop(release);
    assert_eq!(budget.reserved_bytes(), 0);
    let permit = cpu_permit(&fixture.cpu).await;
    drop(permit);
    assert_eq!(fixture.observer.reserved.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn canonical_sequence_disagreement_preserves_corruption_and_drains_pages() {
    let mut fixture = Fixture::new();
    fixture.checkpoint.sequence_disagreement = true;
    let budget = fixture.budget(Fixture::full_charge());
    let result = fixture.work(&budget).await;
    assert!(matches!(
        result,
        Err(Error::Corrupt(message)) if message == "compact candidate disagrees with canonical record"
    ));
    assert_eq!(fixture.checkpoint.rerank_reads.load(Ordering::SeqCst), 1);
    assert_eq!(
        fixture
            .checkpoint
            .materialized_records
            .load(Ordering::SeqCst),
        3
    );
    assert_eq!(budget.reserved_bytes(), 0);
    let permit = cpu_permit(&fixture.cpu).await;
    drop(permit);
    assert_eq!(fixture.observer.reserved.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn multi_page_candidate_wave_acquires_single_cpu_permit_without_starvation() {
    struct MultiPageBatch {
        member: usize,
        payload: Bytes,
    }

    impl ProtectedCandidateBatch for MultiPageBatch {
        fn frames(&self, member: usize) -> Result<Vec<(usize, CandidateFrame<'_>)>> {
            assert_eq!(member, self.member);
            Ok(vec![(
                member,
                CandidateFrame::from_plaintext(&self.payload, Encoding::Int8),
            )])
        }
    }

    struct MultiPageView {
        batches: Vec<Arc<MultiPageBatch>>,
        records: Records,
        cpu: Arc<Semaphore>,
        candidate_reads: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl ProtectedCheckpointView for MultiPageView {
        fn packed(&self) -> bool {
            false
        }
        fn page_count(&self) -> usize {
            1
        }
        fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
            unreachable!()
        }
        fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
            unreachable!()
        }
        fn clusters(&self) -> Option<&[Cluster]> {
            None
        }
        fn compact_encoding(&self) -> Option<Encoding> {
            Some(Encoding::Int8)
        }
        async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
            unreachable!()
        }
        async fn read_centroid_page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
        ) -> Result<CentroidPageData> {
            unreachable!()
        }
        async fn read_centroid_page_with_budget(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: &SharedDecodedCentroidPageBudget,
        ) -> Result<CentroidPageData> {
            unreachable!()
        }
        async fn read_rerank_page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
        ) -> Result<Vec<VersionedDocument>> {
            unreachable!()
        }
        async fn read_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            ordinal: usize,
            workspace: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            assert_eq!(ordinal, 0);
            let reservation = workspace.retain_page_records(
                packed_page_stats(),
                2,
                CompactPageKind::Canonical,
            )?;
            Ok(CompactPageRecords::new(self.records.clone(), reservation))
        }
        async fn read_rerank_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            unreachable!()
        }
        async fn read_candidate_batch(
            &self,
            _: SnapshotReadRef<'_>,
            reference: &ObjectRef,
            encoding: Encoding,
        ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
            assert_eq!(encoding, Encoding::Int8);
            let idx: usize = reference
                .key
                .strip_prefix("candidate-")
                .unwrap()
                .parse()
                .unwrap();
            // Stagger completions AND briefly hold the single shared CPU permit during a fetch
            // (simulating ciphertext decrypt contention) so a per-page-wave scorer would both
            // bounce CPU multiple times and contend with sibling decrypts.
            if idx == 1 {
                tokio::task::yield_now().await;
            } else if idx == 2 {
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                let permit = self.cpu.clone().acquire_owned().await.unwrap();
                drop(permit);
            }
            self.candidate_reads.fetch_add(1, Ordering::SeqCst);
            Ok(self.batches[idx].clone())
        }
    }

    let fixture = Fixture::new();
    let records = records();
    let record_list: Vec<VersionedDocument> = records.values().cloned().collect();
    let mut batches = Vec::with_capacity(3);
    let mut clusters = Vec::with_capacity(3);
    for (idx, doc) in record_list.iter().enumerate() {
        let payload = s3v_index::compact_candidates::encode(
            Encoding::Int8,
            &[0.0, 0.0],
            2,
            std::iter::once((0u32, doc)),
        )
        .unwrap();
        batches.push(Arc::new(MultiPageBatch {
            member: idx,
            payload,
        }));
        clusters.push(Cluster {
            center: vec![0.0, 0.0],
            pages: vec![ObjectRef {
                key: format!("candidate-{idx}"),
                bytes: 1,
                sha256: String::new(),
            }],
            encoding: Some(Encoding::Int8),
            rerank_pages: Vec::new(),
            filter_terms: None,
            filter_hints: None,
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
            rerank_range_descriptors: Vec::new(),
        });
    }

    let view = MultiPageView {
        batches,
        records,
        cpu: fixture.cpu.clone(),
        candidate_reads: AtomicUsize::new(0),
    };
    let (gate, control) = CompactWorkspaceGate::channel();
    let mut budget = fixture.budget(Fixture::full_charge());
    budget.set_workspace_gate(gate);

    let cluster_refs: Vec<&Cluster> = clusters.iter().collect();
    let store = NoopRead;
    let changed = BTreeSet::<&str>::new();
    let scored_waves = std::sync::Arc::new(AtomicUsize::new(0));
    let counted = scored_waves.clone();
    let gate_driver = std::thread::spawn(move || {
        while let Ok(event) = control.events.recv() {
            if matches!(event, CompactWorkspaceEvent::Scored(_)) {
                counted.fetch_add(1, Ordering::SeqCst);
                let _ = control.release.send(());
            } else if matches!(event, CompactWorkspaceEvent::WorkspaceReleased) {
                let _ = control.release.send(());
            }
        }
    });

    let (hits, _) = {
        let work = search_compact_pages(
            &store,
            &fixture.cache,
            fixture.cpu.clone(),
            &budget,
            &fixture.key,
            &view,
            Encoding::Int8,
            &cluster_refs,
            crate::CentroidQuery {
                vector: &[0.0, 0.0],
                top_k: 2,
                probes: 3,
                filter: None,
            },
            None,
            BTreeMap::new(),
            &changed,
        );
        work.await.unwrap()
    };
    drop(budget);
    gate_driver.join().unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!(view.candidate_reads.load(Ordering::SeqCst), 3);
    assert_eq!(
        scored_waves.load(Ordering::SeqCst),
        1,
        "entire 3-page candidate wave must acquire CPU scoring permit exactly once"
    );
}

#[test]
fn selected_record_charge_with_payload_omits_unused_text_and_metadata() {
    let observer = Arc::new(WorkspaceObserver::default());
    let dim = 4usize;
    let base_per_record =
        size_of::<VersionedDocument>() + s3v_filter::MAX_ID_BYTES + dim * size_of::<f32>();

    let cases = [
        (
            "neither_text_nor_metadata",
            3usize,
            false,
            false,
            3 * base_per_record,
        ),
        (
            "metadata_only",
            3,
            true,
            false,
            3 * (base_per_record + s3v_filter::MAX_METADATA_BYTES),
        ),
        (
            "text_only",
            3,
            false,
            true,
            3 * (base_per_record + s3v_format::MAX_TEXT_BYTES),
        ),
        (
            "both_text_and_metadata",
            3,
            true,
            true,
            selected_record_charge(3, dim).unwrap(),
        ),
        ("zero_count", 0, true, true, 0),
    ];

    for (name, count, include_metadata, include_text, expected) in cases {
        let charge =
            selected_record_charge_with_payload(count, dim, include_metadata, include_text)
                .unwrap_or_else(|err| panic!("{name}: unexpected error {err:?}"));
        assert_eq!(charge, expected, "{name}");

        let owner =
            SharedCompactWorkspaceBudget::with_capacity(charge.max(1), observer.clone()).unwrap();
        let _res = owner
            .select_records_with_payload(count, dim, include_metadata, include_text)
            .unwrap_or_else(|err| panic!("{name}: reserve failed {err:?}"));
    }

    assert!(
        selected_record_charge_with_payload(usize::MAX, dim, false, false).is_err(),
        "overflow_without_text_or_metadata"
    );
    assert!(
        selected_record_charge_with_payload(usize::MAX, dim, true, false).is_err(),
        "overflow_metadata_only"
    );
    assert!(
        selected_record_charge_with_payload(1, 0, false, false).is_err(),
        "invalid_zero_dimension"
    );
}

#[test]
fn max_selected_candidates_for_budget_with_payload_scales_and_stays_within_half_budget() {
    let observer = Arc::new(WorkspaceObserver::default());
    let workspace = SharedCompactWorkspaceBudget::with_capacity(
        DEFAULT_COMPACT_WORKSPACE_BYTES,
        observer.clone(),
    )
    .unwrap();
    let dim = 128usize;

    let slim_limit = max_selected_candidates_for_budget_with_payload(&workspace, dim, false, false);
    let meta_limit = max_selected_candidates_for_budget_with_payload(&workspace, dim, true, false);
    let text_limit = max_selected_candidates_for_budget_with_payload(&workspace, dim, false, true);
    let full_limit = max_selected_candidates_for_budget_with_payload(&workspace, dim, true, true);
    assert_eq!(
        full_limit,
        max_selected_candidates_for_budget(&workspace, dim)
    );
    assert!(slim_limit > meta_limit);
    assert!(slim_limit > text_limit);
    assert!(slim_limit > full_limit);

    let half_capacity = workspace.capacity_bytes() / 2;
    for (name, limit, include_metadata, include_text) in [
        ("neither_text_nor_metadata", slim_limit, false, false),
        ("metadata_only", meta_limit, true, false),
        ("text_only", text_limit, false, true),
        ("both_text_and_metadata", full_limit, true, true),
    ] {
        let charge =
            selected_record_charge_with_payload(limit, dim, include_metadata, include_text)
                .unwrap_or_else(|err| panic!("{name}: unexpected charge error {err:?}"));
        assert!(
            charge <= half_capacity,
            "{name}: charge {charge} exceeded half capacity {half_capacity}"
        );
    }

    // Small capacity clamps to at least 1 candidate.
    let tiny = SharedCompactWorkspaceBudget::with_capacity(64, observer).unwrap();
    assert_eq!(
        max_selected_candidates_for_budget_with_payload(&tiny, dim, false, false),
        1
    );
}
