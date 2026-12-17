use super::*;
use bytes::Bytes;
use s3v_index::centroid_blocks::Cluster;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};

pub(super) struct NoopFactory;

#[async_trait::async_trait]
impl ProtectedCheckpointFactory for NoopFactory {
    async fn original(
        &self,
        _: SnapshotReadRef<'_>,
        _: &IndexId,
        _: &IndexSchema,
        _: &ManifestRef,
    ) -> Result<(Records, Option<TextArchiveData>)> {
        unreachable!()
    }
    async fn records(
        &self,
        _: SnapshotReadRef<'_>,
        _: &IndexId,
        _: &IndexSchema,
        _: &ManifestRef,
    ) -> Result<(Records, u64)> {
        unreachable!()
    }
    async fn keys(
        &self,
        _: SnapshotReadRef<'_>,
        _: &IndexId,
        _: &IndexSchema,
        _: &ManifestRef,
        _: &BTreeSet<&str>,
    ) -> Result<Records> {
        unreachable!()
    }
    async fn page(
        &self,
        _: SnapshotReadRef<'_>,
        _: &IndexId,
        _: &IndexSchema,
        _: &ManifestRef,
        _: &str,
        _: usize,
        _: &BTreeSet<&str>,
    ) -> Result<Records> {
        unreachable!()
    }
    async fn open_view(
        &self,
        _: SnapshotReadRef<'_>,
        _: &IndexId,
        _: &IndexSchema,
        _: &ManifestRef,
    ) -> Result<ProtectedView> {
        unreachable!()
    }
}

#[derive(Default)]
struct ScratchObserver {
    capacity_bytes: AtomicUsize,
    capacity_writes: AtomicUsize,
    reserved_bytes: AtomicI64,
    admitted: AtomicUsize,
    rejected: AtomicUsize,
}

impl SnapshotObserver for ScratchObserver {
    fn observe_checkpoint_load(&self, _: &'static str) {}
    fn observe_centroid_page_lookup(&self, _: bool) {}
    fn observe_centroid_page_read(&self, _: usize) {}
    fn observe_compact_page_read(&self, _: &'static str) {}
    fn observe_filtered_page_lookup(&self, _: bool) {}
    fn observe_centroid_query_route(&self, _: &'static str) {}

    fn observe_centroid_page_scratch(&self, outcome: &'static str) {
        match outcome {
            "admitted" => self.admitted.fetch_add(1, Ordering::SeqCst),
            "rejected" => self.rejected.fetch_add(1, Ordering::SeqCst),
            _ => unreachable!(),
        };
    }

    fn set_centroid_page_scratch_gauge(&self, kind: &'static str, value: usize) {
        assert_eq!(kind, "capacity_bytes");
        self.capacity_bytes.store(value, Ordering::SeqCst);
        self.capacity_writes.fetch_add(1, Ordering::SeqCst);
    }

    fn adjust_centroid_page_scratch_reserved(&self, delta: i64) {
        self.reserved_bytes.fetch_add(delta, Ordering::SeqCst);
    }
}

pub(super) struct NoopRead;

#[async_trait::async_trait]
impl SnapshotRead for NoopRead {
    async fn get(&self, _: &ObjectRef) -> Result<Bytes> {
        unreachable!()
    }
}

pub(super) struct Pages {
    records: BTreeMap<String, Vec<VersionedDocument>>,
    reads: AtomicUsize,
    read_gate: std::sync::Mutex<Option<(String, tokio::sync::oneshot::Receiver<()>)>>,
    read_waiting: AtomicBool,
    budget_gate: std::sync::Mutex<Option<tokio::sync::oneshot::Receiver<()>>>,
    budget_waiting: AtomicBool,
}

impl Pages {
    pub(super) fn new(page_count: usize) -> Self {
        Self {
            records: (0..page_count)
                .map(|page| {
                    let key = format!("record-{page}");
                    (
                        format!("page-{page}"),
                        vec![VersionedDocument {
                            sequence: page as u64 + 1,
                            document: s3v_proto::Document {
                                key,
                                vector: vec![page as f32, 0.0],
                                text: None,
                                metadata: BTreeMap::new(),
                            },
                        }],
                    )
                })
                .collect(),
            reads: AtomicUsize::new(0),
            read_gate: std::sync::Mutex::new(None),
            read_waiting: AtomicBool::new(false),
            budget_gate: std::sync::Mutex::new(None),
            budget_waiting: AtomicBool::new(false),
        }
    }

    fn gate_next_read(&self, page: &str, release: tokio::sync::oneshot::Receiver<()>) {
        *self.read_gate.lock().unwrap() = Some((page.into(), release));
    }

    pub(super) fn gate_budgeted_read(&self, release: tokio::sync::oneshot::Receiver<()>) {
        *self.budget_gate.lock().unwrap() = Some(release);
    }

    pub(super) fn budget_read_waiting(&self) -> bool {
        self.budget_waiting.load(Ordering::SeqCst)
    }

    pub(super) fn read_count(&self) -> usize {
        self.reads.load(Ordering::SeqCst)
    }

    pub(super) fn cache_charge(&self, ordinal: usize) -> usize {
        1024 + self.records[&format!("page-{ordinal}")]
            .iter()
            .map(record_charge)
            .sum::<usize>()
    }

    fn page(&self, ordinal: usize) -> CentroidPageData {
        CentroidPageData::from_records(self.records[&format!("page-{ordinal}")].clone(), 1)
    }
}

#[async_trait::async_trait]
impl ProtectedCheckpointView for Pages {
    fn packed(&self) -> bool {
        true
    }
    fn page_count(&self) -> usize {
        self.records.len()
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
    fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
        None
    }
    async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
        unreachable!()
    }
    async fn read_centroid_page(
        &self,
        _: SnapshotReadRef<'_>,
        reference: &ObjectRef,
    ) -> Result<CentroidPageData> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        let gated = self
            .read_gate
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|(page, _)| page == &reference.key);
        if gated {
            let (_, release) = self.read_gate.lock().unwrap().take().unwrap();
            self.read_waiting.store(true, Ordering::SeqCst);
            release.await.unwrap();
        }
        Ok(CentroidPageData::from_records(
            self.records
                .get(&reference.key)
                .expect("fixture page identity")
                .clone(),
            1,
        ))
    }
    async fn read_centroid_page_with_budget(
        &self,
        store: SnapshotReadRef<'_>,
        reference: &ObjectRef,
        budget: &SharedDecodedCentroidPageBudget,
    ) -> Result<CentroidPageData> {
        // This fixture starts from prepared records; the real Root reader bounds
        // admission before decode and is exercised through the Root integration.
        let page = self.read_centroid_page(store, reference).await?;
        let header_bytes = page
            .records
            .iter()
            .map(|record| {
                record.document.key.len()
                    + record.document.text.as_ref().map_or(0, String::len)
                    + serde_json::to_vec(&record.document.metadata).unwrap().len()
            })
            .sum();
        let reservation = budget.retain_records(
            s3v_format::checkpoint::PackedRecordsStats {
                record_count: page.records.len(),
                header_bytes,
            },
            2,
        )?;
        let release = self.budget_gate.lock().unwrap().take();
        if let Some(release) = release {
            self.budget_waiting.store(true, Ordering::SeqCst);
            release.await.unwrap();
        }
        Ok(CentroidPageData::from_reserved_records(
            page.records,
            page.encoded_bytes,
            reservation,
        ))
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
        _: usize,
        _: &SharedCompactWorkspaceBudget,
    ) -> Result<CompactPageRecords> {
        unreachable!()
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
        _: &ObjectRef,
        _: s3v_index::Encoding,
    ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
        unreachable!()
    }
}

struct Fixture {
    cache: SnapshotCache,
    pages: Pages,
    key: CheckpointKey,
    clusters: Vec<Cluster>,
    cpu: Arc<Semaphore>,
}

impl Fixture {
    fn new(page_count: usize, capacity: usize) -> Self {
        let index = IndexId {
            tenant: "synthetic".into(),
            index: "page-scratch".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let clusters = (0..page_count)
            .map(|ordinal| Cluster {
                center: vec![ordinal as f64, 0.0],
                pages: vec![ObjectRef {
                    key: format!("page-{ordinal}"),
                    bytes: 1,
                    sha256: String::new(),
                }],
                encoding: None,
                rerank_pages: Vec::new(),
                filter_terms: None,
                filter_hints: None,
                colocated_rerank: false,
                columnar_rerank_meta: Vec::new(),
                posting_row_offsets: Vec::new(),
                rerank_range_descriptors: Vec::new(),
            })
            .collect();
        let mut cache =
            SnapshotCache::new(1024 * 1024, Arc::new(NoopFactory), Arc::new(UnitObserver));
        cache
            .set_centroid_page_scratch_budget(
                SharedCentroidPageScratchBudget::with_capacity(capacity, Arc::new(UnitObserver))
                    .unwrap(),
            )
            .unwrap();
        Self {
            cache,
            pages: Pages::new(page_count),
            key: CheckpointKey::new(
                index,
                schema,
                ManifestRef {
                    format_version: FORMAT_VERSION,
                    generation: 1,
                    indexed_through: page_count as u64,
                    object: ObjectRef {
                        key: "manifest".into(),
                        bytes: 1,
                        sha256: String::new(),
                    },
                },
            ),
            clusters,
            cpu: Arc::new(Semaphore::new(1)),
        }
    }

    async fn query(&self, probes: usize) -> Result<(Vec<crate::SearchHit>, Arc<Records>)> {
        self.query_with_changed(probes, &BTreeSet::new(), None)
            .await
    }

    async fn query_with_changed(
        &self,
        probes: usize,
        changed: &BTreeSet<&str>,
        timing: Option<&mut MaterializationTiming>,
    ) -> Result<(Vec<crate::SearchHit>, Arc<Records>)> {
        let blobs = NoopRead;
        let vector = [0.0, 0.0];
        let mut clusters: Vec<_> = self.clusters.iter().collect();
        route_plan::rank_postings(self.key.schema.metric, &vector, &mut clusters, |cluster| {
            &cluster.center
        });
        search_centroid_pages(
            &blobs,
            &self.cache,
            &self.key,
            &self.pages,
            self.cpu.clone(),
            &clusters,
            crate::CentroidQuery {
                vector: &vector,
                top_k: 1,
                probes,
                filter: None,
            },
            Records::new(),
            changed.iter().map(|key| (*key).to_owned()).collect(),
            timing,
        )
        .await
    }

    fn page_charge(&self, ordinal: usize) -> usize {
        let page = self.pages.page(ordinal);
        centroid_page_budget::CENTROID_PAGE_SCRATCH_OVERHEAD
            + page.records.iter().map(record_charge).sum::<usize>()
    }

    fn identity_charge(&self, ordinal: usize) -> usize {
        centroid_identity_charge(&self.pages.page(ordinal).records)
    }

    fn single_page_capacity(&self) -> usize {
        self.page_charge(0) + self.identity_charge(0)
    }

    fn scratch(&self) -> SharedCentroidPageScratchBudget {
        self.cache.centroid_page_scratch_budget().clone()
    }
}

#[tokio::test]
async fn scoring_cpu_refusal_releases_page_scratch() {
    let fixture = Fixture::new(1, 1024 * 1024);
    let held = fixture.cpu.acquire().await.unwrap();
    let mut timing = MaterializationTiming::default();
    let result = fixture
        .query_with_changed(1, &BTreeSet::new(), Some(&mut timing))
        .await;
    assert!(matches!(result, Err(Error::Capacity(reason)) if reason == "CPU operations"));
    assert_eq!(timing.cpu_refusal, Some("posting_scoring"));
    assert_eq!(fixture.scratch().reserved_bytes(), 0);
    drop(held);
    assert_eq!(fixture.query(1).await.unwrap().0.len(), 1);
}

#[tokio::test]
async fn posting_refusal_samples_only_live_holders_of_its_shared_pool() {
    let mut fixture = Fixture::new(1, 1024 * 1024);
    fixture.cpu = Arc::new(Semaphore::new(3));
    let held_point = checkpoint_cpu_trace::Permit::registered(
        fixture.cpu.clone().try_acquire_owned().unwrap(),
        "wal_replay",
        "point_read",
    );
    let held_write = checkpoint_cpu_trace::Permit::registered(
        fixture.cpu.clone().try_acquire_owned().unwrap(),
        "encrypt",
        "publication",
    );
    let _unknown = fixture.cpu.clone().try_acquire_owned().unwrap();
    let _other_pool = checkpoint_cpu_trace::Permit::registered(
        Arc::new(Semaphore::new(1)).try_acquire_owned().unwrap(),
        "posting_scoring",
        "query",
    );
    let mut timing = MaterializationTiming {
        trace_posting_cpu_refusal: true,
        ..Default::default()
    };
    let changed = BTreeSet::new();
    let err = fixture
        .query_with_changed(1, &changed, Some(&mut timing))
        .await
        .unwrap_err();
    assert!(matches!(err, Error::Capacity(reason) if reason == "CPU operations"));
    assert_eq!(timing.cpu_refusal, Some("posting_scoring"));
    let snapshot = timing.posting_cpu_refusal.unwrap();
    assert_eq!(snapshot.available_permits, 0);
    assert_eq!(snapshot.dropped_holders, 0);
    let owners: BTreeSet<_> = snapshot
        .holders
        .iter()
        .map(|h| {
            assert!(h.start_ns <= snapshot.snapshot_ns);
            (h.owner, h.stage)
        })
        .collect();
    assert_eq!(
        owners,
        BTreeSet::from([("point_read", "wal_replay"), ("publication", "encrypt")])
    );
    assert_eq!(snapshot.holders.len(), 2);
    assert_eq!(fixture.scratch().reserved_bytes(), 0);
    drop(held_point);
    drop(held_write);
    let mut next = MaterializationTiming {
        trace_posting_cpu_refusal: true,
        ..Default::default()
    };
    fixture
        .query_with_changed(1, &changed, Some(&mut next))
        .await
        .unwrap();
    assert!(next.posting_cpu_refusal.is_none());
}

#[tokio::test(start_paused = true)]
async fn protected_posting_wait_is_shared_across_waves_and_times_out_with_the_query() {
    let cpu = Arc::new(Semaphore::new(1));
    let mut remaining = Duration::from_millis(20);
    let mut timing = MaterializationTiming {
        trace_posting_cpu_refusal: true,
        ..Default::default()
    };
    let held = cpu.acquire().await.unwrap();
    let mut first = Box::pin(bounded_read_cpu_permit(
        cpu.clone(),
        Some(&mut timing),
        "posting_scoring",
        Duration::ZERO,
        Some(&mut remaining),
    ));
    assert!(futures::poll!(&mut first).is_pending());
    tokio::time::advance(Duration::from_millis(12)).await;
    drop(held);
    drop(first.await.unwrap());
    assert_eq!(remaining, Duration::from_millis(8));

    let held = cpu.acquire().await.unwrap();
    let mut next = Box::pin(bounded_read_cpu_permit(
        cpu.clone(),
        Some(&mut timing),
        "posting_scoring",
        Duration::ZERO,
        Some(&mut remaining),
    ));
    assert!(futures::poll!(&mut next).is_pending());
    tokio::time::advance(Duration::from_millis(7)).await;
    assert!(futures::poll!(&mut next).is_pending());
    tokio::time::advance(Duration::from_millis(1)).await;
    assert!(matches!(next.await, Err(Error::Capacity(_))));
    assert_eq!(timing.posting_cpu_wait, Duration::from_millis(20));
    assert_eq!(timing.posting_cpu_waits, 2);
    assert!(timing.posting_cpu_refusal_after_wait);
    assert_eq!(remaining, Duration::ZERO);
    // An exhausted allowance still permits an immediately available slot.
    drop(held);
    drop(
        bounded_read_cpu_permit(
            cpu.clone(),
            None,
            "posting_scoring",
            Duration::ZERO,
            Some(&mut remaining),
        )
        .await
        .unwrap(),
    );

    let mut f = Fixture::new(1, 0);
    f.cache = SnapshotCache::new(0, Arc::new(NoopFactory), Arc::new(UnitObserver));
    f.cache
        .set_posting_cpu_wait_budget(Duration::from_millis(20));
    let blocked = f.cpu.acquire().await.unwrap();
    let decoded = f.cache.decoded_centroid_page_budget();
    let mut request = Box::pin(tokio::time::timeout(Duration::from_millis(3), f.query(1)));
    assert!(futures::poll!(&mut request).is_pending());
    assert!(decoded.reserved_bytes() > 0);
    tokio::time::advance(Duration::from_millis(3)).await;
    assert!(request.await.is_err());
    assert_eq!(decoded.reserved_bytes(), 0);
    assert_eq!(f.scratch().reserved_bytes(), 0);
    drop(blocked);
    assert_eq!(f.cpu.available_permits(), 1);
    assert_eq!(f.query(1).await.unwrap().0.len(), 1);
}

#[tokio::test(start_paused = true)]
async fn bounded_scoring_wait_keeps_page_charged_and_releases_on_every_exit() {
    let mut f = Fixture::new(1, 1024 * 1024);
    f.cache = SnapshotCache::new(0, Arc::new(NoopFactory), Arc::new(UnitObserver));
    f.cache
        .set_centroid_scoring_cpu_wait(Duration::from_millis(5));
    for overlay_only in [false, true] {
        let ranked = if overlay_only {
            Vec::new()
        } else {
            vec![&f.clusters[0]]
        };
        let overlay: Records = if overlay_only {
            f.pages
                .page(0)
                .records
                .into_iter()
                .map(|r| (r.document.key.clone(), r))
                .collect()
        } else {
            Records::new()
        };
        for exit in ["cancel", "timeout", "release"] {
            let held = f.cpu.acquire().await.unwrap();
            let mut timing = MaterializationTiming::default();
            let mut read = Box::pin(search_centroid_pages(
                &NoopRead,
                &f.cache,
                &f.key,
                &f.pages,
                f.cpu.clone(),
                &ranked,
                crate::CentroidQuery {
                    vector: &[0., 0.],
                    top_k: 1,
                    probes: 1,
                    filter: None,
                },
                overlay.clone(),
                BTreeSet::new(),
                Some(&mut timing),
            ));
            assert!(futures::poll!(&mut read).is_pending());
            let decoded = f.cache.decoded_centroid_page_budget();
            assert_eq!(decoded.reserved_bytes() > 0, !overlay_only);
            assert_eq!(f.scratch().reserved_bytes(), 0);
            match exit {
                "cancel" => {
                    drop(read);
                    drop(held);
                }
                "timeout" => {
                    tokio::time::advance(Duration::from_millis(5)).await;
                    assert!(matches!(read.await, Err(Error::Capacity(_))));
                    assert_eq!(
                        timing.cpu_refusal,
                        Some(if overlay_only {
                            "overlay_scoring"
                        } else {
                            "posting_scoring"
                        })
                    );
                    drop(held);
                }
                _ => {
                    drop(held);
                    assert_eq!(read.await.unwrap().0.len(), 1);
                    assert_eq!(timing.cpu_refusal, None);
                }
            }
            if exit != "cancel" {
                assert_eq!(timing.read_cpu_waits, 1);
                assert_eq!(timing.overlay_cpu_waits, u32::from(overlay_only));
                assert_eq!(timing.posting_cpu_waits, u32::from(!overlay_only));
            }
            assert_eq!(f.cpu.available_permits(), 1);
            assert_eq!(decoded.reserved_bytes(), 0);
            assert_eq!(f.scratch().reserved_bytes(), 0);
        }
    }
}

#[tokio::test]
async fn exact_fit_and_cache_hit_contention_recover_identical_results() {
    let mut fixture = Fixture::new(1, 0);
    fixture
        .cache
        .set_centroid_page_scratch_budget(
            SharedCentroidPageScratchBudget::with_capacity(
                fixture.single_page_capacity(),
                Arc::new(UnitObserver),
            )
            .unwrap(),
        )
        .unwrap();
    let owner = fixture.scratch();
    let expected = fixture.query(1).await.unwrap();
    assert_eq!(fixture.scratch().reserved_bytes(), 0);
    assert_eq!(fixture.pages.reads.load(Ordering::SeqCst), 1);
    let held = owner.try_reserve(owner.capacity_bytes()).unwrap();
    assert!(
        matches!(fixture.query(1).await, Err(Error::Capacity(message)) if message == "centroid page scratch")
    );
    assert_eq!(fixture.pages.reads.load(Ordering::SeqCst), 1);
    drop(held);
    let recovered = fixture.query(1).await.unwrap();
    assert_eq!(recovered.0, expected.0);
    assert_eq!(recovered.1, expected.1);
    assert_eq!(fixture.scratch().reserved_bytes(), 0);
}

#[tokio::test]
async fn split_posting_group_scores_across_windows_under_one_page_scratch() {
    let mut fixture = Fixture::new(4, 0);
    for records in fixture.pages.records.values_mut() {
        records[0].document.text = Some("posting text".repeat(200));
    }
    // The fourth page belongs to a different group and would win if read.
    fixture.pages.records.get_mut("page-3").unwrap()[0]
        .document
        .vector = vec![0.0, 0.0];
    let mut all_clusters = std::mem::take(&mut fixture.clusters).into_iter();
    let mut group = all_clusters.next().unwrap();
    for cluster in all_clusters.by_ref().take(2) {
        group.pages.extend(cluster.pages);
    }
    fixture.clusters = vec![group, all_clusters.next().unwrap()];
    fixture.cache.centroid_read_window = 2;

    let capacity = (0..3)
        .map(|ordinal| fixture.page_charge(ordinal))
        .max()
        .unwrap()
        + (0..3)
            .map(|ordinal| fixture.identity_charge(ordinal))
            .sum::<usize>();
    assert!(
        capacity
            < (0..3)
                .map(|ordinal| fixture.page_charge(ordinal))
                .sum::<usize>()
    );
    fixture
        .cache
        .set_centroid_page_scratch_budget(
            SharedCentroidPageScratchBudget::with_capacity(capacity, Arc::new(UnitObserver))
                .unwrap(),
        )
        .unwrap();

    let changed = BTreeSet::from(["record-0", "record-1"]);
    let (hits, records) = fixture.query_with_changed(1, &changed, None).await.unwrap();
    assert_eq!(hits[0].key, "record-2");
    assert_eq!(records["record-2"].sequence, 3);
    assert_eq!(fixture.pages.reads.load(Ordering::SeqCst), 3);
    assert_eq!(fixture.scratch().reserved_bytes(), 0);
}

#[tokio::test]
async fn expanded_probe_rejection_releases_prior_reservations_without_partial_results() {
    let mut fixture = Fixture::new(2, 0);
    let capacity =
        fixture.identity_charge(0) + fixture.page_charge(1) + fixture.identity_charge(1) - 1;
    fixture
        .cache
        .set_centroid_page_scratch_budget(
            SharedCentroidPageScratchBudget::with_capacity(capacity, Arc::new(UnitObserver))
                .unwrap(),
        )
        .unwrap();
    let changed = BTreeSet::from(["record-0"]);
    assert!(matches!(
        fixture.query_with_changed(1, &changed, None).await,
        Err(Error::Capacity(message)) if message == "centroid page scratch"
    ));
    assert_eq!(fixture.pages.reads.load(Ordering::SeqCst), 2);
    assert_eq!(fixture.scratch().reserved_bytes(), 0);
}

#[tokio::test]
async fn cancelling_a_later_read_releases_prior_page_scratch() {
    let mut fixture = Fixture::new(2, 0);
    fixture
        .cache
        .set_centroid_page_scratch_budget(
            SharedCentroidPageScratchBudget::with_capacity(
                fixture.page_charge(0) + fixture.page_charge(1),
                Arc::new(UnitObserver),
            )
            .unwrap(),
        )
        .unwrap();
    let (release, waiting) = tokio::sync::oneshot::channel();
    fixture.pages.gate_next_read("page-1", waiting);
    let changed = BTreeSet::from(["record-0"]);
    let mut query = Box::pin(fixture.query_with_changed(1, &changed, None));
    tokio::select! {
        _ = tokio::time::timeout(Duration::from_secs(5), async {
            while !fixture.pages.read_waiting.load(Ordering::SeqCst) {
                tokio::task::yield_now().await;
            }
        }) => assert!(fixture.pages.read_waiting.load(Ordering::SeqCst)),
        result = &mut query => panic!("query must remain blocked on the next read: {result:?}"),
    }
    assert_eq!(
        fixture.scratch().reserved_bytes(),
        fixture.identity_charge(0)
    );
    drop(query);
    assert_eq!(fixture.scratch().reserved_bytes(), 0);
    assert!(release.send(()).is_err());
}

#[tokio::test]
async fn cancelling_waiter_keeps_scratch_until_detached_scoring_finishes() {
    let mut fixture = Fixture::new(1, 0);
    fixture
        .cache
        .set_centroid_page_scratch_budget(
            SharedCentroidPageScratchBudget::with_capacity(
                fixture.single_page_capacity(),
                Arc::new(UnitObserver),
            )
            .unwrap(),
        )
        .unwrap();
    let (gate, started, release) = CentroidScoringGate::channel();
    fixture.cache.set_centroid_scoring_gate(gate);
    let mut query = Box::pin(fixture.query(1));
    let waiter = tokio::task::spawn_blocking(move || {
        started
            .recv_timeout(Duration::from_secs(5))
            .expect("scoring worker must enter its gate")
    });
    tokio::select! {
        result = waiter => result.unwrap(),
        result = &mut query => panic!("query must not finish behind the scoring gate: {result:?}"),
    }
    let charge = fixture.page_charge(0);
    assert_eq!(fixture.scratch().reserved_bytes(), charge);
    drop(query);
    assert_eq!(fixture.scratch().reserved_bytes(), charge);
    release.send(()).unwrap();
    let permit = tokio::time::timeout(Duration::from_secs(5), fixture.cpu.clone().acquire_owned())
        .await
        .expect("detached scorer must release")
        .unwrap();
    drop(permit);
    assert_eq!(fixture.scratch().reserved_bytes(), 0);
    fixture.query(1).await.unwrap();
    assert_eq!(fixture.scratch().reserved_bytes(), 0);
}

#[tokio::test]
async fn duplicate_across_windows_is_rejected_after_cancelled_scorer_drains_scratch() {
    let mut fixture = Fixture::new(2, 0);
    fixture
        .cache
        .set_centroid_page_scratch_budget(
            SharedCentroidPageScratchBudget::with_capacity(
                fixture.single_page_capacity() + fixture.identity_charge(0),
                Arc::new(UnitObserver),
            )
            .unwrap(),
        )
        .unwrap();
    fixture.cache.centroid_read_window = 1;
    let duplicate = fixture.pages.records["page-0"].clone();
    fixture.pages.records.insert("page-1".into(), duplicate);
    let (gate, started, release) = CentroidScoringGate::channel();
    fixture.cache.set_centroid_scoring_gate(gate);
    let mut query = Box::pin(fixture.query(2));
    let waiter = tokio::task::spawn_blocking(move || {
        started
            .recv_timeout(Duration::from_secs(5))
            .expect("failing scoring worker must enter its gate")
    });
    tokio::select! {
        result = waiter => result.unwrap(),
        result = &mut query => panic!("duplicate scoring must wait at its gate: {result:?}"),
    }
    let charge = fixture.page_charge(0);
    drop(query);
    assert_eq!(fixture.scratch().reserved_bytes(), charge);
    release.send(()).unwrap();
    let permit = tokio::time::timeout(Duration::from_secs(5), fixture.cpu.clone().acquire_owned())
        .await
        .expect("failed detached scorer must release")
        .unwrap();
    drop(permit);
    assert_eq!(fixture.scratch().reserved_bytes(), 0);
    assert!(matches!(
        fixture.query(2).await,
        Err(Error::Corrupt(message)) if message == "checkpoint duplicate centroid record identity"
    ));
    assert_eq!(fixture.scratch().reserved_bytes(), 0);
}

#[tokio::test]
async fn shared_scratch_competes_with_releasing_compact_and_survives_old_worker() {
    let mut independent = Fixture::new(1, 0);
    independent
        .cache
        .set_centroid_page_scratch_budget(
            SharedCentroidPageScratchBudget::with_capacity(
                independent.single_page_capacity(),
                Arc::new(UnitObserver),
            )
            .unwrap(),
        )
        .unwrap();
    let expected = independent.query(1).await.unwrap();

    let stats = s3v_format::checkpoint::PackedRecordsStats {
        record_count: 1,
        header_bytes: 16,
    };
    let compact_charge =
        compact_workspace::page_charge(stats, 2, compact_workspace::CompactPageKind::Canonical)
            .unwrap();
    let mut fixture = Fixture::new(1, 0);
    fixture.cpu = Arc::new(Semaphore::new(2));
    let scratch_charge = fixture.page_charge(0);
    let owner = Arc::new(
        SharedAnnQueryWorkspaceBudget::with_capacity(
            compact_charge + fixture.single_page_capacity(),
        )
        .unwrap(),
    );
    let compact =
        SharedCompactWorkspaceBudget::with_shared_budget(owner.clone(), Arc::new(UnitObserver));
    let compact_held = compact
        .retain_page_records(stats, 2, compact_workspace::CompactPageKind::Canonical)
        .unwrap();
    let observer = Arc::new(ScratchObserver::default());
    fixture
        .cache
        .set_shared_ann_query_workspace_budget(SharedCentroidPageScratchBudget::with_shared_budget(
            owner.clone(),
            observer.clone(),
        ))
        .unwrap();
    let first = fixture.query(1).await.unwrap();
    assert_eq!(first.0, expected.0);
    assert_eq!(first.1, expected.1);
    assert_eq!(owner.reserved_bytes(), compact_charge);
    assert_eq!(observer.reserved_bytes.load(Ordering::SeqCst), 0);

    let (gate, started, release) = CentroidScoringGate::channel();
    fixture.cache.set_centroid_scoring_gate(gate);
    let mut query = Box::pin(fixture.query(1));
    let waiter =
        tokio::task::spawn_blocking(move || started.recv_timeout(Duration::from_secs(5)).unwrap());
    tokio::select! {
        result = waiter => result.unwrap(),
        result = &mut query => panic!("query must remain behind the scoring gate: {result:?}"),
    }
    assert_eq!(owner.reserved_bytes(), compact_charge + scratch_charge);
    assert_eq!(
        observer.reserved_bytes.load(Ordering::SeqCst),
        scratch_charge as i64
    );
    let holds = fixture.cache.centroid_page_scratch_budget().clone();
    assert!(holds.shares_ann_query_workspace_budget(&owner));
    assert!(matches!(
        fixture.query(1).await,
        Err(Error::Capacity(message)) if message == "centroid page scratch"
    ));
    assert!(matches!(
        compact.retain_page_records(
            s3v_format::checkpoint::PackedRecordsStats { record_count: 1, header_bytes: 1024 },
            2, compact_workspace::CompactPageKind::Canonical,
        ),
        Err(Error::Capacity(message)) if message == "compact ANN workspace"
    ));
    let zero_compact = compact
        .retain_page_records(
            s3v_format::checkpoint::PackedRecordsStats {
                record_count: 0,
                header_bytes: 0,
            },
            2,
            compact_workspace::CompactPageKind::Canonical,
        )
        .unwrap();
    let zero_scratch = holds.try_reserve(0).unwrap();
    assert_eq!(owner.reserved_bytes(), compact_charge + scratch_charge);
    drop(zero_compact);
    drop(zero_scratch);

    // The detached scorer owns the old page/Arc and scratch, not the future.
    // Replacing its originating cache cannot release it or override the old
    // shared owner's existing per-class delta. The fresh cache accepts that
    // retained live core without resetting the charge.
    drop(query);
    assert_eq!(owner.reserved_bytes(), compact_charge + scratch_charge);
    fixture.cache = SnapshotCache::new(1024 * 1024, Arc::new(NoopFactory), observer.clone());
    fixture
        .cache
        .set_centroid_page_scratch_budget(holds.clone())
        .unwrap();
    assert_eq!(
        fixture
            .cache
            .centroid_page_scratch_budget()
            .reserved_bytes(),
        compact_charge + scratch_charge
    );
    assert_eq!(
        observer.reserved_bytes.load(Ordering::SeqCst),
        scratch_charge as i64
    );
    assert_eq!(observer.capacity_bytes.load(Ordering::SeqCst), 0);
    assert!(matches!(
        fixture.query(1).await,
        Err(Error::Capacity(message)) if message == "centroid page scratch"
    ));
    assert_eq!(owner.reserved_bytes(), compact_charge + scratch_charge);

    release.send(()).unwrap();
    let cpu = tokio::time::timeout(
        Duration::from_secs(5),
        fixture.cpu.clone().acquire_many_owned(2),
    )
    .await
    .expect("the detached scorer must release CPU")
    .unwrap();
    drop(cpu);
    assert_eq!(owner.reserved_bytes(), compact_charge);
    assert_eq!(observer.reserved_bytes.load(Ordering::SeqCst), 0);

    let recovered = fixture.query(1).await.unwrap();
    assert_eq!(recovered.0, expected.0);
    assert_eq!(recovered.1, expected.1);
    assert_eq!(owner.reserved_bytes(), compact_charge);
    assert_eq!(observer.reserved_bytes.load(Ordering::SeqCst), 0);
    drop(compact_held);
    assert_eq!(owner.reserved_bytes(), 0);
}

#[test]
fn fresh_cache_retains_live_scratch_identity_charge_and_capacity() {
    let observer = Arc::new(ScratchObserver::default());
    let owner = SharedCentroidPageScratchBudget::with_capacity(4096, observer.clone()).unwrap();
    let held = owner.try_reserve(1).unwrap();
    let mut cache = SnapshotCache::new(0, Arc::new(NoopFactory), observer.clone());
    let writes_before = observer.capacity_writes.load(Ordering::SeqCst);

    cache
        .set_centroid_page_scratch_budget(owner.clone())
        .unwrap();
    let selected = cache.centroid_page_scratch_budget();
    assert!(selected.shares_budget_with(&owner));
    assert_eq!(selected.reserved_bytes(), 1);
    assert_eq!(observer.capacity_bytes.load(Ordering::SeqCst), 4096);
    assert_eq!(
        observer.capacity_writes.load(Ordering::SeqCst),
        writes_before + 1
    );
    assert_eq!(observer.reserved_bytes.load(Ordering::SeqCst), 1);
    assert_eq!(observer.admitted.load(Ordering::SeqCst), 1);
    assert_eq!(observer.rejected.load(Ordering::SeqCst), 0);

    drop(held);
    assert_eq!(selected.reserved_bytes(), 0);
    assert_eq!(observer.reserved_bytes.load(Ordering::SeqCst), 0);
    assert!(selected.shares_budget_with(&owner));
}

#[tokio::test]
async fn scratch_replacement_fences_target_and_recovers_real_queries() {
    let observer = Arc::new(ScratchObserver::default());
    let mut fixture = Fixture::new(1, 0);
    fixture.cache = SnapshotCache::new(0, Arc::new(NoopFactory), observer.clone());
    let capacity = fixture.single_page_capacity();
    fixture
        .cache
        .set_centroid_page_scratch_budget(
            SharedCentroidPageScratchBudget::with_capacity(capacity, observer.clone()).unwrap(),
        )
        .unwrap();
    let selected = fixture.scratch();
    let expected = fixture.query(1).await.unwrap();
    assert_eq!(expected.0[0].key, "record-0");
    assert_eq!(selected.reserved_bytes(), 0);

    let held = selected.try_reserve(1).unwrap();
    // Construct the direct-library candidate before the baseline: its constructor
    // publishes capacity, which a setter rejection cannot roll back.
    let candidate =
        SharedCentroidPageScratchBudget::with_capacity(capacity * 2, observer.clone()).unwrap();
    let baseline_capacity = observer.capacity_bytes.load(Ordering::SeqCst);
    let baseline_writes = observer.capacity_writes.load(Ordering::SeqCst);
    let baseline_admitted = observer.admitted.load(Ordering::SeqCst);
    let baseline_rejected = observer.rejected.load(Ordering::SeqCst);
    assert!(baseline_admitted > 0);

    let error = fixture
        .cache
        .set_centroid_page_scratch_budget(candidate.clone())
        .unwrap_err();
    assert!(
        matches!(error, Error::Invalid(message) if message == "centroid page scratch budget replacement has live reservations")
    );
    fixture
        .cache
        .set_centroid_page_scratch_budget(selected.clone())
        .unwrap();

    assert!(fixture.scratch().shares_budget_with(&selected));
    assert!(!fixture.scratch().shares_budget_with(&candidate));
    assert_eq!(selected.reserved_bytes(), 1);
    assert_eq!(observer.reserved_bytes.load(Ordering::SeqCst), 1);
    assert_eq!(
        observer.capacity_bytes.load(Ordering::SeqCst),
        baseline_capacity
    );
    assert_eq!(
        observer.capacity_writes.load(Ordering::SeqCst),
        baseline_writes
    );
    assert_eq!(observer.admitted.load(Ordering::SeqCst), baseline_admitted);
    assert_eq!(observer.rejected.load(Ordering::SeqCst), baseline_rejected);

    drop(held);
    assert_eq!(selected.reserved_bytes(), 0);
    fixture
        .cache
        .set_centroid_page_scratch_budget(candidate.clone())
        .unwrap();
    assert!(fixture.scratch().shares_budget_with(&candidate));
    assert_eq!(fixture.scratch().capacity_bytes(), capacity * 2);
    assert_eq!(observer.capacity_bytes.load(Ordering::SeqCst), capacity * 2);

    let saturated = selected.try_reserve(selected.capacity_bytes()).unwrap();
    let actual = fixture.query(1).await.unwrap();
    assert_eq!(actual.0, expected.0);
    assert_eq!(actual.1, expected.1);
    assert_eq!(fixture.scratch().reserved_bytes(), 0);
    drop(saturated);
    assert_eq!(selected.reserved_bytes(), 0);
    assert_eq!(candidate.reserved_bytes(), 0);
    assert_eq!(observer.reserved_bytes.load(Ordering::SeqCst), 0);
    assert_eq!(observer.rejected.load(Ordering::SeqCst), 0);
}
