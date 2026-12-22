use super::*;
use crate::snapshot::{
    CandidateFrame, CanonicalPageIdentity, CompactPageRecords, CompactWorkspaceReservation,
    ProtectedCheckpointFactory, SharedCompactWorkspaceBudget, SharedDecodedCentroidPageBudget,
    SnapshotObserver, SnapshotRead, UnitObserver,
};
use s3v_index::{Encoding, centroid_blocks::Cluster, compact_candidates};
use s3v_proto::{Document, IndexSchema, ManifestRef, Metric};
use std::sync::atomic::{AtomicUsize, Ordering};

struct RecordedSelectedRequest {
    selected: Vec<(String, u64, Option<u32>)>,
    include_metadata: bool,
    colocated_rerank: Option<bytes::Bytes>,
    columnar_meta: Option<s3v_format::ColumnarRerankPageMeta>,
}

struct ColocatedBatch {
    payload: bytes::Bytes,
    colocated_slice: std::sync::Mutex<Option<bytes::Bytes>>,
    retain_colocated: bool,
}

impl ProtectedCandidateBatch for ColocatedBatch {
    fn frames(&self, single_member: usize) -> Result<Vec<(usize, CandidateFrame<'_>)>> {
        Ok(vec![(
            single_member,
            CandidateFrame::from_plaintext(&self.payload, Encoding::Int8),
        )])
    }

    fn frame_for_member(&self, _member: usize) -> Result<Option<CandidateFrame<'_>>> {
        Ok(Some(CandidateFrame::from_plaintext(
            &self.payload,
            Encoding::Int8,
        )))
    }

    fn colocated_rerank_slice(&self) -> Option<bytes::Bytes> {
        let mut guard = self.colocated_slice.lock().unwrap();
        if self.retain_colocated {
            guard.clone()
        } else {
            guard.take()
        }
    }
}

struct DecodedColocatedBatch {
    page: compact_candidates::OwnedPage,
    colocated_slice: std::sync::Mutex<Option<bytes::Bytes>>,
}

impl ProtectedCandidateBatch for DecodedColocatedBatch {
    fn frames(&self, single_member: usize) -> Result<Vec<(usize, CandidateFrame<'_>)>> {
        Ok(vec![(
            single_member,
            CandidateFrame::from_decoded(&self.page),
        )])
    }

    fn frame_for_member(&self, _member: usize) -> Result<Option<CandidateFrame<'_>>> {
        Ok(Some(CandidateFrame::from_decoded(&self.page)))
    }

    fn colocated_rerank_slice(&self) -> Option<bytes::Bytes> {
        self.colocated_slice.lock().unwrap().take()
    }
}

struct ColocatedView {
    clusters_list: Vec<Cluster>,
    batches: HashMap<String, Arc<dyn ProtectedCandidateBatch>>,
    rerank_docs: Vec<VersionedDocument>,
    selected_requests: Mutex<Vec<RecordedSelectedRequest>>,
    full_rerank_reads: AtomicUsize,
    full_rerank_via_colocated: AtomicUsize,
    remote_store_gets: AtomicUsize,
}

#[async_trait::async_trait]
impl ProtectedCheckpointView for ColocatedView {
    fn packed(&self) -> bool {
        true
    }
    fn page_count(&self) -> usize {
        1
    }
    fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
        true
    }
    fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
        unreachable!()
    }
    fn clusters(&self) -> Option<&[Cluster]> {
        Some(&self.clusters_list)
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
        store: SnapshotReadRef<'_>,
        reference: &ObjectRef,
    ) -> Result<Vec<VersionedDocument>> {
        self.full_rerank_reads.fetch_add(1, Ordering::SeqCst);
        if let Ok(bytes) = store.get(reference).await
            && bytes.as_ref() == b"colocated-rerank-payload"
        {
            self.full_rerank_via_colocated
                .fetch_add(1, Ordering::SeqCst);
        } else {
            self.remote_store_gets.fetch_add(1, Ordering::SeqCst);
        }
        Ok(self.rerank_docs.clone())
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
    async fn read_selected_rerank_page_with_workspace(
        &self,
        _: SnapshotReadRef<'_>,
        _reference: &ObjectRef,
        request: SelectedRerankRequest<'_>,
        workspace: &SharedCompactWorkspaceBudget,
    ) -> Result<CompactPageRecords> {
        let selected = request
            .selected
            .iter()
            .map(|c| (c.key.to_owned(), c.sequence, c.cluster_row))
            .collect();
        self.selected_requests
            .lock()
            .unwrap()
            .push(RecordedSelectedRequest {
                selected,
                include_metadata: request.include_metadata,
                colocated_rerank: request.colocated_rerank.cloned(),
                columnar_meta: request.columnar_meta.cloned(),
            });
        let mut records = Records::new();
        for item in request.selected {
            if let Some(doc) = self
                .rerank_docs
                .iter()
                .find(|d| d.document.key == item.key && d.sequence == item.sequence)
            {
                records.insert(doc.document.key.clone(), doc.clone());
            }
        }
        let reservation: CompactWorkspaceReservation = workspace
            .retain_page_records(
                s3v_format::checkpoint::PackedRecordsStats {
                    record_count: records.len(),
                    header_bytes: 64,
                },
                2,
                compact_workspace::CompactPageKind::LocalRerank,
            )
            .unwrap();
        Ok(CompactPageRecords::new(records, reservation))
    }
    async fn read_candidate_batch(
        &self,
        _: SnapshotReadRef<'_>,
        reference: &ObjectRef,
        _: Encoding,
    ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
        Ok(Arc::clone(&self.batches[&reference.key]))
    }
}

struct DummyStore;

#[async_trait::async_trait]
impl SnapshotRead for DummyStore {
    async fn get(&self, _: &ObjectRef) -> Result<bytes::Bytes> {
        Err(Error::Dependency("remote store not expected".into()))
    }
}

struct DummyFactory;

#[async_trait::async_trait]
impl ProtectedCheckpointFactory for DummyFactory {
    async fn original(
        &self,
        _: SnapshotReadRef<'_>,
        _: &IndexId,
        _: &IndexSchema,
        _: &ManifestRef,
    ) -> Result<(Records, Option<crate::snapshot::TextArchiveData>)> {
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
    ) -> Result<crate::snapshot::ProtectedView> {
        unreachable!()
    }
}

fn doc(key: &str, vec: Vec<f32>, sequence: u64) -> VersionedDocument {
    VersionedDocument {
        sequence,
        document: Document {
            key: key.to_owned(),
            vector: vec,
            metadata: BTreeMap::new(),
            text: None,
        },
    }
}

fn obj(key: &str) -> ObjectRef {
    ObjectRef {
        key: key.to_owned(),
        sha256: "a".repeat(64),
        bytes: 256,
    }
}

#[tokio::test]
async fn colocated_rerank_slice_routes_first_hit_without_extra_get_and_computes_cluster_row() {
    let docs = vec![
        doc("k0", vec![0.1, 0.0], 1),
        doc("k1", vec![0.2, 0.0], 2),
        doc("k2", vec![0.3, 0.0], 3),
        doc("k3", vec![0.4, 0.0], 4),
    ];
    let payload0 = compact_candidates::encode_with_metric(
        Encoding::Int8,
        Metric::Euclidean,
        &[0.0, 0.0],
        2,
        [(0u32, &docs[0]), (0u32, &docs[1])],
    )
    .unwrap();
    let payload1 = compact_candidates::encode_with_metric(
        Encoding::Int8,
        Metric::Euclidean,
        &[0.0, 0.0],
        2,
        [(0u32, &docs[2]), (0u32, &docs[3])],
    )
    .unwrap();
    let meta0 = s3v_format::ColumnarRerankPageMeta {
        row_count: 4,
        first_cluster_row: 0,
        precision: s3v_format::VectorStoragePrecision::F16,
        sequences_offset: 120,
        vectors_offset: 152,
        metadata_offsets_offset: 168,
        metadata_blob_offset: 188,
        metadata_blob_len: 0,
        total_plaintext_bytes: 188,
    };
    let colocated_bytes = bytes::Bytes::from_static(b"colocated-rerank-payload");
    let cluster = Cluster {
        center: vec![0.0, 0.0],
        pages: vec![obj("cand-0"), obj("cand-1")],
        encoding: Some(Encoding::Int8),
        rerank_pages: vec![obj("rerank-0")],
        filter_terms: None,
        filter_hints: None,
        colocated_rerank: true,
        columnar_rerank_meta: vec![meta0.clone()],
        posting_row_offsets: vec![0, 2],
        rerank_range_descriptors: Vec::new(),
    };
    let view = ColocatedView {
        clusters_list: vec![cluster.clone()],
        batches: HashMap::from([
            (
                "cand-0".into(),
                Arc::new(DecodedColocatedBatch {
                    page: compact_candidates::decode_owned(&payload0, Encoding::Int8, 2).unwrap(),
                    colocated_slice: std::sync::Mutex::new(Some(colocated_bytes.clone())),
                }) as Arc<dyn ProtectedCandidateBatch>,
            ),
            (
                "cand-1".into(),
                Arc::new(ColocatedBatch {
                    payload: payload1,
                    colocated_slice: std::sync::Mutex::new(Some(colocated_bytes.clone())),
                    retain_colocated: false,
                }) as Arc<dyn ProtectedCandidateBatch>,
            ),
        ]),
        rerank_docs: docs,
        selected_requests: Mutex::new(Vec::new()),
        full_rerank_reads: AtomicUsize::new(0),
        full_rerank_via_colocated: AtomicUsize::new(0),
        remote_store_gets: AtomicUsize::new(0),
    };

    let id = IndexId {
        tenant: "t".into(),
        index: "i".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    let key = CheckpointKey::new(
        id,
        schema,
        ManifestRef {
            format_version: 1,
            generation: 1,
            indexed_through: 10,
            object: obj("manifest"),
        },
    );
    let observer: Arc<dyn SnapshotObserver> = Arc::new(UnitObserver);
    let mut cache = SnapshotCache::new(4 * 1024 * 1024, Arc::new(DummyFactory), observer);
    cache.share_checkpoint_loads(true);
    let workspace =
        SharedCompactWorkspaceBudget::with_capacity(4 * 1024 * 1024, Arc::new(UnitObserver))
            .unwrap();
    let cpu = Arc::new(Semaphore::new(2));
    let clusters = [&cluster];
    let changed = BTreeSet::new();
    let request = crate::CentroidQuery {
        vector: &[0.0, 0.0],
        top_k: 4,
        probes: 1,
        filter: None,
    };

    // 1st hit (with skip_matched_records=true): uses selective path with colocated_rerank,
    // include_metadata=false, columnar_meta=Some(meta0), and exact cluster_row 0..4 across
    // both decoded and plaintext posting frames. Zero full rerank reads!
    let (hits1, _) = super::super::prepared_query::with_skip_matched_records(true, async {
        search_compact_pages(
            &DummyStore,
            &cache,
            cpu.clone(),
            &workspace,
            &key,
            &view,
            Encoding::Int8,
            &clusters,
            request,
            Some(4),
            Records::new(),
            &changed,
        )
        .await
    })
    .await
    .unwrap();
    assert_eq!(hits1.len(), 4);
    assert_eq!(view.full_rerank_reads.load(Ordering::SeqCst), 0);
    {
        let recorded = view.selected_requests.lock().unwrap();
        assert_eq!(recorded.len(), 1);
        assert!(!recorded[0].include_metadata);
        assert_eq!(recorded[0].colocated_rerank, Some(colocated_bytes.clone()));
        assert_eq!(recorded[0].columnar_meta, Some(meta0.clone()));
        let mut rows: Vec<(String, u64, Option<u32>)> = recorded[0].selected.clone();
        rows.sort_by_key(|(_, seq, _)| *seq);
        assert_eq!(
            rows,
            vec![
                ("k0".into(), 1, Some(0)),
                ("k1".into(), 2, Some(1)),
                ("k2".into(), 3, Some(2)),
                ("k3".into(), 4, Some(3)),
            ]
        );
    }

    // 2nd hit promotes full rerank page (since warm candidate cache dropped colocated_slice,
    // fallback read_rerank_page fetches it once and caches in compact_rerank_pages).
    let (hits2, _) = search_compact_pages(
        &DummyStore,
        &cache,
        cpu.clone(),
        &workspace,
        &key,
        &view,
        Encoding::Int8,
        &clusters,
        request,
        Some(4),
        Records::new(),
        &changed,
    )
    .await
    .unwrap();
    assert_eq!(hits2, hits1);
    assert_eq!(view.full_rerank_reads.load(Ordering::SeqCst), 1);
    assert_eq!(view.remote_store_gets.load(Ordering::SeqCst), 1);

    // 3rd hit serves directly from compact_rerank_pages with zero new reads.
    let (hits3, _) = search_compact_pages(
        &DummyStore,
        &cache,
        cpu.clone(),
        &workspace,
        &key,
        &view,
        Encoding::Int8,
        &clusters,
        request,
        Some(4),
        Records::new(),
        &changed,
    )
    .await
    .unwrap();
    assert_eq!(hits3, hits1);
    assert_eq!(view.full_rerank_reads.load(Ordering::SeqCst), 1);
    assert_eq!(view.selected_requests.lock().unwrap().len(), 1);

    // Uncached cold path with skip_matched_records=false sets include_metadata=true and
    // single-page cluster defaults posting_row_offsets to 0. Also verify 2nd-hit promotion
    // from colocated_rerank uses ColocatedRerankStore with zero remote store GETs.
    let docs2 = vec![doc("p0", vec![0.1, 0.0], 1), doc("p1", vec![0.2, 0.0], 2)];
    let p_payload = compact_candidates::encode_with_metric(
        Encoding::Int8,
        Metric::Euclidean,
        &[0.0, 0.0],
        2,
        [(0u32, &docs2[0]), (0u32, &docs2[1])],
    )
    .unwrap();
    let cluster2 = Cluster {
        center: vec![0.0, 0.0],
        pages: vec![obj("cand-single")],
        encoding: Some(Encoding::Int8),
        rerank_pages: vec![obj("rerank-single")],
        filter_terms: None,
        filter_hints: None,
        colocated_rerank: true,
        columnar_rerank_meta: vec![meta0],
        posting_row_offsets: Vec::new(),
        rerank_range_descriptors: Vec::new(),
    };
    let view2 = ColocatedView {
        clusters_list: vec![cluster2.clone()],
        batches: HashMap::from([(
            "cand-single".into(),
            Arc::new(ColocatedBatch {
                payload: p_payload,
                colocated_slice: std::sync::Mutex::new(Some(colocated_bytes)),
                retain_colocated: true,
            }) as Arc<dyn ProtectedCandidateBatch>,
        )]),
        rerank_docs: docs2,
        selected_requests: Mutex::new(Vec::new()),
        full_rerank_reads: AtomicUsize::new(0),
        full_rerank_via_colocated: AtomicUsize::new(0),
        remote_store_gets: AtomicUsize::new(0),
    };
    let zero_cache = SnapshotCache::new(0, Arc::new(DummyFactory), Arc::new(UnitObserver));
    let clusters2 = [&cluster2];
    let (hits_cold, _) = search_compact_pages(
        &DummyStore,
        &zero_cache,
        cpu.clone(),
        &workspace,
        &key,
        &view2,
        Encoding::Int8,
        &clusters2,
        request,
        Some(2),
        Records::new(),
        &changed,
    )
    .await
    .unwrap();
    assert_eq!(hits_cold.len(), 2);
    {
        let recorded2 = view2.selected_requests.lock().unwrap();
        assert_eq!(recorded2.len(), 1);
        assert!(recorded2[0].include_metadata);
        let mut rows2 = recorded2[0].selected.clone();
        rows2.sort_by_key(|(_, seq, _)| *seq);
        assert_eq!(
            rows2,
            vec![("p0".into(), 1, Some(0)), ("p1".into(), 2, Some(1))]
        );
    }

    let mut cache_promote = SnapshotCache::new(
        4 * 1024 * 1024,
        Arc::new(DummyFactory),
        Arc::new(UnitObserver),
    );
    cache_promote.share_checkpoint_loads(true);
    // Colocated 0-GET awareness: small in-RAM colocated slices stay selective without
    // promoting into `compact_rerank_pages` (0 full_rerank_reads, 0 remote_store_gets).
    for _ in 0..2 {
        search_compact_pages(
            &DummyStore,
            &cache_promote,
            cpu.clone(),
            &workspace,
            &key,
            &view2,
            Encoding::Int8,
            &clusters2,
            request,
            Some(2),
            Records::new(),
            &changed,
        )
        .await
        .unwrap();
    }
    assert_eq!(view2.selected_requests.lock().unwrap().len(), 3);
    assert_eq!(view2.full_rerank_reads.load(Ordering::SeqCst), 0);
    assert_eq!(view2.remote_store_gets.load(Ordering::SeqCst), 0);

    // Once accrued colocated decode debt exceeds full-page cost, promotion uses the
    // resident colocated slice via `ColocatedRerankStore` with zero remote store GETs.
    cache_promote.record_compact_rerank_sparse_read(
        CheckpointPageKey {
            checkpoint: Arc::new(key.clone()),
            object: cluster2.rerank_pages[0].clone(),
        },
        cluster2.rerank_pages[0].bytes,
        1024,
        0,
        64 * 1024,
    );
    search_compact_pages(
        &DummyStore,
        &cache_promote,
        cpu.clone(),
        &workspace,
        &key,
        &view2,
        Encoding::Int8,
        &clusters2,
        request,
        Some(2),
        Records::new(),
        &changed,
    )
    .await
    .unwrap();
    assert_eq!(view2.selected_requests.lock().unwrap().len(), 3);
    assert_eq!(view2.full_rerank_reads.load(Ordering::SeqCst), 1);
    assert_eq!(view2.full_rerank_via_colocated.load(Ordering::SeqCst), 1);
    assert_eq!(view2.remote_store_gets.load(Ordering::SeqCst), 0);
}

struct NotifyOnDrop(Arc<Notify>);

impl Drop for NotifyOnDrop {
    fn drop(&mut self) {
        self.0.notify_one();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pipelined_posting_fetch_overlaps_scoring_releases_cpu_on_wait_and_propagates_late_error() {
    use crate::snapshot::CompactPageKind;
    use s3v_index::compact_candidates::{self, OwnedPage};

    struct PipelinedView {
        clusters_list: Vec<Cluster>,
        batches: HashMap<String, Arc<dyn ProtectedCandidateBatch>>,
        docs: Vec<VersionedDocument>,
        slow_key: &'static str,
        fast_ready_target: usize,
        all_fast_fetched: Arc<Notify>,
        slow_started: Arc<Notify>,
        slow_notify: Arc<Notify>,
        gate_seen: Arc<AtomicUsize>,
        fail_key: Option<String>,
    }

    #[async_trait::async_trait]
    impl ProtectedCheckpointView for PipelinedView {
        fn packed(&self) -> bool {
            true
        }
        fn page_count(&self) -> usize {
            1
        }
        fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
            true
        }
        fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
            CanonicalPageIdentity {
                object: std::borrow::Cow::Borrowed(&self.clusters_list[0].rerank_pages[0]),
                watermark: self.docs.len() as u64,
                first: &self.docs[0].document.key,
                last: &self.docs.last().unwrap().document.key,
                bytes: 128,
                summary: None,
            }
        }
        fn clusters(&self) -> Option<&[Cluster]> {
            Some(&self.clusters_list)
        }
        fn compact_encoding(&self) -> Option<Encoding> {
            Some(Encoding::Int8)
        }
        async fn read_page(&self, _: SnapshotReadRef<'_>, ordinal: usize) -> Result<Records> {
            assert_eq!(ordinal, 0);
            Ok(self
                .docs
                .iter()
                .map(|r| (r.document.key.clone(), r.clone()))
                .collect())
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
            Ok(self.docs.clone())
        }
        async fn read_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            ordinal: usize,
            workspace: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            assert_eq!(ordinal, 0);
            let records: Records = self
                .docs
                .iter()
                .map(|r| (r.document.key.clone(), r.clone()))
                .collect();
            let res = workspace.retain_page_records(
                s3v_format::checkpoint::PackedRecordsStats {
                    record_count: records.len(),
                    header_bytes: 64,
                },
                records.len(),
                CompactPageKind::Canonical,
            )?;
            Ok(CompactPageRecords::new(records, res))
        }
        async fn read_rerank_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            reference: &ObjectRef,
            workspace: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            let key_filter = &reference.key;
            let map: Records = self
                .docs
                .iter()
                .filter(|r| {
                    key_filter == "rerank-0" || format!("cand-{}", r.document.key) == *key_filter
                })
                .map(|r| (r.document.key.clone(), r.clone()))
                .collect();
            let res = workspace.retain_page_records(
                s3v_format::checkpoint::PackedRecordsStats {
                    record_count: map.len(),
                    header_bytes: 64,
                },
                map.len(),
                CompactPageKind::Canonical,
            )?;
            Ok(CompactPageRecords::new(map, res))
        }
        async fn read_candidate_batch(
            &self,
            _: SnapshotReadRef<'_>,
            reference: &ObjectRef,
            _: Encoding,
        ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
            if reference.key == self.slow_key {
                // Slowest page waits for explicit test notification so callers verify CPU
                // permits drop across slow I/O before waking this miss.
                self.slow_started.notify_one();
                self.slow_notify.notified().await;
                if self.fail_key.as_deref() == Some(self.slow_key) {
                    return Err(Error::Corrupt("late posting batch corrupt".into()));
                }
            } else {
                tokio::task::yield_now().await;
                let seen = self.gate_seen.fetch_add(1, Ordering::SeqCst) + 1;
                if seen == self.fast_ready_target {
                    self.all_fast_fetched.notify_one();
                }
            }
            Ok(Arc::clone(&self.batches[&reference.key]))
        }
    }

    struct PipeBatch {
        member: usize,
        page: OwnedPage,
        scored_pages: Arc<AtomicUsize>,
    }
    impl ProtectedCandidateBatch for PipeBatch {
        fn frames(&self, _: usize) -> Result<Vec<(usize, CandidateFrame<'_>)>> {
            self.scored_pages.fetch_add(1, Ordering::SeqCst);
            Ok(vec![(
                self.member,
                CandidateFrame::from_decoded(&self.page),
            )])
        }
        fn frame_for_member(&self, _: usize) -> Result<Option<CandidateFrame<'_>>> {
            self.scored_pages.fetch_add(1, Ordering::SeqCst);
            Ok(Some(CandidateFrame::from_decoded(&self.page)))
        }
    }

    let docs: Vec<VersionedDocument> = (0..6)
        .map(|i| VersionedDocument {
            sequence: (i + 1) as u64,
            document: Document {
                key: format!("k{i}"),
                vector: vec![(i as f32) * 0.25, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        })
        .collect();
    let rerank_ref = ObjectRef {
        key: "rerank-0".into(),
        bytes: 1,
        sha256: String::new(),
    };
    let scored_pages = Arc::new(AtomicUsize::new(0));
    let mut clusters = Vec::new();
    let mut batches: HashMap<String, Arc<dyn ProtectedCandidateBatch>> = HashMap::new();
    for (i, doc) in docs.iter().enumerate() {
        let center = vec![(i as f64) * 0.25, 0.0];
        let payload =
            compact_candidates::encode(Encoding::Int8, &center, 2, std::iter::once((0u32, doc)))
                .unwrap();
        let owned = compact_candidates::decode_owned(&payload, Encoding::Int8, 2).unwrap();
        let key = format!("cand-k{i}");
        clusters.push(Cluster {
            center,
            pages: vec![ObjectRef {
                key: key.clone(),
                bytes: 1,
                sha256: String::new(),
            }],
            encoding: Some(Encoding::Int8),
            rerank_pages: vec![rerank_ref.clone()],
            filter_terms: None,
            filter_hints: None,
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
            rerank_range_descriptors: Vec::new(),
        });
        batches.insert(
            key,
            Arc::new(PipeBatch {
                member: i,
                page: owned,
                scored_pages: Arc::clone(&scored_pages),
            }),
        );
    }

    let id = IndexId {
        tenant: "pipe-ns".into(),
        index: "pipe-idx".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    let manifest = ManifestRef {
        format_version: 1,
        generation: 1,
        indexed_through: 6,
        object: ObjectRef {
            key: "pipe-manifest".into(),
            sha256: "a".repeat(64),
            bytes: 64,
        },
    };
    let key = CheckpointKey::new(id, schema, manifest);
    let mut cache_init = SnapshotCache::new(
        8 * 1024 * 1024,
        Arc::new(DummyFactory),
        Arc::new(UnitObserver),
    );
    cache_init.share_checkpoint_loads(true);
    let cache = Arc::new(cache_init);
    // Pre-warm cand-k0 in cache so Case 1 tests mixed hit + 5 misses pipelining!
    cache.compact_candidates.remember(
        CheckpointPageKey {
            checkpoint: Arc::new(key.clone()),
            object: clusters[0].pages[0].clone(),
        },
        crate::snapshot::CachedCandidateBatch(Arc::clone(&batches["cand-k0"])),
        1024,
    );

    let workspace =
        SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
            .unwrap();
    let cpu = Arc::new(Semaphore::new(1));
    let all_fast_fetched = Arc::new(Notify::new());
    let slow_started = Arc::new(Notify::new());
    let slow_notify = Arc::new(Notify::new());
    let gate_seen = Arc::new(AtomicUsize::new(0));
    let view = Arc::new(PipelinedView {
        clusters_list: clusters.clone(),
        batches: batches.clone(),
        docs: docs.clone(),
        slow_key: "cand-k5",
        fast_ready_target: 4,
        all_fast_fetched: Arc::clone(&all_fast_fetched),
        slow_started: Arc::clone(&slow_started),
        slow_notify: Arc::clone(&slow_notify),
        gate_seen: Arc::clone(&gate_seen),
        fail_key: None,
    });
    let changed = BTreeSet::new();
    let req = crate::CentroidQuery {
        vector: &[0.0, 0.0],
        top_k: 2,
        probes: 6,
        filter: None,
    };
    let (gate, control) = crate::snapshot::compact_workspace::CompactWorkspaceGate::channel();
    let mut gated_ws =
        SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
            .unwrap();
    gated_ws.set_workspace_gate(gate);

    let v_clone = Arc::clone(&view);
    let c_clone = cache.clone();
    let cpu_clone = Arc::clone(&cpu);
    let key_clone = key.clone();
    let ws_task = gated_ws.clone();
    let task = tokio::spawn(async move {
        let refs: Vec<&Cluster> = v_clone.clusters_list.iter().collect();
        let ch = BTreeSet::new();
        search_compact_pages(
            &DummyStore,
            &c_clone,
            cpu_clone,
            &ws_task,
            &key_clone,
            v_clone.as_ref(),
            Encoding::Int8,
            &refs,
            req,
            Some(2),
            Records::new(),
            &ch,
        )
        .await
    });
    drop(gated_ws);

    // Snapshot `last_scored_pages` while the worker is blocked at `Scored(_)` (before sending
    // `control.release`) so a queued `WorkerReturned` never reads a later worker's counter.
    // Wait for all 4 fast misses (cand-k1..k4) to finish fetching during batch #1 so batch #2
    // scores all 4 together cleanly before we release `slow_notify` for cand-k5.
    let cpu_ev1 = Arc::clone(&cpu);
    let scored_pages_case1 = Arc::clone(&scored_pages);
    let ev1 = tokio::task::spawn_blocking(move || {
        let rt = tokio::runtime::Handle::current();
        let mut scored_batches = 0usize;
        let mut last_scored_pages = 0usize;
        let mut waited_fast = false;
        let mut released_slow = false;
        while let Ok(ev) = control.events.recv_timeout(Duration::from_secs(2)) {
            match ev {
                crate::snapshot::compact_workspace::CompactWorkspaceEvent::Scored(_) => {
                    scored_batches += 1;
                    last_scored_pages = scored_pages_case1.load(Ordering::SeqCst);
                    if !waited_fast && last_scored_pages == 1 {
                        waited_fast = true;
                        rt.block_on(async {
                            tokio::time::timeout(
                                Duration::from_secs(2),
                                all_fast_fetched.notified(),
                            )
                            .await
                            .expect("all 4 fast misses must fetch before releasing batch 1");
                        });
                    }
                    let _ = control.release.send(());
                }
                crate::snapshot::compact_workspace::CompactWorkspaceEvent::WorkerReturned => {
                    if !released_slow && last_scored_pages == 5 {
                        released_slow = true;
                        let _notify_guard = NotifyOnDrop(Arc::clone(&slow_notify));
                        rt.block_on(async {
                            tokio::time::timeout(Duration::from_secs(2), slow_started.notified())
                                .await
                                .expect("cand-k5 fetch must start before release");
                            let _p =
                                tokio::time::timeout(Duration::from_secs(2), cpu_ev1.acquire())
                                    .await
                                    .expect(
                                        "CPU permit must be available while waiting on slow miss",
                                    )
                                    .unwrap();
                        });
                    }
                }
                crate::snapshot::compact_workspace::CompactWorkspaceEvent::WorkspaceReleased => {
                    let _ = control.release.send(());
                    break;
                }
            }
        }
        assert!(
            released_slow,
            "expected all 5 fast pages to score and return CPU permit before WorkspaceReleased"
        );
        assert!(
            scored_batches >= 2,
            "cached hit and fast misses must score before slow miss finishes (scored={scored_batches})"
        );
    });
    let (hits, _) = tokio::time::timeout(Duration::from_secs(5), task)
        .await
        .expect("pipelined search timed out")
        .unwrap()
        .unwrap();
    tokio::time::timeout(Duration::from_secs(5), ev1)
        .await
        .expect("observer timed out")
        .unwrap();
    assert_eq!(hits[0].key, "k0");
    assert_eq!(hits[1].key, "k1");

    // Case 2: Late corruption on cand-k4 MUST fail closed even after 4 cold fast misses
    // (cand-k0..k3 == COMPACT_PIPELINE_MIN_BATCH) fill the candidate heap!
    scored_pages.store(0, Ordering::SeqCst);
    let cold_cache = SnapshotCache::new(0, Arc::new(DummyFactory), Arc::new(UnitObserver));
    let all_fast_fetched2 = Arc::new(Notify::new());
    let slow_started2 = Arc::new(Notify::new());
    let slow_notify2 = Arc::new(Notify::new());
    let view_err = Arc::new(PipelinedView {
        clusters_list: clusters[..5].to_vec(),
        batches,
        docs,
        slow_key: "cand-k4",
        fast_ready_target: 4,
        all_fast_fetched: Arc::clone(&all_fast_fetched2),
        slow_started: Arc::clone(&slow_started2),
        slow_notify: Arc::clone(&slow_notify2),
        gate_seen: Arc::new(AtomicUsize::new(0)),
        fail_key: Some("cand-k4".into()),
    });
    let (gate2, control2) = crate::snapshot::compact_workspace::CompactWorkspaceGate::channel();
    let mut gated_ws2 =
        SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
            .unwrap();
    gated_ws2.set_workspace_gate(gate2);
    let scored_pages_case2 = Arc::clone(&scored_pages);
    let cpu_check = Arc::clone(&cpu);
    let notify_err = tokio::task::spawn_blocking(move || {
        let rt = tokio::runtime::Handle::current();
        let mut last_scored_pages = 0usize;
        let mut released_slow = false;
        while let Ok(ev) = control2.events.recv_timeout(Duration::from_secs(2)) {
            match ev {
                crate::snapshot::compact_workspace::CompactWorkspaceEvent::Scored(_) => {
                    last_scored_pages = scored_pages_case2.load(Ordering::SeqCst);
                    let _ = control2.release.send(());
                }
                crate::snapshot::compact_workspace::CompactWorkspaceEvent::WorkerReturned => {
                    if !released_slow && last_scored_pages == 4 {
                        released_slow = true;
                        let _notify_guard = NotifyOnDrop(Arc::clone(&slow_notify2));
                        rt.block_on(async {
                            tokio::time::timeout(Duration::from_secs(2), slow_started2.notified())
                                .await
                                .expect("cand-k4 fetch must start before release");
                            // Confirm worker CPU permit actually dropped before releasing slow miss.
                            let _p =
                                tokio::time::timeout(Duration::from_secs(2), cpu_check.acquire())
                                    .await
                                    .expect("CPU permit must drop after WorkerReturned")
                                    .unwrap();
                        });
                    }
                }
                crate::snapshot::compact_workspace::CompactWorkspaceEvent::WorkspaceReleased => {
                    let _ = control2.release.send(());
                    break;
                }
            }
        }
        assert!(
            released_slow,
            "expected all 4 cold fast misses to score and return CPU permit in Case 2"
        );
    });
    let req_err = crate::CentroidQuery { probes: 5, ..req };
    let err = tokio::time::timeout(Duration::from_secs(5), async {
        let refs_err: Vec<&Cluster> = view_err.clusters_list.iter().collect();
        search_compact_pages(
            &DummyStore,
            &cold_cache,
            cpu,
            &gated_ws2,
            &key,
            view_err.as_ref(),
            Encoding::Int8,
            &refs_err,
            req_err,
            Some(2),
            Records::new(),
            &changed,
        )
        .await
    })
    .await
    .expect("late-error pipelined search timed out")
    .unwrap_err();
    drop(gated_ws2);
    tokio::time::timeout(Duration::from_secs(5), notify_err)
        .await
        .expect("notify_err timed out")
        .unwrap();
    let _ = workspace;
    assert!(err.to_string().contains("late posting batch corrupt"));
}

struct CountingCandidateObserver {
    candidate_reads: AtomicUsize,
}

impl CountingCandidateObserver {
    fn new() -> Self {
        Self {
            candidate_reads: AtomicUsize::new(0),
        }
    }

    fn candidate_reads(&self) -> usize {
        self.candidate_reads.load(Ordering::SeqCst)
    }
}

impl SnapshotObserver for CountingCandidateObserver {
    fn observe_checkpoint_load(&self, _: &'static str) {}
    fn observe_centroid_page_lookup(&self, _: bool) {}
    fn observe_centroid_page_read(&self, _: usize) {}
    fn observe_compact_page_read(&self, kind: &'static str) {
        if kind == "candidate" {
            self.candidate_reads.fetch_add(1, Ordering::SeqCst);
        }
    }
    fn observe_filtered_page_lookup(&self, _: bool) {}
    fn observe_centroid_query_route(&self, _: &'static str) {}
}

struct SizedBatch {
    member: usize,
    page: compact_candidates::OwnedPage,
    resident_bytes: usize,
}

impl ProtectedCandidateBatch for SizedBatch {
    fn frames(&self, _: usize) -> Result<Vec<(usize, CandidateFrame<'_>)>> {
        Ok(vec![(
            self.member,
            CandidateFrame::from_decoded(&self.page),
        )])
    }

    fn frame_for_member(&self, _: usize) -> Result<Option<CandidateFrame<'_>>> {
        Ok(Some(CandidateFrame::from_decoded(&self.page)))
    }

    fn resident_bytes_estimate(&self) -> usize {
        self.resident_bytes
    }
}

struct CorruptWorkerBatch;

impl ProtectedCandidateBatch for CorruptWorkerBatch {
    fn frames(&self, _: usize) -> Result<Vec<(usize, CandidateFrame<'_>)>> {
        Err(Error::Corrupt("injected worker scoring error".into()))
    }

    fn frame_for_member(&self, _: usize) -> Result<Option<CandidateFrame<'_>>> {
        Err(Error::Corrupt("injected worker scoring error".into()))
    }
}

struct MockBatchView {
    batches: HashMap<String, Arc<dyn ProtectedCandidateBatch>>,
    fail_key: Option<String>,
    read_calls: AtomicUsize,
    gate_key: Option<String>,
    gate_started: Option<Arc<Notify>>,
    gate_release: Option<Arc<Notify>>,
}

#[async_trait::async_trait]
impl ProtectedCheckpointView for MockBatchView {
    fn packed(&self) -> bool {
        true
    }
    fn page_count(&self) -> usize {
        1
    }
    fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
        true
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
        reference: &ObjectRef,
        _: Encoding,
    ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
        self.read_calls.fetch_add(1, Ordering::SeqCst);
        if self.gate_key.as_deref() == Some(reference.key.as_str()) {
            if let Some(started) = &self.gate_started {
                started.notify_one();
            }
            if let Some(release) = &self.gate_release {
                release.notified().await;
            }
        }
        if self.fail_key.as_deref() == Some(reference.key.as_str()) {
            return Err(Error::Corrupt(format!("corrupt batch: {}", reference.key)));
        }
        Ok(Arc::clone(&self.batches[&reference.key]))
    }
}

fn make_test_checkpoint_key(suffix: &str) -> CheckpointKey {
    CheckpointKey::new(
        IndexId {
            tenant: format!("tenant-{suffix}"),
            index: format!("index-{suffix}"),
        },
        IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        },
        ManifestRef {
            format_version: 1,
            generation: 1,
            indexed_through: 20,
            object: ObjectRef {
                key: format!("manifest-{suffix}"),
                sha256: "a".repeat(64),
                bytes: 64,
            },
        },
    )
}

fn make_sized_batch(
    member: usize,
    doc_val: &VersionedDocument,
    resident_bytes: usize,
) -> Arc<dyn ProtectedCandidateBatch> {
    let payload = compact_candidates::encode(
        Encoding::Int8,
        &[0.0, 0.0],
        2,
        std::iter::once((0u32, doc_val)),
    )
    .unwrap();
    let page = compact_candidates::decode_owned(&payload, Encoding::Int8, 2).unwrap();
    Arc::new(SizedBatch {
        member,
        page,
        resident_bytes,
    })
}

#[tokio::test]
async fn load_or_fetch_candidate_batch_cache_hit_bypasses_semaphore_store_and_metric() {
    let observer = Arc::new(CountingCandidateObserver::new());
    let observer_dyn: Arc<dyn SnapshotObserver> = observer.clone();
    let cache = SnapshotCache::new(4 * 1024 * 1024, Arc::new(DummyFactory), observer_dyn)
        .with_centroid_read_window(2);
    let key = make_test_checkpoint_key("hit");
    let reference = ObjectRef {
        key: "cand-hit".into(),
        bytes: 512,
        sha256: String::new(),
    };
    let preloaded = make_sized_batch(0, &doc("k0", vec![0.1, 0.0], 1), 2048);
    cache.compact_candidates.remember(
        CheckpointPageKey {
            checkpoint: Arc::new(key.clone()),
            object: reference.clone(),
        },
        crate::snapshot::CachedCandidateBatch(Arc::clone(&preloaded)),
        2048,
    );

    // Exhaust all semaphore permits so any semaphore acquisition on a cache hit would time out.
    let _exhausted = cache.centroid_reads.acquire_many(2).await.unwrap();
    let view = MockBatchView {
        batches: HashMap::new(),
        fail_key: Some("cand-hit".into()),
        read_calls: AtomicUsize::new(0),
        gate_key: None,
        gate_started: None,
        gate_release: None,
    };

    let (batch_idx, returned) = tokio::time::timeout(
        Duration::from_secs(2),
        load_or_fetch_candidate_batch(
            &DummyStore,
            &cache,
            &key,
            &view,
            Encoding::Int8,
            true,
            reference,
            7,
            None,
        ),
    )
    .await
    .expect("cache hit must bypass semaphore")
    .unwrap();

    assert_eq!(batch_idx, 7);
    assert!(Arc::ptr_eq(&returned.0, &preloaded));
    assert_eq!(view.read_calls.load(Ordering::SeqCst), 0);
    assert_eq!(observer.candidate_reads(), 0);
    assert_eq!(cache.compact_candidates.bytes(), 2048);
}

#[tokio::test]
async fn load_or_fetch_candidate_batch_coalesces_misses_and_records_exact_charge() {
    let cases = [
        ("resident-wins", 4096usize, 512u64, 4096usize),
        ("encoded-wins", 512usize, 2500u64, 2500usize),
        ("floor-1024", 256usize, 128u64, 1024usize),
    ];

    for (case_name, resident_bytes, encoded_bytes, expected_charge) in cases {
        let observer = Arc::new(CountingCandidateObserver::new());
        let observer_dyn: Arc<dyn SnapshotObserver> = observer.clone();
        let cache = Arc::new(
            SnapshotCache::new(4 * 1024 * 1024, Arc::new(DummyFactory), observer_dyn)
                .with_centroid_read_window(2),
        );
        let key = make_test_checkpoint_key(case_name);
        let reference = ObjectRef {
            key: format!("cand-{case_name}"),
            bytes: encoded_bytes,
            sha256: String::new(),
        };
        let batch = make_sized_batch(0, &doc("k0", vec![0.1, 0.0], 1), resident_bytes);
        let mut batches = HashMap::new();
        batches.insert(reference.key.clone(), Arc::clone(&batch));
        let fetch_started = Arc::new(Notify::new());
        let release_fetch = Arc::new(Notify::new());
        let view = Arc::new(MockBatchView {
            batches,
            fail_key: None,
            read_calls: AtomicUsize::new(0),
            gate_key: Some(reference.key.clone()),
            gate_started: Some(Arc::clone(&fetch_started)),
            gate_release: Some(Arc::clone(&release_fetch)),
        });

        let t1 = tokio::spawn({
            let cache = Arc::clone(&cache);
            let key = key.clone();
            let view = Arc::clone(&view);
            let reference = reference.clone();
            async move {
                load_or_fetch_candidate_batch(
                    &DummyStore,
                    &cache,
                    &key,
                    view.as_ref(),
                    Encoding::Int8,
                    true,
                    reference,
                    1,
                    None,
                )
                .await
            }
        });

        tokio::time::timeout(Duration::from_secs(2), fetch_started.notified())
            .await
            .unwrap_or_else(|_| panic!("{case_name}: first fetch did not start"));

        let t2 = tokio::spawn({
            let cache = Arc::clone(&cache);
            let key = key.clone();
            let view = Arc::clone(&view);
            let reference = reference.clone();
            async move {
                load_or_fetch_candidate_batch(
                    &DummyStore,
                    &cache,
                    &key,
                    view.as_ref(),
                    Encoding::Int8,
                    true,
                    reference,
                    2,
                    None,
                )
                .await
            }
        });

        tokio::time::timeout(Duration::from_secs(2), async {
            while cache.compact_candidate_loads.telemetry().overlaps < 1 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("{case_name}: second caller did not join flight"));

        release_fetch.notify_one();

        let (idx1, b1) = t1.await.unwrap().unwrap();
        let (idx2, b2) = t2.await.unwrap().unwrap();
        assert_eq!(idx1, 1, "{case_name}");
        assert_eq!(idx2, 2, "{case_name}");
        assert!(Arc::ptr_eq(&b1.0, &batch), "{case_name}");
        assert!(Arc::ptr_eq(&b2.0, &batch), "{case_name}");
        assert_eq!(view.read_calls.load(Ordering::SeqCst), 1, "{case_name}");
        assert_eq!(observer.candidate_reads(), 1, "{case_name}");
        assert_eq!(
            cache.compact_candidate_loads.telemetry().overlaps,
            1,
            "{case_name}"
        );
        assert_eq!(
            cache.compact_candidates.bytes(),
            expected_charge,
            "{case_name}"
        );
        assert_eq!(cache.centroid_reads.available_permits(), 2, "{case_name}");
    }
}

#[tokio::test]
async fn load_or_fetch_candidate_batch_respects_cache_flag_and_propagates_store_error() {
    let observer = Arc::new(CountingCandidateObserver::new());
    let observer_dyn: Arc<dyn SnapshotObserver> = observer.clone();
    let cache = SnapshotCache::new(4 * 1024 * 1024, Arc::new(DummyFactory), observer_dyn)
        .with_centroid_read_window(2);
    let key = make_test_checkpoint_key("uncached-and-err");
    let uncached_ref = ObjectRef {
        key: "cand-uncached".into(),
        bytes: 2048,
        sha256: String::new(),
    };
    let err_ref = ObjectRef {
        key: "cand-err".into(),
        bytes: 2048,
        sha256: String::new(),
    };
    let batch = make_sized_batch(0, &doc("k0", vec![0.1, 0.0], 1), 2048);
    let mut batches = HashMap::new();
    batches.insert(uncached_ref.key.clone(), Arc::clone(&batch));
    let view = MockBatchView {
        batches,
        fail_key: Some(err_ref.key.clone()),
        read_calls: AtomicUsize::new(0),
        gate_key: None,
        gate_started: None,
        gate_release: None,
    };

    for call_idx in 0..2 {
        let (batch_idx, returned) = load_or_fetch_candidate_batch(
            &DummyStore,
            &cache,
            &key,
            &view,
            Encoding::Int8,
            false,
            uncached_ref.clone(),
            call_idx,
            None,
        )
        .await
        .unwrap();
        assert_eq!(batch_idx, call_idx);
        assert!(Arc::ptr_eq(&returned.0, &batch));
    }
    assert_eq!(view.read_calls.load(Ordering::SeqCst), 2);
    assert_eq!(observer.candidate_reads(), 2);
    assert!(
        cache
            .compact_candidates
            .get(&CheckpointPageKey {
                checkpoint: Arc::new(key.clone()),
                object: uncached_ref,
            })
            .is_none()
    );
    assert_eq!(cache.compact_candidates.bytes(), 0);

    let err = match load_or_fetch_candidate_batch(
        &DummyStore,
        &cache,
        &key,
        &view,
        Encoding::Int8,
        true,
        err_ref.clone(),
        9,
        None,
    )
    .await
    {
        Ok(_) => panic!("expected store read error to propagate"),
        Err(err) => err,
    };
    assert!(err.to_string().contains("corrupt batch: cand-err"));
    assert_eq!(view.read_calls.load(Ordering::SeqCst), 3);
    assert_eq!(observer.candidate_reads(), 2);
    assert!(
        cache
            .compact_candidates
            .get(&CheckpointPageKey {
                checkpoint: Arc::new(key),
                object: err_ref,
            })
            .is_none()
    );
    assert_eq!(cache.compact_candidates.bytes(), 0);
    assert_eq!(cache.centroid_reads.available_permits(), 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pipelined_multi_microbatch_parity_and_error_scratch_recovery() {
    use crate::snapshot::CompactPageKind;

    struct ParityView {
        clusters_list: Vec<Cluster>,
        batches: HashMap<String, Arc<dyn ProtectedCandidateBatch>>,
        docs: Vec<VersionedDocument>,
        fail_fetch_key: Option<String>,
        fetch_gate_key: Option<String>,
        fetch_started: Option<Arc<Notify>>,
        fetch_release: Option<Arc<Notify>>,
    }

    #[async_trait::async_trait]
    impl ProtectedCheckpointView for ParityView {
        fn packed(&self) -> bool {
            true
        }
        fn page_count(&self) -> usize {
            1
        }
        fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
            true
        }
        fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
            CanonicalPageIdentity {
                object: std::borrow::Cow::Borrowed(&self.clusters_list[0].rerank_pages[0]),
                watermark: self.docs.len() as u64,
                first: &self.docs[0].document.key,
                last: &self.docs.last().unwrap().document.key,
                bytes: 128,
                summary: None,
            }
        }
        fn clusters(&self) -> Option<&[Cluster]> {
            Some(&self.clusters_list)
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
            Ok(self.docs.clone())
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
            workspace: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            let map: Records = self
                .docs
                .iter()
                .map(|r| (r.document.key.clone(), r.clone()))
                .collect();
            let res = workspace.retain_page_records(
                s3v_format::checkpoint::PackedRecordsStats {
                    record_count: map.len(),
                    header_bytes: 64,
                },
                map.len(),
                CompactPageKind::Canonical,
            )?;
            Ok(CompactPageRecords::new(map, res))
        }
        async fn read_candidate_batch(
            &self,
            _: SnapshotReadRef<'_>,
            reference: &ObjectRef,
            _: Encoding,
        ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
            if self.fetch_gate_key.as_deref() == Some(reference.key.as_str()) {
                if let Some(started) = &self.fetch_started {
                    started.notify_one();
                }
                if let Some(release) = &self.fetch_release {
                    release.notified().await;
                }
            } else {
                tokio::task::yield_now().await;
            }
            if self.fail_fetch_key.as_deref() == Some(reference.key.as_str()) {
                return Err(Error::Corrupt("injected fetch failure".into()));
            }
            Ok(Arc::clone(&self.batches[&reference.key]))
        }
    }

    // 10 clusters * 2 docs each = 20 docs; with fetch_window = 4 (microbatch_cap = 4),
    // cold misses trigger 3 microbatches (4 + 4 + 2) in one wave.
    let mut docs = Vec::new();
    let mut clusters = Vec::new();
    let mut batches: HashMap<String, Arc<dyn ProtectedCandidateBatch>> = HashMap::new();
    let rerank_ref = ObjectRef {
        key: "rerank-parity".into(),
        bytes: 1,
        sha256: String::new(),
    };
    for c in 0..10usize {
        let center = vec![(c as f64) * 0.5, 0.0];
        let d0 = doc(
            &format!("d{c}-0"),
            vec![(c as f32) * 0.5, 0.05],
            (c * 2 + 1) as u64,
        );
        let d1 = doc(
            &format!("d{c}-1"),
            vec![(c as f32) * 0.5 + 0.1, 0.05],
            (c * 2 + 2) as u64,
        );
        let payload = compact_candidates::encode(
            Encoding::Int8,
            &center,
            2,
            [(0u32, &d0), (0u32, &d1)].into_iter(),
        )
        .unwrap();
        let owned = compact_candidates::decode_owned(&payload, Encoding::Int8, 2).unwrap();
        let batch_key = format!("cand-parity-{c}");
        docs.push(d0);
        docs.push(d1);
        clusters.push(Cluster {
            center,
            pages: vec![ObjectRef {
                key: batch_key.clone(),
                bytes: 1024,
                sha256: String::new(),
            }],
            encoding: Some(Encoding::Int8),
            rerank_pages: vec![rerank_ref.clone()],
            filter_terms: None,
            filter_hints: None,
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
            rerank_range_descriptors: Vec::new(),
        });
        batches.insert(
            batch_key,
            Arc::new(SizedBatch {
                member: c,
                page: owned,
                resident_bytes: 1024,
            }),
        );
    }

    let key = make_test_checkpoint_key("parity");
    let cluster_refs: Vec<&Cluster> = clusters.iter().collect();
    let cpu = Arc::new(Semaphore::new(1));
    let workspace =
        SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
            .unwrap();
    let empty_overlay = Arc::new(replay_cache::ReplayOverlay {
        changed: BTreeSet::new(),
        records: Records::new(),
    });

    let healthy_view = ParityView {
        clusters_list: clusters.clone(),
        batches: batches.clone(),
        docs: docs.clone(),
        fail_fetch_key: None,
        fetch_gate_key: None,
        fetch_started: None,
        fetch_release: None,
    };

    // Pre-warmed non-pipelined cache vs cold multi-microbatch pipelined cache across
    // both truncated (`rerank = Some(3)`) and untruncated (`rerank = Some(30)`) runs.
    for (top_k, rerank_limit, expected_truncated) in
        [(2usize, 3usize, true), (20usize, 30usize, false)]
    {
        let warm_observer = Arc::new(CountingCandidateObserver::new());
        let mut warm_cache = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(DummyFactory),
            warm_observer.clone(),
        )
        .with_centroid_read_window(4);
        warm_cache.share_checkpoint_loads(true);
        for cluster in &clusters {
            let obj = &cluster.pages[0];
            warm_cache.compact_candidates.remember(
                CheckpointPageKey {
                    checkpoint: Arc::new(key.clone()),
                    object: obj.clone(),
                },
                crate::snapshot::CachedCandidateBatch(Arc::clone(&batches[&obj.key])),
                1024,
            );
        }

        let req = crate::CentroidQuery {
            vector: &[0.0, 0.0],
            top_k,
            probes: 10,
            filter: None,
        };
        let (non_pipe_hits, _, non_pipe_truncated, _) = search_compact_pages_timed_with_truncation(
            &DummyStore,
            &warm_cache,
            Arc::clone(&cpu),
            &workspace,
            &key,
            &healthy_view,
            Encoding::Int8,
            &cluster_refs,
            &[],
            &[],
            &[],
            &[],
            req,
            Some(rerank_limit),
            Arc::clone(&empty_overlay),
            None,
        )
        .await
        .unwrap();
        assert_eq!(warm_observer.candidate_reads(), 0);
        assert_eq!(non_pipe_truncated, expected_truncated);

        let pipe_cache = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(DummyFactory),
            Arc::new(UnitObserver),
        )
        .with_centroid_read_window(4);
        let (gate, control) = crate::snapshot::compact_workspace::CompactWorkspaceGate::channel();
        let mut gated_ws =
            SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        gated_ws.set_workspace_gate(gate);

        let ev_counter = tokio::task::spawn_blocking(move || {
            let mut scored_batches = 0usize;
            while let Ok(ev) = control.events.recv_timeout(Duration::from_secs(2)) {
                match ev {
                    crate::snapshot::compact_workspace::CompactWorkspaceEvent::Scored(_) => {
                        scored_batches += 1;
                        let _ = control.release.send(());
                    }
                    crate::snapshot::compact_workspace::CompactWorkspaceEvent::WorkerReturned => {
                        let _ = control.release.send(());
                    }
                    crate::snapshot::compact_workspace::CompactWorkspaceEvent::WorkspaceReleased => {
                        let _ = control.release.send(());
                        break;
                    }
                }
            }
            scored_batches
        });

        let (pipe_hits, _, pipe_truncated, _) = search_compact_pages_timed_with_truncation(
            &DummyStore,
            &pipe_cache,
            Arc::clone(&cpu),
            &gated_ws,
            &key,
            &healthy_view,
            Encoding::Int8,
            &cluster_refs,
            &[],
            &[],
            &[],
            &[],
            req,
            Some(rerank_limit),
            Arc::clone(&empty_overlay),
            None,
        )
        .await
        .unwrap();
        let scored_batches = ev_counter.await.unwrap();
        assert!(
            scored_batches >= 2,
            "expected multi-microbatch pipelined scoring (got {scored_batches})"
        );
        assert_eq!(pipe_truncated, non_pipe_truncated);
        let non_pipe_summary: Vec<_> = non_pipe_hits
            .iter()
            .map(|h| (h.key.clone(), h.sequence, h.distance.to_bits()))
            .collect();
        let pipe_summary: Vec<_> = pipe_hits
            .iter()
            .map(|h| (h.key.clone(), h.sequence, h.distance.to_bits()))
            .collect();
        assert_eq!(pipe_summary, non_pipe_summary);
        assert_eq!(gated_ws.reserved_bytes(), 0);
    }

    // Fetch error during multi-microbatch pipelined wave must return scratch to pool,
    // release workspace reservations, and allow subsequent healthy searches to succeed.
    let req_parity = crate::CentroidQuery {
        vector: &[0.0, 0.0],
        top_k: 2,
        probes: 10,
        filter: None,
    };
    let (baseline_hits, _, baseline_truncated, _) = search_compact_pages_timed_with_truncation(
        &DummyStore,
        &SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(DummyFactory),
            Arc::new(UnitObserver),
        )
        .with_centroid_read_window(4),
        Arc::clone(&cpu),
        &workspace,
        &key,
        &healthy_view,
        Encoding::Int8,
        &cluster_refs,
        &[],
        &[],
        &[],
        &[],
        req_parity,
        Some(3),
        Arc::clone(&empty_overlay),
        None,
    )
    .await
    .unwrap();

    let recovery_cache = SnapshotCache::new(
        8 * 1024 * 1024,
        Arc::new(DummyFactory),
        Arc::new(UnitObserver),
    )
    .with_centroid_read_window(4);
    let recovery_ws =
        SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
            .unwrap();
    let fetch_started = Arc::new(Notify::new());
    let fetch_release = Arc::new(Notify::new());
    let fetch_err_view = Arc::new(ParityView {
        clusters_list: clusters.clone(),
        batches: batches.clone(),
        docs: docs.clone(),
        fail_fetch_key: Some("cand-parity-9".into()),
        fetch_gate_key: Some("cand-parity-9".into()),
        fetch_started: Some(Arc::clone(&fetch_started)),
        fetch_release: Some(Arc::clone(&fetch_release)),
    });

    let release_task = tokio::spawn({
        let started = Arc::clone(&fetch_started);
        let release = Arc::clone(&fetch_release);
        async move {
            started.notified().await;
            release.notify_one();
        }
    });

    let fetch_err = search_compact_pages_timed_with_truncation(
        &DummyStore,
        &recovery_cache,
        Arc::clone(&cpu),
        &recovery_ws,
        &key,
        fetch_err_view.as_ref(),
        Encoding::Int8,
        &cluster_refs,
        &[],
        &[],
        &[],
        &[],
        req_parity,
        Some(3),
        Arc::clone(&empty_overlay),
        None,
    )
    .await
    .unwrap_err();
    release_task.await.unwrap();
    assert!(fetch_err.to_string().contains("injected fetch failure"));
    assert_eq!(recovery_ws.reserved_bytes(), 0);
    assert_eq!(recovery_cache.compact_wave_scratch.lock().len(), 1);

    // Reuse the same cache/pooled scratch and workspace on a healthy search.
    let (after_fetch_err_hits, _, after_fetch_err_truncated, _) =
        search_compact_pages_timed_with_truncation(
            &DummyStore,
            &recovery_cache,
            Arc::clone(&cpu),
            &recovery_ws,
            &key,
            &healthy_view,
            Encoding::Int8,
            &cluster_refs,
            &[],
            &[],
            &[],
            &[],
            req_parity,
            Some(3),
            Arc::clone(&empty_overlay),
            None,
        )
        .await
        .unwrap();
    assert_eq!(after_fetch_err_truncated, baseline_truncated);
    assert_eq!(
        after_fetch_err_hits
            .iter()
            .map(|h| (&h.key, h.sequence, h.distance.to_bits()))
            .collect::<Vec<_>>(),
        baseline_hits
            .iter()
            .map(|h| (&h.key, h.sequence, h.distance.to_bits()))
            .collect::<Vec<_>>()
    );
    assert_eq!(recovery_ws.reserved_bytes(), 0);

    // Worker error during later microbatch must release workspace reservations and recover
    // cleanly for subsequent queries.
    let worker_err_cache = SnapshotCache::new(0, Arc::new(DummyFactory), Arc::new(UnitObserver))
        .with_centroid_read_window(4);
    let mut bad_batches = batches;
    bad_batches.insert("cand-parity-6".into(), Arc::new(CorruptWorkerBatch));
    let worker_err_view = ParityView {
        clusters_list: clusters.clone(),
        batches: bad_batches,
        docs: docs.clone(),
        fail_fetch_key: None,
        fetch_gate_key: None,
        fetch_started: None,
        fetch_release: None,
    };
    let worker_err = search_compact_pages_timed_with_truncation(
        &DummyStore,
        &worker_err_cache,
        Arc::clone(&cpu),
        &recovery_ws,
        &key,
        &worker_err_view,
        Encoding::Int8,
        &cluster_refs,
        &[],
        &[],
        &[],
        &[],
        req_parity,
        Some(3),
        Arc::clone(&empty_overlay),
        None,
    )
    .await
    .unwrap_err();
    assert!(
        worker_err
            .to_string()
            .contains("injected worker scoring error")
    );
    assert_eq!(recovery_ws.reserved_bytes(), 0);

    let (after_worker_err_hits, _, after_worker_err_truncated, _) =
        search_compact_pages_timed_with_truncation(
            &DummyStore,
            &worker_err_cache,
            cpu,
            &recovery_ws,
            &key,
            &healthy_view,
            Encoding::Int8,
            &cluster_refs,
            &[],
            &[],
            &[],
            &[],
            req_parity,
            Some(3),
            empty_overlay,
            None,
        )
        .await
        .unwrap();
    assert_eq!(after_worker_err_truncated, baseline_truncated);
    assert_eq!(
        after_worker_err_hits
            .iter()
            .map(|h| (&h.key, h.sequence, h.distance.to_bits()))
            .collect::<Vec<_>>(),
        baseline_hits
            .iter()
            .map(|h| (&h.key, h.sequence, h.distance.to_bits()))
            .collect::<Vec<_>>()
    );
    assert_eq!(recovery_ws.reserved_bytes(), 0);
}

#[tokio::test]
async fn globally_pruned_filtered_shard_still_scores_wal_overlay_and_skips_rerank_reads() {
    use crate::snapshot::CanonicalPageIdentity;
    use s3v_filter::Filter;
    use s3v_proto::Document;

    struct CountingRerankView {
        cluster: Cluster,
        batch: Arc<dyn ProtectedCandidateBatch>,
        rerank_calls: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl ProtectedCheckpointView for CountingRerankView {
        fn packed(&self) -> bool {
            true
        }
        fn page_count(&self) -> usize {
            1
        }
        fn page_may_match(&self, _: usize, _: &Filter) -> bool {
            true
        }
        fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
            CanonicalPageIdentity {
                object: std::borrow::Cow::Borrowed(&self.cluster.rerank_pages[0]),
                watermark: 1,
                first: "cold-far",
                last: "cold-far",
                bytes: 128,
                summary: None,
            }
        }
        fn clusters(&self) -> Option<&[Cluster]> {
            Some(std::slice::from_ref(&self.cluster))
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
            self.rerank_calls.fetch_add(1, Ordering::SeqCst);
            unreachable!("globally pruned shard must not fetch rerank pages")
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
            self.rerank_calls.fetch_add(1, Ordering::SeqCst);
            unreachable!("globally pruned shard must not fetch rerank pages")
        }
        async fn read_candidate_batch(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: Encoding,
        ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
            Ok(Arc::clone(&self.batch))
        }
        async fn read_selected_rerank_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: SelectedRerankRequest<'_>,
            _: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            self.rerank_calls.fetch_add(1, Ordering::SeqCst);
            unreachable!("globally pruned shard must not fetch selective rerank pages")
        }
    }

    let center = vec![0.0_f64, 0.0];
    let cold_doc = VersionedDocument {
        sequence: 1,
        document: Document {
            key: "cold-far".into(),
            vector: vec![9.0, 0.0],
            metadata: BTreeMap::from([("tag".into(), serde_json::json!("target"))]),
            text: None,
        },
    };
    let encoded = compact_candidates::encode(
        Encoding::Int8,
        &center,
        2,
        std::iter::once((0u32, &cold_doc)),
    )
    .unwrap();
    let owned = compact_candidates::decode_owned(&encoded, Encoding::Int8, 2).unwrap();
    let batch: Arc<dyn ProtectedCandidateBatch> = Arc::new(SizedBatch {
        member: 0,
        page: owned,
        resident_bytes: 1024,
    });
    let cluster = Cluster {
        center,
        pages: vec![ObjectRef {
            key: "cand-cold".into(),
            bytes: 256,
            sha256: String::new(),
        }],
        encoding: Some(Encoding::Int8),
        rerank_pages: vec![ObjectRef {
            key: "rerank-cold".into(),
            bytes: 256,
            sha256: String::new(),
        }],
        filter_terms: None,
        filter_hints: None,
        colocated_rerank: false,
        columnar_rerank_meta: Vec::new(),
        posting_row_offsets: vec![0],
        rerank_range_descriptors: Vec::new(),
    };
    let view = CountingRerankView {
        cluster: cluster.clone(),
        batch,
        rerank_calls: AtomicUsize::new(0),
    };
    let key = make_test_checkpoint_key("pruned-wal");
    let wal_doc = VersionedDocument {
        sequence: 2,
        document: Document {
            key: "wal-match".into(),
            vector: vec![0.2, 0.0],
            metadata: BTreeMap::from([("tag".into(), serde_json::json!("target"))]),
            text: None,
        },
    };
    let overlay = Arc::new(crate::snapshot::replay_cache::ReplayOverlay {
        changed: BTreeSet::new(),
        records: BTreeMap::from([(wal_doc.document.key.clone(), wal_doc)]),
    });
    let filter = Filter::Eq {
        field: "tag".into(),
        value: serde_json::Value::String("target".into()),
    };
    let coord = Arc::new(GlobalRerankCoordinator::new(2, 1));
    let cluster_refs = [&cluster];
    let cache = SnapshotCache::new(
        8 * 1024 * 1024,
        Arc::new(DummyFactory),
        Arc::new(UnitObserver),
    );
    let ws = SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
        .unwrap();
    let cpu = Arc::new(Semaphore::new(2));

    let (pruned_res, _sibling) = tokio::join!(
        with_global_rerank_shard(coord.clone(), 0, async {
            search_compact_pages_timed_with_truncation(
                &DummyStore,
                &cache,
                cpu,
                &ws,
                &key,
                &view,
                Encoding::Int8,
                &cluster_refs,
                &[],
                &[],
                &[],
                &[],
                crate::CentroidQuery {
                    vector: &[0.0, 0.0],
                    top_k: 2,
                    probes: 1,
                    filter: Some(&filter),
                },
                Some(4),
                overlay,
                None,
            )
            .await
            .unwrap()
        }),
        with_global_rerank_shard(coord.clone(), 1, async {
            coord
                .submit_and_wait(
                    1,
                    Encoding::Int8,
                    vec![GlobalRerankCandidate {
                        distance: 0.01,
                        sequence: 99,
                        local_idx: 0,
                        proven_match: true,
                    }],
                )
                .await
        }),
    );

    let (hits, records, _, globally_pruned) = pruned_res;
    assert!(
        globally_pruned,
        "distant unresolved shard must be pruned by proven cutoff"
    );
    assert_eq!(
        view.rerank_calls.load(Ordering::SeqCst),
        0,
        "pruned shard must perform 0 rerank page reads"
    );
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].key, "wal-match");
    assert!(records.contains_key("wal-match"));
}

#[tokio::test]
async fn warm_derived_filtered_shard_prunes_distant_cold_shard_without_manual_proven_injection() {
    use crate::snapshot::CanonicalPageIdentity;
    use s3v_filter::Filter;
    use s3v_proto::Document;

    struct MultiRoleView {
        cluster: Cluster,
        batch: Arc<dyn ProtectedCandidateBatch>,
        rerank_docs: Vec<VersionedDocument>,
        rerank_calls: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl ProtectedCheckpointView for MultiRoleView {
        fn packed(&self) -> bool {
            true
        }
        fn page_count(&self) -> usize {
            1
        }
        fn page_may_match(&self, _: usize, _: &Filter) -> bool {
            true
        }
        fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
            CanonicalPageIdentity {
                object: std::borrow::Cow::Borrowed(&self.cluster.rerank_pages[0]),
                watermark: self.rerank_docs.len() as u64,
                first: &self.rerank_docs[0].document.key,
                last: &self.rerank_docs.last().unwrap().document.key,
                bytes: 256,
                summary: None,
            }
        }
        fn clusters(&self) -> Option<&[Cluster]> {
            Some(std::slice::from_ref(&self.cluster))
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
            self.rerank_calls.fetch_add(1, Ordering::SeqCst);
            Ok(self.rerank_docs.clone())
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
            workspace: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            self.rerank_calls.fetch_add(1, Ordering::SeqCst);
            let map: Records = self
                .rerank_docs
                .iter()
                .map(|d| (d.document.key.clone(), d.clone()))
                .collect();
            let res = workspace.retain_page_records(
                s3v_format::checkpoint::PackedRecordsStats {
                    record_count: map.len(),
                    header_bytes: 64,
                },
                map.len(),
                crate::snapshot::CompactPageKind::Canonical,
            )?;
            Ok(CompactPageRecords::new(map, res))
        }
        async fn read_candidate_batch(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: Encoding,
        ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
            Ok(Arc::clone(&self.batch))
        }
        async fn read_selected_rerank_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            request: SelectedRerankRequest<'_>,
            workspace: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            self.rerank_calls.fetch_add(1, Ordering::SeqCst);
            let mut map = Records::new();
            for sel in request.selected {
                if let Some(doc) = self
                    .rerank_docs
                    .iter()
                    .find(|d| d.document.key == sel.key && d.sequence == sel.sequence)
                {
                    map.insert(doc.document.key.clone(), doc.clone());
                }
            }
            let res = workspace.retain_page_records(
                s3v_format::checkpoint::PackedRecordsStats {
                    record_count: map.len(),
                    header_bytes: 64,
                },
                map.len(),
                crate::snapshot::CompactPageKind::Canonical,
            )?;
            Ok(CompactPageRecords::new(map, res))
        }
    }

    let make_role = |prefix: &str,
                     docs: Vec<VersionedDocument>,
                     warm_cache: Option<&SnapshotCache>,
                     key: &CheckpointKey| {
        let center = vec![0.0_f64, 0.0];
        let encoded =
            compact_candidates::encode(Encoding::Int8, &center, 2, docs.iter().map(|d| (0u32, d)))
                .unwrap();
        let owned = compact_candidates::decode_owned(&encoded, Encoding::Int8, 2).unwrap();
        let rerank_ref = ObjectRef {
            key: format!("{prefix}-rerank"),
            bytes: 256,
            sha256: String::new(),
        };
        let cluster = Cluster {
            center,
            pages: vec![ObjectRef {
                key: format!("{prefix}-cand"),
                bytes: 256,
                sha256: String::new(),
            }],
            encoding: Some(Encoding::Int8),
            rerank_pages: vec![rerank_ref.clone()],
            filter_terms: None,
            filter_hints: None,
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: vec![0],
            rerank_range_descriptors: Vec::new(),
        };
        if let Some(cache) = warm_cache {
            let mut page = crate::snapshot::CachedRerankPage::from_validated_sorted_vec(
                docs.clone(),
                s3v_proto::Metric::Euclidean,
            );
            page.attach_derived_pool(
                Arc::clone(&cache.byte_pool),
                Some(Arc::clone(&cache.derived_filter_bytes)),
            );
            let rerank_key = CheckpointPageKey {
                checkpoint: Arc::new(key.clone()),
                object: rerank_ref,
            };
            cache.compact_rerank_pages.remember(rerank_key, page, 1024);
        }
        let batch: Arc<dyn ProtectedCandidateBatch> = Arc::new(SizedBatch {
            member: 0,
            page: owned,
            resident_bytes: 1024,
        });
        MultiRoleView {
            cluster,
            batch,
            rerank_docs: docs,
            rerank_calls: AtomicUsize::new(0),
        }
    };

    let key0 = make_test_checkpoint_key("warm-s0");
    let key1 = make_test_checkpoint_key("cold-s1");
    let key2 = make_test_checkpoint_key("cold-s2");
    let mut warm_cache0 = SnapshotCache::new(
        8 * 1024 * 1024,
        Arc::new(DummyFactory),
        Arc::new(UnitObserver),
    );
    warm_cache0.share_checkpoint_loads(true);
    let mut cold_cache1 = SnapshotCache::new(
        8 * 1024 * 1024,
        Arc::new(DummyFactory),
        Arc::new(UnitObserver),
    );
    cold_cache1.share_checkpoint_loads(true);
    let mut cold_cache2 = SnapshotCache::new(
        8 * 1024 * 1024,
        Arc::new(DummyFactory),
        Arc::new(UnitObserver),
    );
    cold_cache2.share_checkpoint_loads(true);

    let view0 = make_role(
        "s0",
        vec![
            VersionedDocument {
                sequence: 1,
                document: Document {
                    key: "w-drop".into(),
                    vector: vec![0.05, 0.0],
                    metadata: BTreeMap::from([("tag".into(), serde_json::json!("skip"))]),
                    text: None,
                },
            },
            VersionedDocument {
                sequence: 2,
                document: Document {
                    key: "w-keep-0".into(),
                    vector: vec![0.1, 0.0],
                    metadata: BTreeMap::from([("tag".into(), serde_json::json!("target"))]),
                    text: None,
                },
            },
            VersionedDocument {
                sequence: 3,
                document: Document {
                    key: "w-keep-1".into(),
                    vector: vec![0.2, 0.0],
                    metadata: BTreeMap::from([("tag".into(), serde_json::json!("target"))]),
                    text: None,
                },
            },
        ],
        Some(&warm_cache0),
        &key0,
    );
    let view1 = make_role(
        "s1",
        vec![
            VersionedDocument {
                sequence: 4,
                document: Document {
                    key: "cold-close".into(),
                    vector: vec![0.14, 0.0],
                    metadata: BTreeMap::from([("tag".into(), serde_json::json!("target"))]),
                    text: None,
                },
            },
            VersionedDocument {
                sequence: 5,
                document: Document {
                    key: "cold-far".into(),
                    vector: vec![2.0, 0.0],
                    metadata: BTreeMap::from([("tag".into(), serde_json::json!("target"))]),
                    text: None,
                },
            },
        ],
        None,
        &key1,
    );
    let view2 = make_role(
        "s2",
        vec![VersionedDocument {
            sequence: 6,
            document: Document {
                key: "cold-only-far".into(),
                vector: vec![3.0, 0.0],
                metadata: BTreeMap::from([("tag".into(), serde_json::json!("target"))]),
                text: None,
            },
        }],
        None,
        &key2,
    );

    let empty_overlay = Arc::new(crate::snapshot::replay_cache::ReplayOverlay {
        changed: BTreeSet::new(),
        records: Records::new(),
    });
    let filter = Filter::Eq {
        field: "tag".into(),
        value: serde_json::Value::String("target".into()),
    };
    let coord = Arc::new(GlobalRerankCoordinator::new_filtered_with_cutoff(
        3, 2, None,
    ));
    let ws = SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
        .unwrap();
    let cpu = Arc::new(Semaphore::new(4));
    let query = crate::CentroidQuery {
        vector: &[0.0, 0.0],
        top_k: 2,
        probes: 1,
        filter: Some(&filter),
    };
    let c0_refs = [&view0.cluster];
    let c1_refs = [&view1.cluster];
    let c2_refs = [&view2.cluster];

    let (r0, r1, r2) = tokio::join!(
        with_global_rerank_shard(coord.clone(), 0, async {
            search_compact_pages_timed_with_truncation(
                &DummyStore,
                &warm_cache0,
                Arc::clone(&cpu),
                &ws,
                &key0,
                &view0,
                Encoding::Int8,
                &c0_refs,
                &[],
                &[],
                &[],
                &[],
                query,
                Some(4),
                Arc::clone(&empty_overlay),
                None,
            )
            .await
            .unwrap()
        }),
        with_global_rerank_shard(coord.clone(), 1, async {
            search_compact_pages_timed_with_truncation(
                &DummyStore,
                &cold_cache1,
                Arc::clone(&cpu),
                &ws,
                &key1,
                &view1,
                Encoding::Int8,
                &c1_refs,
                &[],
                &[],
                &[],
                &[],
                query,
                Some(4),
                Arc::clone(&empty_overlay),
                None,
            )
            .await
            .unwrap()
        }),
        with_global_rerank_shard(coord.clone(), 2, async {
            search_compact_pages_timed_with_truncation(
                &DummyStore,
                &cold_cache2,
                Arc::clone(&cpu),
                &ws,
                &key2,
                &view2,
                Encoding::Int8,
                &c2_refs,
                &[],
                &[],
                &[],
                &[],
                query,
                Some(4),
                Arc::clone(&empty_overlay),
                None,
            )
            .await
            .unwrap()
        }),
    );

    let (hits0, _, _, _) = r0;
    let (hits1, _, _, pruned1) = r1;
    let (hits2, _, _, pruned2) = r2;
    assert_eq!(
        hits0.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
        vec!["w-keep-0", "w-keep-1"]
    );
    assert!(pruned1, "shard 1 should prune distant cold-far");
    assert_eq!(
        hits1.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
        vec!["cold-close"]
    );
    assert!(
        pruned2,
        "shard 2 should prune distant cold-only-far completely"
    );
    assert!(hits2.is_empty());
    assert_eq!(view2.rerank_calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn filtered_equal_distance_ties_produce_identical_top_k_cold_and_warm() {
    use crate::snapshot::CanonicalPageIdentity;
    use s3v_filter::Filter;
    use s3v_proto::Document;

    struct TieView {
        cluster: Cluster,
        batch: Arc<dyn ProtectedCandidateBatch>,
        docs: Vec<VersionedDocument>,
        rerank_calls: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl ProtectedCheckpointView for TieView {
        fn packed(&self) -> bool {
            true
        }
        fn page_count(&self) -> usize {
            1
        }
        fn page_may_match(&self, _: usize, _: &Filter) -> bool {
            true
        }
        fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
            CanonicalPageIdentity {
                object: std::borrow::Cow::Borrowed(&self.cluster.rerank_pages[0]),
                watermark: 1,
                first: &self.docs[0].document.key,
                last: &self.docs[0].document.key,
                bytes: 128,
                summary: None,
            }
        }
        fn clusters(&self) -> Option<&[Cluster]> {
            Some(std::slice::from_ref(&self.cluster))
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
            self.rerank_calls.fetch_add(1, Ordering::SeqCst);
            Ok(self.docs.clone())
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
            workspace: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            self.rerank_calls.fetch_add(1, Ordering::SeqCst);
            let map: Records = self
                .docs
                .iter()
                .map(|d| (d.document.key.clone(), d.clone()))
                .collect();
            let res = workspace.retain_page_records(
                s3v_format::checkpoint::PackedRecordsStats {
                    record_count: map.len(),
                    header_bytes: 64,
                },
                map.len(),
                crate::snapshot::CompactPageKind::Canonical,
            )?;
            Ok(CompactPageRecords::new(map, res))
        }
        async fn read_candidate_batch(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: Encoding,
        ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
            Ok(Arc::clone(&self.batch))
        }
        async fn read_selected_rerank_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            request: SelectedRerankRequest<'_>,
            workspace: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            self.rerank_calls.fetch_add(1, Ordering::SeqCst);
            let mut map = Records::new();
            for sel in request.selected {
                if let Some(doc) = self
                    .docs
                    .iter()
                    .find(|d| d.document.key == sel.key && d.sequence == sel.sequence)
                {
                    map.insert(doc.document.key.clone(), doc.clone());
                }
            }
            let res = workspace.retain_page_records(
                s3v_format::checkpoint::PackedRecordsStats {
                    record_count: map.len(),
                    header_bytes: 64,
                },
                map.len(),
                crate::snapshot::CompactPageKind::Canonical,
            )?;
            Ok(CompactPageRecords::new(map, res))
        }
    }

    let make_tie_shard = |name: &str, key_str: &str, vec: Vec<f32>, seq: u64| {
        let center = vec![0.0_f64, 0.0];
        let doc = VersionedDocument {
            sequence: seq,
            document: Document {
                key: key_str.into(),
                vector: vec,
                metadata: BTreeMap::from([("tag".into(), serde_json::json!("target"))]),
                text: None,
            },
        };
        let docs = vec![doc];
        let encoded =
            compact_candidates::encode(Encoding::Int8, &center, 2, docs.iter().map(|d| (0u32, d)))
                .unwrap();
        let owned = compact_candidates::decode_owned(&encoded, Encoding::Int8, 2).unwrap();
        let rerank_ref = ObjectRef {
            key: format!("{name}-rerank"),
            bytes: 128,
            sha256: String::new(),
        };
        let cluster = Cluster {
            center,
            pages: vec![ObjectRef {
                key: format!("{name}-cand"),
                bytes: 128,
                sha256: String::new(),
            }],
            encoding: Some(Encoding::Int8),
            rerank_pages: vec![rerank_ref.clone()],
            filter_terms: None,
            filter_hints: None,
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: vec![0],
            rerank_range_descriptors: Vec::new(),
        };
        let view = TieView {
            cluster,
            batch: Arc::new(SizedBatch {
                member: 0,
                page: owned,
                resident_bytes: 1024,
            }),
            docs: docs.clone(),
            rerank_calls: AtomicUsize::new(0),
        };
        (view, docs, rerank_ref)
    };

    let empty_overlay = Arc::new(crate::snapshot::replay_cache::ReplayOverlay {
        changed: BTreeSet::new(),
        records: Records::new(),
    });
    let filter = Filter::Eq {
        field: "tag".into(),
        value: serde_json::Value::String("target".into()),
    };
    let ws = SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
        .unwrap();
    let cpu = Arc::new(Semaphore::new(4));
    let query = crate::CentroidQuery {
        vector: &[0.0, 0.0],
        top_k: 1,
        probes: 1,
        filter: Some(&filter),
    };

    let mut winners = Vec::new();
    for warm in [false, true] {
        let (v0, docs0, rr0) = make_tie_shard("tie-z", "doc-z", vec![0.1, 0.0], 1);
        let (v1, docs1, rr1) = make_tie_shard("tie-a", "doc-a", vec![0.1, 0.0], 5);
        let (v2, _, _) = make_tie_shard("tie-far", "doc-far", vec![2.0, 0.0], 2);

        let k0 = make_test_checkpoint_key(&format!("tie0-{warm}"));
        let k1 = make_test_checkpoint_key(&format!("tie1-{warm}"));
        let k2 = make_test_checkpoint_key(&format!("tie2-{warm}"));

        let mut c0 = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(DummyFactory),
            Arc::new(UnitObserver),
        );
        c0.share_checkpoint_loads(true);
        let mut c1 = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(DummyFactory),
            Arc::new(UnitObserver),
        );
        c1.share_checkpoint_loads(true);
        let mut c2 = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(DummyFactory),
            Arc::new(UnitObserver),
        );
        c2.share_checkpoint_loads(true);

        if warm {
            for (cache, ck, docs, rr) in [(&c0, &k0, docs0, rr0), (&c1, &k1, docs1, rr1)] {
                let mut page = crate::snapshot::CachedRerankPage::from_validated_sorted_vec(
                    docs,
                    s3v_proto::Metric::Euclidean,
                );
                page.attach_derived_pool(
                    Arc::clone(&cache.byte_pool),
                    Some(Arc::clone(&cache.derived_filter_bytes)),
                );
                cache.compact_rerank_pages.remember(
                    CheckpointPageKey {
                        checkpoint: Arc::new(ck.clone()),
                        object: rr,
                    },
                    page,
                    1024,
                );
            }
        }

        let coord = Arc::new(GlobalRerankCoordinator::new_filtered_with_cutoff(
            3, 1, None,
        ));
        let r0_ref = [&v0.cluster];
        let r1_ref = [&v1.cluster];
        let r2_ref = [&v2.cluster];
        let (res0, res1, res2) = tokio::join!(
            with_global_rerank_shard(coord.clone(), 0, async {
                search_compact_pages_timed_with_truncation(
                    &DummyStore,
                    &c0,
                    Arc::clone(&cpu),
                    &ws,
                    &k0,
                    &v0,
                    Encoding::Int8,
                    &r0_ref,
                    &[],
                    &[],
                    &[],
                    &[],
                    query,
                    Some(4),
                    Arc::clone(&empty_overlay),
                    None,
                )
                .await
                .unwrap()
            }),
            with_global_rerank_shard(coord.clone(), 1, async {
                search_compact_pages_timed_with_truncation(
                    &DummyStore,
                    &c1,
                    Arc::clone(&cpu),
                    &ws,
                    &k1,
                    &v1,
                    Encoding::Int8,
                    &r1_ref,
                    &[],
                    &[],
                    &[],
                    &[],
                    query,
                    Some(4),
                    Arc::clone(&empty_overlay),
                    None,
                )
                .await
                .unwrap()
            }),
            with_global_rerank_shard(coord.clone(), 2, async {
                search_compact_pages_timed_with_truncation(
                    &DummyStore,
                    &c2,
                    Arc::clone(&cpu),
                    &ws,
                    &k2,
                    &v2,
                    Encoding::Int8,
                    &r2_ref,
                    &[],
                    &[],
                    &[],
                    &[],
                    query,
                    Some(4),
                    Arc::clone(&empty_overlay),
                    None,
                )
                .await
                .unwrap()
            }),
        );
        let mut merged = res0.0;
        merged.extend(res1.0);
        merged.extend(res2.0);
        merged.sort_by(|a, b| {
            a.distance
                .total_cmp(&b.distance)
                .then_with(|| a.key.cmp(&b.key))
        });
        assert_eq!(merged[0].key, "doc-a", "warm={warm}");
        if warm {
            assert!(res2.3, "warm proven cutoff must prune far shard");
            assert_eq!(v2.rerank_calls.load(Ordering::SeqCst), 0);
        }
        winners.push(merged[0].key.clone());
    }
    assert_eq!(winners, vec!["doc-a", "doc-a"]);
}

struct DecodeAdmissionView {
    clusters_list: Vec<Cluster>,
    batches: BTreeMap<String, Arc<dyn ProtectedCandidateBatch>>,
    docs: Vec<VersionedDocument>,
    wait_for_decode_permit: bool,
    use_blocking_decode: bool,
    fetch_barrier: Option<Arc<tokio::sync::Barrier>>,
}

#[async_trait::async_trait]
impl ProtectedCheckpointView for DecodeAdmissionView {
    fn packed(&self) -> bool {
        true
    }
    fn page_count(&self) -> usize {
        1
    }
    fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
        true
    }
    fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
        CanonicalPageIdentity {
            object: std::borrow::Cow::Borrowed(&self.clusters_list[0].rerank_pages[0]),
            watermark: self.docs.len() as u64,
            first: &self.docs[0].document.key,
            last: &self.docs.last().unwrap().document.key,
            bytes: 128,
            summary: None,
        }
    }
    fn clusters(&self) -> Option<&[Cluster]> {
        Some(&self.clusters_list)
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
        Ok(self.docs.clone())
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
        workspace: &SharedCompactWorkspaceBudget,
    ) -> Result<CompactPageRecords> {
        let map: Records = self
            .docs
            .iter()
            .map(|r| (r.document.key.clone(), r.clone()))
            .collect();
        let res = workspace.retain_page_records(
            s3v_format::checkpoint::PackedRecordsStats {
                record_count: map.len(),
                header_bytes: 64,
            },
            map.len(),
            crate::snapshot::CompactPageKind::Canonical,
        )?;
        Ok(CompactPageRecords::new(map, res))
    }
    async fn read_candidate_batch(
        &self,
        store: SnapshotReadRef<'_>,
        reference: &ObjectRef,
        encoding: Encoding,
    ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
        self.read_candidate_batch_with_cpu(store, reference, encoding, None)
            .await
    }
    async fn read_candidate_batch_with_cpu(
        &self,
        _: SnapshotReadRef<'_>,
        reference: &ObjectRef,
        _: Encoding,
        cpu: Option<crate::snapshot::CandidateDecodeBudget>,
    ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
        if let Some(barrier) = &self.fetch_barrier {
            barrier.wait().await;
        }
        let (_query_permit, permit) = if let Some(budget) = cpu {
            let query_permit = if let Some(gate) = budget.query_gate {
                Some(
                    gate.acquire_owned()
                        .await
                        .map_err(|_| Error::Capacity("CPU operations".into()))?,
                )
            } else {
                None
            };
            let permit = if self.wait_for_decode_permit && !budget.wait.is_zero() {
                Some(
                    tokio::time::timeout(budget.wait, budget.shared.acquire_owned())
                        .await
                        .map_err(|_| Error::Capacity("CPU operations".into()))?
                        .map_err(|_| Error::Capacity("CPU operations".into()))?,
                )
            } else {
                Some(
                    budget
                        .shared
                        .try_acquire_owned()
                        .map_err(|_| Error::Capacity("CPU operations".into()))?,
                )
            };
            (query_permit, permit)
        } else {
            (None, None)
        };
        let batch = self
            .batches
            .get(&reference.key)
            .cloned()
            .ok_or_else(|| Error::Corrupt("missing decode admission test batch".into()))?;
        if self.use_blocking_decode {
            tokio::task::spawn_blocking(move || {
                let _query_permit = _query_permit;
                let _permit = permit;
                std::thread::yield_now();
                batch
            })
            .await
            .map_err(|_| Error::Dependency("decode worker failed".into()))
        } else {
            Ok(batch)
        }
    }
}

type DecodeAdmissionFixture = (
    Vec<Cluster>,
    BTreeMap<String, Arc<dyn ProtectedCandidateBatch>>,
    Vec<VersionedDocument>,
);

fn make_decode_fixture(count: usize, suffix: &str) -> DecodeAdmissionFixture {
    let rerank_ref = ObjectRef {
        key: format!("rerank-{suffix}"),
        bytes: 512,
        sha256: String::new(),
    };
    let mut clusters = Vec::with_capacity(count);
    let mut batches: BTreeMap<String, Arc<dyn ProtectedCandidateBatch>> = BTreeMap::new();
    let mut docs = Vec::with_capacity(count);
    for i in 0..count {
        let key = format!("cand-dec-{suffix}-{i}");
        let doc_i = doc(
            &format!("doc-{suffix}-{i}"),
            vec![(i as f32) * 10.0, 0.0],
            (i + 1) as u64,
        );
        let payload = compact_candidates::encode(
            Encoding::Int8,
            &[(i as f64) * 10.0, 0.0],
            2,
            std::iter::once((0u32, &doc_i)),
        )
        .unwrap();
        let owned = compact_candidates::decode_owned(&payload, Encoding::Int8, 2).unwrap();
        batches.insert(
            key.clone(),
            Arc::new(SizedBatch {
                member: i,
                page: owned,
                resident_bytes: 1024,
            }),
        );
        docs.push(doc_i);
        clusters.push(Cluster {
            center: vec![(i as f64) * 10.0, 0.0],
            pages: vec![ObjectRef {
                key,
                bytes: 1024,
                sha256: String::new(),
            }],
            encoding: Some(Encoding::Int8),
            rerank_pages: vec![rerank_ref.clone()],
            filter_terms: None,
            filter_hints: None,
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
            rerank_range_descriptors: Vec::new(),
        });
    }
    (clusters, batches, docs)
}

#[tokio::test]
async fn mixed_cache_hits_and_misses_preserve_cached_winner_with_zero_wait_single_cpu() {
    let (clusters, batches, docs) = make_decode_fixture(2, "mixed");
    let key = make_test_checkpoint_key("mixed");
    let cache = SnapshotCache::new(
        8 * 1024 * 1024,
        Arc::new(DummyFactory),
        Arc::new(UnitObserver),
    )
    .with_centroid_read_window(4)
    .with_candidate_decode_limit(1);
    cache.compact_candidates.remember(
        CheckpointPageKey {
            checkpoint: Arc::new(key.clone()),
            object: clusters[0].pages[0].clone(),
        },
        CachedCandidateBatch(Arc::clone(&batches[&clusters[0].pages[0].key])),
        1024,
    );
    let view = DecodeAdmissionView {
        clusters_list: clusters.clone(),
        batches,
        docs,
        wait_for_decode_permit: false,
        use_blocking_decode: false,
        fetch_barrier: None,
    };
    let cpu = Arc::new(Semaphore::new(1));
    let ws = SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
        .unwrap();
    let empty_overlay = Arc::new(replay_cache::ReplayOverlay {
        changed: BTreeSet::new(),
        records: Records::new(),
    });
    let qvec = [0.0_f32, 0.0];
    let req = crate::CentroidQuery {
        vector: &qvec,
        top_k: 2,
        probes: 2,
        filter: None,
    };
    let cluster_refs: Vec<&Cluster> = clusters.iter().collect();
    let (hits, _, _, _) = search_compact_pages_timed_with_truncation(
        &DummyStore,
        &cache,
        cpu,
        &ws,
        &key,
        &view,
        Encoding::Int8,
        &cluster_refs,
        &[],
        &[],
        &[],
        &[],
        req,
        Some(2),
        empty_overlay,
        None,
    )
    .await
    .unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!(
        hits[0].key, "doc-mixed-0",
        "cached winning hit must be scored"
    );
    assert_eq!(hits[1].key, "doc-mixed-1");
}

#[tokio::test]
async fn non_pipelined_all_miss_batch_below_pipeline_threshold_scores_with_single_decode_permit() {
    let (clusters, batches, docs) = make_decode_fixture(2, "nonpipe-allmiss");
    let key = make_test_checkpoint_key("nonpipe-allmiss");
    let cache = SnapshotCache::new(
        8 * 1024 * 1024,
        Arc::new(DummyFactory),
        Arc::new(UnitObserver),
    )
    .with_centroid_read_window(4)
    .with_candidate_decode_limit(1);
    let view = DecodeAdmissionView {
        clusters_list: clusters.clone(),
        batches,
        docs,
        wait_for_decode_permit: false,
        use_blocking_decode: true,
        fetch_barrier: None,
    };
    let cpu = Arc::new(Semaphore::new(1));
    let ws = SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
        .unwrap();
    let empty_overlay = Arc::new(replay_cache::ReplayOverlay {
        changed: BTreeSet::new(),
        records: Records::new(),
    });
    let qvec = [0.0_f32, 0.0];
    let req = crate::CentroidQuery {
        vector: &qvec,
        top_k: 2,
        probes: 2,
        filter: None,
    };
    let cluster_refs: Vec<&Cluster> = clusters.iter().collect();
    let (hits, _, _, _) = search_compact_pages_timed_with_truncation(
        &DummyStore,
        &cache,
        cpu,
        &ws,
        &key,
        &view,
        Encoding::Int8,
        &cluster_refs,
        &[],
        &[],
        &[],
        &[],
        req,
        Some(2),
        empty_overlay,
        None,
    )
    .await
    .unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].key, "doc-nonpipe-allmiss-0");
    assert_eq!(hits[1].key, "doc-nonpipe-allmiss-1");
}

#[tokio::test]
async fn pipelined_decode_does_not_deadlock_on_single_scoring_cpu_permit() {
    let (clusters, batches, docs) = make_decode_fixture(6, "pipe-nodeadlock");
    let key = make_test_checkpoint_key("pipe-nodeadlock");
    let mut cache = SnapshotCache::new(
        8 * 1024 * 1024,
        Arc::new(DummyFactory),
        Arc::new(UnitObserver),
    )
    .with_centroid_read_window(4)
    .with_candidate_decode_limit(1);
    cache.set_centroid_scoring_cpu_wait(Duration::from_millis(200));
    let view = DecodeAdmissionView {
        clusters_list: clusters.clone(),
        batches,
        docs,
        wait_for_decode_permit: true,
        use_blocking_decode: true,
        fetch_barrier: None,
    };
    let cpu = Arc::new(Semaphore::new(1));
    let ws = SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
        .unwrap();
    let empty_overlay = Arc::new(replay_cache::ReplayOverlay {
        changed: BTreeSet::new(),
        records: Records::new(),
    });
    let qvec = [0.0_f32, 0.0];
    let req = crate::CentroidQuery {
        vector: &qvec,
        top_k: 3,
        probes: 6,
        filter: None,
    };
    let cluster_refs: Vec<&Cluster> = clusters.iter().collect();
    let (hits, _, _, _) = tokio::time::timeout(
        Duration::from_secs(5),
        search_compact_pages_timed_with_truncation(
            &DummyStore,
            &cache,
            cpu,
            &ws,
            &key,
            &view,
            Encoding::Int8,
            &cluster_refs,
            &[],
            &[],
            &[],
            &[],
            req,
            Some(3),
            empty_overlay,
            None,
        ),
    )
    .await
    .expect("pipelined search with separate decode semaphore must not deadlock")
    .unwrap();
    assert_eq!(hits[0].key, "doc-pipe-nodeadlock-0");
}

#[tokio::test]
async fn zero_wait_query_keeps_parallel_storage_fetches_while_serializing_decode() {
    let (clusters, batches, docs) = make_decode_fixture(2, "zero-wait-cap");
    let key = make_test_checkpoint_key("zero-wait-cap");
    let cache = SnapshotCache::new(
        8 * 1024 * 1024,
        Arc::new(DummyFactory),
        Arc::new(UnitObserver),
    )
    .with_centroid_read_window(2)
    .with_candidate_decode_limit(1);
    let view = DecodeAdmissionView {
        clusters_list: clusters.clone(),
        batches,
        docs,
        wait_for_decode_permit: false,
        use_blocking_decode: true,
        fetch_barrier: Some(Arc::new(tokio::sync::Barrier::new(2))),
    };
    let cpu = Arc::new(Semaphore::new(1));
    let ws = SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
        .unwrap();
    let empty_overlay = Arc::new(replay_cache::ReplayOverlay {
        changed: BTreeSet::new(),
        records: Records::new(),
    });
    let qvec = [0.0_f32, 0.0];
    let req = crate::CentroidQuery {
        vector: &qvec,
        top_k: 2,
        probes: 2,
        filter: None,
    };
    let cluster_refs: Vec<&Cluster> = clusters.iter().collect();
    let (hits, _, _, _) = tokio::time::timeout(
        Duration::from_secs(2),
        search_compact_pages_timed_with_truncation(
            &DummyStore,
            &cache,
            cpu.clone(),
            &ws,
            &key,
            &view,
            Encoding::Int8,
            &cluster_refs,
            &[],
            &[],
            &[],
            &[],
            req,
            Some(2),
            empty_overlay.clone(),
            None,
        ),
    )
    .await
    .expect("storage fetches must overlap concurrently despite candidate_decode_limit == 1")
    .unwrap();
    assert_eq!(hits[0].key, "doc-zero-wait-cap-0");

    // External saturation on candidate_decode still rejects immediately when cpu_wait is zero.
    let (sat_clusters, sat_batches, sat_docs) = make_decode_fixture(1, "zero-wait-sat");
    let sat_key = make_test_checkpoint_key("zero-wait-sat");
    let sat_view = DecodeAdmissionView {
        clusters_list: sat_clusters.clone(),
        batches: sat_batches,
        docs: sat_docs,
        wait_for_decode_permit: false,
        use_blocking_decode: false,
        fetch_barrier: None,
    };
    let sat_refs: Vec<&Cluster> = sat_clusters.iter().collect();
    let _occupied = cache.candidate_decode.clone().try_acquire_owned().unwrap();
    let err = search_compact_pages_timed_with_truncation(
        &DummyStore,
        &cache,
        cpu,
        &ws,
        &sat_key,
        &sat_view,
        Encoding::Int8,
        &sat_refs,
        &[],
        &[],
        &[],
        &[],
        req,
        Some(2),
        empty_overlay,
        None,
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err, Error::Capacity(ref msg) if msg == "CPU operations"),
        "external candidate_decode saturation must reject with CPU capacity, got {err:?}"
    );
}

#[tokio::test]
async fn definitely_matches_all_skips_metadata_while_still_filtering_overlay() {
    use s3v_filter::Filter;
    use s3v_index::centroid_blocks::{ClusterFieldHint, ClusterFilterHints};
    use s3v_proto::Document;
    use std::sync::Mutex;

    struct SelectiveMetaSpyView {
        cluster: Cluster,
        batch: Arc<dyn ProtectedCandidateBatch>,
        docs: Vec<VersionedDocument>,
        seen_include_metadata: Arc<Mutex<Vec<bool>>>,
    }

    #[async_trait::async_trait]
    impl ProtectedCheckpointView for SelectiveMetaSpyView {
        fn packed(&self) -> bool {
            true
        }
        fn page_count(&self) -> usize {
            1
        }
        fn page_may_match(&self, _: usize, _: &Filter) -> bool {
            true
        }
        fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
            CanonicalPageIdentity {
                object: std::borrow::Cow::Borrowed(&self.cluster.rerank_pages[0]),
                watermark: self.docs.len() as u64,
                first: &self.docs[0].document.key,
                last: &self.docs.last().unwrap().document.key,
                bytes: 4096,
                summary: None,
            }
        }
        fn clusters(&self) -> Option<&[Cluster]> {
            Some(std::slice::from_ref(&self.cluster))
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
            Ok(self.docs.clone())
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
            workspace: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            let map: Records = self
                .docs
                .iter()
                .map(|d| (d.document.key.clone(), d.clone()))
                .collect();
            let res = workspace.retain_page_records(
                s3v_format::checkpoint::PackedRecordsStats {
                    record_count: map.len(),
                    header_bytes: 64,
                },
                map.len(),
                crate::snapshot::CompactPageKind::Canonical,
            )?;
            Ok(CompactPageRecords::new(map, res))
        }
        fn rerank_page_prefers_selective(&self, _: &ObjectRef) -> bool {
            true
        }
        async fn read_selected_rerank_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            request: SelectedRerankRequest<'_>,
            workspace: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            self.seen_include_metadata
                .lock()
                .unwrap()
                .push(request.include_metadata);
            let mut map = Records::new();
            for sel in request.selected {
                let mut doc = self
                    .docs
                    .iter()
                    .find(|d| d.document.key == sel.key && d.sequence == sel.sequence)
                    .expect("selected candidate exists")
                    .clone();
                if !request.include_metadata {
                    doc.document.metadata.clear();
                }
                map.insert(doc.document.key.clone(), doc);
            }
            let res = workspace.retain_page_records(
                s3v_format::checkpoint::PackedRecordsStats {
                    record_count: map.len(),
                    header_bytes: 64,
                },
                map.len(),
                crate::snapshot::CompactPageKind::Canonical,
            )?;
            Ok(CompactPageRecords::new(map, res))
        }
        async fn read_candidate_batch(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: Encoding,
        ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
            Ok(Arc::clone(&self.batch))
        }
    }

    let make_doc = |k: &str, x: f32, shard: i64, seq: u64| VersionedDocument {
        sequence: seq,
        document: Document {
            key: k.to_owned(),
            vector: vec![x, 0.0],
            metadata: BTreeMap::from([("shard".to_owned(), serde_json::json!(shard))]),
            text: None,
        },
    };
    let docs = vec![make_doc("cp-0", 0.2, 0, 1), make_doc("cp-1", 0.4, 1, 2)];
    let payload = compact_candidates::encode(
        Encoding::Int8,
        &[0.0, 0.0],
        2,
        docs.iter().map(|d| (0u32, d)),
    )
    .unwrap();
    let owned = compact_candidates::decode_owned(&payload, Encoding::Int8, 2).unwrap();
    let batch: Arc<dyn ProtectedCandidateBatch> = Arc::new(SizedBatch {
        member: 0,
        page: owned,
        resident_bytes: 1024,
    });
    let cluster = Cluster {
        center: vec![0.0, 0.0],
        pages: vec![ObjectRef {
            key: "cand-proven".into(),
            bytes: 256,
            sha256: String::new(),
        }],
        encoding: Some(Encoding::Int8),
        rerank_pages: vec![ObjectRef {
            key: "rerank-proven".into(),
            bytes: 4096,
            sha256: String::new(),
        }],
        filter_terms: None,
        filter_hints: Some(ClusterFilterHints {
            row_count: 2,
            fields: BTreeMap::from([(
                "shard".into(),
                ClusterFieldHint {
                    present_count: 2,
                    numeric_count: 2,
                    min_number: Some(serde_json::Number::from(0)),
                    max_number: Some(serde_json::Number::from(1)),
                },
            )]),
            fields_truncated: false,
        }),
        colocated_rerank: false,
        columnar_rerank_meta: Vec::new(),
        posting_row_offsets: Vec::new(),
        rerank_range_descriptors: Vec::new(),
    };
    let key = make_test_checkpoint_key("proven-all");
    let cache = SnapshotCache::new(
        8 * 1024 * 1024,
        Arc::new(DummyFactory),
        Arc::new(UnitObserver),
    );
    let seen_include_metadata = Arc::new(Mutex::new(Vec::new()));
    let view = SelectiveMetaSpyView {
        cluster: cluster.clone(),
        batch,
        docs,
        seen_include_metadata: Arc::clone(&seen_include_metadata),
    };
    let cpu = Arc::new(Semaphore::new(1));
    let ws = SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
        .unwrap();
    let overlay = Arc::new(replay_cache::ReplayOverlay {
        changed: BTreeSet::new(),
        records: Records::from([
            (
                "overlay-bad".to_owned(),
                make_doc("overlay-bad", 0.05, -1, 10),
            ),
            ("overlay-ok".to_owned(), make_doc("overlay-ok", 0.3, 2, 11)),
        ]),
    });
    let qvec = [0.0_f32, 0.0];
    let cluster_refs = [&cluster];

    // Subcase A: `shard >= 0` is proven for all cluster rows -> `include_metadata == false`,
    // checkpoint docs pass, matching overlay passes, non-matching overlay is still filtered.
    let broad_filter = Filter::Gte {
        field: "shard".into(),
        value: serde_json::Number::from(0),
    };
    let req_broad = crate::CentroidQuery {
        vector: &qvec,
        top_k: 4,
        probes: 1,
        filter: Some(&broad_filter),
    };
    let (hits_broad, _, _, _) = crate::snapshot::with_skip_matched_records(
        true,
        search_compact_pages_timed_with_truncation(
            &DummyStore,
            &cache,
            cpu.clone(),
            &ws,
            &key,
            &view,
            Encoding::Int8,
            &cluster_refs,
            &[],
            &[],
            &[],
            &[],
            req_broad,
            Some(4),
            Arc::clone(&overlay),
            None,
        ),
    )
    .await
    .unwrap();
    assert_eq!(
        *seen_include_metadata.lock().unwrap(),
        vec![false],
        "proven all-match filter with skip_matched must suppress metadata fetches"
    );
    let broad_keys: Vec<&str> = hits_broad.iter().map(|h| h.key.as_str()).collect();
    assert_eq!(broad_keys, vec!["cp-0", "overlay-ok", "cp-1"]);

    // Subcase B: `shard >= 1` is only partial on 0..=1 -> `include_metadata == true` and `cp-0` is filtered out.
    let partial_filter = Filter::Gte {
        field: "shard".into(),
        value: serde_json::Number::from(1),
    };
    let req_partial = crate::CentroidQuery {
        vector: &qvec,
        top_k: 4,
        probes: 1,
        filter: Some(&partial_filter),
    };
    let (hits_partial, _, _, _) = crate::snapshot::with_skip_matched_records(
        true,
        search_compact_pages_timed_with_truncation(
            &DummyStore,
            &cache,
            cpu.clone(),
            &ws,
            &key,
            &view,
            Encoding::Int8,
            &cluster_refs,
            &[],
            &[],
            &[],
            &[],
            req_partial,
            Some(4),
            overlay,
            None,
        ),
    )
    .await
    .unwrap();
    assert_eq!(
        *seen_include_metadata.lock().unwrap(),
        vec![false, true],
        "partial filter must keep include_metadata = true"
    );
    let partial_keys: Vec<&str> = hits_partial.iter().map(|h| h.key.as_str()).collect();
    assert_eq!(partial_keys, vec!["overlay-ok", "cp-1"]);

    // Subcase C: 2-row posting frame whose hints only claim `row_count: 1` must fail closed,
    // keep `include_metadata = true`, and filter out any non-matching row in rerank.
    let incomplete_docs = vec![
        make_doc("inc-0", 0.2, 0, 1),
        make_doc("inc-bad", 0.1, -5, 2),
    ];
    let inc_payload = compact_candidates::encode(
        Encoding::Int8,
        &[0.0, 0.0],
        2,
        incomplete_docs.iter().map(|d| (0u32, d)),
    )
    .unwrap();
    let inc_owned = compact_candidates::decode_owned(&inc_payload, Encoding::Int8, 2).unwrap();
    let inc_cluster = Cluster {
        center: vec![0.0, 0.0],
        pages: vec![ObjectRef {
            key: "cand-incomplete".into(),
            bytes: 256,
            sha256: String::new(),
        }],
        encoding: Some(Encoding::Int8),
        rerank_pages: vec![ObjectRef {
            key: "rerank-incomplete".into(),
            bytes: 4096,
            sha256: String::new(),
        }],
        filter_terms: None,
        filter_hints: Some(ClusterFilterHints {
            row_count: 1,
            fields: BTreeMap::from([(
                "shard".into(),
                ClusterFieldHint {
                    present_count: 1,
                    numeric_count: 1,
                    min_number: Some(serde_json::Number::from(0)),
                    max_number: Some(serde_json::Number::from(0)),
                },
            )]),
            fields_truncated: false,
        }),
        colocated_rerank: false,
        columnar_rerank_meta: Vec::new(),
        posting_row_offsets: Vec::new(),
        rerank_range_descriptors: Vec::new(),
    };
    let inc_meta_flags = Arc::new(Mutex::new(Vec::new()));
    let inc_view = SelectiveMetaSpyView {
        cluster: inc_cluster.clone(),
        batch: Arc::new(SizedBatch {
            member: 0,
            page: inc_owned,
            resident_bytes: 1024,
        }),
        docs: incomplete_docs,
        seen_include_metadata: Arc::clone(&inc_meta_flags),
    };
    let inc_key = make_test_checkpoint_key("incomplete-hints");
    let inc_overlay = Arc::new(replay_cache::ReplayOverlay {
        changed: BTreeSet::new(),
        records: Records::new(),
    });
    let (inc_hits, _, _, _) = crate::snapshot::with_skip_matched_records(
        true,
        search_compact_pages_timed_with_truncation(
            &DummyStore,
            &cache,
            cpu,
            &ws,
            &inc_key,
            &inc_view,
            Encoding::Int8,
            &[&inc_cluster],
            &[],
            &[],
            &[],
            &[],
            req_broad,
            Some(4),
            inc_overlay,
            None,
        ),
    )
    .await
    .unwrap();
    assert_eq!(
        *inc_meta_flags.lock().unwrap(),
        vec![true],
        "mismatched hint row_count must keep include_metadata = true"
    );
    let inc_keys: Vec<&str> = inc_hits.iter().map(|h| h.key.as_str()).collect();
    assert_eq!(inc_keys, vec!["inc-0"]);
}

#[test]
fn verified_proven_cluster_page_rows_rejects_overflowing_multipage_offsets_without_underflow() {
    use s3v_filter::Filter;
    use s3v_format::{ColumnarRerankPageMeta, VectorStoragePrecision};
    use s3v_index::centroid_blocks::{ClusterFieldHint, ClusterFilterHints};

    let make_meta = |first_row: u32, rows: u32| ColumnarRerankPageMeta {
        first_cluster_row: first_row,
        row_count: rows,
        precision: VectorStoragePrecision::F16,
        sequences_offset: 0,
        vectors_offset: 0,
        metadata_offsets_offset: 0,
        metadata_blob_offset: 0,
        metadata_blob_len: 0,
        total_plaintext_bytes: 0,
    };
    let make_cluster =
        |offsets: Vec<u32>, meta: Vec<ColumnarRerankPageMeta>, hint_rows: u64| Cluster {
            center: vec![0.0, 0.0],
            pages: (0..offsets.len())
                .map(|p| ObjectRef {
                    key: format!("cand-{p}"),
                    bytes: 64,
                    sha256: String::new(),
                })
                .collect(),
            encoding: Some(Encoding::Int8),
            rerank_pages: Vec::new(),
            filter_terms: None,
            filter_hints: Some(ClusterFilterHints {
                row_count: hint_rows,
                fields: BTreeMap::from([(
                    "shard".into(),
                    ClusterFieldHint {
                        present_count: hint_rows,
                        numeric_count: hint_rows,
                        min_number: Some(serde_json::Number::from(0)),
                        max_number: Some(serde_json::Number::from(0)),
                    },
                )]),
                fields_truncated: false,
            }),
            colocated_rerank: false,
            columnar_rerank_meta: meta,
            posting_row_offsets: offsets,
            rerank_range_descriptors: Vec::new(),
        };

    let filter = Filter::Gte {
        field: "shard".into(),
        value: serde_json::Number::from(0),
    };
    // Previously panicked via eager `then_some(10 - 12)` on final page when offset > rerank_total.
    let malformed = make_cluster(vec![0, 12], vec![make_meta(0, 6), make_meta(6, 4)], 10);
    assert_eq!(
        verified_proven_cluster_page_rows(&malformed, 0, &filter),
        None
    );
    assert_eq!(
        verified_proven_cluster_page_rows(&malformed, 1, &filter),
        None
    );

    // Well-formed multi-page layout matches exact per-page row spans.
    let valid = make_cluster(vec![0, 6], vec![make_meta(0, 6), make_meta(6, 4)], 10);
    assert_eq!(
        verified_proven_cluster_page_rows(&valid, 0, &filter),
        Some(6)
    );
    assert_eq!(
        verified_proven_cluster_page_rows(&valid, 1, &filter),
        Some(4)
    );
    assert_eq!(verified_proven_cluster_page_rows(&valid, 2, &filter), None);

    // Mismatched hint row_count fails closed.
    let mismatched = make_cluster(vec![0, 6], vec![make_meta(0, 6), make_meta(6, 4)], 9);
    assert_eq!(
        verified_proven_cluster_page_rows(&mismatched, 0, &filter),
        None
    );
    assert_eq!(
        verified_proven_cluster_page_rows(&mismatched, 1, &filter),
        None
    );
}

#[tokio::test]
async fn f16_cached_rerank_page_scores_identically_in_compact_search() {
    use s3v_proto::Metric;

    for metric in [Metric::Euclidean, Metric::Cosine] {
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric,
        };
        let key = CheckpointKey::new(
            IndexId {
                tenant: "t-f16".into(),
                index: format!("idx-{metric:?}"),
            },
            schema,
            s3v_proto::ManifestRef {
                format_version: 1,
                generation: 1,
                indexed_through: 20,
                object: ObjectRef {
                    key: "cp-f16".into(),
                    bytes: 128,
                    sha256: String::new(),
                },
            },
        );
        // F16-exact coordinates: 1.0, 0.5, 0.25, 0.0
        let docs = vec![
            doc("f16-far", vec![0.25, 1.0], 1),
            doc("f16-near", vec![1.0, 0.25], 2),
        ];
        let payload = compact_candidates::encode_with_metric(
            Encoding::Int8,
            metric,
            &[0.5, 0.5],
            2,
            docs.iter().map(|d| (0u32, d)),
        )
        .unwrap();
        let owned = compact_candidates::decode_owned(&payload, Encoding::Int8, 2).unwrap();
        let batch: Arc<dyn ProtectedCandidateBatch> = Arc::new(SizedBatch {
            member: 0,
            page: owned,
            resident_bytes: 1024,
        });
        let rerank_ref = ObjectRef {
            key: format!("rerank-f16-{metric:?}"),
            bytes: 512,
            sha256: String::new(),
        };
        let cluster = Cluster {
            center: vec![0.5, 0.5],
            pages: vec![ObjectRef {
                key: format!("cand-f16-{metric:?}"),
                bytes: 256,
                sha256: String::new(),
            }],
            encoding: Some(Encoding::Int8),
            rerank_pages: vec![rerank_ref.clone()],
            filter_terms: None,
            filter_hints: None,
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
            rerank_range_descriptors: Vec::new(),
        };
        let mut sorted_docs = docs.clone();
        sorted_docs.sort_by(|a, b| a.document.key.cmp(&b.document.key));
        let rpage =
            crate::snapshot::CachedRerankPage::from_validated_sorted_vec(sorted_docs, metric);
        assert!(rpage.is_f16(), "F16-exact docs must pack into F16 storage");
        let charge = rerank_records_charge(&rpage);

        let mut cache = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(DummyFactory),
            Arc::new(UnitObserver),
        );
        cache.share_checkpoint_loads(true);
        cache.compact_rerank_pages.remember(
            CheckpointPageKey {
                checkpoint: Arc::new(key.clone()),
                object: rerank_ref,
            },
            rpage,
            charge,
        );
        let view = DecodeAdmissionView {
            clusters_list: vec![cluster.clone()],
            batches: BTreeMap::from([(cluster.pages[0].key.clone(), batch)]),
            docs,
            wait_for_decode_permit: false,
            use_blocking_decode: false,
            fetch_barrier: None,
        };
        let cpu = Arc::new(Semaphore::new(1));
        let ws =
            SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let empty_overlay = Arc::new(replay_cache::ReplayOverlay {
            changed: BTreeSet::new(),
            records: Records::new(),
        });
        let qvec = [1.0_f32, 0.25];
        let req = crate::CentroidQuery {
            vector: &qvec,
            top_k: 2,
            probes: 1,
            filter: None,
        };
        let cluster_refs = [&cluster];
        let (hits, _, _, _) = search_compact_pages_timed_with_truncation(
            &DummyStore,
            &cache,
            cpu,
            &ws,
            &key,
            &view,
            Encoding::Int8,
            &cluster_refs,
            &[],
            &[],
            &[],
            &[],
            req,
            Some(2),
            empty_overlay,
            None,
        )
        .await
        .unwrap();
        assert_eq!(hits[0].key, "f16-near");
        assert!(
            hits[0].distance.abs() < 1e-6,
            "exact distance for identical query must remain ~0 in F16 ({metric:?}): {}",
            hits[0].distance
        );
        assert_eq!(hits[1].key, "f16-far");
    }
}
