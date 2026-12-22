use super::*;
use crate::snapshot::{
    CandidateFrame, CanonicalPageIdentity, CentroidPageData, CompactPageRecords,
    ProtectedCandidateBatch, ProtectedCheckpointFactory, ProtectedCheckpointView, ProtectedView,
    SharedCompactWorkspaceBudget, SharedDecodedCentroidPageBudget, SnapshotCache, SnapshotObserver,
    SnapshotRead, SnapshotReadRef, TextArchiveData, UnitObserver, with_skip_matched_records,
};
use bytes::Bytes;
use s3v_format::{
    EnvelopeRangeDescriptor, PostingFilterClusterInput, PostingFilterEncodeOptions,
    PostingFilterIndex, decode_posting_filter_index, encode_posting_filter_index,
};
use s3v_index::{Encoding, centroid_blocks::Cluster, compact_candidates};
use s3v_proto::{
    Document, FORMAT_VERSION, IndexId, IndexSchema, ManifestRef, Metric, ObjectRef,
    VersionedDocument,
};
use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};

#[derive(Default)]
struct PfPeakWorkspaceObserver {
    current_reserved: AtomicI64,
    peak_reserved: AtomicI64,
    rejected: AtomicUsize,
}

impl PfPeakWorkspaceObserver {
    fn peak_reserved(&self) -> usize {
        usize::try_from(self.peak_reserved.load(Ordering::SeqCst)).unwrap_or(0)
    }

    fn current_reserved(&self) -> i64 {
        self.current_reserved.load(Ordering::SeqCst)
    }

    fn rejected(&self) -> usize {
        self.rejected.load(Ordering::SeqCst)
    }
}

impl SnapshotObserver for PfPeakWorkspaceObserver {
    fn observe_checkpoint_load(&self, _: &'static str) {}
    fn observe_centroid_page_lookup(&self, _: bool) {}
    fn observe_centroid_page_read(&self, _: usize) {}
    fn observe_compact_page_read(&self, _: &'static str) {}
    fn observe_filtered_page_lookup(&self, _: bool) {}
    fn observe_centroid_query_route(&self, _: &'static str) {}

    fn adjust_compact_workspace_reserved(&self, delta: i64) {
        let next = self.current_reserved.fetch_add(delta, Ordering::SeqCst) + delta;
        let mut peak = self.peak_reserved.load(Ordering::SeqCst);
        while next > peak {
            match self.peak_reserved.compare_exchange_weak(
                peak,
                next,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => break,
                Err(observed) => peak = observed,
            }
        }
    }

    fn observe_compact_workspace(&self, outcome: &'static str) {
        if outcome == "rejected" {
            self.rejected.fetch_add(1, Ordering::SeqCst);
        }
    }
}

struct PfDummyStore;

#[async_trait::async_trait]
impl SnapshotRead for PfDummyStore {
    async fn get(&self, _: &ObjectRef) -> Result<Bytes> {
        unreachable!("test view serves pages directly")
    }
}

struct PfDummyFactory;

#[async_trait::async_trait]
impl ProtectedCheckpointFactory for PfDummyFactory {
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

struct PfOwnedBatch {
    member: usize,
    page: compact_candidates::OwnedPage,
}

impl ProtectedCandidateBatch for PfOwnedBatch {
    fn frames(&self, _single_member: usize) -> Result<Vec<(usize, CandidateFrame<'_>)>> {
        Ok(vec![(
            self.member,
            CandidateFrame::from_decoded(&self.page),
        )])
    }
}

struct PfRecordingView {
    clusters: Vec<Cluster>,
    batches: BTreeMap<String, Arc<dyn ProtectedCandidateBatch>>,
    rerank_pages: BTreeMap<String, Vec<VersionedDocument>>,
    candidate_reads: Arc<AtomicUsize>,
    selected_include_metadata: Arc<parking_lot::Mutex<Vec<bool>>>,
    selected_descriptors: Arc<parking_lot::Mutex<Vec<Option<EnvelopeRangeDescriptor>>>>,
}

#[async_trait::async_trait]
impl ProtectedCheckpointView for PfRecordingView {
    fn packed(&self) -> bool {
        false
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
        Some(&self.clusters)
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
        reference: &ObjectRef,
    ) -> Result<Vec<VersionedDocument>> {
        Ok(self
            .rerank_pages
            .get(&reference.key)
            .cloned()
            .unwrap_or_default())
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
        reference: &ObjectRef,
        workspace: &SharedCompactWorkspaceBudget,
    ) -> Result<CompactPageRecords> {
        let docs = self
            .rerank_pages
            .get(&reference.key)
            .cloned()
            .unwrap_or_default();
        let records: Records = docs
            .into_iter()
            .map(|doc| (doc.document.key.clone(), doc))
            .collect();
        let reservation = workspace.retain_page_records(
            s3v_format::checkpoint::PackedRecordsStats {
                record_count: records.len(),
                header_bytes: 64,
            },
            2,
            compact_workspace::CompactPageKind::LocalRerank,
        )?;
        Ok(CompactPageRecords::new(records, reservation))
    }
    async fn read_selected_rerank_page_with_workspace(
        &self,
        _: SnapshotReadRef<'_>,
        reference: &ObjectRef,
        request: SelectedRerankRequest<'_>,
        workspace: &SharedCompactWorkspaceBudget,
    ) -> Result<CompactPageRecords> {
        self.selected_include_metadata
            .lock()
            .push(request.include_metadata);
        self.selected_descriptors
            .lock()
            .push(request.range_descriptor.cloned());
        let selected_keys: BTreeSet<&str> = request.selected.iter().map(|c| c.key).collect();
        let docs = self
            .rerank_pages
            .get(&reference.key)
            .cloned()
            .unwrap_or_default();
        let mut records = Records::new();
        for mut doc in docs {
            if selected_keys.contains(doc.document.key.as_str()) {
                if !request.include_metadata {
                    doc.document.metadata.clear();
                }
                records.insert(doc.document.key.clone(), doc);
            }
        }
        let reservation = workspace.retain_page_records(
            s3v_format::checkpoint::PackedRecordsStats {
                record_count: records.len(),
                header_bytes: 64,
            },
            2,
            compact_workspace::CompactPageKind::LocalRerank,
        )?;
        Ok(CompactPageRecords::new(records, reservation))
    }
    async fn read_candidate_batch(
        &self,
        _: SnapshotReadRef<'_>,
        reference: &ObjectRef,
        _: Encoding,
    ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
        self.candidate_reads.fetch_add(1, Ordering::SeqCst);
        self.batches
            .get(&reference.key)
            .cloned()
            .ok_or_else(|| Error::Corrupt(format!("missing candidate batch {}", reference.key)))
    }
}

fn pf_test_key(tag: &str, dim: usize, indexed_through: u64) -> CheckpointKey {
    CheckpointKey {
        index: IndexId {
            tenant: "t-pf".into(),
            index: format!("idx-{tag}"),
        },
        schema: IndexSchema {
            version: FORMAT_VERSION,
            dimension: dim,
            metric: Metric::Euclidean,
        },
        manifest: ManifestRef {
            generation: 1,
            format_version: FORMAT_VERSION,
            object: ObjectRef {
                key: format!("checkpoints/{tag}/manifest"),
                bytes: 128,
                sha256: "a".repeat(64),
            },
            indexed_through,
        },
    }
}

fn pf_make_doc(
    key: &str,
    seq: u64,
    vector: Vec<f32>,
    metadata: BTreeMap<String, serde_json::Value>,
) -> VersionedDocument {
    VersionedDocument {
        sequence: seq,
        document: Document {
            key: key.into(),
            vector,
            metadata,
            text: None,
        },
    }
}

fn pf_encode_index(
    docs: &[VersionedDocument],
    offsets: &[u32],
    options: PostingFilterEncodeOptions,
) -> Arc<PostingFilterIndex> {
    let digest = [0x42u8; 32];
    let encoded = encode_posting_filter_index(
        0,
        1000,
        digest,
        &[PostingFilterClusterInput {
            rows: docs,
            posting_row_offsets: offsets,
        }],
        options,
    )
    .expect("encode posting filter index")
    .expect("non-empty posting filter index");
    Arc::new(decode_posting_filter_index(encoded, 0, 1000, digest).expect("decode"))
}

fn pf_build_single_cluster_fixture(
    tag: &str,
    docs: &[VersionedDocument],
    offsets: &[u32],
    descriptors: Vec<Option<EnvelopeRangeDescriptor>>,
) -> (Cluster, PfRecordingView) {
    let center = vec![0.0_f64, 0.0];
    let mut pages = Vec::new();
    let mut batches: BTreeMap<String, Arc<dyn ProtectedCandidateBatch>> = BTreeMap::new();
    for (page_idx, &start) in offsets.iter().enumerate() {
        let end = offsets
            .get(page_idx + 1)
            .map_or(docs.len(), |&next| next as usize);
        let slice = &docs[start as usize..end];
        let payload =
            compact_candidates::encode(Encoding::Int8, &center, 2, slice.iter().map(|d| (0u32, d)))
                .expect("encode compact candidates");
        let owned = compact_candidates::decode_owned(&payload, Encoding::Int8, 2).expect("decode");
        let key = format!("cand-{tag}-p{page_idx}");
        pages.push(ObjectRef {
            key: key.clone(),
            bytes: payload.len() as u64,
            sha256: "b".repeat(64),
        });
        batches.insert(
            key,
            Arc::new(PfOwnedBatch {
                member: 0,
                page: owned,
            }),
        );
    }
    let rerank_ref = ObjectRef {
        key: format!("rerank-{tag}-0"),
        bytes: 1024,
        sha256: "c".repeat(64),
    };
    let cluster = Cluster {
        center,
        pages,
        encoding: Some(Encoding::Int8),
        rerank_pages: vec![rerank_ref.clone()],
        filter_terms: None,
        filter_hints: None,
        colocated_rerank: false,
        columnar_rerank_meta: Vec::new(),
        posting_row_offsets: offsets.to_vec(),
        rerank_range_descriptors: descriptors,
    };
    let view = PfRecordingView {
        clusters: vec![cluster.clone()],
        batches,
        rerank_pages: BTreeMap::from([(rerank_ref.key, docs.to_vec())]),
        candidate_reads: Arc::new(AtomicUsize::new(0)),
        selected_include_metadata: Arc::new(parking_lot::Mutex::new(Vec::new())),
        selected_descriptors: Arc::new(parking_lot::Mutex::new(Vec::new())),
    };
    (cluster, view)
}

#[tokio::test]
async fn cold_persistent_posting_filter_exact_mask_suppresses_metadata_and_forwards_descriptor() {
    let mut docs = Vec::new();
    for idx in 0..24usize {
        let tag = if idx % 4 == 0 {
            "hit"
        } else if idx % 2 == 0 {
            "miss-a"
        } else {
            "miss-b"
        };
        let dist = if tag == "hit" {
            (idx as f32 + 1.0) * 0.1
        } else {
            // Place non-matching rows closer to the query than matching rows to prove
            // prescoring skips them before candidate selection.
            (idx as f32) * 0.001
        };
        let mut meta = BTreeMap::new();
        meta.insert("tag".into(), serde_json::json!(tag));
        meta.insert("shard".into(), serde_json::json!((idx % 3) as i64));
        docs.push(pf_make_doc(
            &format!("doc-{idx:02}"),
            (idx + 1) as u64,
            vec![dist, 0.0],
            meta,
        ));
    }

    let offsets = [0u32, 12];
    let pf_index = pf_encode_index(&docs, &offsets, PostingFilterEncodeOptions::default());
    let expected_descriptor = EnvelopeRangeDescriptor::from_verified_header(
        4096,
        1024,
        [0x11u8; 32],
        Bytes::from_static(b"S3SE-header-bytes-for-test"),
    )
    .expect("valid descriptor");
    let (cluster, view) = pf_build_single_cluster_fixture(
        "cold-exact",
        &docs,
        &offsets,
        vec![Some(expected_descriptor.clone())],
    );

    // Cold cache: budget == 0 guarantees cache_packed_pages == false and compact_rerank_pages.budget == 0.
    let cache = SnapshotCache::new(0, Arc::new(PfDummyFactory), Arc::new(UnitObserver));
    assert!(!cache.cache_packed_pages);
    assert_eq!(cache.compact_rerank_pages.budget, 0);

    let key = pf_test_key("cold-exact", 2, 100);
    let cpu = Arc::new(Semaphore::new(2));
    let ws = SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
        .unwrap();
    let overlay = Arc::new(replay_cache::ReplayOverlay {
        changed: BTreeSet::new(),
        records: Records::new(),
    });
    let filter = s3v_filter::Filter::Eq {
        field: "tag".into(),
        value: serde_json::json!("hit"),
    };
    let query_vec = [0.0_f32, 0.0];
    let req = crate::CentroidQuery {
        vector: &query_vec,
        top_k: 4,
        probes: 1,
        filter: Some(&filter),
    };
    let pf_attachments = [Some(ClusterPostingFilter {
        index: TrackedArc::untracked(pf_index),
        cluster_idx: 0,
    })];

    let (hits, _, _, _) = with_skip_matched_records(true, async {
        search_compact_pages_timed_with_truncation(
            &PfDummyStore,
            &cache,
            cpu,
            &ws,
            &key,
            &view,
            Encoding::Int8,
            &[&cluster],
            &[],
            &[],
            &[],
            &pf_attachments,
            req,
            Some(4),
            overlay,
            None,
        )
        .await
        .unwrap()
    })
    .await;

    let all_records: Records = docs
        .iter()
        .map(|d| (d.document.key.clone(), d.clone()))
        .collect();
    let expected_hits =
        crate::exact_search(&key.schema, &all_records, &query_vec, 4, Some(&filter)).unwrap();
    let got_keys: Vec<&str> = hits.iter().map(|h| h.key.as_str()).collect();
    let exp_keys: Vec<&str> = expected_hits.iter().map(|h| h.key.as_str()).collect();
    assert_eq!(got_keys, exp_keys);

    let metadata_flags = view.selected_include_metadata.lock().clone();
    assert!(!metadata_flags.is_empty());
    assert!(
        metadata_flags.iter().all(|&flag| !flag),
        "exact persistent mask must suppress metadata fetches when skip_matched_records is active"
    );
    let descriptors = view.selected_descriptors.lock().clone();
    assert_eq!(descriptors, vec![Some(expected_descriptor)]);
}

#[tokio::test]
async fn partial_numeric_block_overlap_never_marks_unresolved_proven_and_verifies_metadata() {
    // 280 distinct numeric values exceed max_dict_cardinality (256), forcing NumericBlocks.
    let mut docs = Vec::with_capacity(280);
    for idx in 0..280usize {
        let (score, dist) = if idx == 0 {
            // Non-matching row inside straddling block [0..=100] with closest vector!
            (10.0_f64, 0.0001_f32)
        } else if idx < 64 {
            // Block 0 straddles `score >= 50` (min=10, max=100) => Unresolved (possible=1, proven=0).
            let v = if idx == 1 {
                100.0
            } else {
                50.0 + idx as f64 * 0.5
            };
            (v, 0.05 + idx as f32 * 0.01)
        } else if idx < 128 {
            // Block 1 all Proven (`score >= 200`).
            (200.0 + (idx - 64) as f64, 0.02 + (idx - 64) as f32 * 0.01)
        } else {
            // Blocks 2..4 all Rejected (`score <= -100`), placed very close to prove they are masked out.
            (-500.0 + idx as f64, 0.0002 + idx as f32 * 0.00001)
        };
        let mut meta = BTreeMap::new();
        meta.insert("score".into(), serde_json::json!(score));
        docs.push(pf_make_doc(
            &format!("num-{idx:03}"),
            (idx + 1) as u64,
            vec![dist, 0.0],
            meta,
        ));
    }

    let offsets = [0u32];
    let pf_index = pf_encode_index(
        &docs,
        &offsets,
        PostingFilterEncodeOptions {
            numeric_block_rows: 64,
            ..PostingFilterEncodeOptions::default()
        },
    );
    let filter = s3v_filter::Filter::Gte {
        field: "score".into(),
        value: serde_json::Number::from(50),
    };
    let page_mask = pf_index.evaluate_cluster_page_mask(0, 0, &filter).unwrap();
    assert_eq!(page_mask.row_proof(0), s3v_format::FilterProof::Unresolved);
    assert_eq!(page_mask.row_proof(64), s3v_format::FilterProof::Proven);
    assert_eq!(page_mask.row_proof(128), s3v_format::FilterProof::Rejected);

    // Directly verify score_compact_frame sets CLUSTER_ROW_PROVEN_BIT ONLY on proven rows.
    {
        let center = vec![0.0_f64, 0.0];
        let payload =
            compact_candidates::encode(Encoding::Int8, &center, 2, docs.iter().map(|d| (0u32, d)))
                .unwrap();
        let decoded = compact_candidates::decode_owned(&payload, Encoding::Int8, 2).unwrap();
        let query = [0.0_f32, 0.0];
        let prepared = crate::snapshot::PreparedVectorQuery::new(Metric::Euclidean, 2, &query);
        let changed = BTreeSet::new();
        let ctx = CompactScoreContext {
            metric: Metric::Euclidean,
            vector: &query,
            prevalidated_query_norm: Some(prepared.query_norm()),
            q_rot: None,
            cursor: 500,
            limit: 16,
            top_k: 4,
            overlay_eligible: 0,
            has_changed: false,
            changed: &changed,
            has_filter: true,
            ownership: None,
        };
        let words = page_mask.row_count.div_ceil(64);
        let target = SelectedClusterTarget {
            index: 0,
            member: 0,
            center: ClusterCenter::Shared(Arc::from(center)),
            c_rot: None,
            q_rel_norm_sq: 0.0,
            local: true,
            page_count: 1,
            page_row_offset: Some(0),
            eligible_mask: Some(0..words),
            eligible_mask_rows: page_mask.row_count,
            eligible_mask_ones: page_mask.possible_count(),
            eligible_mask_all_proven: false,
            proven_mask: Some(0..words),
            proven_all_match_rows: None,
            expected_persistent_rows: Some(page_mask.row_count),
        };
        let mut cluster_scratch = s3v_index::compact_candidates::ClusterScoringScratch::default();
        let ws =
            SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let mut candidates = ws.candidates(16).unwrap();
        let mut cutoff = f64::INFINITY;
        let mut truncated = false;
        let mut masked_skipped = 0usize;
        let mut scorer = cluster_scratch
            .prepare(
                Encoding::Int8,
                2,
                target.center.as_deref(),
                ctx.metric,
                ctx.vector,
                ctx.prevalidated_query_norm,
                ctx.q_rot,
                None,
                Some(target.q_rel_norm_sq),
                None,
            )
            .unwrap();
        score_compact_frame(
            &ctx,
            &target,
            &CandidateFrame::from_decoded(&decoded),
            &mut scorer,
            &mut cutoff,
            &mut candidates,
            &mut truncated,
            &mut masked_skipped,
            &page_mask.possible,
            &page_mask.proven,
            false,
        )
        .unwrap();
        let emitted = candidates.into_parts().0.into_vec();
        let row0 = emitted
            .iter()
            .find(|c| c.key.as_str() == "num-000")
            .expect("unresolved row 0 admitted for rerank");
        assert!(
            !row0.proven_filter_match(),
            "unresolved row MUST NOT have CLUSTER_ROW_PROVEN_BIT set"
        );
        let row64 = emitted
            .iter()
            .find(|c| c.key.as_str() == "num-064")
            .expect("proven row 64 admitted");
        assert!(
            row64.proven_filter_match(),
            "proven row MUST have CLUSTER_ROW_PROVEN_BIT set"
        );
        assert!(
            emitted
                .iter()
                .all(|c| !c.key.as_str().starts_with("num-128")),
            "rejected block rows must never enter candidate heap"
        );
    }

    // End-to-end cold search: rerank MUST fetch metadata and reject num-000 (score=10).
    let (cluster, view) =
        pf_build_single_cluster_fixture("partial-num", &docs, &offsets, Vec::new());
    let cache = SnapshotCache::new(0, Arc::new(PfDummyFactory), Arc::new(UnitObserver));
    let key = pf_test_key("partial-num", 2, 500);
    let cpu = Arc::new(Semaphore::new(2));
    let ws = SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
        .unwrap();
    let overlay = Arc::new(replay_cache::ReplayOverlay {
        changed: BTreeSet::new(),
        records: Records::new(),
    });
    let query_vec = [0.0_f32, 0.0];
    let req = crate::CentroidQuery {
        vector: &query_vec,
        top_k: 5,
        probes: 1,
        filter: Some(&filter),
    };
    let pf_attachments = [Some(ClusterPostingFilter {
        index: TrackedArc::untracked(pf_index),
        cluster_idx: 0,
    })];

    let (hits, _, _, _) = with_skip_matched_records(true, async {
        search_compact_pages_timed_with_truncation(
            &PfDummyStore,
            &cache,
            cpu,
            &ws,
            &key,
            &view,
            Encoding::Int8,
            &[&cluster],
            &[],
            &[],
            &[],
            &pf_attachments,
            req,
            Some(16),
            overlay,
            None,
        )
        .await
        .unwrap()
    })
    .await;

    assert!(
        hits.iter().all(|h| h.key != "num-000"),
        "non-matching unresolved candidate must be rejected at rerank"
    );
    let all_records: Records = docs
        .iter()
        .map(|d| (d.document.key.clone(), d.clone()))
        .collect();
    let expected =
        crate::exact_search(&key.schema, &all_records, &query_vec, 5, Some(&filter)).unwrap();
    assert_eq!(
        hits.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
        expected.iter().map(|h| h.key.as_str()).collect::<Vec<_>>()
    );
    let metadata_flags = view.selected_include_metadata.lock().clone();
    assert!(
        metadata_flags.iter().any(|&flag| flag),
        "unresolved candidates must require include_metadata=true at rerank"
    );
}

#[tokio::test]
async fn broad_filter_all_proven_without_filter_hints_suppresses_metadata_reads() {
    let mut docs = Vec::new();
    for idx in 0..16usize {
        let mut meta = BTreeMap::new();
        meta.insert("shard".into(), serde_json::json!((idx % 4) as i64));
        docs.push(pf_make_doc(
            &format!("broad-{idx:02}"),
            (idx + 1) as u64,
            vec![(idx as f32 + 1.0) * 0.1, 0.0],
            meta,
        ));
    }
    let offsets = [0u32];
    let pf_index = pf_encode_index(&docs, &offsets, PostingFilterEncodeOptions::default());
    let (cluster, view) =
        pf_build_single_cluster_fixture("broad-proven", &docs, &offsets, Vec::new());
    assert!(cluster.filter_hints.is_none());

    let cache = SnapshotCache::new(0, Arc::new(PfDummyFactory), Arc::new(UnitObserver));
    let key = pf_test_key("broad-proven", 2, 100);
    let cpu = Arc::new(Semaphore::new(2));
    let ws = SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
        .unwrap();
    let overlay = Arc::new(replay_cache::ReplayOverlay {
        changed: BTreeSet::new(),
        records: Records::new(),
    });
    let filter = s3v_filter::Filter::Gte {
        field: "shard".into(),
        value: serde_json::Number::from(0),
    };
    let query_vec = [0.0_f32, 0.0];
    let req = crate::CentroidQuery {
        vector: &query_vec,
        top_k: 4,
        probes: 1,
        filter: Some(&filter),
    };
    let pf_attachments = [Some(ClusterPostingFilter {
        index: TrackedArc::untracked(pf_index),
        cluster_idx: 0,
    })];

    let (hits, _, _, _) = with_skip_matched_records(true, async {
        search_compact_pages_timed_with_truncation(
            &PfDummyStore,
            &cache,
            cpu,
            &ws,
            &key,
            &view,
            Encoding::Int8,
            &[&cluster],
            &[],
            &[],
            &[],
            &pf_attachments,
            req,
            Some(4),
            overlay,
            None,
        )
        .await
        .unwrap()
    })
    .await;

    assert_eq!(
        hits.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
        vec!["broad-00", "broad-01", "broad-02", "broad-03"]
    );
    let metadata_flags = view.selected_include_metadata.lock().clone();
    assert!(!metadata_flags.is_empty());
    assert!(
        metadata_flags.iter().all(|&flag| !flag),
        "all-proven persistent index must suppress metadata fetches even with filter_hints == None"
    );
}

#[tokio::test]
async fn wal_overlay_deletes_upserts_and_all_rejected_base_skips_posting_fetches() {
    let mut docs = Vec::new();
    for idx in 0..8usize {
        let tag = if idx < 4 { "keep" } else { "drop" };
        let mut meta = BTreeMap::new();
        meta.insert("tag".into(), serde_json::json!(tag));
        docs.push(pf_make_doc(
            &format!("ov-{idx:02}"),
            (idx + 1) as u64,
            vec![(idx as f32 + 1.0) * 0.1, 0.0],
            meta,
        ));
    }
    let offsets = [0u32];
    let pf_index = pf_encode_index(&docs, &offsets, PostingFilterEncodeOptions::default());
    let (cluster, view) =
        pf_build_single_cluster_fixture("overlay-exact", &docs, &offsets, Vec::new());

    let cache = SnapshotCache::new(0, Arc::new(PfDummyFactory), Arc::new(UnitObserver));
    let key = pf_test_key("overlay-exact", 2, 100);
    let cpu = Arc::new(Semaphore::new(2));
    let ws = SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
        .unwrap();
    let pf_attachments = [Some(ClusterPostingFilter {
        index: TrackedArc::untracked(pf_index),
        cluster_idx: 0,
    })];

    // Case 1: delete matching row ov-00, demote matching ov-01 -> "drop", promote non-matching ov-05 -> "keep".
    let mut changed = BTreeSet::new();
    changed.insert("ov-00".to_owned());
    changed.insert("ov-01".to_owned());
    changed.insert("ov-05".to_owned());
    let mut records = Records::new();
    records.insert(
        "ov-01".into(),
        pf_make_doc(
            "ov-01",
            201,
            vec![0.02, 0.0],
            BTreeMap::from([("tag".into(), serde_json::json!("drop"))]),
        ),
    );
    records.insert(
        "ov-05".into(),
        pf_make_doc(
            "ov-05",
            202,
            vec![0.01, 0.0],
            BTreeMap::from([("tag".into(), serde_json::json!("keep"))]),
        ),
    );
    let overlay = Arc::new(replay_cache::ReplayOverlay { changed, records });
    let filter_keep = s3v_filter::Filter::Eq {
        field: "tag".into(),
        value: serde_json::json!("keep"),
    };
    let query_vec = [0.0_f32, 0.0];
    let (hits, _, _, _) = search_compact_pages_timed_with_truncation(
        &PfDummyStore,
        &cache,
        Arc::clone(&cpu),
        &ws,
        &key,
        &view,
        Encoding::Int8,
        &[&cluster],
        &[],
        &[],
        &[],
        &pf_attachments,
        crate::CentroidQuery {
            vector: &query_vec,
            top_k: 4,
            probes: 1,
            filter: Some(&filter_keep),
        },
        Some(8),
        overlay,
        None,
    )
    .await
    .unwrap();
    assert_eq!(
        hits.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
        vec!["ov-05", "ov-02", "ov-03"]
    );

    // Case 2: filter matches 0 base rows ("wal-only") + 1 matching overlay record.
    // Base posting page MUST NOT be fetched at all!
    view.candidate_reads.store(0, Ordering::SeqCst);
    let overlay_only = Arc::new(replay_cache::ReplayOverlay {
        changed: BTreeSet::from(["wal-new".to_owned()]),
        records: BTreeMap::from([(
            "wal-new".into(),
            pf_make_doc(
                "wal-new",
                300,
                vec![0.05, 0.0],
                BTreeMap::from([("tag".into(), serde_json::json!("wal-only"))]),
            ),
        )]),
    });
    let filter_wal_only = s3v_filter::Filter::Eq {
        field: "tag".into(),
        value: serde_json::json!("wal-only"),
    };
    let (hits_wal, _, _, _) = search_compact_pages_timed_with_truncation(
        &PfDummyStore,
        &cache,
        cpu,
        &ws,
        &key,
        &view,
        Encoding::Int8,
        &[&cluster],
        &[],
        &[],
        &[],
        &pf_attachments,
        crate::CentroidQuery {
            vector: &query_vec,
            top_k: 4,
            probes: 1,
            filter: Some(&filter_wal_only),
        },
        Some(8),
        overlay_only,
        None,
    )
    .await
    .unwrap();
    assert_eq!(
        hits_wal.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
        vec!["wal-new"]
    );
    assert_eq!(
        view.candidate_reads.load(Ordering::SeqCst),
        0,
        "all-rejected base posting page must be skipped without fetching"
    );
}

#[tokio::test]
async fn corrupt_or_misaligned_posting_filter_index_fails_closed() {
    let mut docs = Vec::new();
    for idx in 0..10usize {
        let mut meta = BTreeMap::new();
        meta.insert("tag".into(), serde_json::json!("ok"));
        docs.push(pf_make_doc(
            &format!("corrupt-{idx:02}"),
            (idx + 1) as u64,
            vec![(idx as f32 + 1.0) * 0.1, 0.0],
            meta,
        ));
    }
    let offsets = [0u32];
    let (cluster, view) =
        pf_build_single_cluster_fixture("corrupt-pf", &docs, &offsets, Vec::new());

    let cache = SnapshotCache::new(0, Arc::new(PfDummyFactory), Arc::new(UnitObserver));
    let key = pf_test_key("corrupt-pf", 2, 100);
    let cpu = Arc::new(Semaphore::new(2));
    let ws = SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
        .unwrap();
    let overlay = Arc::new(replay_cache::ReplayOverlay {
        changed: BTreeSet::new(),
        records: Records::new(),
    });
    let filter = s3v_filter::Filter::Eq {
        field: "tag".into(),
        value: serde_json::json!("ok"),
    };
    let query_vec = [0.0_f32, 0.0];
    let req = crate::CentroidQuery {
        vector: &query_vec,
        top_k: 4,
        probes: 1,
        filter: Some(&filter),
    };

    // Case A: row count mismatch (index built for 6 rows, actual posting page has 10 rows).
    let short_index = pf_encode_index(&docs[..6], &[0u32], PostingFilterEncodeOptions::default());
    let err_rows = search_compact_pages_timed_with_truncation(
        &PfDummyStore,
        &cache,
        Arc::clone(&cpu),
        &ws,
        &key,
        &view,
        Encoding::Int8,
        &[&cluster],
        &[],
        &[],
        &[],
        &[Some(ClusterPostingFilter {
            index: TrackedArc::untracked(Arc::clone(&short_index)),
            cluster_idx: 0,
        })],
        req,
        Some(4),
        Arc::clone(&overlay),
        None,
    )
    .await;
    assert!(
        matches!(err_rows, Err(Error::Corrupt(_))),
        "row count mismatch must fail closed with Error::Corrupt, got {err_rows:?}"
    );

    // Case B: page count mismatch (index has 2 pages, cluster has 1 page).
    let two_page_index = pf_encode_index(&docs, &[0u32, 5], PostingFilterEncodeOptions::default());
    let err_pages = search_compact_pages_timed_with_truncation(
        &PfDummyStore,
        &cache,
        Arc::clone(&cpu),
        &ws,
        &key,
        &view,
        Encoding::Int8,
        &[&cluster],
        &[],
        &[],
        &[],
        &[Some(ClusterPostingFilter {
            index: TrackedArc::untracked(two_page_index),
            cluster_idx: 0,
        })],
        req,
        Some(4),
        Arc::clone(&overlay),
        None,
    )
    .await;
    assert!(
        matches!(err_pages, Err(Error::Corrupt(_))),
        "page count mismatch must fail closed with Error::Corrupt, got {err_pages:?}"
    );

    // Case C: out-of-bounds cluster_idx.
    let err_bounds = search_compact_pages_timed_with_truncation(
        &PfDummyStore,
        &cache,
        cpu,
        &ws,
        &key,
        &view,
        Encoding::Int8,
        &[&cluster],
        &[],
        &[],
        &[],
        &[Some(ClusterPostingFilter {
            index: TrackedArc::untracked(short_index),
            cluster_idx: 7,
        })],
        req,
        Some(4),
        overlay,
        None,
    )
    .await;
    assert!(
        matches!(err_bounds, Err(Error::Corrupt(_))),
        "out-of-bounds cluster_idx must fail closed with Error::Corrupt, got {err_bounds:?}"
    );
}

#[tokio::test]
async fn persistent_page_masks_enforce_compact_workspace_budget() {
    let rejected_pages = 16usize;
    let retained_pages = 64usize;
    let total_pages = rejected_pages + retained_pages;
    let rows_per_page = 256usize;
    let total_rows = total_pages * rows_per_page;

    let mut docs = Vec::with_capacity(total_rows);
    let mut offsets = Vec::with_capacity(total_pages);
    for page_idx in 0..total_pages {
        offsets.push((page_idx * rows_per_page) as u32);
        for local_row in 0..rows_per_page {
            let global_idx = page_idx * rows_per_page + local_row;
            let is_hit = page_idx >= rejected_pages && local_row % 64 == 0;
            let tag = if is_hit { "hit" } else { "miss" };
            let dist = if is_hit {
                1.0 + (global_idx as f32) * 0.001
            } else {
                0.01 + (global_idx as f32) * 0.00001
            };
            let mut meta = BTreeMap::new();
            meta.insert("tag".into(), serde_json::json!(tag));
            docs.push(pf_make_doc(
                &format!("budget-{global_idx:05}"),
                (global_idx + 1) as u64,
                vec![dist, 0.0],
                meta,
            ));
        }
    }

    let pf_index = pf_encode_index(&docs, &offsets, PostingFilterEncodeOptions::default());
    let (cluster, view) =
        pf_build_single_cluster_fixture("mask-budget", &docs, &offsets, Vec::new());

    let cache = SnapshotCache::new(0, Arc::new(PfDummyFactory), Arc::new(UnitObserver));
    let key = pf_test_key("mask-budget", 2, (total_rows + 100) as u64);
    let cpu = Arc::new(Semaphore::new(2));
    let overlay = Arc::new(replay_cache::ReplayOverlay {
        changed: BTreeSet::new(),
        records: Records::new(),
    });
    let filter = s3v_filter::Filter::Eq {
        field: "tag".into(),
        value: serde_json::json!("hit"),
    };
    let query_vec = [0.0_f32, 0.0];
    let limit = 4usize;
    let pf_attachments = [Some(ClusterPostingFilter {
        index: TrackedArc::untracked(pf_index),
        cluster_idx: 0,
    })];

    let candidate_bytes = compact_workspace::candidate_charge(limit).unwrap();
    let selected_bytes =
        compact_workspace::selected_record_charge_with_payload(limit, 2, false, false).unwrap();
    let rerank_page_bytes = compact_workspace::page_charge(
        s3v_format::checkpoint::PackedRecordsStats {
            record_count: limit,
            header_bytes: 64,
        },
        2,
        compact_workspace::CompactPageKind::LocalRerank,
    )
    .unwrap();
    let normal_peak = candidate_bytes + selected_bytes + rerank_page_bytes;
    let per_page_mask_bytes = persistent_page_mask_charge(rows_per_page).unwrap();
    let retained_masks_bytes = retained_pages * per_page_mask_bytes;
    let total_all_pages_bytes = total_pages * per_page_mask_bytes;

    // Deliberately tight budget: fits normal overhead plus a small fraction of masks,
    // but cannot fit all retained persistent page masks simultaneously.
    let tight_budget = normal_peak + per_page_mask_bytes * 8;
    assert!(
        tight_budget < candidate_bytes + retained_masks_bytes,
        "tight budget ({tight_budget}) must be smaller than candidate + retained masks ({})",
        candidate_bytes + retained_masks_bytes
    );

    // Verify the tight budget comfortably accommodates normal execution without persistent masks.
    let baseline_observer = Arc::new(PfPeakWorkspaceObserver::default());
    let baseline_ws =
        SharedCompactWorkspaceBudget::with_capacity(tight_budget, baseline_observer.clone())
            .unwrap();
    let unfiltered_req = crate::CentroidQuery {
        vector: &query_vec,
        top_k: limit,
        probes: 1,
        filter: None,
    };
    let (baseline_hits, _, _, _) = with_skip_matched_records(true, async {
        search_compact_pages_timed_with_truncation(
            &PfDummyStore,
            &cache,
            Arc::clone(&cpu),
            &baseline_ws,
            &key,
            &view,
            Encoding::Int8,
            &[&cluster],
            &[],
            &[],
            &[],
            &[],
            unfiltered_req,
            Some(limit),
            Arc::clone(&overlay),
            None,
        )
        .await
        .unwrap()
    })
    .await;
    assert_eq!(baseline_hits.len(), limit);
    assert_eq!(baseline_ws.reserved_bytes(), 0);
    assert_eq!(baseline_observer.current_reserved(), 0);

    // 1. With persistent masks under the tight budget, admission must fail cleanly with Error::Capacity.
    view.candidate_reads.store(0, Ordering::SeqCst);
    let tight_observer = Arc::new(PfPeakWorkspaceObserver::default());
    let tight_ws =
        SharedCompactWorkspaceBudget::with_capacity(tight_budget, tight_observer.clone()).unwrap();
    let filtered_req = crate::CentroidQuery {
        vector: &query_vec,
        top_k: limit,
        probes: 1,
        filter: Some(&filter),
    };
    let err = with_skip_matched_records(true, async {
        search_compact_pages_timed_with_truncation(
            &PfDummyStore,
            &cache,
            Arc::clone(&cpu),
            &tight_ws,
            &key,
            &view,
            Encoding::Int8,
            &[&cluster],
            &[],
            &[],
            &[],
            &pf_attachments,
            filtered_req,
            Some(limit),
            Arc::clone(&overlay),
            None,
        )
        .await
    })
    .await;
    assert!(
        matches!(err, Err(Error::Capacity(_))),
        "insufficient workspace budget for persistent page masks must fail with Error::Capacity, got {err:?}"
    );
    assert_eq!(
        view.candidate_reads.load(Ordering::SeqCst),
        0,
        "capacity failure during mask admission must happen before fetching candidate pages"
    );
    assert!(
        tight_observer.rejected() >= 1,
        "workspace observer must record rejected admission"
    );
    assert!(
        tight_observer.peak_reserved() <= tight_budget,
        "peak reserved {} exceeded tight budget {}",
        tight_observer.peak_reserved(),
        tight_budget
    );
    assert_eq!(tight_ws.reserved_bytes(), 0);
    assert_eq!(tight_observer.current_reserved(), 0);

    // 2. With sufficient budget for retained masks (strictly smaller than charging all-rejected
    //    pages cumulatively), the query succeeds, stays within budget, returns exact results,
    //    and releases all workspace permits on completion.
    let sufficient_budget = (candidate_bytes + retained_masks_bytes).max(normal_peak);
    assert!(
        sufficient_budget < candidate_bytes + total_all_pages_bytes,
        "sufficient budget ({sufficient_budget}) should prove rejected pages release reservations immediately (< {})",
        candidate_bytes + total_all_pages_bytes
    );
    view.candidate_reads.store(0, Ordering::SeqCst);
    let sufficient_observer = Arc::new(PfPeakWorkspaceObserver::default());
    let sufficient_ws =
        SharedCompactWorkspaceBudget::with_capacity(sufficient_budget, sufficient_observer.clone())
            .unwrap();
    let (hits, _, _, _) = with_skip_matched_records(true, async {
        search_compact_pages_timed_with_truncation(
            &PfDummyStore,
            &cache,
            cpu,
            &sufficient_ws,
            &key,
            &view,
            Encoding::Int8,
            &[&cluster],
            &[],
            &[],
            &[],
            &pf_attachments,
            filtered_req,
            Some(limit),
            overlay,
            None,
        )
        .await
        .unwrap()
    })
    .await;

    let all_records: Records = docs
        .iter()
        .map(|d| (d.document.key.clone(), d.clone()))
        .collect();
    let expected_hits =
        crate::exact_search(&key.schema, &all_records, &query_vec, limit, Some(&filter)).unwrap();
    assert_eq!(
        hits.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
        expected_hits
            .iter()
            .map(|h| h.key.as_str())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        view.candidate_reads.load(Ordering::SeqCst),
        retained_pages,
        "all-rejected pages must be skipped while retained pages are fetched"
    );
    assert_eq!(sufficient_observer.rejected(), 0);
    assert!(
        sufficient_observer.peak_reserved() >= candidate_bytes + retained_masks_bytes,
        "peak reserved {} must reflect retained persistent page masks (>= {})",
        sufficient_observer.peak_reserved(),
        candidate_bytes + retained_masks_bytes
    );
    assert!(
        sufficient_observer.peak_reserved() <= sufficient_budget,
        "peak reserved {} exceeded configured budget {}",
        sufficient_observer.peak_reserved(),
        sufficient_budget
    );
    assert_eq!(sufficient_ws.reserved_bytes(), 0);
    assert_eq!(sufficient_observer.current_reserved(), 0);
}
