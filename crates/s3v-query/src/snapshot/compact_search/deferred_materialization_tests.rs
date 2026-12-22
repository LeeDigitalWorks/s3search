use super::*;
use crate::SearchHit;
use crate::snapshot::{
    CandidateFrame, CanonicalPageIdentity, CompactPageRecords, ProtectedCandidateBatch,
    ProtectedCheckpointFactory, SharedDecodedCentroidPageBudget, UnitObserver,
    WinnerMetadataRequest, with_skip_matched_records,
};
use s3v_filter::Filter;
use s3v_format::{
    ColumnarRerankPageMeta, ColumnarRowMetadata, PostingFilterClusterInput,
    PostingFilterEncodeOptions, PostingFilterIndex, VectorStoragePrecision,
    decode_posting_filter_index, encode_posting_filter_index,
};
use s3v_index::{Encoding, centroid_blocks::Cluster, compact_candidates};
use s3v_proto::{Document, FORMAT_VERSION, ManifestRef, Metric, ObjectRef, VersionedDocument};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

struct DeferredDummyStore;

#[async_trait::async_trait]
impl SnapshotRead for DeferredDummyStore {
    async fn get(&self, _: &ObjectRef) -> Result<bytes::Bytes> {
        Err(Error::Dependency("unexpected raw store GET".into()))
    }
}

struct DeferredDummyFactory;

#[async_trait::async_trait]
impl ProtectedCheckpointFactory for DeferredDummyFactory {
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

struct DeferredBatch {
    page: compact_candidates::OwnedPage,
}

impl ProtectedCandidateBatch for DeferredBatch {
    fn frames(&self, member: usize) -> Result<Vec<(usize, CandidateFrame<'_>)>> {
        Ok(vec![(member, CandidateFrame::from_decoded(&self.page))])
    }

    fn resident_bytes_estimate(&self) -> usize {
        1024
    }
}

#[derive(Clone)]
struct RecordedMixedStageA {
    keys: Vec<String>,
    per_row_metadata: Option<Vec<bool>>,
    include_metadata: bool,
}

type RecordedStageBRows = (String, Vec<(String, u64, u32)>);

struct DeferredColumnarSpyView {
    cluster: Cluster,
    batch: Arc<dyn ProtectedCandidateBatch>,
    docs: Vec<VersionedDocument>,
    stage_a_requests: Mutex<Vec<RecordedMixedStageA>>,
    stage_b_requests: Mutex<Vec<RecordedStageBRows>>,
    full_reads: AtomicUsize,
    fail_stage_a: AtomicBool,
    stage_a_gate: Mutex<
        Option<(
            tokio::sync::oneshot::Sender<()>,
            tokio::sync::oneshot::Receiver<()>,
        )>,
    >,
    verified_row_overrides: Mutex<BTreeMap<String, u32>>,
}

#[async_trait::async_trait]
impl ProtectedCheckpointView for DeferredColumnarSpyView {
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
            bytes: self.cluster.rerank_pages[0].bytes,
            summary: None,
        }
    }
    fn clusters(&self) -> Option<&[Cluster]> {
        Some(std::slice::from_ref(&self.cluster))
    }
    fn compact_encoding(&self) -> Option<Encoding> {
        Some(Encoding::Int8)
    }
    fn rerank_page_prefers_selective(&self, _: &ObjectRef) -> bool {
        true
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
        self.full_reads.fetch_add(1, Ordering::SeqCst);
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
        _: &SharedCompactWorkspaceBudget,
    ) -> Result<CompactPageRecords> {
        unreachable!()
    }
    async fn read_selected_rerank_page_with_workspace(
        &self,
        store: SnapshotReadRef<'_>,
        reference: &ObjectRef,
        request: SelectedRerankRequest<'_>,
        workspace: &SharedCompactWorkspaceBudget,
    ) -> Result<CompactPageRecords> {
        self.read_selected_rerank_page_mixed_with_workspace(store, reference, request, workspace)
            .await
    }
    async fn read_selected_rerank_page_mixed_with_workspace(
        &self,
        _: SnapshotReadRef<'_>,
        _: &ObjectRef,
        request: SelectedRerankRequest<'_>,
        workspace: &SharedCompactWorkspaceBudget,
    ) -> Result<CompactPageRecords> {
        let gate = self.stage_a_gate.lock().unwrap().take();
        if let Some((started, resume)) = gate {
            let _ = started.send(());
            let _ = resume.await;
        }
        if self.fail_stage_a.load(Ordering::SeqCst) {
            return Err(Error::Dependency("injected selective read failure".into()));
        }
        self.stage_a_requests
            .lock()
            .unwrap()
            .push(RecordedMixedStageA {
                keys: request.selected.iter().map(|s| s.key.to_owned()).collect(),
                per_row_metadata: request.per_row_metadata.map(<[bool]>::to_vec),
                include_metadata: request.include_metadata,
            });
        let dim = self.docs[0].document.vector.len();
        let mut map = Records::new();
        let mut verified_rows = BTreeMap::new();
        let overrides = self.verified_row_overrides.lock().unwrap().clone();
        for (idx, sel) in request.selected.iter().enumerate() {
            let (pos, doc_ref) = self
                .docs
                .iter()
                .enumerate()
                .find(|(_, d)| d.document.key == sel.key && d.sequence == sel.sequence)
                .expect("selected candidate exists");
            let mut doc = doc_ref.clone();
            let need_meta = request
                .per_row_metadata
                .map_or(request.include_metadata, |flags| flags[idx]);
            if !need_meta {
                doc.document.metadata.clear();
                doc.document.text = None;
            }
            if let Some(meta) = request.columnar_meta {
                let row_in_page = overrides
                    .get(&doc.document.key)
                    .copied()
                    .unwrap_or_else(|| meta.first_cluster_row + pos as u32);
                verified_rows.insert(doc.document.key.clone(), row_in_page);
            }
            map.insert(doc.document.key.clone(), doc);
        }
        let res = workspace.retain_page_records(
            s3v_format::checkpoint::PackedRecordsStats {
                record_count: map.len(),
                header_bytes: 64,
            },
            dim,
            compact_workspace::CompactPageKind::LocalRerank,
        )?;
        Ok(CompactPageRecords::new(map, res).with_verified_rows(verified_rows))
    }
    async fn read_winner_metadata_with_workspace(
        &self,
        _: SnapshotReadRef<'_>,
        request: WinnerMetadataRequest<'_>,
        _: &SharedCompactWorkspaceBudget,
    ) -> Result<Vec<ColumnarRowMetadata>> {
        let rows: Vec<(String, u64, u32)> = request
            .rows
            .iter()
            .map(|r| (r.key.to_owned(), r.expected_sequence, r.row_in_page))
            .collect();
        self.stage_b_requests
            .lock()
            .unwrap()
            .push((request.reference.key.clone(), rows));
        let mut out = Vec::with_capacity(request.rows.len());
        for row in request.rows {
            let doc = self
                .docs
                .iter()
                .find(|d| d.document.key == row.key && d.sequence == row.expected_sequence)
                .expect("winner doc exists");
            out.push(ColumnarRowMetadata {
                text: doc.document.text.clone(),
                metadata: doc.document.metadata.clone(),
            });
        }
        Ok(out)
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

fn make_mixed_fixture(
    dim: usize,
    encoded_rerank_bytes: u64,
    meta_blob_len: u64,
) -> (
    CheckpointKey,
    Cluster,
    Vec<VersionedDocument>,
    Arc<PostingFilterIndex>,
    Arc<DeferredColumnarSpyView>,
) {
    // 4 docs on one page:
    // - d0 (proven match, closest): x=0.1
    // - d1 (unresolved match, 2nd closest): x=0.2
    // - d2 (proven match, 3rd closest - loses top_k=2): x=0.4
    // - d3 (unresolved non-match): x=0.05 (filtered out in Stage A!)
    let make_doc = |k: &str, x: f32, tag: &str, tier: &str, seq: u64| {
        let mut vector = vec![0.0_f32; dim];
        vector[0] = x;
        VersionedDocument {
            sequence: seq,
            document: Document {
                key: k.to_owned(),
                vector,
                metadata: BTreeMap::from([
                    ("tag".into(), serde_json::json!(tag)),
                    ("tier".into(), serde_json::json!(tier)),
                ]),
                text: Some(format!("body-{k}")),
            },
        }
    };
    let docs = vec![
        make_doc("d0", 0.1, "keep", "gold", 1),
        make_doc("d1", 0.2, "keep", "silver", 2),
        make_doc("d2", 0.4, "keep", "gold", 3),
        make_doc("d3", 0.05, "drop", "silver", 4),
    ];
    let center = vec![0.0_f64; dim];
    let payload =
        compact_candidates::encode(Encoding::Int8, &center, dim, docs.iter().map(|d| (0u32, d)))
            .unwrap();
    let owned = compact_candidates::decode_owned(&payload, Encoding::Int8, dim).unwrap();
    let row_count = docs.len() as u32;
    let meta = ColumnarRerankPageMeta {
        row_count,
        first_cluster_row: 0,
        precision: VectorStoragePrecision::F32,
        sequences_offset: 64,
        vectors_offset: 64 + u64::from(row_count) * 8,
        metadata_offsets_offset: 64 + u64::from(row_count) * (8 + (dim as u64) * 4),
        metadata_blob_offset: 64
            + u64::from(row_count) * (8 + (dim as u64) * 4)
            + (u64::from(row_count) + 1) * 4,
        metadata_blob_len: meta_blob_len,
        total_plaintext_bytes: 64
            + u64::from(row_count) * (8 + (dim as u64) * 4)
            + (u64::from(row_count) + 1) * 4
            + meta_blob_len,
    };
    let cluster = Cluster {
        center,
        pages: vec![ObjectRef {
            key: "cand-mixed".into(),
            sha256: "1".repeat(64),
            bytes: 512,
        }],
        encoding: Some(Encoding::Int8),
        rerank_pages: vec![ObjectRef {
            key: "rerank-mixed".into(),
            sha256: "2".repeat(64),
            bytes: encoded_rerank_bytes,
        }],
        filter_terms: None,
        filter_hints: None,
        colocated_rerank: false,
        columnar_rerank_meta: vec![meta],
        posting_row_offsets: vec![0],
        rerank_range_descriptors: Vec::new(),
    };
    let id = IndexId {
        tenant: "t-def".into(),
        index: "i-def".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: dim,
        metric: Metric::Euclidean,
    };
    let key = CheckpointKey::new(
        id.clone(),
        schema.clone(),
        ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 1,
            indexed_through: 10,
            object: ObjectRef {
                key: "manifest-def".into(),
                sha256: "3".repeat(64),
                bytes: 128,
            },
        },
    );
    // Posting filter proves `tier == "gold"` on d0 and d2, leaves d1/d3 unresolved.
    let pf_docs = vec![
        VersionedDocument {
            sequence: 1,
            document: Document {
                key: "d0".into(),
                vector: docs[0].document.vector.clone(),
                metadata: BTreeMap::from([("tier".into(), serde_json::json!("gold"))]),
                text: None,
            },
        },
        VersionedDocument {
            sequence: 2,
            document: Document {
                key: "d1".into(),
                vector: docs[1].document.vector.clone(),
                metadata: BTreeMap::from([("tier".into(), serde_json::json!("other"))]),
                text: None,
            },
        },
        VersionedDocument {
            sequence: 3,
            document: Document {
                key: "d2".into(),
                vector: docs[2].document.vector.clone(),
                metadata: BTreeMap::from([("tier".into(), serde_json::json!("gold"))]),
                text: None,
            },
        },
        VersionedDocument {
            sequence: 4,
            document: Document {
                key: "d3".into(),
                vector: docs[3].document.vector.clone(),
                metadata: BTreeMap::from([("tier".into(), serde_json::json!("other"))]),
                text: None,
            },
        },
    ];
    let digest = [0x42u8; 32];
    let encoded_pf = encode_posting_filter_index(
        0,
        10,
        digest,
        &[PostingFilterClusterInput {
            rows: &pf_docs,
            posting_row_offsets: &[0],
        }],
        PostingFilterEncodeOptions::default(),
    )
    .unwrap()
    .unwrap();
    let pf = Arc::new(decode_posting_filter_index(encoded_pf, 0, 10, digest).unwrap());
    let view = Arc::new(DeferredColumnarSpyView {
        cluster: cluster.clone(),
        batch: Arc::new(DeferredBatch { page: owned }),
        docs: docs.clone(),
        stage_a_requests: Mutex::new(Vec::new()),
        stage_b_requests: Mutex::new(Vec::new()),
        full_reads: AtomicUsize::new(0),
        fail_stage_a: AtomicBool::new(false),
        stage_a_gate: Mutex::new(None),
        verified_row_overrides: Mutex::new(BTreeMap::new()),
    });
    (key, cluster, docs, pf, view)
}

#[tokio::test]
async fn deferred_mixed_proven_and_unresolved_skips_stage_a_metadata_and_materializes_winners_only()
{
    let (key, cluster, docs, pf, view) = make_mixed_fixture(4, 128 * 1024, 256);
    let cache = SnapshotCache::new(
        8 * 1024 * 1024,
        Arc::new(DeferredDummyFactory),
        Arc::new(UnitObserver),
    );
    let ws = SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
        .unwrap();
    let cpu = Arc::new(Semaphore::new(2));
    let overlay = Arc::new(replay_cache::ReplayOverlay {
        changed: BTreeSet::new(),
        records: Records::new(),
    });
    let pf_attach = vec![Some(ClusterPostingFilter {
        index: TrackedArc::untracked(pf),
        cluster_idx: 0,
    })];
    // Compound OR filter: `tier == "gold"` is proven for d0 & d2, while `tag == "keep"` is
    // unresolved on d1 & d3 -> mixed proven + unresolved rows on the same page!
    let filter = Filter::Or {
        filters: vec![
            Filter::Eq {
                field: "tier".into(),
                value: serde_json::json!("gold"),
            },
            Filter::Eq {
                field: "tag".into(),
                value: serde_json::json!("keep"),
            },
        ],
    };
    let qvec = [0.0_f32; 4];
    let request = crate::CentroidQuery {
        vector: &qvec,
        top_k: 2,
        probes: 1,
        filter: Some(&filter),
    };

    // 1. Materialized compatibility mode runs Stage A (mixed per-row metadata) + Stage B
    //    only for the proven top_k winner `d0` (`d1` already has full doc from Stage A,
    //    `d2` lost top_k=2, `d3` was rejected by filter in Stage A).
    let (hits, records, _, _) = search_compact_pages_timed_with_truncation(
        &DeferredDummyStore,
        &cache,
        cpu.clone(),
        &ws,
        &key,
        view.as_ref(),
        Encoding::Int8,
        &[&cluster],
        &[],
        &[],
        &[],
        &pf_attach,
        request,
        Some(4),
        Arc::clone(&overlay),
        None,
    )
    .await
    .unwrap();
    assert_eq!(
        hits.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
        vec!["d0", "d1"]
    );
    assert_eq!(records.len(), 2);
    assert_eq!(records["d0"], docs[0]);
    assert_eq!(records["d1"], docs[1]);
    assert_eq!(ws.reserved_bytes(), 0);

    {
        let stage_a = view.stage_a_requests.lock().unwrap();
        assert_eq!(stage_a.len(), 1);
        assert!(stage_a[0].include_metadata);
        let flags = stage_a[0].per_row_metadata.as_ref().unwrap();
        let flag_by_key: BTreeMap<&str, bool> = stage_a[0]
            .keys
            .iter()
            .zip(flags.iter())
            .map(|(k, &f)| (k.as_str(), f))
            .collect();
        assert!(
            !flag_by_key["d0"],
            "proven row d0 must skip Stage A metadata"
        );
        assert!(
            !flag_by_key["d2"],
            "proven row d2 must skip Stage A metadata"
        );
        assert!(
            flag_by_key["d1"],
            "unresolved row d1 must fetch Stage A metadata"
        );
        assert!(
            flag_by_key["d3"],
            "unresolved row d3 must fetch Stage A metadata"
        );

        let stage_b = view.stage_b_requests.lock().unwrap();
        assert_eq!(stage_b.len(), 1);
        assert_eq!(stage_b[0].0, "rerank-mixed");
        assert_eq!(
            stage_b[0].1,
            vec![("d0".to_owned(), 1, 0)],
            "Stage B must only read metadata for winning proven row d0"
        );
    }

    // 2. skip_matched_records = true fast path: ZERO Stage B calls, empty Records, exact hits.
    view.stage_a_requests.lock().unwrap().clear();
    view.stage_b_requests.lock().unwrap().clear();
    let (fast_hits, fast_records, _, _) = with_skip_matched_records(true, async {
        search_compact_pages_timed_with_truncation(
            &DeferredDummyStore,
            &cache,
            cpu.clone(),
            &ws,
            &key,
            view.as_ref(),
            Encoding::Int8,
            &[&cluster],
            &[],
            &[],
            &[],
            &pf_attach,
            request,
            Some(4),
            Arc::clone(&overlay),
            None,
        )
        .await
        .unwrap()
    })
    .await;
    assert_eq!(fast_hits, hits);
    assert!(fast_records.is_empty());
    assert!(view.stage_b_requests.lock().unwrap().is_empty());
    assert_eq!(ws.reserved_bytes(), 0);

    let deferred_fast = with_skip_matched_records(true, async {
        search_compact_pages_deferred(
            &DeferredDummyStore,
            &cache,
            cpu,
            &ws,
            &key,
            view.as_ref(),
            Encoding::Int8,
            &[&cluster],
            &[],
            &[],
            &[],
            &pf_attach,
            request,
            Some(4),
            overlay,
            None,
        )
        .await
        .unwrap()
    })
    .await;
    assert!(matches!(deferred_fast, SearchOutput::HitsOnly(ref h) if *h == hits));
    assert!(view.stage_b_requests.lock().unwrap().is_empty());
}

#[tokio::test]
async fn deferred_overlay_deleted_and_updated_keys_keep_ready_precedence() {
    let (key, cluster, _docs, pf, view) = make_mixed_fixture(4, 128 * 1024, 256);
    let cache = SnapshotCache::new(
        8 * 1024 * 1024,
        Arc::new(DeferredDummyFactory),
        Arc::new(UnitObserver),
    );
    let ws = SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
        .unwrap();
    let cpu = Arc::new(Semaphore::new(2));
    let pf_attach = vec![Some(ClusterPostingFilter {
        index: TrackedArc::untracked(pf),
        cluster_idx: 0,
    })];

    // Delete `d1` and `d3` and overwrite `d0` in WAL overlay with a fresher sequence & closer vector.
    let updated_d0 = VersionedDocument {
        sequence: 15,
        document: Document {
            key: "d0".into(),
            vector: vec![0.02, 0.0, 0.0, 0.0],
            metadata: BTreeMap::from([("tier".into(), serde_json::json!("gold"))]),
            text: Some("overlay-d0".into()),
        },
    };
    let overlay = Arc::new(replay_cache::ReplayOverlay {
        changed: BTreeSet::from(["d0".to_owned(), "d1".to_owned(), "d3".to_owned()]),
        records: Records::from([("d0".to_owned(), updated_d0.clone())]),
    });
    let qvec = [0.0_f32; 4];
    let output = search_compact_pages_deferred(
        &DeferredDummyStore,
        &cache,
        cpu,
        &ws,
        &key,
        view.as_ref(),
        Encoding::Int8,
        &[&cluster],
        &[],
        &[],
        &[],
        &pf_attach,
        crate::CentroidQuery {
            vector: &qvec,
            top_k: 2,
            probes: 1,
            filter: None,
        },
        Some(4),
        overlay,
        None,
    )
    .await
    .unwrap();
    let (hits, records) = output
        .into_materialized_or_hits(
            Some(view.as_ref()),
            Some(&DeferredDummyStore),
            &key.schema,
            15,
            &ws,
        )
        .await
        .unwrap();
    assert_eq!(
        hits.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
        vec!["d0", "d2"]
    );
    assert_eq!(records["d0"], updated_d0);
    // Only checkpoint winner `d2` hit Stage B; `d0` came from HitSource::Ready overlay.
    let stage_b = view.stage_b_requests.lock().unwrap();
    assert_eq!(stage_b.len(), 1);
    assert_eq!(stage_b[0].1, vec![("d2".to_owned(), 3, 2)]);
    assert_eq!(ws.reserved_bytes(), 0);
}

#[tokio::test]
async fn cost_based_rerank_promotion_promotes_high_byte_reads_and_ignores_failed_or_cancelled_reads()
 {
    let dim = 256;
    let (key, cluster, _docs, _pf, view) = make_mixed_fixture(dim, 64 * 1024, 16 * 1024);
    let mut cache = SnapshotCache::new(
        8 * 1024 * 1024,
        Arc::new(DeferredDummyFactory),
        Arc::new(UnitObserver),
    );
    cache.share_checkpoint_loads(true);
    let ws = SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
        .unwrap();
    let cpu = Arc::new(Semaphore::new(2));
    let overlay = Arc::new(replay_cache::ReplayOverlay {
        changed: BTreeSet::new(),
        records: Records::new(),
    });
    let qvec = vec![0.0_f32; dim];
    let request = crate::CentroidQuery {
        vector: &qvec,
        top_k: 4,
        probes: 1,
        filter: None,
    };

    // 1. Failed selective read accrues zero debt and does not promote.
    view.fail_stage_a.store(true, Ordering::SeqCst);
    let err = search_compact_pages_timed_with_truncation(
        &DeferredDummyStore,
        &cache,
        cpu.clone(),
        &ws,
        &key,
        view.as_ref(),
        Encoding::Int8,
        &[&cluster],
        &[],
        &[],
        &[],
        &[],
        request,
        Some(4),
        Arc::clone(&overlay),
        None,
    )
    .await
    .unwrap_err();
    assert!(matches!(err, Error::Dependency(_)));
    assert_eq!(cache.rerank_promotion_history.len(), 0);
    assert_eq!(view.full_reads.load(Ordering::SeqCst), 0);

    // 2. Cancelled selective read (dropped mid-flight) accrues zero debt and does not promote.
    view.fail_stage_a.store(false, Ordering::SeqCst);
    let (started_tx, started_rx) = tokio::sync::oneshot::channel();
    let (_resume_tx, resume_rx) = tokio::sync::oneshot::channel();
    *view.stage_a_gate.lock().unwrap() = Some((started_tx, resume_rx));
    let cluster_refs = [&cluster];
    {
        let fut = search_compact_pages_timed_with_truncation(
            &DeferredDummyStore,
            &cache,
            cpu.clone(),
            &ws,
            &key,
            view.as_ref(),
            Encoding::Int8,
            &cluster_refs,
            &[],
            &[],
            &[],
            &[],
            request,
            Some(4),
            Arc::clone(&overlay),
            None,
        );
        tokio::pin!(fut);
        tokio::select! {
            _ = &mut fut => panic!("expected selective read to block on gate"),
            res = started_rx => res.unwrap(),
        }
    }
    assert_eq!(cache.rerank_promotion_history.len(), 0);
    assert_eq!(view.full_reads.load(Ordering::SeqCst), 0);

    // 3. Repeated completed selective reads accrue cost until promotion occurs.
    //    For 64 KiB page (`full_load_cost_us = 4256`, `required_benefit_us = 5320`),
    //    1 completed 4-doc read records `observed_gets = 2` (`>= 8000 us`) without promoting
    //    on the first unseen hit, and the 2nd query promotes to full `CachedRerankPage`.
    search_compact_pages_timed_with_truncation(
        &DeferredDummyStore,
        &cache,
        cpu.clone(),
        &ws,
        &key,
        view.as_ref(),
        Encoding::Int8,
        &[&cluster],
        &[],
        &[],
        &[],
        &[],
        request,
        Some(4),
        Arc::clone(&overlay),
        None,
    )
    .await
    .unwrap();
    assert_eq!(view.full_reads.load(Ordering::SeqCst), 0);
    assert_eq!(cache.rerank_promotion_history.len(), 1);

    search_compact_pages_timed_with_truncation(
        &DeferredDummyStore,
        &cache,
        cpu,
        &ws,
        &key,
        view.as_ref(),
        Encoding::Int8,
        &[&cluster],
        &[],
        &[],
        &[],
        &[],
        request,
        Some(4),
        overlay,
        None,
    )
    .await
    .unwrap();
    assert_eq!(view.full_reads.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn ready_reranked_hit_retains_workspace_budget_until_drop_and_rejects_capacity_overflow() {
    let doc = VersionedDocument {
        sequence: 7,
        document: Document {
            key: "ready-doc".into(),
            vector: vec![0.1, 0.2, 0.3, 0.4],
            metadata: BTreeMap::from([("tier".into(), serde_json::json!("gold"))]),
            text: Some("x".repeat(8 * 1024)),
        },
    };
    let expected_charge = compact_workspace::retained_document_charge(&doc).unwrap();
    let cand_charge = compact_workspace::candidate_charge(4).unwrap();
    assert!(expected_charge > cand_charge);

    let hits = vec![SearchHit {
        key: "ready-doc".into(),
        distance: 0.1,
        sequence: 7,
    }];
    let records = Records::from([("ready-doc".to_owned(), doc.clone())]);

    let ws = SharedCompactWorkspaceBudget::with_capacity(
        cand_charge + expected_charge,
        Arc::new(UnitObserver),
    )
    .unwrap();
    let output = wrap_ready_search_output(hits.clone(), &records, &ws).unwrap();
    assert_eq!(ws.reserved_bytes(), expected_charge);
    drop(output);
    assert_eq!(ws.reserved_bytes(), 0);

    let tight_ws =
        SharedCompactWorkspaceBudget::with_capacity(expected_charge - 1, Arc::new(UnitObserver))
            .unwrap();
    let err = match wrap_ready_search_output(hits, &records, &tight_ws) {
        Ok(_) => panic!("expected capacity overflow for undersized workspace"),
        Err(err) => err,
    };
    assert!(matches!(err, Error::Capacity(_)));
    assert_eq!(tight_ws.reserved_bytes(), 0);

    let (key, _cluster, _docs, _pf, view) = make_mixed_fixture(4, 128 * 1024, 256);
    let cache = SnapshotCache::new(
        8 * 1024 * 1024,
        Arc::new(DeferredDummyFactory),
        Arc::new(UnitObserver),
    );
    let cpu = Arc::new(Semaphore::new(1));
    let overlay = Arc::new(replay_cache::ReplayOverlay {
        changed: BTreeSet::from(["ready-doc".to_owned()]),
        records: Records::from([("ready-doc".to_owned(), doc)]),
    });
    let qvec = [0.0_f32; 4];
    let request = crate::CentroidQuery {
        vector: &qvec,
        top_k: 1,
        probes: 1,
        filter: None,
    };

    let deferred = search_compact_pages_deferred(
        &DeferredDummyStore,
        &cache,
        cpu.clone(),
        &ws,
        &key,
        view.as_ref(),
        Encoding::Int8,
        &[],
        &[],
        &[],
        &[],
        &[],
        request,
        Some(4),
        Arc::clone(&overlay),
        None,
    )
    .await
    .unwrap();
    assert_eq!(ws.reserved_bytes(), expected_charge);
    drop(deferred);
    assert_eq!(ws.reserved_bytes(), 0);

    let err = match search_compact_pages_deferred(
        &DeferredDummyStore,
        &cache,
        cpu,
        &tight_ws,
        &key,
        view.as_ref(),
        Encoding::Int8,
        &[],
        &[],
        &[],
        &[],
        &[],
        request,
        Some(4),
        overlay,
        None,
    )
    .await
    {
        Ok(_) => panic!("expected overlay deferred search to enforce retained doc budget"),
        Err(err) => err,
    };
    assert!(matches!(err, Error::Capacity(_)));
    assert_eq!(tight_ws.reserved_bytes(), 0);
}

#[tokio::test]
async fn deferred_columnar_rejects_mismatched_cluster_row_ordinal() {
    let (key, cluster, _docs, pf, view) = make_mixed_fixture(4, 128 * 1024, 256);
    // Candidate d0 carries cluster_row = Some(0), while Stage A reports physical row 2.
    view.verified_row_overrides
        .lock()
        .unwrap()
        .insert("d0".into(), 2);
    let cache = SnapshotCache::new(
        8 * 1024 * 1024,
        Arc::new(DeferredDummyFactory),
        Arc::new(UnitObserver),
    );
    let ws = SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
        .unwrap();
    let cpu = Arc::new(Semaphore::new(2));
    let overlay = Arc::new(replay_cache::ReplayOverlay {
        changed: BTreeSet::new(),
        records: Records::new(),
    });
    let pf_attach = vec![Some(ClusterPostingFilter {
        index: TrackedArc::untracked(pf),
        cluster_idx: 0,
    })];
    let filter = Filter::And {
        filters: vec![
            Filter::Eq {
                field: "tier".into(),
                value: serde_json::json!("gold"),
            },
            Filter::Eq {
                field: "tag".into(),
                value: serde_json::json!("keep"),
            },
        ],
    };
    let qvec = [0.0_f32; 4];
    let err = match search_compact_pages_deferred(
        &DeferredDummyStore,
        &cache,
        cpu,
        &ws,
        &key,
        view.as_ref(),
        Encoding::Int8,
        &[&cluster],
        &[],
        &[],
        &[],
        &pf_attach,
        crate::CentroidQuery {
            vector: &qvec,
            top_k: 2,
            probes: 1,
            filter: Some(&filter),
        },
        Some(4),
        overlay,
        None,
    )
    .await
    {
        Ok(_) => panic!("expected mismatched cluster_row ordinal to fail closed"),
        Err(err) => err,
    };
    assert!(matches!(err, Error::Corrupt(_)));
    assert_eq!(ws.reserved_bytes(), 0);
}

#[tokio::test]
async fn multi_shard_isolated_wave_cutoff_publishes_only_winning_slots() {
    let shared = Arc::new(GlobalApproxCutoff::new(2));
    let wave_cutoff = shared.snapshot_isolated();
    let coord = Arc::new(GlobalRerankCoordinator::new_with_cutoff(
        3,
        2,
        Some(wave_cutoff),
    ));
    let s0 = IndexId {
        tenant: "t".into(),
        index: "s0".into(),
    };
    let s1 = IndexId {
        tenant: "t".into(),
        index: "s1".into(),
    };
    let s2 = IndexId {
        tenant: "t".into(),
        index: "s2".into(),
    };
    coord.set_slot_shard_id(0, &s0);
    coord.set_slot_shard_id(1, &s1);
    coord.set_slot_shard_id(2, &s2);

    let (r0, r1, r2) = tokio::join!(
        coord.submit_test_candidate(0, 0.05, 111, true),
        coord.submit_test_candidate(1, 0.25, 333, true),
        coord.submit_test_candidate(2, 0.35, 444, true),
    );
    assert!(r0 && r1 && r2);
    // Coordinator finalization against isolated wave_cutoff must NOT mutate shared_cutoff.
    assert!(shared.snapshot_entries_for_test().is_empty());

    // Slot 0 loses to a hedge duplicate returning (0.15, 222); slots 1 & 2 win as primaries.
    let dup_iso = shared.snapshot_isolated();
    let dup_coord = GlobalRerankCoordinator::new_with_cutoff(1, 2, Some(Arc::clone(&dup_iso)));
    dup_coord.set_slot_shard_id(0, &s0);
    assert!(dup_coord.submit_test_candidate(0, 0.15, 222, true).await);

    shared.merge_from(&dup_iso);
    coord.merge_slot_cutoff(1, &shared);
    coord.merge_slot_cutoff(2, &shared);

    let entries = shared.snapshot_entries_for_test();
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0].1, 222);
    assert!((entries[0].0 - 0.15).abs() < 1e-12);
    assert_eq!(entries[1].1, 333);
    assert!((entries[1].0 - 0.25).abs() < 1e-12);
    assert!(
        entries.iter().all(|(_, seq, _)| *seq != 111),
        "losing primary candidate seq=111 must never appear in shared_cutoff: {entries:?}"
    );
}

#[test]
fn adaptive_fetch_window_scales_down_under_pressure() {
    let mk = |headroom, limit, waiters| super::super::ColdHydrationPressure {
        leader_headroom: headroom,
        leader_limit: limit,
        metadata_headroom: 32,
        metadata_limit: 32,
        non_metadata_bytes_used: 0,
        non_metadata_bytes_limit: 1024,
        total_bytes_used: 0,
        total_bytes_limit: 1024,
        active_waiters: waiters,
    };
    let cases = [
        ("idle_32", 32, mk(64, 64, 0), 32),
        ("half_headroom", 32, mk(32, 64, 0), 8),
        ("quarter_headroom", 32, mk(16, 64, 0), 4),
        ("active_waiter_forces_4", 32, mk(64, 64, 1), 4),
        ("small_base_preserved", 2, mk(0, 64, 3), 2),
        ("zero_base_clamped_1", 0, mk(64, 64, 0), 1),
    ];
    for (name, base, pressure, expected) in cases {
        assert_eq!(
            adaptive_fetch_window(base, pressure),
            expected,
            "case={name}"
        );
    }
}

#[tokio::test]
async fn asymmetric_three_shard_wave_waits_for_15ms_winner_and_releases_100ms_straggler() {
    let proven = |scores: Vec<(f64, u64, usize)>| -> Vec<GlobalRerankCandidate> {
        scores
            .into_iter()
            .map(|(distance, sequence, local_idx)| GlobalRerankCandidate {
                distance,
                sequence,
                local_idx,
                proven_match: true,
            })
            .collect()
    };
    tokio::time::pause();
    let coord = Arc::new(GlobalRerankCoordinator::new_filtered_with_cutoff(
        3, 2, None,
    ));
    let c0 = Arc::clone(&coord);
    let c1 = Arc::clone(&coord);
    let c2 = Arc::clone(&coord);

    let (r0, r1, r2) = tokio::join!(
        async move {
            tokio::time::sleep(Duration::from_millis(15)).await;
            c0.submit_and_wait(
                0,
                s3v_index::Encoding::ExRaBitQ4,
                proven(vec![(0.05, 1, 0), (0.06, 2, 1)]),
            )
            .await
        },
        async move {
            tokio::time::sleep(Duration::from_millis(1)).await;
            c1.submit_and_wait(
                1,
                s3v_index::Encoding::ExRaBitQ4,
                proven(vec![(5.0, 3, 0), (6.0, 4, 1)]),
            )
            .await
        },
        async move {
            tokio::time::sleep(Duration::from_millis(1)).await;
            c2.submit_and_wait(
                2,
                s3v_index::Encoding::ExRaBitQ4,
                proven(vec![(7.0, 5, 0), (8.0, 6, 1)]),
            )
            .await
        }
    );
    assert_eq!(r0.unwrap().keep, vec![0, 1]);
    assert!(
        r1.unwrap().keep.is_empty(),
        "distant shard 1 must be pruned"
    );
    assert!(
        r2.unwrap().keep.is_empty(),
        "distant shard 2 must be pruned"
    );

    // A 100ms straggler must still release the fast quorum after the 25ms default grace.
    let coord_s = Arc::new(GlobalRerankCoordinator::new_filtered_with_cutoff(
        3, 2, None,
    ));
    let s0 = Arc::clone(&coord_s);
    let s1 = Arc::clone(&coord_s);
    let s2 = Arc::clone(&coord_s);
    let t0 = tokio::time::Instant::now();
    let (tx_done, rx_done) = tokio::sync::oneshot::channel();
    let fast = tokio::spawn(async move {
        let (a, b) = tokio::join!(
            s1.submit_and_wait(1, s3v_index::Encoding::ExRaBitQ4, proven(vec![(5.0, 3, 0)])),
            s2.submit_and_wait(2, s3v_index::Encoding::ExRaBitQ4, proven(vec![(6.0, 4, 0)])),
        );
        let elapsed = t0.elapsed();
        let _ = tx_done.send((a, b, elapsed));
    });
    let slow = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(100)).await;
        s0.submit_and_wait(
            0,
            s3v_index::Encoding::ExRaBitQ4,
            proven(vec![(0.05, 1, 0)]),
        )
        .await
    });
    let (a, b, elapsed) = rx_done.await.unwrap();
    assert_eq!(a.unwrap().keep, vec![0]);
    assert_eq!(b.unwrap().keep, vec![0]);
    assert!(
        elapsed >= Duration::from_millis(25) && elapsed < Duration::from_millis(50),
        "quorum must release near 25ms default grace, got {elapsed:?}"
    );
    fast.await.unwrap();
    assert_eq!(slow.await.unwrap().unwrap().keep, vec![0]);
}

#[tokio::test]
async fn sparse_rerank_semaphore_does_not_block_cold_hydration_centroid_reads() {
    struct NoopFactory;
    #[async_trait::async_trait]
    impl super::super::ProtectedCheckpointFactory for NoopFactory {
        async fn original(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &s3v_proto::ManifestRef,
        ) -> Result<(Records, Option<super::super::TextArchiveData>)> {
            unreachable!()
        }
        async fn records(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &s3v_proto::ManifestRef,
        ) -> Result<(Records, u64)> {
            unreachable!()
        }
        async fn keys(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &s3v_proto::ManifestRef,
            _: &BTreeSet<&str>,
        ) -> Result<Records> {
            unreachable!()
        }
        async fn page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &s3v_proto::ManifestRef,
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
            _: &s3v_proto::ManifestRef,
        ) -> Result<super::super::ProtectedView> {
            unreachable!()
        }
    }
    let cache = SnapshotCache::new(
        16 * 1024 * 1024,
        Arc::new(NoopFactory),
        Arc::new(super::super::ports::UnitObserver),
    )
    .with_protected_ann_reads(1);
    let _sparse_held = cache.sparse_rerank_reads.acquire().await.unwrap();
    assert_eq!(cache.sparse_rerank_reads.available_permits(), 0);
    let leader = cache.cold_hydration.acquire_leader(1024).await.unwrap();
    let centroid = tokio::time::timeout(Duration::from_millis(100), cache.centroid_reads.acquire())
        .await
        .expect("centroid_reads must not wait on sparse_rerank_reads")
        .unwrap();
    drop(centroid);
    drop(leader);
}

#[tokio::test]
async fn bounded_read_cpu_permit_with_observer_records_all_outcomes() {
    tokio::time::pause();
    struct RecordingObserver {
        agg: Arc<Mutex<Vec<(&'static str, &'static str)>>>,
        scoring: Arc<Mutex<Vec<(&'static str, &'static str)>>>,
    }
    impl super::super::SnapshotObserver for RecordingObserver {
        fn observe_checkpoint_load(&self, _: &'static str) {}
        fn observe_centroid_page_lookup(&self, _: bool) {}
        fn observe_centroid_page_read(&self, _: usize) {}
        fn observe_compact_page_read(&self, _: &'static str) {}
        fn observe_filtered_page_lookup(&self, _: bool) {}
        fn observe_centroid_query_route(&self, _: &'static str) {}
        fn observe_cpu_permit_event(&self, stage: &'static str, outcome: &'static str) {
            self.agg.lock().unwrap().push((stage, outcome));
        }
        fn observe_cpu_scoring_permit_event(&self, path: &'static str, outcome: &'static str) {
            self.scoring.lock().unwrap().push((path, outcome));
        }
    }
    let agg = Arc::new(Mutex::new(Vec::new()));
    let scoring = Arc::new(Mutex::new(Vec::new()));
    let obs = RecordingObserver {
        agg: Arc::clone(&agg),
        scoring: Arc::clone(&scoring),
    };

    let cpu = Arc::new(Semaphore::new(1));
    let p = bounded_read_cpu_permit_with_observer(
        Arc::clone(&cpu),
        None,
        "bundle_scoring",
        Duration::from_millis(50),
        None,
        Some(&obs),
    )
    .await
    .unwrap();
    assert!(
        bounded_read_cpu_permit_with_observer(
            Arc::clone(&cpu),
            None,
            "bundle_scoring",
            Duration::ZERO,
            None,
            Some(&obs),
        )
        .await
        .is_err()
    );
    assert!(
        bounded_read_cpu_permit_with_observer(
            Arc::clone(&cpu),
            None,
            "bundle_scoring",
            Duration::from_millis(5),
            None,
            Some(&obs),
        )
        .await
        .is_err()
    );
    // Cancelled waiter emits "cancelled" on both aggregate and scoring breakdown,
    // and never leaks the semaphore permit.
    {
        let mut cancelled_fut = Box::pin(bounded_read_cpu_permit_with_observer(
            Arc::clone(&cpu),
            None,
            "posting_scoring",
            Duration::from_secs(5),
            None,
            Some(&obs),
        ));
        assert!(futures::poll!(&mut cancelled_fut).is_pending());
    }
    assert_eq!(cpu.available_permits(), 0);
    let cpu_wait = Arc::clone(&cpu);
    let releaser = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(5)).await;
        drop(p);
    });
    let p2 = bounded_read_cpu_permit_with_observer(
        cpu_wait,
        None,
        "posting_scoring",
        Duration::from_millis(200),
        None,
        Some(&obs),
    )
    .await
    .unwrap();
    drop(p2);
    assert_eq!(cpu.available_permits(), 1);
    releaser.await.unwrap();
    let closed_cpu = Arc::new(Semaphore::new(1));
    closed_cpu.close();
    assert!(
        bounded_read_cpu_permit_with_observer(
            closed_cpu,
            None,
            "bundle_scoring",
            Duration::from_millis(50),
            None,
            Some(&obs),
        )
        .await
        .is_err()
    );
    // Tenant capacity rejection via registered fairness pool.
    let fair_cpu = Arc::new(Semaphore::new(4));
    let _reg = super::super::register_cpu_fairness(&fair_cpu, 4, 4);
    let noisy: Arc<str> = Arc::from("noisy-36c9");
    let _h1 = super::super::with_cpu_tenant(
        Arc::clone(&noisy),
        bounded_read_cpu_permit_with_observer(
            Arc::clone(&fair_cpu),
            None,
            "posting_scoring",
            Duration::ZERO,
            None,
            Some(&obs),
        ),
    )
    .await
    .unwrap();
    let _h2 = super::super::with_cpu_tenant(
        Arc::clone(&noisy),
        bounded_read_cpu_permit_with_observer(
            Arc::clone(&fair_cpu),
            None,
            "posting_scoring",
            Duration::ZERO,
            None,
            Some(&obs),
        ),
    )
    .await
    .unwrap();
    assert!(
        super::super::with_cpu_tenant(
            Arc::clone(&noisy),
            bounded_read_cpu_permit_with_observer(
                Arc::clone(&fair_cpu),
                None,
                "posting_scoring",
                Duration::ZERO,
                None,
                Some(&obs),
            ),
        )
        .await
        .is_err()
    );

    let got_agg = agg.lock().unwrap().clone();
    let got_scoring = scoring.lock().unwrap().clone();
    // Aggregate keeps every scoring event under "posting_scoring" for backwards compatibility.
    assert_eq!(got_agg.len(), got_scoring.len());
    assert!(got_agg.iter().all(|(s, _)| *s == "posting_scoring"));
    assert_eq!(
        got_scoring,
        vec![
            ("bundle_scoring", "immediate"),
            ("bundle_scoring", "zero_wait_rejected"),
            ("bundle_scoring", "timeout"),
            ("posting_scoring", "cancelled"),
            ("posting_scoring", "waited"),
            ("bundle_scoring", "closed"),
            ("posting_scoring", "immediate"),
            ("posting_scoring", "immediate"),
            ("posting_scoring", "tenant_capacity"),
        ]
    );
}

#[test]
fn should_offload_rerank_respects_row_and_overlay_thresholds() {
    let cases = [
        ("empty", 0, 0, 0, 0, false),
        ("inline_at_rerank_limit", 128, 0, 0, 0, false),
        ("inline_split_at_rerank_limit", 64, 32, 16, 16, false),
        ("offload_above_rerank_limit", 129, 0, 0, 0, true),
        ("offload_split_above_rerank_limit", 100, 10, 10, 9, true),
        ("inline_just_below_overlay_limit", 0, 0, 0, 31, false),
        ("offload_at_overlay_limit", 0, 0, 0, 32, true),
        ("offload_overlay_with_small_total", 1, 0, 0, 32, true),
    ];
    for (name, cached, proven, unval, overlay, expected) in cases {
        assert_eq!(
            should_offload_rerank(cached, proven, unval, overlay),
            expected,
            "case {name}"
        );
    }
}
