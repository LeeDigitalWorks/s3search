use super::*;
use bytes::Bytes;
use s3v_index::{
    Encoding,
    centroid_blocks::Cluster,
    compact_candidates::{OwnedPage, decode_owned, encode_with_metric},
};
use s3v_proto::{
    Document, IndexId, IndexSchema, ManifestRef, Metric, ObjectRef, Snapshot, VersionedDocument,
};
use std::collections::{BTreeMap, BTreeSet, HashMap};

struct NoopRead;

#[async_trait::async_trait]
impl SnapshotRead for NoopRead {
    async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
        Err(Error::Dependency(format!(
            "unexpected read for {}",
            reference.key
        )))
    }
}

struct StubFactory {
    base_records: Records,
}

#[async_trait::async_trait]
impl ProtectedCheckpointFactory for StubFactory {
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
        Ok((self.base_records.clone(), 1024))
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

struct DecodedCandidateBatch {
    page: OwnedPage,
    supports_prepared: bool,
}

impl ProtectedCandidateBatch for DecodedCandidateBatch {
    fn frames(&self, single_member: usize) -> Result<Vec<(usize, CandidateFrame<'_>)>> {
        Ok(vec![(
            single_member,
            CandidateFrame::from_decoded(&self.page),
        )])
    }

    fn supports_prepared_rabitq(&self) -> bool {
        self.supports_prepared
    }
}

struct TestCheckpointView {
    id: IndexId,
    schema: IndexSchema,
    packed_flag: bool,
    encoding: Option<Encoding>,
    clusters_list: Option<Vec<Cluster>>,
    l0_centers: Option<Vec<Vec<f64>>>,
    l1_partitions: HashMap<usize, Arc<HierarchicalL1Partition>>,
    candidate_batches: HashMap<String, Arc<dyn ProtectedCandidateBatch>>,
    rerank_pages: HashMap<String, Vec<VersionedDocument>>,
    page_count: usize,
}

#[async_trait::async_trait]
impl ProtectedCheckpointView for TestCheckpointView {
    fn packed(&self) -> bool {
        self.packed_flag
    }

    fn page_count(&self) -> usize {
        self.page_count
    }

    fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
        true
    }

    fn page_identity(&self, ordinal: usize) -> CanonicalPageIdentity<'_> {
        let _ = ordinal;
        unreachable!()
    }

    fn clusters(&self) -> Option<&[Cluster]> {
        self.clusters_list.as_deref()
    }

    fn hierarchical_l0_centers(&self) -> Option<&[Vec<f64>]> {
        self.l0_centers.as_deref()
    }

    async fn load_hierarchical_l1_partition(
        &self,
        _: SnapshotReadRef<'_>,
        l0: usize,
    ) -> Result<Arc<HierarchicalL1Partition>> {
        self.l1_partitions
            .get(&l0)
            .cloned()
            .ok_or_else(|| Error::Corrupt(format!("missing L1 partition {l0}")))
    }

    fn compact_encoding(&self) -> Option<Encoding> {
        self.encoding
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
        self.rerank_pages
            .get(&reference.key)
            .cloned()
            .ok_or_else(|| Error::Corrupt(format!("missing rerank page {}", reference.key)))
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
            .ok_or_else(|| Error::Corrupt(format!("missing rerank page {}", reference.key)))?;
        let page = s3v_format::checkpoint::encode_packed_pages(
            &self.id,
            &self.schema,
            docs.iter().map(|d| d.sequence).max().unwrap_or(1),
            docs.iter(),
        )
        .unwrap()
        .pop()
        .unwrap()
        .0;
        let stats = s3v_format::checkpoint::inspect_packed_records(
            &page,
            &self.id,
            &self.schema,
            docs.iter().map(|d| d.sequence).max().unwrap_or(1),
        )
        .unwrap();
        let reservation = workspace.retain_page_records(
            stats,
            docs.len(),
            compact_workspace::CompactPageKind::LocalRerank,
        )?;
        let records = docs
            .into_iter()
            .map(|doc| (doc.document.key.clone(), doc))
            .collect();
        Ok(CompactPageRecords::new(records, reservation))
    }

    async fn read_candidate_batch(
        &self,
        _: SnapshotReadRef<'_>,
        reference: &ObjectRef,
        _: Encoding,
    ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
        self.candidate_batches
            .get(&reference.key)
            .cloned()
            .ok_or_else(|| Error::Corrupt(format!("missing candidate batch {}", reference.key)))
    }
}

fn synthetic_vector(seed: usize, dim: usize) -> Vec<f32> {
    (0..dim)
        .map(|d| {
            let v = ((seed * 31 + d * 17 + 7) % 97) as f32 / 23.0 - 1.9;
            if v.abs() < 0.05 { 0.25 } else { v }
        })
        .collect()
}

fn make_doc(key: String, vector: Vec<f32>, sequence: u64) -> VersionedDocument {
    VersionedDocument {
        sequence,
        document: Document {
            key,
            vector,
            metadata: BTreeMap::new(),
            text: None,
        },
    }
}

fn object_ref(key: &str, bytes: u64) -> ObjectRef {
    ObjectRef {
        key: key.to_owned(),
        sha256: "a".repeat(64),
        bytes,
    }
}

fn manifest_ref(indexed_through: u64) -> ManifestRef {
    ManifestRef {
        format_version: 1,
        generation: 1,
        indexed_through,
        object: object_ref("manifest", 64),
    }
}

fn assert_hits_bit_identical(actual: &[crate::SearchHit], expected: &[crate::SearchHit]) {
    assert_eq!(actual.len(), expected.len(), "hit count mismatch");
    for (idx, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.key, e.key, "hit[{idx}] key mismatch");
        assert_eq!(
            a.distance.to_bits(),
            e.distance.to_bits(),
            "hit[{idx}] ({}) distance bit mismatch: {} vs {}",
            a.key,
            a.distance,
            e.distance
        );
    }
}

#[test]
fn prepared_vector_query_computes_coordinates_eagerly_and_rotates_lazily() {
    let dim = 12; // non-power-of-two exercises RaBitQ FWHT zero-padding
    let query = synthetic_vector(42, dim);

    for metric in [Metric::Euclidean, Metric::Cosine] {
        let prepared = PreparedVectorQuery::new(metric, dim, &query);
        let vec_arc_1 = prepared.vector_arc();
        let vec_arc_2 = prepared.vector_arc();
        assert!(Arc::ptr_eq(&vec_arc_1, &vec_arc_2));
        assert_eq!(vec_arc_1.as_ref(), query.as_slice());

        let expected_coords = s3v_index::coordinates(metric, &query);
        let actual_bits: Vec<u64> = prepared.coordinates().iter().map(|v| v.to_bits()).collect();
        let expected_bits: Vec<u64> = expected_coords.iter().map(|v| v.to_bits()).collect();
        assert_eq!(actual_bits, expected_bits);
        assert!(!prepared.is_rotated_initialized());

        let expected_rot = s3v_index::rabitq::rotate(dim, &expected_coords).unwrap();
        let rot_arc_1 = prepared.rotated_query_arc().expect("valid rotation");
        assert!(prepared.is_rotated_initialized());
        let rot_arc_2 = prepared.rotated_query_arc().expect("cached rotation");
        assert!(Arc::ptr_eq(&rot_arc_1, &rot_arc_2));

        let rot_bits: Vec<u64> = prepared
            .rotated_query()
            .expect("rotated slice")
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let expected_rot_bits: Vec<u64> = expected_rot.iter().map(|v| v.to_bits()).collect();
        assert_eq!(rot_bits, expected_rot_bits);
    }
}

#[tokio::test]
async fn active_prepared_query_validates_scope_and_metadata() {
    let dim = 12;
    let query = synthetic_vector(7, dim);
    let different = synthetic_vector(8, dim);
    assert!(active_prepared_query(Metric::Cosine, dim, &query).is_none());

    let prepared = Arc::new(PreparedVectorQuery::new(Metric::Cosine, dim, &query));
    with_prepared_vector_query(Arc::clone(&prepared), async {
        let matched = active_prepared_query(Metric::Cosine, dim, &query).expect("exact match");
        assert!(Arc::ptr_eq(&matched, &prepared));
        let alias_matched =
            active_prepared_query(Metric::Cosine, dim, prepared.vector()).expect("alias match");
        assert!(Arc::ptr_eq(&alias_matched, &prepared));
        assert!(active_prepared_query(Metric::Euclidean, dim, &query).is_none());
        assert!(active_prepared_query(Metric::Cosine, dim + 4, &query).is_none());
        assert!(active_prepared_query(Metric::Cosine, dim, &query[..dim - 1]).is_none());
        assert!(active_prepared_query(Metric::Cosine, dim, &different).is_none());
    })
    .await;

    assert!(active_prepared_query(Metric::Cosine, dim, &query).is_none());
}

#[tokio::test]
async fn hierarchical_rabitq_search_matches_unscoped_bit_for_bit() {
    let dim = 12;
    let id = IndexId {
        tenant: "t-hier".into(),
        index: "idx-rabitq".into(),
    };
    let query_vec = synthetic_vector(99, dim);

    for metric in [Metric::Cosine, Metric::Euclidean] {
        let schema = IndexSchema {
            version: 1,
            dimension: dim,
            metric,
        };
        let mut l0_centers = Vec::new();
        let mut l1_partitions = HashMap::new();
        let mut candidate_batches: HashMap<String, Arc<dyn ProtectedCandidateBatch>> =
            HashMap::new();
        let mut rerank_pages = HashMap::new();
        let mut seq = 1u64;

        for l0 in 0..2 {
            let l0_seed_coords =
                s3v_index::coordinates(metric, &synthetic_vector(l0 * 10 + 1, dim));
            l0_centers.push(l0_seed_coords);
            let mut clusters = Vec::new();
            for c_idx in 0..2 {
                let mut docs = Vec::new();
                for d_idx in 0..6 {
                    let vec = synthetic_vector(l0 * 100 + c_idx * 20 + d_idx, dim);
                    let doc = make_doc(format!("doc-{l0}-{c_idx}-{d_idx:02}"), vec, seq);
                    seq += 1;
                    docs.push(doc);
                }
                docs.sort_by(|a, b| a.document.key.cmp(&b.document.key));
                let center = s3v_index::coordinates(metric, &docs[0].document.vector);
                let payload = encode_with_metric(
                    Encoding::RaBitQ,
                    metric,
                    &center,
                    dim,
                    docs.iter().map(|d| (0u32, d)),
                )
                .unwrap();
                let owned = decode_owned(&payload, Encoding::RaBitQ, dim).unwrap();
                let cand_key = format!("cand-l0-{l0}-c{c_idx}");
                candidate_batches.insert(
                    cand_key.clone(),
                    Arc::new(DecodedCandidateBatch {
                        page: owned,
                        supports_prepared: true,
                    }),
                );

                let rerank_key = format!("rerank-{l0}-{c_idx}");
                rerank_pages.insert(rerank_key.clone(), docs);
                clusters.push(Cluster {
                    center,
                    pages: vec![object_ref(&cand_key, payload.len() as u64)],
                    encoding: Some(Encoding::RaBitQ),
                    rerank_pages: vec![object_ref(&rerank_key, 256)],
                    filter_terms: None,
                    filter_hints: None,
                    colocated_rerank: false,
                    columnar_rerank_meta: Vec::new(),
                    posting_row_offsets: Vec::new(),
                    rerank_range_descriptors: Vec::new(),
                });
            }
            l1_partitions.insert(
                l0,
                Arc::new(HierarchicalL1Partition::new(
                    l0,
                    clusters,
                    Some(Encoding::RaBitQ),
                    true,
                )),
            );
        }

        let indexed_through = seq - 1;
        let view: ProtectedView = Arc::new(TestCheckpointView {
            id: id.clone(),
            schema: schema.clone(),
            packed_flag: true,
            encoding: Some(Encoding::RaBitQ),
            clusters_list: None,
            l0_centers: Some(l0_centers),
            l1_partitions,
            candidate_batches,
            rerank_pages,
            page_count: 1,
        });

        let make_cache = || {
            let cache = SnapshotCache::new(
                8 * 1024 * 1024,
                Arc::new(StubFactory {
                    base_records: Records::new(),
                }),
                Arc::new(UnitObserver),
            );
            let key = CheckpointKey::new(id.clone(), schema.clone(), manifest_ref(indexed_through));
            cache
                .centroid_directories
                .remember(key, Arc::clone(&view), 1024);
            cache
        };

        let snapshot = Snapshot {
            wal_floor: indexed_through,
            schema: schema.clone(),
            manifest: Some(manifest_ref(indexed_through)),
            wal: Vec::new(),
            cursor: indexed_through,
            slot_cut: None,
        };
        let budget =
            SharedWalBatchBudget::with_capacity(4 * 1024 * 1024, Arc::new(UnitObserver)).unwrap();
        let cpu = Arc::new(Semaphore::new(2));
        let workspace =
            SharedCompactWorkspaceBudget::with_capacity(4 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let request = crate::CentroidQuery {
            vector: &query_vec,
            top_k: 5,
            probes: 4,
            filter: None,
        };

        let unscoped_cache = make_cache();
        let (unscoped_hits, unscoped_records) = search_centroid_snapshot(
            &NoopRead,
            &id,
            snapshot.clone(),
            &unscoped_cache,
            &budget,
            cpu.clone(),
            &workspace,
            Some(16),
            request,
        )
        .await
        .unwrap()
        .expect("hierarchical search result");
        assert_eq!(unscoped_hits.len(), 5);

        let prepared = Arc::new(PreparedVectorQuery::new(metric, dim, &query_vec));
        assert!(!prepared.is_rotated_initialized());

        let scoped_cache = make_cache();
        let (scoped_hits, scoped_records) =
            with_prepared_vector_query(Arc::clone(&prepared), async {
                search_centroid_snapshot(
                    &NoopRead,
                    &id,
                    snapshot.clone(),
                    &scoped_cache,
                    &budget,
                    cpu.clone(),
                    &workspace,
                    Some(16),
                    request,
                )
                .await
            })
            .await
            .unwrap()
            .expect("scoped hierarchical search result");

        assert!(
            prepared.is_rotated_initialized(),
            "RaBitQ hierarchical search must lazily initialize q_rot"
        );
        let expected_rot =
            s3v_index::rabitq::rotate(dim, &s3v_index::coordinates(metric, &query_vec)).unwrap();
        let actual_rot = prepared.rotated_query().expect("initialized q_rot");
        assert_eq!(
            actual_rot.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected_rot.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        );
        assert_hits_bit_identical(&scoped_hits, &unscoped_hits);
        assert_eq!(*scoped_records, *unscoped_records);

        // Mismatched scope must be ignored safely and still match unscoped output.
        let mismatched_metric = match metric {
            Metric::Cosine => Metric::Euclidean,
            Metric::Euclidean => Metric::Cosine,
        };
        let mismatched = Arc::new(PreparedVectorQuery::new(mismatched_metric, dim, &query_vec));
        let fallback_cache = make_cache();
        let (fallback_hits, fallback_records) =
            with_prepared_vector_query(Arc::clone(&mismatched), async {
                search_centroid_snapshot(
                    &NoopRead,
                    &id,
                    snapshot,
                    &fallback_cache,
                    &budget,
                    cpu.clone(),
                    &workspace,
                    Some(16),
                    request,
                )
                .await
            })
            .await
            .unwrap()
            .expect("mismatched fallback search result");
        assert!(!mismatched.is_rotated_initialized());
        assert_hits_bit_identical(&fallback_hits, &unscoped_hits);
        assert_eq!(*fallback_records, *unscoped_records);
    }
}

#[tokio::test]
async fn compact_search_matches_unscoped_bit_for_bit_for_rabitq_and_int8() {
    let dim = 12;
    let id = IndexId {
        tenant: "t-compact".into(),
        index: "idx-compact".into(),
    };
    let query_vec = synthetic_vector(55, dim);

    for (encoding, metric) in [
        (Encoding::RaBitQ, Metric::Cosine),
        (Encoding::RaBitQ, Metric::Euclidean),
        (Encoding::Int8, Metric::Euclidean),
    ] {
        let schema = IndexSchema {
            version: 1,
            dimension: dim,
            metric,
        };
        let mut docs = Vec::new();
        for idx in 0..10 {
            docs.push(make_doc(
                format!("doc-{idx:02}"),
                synthetic_vector(idx * 13 + 3, dim),
                idx as u64 + 1,
            ));
        }
        docs.sort_by(|a, b| a.document.key.cmp(&b.document.key));
        let center = s3v_index::coordinates(metric, &docs[0].document.vector);
        let payload = encode_with_metric(
            encoding,
            metric,
            &center,
            dim,
            docs.iter().map(|d| (0u32, d)),
        )
        .unwrap();
        let owned = decode_owned(&payload, encoding, dim).unwrap();
        let batch: Arc<dyn ProtectedCandidateBatch> = Arc::new(DecodedCandidateBatch {
            page: owned,
            supports_prepared: encoding == Encoding::RaBitQ,
        });

        let cluster = Cluster {
            center,
            pages: vec![object_ref("cand-0", payload.len() as u64)],
            encoding: Some(encoding),
            rerank_pages: vec![object_ref("rerank-0", 256)],
            filter_terms: None,
            filter_hints: None,
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
            rerank_range_descriptors: Vec::new(),
        };
        let key = CheckpointKey::new(id.clone(), schema.clone(), manifest_ref(docs.len() as u64));
        let view = TestCheckpointView {
            id: id.clone(),
            schema: schema.clone(),
            packed_flag: true,
            encoding: Some(encoding),
            clusters_list: Some(vec![cluster.clone()]),
            l0_centers: None,
            l1_partitions: HashMap::new(),
            candidate_batches: HashMap::from([("cand-0".into(), batch)]),
            rerank_pages: HashMap::from([("rerank-0".into(), docs)]),
            page_count: 1,
        };

        let make_cache = || {
            SnapshotCache::new(
                8 * 1024 * 1024,
                Arc::new(StubFactory {
                    base_records: Records::new(),
                }),
                Arc::new(UnitObserver),
            )
        };
        let cpu = Arc::new(Semaphore::new(2));
        let workspace =
            SharedCompactWorkspaceBudget::with_capacity(4 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let clusters = [&cluster];
        let changed = BTreeSet::new();
        let request = crate::CentroidQuery {
            vector: &query_vec,
            top_k: 4,
            probes: 1,
            filter: None,
        };

        let unscoped_cache = make_cache();
        let (unscoped_hits, unscoped_records) = search_compact_pages(
            &NoopRead,
            &unscoped_cache,
            cpu.clone(),
            &workspace,
            &key,
            &view,
            encoding,
            &clusters,
            request,
            Some(8),
            Records::new(),
            &changed,
        )
        .await
        .unwrap();
        assert_eq!(unscoped_hits.len(), 4);

        let prepared = Arc::new(PreparedVectorQuery::new(metric, dim, &query_vec));
        let scoped_cache = make_cache();
        let (scoped_hits, scoped_records) =
            with_prepared_vector_query(Arc::clone(&prepared), async {
                search_compact_pages(
                    &NoopRead,
                    &scoped_cache,
                    cpu.clone(),
                    &workspace,
                    &key,
                    &view,
                    encoding,
                    &clusters,
                    request,
                    Some(8),
                    Records::new(),
                    &changed,
                )
                .await
            })
            .await
            .unwrap();

        assert_eq!(
            prepared.is_rotated_initialized(),
            encoding == Encoding::RaBitQ
        );
        if encoding == Encoding::RaBitQ {
            let expected_rot =
                s3v_index::rabitq::rotate(dim, &s3v_index::coordinates(metric, &query_vec))
                    .unwrap();
            let actual_rot = prepared.rotated_query().expect("initialized q_rot");
            assert_eq!(
                actual_rot.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected_rot.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            );
        }
        assert_hits_bit_identical(&scoped_hits, &unscoped_hits);
        assert_eq!(*scoped_records, *unscoped_records);
    }
}

#[tokio::test]
async fn flat_in_memory_centroid_search_matches_unscoped_bit_for_bit_without_rotating() {
    let dim = 8;
    let id = IndexId {
        tenant: "t-flat".into(),
        index: "idx-flat".into(),
    };
    let query_vec = synthetic_vector(123, dim);

    for metric in [Metric::Cosine, Metric::Euclidean] {
        let schema = IndexSchema {
            version: 1,
            dimension: dim,
            metric,
        };
        let mut base_records = Records::new();
        for idx in 0..s3v_index::MIN_RECORDS {
            let key = format!("doc-{idx:04}");
            let vec = synthetic_vector(idx + 5, dim);
            base_records.insert(key.clone(), make_doc(key, vec, idx as u64 + 1));
        }
        let indexed_through = s3v_index::MIN_RECORDS as u64;
        let view: ProtectedView = Arc::new(TestCheckpointView {
            id: id.clone(),
            schema: schema.clone(),
            packed_flag: false,
            encoding: None,
            clusters_list: None,
            l0_centers: None,
            l1_partitions: HashMap::new(),
            candidate_batches: HashMap::new(),
            rerank_pages: HashMap::new(),
            page_count: 1,
        });
        let make_cache = || {
            let cache = SnapshotCache::new(
                16 * 1024 * 1024,
                Arc::new(StubFactory {
                    base_records: base_records.clone(),
                }),
                Arc::new(UnitObserver),
            );
            let key = CheckpointKey::new(id.clone(), schema.clone(), manifest_ref(indexed_through));
            cache
                .centroid_directories
                .remember(key, Arc::clone(&view), 1024);
            cache
        };
        let snapshot = Snapshot {
            wal_floor: indexed_through,
            schema: schema.clone(),
            manifest: Some(manifest_ref(indexed_through)),
            wal: Vec::new(),
            cursor: indexed_through,
            slot_cut: None,
        };
        let budget =
            SharedWalBatchBudget::with_capacity(4 * 1024 * 1024, Arc::new(UnitObserver)).unwrap();
        let cpu = Arc::new(Semaphore::new(2));
        let workspace =
            SharedCompactWorkspaceBudget::with_capacity(4 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let request = crate::CentroidQuery {
            vector: &query_vec,
            top_k: 6,
            probes: 8,
            filter: None,
        };

        let unscoped_cache = make_cache();
        let (unscoped_hits, unscoped_records) = search_centroid_snapshot(
            &NoopRead,
            &id,
            snapshot.clone(),
            &unscoped_cache,
            &budget,
            cpu.clone(),
            &workspace,
            None,
            request,
        )
        .await
        .unwrap()
        .expect("flat in-memory centroid result");
        assert_eq!(unscoped_hits.len(), 6);

        let prepared = Arc::new(PreparedVectorQuery::new(metric, dim, &query_vec));
        let scoped_cache = make_cache();
        // Run both cold and warm centroids cache passes under the prepared scope.
        for _ in 0..2 {
            let (scoped_hits, scoped_records) =
                with_prepared_vector_query(Arc::clone(&prepared), async {
                    search_centroid_snapshot(
                        &NoopRead,
                        &id,
                        snapshot.clone(),
                        &scoped_cache,
                        &budget,
                        cpu.clone(),
                        &workspace,
                        None,
                        request,
                    )
                    .await
                })
                .await
                .unwrap()
                .expect("scoped flat in-memory centroid result");
            assert!(
                !prepared.is_rotated_initialized(),
                "flat centroid search must never pay RaBitQ FWHT cost"
            );
            assert_hits_bit_identical(&scoped_hits, &unscoped_hits);
            assert_eq!(*scoped_records, *unscoped_records);
        }
    }
}

#[tokio::test]
async fn skip_matched_records_task_local_defaults_false_and_scopes() {
    assert!(!prepared_query::skip_matched_records());

    with_skip_matched_records(true, async {
        assert!(prepared_query::skip_matched_records());
        with_skip_matched_records(false, async {
            assert!(!prepared_query::skip_matched_records());
        })
        .await;
        assert!(prepared_query::skip_matched_records());
    })
    .await;

    assert!(!prepared_query::skip_matched_records());
}

#[tokio::test]
async fn compact_search_skip_matched_records_omits_records_with_identical_hits() {
    let dim = 12;
    let id = IndexId {
        tenant: "t-skip-compact".into(),
        index: "idx-skip-compact".into(),
    };
    let query_vec = synthetic_vector(55, dim);

    for (encoding, metric) in [
        (Encoding::RaBitQ, Metric::Cosine),
        (Encoding::RaBitQ, Metric::Euclidean),
        (Encoding::Int8, Metric::Euclidean),
    ] {
        let schema = IndexSchema {
            version: 1,
            dimension: dim,
            metric,
        };
        let mut docs = Vec::new();
        for idx in 0..10 {
            docs.push(make_doc(
                format!("doc-{idx:02}"),
                synthetic_vector(idx * 13 + 3, dim),
                idx as u64 + 1,
            ));
        }
        docs.sort_by(|a, b| a.document.key.cmp(&b.document.key));
        let center = s3v_index::coordinates(metric, &docs[0].document.vector);
        let payload = encode_with_metric(
            encoding,
            metric,
            &center,
            dim,
            docs.iter().map(|d| (0u32, d)),
        )
        .unwrap();
        let owned = decode_owned(&payload, encoding, dim).unwrap();
        let batch: Arc<dyn ProtectedCandidateBatch> = Arc::new(DecodedCandidateBatch {
            page: owned,
            supports_prepared: encoding == Encoding::RaBitQ,
        });

        let cluster = Cluster {
            center,
            pages: vec![object_ref("cand-0", payload.len() as u64)],
            encoding: Some(encoding),
            rerank_pages: vec![object_ref("rerank-0", 256)],
            filter_terms: None,
            filter_hints: None,
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
            rerank_range_descriptors: Vec::new(),
        };
        let key = CheckpointKey::new(id.clone(), schema.clone(), manifest_ref(docs.len() as u64));
        let view = TestCheckpointView {
            id: id.clone(),
            schema: schema.clone(),
            packed_flag: true,
            encoding: Some(encoding),
            clusters_list: Some(vec![cluster.clone()]),
            l0_centers: None,
            l1_partitions: HashMap::new(),
            candidate_batches: HashMap::from([("cand-0".into(), batch)]),
            rerank_pages: HashMap::from([("rerank-0".into(), docs.clone())]),
            page_count: 1,
        };

        let cache = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(StubFactory {
                base_records: Records::new(),
            }),
            Arc::new(UnitObserver),
        );
        let cpu = Arc::new(Semaphore::new(2));
        let workspace =
            SharedCompactWorkspaceBudget::with_capacity(4 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let clusters = [&cluster];
        let changed = BTreeSet::new();
        let request = crate::CentroidQuery {
            vector: &query_vec,
            top_k: 4,
            probes: 1,
            filter: None,
        };

        let (unscoped_hits, unscoped_records) = search_compact_pages(
            &NoopRead,
            &cache,
            cpu.clone(),
            &workspace,
            &key,
            &view,
            encoding,
            &clusters,
            request,
            Some(8),
            Records::new(),
            &changed,
        )
        .await
        .unwrap();
        assert_eq!(unscoped_hits.len(), 4);
        assert_eq!(unscoped_records.len(), 4);

        let (false_hits, false_records) = with_skip_matched_records(false, async {
            search_compact_pages(
                &NoopRead,
                &cache,
                cpu.clone(),
                &workspace,
                &key,
                &view,
                encoding,
                &clusters,
                request,
                Some(8),
                Records::new(),
                &changed,
            )
            .await
        })
        .await
        .unwrap();
        assert_hits_bit_identical(&false_hits, &unscoped_hits);
        assert_eq!(*false_records, *unscoped_records);

        // Run twice so both cache-miss and cache-hit rerank paths are verified with skip=true.
        for _ in 0..2 {
            let (skipped_hits, skipped_records) = with_skip_matched_records(true, async {
                search_compact_pages(
                    &NoopRead,
                    &cache,
                    cpu.clone(),
                    &workspace,
                    &key,
                    &view,
                    encoding,
                    &clusters,
                    request,
                    Some(8),
                    Records::new(),
                    &changed,
                )
                .await
            })
            .await
            .unwrap();
            assert_hits_bit_identical(&skipped_hits, &unscoped_hits);
            assert!(skipped_records.is_empty());
        }

        // Also verify empty-candidates overlay-only scoring path.
        let mut overlay = Records::new();
        for doc in docs.iter().take(5) {
            overlay.insert(doc.document.key.clone(), doc.clone());
        }
        let (overlay_unscoped_hits, overlay_unscoped_records) = search_compact_pages(
            &NoopRead,
            &cache,
            cpu.clone(),
            &workspace,
            &key,
            &view,
            encoding,
            &[],
            request,
            Some(8),
            overlay.clone(),
            &changed,
        )
        .await
        .unwrap();
        assert_eq!(overlay_unscoped_hits.len(), 4);
        assert_eq!(overlay_unscoped_records.len(), 4);

        let (overlay_false_hits, overlay_false_records) = with_skip_matched_records(false, async {
            search_compact_pages(
                &NoopRead,
                &cache,
                cpu.clone(),
                &workspace,
                &key,
                &view,
                encoding,
                &[],
                request,
                Some(8),
                overlay.clone(),
                &changed,
            )
            .await
        })
        .await
        .unwrap();
        assert_hits_bit_identical(&overlay_false_hits, &overlay_unscoped_hits);
        assert_eq!(*overlay_false_records, *overlay_unscoped_records);

        let (overlay_skipped_hits, overlay_skipped_records) =
            with_skip_matched_records(true, async {
                search_compact_pages(
                    &NoopRead,
                    &cache,
                    cpu.clone(),
                    &workspace,
                    &key,
                    &view,
                    encoding,
                    &[],
                    request,
                    Some(8),
                    overlay,
                    &changed,
                )
                .await
            })
            .await
            .unwrap();
        assert_hits_bit_identical(&overlay_skipped_hits, &overlay_unscoped_hits);
        assert!(overlay_skipped_records.is_empty());
    }
}

#[tokio::test]
async fn hierarchical_filtered_merge_skip_matched_records_omits_records_with_identical_hits() {
    let dim = 12;
    let id = IndexId {
        tenant: "t-hier-skip".into(),
        index: "idx-hier-skip".into(),
    };
    let query_vec = synthetic_vector(77, dim);
    let schema = IndexSchema {
        version: 1,
        dimension: dim,
        metric: Metric::Cosine,
    };

    let mut l0_centers = Vec::new();
    let mut l1_partitions = HashMap::new();
    let mut candidate_batches: HashMap<String, Arc<dyn ProtectedCandidateBatch>> = HashMap::new();
    let mut rerank_pages = HashMap::new();
    let mut seq = 1u64;

    // L0=0 has the closest center to query_vec but only 1 matching record;
    // L0=1 has the remaining matching records so filtered search triggers L0 wave merge.
    for l0 in 0..2 {
        let l0_center_vec = if l0 == 0 {
            query_vec.clone()
        } else {
            query_vec.iter().map(|v| -v).collect()
        };
        l0_centers.push(s3v_index::coordinates(Metric::Cosine, &l0_center_vec));

        let mut docs = Vec::new();
        for d_idx in 0..5 {
            let mut doc = make_doc(
                format!("doc-{l0}-{d_idx:02}"),
                synthetic_vector(l0 * 50 + d_idx + 1, dim),
                seq,
            );
            seq += 1;
            let matches_filter = (l0 == 0 && d_idx == 0) || (l0 == 1 && d_idx < 4);
            doc.document
                .metadata
                .insert("keep".into(), serde_json::Value::Bool(matches_filter));
            docs.push(doc);
        }
        docs.sort_by(|a, b| a.document.key.cmp(&b.document.key));
        let center = s3v_index::coordinates(Metric::Cosine, &docs[0].document.vector);
        let payload = encode_with_metric(
            Encoding::RaBitQ,
            Metric::Cosine,
            &center,
            dim,
            docs.iter().map(|d| (0u32, d)),
        )
        .unwrap();
        let owned = decode_owned(&payload, Encoding::RaBitQ, dim).unwrap();
        let cand_key = format!("cand-hier-l0-{l0}");
        candidate_batches.insert(
            cand_key.clone(),
            Arc::new(DecodedCandidateBatch {
                page: owned,
                supports_prepared: true,
            }),
        );
        let rerank_key = format!("rerank-hier-l0-{l0}");
        rerank_pages.insert(rerank_key.clone(), docs);
        let cluster = Cluster {
            center,
            pages: vec![object_ref(&cand_key, payload.len() as u64)],
            encoding: Some(Encoding::RaBitQ),
            rerank_pages: vec![object_ref(&rerank_key, 256)],
            filter_terms: None,
            filter_hints: None,
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
            rerank_range_descriptors: Vec::new(),
        };
        l1_partitions.insert(
            l0,
            Arc::new(HierarchicalL1Partition::new(
                l0,
                vec![cluster],
                Some(Encoding::RaBitQ),
                true,
            )),
        );
    }

    let indexed_through = seq - 1;
    let view: ProtectedView = Arc::new(TestCheckpointView {
        id: id.clone(),
        schema: schema.clone(),
        packed_flag: true,
        encoding: Some(Encoding::RaBitQ),
        clusters_list: None,
        l0_centers: Some(l0_centers),
        l1_partitions,
        candidate_batches,
        rerank_pages,
        page_count: 1,
    });
    let make_cache = || {
        let cache = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(StubFactory {
                base_records: Records::new(),
            }),
            Arc::new(UnitObserver),
        );
        let key = CheckpointKey::new(id.clone(), schema.clone(), manifest_ref(indexed_through));
        cache
            .centroid_directories
            .remember(key, Arc::clone(&view), 1024);
        cache
    };
    let snapshot = Snapshot {
        wal_floor: indexed_through,
        schema: schema.clone(),
        manifest: Some(manifest_ref(indexed_through)),
        wal: Vec::new(),
        cursor: indexed_through,
        slot_cut: None,
    };
    let budget =
        SharedWalBatchBudget::with_capacity(4 * 1024 * 1024, Arc::new(UnitObserver)).unwrap();
    let cpu = Arc::new(Semaphore::new(2));
    let workspace =
        SharedCompactWorkspaceBudget::with_capacity(4 * 1024 * 1024, Arc::new(UnitObserver))
            .unwrap();
    let filter = s3v_filter::Filter::Eq {
        field: "keep".into(),
        value: serde_json::Value::Bool(true),
    };
    let request = crate::CentroidQuery {
        vector: &query_vec,
        top_k: 4,
        probes: 1,
        filter: Some(&filter),
    };

    let (unscoped_hits, unscoped_records) = with_hierarchical_l0_probes(1, async {
        search_centroid_snapshot(
            &NoopRead,
            &id,
            snapshot.clone(),
            &make_cache(),
            &budget,
            cpu.clone(),
            &workspace,
            Some(8),
            request,
        )
        .await
    })
    .await
    .unwrap()
    .expect("filtered hierarchical search result");
    assert_eq!(unscoped_hits.len(), 4);
    assert_eq!(unscoped_records.len(), 4);
    assert!(unscoped_hits.iter().any(|h| h.key.starts_with("doc-0-")));
    assert!(unscoped_hits.iter().any(|h| h.key.starts_with("doc-1-")));

    let (false_hits, false_records) = with_hierarchical_l0_probes(1, async {
        with_skip_matched_records(false, async {
            search_centroid_snapshot(
                &NoopRead,
                &id,
                snapshot.clone(),
                &make_cache(),
                &budget,
                cpu.clone(),
                &workspace,
                Some(8),
                request,
            )
            .await
        })
        .await
    })
    .await
    .unwrap()
    .expect("filtered hierarchical false-scope result");
    assert_hits_bit_identical(&false_hits, &unscoped_hits);
    assert_eq!(*false_records, *unscoped_records);

    let (skipped_hits, skipped_records) = with_hierarchical_l0_probes(1, async {
        with_skip_matched_records(true, async {
            search_centroid_snapshot(
                &NoopRead,
                &id,
                snapshot,
                &make_cache(),
                &budget,
                cpu.clone(),
                &workspace,
                Some(8),
                request,
            )
            .await
        })
        .await
    })
    .await
    .unwrap()
    .expect("filtered hierarchical skip-records result");
    assert_hits_bit_identical(&skipped_hits, &unscoped_hits);
    assert!(skipped_records.is_empty());
}

#[tokio::test]
async fn compact_search_rejects_duplicate_candidate_key() {
    let dim = 8;
    let id = IndexId {
        tenant: "t-dup".into(),
        index: "idx-dup".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: dim,
        metric: Metric::Euclidean,
    };
    let query_vec = synthetic_vector(31, dim);

    let doc_a1 = make_doc("dup-key".into(), synthetic_vector(1, dim), 1);
    let doc_a2 = make_doc("dup-key".into(), synthetic_vector(1, dim), 2);
    let center = s3v_index::coordinates(Metric::Euclidean, &doc_a1.document.vector);

    let payload0 = encode_with_metric(
        Encoding::Int8,
        Metric::Euclidean,
        &center,
        dim,
        std::iter::once((0u32, &doc_a1)),
    )
    .unwrap();
    let payload1 = encode_with_metric(
        Encoding::Int8,
        Metric::Euclidean,
        &center,
        dim,
        std::iter::once((0u32, &doc_a2)),
    )
    .unwrap();

    let c0 = Cluster {
        center: center.clone(),
        pages: vec![object_ref("cand-0", payload0.len() as u64)],
        encoding: Some(Encoding::Int8),
        rerank_pages: vec![object_ref("rerank-0", 128)],
        filter_terms: None,
        filter_hints: None,
        colocated_rerank: false,
        columnar_rerank_meta: Vec::new(),
        posting_row_offsets: Vec::new(),
        rerank_range_descriptors: Vec::new(),
    };
    let c1 = Cluster {
        center,
        pages: vec![object_ref("cand-1", payload1.len() as u64)],
        encoding: Some(Encoding::Int8),
        rerank_pages: vec![object_ref("rerank-1", 128)],
        filter_terms: None,
        filter_hints: None,
        colocated_rerank: false,
        columnar_rerank_meta: Vec::new(),
        posting_row_offsets: Vec::new(),
        rerank_range_descriptors: Vec::new(),
    };
    let key = CheckpointKey::new(id.clone(), schema.clone(), manifest_ref(2));
    let view = TestCheckpointView {
        id,
        schema,
        packed_flag: true,
        encoding: Some(Encoding::Int8),
        clusters_list: Some(vec![c0.clone(), c1.clone()]),
        l0_centers: None,
        l1_partitions: HashMap::new(),
        candidate_batches: HashMap::from([
            (
                "cand-0".into(),
                Arc::new(DecodedCandidateBatch {
                    page: decode_owned(&payload0, Encoding::Int8, dim).unwrap(),
                    supports_prepared: false,
                }) as Arc<dyn ProtectedCandidateBatch>,
            ),
            (
                "cand-1".into(),
                Arc::new(DecodedCandidateBatch {
                    page: decode_owned(&payload1, Encoding::Int8, dim).unwrap(),
                    supports_prepared: false,
                }) as Arc<dyn ProtectedCandidateBatch>,
            ),
        ]),
        rerank_pages: HashMap::from([
            ("rerank-0".into(), vec![doc_a1]),
            ("rerank-1".into(), vec![doc_a2]),
        ]),
        page_count: 1,
    };

    let cache = SnapshotCache::new(
        8 * 1024 * 1024,
        Arc::new(StubFactory {
            base_records: Records::new(),
        }),
        Arc::new(UnitObserver),
    );
    let cpu = Arc::new(Semaphore::new(2));
    let workspace =
        SharedCompactWorkspaceBudget::with_capacity(4 * 1024 * 1024, Arc::new(UnitObserver))
            .unwrap();
    let clusters = [&c0, &c1];
    let changed = BTreeSet::new();
    let request = crate::CentroidQuery {
        vector: &query_vec,
        top_k: 4,
        probes: 2,
        filter: None,
    };

    // Run twice to exercise both cache-miss and cache-hit duplicate detection.
    for _ in 0..2 {
        let err = search_compact_pages(
            &NoopRead,
            &cache,
            cpu.clone(),
            &workspace,
            &key,
            &view,
            Encoding::Int8,
            &clusters,
            request,
            Some(8),
            Records::new(),
            &changed,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, Error::Corrupt(ref msg) if msg == "duplicate compact candidate key"),
            "unexpected error: {err:?}"
        );
    }
}

#[tokio::test]
async fn compact_search_partial_ranking_expands_past_probes_on_empty_clusters_with_ties() {
    let dim = 8;
    let id = IndexId {
        tenant: "t-expand".into(),
        index: "idx-expand".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: dim,
        metric: Metric::Euclidean,
    };
    let query_vec = vec![0.0_f32; dim];

    let close_center = vec![1.0_f64; dim];
    let far_center = vec![5.0_f64; dim];

    // c0 and c1 tie at close_center; c2 and c3 tie at far_center.
    // Deleting c0's only key forces probes=1 to expand past sorted_prefix=1 to c1.
    let doc_c0 = make_doc("k-c0".into(), vec![0.5_f32; dim], 1);
    let doc_c1 = make_doc("k-c1".into(), vec![1.0_f32; dim], 2);
    let doc_c2 = make_doc("k-c2".into(), vec![5.0_f32; dim], 3);
    let doc_c3 = make_doc("k-c3".into(), vec![6.0_f32; dim], 4);

    let encode_one = |center: &[f64], doc: &VersionedDocument| {
        let payload = encode_with_metric(
            Encoding::Int8,
            Metric::Euclidean,
            center,
            dim,
            std::iter::once((0u32, doc)),
        )
        .unwrap();
        let batch = Arc::new(DecodedCandidateBatch {
            page: decode_owned(&payload, Encoding::Int8, dim).unwrap(),
            supports_prepared: false,
        }) as Arc<dyn ProtectedCandidateBatch>;
        (payload.len() as u64, batch)
    };

    let (b0_len, b0) = encode_one(&close_center, &doc_c0);
    let (b1_len, b1) = encode_one(&close_center, &doc_c1);
    let (b2_len, b2) = encode_one(&far_center, &doc_c2);
    let (b3_len, b3) = encode_one(&far_center, &doc_c3);

    let make_cluster = |center: Vec<f64>, cand: &str, bytes: u64, rerank: &str| Cluster {
        center,
        pages: vec![object_ref(cand, bytes)],
        encoding: Some(Encoding::Int8),
        rerank_pages: vec![object_ref(rerank, 128)],
        filter_terms: None,
        filter_hints: None,
        colocated_rerank: false,
        columnar_rerank_meta: Vec::new(),
        posting_row_offsets: Vec::new(),
        rerank_range_descriptors: Vec::new(),
    };

    // Place c2/c3 before c1 in input slice so partial selection must separate tied close vs far clusters.
    let c0 = make_cluster(close_center.clone(), "cand-0", b0_len, "rerank-0");
    let c2 = make_cluster(far_center.clone(), "cand-2", b2_len, "rerank-2");
    let c1 = make_cluster(close_center, "cand-1", b1_len, "rerank-1");
    let c3 = make_cluster(far_center, "cand-3", b3_len, "rerank-3");

    let key = CheckpointKey::new(id.clone(), schema.clone(), manifest_ref(4));
    let view = TestCheckpointView {
        id,
        schema,
        packed_flag: true,
        encoding: Some(Encoding::Int8),
        clusters_list: Some(vec![c0.clone(), c2.clone(), c1.clone(), c3.clone()]),
        l0_centers: None,
        l1_partitions: HashMap::new(),
        candidate_batches: HashMap::from([
            ("cand-0".into(), b0),
            ("cand-1".into(), b1),
            ("cand-2".into(), b2),
            ("cand-3".into(), b3),
        ]),
        rerank_pages: HashMap::from([
            ("rerank-0".into(), vec![doc_c0]),
            ("rerank-1".into(), vec![doc_c1]),
            ("rerank-2".into(), vec![doc_c2]),
            ("rerank-3".into(), vec![doc_c3]),
        ]),
        page_count: 1,
    };

    let cache = SnapshotCache::new(
        8 * 1024 * 1024,
        Arc::new(StubFactory {
            base_records: Records::new(),
        }),
        Arc::new(UnitObserver),
    );
    let cpu = Arc::new(Semaphore::new(2));
    let workspace =
        SharedCompactWorkspaceBudget::with_capacity(4 * 1024 * 1024, Arc::new(UnitObserver))
            .unwrap();
    let clusters = [&c0, &c2, &c1, &c3];
    let changed = BTreeSet::from(["k-c0"]);

    let (partial_hits, _) = search_compact_pages(
        &NoopRead,
        &cache,
        cpu.clone(),
        &workspace,
        &key,
        &view,
        Encoding::Int8,
        &clusters,
        crate::CentroidQuery {
            vector: &query_vec,
            top_k: 1,
            probes: 1,
            filter: None,
        },
        Some(8),
        Records::new(),
        &changed,
    )
    .await
    .unwrap();
    assert_eq!(
        partial_hits
            .iter()
            .map(|h| h.key.as_str())
            .collect::<Vec<_>>(),
        vec!["k-c1"]
    );

    // Expanding all the way to top_k=3 also visits c2 before c3 due to tie-break on orig_idx.
    let (expanded_hits, _) = search_compact_pages(
        &NoopRead,
        &cache,
        cpu,
        &workspace,
        &key,
        &view,
        Encoding::Int8,
        &clusters,
        crate::CentroidQuery {
            vector: &query_vec,
            top_k: 3,
            probes: 1,
            filter: None,
        },
        Some(8),
        Records::new(),
        &changed,
    )
    .await
    .unwrap();
    assert_eq!(
        expanded_hits
            .iter()
            .map(|h| h.key.as_str())
            .collect::<Vec<_>>(),
        vec!["k-c1", "k-c2", "k-c3"]
    );
}

#[test]
fn prepared_vector_query_caches_f32_unit_coordinates_and_norm_state() {
    let cosine = PreparedVectorQuery::new(Metric::Cosine, 4, &[3.0, 4.0, 0.0, 0.0]);
    assert!(cosine.is_valid_query());
    assert!((cosine.query_norm().unwrap() - 5.0).abs() < 1e-12);
    let f32s = cosine.coordinates_f32().unwrap();
    assert!((f32s[0] - 0.6).abs() < 1e-6);
    assert!((f32s[1] - 0.8).abs() < 1e-6);

    let zero_cosine = PreparedVectorQuery::new(Metric::Cosine, 4, &[0.0, 0.0, 0.0, 0.0]);
    assert!(!zero_cosine.is_valid_query());
    assert!(zero_cosine.coordinates_f32().is_none());
    assert!(zero_cosine.query_norm().is_none());

    let euclid = PreparedVectorQuery::new(Metric::Euclidean, 3, &[1.5, -2.0, 4.0]);
    assert!(euclid.is_valid_query());
    assert!(euclid.query_norm().is_none());
    assert_eq!(euclid.inv_query_norm(), 1.0);
    assert_eq!(euclid.coordinates_f32().unwrap(), &[1.5, -2.0, 4.0]);
}

#[tokio::test]
async fn prevalidated_inv_norm_for_requires_valid_matching_pointer_alias_and_preserves_errors() {
    let cosine_vec = vec![3.0_f32, 4.0, 0.0, 0.0];
    let cosine_schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Cosine,
    };
    let cosine_prepared = Arc::new(PreparedVectorQuery::new(Metric::Cosine, 4, &cosine_vec));
    let expected_inv_norm = 1.0 / crate::vector_l2_norm(&cosine_vec);
    assert_eq!(
        cosine_prepared.inv_query_norm().to_bits(),
        expected_inv_norm.to_bits()
    );
    assert_eq!(
        cosine_prepared
            .prevalidated_inv_norm_for(&cosine_schema, cosine_prepared.vector())
            .map(f64::to_bits),
        Some(expected_inv_norm.to_bits())
    );
    // Identical float contents in a separate allocation must NOT pointer-match.
    assert!(
        cosine_prepared
            .prevalidated_inv_norm_for(&cosine_schema, &cosine_vec)
            .is_none()
    );
    let cloned_cosine = cosine_prepared.vector().to_vec();
    assert!(
        cosine_prepared
            .prevalidated_inv_norm_for(&cosine_schema, &cloned_cosine)
            .is_none()
    );

    let euclid_vec = vec![1.5_f32, -2.0, 4.0, 0.5];
    let euclid_schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Euclidean,
    };
    let euclid_prepared = Arc::new(PreparedVectorQuery::new(Metric::Euclidean, 4, &euclid_vec));
    assert_eq!(euclid_prepared.inv_query_norm(), 1.0);
    assert_eq!(
        euclid_prepared.prevalidated_inv_norm_for(&euclid_schema, euclid_prepared.vector()),
        Some(1.0)
    );
    assert!(
        euclid_prepared
            .prevalidated_inv_norm_for(&euclid_schema, &euclid_vec)
            .is_none()
    );

    // Schema mismatch or invalid schema must reject fast path.
    assert!(
        cosine_prepared
            .prevalidated_inv_norm_for(&euclid_schema, cosine_prepared.vector())
            .is_none()
    );
    let wrong_version_schema = IndexSchema {
        version: FORMAT_VERSION + 1,
        dimension: 4,
        metric: Metric::Cosine,
    };
    assert!(
        cosine_prepared
            .prevalidated_inv_norm_for(&wrong_version_schema, cosine_prepared.vector())
            .is_none()
    );
    let wrong_dim_schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Cosine,
    };
    assert!(
        cosine_prepared
            .prevalidated_inv_norm_for(&wrong_dim_schema, cosine_prepared.vector())
            .is_none()
    );

    let docs = BTreeMap::from([
        (
            "d1".into(),
            make_doc("d1".into(), vec![3.0, 4.0, 0.0, 0.0], 1),
        ),
        (
            "d2".into(),
            make_doc("d2".into(), vec![0.0, 1.0, 2.0, 3.0], 2),
        ),
    ]);
    let invalid_filter = s3v_filter::Filter::And { filters: vec![] };

    // Scoped pointer-matched query still rejects invalid top_k and invalid filter.
    with_prepared_vector_query(Arc::clone(&cosine_prepared), async {
        let unscoped_hits =
            crate::exact_search(&cosine_schema, &docs, &cosine_vec, 2, None).unwrap();
        let scoped_hits =
            crate::exact_search(&cosine_schema, &docs, cosine_prepared.vector(), 2, None).unwrap();
        assert_hits_bit_identical(&scoped_hits, &unscoped_hits);

        let inv_top_k_zero =
            crate::prepare_query_ranking(&cosine_schema, cosine_prepared.vector(), 0, None)
                .unwrap_err();
        assert!(matches!(inv_top_k_zero, Error::Invalid(ref m) if m == "top_k must be 1..=100"));

        let inv_top_k_high = crate::exact_search(
            &cosine_schema,
            &docs,
            cosine_prepared.vector(),
            crate::MAX_TOP_K + 1,
            None,
        )
        .unwrap_err();
        assert!(matches!(inv_top_k_high, Error::Invalid(ref m) if m == "top_k must be 1..=100"));

        let inv_filter_err = crate::exact_search(
            &cosine_schema,
            &docs,
            cosine_prepared.vector(),
            1,
            Some(&invalid_filter),
        )
        .unwrap_err();
        assert!(matches!(inv_filter_err, Error::Invalid(_)));
    })
    .await;

    // Invalid PreparedVectorQuery instances must return None and still fail prepare_query_ranking / exact_search
    // with invalid-vector error precedence (before top_k or filter errors).
    let invalid_cases = [
        ("nan", Metric::Cosine, 4, vec![f32::NAN, 1.0, 0.0, 0.0]),
        (
            "inf",
            Metric::Euclidean,
            4,
            vec![f32::INFINITY, 1.0, 0.0, 0.0],
        ),
        ("zero_cosine", Metric::Cosine, 4, vec![0.0, 0.0, 0.0, 0.0]),
        ("dim_mismatch", Metric::Cosine, 4, vec![1.0, 0.0]),
    ];
    for (label, metric, dim, vec_data) in invalid_cases {
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: dim,
            metric,
        };
        let invalid_prepared = Arc::new(PreparedVectorQuery::new(metric, dim, &vec_data));
        assert!(
            !invalid_prepared.is_valid_query(),
            "{label}: expected invalid PreparedVectorQuery"
        );
        assert!(
            invalid_prepared
                .prevalidated_inv_norm_for(&schema, invalid_prepared.vector())
                .is_none(),
            "{label}: expected None from prevalidated_inv_norm_for"
        );

        let expected_err = crate::prepare_query_ranking(
            &schema,
            invalid_prepared.vector(),
            0,
            Some(&invalid_filter),
        )
        .unwrap_err()
        .to_string();
        with_prepared_vector_query(Arc::clone(&invalid_prepared), async {
            let ranking_err = crate::prepare_query_ranking(
                &schema,
                invalid_prepared.vector(),
                0,
                Some(&invalid_filter),
            )
            .unwrap_err();
            assert_eq!(
                ranking_err.to_string(),
                expected_err,
                "{label} ranking precedence"
            );

            let search_err =
                crate::exact_search(&schema, &docs, invalid_prepared.vector(), 1, None)
                    .unwrap_err();
            assert_eq!(search_err.to_string(), expected_err, "{label} exact_search");
        })
        .await;
    }
}
