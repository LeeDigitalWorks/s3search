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
    assert!(active_prepared_query(Metric::Cosine, dim, dim).is_none());

    let prepared = Arc::new(PreparedVectorQuery::new(Metric::Cosine, dim, &query));
    with_prepared_vector_query(Arc::clone(&prepared), async {
        let matched = active_prepared_query(Metric::Cosine, dim, dim).expect("exact match");
        assert!(Arc::ptr_eq(&matched, &prepared));
        assert!(active_prepared_query(Metric::Euclidean, dim, dim).is_none());
        assert!(active_prepared_query(Metric::Cosine, dim + 4, dim).is_none());
        assert!(active_prepared_query(Metric::Cosine, dim, dim - 1).is_none());
    })
    .await;

    assert!(active_prepared_query(Metric::Cosine, dim, dim).is_none());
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
