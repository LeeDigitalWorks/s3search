use super::*;
use crate::{
    crypto::{EnvelopeCodec, LocalKeyManager, SecretKey},
    engine::{EngineLimits, FlatCutTrainingOptions},
    metadata::object::ObjectMetadata,
    metrics::{FilteredQueryReport, Metrics},
    model::{Document, FORMAT_VERSION, IndexSchema, Metric, Mutation, ObjectRef},
    storage::{BlobStore, ObjectStoreBlob},
};
use bytes::Bytes;
use object_store::memory::InMemory;
use std::sync::Mutex;

const DIMENSION: usize = 64;
const ORIGIN: [f32; DIMENSION] = [0.0; DIMENSION];

fn filter(name: &str) -> Filter {
    Filter::Eq {
        field: name.into(),
        value: true.into(),
    }
}

fn fixture_document(row: usize, rare: bool) -> Document {
    let mut vector = ORIGIN.to_vec();
    vector[0] = (row % 32) as f32;
    Document {
        key: format!("v-{row:04}"),
        vector,
        text: None,
        metadata: BTreeMap::from([
            ("rare".into(), rare.into()),
            ("broad".into(), true.into()),
            ("padding".into(), "x".repeat(6000).into()),
        ]),
    }
}

#[tokio::test]
async fn planner_and_forced_routes_share_a_scaled_cut_with_wal_updates() {
    let backend = Arc::new(InMemory::new());
    let id = IndexId {
        tenant: "synthetic".into(),
        index: "planner".into(),
    };
    let keys = LocalKeyManager::new(
        id.tenant.clone(),
        "planner-test".into(),
        SecretKey::new([7; 32]),
    )
    .unwrap();
    let codec = Arc::new(EnvelopeCodec::with_cpu_budget(
        Arc::new(keys),
        Arc::new(tokio::sync::Semaphore::new(
            EngineLimits::default().cpu_tasks,
        )),
    ));
    let metadata =
        Arc::new(ObjectMetadata::new(backend.clone(), "route_plan", Some(codec.clone())).unwrap());
    let blobs = Arc::new(ObjectStoreBlob::new(backend).with_encryption(codec));
    let mut options = FlatCutTrainingOptions::default();
    options.trainer.target_posting_bytes = 224 * 1024;
    let writer_engine = Engine::new(metadata.clone(), blobs.clone())
        .with_scaled_flat_centroids(options)
        .unwrap();
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: DIMENSION,
        metric: Metric::Euclidean,
    };
    writer_engine
        .create_index(&principal, &id, &schema)
        .await
        .unwrap();
    let writer = writer_engine
        .claim_writer(&principal, &id, "writer")
        .await
        .unwrap();
    for start in (0..s3v_index::MIN_RECORDS).step_by(32) {
        let mutations = (start..start + 32)
            .map(|row| Mutation::Upsert {
                document: fixture_document(row, row < 64),
            })
            .collect();
        writer_engine
            .apply(
                &principal,
                &id,
                &writer,
                &format!("batch-{start}"),
                mutations,
            )
            .await
            .unwrap();
    }
    let manifest = writer_engine
        .checkpoint(&principal, &id, &writer, 0)
        .await
        .unwrap();
    let replacement = Document {
        vector: ORIGIN.to_vec(),
        ..fixture_document(240, true)
    };
    let tail = writer_engine
        .apply(
            &principal,
            &id,
            &writer,
            "tail",
            vec![
                Mutation::Delete {
                    key: fixture_document(0, true).key,
                },
                Mutation::Upsert {
                    document: fixture_document(32, false),
                },
                Mutation::Upsert {
                    document: replacement.clone(),
                },
            ],
        )
        .await
        .unwrap();

    let reports = Arc::new(Mutex::new(Vec::<FilteredQueryReport>::new()));
    let metrics = Arc::new(Metrics::default());
    let capture = reports.clone();
    metrics.set_filtered_query_observer(Some(Arc::new(move |report| {
        capture.lock().unwrap().push(report);
    })));
    let reader = |mode, probes| {
        Engine::with_metrics(metadata.clone(), blobs.clone(), metrics.clone())
            .with_vector_only_checkpoints(true)
            .with_uncached_centroid_reads(probes, 4)
            .with_filtered_query_route(mode)
    };
    let rare = filter("rare");
    let broad = filter("broad");
    let exact = reader(FilteredQueryRoute::Exact, 0);
    let (expected, expected_records) = exact
        .query_vector_documents(
            &principal,
            &id,
            &ORIGIN,
            5,
            Some(&rare),
            &mut VectorReadStage::default(),
        )
        .await
        .unwrap();
    assert_eq!(expected.cursor, tail.last_sequence);
    assert_eq!(expected.hits[0].key, replacement.key);
    assert_eq!(expected_records[&replacement.key].document, replacement);
    assert!(!expected_records.contains_key("v-0000"));
    assert!(!expected_records.contains_key("v-0032"));

    for mode in [FilteredQueryRoute::Ann, FilteredQueryRoute::Planner] {
        let (result, records) = reader(mode, 64)
            .query_vector_documents(
                &principal,
                &id,
                &ORIGIN,
                5,
                Some(&rare),
                &mut VectorReadStage::default(),
            )
            .await
            .unwrap();
        assert_eq!(result.cursor, expected.cursor);
        assert_eq!(result.hits, expected.hits);
        assert_eq!(records, expected_records);
    }
    let (result, _) = reader(FilteredQueryRoute::Planner, 1)
        .query_vector_documents(
            &principal,
            &id,
            &ORIGIN,
            5,
            Some(&broad),
            &mut VectorReadStage::default(),
        )
        .await
        .unwrap();
    assert_eq!(result.cursor, expected.cursor);
    assert_eq!(result.hits.len(), 5);
    assert!(result.hits.iter().all(|hit| hit.key != "v-0000"));
    let (fixed, _) = reader(FilteredQueryRoute::Ann, 1)
        .query_vector_documents(
            &principal,
            &id,
            &ORIGIN,
            5,
            Some(&broad),
            &mut VectorReadStage::default(),
        )
        .await
        .unwrap();
    assert_eq!(fixed.hits, result.hits);

    reader(FilteredQueryRoute::Planner, 64)
        .query_vector_documents(
            &principal,
            &id,
            &ORIGIN,
            5,
            Some(&broad),
            &mut VectorReadStage::default(),
        )
        .await
        .unwrap();

    {
        let reports = reports.lock().unwrap();
        assert_eq!(reports.len(), 6);
        assert_eq!(reports[0].route, ObservedRoute::PackedExact);
        assert_eq!(reports[1].route, ObservedRoute::FixedAnn);
        let selected = &reports[2];
        assert_eq!(selected.route, ObservedRoute::PackedExact);
        let packed = selected.packed_estimate.unwrap();
        let ann = selected.ann_estimate.unwrap();
        assert_eq!(packed.pages, 1);
        assert!(packed.pages < ann.pages && packed.bytes < ann.bytes);
        assert!(packed.eligible_rows_upper_bound >= 63);
        // Only the authenticated manifest, canonical pages and live WAL are needed.
        assert_eq!(selected.actual.object_gets as usize, packed.object_gets + 1);
        assert_eq!(reports[3].route, ObservedRoute::FixedAnn);
        assert_eq!(reports[3].actual, reports[4].actual);

        // The broad filter accepts all live rows and these 64 starting groups
        // cover the entire trained directory. Repeated metadata and zero
        // coordinates compress well enough to invalidate a stored-byte bound.
        let ann = reports[5].ann_estimate.unwrap();
        assert!(ann.pages < 64);
        let live = (s3v_index::MIN_RECORDS - 1) as u64;
        assert!(ann.bytes / (DIMENSION * size_of::<f32>()) as u64 + 3 < live);
        assert!(ann.eligible_rows_upper_bound >= live);
    }

    for error in [
        Error::Dependency("test provider failure".into()),
        Error::Corrupt("test manifest integrity failure".into()),
    ] {
        let expected = error.to_string();
        let faulty = Arc::new(FaultyBlob {
            inner: blobs.clone(),
            manifest: manifest.object.clone(),
            error: Mutex::new(Some(error)),
        });
        let planner = Engine::new(metadata.clone(), faulty)
            .with_vector_only_checkpoints(true)
            .with_uncached_centroid_reads(64, 4)
            .with_filtered_query_route(FilteredQueryRoute::Planner);
        let mut stage = VectorReadStage::default();
        assert_eq!(
            planner
                .query_vector_documents(&principal, &id, &ORIGIN, 5, Some(&rare), &mut stage)
                .await
                .err()
                .unwrap()
                .to_string(),
            expected
        );
        assert!(matches!(stage, VectorReadStage::Search));
    }

    let stored: serde_json::Value =
        serde_json::from_slice(&blobs.get(&manifest.object).await.unwrap()).unwrap();
    let center: ObjectRef =
        serde_json::from_value(stored["scaled_flat"]["centers"][0].clone()).unwrap();
    for mode in [FilteredQueryRoute::Planner, FilteredQueryRoute::Ann] {
        let faulty = Arc::new(FaultyBlob {
            inner: blobs.clone(),
            manifest: center.clone(),
            error: Mutex::new(Some(Error::Corrupt(
                "test external center integrity failure".into(),
            ))),
        });
        let reader = Engine::new(metadata.clone(), faulty)
            .with_vector_only_checkpoints(true)
            .with_uncached_centroid_reads(64, 4)
            .with_filtered_query_route(mode);
        let result = reader
            .query_vector_documents(
                &principal,
                &id,
                &ORIGIN,
                5,
                Some(&rare),
                &mut VectorReadStage::default(),
            )
            .await;
        if mode == FilteredQueryRoute::Planner {
            let (result, records) = result.unwrap();
            assert_eq!(result.hits, expected.hits);
            assert_eq!(records, expected_records);
        } else {
            assert!(matches!(result, Err(Error::Corrupt(_))));
        }
    }

    let planner = reader(FilteredQueryRoute::Planner, 64);
    let _admission = planner
        .operations
        .acquire_many(planner.operations.available_permits() as u32)
        .await
        .unwrap();
    assert!(matches!(
        planner
            .query_vector_documents(
                &principal,
                &id,
                &ORIGIN,
                5,
                Some(&rare),
                &mut VectorReadStage::default()
            )
            .await,
        Err(Error::Capacity(_))
    ));
}

struct FaultyBlob {
    inner: Arc<ObjectStoreBlob>,
    manifest: ObjectRef,
    error: Mutex<Option<Error>>,
}

#[async_trait::async_trait]
impl BlobStore for FaultyBlob {
    async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
        self.inner.put(key, bytes).await
    }

    async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
        if *reference == self.manifest
            && let Some(error) = self.error.lock().unwrap().take()
        {
            return Err(error);
        }
        self.inner.get(reference).await
    }
}

#[tokio::test]
async fn missing_forced_route_errors_while_planner_can_fall_back() {
    let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
    let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
    let id = IndexId {
        tenant: "synthetic".into(),
        index: "uncheckpointed".into(),
    };
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let engine = Engine::new(metadata, blobs)
        .with_vector_only_checkpoints(true)
        .with_uncached_centroid_reads(4, 4);
    engine
        .create_index(
            &principal,
            &id,
            &IndexSchema {
                version: FORMAT_VERSION,
                dimension: 1,
                metric: Metric::Euclidean,
            },
        )
        .await
        .unwrap();
    let filter = filter("rare");
    let engine = engine.with_filtered_query_route(FilteredQueryRoute::Planner);
    let (result, _) = engine
        .query_vector_documents(
            &principal,
            &id,
            &[0.0],
            1,
            Some(&filter),
            &mut VectorReadStage::default(),
        )
        .await
        .unwrap();
    assert!(result.hits.is_empty());
    let engine = engine.with_filtered_query_route(FilteredQueryRoute::Exact);
    assert!(matches!(
        engine.query_vector_documents(&principal, &id, &[0.0], 1, Some(&filter), &mut VectorReadStage::default()).await,
        Err(Error::Invalid(message)) if message.contains("packed exact query route unavailable")
    ));
    let engine = engine.with_filtered_query_route(FilteredQueryRoute::Ann);
    assert!(matches!(
        engine.query_vector_documents(&principal, &id, &[0.0], 1, Some(&filter), &mut VectorReadStage::default()).await,
        Err(Error::Invalid(message)) if message.contains("fixed ANN query route unavailable")
    ));
}

#[tokio::test]
async fn query_reports_missing_cut_and_completes_without_a_wall_clock_lease() {
    use crate::metadata::{Clock, memory::MemoryMetadata};
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TestClock(AtomicU64);
    impl Clock for TestClock {
        fn now_ms(&self) -> Result<u64> {
            Ok(self.0.load(Ordering::SeqCst))
        }
    }
    struct ExpiringBlob {
        inner: ObjectStoreBlob,
        clock: Arc<TestClock>,
    }
    #[async_trait::async_trait]
    impl BlobStore for ExpiringBlob {
        async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
            self.inner.put(key, bytes).await
        }
        async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
            self.clock.0.store(120_001, Ordering::SeqCst);
            self.inner.get(reference).await
        }
    }

    let id = IndexId {
        tenant: "synthetic".into(),
        index: "query_read_stages".into(),
    };
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let clock = Arc::new(TestClock(AtomicU64::new(1)));
    let metadata = Arc::new(MemoryMetadata::with_clock(clock.clone()));
    let engine = Engine::new(
        metadata,
        Arc::new(ExpiringBlob {
            inner: ObjectStoreBlob::new(Arc::new(InMemory::new())),
            clock,
        }),
    );
    let mut stage = VectorReadStage::default();
    assert!(matches!(
        engine
            .query_vector_documents(&principal, &id, &[0.0], 1, None, &mut stage)
            .await,
        Err(Error::NotFound)
    ));
    assert!(matches!(stage, VectorReadStage::SelectSnapshot));

    engine
        .create_index(
            &principal,
            &id,
            &IndexSchema {
                version: FORMAT_VERSION,
                dimension: 1,
                metric: Metric::Euclidean,
            },
        )
        .await
        .unwrap();
    let writer = engine
        .claim_writer(&principal, &id, "writer")
        .await
        .unwrap();
    engine
        .apply(
            &principal,
            &id,
            &writer,
            "append",
            vec![Mutation::Delete {
                key: "missing".into(),
            }],
        )
        .await
        .unwrap();

    let mut stage = VectorReadStage::default();
    let (result, _) = engine
        .query_vector_documents(&principal, &id, &[0.0], 1, None, &mut stage)
        .await
        .unwrap();
    assert_eq!(result.cursor, 1);
    assert!(result.hits.is_empty());
}

#[allow(dead_code)]
#[path = "../../../tests/support/object_coordinator.rs"]
mod object_coordinator;
use object_coordinator::TestStore;

fn checkpoint_load_count(metrics: &Metrics, event: &str) -> u64 {
    let prefix = format!("s3search_checkpoint_loads_total{{event=\"{event}\"}} ");
    String::from_utf8(metrics.encode_for_test().unwrap())
        .unwrap()
        .lines()
        .find_map(|line| line.strip_prefix(&prefix))
        .expect("registered checkpoint-load event must be present")
        .parse()
        .unwrap()
}

async fn query_packed_hit(
    reader: &Engine,
    principal: &Principal,
    id: &IndexId,
    backend: &TestStore,
    reports: &Mutex<Vec<FilteredQueryReport>>,
    expected: &Document,
    cursor: u64,
) -> FilteredQueryReport {
    let roots_before = backend.stats().root_get_calls;
    let report_count = reports.lock().unwrap().len();
    let (result, records) = reader
        .query_vector_documents(
            principal,
            id,
            &[0.0, 0.0],
            1,
            None,
            &mut VectorReadStage::default(),
        )
        .await
        .unwrap();
    assert_eq!(backend.stats().root_get_calls, roots_before + 1);
    assert_eq!(result.cursor, cursor);
    assert_eq!(result.hits.len(), 1);
    assert_eq!(result.hits[0].key, expected.key);
    assert_eq!(records[&expected.key].document, *expected);
    let mut reports = reports.lock().unwrap();
    assert_eq!(reports.len(), report_count + 1);
    let report = reports.pop().unwrap();
    assert_eq!(report.route, ObservedRoute::PackedExact);
    report
}

#[tokio::test]
async fn shared_packed_manifest_warm_rechecks_current_root() {
    use crate::metadata::Metadata as _;

    let backend = Arc::new(TestStore::wrapping(Arc::new(InMemory::new())));
    let metadata =
        Arc::new(ObjectMetadata::new(backend.clone(), "shared_packed_manifest", None).unwrap());
    let blobs = Arc::new(ObjectStoreBlob::new(backend.clone()));
    let id = IndexId {
        tenant: "synthetic".into(),
        index: "shared-packed-manifest".into(),
    };
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let writer_engine =
        Engine::new(metadata.clone(), blobs.clone()).with_vector_only_checkpoints(true);
    writer_engine
        .create_index(
            &principal,
            &id,
            &IndexSchema {
                version: FORMAT_VERSION,
                dimension: 2,
                metric: Metric::Euclidean,
            },
        )
        .await
        .unwrap();
    let writer = writer_engine
        .claim_writer(&principal, &id, "writer")
        .await
        .unwrap();
    let anchor = Document {
        key: "anchor".into(),
        vector: vec![1.0, 0.0],
        text: None,
        metadata: BTreeMap::new(),
    };
    let archived = Document {
        key: "archived".into(),
        vector: vec![8.0, 0.0],
        text: None,
        metadata: BTreeMap::new(),
    };
    writer_engine
        .apply(
            &principal,
            &id,
            &writer,
            "base",
            vec![
                Mutation::Upsert {
                    document: anchor.clone(),
                },
                Mutation::Upsert {
                    document: archived.clone(),
                },
            ],
        )
        .await
        .unwrap();
    let first_manifest = writer_engine
        .checkpoint(&principal, &id, &writer, 0)
        .await
        .unwrap();
    assert_eq!(first_manifest.generation, 1);
    assert_eq!(first_manifest.indexed_through, 2);
    let first_tail = Document {
        key: "tail".into(),
        vector: vec![2.0, 0.0],
        text: None,
        metadata: BTreeMap::new(),
    };
    let first_tail_commit = writer_engine
        .apply(
            &principal,
            &id,
            &writer,
            "tail-1",
            vec![Mutation::Upsert {
                document: first_tail.clone(),
            }],
        )
        .await
        .unwrap();

    let reports = Arc::new(Mutex::new(Vec::<FilteredQueryReport>::new()));
    let metrics = Arc::new(Metrics::default());
    let capture = reports.clone();
    metrics.set_filtered_query_observer(Some(Arc::new(move |report| {
        capture.lock().unwrap().push(report);
    })));
    let reader = Engine::with_metrics(metadata.clone(), blobs, metrics.clone())
        .with_vector_only_checkpoints(true)
        .with_filtered_query_route(FilteredQueryRoute::Exact)
        .with_checkpoint_cache(1024 * 1024)
        .with_shared_checkpoint_loads(false);

    let cold = query_packed_hit(
        &reader,
        &principal,
        &id,
        &backend,
        &reports,
        &anchor,
        first_tail_commit.last_sequence,
    )
    .await;
    let page_count = cold.actual.pages;
    assert!(page_count > 0);
    assert_eq!(cold.actual.object_gets, page_count + 2);
    assert_eq!(checkpoint_load_count(&metrics, "packed_manifest_fetch"), 1);
    assert_eq!(
        checkpoint_load_count(&metrics, "packed_page_fetch"),
        page_count
    );

    for _ in 0..2 {
        let pages_before = checkpoint_load_count(&metrics, "packed_page_fetch");
        let warm = query_packed_hit(
            &reader,
            &principal,
            &id,
            &backend,
            &reports,
            &anchor,
            first_tail_commit.last_sequence,
        )
        .await;
        assert_eq!(warm.actual.pages, page_count);
        assert_eq!(warm.actual.object_gets, page_count);
        assert_eq!(checkpoint_load_count(&metrics, "packed_manifest_fetch"), 1);
        assert_eq!(
            checkpoint_load_count(&metrics, "packed_page_fetch"),
            pages_before + page_count
        );
    }

    let replacement = Document {
        vector: vec![0.0, 0.0],
        ..first_tail
    };
    let replacement_commit = writer_engine
        .apply(
            &principal,
            &id,
            &writer,
            "tail-2",
            vec![Mutation::Upsert {
                document: replacement.clone(),
            }],
        )
        .await
        .unwrap();
    let advanced = metadata.snapshot(&id).await.unwrap();
    assert_eq!(advanced.manifest.as_ref(), Some(&first_manifest));
    assert_eq!(advanced.cursor, replacement_commit.last_sequence);
    let pages_before = checkpoint_load_count(&metrics, "packed_page_fetch");
    let advanced_query = query_packed_hit(
        &reader,
        &principal,
        &id,
        &backend,
        &reports,
        &replacement,
        replacement_commit.last_sequence,
    )
    .await;
    assert_eq!(advanced_query.actual.pages, page_count);
    // The original tail is cached, while the newly selected WAL object is fetched once.
    assert_eq!(advanced_query.actual.object_gets, page_count + 1);
    assert_eq!(checkpoint_load_count(&metrics, "packed_manifest_fetch"), 1);
    assert_eq!(
        checkpoint_load_count(&metrics, "packed_page_fetch"),
        pages_before + page_count
    );

    let second_manifest = writer_engine
        .checkpoint(&principal, &id, &writer, 1)
        .await
        .unwrap();
    assert_eq!(second_manifest.generation, 2);
    assert_eq!(
        second_manifest.indexed_through,
        replacement_commit.last_sequence
    );
    assert_ne!(second_manifest, first_manifest);
    let pages_before = checkpoint_load_count(&metrics, "packed_page_fetch");
    let second_generation = query_packed_hit(
        &reader,
        &principal,
        &id,
        &backend,
        &reports,
        &replacement,
        replacement_commit.last_sequence,
    )
    .await;
    assert!(second_generation.actual.pages > 0);
    assert_eq!(
        second_generation.actual.object_gets,
        second_generation.actual.pages + 1
    );
    assert_eq!(checkpoint_load_count(&metrics, "packed_manifest_fetch"), 2);
    assert_eq!(
        checkpoint_load_count(&metrics, "packed_page_fetch"),
        pages_before + second_generation.actual.pages
    );
    assert!(reports.lock().unwrap().is_empty());
}

#[tokio::test]
async fn planner_scopes_configured_hierarchical_l0_probes() {
    let backend = Arc::new(InMemory::new());
    let id = IndexId {
        tenant: "synthetic".into(),
        index: "hier-l0-scope".into(),
    };
    let metadata = Arc::new(ObjectMetadata::new(backend.clone(), "hier-l0", None).unwrap());
    let blobs = Arc::new(ObjectStoreBlob::new(backend));
    let hier_options = s3v_index::HierarchicalTrainingOptions {
        target_posting_bytes: 512,
        l0_clusters: 4,
        l1_per_l0: 4,
        samples_per_centroid: 16,
        seed: 42,
        ..Default::default()
    };
    let writer_engine = Engine::new(metadata.clone(), blobs.clone())
        .with_hierarchical_ivf(hier_options)
        .unwrap()
        .with_vector_only_checkpoints(true);
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: DIMENSION,
        metric: Metric::Euclidean,
    };
    writer_engine
        .create_index(&principal, &id, &schema)
        .await
        .unwrap();
    let writer = writer_engine
        .claim_writer(&principal, &id, "writer")
        .await
        .unwrap();
    for start in (0..s3v_index::MIN_RECORDS).step_by(32) {
        let mutations = (start..start + 32)
            .map(|row| {
                let mut doc = fixture_document(row, row % 4 == 0);
                doc.vector[1] = (row % 8) as f32 * 5.0;
                Mutation::Upsert { document: doc }
            })
            .collect();
        writer_engine
            .apply(
                &principal,
                &id,
                &writer,
                &format!("hbatch-{start}"),
                mutations,
            )
            .await
            .unwrap();
    }
    writer_engine
        .checkpoint(&principal, &id, &writer, 0)
        .await
        .unwrap();

    let rare = filter("rare");
    let mut estimates = Vec::new();
    for l0_probes in [1usize, 3] {
        let reports = Arc::new(Mutex::new(Vec::<FilteredQueryReport>::new()));
        let capture = Arc::clone(&reports);
        let metrics = Arc::new(Metrics::default());
        metrics.set_filtered_query_observer(Some(Arc::new(move |report| {
            capture.lock().unwrap().push(report);
        })));
        let reader = Engine::with_metrics(metadata.clone(), blobs.clone(), metrics)
            .with_vector_only_checkpoints(true)
            .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
            .with_hierarchical_l0_probes(l0_probes)
            .unwrap()
            .with_centroid_probes(16)
            .with_filtered_query_route(FilteredQueryRoute::Planner);
        // Warm the reader's hierarchical L1 partition cache via the initial query, then clear
        // captured reports so the second query runs with warm L1 partition metadata in cache.
        let _ = reader
            .query_vector_documents(
                &principal,
                &id,
                &ORIGIN,
                5,
                Some(&rare),
                &mut VectorReadStage::default(),
            )
            .await
            .unwrap();
        reports.lock().unwrap().clear();
        let _ = reader
            .query_vector_documents(
                &principal,
                &id,
                &ORIGIN,
                5,
                Some(&rare),
                &mut VectorReadStage::default(),
            )
            .await
            .unwrap();
        let taken = reports.lock().unwrap();
        assert_eq!(taken.len(), 1);
        estimates.push(taken[0].ann_estimate.expect("hierarchical ann_estimate"));
    }
    assert!(
        estimates[1].pages > estimates[0].pages,
        "expected l0_probes=3 ann_estimate pages ({}) > l0_probes=1 ({})",
        estimates[1].pages,
        estimates[0].pages
    );
}
