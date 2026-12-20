use crate::{checkpoint, model::*, query};
use std::sync::Arc;

#[test]
fn decoded_wal_batch_metrics_use_fixed_labels_and_exact_deltas() {
    use std::sync::Arc;
    let metrics = Arc::new(crate::metrics::Metrics::default());
    let budget = super::decoded_wal_batch_budget(64, metrics.clone()).unwrap();
    assert_eq!(budget.capacity_bytes(), 64);
    assert!(budget.shares_budget_with(&budget.clone()));
    metrics.observe_decoded_wal_batch("admitted");
    metrics.observe_decoded_wal_batch("rejected");
    metrics.observe_decoded_wal_batch("tenant");
    metrics.set_decoded_wal_batch_gauge("tenant", 42);
    metrics.adjust_decoded_wal_batch_reserved(64);
    metrics.adjust_decoded_wal_batch_reserved(-64);
    let text = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
    for expected in [
        "s3search_decoded_wal_batch_bytes{kind=\"capacity_bytes\"} 64\n",
        "s3search_decoded_wal_batch_bytes{kind=\"reserved_bytes\"} 0\n",
        "s3search_decoded_wal_batch_reservations_total{outcome=\"admitted\"} 1\n",
        "s3search_decoded_wal_batch_reservations_total{outcome=\"rejected\"} 1\n",
    ] {
        assert!(text.contains(expected), "missing metric: {expected}");
    }
    assert!(!text.contains("tenant="));
}

#[tokio::test]
async fn checkpoint_load_is_shared_and_surviving_reader_retries_after_cancel() {
    use super::*;
    use crate::storage::ObjectStoreBlob;
    use bytes::Bytes;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Gate {
        store: ObjectStoreBlob,
        first_get: Semaphore,
        gets: AtomicUsize,
    }
    #[async_trait::async_trait]
    impl BlobStore for Gate {
        async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
            self.store.put(key, bytes).await
        }
        async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
            if self.gets.fetch_add(1, Ordering::Relaxed) == 0 {
                self.first_get.add_permits(1);
                std::future::pending::<()>().await;
            }
            self.store.get(reference).await
        }
    }
    let store = Gate {
        store: ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new())),
        first_get: Semaphore::new(0),
        gets: AtomicUsize::new(0),
    };
    let index = IndexId {
        tenant: "synthetic".into(),
        index: "flight".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    let records = BTreeMap::new();
    #[cfg(feature = "lexical-search")]
    let archive = crate::text::TextIndex::build(&schema, &records)
        .unwrap()
        .archive()
        .unwrap();
    #[cfg(not(feature = "lexical-search"))]
    let archive = TextArchive {
        format_version: 1,
        files: Vec::new(),
    };
    let object = checkpoint::save_checkpoint(&store, &index, &schema, 0, &records, &archive)
        .await
        .unwrap();
    let key = CheckpointKey::new(
        index,
        schema,
        ManifestRef {
            format_version: 1,
            generation: 1,
            indexed_through: 0,
            object,
        },
    );
    let mut cache = SnapshotCache::new(1024 * 1024, Default::default());
    cache.share_checkpoint_loads(false);
    let first = cache.load(&store, key.clone());
    let second = cache.load(&store, key.clone());
    let third = cache.load(&store, key);
    let mut first = Box::pin(first);
    let mut second = Box::pin(second);
    let mut third = Box::pin(third);
    assert!(futures::poll!(&mut first).is_pending());
    store.first_get.try_acquire().unwrap().forget();
    assert!(futures::poll!(&mut second).is_pending());
    assert!(futures::poll!(&mut third).is_pending());
    assert_eq!(store.gets.load(Ordering::Relaxed), 1);
    drop(first);
    let (second, third) = tokio::join!(second, third);
    assert!(Arc::ptr_eq(&second.unwrap(), &third.unwrap()));
    assert_eq!(store.gets.load(Ordering::Relaxed), 2);
}

#[tokio::test]
async fn packed_checkpoint_reuses_verified_manifest_and_page() {
    use super::*;
    use crate::storage::ObjectStoreBlob;

    let backend = Arc::new(object_store::memory::InMemory::new());
    let store = ObjectStoreBlob::new(backend.clone());
    let index = IndexId {
        tenant: "synthetic".into(),
        index: "packed".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    let records = BTreeMap::from([(
        "anchor".into(),
        VersionedDocument {
            sequence: 1,
            document: Document {
                key: "anchor".into(),
                vector: vec![0., 1.],
                metadata: BTreeMap::new(),
                text: None,
            },
        },
    )]);
    let object = checkpoint::save_vector_checkpoint(
        &store,
        &index,
        &Snapshot {
            schema: schema.clone(),
            cursor: 1,
            wal_floor: 0,
            manifest: None,
            slot_cut: None,
            wal: vec![],
        },
        &BTreeSet::new(),
        records.clone(),
        &checkpoint::BuildPageBudget::default(),
        None,
    )
    .await
    .unwrap()
    .unwrap();
    let key = CheckpointKey::new(
        index,
        schema,
        ManifestRef {
            format_version: 1,
            generation: 1,
            indexed_through: 1,
            object,
        },
    );
    let mut cache = SnapshotCache::new(1024 * 1024, Default::default());
    cache.share_checkpoint_loads(true);
    let manifest = cache.packed_manifest(&store, key.clone()).await.unwrap();
    let packed = manifest.as_ref().as_ref().unwrap().as_ref();
    assert_eq!(
        cache
            .packed_page(&store, &key, packed, 0)
            .await
            .unwrap()
            .as_ref(),
        &records
    );
    let empty = ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new()));
    let again = cache.packed_manifest(&empty, key.clone()).await.unwrap();
    assert!(Arc::ptr_eq(&manifest, &again));
    assert_eq!(
        cache
            .packed_page(&empty, &key, packed, 0)
            .await
            .unwrap()
            .as_ref(),
        &records
    );
}

async fn centroid_query_pages(
    store: &crate::storage::ObjectStoreBlob,
    index: &IndexId,
    snapshot: &Snapshot,
    cache: &super::SnapshotCache,
) -> super::Result<(Vec<query::SearchHit>, std::sync::Arc<super::Records>)> {
    use super::*;
    let vector = vec![0.0; 128];
    let wal_budget = super::decoded_wal_batch_budget(
        DEFAULT_WAL_BATCH_BUDGET_BYTES as u64,
        Arc::new(crate::metrics::Metrics::default()),
    )?;
    let workspace = super::compact_workspace_budget(
        DEFAULT_COMPACT_WORKSPACE_BYTES as u64,
        Arc::new(crate::metrics::Metrics::default()),
    )?;
    super::search_centroid_snapshot(
        store,
        index,
        snapshot.clone(),
        cache,
        &wal_budget,
        Arc::new(Semaphore::new(4)),
        &workspace,
        None,
        query::CentroidQuery {
            vector: &vector,
            top_k: 1,
            probes: 1,
            filter: None,
        },
    )
    .await
    .map(|result| result.expect("packed persisted-centroid route"))
}

async fn persisted_centroid_case() -> (crate::storage::ObjectStoreBlob, IndexId, Snapshot) {
    use super::*;
    use crate::storage::ObjectStoreBlob;
    let index = IndexId {
        tenant: "synthetic".into(),
        index: "page-scratch".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 128,
        metric: Metric::Euclidean,
    };
    let records = (0..2200)
        .map(|ordinal| {
            let key = format!("{ordinal:04}");
            (
                key.clone(),
                VersionedDocument {
                    sequence: ordinal + 1,
                    document: Document {
                        key,
                        vector: vec![ordinal as f32; 128],
                        text: None,
                        metadata: BTreeMap::new(),
                    },
                },
            )
        })
        .collect::<Records>();
    let store = ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new()));
    let empty = Snapshot {
        schema: schema.clone(),
        cursor: 2200,
        wal_floor: 0,
        manifest: None,
        slot_cut: None,
        wal: vec![],
    };
    let object = checkpoint::save_vector_checkpoint(
        &store,
        &index,
        &empty,
        &BTreeSet::new(),
        records,
        &checkpoint::BuildPageBudget::default(),
        Some(checkpoint::CentroidBuild {
            cpu: Arc::new(Semaphore::new(4)),
            training_budget: checkpoint::BuildCentroidTrainingBudget::default(),
            encoding: None,
            local_rerank: false,
            bundle_profile: None,
            scaled: None,
            hierarchical_ivf: None,
        }),
    )
    .await
    .unwrap()
    .unwrap();
    let snapshot = Snapshot {
        wal_floor: 2200,
        manifest: Some(ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 1,
            indexed_through: 2200,
            object,
        }),
        ..empty
    };
    (store, index, snapshot)
}

fn attach_ann_workspace(
    cache: &mut super::SnapshotCache,
    capacity: usize,
    metrics: Arc<crate::metrics::Metrics>,
) -> (
    Arc<super::SharedAnnQueryWorkspaceBudget>,
    super::SharedCompactWorkspaceBudget,
) {
    let (owner, compact) =
        super::shared_ann_query_workspace_budget(capacity, metrics.clone()).unwrap();
    cache
        .set_shared_ann_query_workspace_budget(owner.clone(), metrics.clone())
        .unwrap();
    metrics.set_ann_query_workspace_budget(owner.clone());
    (owner, compact)
}

fn workspace_metrics(metrics: &crate::metrics::Metrics) -> String {
    String::from_utf8(metrics.encode_for_test().unwrap()).unwrap()
}

fn workspace_gauge(metrics: &crate::metrics::Metrics, family: &str, kind: &str) -> i64 {
    workspace_metrics(metrics)
        .lines()
        .find_map(|line| line.strip_prefix(&format!("{family}{{kind=\"{kind}\"}} ")))
        .unwrap()
        .parse()
        .unwrap()
}

fn workspace_counter(metrics: &crate::metrics::Metrics, family: &str, outcome: &str) -> u64 {
    workspace_metrics(metrics)
        .lines()
        .find_map(|line| line.strip_prefix(&format!("{family}{{outcome=\"{outcome}\"}} ")))
        .unwrap_or("0")
        .parse()
        .unwrap()
}

fn replace_workspace_capacity(metrics: &str, from: usize, to: usize) -> String {
    let old = format!("s3search_ann_query_workspace_bytes{{kind=\"capacity_bytes\"}} {from}\n");
    assert_eq!(metrics.matches(&old).count(), 1);
    metrics.replacen(
        &old,
        &format!("s3search_ann_query_workspace_bytes{{kind=\"capacity_bytes\"}} {to}\n"),
        1,
    )
}

async fn persisted_ann_compact_case() -> (crate::storage::ObjectStoreBlob, IndexId, Snapshot) {
    use super::*;
    let index = IndexId {
        tenant: "synthetic".into(),
        index: "shared-ann-query-workspace".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 128,
        metric: Metric::Euclidean,
    };
    let records = (0..2200)
        .map(|ordinal| {
            let key = format!("{ordinal:04}");
            (
                key.clone(),
                VersionedDocument {
                    sequence: ordinal + 1,
                    document: Document {
                        key,
                        vector: vec![ordinal as f32; 128],
                        text: None,
                        metadata: BTreeMap::new(),
                    },
                },
            )
        })
        .collect::<Records>();
    let store =
        crate::storage::ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new()));
    let empty = Snapshot {
        schema: schema.clone(),
        cursor: 2200,
        wal_floor: 0,
        manifest: None,
        slot_cut: None,
        wal: vec![],
    };
    let object = checkpoint::save_vector_checkpoint(
        &store,
        &index,
        &empty,
        &BTreeSet::new(),
        records,
        &checkpoint::BuildPageBudget::default(),
        Some(checkpoint::CentroidBuild {
            cpu: Arc::new(Semaphore::new(4)),
            training_budget: checkpoint::BuildCentroidTrainingBudget::default(),
            encoding: Some(checkpoint::CompactEncoding::Int8),
            local_rerank: true,
            bundle_profile: Some(checkpoint::BundleProfile::Standard),
            scaled: None,
            hierarchical_ivf: None,
        }),
    )
    .await
    .unwrap()
    .unwrap();
    let snapshot = Snapshot {
        wal_floor: 2200,
        manifest: Some(ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 1,
            indexed_through: 2200,
            object,
        }),
        ..empty
    };
    (store, index, snapshot)
}

#[tokio::test]
async fn shared_ann_workspace_pressure_recovers_on_cold_and_filled_caches() {
    use super::*;
    let (store, index, snapshot) = persisted_centroid_case().await;
    for cache_bytes in [0, 8 * 1024 * 1024] {
        let metrics = Arc::new(crate::metrics::Metrics::default());
        let mut cache = SnapshotCache::new(cache_bytes, metrics.clone());
        let expected = centroid_query_pages(&store, &index, &snapshot, &cache)
            .await
            .unwrap();
        let (owner, _compact) = attach_ann_workspace(&mut cache, 1, metrics.clone());
        assert!(owner.shares_with(&owner.clone()));
        assert!(
            cache
                .centroid_page_scratch_budget()
                .shares_ann_query_workspace_budget(&owner)
        );
        let family = "s3search_centroid_page_scratch_reservations_total";
        let admitted = workspace_counter(&metrics, family, "admitted");
        assert!(admitted > 0);
        let error = centroid_query_pages(&store, &index, &snapshot, &cache)
            .await
            .unwrap_err();
        assert!(matches!(
            error,
            Error::Capacity(message) if message.contains("centroid page scratch")
        ));
        assert_eq!(owner.reserved_bytes(), 0);
        assert_eq!(workspace_counter(&metrics, family, "admitted"), admitted);
        assert_eq!(workspace_counter(&metrics, family, "rejected"), 1);
        assert_eq!(
            workspace_gauge(
                &metrics,
                "s3search_ann_query_workspace_bytes",
                "reserved_bytes"
            ),
            0
        );
        for owner_family in [
            "s3search_compact_workspace_bytes",
            "s3search_centroid_page_scratch_bytes",
        ] {
            assert_eq!(workspace_gauge(&metrics, owner_family, "capacity_bytes"), 0);
        }

        let before = workspace_metrics(&metrics);
        let (replacement, _compact) = attach_ann_workspace(
            &mut cache,
            DEFAULT_CENTROID_PAGE_SCRATCH_BYTES,
            metrics.clone(),
        );
        assert!(!owner.shares_with(&replacement));
        let expected_metrics =
            replace_workspace_capacity(&before, 1, DEFAULT_CENTROID_PAGE_SCRATCH_BYTES);
        assert_eq!(workspace_metrics(&metrics), expected_metrics);
        let recovered = centroid_query_pages(&store, &index, &snapshot, &cache)
            .await
            .unwrap();
        assert_eq!(recovered.0, expected.0);
        assert_eq!(recovered.1, expected.1);
        assert_eq!(replacement.reserved_bytes(), 0);
        assert!(
            workspace_counter(&metrics, family, "admitted") > admitted,
            "recovery must admit real fresh or cache-hit page scratch"
        );
        assert_eq!(workspace_counter(&metrics, family, "rejected"), 1);
        assert_eq!(
            workspace_gauge(
                &metrics,
                "s3search_ann_query_workspace_bytes",
                "reserved_bytes"
            ),
            0
        );
    }
}

#[tokio::test]
async fn real_compact_query_recovers_through_one_shared_ann_owner() {
    use super::*;
    let (store, index, snapshot) = persisted_ann_compact_case().await;
    let metrics = Arc::new(crate::metrics::Metrics::default());
    let mut cache = SnapshotCache::new(0, metrics.clone());
    let (owner, compact) = attach_ann_workspace(&mut cache, 1, metrics.clone());
    let wal =
        decoded_wal_batch_budget(DEFAULT_WAL_BATCH_BUDGET_BYTES as u64, metrics.clone()).unwrap();
    let query_vector = vec![0.0; 128];
    let cpu = Arc::new(Semaphore::new(4));
    let failure = search_centroid_snapshot(
        &store,
        &index,
        snapshot.clone(),
        &cache,
        &wal,
        cpu.clone(),
        &compact,
        None,
        query::CentroidQuery {
            vector: &query_vector,
            top_k: 1,
            probes: 16,
            filter: None,
        },
    )
    .await;
    assert!(matches!(
        failure,
        Err(Error::Capacity(message)) if message == "compact ANN workspace"
    ));
    assert_eq!(owner.reserved_bytes(), 0);
    let before = workspace_metrics(&metrics);
    let (replacement, compact) =
        attach_ann_workspace(&mut cache, DEFAULT_COMPACT_WORKSPACE_BYTES, metrics.clone());
    assert!(!owner.shares_with(&replacement));
    let expected_metrics = replace_workspace_capacity(&before, 1, DEFAULT_COMPACT_WORKSPACE_BYTES);
    assert_eq!(workspace_metrics(&metrics), expected_metrics);
    let (hits, records) = search_centroid_snapshot(
        &store,
        &index,
        snapshot,
        &cache,
        &wal,
        cpu,
        &compact,
        None,
        query::CentroidQuery {
            vector: &query_vector,
            top_k: 1,
            probes: 16,
            filter: None,
        },
    )
    .await
    .unwrap()
    .expect("the real compact checkpoint must support ANN search");
    assert_eq!(hits[0].key, "0000");
    assert_eq!(records["0000"].sequence, 1);
    assert_eq!(records["0000"].document.vector, vec![0.0; 128]);
    assert_eq!(replacement.reserved_bytes(), 0);
    let family = "s3search_compact_workspace_reservations_total";
    assert!(workspace_counter(&metrics, family, "admitted") > 0);
    assert_eq!(workspace_counter(&metrics, family, "rejected"), 1);
    assert_eq!(
        workspace_gauge(
            &metrics,
            "s3search_ann_query_workspace_bytes",
            "reserved_bytes"
        ),
        0
    );
    for owner_family in [
        "s3search_compact_workspace_bytes",
        "s3search_centroid_page_scratch_bytes",
    ] {
        assert_eq!(workspace_gauge(&metrics, owner_family, "capacity_bytes"), 0);
    }
}

#[tokio::test]
async fn centroid_page_scratch_pressure_is_typed_and_recovers_identical_results() {
    use super::*;
    let (store, index, snapshot) = persisted_centroid_case().await;
    for cache_budget in [0, 8 * 1024 * 1024] {
        let metrics = Arc::new(crate::metrics::Metrics::default());
        let mut cache = SnapshotCache::new(cache_budget, metrics.clone());
        let expected = centroid_query_pages(&store, &index, &snapshot, &cache)
            .await
            .unwrap();
        assert_eq!(expected.0[0].key, "0000");
        assert_eq!(cache.centroid_page_scratch_budget().reserved_bytes(), 0);

        cache
            .set_centroid_page_scratch_budget(1, metrics.clone())
            .unwrap();
        let constrained = cache.centroid_page_scratch_budget().clone();
        assert_eq!(constrained.capacity_bytes(), 1);
        let before_pressure = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
        let retained_before = before_pressure
            .lines()
            .find_map(|line| {
                line.strip_prefix(
                    "s3search_centroid_page_scratch_reservations_total{outcome=\"admitted\"} ",
                )
            })
            .unwrap()
            .parse::<u64>()
            .unwrap();
        assert!(retained_before > 0);
        let error = centroid_query_pages(&store, &index, &snapshot, &cache)
            .await
            .unwrap_err();
        assert!(
            matches!(error, Error::Capacity(ref message) if message.contains("centroid page scratch"))
        );
        assert_eq!(cache.centroid_page_scratch_budget().reserved_bytes(), 0);
        metrics.observe_centroid_page_scratch("tenant");
        metrics.set_centroid_page_scratch_gauge("tenant", 42);
        let text = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
        for expected in [
            "s3search_centroid_page_scratch_bytes{kind=\"capacity_bytes\"} 1\n",
            "s3search_centroid_page_scratch_bytes{kind=\"reserved_bytes\"} 0\n",
            "s3search_centroid_page_scratch_reservations_total{outcome=\"rejected\"} 1\n",
        ] {
            assert!(text.contains(expected), "missing metric: {expected}");
        }
        let retained = format!(
            "s3search_centroid_page_scratch_reservations_total{{outcome=\"admitted\"}} {retained_before}\n"
        );
        assert!(
            text.contains(&retained),
            "pressure must not admit another page"
        );
        assert!(!text.contains("tenant="));

        cache
            .set_centroid_page_scratch_budget(DEFAULT_CENTROID_PAGE_SCRATCH_BYTES, metrics)
            .unwrap();
        let recovered_owner = cache.centroid_page_scratch_budget();
        assert_eq!(
            recovered_owner.capacity_bytes(),
            DEFAULT_CENTROID_PAGE_SCRATCH_BYTES
        );
        assert!(!recovered_owner.shares_budget_with(&constrained));
        let recovered = centroid_query_pages(&store, &index, &snapshot, &cache)
            .await
            .unwrap();
        assert_eq!(recovered.0, expected.0);
        assert_eq!(recovered.1, expected.1);
        assert_eq!(cache.centroid_page_scratch_budget().reserved_bytes(), 0);
    }
}

#[tokio::test]
async fn decoded_centroid_page_pressure_recovers_and_owns_shared_values() {
    use super::*;
    let (store, index, snapshot) = persisted_centroid_case().await;
    let metrics = Arc::new(crate::metrics::Metrics::default());
    let mut cache = SnapshotCache::new(8 * 1024 * 1024, metrics.clone());
    cache
        .set_decoded_centroid_page_budget(1, metrics.clone())
        .unwrap();
    let error = centroid_query_pages(&store, &index, &snapshot, &cache)
        .await
        .unwrap_err();
    assert!(
        matches!(error, Error::Capacity(ref message) if message.contains("decoded centroid page"))
    );
    assert_eq!(cache.decoded_centroid_page_budget().reserved_bytes(), 0);
    metrics.observe_decoded_centroid_page("tenant");
    metrics.set_decoded_centroid_page_gauge("tenant", 42);
    let text = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
    for expected in [
        "s3search_decoded_centroid_page_bytes{kind=\"capacity_bytes\"} 1\n",
        "s3search_decoded_centroid_page_bytes{kind=\"reserved_bytes\"} 0\n",
        "s3search_decoded_centroid_page_reservations_total{outcome=\"rejected\"} 1\n",
        "s3search_decoded_centroid_page_reservations_total{outcome=\"admitted\"} 0\n",
    ] {
        assert!(text.contains(expected), "missing metric: {expected}");
    }
    assert!(!text.contains("tenant="));

    cache
        .set_decoded_centroid_page_budget(DEFAULT_DECODED_CENTROID_PAGE_BYTES, metrics.clone())
        .unwrap();
    let expected = centroid_query_pages(&store, &index, &snapshot, &cache)
        .await
        .unwrap();
    assert_eq!(expected.0[0].key, "0000");
    let owner = cache.decoded_centroid_page_budget().clone();
    assert_eq!(owner.capacity_bytes(), DEFAULT_DECODED_CENTROID_PAGE_BYTES);
    let retained = owner.reserved_bytes();
    assert!(
        retained > 0,
        "the real Root page must retain its cache value"
    );
    let repeated = centroid_query_pages(&store, &index, &snapshot, &cache)
        .await
        .unwrap();
    assert_eq!(repeated.0, expected.0);
    assert_eq!(repeated.1, expected.1);
    assert_eq!(owner.reserved_bytes(), retained);
    let error = cache
        .set_decoded_centroid_page_budget(1, metrics.clone())
        .unwrap_err();
    assert!(
        matches!(error, Error::Invalid(ref message) if message == "decoded centroid page budget replacement has live values")
    );
    assert_eq!(owner.capacity_bytes(), DEFAULT_DECODED_CENTROID_PAGE_BYTES);
    assert_eq!(owner.reserved_bytes(), retained);
    drop(cache);
    assert_eq!(owner.reserved_bytes(), 0);
    assert_eq!(repeated.0[0].key, "0000");
    let text = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
    assert!(text.contains(&format!(
        "s3search_decoded_centroid_page_bytes{{kind=\"capacity_bytes\"}} {DEFAULT_DECODED_CENTROID_PAGE_BYTES}\n"
    )));
    assert!(text.contains("s3search_decoded_centroid_page_bytes{kind=\"reserved_bytes\"} 0\n"));
}

#[tokio::test]
async fn compact_checkpoint_reranks_reused_legacy_json_pages() {
    use super::*;
    use crate::storage::ObjectStoreBlob;
    use s3v_query::snapshot::ProtectedCheckpointFactory;

    let index = IndexId {
        tenant: "synthetic".into(),
        index: "compact-legacy-reuse".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 128,
        metric: Metric::Euclidean,
    };
    let text = "legacy-page-content ".repeat(8);
    let records = (0..2200)
        .map(|i| {
            let key = format!("{i:04}");
            (
                key.clone(),
                VersionedDocument {
                    sequence: i + 1,
                    document: Document {
                        key,
                        vector: vec![i as f32; 128],
                        text: Some(text.clone()),
                        metadata: BTreeMap::new(),
                    },
                },
            )
        })
        .collect::<Records>();
    let store = ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new()));
    let base = checkpoint::save_indexed_checkpoint(
        &store,
        &index,
        &schema,
        2200,
        &records,
        &crate::text::TextArchive {
            format_version: crate::model::FORMAT_VERSION,
            files: vec![],
        },
    )
    .await
    .unwrap();
    let port = RootQueryStore::new(&store);
    let manifest = ManifestRef {
        format_version: 1,
        generation: 1,
        indexed_through: 2200,
        object: base,
    };
    let base_view = checkpoint::protected_view::RootCheckpointFactory::default()
        .open_view(&port, &index, &schema, &manifest)
        .await
        .unwrap();
    assert!(!base_view.packed());
    assert!(base_view.page_count() > 1);
    let base_page = base_view.read_page(&port, 0).await.unwrap();
    assert_eq!(base_page["0000"], records["0000"]);

    let mut changed_record = records["2199"].clone();
    changed_record.sequence = 2201;
    changed_record.document.vector = vec![10_000.0; 128];
    let upserts = BTreeMap::from([("2199".to_string(), changed_record)]);
    let cpu = Arc::new(Semaphore::new(4));
    let object = checkpoint::save_vector_checkpoint(
        &store,
        &index,
        &Snapshot {
            schema: schema.clone(),
            cursor: 2201,
            wal_floor: 0,
            manifest: Some(manifest),
            slot_cut: None,
            wal: vec![],
        },
        &BTreeSet::from(["2199".to_string()]),
        upserts,
        &checkpoint::BuildPageBudget::default(),
        Some(checkpoint::CentroidBuild {
            cpu: cpu.clone(),
            training_budget: checkpoint::BuildCentroidTrainingBudget::default(),
            encoding: Some(checkpoint::CompactEncoding::Int8),
            local_rerank: true,
            bundle_profile: Some(checkpoint::BundleProfile::Standard),
            scaled: None,
            hierarchical_ivf: None,
        }),
    )
    .await
    .unwrap()
    .expect("legacy page reuse must remain supported");
    let references = checkpoint::checkpoint_references(&store, &index, &schema, 2201, &object)
        .await
        .unwrap();
    assert!(references.iter().any(|page| page.key.contains("/records/")));
    assert!(
        references
            .iter()
            .any(|page| page.key.contains("/packed-records/"))
    );
    assert!(
        references
            .iter()
            .any(|page| page.key.contains("/centroid-rerank/"))
    );

    let key = CheckpointKey::new(
        index.clone(),
        schema.clone(),
        ManifestRef {
            format_version: 1,
            generation: 1,
            indexed_through: 2201,
            object,
        },
    );
    let metrics = Arc::new(crate::metrics::Metrics::default());
    let cache = SnapshotCache::new(0, metrics.clone());
    let directory = cache.centroid_directory(&store, &key).await.unwrap();
    assert_eq!(
        directory.compact_encoding(),
        Some(s3v_index::Encoding::Int8)
    );
    let canonical = directory.as_ref().as_ref();
    assert!(canonical.page_identity(0).object.key.contains("/records/"));
    let tiny =
        super::compact_workspace_budget(1, Arc::new(crate::metrics::Metrics::default())).unwrap();
    let error = match canonical.read_page_with_workspace(&port, 0, &tiny).await {
        Ok(_) => panic!("an actual legacy page must exceed a one-byte workspace"),
        Err(error) => error,
    };
    let s3v_query::QueryError::Backend(source) = error else {
        panic!("legacy page pressure must preserve its Root backend source");
    };
    assert!(
        matches!(
            source.downcast_ref::<Error>(),
            Some(Error::Capacity(message)) if message == "compact ANN workspace"
        ),
        "unexpected legacy-page error source: {source:?}"
    );
    assert_eq!(tiny.reserved_bytes(), 0);

    let workspace =
        super::compact_workspace_budget(DEFAULT_COMPACT_WORKSPACE_BYTES as u64, metrics).unwrap();
    // Local-rerank sends compact search through packed cluster pages, so also
    // exercise this reused canonical JSON page through successful selection.
    let mut legacy_page = canonical
        .read_page_with_workspace(&port, 0, &workspace)
        .await
        .unwrap();
    let selected = legacy_page
        .select_record("0000", 1)
        .expect("the reused legacy page contains its first canonical record");
    assert_eq!(selected, records["0000"]);
    assert!(workspace.reserved_bytes() > 0);
    drop(legacy_page);
    assert_eq!(workspace.reserved_bytes(), 0);

    let clusters = directory.clusters().unwrap().iter().collect::<Vec<_>>();
    let (hits, documents) = search_compact_pages(
        &store,
        &cache,
        cpu,
        &workspace,
        &key,
        canonical,
        s3v_index::Encoding::Int8,
        &clusters,
        query::CentroidQuery {
            vector: &[0.0; 128],
            top_k: 2,
            probes: 16,
            filter: None,
        },
        None,
        Records::new(),
        &BTreeSet::new(),
    )
    .await
    .unwrap();
    assert!(hits.iter().any(|hit| hit.key == "0000"));
    assert_eq!(documents["0000"].sequence, 1);
    assert_eq!(
        documents["0000"].document.text.as_deref(),
        Some(text.as_str())
    );
    assert_eq!(workspace.reserved_bytes(), 0);
}

#[tokio::test]
async fn compact_checkpoint_reranks_canonical_pages_and_applies_wal_changes() {
    use super::*;
    use crate::storage::ObjectStoreBlob;

    let index = IndexId {
        tenant: "synthetic".into(),
        index: "compact".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 128,
        metric: Metric::Euclidean,
    };
    let make_record = |key: String, sequence, coordinate| VersionedDocument {
        sequence,
        document: Document {
            key,
            vector: vec![coordinate; 128],
            text: None,
            metadata: BTreeMap::new(),
        },
    };
    let records = (0..2200)
        .map(|i| {
            let key = format!("{i:04}");
            (key.clone(), make_record(key, i + 1, i as f32))
        })
        .collect::<Records>();
    let snapshot = Snapshot {
        schema: schema.clone(),
        cursor: 2200,
        wal_floor: 0,
        manifest: None,
        slot_cut: None,
        wal: vec![],
    };
    use checkpoint::CompactEncoding;
    for (encoding, local, bundles) in [
        (CompactEncoding::Int8, false, false),
        (CompactEncoding::OneBit, false, false),
        (CompactEncoding::Int8, true, false),
        (CompactEncoding::Int8, true, true),
    ] {
        let store = ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new()));
        let cpu = Arc::new(Semaphore::new(4));
        let object = checkpoint::save_vector_checkpoint(
            &store,
            &index,
            &snapshot,
            &BTreeSet::new(),
            records.clone(),
            &checkpoint::BuildPageBudget::default(),
            Some(checkpoint::CentroidBuild {
                cpu: cpu.clone(),
                training_budget: checkpoint::BuildCentroidTrainingBudget::default(),
                encoding: Some(encoding),
                local_rerank: local,
                bundle_profile: bundles.then_some(checkpoint::BundleProfile::Standard),
                scaled: None,
                hierarchical_ivf: None,
            }),
        )
        .await
        .unwrap()
        .unwrap();
        let references =
            checkpoint::checkpoint_references(&store, &index, &schema, snapshot.cursor, &object)
                .await
                .unwrap();
        let posting_kind = if bundles {
            "/candidate-bundles/"
        } else {
            "/compact-centroids/"
        };
        assert!(
            references
                .iter()
                .any(|item| item.key.contains(posting_kind))
        );
        assert_eq!(
            references.len(),
            references
                .iter()
                .map(|item| &item.key)
                .collect::<BTreeSet<_>>()
                .len()
        );
        assert_eq!(
            references
                .iter()
                .any(|item| item.key.contains("/centroid-rerank/")),
            local
        );
        let (verified, _) = checkpoint::load_checkpoint_with_optional_text(
            &store,
            &index,
            &schema,
            snapshot.cursor,
            &object,
        )
        .await
        .unwrap();
        assert_eq!(verified, records);
        let manifest = ManifestRef {
            format_version: 1,
            generation: 1,
            indexed_through: snapshot.cursor,
            object,
        };
        let key = CheckpointKey::new(index.clone(), schema.clone(), manifest);
        let metrics = Arc::new(crate::metrics::Metrics::default());
        let cache = SnapshotCache::new(0, metrics.clone());

        let directory = cache.centroid_directory(&store, &key).await.unwrap();
        let actual_encoding = directory.compact_encoding().unwrap();
        let canonical = directory.as_ref().as_ref();
        assert_eq!(actual_encoding, encoding);
        assert!(canonical.page_count() > 1);
        let clusters = directory.clusters().unwrap().iter().collect::<Vec<_>>();
        let overlay = BTreeMap::from([
            ("new".into(), make_record("new".into(), 2201, 0.0)),
            ("0001".into(), make_record("0001".into(), 2202, 10_000.0)),
        ]);
        let mut workspace = super::compact_workspace_budget(1, metrics.clone()).unwrap();
        let pressure_result = search_compact_pages(
            &store,
            &cache,
            cpu.clone(),
            &workspace,
            &key,
            canonical,
            encoding,
            &clusters,
            query::CentroidQuery {
                vector: &[0.; 128],
                top_k: 2,
                probes: 16,
                filter: None,
            },
            None,
            overlay.clone(),
            &BTreeSet::from(["0000", "0001"]),
        )
        .await;
        assert!(matches!(
            pressure_result,
            Err(Error::Capacity(message)) if message == "compact ANN workspace"
        ));
        assert_eq!(workspace.reserved_bytes(), 0);
        workspace = super::compact_workspace_budget(
            DEFAULT_COMPACT_WORKSPACE_BYTES as u64,
            metrics.clone(),
        )
        .unwrap();
        let (hits, documents) = search_compact_pages(
            &store,
            &cache,
            cpu,
            &workspace,
            &key,
            canonical,
            encoding,
            &clusters,
            query::CentroidQuery {
                vector: &[0.; 128],
                top_k: 2,
                probes: 16,
                filter: None,
            },
            None,
            overlay,
            &BTreeSet::from(["0000", "0001"]),
        )
        .await
        .unwrap();
        assert_eq!(
            hits.iter().map(|hit| hit.key.as_str()).collect::<Vec<_>>(),
            ["new", "0002"]
        );
        assert_eq!(documents["new"].sequence, 2201);
        assert_eq!(documents["0002"].sequence, 3);
        assert_eq!(workspace.reserved_bytes(), 0);
        let encoded = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
        let metric = |name: &str| {
            let prefix = format!("{name} ");
            encoded
                .lines()
                .find_map(|line| line.strip_prefix(&prefix))
                .unwrap_or_else(|| panic!("missing compact metric: {name}"))
                .parse::<u64>()
                .unwrap()
        };
        let page_reads = metric("s3search_compact_page_reads_total{kind=\"rerank\"}");
        assert!(page_reads > 0);
        // Candidate, selected-record and each successfully returned guarded
        // source-page reservation share this aggregate metric by design.
        assert_eq!(
            metric("s3search_compact_workspace_reservations_total{outcome=\"admitted\"}"),
            page_reads + 2
        );
        let cap_metric = format!(
            "s3search_compact_workspace_bytes{{kind=\"capacity_bytes\"}} {}\n",
            super::DEFAULT_COMPACT_WORKSPACE_BYTES
        );
        for expected in [
            cap_metric.as_str(),
            "s3search_compact_workspace_bytes{kind=\"reserved_bytes\"} 0\n",
            "s3search_compact_workspace_reservations_total{outcome=\"rejected\"} 1\n",
        ] {
            assert!(
                encoded.contains(expected),
                "missing compact metric: {expected}"
            );
        }
        assert!(!encoded.contains("tenant="));
        if local {
            let protected_store = RootQueryStore::new(&store);
            let page = references
                .iter()
                .find(|item| item.key.contains("/centroid-rerank/"))
                .unwrap();
            let page_budget =
                super::compact_workspace_budget(1, Arc::new(crate::metrics::Metrics::default()))
                    .unwrap();
            let error = match canonical
                .read_rerank_page_with_workspace(&protected_store, page, &page_budget)
                .await
            {
                Ok(_) => panic!("real local-rerank pages must exceed a one-byte budget"),
                Err(error) => error,
            };
            let s3v_query::QueryError::Backend(source) = error else {
                panic!("local-rerank capacity must retain its Root backend source");
            };
            assert!(
                matches!(
                    source.downcast_ref::<Error>(),
                    Some(Error::Capacity(message)) if message == "compact ANN workspace"
                ),
                "unexpected local-rerank error source: {source:?}"
            );
            assert_eq!(page_budget.reserved_bytes(), 0);
            let unreferenced = ObjectRef {
                key: format!("{}-unreferenced", page.key),
                bytes: page.bytes,
                sha256: page.sha256.clone(),
            };
            let error = match canonical
                .read_rerank_page_with_workspace(&protected_store, &unreferenced, &page_budget)
                .await
            {
                Ok(_) => panic!("an unreferenced local page must not be read"),
                Err(error) => error,
            };
            let s3v_query::QueryError::Backend(source) = error else {
                panic!("reference authorization must retain its Root backend source");
            };
            assert!(
                matches!(
                    source.downcast_ref::<Error>(),
                    Some(Error::Corrupt(message)) if message == "checkpoint unreferenced centroid object"
                ),
                "unexpected reference error source: {source:?}"
            );
            assert_eq!(page_budget.reserved_bytes(), 0);
            store.delete(&index, page).await.unwrap();
            let manifest = &key.manifest().object;
            assert!(matches!(
                checkpoint::load_checkpoint_with_optional_text(
                    &store,
                    &index,
                    &schema,
                    snapshot.cursor,
                    manifest,
                )
                .await,
                Err(Error::Corrupt(_))
            ));
            let (exact, _) = checkpoint::load_checkpoint_records(
                &store,
                &index,
                &schema,
                snapshot.cursor,
                manifest,
            )
            .await
            .unwrap();
            assert_eq!(exact, records);
        }
    }
}
