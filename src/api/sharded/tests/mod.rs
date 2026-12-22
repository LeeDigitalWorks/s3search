use super::*;

mod deferred_sharded_tests;
mod freshness;
mod partial_commits;
mod queries;
mod routing;

async fn setup_freshness_sharded_fixture(
    tenant_name: &str,
    global_tree_probes: usize,
) -> (
    Arc<crate::metadata::memory::MemoryMetadata>,
    Arc<crate::storage::ObjectStoreBlob>,
    Arc<Engine>,
    Arc<Api>,
    Principal,
    IndexRecord,
    Vec<IndexId>,
) {
    use crate::{
        api::ApiConfig,
        catalog::MemoryCatalog,
        metadata::memory::MemoryMetadata,
        model::{Document, FORMAT_VERSION, IndexSchema, Metric, Mutation},
        storage::ObjectStoreBlob,
    };
    use object_store::memory::InMemory;

    let metadata = Arc::new(MemoryMetadata::default());
    let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
    let hier_opts = s3v_index::HierarchicalTrainingOptions {
        target_posting_bytes: 4_096,
        l0_clusters: 1,
        l1_per_l0: 1,
        samples_per_centroid: 16,
        seed: 99,
        ..Default::default()
    };
    let engine = Arc::new(
        Engine::new(metadata.clone(), blobs.clone())
            .with_checkpoint_cache(16 * 1024 * 1024)
            .with_shared_checkpoint_loads(true)
            .with_hierarchical_ivf(hier_opts)
            .unwrap()
            .with_centroid_probes(64)
            .with_exrabitq4_compact_candidates(Some(64), true),
    );
    let api = Arc::new(
        Api::new(
            engine.clone(),
            catalog,
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "freshness-gate3".into(),
            },
        )
        .unwrap()
        .with_global_tree_shard_probes(global_tree_probes),
    );
    let principal = Principal::local(tenant_name.into()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Cosine,
    };
    let shards = vec![
        IndexId {
            tenant: principal.tenant().to_owned(),
            index: "fr-s0".into(),
        },
        IndexId {
            tenant: principal.tenant().to_owned(),
            index: "fr-s1".into(),
        },
        IndexId {
            tenant: principal.tenant().to_owned(),
            index: "fr-s2".into(),
        },
    ];
    for (shard_idx, shard_id) in shards.iter().enumerate() {
        engine
            .create_index(&principal, shard_id, &schema)
            .await
            .unwrap();
        let writer = engine
            .claim_writer(&principal, shard_id, "w1")
            .await
            .unwrap();
        let mut mutations = Vec::with_capacity(s3v_index::MIN_RECORDS);
        for i in 0..s3v_index::MIN_RECORDS {
            let tag = if shard_idx == 0 && i == 0 {
                "alpha"
            } else {
                "beta"
            };
            let vector = if shard_idx == 0 {
                vec![1.0, (i % 5) as f32 * 0.01, 0.0, 0.0]
            } else if shard_idx == 1 {
                vec![0.0, 1.0, (i % 5) as f32 * 0.01, 0.0]
            } else {
                vec![0.0, 0.0, 1.0, (i % 5) as f32 * 0.01]
            };
            mutations.push(Mutation::Upsert {
                document: Document {
                    key: format!("s{shard_idx}-doc-{i:04}"),
                    vector,
                    metadata: BTreeMap::from([("tag".into(), serde_json::json!(tag))]),
                    text: None,
                },
            });
        }
        for (chunk_idx, chunk) in mutations.chunks(256).enumerate() {
            engine
                .apply(
                    &principal,
                    shard_id,
                    &writer,
                    &format!("seed-{shard_idx}-{chunk_idx}"),
                    chunk.to_vec(),
                )
                .await
                .unwrap();
        }
        engine
            .checkpoint(&principal, shard_id, &writer, 0)
            .await
            .unwrap();
    }
    let record = IndexRecord {
        bucket: "bucket".into(),
        name: "fr-idx".into(),
        id: shards[0].clone(),
        shard_ids: shards.clone(),
        shard_buckets: Vec::new(),
        shard_routing: Default::default(),
        virtual_partition_map: None,
        write_fence_epoch: 0,
        last_committed_rebalance: None,
        schema,
        created_at_ms: 1,
        non_filterable_metadata_keys: Vec::new(),
        tags: BTreeMap::new(),
    };
    api.refresh_index_after_rebalance(
        principal.tenant(),
        &record.bucket,
        &record.name,
        Arc::new(record.clone()),
    );
    (metadata, blobs, engine, api, principal, record, shards)
}

async fn warm_shard_dirs_and_eventual_cache(
    engine: &Engine,
    principal: &Principal,
    record: &IndexRecord,
    shards: &[IndexId],
) -> BTreeMap<usize, Snapshot> {
    let (snaps, _) = select_sharded_query_snapshots_for(
        engine,
        principal,
        record,
        ReadConsistency::Eventual {
            max_staleness_ms: 30_000,
        },
        None,
    )
    .await
    .unwrap();
    let mut stage = VectorReadStage::default();
    for (idx, shard_id) in shards.iter().enumerate() {
        let _ = engine
            .query_vector_documents_on_snapshot(
                shard_id,
                snaps[&idx].clone(),
                &[1.0, 0.0, 0.0, 0.0],
                4,
                None,
                &mut stage,
            )
            .await
            .unwrap();
    }
    snaps
}

fn make_alpha_query_request(
    index_name: &str,
    vector: Vec<f32>,
    filter: Filter,
) -> NativeQueryRequest {
    NativeQueryRequest {
        namespace: crate::api::native::NamespaceRef {
            namespace: "bucket".into(),
            index: index_name.into(),
        },
        mode: NativeQueryMode::Vector,
        vector: Some(vector),
        text_query: None,
        top_k: 10,
        filter: Some(filter),
        fusion: crate::text::FusionStrategy::default(),
        include_metadata: false,
        include_vector: false,
        include_text: false,
    }
}

struct GdGetCountStore {
    inner: Arc<object_store::memory::InMemory>,
    get_calls: std::sync::atomic::AtomicUsize,
    range_calls: std::sync::atomic::AtomicUsize,
}

impl GdGetCountStore {
    fn new(inner: Arc<object_store::memory::InMemory>) -> Self {
        Self {
            inner,
            get_calls: std::sync::atomic::AtomicUsize::new(0),
            range_calls: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    fn reset(&self) {
        self.get_calls.store(0, std::sync::atomic::Ordering::SeqCst);
        self.range_calls
            .store(0, std::sync::atomic::Ordering::SeqCst);
    }

    fn total_reads(&self) -> usize {
        self.get_calls.load(std::sync::atomic::Ordering::SeqCst)
            + self.range_calls.load(std::sync::atomic::Ordering::SeqCst)
    }
}

impl std::fmt::Display for GdGetCountStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GdGetCountStore")
    }
}

impl std::fmt::Debug for GdGetCountStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GdGetCountStore")
    }
}

#[async_trait::async_trait]
impl object_store::ObjectStore for GdGetCountStore {
    async fn put_opts(
        &self,
        location: &object_store::path::Path,
        payload: object_store::PutPayload,
        opts: object_store::PutOptions,
    ) -> object_store::Result<object_store::PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &object_store::path::Path,
        opts: object_store::PutMultipartOptions,
    ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &object_store::path::Path,
        opts: object_store::GetOptions,
    ) -> object_store::Result<object_store::GetResult> {
        let is_head = opts.head;
        let res = self.inner.get_opts(location, opts).await?;
        if !is_head {
            self.get_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
        Ok(res)
    }

    async fn get_ranges(
        &self,
        location: &object_store::path::Path,
        ranges: &[std::ops::Range<u64>],
    ) -> object_store::Result<Vec<bytes::Bytes>> {
        self.range_calls
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<
            'static,
            object_store::Result<object_store::path::Path>,
        >,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> object_store::Result<object_store::ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &object_store::path::Path,
        to: &object_store::path::Path,
        opts: object_store::CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, opts).await
    }
}

struct AutoGdFixture {
    metadata: Arc<crate::metadata::memory::MemoryMetadata>,
    catalog: Arc<crate::catalog::MemoryCatalog>,
    counter: Arc<GdGetCountStore>,
    writer_engine: Arc<Engine>,
    engine: Arc<Engine>,
    api: Arc<Api>,
    principal: Principal,
    record: IndexRecord,
    shards: Vec<IndexId>,
    writers: Vec<crate::model::WriterToken>,
}

async fn setup_auto_gd_fixture(tenant: &str, shard_count: usize) -> AutoGdFixture {
    use crate::api::ApiConfig;
    use crate::metadata::Metadata;
    use crate::model::{Document, IndexSchema, Metric};
    use s3v_catalog::Catalog;

    let inner = Arc::new(object_store::memory::InMemory::new());
    let counter = Arc::new(GdGetCountStore::new(inner));
    let blobs = Arc::new(
        crate::storage::ObjectStoreBlob::with_limits(counter.clone(), 64, Duration::from_secs(5))
            .unwrap(),
    );
    let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
    let catalog = Arc::new(crate::catalog::MemoryCatalog::new(metadata.clone()));
    let writer_engine = Arc::new(
        Engine::with_limits_and_metrics(
            metadata.clone(),
            blobs.clone(),
            crate::engine::EngineLimits {
                cpu_tasks: 8,
                background_operations: 8,
                ..crate::engine::EngineLimits::default()
            },
            Arc::new(crate::metrics::Metrics::default()),
        )
        .unwrap()
        .with_vector_only_checkpoints(true)
        .with_centroid_blocks(true),
    );
    let engine = Arc::new(
        Engine::with_limits_and_metrics(
            metadata.clone(),
            blobs,
            crate::engine::EngineLimits {
                cpu_tasks: 8,
                background_operations: 8,
                ..crate::engine::EngineLimits::default()
            },
            Arc::new(crate::metrics::Metrics::default()),
        )
        .unwrap()
        .with_checkpoint_cache(64 * 1024 * 1024)
        .with_vector_only_checkpoints(true)
        .with_centroid_blocks(true)
        .with_centroid_probes(4),
    );
    let principal = Principal::local(tenant.into()).unwrap();
    let schema = IndexSchema {
        version: 1,
        dimension: 4,
        metric: Metric::Cosine,
    };
    catalog
        .create_bucket(principal.tenant(), "bucket")
        .await
        .unwrap();
    let record = catalog
        .create_sharded_index(
            principal.tenant(),
            "bucket",
            "auto-gd",
            &schema,
            Vec::new(),
            shard_count,
        )
        .await
        .unwrap();
    let shards = record.effective_shards().to_vec();
    let mut writers = vec![None; shard_count];
    let results: Vec<(usize, crate::model::WriterToken, Snapshot)> =
        futures::stream::iter(shards.iter().cloned().enumerate())
            .map(|(i, shard_id)| {
                let writer_engine = writer_engine.clone();
                let metadata = metadata.clone();
                let principal = principal.clone();
                let schema = schema.clone();
                async move {
                    writer_engine
                        .create_index(&principal, &shard_id, &schema)
                        .await
                        .unwrap();
                    let writer = writer_engine
                        .claim_writer(&principal, &shard_id, "w-auto-gd")
                        .await
                        .unwrap();
                    let tag = if i < 16 { "alpha" } else { "beta" };
                    let mut mutations = Vec::with_capacity(s3v_index::MIN_RECORDS);
                    for d in 0..s3v_index::MIN_RECORDS {
                        let mut meta = BTreeMap::new();
                        meta.insert("tag".into(), serde_json::json!(tag));
                        meta.insert(
                            "bucket_id".into(),
                            serde_json::json!(if i < 16 { 10 } else { 100 }),
                        );
                        let vector = if i < 16 {
                            vec![1.0, (d % 13) as f32 * 0.01, 0.0, 0.0]
                        } else {
                            vec![0.0, 1.0, (d % 13) as f32 * 0.01, 0.0]
                        };
                        mutations.push(Mutation::Upsert {
                            document: Document {
                                key: format!("s{i}-doc-{d:04}"),
                                vector,
                                metadata: meta,
                                text: None,
                            },
                        });
                    }
                    for (chunk_idx, chunk) in mutations.chunks(256).enumerate() {
                        writer_engine
                            .apply(
                                &principal,
                                &shard_id,
                                &writer,
                                &format!("auto-gd-req-{i}-{chunk_idx}"),
                                chunk.to_vec(),
                            )
                            .await
                            .unwrap();
                    }
                    writer_engine
                        .checkpoint(&principal, &shard_id, &writer, 0)
                        .await
                        .unwrap();
                    let snap = metadata.snapshot(&shard_id).await.unwrap();
                    (i, writer, snap)
                }
            })
            .buffer_unordered(8)
            .collect()
            .await;
    for (i, writer, snap) in results {
        engine.seed_cached_eventual_snapshot_for_test(&shards[i], snap);
        writers[i] = Some(writer);
    }
    let writers: Vec<_> = writers.into_iter().map(Option::unwrap).collect();
    let api = Arc::new(
        Api::new(
            engine.clone(),
            catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "auto-gd-reader".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true),
    );
    AutoGdFixture {
        metadata,
        catalog,
        counter,
        writer_engine,
        engine,
        api,
        principal,
        record,
        shards,
        writers,
    }
}
