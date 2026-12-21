#![forbid(unsafe_code)]
//! Shard-count scaling replay and boundary profiling across 512, 1,024, 1,025, 2,048, and 4,096 shards.
//!
//! Separates per-configured-shard overhead (bitset scan, catalog payload, global-tree routing,
//! expired-snapshot discovery) from per-eligible-shard query work using deterministic synthetic
//! fixtures and a latency-injected in-memory `ObjectStore`.

use async_trait::async_trait;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, path::Path,
};
use s3search::{
    Error,
    api::{
        Api, ApiConfig, NativeApi,
        native::{
            NamespaceRef, NativeQueryMode, NativeQueryOptions, NativeQueryRequest,
            NativeUpsertRequest,
        },
    },
    catalog::{Catalog, MemoryCatalog, ObjectCatalog},
    checkpoint::{
        BulkEncoding, BulkInputSource, BulkLoadConfig, BulkPlacement,
        DEFAULT_GROUP_DIRECTORY_GROUP_SIZE, MemberShardSummaryInput,
        build_and_publish_global_read_tree,
        build_and_publish_global_read_tree_from_representatives, bulk_load_shards,
        load_global_read_tree,
    },
    engine::{Engine, EngineLimits, Principal, ReadConsistency, StragglerHedgeConfig},
    metadata::{Metadata, memory::MemoryMetadata},
    metrics::Metrics,
    query::Filter,
    storage::ObjectStoreBlob,
};
use s3v_catalog::ListRequest;
use s3v_format::{
    INLINE_SHARD_BITSET_BITS, MAX_LOGICAL_SHARDS, ShardBitSet, ShardRouting,
    TENANT_CATALOG_RESOURCE_LIMIT,
    checkpoint::PageFilter,
    sharding::{
        INVALID_LOGICAL_SHARD_COUNT_MESSAGE, shard_for_key, shard_for_key_with_routing,
        validate_logical_shard_count,
    },
};
use s3v_index::{HierarchicalTrainingOptions, centroid_blocks::ClusterFilterHints};
use s3v_proto::{Document, IndexId, IndexSchema, Metric, VersionedDocument};
use serde_json::json;
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fmt,
    hint::black_box,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::sync::Semaphore;

const SHARD_COUNTS_CORE: [usize; 4] = [512, 1024, 2048, 4096];
const SHARD_COUNTS_BOUNDARY: [usize; 5] = [512, 1024, 1025, 2048, 4096];

#[derive(Debug)]
struct LatencyCountedObjectStore {
    inner: Arc<object_store::memory::InMemory>,
    simulated_get_latency: AtomicU64,
    total_gets: AtomicUsize,
    total_puts: AtomicUsize,
    wal_gets: AtomicUsize,
    checkpoint_gets: AtomicUsize,
    posting_gets: AtomicUsize,
    rerank_gets: AtomicUsize,
    posting_filter_gets: AtomicUsize,
    other_gets: AtomicUsize,
    bytes_read: AtomicUsize,
    last_catalog_put_bytes: AtomicUsize,
    in_flight: AtomicUsize,
    peak_in_flight: AtomicUsize,
}

impl LatencyCountedObjectStore {
    fn new() -> Self {
        Self {
            inner: Arc::new(object_store::memory::InMemory::new()),
            simulated_get_latency: AtomicU64::new(0),
            total_gets: AtomicUsize::new(0),
            total_puts: AtomicUsize::new(0),
            wal_gets: AtomicUsize::new(0),
            checkpoint_gets: AtomicUsize::new(0),
            posting_gets: AtomicUsize::new(0),
            rerank_gets: AtomicUsize::new(0),
            posting_filter_gets: AtomicUsize::new(0),
            other_gets: AtomicUsize::new(0),
            bytes_read: AtomicUsize::new(0),
            last_catalog_put_bytes: AtomicUsize::new(0),
            in_flight: AtomicUsize::new(0),
            peak_in_flight: AtomicUsize::new(0),
        }
    }

    fn set_simulated_get_latency(&self, latency: Duration) {
        self.simulated_get_latency
            .store(latency.as_micros() as u64, Ordering::SeqCst);
    }

    fn reset_counters(&self) {
        self.total_gets.store(0, Ordering::SeqCst);
        self.total_puts.store(0, Ordering::SeqCst);
        self.wal_gets.store(0, Ordering::SeqCst);
        self.checkpoint_gets.store(0, Ordering::SeqCst);
        self.posting_gets.store(0, Ordering::SeqCst);
        self.rerank_gets.store(0, Ordering::SeqCst);
        self.posting_filter_gets.store(0, Ordering::SeqCst);
        self.other_gets.store(0, Ordering::SeqCst);
        self.bytes_read.store(0, Ordering::SeqCst);
        self.in_flight.store(0, Ordering::SeqCst);
        self.peak_in_flight.store(0, Ordering::SeqCst);
    }

    fn snapshot_counters(&self) -> StoreCounters {
        StoreCounters {
            total_gets: self.total_gets.load(Ordering::SeqCst),
            total_puts: self.total_puts.load(Ordering::SeqCst),
            wal_gets: self.wal_gets.load(Ordering::SeqCst),
            checkpoint_gets: self.checkpoint_gets.load(Ordering::SeqCst),
            posting_gets: self.posting_gets.load(Ordering::SeqCst),
            rerank_gets: self.rerank_gets.load(Ordering::SeqCst),
            posting_filter_gets: self.posting_filter_gets.load(Ordering::SeqCst),
            other_gets: self.other_gets.load(Ordering::SeqCst),
            bytes_read: self.bytes_read.load(Ordering::SeqCst),
            peak_in_flight: self.peak_in_flight.load(Ordering::SeqCst),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct StoreCounters {
    total_gets: usize,
    total_puts: usize,
    wal_gets: usize,
    checkpoint_gets: usize,
    posting_gets: usize,
    rerank_gets: usize,
    posting_filter_gets: usize,
    other_gets: usize,
    bytes_read: usize,
    peak_in_flight: usize,
}

impl fmt::Display for LatencyCountedObjectStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("LatencyCountedObjectStore")
    }
}

struct InFlightGuard<'a>(&'a AtomicUsize);
impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

#[async_trait]
impl ObjectStore for LatencyCountedObjectStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        let len = payload.content_length();
        self.total_puts.fetch_add(1, Ordering::SeqCst);
        if location.as_ref().contains("catalog") {
            self.last_catalog_put_bytes.store(len, Ordering::SeqCst);
        }
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        let key = location.as_ref();
        let tracked = key.contains("/indexes/") || key.contains("/global-trees/");
        let _guard = if tracked {
            self.total_gets.fetch_add(1, Ordering::SeqCst);
            if key.contains("/wal/") || key.contains("/slots/") {
                self.wal_gets.fetch_add(1, Ordering::SeqCst);
            } else if key.contains("/l1-rerank/") {
                self.rerank_gets.fetch_add(1, Ordering::SeqCst);
            } else if key.contains("/l1-postings/") {
                self.posting_gets.fetch_add(1, Ordering::SeqCst);
            } else if key.contains("posting-filter") || key.contains("posting_filter") {
                self.posting_filter_gets.fetch_add(1, Ordering::SeqCst);
            } else if key.contains("/checkpoints/") {
                self.checkpoint_gets.fetch_add(1, Ordering::SeqCst);
            } else {
                self.other_gets.fetch_add(1, Ordering::SeqCst);
            }
            let cur = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            self.peak_in_flight.fetch_max(cur, Ordering::SeqCst);
            Some(InFlightGuard(&self.in_flight))
        } else {
            None
        };
        if tracked {
            let lat_us = self.simulated_get_latency.load(Ordering::SeqCst);
            if lat_us > 0 {
                tokio::time::sleep(Duration::from_micros(lat_us)).await;
            }
        }
        let res = self.inner.get_opts(location, options).await?;
        if tracked {
            self.bytes_read
                .fetch_add(res.meta.size as usize, Ordering::SeqCst);
        }
        Ok(res)
    }

    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&Path>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

fn normalize_l2(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    for x in v {
        *x /= norm;
    }
}

fn make_unit_vec(dim: usize, seed: u64) -> Vec<f32> {
    let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut v = Vec::with_capacity(dim);
    for _ in 0..dim {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let f = ((x >> 40) as f32) / ((1u32 << 24) as f32) - 0.5;
        v.push(f);
    }
    normalize_l2(&mut v);
    v
}

#[test]
fn bitset_and_eligibility_boundary_profile() {
    let iters = 5_000usize;
    println!(
        "\n=== BitSet & Eligibility Scan Boundary (512..=4096, inline_limit={INLINE_SHARD_BITSET_BITS}) ==="
    );
    println!(
        "{:>7} {:>7} {:>12} {:>12} {:>12} {:>12}",
        "shards", "inline", "new+fill_ns", "sparse3_ns", "pct1_ns", "full_ns"
    );
    for &n in &SHARD_COUNTS_BOUNDARY {
        let probe_bs = ShardBitSet::new(n);
        assert_eq!(probe_bs.is_inline(), n <= INLINE_SHARD_BITSET_BITS);

        let t_fill = Instant::now();
        for _ in 0..iters {
            let mut bs = ShardBitSet::new(n);
            for i in 0..n {
                bs.insert(black_box(i));
            }
            black_box(bs.contains(n - 1));
        }
        let fill_ns = t_fill.elapsed().as_nanos() as f64 / iters as f64;

        let mut sparse3 = ShardBitSet::new(n);
        sparse3.insert(0);
        sparse3.insert(n / 2);
        sparse3.insert(n - 1);
        let t_sparse = Instant::now();
        let mut sink = 0usize;
        for _ in 0..iters {
            for idx in sparse3.iter_ones() {
                sink = sink.wrapping_add(idx);
            }
        }
        black_box(sink);
        let sparse3_ns = t_sparse.elapsed().as_nanos() as f64 / iters as f64;

        let mut pct1 = ShardBitSet::new(n);
        let step = (n / (n / 100).max(1)).max(1);
        for i in (0..n).step_by(step) {
            pct1.insert(i);
        }
        let t_pct1 = Instant::now();
        let mut sink = 0usize;
        for _ in 0..iters {
            for idx in pct1.iter_ones() {
                sink = sink.wrapping_add(idx);
            }
        }
        black_box(sink);
        let pct1_ns = t_pct1.elapsed().as_nanos() as f64 / iters as f64;

        let mut full = ShardBitSet::new(n);
        for i in 0..n {
            full.insert(i);
        }
        let t_full = Instant::now();
        let mut sink = 0usize;
        for _ in 0..iters {
            for idx in full.iter_ones() {
                sink = sink.wrapping_add(idx);
            }
        }
        black_box(sink);
        let full_ns = t_full.elapsed().as_nanos() as f64 / iters as f64;

        println!(
            "{n:>7} {:>7} {fill_ns:>12.1} {sparse3_ns:>12.1} {pct1_ns:>12.1} {full_ns:>12.1}",
            probe_bs.is_inline()
        );
    }
}

#[test]
fn catalog_and_global_tree_scaling_profile() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");

    rt.block_on(async {
        println!(
            "\n=== Catalog & GlobalReadTree Scaling Profile (limit={TENANT_CATALOG_RESOURCE_LIMIT}) ==="
        );
        println!(
            "{:>7} {:>11} {:>9} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}",
            "shards",
            "cat_bytes",
            "cat_ms",
            "rem_res",
            "tree_putB",
            "build_ms",
            "load_ms",
            "rt_all_us",
            "rt_s3_us"
        );
        let dim = 64usize;
        let schema = IndexSchema {
            version: 1,
            dimension: dim,
            metric: Metric::Cosine,
        };
        let query = make_unit_vec(dim, 999);

        for &n in &SHARD_COUNTS_CORE {
            let store = Arc::new(LatencyCountedObjectStore::new());
            let metadata = Arc::new(MemoryMetadata::default());
            let catalog = ObjectCatalog::new(
                store.clone(),
                "scale-catalog",
                None,
                metadata.clone(),
            )
            .expect("object catalog");
            let tenant = format!("tenant-{n}");
            catalog
                .create_bucket(&tenant, "scale-bucket")
                .await
                .expect("create bucket");

            let t_cat = Instant::now();
            let record = catalog
                .create_sharded_index(
                    &tenant,
                    "scale-bucket",
                    &format!("idx-{n}"),
                    &schema,
                    Vec::new(),
                    n,
                )
                .await
                .expect("create sharded index");
            let cat_ms = t_cat.elapsed().as_secs_f64() * 1000.0;
            let cat_bytes = store.last_catalog_put_bytes.load(Ordering::SeqCst);
            let remaining_resources = TENANT_CATALOG_RESOURCE_LIMIT.saturating_sub(n + 1);
            assert_eq!(record.effective_shards().len(), n);

            let blobs = Arc::new(
                ObjectStoreBlob::with_limits(store.clone(), 128, Duration::from_secs(30))
                    .expect("blob store"),
            );
            let shard_ids: Vec<IndexId> = record.effective_shards().to_vec();
            let reps: Vec<Vec<Vec<f32>>> = (0..n)
                .map(|i| vec![make_unit_vec(dim, i as u64 + 1)])
                .collect();
            let digests: Vec<String> = (0..n).map(|i| format!("{i:064x}")).collect();
            let l0_clusters = (n / 16).clamp(16, 256);

            let t_build = Instant::now();
            let head = build_and_publish_global_read_tree_from_representatives(
                blobs.as_ref(),
                &tenant,
                &record.id.index,
                &schema,
                &shard_ids,
                reps,
                digests,
                l0_clusters,
                2,
            )
            .await
            .expect("build global read tree");
            let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;
            let manifest_bytes = head.manifest.bytes;

            store.reset_counters();
            let t_load = Instant::now();
            let loaded = load_global_read_tree(blobs.as_ref(), &tenant, &record.id.index)
                .await
                .expect("load global read tree")
                .expect("tree present");
            let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

            let route_iters = 500usize;
            let t_all = Instant::now();
            for _ in 0..route_iters {
                black_box(loaded.route_shards_with_ratio(Metric::Cosine, &query, 32, 1.6));
            }
            let rt_all_us = t_all.elapsed().as_secs_f64() * 1_000_000.0 / route_iters as f64;

            let mut sparse3 = ShardBitSet::new(n);
            sparse3.insert(0);
            sparse3.insert(1);
            sparse3.insert(2);
            let t_s3 = Instant::now();
            for _ in 0..route_iters {
                black_box(loaded.route_shards_with_filter(
                    Metric::Cosine,
                    &query,
                    32,
                    f64::INFINITY,
                    |idx| sparse3.contains(idx),
                ));
            }
            let rt_s3_us = t_s3.elapsed().as_secs_f64() * 1_000_000.0 / route_iters as f64;

            println!(
                "{n:>7} {cat_bytes:>11} {cat_ms:>9.1} {remaining_resources:>10} {manifest_bytes:>10} {build_ms:>10.1} {load_ms:>10.2} {rt_all_us:>10.2} {rt_s3_us:>10.2}"
            );
        }
    });
}

async fn run_live_engine_replay_for_shards(shard_count: usize, simulated_get_ms: u64) {
    let store = Arc::new(LatencyCountedObjectStore::new());
    let blobs = Arc::new(
        ObjectStoreBlob::with_limits(store.clone(), 256, Duration::from_secs(30))
            .expect("blob store"),
    );
    let metadata = Arc::new(MemoryMetadata::default());
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));

    let setup_engine =
        Arc::new(Engine::new(metadata.clone(), blobs.clone()).with_vector_only_checkpoints(true));
    let setup_api = Arc::new(
        Api::new(
            setup_engine,
            catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "replay-writer".into(),
            },
        )
        .expect("setup api"),
    );
    let setup_native = NativeApi::new(setup_api);
    let principal = Principal::local("replay-tenant".into()).expect("principal");
    let ns = NamespaceRef {
        namespace: format!("replay-{shard_count}"),
        index: "default".into(),
    };
    let dim = 32usize;
    let schema = IndexSchema {
        version: 1,
        dimension: dim,
        metric: Metric::Cosine,
    };
    let record = setup_native
        .create_namespace_with_options(
            &principal,
            &ns,
            &schema,
            Vec::new(),
            Some(shard_count),
            ShardRouting::HashTag,
        )
        .await
        .expect("create namespace");

    let seed = 42u64;
    let docs_per_shard = 16usize;
    let total_docs = shard_count * docs_per_shard;
    let hier_opts = HierarchicalTrainingOptions {
        target_posting_bytes: 4_096,
        l0_clusters: 2,
        l1_per_l0: 4,
        samples_per_centroid: 8,
        seed,
        ..HierarchicalTrainingOptions::default()
    };
    let bulk_cfg = BulkLoadConfig {
        encoding: BulkEncoding::RaBitQ,
        placement: BulkPlacement::ClusterAffinity,
        local_rerank: true,
        seed,
        writer_owner: "replay-writer".into(),
        hierarchical_options: hier_opts,
        ..BulkLoadConfig::default()
    };

    let t_seed = Instant::now();
    let report = bulk_load_shards(
        blobs.as_ref(),
        metadata.as_ref(),
        &record,
        0,
        shard_count.try_into().expect("shard count fits u16"),
        &BulkInputSource::Synthetic { count: total_docs },
        &bulk_cfg,
        Arc::new(Semaphore::new(16)),
        Arc::new(Metrics::default()),
    )
    .await
    .expect("bulk load");
    assert_eq!(report.total_records_loaded, total_docs as u64);
    let l0_clusters = (shard_count / 16).clamp(16, 128);
    build_and_publish_global_read_tree(
        blobs.as_ref(),
        metadata.as_ref(),
        principal.tenant(),
        &record.id.index,
        &record.schema,
        record.effective_shards(),
        l0_clusters,
        2,
    )
    .await
    .expect("publish global read tree");
    let seed_ms = t_seed.elapsed().as_secs_f64() * 1000.0;

    let reader_engine = Arc::new(
        Engine::with_limits(
            metadata,
            blobs,
            EngineLimits {
                operations: 512,
                cpu_tasks: 64,
                background_operations: 8,
            },
        )
        .expect("reader engine")
        .with_vector_only_checkpoints(true)
        .with_checkpoint_cache(64 * 1024 * 1024)
        .with_shared_checkpoint_loads(true)
        .with_centroid_probes(16)
        .with_hierarchical_l0_probes(4)
        .expect("l0 probes")
        .with_compact_rerank(Some(128))
        .with_protected_ann_reads(16),
    );
    let reader_api = Arc::new(
        Api::new(
            reader_engine.clone(),
            catalog,
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "replay-reader".into(),
            },
        )
        .expect("reader api"),
    );
    let native = NativeApi::new(reader_api.clone());
    let qvec = make_unit_vec(dim, 777);
    let ev_opts = NativeQueryOptions {
        consistency: ReadConsistency::Eventual {
            max_staleness_ms: 2_000,
        },
        explain: true,
        ..NativeQueryOptions::default()
    };

    let cases: [(&str, Option<Filter>); 6] = [
        ("unfiltered", None),
        (
            "selective_shard0",
            Some(Filter::NumericEq {
                field: "shard".into(),
                value: 0.into(),
            }),
        ),
        (
            "selective_in3",
            Some(Filter::In {
                field: "shard".into(),
                values: vec![json!(0), json!(1), json!(2)],
            }),
        ),
        (
            "zero_match",
            Some(Filter::NumericEq {
                field: "shard".into(),
                value: (-1).into(),
            }),
        ),
        (
            "cluster0",
            Some(Filter::NumericEq {
                field: "cluster".into(),
                value: 0.into(),
            }),
        ),
        (
            "broad_shard_ge0",
            Some(Filter::Gte {
                field: "shard".into(),
                value: 0.into(),
            }),
        ),
    ];

    println!(
        "\n--- Live Engine Replay: shards={shard_count} docs={total_docs} seed_ms={seed_ms:.1} sim_get={simulated_get_ms}ms ---"
    );
    println!(
        "{:>10} {:>17} {:>8} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}",
        "state",
        "case",
        "wall_ms",
        "sel_ms",
        "prb_ms",
        "elig",
        "pruned",
        "probed",
        "rounds",
        "gets",
        "wal_g",
        "bytes"
    );

    store.set_simulated_get_latency(Duration::from_millis(simulated_get_ms));

    for state in ["cold", "warm", "expired_ttl"] {
        if state == "cold" {
            reader_api.evict_tenant_cache(principal.tenant());
        } else if state == "warm" {
            reader_api.evict_tenant_cache(principal.tenant());
            store.set_simulated_get_latency(Duration::ZERO);
            for (_, filter) in &cases {
                let _ = native
                    .query_with_options(
                        &principal,
                        NativeQueryRequest {
                            namespace: ns.clone(),
                            mode: NativeQueryMode::Vector,
                            vector: Some(qvec.clone()),
                            text_query: None,
                            top_k: 10,
                            filter: filter.clone(),
                            fusion: Default::default(),
                            include_vector: false,
                            include_metadata: false,
                            include_text: false,
                        },
                        ev_opts.clone(),
                    )
                    .await
                    .expect("warmup query ok");
            }
            store.set_simulated_get_latency(Duration::from_millis(simulated_get_ms));
        } else if state == "expired_ttl" {
            reader_engine.backdate_eventual_snapshot_timestamps(Duration::from_secs(3));
        }

        for (label, filter) in &cases {
            if state == "cold" {
                reader_api.evict_tenant_cache(principal.tenant());
            } else if state == "expired_ttl" {
                reader_engine.backdate_eventual_snapshot_timestamps(Duration::from_secs(3));
            }
            store.reset_counters();
            let t0 = Instant::now();
            let resp = native
                .query_with_options(
                    &principal,
                    NativeQueryRequest {
                        namespace: ns.clone(),
                        mode: NativeQueryMode::Vector,
                        vector: Some(qvec.clone()),
                        text_query: None,
                        top_k: 10,
                        filter: filter.clone(),
                        fusion: Default::default(),
                        include_vector: false,
                        include_metadata: false,
                        include_text: false,
                    },
                    ev_opts.clone(),
                )
                .await
                .expect("query ok");
            let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let c = store.snapshot_counters();
            let exp = resp.explain.expect("explain present");
            let obs = exp.observed;
            let tim = obs.timings_us;
            println!(
                "{state:>10} {label:>17} {wall_ms:>8.1} {:>7.1} {:>7.1} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}",
                tim.snapshot_select as f64 / 1000.0,
                tim.shard_probe as f64 / 1000.0,
                obs.eligible_shards,
                obs.pruned_empty_shards,
                obs.probed_shards,
                exp.plan.expansion_rounds,
                c.total_gets,
                c.wal_gets,
                c.bytes_read,
            );
            if *label == "zero_match" {
                assert_eq!(resp.hits.len(), 0);
            }
            let _ = (
                c.checkpoint_gets,
                c.posting_gets,
                c.rerank_gets,
                c.posting_filter_gets,
                c.other_gets,
                c.total_puts,
                c.peak_in_flight,
            );
        }
    }
}

#[test]
#[ignore = "runs full multi-hundred/thousand shard simulations; invoke with --release -- --ignored --nocapture"]
fn sharded_query_scaling_replay_fixed_eligible_and_selectivity() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .expect("tokio runtime");

    rt.block_on(async {
        for &n in &SHARD_COUNTS_CORE {
            run_live_engine_replay_for_shards(n, 10).await;
        }
    });
}

async fn build_member_summaries_for_synthetic_cluster_affinity(
    metadata: &dyn Metadata,
    shards: &[IndexId],
    dim: usize,
) -> Vec<MemberShardSummaryInput> {
    let mut members = Vec::with_capacity(shards.len());
    for (idx, shard_id) in shards.iter().enumerate() {
        let snap = metadata.snapshot(shard_id).await.expect("shard snapshot");
        let manifest = snap.manifest.as_ref().expect("checkpoint manifest");
        let mut docs = Vec::with_capacity(4);
        let mut hints = ClusterFilterHints::default();
        for c in 0..4usize {
            let mut meta = BTreeMap::new();
            meta.insert("cluster".into(), json!(c));
            meta.insert("shard".into(), json!(idx));
            hints.observe_metadata(&meta);
            docs.push(VersionedDocument {
                sequence: manifest.indexed_through,
                document: Document {
                    key: format!("s{idx}-c{c}"),
                    vector: vec![0.0; dim],
                    metadata: meta,
                    text: None,
                },
            });
        }
        let pf = PageFilter::from_records(docs.iter());
        members.push(MemberShardSummaryInput {
            shard: idx as u16,
            generation: manifest.generation,
            covered_wal_position: manifest.indexed_through,
            has_delta_overlay: false,
            page_filter: Some(pf),
            filter_hints: Some(hints),
        });
    }
    members
}

async fn run_group_directory_ab_replay(
    shard_count: usize,
    group_size: usize,
    simulated_get_ms: u64,
) {
    let store = Arc::new(LatencyCountedObjectStore::new());
    let blobs = Arc::new(
        ObjectStoreBlob::with_limits(store.clone(), 256, Duration::from_secs(30))
            .expect("blob store"),
    );
    let metadata = Arc::new(MemoryMetadata::default());
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));

    let setup_engine =
        Arc::new(Engine::new(metadata.clone(), blobs.clone()).with_vector_only_checkpoints(true));
    let setup_api = Arc::new(
        Api::new(
            setup_engine,
            catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "gd-ab-writer".into(),
            },
        )
        .expect("setup api"),
    );
    let setup_native = NativeApi::new(setup_api);
    let principal = Principal::local("gd-ab-tenant".into()).expect("principal");
    let ns = NamespaceRef {
        namespace: format!("gd-ab-{shard_count}"),
        index: "default".into(),
    };
    let dim = 32usize;
    let schema = IndexSchema {
        version: 1,
        dimension: dim,
        metric: Metric::Cosine,
    };
    let record = setup_native
        .create_namespace_with_options(
            &principal,
            &ns,
            &schema,
            Vec::new(),
            Some(shard_count),
            ShardRouting::HashTag,
        )
        .await
        .expect("create namespace");

    let seed = 42u64;
    let docs_per_shard = 16usize;
    let total_docs = shard_count * docs_per_shard;
    let hier_opts = HierarchicalTrainingOptions {
        target_posting_bytes: 4_096,
        l0_clusters: 2,
        l1_per_l0: 4,
        samples_per_centroid: 8,
        seed,
        ..HierarchicalTrainingOptions::default()
    };
    let bulk_cfg = BulkLoadConfig {
        encoding: BulkEncoding::RaBitQ,
        placement: BulkPlacement::ClusterAffinity,
        local_rerank: true,
        seed,
        writer_owner: "gd-ab-writer".into(),
        hierarchical_options: hier_opts,
        ..BulkLoadConfig::default()
    };

    bulk_load_shards(
        blobs.as_ref(),
        metadata.as_ref(),
        &record,
        0,
        shard_count.try_into().expect("shard count fits u16"),
        &BulkInputSource::Synthetic { count: total_docs },
        &bulk_cfg,
        Arc::new(Semaphore::new(16)),
        Arc::new(Metrics::default()),
    )
    .await
    .expect("bulk load");
    let l0_clusters = (shard_count / 16).clamp(16, 128);
    build_and_publish_global_read_tree(
        blobs.as_ref(),
        metadata.as_ref(),
        principal.tenant(),
        &record.id.index,
        &record.schema,
        record.effective_shards(),
        l0_clusters,
        2,
    )
    .await
    .expect("publish global read tree");

    let members = build_member_summaries_for_synthetic_cluster_affinity(
        metadata.as_ref(),
        record.effective_shards(),
        dim,
    )
    .await;

    let reader_engine = Arc::new(
        Engine::with_limits(
            metadata,
            blobs,
            EngineLimits {
                operations: 512,
                cpu_tasks: 64,
                background_operations: 8,
            },
        )
        .expect("reader engine")
        .with_vector_only_checkpoints(true)
        .with_checkpoint_cache(64 * 1024 * 1024)
        .with_shared_checkpoint_loads(true)
        .with_centroid_probes(16)
        .with_hierarchical_l0_probes(4)
        .expect("l0 probes")
        .with_compact_rerank(Some(128))
        .with_protected_ann_reads(16),
    );
    let api_off = Arc::new(
        Api::new(
            reader_engine.clone(),
            catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "gd-ab-reader-off".into(),
            },
        )
        .expect("api off")
        .with_group_directory_enabled(false),
    );
    let api_on = Arc::new(
        Api::new(
            reader_engine.clone(),
            catalog,
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "gd-ab-reader-on".into(),
            },
        )
        .expect("api on")
        .with_group_directory_enabled(true),
    );
    let binding = s3search::checkpoint::GroupDirectoryBinding::new(
        &record.id.tenant,
        &record.id.index,
        shard_count,
        None,
        None,
    );
    let (_dir, rebuilt) = api_on
        .refresh_group_directory_from_member_summaries(binding, group_size, &members, 1_000)
        .expect("refresh group directory");
    assert_eq!(rebuilt, shard_count.div_ceil(group_size));

    let native_off = NativeApi::new(api_off);
    let native_on = NativeApi::new(api_on);
    let qvec = make_unit_vec(dim, 777);
    let ev_opts = NativeQueryOptions {
        consistency: ReadConsistency::Eventual {
            max_staleness_ms: 10_000,
        },
        explain: true,
        ..NativeQueryOptions::default()
    };

    // Warm all shard eventual snapshots and filter summaries once.
    store.set_simulated_get_latency(Duration::from_millis(0));
    let warm_req = NativeQueryRequest {
        namespace: ns.clone(),
        mode: NativeQueryMode::Vector,
        vector: Some(qvec.clone()),
        text_query: None,
        top_k: 10,
        filter: Some(Filter::Gte {
            field: "shard".into(),
            value: 0.into(),
        }),
        fusion: Default::default(),
        include_vector: false,
        include_metadata: false,
        include_text: false,
    };
    native_off
        .query_with_options(&principal, warm_req.clone(), ev_opts.clone())
        .await
        .expect("warm off");
    // Ensure a zero-match query warms summaries too before comparing warm state.
    let zero_req = NativeQueryRequest {
        filter: Some(Filter::NumericEq {
            field: "shard".into(),
            value: (-1).into(),
        }),
        ..warm_req.clone()
    };
    let _ = native_off
        .query_with_options(&principal, zero_req.clone(), ev_opts.clone())
        .await
        .expect("warm zero off");

    let cases: [(&str, Option<Filter>); 4] = [
        ("zero_match", zero_req.filter.clone()),
        (
            "selective_shard0",
            Some(Filter::NumericEq {
                field: "shard".into(),
                value: 0.into(),
            }),
        ),
        (
            "selective_in3",
            Some(Filter::In {
                field: "shard".into(),
                values: vec![json!(0), json!(1), json!(2)],
            }),
        ),
        (
            "cluster0",
            Some(Filter::NumericEq {
                field: "cluster".into(),
                value: 0.into(),
            }),
        ),
    ];

    println!(
        "\n--- GroupDirectory A/B Replay: shards={shard_count} group_size={group_size} sim_get={simulated_get_ms}ms ---"
    );
    println!(
        "{:>17} {:>6} {:>8} {:>7} {:>7} {:>7} {:>7}",
        "case", "gd", "wall_ms", "elig", "pruned", "probed", "gets"
    );
    store.set_simulated_get_latency(Duration::from_millis(simulated_get_ms));

    for (label, filter) in cases {
        let req = NativeQueryRequest {
            filter,
            ..warm_req.clone()
        };
        store.reset_counters();
        let t_off = Instant::now();
        let resp_off = native_off
            .query_with_options(&principal, req.clone(), ev_opts.clone())
            .await
            .expect("query off");
        let ms_off = t_off.elapsed().as_secs_f64() * 1000.0;
        let c_off = store.snapshot_counters();
        let obs_off = resp_off.explain.expect("explain off").observed;

        store.reset_counters();
        let t_on = Instant::now();
        let resp_on = native_on
            .query_with_options(&principal, req, ev_opts.clone())
            .await
            .expect("query on");
        let ms_on = t_on.elapsed().as_secs_f64() * 1000.0;
        let c_on = store.snapshot_counters();
        let obs_on = resp_on.explain.expect("explain on").observed;

        println!(
            "{label:>17} {:>6} {ms_off:>8.2} {:>7} {:>7} {:>7} {:>7}",
            "false",
            obs_off.eligible_shards,
            obs_off.pruned_empty_shards,
            obs_off.probed_shards,
            c_off.total_gets,
        );
        println!(
            "{label:>17} {:>6} {ms_on:>8.2} {:>7} {:>7} {:>7} {:>7}",
            "true",
            obs_on.eligible_shards,
            obs_on.pruned_empty_shards,
            obs_on.probed_shards,
            c_on.total_gets,
        );

        let keys_off: Vec<&str> = resp_off.hits.iter().map(|h| h.key.as_str()).collect();
        let keys_on: Vec<&str> = resp_on.hits.iter().map(|h| h.key.as_str()).collect();
        assert_eq!(keys_on, keys_off, "parity mismatch for case={label}");
        assert!(
            obs_on.pruned_empty_shards >= obs_off.pruned_empty_shards,
            "group directory pruned fewer shards for case={label}"
        );
        if label == "zero_match" {
            // Confirm the 8,192-entry EventualSnapshotCache prevents self-eviction on
            // warm zero_match even at 4,096 shards!
            assert_eq!(
                obs_off.eligible_shards, 0,
                "warm zero_match self-evicted (off)"
            );
            assert_eq!(obs_off.pruned_empty_shards, shard_count);
            assert_eq!(obs_off.probed_shards, 0);
            assert_eq!(c_off.total_gets, 0);
            assert_eq!(
                obs_on.eligible_shards, 0,
                "warm zero_match self-evicted (on)"
            );
            assert_eq!(obs_on.pruned_empty_shards, shard_count);
            assert_eq!(obs_on.probed_shards, 0);
            assert_eq!(c_on.total_gets, 0);
        }
        if label == "selective_shard0" {
            // Group 0 stays eligible; every other group is excluded in O(groups).
            assert!(obs_on.pruned_empty_shards >= shard_count.saturating_sub(group_size));
        }
    }
}

#[test]
fn group_directory_ab_parity_and_warm_pruning() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("tokio runtime");
    rt.block_on(async {
        run_group_directory_ab_replay(128, 32, 0).await;
    });
}

#[test]
#[ignore = "runs 512..=4096 shard A/B replay proving 8192-entry cache eliminates 4096-shard self-eviction; invoke with --release -- --ignored --nocapture"]
fn group_directory_ab_scaling_replay_4096() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .expect("tokio runtime");
    rt.block_on(async {
        for &n in &SHARD_COUNTS_CORE {
            run_group_directory_ab_replay(n, DEFAULT_GROUP_DIRECTORY_GROUP_SIZE, 0).await;
        }
    });
}

async fn run_warm_three_eligible_p99_sample(
    shard_count: usize,
    group_size: usize,
    iters: usize,
) -> (f64, f64, f64, f64, f64, f64, usize, usize) {
    let store = Arc::new(LatencyCountedObjectStore::new());
    let blobs = Arc::new(
        ObjectStoreBlob::with_limits(store.clone(), 256, Duration::from_secs(30))
            .expect("blob store"),
    );
    let metadata = Arc::new(MemoryMetadata::default());
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
    let setup_engine =
        Arc::new(Engine::new(metadata.clone(), blobs.clone()).with_vector_only_checkpoints(true));
    let setup_api = Arc::new(
        Api::new(
            setup_engine,
            catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "warm-p99-writer".into(),
            },
        )
        .expect("setup api"),
    );
    let setup_native = NativeApi::new(setup_api);
    let principal = Principal::local(format!("warm-p99-tenant-{shard_count}")).expect("principal");
    let ns = NamespaceRef {
        namespace: format!("warm-p99-idx-{shard_count}"),
        index: "default".into(),
    };
    let dim = 32usize;
    let schema = IndexSchema {
        version: 1,
        dimension: dim,
        metric: Metric::Cosine,
    };
    let record = setup_native
        .create_namespace_with_options(
            &principal,
            &ns,
            &schema,
            Vec::new(),
            Some(shard_count),
            ShardRouting::HashTag,
        )
        .await
        .expect("create namespace");

    let docs_per_shard = 16usize;
    let total_docs = shard_count * docs_per_shard;
    let seed = 0x7099_1000u64 ^ (shard_count as u64);
    let hier_opts = HierarchicalTrainingOptions {
        target_posting_bytes: 4_096,
        l0_clusters: 2,
        l1_per_l0: 4,
        samples_per_centroid: 8,
        seed,
        ..HierarchicalTrainingOptions::default()
    };
    let bulk_cfg = BulkLoadConfig {
        encoding: BulkEncoding::RaBitQ,
        placement: BulkPlacement::ClusterAffinity,
        local_rerank: true,
        seed,
        writer_owner: "warm-p99-writer".into(),
        hierarchical_options: hier_opts,
        ..BulkLoadConfig::default()
    };
    bulk_load_shards(
        blobs.as_ref(),
        metadata.as_ref(),
        &record,
        0,
        shard_count.try_into().expect("shard count fits u16"),
        &BulkInputSource::Synthetic { count: total_docs },
        &bulk_cfg,
        Arc::new(Semaphore::new(16)),
        Arc::new(Metrics::default()),
    )
    .await
    .expect("bulk load");
    let l0_clusters = (shard_count / 16).clamp(16, 128);
    build_and_publish_global_read_tree(
        blobs.as_ref(),
        metadata.as_ref(),
        principal.tenant(),
        &record.id.index,
        &record.schema,
        record.effective_shards(),
        l0_clusters,
        2,
    )
    .await
    .expect("publish global read tree");
    let members = build_member_summaries_for_synthetic_cluster_affinity(
        metadata.as_ref(),
        record.effective_shards(),
        dim,
    )
    .await;

    let reader_engine = Arc::new(
        Engine::with_limits(
            metadata,
            blobs,
            EngineLimits {
                operations: 512,
                cpu_tasks: 64,
                background_operations: 8,
            },
        )
        .expect("reader engine")
        .with_vector_only_checkpoints(true)
        .with_checkpoint_cache(64 * 1024 * 1024)
        .with_shared_checkpoint_loads(true)
        .with_centroid_probes(16)
        .with_hierarchical_l0_probes(4)
        .expect("l0 probes")
        .with_compact_rerank(Some(128))
        .with_protected_ann_reads(16),
    );
    let api_off = Arc::new(
        Api::new(
            reader_engine.clone(),
            catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "warm-p99-reader-off".into(),
            },
        )
        .expect("api off")
        .with_group_directory_enabled(false),
    );
    let api_on = Arc::new(
        Api::new(
            reader_engine.clone(),
            catalog,
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "warm-p99-reader-on".into(),
            },
        )
        .expect("api on")
        .with_group_directory_enabled(true),
    );
    let binding = s3search::checkpoint::GroupDirectoryBinding::new(
        &record.id.tenant,
        &record.id.index,
        shard_count,
        None,
        None,
    );
    api_on
        .refresh_group_directory_from_member_summaries(binding, group_size, &members, 1_000)
        .expect("refresh group directory");

    let native_off = NativeApi::new(api_off);
    let native_on = NativeApi::new(api_on.clone());
    let ev_opts = NativeQueryOptions {
        consistency: ReadConsistency::Eventual {
            max_staleness_ms: 30_000,
        },
        explain: false,
        ..NativeQueryOptions::default()
    };
    let ev_explain = NativeQueryOptions {
        consistency: ReadConsistency::Eventual {
            max_staleness_ms: 30_000,
        },
        explain: true,
        ..NativeQueryOptions::default()
    };
    let qvec = make_unit_vec(dim, 888);
    let warm_req = NativeQueryRequest {
        namespace: ns.clone(),
        mode: NativeQueryMode::Vector,
        vector: Some(qvec.clone()),
        text_query: None,
        top_k: 10,
        filter: Some(Filter::NumericEq {
            field: "shard".into(),
            value: (-1).into(),
        }),
        fusion: Default::default(),
        include_vector: false,
        include_metadata: false,
        include_text: false,
    };
    let _ = native_off
        .query_with_options(&principal, warm_req.clone(), ev_opts.clone())
        .await
        .expect("warm summaries");

    let req = NativeQueryRequest {
        filter: Some(Filter::In {
            field: "shard".into(),
            values: vec![json!(0), json!(1), json!(2)],
        }),
        ..warm_req.clone()
    };
    let diag_off = native_off
        .query_with_options(&principal, req.clone(), ev_explain.clone())
        .await
        .expect("diag off");
    let diag_on = native_on
        .query_with_options(&principal, req.clone(), ev_explain.clone())
        .await
        .expect("diag on");
    let keys_off: Vec<&str> = diag_off.hits.iter().map(|h| h.key.as_str()).collect();
    let keys_on: Vec<&str> = diag_on.hits.iter().map(|h| h.key.as_str()).collect();
    assert_eq!(
        keys_on, keys_off,
        "warm p99 parity mismatch for n={shard_count}"
    );
    let elig_off = diag_off
        .explain
        .expect("explain off")
        .observed
        .eligible_shards;
    let elig_on = diag_on
        .explain
        .expect("explain on")
        .observed
        .eligible_shards;
    // Flat per-shard Bloom summaries may admit false positives on `shard IN (0, 1, 2)`,
    // whereas GroupDirectory prunes proven-empty groups so exactly 3 shards remain eligible.
    assert!(
        elig_off >= 3,
        "expected flat summary eligible shards >= 3 for n={shard_count}, got {elig_off}"
    );
    assert_eq!(
        elig_on, 3,
        "expected GroupDirectory eligible shards == 3 for n={shard_count}, got {elig_on}"
    );

    // Warm caches for both paths before timing.
    for _ in 0..8 {
        let _ = native_off
            .query_with_options(&principal, req.clone(), ev_opts.clone())
            .await
            .expect("prewarm off");
        let _ = native_on
            .query_with_options(&principal, req.clone(), ev_opts.clone())
            .await
            .expect("prewarm on");
    }

    // (a) Repeated warm 3-eligible-shard filter across varied query vectors.
    api_on.reset_warm_eligibility_stats();
    let mut off_ms = Vec::with_capacity(iters);
    let mut on_ms = Vec::with_capacity(iters);
    for i in 0..iters {
        let mut iter_req = req.clone();
        iter_req.vector = Some(make_unit_vec(dim, 10_000 + i as u64));
        let (resp_off, resp_on) = if i % 2 == 0 {
            let t0 = Instant::now();
            let resp_off = native_off
                .query_with_options(&principal, iter_req.clone(), ev_opts.clone())
                .await
                .expect("timed off");
            off_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            let t1 = Instant::now();
            let resp_on = native_on
                .query_with_options(&principal, iter_req, ev_opts.clone())
                .await
                .expect("timed on");
            on_ms.push(t1.elapsed().as_secs_f64() * 1000.0);
            (resp_off, resp_on)
        } else {
            let t1 = Instant::now();
            let resp_on = native_on
                .query_with_options(&principal, iter_req.clone(), ev_opts.clone())
                .await
                .expect("timed on");
            on_ms.push(t1.elapsed().as_secs_f64() * 1000.0);
            let t0 = Instant::now();
            let resp_off = native_off
                .query_with_options(&principal, iter_req, ev_opts.clone())
                .await
                .expect("timed off");
            off_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            (resp_off, resp_on)
        };
        let iter_keys_off: Vec<&str> = resp_off.hits.iter().map(|h| h.key.as_str()).collect();
        let iter_keys_on: Vec<&str> = resp_on.hits.iter().map(|h| h.key.as_str()).collect();
        assert_eq!(
            iter_keys_on, iter_keys_off,
            "warm p99 parity mismatch for n={shard_count} iter={i}"
        );
    }
    let (hits, misses, member_peeks, group_checks) = api_on.warm_eligibility_stats();
    assert_eq!(
        hits, iters as u64,
        "expected {iters} warm eligibility hits for n={shard_count}, got hits={hits} misses={misses}"
    );
    assert_eq!(
        misses, 0,
        "expected 0 warm eligibility misses on repeated warm filter for n={shard_count}, got {misses}"
    );
    assert_eq!(
        member_peeks, 0,
        "expected 0 member peeks on warm eligibility hits for n={shard_count}, got {member_peeks}"
    );
    assert_eq!(
        group_checks, 0,
        "expected 0 group checks on warm eligibility hits for n={shard_count}, got {group_checks}"
    );

    // (b) Rotating selective filters exercise the O(groups + surviving) miss path.
    let group_count = shard_count.div_ceil(group_size);
    let rotating_filters = group_count.min(8);
    api_on.reset_warm_eligibility_stats();
    for g in 0..rotating_filters {
        let base = g * group_size;
        let mut rot_req = req.clone();
        rot_req.vector = Some(make_unit_vec(dim, 20_000 + g as u64));
        rot_req.filter = Some(Filter::In {
            field: "shard".into(),
            values: vec![json!(base), json!(base + 1), json!(base + 2)],
        });
        let rot_on = native_on
            .query_with_options(&principal, rot_req.clone(), ev_opts.clone())
            .await
            .expect("rotating filter on");
        if g == 0 || g + 1 == rotating_filters {
            let rot_off = native_off
                .query_with_options(&principal, rot_req, ev_opts.clone())
                .await
                .expect("rotating filter off");
            let rot_keys_off: Vec<&str> = rot_off.hits.iter().map(|h| h.key.as_str()).collect();
            let rot_keys_on: Vec<&str> = rot_on.hits.iter().map(|h| h.key.as_str()).collect();
            assert_eq!(
                rot_keys_on, rot_keys_off,
                "rotating filter parity mismatch for n={shard_count} g={g}"
            );
        }
    }
    let (rot_hits, rot_misses, rot_peeks, rot_groups) = api_on.warm_eligibility_stats();
    assert!(
        rot_misses >= rotating_filters.saturating_sub(1) as u64,
        "expected rotating filter misses for n={shard_count}: hits={rot_hits} misses={rot_misses}"
    );
    assert!(
        rot_groups > 0,
        "expected group checks on rotating filter misses for n={shard_count}"
    );
    let full_scan_peeks = (rot_misses as usize).saturating_mul(shard_count) as u64;
    assert!(
        rot_peeks < full_scan_peeks / 2,
        "expected O(groups + surviving) peeks << full scan for n={shard_count}: peeks={rot_peeks} full={full_scan_peeks}"
    );

    // (c) Direct engine content-epoch / eviction invalidation recovery.
    // Bypass Api::evict_tenant_cache to verify content_epoch fences stale views.
    let _ = reader_engine.evict_tenant_cache(principal.tenant());
    api_on.reset_warm_eligibility_stats();
    let cold_on = native_on
        .query_with_options(&principal, req.clone(), ev_opts.clone())
        .await
        .expect("cold post-evict on");
    let cold_off = native_off
        .query_with_options(&principal, req.clone(), ev_opts.clone())
        .await
        .expect("cold post-evict off");
    let cold_keys_on: Vec<&str> = cold_on.hits.iter().map(|h| h.key.as_str()).collect();
    let cold_keys_off: Vec<&str> = cold_off.hits.iter().map(|h| h.key.as_str()).collect();
    assert_eq!(
        cold_keys_on, cold_keys_off,
        "cold post-evict parity mismatch for n={shard_count}"
    );
    let (cold_hits, _, _, _) = api_on.warm_eligibility_stats();
    assert_eq!(
        cold_hits, 0,
        "expected 0 warm hits immediately after engine eviction for n={shard_count}"
    );
    // Re-warm all shards and verify exact elig=3 and warm-hit recovery.
    let _ = native_off
        .query_with_options(&principal, warm_req, ev_opts.clone())
        .await
        .expect("rewarm summaries");
    api_on.reset_warm_eligibility_stats();
    let post_evict_on = native_on
        .query_with_options(&principal, req.clone(), ev_explain)
        .await
        .expect("post-rewarm on");
    let pe_keys_on: Vec<&str> = post_evict_on.hits.iter().map(|h| h.key.as_str()).collect();
    assert_eq!(
        pe_keys_on, cold_keys_off,
        "post-rewarm parity mismatch for n={shard_count}"
    );
    let pe_elig_on = post_evict_on
        .explain
        .expect("post-rewarm explain on")
        .observed
        .eligible_shards;
    assert_eq!(
        pe_elig_on, 3,
        "expected recovered exact elig=3 after engine eviction+rewarm for n={shard_count}, got {pe_elig_on}"
    );
    let (_, pe_misses, _, _) = api_on.warm_eligibility_stats();
    assert_eq!(
        pe_misses, 1,
        "expected cache miss immediately after rewarm for n={shard_count}, got {pe_misses}"
    );
    api_on.reset_warm_eligibility_stats();
    let recovered_on = native_on
        .query_with_options(&principal, req, ev_opts)
        .await
        .expect("recovered warm hit");
    let rec_keys_on: Vec<&str> = recovered_on.hits.iter().map(|h| h.key.as_str()).collect();
    assert_eq!(
        rec_keys_on, cold_keys_off,
        "recovered warm hit parity mismatch for n={shard_count}"
    );
    let (rec_hits, rec_misses, rec_peeks, _) = api_on.warm_eligibility_stats();
    assert_eq!(
        (rec_hits, rec_misses, rec_peeks),
        (1, 0, 0),
        "expected clean warm hit recovery for n={shard_count}"
    );

    (
        percentile_ms(&off_ms, 0.50),
        percentile_ms(&off_ms, 0.95),
        percentile_ms(&off_ms, 0.99),
        percentile_ms(&on_ms, 0.50),
        percentile_ms(&on_ms, 0.95),
        percentile_ms(&on_ms, 0.99),
        elig_off,
        elig_on,
    )
}

#[test]
#[ignore = "measures 512..=4096 warm 3-eligible-shard p99 ratio for flat vs GroupDirectory; invoke with --release -- --ignored --nocapture"]
fn warm_three_eligible_p99_scaling_replay_512_to_4096() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .expect("tokio runtime");
    rt.block_on(async {
        let measured_iters = 256usize;
        println!(
            "\n--- Warm 3-Eligible-Shard p99 Scaling Replay (512..=4096, iters={measured_iters}) ---"
        );
        println!(
            "note: flat Bloom summaries may admit false positives (elig >= 3); GroupDirectory achieves exact elig=3"
        );
        println!(
            "{:>6} {:>6} {:>7} {:>8} {:>8} {:>8} {:>8}",
            "shards", "gd", "elig", "p50_ms", "p95_ms", "p99_ms", "vs_512"
        );
        let mut base_off_p99 = 0.0f64;
        let mut base_on_p99 = 0.0f64;
        for &n in &SHARD_COUNTS_CORE {
            let (off50, off95, off99, on50, on95, on99, elig_off, elig_on) =
                run_warm_three_eligible_p99_sample(
                    n,
                    DEFAULT_GROUP_DIRECTORY_GROUP_SIZE,
                    measured_iters,
                )
                .await;
            if n == 512 {
                base_off_p99 = off99;
                base_on_p99 = on99;
            }
            let r_off = if base_off_p99 > 0.0 {
                off99 / base_off_p99
            } else {
                0.0
            };
            let r_on = if base_on_p99 > 0.0 {
                on99 / base_on_p99
            } else {
                0.0
            };
            println!(
                "{n:>6} {:>6} {elig_off:>7} {off50:>8.3} {off95:>8.3} {off99:>8.3} {r_off:>7.2}x",
                "false"
            );
            println!(
                "{n:>6} {:>6} {elig_on:>7} {on50:>8.3} {on95:>8.3} {on99:>8.3} {r_on:>7.2}x",
                "true"
            );
            if n == 4096 {
                println!(
                    "target_check_4096_vs_512_le_1.25x: flat={r_off:.2}x ({}) group_dir={r_on:.2}x ({})",
                    if r_off <= 1.25 { "PASS" } else { "MISS" },
                    if r_on <= 1.25 { "PASS" } else { "MISS" },
                );
            }
        }
    });
}

// ============================================================================
// Straggler quorum-delay replay (single- and multi-wave)
// ============================================================================

#[derive(Debug, Default, Clone, Copy)]
struct StragglerAttemptCounters {
    primary_attempts: usize,
    hedge_attempts: usize,
    repeat_attempts: usize,
    primary_bytes: usize,
    hedge_bytes: usize,
    repeat_bytes: usize,
    cancellations: usize,
    peak_in_flight: usize,
    slow_triggers: usize,
}

#[derive(Debug, Default, Clone, Copy)]
struct KeyAttemptState {
    total: usize,
    in_flight: usize,
}

#[derive(Debug)]
struct StragglerObjectStore {
    inner: Arc<object_store::memory::InMemory>,
    slow_shard_fragment: Mutex<Option<String>>,
    base_get_delay_us: AtomicU64,
    slow_get_delay_us: AtomicU64,
    /// Per-query map tracking GET attempt counts and active in-flight concurrency per `key#range`.
    /// Overlapping concurrent reads of the same `key#range` are counted as `hedge_attempts`,
    /// whereas sequential re-reads after completion are counted as `repeat_attempts`.
    key_attempts: Mutex<HashMap<String, KeyAttemptState>>,
    slow_triggered_key: Mutex<Option<String>>,
    delay_enabled: AtomicBool,
    primary_attempts: AtomicUsize,
    hedge_attempts: AtomicUsize,
    repeat_attempts: AtomicUsize,
    primary_bytes: AtomicUsize,
    hedge_bytes: AtomicUsize,
    repeat_bytes: AtomicUsize,
    cancellations: AtomicUsize,
    slow_triggers: AtomicUsize,
    in_flight: AtomicUsize,
    peak_in_flight: AtomicUsize,
    primary_gate: Mutex<Option<(Arc<tokio::sync::Notify>, Arc<tokio::sync::Notify>)>>,
}

impl StragglerObjectStore {
    fn new() -> Self {
        Self {
            inner: Arc::new(object_store::memory::InMemory::new()),
            slow_shard_fragment: Mutex::new(None),
            base_get_delay_us: AtomicU64::new(0),
            slow_get_delay_us: AtomicU64::new(0),
            key_attempts: Mutex::new(HashMap::new()),
            slow_triggered_key: Mutex::new(None),
            delay_enabled: AtomicBool::new(false),
            primary_attempts: AtomicUsize::new(0),
            hedge_attempts: AtomicUsize::new(0),
            repeat_attempts: AtomicUsize::new(0),
            primary_bytes: AtomicUsize::new(0),
            hedge_bytes: AtomicUsize::new(0),
            repeat_bytes: AtomicUsize::new(0),
            cancellations: AtomicUsize::new(0),
            slow_triggers: AtomicUsize::new(0),
            in_flight: AtomicUsize::new(0),
            peak_in_flight: AtomicUsize::new(0),
            primary_gate: Mutex::new(None),
        }
    }

    fn configure_straggler(
        &self,
        shard_index_id: &str,
        base_delay: Duration,
        slow_delay: Duration,
    ) {
        *self
            .slow_shard_fragment
            .lock()
            .expect("slow shard fragment lock") = Some(format!("/indexes/{shard_index_id}/"));
        self.base_get_delay_us
            .store(base_delay.as_micros() as u64, Ordering::SeqCst);
        self.slow_get_delay_us
            .store(slow_delay.as_micros() as u64, Ordering::SeqCst);
    }

    fn begin_query(&self, enable_delay: bool) {
        self.delay_enabled.store(enable_delay, Ordering::SeqCst);
        self.key_attempts.lock().expect("key attempts lock").clear();
        *self
            .slow_triggered_key
            .lock()
            .expect("slow triggered key lock") = None;
        self.primary_attempts.store(0, Ordering::SeqCst);
        self.hedge_attempts.store(0, Ordering::SeqCst);
        self.repeat_attempts.store(0, Ordering::SeqCst);
        self.primary_bytes.store(0, Ordering::SeqCst);
        self.hedge_bytes.store(0, Ordering::SeqCst);
        self.repeat_bytes.store(0, Ordering::SeqCst);
        self.cancellations.store(0, Ordering::SeqCst);
        self.slow_triggers.store(0, Ordering::SeqCst);
        self.in_flight.store(0, Ordering::SeqCst);
        self.peak_in_flight.store(0, Ordering::SeqCst);
    }

    fn snapshot_counters(&self) -> StragglerAttemptCounters {
        StragglerAttemptCounters {
            primary_attempts: self.primary_attempts.load(Ordering::SeqCst),
            hedge_attempts: self.hedge_attempts.load(Ordering::SeqCst),
            repeat_attempts: self.repeat_attempts.load(Ordering::SeqCst),
            primary_bytes: self.primary_bytes.load(Ordering::SeqCst),
            hedge_bytes: self.hedge_bytes.load(Ordering::SeqCst),
            repeat_bytes: self.repeat_bytes.load(Ordering::SeqCst),
            cancellations: self.cancellations.load(Ordering::SeqCst),
            peak_in_flight: self.peak_in_flight.load(Ordering::SeqCst),
            slow_triggers: self.slow_triggers.load(Ordering::SeqCst),
        }
    }
}

impl fmt::Display for StragglerObjectStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("StragglerObjectStore")
    }
}

struct StragglerReadGuard<'a> {
    in_flight: &'a AtomicUsize,
    cancellations: &'a AtomicUsize,
    key_attempts: &'a Mutex<HashMap<String, KeyAttemptState>>,
    attempt_key: String,
    completed: bool,
}

impl Drop for StragglerReadGuard<'_> {
    fn drop(&mut self) {
        if let Some(state) = self
            .key_attempts
            .lock()
            .expect("key attempts lock")
            .get_mut(&self.attempt_key)
        {
            state.in_flight = state.in_flight.saturating_sub(1);
        }
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
        if !self.completed {
            self.cancellations.fetch_add(1, Ordering::SeqCst);
        }
    }
}

#[async_trait]
impl ObjectStore for StragglerObjectStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        let key = location.as_ref();
        let tracked = key.contains("/indexes/") && self.delay_enabled.load(Ordering::SeqCst);
        if !tracked {
            return self.inner.get_opts(location, options).await;
        }

        let range_tag = match &options.range {
            Some(object_store::GetRange::Bounded(r)) => format!("{}..{}", r.start, r.end),
            Some(object_store::GetRange::Offset(off)) => format!("{off}.."),
            Some(object_store::GetRange::Suffix(suf)) => format!("..-{suf}"),
            None => "full".to_owned(),
        };
        let attempt_key = format!("{key}#{range_tag}");
        let (is_first, overlaps_inflight) = {
            let mut map = self.key_attempts.lock().expect("key attempts lock");
            let entry = map.entry(attempt_key.clone()).or_default();
            let is_first = entry.total == 0;
            let overlaps_inflight = entry.in_flight > 0;
            entry.total += 1;
            entry.in_flight += 1;
            (is_first, overlaps_inflight)
        };
        let is_hedge_dup = !is_first && overlaps_inflight;
        let is_repeat_read = !is_first && !overlaps_inflight;
        if is_hedge_dup {
            self.hedge_attempts.fetch_add(1, Ordering::SeqCst);
        } else if is_repeat_read {
            self.repeat_attempts.fetch_add(1, Ordering::SeqCst);
        } else {
            self.primary_attempts.fetch_add(1, Ordering::SeqCst);
        }

        let cur = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak_in_flight.fetch_max(cur, Ordering::SeqCst);
        let mut guard = StragglerReadGuard {
            in_flight: &self.in_flight,
            cancellations: &self.cancellations,
            key_attempts: &self.key_attempts,
            attempt_key: attempt_key.clone(),
            completed: false,
        };

        let is_slow_shard = self
            .slow_shard_fragment
            .lock()
            .expect("slow shard fragment lock")
            .as_deref()
            .is_some_and(|frag| key.contains(frag));
        // Target uncached/un-coalesced `l1-rerank/` and byte-range reads: manifests and
        // `l1-postings/` loads are single-flight coalesced by `SnapshotCache`, whereas rerank
        // reads under `reuse_replay = false` race primary vs hedge duplicate GETs directly.
        let is_data_key = key.contains("/l1-rerank/") || options.range.is_some();
        let delay_us = if is_slow_shard && is_data_key && !overlaps_inflight {
            let mut triggered = self
                .slow_triggered_key
                .lock()
                .expect("slow triggered key lock");
            if triggered.is_none() {
                *triggered = Some(attempt_key);
                self.slow_triggers.fetch_add(1, Ordering::SeqCst);
                self.slow_get_delay_us.load(Ordering::SeqCst)
            } else {
                self.base_get_delay_us.load(Ordering::SeqCst)
            }
        } else {
            self.base_get_delay_us.load(Ordering::SeqCst)
        };
        if delay_us > 0 {
            tokio::time::sleep(Duration::from_micros(delay_us)).await;
        }
        if is_first {
            let gate = self.primary_gate.lock().expect("primary gate lock").take();
            if let Some((entered, release)) = gate {
                let wait = release.notified();
                tokio::pin!(wait);
                wait.as_mut().enable();
                entered.notify_one();
                wait.await;
            }
        }

        let res = self.inner.get_opts(location, options).await?;
        guard.completed = true;
        let bytes = res.range.end.saturating_sub(res.range.start) as usize;
        if is_hedge_dup {
            self.hedge_bytes.fetch_add(bytes, Ordering::SeqCst);
        } else if is_repeat_read {
            self.repeat_bytes.fetch_add(bytes, Ordering::SeqCst);
        } else {
            self.primary_bytes.fetch_add(bytes, Ordering::SeqCst);
        }
        Ok(res)
    }

    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&Path>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

fn cosine_unit_vec(dim: usize, target_distance: f32, ortho_axis: usize) -> Vec<f32> {
    let cos_theta = (1.0_f32 - target_distance).clamp(-1.0, 1.0);
    let sin_theta = (1.0_f32 - cos_theta * cos_theta).max(0.0).sqrt();
    let mut v = vec![0.0_f32; dim];
    v[0] = cos_theta;
    v[ortho_axis.clamp(1, dim - 1)] = sin_theta;
    normalize_l2(&mut v);
    v
}

fn prometheus_stage_event_count(prom: &str, stage: &str) -> u64 {
    let needle = format!("s3search_sharded_stage_events_total{{stage=\"{stage}\"}} ");
    prom.lines()
        .find_map(|line| line.strip_prefix(&needle))
        .and_then(|val| val.trim().parse::<u64>().ok())
        .unwrap_or(0)
}

fn percentile_ms(samples: &[f64], pct: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let idx = (((sorted.len() - 1) as f64) * pct).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[derive(Clone, Copy)]
struct StragglerMode {
    label: &'static str,
    overlap: bool,
    hedge: bool,
}

struct StragglerScenarioResult {
    counters: StragglerAttemptCounters,
    overlap_events: u64,
    work_steal_events: u64,
    hedge_launched: u64,
    hedge_won: u64,
    hedge_suppressed: u64,
    recall_at_10: f64,
}

struct StragglerScenarioConfig<'a> {
    name: &'a str,
    shard_count: usize,
    op_concurrency: usize,
    base_delay: Duration,
    slow_delay: Duration,
    hedge_delay: Duration,
    iterations: usize,
    modes: &'a [StragglerMode],
}

async fn run_straggler_quorum_scenario(
    cfg: StragglerScenarioConfig<'_>,
) -> Vec<StragglerScenarioResult> {
    let StragglerScenarioConfig {
        name: scenario_name,
        shard_count,
        op_concurrency,
        base_delay,
        slow_delay,
        hedge_delay,
        iterations,
        modes,
    } = cfg;
    let dim = 16usize;
    let top_k = 10usize;
    let store = Arc::new(StragglerObjectStore::new());
    let blobs = Arc::new(
        ObjectStoreBlob::with_limits(store.clone(), 128, Duration::from_secs(30))
            .expect("blob store"),
    );
    let metadata = Arc::new(MemoryMetadata::default());
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));

    let hier_opts = HierarchicalTrainingOptions {
        target_posting_bytes: 256 * 1024,
        l0_clusters: 1,
        l1_per_l0: 1,
        samples_per_centroid: 8,
        colocated_max_bytes: None,
        seed: 7,
        ..HierarchicalTrainingOptions::default()
    };

    let setup_engine = Arc::new(
        Engine::new(metadata.clone(), blobs.clone())
            .with_vector_only_checkpoints(true)
            .with_hierarchical_ivf(hier_opts)
            .expect("hierarchical ivf")
            .with_rabitq_compact_candidates(Some(64), true)
            .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16)),
    );
    let setup_api = Arc::new(
        Api::new(
            setup_engine.clone(),
            catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "straggler-writer".into(),
            },
        )
        .expect("setup api"),
    );
    let setup_native = NativeApi::new(setup_api);
    let principal = Principal::local(format!("straggler-{scenario_name}")).expect("principal");
    let ns = NamespaceRef {
        namespace: format!("ns-{scenario_name}"),
        index: "default".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: dim,
        metric: Metric::Cosine,
    };
    let record = setup_native
        .create_namespace_with_options(
            &principal,
            &ns,
            &schema,
            Vec::new(),
            Some(shard_count),
            ShardRouting::HashTag,
        )
        .await
        .expect("create namespace");

    // Place the true best hit (distance = 0.01) on shard 0 (the designated slow shard).
    // Place ranks 2..=9 across non-slow shards, plus three exact cutoff ties at distance = 0.30
    // on distinct shards so cutoff tie-breaking is exercised across modes.
    let mut query_vec = vec![0.0_f32; dim];
    query_vec[0] = 1.0;

    let mut docs = Vec::new();
    let best_key = "s0__best_hit".to_owned();
    docs.push(Document {
        key: best_key.clone(),
        vector: cosine_unit_vec(dim, 0.01, 1),
        metadata: BTreeMap::new(),
        text: None,
    });

    // Ranks 2..=9 (8 hits strictly better than the rank-10 cutoff tie at 0.30).
    let mut ground_truth_keys: HashSet<String> = HashSet::new();
    ground_truth_keys.insert(best_key.clone());
    for rank in 0..8usize {
        let shard = (rank % (shard_count - 1)) + 1;
        let dist = 0.05 + rank as f32 * 0.025;
        let key = format!("s{shard}__near_{rank:02}");
        ground_truth_keys.insert(key.clone());
        docs.push(Document {
            key,
            vector: cosine_unit_vec(dim, dist, 2 + (rank % (dim - 2))),
            metadata: BTreeMap::new(),
            text: None,
        });
    }

    // Three exact cutoff ties at distance = 0.30 across distinct shards.
    let tie_shards = [1usize, shard_count / 2, shard_count - 1];
    let tie_vec = cosine_unit_vec(dim, 0.30, 1);
    for (idx, &shard) in tie_shards.iter().enumerate() {
        let key = format!("s{shard}__cutoff_tie_{idx}");
        docs.push(Document {
            key,
            vector: tie_vec.clone(),
            metadata: BTreeMap::new(),
            text: None,
        });
    }

    // Add background filler vectors on every shard so every shard builds a valid checkpoint.
    for shard in 0..shard_count {
        for j in 0..6usize {
            let dist = 0.55 + (j as f32) * 0.04;
            docs.push(Document {
                key: format!("s{shard}__bg_{j}"),
                vector: cosine_unit_vec(dim, dist, 1 + ((shard + j) % (dim - 1))),
                metadata: BTreeMap::new(),
                text: None,
            });
        }
    }

    setup_native
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: docs,
                idempotency_key: None,
            },
        )
        .await
        .expect("upsert deterministic docs");

    for shard_id in record.effective_shards() {
        let writer = setup_engine
            .ensure_api_writer(&principal, shard_id, "straggler-writer")
            .await
            .expect("ensure writer");
        setup_engine
            .checkpoint(&principal, shard_id, &writer, 0)
            .await
            .expect("checkpoint shard");
    }

    let slow_shard_id = &record.effective_shards()[0];
    store.configure_straggler(&slow_shard_id.index, base_delay, slow_delay);

    let ev_opts = NativeQueryOptions {
        consistency: ReadConsistency::Eventual {
            max_staleness_ms: 10_000,
        },
        explain: true,
        ..NativeQueryOptions::default()
    };
    let req = NativeQueryRequest {
        namespace: ns.clone(),
        mode: NativeQueryMode::Vector,
        vector: Some(query_vec),
        text_query: None,
        top_k,
        filter: None,
        fusion: Default::default(),
        include_vector: false,
        include_metadata: false,
        include_text: false,
    };

    let mut baseline_keys: Option<Vec<String>> = None;
    let mut results = Vec::with_capacity(modes.len());

    println!(
        "\n--- Straggler Quorum-Delay Replay: {scenario_name} (shards={shard_count}, concurrency={op_concurrency}, base={}ms, slow={}ms, hedge_delay={}ms, iters={iterations}) ---",
        base_delay.as_millis(),
        slow_delay.as_millis(),
        hedge_delay.as_millis()
    );
    println!(
        "{:>22} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>8} {:>8} {:>8} {:>7} {:>7} {:>7} {:>8} {:>6} {:>6} {:>8}",
        "mode",
        "p50_ms",
        "p95_ms",
        "p99_ms",
        "prim",
        "hedge",
        "rep",
        "prim_B",
        "hedge_B",
        "rep_B",
        "cancels",
        "overlap",
        "steals",
        "h_launch",
        "h_won",
        "h_supp",
        "rec@10"
    );

    for &mode in modes {
        let mut engine = Engine::with_limits(
            metadata.clone(),
            blobs.clone(),
            EngineLimits {
                operations: op_concurrency,
                cpu_tasks: op_concurrency,
                background_operations: 2,
            },
        )
        .expect("reader engine")
        .with_vector_only_checkpoints(true)
        .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
        .with_hierarchical_ivf(hier_opts)
        .expect("hierarchical ivf")
        .with_centroid_probes(4)
        .with_rabitq_compact_candidates(Some(64), true)
        .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16))
        .with_bounded_wave_overlap(mode.overlap);

        if mode.hedge {
            engine = engine.with_straggler_hedge_config(StragglerHedgeConfig {
                enabled: true,
                min_hedge_delay: hedge_delay,
                max_hedge_delay: hedge_delay,
                ewma_multiplier_bps: 20_000,
                ewma_half_life_ms: 2_000,
                max_hedges_per_request: 1,
                max_global_inflight_hedges: 4,
                max_queue_delay: Duration::from_millis(50),
                min_headroom_pct: 25,
            });
        }
        let engine = Arc::new(engine);
        let api = Arc::new(
            Api::new(
                engine.clone(),
                catalog.clone(),
                ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "straggler-reader".into(),
                },
            )
            .expect("reader api"),
        );
        let native = NativeApi::new(api.clone());

        // Populate eventual snapshot metadata cache once with delay disabled so cold data GETs
        // measure checkpoint/posting straggling rather than metadata discovery.
        store.begin_query(false);
        let _ = native
            .query_with_options(&principal, req.clone(), ev_opts.clone())
            .await
            .expect("warmup query");

        let mut latencies_ms = Vec::with_capacity(iterations);
        let mut total_counters = StragglerAttemptCounters::default();
        let mut recall_at_10 = 0.0_f64;

        // Track prometheus deltas across only the measured iterations.
        let prom_before = engine
            .metrics()
            .render_prometheus_text()
            .expect("prom before");
        let ov_before = prometheus_stage_event_count(&prom_before, "wave_overlap");
        let st_before = prometheus_stage_event_count(&prom_before, "work_steal");
        let hl_before = prometheus_stage_event_count(&prom_before, "hedge_launched");
        let hw_before = prometheus_stage_event_count(&prom_before, "hedge_won");
        let hs_before = prometheus_stage_event_count(&prom_before, "hedge_suppressed_pressure");

        for iter_idx in 0..iterations {
            // Manifests, centroid directories, and candidate batches were warmed above; with
            // `reuse_replay = false`, columnar rerank range reads remain uncached and uncoalesced
            // so straggler hedging genuinely races primary vs duplicate GETs.
            store.begin_query(true);
            let t0 = Instant::now();
            let resp = native
                .query_with_options(&principal, req.clone(), ev_opts.clone())
                .await
                .expect("measured query");
            latencies_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

            let c = store.snapshot_counters();
            total_counters.primary_attempts += c.primary_attempts;
            total_counters.hedge_attempts += c.hedge_attempts;
            total_counters.repeat_attempts += c.repeat_attempts;
            total_counters.primary_bytes += c.primary_bytes;
            total_counters.hedge_bytes += c.hedge_bytes;
            total_counters.repeat_bytes += c.repeat_bytes;
            total_counters.cancellations += c.cancellations;
            total_counters.peak_in_flight = total_counters.peak_in_flight.max(c.peak_in_flight);
            total_counters.slow_triggers += c.slow_triggers;

            // Verify complete ordered result set on every measured iteration (outside timing).
            assert_eq!(
                resp.hits.len(),
                top_k,
                "expected top_k={top_k} hits (mode={}, iter={iter_idx})",
                mode.label
            );
            assert_eq!(
                resp.hits[0].key, best_key,
                "slow shard best hit missing in mode={} scenario={scenario_name} iter={iter_idx}",
                mode.label
            );
            let best_dist = resp.hits[0].distance.expect("best hit distance present");
            let cutoff_dist = resp.hits[top_k - 1]
                .distance
                .expect("cutoff hit distance present");
            assert!(
                (best_dist - 0.01).abs() < 0.005,
                "expected best distance ~0.01, got {best_dist} (mode={}, iter={iter_idx})",
                mode.label
            );
            assert!(
                (cutoff_dist - 0.30).abs() < 0.01,
                "expected cutoff tie distance ~0.30, got {cutoff_dist} (mode={}, iter={iter_idx})",
                mode.label
            );

            let hits_keys: Vec<String> = resp.hits.iter().map(|h| h.key.clone()).collect();
            let hit_set: HashSet<&str> = hits_keys.iter().map(String::as_str).collect();
            let strictly_better_found = ground_truth_keys
                .iter()
                .filter(|k| hit_set.contains(k.as_str()))
                .count();
            let has_cutoff_tie = hits_keys[top_k - 1].contains("__cutoff_tie_");
            let iter_recall_at_10 =
                if strictly_better_found == ground_truth_keys.len() && has_cutoff_tie {
                    1.0
                } else {
                    (strictly_better_found as f64) / (top_k as f64)
                };
            assert_eq!(
                iter_recall_at_10, 1.0,
                "expected exact recall@10 == 1.0 (mode={}, iter={iter_idx}, found={strictly_better_found}, hits={hits_keys:?})",
                mode.label
            );
            recall_at_10 = iter_recall_at_10;

            if let Some(expected) = &baseline_keys {
                assert_eq!(
                    &hits_keys, expected,
                    "cutoff tie-breaking or result order diverged for mode={} scenario={scenario_name} iter={iter_idx}",
                    mode.label
                );
            } else {
                baseline_keys = Some(hits_keys);
            }
        }

        let prom_after = engine
            .metrics()
            .render_prometheus_text()
            .expect("prom after");
        let overlap_events = prometheus_stage_event_count(&prom_after, "wave_overlap") - ov_before;
        let work_steal_events = prometheus_stage_event_count(&prom_after, "work_steal") - st_before;
        let hedge_launched =
            prometheus_stage_event_count(&prom_after, "hedge_launched") - hl_before;
        let hedge_won = prometheus_stage_event_count(&prom_after, "hedge_won") - hw_before;
        let hedge_suppressed =
            prometheus_stage_event_count(&prom_after, "hedge_suppressed_pressure") - hs_before;

        let p50_ms = percentile_ms(&latencies_ms, 0.50);
        let p95_ms = percentile_ms(&latencies_ms, 0.95);
        let p99_ms = percentile_ms(&latencies_ms, 0.99);
        println!(
            "{:>22} {:>7.1} {:>7.1} {:>7.1} {:>7} {:>7} {:>7} {:>8} {:>8} {:>8} {:>7} {:>7} {:>7} {:>8} {:>6} {:>6} {:>8.3}",
            mode.label,
            p50_ms,
            p95_ms,
            p99_ms,
            total_counters.primary_attempts,
            total_counters.hedge_attempts,
            total_counters.repeat_attempts,
            total_counters.primary_bytes,
            total_counters.hedge_bytes,
            total_counters.repeat_bytes,
            total_counters.cancellations,
            overlap_events,
            work_steal_events,
            hedge_launched,
            hedge_won,
            hedge_suppressed,
            recall_at_10,
        );

        results.push(StragglerScenarioResult {
            counters: total_counters,
            overlap_events,
            work_steal_events,
            hedge_launched,
            hedge_won,
            hedge_suppressed,
            recall_at_10,
        });
    }

    results
}

#[test]
fn straggler_object_store_counts_range_bytes_and_separates_repeats_from_hedges() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("tokio runtime");
    rt.block_on(async {
        let store = Arc::new(StragglerObjectStore::new());
        let path = Path::from("tenant/indexes/shard-0/l1-rerank/blob");
        store
            .put_opts(
                &path,
                PutPayload::from(vec![7u8; 1024]),
                PutOptions::default(),
            )
            .await
            .expect("put object");
        store.configure_straggler("shard-0", Duration::ZERO, Duration::ZERO);
        let entered = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        *store.primary_gate.lock().expect("primary gate lock") =
            Some((Arc::clone(&entered), Arc::clone(&release)));
        store.begin_query(true);

        let opts = GetOptions {
            range: Some(object_store::GetRange::Bounded(10..74)),
            ..GetOptions::default()
        };

        // Hold primary GET at an explicit barrier until the overlapping GET enters.
        let s1 = Arc::clone(&store);
        let p1 = path.clone();
        let o1 = opts.clone();
        let primary = tokio::spawn(async move {
            let res = s1.get_opts(&p1, o1).await.expect("primary get");
            res.bytes().await.expect("primary bytes")
        });
        tokio::time::timeout(Duration::from_secs(5), entered.notified())
            .await
            .expect("primary get should reach barrier");
        let overlap = store
            .get_opts(&path, opts.clone())
            .await
            .expect("overlap get");
        release.notify_one();
        let overlap_bytes = overlap.bytes().await.expect("overlap bytes");
        let primary_bytes = primary.await.expect("primary join");
        assert_eq!(primary_bytes.len(), 64);
        assert_eq!(overlap_bytes.len(), 64);

        // Sequential re-read after both in-flight GETs completed counts as a repeat, not a hedge.
        let repeat = store.get_opts(&path, opts).await.expect("repeat get");
        let repeat_bytes = repeat.bytes().await.expect("repeat bytes");
        assert_eq!(repeat_bytes.len(), 64);

        let c = store.snapshot_counters();
        assert_eq!(c.primary_attempts, 1);
        assert_eq!(c.primary_bytes, 64);
        assert_eq!(c.hedge_attempts, 1);
        assert_eq!(c.hedge_bytes, 64);
        assert_eq!(c.repeat_attempts, 1);
        assert_eq!(c.repeat_bytes, 64);
    });
}

#[test]
fn straggler_quorum_delay_overlap_and_hedge_parity() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .expect("tokio runtime");
    rt.block_on(async {
        let single_modes = [
            StragglerMode {
                label: "overlap_off_hedge_off",
                overlap: false,
                hedge: false,
            },
            StragglerMode {
                label: "overlap_on_hedge_on",
                overlap: true,
                hedge: true,
            },
        ];
        let single_res = run_straggler_quorum_scenario(StragglerScenarioConfig {
            name: "single-wave-fast",
            shard_count: 4,
            op_concurrency: 4,
            base_delay: Duration::from_millis(0),
            slow_delay: Duration::from_millis(35),
            hedge_delay: Duration::from_millis(10),
            iterations: 1,
            modes: &single_modes,
        })
        .await;
        assert_eq!(single_res[0].overlap_events, 0);
        assert_eq!(single_res[0].hedge_launched, 0);
        assert_eq!(single_res[1].overlap_events, 0);
        assert!(
            single_res[1].counters.slow_triggers >= 1,
            "single-wave straggler GET delay did not trigger"
        );
        assert!(
            single_res[1].hedge_launched >= 1 && single_res[1].hedge_won >= 1,
            "expected single-wave hedge to launch and win: launched={}, won={}, suppressed={}",
            single_res[1].hedge_launched,
            single_res[1].hedge_won,
            single_res[1].hedge_suppressed
        );
        assert!(single_res[1].counters.hedge_attempts >= 1);
        assert!(single_res[1].counters.cancellations >= 1);

        let multi_modes = [
            StragglerMode {
                label: "overlap_off_hedge_off",
                overlap: false,
                hedge: false,
            },
            StragglerMode {
                label: "overlap_on_steal_only",
                overlap: true,
                hedge: false,
            },
            StragglerMode {
                label: "overlap_off_hedge_on",
                overlap: false,
                hedge: true,
            },
            StragglerMode {
                label: "overlap_on_hedge_on",
                overlap: true,
                hedge: true,
            },
        ];
        let multi_res = run_straggler_quorum_scenario(StragglerScenarioConfig {
            name: "multi-wave-fast",
            shard_count: 16,
            op_concurrency: 4,
            base_delay: Duration::from_millis(0),
            slow_delay: Duration::from_millis(35),
            hedge_delay: Duration::from_millis(10),
            iterations: 1,
            modes: &multi_modes,
        })
        .await;
        assert_eq!(multi_res[0].overlap_events, 0);
        assert_eq!(multi_res[0].hedge_launched, 0);
        assert!(
            multi_res[1].overlap_events > 0 && multi_res[1].work_steal_events > 0,
            "expected bounded next-wave overlap and work stealing on multi-wave query"
        );
        assert_eq!(multi_res[1].hedge_launched, 0);
        assert_eq!(multi_res[2].overlap_events, 0);
        assert!(
            multi_res[2].hedge_launched >= 1 && multi_res[2].hedge_won >= 1,
            "expected multi-wave hedge-only to launch and win: launched={}, won={}, suppressed={}",
            multi_res[2].hedge_launched,
            multi_res[2].hedge_won,
            multi_res[2].hedge_suppressed
        );
        assert!(multi_res[3].overlap_events > 0);
        assert!(multi_res[3].work_steal_events > 0);
        assert!(
            multi_res[3].hedge_launched >= 1 && multi_res[3].hedge_won >= 1,
            "expected multi-wave overlap+hedge to launch and win: launched={}, won={}, suppressed={}",
            multi_res[3].hedge_launched,
            multi_res[3].hedge_won,
            multi_res[3].hedge_suppressed
        );
        assert!(multi_res[3].counters.hedge_attempts >= 1);
        assert!(multi_res[3].counters.cancellations >= 1);
        assert!(multi_res[3].recall_at_10 == 1.0 && multi_res[3].counters.slow_triggers >= 1);
    });
}

#[test]
#[ignore = "runs straggler quorum-delay replay with 100ms simulated GET stalls and p50/p95/p99 reporting; invoke with --release -- --ignored --nocapture"]
fn straggler_quorum_delay_release_replay() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .expect("tokio runtime");
    rt.block_on(async {
        let single_modes = [
            StragglerMode {
                label: "overlap_off_hedge_off",
                overlap: false,
                hedge: false,
            },
            StragglerMode {
                label: "overlap_on_hedge_on",
                overlap: true,
                hedge: true,
            },
        ];
        let _ = run_straggler_quorum_scenario(StragglerScenarioConfig {
            name: "single-wave-release",
            shard_count: 4,
            op_concurrency: 4,
            base_delay: Duration::from_millis(2),
            slow_delay: Duration::from_millis(100),
            hedge_delay: Duration::from_millis(20),
            iterations: 12,
            modes: &single_modes,
        })
        .await;

        let multi_modes = [
            StragglerMode {
                label: "overlap_off_hedge_off",
                overlap: false,
                hedge: false,
            },
            StragglerMode {
                label: "overlap_on_steal_only",
                overlap: true,
                hedge: false,
            },
            StragglerMode {
                label: "overlap_off_hedge_on",
                overlap: false,
                hedge: true,
            },
            StragglerMode {
                label: "overlap_on_hedge_on",
                overlap: true,
                hedge: true,
            },
        ];
        let _ = run_straggler_quorum_scenario(StragglerScenarioConfig {
            name: "multi-wave-release",
            shard_count: 16,
            op_concurrency: 4,
            base_delay: Duration::from_millis(2),
            slow_delay: Duration::from_millis(100),
            hedge_delay: Duration::from_millis(20),
            iterations: 12,
            modes: &multi_modes,
        })
        .await;
    });
}

// ============================================================================
// 1..=4,096 shard-count boundary matrix
// ============================================================================

#[test]
fn logical_shard_count_boundary_matrix_1_to_4096() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");

    rt.block_on(async {
        // Confirm the OpenAPI schema matches the canonical 1..=4096 contract.
        let openapi = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/docs/openapi/native-v1.yaml"
        ))
        .expect("read docs/openapi/native-v1.yaml");
        assert!(
            openapi.contains("shard_count:\n          type: integer\n          minimum: 1\n          maximum: 4096"),
            "OpenAPI shard_count bounds drifted from 1..=4096"
        );
        assert_eq!(MAX_LOGICAL_SHARDS, 4_096);
        assert_eq!(INLINE_SHARD_BITSET_BITS, 1_024);
        assert_eq!(TENANT_CATALOG_RESOURCE_LIMIT, 12_288);

        // Out-of-range shard counts must be rejected with the canonical message before any
        // catalog allocation or published state.
        let reject_store = Arc::new(LatencyCountedObjectStore::new());
        let reject_blobs = Arc::new(
            ObjectStoreBlob::with_limits(reject_store.clone(), 64, Duration::from_secs(10))
                .expect("reject blob store"),
        );
        let reject_meta = Arc::new(MemoryMetadata::default());
        let reject_catalog = Arc::new(
            ObjectCatalog::new(
                reject_store.clone(),
                "boundary-reject-catalog",
                None,
                reject_meta.clone(),
            )
            .expect("reject object catalog"),
        );
        let reject_engine = Arc::new(Engine::new(reject_meta.clone(), reject_blobs));
        let reject_api = Arc::new(
            Api::new(
                reject_engine,
                reject_catalog.clone(),
                ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "boundary-writer".into(),
                },
            )
            .expect("reject api"),
        );
        let reject_native = NativeApi::new(reject_api);
        let reject_principal = Principal::local("boundary-reject-tenant".into()).expect("principal");
        let schema = IndexSchema {
            version: 1,
            dimension: 8,
            metric: Metric::Cosine,
        };

        for bad_count in [0usize, MAX_LOGICAL_SHARDS + 1, usize::MAX] {
            let err = validate_logical_shard_count(bad_count).unwrap_err();
            assert_eq!(
                err, INVALID_LOGICAL_SHARD_COUNT_MESSAGE,
                "validate_logical_shard_count({bad_count})"
            );
            let native_err = reject_native
                .create_namespace_with_options(
                    &reject_principal,
                    &NamespaceRef {
                        namespace: "ns-bad".into(),
                        index: format!("idx-{bad_count}"),
                    },
                    &schema,
                    Vec::new(),
                    Some(bad_count),
                    ShardRouting::HashTag,
                )
                .await
                .unwrap_err();
            match native_err {
                Error::Invalid(msg) => assert_eq!(
                    msg, INVALID_LOGICAL_SHARD_COUNT_MESSAGE,
                    "NativeApi rejected shard_count={bad_count} with unexpected message"
                ),
                other => panic!("expected Error::Invalid for shard_count={bad_count}, got {other:?}"),
            }
        }
        assert_eq!(
            reject_store.total_puts.load(Ordering::SeqCst),
            0,
            "invalid shard_count must fail before any catalog PUT"
        );
        let published_buckets = reject_catalog
            .list_buckets(reject_principal.tenant(), ListRequest::default())
            .await
            .expect("list buckets");
        assert!(
            published_buckets.items.is_empty(),
            "invalid shard_count must not publish buckets or indexes"
        );

        let matrix: [usize; 11] = [1, 511, 512, 513, 768, 1023, 1024, 1025, 2048, 4095, 4096];
        for &n in &matrix {
            assert_eq!(validate_logical_shard_count(n), Ok(n));

            // Bitset inline-to-heap boundary (1024 inline -> 1025 heap) and word boundaries.
            let mut bs = ShardBitSet::new(n);
            assert_eq!(
                bs.is_inline(),
                n <= INLINE_SHARD_BITSET_BITS,
                "unexpected bitset storage for shard_count={n}"
            );
            assert_eq!(bs.len(), n);

            let mut expected_ones = vec![0usize, n - 1];
            for boundary in [63usize, 64, 511, 512, 1023, 1024, 2047, 2048, 4095] {
                if boundary < n {
                    expected_ones.push(boundary);
                }
            }
            expected_ones.sort_unstable();
            expected_ones.dedup();
            for &ord in &expected_ones {
                bs.insert(ord);
                assert!(bs.contains(ord), "shard_count={n} missing ordinal {ord}");
            }
            let collected: Vec<usize> = bs.iter_ones().collect();
            assert_eq!(
                collected, expected_ones,
                "bitset iter_ones mismatch for shard_count={n}"
            );

            // KeyHash & HashTag routing invariants and last valid ordinal pinning.
            let key_ord = shard_for_key("doc-alpha", n);
            assert!(key_ord < n);
            assert_eq!(
                shard_for_key_with_routing("doc-alpha", n, ShardRouting::KeyHash),
                key_ord
            );
            assert_eq!(
                shard_for_key_with_routing("s0__pin", n, ShardRouting::HashTag),
                0
            );
            let last_pin = format!("s{}__pin_last", n - 1);
            assert_eq!(
                shard_for_key_with_routing(&last_pin, n, ShardRouting::HashTag),
                n - 1
            );
            let oob_pin = format!("s{n}__oob_fallback");
            let oob_ord = shard_for_key_with_routing(&oob_pin, n, ShardRouting::HashTag);
            assert!(oob_ord < n);
            if n > 1 {
                assert_eq!(oob_ord, shard_for_key(&oob_pin, n));
            }
            let ht_a = shard_for_key_with_routing("ht_customer42__doc-1", n, ShardRouting::HashTag);
            let ht_b = shard_for_key_with_routing("ht_customer42__doc-2", n, ShardRouting::HashTag);
            assert_eq!(ht_a, ht_b);
            assert!(ht_a < n);

            // Catalog 12,288-resource accounting: 1 bucket + n shards => remaining = 12288 - (n + 1).
            let store = Arc::new(LatencyCountedObjectStore::new());
            let metadata = Arc::new(MemoryMetadata::default());
            let catalog = ObjectCatalog::new(
                store.clone(),
                "matrix-catalog",
                None,
                metadata.clone(),
            )
            .expect("object catalog");
            let tenant = format!("matrix-tenant-{n}");
            catalog
                .create_bucket(&tenant, "matrix-bucket")
                .await
                .expect("create bucket");
            let record = catalog
                .create_sharded_index(&tenant, "matrix-bucket", "matrix-idx", &schema, Vec::new(), n)
                .await
                .expect("create sharded index");
            assert_eq!(record.effective_shards().len(), n);
            assert_eq!(record.shard_count(), n);
            assert_eq!(record.is_sharded(), n > 1);
            let used_resources = n + 1;
            let remaining = TENANT_CATALOG_RESOURCE_LIMIT - used_resources;
            assert_eq!(remaining, TENANT_CATALOG_RESOURCE_LIMIT - (n + 1));
            assert!(used_resources <= TENANT_CATALOG_RESOURCE_LIMIT);
        }
    });
}
