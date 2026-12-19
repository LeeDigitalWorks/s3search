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
    api::{
        Api, ApiConfig, NativeApi,
        native::{NamespaceRef, NativeQueryMode, NativeQueryOptions, NativeQueryRequest},
    },
    catalog::{Catalog, MemoryCatalog, ObjectCatalog},
    checkpoint::{
        BulkEncoding, BulkInputSource, BulkLoadConfig, BulkPlacement,
        DEFAULT_GROUP_DIRECTORY_GROUP_SIZE, MemberShardSummaryInput,
        build_and_publish_global_read_tree,
        build_and_publish_global_read_tree_from_representatives, bulk_load_shards,
        load_global_read_tree,
    },
    engine::{Engine, EngineLimits, Principal, ReadConsistency},
    metadata::{Metadata, memory::MemoryMetadata},
    metrics::Metrics,
    query::Filter,
    storage::ObjectStoreBlob,
};
use s3v_format::{
    INLINE_SHARD_BITSET_BITS, ShardBitSet, ShardRouting, TENANT_CATALOG_RESOURCE_LIMIT,
    checkpoint::PageFilter,
};
use s3v_index::{HierarchicalTrainingOptions, centroid_blocks::ClusterFilterHints};
use s3v_proto::{Document, IndexId, IndexSchema, Metric, VersionedDocument};
use serde_json::json;
use std::{
    collections::BTreeMap,
    fmt,
    hint::black_box,
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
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
