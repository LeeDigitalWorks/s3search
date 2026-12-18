//! Full End-to-End (E2E) Multi-Shard Serving Simulator & Profiler.
//!
//! Exercises the complete production serving stack over real loopback TCP:
//! `HTTP/1.1` & `HTTP/2 (h2c)` Axum/Hyper -> Auth (Bearer & SigV4) -> JSON parse
//! -> `GlobalReadTree` routing -> 16-shard fanout -> `SlotRuntime` (Strong / Eventual)
//! -> `StripedObjectStore` -> `CalibratedSpacesStore` -> `S3SE` AES-256-GCM/zstd
//! -> `SnapshotCache` (`ReadCache`) -> `RaBitQ` ANN Scoring -> `GlobalRerankCoordinator`
//! -> JSON response serialization.
//!
//! Run fast smoke test (CI/debug):
//!   `cargo test --locked --test e2e_serving_profile -- --nocapture`
//!
//! Run release CPU profile under `perf record`:
//!   `perf record -F 999 -g -- cargo test --locked --release --test e2e_serving_profile e2e_serving_cpu_profile -- --ignored --nocapture`
//!
//! Run calibrated DigitalOcean Spaces scale simulation (release):
//!   `cargo test --locked --release --test e2e_serving_profile e2e_serving_spaces_scale_simulation -- --ignored --nocapture`

#[path = "e2e_serving_profile/fixture.rs"]
mod fixture;
#[path = "e2e_serving_profile/spaces_store.rs"]
mod spaces_store;

use async_trait::async_trait;
use bytes::Bytes;
use fixture::{
    ACCESS_KEY, BEARER_TOKEN, COORD_NS, HttpProtocol, NAMESPACE, QueryCase, QueryEncoding,
    QueryLoadResult, REGION, SECRET_KEY_SIGV4, SeedOptions, SeededCorpus, ServingCluster,
    ServingOptions, TENANT, XorShift64, brute_force_top_k, build_http1_client, build_query_payload,
    extract_hit_keys, make_api_config, make_test_codec, normalize_l2, recall_at_k,
    run_fixed_http_queries, run_fixed_http_queries_with_encoding, run_timed_http_load,
    run_timed_http_load_with_encoding, seed_encrypted_16_shard_corpus, send_sigv4_http1_query,
    summarize_latencies_us, warm_cluster_cache,
};
use futures::{TryStreamExt, stream::BoxStream};
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory,
    path::Path,
};
use s3search::{
    Error,
    api::{
        Api, NativeApi,
        native::{DEFAULT_INDEX_NAME, NamespaceRef, NativeGetRequest},
        native_http::NativeApiServer,
    },
    auth::{BearerCredential, LocalCredential, SigV4Verifier},
    catalog::{IndexRecord, ObjectCatalog},
    checkpoint::{
        BulkEncoding, BulkInputSource, BulkLoadConfig, BulkPlacement, GlobalReadTreeManifest,
        LoadedGlobalReadTree, build_and_publish_global_read_tree, bulk_load_shards,
        global_read_tree::GLOBAL_READ_TREE_FORMAT_VERSION,
    },
    crypto::{
        CHUNK_BYTES, EnvelopeCodec, KeyContext, LocalKeyManager, PhysicalReadCostModel,
        PhysicalReadPolicy, PhysicalReadStrategy, SecretKey, VerifiedRangeTarget, inspect_envelope,
    },
    engine::{
        Engine, EngineLimits, FilteredPlanOverride, FilteredQueryRoute, Principal, ReadConsistency,
    },
    metadata::object::ObjectMetadata,
    metrics::{
        FilteredQueryReport, FilteredQueryRoute as ExecutedFilterRoute, Metrics, MetricsServer,
    },
    model::{IndexId, IndexSchema, Metric},
    storage::{ImmutableIoBudget, ObjectStoreBlob},
};
use s3v_format::{ShardRouting, VectorStoragePrecision, layout::encryption_context};
use s3v_index::{FlatCentersF32, HierarchicalTrainingOptions};
use s3v_objstore::ConditionalOperationBudget;
use s3v_query::snapshot::{QueryRouteDecision, SnapshotCache};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use spaces_store::{CalibratedSpacesConfig, CalibratedSpacesStore, SpacesTelemetry};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    io::Write as _,
    net::SocketAddr,
    ops::Range,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::sync::Semaphore;

fn print_scenario_row(label: &str, res: &QueryLoadResult) {
    let (b_min, b_max) = res.telemetry.bucket_call_min_max();
    println!(
        "{:<36} proto={:<11} ok={:>4}/{:<4} 503_http={:>3} 503_s3={:>4} peak_io={:>3} | \
         mean={:>6.2}ms p50={:>6.2}ms p95={:>6.2}ms p99={:>6.2}ms max={:>6.2}ms QPS={:>7.1} | \
         GETs/q={:>5.1} phys_GETs/q={:>5.1} rtt_ops/q={:>5.1} HEADs/q={:>4.1} KiB/q={:>7.1} bkt=[{}..{}] recall@10={:.3} (n={})",
        label,
        res.protocol.label(),
        res.ok_count,
        res.total_requests(),
        res.status_503_count,
        res.telemetry.slowdowns_503,
        res.telemetry.peak_in_flight,
        res.latency.mean_ms,
        res.latency.p50_ms,
        res.latency.p95_ms,
        res.latency.p99_ms,
        res.latency.max_ms,
        res.qps,
        res.gets_per_query(),
        res.physical_gets_per_query(),
        res.rtt_ops_per_query(),
        res.heads_per_query(),
        res.bytes_per_query() / 1024.0,
        b_min,
        b_max,
        res.mean_recall_at_10,
        res.latency.count,
    );
}

async fn verify_calibrated_store_primitives() {
    let cfg = CalibratedSpacesConfig::zero_rtt_cpu_profile(4);
    let store = CalibratedSpacesStore::new(cfg);
    let p0 = Path::from("v1/tenants/t1/indexes/11111111-2222-4333-8444-000000000001/obj.bin");
    let p1 = Path::from("v1/tenants/t1/indexes/11111111-2222-4333-8444-000000000002/obj.bin");
    let payload = Bytes::from(vec![0xABu8; 4_096]);

    store
        .put(&p0, PutPayload::from_bytes(payload.clone()))
        .await
        .unwrap();
    store
        .put(&p1, PutPayload::from_bytes(payload.clone()))
        .await
        .unwrap();

    let meta = store.head(&p0).await.unwrap();
    assert_eq!(meta.size, 4_096);

    let full = store.get(&p0).await.unwrap().bytes().await.unwrap();
    assert_eq!(full.len(), 4_096);

    let slice = store.get_range(&p0, 128..640).await.unwrap();
    assert_eq!(slice.len(), 512);

    let multi = store.get_ranges(&p1, &[0..256, 1024..1536]).await.unwrap();
    assert_eq!(multi.len(), 2);
    assert_eq!(multi[0].len() + multi[1].len(), 768);

    let listed: Vec<_> = store.list(None).try_collect().await.unwrap();
    assert_eq!(listed.len(), 2);

    store.delete(&p1).await.unwrap();

    let snap = store.telemetry().snapshot();
    assert_eq!(snap.put_calls, 2);
    assert_eq!(snap.head_calls, 1);
    assert_eq!(snap.get_calls, 2);
    assert_eq!(snap.get_range_calls, 1);
    assert_eq!(snap.get_ranges_calls, 1);
    assert_eq!(snap.get_ranges_segments, 2);
    assert_eq!(snap.physical_get_ops(), 4);
    assert_eq!(snap.admitted_rtt_ops, 8);
    assert_eq!(snap.list_calls, 1);
    assert_eq!(snap.delete_calls, 1);
    assert_eq!(snap.bytes_read, 4_096 + 512 + 768);
    assert_eq!(snap.bytes_written, 8_192);
    assert_eq!(snap.slowdowns_503, 0);
    assert_eq!(snap.per_bucket_calls.len(), 4);
    assert_eq!(snap.per_bucket_calls.iter().sum::<u64>(), 8);
    assert_eq!(snap.per_bucket_slowdowns_503.iter().sum::<u64>(), 0);
    assert_eq!(snap.global_tree_get_calls, 0);
    assert_eq!(snap.coord_read_calls, 0);

    // Verify 503 SlowDown triggers deterministically when per-bucket cap is exceeded.
    let tight_cfg = CalibratedSpacesConfig {
        get_rtt: Duration::from_millis(15),
        head_rtt: Duration::ZERO,
        put_rtt: Duration::ZERO,
        list_rtt: Duration::ZERO,
        delete_rtt: Duration::ZERO,
        bucket_count: 4,
        max_concurrent_per_bucket: Some(1),
        max_rps_per_bucket: None,
        rps_burst_per_bucket: None,
    };
    let tight_store = CalibratedSpacesStore::new(tight_cfg);
    tight_store
        .put(&p0, PutPayload::from_bytes(payload))
        .await
        .unwrap();
    let (r1, r2) = tokio::join!(tight_store.get(&p0), tight_store.get(&p0));
    assert!(
        r1.is_err() || r2.is_err(),
        "expected concurrent GETs to saturate single-slot bucket with 503 SlowDown"
    );
    assert!(
        tight_store.telemetry().snapshot().slowdowns_503 >= 1,
        "expected slowdowns_503 counter to increment on bucket saturation"
    );
}

/// Fast non-ignored E2E serving simulator sanity test (`< 3s` in debug/CI).
///
/// Verifies:
/// 1. `CalibratedSpacesStore` full `ObjectStore` op coverage & telemetry counters.
/// 2. 16 encrypted (`S3SE`) `768d` `RaBitQ` hierarchical IVF shards + `GlobalReadTree`.
/// 3. Real HTTP/1.1 (Bearer + SigV4) and HTTP/2 (`h2c`) loopback round-trips via `NativeApiServer`.
/// 4. Exact brute-force `recall@10` and `get_calls` / `bytes_read` / per-bucket telemetry.
/// 5. `4`-bucket vs `8`-bucket slowdown behavior under per-bucket saturation.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn e2e_serving_simulator_smoke() {
    let t_start = Instant::now();
    verify_calibrated_store_primitives().await;

    let seed_opts = SeedOptions::smoke();
    let corpus = seed_encrypted_16_shard_corpus(&seed_opts).await;
    assert_eq!(corpus.total_vectors, seed_opts.total_vectors);
    assert_eq!(corpus.record.effective_shards().len(), fixture::SHARD_COUNT);
    assert!(corpus.encrypted_shard_objects >= fixture::SHARD_COUNT);

    // 1. Uncapped 8-bucket serving cluster: verify HTTP/1.1 (SigV4 + Bearer), HTTP/2 (h2c),
    // telemetry counters, and exact brute-force recall@10.
    let serve_opts = ServingOptions {
        global_tree_probes: 8,
        centroid_probes: 8,
        l0_probes: 2,
        protected_ann_reads: 64,
        ..ServingOptions::default()
    };
    let cluster = ServingCluster::start(
        &corpus,
        CalibratedSpacesConfig::zero_rtt_cpu_profile(8),
        &serve_opts,
    )
    .await;

    // Verify SigV4-signed HTTP/1.1 request through NativeApiServer.
    let http1 = build_http1_client(4);
    let sigv4_payload = build_query_payload(
        &corpus.queries[0].vector,
        10,
        ReadConsistency::Eventual {
            max_staleness_ms: 5_000,
        },
    );
    let (sigv4_status, sigv4_hits) =
        send_sigv4_http1_query(&http1, cluster.addr, sigv4_payload).await;
    assert_eq!(sigv4_status, 200, "SigV4 HTTP/1.1 query must succeed");
    assert_eq!(sigv4_hits.len(), 10);
    let sigv4_recall = recall_at_k(&sigv4_hits, &corpus.queries[0].ground_truth_top10);
    assert!(
        sigv4_recall >= 0.70,
        "SigV4 single-query recall@10 too low: {sigv4_recall:.3}"
    );

    // Use the max allowed eventual window (30s) because unoptimized debug CI runs can take
    // >5s between warmup and verification, expiring cached shard heads before the 0-GET check.
    let eventual = ReadConsistency::Eventual {
        max_staleness_ms: 30_000,
    };

    // Cold HTTP/1.1 run across all smoke queries (after evicting cache).
    cluster.evict_cache();
    let cold_h1 = run_fixed_http_queries(
        &cluster,
        &corpus.queries,
        eventual,
        HttpProtocol::Http1,
        4,
        corpus.queries.len(),
    )
    .await;
    print_scenario_row("smoke_cold_eventual_8bkt", &cold_h1);
    assert_eq!(cold_h1.ok_count, corpus.queries.len());
    assert_eq!(cold_h1.status_429_count, 0);
    assert_eq!(cold_h1.status_503_count, 0);
    assert!(
        cold_h1.telemetry.get_calls > 0,
        "expected non-zero cold get_calls"
    );
    assert!(
        cold_h1.telemetry.bytes_read > 0,
        "expected non-zero cold bytes_read"
    );
    let active_buckets = cold_h1
        .telemetry
        .per_bucket_calls
        .iter()
        .filter(|&&c| c > 0)
        .count();
    assert!(
        active_buckets >= 4,
        "expected 16 shards to stripe across >= 4 of 8 buckets, got {active_buckets}: {:?}",
        cold_h1.telemetry.per_bucket_calls
    );
    assert!(
        cold_h1.mean_recall_at_10 >= 0.85,
        "smoke recall@10 {:.3} fell below 0.85",
        cold_h1.mean_recall_at_10
    );

    // Warm HTTP/2 (h2c) multiplexed run against the exact same NativeApiServer listener.
    let warm_h2 = run_fixed_http_queries(
        &cluster,
        &corpus.queries,
        eventual,
        HttpProtocol::Http2,
        8,
        corpus.queries.len(),
    )
    .await;
    print_scenario_row("smoke_warm_eventual_h2_8bkt", &warm_h2);
    assert_eq!(warm_h2.ok_count, corpus.queries.len());
    assert!(
        warm_h2.telemetry.get_calls < cold_h1.telemetry.get_calls,
        "expected warm cache to reduce GETs: warm={} cold={}",
        warm_h2.telemetry.get_calls,
        cold_h1.telemetry.get_calls
    );
    assert!(
        warm_h2.mean_recall_at_10 >= 0.85,
        "smoke warm h2 recall@10 {:.3} fell below 0.85",
        warm_h2.mean_recall_at_10
    );

    let warm_h2_bin = run_fixed_http_queries_with_encoding(
        &cluster,
        &corpus.queries,
        eventual,
        HttpProtocol::Http2,
        QueryEncoding::BinaryS3qb,
        8,
        corpus.queries.len(),
    )
    .await;
    print_scenario_row("smoke_warm_ev_h2_bin_8bkt", &warm_h2_bin);
    assert_eq!(warm_h2_bin.ok_count, corpus.queries.len());
    assert_eq!(warm_h2_bin.telemetry.total_get_ops(), 0);
    assert!(
        (warm_h2_bin.mean_recall_at_10 - warm_h2.mean_recall_at_10).abs() < 1e-9,
        "binary query recall@10 ({:.4}) differed from JSON ({:.4})",
        warm_h2_bin.mean_recall_at_10,
        warm_h2.mean_recall_at_10
    );
    cluster.shutdown().await;

    // 2. Compare 4-bucket vs 8-bucket slowdown behavior under a tight per-bucket token burst
    //    sized between the 8-bucket per-bucket load and the 4-bucket per-bucket load.
    let peak_8bkt = cold_h1
        .telemetry
        .per_bucket_calls
        .iter()
        .copied()
        .max()
        .unwrap_or(1);
    // Target burst per bucket: high enough for 8 buckets to stay mostly clean, low enough
    // for 4 buckets (~2x calls per bucket) to saturate with 503 SlowDowns.
    let per_bucket_burst = ((peak_8bkt as f64) * 1.15).max(8.0);
    let cap_4_cfg = CalibratedSpacesConfig {
        get_rtt: Duration::from_millis(2),
        head_rtt: Duration::from_millis(1),
        put_rtt: Duration::from_millis(2),
        list_rtt: Duration::from_millis(2),
        delete_rtt: Duration::from_millis(2),
        bucket_count: 4,
        max_concurrent_per_bucket: None,
        max_rps_per_bucket: Some(10.0),
        rps_burst_per_bucket: Some(per_bucket_burst),
    };
    let cap_8_cfg = CalibratedSpacesConfig {
        bucket_count: 8,
        ..cap_4_cfg.clone()
    };

    let cluster_4 = ServingCluster::start(&corpus, cap_4_cfg, &serve_opts).await;
    let res_4 = run_fixed_http_queries(
        &cluster_4,
        &corpus.queries,
        eventual,
        HttpProtocol::Http1,
        8,
        corpus.queries.len(),
    )
    .await;
    print_scenario_row("smoke_cap_4bkt_slowdown", &res_4);
    cluster_4.shutdown().await;

    let cluster_8 = ServingCluster::start(&corpus, cap_8_cfg, &serve_opts).await;
    let res_8 = run_fixed_http_queries(
        &cluster_8,
        &corpus.queries,
        eventual,
        HttpProtocol::Http1,
        8,
        corpus.queries.len(),
    )
    .await;
    print_scenario_row("smoke_cap_8bkt_headroom", &res_8);
    cluster_8.shutdown().await;

    assert!(
        res_4.telemetry.slowdowns_503 > 0,
        "expected 4-bucket pool to incur 503 SlowDowns under tight per-bucket cap (burst={per_bucket_burst:.1}, calls={:?})",
        res_4.telemetry.per_bucket_calls
    );
    assert!(
        res_4.telemetry.slowdowns_503 > res_8.telemetry.slowdowns_503,
        "expected 4-bucket pool to incur strictly more 503 SlowDowns than 8-bucket pool: 4bkt={} ({:?}) 8bkt={} ({:?})",
        res_4.telemetry.slowdowns_503,
        res_4.telemetry.per_bucket_slowdowns_503,
        res_8.telemetry.slowdowns_503,
        res_8.telemetry.per_bucket_slowdowns_503
    );

    // 3. Verify ExRaBitQ4 + columnar S3VR\\x01 + S3SE verified byte-range reads end-to-end
    //    (1st cold access uses get_ranges, 2nd+ warm hit promotes into RAM for 0 GETs/q).
    let col_seed_opts = SeedOptions::smoke_columnar_exrabitq4();
    let col_corpus = seed_encrypted_16_shard_corpus(&col_seed_opts).await;
    let col_serve_opts = ServingOptions {
        compact_rerank: Some(16),
        ..serve_opts.clone()
    };
    let col_cluster = ServingCluster::start(
        &col_corpus,
        CalibratedSpacesConfig::zero_rtt_cpu_profile(8),
        &col_serve_opts,
    )
    .await;
    col_cluster.evict_cache();
    let col_cold = run_fixed_http_queries(
        &col_cluster,
        &col_corpus.queries,
        eventual,
        HttpProtocol::Http1,
        4,
        col_corpus.queries.len(),
    )
    .await;
    print_scenario_row("smoke_cold_exrabitq4_s3vr", &col_cold);
    assert_eq!(col_cold.ok_count, col_corpus.queries.len());
    assert!(
        col_cold.telemetry.get_ranges_calls > 0,
        "expected S3VR\\x01 cold query path to issue S3SE get_plaintext_ranges calls, got 0"
    );
    assert!(
        col_cold.mean_recall_at_10 >= 0.85,
        "smoke ExRaBitQ4+S3VR cold recall@10 {:.3} fell below 0.85",
        col_cold.mean_recall_at_10
    );

    warm_cluster_cache(&col_cluster, &col_corpus.queries, eventual).await;
    let col_warm = run_fixed_http_queries(
        &col_cluster,
        &col_corpus.queries,
        eventual,
        HttpProtocol::Http2,
        8,
        col_corpus.queries.len(),
    )
    .await;
    print_scenario_row("smoke_warm_exrabitq4_s3vr", &col_warm);
    assert_eq!(col_warm.ok_count, col_corpus.queries.len());
    assert_eq!(
        col_warm.telemetry.total_get_ops(),
        0,
        "expected two-hit admission to serve warm S3VR\\x01 queries with 0 GETs/q, got get_calls={} get_ranges_calls={}",
        col_warm.telemetry.get_calls,
        col_warm.telemetry.get_ranges_calls
    );
    assert!(
        col_warm.mean_recall_at_10 >= 0.85,
        "smoke ExRaBitQ4+S3VR warm recall@10 {:.3} fell below 0.85",
        col_warm.mean_recall_at_10
    );
    col_cluster.shutdown().await;

    println!(
        "e2e_serving_simulator_smoke completed in {:.2}s (encrypted_shard_objects={})",
        t_start.elapsed().as_secs_f64(),
        corpus.encrypted_shard_objects
    );
}

struct MeasuredAbRow {
    label: &'static str,
    cold: QueryLoadResult,
    warm: QueryLoadResult,
}

async fn measure_ab_variant(
    label: &'static str,
    corpus: &SeededCorpus,
    serve_opts: &ServingOptions,
    consistency: ReadConsistency,
) -> MeasuredAbRow {
    // Cold working-set pass: keep directory/tree caches warm after initial discovery while
    // disabling packed posting/rerank page RAM promotion so all 16 cold queries measure true
    // first-hit S3 / S3VR selective byte-range costs without second-hit full-page promotion.
    let cold_opts = ServingOptions {
        cache_packed_pages: false,
        ..serve_opts.clone()
    };
    let cold_cluster = ServingCluster::start(
        corpus,
        CalibratedSpacesConfig::spaces_realistic(16, None, None),
        &cold_opts,
    )
    .await;
    cold_cluster.evict_cache();
    let cold = run_fixed_http_queries(
        &cold_cluster,
        &corpus.queries,
        consistency,
        HttpProtocol::Http1,
        1,
        16,
    )
    .await;
    print_scenario_row(&format!("{label}_cold"), &cold);
    cold_cluster.shutdown().await;

    let warm_cluster = ServingCluster::start(
        corpus,
        CalibratedSpacesConfig::spaces_realistic(16, None, None),
        serve_opts,
    )
    .await;
    warm_cluster_cache(&warm_cluster, &corpus.queries, consistency).await;
    let warm = run_fixed_http_queries(
        &warm_cluster,
        &corpus.queries,
        consistency,
        HttpProtocol::Http1,
        8,
        64,
    )
    .await;
    print_scenario_row(&format!("{label}_warm"), &warm);
    warm_cluster.shutdown().await;
    MeasuredAbRow { label, cold, warm }
}

/// Pure CPU `perf record -F 999 -g` full E2E HTTP serving profile (`0ms` RTT,
/// warm cache, 16 concurrent HTTP/1.1 + HTTP/2 loopback requests for `~4s`).
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "Release E2E HTTP CPU profile; run under perf record"]
async fn e2e_serving_cpu_profile() {
    let _global_bench_lock = lock_global_cache_bench().await;
    let _mask_guard = GlobalMaskConfigGuard::capture();
    let profile_secs = std::env::var("S3SEARCH_E2E_PROFILE_SECS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(4)
        .clamp(2, 60);
    let per_proto_dur = Duration::from_millis((profile_secs * 1_000) / 2);
    let concurrency = std::env::var("S3SEARCH_E2E_CONCURRENCY")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(16)
        .clamp(1, 16);

    let seed_opts = SeedOptions::release_benchmark();
    let t_seed = Instant::now();
    let corpus = seed_encrypted_16_shard_corpus(&seed_opts).await;
    println!(
        "\n=== E2E Serving CPU Profile (0ms RTT, warm cache, 16 encrypted 768d RaBitQ shards, {} vectors, seeded in {:.2}s) ===",
        corpus.total_vectors,
        t_seed.elapsed().as_secs_f64()
    );

    let serve_opts = ServingOptions {
        cache_bytes: 512 * 1024 * 1024,
        cache_packed_pages: true,
        global_tree_probes: 8,
        centroid_probes: 12,
        l0_probes: 4,
        compact_rerank: None,
        protected_ann_reads: 64,
        cpu_tasks: 16,
        dek_cache: true,
    };
    let cluster = ServingCluster::start(
        &corpus,
        CalibratedSpacesConfig::zero_rtt_cpu_profile(16),
        &serve_opts,
    )
    .await;

    let consistency = ReadConsistency::Eventual {
        max_staleness_ms: 30_000,
    };
    warm_cluster_cache(&cluster, &corpus.queries, consistency).await;

    // Phase 1: Real HTTP/1.1 keep-alive loop (2s default).
    let h1_res = run_timed_http_load(
        &cluster,
        &corpus.queries,
        consistency,
        HttpProtocol::Http1,
        concurrency,
        per_proto_dur,
    )
    .await;
    print_scenario_row("cpu_warm_eventual_http1", &h1_res);

    // Phase 2: Real HTTP/2 (h2c) multiplexed streams loop (2s default).
    let h2_res = run_timed_http_load(
        &cluster,
        &corpus.queries,
        consistency,
        HttpProtocol::Http2,
        concurrency,
        per_proto_dur,
    )
    .await;
    print_scenario_row("cpu_warm_eventual_http2", &h2_res);

    // Phase 3: Binary vector ingress (application/vnd.s3search.query+bin, S3QB\x01) HTTP/1.1 & HTTP/2.
    let h1_bin_res = run_timed_http_load_with_encoding(
        &cluster,
        &corpus.queries,
        consistency,
        HttpProtocol::Http1,
        QueryEncoding::BinaryS3qb,
        concurrency,
        per_proto_dur,
    )
    .await;
    print_scenario_row("cpu_warm_eventual_http1_bin", &h1_bin_res);

    let h2_bin_res = run_timed_http_load_with_encoding(
        &cluster,
        &corpus.queries,
        consistency,
        HttpProtocol::Http2,
        QueryEncoding::BinaryS3qb,
        concurrency,
        per_proto_dur,
    )
    .await;
    print_scenario_row("cpu_warm_eventual_http2_bin", &h2_bin_res);

    cluster.shutdown().await;

    let total_ok = h1_res.ok_count + h2_res.ok_count;
    let total_secs = (h1_res.elapsed + h2_res.elapsed).as_secs_f64();
    println!(
        "SUMMARY_CPU_PROFILE total_ok={total_ok} elapsed={total_secs:.2}s combined_qps={:.1} \
         http1_qps={:.1} (p50={:.2}ms p95={:.2}ms p99={:.2}ms) | \
         http2_qps={:.1} (p50={:.2}ms p95={:.2}ms p99={:.2}ms)",
        total_ok as f64 / total_secs.max(1e-6),
        h1_res.qps,
        h1_res.latency.p50_ms,
        h1_res.latency.p95_ms,
        h1_res.latency.p99_ms,
        h2_res.qps,
        h2_res.latency.p50_ms,
        h2_res.latency.p95_ms,
        h2_res.latency.p99_ms,
    );
    let bin_ok = h1_bin_res.ok_count + h2_bin_res.ok_count;
    let bin_secs = (h1_bin_res.elapsed + h2_bin_res.elapsed).as_secs_f64();
    println!(
        "SUMMARY_CPU_PROFILE_BIN total_ok={bin_ok} elapsed={bin_secs:.2}s combined_qps={:.1} \
         http1_qps={:.1} (p50={:.2}ms p95={:.2}ms p99={:.2}ms) | \
         http2_qps={:.1} (p50={:.2}ms p95={:.2}ms p99={:.2}ms)",
        bin_ok as f64 / bin_secs.max(1e-6),
        h1_bin_res.qps,
        h1_bin_res.latency.p50_ms,
        h1_bin_res.latency.p95_ms,
        h1_bin_res.latency.p99_ms,
        h2_bin_res.qps,
        h2_bin_res.latency.p50_ms,
        h2_bin_res.latency.p95_ms,
        h2_bin_res.latency.p99_ms,
    );

    assert!(h1_res.ok_count > 0 && h2_res.ok_count > 0);
    assert!(h1_bin_res.ok_count > 0 && h2_bin_res.ok_count > 0);
    assert_eq!(
        h1_res.status_429_count
            + h2_res.status_429_count
            + h1_bin_res.status_429_count
            + h2_bin_res.status_429_count,
        0
    );
    assert_eq!(
        h1_res.status_503_count
            + h2_res.status_503_count
            + h1_bin_res.status_503_count
            + h2_bin_res.status_503_count,
        0
    );
    assert_eq!(
        h1_res.other_err_count
            + h2_res.other_err_count
            + h1_bin_res.other_err_count
            + h2_bin_res.other_err_count,
        0
    );
    assert!(
        h1_res.mean_recall_at_10 >= 0.85
            && h2_res.mean_recall_at_10 >= 0.85
            && h1_bin_res.mean_recall_at_10 >= 0.85
            && h2_bin_res.mean_recall_at_10 >= 0.85,
        "recall@10 regressed: http1={:.3} http2={:.3} bin1={:.3} bin2={:.3}",
        h1_res.mean_recall_at_10,
        h2_res.mean_recall_at_10,
        h1_bin_res.mean_recall_at_10,
        h2_bin_res.mean_recall_at_10
    );
}

/// Calibrated DigitalOcean Spaces E2E serving scale simulation (`4ms HEAD / 18ms GET`).
///
/// Compares:
/// - Cold vs Warm cache
/// - Eventual vs Strong consistency
/// - HTTP/1.1 vs HTTP/2 (`h2c`)
/// - `4` vs `8` vs `16` striped buckets under per-bucket Spaces caps (`503 SlowDown`)
/// - Real measured HTTP A/B comparison across:
///   (a) `RaBitQ` (1-bit) + `S3VP\x01` (`rerank=96`)
///   (b1) `ExRaBitQ2` + `S3VR\x01` (`F32`) separate + `S3SE` `get_plaintext_ranges` (`rerank=24`)
///   (c1) `ExRaBitQ4` + `S3VR\x01` (`F16`) separate + `S3SE` `get_plaintext_ranges` (`rerank=16`)
///   (c2) `ExRaBitQ4` + `S3CB\x01` (`F16`) colocated (`rerank=16`)
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "Calibrated DigitalOcean Spaces RTT & bucket scaling simulation; run in --release"]
async fn e2e_serving_spaces_scale_simulation() {
    let _global_bench_lock = lock_global_cache_bench().await;
    let _mask_guard = GlobalMaskConfigGuard::capture();
    let seed_opts = SeedOptions::release_benchmark().with_colocated_max_bytes(None);
    let t_seed = Instant::now();
    let corpus = seed_encrypted_16_shard_corpus(&seed_opts).await;
    println!(
        "\n=== Calibrated Spaces E2E Scale Simulation (4ms HEAD / 18ms GET / 22ms PUT, 16 encrypted 768d RaBitQ shards, {} vectors, seeded in {:.2}s) ===",
        corpus.total_vectors,
        t_seed.elapsed().as_secs_f64()
    );

    let eventual = ReadConsistency::Eventual {
        max_staleness_ms: 5_000,
    };
    let strong = ReadConsistency::Strong;
    let serve_opts = ServingOptions {
        cache_bytes: 512 * 1024 * 1024,
        cache_packed_pages: true,
        global_tree_probes: 8,
        centroid_probes: 16,
        l0_probes: 4,
        compact_rerank: Some(64),
        protected_ann_reads: 64,
        cpu_tasks: 16,
        dek_cache: false,
    };

    // Part A: Cold vs Warm, Eventual vs Strong, HTTP/1.1 vs HTTP/2 on 16 uncapped Spaces buckets.
    println!(
        "\n--- Part A: Cold vs Warm | Eventual vs Strong | HTTP/1.1 vs HTTP/2 (16 buckets, 4ms HEAD / 18ms GET) ---"
    );
    let cluster_16 = ServingCluster::start(
        &corpus,
        CalibratedSpacesConfig::spaces_realistic(16, None, None),
        &serve_opts,
    )
    .await;

    cluster_16.evict_cache();
    let cold_strong = run_fixed_http_queries(
        &cluster_16,
        &corpus.queries,
        strong,
        HttpProtocol::Http1,
        1,
        16,
    )
    .await;
    print_scenario_row("cold_strong_16bkt_seq", &cold_strong);

    cluster_16.evict_cache();
    let cold_eventual = run_fixed_http_queries(
        &cluster_16,
        &corpus.queries,
        eventual,
        HttpProtocol::Http1,
        1,
        16,
    )
    .await;
    print_scenario_row("cold_eventual_16bkt_seq", &cold_eventual);

    // Warm all shards, then measure warm Strong vs warm Eventual (HTTP/1.1 & HTTP/2).
    warm_cluster_cache(&cluster_16, &corpus.queries, eventual).await;
    let warm_strong = run_fixed_http_queries(
        &cluster_16,
        &corpus.queries,
        strong,
        HttpProtocol::Http1,
        8,
        64,
    )
    .await;
    print_scenario_row("warm_strong_16bkt_c8", &warm_strong);

    let warm_eventual_h1 = run_fixed_http_queries(
        &cluster_16,
        &corpus.queries,
        eventual,
        HttpProtocol::Http1,
        8,
        64,
    )
    .await;
    print_scenario_row("warm_eventual_16bkt_h1_c8", &warm_eventual_h1);

    let warm_eventual_h2 = run_fixed_http_queries(
        &cluster_16,
        &corpus.queries,
        eventual,
        HttpProtocol::Http2,
        8,
        64,
    )
    .await;
    print_scenario_row("warm_eventual_16bkt_h2_c8", &warm_eventual_h2);
    cluster_16.shutdown().await;

    // Part B: 4 vs 8 vs 16 buckets under per-bucket Spaces concurrency/RPS limits (cold concurrent wave).
    println!(
        "\n--- Part B: Bucket Striping Saturation (4 vs 8 vs 16 buckets, per-bucket cap=20 inflight / 200 RPS, burst=96, c=8 cold HTTP/2) ---"
    );
    let mut bucket_results = Vec::new();
    for bucket_count in [4usize, 8, 16] {
        let cfg = CalibratedSpacesConfig::spaces_realistic(bucket_count, Some(20), Some(200.0))
            .with_rps_burst(96.0);
        let cluster = ServingCluster::start(&corpus, cfg, &serve_opts).await;
        let res = run_fixed_http_queries(
            &cluster,
            &corpus.queries,
            eventual,
            HttpProtocol::Http2,
            8,
            16,
        )
        .await;
        let label = format!("cold_c8_h2_{bucket_count:02}bkt_capped");
        print_scenario_row(&label, &res);
        bucket_results.push((bucket_count, res));
        cluster.shutdown().await;
    }

    // Part C: Real Measured HTTP A/B Comparison across RaBitQ+S3VP\x01 vs ExRaBitQ2/4 + S3VR\x01 / S3CB\x01.
    println!(
        "\n--- Part C: Measured E2E A/B Comparison (16 encrypted 768d shards, 4ms HEAD / 18ms GET) ---"
    );
    let corpus_ex2_f32 = seed_encrypted_16_shard_corpus(
        &seed_opts
            .clone()
            .with_compact_format(BulkEncoding::ExRaBitQ2, Some(VectorStoragePrecision::F32))
            .with_colocated_max_bytes(None),
    )
    .await;
    let corpus_ex4_f16_sep = seed_encrypted_16_shard_corpus(
        &seed_opts
            .clone()
            .with_compact_format(BulkEncoding::ExRaBitQ4, Some(VectorStoragePrecision::F16))
            .with_colocated_max_bytes(None),
    )
    .await;
    let corpus_ex4_f16_hybrid = seed_encrypted_16_shard_corpus(
        &seed_opts
            .clone()
            .with_compact_format(BulkEncoding::ExRaBitQ4, Some(VectorStoragePrecision::F16))
            .with_colocated_max_bytes(Some(s3v_format::layout::MAX_BATCH_BYTES)),
    )
    .await;
    let corpus_ex4_f16_full = seed_encrypted_16_shard_corpus(
        &seed_opts
            .clone()
            .with_compact_format(BulkEncoding::ExRaBitQ4, Some(VectorStoragePrecision::F16))
            .with_clusters(4, 3)
            .with_colocated_max_bytes(Some(s3v_format::layout::MAX_BATCH_BYTES)),
    )
    .await;

    let ab_rows = vec![
        measure_ab_variant(
            "(a) RaBitQ + S3VP (rerank=96)",
            &corpus,
            &ServingOptions {
                compact_rerank: Some(96),
                ..serve_opts.clone()
            },
            eventual,
        )
        .await,
        measure_ab_variant(
            "(b1) ExRaBitQ2 + S3VR(F32) sep (r=24)",
            &corpus_ex2_f32,
            &ServingOptions {
                compact_rerank: Some(24),
                ..serve_opts.clone()
            },
            eventual,
        )
        .await,
        measure_ab_variant(
            "(c1) ExRaBitQ4 + S3VR(F16) sep (r=16)",
            &corpus_ex4_f16_sep,
            &ServingOptions {
                compact_rerank: Some(16),
                ..serve_opts.clone()
            },
            eventual,
        )
        .await,
        measure_ab_variant(
            "(c2) ExRaBitQ4 + S3CB(F16) hyb (r=16)",
            &corpus_ex4_f16_hybrid,
            &ServingOptions {
                compact_rerank: Some(16),
                ..serve_opts.clone()
            },
            eventual,
        )
        .await,
        measure_ab_variant(
            "(c3) ExRaBitQ4 + S3CB(F16) full (r=16)",
            &corpus_ex4_f16_full,
            &ServingOptions {
                compact_rerank: Some(16),
                centroid_probes: 6,
                ..serve_opts.clone()
            },
            eventual,
        )
        .await,
    ];

    println!(
        "\n{:<38} | {:>7} | {:>12} | {:>11} | {:>9} | {:>6} | {:>8} | {:>8} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9}",
        "Variant (Measured)",
        "GETs/q",
        "get_ranges/q",
        "phys_GETs/q",
        "rtt_ops/q",
        "post/q",
        "rerank/q",
        "KiB/q",
        "cold p50",
        "cold p95",
        "warm p50",
        "warm p95",
        "recall@10"
    );
    println!("{}", "-".repeat(180));
    for row in &ab_rows {
        let q = row.cold.total_requests().max(1) as f64;
        println!(
            "{:<38} | {:>7.1} | {:>12.1} | {:>11.1} | {:>9.1} | {:>6.1} | {:>8.1} | {:>8.1} | {:>7.2}ms | {:>7.2}ms | {:>7.2}ms | {:>7.2}ms | {:>9.3}",
            row.label,
            row.cold.gets_per_query(),
            row.cold.get_ranges_per_query(),
            row.cold.physical_gets_per_query(),
            row.cold.rtt_ops_per_query(),
            row.cold.telemetry.posting_get_calls as f64 / q,
            row.cold.telemetry.rerank_get_calls as f64 / q,
            row.cold.bytes_per_query() / 1024.0,
            row.cold.latency.p50_ms,
            row.cold.latency.p95_ms,
            row.warm.latency.p50_ms,
            row.warm.latency.p95_ms,
            row.cold.mean_recall_at_10,
        );
    }

    for (idx, row) in ab_rows.iter().enumerate() {
        assert_eq!(row.cold.ok_count, 16, "{} cold ok_count", row.label);
        assert_eq!(row.warm.ok_count, 64, "{} warm ok_count", row.label);
        assert!(
            row.warm.latency.p50_ms < row.cold.latency.p50_ms,
            "{}: expected warm p50 ({:.2}ms) < cold p50 ({:.2}ms)",
            row.label,
            row.warm.latency.p50_ms,
            row.cold.latency.p50_ms
        );
        assert_eq!(
            row.warm.telemetry.total_get_ops(),
            0,
            "{}: expected warm cache to serve with 0 GETs/q, got get_calls={} get_ranges_calls={}",
            row.label,
            row.warm.telemetry.get_calls,
            row.warm.telemetry.get_ranges_calls
        );
        assert!(
            row.cold.mean_recall_at_10 >= 0.85,
            "{}: cold recall@10 {:.3} below 0.85",
            row.label,
            row.cold.mean_recall_at_10
        );
        if matches!(idx, 1 | 2) {
            assert!(
                row.cold.telemetry.get_ranges_calls > 0,
                "{}: expected real S3SE get_plaintext_ranges calls on cold columnar S3VR\\x01 read",
                row.label
            );
        } else if idx == 3 {
            assert!(
                row.cold.telemetry.rerank_get_calls
                    < ab_rows[2].cold.telemetry.rerank_get_calls / 2,
                "{}: expected hybrid S3CB\\x01 to cut rerank GETs >50% vs separate (hyb={} sep={})",
                row.label,
                row.cold.telemetry.rerank_get_calls,
                ab_rows[2].cold.telemetry.rerank_get_calls
            );
            assert!(
                row.cold.telemetry.total_get_ops() < ab_rows[2].cold.telemetry.total_get_ops(),
                "{}: expected hybrid S3CB\\x01 total GETs ({}) < separate ({})",
                row.label,
                row.cold.telemetry.total_get_ops(),
                ab_rows[2].cold.telemetry.total_get_ops()
            );
            assert!(
                row.cold.telemetry.bytes_read < ab_rows[0].cold.telemetry.bytes_read,
                "{}: expected hybrid S3CB\\x01 bytes_read ({}) < baseline ({})",
                row.label,
                row.cold.telemetry.bytes_read,
                ab_rows[0].cold.telemetry.bytes_read
            );
        } else if idx == 4 {
            assert_eq!(
                row.cold.telemetry.rerank_get_calls, 0,
                "{}: expected full-colocated S3CB\\x01 cold pass to issue 0 rerank GET calls, got {}",
                row.label, row.cold.telemetry.rerank_get_calls
            );
        }
    }

    // Core invariants on live measured results.
    assert_eq!(cold_strong.ok_count, 16);
    assert_eq!(cold_eventual.ok_count, 16);
    assert_eq!(warm_strong.ok_count, 64);
    assert_eq!(warm_eventual_h1.ok_count, 64);
    assert_eq!(warm_eventual_h2.ok_count, 64);
    assert!(
        warm_eventual_h1.latency.p50_ms < cold_eventual.latency.p50_ms,
        "expected warm eventual p50 ({:.2}ms) < cold eventual p50 ({:.2}ms)",
        warm_eventual_h1.latency.p50_ms,
        cold_eventual.latency.p50_ms
    );
    assert!(
        warm_eventual_h1.latency.p50_ms < warm_strong.latency.p50_ms,
        "expected warm eventual p50 ({:.2}ms) < warm strong p50 ({:.2}ms)",
        warm_eventual_h1.latency.p50_ms,
        warm_strong.latency.p50_ms
    );
    assert!(
        cold_eventual.mean_recall_at_10 >= 0.85,
        "cold eventual recall@10 {:.3} below 0.85",
        cold_eventual.mean_recall_at_10
    );
    let slowdowns_4 = bucket_results[0].1.telemetry.slowdowns_503;
    let slowdowns_16 = bucket_results[2].1.telemetry.slowdowns_503;
    assert!(
        slowdowns_4 >= slowdowns_16,
        "expected 16-bucket striping to have <= slowdowns vs 4-bucket: 4bkt={slowdowns_4} 16bkt={slowdowns_16}"
    );
}

#[derive(Clone, Debug, Default)]
struct BatchTelemetrySnapshot {
    shard_lt_boundary_rerank_gets: u64,
    shard_ge_boundary_rerank_gets: u64,
    rerank_range_segments: u64,
}

struct BatchTelemetry {
    shard_lt_boundary_rerank_gets: AtomicU64,
    shard_ge_boundary_rerank_gets: AtomicU64,
    rerank_range_segments: AtomicU64,
    inflight_rerank_gets: AtomicUsize,
    max_rerank_gets_inflight: AtomicUsize,
}

impl BatchTelemetry {
    fn new() -> Self {
        Self {
            shard_lt_boundary_rerank_gets: AtomicU64::new(0),
            shard_ge_boundary_rerank_gets: AtomicU64::new(0),
            rerank_range_segments: AtomicU64::new(0),
            inflight_rerank_gets: AtomicUsize::new(0),
            max_rerank_gets_inflight: AtomicUsize::new(0),
        }
    }

    fn reset(&self) {
        self.shard_lt_boundary_rerank_gets
            .store(0, Ordering::SeqCst);
        self.shard_ge_boundary_rerank_gets
            .store(0, Ordering::SeqCst);
        self.rerank_range_segments.store(0, Ordering::SeqCst);
        self.inflight_rerank_gets.store(0, Ordering::SeqCst);
        self.max_rerank_gets_inflight.store(0, Ordering::SeqCst);
    }

    fn snapshot(&self) -> BatchTelemetrySnapshot {
        BatchTelemetrySnapshot {
            shard_lt_boundary_rerank_gets: self
                .shard_lt_boundary_rerank_gets
                .load(Ordering::SeqCst),
            shard_ge_boundary_rerank_gets: self
                .shard_ge_boundary_rerank_gets
                .load(Ordering::SeqCst),
            rerank_range_segments: self.rerank_range_segments.load(Ordering::SeqCst),
        }
    }
}

struct AtomicInflightGuard<'a>(&'a AtomicUsize);

impl Drop for AtomicInflightGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Transparent `ObjectStore` wrapper attributing rerank object GETs and range segments by
/// physical shard-ordinal groups (`shard < batch_boundary` vs `shard >= batch_boundary`).
#[derive(Clone)]
struct BatchCountingStore {
    inner: Arc<dyn ObjectStore>,
    shard_ordinals: Arc<BTreeMap<String, usize>>,
    batch_boundary: usize,
    telemetry: Arc<BatchTelemetry>,
}

impl fmt::Debug for BatchCountingStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BatchCountingStore")
            .field("batch_boundary", &self.batch_boundary)
            .finish()
    }
}

impl fmt::Display for BatchCountingStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BatchCountingStore(boundary={})", self.batch_boundary)
    }
}

impl BatchCountingStore {
    fn is_rerank_path(path: &Path) -> bool {
        let key = path.as_ref();
        key.contains("/l1-rerank/") || key.contains("/rerank/")
    }

    fn record_read(&self, path: &Path, range_segments: u64) -> Option<AtomicInflightGuard<'_>> {
        let index_id = spaces_store::index_id_for_path(path)?;
        let &shard_ord = self.shard_ordinals.get(index_id)?;
        if Self::is_rerank_path(path) {
            self.telemetry
                .rerank_range_segments
                .fetch_add(range_segments, Ordering::Relaxed);
            if shard_ord < self.batch_boundary {
                self.telemetry
                    .shard_lt_boundary_rerank_gets
                    .fetch_add(1, Ordering::Relaxed);
            } else {
                self.telemetry
                    .shard_ge_boundary_rerank_gets
                    .fetch_add(1, Ordering::Relaxed);
            }
            let active = self
                .telemetry
                .inflight_rerank_gets
                .fetch_add(1, Ordering::AcqRel)
                + 1;
            self.telemetry
                .max_rerank_gets_inflight
                .fetch_max(active, Ordering::AcqRel);
            Some(AtomicInflightGuard(&self.telemetry.inflight_rerank_gets))
        } else {
            None
        }
    }
}

#[async_trait]
impl ObjectStore for BatchCountingStore {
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
        let _guard = if !options.head {
            self.record_read(location, 1)
        } else {
            None
        };
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        let _guard = self.record_read(location, ranges.len() as u64);
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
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

#[derive(Clone, Debug)]
struct BenchSeedConfig {
    shard_count: usize,
    dimension: usize,
    total_vectors: usize,
    l0_clusters: usize,
    l1_per_l0: usize,
    target_posting_bytes: usize,
    samples_per_centroid: usize,
    global_tree_groups: usize,
    global_tree_multi_assign: usize,
    shard_concurrency: usize,
    encoding: BulkEncoding,
    columnar_rerank: Option<VectorStoragePrecision>,
    colocated_max_bytes: Option<usize>,
    seed: u64,
}

struct FilteredQuerySet {
    label: &'static str,
    filter: Value,
    queries: Vec<QueryCase>,
    matching_docs: usize,
}

#[derive(Clone, Debug)]
struct BenchSyntheticDoc {
    key: String,
    vector: Vec<f32>,
    metadata: Value,
}

struct BenchCorpus {
    master_store: Arc<InMemory>,
    codec: Arc<EnvelopeCodec>,
    record: IndexRecord,
    unfiltered_queries: Vec<QueryCase>,
    filtered_sets: Vec<FilteredQuerySet>,
    synthetic_docs: Vec<BenchSyntheticDoc>,
}

struct BenchDoc {
    key: String,
    vector: Vec<f32>,
    bucket_10: usize,
    bucket_100: usize,
    bucket_100_clustered: usize,
    bucket_1000: usize,
    bucket_10000: usize,
}

fn normalize_doc_key(key: &str) -> &str {
    key.split_once("__").map_or(key, |(_, rest)| rest)
}

fn generate_clustered_bench_docs(
    shard_count: usize,
    dimension: usize,
    total_vectors: usize,
    seed: u64,
    binary_sparse_buckets: bool,
) -> Vec<BenchDoc> {
    let mut rng = XorShift64(seed ^ 0x9E37_79B9_7F4A_7C15);
    let topic_count = 8usize.min(shard_count.max(1));
    let mut topics = Vec::with_capacity(topic_count);
    for _ in 0..topic_count {
        let mut topic = Vec::with_capacity(dimension);
        for _ in 0..dimension {
            topic.push(rng.next_signed_f32());
        }
        normalize_l2(&mut topic);
        topics.push(topic);
    }

    let mut centers = Vec::with_capacity(shard_count);
    for s in 0..shard_count {
        let topic = &topics[s % topic_count];
        let mut center = Vec::with_capacity(dimension);
        for &t in topic {
            center.push(t + rng.next_signed_f32() * 0.35);
        }
        normalize_l2(&mut center);
        centers.push(center);
    }

    let mut docs = Vec::with_capacity(total_vectors);
    for i in 0..total_vectors {
        let center = &centers[i % shard_count];
        let mut vec = Vec::with_capacity(dimension);
        for &c in center {
            vec.push(c + rng.next_signed_f32() * 0.12);
        }
        normalize_l2(&mut vec);
        let local = i / shard_count;
        let shard_ord = i % shard_count;
        let matching_shards = shard_count.div_ceil(topic_count).max(1);
        let clustered_per_shard = (total_vectors / 100 / matching_shards).max(12);
        let bucket_100_clustered = if binary_sparse_buckets {
            usize::from(!(shard_ord.is_multiple_of(topic_count) && local < clustered_per_shard))
        } else {
            usize::from(!(shard_ord.is_multiple_of(topic_count) && local.is_multiple_of(12)))
        };
        let (bucket_100, bucket_1000) = if binary_sparse_buckets {
            (
                usize::from(!local.is_multiple_of(100)),
                usize::from(!i.is_multiple_of(997)),
            )
        } else {
            (local % 100, i % 997)
        };
        let bucket_10000 = usize::from(i % 6000 != 0);
        docs.push(BenchDoc {
            key: format!("doc-{i:06}"),
            vector: vec,
            bucket_10: local % 10,
            bucket_100,
            bucket_100_clustered,
            bucket_1000,
            bucket_10000,
        });
    }
    docs
}

fn build_filtered_query_set(
    label: &'static str,
    filter: Value,
    docs: &[BenchDoc],
    predicate: impl Fn(&BenchDoc) -> bool,
    num_queries: usize,
    rng: &mut XorShift64,
) -> FilteredQuerySet {
    let matching: Vec<(String, Vec<f32>)> = docs
        .iter()
        .filter(|d| predicate(d))
        .map(|d| (d.key.clone(), d.vector.clone()))
        .collect();
    let matching_docs = matching.len();
    let mut queries = Vec::with_capacity(num_queries);
    let anchor_pool: Vec<&Vec<f32>> = if matching.is_empty() {
        docs.iter().map(|d| &d.vector).collect()
    } else {
        matching.iter().map(|(_, v)| v).collect()
    };
    let stride = (anchor_pool.len() / num_queries.max(1)).max(1);
    for q in 0..num_queries {
        let mut qvec = anchor_pool[(q * stride) % anchor_pool.len()].clone();
        for slot in &mut qvec {
            *slot += rng.next_signed_f32() * 0.015;
        }
        normalize_l2(&mut qvec);
        let gt = if matching.is_empty() {
            Vec::new()
        } else {
            brute_force_top_k(&matching, &qvec, 10)
        };
        queries.push(QueryCase {
            vector: qvec,
            ground_truth_top10: gt,
        });
    }
    FilteredQuerySet {
        label,
        filter,
        queries,
        matching_docs,
    }
}

fn build_flat_distance_filtered_query_set(
    label: &'static str,
    filter: Value,
    docs: &[BenchDoc],
    predicate: impl Fn(&BenchDoc) -> bool,
    dimension: usize,
    num_queries: usize,
    rng: &mut XorShift64,
) -> FilteredQuerySet {
    let matching: Vec<(String, Vec<f32>)> = docs
        .iter()
        .filter(|d| predicate(d))
        .map(|d| (d.key.clone(), d.vector.clone()))
        .collect();
    let matching_docs = matching.len();
    let mut queries = Vec::with_capacity(num_queries);
    for _ in 0..num_queries {
        let mut qvec = Vec::with_capacity(dimension);
        for _ in 0..dimension {
            qvec.push(rng.next_signed_f32());
        }
        normalize_l2(&mut qvec);
        let gt = if matching.is_empty() {
            Vec::new()
        } else {
            brute_force_top_k(&matching, &qvec, 10)
        };
        queries.push(QueryCase {
            vector: qvec,
            ground_truth_top10: gt,
        });
    }
    FilteredQuerySet {
        label,
        filter,
        queries,
        matching_docs,
    }
}

async fn seed_bench_corpus(
    cfg: &BenchSeedConfig,
    include_metadata: bool,
    num_queries: usize,
) -> BenchCorpus {
    seed_bench_corpus_with_bucket_mode(cfg, include_metadata, num_queries, false).await
}

async fn seed_bench_corpus_with_bucket_mode(
    cfg: &BenchSeedConfig,
    include_metadata: bool,
    num_queries: usize,
    binary_sparse_buckets: bool,
) -> BenchCorpus {
    let master_store = Arc::new(InMemory::new());
    let codec = make_test_codec(false);
    let backend: Arc<dyn ObjectStore> = master_store.clone();
    let io_budget = ImmutableIoBudget::with_concurrency(256).unwrap();
    let conditional_budget =
        ConditionalOperationBudget::from_shared_operations(Arc::new(Semaphore::new(512)));

    let metadata = Arc::new(
        ObjectMetadata::new(backend.clone(), COORD_NS, Some(codec.clone()))
            .unwrap()
            .with_shared_conditional_budget(&conditional_budget)
            .with_production_defaults()
            .with_collapsed_direct_wal(true)
            .with_shared_immutable_io_budget(&io_budget),
    );
    let catalog = Arc::new(
        ObjectCatalog::new(
            backend.clone(),
            COORD_NS,
            Some(codec.clone()),
            metadata.clone(),
        )
        .unwrap(),
    );
    let blobs = Arc::new(
        ObjectStoreBlob::with_limits(backend.clone(), 256, Duration::from_secs(30))
            .unwrap()
            .with_shared_io_budget(&io_budget)
            .with_encryption(codec.clone())
            .with_conditional_blobs(),
    );
    let setup_engine = Arc::new(
        Engine::with_limits(
            metadata.clone(),
            blobs.clone(),
            EngineLimits {
                operations: 512,
                cpu_tasks: 16,
                background_operations: 8,
            },
        )
        .unwrap()
        .with_vector_only_checkpoints(true)
        .with_checkpoint_cache_policy(128 * 1024 * 1024, true)
        .with_shared_checkpoint_loads(true),
    );
    let setup_api = Arc::new(
        Api::new(setup_engine, catalog, make_api_config("e2e-profile-seeder"))
            .unwrap()
            .with_operation_limit(256),
    );
    let setup_native = NativeApi::new(setup_api);
    let principal = Principal::local(TENANT.into()).unwrap();
    let ns = NamespaceRef {
        namespace: NAMESPACE.into(),
        index: DEFAULT_INDEX_NAME.into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: cfg.dimension,
        metric: Metric::Cosine,
    };

    let record = setup_native
        .create_namespace_with_options(
            &principal,
            &ns,
            &schema,
            Vec::new(),
            Some(cfg.shard_count),
            ShardRouting::HashTag,
        )
        .await
        .unwrap();
    assert_eq!(record.effective_shards().len(), cfg.shard_count);

    let hier_opts = HierarchicalTrainingOptions {
        target_posting_bytes: cfg.target_posting_bytes,
        l0_clusters: cfg.l0_clusters,
        l1_per_l0: cfg.l1_per_l0,
        samples_per_centroid: cfg.samples_per_centroid,
        seed: cfg.seed,
        colocated_max_bytes: cfg.colocated_max_bytes,
        ..HierarchicalTrainingOptions::default()
    };
    let bulk_cfg = BulkLoadConfig {
        encoding: cfg.encoding,
        placement: BulkPlacement::ClusterAffinity,
        local_rerank: true,
        columnar_rerank: cfg.columnar_rerank,
        seed: cfg.seed,
        writer_owner: "e2e-profile-seeder".into(),
        hierarchical_options: hier_opts,
        ..BulkLoadConfig::default()
    };

    let mut filtered_sets = Vec::new();
    let mut unfiltered_queries = Vec::new();
    let mut synthetic_docs = Vec::new();
    let mut rng = XorShift64(cfg.seed ^ 0x2026_1214);

    if include_metadata {
        let docs = generate_clustered_bench_docs(
            cfg.shard_count,
            cfg.dimension,
            cfg.total_vectors,
            cfg.seed,
            binary_sparse_buckets,
        );
        synthetic_docs.reserve(docs.len());
        let jsonl_file = tempfile::NamedTempFile::new().unwrap();
        {
            let mut writer = std::io::BufWriter::new(jsonl_file.as_file());
            for doc in &docs {
                let metadata = json!({
                    "bucket_10": doc.bucket_10,
                    "bucket_100": doc.bucket_100,
                    "bucket_100_clustered": doc.bucket_100_clustered,
                    "bucket_1000": doc.bucket_1000,
                    "bucket_10000": doc.bucket_10000,
                });
                let row = json!({
                    "key": doc.key,
                    "vector": doc.vector,
                    "metadata": &metadata,
                });
                serde_json::to_writer(&mut writer, &row).unwrap();
                writer.write_all(b"\n").unwrap();
                synthetic_docs.push(BenchSyntheticDoc {
                    key: doc.key.clone(),
                    vector: doc.vector.clone(),
                    metadata,
                });
            }
            writer.flush().unwrap();
        }
        let bulk_report = bulk_load_shards(
            blobs.as_ref(),
            metadata.as_ref(),
            &record,
            0,
            cfg.shard_count as u16,
            &BulkInputSource::Jsonl {
                path: jsonl_file.path().to_path_buf(),
                max_records: None,
            },
            &bulk_cfg,
            Arc::new(Semaphore::new(cfg.shard_concurrency)),
            Arc::new(Metrics::default()),
        )
        .await
        .unwrap();
        assert_eq!(bulk_report.total_records_loaded, cfg.total_vectors as u64);

        filtered_sets.push(build_filtered_query_set(
            "100% broad",
            json!({ "bucket_10": { "$gte": 0 } }),
            &docs,
            |_| true,
            num_queries,
            &mut rng,
        ));
        filtered_sets.push(build_filtered_query_set(
            "10%",
            json!({ "bucket_10": 0 }),
            &docs,
            |d| d.bucket_10 == 0,
            num_queries,
            &mut rng,
        ));
        filtered_sets.push(build_filtered_query_set(
            "1% scattered",
            json!({ "bucket_100": 0 }),
            &docs,
            |d| d.bucket_100 == 0,
            num_queries,
            &mut rng,
        ));
        filtered_sets.push(build_filtered_query_set(
            "1% clustered",
            json!({ "bucket_100_clustered": 0 }),
            &docs,
            |d| d.bucket_100_clustered == 0,
            num_queries,
            &mut rng,
        ));
        filtered_sets.push(build_filtered_query_set(
            "0.1%",
            json!({ "bucket_1000": 0 }),
            &docs,
            |d| d.bucket_1000 == 0,
            num_queries,
            &mut rng,
        ));
        filtered_sets.push(build_filtered_query_set(
            "0.01%",
            json!({ "bucket_10000": 0 }),
            &docs,
            |d| d.bucket_10000 == 0,
            num_queries,
            &mut rng,
        ));
        filtered_sets.push(build_filtered_query_set(
            "0%",
            json!({ "bucket_1000": -1 }),
            &docs,
            |_| false,
            num_queries,
            &mut rng,
        ));
        filtered_sets.push(build_flat_distance_filtered_query_set(
            "1% flat-dist",
            json!({ "bucket_100": 0 }),
            &docs,
            |d| d.bucket_100 == 0,
            cfg.dimension,
            num_queries,
            &mut rng,
        ));
    } else {
        let bulk_report = bulk_load_shards(
            blobs.as_ref(),
            metadata.as_ref(),
            &record,
            0,
            cfg.shard_count as u16,
            &BulkInputSource::Synthetic {
                count: cfg.total_vectors,
            },
            &bulk_cfg,
            Arc::new(Semaphore::new(cfg.shard_concurrency)),
            Arc::new(Metrics::default()),
        )
        .await
        .unwrap();
        assert_eq!(bulk_report.total_records_loaded, cfg.total_vectors as u64);

        let base_per_shard = cfg.total_vectors / cfg.shard_count;
        let extra = cfg.total_vectors % cfg.shard_count;
        let mut all_keys = Vec::with_capacity(cfg.total_vectors);
        for shard in 0..cfg.shard_count {
            let local_count = base_per_shard + usize::from(shard < extra);
            for local_i in 0..local_count {
                all_keys.push(format!("s{shard}__bulk-{:016x}-{local_i:012}", cfg.seed));
            }
        }
        let mut corpus_vecs: Vec<(String, Vec<f32>)> = Vec::with_capacity(cfg.total_vectors);
        for chunk in all_keys.chunks(64) {
            let docs = setup_native
                .get(
                    &principal,
                    NativeGetRequest {
                        namespace: ns.clone(),
                        keys: chunk.to_vec(),
                        include_vector: true,
                        include_metadata: false,
                        include_text: false,
                    },
                )
                .await
                .unwrap();
            for doc in docs {
                corpus_vecs.push((doc.key, doc.vector));
            }
        }
        assert_eq!(corpus_vecs.len(), cfg.total_vectors);

        let stride = (corpus_vecs.len() / num_queries.max(1)).max(1);
        for q in 0..num_queries {
            let mut qvec = corpus_vecs[(q * stride) % corpus_vecs.len()].1.clone();
            for slot in &mut qvec {
                *slot += rng.next_signed_f32() * 0.015;
            }
            normalize_l2(&mut qvec);
            let gt = brute_force_top_k(&corpus_vecs, &qvec, 10);
            unfiltered_queries.push(QueryCase {
                vector: qvec,
                ground_truth_top10: gt,
            });
        }
    }

    let tree_head = build_and_publish_global_read_tree(
        blobs.as_ref(),
        metadata.as_ref(),
        principal.tenant(),
        &record.id.index,
        &record.schema,
        record.effective_shards(),
        cfg.global_tree_groups,
        cfg.global_tree_multi_assign,
    )
    .await
    .unwrap();
    assert_eq!(tree_head.shard_count, cfg.shard_count);

    BenchCorpus {
        master_store,
        codec,
        record,
        unfiltered_queries,
        filtered_sets,
        synthetic_docs,
    }
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Default)]
struct SnapshotCacheStatsSnapshot {
    budget_bytes: usize,
    total_bytes: usize,
    compact_candidates_bytes: usize,
    compact_rerank_bytes: usize,
    hierarchical_l1_bytes: usize,
    centroid_directories_bytes: usize,
    packed_manifests_bytes: usize,
    filtered_pages_bytes: usize,
    columnar_rerank_bytes: usize,
    delta_overlays_bytes: usize,
    other_bytes: usize,
}

impl SnapshotCacheStatsSnapshot {
    fn headroom_pct(self) -> f64 {
        if self.budget_bytes == 0 {
            return 0.0;
        }
        self.budget_bytes.saturating_sub(self.total_bytes) as f64 * 100.0 / self.budget_bytes as f64
    }
}

fn parse_prometheus_cache_bytes(text: &str, label: &str) -> Result<usize, String> {
    let prefix = format!("s3search_snapshot_cache_bytes{{cache=\"{label}\"}} ");
    let raw = text
        .lines()
        .find_map(|line| line.strip_prefix(&prefix))
        .ok_or_else(|| format!("missing Prometheus series for cache={label:?}"))?;
    raw.trim().parse::<usize>().map_err(|err| {
        format!("failed to parse Prometheus value for cache={label:?} ({raw:?}): {err}")
    })
}

#[test]
fn prometheus_cache_bytes_parser_rejects_fractional_overflow_and_missing() {
    assert_eq!(
        parse_prometheus_cache_bytes(
            "s3search_snapshot_cache_bytes{cache=\"total\"} 0\n",
            "total"
        )
        .unwrap(),
        0
    );
    assert_eq!(
        parse_prometheus_cache_bytes(
            "s3search_snapshot_cache_bytes{cache=\"total\"} 123456789\n",
            "total"
        )
        .unwrap(),
        123_456_789
    );
    for bad in ["1.5", "-1", "18446744073709551616", "NaN"] {
        let text = format!("s3search_snapshot_cache_bytes{{cache=\"total\"}} {bad}\n");
        assert!(
            parse_prometheus_cache_bytes(&text, "total").is_err(),
            "expected parse_prometheus_cache_bytes to reject {bad:?}"
        );
    }
    assert!(
        parse_prometheus_cache_bytes(
            "s3search_snapshot_cache_bytes{cache=\"budget\"} 10\n",
            "total"
        )
        .is_err(),
        "expected parse_prometheus_cache_bytes to reject missing series"
    );
}

#[derive(Clone)]
struct DelayedShardReplayConfig {
    shard_token: String,
    delay: Duration,
    enabled: Arc<AtomicBool>,
    primary_only_stall: bool,
    delayed_primary_count: Arc<AtomicUsize>,
    bypassed_dup_count: Arc<AtomicUsize>,
}

impl DelayedShardReplayConfig {
    fn new(
        shard_token: String,
        delay: Duration,
        enabled: Arc<AtomicBool>,
        primary_only_stall: bool,
    ) -> Self {
        Self {
            shard_token,
            delay,
            enabled,
            primary_only_stall,
            delayed_primary_count: Arc::new(AtomicUsize::new(0)),
            bypassed_dup_count: Arc::new(AtomicUsize::new(0)),
        }
    }
}

type StallOpKey = (String, Option<Vec<(u64, u64)>>);

struct StallOpGuard<'a> {
    stalls: &'a std::sync::Mutex<BTreeMap<StallOpKey, usize>>,
    key: StallOpKey,
}

impl Drop for StallOpGuard<'_> {
    fn drop(&mut self) {
        let mut guard = self.stalls.lock().unwrap();
        if let Some(cnt) = guard.get_mut(&self.key) {
            if *cnt <= 1 {
                guard.remove(&self.key);
            } else {
                *cnt -= 1;
            }
        }
    }
}

struct DelayedShardStore {
    inner: Arc<dyn ObjectStore>,
    cfg: DelayedShardReplayConfig,
    active_stalls: Arc<std::sync::Mutex<BTreeMap<StallOpKey, usize>>>,
}

impl DelayedShardStore {
    async fn maybe_delay(&self, location: &Path, ranges: Option<&[Range<u64>]>) {
        if self.cfg.enabled.load(Ordering::Relaxed)
            && location.as_ref().contains(&self.cfg.shard_token)
            && location.as_ref().contains("l1-rerank")
        {
            if !self.cfg.primary_only_stall {
                self.cfg
                    .delayed_primary_count
                    .fetch_add(1, Ordering::Relaxed);
                tokio::time::sleep(self.cfg.delay).await;
                return;
            }
            let op_key: StallOpKey = (
                location.to_string(),
                ranges.map(|rs| rs.iter().map(|r| (r.start, r.end)).collect()),
            );
            let is_primary = {
                let mut stalls = self.active_stalls.lock().unwrap();
                let entry = stalls.entry(op_key.clone()).or_insert(0);
                if *entry == 0 {
                    *entry = 1;
                    true
                } else {
                    false
                }
            };
            if is_primary {
                let _guard = StallOpGuard {
                    stalls: &self.active_stalls,
                    key: op_key,
                };
                self.cfg
                    .delayed_primary_count
                    .fetch_add(1, Ordering::Relaxed);
                tokio::time::sleep(self.cfg.delay).await;
            } else {
                self.cfg.bypassed_dup_count.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

impl fmt::Display for DelayedShardStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "DelayedShardStore({})", self.cfg.shard_token)
    }
}

impl fmt::Debug for DelayedShardStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "DelayedShardStore({})", self.cfg.shard_token)
    }
}

#[async_trait]
impl ObjectStore for DelayedShardStore {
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
        if !options.head {
            let single = options.range.as_ref().and_then(|r| match r {
                object_store::GetRange::Bounded(range) => Some([range.clone()]),
                _ => None,
            });
            self.maybe_delay(location, single.as_ref().map(|r| r.as_slice()))
                .await;
        }
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        self.maybe_delay(location, Some(ranges)).await;
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        opts: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, opts).await
    }
}

struct ReplayClusterOptions {
    engine_operations: usize,
    bounded_wave_overlap: bool,
    filtered_plan_override: Option<FilteredPlanOverride>,
    delayed_shard: Option<DelayedShardReplayConfig>,
    straggler_hedge: Option<s3search::engine::StragglerHedgeConfig>,
}

impl Default for ReplayClusterOptions {
    fn default() -> Self {
        Self {
            engine_operations: 1_024,
            bounded_wave_overlap: true,
            filtered_plan_override: None,
            delayed_shard: None,
            straggler_hedge: None,
        }
    }
}

struct BenchCluster {
    server: NativeApiServer,
    api: Arc<Api>,
    addr: SocketAddr,
    telemetry: Arc<SpacesTelemetry>,
    batch_telemetry: Arc<BatchTelemetry>,
    metrics: Arc<Metrics>,
}

impl BenchCluster {
    async fn start(
        corpus: &BenchCorpus,
        spaces_cfg: CalibratedSpacesConfig,
        opts: &ServingOptions,
        batch_boundary: usize,
    ) -> Self {
        Self::start_with_cutoff(corpus, spaces_cfg, opts, batch_boundary, true).await
    }

    async fn start_with_cutoff(
        corpus: &BenchCorpus,
        spaces_cfg: CalibratedSpacesConfig,
        opts: &ServingOptions,
        batch_boundary: usize,
        global_approx_cutoff_enabled: bool,
    ) -> Self {
        Self::start_inner(
            corpus,
            spaces_cfg,
            opts,
            batch_boundary,
            global_approx_cutoff_enabled,
            None,
            Arc::new(Metrics::default()),
            "e2e-profile-reader",
            ReplayClusterOptions::default(),
        )
        .await
    }

    async fn start_with_filtered_route_and_metrics(
        corpus: &BenchCorpus,
        spaces_cfg: CalibratedSpacesConfig,
        opts: &ServingOptions,
        batch_boundary: usize,
        filtered_query_route: FilteredQueryRoute,
        metrics: Arc<Metrics>,
    ) -> Self {
        Self::start_inner(
            corpus,
            spaces_cfg,
            opts,
            batch_boundary,
            true,
            Some(filtered_query_route),
            metrics,
            "e2e-profile-reader",
            ReplayClusterOptions::default(),
        )
        .await
    }

    async fn start_with_filtered_route_metrics_and_writer(
        corpus: &BenchCorpus,
        spaces_cfg: CalibratedSpacesConfig,
        opts: &ServingOptions,
        batch_boundary: usize,
        filtered_query_route: FilteredQueryRoute,
        metrics: Arc<Metrics>,
        writer_owner: &str,
    ) -> Self {
        Self::start_inner(
            corpus,
            spaces_cfg,
            opts,
            batch_boundary,
            true,
            Some(filtered_query_route),
            metrics,
            writer_owner,
            ReplayClusterOptions::default(),
        )
        .await
    }

    async fn start_with_replay(
        corpus: &BenchCorpus,
        spaces_cfg: CalibratedSpacesConfig,
        opts: &ServingOptions,
        batch_boundary: usize,
        filtered_query_route: Option<FilteredQueryRoute>,
        metrics: Arc<Metrics>,
        replay: ReplayClusterOptions,
    ) -> Self {
        Self::start_inner(
            corpus,
            spaces_cfg,
            opts,
            batch_boundary,
            true,
            filtered_query_route,
            metrics,
            "e2e-profile-reader",
            replay,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn start_inner(
        corpus: &BenchCorpus,
        spaces_cfg: CalibratedSpacesConfig,
        opts: &ServingOptions,
        batch_boundary: usize,
        global_approx_cutoff_enabled: bool,
        filtered_query_route: Option<FilteredQueryRoute>,
        metrics: Arc<Metrics>,
        writer_owner: &str,
        replay: ReplayClusterOptions,
    ) -> Self {
        let (striped, telemetry) =
            CalibratedSpacesStore::build_striped_from_master(&corpus.master_store, spaces_cfg)
                .await;
        let shard_ordinals: BTreeMap<String, usize> = corpus
            .record
            .effective_shards()
            .iter()
            .enumerate()
            .map(|(ord, id)| (id.index.clone(), ord))
            .collect();
        let batch_telemetry = Arc::new(BatchTelemetry::new());
        let counting_backend: Arc<dyn ObjectStore> = Arc::new(BatchCountingStore {
            inner: striped,
            shard_ordinals: Arc::new(shard_ordinals),
            batch_boundary,
            telemetry: Arc::clone(&batch_telemetry),
        });
        let backend: Arc<dyn ObjectStore> = if let Some(cfg) = replay.delayed_shard {
            Arc::new(DelayedShardStore {
                inner: counting_backend,
                cfg,
                active_stalls: Arc::new(std::sync::Mutex::new(BTreeMap::new())),
            })
        } else {
            counting_backend
        };
        let codec = if opts.dek_cache {
            make_test_codec(true)
        } else {
            Arc::clone(&corpus.codec)
        };
        let io_budget = ImmutableIoBudget::with_concurrency(256).unwrap();
        let conditional_budget =
            ConditionalOperationBudget::from_shared_operations(Arc::new(Semaphore::new(512)));

        let metadata = Arc::new(
            ObjectMetadata::new(backend.clone(), COORD_NS, Some(codec.clone()))
                .unwrap()
                .with_shared_conditional_budget(&conditional_budget)
                .with_production_defaults()
                .with_collapsed_direct_wal(true)
                .with_shared_immutable_io_budget(&io_budget),
        );
        let catalog = Arc::new(
            ObjectCatalog::new(
                backend.clone(),
                COORD_NS,
                Some(codec.clone()),
                metadata.clone(),
            )
            .unwrap(),
        );
        let blobs = Arc::new(
            ObjectStoreBlob::with_limits(backend.clone(), 256, Duration::from_secs(30))
                .unwrap()
                .with_shared_io_budget(&io_budget)
                .with_encryption(codec)
                .with_conditional_blobs(),
        );
        let mut engine = Engine::with_limits_and_metrics(
            metadata,
            blobs,
            EngineLimits {
                operations: replay.engine_operations.max(8),
                cpu_tasks: opts.cpu_tasks,
                background_operations: 8,
            },
            Arc::clone(&metrics),
        )
        .unwrap()
        .with_vector_only_checkpoints(true)
        .with_checkpoint_cache_policy(opts.cache_bytes, opts.cache_packed_pages)
        .with_shared_checkpoint_loads(opts.cache_packed_pages)
        .with_centroid_probes(opts.centroid_probes)
        .with_hierarchical_l0_probes(opts.l0_probes)
        .unwrap()
        .with_compact_rerank(opts.compact_rerank)
        .with_centroid_scoring_cpu_wait(Duration::from_secs(5))
        .unwrap()
        .with_protected_posting_cpu_wait(Duration::from_secs(5))
        .unwrap()
        .with_protected_ann_reads(opts.protected_ann_reads)
        .with_global_approx_cutoff_enabled(global_approx_cutoff_enabled)
        .with_bounded_wave_overlap(replay.bounded_wave_overlap)
        .with_filtered_plan_override(replay.filtered_plan_override);
        if let Some(hedge_cfg) = replay.straggler_hedge {
            engine = engine.with_straggler_hedge_config(hedge_cfg);
        }
        if let Some(route) = filtered_query_route {
            engine = engine.with_filtered_query_route(route);
        }
        let engine = Arc::new(engine);
        let api = Arc::new(
            Api::new(Arc::clone(&engine), catalog, make_api_config(writer_owner))
                .unwrap()
                .with_operation_limit(1_024)
                .with_global_tree_shard_probes(opts.global_tree_probes),
        );
        let verifier = Arc::new(
            SigV4Verifier::new(
                REGION.into(),
                vec![LocalCredential {
                    access_key: ACCESS_KEY.into(),
                    secret_key: SECRET_KEY_SIGV4.into(),
                    tenant: TENANT.into(),
                }],
            )
            .unwrap()
            .with_bearer_credentials(vec![BearerCredential::new(
                "e2e-profiler".into(),
                BEARER_TOKEN.into(),
                TENANT.into(),
            )])
            .unwrap(),
        );
        let server = NativeApiServer::bind(
            "127.0.0.1:0".parse().unwrap(),
            true,
            Arc::clone(&api),
            verifier,
        )
        .await
        .unwrap();
        let addr = server.local_addr();
        Self {
            server,
            api,
            addr,
            telemetry,
            batch_telemetry,
            metrics,
        }
    }

    async fn snapshot_cache_stats(&self) -> SnapshotCacheStatsSnapshot {
        let exporter =
            MetricsServer::bind("127.0.0.1:0".parse().unwrap(), Arc::clone(&self.metrics))
                .await
                .unwrap();
        let resp = build_http1_client(1)
            .get(format!("http://{}/metrics", exporter.local_addr()))
            .send()
            .await
            .unwrap();
        if !resp.status().is_success() {
            let status = resp.status();
            exporter.shutdown().await.unwrap();
            panic!("metrics scrape failed with HTTP {status}");
        }
        assert!(resp.status().is_success());
        let text = resp.text().await.unwrap();
        exporter.shutdown().await.unwrap();
        SnapshotCacheStatsSnapshot {
            budget_bytes: parse_prometheus_cache_bytes(&text, "budget").unwrap(),
            total_bytes: parse_prometheus_cache_bytes(&text, "total").unwrap(),
            compact_candidates_bytes: parse_prometheus_cache_bytes(&text, "compact_candidates")
                .unwrap(),
            compact_rerank_bytes: parse_prometheus_cache_bytes(&text, "compact_rerank").unwrap(),
            hierarchical_l1_bytes: parse_prometheus_cache_bytes(&text, "hierarchical_l1").unwrap(),
            centroid_directories_bytes: parse_prometheus_cache_bytes(&text, "centroid_directories")
                .unwrap(),
            packed_manifests_bytes: parse_prometheus_cache_bytes(&text, "packed_manifests")
                .unwrap(),
            filtered_pages_bytes: parse_prometheus_cache_bytes(&text, "filtered_pages").unwrap(),
            columnar_rerank_bytes: parse_prometheus_cache_bytes(&text, "columnar_rerank").unwrap(),
            delta_overlays_bytes: parse_prometheus_cache_bytes(&text, "delta_overlays").unwrap(),
            other_bytes: parse_prometheus_cache_bytes(&text, "other").unwrap(),
        }
    }

    async fn warm_directory_and_tree(&self, queries: &[QueryCase], consistency: ReadConsistency) {
        let (res, _) =
            run_http1_bench_queries(self, queries, None, consistency, 1, queries.len(), false)
                .await;
        assert_eq!(res.ok_count, queries.len(), "warmup ok_count");
        assert_eq!(
            res.status_429_count + res.status_503_count + res.other_err_count,
            0,
            "warmup errors"
        );
        self.telemetry.reset();
        self.batch_telemetry.reset();
    }

    async fn shutdown(self) {
        self.server.shutdown().await.unwrap();
    }

    async fn prometheus_text(&self) -> String {
        let exporter =
            MetricsServer::bind("127.0.0.1:0".parse().unwrap(), Arc::clone(&self.metrics))
                .await
                .unwrap();
        let resp = build_http1_client(1)
            .get(format!("http://{}/metrics", exporter.local_addr()))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status().as_u16(), 200);
        let text = resp.text().await.unwrap();
        exporter.shutdown().await.unwrap();
        text
    }
}

fn build_filtered_query_payload_with_options(
    vector: &[f32],
    top_k: usize,
    consistency: ReadConsistency,
    include_metadata: bool,
    filter: Option<&Value>,
) -> Bytes {
    let mut body = match consistency {
        ReadConsistency::Strong => json!({
            "mode": "vector",
            "vector": vector,
            "top_k": top_k,
            "consistency": "strong",
            "include_metadata": include_metadata,
            "include_vector": false
        }),
        ReadConsistency::Eventual { max_staleness_ms } => json!({
            "mode": "vector",
            "vector": vector,
            "top_k": top_k,
            "consistency": "eventual",
            "max_staleness_ms": max_staleness_ms,
            "include_metadata": include_metadata,
            "include_vector": false
        }),
    };
    if let Some(f) = filter {
        body.as_object_mut()
            .unwrap()
            .insert("filter".to_owned(), f.clone());
    }
    Bytes::from(serde_json::to_vec(&body).unwrap())
}

fn build_filtered_query_payload(
    vector: &[f32],
    top_k: usize,
    consistency: ReadConsistency,
    filter: Option<&Value>,
) -> Bytes {
    build_filtered_query_payload_with_options(vector, top_k, consistency, false, filter)
}

struct Http1LoadOptions<'a> {
    filter: Option<&'a Value>,
    consistency: ReadConsistency,
    top_k: usize,
    include_metadata: bool,
    concurrency: usize,
    iters_per_worker: usize,
    total_requests: Option<usize>,
    synchronized_per_iter: bool,
    strip_shard_prefix: bool,
    require_exact_top_k: bool,
}

impl Default for Http1LoadOptions<'_> {
    fn default() -> Self {
        Self {
            filter: None,
            consistency: ReadConsistency::Eventual {
                max_staleness_ms: 30_000,
            },
            top_k: 10,
            include_metadata: false,
            concurrency: 1,
            iters_per_worker: 1,
            total_requests: None,
            synchronized_per_iter: false,
            strip_shard_prefix: true,
            require_exact_top_k: false,
        }
    }
}

type HitWithMeta = (String, Option<Value>);

struct Http1DetailedResult {
    result: QueryLoadResult,
    batch: BatchTelemetrySnapshot,
    per_query_recall: Vec<f64>,
    hits: Vec<Vec<HitWithMeta>>,
}

fn parse_prom_metric_value(text: &str, metric_and_labels: &str) -> f64 {
    let prefix = format!("{metric_and_labels} ");
    match text.lines().find_map(|line| line.strip_prefix(&prefix)) {
        Some(raw) => raw.trim().parse::<f64>().unwrap_or_else(|e| {
            panic!("malformed prometheus metric {metric_and_labels}: {raw:?} ({e})")
        }),
        None => 0.0,
    }
}

fn require_prom_metric_value(text: &str, metric_and_labels: &str) -> f64 {
    let prefix = format!("{metric_and_labels} ");
    let raw = text
        .lines()
        .find_map(|line| line.strip_prefix(&prefix))
        .unwrap_or_else(|| panic!("missing expected prometheus series {metric_and_labels}"));
    raw.trim().parse::<f64>().unwrap_or_else(|e| {
        panic!("malformed prometheus metric {metric_and_labels}: {raw:?} ({e})")
    })
}

fn prom_delta(before: &str, after: &str, metric_and_labels: &str) -> f64 {
    let before_val = require_prom_metric_value(before, metric_and_labels);
    let after_val = require_prom_metric_value(after, metric_and_labels);
    assert!(
        after_val >= before_val,
        "prometheus counter {metric_and_labels} decreased: {before_val} -> {after_val}"
    );
    after_val - before_val
}

fn parse_validated_hit_list(
    resp_bytes: &[u8],
    include_metadata: bool,
    expected_top_k: Option<usize>,
    strip_shard_prefix: bool,
) -> (Vec<String>, Vec<HitWithMeta>) {
    let parsed: Value = serde_json::from_slice(resp_bytes).unwrap();
    let arr = parsed["hits"].as_array().expect("response hits array");
    if let Some(top_k) = expected_top_k {
        assert_eq!(arr.len(), top_k, "expected {top_k} hits");
    }
    let mut recall_keys = Vec::with_capacity(arr.len());
    let mut hit_details = Vec::with_capacity(arr.len());
    let mut unique_raw_keys = BTreeSet::new();
    let mut unique_norm_keys = BTreeSet::new();
    for item in arr {
        let raw_key = item["key"].as_str().expect("each hit must have string key");
        assert!(!raw_key.is_empty(), "hit key must be non-empty");
        assert!(
            unique_raw_keys.insert(raw_key.to_owned()),
            "duplicate raw hit key in single response: {raw_key}"
        );
        let meta = if include_metadata {
            let meta_val = item["metadata"].clone();
            assert!(
                meta_val.is_object(),
                "expected metadata object on hit {raw_key}"
            );
            Some(meta_val)
        } else {
            None
        };
        if strip_shard_prefix {
            let norm_key = normalize_doc_key(raw_key).to_owned();
            assert!(
                unique_norm_keys.insert(norm_key.clone()),
                "duplicate normalized hit key in single response: {norm_key}"
            );
            recall_keys.push(norm_key);
        } else {
            recall_keys.push(raw_key.to_owned());
        }
        hit_details.push((raw_key.to_owned(), meta));
    }
    (recall_keys, hit_details)
}

fn expected_doc_metadata_map(corpus: &BenchCorpus) -> BTreeMap<String, Value> {
    corpus
        .synthetic_docs
        .iter()
        .map(|doc| (normalize_doc_key(&doc.key).to_owned(), doc.metadata.clone()))
        .collect()
}

fn assert_hits_metadata_parity(
    hits: &[HitWithMeta],
    baseline: &[HitWithMeta],
    seeded_meta: &BTreeMap<String, Value>,
    label: &str,
) {
    assert_eq!(hits.len(), baseline.len(), "{label}: hit count mismatch");
    for (idx, ((key, meta), (base_key, base_meta))) in hits.iter().zip(baseline.iter()).enumerate()
    {
        assert_eq!(key, base_key, "{label}: hit {idx} raw key mismatch");
        assert_eq!(
            meta, base_meta,
            "{label}: hit {idx} metadata baseline mismatch"
        );
        if let Some(returned_meta) = meta {
            let norm_key = normalize_doc_key(key);
            let expected = seeded_meta.get(norm_key).unwrap_or_else(|| {
                panic!("{label}: missing seeded metadata for key {key} ({norm_key})")
            });
            assert_eq!(
                returned_meta, expected,
                "{label}: hit {idx} ({key}) metadata mismatch against seeded corpus"
            );
        }
    }
}

fn assert_seeded_metadata_matches(
    hits: &[HitWithMeta],
    seeded_meta: &BTreeMap<String, Value>,
    label: &str,
) {
    for (idx, (key, meta)) in hits.iter().enumerate() {
        let returned_meta = meta
            .as_ref()
            .unwrap_or_else(|| panic!("{label}: missing metadata on hit {idx} ({key})"));
        let norm_key = normalize_doc_key(key);
        let expected = seeded_meta.get(norm_key).unwrap_or_else(|| {
            panic!("{label}: missing seeded metadata for key {key} ({norm_key})")
        });
        assert_eq!(
            returned_meta, expected,
            "{label}: hit {idx} ({key}) metadata mismatch against seeded corpus"
        );
    }
}

async fn collect_shard0_top1_queries(
    corpus: &BenchCorpus,
    spaces_cfg: CalibratedSpacesConfig,
    opts: &ServingOptions,
    count: usize,
) -> (String, Vec<QueryCase>, Vec<String>) {
    let shards = corpus.record.effective_shards();
    let late_shard_token = shards[0].index.clone();
    let setup_cluster = BenchCluster::start(corpus, spaces_cfg, opts, 8).await;
    let principal = Principal::local(TENANT.into()).unwrap();
    let synthetic_gt_docs: Vec<(String, Vec<f32>)> = corpus
        .synthetic_docs
        .iter()
        .map(|d| (d.key.clone(), d.vector.clone()))
        .collect();
    let mut best_queries = Vec::with_capacity(count);
    let mut best_expected_keys = Vec::with_capacity(count);
    for doc in &corpus.synthetic_docs {
        if best_queries.len() == count {
            break;
        }
        let probe_body = serde_json::to_vec(&json!({
            "vectorBucketName": NAMESPACE,
            "indexName": DEFAULT_INDEX_NAME,
            "queryVector": { "float32": doc.vector },
            "topK": 1,
            "returnDistance": true,
            "returnMetadata": false
        }))
        .unwrap();
        let probe_resp = setup_cluster
            .api
            .dispatch(&principal, "QueryVectors", &probe_body)
            .await;
        assert_eq!(probe_resp.status, 200);
        let raw_key = probe_resp.body["vectors"][0]["key"].as_str().unwrap();
        if raw_key.starts_with("s0__") {
            let norm_key = normalize_doc_key(raw_key).to_owned();
            let gt = brute_force_top_k(&synthetic_gt_docs, &doc.vector, 10);
            best_queries.push(QueryCase {
                vector: doc.vector.clone(),
                ground_truth_top10: gt,
            });
            best_expected_keys.push(norm_key);
        }
    }
    assert_eq!(
        best_queries.len(),
        count,
        "expected {count} documents routed to shard 0"
    );
    setup_cluster.shutdown().await;
    (late_shard_token, best_queries, best_expected_keys)
}

async fn run_http1_load_with_details(
    cluster: &BenchCluster,
    queries: &[QueryCase],
    opts: &Http1LoadOptions<'_>,
) -> Http1DetailedResult {
    let concurrency = opts.concurrency.max(1);
    let payloads: Arc<Vec<(Bytes, Vec<String>)>> = Arc::new(
        queries
            .iter()
            .map(|q| {
                (
                    build_filtered_query_payload_with_options(
                        &q.vector,
                        opts.top_k,
                        opts.consistency,
                        opts.include_metadata,
                        opts.filter,
                    ),
                    q.ground_truth_top10.clone(),
                )
            })
            .collect(),
    );
    let url = Arc::new(format!(
        "http://{}/v1/namespaces/{NAMESPACE}/query",
        cluster.addr
    ));
    let auth_header = Arc::new(format!("Bearer {BEARER_TOKEN}"));
    let client = build_http1_client(concurrency);
    let shared_counter = opts.total_requests.map(|_| Arc::new(AtomicUsize::new(0)));
    let sync_barriers = if opts.synchronized_per_iter && opts.total_requests.is_none() {
        Some(Arc::new(
            (0..opts.iters_per_worker)
                .map(|_| tokio::sync::Barrier::new(concurrency))
                .collect::<Vec<_>>(),
        ))
    } else {
        None
    };

    cluster.telemetry.reset();
    cluster.batch_telemetry.reset();
    let start = Instant::now();

    let top_k = opts.top_k;
    let include_metadata = opts.include_metadata;
    let iters_per_worker = opts.iters_per_worker;
    let total_requests = opts.total_requests;
    let strip_shard_prefix = opts.strip_shard_prefix;
    let expected_top_k = opts.require_exact_top_k.then_some(top_k);

    let mut join_set = tokio::task::JoinSet::new();
    for worker_id in 0..concurrency {
        let client = client.clone();
        let payloads = Arc::clone(&payloads);
        let url = Arc::clone(&url);
        let auth_header = Arc::clone(&auth_header);
        let shared_counter = shared_counter.clone();
        let sync_barriers = sync_barriers.clone();
        join_set.spawn(async move {
            let mut lats = Vec::new();
            let mut hit_lists = Vec::new();
            let mut per_query_recall = Vec::new();
            let mut ok_count = 0usize;
            let mut status_429_count = 0usize;
            let mut status_503_count = 0usize;
            let mut other_err_count = 0usize;
            let mut recall_sum = 0.0_f64;
            let mut recall_samples = 0usize;

            let mut iter = 0usize;
            loop {
                let query_idx =
                    if let (Some(counter), Some(limit)) = (&shared_counter, total_requests) {
                        let idx = counter.fetch_add(1, Ordering::Relaxed);
                        if idx >= limit {
                            break;
                        }
                        idx % payloads.len()
                    } else {
                        if iter >= iters_per_worker {
                            break;
                        }
                        if let Some(barriers) = &sync_barriers {
                            barriers[iter].wait().await;
                        }
                        (worker_id + iter) % payloads.len()
                    };
                iter += 1;

                let (ref body, ref gt) = payloads[query_idx];
                let t0 = Instant::now();
                let resp = client
                    .post(url.as_str())
                    .header("authorization", auth_header.as_str())
                    .header("content-type", "application/json")
                    .body(body.clone())
                    .send()
                    .await
                    .unwrap();
                let status = resp.status().as_u16();
                let resp_bytes = resp.bytes().await.unwrap();
                let elapsed_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
                match status {
                    200 => {
                        ok_count += 1;
                        lats.push(elapsed_us);
                        let (recall_keys, details) = parse_validated_hit_list(
                            &resp_bytes,
                            include_metadata,
                            expected_top_k,
                            strip_shard_prefix,
                        );
                        let q_recall = if gt.is_empty() {
                            assert!(
                                recall_keys.is_empty(),
                                "expected 0 hits for empty filter selectivity, got {recall_keys:?}"
                            );
                            1.0
                        } else {
                            let top10_window = &recall_keys[..recall_keys.len().min(10)];
                            recall_at_k(top10_window, gt)
                        };
                        recall_sum += q_recall;
                        recall_samples += 1;
                        per_query_recall.push(q_recall);
                        hit_lists.push(details);
                    }
                    429 => status_429_count += 1,
                    503 => status_503_count += 1,
                    _ => other_err_count += 1,
                }
            }
            (
                lats,
                hit_lists,
                per_query_recall,
                ok_count,
                status_429_count,
                status_503_count,
                other_err_count,
                recall_sum,
                recall_samples,
            )
        });
    }

    let mut outcomes = Vec::with_capacity(concurrency);
    tokio::time::timeout(Duration::from_secs(120), async {
        while let Some(res) = join_set.join_next().await {
            match res {
                Ok(outcome) => outcomes.push(outcome),
                Err(join_err) => {
                    join_set.abort_all();
                    panic!("run_http1_load_with_details worker failed/panicked: {join_err}");
                }
            }
        }
    })
    .await
    .unwrap_or_else(|_| {
        join_set.abort_all();
        panic!(
            "run_http1_load_with_details timed out after 120s (possible barrier deadlock after worker failure)"
        );
    });
    let elapsed = start.elapsed();
    let telemetry = cluster.telemetry.snapshot();
    let batch = cluster.batch_telemetry.snapshot();

    let mut all_lats = Vec::new();
    let mut all_hits = Vec::new();
    let mut all_recalls = Vec::new();
    let mut ok_count = 0usize;
    let mut status_429_count = 0usize;
    let mut status_503_count = 0usize;
    let mut other_err_count = 0usize;
    let mut recall_sum = 0.0_f64;
    let mut recall_samples = 0usize;
    for outcome in outcomes {
        let (lats, hits, recalls, ok, r429, r503, other, r_sum, r_cnt) = outcome;
        all_lats.extend(lats);
        all_hits.extend(hits);
        all_recalls.extend(recalls);
        ok_count += ok;
        status_429_count += r429;
        status_503_count += r503;
        other_err_count += other;
        recall_sum += r_sum;
        recall_samples += r_cnt;
    }
    let result = QueryLoadResult {
        protocol: HttpProtocol::Http1,
        ok_count,
        status_429_count,
        status_503_count,
        other_err_count,
        elapsed,
        qps: ok_count as f64 / elapsed.as_secs_f64().max(1e-6),
        latency: summarize_latencies_us(all_lats),
        mean_recall_at_10: if recall_samples > 0 {
            recall_sum / recall_samples as f64
        } else {
            0.0
        },
        telemetry,
    };
    Http1DetailedResult {
        result,
        batch,
        per_query_recall: all_recalls,
        hits: all_hits,
    }
}

async fn run_http1_bench_queries(
    cluster: &BenchCluster,
    queries: &[QueryCase],
    filter: Option<&Value>,
    consistency: ReadConsistency,
    concurrency: usize,
    total_requests: usize,
    strip_shard_prefix: bool,
) -> (QueryLoadResult, BatchTelemetrySnapshot) {
    let opts = Http1LoadOptions {
        filter,
        consistency,
        concurrency,
        total_requests: Some(total_requests),
        strip_shard_prefix,
        ..Http1LoadOptions::default()
    };
    let detailed = run_http1_load_with_details(cluster, queries, &opts).await;
    (detailed.result, detailed.batch)
}

/// Sharded filtered selectivity recall/latency benchmark (`10%`, `1%`, `0.1%`, `0%`) and
/// multi-batch (`> 64` shards) cross-batch `GlobalApproxCutoff` canonical/rerank GET benchmark.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "Sharded filtered recall and multi-batch GlobalApproxCutoff GET/latency benchmark"]
async fn e2e_serving_filtered_and_multi_batch_profile() {
    let t_total = Instant::now();
    let _global_bench_lock = lock_global_cache_bench().await;
    let _mask_guard = GlobalMaskConfigGuard::capture();
    let eventual = ReadConsistency::Eventual {
        max_staleness_ms: 30_000,
    };

    // Part 1: 32-shard filtered selectivity benchmark (10%, 1%, 0.1% with >=10 matches, 0%).
    let t_seed1 = Instant::now();
    let part1_cfg = BenchSeedConfig {
        shard_count: 32,
        dimension: 128,
        total_vectors: 12_000,
        l0_clusters: 2,
        l1_per_l0: 2,
        target_posting_bytes: 8_192,
        samples_per_centroid: 16,
        global_tree_groups: 32,
        global_tree_multi_assign: 4,
        shard_concurrency: 16,
        encoding: BulkEncoding::ExRaBitQ4,
        columnar_rerank: Some(VectorStoragePrecision::F16),
        colocated_max_bytes: None,
        seed: 2026_0501,
    };
    let part1_corpus = seed_bench_corpus(&part1_cfg, true, 16).await;
    println!(
        "\n=== Part 1: Filtered Selectivity Benchmark ({} shards, {}d ExRaBitQ4+F16, {} vectors, cache_packed_pages=false except dirs, seeded in {:.2}s) ===",
        part1_cfg.shard_count,
        part1_cfg.dimension,
        part1_cfg.total_vectors,
        t_seed1.elapsed().as_secs_f64()
    );

    let routed_opts = ServingOptions {
        cache_bytes: 256 * 1024 * 1024,
        cache_packed_pages: false,
        global_tree_probes: 8,
        centroid_probes: 4,
        l0_probes: 2,
        compact_rerank: Some(16),
        protected_ann_reads: 64,
        cpu_tasks: 16,
        dek_cache: true,
    };
    let exhaustive_opts = ServingOptions {
        global_tree_probes: part1_cfg.shard_count,
        ..routed_opts.clone()
    };

    let routed_cluster = BenchCluster::start(
        &part1_corpus,
        CalibratedSpacesConfig::spaces_realistic(16, None, None),
        &routed_opts,
        part1_cfg.shard_count,
    )
    .await;
    routed_cluster
        .warm_directory_and_tree(&part1_corpus.filtered_sets[0].queries[..1], eventual)
        .await;
    // Also run one zero-match query so all 32 shard directories warm via progressive expansion;
    // note Bloom summaries may still probe posting pages on occasional false positives.
    let zero_set = part1_corpus
        .filtered_sets
        .iter()
        .find(|f| f.label == "0%")
        .expect("0% filtered query set");
    let (zero_warm, _) = run_http1_bench_queries(
        &routed_cluster,
        &zero_set.queries[..1],
        Some(&zero_set.filter),
        eventual,
        1,
        1,
        true,
    )
    .await;
    assert_eq!(zero_warm.ok_count, 1, "zero-match directory warmup ok");
    assert_eq!(
        zero_warm.status_429_count + zero_warm.status_503_count + zero_warm.other_err_count,
        0,
        "zero-match directory warmup errors"
    );
    routed_cluster.telemetry.reset();
    routed_cluster.batch_telemetry.reset();

    let exhaustive_cluster = BenchCluster::start(
        &part1_corpus,
        CalibratedSpacesConfig::spaces_realistic(16, None, None),
        &exhaustive_opts,
        part1_cfg.shard_count,
    )
    .await;
    exhaustive_cluster
        .warm_directory_and_tree(&part1_corpus.filtered_sets[0].queries[..1], eventual)
        .await;

    println!(
        "\n{:<14} | {:>7} | {:<26} | {:>9} | {:>9} | {:>9} | {:>8} | {:>11} | {:>9} | {:>7} | {:>8} | {:>5}",
        "Selectiv.",
        "Matches",
        "Mode",
        "recall@10",
        "p50",
        "p95",
        "GETs/q",
        "phys_GETs/q",
        "rtt_ops/q",
        "post/q",
        "rerank/q",
        "errs"
    );
    println!("{}", "-".repeat(154));

    let mut part1_routed_results = Vec::new();
    let mut part1_exhaustive_results = Vec::new();
    for fset in &part1_corpus.filtered_sets {
        let n = fset.queries.len();
        if fset.label == "0.1%" {
            assert!(
                fset.matching_docs >= 10,
                "expected 0.1% filter to have >= 10 matches for top-10 eval, got {}",
                fset.matching_docs
            );
        }
        if fset.label == "0.01%" {
            assert!(
                (1..10).contains(&fset.matching_docs),
                "expected 0.01% filter to have 1..10 matches, got {}",
                fset.matching_docs
            );
        }
        let (routed_res, _) = run_http1_bench_queries(
            &routed_cluster,
            &fset.queries,
            Some(&fset.filter),
            eventual,
            1,
            n,
            true,
        )
        .await;
        let (exh_res, _) = run_http1_bench_queries(
            &exhaustive_cluster,
            &fset.queries,
            Some(&fset.filter),
            eventual,
            1,
            n,
            true,
        )
        .await;

        for (mode_label, res) in [
            ("routed_progressive(p=8)", &routed_res),
            ("exhaustive(p=32)", &exh_res),
        ] {
            let q = res.ok_count.max(1) as f64;
            let errs = res.status_429_count + res.status_503_count + res.other_err_count;
            println!(
                "{:<14} | {:>7} | {:<26} | {:>9.3} | {:>7.2}ms | {:>7.2}ms | {:>8.1} | {:>11.1} | {:>9.1} | {:>7.1} | {:>8.1} | {:>5}",
                fset.label,
                fset.matching_docs,
                mode_label,
                res.mean_recall_at_10,
                res.latency.p50_ms,
                res.latency.p95_ms,
                res.gets_per_query(),
                res.physical_gets_per_query(),
                res.rtt_ops_per_query(),
                res.telemetry.posting_get_calls as f64 / q,
                res.telemetry.rerank_get_calls as f64 / q,
                errs,
            );
            assert_eq!(res.ok_count, n, "{} {mode_label} ok_count", fset.label);
            assert_eq!(errs, 0, "{} {mode_label} errors", fset.label);
        }
        part1_routed_results.push((fset.label, routed_res));
        part1_exhaustive_results.push((fset.label, exh_res));
    }
    let concurrent_fset = &part1_corpus.filtered_sets[1];
    let concurrent_reqs = 32usize;
    let (concurrent_res, _) = run_http1_bench_queries(
        &routed_cluster,
        &concurrent_fset.queries,
        Some(&concurrent_fset.filter),
        eventual,
        4,
        concurrent_reqs,
        true,
    )
    .await;
    let conc_errs = concurrent_res.status_429_count
        + concurrent_res.status_503_count
        + concurrent_res.other_err_count;
    let conc_q = concurrent_res.ok_count.max(1) as f64;
    println!(
        "{:<14} | {:>7} | {:<26} | {:>9.3} | {:>7.2}ms | {:>7.2}ms | {:>8.1} | {:>7.1} | {:>8.1} | {:>5}",
        concurrent_fset.label,
        concurrent_fset.matching_docs,
        "routed_progressive(c=4)",
        concurrent_res.mean_recall_at_10,
        concurrent_res.latency.p50_ms,
        concurrent_res.latency.p95_ms,
        concurrent_res.gets_per_query(),
        concurrent_res.telemetry.posting_get_calls as f64 / conc_q,
        concurrent_res.telemetry.rerank_get_calls as f64 / conc_q,
        conc_errs,
    );
    assert_eq!(
        concurrent_res.ok_count, concurrent_reqs,
        "c=4 filtered ok_count"
    );
    assert_eq!(conc_errs, 0, "c=4 filtered errors");
    assert!(
        concurrent_res.mean_recall_at_10 >= 0.70,
        "concurrent c=4 filtered recall@10 {:.3} fell below 0.70",
        concurrent_res.mean_recall_at_10
    );

    routed_cluster.shutdown().await;
    exhaustive_cluster.shutdown().await;

    // Assert routed 10% and 1% clustered save GETs vs exhaustive while maintaining high recall@10.
    let find_result = |results: &[(&'static str, QueryLoadResult)], label: &str| -> usize {
        results
            .iter()
            .position(|(l, _)| *l == label)
            .expect("filtered selectivity result")
    };
    let routed_100 = &part1_routed_results[find_result(&part1_routed_results, "100% broad")].1;
    let exh_100 = &part1_exhaustive_results[find_result(&part1_exhaustive_results, "100% broad")].1;
    let routed_10 = &part1_routed_results[find_result(&part1_routed_results, "10%")].1;
    let exh_10 = &part1_exhaustive_results[find_result(&part1_exhaustive_results, "10%")].1;
    let routed_1_scattered =
        &part1_routed_results[find_result(&part1_routed_results, "1% scattered")].1;
    let routed_1_clustered =
        &part1_routed_results[find_result(&part1_routed_results, "1% clustered")].1;
    let exh_1_clustered =
        &part1_exhaustive_results[find_result(&part1_exhaustive_results, "1% clustered")].1;
    assert!(
        routed_100.mean_recall_at_10 >= 0.96,
        "routed 100% broad recall@10 {:.3} fell below 0.96",
        routed_100.mean_recall_at_10
    );
    assert!(
        routed_100.gets_per_query() * 2.5 < exh_100.gets_per_query(),
        "expected 100% broad routed GETs/q ({:.1}) to avoid expansion waves vs exhaustive ({:.1})",
        routed_100.gets_per_query(),
        exh_100.gets_per_query()
    );
    assert!(
        routed_10.gets_per_query() < exh_10.gets_per_query(),
        "expected 10% routed GETs/q ({:.1}) < exhaustive ({:.1})",
        routed_10.gets_per_query(),
        exh_10.gets_per_query()
    );
    assert!(
        routed_1_clustered.gets_per_query() <= exh_1_clustered.gets_per_query(),
        "expected 1% clustered routed GETs/q ({:.1}) <= exhaustive ({:.1})",
        routed_1_clustered.gets_per_query(),
        exh_1_clustered.gets_per_query()
    );
    assert!(
        routed_1_scattered.mean_recall_at_10 >= 0.96,
        "routed 1% scattered recall@10 {:.3} fell below 0.96",
        routed_1_scattered.mean_recall_at_10
    );
    assert!(
        routed_1_clustered.mean_recall_at_10 >= 0.96,
        "routed 1% clustered recall@10 {:.3} fell below 0.96",
        routed_1_clustered.mean_recall_at_10
    );
    for (label, res) in part1_routed_results
        .iter()
        .chain(part1_exhaustive_results.iter())
    {
        assert!(
            res.mean_recall_at_10 >= 0.70,
            "filtered {label} recall@10 {:.3} fell below 0.70",
            res.mean_recall_at_10
        );
    }

    // Part 2: Multi-batch (> 64 shards) GlobalApproxCutoff GET and latency benchmark
    // comparing identical unfiltered 96-shard workloads toggling only GlobalApproxCutoff.
    let t_seed2 = Instant::now();
    let part2_cfg = BenchSeedConfig {
        shard_count: 96,
        dimension: 64,
        total_vectors: 9_600,
        l0_clusters: 1,
        l1_per_l0: 1,
        target_posting_bytes: 4_096,
        samples_per_centroid: 16,
        global_tree_groups: 32,
        global_tree_multi_assign: 4,
        shard_concurrency: 16,
        encoding: BulkEncoding::ExRaBitQ4,
        columnar_rerank: Some(VectorStoragePrecision::F16),
        colocated_max_bytes: None,
        seed: 2026_0960,
    };
    let part2_corpus = seed_bench_corpus(&part2_cfg, false, 16).await;
    println!(
        "\n=== Part 2: Multi-Batch GlobalApproxCutoff Benchmark ({} shards, {}d ExRaBitQ4+F16, {} vectors, cache_packed_pages=false except dirs, seeded in {:.2}s) ===",
        part2_cfg.shard_count,
        part2_cfg.dimension,
        part2_cfg.total_vectors,
        t_seed2.elapsed().as_secs_f64()
    );

    let batch1_boundary = 64usize;
    let p2_all_opts = ServingOptions {
        cache_bytes: 256 * 1024 * 1024,
        cache_packed_pages: false,
        global_tree_probes: part2_cfg.shard_count,
        centroid_probes: 1,
        l0_probes: 1,
        compact_rerank: Some(16),
        protected_ann_reads: 64,
        cpu_tasks: 16,
        dek_cache: true,
    };
    let p2_single_batch_opts = ServingOptions {
        global_tree_probes: batch1_boundary,
        ..p2_all_opts.clone()
    };

    let n_p2 = part2_corpus.unfiltered_queries.len();
    let cluster_cutoff_off = BenchCluster::start_with_cutoff(
        &part2_corpus,
        CalibratedSpacesConfig::spaces_realistic(16, None, None),
        &p2_all_opts,
        batch1_boundary,
        false,
    )
    .await;
    cluster_cutoff_off
        .warm_directory_and_tree(&part2_corpus.unfiltered_queries[..1], eventual)
        .await;
    let (no_cutoff_res, no_cutoff_batches) = run_http1_bench_queries(
        &cluster_cutoff_off,
        &part2_corpus.unfiltered_queries,
        None,
        eventual,
        1,
        n_p2,
        false,
    )
    .await;
    cluster_cutoff_off.shutdown().await;

    let cluster_cutoff_on = BenchCluster::start_with_cutoff(
        &part2_corpus,
        CalibratedSpacesConfig::spaces_realistic(16, None, None),
        &p2_all_opts,
        batch1_boundary,
        true,
    )
    .await;
    cluster_cutoff_on
        .warm_directory_and_tree(&part2_corpus.unfiltered_queries[..1], eventual)
        .await;
    let (coord_all_res, coord_all_batches) = run_http1_bench_queries(
        &cluster_cutoff_on,
        &part2_corpus.unfiltered_queries,
        None,
        eventual,
        1,
        n_p2,
        false,
    )
    .await;
    cluster_cutoff_on.shutdown().await;

    let cluster_b1 = BenchCluster::start_with_cutoff(
        &part2_corpus,
        CalibratedSpacesConfig::spaces_realistic(16, None, None),
        &p2_single_batch_opts,
        batch1_boundary,
        true,
    )
    .await;
    cluster_b1
        .warm_directory_and_tree(&part2_corpus.unfiltered_queries, eventual)
        .await;
    let (coord_b1_res, coord_b1_batches) = run_http1_bench_queries(
        &cluster_b1,
        &part2_corpus.unfiltered_queries,
        None,
        eventual,
        1,
        n_p2,
        false,
    )
    .await;
    cluster_b1.shutdown().await;

    println!(
        "\n{:<32} | {:>8} | {:>8} | {:>9} | {:>9} | {:>9} | {:>7} | {:>9} | {:>9} | {:>9} | {:>5}",
        "Scenario (96 shards, top_k=10)",
        "GETs/q",
        "rerank/q",
        "rrk_seg/q",
        "sh_0_63/q",
        "sh_64_95",
        "post/q",
        "p50",
        "p95",
        "recall@10",
        "errs"
    );
    println!("{}", "-".repeat(144));
    for (label, res, batches, show_physical_split) in [
        (
            "coord_96sh_no_shared_cutoff",
            &no_cutoff_res,
            &no_cutoff_batches,
            true,
        ),
        (
            "coord_64sh_routed_single_batch",
            &coord_b1_res,
            &coord_b1_batches,
            false,
        ),
        (
            "coord_96sh_GlobalApproxCutoff",
            &coord_all_res,
            &coord_all_batches,
            true,
        ),
    ] {
        let q = res.ok_count.max(1) as f64;
        let errs = res.status_429_count + res.status_503_count + res.other_err_count;
        let (lt_str, ge_str) = if show_physical_split {
            (
                format!("{:.1}", batches.shard_lt_boundary_rerank_gets as f64 / q),
                format!("{:.1}", batches.shard_ge_boundary_rerank_gets as f64 / q),
            )
        } else {
            ("n/a".into(), "n/a".into())
        };
        println!(
            "{:<32} | {:>8.1} | {:>8.1} | {:>9.1} | {:>9} | {:>9} | {:>7.1} | {:>7.2}ms | {:>7.2}ms | {:>9.3} | {:>5}",
            label,
            res.gets_per_query(),
            res.telemetry.rerank_get_calls as f64 / q,
            batches.rerank_range_segments as f64 / q,
            lt_str,
            ge_str,
            res.telemetry.posting_get_calls as f64 / q,
            res.latency.p50_ms,
            res.latency.p95_ms,
            res.mean_recall_at_10,
            errs,
        );
        assert_eq!(res.ok_count, n_p2, "{label} ok_count");
        assert_eq!(errs, 0, "{label} errors");
    }

    let cutoff_on_rerank_per_q = coord_all_res.telemetry.rerank_get_calls as f64 / n_p2 as f64;
    let cutoff_off_rerank_per_q = no_cutoff_res.telemetry.rerank_get_calls as f64 / n_p2 as f64;
    let cutoff_on_b2_per_q = coord_all_batches.shard_ge_boundary_rerank_gets as f64 / n_p2 as f64;
    let cutoff_off_b2_per_q = no_cutoff_batches.shard_ge_boundary_rerank_gets as f64 / n_p2 as f64;

    assert!(
        cutoff_on_rerank_per_q < cutoff_off_rerank_per_q,
        "expected GlobalApproxCutoff rerank GETs/q ({cutoff_on_rerank_per_q:.1}) < control without shared cutoff ({cutoff_off_rerank_per_q:.1})"
    );
    assert!(
        cutoff_on_b2_per_q < cutoff_off_b2_per_q,
        "expected GlobalApproxCutoff later-batch shard_64_95 rerank GETs/q ({cutoff_on_b2_per_q:.1}) < control ({cutoff_off_b2_per_q:.1})"
    );
    assert!(
        coord_all_res.mean_recall_at_10 >= 0.85,
        "multi-batch GlobalApproxCutoff recall@10 {:.3} fell below 0.85",
        coord_all_res.mean_recall_at_10
    );

    println!(
        "\ne2e_serving_filtered_and_multi_batch_profile completed in {:.2}s",
        t_total.elapsed().as_secs_f64()
    );
}

static E2E_GLOBAL_CACHE_BENCH_LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();

async fn lock_global_cache_bench() -> tokio::sync::MutexGuard<'static, ()> {
    E2E_GLOBAL_CACHE_BENCH_LOCK
        .get_or_init(|| tokio::sync::Mutex::new(()))
        .lock()
        .await
}

struct GlobalMaskConfigGuard {
    derived: bool,
    prescore: bool,
}

type AdaptivePredicate = Box<dyn Fn(usize, &str, usize, bool) -> bool>;

impl GlobalMaskConfigGuard {
    fn capture() -> Self {
        Self {
            derived: SnapshotCache::default_derived_filter_columns(),
            prescore: SnapshotCache::default_prescore_filter_masks(),
        }
    }
}

impl Drop for GlobalMaskConfigGuard {
    fn drop(&mut self) {
        SnapshotCache::set_default_derived_filter_columns(self.derived);
        SnapshotCache::set_default_prescore_filter_masks(self.prescore);
    }
}

fn build_adaptive_bench_pages(
    num_pages: usize,
    docs_per_page: usize,
    dim: usize,
) -> Vec<Vec<s3v_proto::VersionedDocument>> {
    let tiers = ["gold", "silver", "bronze", "free"];
    let regions = ["us-east", "us-west", "eu-central", "ap-south"];
    let mut rng = XorShift64(2026_0815);
    let mut pages = Vec::with_capacity(num_pages);
    for p in 0..num_pages {
        let mut docs = Vec::with_capacity(docs_per_page);
        for r in 0..docs_per_page {
            let global_idx = p * docs_per_page + r;
            let mut vec = Vec::with_capacity(dim);
            for _ in 0..dim {
                vec.push(rng.next_signed_f32());
            }
            normalize_l2(&mut vec);
            let tier = match global_idx % 10 {
                0 => tiers[0],
                1 | 2 => tiers[1],
                3..=5 => tiers[2],
                _ => tiers[3],
            };
            let mut meta = BTreeMap::from([
                ("tier".to_owned(), json!(tier)),
                (
                    "region".to_owned(),
                    json!(regions[(global_idx / 3) % regions.len()]),
                ),
                ("score".to_owned(), json!((global_idx * 37) % 1000)),
                ("uuid".to_owned(), json!(format!("u-{global_idx:08}"))),
            ]);
            if global_idx.is_multiple_of(5) {
                meta.insert("opt_tag".to_owned(), Value::Null);
            } else if global_idx % 5 == 1 {
                meta.insert("opt_tag".to_owned(), json!("present"));
            }
            docs.push(s3v_proto::VersionedDocument {
                sequence: global_idx as u64 + 1,
                document: s3v_proto::Document {
                    key: format!("doc-{p:03}-{r:04}"),
                    vector: vec,
                    metadata: meta,
                    text: None,
                },
            });
        }
        pages.push(docs);
    }
    pages
}

async fn seed_adaptive_e2e_corpus(
    shard_count: usize,
    dimension: usize,
    total_vectors: usize,
    num_queries: usize,
) -> (BenchCorpus, Vec<(String, Value, Vec<QueryCase>)>) {
    let master_store = Arc::new(InMemory::new());
    let codec = make_test_codec(false);
    let backend: Arc<dyn ObjectStore> = master_store.clone();
    let io_budget = ImmutableIoBudget::with_concurrency(256).unwrap();
    let conditional_budget =
        ConditionalOperationBudget::from_shared_operations(Arc::new(Semaphore::new(512)));

    let metadata = Arc::new(
        ObjectMetadata::new(backend.clone(), COORD_NS, Some(codec.clone()))
            .unwrap()
            .with_shared_conditional_budget(&conditional_budget)
            .with_production_defaults()
            .with_collapsed_direct_wal(true)
            .with_shared_immutable_io_budget(&io_budget),
    );
    let catalog = Arc::new(
        ObjectCatalog::new(
            backend.clone(),
            COORD_NS,
            Some(codec.clone()),
            metadata.clone(),
        )
        .unwrap(),
    );
    let blobs = Arc::new(
        ObjectStoreBlob::with_limits(backend.clone(), 256, Duration::from_secs(30))
            .unwrap()
            .with_shared_io_budget(&io_budget)
            .with_encryption(codec.clone())
            .with_conditional_blobs(),
    );
    let setup_engine = Arc::new(
        Engine::with_limits(
            metadata.clone(),
            blobs.clone(),
            EngineLimits {
                operations: 512,
                cpu_tasks: 16,
                background_operations: 8,
            },
        )
        .unwrap()
        .with_vector_only_checkpoints(true)
        .with_checkpoint_cache_policy(128 * 1024 * 1024, true)
        .with_shared_checkpoint_loads(true),
    );
    let setup_api = Arc::new(
        Api::new(setup_engine, catalog, make_api_config("e2e-profile-seeder"))
            .unwrap()
            .with_operation_limit(256),
    );
    let setup_native = NativeApi::new(setup_api);
    let principal = Principal::local(TENANT.into()).unwrap();
    let ns = NamespaceRef {
        namespace: NAMESPACE.into(),
        index: DEFAULT_INDEX_NAME.into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension,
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
        .unwrap();

    let mut rng = XorShift64(2026_0909);
    let raw_docs =
        generate_clustered_bench_docs(shard_count, dimension, total_vectors, 2026_0909, false);
    let tiers = ["gold", "silver", "bronze", "free"];
    let jsonl_file = tempfile::NamedTempFile::new().unwrap();
    let mut doc_meta_rows = Vec::with_capacity(raw_docs.len());
    {
        let mut writer = std::io::BufWriter::new(jsonl_file.as_file());
        for (i, doc) in raw_docs.iter().enumerate() {
            let tier = match i % 10 {
                0 => tiers[0],
                1 | 2 => tiers[1],
                3..=5 => tiers[2],
                _ => tiers[3],
            };
            let score = (i * 37) % 1000;
            let opt_tag = if i.is_multiple_of(5) {
                Some(Value::Null)
            } else if i % 5 == 1 {
                Some(json!("present"))
            } else {
                None
            };
            let uuid = format!("u-{i:08}");
            let mut meta_obj = serde_json::Map::from_iter([
                ("tier".to_owned(), json!(tier)),
                ("score".to_owned(), json!(score)),
                ("uuid".to_owned(), json!(uuid)),
            ]);
            let opt_missing = opt_tag.is_none();
            if let Some(opt) = opt_tag {
                meta_obj.insert("opt_tag".to_owned(), opt);
            }
            let row = json!({
                "key": doc.key,
                "vector": doc.vector,
                "metadata": Value::Object(meta_obj),
            });
            serde_json::to_writer(&mut writer, &row).unwrap();
            writer.write_all(b"\n").unwrap();
            doc_meta_rows.push((i, tier, score, opt_missing));
        }
        writer.flush().unwrap();
    }

    let hier_opts = HierarchicalTrainingOptions {
        target_posting_bytes: 8_192,
        l0_clusters: 2,
        l1_per_l0: 2,
        samples_per_centroid: 16,
        seed: 2026_0909,
        colocated_max_bytes: None,
        ..HierarchicalTrainingOptions::default()
    };
    let bulk_cfg = BulkLoadConfig {
        encoding: BulkEncoding::ExRaBitQ4,
        placement: BulkPlacement::ClusterAffinity,
        local_rerank: true,
        columnar_rerank: Some(VectorStoragePrecision::F16),
        seed: 2026_0909,
        writer_owner: "e2e-profile-seeder".into(),
        hierarchical_options: hier_opts,
        ..BulkLoadConfig::default()
    };
    let bulk_report = bulk_load_shards(
        blobs.as_ref(),
        metadata.as_ref(),
        &record,
        0,
        shard_count as u16,
        &BulkInputSource::Jsonl {
            path: jsonl_file.path().to_path_buf(),
            max_records: None,
        },
        &bulk_cfg,
        Arc::new(Semaphore::new(16)),
        Arc::new(Metrics::default()),
    )
    .await
    .unwrap();
    assert_eq!(bulk_report.total_records_loaded, total_vectors as u64);

    build_and_publish_global_read_tree(
        blobs.as_ref(),
        metadata.as_ref(),
        principal.tenant(),
        &record.id.index,
        &record.schema,
        record.effective_shards(),
        shard_count,
        4,
    )
    .await
    .unwrap();

    let mut work_sets = Vec::new();
    let specs: Vec<(&str, Value, AdaptivePredicate)> = vec![
        (
            "str_eq(tier=gold)",
            json!({ "tier": "gold" }),
            Box::new(|_, tier, _, _| tier == "gold"),
        ),
        (
            "str_in(tier in gold,silver)",
            json!({ "tier": { "$in": ["gold", "silver"] } }),
            Box::new(|_, tier, _, _| tier == "gold" || tier == "silver"),
        ),
        (
            "num_gte(score>=800)",
            json!({ "score": { "$gte": 800 } }),
            Box::new(|_, _, score, _| score >= 800),
        ),
        (
            "compound_and(gold & >=800)",
            json!({
                "$and": [
                    { "tier": "gold" },
                    { "score": { "$gte": 800 } }
                ]
            }),
            Box::new(|_, tier, score, _| tier == "gold" && score >= 800),
        ),
        (
            "exists_false(opt_tag)",
            json!({ "opt_tag": { "$exists": false } }),
            Box::new(|_, _, _, is_missing| is_missing),
        ),
        (
            "high_card_uuid",
            json!({ "uuid": "u-00000100" }),
            Box::new(|idx, _, _, _| idx == 100),
        ),
    ];
    let mut all_unfiltered = Vec::with_capacity(num_queries);
    for doc in raw_docs
        .iter()
        .step_by((total_vectors / num_queries).max(1))
        .take(num_queries)
    {
        let mut qvec = doc.vector.clone();
        for slot in &mut qvec {
            *slot += rng.next_signed_f32() * 0.015;
        }
        normalize_l2(&mut qvec);
        all_unfiltered.push(QueryCase {
            vector: qvec,
            ground_truth_top10: Vec::new(),
        });
    }

    for (label, filter, pred) in specs {
        let matching: Vec<(String, Vec<f32>)> = raw_docs
            .iter()
            .zip(&doc_meta_rows)
            .filter(|(_, (idx, tier, score, is_null))| pred(*idx, tier, *score, *is_null))
            .map(|(d, _)| (d.key.clone(), d.vector.clone()))
            .collect();
        let anchor_pool: Vec<&Vec<f32>> = if matching.is_empty() {
            raw_docs.iter().map(|d| &d.vector).collect()
        } else {
            matching.iter().map(|(_, v)| v).collect()
        };
        let stride = (anchor_pool.len() / num_queries.max(1)).max(1);
        let mut queries = Vec::with_capacity(num_queries);
        for q in 0..num_queries {
            let mut qvec = anchor_pool[(q * stride) % anchor_pool.len()].clone();
            for slot in &mut qvec {
                *slot += rng.next_signed_f32() * 0.015;
            }
            normalize_l2(&mut qvec);
            let gt = brute_force_top_k(&matching, &qvec, 10);
            queries.push(QueryCase {
                vector: qvec,
                ground_truth_top10: gt,
            });
        }
        work_sets.push((label.to_owned(), filter, queries));
    }

    (
        BenchCorpus {
            master_store,
            codec,
            record,
            unfiltered_queries: all_unfiltered,
            filtered_sets: Vec::new(),
            synthetic_docs: Vec::new(),
        },
        work_sets,
    )
}

/// Paired Path A (slab JSON `matches_filter_at`) vs Path B (lazy derived columns) vs
/// Path C (pre-scoring cached eligible row masks) comparison on identical `CachedRerankPage`
/// sets and E2E warm HTTP/1.1 query latency/QPS.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "Paired Path A vs Path B vs Path C metadata encoding microbenchmark and E2E query comparison"]
async fn e2e_adaptive_metadata_comparison() {
    let t_total = Instant::now();
    let _global_bench_lock = lock_global_cache_bench().await;
    let _reset_guard = GlobalMaskConfigGuard::capture();

    // Part 1: Controlled CachedRerankPage microbenchmark across filter types & row budgets.
    let pages = build_adaptive_bench_pages(16, 256, 128);
    let page_cases: Vec<(&str, s3v_filter::Filter, Option<&str>)> = vec![
        (
            "str_eq(tier=gold)",
            s3v_filter::Filter::Eq {
                field: "tier".into(),
                value: json!("gold"),
            },
            Some("tier"),
        ),
        (
            "str_in(tier in gold,silver)",
            s3v_filter::Filter::In {
                field: "tier".into(),
                values: vec![json!("gold"), json!("silver")],
            },
            Some("tier"),
        ),
        (
            "num_gte(score>=800)",
            s3v_filter::Filter::Gte {
                field: "score".into(),
                value: serde_json::Number::from(800),
            },
            Some("score"),
        ),
        (
            "num_lt(score<50)",
            s3v_filter::Filter::Lt {
                field: "score".into(),
                value: serde_json::Number::from(50),
            },
            Some("score"),
        ),
        (
            "compound_and(gold & >=800)",
            s3v_filter::Filter::And {
                filters: vec![
                    s3v_filter::Filter::Eq {
                        field: "tier".into(),
                        value: json!("gold"),
                    },
                    s3v_filter::Filter::Gte {
                        field: "score".into(),
                        value: serde_json::Number::from(800),
                    },
                ],
            },
            Some("tier"),
        ),
        (
            "missing_eq(never=x)",
            s3v_filter::Filter::Eq {
                field: "never".into(),
                value: json!("x"),
            },
            Some("never"),
        ),
        (
            "null_eq(opt_tag=null)",
            s3v_filter::Filter::Eq {
                field: "opt_tag".into(),
                value: Value::Null,
            },
            Some("opt_tag"),
        ),
        (
            "high_card_fallback(uuid)",
            s3v_filter::Filter::Eq {
                field: "uuid".into(),
                value: json!("u-00000100"),
            },
            Some("uuid"),
        ),
    ];

    println!(
        "\n=== Part 1: CachedRerankPage Path A (Slab JSON) vs Path B (Derived) vs Path C (Mask) (16 pages x 256 docs) ==="
    );
    println!(
        "{:<26} | {:<11} | {:>5} | {:>8} | {:>8} | {:>8} | {:>12} | {:>8} | {:>8} | {:>8} | {:>7} | {:>7} | {:>7} | {:>6} | {:>6} | {:>9}",
        "Filter",
        "Rows/pg",
        "Match",
        "ColdA us",
        "ColdB us",
        "ColdC us",
        "Retained",
        "WarmA/pg",
        "WarmB/pg",
        "WarmC/pg",
        "ns/rowA",
        "ns/rowB",
        "ns/rowC",
        "B/A",
        "C/A",
        "BreakEven"
    );
    println!("{}", "-".repeat(174));

    for (row_label, cand_opt) in [("full(256)", None), ("cand(16)", Some(16usize))] {
        for (name, filter, probe_field) in &page_cases {
            let report = SnapshotCache::benchmark_cached_rerank_filter_case(
                &pages,
                Metric::Cosine,
                filter,
                *probe_field,
                cand_opt,
                100,
                64 * 1024 * 1024,
            )
            .unwrap();
            let matches = report["matches"].as_u64().unwrap();
            let cold_a = report["cold_path_a_us"].as_f64().unwrap();
            let cold_b = report["cold_build_us"].as_f64().unwrap();
            let cold_c = report["cold_path_c_us"].as_f64().unwrap();
            let retained_b = report["retained_bytes"].as_u64().unwrap();
            let retained_pct = report["retained_pct_of_pages"].as_f64().unwrap();
            let warm_a_pg = report["warm_path_a_us_per_page"].as_f64().unwrap();
            let warm_b_pg = report["warm_path_b_us_per_page"].as_f64().unwrap();
            let warm_c_pg = report["warm_path_c_us_per_page"].as_f64().unwrap();
            let ns_a = report["warm_path_a_ns_per_row"].as_f64().unwrap();
            let ns_b = report["warm_path_b_ns_per_row"].as_f64().unwrap();
            let ns_c = report["warm_path_c_ns_per_row"].as_f64().unwrap();
            let speedup = report["speedup"].as_f64().unwrap();
            let speedup_c = report["speedup_c_vs_a"].as_f64().unwrap();
            let be_str = match report["break_even_reads_per_page"].as_f64() {
                Some(v) => format!("{v:>6.2} rd"),
                None => " fallback".to_owned(),
            };
            let ret_str = if retained_b == 0 {
                format!("0B(fb={})", report["fallback_pages"].as_u64().unwrap())
            } else {
                format!("{:.1}K({:.1}%)", retained_b as f64 / 1024.0, retained_pct)
            };
            println!(
                "{:<26} | {:<11} | {:>5} | {:>8.1} | {:>8.1} | {:>8.1} | {:>12} | {:>6.2}us | {:>6.2}us | {:>6.2}us | {:>7.1} | {:>7.1} | {:>7.1} | {:>5.1}x | {:>5.1}x | {:>9}",
                name,
                row_label,
                matches,
                cold_a,
                cold_b,
                cold_c,
                ret_str,
                warm_a_pg,
                warm_b_pg,
                warm_c_pg,
                ns_a,
                ns_b,
                ns_c,
                speedup,
                speedup_c,
                be_str,
            );
        }
    }

    // Part 2: E2E 32-shard paired alternating rounds on warm resident CachedRerankPages.
    let (corpus, work_sets) = seed_adaptive_e2e_corpus(32, 128, 12_000, 16).await;
    let opts = ServingOptions {
        cache_bytes: 256 * 1024 * 1024,
        cache_packed_pages: true,
        global_tree_probes: 8,
        centroid_probes: 4,
        l0_probes: 2,
        compact_rerank: Some(64),
        protected_ann_reads: 64,
        cpu_tasks: 16,
        dek_cache: true,
    };
    let cluster = BenchCluster::start(
        &corpus,
        CalibratedSpacesConfig::zero_rtt_cpu_profile(16),
        &opts,
        32,
    )
    .await;

    let eventual = ReadConsistency::Eventual {
        max_staleness_ms: 30_000,
    };
    // Warm directories + promote all CachedRerankPages via 2-hit admission under Path A.
    SnapshotCache::set_default_derived_filter_columns(false);
    SnapshotCache::set_default_prescore_filter_masks(false);
    let warm_unfiltered: Vec<QueryCase> = work_sets[0]
        .2
        .iter()
        .take(4)
        .map(|q| QueryCase {
            vector: q.vector.clone(),
            ground_truth_top10: vec!["dummy".to_owned()],
        })
        .collect();
    cluster
        .warm_directory_and_tree(&warm_unfiltered, eventual)
        .await;
    for (_, filter, queries) in &work_sets {
        for _pass in 0..3 {
            let (warm, _) = run_http1_bench_queries(
                &cluster,
                queries,
                Some(filter),
                eventual,
                4,
                queries.len() * 2,
                true,
            )
            .await;
            assert_eq!(warm.ok_count, queries.len() * 2);
        }
    }
    cluster.telemetry.reset();

    println!(
        "\n=== Part 2: E2E Paired Alternating Rounds (Path A vs Path B vs Path C, 32 shards, 128d ExRaBitQ4+F16, warm CachedRerankPages, 0-RTT store) ==="
    );
    println!(
        "{:<28} | {:>9} | {:>9} | {:>9} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>9} | {:>9}",
        "Workload",
        "A p50(ms)",
        "B p50(ms)",
        "C p50(ms)",
        "A QPS",
        "B QPS",
        "C QPS",
        "B/A d%",
        "C/A d%",
        "C/B d%",
        "AB rec10",
        "C rec10",
        "MasksC",
        "rerankGET"
    );
    println!("{}", "-".repeat(168));

    let paired_rounds = 3usize;
    let reqs_per_round = 64usize;
    for (label, filter, queries) in &work_sets {
        let mut a_p50s = Vec::with_capacity(paired_rounds);
        let mut b_p50s = Vec::with_capacity(paired_rounds);
        let mut c_p50s = Vec::with_capacity(paired_rounds);
        let mut a_qps = Vec::with_capacity(paired_rounds);
        let mut b_qps = Vec::with_capacity(paired_rounds);
        let mut c_qps = Vec::with_capacity(paired_rounds);
        let mut a_rec = 0.0_f64;
        let mut b_rec = 0.0_f64;
        let mut c_rec = 0.0_f64;
        let mut a_masks = 0u64;
        let mut b_masks = 0u64;
        let mut c_masks = 0u64;
        let mut rerank_gets = 0u64;

        for round in 0..paired_rounds {
            let order = match round % 3 {
                0 => [0usize, 1, 2],
                1 => [1usize, 2, 0],
                _ => [2usize, 0, 1],
            };
            for path_idx in order {
                let (use_derived, use_prescore) = match path_idx {
                    0 => (false, false),
                    1 => (true, false),
                    _ => (true, true),
                };
                SnapshotCache::set_default_derived_filter_columns(use_derived);
                SnapshotCache::set_default_prescore_filter_masks(use_prescore);
                let masks_before = SnapshotCache::prescore_filter_masks_applied_total();
                let (res, _) = run_http1_bench_queries(
                    &cluster,
                    queries,
                    Some(filter),
                    eventual,
                    4,
                    reqs_per_round,
                    true,
                )
                .await;
                let masks_delta = SnapshotCache::prescore_filter_masks_applied_total()
                    .saturating_sub(masks_before);
                assert_eq!(res.ok_count, reqs_per_round);
                rerank_gets += res.telemetry.rerank_get_calls;
                match path_idx {
                    0 => {
                        assert_eq!(
                            masks_delta, 0,
                            "{label}: Path A unexpectedly built/applied {masks_delta} prescore masks"
                        );
                        a_masks += masks_delta;
                        a_p50s.push(res.latency.p50_ms);
                        a_qps.push(res.qps);
                        a_rec += res.mean_recall_at_10;
                    }
                    1 => {
                        assert_eq!(
                            masks_delta, 0,
                            "{label}: Path B unexpectedly built/applied {masks_delta} prescore masks"
                        );
                        b_masks += masks_delta;
                        b_p50s.push(res.latency.p50_ms);
                        b_qps.push(res.qps);
                        b_rec += res.mean_recall_at_10;
                    }
                    _ => {
                        c_masks += masks_delta;
                        c_p50s.push(res.latency.p50_ms);
                        c_qps.push(res.qps);
                        c_rec += res.mean_recall_at_10;
                    }
                }
            }
        }
        assert_eq!(a_masks, 0);
        assert_eq!(b_masks, 0);
        if !label.starts_with("high_card") {
            assert!(
                c_masks > 0,
                "{label}: expected Path C to build & apply pre-scoring masks, got 0"
            );
        }
        let mean_a_p50 = a_p50s.iter().sum::<f64>() / paired_rounds as f64;
        let mean_b_p50 = b_p50s.iter().sum::<f64>() / paired_rounds as f64;
        let mean_c_p50 = c_p50s.iter().sum::<f64>() / paired_rounds as f64;
        let mean_a_qps = a_qps.iter().sum::<f64>() / paired_rounds as f64;
        let mean_b_qps = b_qps.iter().sum::<f64>() / paired_rounds as f64;
        let mean_c_qps = c_qps.iter().sum::<f64>() / paired_rounds as f64;
        let mean_a_rec = a_rec / paired_rounds as f64;
        let mean_b_rec = b_rec / paired_rounds as f64;
        let mean_c_rec = c_rec / paired_rounds as f64;
        assert!(
            (mean_a_rec - mean_b_rec).abs() < 1e-6,
            "{label}: E2E recall parity mismatch A={mean_a_rec} B={mean_b_rec}"
        );
        assert!(
            mean_c_rec + 1e-6 >= mean_a_rec,
            "{label}: E2E Path C recall regressed below Path A: A={mean_a_rec} C={mean_c_rec}"
        );
        let b_vs_a_pct = ((mean_b_qps - mean_a_qps) / mean_a_qps.max(1e-9)) * 100.0;
        let c_vs_a_pct = ((mean_c_qps - mean_a_qps) / mean_a_qps.max(1e-9)) * 100.0;
        let c_vs_b_pct = ((mean_c_qps - mean_b_qps) / mean_b_qps.max(1e-9)) * 100.0;
        println!(
            "{:<28} | {:>9.3} | {:>9.3} | {:>9.3} | {:>8.1} | {:>8.1} | {:>8.1} | {:>+7.1}% | {:>+7.1}% | {:>+7.1}% | {:>8.3} | {:>8.3} | {:>9} | {:>9}",
            label,
            mean_a_p50,
            mean_b_p50,
            mean_c_p50,
            mean_a_qps,
            mean_b_qps,
            mean_c_qps,
            b_vs_a_pct,
            c_vs_a_pct,
            c_vs_b_pct,
            mean_b_rec,
            mean_c_rec,
            c_masks,
            rerank_gets,
        );
    }

    cluster.shutdown().await;
    println!(
        "\ne2e_adaptive_metadata_comparison completed in {:.2}s",
        t_total.elapsed().as_secs_f64()
    );
}

/// 768d 32-shard filtered selectivity matrix repeat (`10%`, `1% scattered`, `1% clustered`,
/// `0.1%`, `0%`, `ExRaBitQ4+F16`) validating `1%` recall >= 0.96 and `0%` latency at `768d`.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "768d 32-shard filtered selectivity recall and 0% latency benchmark"]
async fn e2e_filtered_768d_profile() {
    let t_total = Instant::now();
    let _global_bench_lock = lock_global_cache_bench().await;
    let _mask_guard = GlobalMaskConfigGuard::capture();
    let eventual = ReadConsistency::Eventual {
        max_staleness_ms: 30_000,
    };

    let t_seed = Instant::now();
    let cfg = BenchSeedConfig {
        shard_count: 32,
        dimension: 768,
        total_vectors: 12_000,
        l0_clusters: 2,
        l1_per_l0: 2,
        target_posting_bytes: 32_768,
        samples_per_centroid: 16,
        global_tree_groups: 32,
        global_tree_multi_assign: 4,
        shard_concurrency: 16,
        encoding: BulkEncoding::ExRaBitQ4,
        columnar_rerank: Some(VectorStoragePrecision::F16),
        colocated_max_bytes: None,
        seed: 2026_0768,
    };
    let corpus = seed_bench_corpus(&cfg, true, 16).await;
    println!(
        "\n=== 768d Filtered Selectivity Benchmark ({} shards, {}d ExRaBitQ4+F16, {} vectors, cache_packed_pages=false except dirs, seeded in {:.2}s) ===",
        cfg.shard_count,
        cfg.dimension,
        cfg.total_vectors,
        t_seed.elapsed().as_secs_f64()
    );

    let routed_opts = ServingOptions {
        cache_bytes: 256 * 1024 * 1024,
        cache_packed_pages: false,
        global_tree_probes: 8,
        centroid_probes: 4,
        l0_probes: 2,
        compact_rerank: Some(16),
        protected_ann_reads: 64,
        cpu_tasks: 16,
        dek_cache: true,
    };
    let exhaustive_opts = ServingOptions {
        global_tree_probes: cfg.shard_count,
        ..routed_opts.clone()
    };

    let routed_cluster = BenchCluster::start(
        &corpus,
        CalibratedSpacesConfig::spaces_realistic(16, None, None),
        &routed_opts,
        cfg.shard_count,
    )
    .await;
    routed_cluster
        .warm_directory_and_tree(&corpus.filtered_sets[0].queries[..1], eventual)
        .await;
    let zero_set = corpus
        .filtered_sets
        .iter()
        .find(|f| f.label == "0%")
        .expect("0% filtered query set");
    let (zero_warm, _) = run_http1_bench_queries(
        &routed_cluster,
        &zero_set.queries[..1],
        Some(&zero_set.filter),
        eventual,
        1,
        1,
        true,
    )
    .await;
    assert_eq!(zero_warm.ok_count, 1, "zero-match directory warmup ok");
    routed_cluster.telemetry.reset();
    routed_cluster.batch_telemetry.reset();

    let exhaustive_cluster = BenchCluster::start(
        &corpus,
        CalibratedSpacesConfig::spaces_realistic(16, None, None),
        &exhaustive_opts,
        cfg.shard_count,
    )
    .await;
    exhaustive_cluster
        .warm_directory_and_tree(&corpus.filtered_sets[0].queries[..1], eventual)
        .await;

    println!(
        "\n{:<14} | {:>7} | {:<26} | {:>9} | {:>9} | {:>9} | {:>8} | {:>11} | {:>9} | {:>7} | {:>8} | {:>7} | {:>5}",
        "Selectiv.",
        "Matches",
        "Mode",
        "recall@10",
        "p50",
        "p95",
        "GETs/q",
        "phys_GETs/q",
        "rtt_ops/q",
        "post/q",
        "rerank/q",
        "masks",
        "errs"
    );
    println!("{}", "-".repeat(164));

    let mut wanted = vec!["100% broad", "10%", "1% scattered", "1% clustered", "0.1%"];
    if corpus.filtered_sets.iter().any(|f| f.label == "0.01%") {
        wanted.push("0.01%");
    }
    wanted.push("0%");
    let mut routed_results = Vec::new();
    let mut exhaustive_results = Vec::new();
    let mut routed_masks_total = 0u64;
    let mut exhaustive_masks_total = 0u64;
    for fset in corpus
        .filtered_sets
        .iter()
        .filter(|f| wanted.contains(&f.label))
    {
        let n = fset.queries.len();
        if fset.label == "0.1%" {
            assert!(
                fset.matching_docs >= 10,
                "expected 0.1% filter to have >= 10 matches, got {}",
                fset.matching_docs
            );
        }
        let masks_before_routed = SnapshotCache::prescore_filter_masks_applied_total();
        let (routed_res, _) = run_http1_bench_queries(
            &routed_cluster,
            &fset.queries,
            Some(&fset.filter),
            eventual,
            1,
            n,
            true,
        )
        .await;
        let routed_masks = SnapshotCache::prescore_filter_masks_applied_total()
            .saturating_sub(masks_before_routed);
        routed_masks_total += routed_masks;
        let masks_before_exh = SnapshotCache::prescore_filter_masks_applied_total();
        let (exh_res, _) = run_http1_bench_queries(
            &exhaustive_cluster,
            &fset.queries,
            Some(&fset.filter),
            eventual,
            1,
            n,
            true,
        )
        .await;
        let exh_masks =
            SnapshotCache::prescore_filter_masks_applied_total().saturating_sub(masks_before_exh);
        exhaustive_masks_total += exh_masks;
        for (mode_label, res, masks_delta) in [
            ("routed_progressive(p=8)", &routed_res, routed_masks),
            ("exhaustive(p=32)", &exh_res, exh_masks),
        ] {
            let q = res.ok_count.max(1) as f64;
            let errs = res.status_429_count + res.status_503_count + res.other_err_count;
            println!(
                "{:<14} | {:>7} | {:<26} | {:>9.3} | {:>7.2}ms | {:>7.2}ms | {:>8.1} | {:>11.1} | {:>9.1} | {:>7.1} | {:>8.1} | {:>7} | {:>5}",
                fset.label,
                fset.matching_docs,
                mode_label,
                res.mean_recall_at_10,
                res.latency.p50_ms,
                res.latency.p95_ms,
                res.gets_per_query(),
                res.physical_gets_per_query(),
                res.rtt_ops_per_query(),
                res.telemetry.posting_get_calls as f64 / q,
                res.telemetry.rerank_get_calls as f64 / q,
                masks_delta,
                errs,
            );
            assert_eq!(res.ok_count, n, "{} {mode_label} ok_count", fset.label);
            assert_eq!(errs, 0, "{} {mode_label} errors", fset.label);
        }
        routed_results.push((fset.label, routed_res));
        exhaustive_results.push((fset.label, exh_res));
    }

    let routed_cache = routed_cluster.snapshot_cache_stats().await;
    let exhaustive_cache = exhaustive_cluster.snapshot_cache_stats().await;
    println!(
        "\n768d cache telemetry:\n  routed:     total={}B budget={}B headroom={:.1}% compact_cand={}B compact_rerank={}B l1={}B masks_delta={}\n  exhaustive: total={}B budget={}B headroom={:.1}% compact_cand={}B compact_rerank={}B l1={}B masks_delta={}",
        routed_cache.total_bytes,
        routed_cache.budget_bytes,
        routed_cache.headroom_pct(),
        routed_cache.compact_candidates_bytes,
        routed_cache.compact_rerank_bytes,
        routed_cache.hierarchical_l1_bytes,
        routed_masks_total,
        exhaustive_cache.total_bytes,
        exhaustive_cache.budget_bytes,
        exhaustive_cache.headroom_pct(),
        exhaustive_cache.compact_candidates_bytes,
        exhaustive_cache.compact_rerank_bytes,
        exhaustive_cache.hierarchical_l1_bytes,
        exhaustive_masks_total,
    );

    routed_cluster.shutdown().await;
    exhaustive_cluster.shutdown().await;

    let find_result = |results: &[(&'static str, QueryLoadResult)], label: &str| -> usize {
        results
            .iter()
            .position(|(l, _)| *l == label)
            .expect("filtered selectivity result")
    };
    let routed_100 = &routed_results[find_result(&routed_results, "100% broad")].1;
    let exh_100 = &exhaustive_results[find_result(&exhaustive_results, "100% broad")].1;
    let routed_10 = &routed_results[find_result(&routed_results, "10%")].1;
    let exh_10 = &exhaustive_results[find_result(&exhaustive_results, "10%")].1;
    let routed_1_scattered = &routed_results[find_result(&routed_results, "1% scattered")].1;
    let routed_1_clustered = &routed_results[find_result(&routed_results, "1% clustered")].1;
    let routed_0 = &routed_results[find_result(&routed_results, "0%")].1;

    assert!(
        routed_100.mean_recall_at_10 >= 0.96,
        "expected 768d 100% broad routed recall@10 ({:.3}) >= 0.96",
        routed_100.mean_recall_at_10
    );
    assert!(
        routed_100.mean_recall_at_10 + 0.02 >= exh_100.mean_recall_at_10,
        "expected 768d 100% broad routed recall@10 ({:.3}) within 0.02 of exhaustive ({:.3})",
        routed_100.mean_recall_at_10,
        exh_100.mean_recall_at_10
    );
    assert!(
        routed_100.gets_per_query() * 2.5 < exh_100.gets_per_query(),
        "expected 100% broad routed GETs/q ({:.1}) to avoid expansion waves vs exhaustive ({:.1})",
        routed_100.gets_per_query(),
        exh_100.gets_per_query()
    );
    assert!(
        routed_10.gets_per_query() < exh_10.gets_per_query(),
        "expected 768d 10% routed GETs/q ({:.1}) < exhaustive ({:.1})",
        routed_10.gets_per_query(),
        exh_10.gets_per_query()
    );
    assert!(
        routed_1_scattered.mean_recall_at_10 >= 0.96,
        "768d routed 1% scattered recall@10 {:.3} fell below 0.96",
        routed_1_scattered.mean_recall_at_10
    );
    assert!(
        routed_1_clustered.mean_recall_at_10 >= 0.96,
        "768d routed 1% clustered recall@10 {:.3} fell below 0.96",
        routed_1_clustered.mean_recall_at_10
    );
    assert_eq!(routed_0.telemetry.rerank_get_calls, 0);
    println!(
        "\ne2e_filtered_768d_profile completed in {:.2}s (0% routed p50={:.2}ms p95={:.2}ms GETs/q={:.1})",
        t_total.elapsed().as_secs_f64(),
        routed_0.latency.p50_ms,
        routed_0.latency.p95_ms,
        routed_0.gets_per_query(),
    );
}

#[derive(Clone, Default)]
struct PlannerReportSummary {
    decisions: BTreeMap<String, usize>,
    reasons: BTreeMap<String, usize>,
    packed_est_rows_ub_sum: u64,
    packed_est_pages_sum: usize,
    packed_est_cold_gets_sum: usize,
    packed_est_resident_sum: usize,
    packed_est_count: usize,
    ann_est_pages_sum: usize,
    ann_est_cold_gets_sum: usize,
    ann_est_count: usize,
    actual_pages_sum: u64,
    actual_gets_sum: u64,
    report_count: usize,
}

fn summarize_planner_reports(reports: &[FilteredQueryReport]) -> PlannerReportSummary {
    let mut sum = PlannerReportSummary {
        report_count: reports.len(),
        ..Default::default()
    };
    for r in reports {
        if let Some(d) = r.decision {
            *sum.decisions.entry(d.as_str().to_owned()).or_insert(0) += 1;
        }
        if let Some(reason) = r.reason {
            *sum.reasons.entry(reason.as_str().to_owned()).or_insert(0) += 1;
        }
        if let Some(packed) = r.packed_estimate {
            sum.packed_est_rows_ub_sum += packed.eligible_rows_upper_bound;
            sum.packed_est_pages_sum += packed.pages;
            sum.packed_est_cold_gets_sum += packed.cold_gets;
            sum.packed_est_resident_sum += packed.resident_pages;
            sum.packed_est_count += 1;
        }
        if let Some(ann) = r.ann_estimate {
            sum.ann_est_pages_sum += ann.pages;
            sum.ann_est_cold_gets_sum += ann.cold_gets;
            sum.ann_est_count += 1;
        }
        sum.actual_pages_sum += r.actual.pages;
        sum.actual_gets_sum += r.actual.object_gets;
    }
    sum
}

/// Isolated Step 2 replay benchmarks:
/// - Part A: Adaptive Query Planner (`Ann` vs `Exact` vs `Planner` cold/warm) on identical
///   selective workloads with exact `FilteredQueryReport` telemetry.
/// - Part B: Adaptive Physical Reads (`Force(Ranges)`, `Force(MergedSpans)`, `Force(FullObject)`,
///   `Adaptive`) on `S3SE` ranges over `CalibratedSpacesStore`.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "Step 2 isolated replay benchmarks for adaptive query planner and adaptive physical range reads"]
async fn e2e_planner_and_physical_read_replay() {
    let t_total = Instant::now();
    let _global_bench_lock = lock_global_cache_bench().await;
    let _mask_guard = GlobalMaskConfigGuard::capture();
    let eventual = ReadConsistency::Eventual {
        max_staleness_ms: 30_000,
    };

    // Part A: Adaptive Query Planner isolated replay.
    let cfg = BenchSeedConfig {
        shard_count: 16,
        dimension: 128,
        total_vectors: 8_000,
        l0_clusters: 2,
        l1_per_l0: 2,
        target_posting_bytes: 16_384,
        samples_per_centroid: 16,
        global_tree_groups: 16,
        global_tree_multi_assign: 4,
        shard_concurrency: 16,
        encoding: BulkEncoding::ExRaBitQ4,
        columnar_rerank: Some(VectorStoragePrecision::F16),
        colocated_max_bytes: None,
        seed: 2026_0533,
    };
    let corpus = seed_bench_corpus(&cfg, true, 12).await;

    let planner_cold_opts = ServingOptions {
        cache_bytes: 256 * 1024 * 1024,
        cache_packed_pages: false,
        global_tree_probes: cfg.shard_count,
        centroid_probes: 8,
        l0_probes: 4,
        compact_rerank: Some(16),
        protected_ann_reads: 64,
        cpu_tasks: 16,
        dek_cache: true,
    };
    let planner_warm_opts = ServingOptions {
        cache_packed_pages: true,
        ..planner_cold_opts.clone()
    };

    println!(
        "\n=== Part A: Adaptive Query Planner Replay ({} shards, {}d ExRaBitQ4+F16, {} vectors) ===",
        cfg.shard_count, cfg.dimension, cfg.total_vectors
    );
    println!(
        "{:<14} | {:<18} | {:>9} | {:>8} | {:>8} | {:>8} | {:>7} | {:>10} | {:>11} | {:>11} | {:>12} | Decisions / Reasons",
        "Selectivity",
        "RouteMode",
        "recall@10",
        "p50",
        "p95",
        "GETs/q",
        "Reports",
        "est_rows_ub",
        "Est(P/A pg)",
        "Est(P/A gd)",
        "Act(pg/get)"
    );
    println!("{}", "-".repeat(166));

    let modes = [
        (
            "fixed_ann",
            FilteredQueryRoute::Ann,
            &planner_cold_opts,
            false,
        ),
        (
            "packed_exact",
            FilteredQueryRoute::Exact,
            &planner_cold_opts,
            false,
        ),
        (
            "planner_cold",
            FilteredQueryRoute::Planner,
            &planner_cold_opts,
            false,
        ),
        (
            "planner_warm",
            FilteredQueryRoute::Planner,
            &planner_warm_opts,
            true,
        ),
    ];

    let mut mode_clusters = Vec::with_capacity(modes.len());
    for &(label, route, opts, warm_twice) in &modes {
        let reports = Arc::new(Mutex::new(Vec::<FilteredQueryReport>::new()));
        let captured = Arc::clone(&reports);
        let metrics = Arc::new(Metrics::default());
        metrics.set_filtered_query_observer(Some(Arc::new(move |report| {
            captured.lock().unwrap().push(report);
        })));
        let cluster = BenchCluster::start_with_filtered_route_and_metrics(
            &corpus,
            CalibratedSpacesConfig::spaces_realistic(16, None, None),
            opts,
            cfg.shard_count,
            route,
            metrics,
        )
        .await;
        cluster
            .warm_directory_and_tree(&corpus.filtered_sets[0].queries[..1], eventual)
            .await;
        if warm_twice {
            for fset in corpus
                .filtered_sets
                .iter()
                .filter(|f| matches!(f.label, "10%" | "1% scattered" | "1% clustered" | "0.1%"))
            {
                let _ = run_http1_bench_queries(
                    &cluster,
                    &fset.queries[..2.min(fset.queries.len())],
                    Some(&fset.filter),
                    eventual,
                    1,
                    2.min(fset.queries.len()),
                    true,
                )
                .await;
            }
            cluster.telemetry.reset();
            cluster.batch_telemetry.reset();
        }
        reports.lock().unwrap().clear();
        mode_clusters.push((label, route, cluster, reports));
    }

    let wanted = ["10%", "1% scattered", "1% clustered", "0.1%", "0%"];
    for fset in corpus
        .filtered_sets
        .iter()
        .filter(|f| wanted.contains(&f.label))
    {
        let n = fset.queries.len();
        let mut sel_metrics: BTreeMap<&'static str, (f64, f64, f64, f64)> = BTreeMap::new();
        for (mode_label, route, cluster, reports) in &mode_clusters {
            reports.lock().unwrap().clear();
            let (res, _) = run_http1_bench_queries(
                cluster,
                &fset.queries,
                Some(&fset.filter),
                eventual,
                1,
                n,
                true,
            )
            .await;
            let errs = res.status_429_count + res.status_503_count + res.other_err_count;
            assert_eq!(res.ok_count, n, "{} {mode_label} ok_count", fset.label);
            assert_eq!(errs, 0, "{} {mode_label} errors", fset.label);

            let taken: Vec<FilteredQueryReport> = {
                let mut g = reports.lock().unwrap();
                std::mem::take(&mut *g)
            };
            assert!(
                !taken.is_empty(),
                "{} {mode_label} should emit FilteredQueryReport entries",
                fset.label
            );
            if *route == FilteredQueryRoute::Planner {
                for rep in &taken {
                    assert!(
                        rep.decision.is_some() && rep.reason.is_some(),
                        "{} {mode_label} planner report missing decision/reason: {rep:?}",
                        fset.label
                    );
                }
            }
            if *route == FilteredQueryRoute::Exact {
                assert!(
                    (res.mean_recall_at_10 - 1.0).abs() < 1e-6 || fset.label == "0%",
                    "{} {mode_label} expected 1.000 exact recall, got {:.3}",
                    fset.label,
                    res.mean_recall_at_10
                );
            } else if *route == FilteredQueryRoute::Planner && fset.label != "0%" {
                assert!(
                    res.mean_recall_at_10 >= 0.96,
                    "{} {mode_label} planner recall@10 {:.3} < 0.96",
                    fset.label,
                    res.mean_recall_at_10
                );
            } else if fset.label != "0%" {
                assert!(
                    res.mean_recall_at_10 >= 0.75,
                    "{} {mode_label} recall@10 {:.3} < 0.75",
                    fset.label,
                    res.mean_recall_at_10
                );
            }

            let summary = summarize_planner_reports(&taken);
            let est_rows_ub = summary
                .packed_est_rows_ub_sum
                .checked_div(summary.packed_est_count as u64)
                .unwrap_or(0);
            let p_pg = summary
                .packed_est_pages_sum
                .checked_div(summary.packed_est_count)
                .unwrap_or(0);
            let a_pg = summary
                .ann_est_pages_sum
                .checked_div(summary.ann_est_count)
                .unwrap_or(0);
            let p_cold = summary
                .packed_est_cold_gets_sum
                .checked_div(summary.packed_est_count)
                .unwrap_or(0);
            let a_cold = summary
                .ann_est_cold_gets_sum
                .checked_div(summary.ann_est_count)
                .unwrap_or(0);
            let act_pg = summary.actual_pages_sum as f64 / n.max(1) as f64;
            let act_get = summary.actual_gets_sum as f64 / n.max(1) as f64;
            println!(
                "{:<14} | {:<18} | {:>9.3} | {:>6.2}ms | {:>6.2}ms | {:>8.1} | {:>7} | {:>11} | {:>4}/{:<6} | {:>4}/{:<6} | {:>5.1}/{:<6.1} | {:?} {:?}",
                fset.label,
                mode_label,
                res.mean_recall_at_10,
                res.latency.p50_ms,
                res.latency.p95_ms,
                res.gets_per_query(),
                summary.report_count,
                est_rows_ub,
                p_pg,
                a_pg,
                p_cold,
                a_cold,
                act_pg,
                act_get,
                summary.decisions,
                summary.reasons,
            );
            sel_metrics.insert(
                mode_label,
                (
                    res.latency.p50_ms,
                    res.latency.p95_ms,
                    res.gets_per_query(),
                    res.mean_recall_at_10,
                ),
            );
        }
        let ann = sel_metrics["fixed_ann"];
        let exact = sel_metrics["packed_exact"];
        let ann_valid = fset.label == "0%" || ann.3 >= 0.96;
        let (best_forced_name, best_forced) = if ann_valid && (ann.0, ann.2) < (exact.0, exact.2) {
            ("fixed_ann", ann)
        } else {
            ("packed_exact", exact)
        };
        for planner_label in ["planner_cold", "planner_warm"] {
            let p = sel_metrics[planner_label];
            let status = if p.0 <= best_forced.0 * 1.15 && p.2 <= best_forced.2 + 0.5 {
                "MATCH"
            } else {
                "TRAIL"
            };
            println!(
                "  -> {:<12} vs best_valid_forced ({:<12}): {:<5} | p50={:.2}ms vs {:.2}ms | p95={:.2}ms vs {:.2}ms | GETs/q={:.1} vs {:.1}",
                planner_label,
                best_forced_name,
                status,
                p.0,
                best_forced.0,
                p.1,
                best_forced.1,
                p.2,
                best_forced.2,
            );
        }
    }

    for (_, _, cluster, _) in mode_clusters {
        cluster.shutdown().await;
    }

    // Part B: Adaptive Physical Reads isolated replay over CalibratedSpacesStore (18ms GET RTT).
    println!(
        "\n=== Part B: Adaptive Physical Range Reads Replay (S3SE AES-256-GCM over CalibratedSpacesStore) ==="
    );
    println!(
        "{:<12} | {:<20} | {:>6} | {:>10} | {:>10} | {:>10} | {:>8}",
        "Workload", "Policy", "GETs", "get_ranges", "segments", "bytes_read", "latency"
    );
    println!("{}", "-".repeat(94));

    let crypto_codec = make_test_codec(true);
    let object_key =
        format!("v1/tenants/{TENANT}/indexes/replay-idx/wal/44444444-4444-4444-8444-444444444444");
    let scoped = encryption_context(&object_key).unwrap();
    let key_ctx = KeyContext {
        index: scoped.index.clone(),
        object_key: scoped.object_key.clone(),
    };
    let payload_len = CHUNK_BYTES * 11 + 2048;
    let mut payload = vec![0u8; payload_len];
    let mut rng = XorShift64(0x5333_5345_2026);
    for chunk in payload.chunks_mut(8) {
        let v = rng.next_u64().to_le_bytes();
        let take = chunk.len();
        chunk.copy_from_slice(&v[..take]);
    }
    let encoded = crypto_codec.encrypt(&key_ctx, &payload).await.unwrap();
    let info = inspect_envelope(&encoded).unwrap();
    assert_eq!(info.chunks.len(), 12);
    let header_sha256: [u8; 32] = Sha256::digest(&encoded[..info.header_bytes as usize]).into();
    let target = VerifiedRangeTarget {
        expected_bytes: encoded.len() as u64,
        expected_header_sha256: Some(header_sha256),
    };

    let spaces_store =
        CalibratedSpacesStore::new(CalibratedSpacesConfig::spaces_realistic(1, None, None));
    let obj_path = Path::from(object_key.as_str());
    spaces_store
        .put(&obj_path, PutPayload::from_bytes(encoded))
        .await
        .unwrap();
    let store_telemetry = spaces_store.telemetry();

    let chunk_slice = |idx: usize| -> Range<usize> {
        let start = idx * CHUNK_BYTES + 32;
        start..(start + 256)
    };
    let sparse_ranges = vec![chunk_slice(1), chunk_slice(8)];
    let medium_ranges = vec![
        chunk_slice(1),
        chunk_slice(2),
        chunk_slice(6),
        chunk_slice(7),
    ];
    let dense_ranges: Vec<Range<usize>> = [0, 1, 2, 3, 4, 7, 8, 9, 10, 11]
        .into_iter()
        .map(chunk_slice)
        .collect();

    // Warm verified envelope header cache once before comparing data range read strategies.
    let _ = crypto_codec
        .open_plaintext_ranges_verified_with_policy(
            &scoped,
            &spaces_store,
            &obj_path,
            &target,
            &sparse_ranges[..1],
            PhysicalReadPolicy::Adaptive,
        )
        .await
        .unwrap();

    for (workload_label, ranges, expected_segments) in [
        ("sparse", sparse_ranges.as_slice(), 2u64),
        ("medium_gap", medium_ranges.as_slice(), 2u64),
        ("dense_tail", dense_ranges.as_slice(), 1u64),
    ] {
        let mut adaptive_metrics = None;
        let mut ranges_bytes = None;
        for (policy_label, policy) in [
            (
                "Force(Ranges)",
                PhysicalReadPolicy::Force(PhysicalReadStrategy::Ranges),
            ),
            (
                "Force(MergedSpans)",
                PhysicalReadPolicy::Force(PhysicalReadStrategy::MergedSpans),
            ),
            (
                "Force(FullObject)",
                PhysicalReadPolicy::Force(PhysicalReadStrategy::FullObject),
            ),
            ("Adaptive", PhysicalReadPolicy::Adaptive),
        ] {
            store_telemetry.reset();
            let t0 = Instant::now();
            let got = crypto_codec
                .open_plaintext_ranges_verified_with_policy(
                    &scoped,
                    &spaces_store,
                    &obj_path,
                    &target,
                    ranges,
                    policy,
                )
                .await
                .unwrap();
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
            assert_eq!(got.len(), ranges.len());
            for (slice, r) in got.iter().zip(ranges) {
                assert_eq!(slice.as_ref(), &payload[r.clone()]);
            }
            let snap = store_telemetry.snapshot();
            println!(
                "{:<12} | {:<20} | {:>6} | {:>10} | {:>10} | {:>10} | {:>6.2}ms",
                workload_label,
                policy_label,
                snap.get_calls,
                snap.get_ranges_calls,
                snap.get_ranges_segments,
                snap.bytes_read,
                elapsed_ms,
            );
            assert_eq!(
                snap.get_calls, 0,
                "{workload_label}/{policy_label} warm header cache should skip header GETs"
            );
            assert_eq!(
                snap.get_ranges_calls, 1,
                "{workload_label}/{policy_label} single batched get_ranges call"
            );
            if matches!(
                policy,
                PhysicalReadPolicy::Force(PhysicalReadStrategy::Ranges)
            ) {
                ranges_bytes = Some(snap.bytes_read);
            }
            if matches!(policy, PhysicalReadPolicy::Adaptive) {
                adaptive_metrics = Some((snap.get_ranges_segments, snap.bytes_read));
            }
        }
        let (ad_seg, ad_bytes) = adaptive_metrics.expect("adaptive measurement");
        assert_eq!(
            ad_seg, expected_segments,
            "{workload_label} Adaptive segments mismatch"
        );
        if workload_label == "sparse" {
            assert_eq!(
                ad_bytes,
                ranges_bytes.unwrap(),
                "sparse Adaptive should avoid tail overread"
            );
        }
    }

    verify_adaptive_physical_read_fallbacks(CalibratedSpacesConfig::spaces_realistic(
        1, None, None,
    ))
    .await;

    println!(
        "\ne2e_planner_and_physical_read_replay completed in {:.2}s",
        t_total.elapsed().as_secs_f64()
    );
}

#[derive(Clone, Copy, Debug)]
enum FaultyRangeMode {
    TruncateRangeSlice,
    DropLastRangeSlice,
    TruncateHeaderGet,
}

#[derive(Debug)]
struct FaultyRangeStore {
    inner: Arc<InMemory>,
    mode: FaultyRangeMode,
}

impl fmt::Display for FaultyRangeStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("FaultyRangeStore")
    }
}

#[async_trait]
impl ObjectStore for FaultyRangeStore {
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
        let res = self.inner.get_opts(location, options).await?;
        if matches!(self.mode, FaultyRangeMode::TruncateHeaderGet) {
            let meta = res.meta.clone();
            let attributes = res.attributes.clone();
            let mut bytes = res.bytes().await?.to_vec();
            bytes.truncate(bytes.len().min(8));
            let truncated = Bytes::from(bytes);
            return Ok(GetResult {
                range: 0..(truncated.len() as u64),
                payload: object_store::GetResultPayload::Stream(Box::pin(futures::stream::once(
                    async move { Ok(truncated) },
                ))),
                meta,
                attributes,
                extensions: Default::default(),
            });
        }
        Ok(res)
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        let mut slices = self.inner.get_ranges(location, ranges).await?;
        match self.mode {
            FaultyRangeMode::TruncateRangeSlice => {
                if let Some(first) = slices.first_mut()
                    && !first.is_empty()
                {
                    *first = first.slice(..first.len() - 1);
                }
            }
            FaultyRangeMode::DropLastRangeSlice => {
                slices.pop();
            }
            FaultyRangeMode::TruncateHeaderGet => {}
        }
        Ok(slices)
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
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

async fn verify_adaptive_physical_read_fallbacks(store_cfg: CalibratedSpacesConfig) {
    let keys = Arc::new(
        LocalKeyManager::new(
            TENANT.into(),
            "e2e-adaptive-fallback-kek-v1".into(),
            SecretKey::new([0x42; 32]),
        )
        .unwrap(),
    );
    let make_codec = |cost_model: PhysicalReadCostModel| {
        EnvelopeCodec::with_cpu_budget(keys.clone(), Arc::new(Semaphore::new(64)))
            .with_physical_read_cost_model(cost_model)
    };
    let object_key = format!(
        "v1/tenants/{TENANT}/indexes/fallback-idx/wal/55555555-5555-4555-8555-555555555555"
    );
    let scoped = encryption_context(&object_key).unwrap();
    let key_ctx = KeyContext {
        index: scoped.index.clone(),
        object_key: scoped.object_key.clone(),
    };
    let payload_len = CHUNK_BYTES * 11 + 2048;
    let mut payload = vec![0u8; payload_len];
    let mut rng = XorShift64(0x2026_0915);
    for chunk in payload.chunks_mut(8) {
        let v = rng.next_u64().to_le_bytes();
        let take = chunk.len();
        chunk.copy_from_slice(&v[..take]);
    }
    let default_codec = make_codec(PhysicalReadCostModel::default());
    let encoded = default_codec.encrypt(&key_ctx, &payload).await.unwrap();
    let encoded_len = encoded.len() as u64;
    let info = inspect_envelope(&encoded).unwrap();
    assert_eq!(info.chunks.len(), 12);
    let header_sha256: [u8; 32] = Sha256::digest(&encoded[..info.header_bytes as usize]).into();
    let target = VerifiedRangeTarget {
        expected_bytes: encoded_len,
        expected_header_sha256: Some(header_sha256),
    };

    let spaces_store = CalibratedSpacesStore::new(store_cfg);
    let obj_path = Path::from(object_key.as_str());
    spaces_store
        .put(&obj_path, PutPayload::from_bytes(encoded.clone()))
        .await
        .unwrap();
    let telemetry = spaces_store.telemetry();

    let chunk_slice = |idx: usize| -> Range<usize> {
        let start = idx * CHUNK_BYTES + 32;
        start..(start + 256)
    };
    let sparse_ranges = vec![chunk_slice(1), chunk_slice(8)];
    let medium_ranges = vec![
        chunk_slice(1),
        chunk_slice(2),
        chunk_slice(6),
        chunk_slice(7),
    ];
    let dense_ranges: Vec<Range<usize>> = [0, 1, 2, 3, 4, 7, 8, 9, 10, 11]
        .into_iter()
        .map(chunk_slice)
        .collect();

    // 1. Default Adaptive promotes dense_ranges to FullObject (1 segment).
    let _ = default_codec
        .open_plaintext_ranges_verified(
            &scoped,
            &spaces_store,
            &obj_path,
            &target,
            &sparse_ranges[..1],
        )
        .await
        .unwrap();
    telemetry.reset();
    let full_got = default_codec
        .open_plaintext_ranges_verified(&scoped, &spaces_store, &obj_path, &target, &dense_ranges)
        .await
        .unwrap();
    for (slice, r) in full_got.iter().zip(&dense_ranges) {
        assert_eq!(slice.as_ref(), &payload[r.clone()]);
    }
    let full_snap = telemetry.snapshot();
    assert_eq!(full_snap.get_calls, 0);
    assert_eq!(full_snap.get_ranges_calls, 1);
    assert_eq!(full_snap.get_ranges_segments, 1);

    // 2. Full-object admission budget exceeded falls back from FullObject (1 segment) to MergedSpans (2 segments).
    let budget_codec = make_codec(PhysicalReadCostModel {
        max_full_object_read_bytes: encoded_len - 1,
        ..PhysicalReadCostModel::default()
    });
    let _ = budget_codec
        .open_plaintext_ranges_verified(
            &scoped,
            &spaces_store,
            &obj_path,
            &target,
            &sparse_ranges[..1],
        )
        .await
        .unwrap();
    telemetry.reset();
    let budget_got = budget_codec
        .open_plaintext_ranges_verified(&scoped, &spaces_store, &obj_path, &target, &dense_ranges)
        .await
        .unwrap();
    for (slice, r) in budget_got.iter().zip(&dense_ranges) {
        assert_eq!(slice.as_ref(), &payload[r.clone()]);
    }
    let budget_snap = telemetry.snapshot();
    assert_eq!(budget_snap.get_calls, 0);
    assert_eq!(budget_snap.get_ranges_calls, 1);
    assert_eq!(
        budget_snap.get_ranges_segments, 2,
        "full-object budget exceeded should fall back to MergedSpans"
    );
    assert!(
        budget_snap.bytes_read < full_snap.bytes_read,
        "MergedSpans fallback ({}) should skip gap chunk vs FullObject ({})",
        budget_snap.bytes_read,
        full_snap.bytes_read
    );

    // 3. Single-chunk span budget falls back from MergedSpans (2 spans) to Ranges (4 segments).
    let single_chunk_codec = make_codec(PhysicalReadCostModel {
        max_coalesced_span_bytes: CHUNK_BYTES as u64,
        ..PhysicalReadCostModel::default()
    });
    let _ = single_chunk_codec
        .open_plaintext_ranges_verified(
            &scoped,
            &spaces_store,
            &obj_path,
            &target,
            &sparse_ranges[..1],
        )
        .await
        .unwrap();
    telemetry.reset();
    let single_got = single_chunk_codec
        .open_plaintext_ranges_verified(&scoped, &spaces_store, &obj_path, &target, &medium_ranges)
        .await
        .unwrap();
    for (slice, r) in single_got.iter().zip(&medium_ranges) {
        assert_eq!(slice.as_ref(), &payload[r.clone()]);
    }
    let single_snap = telemetry.snapshot();
    assert_eq!(single_snap.get_calls, 0);
    assert_eq!(single_snap.get_ranges_calls, 1);
    assert_eq!(
        single_snap.get_ranges_segments, 4,
        "single-chunk span budget should fall back to Ranges"
    );

    // 4. Truncated response and missing-slice response fail closed under PhysicalReadPolicy::Adaptive.
    for (mode, expected_msg) in [
        (
            FaultyRangeMode::TruncateRangeSlice,
            "object store range length mismatch",
        ),
        (
            FaultyRangeMode::DropLastRangeSlice,
            "object store range count mismatch",
        ),
    ] {
        let mem = Arc::new(InMemory::new());
        mem.put(&obj_path, PutPayload::from_bytes(encoded.clone()))
            .await
            .unwrap();
        let faulty = FaultyRangeStore { inner: mem, mode };
        let codec = make_codec(PhysicalReadCostModel::default());
        for (label, ranges) in [
            ("sparse", sparse_ranges.as_slice()),
            ("medium", medium_ranges.as_slice()),
            ("dense", dense_ranges.as_slice()),
        ] {
            let err = codec
                .open_plaintext_ranges_verified_with_policy(
                    &scoped,
                    &faulty,
                    &obj_path,
                    &target,
                    ranges,
                    PhysicalReadPolicy::Adaptive,
                )
                .await
                .unwrap_err();
            assert!(
                matches!(err, Error::Corrupt(ref msg) if msg == expected_msg),
                "{label} Adaptive faulty range unexpected error: {err:?}"
            );
        }
    }

    let hdr_mem = Arc::new(InMemory::new());
    hdr_mem
        .put(&obj_path, PutPayload::from_bytes(encoded))
        .await
        .unwrap();
    let hdr_faulty = FaultyRangeStore {
        inner: hdr_mem,
        mode: FaultyRangeMode::TruncateHeaderGet,
    };
    let hdr_codec = make_codec(PhysicalReadCostModel::default());
    let hdr_err = hdr_codec
        .open_plaintext_ranges_verified_with_policy(
            &scoped,
            &hdr_faulty,
            &obj_path,
            &target,
            &sparse_ranges,
            PhysicalReadPolicy::Adaptive,
        )
        .await
        .unwrap_err();
    assert!(
        matches!(hdr_err, Error::Corrupt(_)),
        "cold header truncation under Adaptive should fail closed with Corrupt, got {hdr_err:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn e2e_adaptive_physical_read_fallbacks() {
    verify_adaptive_physical_read_fallbacks(CalibratedSpacesConfig::zero_rtt_cpu_profile(1)).await;
}

/// Benchmarks `LoadedGlobalReadTree::route_shards` latency across the 512-shard inline/heap
/// boundary (`[511, 512, 513, 768, 1024]`) for both warm summaries and missing-summary fallback.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "Benchmarks GlobalReadTree routing latency across 511..1024 inline/heap shard boundary"]
async fn e2e_routing_cost_across_512_boundary() {
    let dim = 64usize;
    let probes = 8usize;
    let iters = 20_000usize;
    println!(
        "\n=== GlobalReadTree Routing Cost Across 512-Shard Inline Boundary (probes={probes}, iters={iters}) ==="
    );
    println!(
        "{:<8} | {:<10} | {:>12} | {:>12}",
        "Shards", "Bitset", "Warm (us/q)", "Fallback (us/q)"
    );
    println!("{}", "-".repeat(52));

    let mut rng = XorShift64(0x1024_0512_2026);
    let mut query: Vec<f32> = (0..dim).map(|_| rng.next_signed_f32()).collect();
    normalize_l2(&mut query);

    for &shard_count in &[511usize, 512, 513, 768, 1024] {
        let l0_count = shard_count.max(32);
        let mut centers = Vec::with_capacity(l0_count);
        let mut routing = Vec::with_capacity(l0_count);
        for g in 0..l0_count {
            let mut v = vec![0.0_f64; dim];
            v[g % dim] = 1.0 + (g / dim) as f64 * 0.1;
            centers.push(v);
            routing.push(vec![
                g % shard_count,
                (g + 7) % shard_count,
                (g + 31) % shard_count,
            ]);
        }
        let shard_ids: Vec<IndexId> = (0..shard_count)
            .map(|i| IndexId {
                tenant: TENANT.into(),
                index: format!("s{i:04}"),
            })
            .collect();
        let warm_tree = LoadedGlobalReadTree {
            manifest: GlobalReadTreeManifest {
                format_version: GLOBAL_READ_TREE_FORMAT_VERSION,
                tenant: TENANT.into(),
                logical_index: "idx-routing-bench".into(),
                shard_count,
                shard_ids: shard_ids.clone(),
                l0_count,
                l0_centers: Vec::new(),
                coarse_shard_routing: routing,
                shard_manifest_digests: Vec::new(),
                shard_rep_counts: Vec::new(),
                shard_rep_objects: Vec::new(),
                partition_map_version: None,
                partition_map_digest: None,
                created_at_ms: 1,
            },
            l0_centers_f32: FlatCentersF32::from_f64_rows(&centers),
            l0_centers: centers.clone(),
        };
        let fallback_tree = LoadedGlobalReadTree {
            manifest: GlobalReadTreeManifest {
                format_version: GLOBAL_READ_TREE_FORMAT_VERSION,
                tenant: TENANT.into(),
                logical_index: "idx-routing-bench".into(),
                shard_count,
                shard_ids,
                l0_count,
                l0_centers: Vec::new(),
                coarse_shard_routing: vec![Vec::new(); l0_count],
                shard_manifest_digests: Vec::new(),
                shard_rep_counts: Vec::new(),
                shard_rep_objects: Vec::new(),
                partition_map_version: None,
                partition_map_digest: None,
                created_at_ms: 1,
            },
            l0_centers_f32: FlatCentersF32::from_f64_rows(&centers),
            l0_centers: centers,
        };

        let mut warm_chk = 0usize;
        let t_warm = Instant::now();
        for _ in 0..iters {
            let got =
                warm_tree.route_shards_with_ratio(Metric::Cosine, &query, probes, f64::INFINITY);
            assert_eq!(got.len(), probes);
            warm_chk = warm_chk.wrapping_add(got[0]);
        }
        let warm_us = t_warm.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let mut fb_chk = 0usize;
        let t_fb = Instant::now();
        for _ in 0..iters {
            let got = fallback_tree.route_shards_with_ratio(
                Metric::Cosine,
                &query,
                probes,
                f64::INFINITY,
            );
            assert_eq!(got.len(), probes);
            fb_chk = fb_chk.wrapping_add(got[0]);
        }
        let fb_us = t_fb.elapsed().as_secs_f64() * 1e6 / iters as f64;
        std::hint::black_box((warm_chk, fb_chk));

        let bitset_kind = if shard_count <= 512 { "inline" } else { "heap" };
        println!(
            "{:<8} | {:<10} | {:>12.3} | {:>12.3}",
            shard_count, bitset_kind, warm_us, fb_us
        );
    }
}

/// Regression replay for Wave 32-33 post-burst recovery and warm 0%-match zero-GET caching:
///   warm unfiltered sweep -> warm 0%-match burst -> broad/selective filtered burst -> post-burst warm sweep.
/// Validates that:
///   1) repeated 0%-match planner queries incur 0 storage GETs once warmed (`canonical_view_for_planning`), and
///   2) `hierarchical_l1_partitions` Bulk eviction protects compact rerank floor so post-burst QPS recovers >= 80%.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "Post-burst warm recovery and 0%-match planner caching replay"]
async fn e2e_post_burst_warm_recovery_profile() {
    let t_total = Instant::now();
    let _global_bench_lock = lock_global_cache_bench().await;
    let _mask_guard = GlobalMaskConfigGuard::capture();
    let eventual = ReadConsistency::Eventual {
        max_staleness_ms: 30_000,
    };
    let cfg = BenchSeedConfig {
        shard_count: 32,
        dimension: 768,
        total_vectors: 12_000,
        l0_clusters: 2,
        l1_per_l0: 2,
        target_posting_bytes: 32_768,
        samples_per_centroid: 16,
        global_tree_groups: 32,
        global_tree_multi_assign: 4,
        shard_concurrency: 16,
        encoding: BulkEncoding::ExRaBitQ4,
        columnar_rerank: Some(VectorStoragePrecision::F16),
        colocated_max_bytes: None,
        seed: 2026_0768,
    };
    let corpus = seed_bench_corpus(&cfg, true, 16).await;

    let opts = ServingOptions {
        cache_bytes: 32 * 1024 * 1024,
        cache_packed_pages: false,
        global_tree_probes: 8,
        centroid_probes: 4,
        l0_probes: 2,
        compact_rerank: Some(16),
        protected_ann_reads: 64,
        cpu_tasks: 16,
        dek_cache: true,
    };
    let cluster = BenchCluster::start_with_filtered_route_and_metrics(
        &corpus,
        CalibratedSpacesConfig::spaces_realistic(16, None, None),
        &opts,
        cfg.shard_count,
        FilteredQueryRoute::Planner,
        Arc::new(Metrics::default()),
    )
    .await;

    let unfiltered = corpus
        .filtered_sets
        .iter()
        .find(|f| f.label == "100% broad")
        .map(|f| f.queries.as_slice())
        .expect("100% broad query set for unfiltered sweeps");
    assert!(
        !unfiltered.is_empty(),
        "expected non-empty 100% broad query set"
    );

    cluster.warm_directory_and_tree(unfiltered, eventual).await;
    let pre_masks_before = SnapshotCache::prescore_filter_masks_applied_total();
    let (pre_warm, _) =
        run_http1_bench_queries(&cluster, unfiltered, None, eventual, 8, 48, true).await;
    let pre_masks =
        SnapshotCache::prescore_filter_masks_applied_total().saturating_sub(pre_masks_before);
    let pre_cache = cluster.snapshot_cache_stats().await;
    let pre_errs = pre_warm.status_429_count + pre_warm.status_503_count + pre_warm.other_err_count;
    assert_eq!(pre_warm.ok_count, 48, "pre-burst warm ok_count");
    assert_eq!(pre_errs, 0, "pre-burst warm errors");

    let zero_set = corpus
        .filtered_sets
        .iter()
        .find(|f| f.label == "0%")
        .expect("0% filtered query set");
    let (zero_probe, _) = run_http1_bench_queries(
        &cluster,
        &zero_set.queries[..1],
        Some(&zero_set.filter),
        eventual,
        1,
        1,
        true,
    )
    .await;
    assert_eq!(zero_probe.ok_count, 1, "zero-match warmup ok");

    let zero_masks_before = SnapshotCache::prescore_filter_masks_applied_total();
    let (zero_burst, _) = run_http1_bench_queries(
        &cluster,
        &zero_set.queries,
        Some(&zero_set.filter),
        eventual,
        8,
        16,
        true,
    )
    .await;
    let zero_masks =
        SnapshotCache::prescore_filter_masks_applied_total().saturating_sub(zero_masks_before);
    let zero_cache = cluster.snapshot_cache_stats().await;
    let zero_errs =
        zero_burst.status_429_count + zero_burst.status_503_count + zero_burst.other_err_count;
    assert_eq!(zero_burst.ok_count, 16, "zero-match burst ok_count");
    assert_eq!(zero_errs, 0, "zero-match burst errors");
    assert_eq!(
        zero_burst.telemetry.total_get_ops(),
        0,
        "warm 0%-match burst should incur 0 S3 GET ops, got {} (full={} range={} ranges={})",
        zero_burst.telemetry.total_get_ops(),
        zero_burst.telemetry.get_calls,
        zero_burst.telemetry.get_range_calls,
        zero_burst.telemetry.get_ranges_calls
    );

    println!(
        "\n=== Post-Burst Warm Recovery Replay ({} shards, {}d ExRaBitQ4+F16, cache=32MiB) ===",
        cfg.shard_count, cfg.dimension
    );
    println!(
        "{:<18} | {:>5} | {:>5} | {:>8} | {:>8} | {:>8} | {:>8} | {:>11} | {:>9} | {:>9} | {:>7} | {:>10} | {:>10} | {:>7} | {:>9} | {:>9} | {:>9}",
        "Phase",
        "ok",
        "errs",
        "QPS",
        "p50",
        "p95",
        "GETs/q",
        "phys_GETs/q",
        "rtt_ops/q",
        "GETs_tot",
        "masks",
        "tot_B",
        "budget_B",
        "head%",
        "cand_B",
        "rerank_B",
        "l1_B"
    );
    println!("{}", "-".repeat(188));
    let print_phase = |phase: &str,
                       res: &QueryLoadResult,
                       errs: usize,
                       masks_delta: u64,
                       stats: SnapshotCacheStatsSnapshot| {
        println!(
            "{:<18} | {:>5} | {:>5} | {:>8.1} | {:>6.2}ms | {:>6.2}ms | {:>8.2} | {:>11.2} | {:>9.2} | {:>9} | {:>7} | {:>10} | {:>10} | {:>6.1}% | {:>9} | {:>9} | {:>9}",
            phase,
            res.ok_count,
            errs,
            res.qps,
            res.latency.p50_ms,
            res.latency.p95_ms,
            res.gets_per_query(),
            res.physical_gets_per_query(),
            res.rtt_ops_per_query(),
            res.telemetry.total_get_ops(),
            masks_delta,
            stats.total_bytes,
            stats.budget_bytes,
            stats.headroom_pct(),
            stats.compact_candidates_bytes,
            stats.compact_rerank_bytes,
            stats.hierarchical_l1_bytes,
        );
    };
    print_phase("pre_warm_unfilt", &pre_warm, pre_errs, pre_masks, pre_cache);
    print_phase(
        "warm_zero_burst",
        &zero_burst,
        zero_errs,
        zero_masks,
        zero_cache,
    );

    for wanted_label in ["100% broad", "10%", "1% clustered"] {
        let fset = corpus
            .filtered_sets
            .iter()
            .find(|f| f.label == wanted_label)
            .unwrap_or_else(|| panic!("missing filtered set {wanted_label}"));
        let masks_before = SnapshotCache::prescore_filter_masks_applied_total();
        let (burst_res, _) = run_http1_bench_queries(
            &cluster,
            &fset.queries,
            Some(&fset.filter),
            eventual,
            8,
            32,
            true,
        )
        .await;
        let masks_delta =
            SnapshotCache::prescore_filter_masks_applied_total().saturating_sub(masks_before);
        let phase_cache = cluster.snapshot_cache_stats().await;
        let burst_errs =
            burst_res.status_429_count + burst_res.status_503_count + burst_res.other_err_count;
        print_phase(
            wanted_label,
            &burst_res,
            burst_errs,
            masks_delta,
            phase_cache,
        );
        assert_eq!(burst_res.ok_count, 32, "{wanted_label} burst ok_count");
        assert_eq!(burst_errs, 0, "{wanted_label} burst errors");
    }

    let post_masks_before = SnapshotCache::prescore_filter_masks_applied_total();
    let (post_warm, _) =
        run_http1_bench_queries(&cluster, unfiltered, None, eventual, 8, 48, true).await;
    let post_masks =
        SnapshotCache::prescore_filter_masks_applied_total().saturating_sub(post_masks_before);
    let post_cache = cluster.snapshot_cache_stats().await;
    let post_errs =
        post_warm.status_429_count + post_warm.status_503_count + post_warm.other_err_count;
    print_phase(
        "post_burst_warm",
        &post_warm,
        post_errs,
        post_masks,
        post_cache,
    );
    assert_eq!(post_warm.ok_count, 48, "post-burst warm ok_count");
    assert_eq!(post_errs, 0, "post-burst warm errors");
    assert!(
        post_warm.qps >= pre_warm.qps * 0.80,
        "post-burst QPS {:.1} dropped below 80% of pre-burst QPS {:.1}",
        post_warm.qps,
        pre_warm.qps
    );
    assert!(
        post_cache.total_bytes <= post_cache.budget_bytes,
        "post-burst total_bytes {} exceeded budget_bytes {}",
        post_cache.total_bytes,
        post_cache.budget_bytes
    );
    assert!(
        post_cache.headroom_pct() >= 15.0,
        "post-burst memory headroom {:.1}% fell below 15.0% (total={}B budget={}B)",
        post_cache.headroom_pct(),
        post_cache.total_bytes,
        post_cache.budget_bytes
    );

    cluster.shutdown().await;
    println!(
        "\ne2e_post_burst_warm_recovery_profile completed in {:.2}s (post/pre={:.2}x, headroom={:.1}%)",
        t_total.elapsed().as_secs_f64(),
        post_warm.qps / pre_warm.qps.max(1e-6),
        post_cache.headroom_pct(),
    );
}

async fn post_native_json(client: &reqwest::Client, url: &str, body: Value) {
    let payload = Bytes::from(serde_json::to_vec(&body).unwrap());
    let resp = client
        .post(url)
        .header("authorization", format!("Bearer {BEARER_TOKEN}"))
        .header("content-type", "application/json")
        .body(payload)
        .send()
        .await
        .unwrap();
    let status = resp.status().as_u16();
    let resp_bytes = resp.bytes().await.unwrap();
    assert_eq!(
        status,
        200,
        "POST {url} failed with {status}: {}",
        String::from_utf8_lossy(&resp_bytes)
    );
}

async fn query_raw_top_k_hits(
    client: &reqwest::Client,
    cluster: &BenchCluster,
    queries: &[QueryCase],
    top_k: usize,
    filter: Option<&Value>,
    consistency: ReadConsistency,
) -> (QueryLoadResult, Vec<Vec<String>>) {
    let url = format!("http://{}/v1/namespaces/{NAMESPACE}/query", cluster.addr);
    let auth = format!("Bearer {BEARER_TOKEN}");
    cluster.telemetry.reset();
    cluster.batch_telemetry.reset();
    let start = Instant::now();
    let mut latencies_us = Vec::with_capacity(queries.len());
    let mut hit_lists = Vec::with_capacity(queries.len());
    let mut ok_count = 0usize;
    let mut status_429_count = 0usize;
    let mut status_503_count = 0usize;
    let mut other_err_count = 0usize;
    let mut recall_sum = 0.0_f64;
    for q in queries {
        let body = build_filtered_query_payload(&q.vector, top_k, consistency, filter);
        let t0 = Instant::now();
        let resp = client
            .post(&url)
            .header("authorization", auth.as_str())
            .header("content-type", "application/json")
            .body(body)
            .send()
            .await
            .unwrap();
        let status = resp.status().as_u16();
        let resp_bytes = resp.bytes().await.unwrap();
        let elapsed_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        match status {
            200 => {
                ok_count += 1;
                latencies_us.push(elapsed_us);
                let hits = extract_hit_keys(&resp_bytes);
                let norm_hits: Vec<String> = hits
                    .iter()
                    .map(|k| normalize_doc_key(k).to_owned())
                    .collect();
                recall_sum += recall_at_k(&norm_hits, &q.ground_truth_top10);
                hit_lists.push(hits);
            }
            429 => status_429_count += 1,
            503 => status_503_count += 1,
            _ => other_err_count += 1,
        }
    }
    let elapsed = start.elapsed();
    let telemetry = cluster.telemetry.snapshot();
    let _ = cluster.batch_telemetry.snapshot();
    let result = QueryLoadResult {
        protocol: HttpProtocol::Http1,
        ok_count,
        status_429_count,
        status_503_count,
        other_err_count,
        elapsed,
        qps: ok_count as f64 / elapsed.as_secs_f64().max(1e-6),
        latency: summarize_latencies_us(latencies_us),
        mean_recall_at_10: if ok_count > 0 {
            recall_sum / ok_count as f64
        } else {
            0.0
        },
        telemetry,
    };
    (result, hit_lists)
}

fn parse_test_s3v_filter(input: &Value) -> s3v_filter::Filter {
    fn parse_scalar_list(val: &Value) -> Vec<Value> {
        val.as_array().expect("filter list must be array").clone()
    }
    fn parse_num(val: &Value) -> serde_json::Number {
        val.as_number()
            .expect("numeric filter requires number")
            .clone()
    }
    let obj = input
        .as_object()
        .filter(|m| !m.is_empty())
        .expect("filter must be nonempty object");
    let mut filters = Vec::new();
    for (field, value) in obj {
        if matches!(field.as_str(), "$and" | "$or") {
            let arr = value
                .as_array()
                .filter(|a| !a.is_empty())
                .expect("logical filter requires nonempty array");
            let nested: Vec<_> = arr.iter().map(parse_test_s3v_filter).collect();
            filters.push(if field == "$and" {
                s3v_filter::Filter::And { filters: nested }
            } else {
                s3v_filter::Filter::Or { filters: nested }
            });
        } else if let Some(ops) = value.as_object() {
            assert!(!ops.is_empty(), "operator object must be nonempty");
            for (op, op_val) in ops {
                let parsed = match op.as_str() {
                    "$eq" => {
                        if let Value::Number(num) = op_val {
                            s3v_filter::Filter::NumericEq {
                                field: field.clone(),
                                value: num.clone(),
                            }
                        } else {
                            s3v_filter::Filter::Eq {
                                field: field.clone(),
                                value: op_val.clone(),
                            }
                        }
                    }
                    "$ne" => {
                        if let Value::Number(num) = op_val {
                            s3v_filter::Filter::NumericNe {
                                field: field.clone(),
                                value: num.clone(),
                            }
                        } else {
                            s3v_filter::Filter::Ne {
                                field: field.clone(),
                                value: op_val.clone(),
                            }
                        }
                    }
                    "$gt" => s3v_filter::Filter::Gt {
                        field: field.clone(),
                        value: parse_num(op_val),
                    },
                    "$gte" => s3v_filter::Filter::Gte {
                        field: field.clone(),
                        value: parse_num(op_val),
                    },
                    "$lt" => s3v_filter::Filter::Lt {
                        field: field.clone(),
                        value: parse_num(op_val),
                    },
                    "$lte" => s3v_filter::Filter::Lte {
                        field: field.clone(),
                        value: parse_num(op_val),
                    },
                    "$in" => s3v_filter::Filter::In {
                        field: field.clone(),
                        values: parse_scalar_list(op_val),
                    },
                    "$nin" => s3v_filter::Filter::Nin {
                        field: field.clone(),
                        values: parse_scalar_list(op_val),
                    },
                    "$exists" => s3v_filter::Filter::Exists {
                        field: field.clone(),
                        exists: op_val.as_bool().expect("$exists requires boolean"),
                    },
                    other => panic!("unsupported test filter operator {other}"),
                };
                filters.push(parsed);
            }
        } else if let Value::Number(num) = value {
            filters.push(s3v_filter::Filter::NumericEq {
                field: field.clone(),
                value: num.clone(),
            });
        } else {
            filters.push(s3v_filter::Filter::Eq {
                field: field.clone(),
                value: value.clone(),
            });
        }
    }
    let filter = if filters.len() == 1 {
        filters.remove(0)
    } else {
        s3v_filter::Filter::And { filters }
    };
    s3v_filter::validate_filter(&filter).expect("valid test filter");
    filter
}

fn oracle_matches_filter(filter: &s3v_filter::Filter, metadata: &Value) -> bool {
    let map: BTreeMap<String, Value> = metadata
        .as_object()
        .map(|obj| obj.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
        .unwrap_or_default();
    s3v_filter::matches(filter, &map)
}

fn assert_filtered_query_reports_match_route(
    phase: &str,
    filter_label: &str,
    mode_label: &str,
    route: FilteredQueryRoute,
    min_reports: usize,
    reports: &[FilteredQueryReport],
) {
    assert!(
        reports.len() >= min_reports,
        "{filter_label} {mode_label} {phase} expected >= {min_reports} FilteredQueryReport entries, got {}",
        reports.len()
    );
    for rep in reports {
        match route {
            FilteredQueryRoute::Exact => {
                assert_eq!(
                    rep.route,
                    ExecutedFilterRoute::PackedExact,
                    "{filter_label} {mode_label} {phase} expected PackedExact report route: {rep:?}"
                );
            }
            FilteredQueryRoute::Ann => {
                assert_eq!(
                    rep.route,
                    ExecutedFilterRoute::FixedAnn,
                    "{filter_label} {mode_label} {phase} expected FixedAnn report route: {rep:?}"
                );
            }
            FilteredQueryRoute::Planner => {
                assert!(
                    rep.decision.is_some() && rep.reason.is_some(),
                    "{filter_label} {mode_label} {phase} planner report missing decision/reason: {rep:?}"
                );
                let expected_exec = match rep.decision.expect("checked is_some") {
                    QueryRouteDecision::PackedExact => ExecutedFilterRoute::PackedExact,
                    QueryRouteDecision::FilteredAnn => ExecutedFilterRoute::FixedAnn,
                    other => panic!(
                        "{filter_label} {mode_label} {phase} unexpected planner decision {other:?}: {rep:?}"
                    ),
                };
                assert_eq!(
                    rep.route, expected_exec,
                    "{filter_label} {mode_label} {phase} planner executed route mismatch: {rep:?}"
                );
            }
            FilteredQueryRoute::AnnFirst => {}
        }
    }
}

/// Fast deterministic non-ignored E2E parity check for:
/// 1) Clustered-few-pages vs scattered-many-pages filters (comparable eligible row counts)
///    under forced `Exact`, forced `Ann`, and automatic `Planner`, and
/// 2) Live un-compacted WAL upserts + deletes under `ReadConsistency::Strong` verifying
///    1.000 top-10 freshness parity against an independent brute-force oracle.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn e2e_planner_wal_tail_and_clustered_vs_scattered_parity() {
    let t_total = Instant::now();
    let _global_bench_lock = lock_global_cache_bench().await;
    let _mask_guard = GlobalMaskConfigGuard::capture();
    let eventual = ReadConsistency::Eventual {
        max_staleness_ms: 30_000,
    };
    let strong = ReadConsistency::Strong;

    let cfg = BenchSeedConfig {
        shard_count: 2,
        dimension: 512,
        total_vectors: 3_000,
        l0_clusters: 3,
        l1_per_l0: 1,
        target_posting_bytes: 262_144,
        samples_per_centroid: 16,
        global_tree_groups: 2,
        global_tree_multi_assign: 2,
        shard_concurrency: 2,
        encoding: BulkEncoding::ExRaBitQ4,
        columnar_rerank: Some(VectorStoragePrecision::F16),
        colocated_max_bytes: None,
        seed: 2026_0999,
    };
    let corpus = seed_bench_corpus_with_bucket_mode(&cfg, true, 8, true).await;

    let opts = ServingOptions {
        cache_bytes: 64 * 1024 * 1024,
        cache_packed_pages: false,
        global_tree_probes: cfg.shard_count,
        centroid_probes: 3,
        l0_probes: 3,
        compact_rerank: Some(2_048),
        protected_ann_reads: 64,
        cpu_tasks: 8,
        dek_cache: true,
    };

    let modes = [
        ("exact", FilteredQueryRoute::Exact),
        ("ann", FilteredQueryRoute::Ann),
        ("planner", FilteredQueryRoute::Planner),
    ];
    let mut clusters = Vec::with_capacity(modes.len());
    for &(label, route) in &modes {
        let reports = Arc::new(Mutex::new(Vec::<FilteredQueryReport>::new()));
        let captured = Arc::clone(&reports);
        let metrics = Arc::new(Metrics::default());
        metrics.set_filtered_query_observer(Some(Arc::new(move |report| {
            captured.lock().unwrap().push(report);
        })));
        let cluster = BenchCluster::start_with_filtered_route_metrics_and_writer(
            &corpus,
            CalibratedSpacesConfig::zero_rtt_cpu_profile(cfg.shard_count),
            &opts,
            cfg.shard_count,
            route,
            metrics,
            "e2e-profile-seeder",
        )
        .await;
        cluster
            .warm_directory_and_tree(&corpus.filtered_sets[0].queries, eventual)
            .await;
        reports.lock().unwrap().clear();
        clusters.push((label, route, cluster, reports));
    }

    let client = build_http1_client(4);
    let clustered_set = corpus
        .filtered_sets
        .iter()
        .find(|f| f.label == "1% clustered")
        .expect("1% clustered query set");
    let scattered_set = corpus
        .filtered_sets
        .iter()
        .find(|f| f.label == "1% scattered")
        .expect("1% scattered query set");
    println!(
        "\n=== E2E Clustered vs Scattered & Live WAL Tail Parity ({} shards, {}d, clustered={} matches, scattered={} matches) ===",
        cfg.shard_count, cfg.dimension, clustered_set.matching_docs, scattered_set.matching_docs
    );
    println!(
        "{:<14} | {:<10} | {:>9} | {:>8} | {:>8} | {:>8} | {:>12} | Decisions / Reasons",
        "Filter", "RouteMode", "recall@10", "p50", "p95", "GETs/q", "Act(pg/get)"
    );
    println!("{}", "-".repeat(120));

    let mut pre_wal_top_hits: BTreeMap<&'static str, Vec<Vec<String>>> = BTreeMap::new();
    let mut exact_summaries: BTreeMap<&'static str, PlannerReportSummary> = BTreeMap::new();
    let mut planner_summaries: BTreeMap<&'static str, PlannerReportSummary> = BTreeMap::new();
    for fset in [clustered_set, scattered_set] {
        let n = fset.queries.len();
        for (mode_label, route, cluster, reports) in &clusters {
            reports.lock().unwrap().clear();
            let (res, hits) = query_raw_top_k_hits(
                &client,
                cluster,
                &fset.queries,
                10,
                Some(&fset.filter),
                eventual,
            )
            .await;
            let errs = res.status_429_count + res.status_503_count + res.other_err_count;
            assert_eq!(res.ok_count, n, "{} {mode_label} ok_count", fset.label);
            assert_eq!(errs, 0, "{} {mode_label} errors", fset.label);

            let taken: Vec<FilteredQueryReport> = {
                let mut g = reports.lock().unwrap();
                std::mem::take(&mut *g)
            };
            assert_filtered_query_reports_match_route(
                "Eventual", fset.label, mode_label, *route, n, &taken,
            );
            let summary = summarize_planner_reports(&taken);
            if *route == FilteredQueryRoute::Exact {
                assert!(
                    (res.mean_recall_at_10 - 1.0).abs() < 1e-6,
                    "{} exact recall {:.3} != 1.000",
                    fset.label,
                    res.mean_recall_at_10
                );
                pre_wal_top_hits.insert(fset.label, hits);
                exact_summaries.insert(fset.label, summary.clone());
            } else if *route == FilteredQueryRoute::Ann {
                assert!(
                    res.mean_recall_at_10 >= 0.75,
                    "{} forced Ann Eventual recall {:.3} < 0.75",
                    fset.label,
                    res.mean_recall_at_10
                );
            } else if *route == FilteredQueryRoute::Planner {
                assert!(
                    res.mean_recall_at_10 >= 0.96,
                    "{} planner recall {:.3} < 0.96",
                    fset.label,
                    res.mean_recall_at_10
                );
                for rep in &taken {
                    assert!(
                        rep.packed_estimate.is_some() || rep.ann_estimate.is_some(),
                        "{} planner report missing route estimates: {rep:?}",
                        fset.label
                    );
                }
                assert!(
                    taken
                        .iter()
                        .any(|r| r.actual.pages > 0 || r.actual.object_gets > 0),
                    "{} planner actual counts must reflect query work",
                    fset.label
                );
                planner_summaries.insert(fset.label, summary.clone());
            }
            println!(
                "{:<14} | {:<10} | {:>9.3} | {:>6.2}ms | {:>6.2}ms | {:>8.1} | {:>5.1}/{:<6.1} | {:?} {:?}",
                fset.label,
                mode_label,
                res.mean_recall_at_10,
                res.latency.p50_ms,
                res.latency.p95_ms,
                res.gets_per_query(),
                summary.actual_pages_sum as f64 / n.max(1) as f64,
                summary.actual_gets_sum as f64 / n.max(1) as f64,
                summary.decisions,
                summary.reasons,
            );
        }
    }

    let clustered_exact_summary = &exact_summaries["1% clustered"];
    let scattered_exact_summary = &exact_summaries["1% scattered"];
    assert!(
        clustered_exact_summary.actual_pages_sum < scattered_exact_summary.actual_pages_sum,
        "expected 1% clustered Exact actual_pages ({}) < 1% scattered Exact actual_pages ({})",
        clustered_exact_summary.actual_pages_sum,
        scattered_exact_summary.actual_pages_sum
    );

    let clustered_summary = &planner_summaries["1% clustered"];
    let scattered_summary = &planner_summaries["1% scattered"];
    let clustered_packed_exact = *clustered_summary
        .decisions
        .get("packed_exact")
        .unwrap_or(&0);
    let clustered_filtered_ann = *clustered_summary
        .decisions
        .get("filtered_ann")
        .unwrap_or(&0);
    let scattered_packed_exact = *scattered_summary
        .decisions
        .get("packed_exact")
        .unwrap_or(&0);
    let scattered_filtered_ann = *scattered_summary
        .decisions
        .get("filtered_ann")
        .unwrap_or(&0);
    assert!(
        scattered_filtered_ann > 0 && scattered_packed_exact == 0,
        "expected Planner on multi-page 1% scattered to choose filtered_ann > 0 and packed_exact == 0, got {:?}",
        scattered_summary.decisions
    );
    assert!(
        clustered_packed_exact > 0 && clustered_filtered_ann == 0,
        "expected Planner on 1% clustered to choose packed_exact > 0 and filtered_ann == 0, got {:?}",
        clustered_summary.decisions
    );
    assert!(
        clustered_summary.packed_est_pages_sum < scattered_summary.packed_est_pages_sum,
        "expected 1% clustered packed_est_pages ({}) < 1% scattered packed_est_pages ({})",
        clustered_summary.packed_est_pages_sum,
        scattered_summary.packed_est_pages_sum
    );

    // Append un-compacted live WAL deletes + upserts to all 3 live clusters WITHOUT compaction.
    let mut delete_keys = BTreeSet::new();
    for label in ["1% clustered", "1% scattered"] {
        let hits_for_label = &pre_wal_top_hits[label];
        for q_hits in hits_for_label.iter().take(2) {
            if let Some(top_key) = q_hits.first() {
                delete_keys.insert(top_key.clone());
            }
        }
    }
    let delete_keys_vec: Vec<String> = delete_keys.iter().cloned().collect();
    assert!(
        !delete_keys_vec.is_empty(),
        "expected existing matching keys to delete in WAL tail"
    );

    let wal_upserts = vec![
        json!({
            "key": "s0__wal-upsert-clus-0",
            "vector": clustered_set.queries[0].vector,
            "metadata": {
                "bucket_10": 1,
                "bucket_100": 1,
                "bucket_100_clustered": 0,
                "bucket_1000": 1,
                "bucket_10000": 1
            }
        }),
        json!({
            "key": "s0__wal-upsert-clus-1",
            "vector": clustered_set.queries[1].vector,
            "metadata": {
                "bucket_10": 1,
                "bucket_100": 1,
                "bucket_100_clustered": 0,
                "bucket_1000": 1,
                "bucket_10000": 1
            }
        }),
        json!({
            "key": "s0__wal-upsert-scat-0",
            "vector": scattered_set.queries[0].vector,
            "metadata": {
                "bucket_10": 1,
                "bucket_100": 0,
                "bucket_100_clustered": 1,
                "bucket_1000": 1,
                "bucket_10000": 1
            }
        }),
        json!({
            "key": "s1__wal-upsert-scat-1",
            "vector": scattered_set.queries[1].vector,
            "metadata": {
                "bucket_10": 1,
                "bucket_100": 0,
                "bucket_100_clustered": 1,
                "bucket_1000": 1,
                "bucket_10000": 1
            }
        }),
    ];
    let expected_upserts = [
        ("1% clustered", 0usize, "s0__wal-upsert-clus-0"),
        ("1% clustered", 1usize, "s0__wal-upsert-clus-1"),
        ("1% scattered", 0usize, "s0__wal-upsert-scat-0"),
        ("1% scattered", 1usize, "s1__wal-upsert-scat-1"),
    ];

    // Independent in-memory brute-force oracle tracking exact post-WAL corpus state.
    let mut oracle_map: BTreeMap<String, (Vec<f32>, Value)> = corpus
        .synthetic_docs
        .iter()
        .map(|doc| {
            (
                normalize_doc_key(&doc.key).to_owned(),
                (doc.vector.clone(), doc.metadata.clone()),
            )
        })
        .collect();
    assert_eq!(
        oracle_map.len(),
        cfg.total_vectors,
        "oracle corpus must contain all seeded synthetic docs"
    );
    for del_key in &delete_keys_vec {
        let removed = oracle_map.remove(normalize_doc_key(del_key));
        assert!(
            removed.is_some(),
            "deleted key {del_key} missing from independent oracle map"
        );
    }
    for upsert in &wal_upserts {
        let raw_key = upsert["key"].as_str().expect("upsert key");
        let vec: Vec<f32> =
            serde_json::from_value(upsert["vector"].clone()).expect("upsert vector");
        let meta = upsert["metadata"].clone();
        oracle_map.insert(normalize_doc_key(raw_key).to_owned(), (vec, meta));
    }

    for (_, _, cluster, _) in &clusters {
        post_native_json(
            &client,
            &format!(
                "http://{}/v1/namespaces/{NAMESPACE}/documents:delete",
                cluster.addr
            ),
            json!({ "keys": delete_keys_vec }),
        )
        .await;
        post_native_json(
            &client,
            &format!(
                "http://{}/v1/namespaces/{NAMESPACE}/documents",
                cluster.addr
            ),
            json!({ "documents": wal_upserts }),
        )
        .await;
    }

    println!(
        "\n--- Post-WAL (Strong consistency, un-compacted) ---\n{:<14} | {:<10} | {:>10} | {:>8} | {:>8} | {:>8} | Decisions / Reasons",
        "Filter", "RouteMode", "strong@10", "p50", "p95", "GETs/q"
    );
    println!("{}", "-".repeat(110));

    for fset in [clustered_set, scattered_set] {
        let n = fset.queries.len();
        let parsed_filter = parse_test_s3v_filter(&fset.filter);
        let oracle_matching: Vec<(String, Vec<f32>)> = oracle_map
            .iter()
            .filter(|(_, (_, meta))| oracle_matches_filter(&parsed_filter, meta))
            .map(|(key, (vec, _))| (key.clone(), vec.clone()))
            .collect();
        let oracle_top10_per_query: Vec<Vec<String>> = fset
            .queries
            .iter()
            .map(|q| brute_force_top_k(&oracle_matching, &q.vector, 10))
            .collect();

        for (mode_label, route, cluster, reports) in &clusters {
            reports.lock().unwrap().clear();
            let (res, hits) = query_raw_top_k_hits(
                &client,
                cluster,
                &fset.queries,
                10,
                Some(&fset.filter),
                strong,
            )
            .await;
            let errs = res.status_429_count + res.status_503_count + res.other_err_count;
            assert_eq!(
                res.ok_count, n,
                "{} {mode_label} strong ok_count",
                fset.label
            );
            assert_eq!(errs, 0, "{} {mode_label} strong errors", fset.label);

            let taken: Vec<FilteredQueryReport> = {
                let mut g = reports.lock().unwrap();
                std::mem::take(&mut *g)
            };
            assert_filtered_query_reports_match_route(
                "Strong", fset.label, mode_label, *route, n, &taken,
            );

            let mut oracle_recall_sum = 0.0_f64;
            for (q_idx, (got, oracle_top10)) in
                hits.iter().zip(oracle_top10_per_query.iter()).enumerate()
            {
                assert!(
                    !oracle_top10.is_empty(),
                    "{} q{q_idx} oracle top-10 must be non-empty",
                    fset.label
                );
                let unique_raw: BTreeSet<&str> = got.iter().map(String::as_str).collect();
                assert_eq!(
                    unique_raw.len(),
                    got.len(),
                    "{} {mode_label} Strong q{q_idx} returned duplicate raw keys: {got:?}",
                    fset.label
                );
                let norm_got: Vec<String> = got
                    .iter()
                    .map(|k| normalize_doc_key(k).to_owned())
                    .collect();
                let unique_norm: BTreeSet<&str> = norm_got.iter().map(String::as_str).collect();
                assert_eq!(
                    unique_norm.len(),
                    norm_got.len(),
                    "{} {mode_label} Strong q{q_idx} returned duplicate normalized keys: {norm_got:?}",
                    fset.label
                );
                assert!(
                    norm_got.len() <= 10 && norm_got.len() == oracle_top10.len(),
                    "{} {mode_label} Strong q{q_idx} cardinality mismatch: got={} expected={}",
                    fset.label,
                    norm_got.len(),
                    oracle_top10.len()
                );
                for del in &delete_keys_vec {
                    assert!(
                        !got.contains(del),
                        "{mode_label} Strong returned deleted key {del} on {} q{q_idx}",
                        fset.label
                    );
                }
                assert!(
                    norm_got.iter().all(|k| {
                        oracle_map
                            .get(k)
                            .is_some_and(|(_, meta)| oracle_matches_filter(&parsed_filter, meta))
                    }),
                    "{} {mode_label} Strong q{q_idx} returned non-live or filter-ineligible key: {norm_got:?}",
                    fset.label
                );

                let q_recall = recall_at_k(&norm_got, oracle_top10);
                oracle_recall_sum += q_recall;

                if matches!(
                    route,
                    FilteredQueryRoute::Exact | FilteredQueryRoute::Planner
                ) {
                    if oracle_top10.len() < 10 {
                        let got_set: BTreeSet<&str> = norm_got.iter().map(String::as_str).collect();
                        let exp_set: BTreeSet<&str> =
                            oracle_top10.iter().map(String::as_str).collect();
                        assert_eq!(
                            got_set, exp_set,
                            "{} {mode_label} Strong q{q_idx} exact set mismatch",
                            fset.label
                        );
                    }
                    assert!(
                        (q_recall - 1.0).abs() < 1e-9,
                        "{} {mode_label} Strong q{q_idx} oracle recall {q_recall:.3} != 1.000 (got={norm_got:?}, oracle={oracle_top10:?})",
                        fset.label
                    );
                }
            }
            let oracle_recall = oracle_recall_sum / n.max(1) as f64;

            if matches!(
                route,
                FilteredQueryRoute::Exact | FilteredQueryRoute::Planner
            ) {
                for &(lbl, q_idx, expected_key) in &expected_upserts {
                    if lbl == fset.label {
                        assert_eq!(
                            hits[q_idx].first().map(String::as_str),
                            Some(expected_key),
                            "{mode_label} Strong must rank live WAL upsert {expected_key} first on {lbl} q{q_idx}"
                        );
                    }
                }
            } else if *route == FilteredQueryRoute::Ann {
                assert!(
                    oracle_recall >= 0.75,
                    "{} forced Ann Strong oracle recall {:.3} < 0.75",
                    fset.label,
                    oracle_recall
                );
            }

            let summary = summarize_planner_reports(&taken);
            println!(
                "{:<14} | {:<10} | {:>10.3} | {:>6.2}ms | {:>6.2}ms | {:>8.1} | {:?} {:?}",
                fset.label,
                mode_label,
                oracle_recall,
                res.latency.p50_ms,
                res.latency.p95_ms,
                res.gets_per_query(),
                summary.decisions,
                summary.reasons,
            );
        }
    }

    for (_, _, cluster, _) in clusters {
        cluster.shutdown().await;
    }
    println!(
        "\ne2e_planner_wal_tail_and_clustered_vs_scattered_parity completed in {:.2}s",
        t_total.elapsed().as_secs_f64()
    );
}

async fn run_delayed_shard_query_pass(
    cluster: &BenchCluster,
    queries: &[QueryCase],
    include_metadata: bool,
    consistency: ReadConsistency,
) -> (QueryLoadResult, Vec<Vec<HitWithMeta>>) {
    let opts = Http1LoadOptions {
        consistency,
        top_k: 10,
        include_metadata,
        concurrency: 1,
        iters_per_worker: queries.len(),
        synchronized_per_iter: false,
        strip_shard_prefix: true,
        require_exact_top_k: false,
        ..Http1LoadOptions::default()
    };
    let detailed = run_http1_load_with_details(cluster, queries, &opts).await;
    assert_eq!(detailed.result.ok_count, queries.len());
    assert_eq!(
        detailed.result.status_429_count
            + detailed.result.status_503_count
            + detailed.result.other_err_count,
        0
    );
    (detailed.result, detailed.hits)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn e2e_delayed_shard_wave_gap_replay() {
    let _global_bench_lock = lock_global_cache_bench().await;
    let _mask_guard = GlobalMaskConfigGuard::capture();
    let eventual = ReadConsistency::Eventual {
        max_staleness_ms: 30_000,
    };

    let cfg = BenchSeedConfig {
        shard_count: 16,
        dimension: 64,
        total_vectors: 2_048,
        l0_clusters: 1,
        l1_per_l0: 1,
        target_posting_bytes: 4_096,
        samples_per_centroid: 16,
        global_tree_groups: 16,
        global_tree_multi_assign: 4,
        shard_concurrency: 16,
        encoding: BulkEncoding::ExRaBitQ4,
        columnar_rerank: Some(VectorStoragePrecision::F16),
        colocated_max_bytes: None,
        seed: 2026_0961,
    };
    let corpus = seed_bench_corpus(&cfg, true, 8).await;

    let opts = ServingOptions {
        cache_bytes: 128 * 1024 * 1024,
        cache_packed_pages: false,
        global_tree_probes: cfg.shard_count,
        centroid_probes: 1,
        l0_probes: 1,
        compact_rerank: Some(16),
        protected_ann_reads: 64,
        cpu_tasks: 16,
        dek_cache: true,
    };
    let spaces_cfg = CalibratedSpacesConfig {
        get_rtt: Duration::from_millis(12),
        head_rtt: Duration::from_millis(2),
        put_rtt: Duration::from_millis(12),
        list_rtt: Duration::from_millis(12),
        delete_rtt: Duration::from_millis(12),
        bucket_count: 16,
        max_concurrent_per_bucket: None,
        max_rps_per_bucket: None,
        rps_burst_per_bucket: None,
    };

    // Pick 8 corpus documents living on shard 0 ("s0__...") so the delayed shard holds the #1 best hit.
    let (late_shard_token, best_queries, best_expected_keys) =
        collect_shard0_top1_queries(&corpus, spaces_cfg.clone(), &opts, 8).await;
    let principal = Principal::local(TENANT.into()).unwrap();

    let delay = Duration::from_millis(65);
    let modes = [
        ("single_wave", 64usize, false),
        ("multi_wave_no_overlap", 8usize, false),
        ("multi_wave_bounded_overlap", 8usize, true),
    ];

    println!("\n=== Delayed-Shard Wave-Gap Replay (16 shards, delayed shard 0 holds best hit) ===");
    println!(
        "{:<28} | {:<9} | {:>9} | {:>9} | {:>9} | {:>12} | {:>7}",
        "Variant", "Metadata", "p50", "p99", "recall@10", "quorum_gap", "overlap"
    );
    println!("{}", "-".repeat(100));

    for include_metadata in [false, true] {
        let mut baseline_top1: Vec<String> = Vec::new();

        for &(label, op_limit, overlap_enabled) in &modes {
            let delay_active = Arc::new(AtomicBool::new(false));
            let metrics = Arc::new(Metrics::default());
            let cluster = BenchCluster::start_with_replay(
                &corpus,
                spaces_cfg.clone(),
                &opts,
                8,
                None,
                Arc::clone(&metrics),
                ReplayClusterOptions {
                    engine_operations: op_limit,
                    bounded_wave_overlap: overlap_enabled,
                    filtered_plan_override: None,
                    delayed_shard: Some(DelayedShardReplayConfig::new(
                        late_shard_token.clone(),
                        delay,
                        Arc::clone(&delay_active),
                        false,
                    )),
                    straggler_hedge: None,
                },
            )
            .await;

            cluster
                .warm_directory_and_tree(&best_queries[..1], eventual)
                .await;
            delay_active.store(true, Ordering::Relaxed);

            let (res, hit_lists) =
                run_delayed_shard_query_pass(&cluster, &best_queries, include_metadata, eventual)
                    .await;

            // Also verify coordinated `query_vector_documents_deferred` path (`QueryVectors`)
            // preserves the delayed shard's #1 best hit with exact (distance, key) ordering.
            let qv_body = serde_json::to_vec(&json!({
                "vectorBucketName": NAMESPACE,
                "indexName": DEFAULT_INDEX_NAME,
                "queryVector": { "float32": best_queries[0].vector },
                "topK": 10,
                "returnDistance": true,
                "returnMetadata": include_metadata
            }))
            .unwrap();
            let qv_resp = cluster
                .api
                .dispatch(&principal, "QueryVectors", &qv_body)
                .await;
            assert_eq!(qv_resp.status, 200);
            let qv_best_key = qv_resp.body["vectors"][0]["key"]
                .as_str()
                .unwrap()
                .to_owned();
            assert_eq!(
                normalize_doc_key(&qv_best_key),
                best_expected_keys[0].as_str(),
                "{label} QueryVectors must retain delayed shard's #1 best hit"
            );

            let prom = cluster.prometheus_text().await;
            let gap_sum = parse_prom_metric_value(
                &prom,
                "s3search_sharded_stage_duration_seconds_sum{stage=\"wave_quorum_gap\"}",
            );
            let gap_cnt = parse_prom_metric_value(
                &prom,
                "s3search_sharded_stage_duration_seconds_count{stage=\"wave_quorum_gap\"}",
            );
            let overlap_cnt = parse_prom_metric_value(
                &prom,
                "s3search_sharded_stage_events_total{stage=\"wave_overlap\"}",
            );
            let mean_gap_ms = if gap_cnt > 0.0 {
                (gap_sum / gap_cnt) * 1000.0
            } else {
                0.0
            };

            println!(
                "{:<28} | {:<9} | {:>7.2}ms | {:>7.2}ms | {:>9.3} | {:>10.2}ms | {:>7.0}",
                label,
                include_metadata,
                res.latency.p50_ms,
                res.latency.p99_ms,
                res.mean_recall_at_10,
                mean_gap_ms,
                overlap_cnt
            );

            assert!(
                gap_cnt > 0.0,
                "{label} must record wave_quorum_gap telemetry"
            );
            let top1_keys: Vec<String> = hit_lists
                .iter()
                .map(|hits| normalize_doc_key(&hits[0].0).to_owned())
                .collect();
            for (idx, expected_key) in best_expected_keys.iter().enumerate() {
                assert_eq!(
                    &top1_keys[idx], expected_key,
                    "{label} metadata={include_metadata} q{idx} lost delayed best hit"
                );
            }
            if label == "single_wave" {
                baseline_top1 = top1_keys;
            } else {
                assert_eq!(top1_keys, baseline_top1);
            }
            if label == "multi_wave_no_overlap" {
                assert_eq!(overlap_cnt, 0.0);
            }
            if label == "multi_wave_bounded_overlap" {
                assert!(
                    overlap_cnt > 0.0,
                    "bounded overlap must activate on delayed wave"
                );
            }
            cluster.shutdown().await;
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn e2e_shadow_planner_override_replay() {
    let _global_bench_lock = lock_global_cache_bench().await;
    let _mask_guard = GlobalMaskConfigGuard::capture();
    let eventual = ReadConsistency::Eventual {
        max_staleness_ms: 30_000,
    };

    let cfg = BenchSeedConfig {
        shard_count: 16,
        dimension: 64,
        total_vectors: 2_048,
        l0_clusters: 2,
        l1_per_l0: 2,
        target_posting_bytes: 8_192,
        samples_per_centroid: 16,
        global_tree_groups: 16,
        global_tree_multi_assign: 4,
        shard_concurrency: 16,
        encoding: BulkEncoding::ExRaBitQ4,
        columnar_rerank: Some(VectorStoragePrecision::F16),
        colocated_max_bytes: None,
        seed: 2026_0962,
    };
    let corpus = seed_bench_corpus(&cfg, true, 8).await;

    let opts = ServingOptions {
        cache_bytes: 128 * 1024 * 1024,
        cache_packed_pages: false,
        global_tree_probes: cfg.shard_count,
        centroid_probes: 4,
        l0_probes: 2,
        compact_rerank: Some(16),
        protected_ann_reads: 64,
        cpu_tasks: 16,
        dek_cache: true,
    };

    let variants = [
        ("planner_shadow", None),
        ("override_exact", Some(FilteredPlanOverride::ForceExact)),
        ("override_ann", Some(FilteredPlanOverride::ForceAnn)),
    ];

    println!("\n=== Shadow Cost-Model Planner & Plan Override Replay ===");
    println!(
        "{:<14} | {:<15} | {:>9} | {:>8} | {:>8} | {:>8} | {:>8}",
        "Selectivity", "Variant", "recall@10", "p50", "GETs/q", "Reports", "ShadowN"
    );
    println!("{}", "-".repeat(86));

    for fset in corpus
        .filtered_sets
        .iter()
        .filter(|f| matches!(f.label, "10%" | "1% clustered" | "1% scattered" | "0.1%"))
    {
        let mut exact_recall = 0.0_f64;
        let mut ann_recall = 0.0_f64;

        for &(label, override_mode) in &variants {
            let reports = Arc::new(Mutex::new(Vec::<FilteredQueryReport>::new()));
            let captured = Arc::clone(&reports);
            let metrics = Arc::new(Metrics::default());
            metrics.set_filtered_query_observer(Some(Arc::new(move |report| {
                captured.lock().unwrap().push(report);
            })));
            let cluster = BenchCluster::start_with_replay(
                &corpus,
                CalibratedSpacesConfig::spaces_realistic(16, None, None),
                &opts,
                cfg.shard_count,
                Some(FilteredQueryRoute::Planner),
                Arc::clone(&metrics),
                ReplayClusterOptions {
                    filtered_plan_override: override_mode,
                    ..ReplayClusterOptions::default()
                },
            )
            .await;
            cluster
                .warm_directory_and_tree(&fset.queries[..1], eventual)
                .await;
            reports.lock().unwrap().clear();
            let baseline_prom = cluster.prometheus_text().await;
            let baseline_shadow_total: u64 = baseline_prom
                .lines()
                .filter(|line| line.starts_with("s3search_query_route_shadow_total{"))
                .filter_map(|line| {
                    line.rsplit_once(' ')
                        .and_then(|(_, v)| v.trim().parse::<u64>().ok())
                })
                .sum();

            let n = fset.queries.len();
            let (res, _) = run_http1_bench_queries(
                &cluster,
                &fset.queries,
                Some(&fset.filter),
                eventual,
                1,
                n,
                true,
            )
            .await;
            assert_eq!(res.ok_count, n);
            let taken = std::mem::take(&mut *reports.lock().unwrap());
            assert!(!taken.is_empty());

            match override_mode {
                Some(FilteredPlanOverride::ForceExact) => {
                    assert!(
                        taken
                            .iter()
                            .all(|r| r.route == ExecutedFilterRoute::PackedExact),
                        "{} ForceExact must execute PackedExact",
                        fset.label
                    );
                    exact_recall = res.mean_recall_at_10;
                    assert!((exact_recall - 1.0).abs() < 1e-6);
                }
                Some(FilteredPlanOverride::ForceAnn) => {
                    assert!(
                        taken
                            .iter()
                            .all(|r| r.route == ExecutedFilterRoute::FixedAnn),
                        "{} ForceAnn must execute FixedAnn",
                        fset.label
                    );
                    ann_recall = res.mean_recall_at_10;
                }
                None => {
                    assert!(taken.iter().all(|r| r.decision.is_some()));
                }
            }

            let shadow_expected = taken.iter().filter(|r| r.shadow_cost.is_some()).count();
            let prom = cluster.prometheus_text().await;
            let shadow_total: u64 = prom
                .lines()
                .filter(|line| line.starts_with("s3search_query_route_shadow_total{"))
                .filter_map(|line| {
                    line.rsplit_once(' ')
                        .and_then(|(_, v)| v.trim().parse::<u64>().ok())
                })
                .sum();
            let shadow_delta = shadow_total
                .checked_sub(baseline_shadow_total)
                .expect("shadow counter must be monotonic");
            assert_eq!(
                shadow_delta, shadow_expected as u64,
                "expected exact shadow delta ({shadow_delta}) == reports with shadow estimate ({shadow_expected})"
            );

            println!(
                "{:<14} | {:<15} | {:>9.3} | {:>6.2}ms | {:>8.1} | {:>8} | {:>8}",
                fset.label,
                label,
                res.mean_recall_at_10,
                res.latency.p50_ms,
                res.gets_per_query(),
                taken.len(),
                shadow_delta
            );
            cluster.shutdown().await;
        }
        assert!(
            ann_recall >= 0.90 && exact_recall >= ann_recall,
            "{}: exact={exact_recall:.3} ann={ann_recall:.3}",
            fset.label
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn e2e_stage_b_large_topk_and_synchronized_burst_parity() {
    let _global_bench_lock = lock_global_cache_bench().await;
    let _mask_guard = GlobalMaskConfigGuard::capture();
    let eventual = ReadConsistency::Eventual {
        max_staleness_ms: 30_000,
    };

    let cfg = BenchSeedConfig {
        shard_count: 16,
        dimension: 64,
        total_vectors: 2_048,
        l0_clusters: 2,
        l1_per_l0: 2,
        target_posting_bytes: 4_096,
        samples_per_centroid: 16,
        global_tree_groups: 16,
        global_tree_multi_assign: 4,
        shard_concurrency: 16,
        encoding: BulkEncoding::ExRaBitQ4,
        columnar_rerank: Some(VectorStoragePrecision::F16),
        colocated_max_bytes: None,
        seed: 2026_0963,
    };
    let corpus = seed_bench_corpus(&cfg, true, 8).await;
    let seeded_meta = expected_doc_metadata_map(&corpus);

    let opts = ServingOptions {
        cache_bytes: 64 * 1024 * 1024,
        cache_packed_pages: false,
        global_tree_probes: cfg.shard_count,
        centroid_probes: 2,
        l0_probes: 2,
        compact_rerank: Some(64),
        protected_ann_reads: 64,
        cpu_tasks: 16,
        dek_cache: true,
    };

    // Subcheck 1: Large top_k=48 concurrent Stage B metadata parity + stage_b_pages delta > 0.
    let stage_b_cluster = BenchCluster::start(
        &corpus,
        CalibratedSpacesConfig::zero_rtt_cpu_profile(8),
        &opts,
        8,
    )
    .await;
    let unfiltered_queries = &corpus.filtered_sets[0].queries;
    let baseline_q = &unfiltered_queries[..1];
    let baseline_detailed = run_http1_load_with_details(
        &stage_b_cluster,
        baseline_q,
        &Http1LoadOptions {
            consistency: eventual,
            top_k: 48,
            include_metadata: true,
            concurrency: 1,
            iters_per_worker: 1,
            require_exact_top_k: true,
            ..Http1LoadOptions::default()
        },
    )
    .await;
    assert_eq!(baseline_detailed.result.ok_count, 1);
    assert_eq!(
        baseline_detailed.result.status_429_count
            + baseline_detailed.result.status_503_count
            + baseline_detailed.result.other_err_count,
        0
    );
    assert_seeded_metadata_matches(
        &baseline_detailed.hits[0],
        &seeded_meta,
        "subcheck1_serial_baseline",
    );

    let sb_before_prom = stage_b_cluster.prometheus_text().await;
    let sb_detailed = run_http1_load_with_details(
        &stage_b_cluster,
        baseline_q,
        &Http1LoadOptions {
            consistency: eventual,
            top_k: 48,
            include_metadata: true,
            concurrency: 8,
            iters_per_worker: 1,
            synchronized_per_iter: true,
            require_exact_top_k: true,
            ..Http1LoadOptions::default()
        },
    )
    .await;
    assert_eq!(sb_detailed.result.ok_count, 8);
    assert_eq!(
        sb_detailed.result.status_429_count
            + sb_detailed.result.status_503_count
            + sb_detailed.result.other_err_count,
        0
    );
    for (idx, hits) in sb_detailed.hits.iter().enumerate() {
        assert_hits_metadata_parity(
            hits,
            &baseline_detailed.hits[0],
            &seeded_meta,
            &format!("subcheck1_worker_{idx}"),
        );
    }
    let stage_b_after_prom = stage_b_cluster.prometheus_text().await;
    let stage_b_pages_delta = prom_delta(
        &sb_before_prom,
        &stage_b_after_prom,
        "s3search_sharded_fanout_shards_total{kind=\"stage_b_pages\"}",
    );
    assert!(
        stage_b_pages_delta >= 8.0,
        "expected stage_b_pages delta >= 8 across 8 top_k=48 metadata queries, got {stage_b_pages_delta}"
    );
    stage_b_cluster.shutdown().await;

    // Subcheck 2: Synchronized c=8 multi-wave burst scheduling, recall parity, and c=12 oversubscription 429 behavior.
    let burst_cluster = BenchCluster::start_with_replay(
        &corpus,
        CalibratedSpacesConfig::zero_rtt_cpu_profile(8),
        &opts,
        8,
        None,
        Arc::new(Metrics::default()),
        ReplayClusterOptions {
            engine_operations: 8,
            bounded_wave_overlap: true,
            ..ReplayClusterOptions::default()
        },
    )
    .await;
    let single_wave = BenchCluster::start_with_replay(
        &corpus,
        CalibratedSpacesConfig::zero_rtt_cpu_profile(8),
        &opts,
        8,
        None,
        Arc::new(Metrics::default()),
        ReplayClusterOptions {
            engine_operations: 64,
            bounded_wave_overlap: false,
            ..ReplayClusterOptions::default()
        },
    )
    .await;
    let burst_queries = unfiltered_queries;
    let single_detailed = run_http1_load_with_details(
        &single_wave,
        burst_queries,
        &Http1LoadOptions {
            consistency: eventual,
            top_k: 10,
            include_metadata: false,
            concurrency: 1,
            iters_per_worker: 8,
            require_exact_top_k: true,
            ..Http1LoadOptions::default()
        },
    )
    .await;
    assert_eq!(single_detailed.result.ok_count, 8);
    assert_eq!(
        single_detailed.result.status_429_count
            + single_detailed.result.status_503_count
            + single_detailed.result.other_err_count,
        0
    );
    single_wave.shutdown().await;

    let burst_before_prom = burst_cluster.prometheus_text().await;
    let burst_detailed = run_http1_load_with_details(
        &burst_cluster,
        burst_queries,
        &Http1LoadOptions {
            consistency: eventual,
            top_k: 10,
            include_metadata: false,
            concurrency: 8,
            iters_per_worker: 2,
            synchronized_per_iter: true,
            require_exact_top_k: true,
            ..Http1LoadOptions::default()
        },
    )
    .await;
    assert_eq!(burst_detailed.result.ok_count, 16);
    assert_eq!(
        burst_detailed.result.status_429_count
            + burst_detailed.result.status_503_count
            + burst_detailed.result.other_err_count,
        0
    );
    assert!(
        burst_detailed.result.mean_recall_at_10 >= single_detailed.result.mean_recall_at_10 - 0.02,
        "burst mean recall {:.3} fell below baseline {:.3}",
        burst_detailed.result.mean_recall_at_10,
        single_detailed.result.mean_recall_at_10
    );
    let burst_min_recall = burst_detailed
        .per_query_recall
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let single_min_recall = single_detailed
        .per_query_recall
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    assert!(
        single_min_recall >= 0.60,
        "single-wave min per-query recall {single_min_recall:.3} unexpectedly low"
    );
    assert!(
        burst_min_recall >= single_min_recall - 0.05,
        "burst min per-query recall {burst_min_recall:.3} fell below single-wave min {single_min_recall:.3}"
    );

    let burst_after_prom = burst_cluster.prometheus_text().await;
    let adm_wait_delta = prom_delta(
        &burst_before_prom,
        &burst_after_prom,
        "s3search_sharded_stage_duration_seconds_count{stage=\"admission_wait\"}",
    );
    let overlap_delta = prom_delta(
        &burst_before_prom,
        &burst_after_prom,
        "s3search_sharded_stage_events_total{stage=\"wave_overlap\"}",
    );
    let steal_delta = prom_delta(
        &burst_before_prom,
        &burst_after_prom,
        "s3search_sharded_stage_events_total{stage=\"work_steal\"}",
    );
    assert!(
        adm_wait_delta >= 16.0,
        "expected >= 16 sharded admissions across 16 queries, got {adm_wait_delta}"
    );
    assert!(
        overlap_delta > 0.0 || steal_delta > 0.0,
        "expected multi-wave scheduling activity (overlap={overlap_delta}, steal={steal_delta})"
    );
    burst_cluster.shutdown().await;

    // Subcheck 3: Deliberate oversubscription (c=12 vs engine_operations=8 with Spaces RTT) returns 429, never 503.
    let over_cluster = BenchCluster::start_with_replay(
        &corpus,
        CalibratedSpacesConfig::spaces_realistic(16, None, None),
        &opts,
        8,
        None,
        Arc::new(Metrics::default()),
        ReplayClusterOptions {
            engine_operations: 8,
            bounded_wave_overlap: true,
            ..ReplayClusterOptions::default()
        },
    )
    .await;
    over_cluster
        .warm_directory_and_tree(&burst_queries[..2], eventual)
        .await;
    let over_res = run_http1_load_with_details(
        &over_cluster,
        burst_queries,
        &Http1LoadOptions {
            consistency: eventual,
            top_k: 10,
            include_metadata: false,
            concurrency: 12,
            iters_per_worker: 1,
            synchronized_per_iter: true,
            require_exact_top_k: true,
            ..Http1LoadOptions::default()
        },
    )
    .await
    .result;
    assert_eq!(over_res.total_requests(), 12);
    assert_eq!(over_res.status_503_count, 0, "overload must not return 503");
    assert_eq!(
        over_res.other_err_count, 0,
        "overload must not return non-429 errors"
    );
    assert!(
        over_res.status_429_count > 0 && over_res.ok_count > 0,
        "expected mixed 200 ({}) and fail-fast 429 ({}) under c=12 / ops=8",
        over_res.ok_count,
        over_res.status_429_count
    );
    over_cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "Synchronized burst, large top-K Stage B budget, pct1 warm-pressure, and work-steal vs hedge replay"]
async fn e2e_burst_large_topk_and_pct1_replay() {
    let _global_bench_lock = lock_global_cache_bench().await;
    let _mask_guard = GlobalMaskConfigGuard::capture();
    let eventual = ReadConsistency::Eventual {
        max_staleness_ms: 30_000,
    };

    let cfg = BenchSeedConfig {
        shard_count: 32,
        dimension: 128,
        total_vectors: 8_192,
        l0_clusters: 2,
        l1_per_l0: 2,
        target_posting_bytes: 8_192,
        samples_per_centroid: 16,
        global_tree_groups: 32,
        global_tree_multi_assign: 4,
        shard_concurrency: 16,
        encoding: BulkEncoding::ExRaBitQ4,
        columnar_rerank: Some(VectorStoragePrecision::F16),
        colocated_max_bytes: None,
        seed: 2026_0964,
    };
    let corpus = seed_bench_corpus(&cfg, true, 8).await;
    let seeded_meta = expected_doc_metadata_map(&corpus);

    // Scenario A: 1% clustered filtered c=16 under cache capacity pressure (512 KiB < working set).
    println!("\n=== Scenario A: 1% Clustered Filtered c=16 Under Warm-Pressured Cache ===");
    println!(
        "{:<14} | {:>4} | {:>4} | {:>7} | {:>8} | {:>8} | {:>7} | {:>7} | {:>9} | {:>9} | {:>10}",
        "Mode",
        "ok",
        "errs",
        "QPS",
        "p50",
        "p99",
        "fanout",
        "GETs/q",
        "rerank_r",
        "stage_b",
        "total_B"
    );
    println!("{}", "-".repeat(120));

    let unfiltered_queries = &corpus.filtered_sets[0].queries;
    let pct1_set = corpus
        .filtered_sets
        .iter()
        .find(|f| f.label == "1% clustered")
        .expect("1% clustered filtered set");
    let opts_a = ServingOptions {
        cache_bytes: 512 * 1024,
        cache_packed_pages: true,
        global_tree_probes: 32,
        centroid_probes: 4,
        l0_probes: 2,
        compact_rerank: Some(32),
        protected_ann_reads: 64,
        cpu_tasks: 16,
        dek_cache: true,
    };
    let cluster_a = BenchCluster::start(
        &corpus,
        CalibratedSpacesConfig::spaces_realistic(16, None, None),
        &opts_a,
        8,
    )
    .await;
    // Warm directories + candidates/rerank cache past 512 KiB budget before measuring concurrent 1% bursts.
    cluster_a
        .warm_directory_and_tree(unfiltered_queries, eventual)
        .await;
    let warm_expected = pct1_set.queries.len() * 2;
    let (warm_res, _) = run_http1_bench_queries(
        &cluster_a,
        &pct1_set.queries,
        Some(&pct1_set.filter),
        eventual,
        4,
        warm_expected,
        true,
    )
    .await;
    assert_eq!(
        warm_res.ok_count, warm_expected,
        "pct1 warmup must succeed cleanly"
    );
    assert_eq!(
        warm_res.status_429_count + warm_res.status_503_count + warm_res.other_err_count,
        0,
        "pct1 warmup errors"
    );

    for include_metadata in [false, true] {
        let before_prom = cluster_a.prometheus_text().await;
        let detailed = run_http1_load_with_details(
            &cluster_a,
            &pct1_set.queries,
            &Http1LoadOptions {
                filter: Some(&pct1_set.filter),
                consistency: eventual,
                top_k: 10,
                include_metadata,
                concurrency: 16,
                iters_per_worker: 3,
                synchronized_per_iter: true,
                require_exact_top_k: true,
                ..Http1LoadOptions::default()
            },
        )
        .await;
        let res = &detailed.result;
        let after_prom = cluster_a.prometheus_text().await;
        let cache_snap = cluster_a.snapshot_cache_stats().await;
        let f_sum = prom_delta(
            &before_prom,
            &after_prom,
            "s3search_sharded_wave_fanout_sum",
        );
        let f_cnt = prom_delta(
            &before_prom,
            &after_prom,
            "s3search_sharded_wave_fanout_count",
        );
        let rerank_reads = prom_delta(
            &before_prom,
            &after_prom,
            "s3search_compact_page_reads_total{kind=\"rerank\"}",
        );
        let stage_b_pages = prom_delta(
            &before_prom,
            &after_prom,
            "s3search_sharded_fanout_shards_total{kind=\"stage_b_pages\"}",
        );
        let mean_fanout = if f_cnt > 0.0 { f_sum / f_cnt } else { 0.0 };
        let errs = res.status_429_count + res.status_503_count + res.other_err_count;

        println!(
            "{:<14} | {:>4} | {:>4} | {:>7.1} | {:>6.2}ms | {:>6.2}ms | {:>7.2} | {:>7.1} | {:>9.0} | {:>9.0} | {:>10}",
            if include_metadata {
                "meta=true"
            } else {
                "meta=false"
            },
            res.ok_count,
            errs,
            res.qps,
            res.latency.p50_ms,
            res.latency.p99_ms,
            mean_fanout,
            res.gets_per_query(),
            rerank_reads,
            stage_b_pages,
            cache_snap.total_bytes
        );

        assert_eq!(res.ok_count, 48);
        assert_eq!(errs, 0);
        assert!(res.mean_recall_at_10 >= 0.99);
        let min_q_recall = detailed
            .per_query_recall
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        assert!(
            min_q_recall >= 0.80,
            "Scenario A min per-query recall {min_q_recall:.3} below 0.80"
        );
        assert_eq!(cache_snap.budget_bytes, 512 * 1024);
        assert!(
            cache_snap.total_bytes >= cache_snap.budget_bytes / 2,
            "expected pressured cache occupancy >= 50% of budget ({} / {})",
            cache_snap.total_bytes,
            cache_snap.budget_bytes
        );
        assert!(
            rerank_reads > 0.0,
            "expected compact rerank page reads > 0 under 512 KiB budget, got {rerank_reads}"
        );
        if include_metadata {
            for (idx, hits) in detailed.hits.iter().enumerate() {
                assert_seeded_metadata_matches(
                    hits,
                    &seeded_meta,
                    &format!("scenario_a_meta_q{idx}"),
                );
            }
        }
    }
    cluster_a.shutdown().await;

    // Scenario B: Synchronized per-iteration c=16 barrier burst at engine_operations=16, plus c=20 oversubscription check.
    println!("\n=== Scenario B: Synchronized c=16 Barrier Burst (ops=16, bounded overlap) ===");
    let opts_b = ServingOptions {
        cache_bytes: 64 * 1024 * 1024,
        cache_packed_pages: false,
        ..opts_a.clone()
    };
    let cluster_b = BenchCluster::start_with_replay(
        &corpus,
        CalibratedSpacesConfig::spaces_realistic(16, None, None),
        &opts_b,
        8,
        None,
        Arc::new(Metrics::default()),
        ReplayClusterOptions {
            engine_operations: 16,
            bounded_wave_overlap: true,
            ..ReplayClusterOptions::default()
        },
    )
    .await;
    cluster_b
        .warm_directory_and_tree(&unfiltered_queries[..4], eventual)
        .await;
    let b_before_prom = cluster_b.prometheus_text().await;
    let b_detailed = run_http1_load_with_details(
        &cluster_b,
        unfiltered_queries,
        &Http1LoadOptions {
            consistency: eventual,
            top_k: 10,
            include_metadata: false,
            concurrency: 16,
            iters_per_worker: 3,
            synchronized_per_iter: true,
            require_exact_top_k: true,
            ..Http1LoadOptions::default()
        },
    )
    .await;
    let b_res = &b_detailed.result;
    let b_after_prom = cluster_b.prometheus_text().await;
    let b_adm_cnt = prom_delta(
        &b_before_prom,
        &b_after_prom,
        "s3search_sharded_stage_duration_seconds_count{stage=\"admission_wait\"}",
    );
    let b_adm_sum = prom_delta(
        &b_before_prom,
        &b_after_prom,
        "s3search_sharded_stage_duration_seconds_sum{stage=\"admission_wait\"}",
    );
    let b_overlap = prom_delta(
        &b_before_prom,
        &b_after_prom,
        "s3search_sharded_stage_events_total{stage=\"wave_overlap\"}",
    );
    let b_steal = prom_delta(
        &b_before_prom,
        &b_after_prom,
        "s3search_sharded_stage_events_total{stage=\"work_steal\"}",
    );
    let adm_mean_us = if b_adm_cnt > 0.0 {
        (b_adm_sum / b_adm_cnt) * 1_000_000.0
    } else {
        0.0
    };
    println!(
        "sync_burst_c16: ok={}/48 p50={:.2}ms p95={:.2}ms p99={:.2}ms adm_wait_n={b_adm_cnt:.0} adm_mean={adm_mean_us:.1}us overlap={b_overlap:.0} steal={b_steal:.0}",
        b_res.ok_count, b_res.latency.p50_ms, b_res.latency.p95_ms, b_res.latency.p99_ms
    );
    assert_eq!(b_res.ok_count, 48);
    assert_eq!(
        b_res.status_429_count + b_res.status_503_count + b_res.other_err_count,
        0
    );
    assert!(b_res.mean_recall_at_10 >= 0.99);
    assert!(
        b_adm_cnt >= 48.0,
        "expected >= 48 admissions, got {b_adm_cnt}"
    );
    assert!(
        b_overlap > 0.0,
        "expected wave_overlap > 0, got {b_overlap}"
    );
    assert!(b_steal > 0.0, "expected work_steal > 0, got {b_steal}");

    // Oversubscription gate on cluster_b (c=20 > engine_operations=16 -> fail-fast 429, zero 503).
    let b_over_res = run_http1_load_with_details(
        &cluster_b,
        unfiltered_queries,
        &Http1LoadOptions {
            consistency: eventual,
            top_k: 10,
            include_metadata: false,
            concurrency: 20,
            iters_per_worker: 1,
            synchronized_per_iter: true,
            require_exact_top_k: true,
            ..Http1LoadOptions::default()
        },
    )
    .await
    .result;
    assert_eq!(b_over_res.total_requests(), 20);
    assert_eq!(b_over_res.status_503_count, 0);
    assert_eq!(b_over_res.other_err_count, 0);
    assert!(
        b_over_res.status_429_count > 0 && b_over_res.ok_count > 0,
        "expected mixed 200 ({}) and 429 ({}) under c=20 / ops=16",
        b_over_res.ok_count,
        b_over_res.status_429_count
    );
    cluster_b.shutdown().await;

    // Scenario C: Large top_k=100 balanced multi-shard Stage B 24-page budget contention & metadata parity.
    println!("\n=== Scenario C: Large top_k=100 Stage B 24-Page Budget Contention ===");
    let opts_c = ServingOptions {
        cache_bytes: 64 * 1024 * 1024,
        cache_packed_pages: false,
        global_tree_probes: 32,
        centroid_probes: 2,
        l0_probes: 2,
        compact_rerank: Some(128),
        protected_ann_reads: 64,
        cpu_tasks: 16,
        dek_cache: true,
    };
    let cluster_c = BenchCluster::start_with_replay(
        &corpus,
        CalibratedSpacesConfig::spaces_realistic(16, None, None),
        &opts_c,
        8,
        None,
        Arc::new(Metrics::default()),
        ReplayClusterOptions {
            engine_operations: 8,
            bounded_wave_overlap: false,
            ..ReplayClusterOptions::default()
        },
    )
    .await;
    // Build a balanced multi-shard query by equalizing cosine similarity across all 32
    // shard mean vectors (dimension=128 > shard_count=32) so top_k=100 draws winners from
    // > 24 distinct L1 rerank pages and saturates STAGE_B_SHARED_PAGE_BUDGET=24.
    let mut shard_means = vec![vec![0.0_f32; cfg.dimension]; cfg.shard_count];
    for (i, doc) in corpus.synthetic_docs.iter().enumerate() {
        let shard = i % cfg.shard_count;
        for (dst, &src) in shard_means[shard].iter_mut().zip(doc.vector.iter()) {
            *dst += src;
        }
    }
    for mean in &mut shard_means {
        normalize_l2(mean);
    }
    let mut balanced_vec = vec![0.0_f32; cfg.dimension];
    for mean in &shard_means {
        for (dst, &src) in balanced_vec.iter_mut().zip(mean.iter()) {
            *dst += src;
        }
    }
    normalize_l2(&mut balanced_vec);
    for _ in 0..256 {
        let dots: Vec<f32> = shard_means
            .iter()
            .map(|mean| {
                balanced_vec
                    .iter()
                    .zip(mean.iter())
                    .map(|(&a, &b)| a * b)
                    .sum()
            })
            .collect();
        let mean_dot = dots.iter().sum::<f32>() / dots.len() as f32;
        for (mean, &dot) in shard_means.iter().zip(&dots) {
            let err = mean_dot - dot;
            for (dst, &src) in balanced_vec.iter_mut().zip(mean.iter()) {
                *dst += 0.10 * err * src;
            }
        }
        normalize_l2(&mut balanced_vec);
    }
    assert!(
        balanced_vec.iter().any(|&v| v != 0.0),
        "balanced query vector must be non-zero"
    );
    let c_gt_docs: Vec<(String, Vec<f32>)> = corpus
        .synthetic_docs
        .iter()
        .map(|d| (d.key.clone(), d.vector.clone()))
        .collect();
    let c_q = [QueryCase {
        ground_truth_top10: brute_force_top_k(&c_gt_docs, &balanced_vec, 10),
        vector: balanced_vec,
    }];

    let c_base_before_prom = cluster_c.prometheus_text().await;
    let c_base_detailed = run_http1_load_with_details(
        &cluster_c,
        &c_q,
        &Http1LoadOptions {
            consistency: eventual,
            top_k: 100,
            include_metadata: true,
            concurrency: 1,
            iters_per_worker: 1,
            require_exact_top_k: true,
            ..Http1LoadOptions::default()
        },
    )
    .await;
    assert_eq!(c_base_detailed.result.ok_count, 1);
    assert_eq!(
        c_base_detailed.result.status_429_count
            + c_base_detailed.result.status_503_count
            + c_base_detailed.result.other_err_count,
        0
    );
    assert_seeded_metadata_matches(
        &c_base_detailed.hits[0],
        &seeded_meta,
        "scenario_c_baseline",
    );
    let c_base_after_prom = cluster_c.prometheus_text().await;
    let c_base_pages = prom_delta(
        &c_base_before_prom,
        &c_base_after_prom,
        "s3search_sharded_fanout_shards_total{kind=\"stage_b_pages\"}",
    );
    let c_base_waits = prom_delta(
        &c_base_before_prom,
        &c_base_after_prom,
        "s3search_sharded_stage_events_total{stage=\"stage_b_page_wait\"}",
    );
    let c_base_max_inflight = cluster_c
        .batch_telemetry
        .max_rerank_gets_inflight
        .load(Ordering::SeqCst);
    assert!(
        c_base_pages > 24.0,
        "expected single top_k=100 balanced query to require > 24 Stage B pages, got {c_base_pages}"
    );
    assert!(
        c_base_waits > 0.0,
        "expected single top_k=100 query (> 24 Stage B pages) to contend on 24-page budget, got waits={c_base_waits}"
    );
    assert!(
        (1..=24).contains(&c_base_max_inflight),
        "expected max concurrent rerank GETs in [1, 24] during single c=1 ops=16 query, got {c_base_max_inflight}"
    );

    let c_before_prom = c_base_after_prom;
    let c_detailed = run_http1_load_with_details(
        &cluster_c,
        &c_q,
        &Http1LoadOptions {
            consistency: eventual,
            top_k: 100,
            include_metadata: true,
            concurrency: 8,
            iters_per_worker: 2,
            synchronized_per_iter: true,
            require_exact_top_k: true,
            ..Http1LoadOptions::default()
        },
    )
    .await;
    let c_res = &c_detailed.result;
    assert_eq!(c_res.ok_count, 16);
    assert_eq!(
        c_res.status_429_count + c_res.status_503_count + c_res.other_err_count,
        0
    );
    for (idx, hit_list) in c_detailed.hits.iter().enumerate() {
        assert_hits_metadata_parity(
            hit_list,
            &c_base_detailed.hits[0],
            &seeded_meta,
            &format!("scenario_c_q{idx}"),
        );
    }
    let c_after_prom = cluster_c.prometheus_text().await;
    let c_pages = prom_delta(
        &c_before_prom,
        &c_after_prom,
        "s3search_sharded_fanout_shards_total{kind=\"stage_b_pages\"}",
    );
    let c_waits = prom_delta(
        &c_before_prom,
        &c_after_prom,
        "s3search_sharded_stage_events_total{stage=\"stage_b_page_wait\"}",
    );
    let c_merge_cnt = prom_delta(
        &c_before_prom,
        &c_after_prom,
        "s3search_sharded_stage_duration_seconds_count{stage=\"stage_b_merge\"}",
    );
    let c_merge_sum = prom_delta(
        &c_before_prom,
        &c_after_prom,
        "s3search_sharded_stage_duration_seconds_sum{stage=\"stage_b_merge\"}",
    );
    let c_merge_ms = if c_merge_cnt > 0.0 {
        (c_merge_sum / c_merge_cnt) * 1000.0
    } else {
        0.0
    };
    println!(
        "topk_100_c8: ok=16/16 p50={:.2}ms p95={:.2}ms p99={:.2}ms stage_b_pages={c_pages:.0} page_waits={c_waits:.0} base_inflight={c_base_max_inflight} stage_b_merge={c_merge_ms:.2}ms",
        c_res.latency.p50_ms, c_res.latency.p95_ms, c_res.latency.p99_ms
    );
    assert!(
        c_pages > 16.0 * 24.0,
        "expected > 384 Stage B pages across 16 top_k=100 queries, got {c_pages}"
    );
    assert!(
        c_waits > 0.0,
        "expected Stage B 24-page semaphore contention (page_waits > 0), got {c_waits}"
    );
    cluster_c.shutdown().await;

    // Scenario D: Work-stealing vs immutable snapshot-pinned hedging on delayed shard #0 (primary-only stall gate).
    println!("\n=== Scenario D: Work-Steal vs Snapshot-Pinned Hedge (delayed shard 0) ===");
    println!(
        "{:<24} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7} | {:>8} | {:>7} | {:>7} | {:>7}",
        "Variant",
        "p50",
        "p99",
        "GETs/q",
        "overlap",
        "steal",
        "launched",
        "won",
        "delay0",
        "dup_ok"
    );
    println!("{}", "-".repeat(110));

    let d_opts = ServingOptions {
        cache_bytes: 128 * 1024 * 1024,
        cache_packed_pages: false,
        global_tree_probes: 32,
        centroid_probes: 1,
        l0_probes: 1,
        compact_rerank: Some(16),
        protected_ann_reads: 64,
        cpu_tasks: 16,
        dek_cache: true,
    };
    let (late_shard_token, best_queries, best_top1) = collect_shard0_top1_queries(
        &corpus,
        CalibratedSpacesConfig::spaces_realistic(16, None, None),
        &d_opts,
        8,
    )
    .await;

    let d_variants = [
        ("work_steal_only", None),
        (
            "work_steal_plus_hedge",
            Some(s3search::engine::StragglerHedgeConfig {
                enabled: true,
                // spaces_realistic configures 18ms single-GET RTT across 16 buckets; min_hedge_delay=55ms
                // (> 3x GET RTT) covers typical non-delayed Stage A shard reads vs shard #0's 280ms stall.
                min_hedge_delay: Duration::from_millis(55),
                max_hedge_delay: Duration::from_millis(80),
                max_hedges_per_request: 1,
                max_global_inflight_hedges: 8,
                ..s3search::engine::StragglerHedgeConfig::default()
            }),
        ),
    ];
    let mut steal_only_p99_ms = 0.0_f64;
    for &(label, hedge_cfg) in &d_variants {
        let delay_active = Arc::new(AtomicBool::new(false));
        let delay_cfg = DelayedShardReplayConfig::new(
            late_shard_token.clone(),
            Duration::from_millis(280),
            Arc::clone(&delay_active),
            true,
        );
        let d_cluster = BenchCluster::start_with_replay(
            &corpus,
            CalibratedSpacesConfig::spaces_realistic(16, None, None),
            &d_opts,
            8,
            None,
            Arc::new(Metrics::default()),
            ReplayClusterOptions {
                engine_operations: 8,
                bounded_wave_overlap: true,
                straggler_hedge: hedge_cfg,
                delayed_shard: Some(delay_cfg.clone()),
                ..ReplayClusterOptions::default()
            },
        )
        .await;
        d_cluster
            .warm_directory_and_tree(&best_queries[..1], eventual)
            .await;
        let d_before_prom = d_cluster.prometheus_text().await;
        delay_active.store(true, Ordering::Relaxed);
        let (res, hit_lists) =
            run_delayed_shard_query_pass(&d_cluster, &best_queries, false, eventual).await;
        for (idx, expected) in best_top1.iter().enumerate() {
            let actual = normalize_doc_key(&hit_lists[idx][0].0);
            assert_eq!(actual, expected.as_str(), "{label} q{idx} lost #1 hit");
        }
        let d_after_prom = d_cluster.prometheus_text().await;
        let overlap = prom_delta(
            &d_before_prom,
            &d_after_prom,
            "s3search_sharded_stage_events_total{stage=\"wave_overlap\"}",
        );
        let steal = prom_delta(
            &d_before_prom,
            &d_after_prom,
            "s3search_sharded_stage_events_total{stage=\"work_steal\"}",
        );
        let launched = prom_delta(
            &d_before_prom,
            &d_after_prom,
            "s3search_sharded_stage_events_total{stage=\"hedge_launched\"}",
        );
        let won = prom_delta(
            &d_before_prom,
            &d_after_prom,
            "s3search_sharded_stage_events_total{stage=\"hedge_won\"}",
        );
        let primary_delays = delay_cfg.delayed_primary_count.load(Ordering::Relaxed);
        let dup_bypasses = delay_cfg.bypassed_dup_count.load(Ordering::Relaxed);
        println!(
            "{:<24} | {:>5.2}ms | {:>5.2}ms | {:>7.1} | {:>7.0} | {:>7.0} | {:>8.0} | {:>7.0} | {:>7} | {:>7}",
            label,
            res.latency.p50_ms,
            res.latency.p99_ms,
            res.gets_per_query(),
            overlap,
            steal,
            launched,
            won,
            primary_delays,
            dup_bypasses
        );
        assert!(
            primary_delays >= 8,
            "{label}: expected all 8 queries to hit delayed shard 0 primary GET, got {primary_delays}"
        );
        if hedge_cfg.is_none() {
            steal_only_p99_ms = res.latency.p99_ms;
            assert_eq!(launched, 0.0, "work_steal_only must not launch hedges");
            assert_eq!(dup_bypasses, 0, "work_steal_only must have 0 dup bypasses");
            assert!(
                overlap > 0.0,
                "expected wave_overlap > 0 in work_steal_only"
            );
        } else {
            assert!(
                dup_bypasses >= 1,
                "expected hedged duplicate reads on delayed shard 0, got {dup_bypasses}"
            );
            assert!(
                launched >= 1.0 && won >= 1.0,
                "expected isolated hedge_launched >= 1 and hedge_won >= 1 on delayed shard #0 (launched={launched}, won={won})"
            );
            assert!(
                res.latency.p99_ms < steal_only_p99_ms,
                "expected hedged p99 ({:.2}ms) < work_steal_only p99 ({:.2}ms)",
                res.latency.p99_ms,
                steal_only_p99_ms
            );
        }
        d_cluster.shutdown().await;
    }
}
