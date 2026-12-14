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

use bytes::Bytes;
use fixture::{
    HttpProtocol, QueryEncoding, QueryLoadResult, SeedOptions, SeededCorpus, ServingCluster,
    ServingOptions, build_http1_client, build_query_payload, recall_at_k, run_fixed_http_queries,
    run_fixed_http_queries_with_encoding, run_timed_http_load, run_timed_http_load_with_encoding,
    seed_encrypted_16_shard_corpus, send_sigv4_http1_query, warm_cluster_cache,
};
use futures::TryStreamExt;
use object_store::{ObjectStore, ObjectStoreExt, PutPayload, path::Path};
use s3search::{checkpoint::BulkEncoding, engine::ReadConsistency};
use s3v_format::VectorStoragePrecision;
use spaces_store::{CalibratedSpacesConfig, CalibratedSpacesStore};
use std::time::{Duration, Instant};

fn print_scenario_row(label: &str, res: &QueryLoadResult) {
    let (b_min, b_max) = res.telemetry.bucket_call_min_max();
    println!(
        "{:<36} proto={:<11} ok={:>4}/{:<4} 503_http={:>3} 503_s3={:>4} peak_io={:>3} | \
         mean={:>6.2}ms p50={:>6.2}ms p95={:>6.2}ms p99={:>6.2}ms max={:>6.2}ms QPS={:>7.1} | \
         GETs/q={:>5.1} HEADs/q={:>4.1} KiB/q={:>7.1} bkt=[{}..{}] recall@10={:.3} (n={})",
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

    // Cold HTTP/1.1 run across all smoke queries (after evicting cache).
    cluster.evict_cache();
    let cold_h1 = run_fixed_http_queries(
        &cluster,
        &corpus.queries,
        ReadConsistency::Eventual {
            max_staleness_ms: 5_000,
        },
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
        ReadConsistency::Eventual {
            max_staleness_ms: 5_000,
        },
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
        ReadConsistency::Eventual {
            max_staleness_ms: 5_000,
        },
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
        ReadConsistency::Eventual {
            max_staleness_ms: 5_000,
        },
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
        ReadConsistency::Eventual {
            max_staleness_ms: 5_000,
        },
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
        ReadConsistency::Eventual {
            max_staleness_ms: 5_000,
        },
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

    warm_cluster_cache(
        &col_cluster,
        &col_corpus.queries,
        ReadConsistency::Eventual {
            max_staleness_ms: 5_000,
        },
    )
    .await;
    let col_warm = run_fixed_http_queries(
        &col_cluster,
        &col_corpus.queries,
        ReadConsistency::Eventual {
            max_staleness_ms: 5_000,
        },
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
        "\n{:<38} | {:>7} | {:>12} | {:>6} | {:>8} | {:>8} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9}",
        "Variant (Measured)",
        "GETs/q",
        "get_ranges/q",
        "post/q",
        "rerank/q",
        "KiB/q",
        "cold p50",
        "cold p95",
        "warm p50",
        "warm p95",
        "recall@10"
    );
    println!("{}", "-".repeat(154));
    for row in &ab_rows {
        let q = row.cold.total_requests().max(1) as f64;
        println!(
            "{:<38} | {:>7.1} | {:>12.1} | {:>6.1} | {:>8.1} | {:>8.1} | {:>7.2}ms | {:>7.2}ms | {:>7.2}ms | {:>7.2}ms | {:>9.3}",
            row.label,
            row.cold.full_gets_per_query(),
            row.cold.get_ranges_per_query(),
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
