//! Matched, order-balanced HTTP replay comparing JSON vs `S3QB\x01` binary queries
//! for a broad numeric range filter (`shard >= 0`) across multiple shards.
//!
//! Default test verifies wire parity and `explain.observed.timings_us` fields
//! (`request_decode`, `response_encode`). The `#[ignore]` release replay measures
//! `c=16` latency/QPS in both orders (JSON-first and S3QB-first) and prints all
//! explain stage timings.

use object_store::memory::InMemory;
use s3search::{
    admission::{AdmissionClock, AdmissionConfig, LocalAdmission},
    api::{
        Api, ApiConfig,
        native_http::{
            NATIVE_BINARY_QUERY_CONTENT_TYPE, NativeApiServer, encode_binary_query_body,
        },
    },
    auth::{BearerCredential, SigV4Verifier},
    catalog::ObjectCatalog,
    engine::{Engine, EngineLimits},
    metadata::object::ObjectMetadata,
    policy::{
        AllocationLease, BudgetClass, BudgetLimit, EffectivePolicy, Limits, TenantStatus, TierRef,
    },
    storage::ObjectStoreBlob,
};
use serde_json::{Value, json};
use std::{
    net::SocketAddr,
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::sync::Barrier;

const REGION: &str = "us-east-1";
const ACCOUNT_ID: &str = "123456789012";
const TENANT: &str = "broad-replay-tenant";
const BEARER_TOKEN: &str = "s3s_live_broad-replay_synthetic-secret-token-0001";
const NAMESPACE: &str = "broad-replay-ns";
const SHARD_COUNT: usize = 4;
const VECTOR_DIM: usize = 768;
const TOP_K: usize = 10;

#[derive(Default)]
struct ZeroClock;

impl AdmissionClock for ZeroClock {
    fn now(&self) -> Duration {
        Duration::ZERO
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Encoding {
    Json,
    S3qb,
}

impl Encoding {
    fn label(self) -> &'static str {
        match self {
            Self::Json => "json",
            Self::S3qb => "s3qb",
        }
    }

    fn content_type(self) -> &'static str {
        match self {
            Self::Json => "application/json",
            Self::S3qb => NATIVE_BINARY_QUERY_CONTENT_TYPE,
        }
    }
}

fn synthetic_vector(seed: usize, dim: usize) -> Vec<f32> {
    let mut raw: Vec<f32> = (0..dim)
        .map(|i| {
            let x = ((seed
                .wrapping_mul(1_103_515_245)
                .wrapping_add(i.wrapping_mul(12_345))
                .wrapping_add(97))
                % 10_000) as f32;
            (x / 5_000.0) - 1.0
        })
        .collect();
    let norm = raw
        .iter()
        .map(|v| (*v as f64) * (*v as f64))
        .sum::<f64>()
        .sqrt() as f32;
    if norm > 0.0 {
        for v in &mut raw {
            *v /= norm;
        }
    }
    raw
}

fn build_request_body(encoding: Encoding, vector: &[f32], explain: bool) -> Vec<u8> {
    let filter = json!({ "shard": { "$gte": 0 } });
    match encoding {
        Encoding::Json => serde_json::to_vec(&json!({
            "mode": "vector",
            "vector": vector,
            "top_k": TOP_K,
            "filter": filter,
            "include_metadata": true,
            "include_vector": false,
            "explain": explain
        }))
        .expect("serialize json query"),
        Encoding::S3qb => {
            let meta = serde_json::to_vec(&json!({
                "mode": "vector",
                "top_k": TOP_K,
                "filter": filter,
                "include_metadata": true,
                "include_vector": false,
                "explain": explain
            }))
            .expect("serialize s3qb meta");
            encode_binary_query_body(&meta, vector).expect("encode s3qb body")
        }
    }
}

fn build_generous_admission(tenant: &str) -> Arc<LocalAdmission> {
    let admission = Arc::new(
        LocalAdmission::new(
            AdmissionConfig {
                cell: "replay-cell".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec![tenant.into()],
                tenant_foreground_concurrency: 8,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 4,
                clock_uncertainty: Duration::from_secs(1),
            },
            Arc::new(ZeroClock),
        )
        .expect("create admission"),
    );
    let mut limits = Limits::development();
    limits.max_concurrency = 8;
    limits.budgets = std::array::from_fn(|_| BudgetLimit {
        units_per_window: 1_000_000,
        max_grant_units: 1_000_000,
        burst: 1_000_000,
    });
    let policy = EffectivePolicy {
        tenant: tenant.into(),
        revision: 1,
        tier: TierRef {
            tenant: None,
            id: "pro".into(),
            version: 1,
        },
        status: TenantStatus::Active,
        limits,
        revoked_access_keys: vec![],
        effective_by_ms: 30_000,
    };
    for class in [
        BudgetClass::Maintenance,
        BudgetClass::Query,
        BudgetClass::Write,
        BudgetClass::Admin,
    ] {
        let attempt = admission
            .begin_refresh(tenant, class)
            .expect("begin refresh");
        let max_grant = policy.limits.budgets[class.index()].max_grant_units;
        let lease = AllocationLease {
            allocation_id: attempt.allocation_id().into(),
            tenant: tenant.into(),
            cell: admission.cell().into(),
            process: admission.process().into(),
            budget: class,
            epoch: 1,
            policy_revision: 1,
            issued_at_ms: 60_000,
            expires_at_ms: 90_000,
            window: 1,
            units: max_grant,
            concurrency: if class == BudgetClass::Maintenance {
                1
            } else {
                8
            },
            policy: policy.clone(),
        };
        admission.install(&attempt, lease).expect("install lease");
    }
    admission
}

struct ReplayFixture {
    server: NativeApiServer,
    addr: SocketAddr,
    client: reqwest::Client,
}

async fn setup_fixture(doc_count: usize, with_admission: bool) -> ReplayFixture {
    let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
    let cond_budget = s3v_objstore::ConditionalOperationBudget::from_shared_operations(Arc::new(
        tokio::sync::Semaphore::new(256),
    ));
    let io_budget = s3v_objstore::ImmutableIoBudget::with_concurrency(256).expect("io budget");
    let metadata = Arc::new(
        ObjectMetadata::new(store.clone(), "broad-replay", None)
            .expect("metadata")
            .with_collapsed_direct_wal(true)
            .with_shared_conditional_budget(&cond_budget)
            .with_shared_immutable_io_budget(&io_budget),
    );
    let catalog = Arc::new(
        ObjectCatalog::new(store.clone(), "broad-replay", None, metadata.clone())
            .expect("catalog")
            .with_shared_conditional_budget(&cond_budget),
    );
    let blobs = Arc::new(
        ObjectStoreBlob::new(store)
            .with_conditional_blobs()
            .with_shared_io_budget(&io_budget),
    );
    let engine = Arc::new(
        Engine::with_limits(
            metadata,
            blobs,
            EngineLimits {
                operations: 256,
                cpu_tasks: 256,
                background_operations: 4,
            },
        )
        .expect("engine")
        .with_checkpoint_cache(64 * 1024 * 1024),
    );
    let mut api = Api::new(
        engine,
        catalog,
        ApiConfig {
            region: REGION.into(),
            account_id: ACCOUNT_ID.into(),
            writer_owner: "broad-replay-writer".into(),
        },
    )
    .expect("api")
    .with_operation_limit(256);
    if with_admission {
        api = api.with_admission(build_generous_admission(TENANT));
    }
    let api = Arc::new(api);
    let verifier = Arc::new(
        SigV4Verifier::for_directory(REGION.into())
            .expect("verifier")
            .with_bearer_credentials(vec![BearerCredential::new(
                "broad-replay".into(),
                BEARER_TOKEN.into(),
                TENANT.into(),
            )])
            .expect("bearer"),
    );
    let server = NativeApiServer::bind("127.0.0.1:0".parse().unwrap(), true, api, verifier)
        .await
        .expect("bind native server");
    let addr = server.local_addr();
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(32)
        .tcp_nodelay(true)
        .build()
        .expect("http client");

    let create_body = serde_json::to_vec(&json!({
        "vector": { "dimension": VECTOR_DIM, "metric": "cosine" },
        "shard_count": SHARD_COUNT
    }))
    .unwrap();
    let create_resp = client
        .put(format!("http://{addr}/v1/namespaces/{NAMESPACE}"))
        .bearer_auth(BEARER_TOKEN)
        .header("content-type", "application/json")
        .body(create_body)
        .send()
        .await
        .expect("create namespace");
    assert_eq!(create_resp.status().as_u16(), 201);

    let batch_size = 64usize;
    let mut start = 0usize;
    while start < doc_count {
        let end = (start + batch_size).min(doc_count);
        let docs: Vec<Value> = (start..end)
            .map(|i| {
                json!({
                    "key": format!("doc-{i:04}"),
                    "vector": synthetic_vector(i + 1, VECTOR_DIM),
                    "metadata": {
                        "shard": (i % SHARD_COUNT) as i64,
                        "group": format!("g-{}", i % 8),
                        "seq": i as i64
                    }
                })
            })
            .collect();
        let upsert_body = serde_json::to_vec(&json!({ "documents": docs })).unwrap();
        let upsert_resp = client
            .post(format!("http://{addr}/v1/namespaces/{NAMESPACE}/documents"))
            .bearer_auth(BEARER_TOKEN)
            .header("content-type", "application/json")
            .body(upsert_body)
            .send()
            .await
            .expect("upsert batch");
        assert_eq!(upsert_resp.status().as_u16(), 200);
        start = end;
    }

    // Hint cache warm across shards so both encodings start from matched warm state.
    let warm_resp = client
        .get(format!(
            "http://{addr}/v1/namespaces/{NAMESPACE}/hint_cache_warm"
        ))
        .bearer_auth(BEARER_TOKEN)
        .send()
        .await
        .expect("cache warm");
    assert_eq!(warm_resp.status().as_u16(), 200);

    ReplayFixture {
        server,
        addr,
        client,
    }
}

async fn send_query(
    client: &reqwest::Client,
    addr: SocketAddr,
    encoding: Encoding,
    body: bytes::Bytes,
) -> (u16, Value) {
    let resp = client
        .post(format!("http://{addr}/v1/namespaces/{NAMESPACE}/query"))
        .bearer_auth(BEARER_TOKEN)
        .header("content-type", encoding.content_type())
        .body(body)
        .send()
        .await
        .expect("send query");
    let status = resp.status().as_u16();
    let payload = resp.bytes().await.expect("read body");
    let json: Value = serde_json::from_slice(&payload).expect("decode response json");
    (status, json)
}

fn extract_hits(resp: &Value) -> Vec<(String, f64)> {
    resp["hits"]
        .as_array()
        .expect("hits array")
        .iter()
        .map(|h| {
            (
                h["key"].as_str().expect("hit key").to_owned(),
                h["score"].as_f64().expect("hit score"),
            )
        })
        .collect()
}

fn assert_hits_match(json_resp: &Value, s3qb_resp: &Value) {
    let a = extract_hits(json_resp);
    let b = extract_hits(s3qb_resp);
    assert_eq!(a.len(), b.len(), "hit counts differ");
    assert!(!a.is_empty(), "expected non-empty hits");
    for ((ka, sa), (kb, sb)) in a.iter().zip(b.iter()) {
        assert_eq!(ka, kb, "hit key mismatch");
        assert!(
            (sa - sb).abs() <= 1e-12,
            "score mismatch for {ka}: json={sa} s3qb={sb}"
        );
    }
}

#[tokio::test]
async fn json_and_s3qb_match_hits_and_populate_explain_stage_timings() {
    let fixture = setup_fixture(32, true).await;
    let query_vec = synthetic_vector(4242, VECTOR_DIM);

    let json_no_explain = bytes::Bytes::from(build_request_body(Encoding::Json, &query_vec, false));
    let s3qb_no_explain = bytes::Bytes::from(build_request_body(Encoding::S3qb, &query_vec, false));
    let (sj, rj) = send_query(
        &fixture.client,
        fixture.addr,
        Encoding::Json,
        json_no_explain,
    )
    .await;
    let (sb, rb) = send_query(
        &fixture.client,
        fixture.addr,
        Encoding::S3qb,
        s3qb_no_explain,
    )
    .await;
    assert_eq!(sj, 200, "json query failed: {rj}");
    assert_eq!(sb, 200, "s3qb query failed: {rb}");
    assert_hits_match(&rj, &rb);
    assert!(rj.get("explain").is_none(), "json explain must be omitted");
    assert!(rb.get("explain").is_none(), "s3qb explain must be omitted");

    let json_explain = bytes::Bytes::from(build_request_body(Encoding::Json, &query_vec, true));
    let s3qb_explain = bytes::Bytes::from(build_request_body(Encoding::S3qb, &query_vec, true));
    let (sj, ej) = send_query(&fixture.client, fixture.addr, Encoding::Json, json_explain).await;
    let (sb, eb) = send_query(&fixture.client, fixture.addr, Encoding::S3qb, s3qb_explain).await;
    assert_eq!(sj, 200, "json explain query failed: {ej}");
    assert_eq!(sb, 200, "s3qb explain query failed: {eb}");
    assert_hits_match(&ej, &eb);

    for (label, resp) in [("json", &ej), ("s3qb", &eb)] {
        let explain = resp.get("explain").unwrap_or_else(|| {
            panic!("{label} response missing explain: {resp}");
        });
        assert_eq!(explain["schema_version"], 1, "{label} schema_version");
        let probed = explain["observed"]["probed_shards"]
            .as_u64()
            .expect("probed_shards");
        assert!(probed > 0, "{label} should probe shards");
        let timings = &explain["observed"]["timings_us"];
        for field in [
            "total",
            "request_decode",
            "admit_wait",
            "routing_plan",
            "snapshot_select",
            "shard_probe",
            "stage_b_merge",
            "response_encode",
        ] {
            assert!(
                timings.get(field).and_then(Value::as_u64).is_some(),
                "{label} missing timings_us.{field}: {timings}"
            );
        }
    }

    assert!(
        ej["explain"]["observed"]["timings_us"]["request_decode"]
            .as_u64()
            .unwrap()
            > 0,
        "768d JSON request_decode should be >= 1us: {}",
        ej["explain"]["observed"]["timings_us"]
    );

    fixture.server.shutdown().await.expect("shutdown server");
}

#[derive(Debug)]
struct ReplayStats {
    encoding: Encoding,
    order: &'static str,
    requests: usize,
    errors: usize,
    qps: f64,
    p50_us: u64,
    p95_us: u64,
    p99_us: u64,
    payload_bytes: usize,
}

fn percentile_us(sorted: &[u64], pct: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = ((sorted.len() - 1) as f64 * pct).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

async fn run_concurrent_phase(
    client: &reqwest::Client,
    addr: SocketAddr,
    encoding: Encoding,
    order: &'static str,
    body: bytes::Bytes,
    concurrency: usize,
    per_worker_iters: usize,
) -> ReplayStats {
    let payload_bytes = body.len();
    let total_requests = concurrency * per_worker_iters;
    let barrier = Arc::new(Barrier::new(concurrency));
    let started = Instant::now();
    let mut handles = Vec::with_capacity(concurrency);
    for _ in 0..concurrency {
        let client = client.clone();
        let body = body.clone();
        let barrier = Arc::clone(&barrier);
        handles.push(tokio::spawn(async move {
            let mut latencies = Vec::with_capacity(per_worker_iters);
            let mut errors = 0usize;
            barrier.wait().await;
            for _ in 0..per_worker_iters {
                let t0 = Instant::now();
                let resp = client
                    .post(format!("http://{addr}/v1/namespaces/{NAMESPACE}/query"))
                    .bearer_auth(BEARER_TOKEN)
                    .header("content-type", encoding.content_type())
                    .body(body.clone())
                    .send()
                    .await;
                match resp {
                    Ok(r) => {
                        let status = r.status().as_u16();
                        let _ = r.bytes().await;
                        if status != 200 {
                            errors += 1;
                        }
                    }
                    Err(_) => errors += 1,
                }
                latencies.push(t0.elapsed().as_micros() as u64);
            }
            (latencies, errors)
        }));
    }

    let mut all_latencies = Vec::with_capacity(total_requests);
    let mut errors = 0usize;
    for h in handles {
        let (lats, errs) = h.await.expect("worker task");
        all_latencies.extend(lats);
        errors += errs;
    }
    let elapsed_s = started.elapsed().as_secs_f64();
    all_latencies.sort_unstable();
    ReplayStats {
        encoding,
        order,
        requests: total_requests,
        errors,
        qps: (total_requests as f64) / elapsed_s.max(1e-9),
        p50_us: percentile_us(&all_latencies, 0.50),
        p95_us: percentile_us(&all_latencies, 0.95),
        p99_us: percentile_us(&all_latencies, 0.99),
        payload_bytes,
    }
}

async fn sample_explain_median(
    client: &reqwest::Client,
    addr: SocketAddr,
    encoding: Encoding,
    body: bytes::Bytes,
    samples: usize,
) -> [u64; 8] {
    let fields = [
        "request_decode",
        "admit_wait",
        "routing_plan",
        "snapshot_select",
        "shard_probe",
        "stage_b_merge",
        "response_encode",
        "total",
    ];
    let mut buckets: [Vec<u64>; 8] = std::array::from_fn(|_| Vec::with_capacity(samples));
    for _ in 0..samples {
        let (status, resp) = send_query(client, addr, encoding, body.clone()).await;
        assert_eq!(status, 200, "explain sample failed: {resp}");
        let timings = &resp["explain"]["observed"]["timings_us"];
        for (idx, field) in fields.iter().enumerate() {
            buckets[idx].push(timings[field].as_u64().unwrap_or(0));
        }
    }
    std::array::from_fn(|idx| {
        buckets[idx].sort_unstable();
        percentile_us(&buckets[idx], 0.50)
    })
}

async fn run_replay_suite(label: &str, with_admission: bool, concurrency: usize) {
    let warmup_iters = 8usize;
    let measure_iters = 40usize;
    let fixture = setup_fixture(256, with_admission).await;
    let query_vec = synthetic_vector(4242, VECTOR_DIM);
    let json_body = bytes::Bytes::from(build_request_body(Encoding::Json, &query_vec, false));
    let s3qb_body = bytes::Bytes::from(build_request_body(Encoding::S3qb, &query_vec, false));
    let json_explain_body =
        bytes::Bytes::from(build_request_body(Encoding::Json, &query_vec, true));
    let s3qb_explain_body =
        bytes::Bytes::from(build_request_body(Encoding::S3qb, &query_vec, true));

    // Parity check + warmup.
    let (sj, rj) = send_query(
        &fixture.client,
        fixture.addr,
        Encoding::Json,
        json_body.clone(),
    )
    .await;
    let (sb, rb) = send_query(
        &fixture.client,
        fixture.addr,
        Encoding::S3qb,
        s3qb_body.clone(),
    )
    .await;
    assert_eq!(sj, 200);
    assert_eq!(sb, 200);
    assert_hits_match(&rj, &rb);

    let _ = run_concurrent_phase(
        &fixture.client,
        fixture.addr,
        Encoding::Json,
        "warmup",
        json_body.clone(),
        concurrency,
        warmup_iters,
    )
    .await;
    let _ = run_concurrent_phase(
        &fixture.client,
        fixture.addr,
        Encoding::S3qb,
        "warmup",
        s3qb_body.clone(),
        concurrency,
        warmup_iters,
    )
    .await;

    let round1_json = run_concurrent_phase(
        &fixture.client,
        fixture.addr,
        Encoding::Json,
        "json-first",
        json_body.clone(),
        concurrency,
        measure_iters,
    )
    .await;
    let round1_s3qb = run_concurrent_phase(
        &fixture.client,
        fixture.addr,
        Encoding::S3qb,
        "json-first",
        s3qb_body.clone(),
        concurrency,
        measure_iters,
    )
    .await;

    let round2_s3qb = run_concurrent_phase(
        &fixture.client,
        fixture.addr,
        Encoding::S3qb,
        "s3qb-first",
        s3qb_body.clone(),
        concurrency,
        measure_iters,
    )
    .await;
    let round2_json = run_concurrent_phase(
        &fixture.client,
        fixture.addr,
        Encoding::Json,
        "s3qb-first",
        json_body.clone(),
        concurrency,
        measure_iters,
    )
    .await;

    println!(
        "\n=== broad_shard_ge0 replay ({label}, c={concurrency}, dim={VECTOR_DIM}, shards={SHARD_COUNT}) ==="
    );
    println!(
        "{:<12} {:<6} {:>7} {:>6} {:>6} {:>9} {:>9} {:>9} {:>9}",
        "order", "enc", "bytes", "reqs", "errs", "QPS", "p50_us", "p95_us", "p99_us"
    );
    for stats in [&round1_json, &round1_s3qb, &round2_s3qb, &round2_json] {
        assert_eq!(stats.errors, 0, "replay errors in {stats:?}");
        println!(
            "{:<12} {:<6} {:>7} {:>6} {:>6} {:>9.1} {:>9} {:>9} {:>9}",
            stats.order,
            stats.encoding.label(),
            stats.payload_bytes,
            stats.requests,
            stats.errors,
            stats.qps,
            stats.p50_us,
            stats.p95_us,
            stats.p99_us
        );
    }

    let json_stages = sample_explain_median(
        &fixture.client,
        fixture.addr,
        Encoding::Json,
        json_explain_body,
        15,
    )
    .await;
    let s3qb_stages = sample_explain_median(
        &fixture.client,
        fixture.addr,
        Encoding::S3qb,
        s3qb_explain_body,
        15,
    )
    .await;
    println!("\n--- explain median stage timings (us, n=15) [{label}] ---");
    println!(
        "{:<16} {:>10} {:>10} {:>10}",
        "stage", "json_us", "s3qb_us", "delta_us"
    );
    for (idx, name) in [
        "request_decode",
        "admit_wait",
        "routing_plan",
        "snapshot_select",
        "shard_probe",
        "stage_b_merge",
        "response_encode",
        "total",
    ]
    .iter()
    .enumerate()
    {
        let delta = json_stages[idx] as i64 - s3qb_stages[idx] as i64;
        println!(
            "{:<16} {:>10} {:>10} {:>+10}",
            name, json_stages[idx], s3qb_stages[idx], delta
        );
    }

    fixture.server.shutdown().await.expect("shutdown server");
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "performance replay; run with --release -- --ignored --nocapture"]
async fn broad_shard_ge0_json_vs_s3qb_replay_c16() {
    run_replay_suite("admission=off", false, 16).await;
    run_replay_suite("admission=on", true, 8).await;
}
