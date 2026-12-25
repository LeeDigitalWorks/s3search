//! Multi-tenant isolation, noisy-neighbor fairness, and soft reader affinity
//! integration + calibrated `--release` simulation profiles.

#[path = "e2e_serving_profile/spaces_store.rs"]
#[allow(dead_code)]
mod spaces_store;

use bytes::Bytes;
use object_store::memory::InMemory;
use parking_lot::RwLock;
use s3search::{
    admission::{AdmissionClock, AdmissionConfig, LocalAdmission, WfqConfig},
    api::{
        AffinityKey, Api, ApiConfig, ReaderAffinityConfig, ReaderAffinityMetrics, ReaderNodeSpec,
        ReaderPool, ReaderRoutingMode, ResidencyTier, native_http::NativeApiServer,
    },
    auth::{BearerCredential, SigV4Verifier},
    catalog::{Catalog, ObjectCatalog},
    engine::{Engine, EngineLimits, Principal},
    metadata::object::ObjectMetadata,
    policy::{AllocationLease, BudgetClass, EffectivePolicy, Limits, TenantStatus, TierRef},
    storage::ObjectStoreBlob,
};
use s3v_query::snapshot::{ResidentCacheEntry, compute_fleet_duplicate_aggregate};
use serde_json::{Value, json};
use spaces_store::{CalibratedSpacesConfig, CalibratedSpacesStore};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

struct MonotonicClock {
    started: Instant,
}

impl Default for MonotonicClock {
    fn default() -> Self {
        Self {
            started: Instant::now(),
        }
    }
}

impl AdmissionClock for MonotonicClock {
    fn now(&self) -> Duration {
        self.started.elapsed()
    }
}

#[derive(Default)]
struct ManualClock {
    now_ms: AtomicU64,
}

impl ManualClock {
    fn advance_ms(&self, delta_ms: u64) {
        self.now_ms.fetch_add(delta_ms, Ordering::AcqRel);
    }
}

impl AdmissionClock for ManualClock {
    fn now(&self) -> Duration {
        Duration::from_millis(self.now_ms.load(Ordering::Acquire))
    }
}

struct GrantShape {
    units: u64,
    burst: u64,
    units_per_window: u64,
    max_concurrency: u32,
}

fn make_bearer(id: &str, tenant: &str) -> (BearerCredential, String) {
    let token = format!("s3s_live_{id}_syntheticsecret0001");
    (
        BearerCredential::new(id.to_owned(), token.clone(), tenant.to_owned()),
        token,
    )
}

fn install_uniform_tenant_leases(
    admission: &LocalAdmission,
    tenant: &str,
    revision: u64,
    shape: &GrantShape,
) {
    let mut limits = Limits::development();
    limits.max_concurrency = shape.max_concurrency;
    for b in &mut limits.budgets {
        b.units_per_window = shape.units_per_window;
        b.max_grant_units = shape.units_per_window;
        b.burst = shape.burst.min(b.max_grant_units);
    }
    let policy = EffectivePolicy {
        tenant: tenant.into(),
        revision,
        tier: TierRef {
            tenant: None,
            id: "isolated-tier".into(),
            version: 1,
        },
        status: TenantStatus::Active,
        limits,
        revoked_access_keys: Vec::new(),
        effective_by_ms: 30_000,
    };
    for class in [
        BudgetClass::Query,
        BudgetClass::Write,
        BudgetClass::Admin,
        BudgetClass::Work,
        BudgetClass::Maintenance,
    ] {
        let concurrency = if class == BudgetClass::Maintenance {
            1
        } else {
            shape.max_concurrency
        };
        let attempt = admission.begin_refresh(tenant, class).unwrap();
        let wire = AllocationLease {
            allocation_id: attempt.allocation_id().into(),
            tenant: tenant.into(),
            cell: admission.cell().into(),
            process: admission.process().into(),
            budget: class,
            epoch: revision,
            policy_revision: revision,
            issued_at_ms: 60_000,
            expires_at_ms: 90_000,
            window: 1,
            units: shape.units.min(shape.units_per_window),
            concurrency,
            policy: policy.clone(),
        };
        admission.install(&attempt, wire).unwrap();
    }
}

fn make_unit_vec(dim: usize, seed: usize) -> Vec<f32> {
    let mut v = vec![0.0_f32; dim];
    for (i, slot) in v.iter_mut().enumerate() {
        let angle = ((seed * 31 + i * 17) % 360) as f32 * (std::f32::consts::PI / 180.0);
        *slot = angle.sin() + 0.25 * ((seed ^ i) % 5) as f32;
    }
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
    for x in &mut v {
        *x /= norm;
    }
    v
}

async fn send_json_http(
    client: &reqwest::Client,
    method: reqwest::Method,
    url: &str,
    token: &str,
    payload: &Value,
) -> (u16, Value) {
    let resp = client
        .request(method, url)
        .header("authorization", format!("Bearer {token}"))
        .header("content-type", "application/json")
        .body(serde_json::to_vec(payload).unwrap())
        .send()
        .await
        .unwrap();
    let status = resp.status().as_u16();
    let raw = resp.bytes().await.unwrap();
    let val = if raw.is_empty() {
        json!({})
    } else {
        serde_json::from_slice(&raw).unwrap_or_else(|_| json!({}))
    };
    (status, val)
}

async fn create_namespace_http(
    client: &reqwest::Client,
    endpoint: &str,
    token: &str,
    ns: &str,
    dim: usize,
) {
    let url = format!("{endpoint}/v1/namespaces/{ns}");
    let body = json!({
        "vector": {
            "dimension": dim,
            "metric": "cosine",
        },
        "text_enabled": false,
    });
    let (status, resp_body) =
        send_json_http(client, reqwest::Method::PUT, &url, token, &body).await;
    assert_eq!(status, 201, "create namespace {ns}: {resp_body}");
}

async fn upsert_docs_http(
    client: &reqwest::Client,
    endpoint: &str,
    token: &str,
    ns: &str,
    prefix: &str,
    count: usize,
    dim: usize,
) {
    let url = format!("{endpoint}/v1/namespaces/{ns}/documents");
    for start in (0..count).step_by(128) {
        let end = (start + 128).min(count);
        let docs: Vec<Value> = (start..end)
            .map(|i| {
                json!({
                    "key": format!("{prefix}-{i:04}"),
                    "vector": make_unit_vec(dim, i + 1),
                    "metadata": {
                        "bucket10": i % 10,
                        "tenant_tag": prefix,
                    },
                })
            })
            .collect();
        let (status, resp_body) = send_json_http(
            client,
            reqwest::Method::POST,
            &url,
            token,
            &json!({ "documents": docs }),
        )
        .await;
        assert_eq!(status, 200, "upsert docs {ns} {start}..{end}: {resp_body}");
    }
}

async fn post_query_http(
    client: &reqwest::Client,
    endpoint: &str,
    token: &str,
    ns: &str,
    body: Bytes,
) -> (u16, Vec<String>, f64) {
    let url = format!("{endpoint}/v1/namespaces/{ns}/query");
    let t0 = Instant::now();
    let resp = client
        .post(url)
        .header("authorization", format!("Bearer {token}"))
        .header("content-type", "application/json")
        .body(body)
        .send()
        .await
        .unwrap();
    let elapsed_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
    let status = resp.status().as_u16();
    let raw = resp.bytes().await.unwrap();
    let keys = if status == 200 {
        let parsed: Value = serde_json::from_slice(&raw).unwrap();
        parsed["hits"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|h| h["key"].as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    (status, keys, elapsed_us)
}

fn percentile_ms(sorted_us: &[f64], p: f64) -> f64 {
    if sorted_us.is_empty() {
        return 0.0;
    }
    let idx = ((sorted_us.len() - 1) as f64 * p).round() as usize;
    sorted_us[idx.min(sorted_us.len() - 1)] / 1_000.0
}

fn build_server_components(
    store: Arc<dyn object_store::ObjectStore>,
    cache_bytes: usize,
    per_tenant_cache_bytes: Option<usize>,
    admission: Option<Arc<LocalAdmission>>,
) -> (Arc<Engine>, Arc<ObjectCatalog>, Arc<Api>) {
    let metadata = Arc::new(
        ObjectMetadata::new(store.clone(), "multi_tenant_iso", None)
            .unwrap()
            .with_collapsed_direct_wal(true),
    );
    let catalog = Arc::new(
        ObjectCatalog::new(store.clone(), "multi_tenant_iso", None, metadata.clone()).unwrap(),
    );
    let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
    let mut engine = Engine::with_limits(
        metadata,
        blobs,
        EngineLimits {
            operations: 512,
            cpu_tasks: 16,
            background_operations: 4,
        },
    )
    .unwrap()
    .with_checkpoint_cache_policy(cache_bytes, true);
    if let Some(cap) = per_tenant_cache_bytes {
        engine = engine.with_per_tenant_cache_budget(cap);
    }
    let engine = Arc::new(engine);
    let mut api = Api::new(
        Arc::clone(&engine),
        catalog.clone(),
        ApiConfig {
            region: "us-east-1".into(),
            account_id: "123456789012".into(),
            writer_owner: "isolation-node".into(),
        },
    )
    .unwrap()
    .with_operation_limit(512);
    if let Some(adm) = admission {
        api = api.with_admission(adm);
    }
    (engine, catalog, Arc::new(api))
}

#[tokio::test]
async fn multi_credential_shared_index_isolation_and_no_starvation() {
    let tenants = vec!["tenant-shared".to_string()];
    let admission = Arc::new(
        LocalAdmission::new(
            AdmissionConfig {
                cell: "iso_cell".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants,
                tenant_foreground_concurrency: 6,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 4,
                clock_uncertainty: Duration::from_secs(1),
            },
            Arc::new(MonotonicClock::default()),
        )
        .unwrap()
        .with_per_credential_concurrency(2)
        .unwrap(),
    );
    install_uniform_tenant_leases(
        &admission,
        "tenant-shared",
        1,
        &GrantShape {
            units: 10_000,
            burst: 10_000,
            units_per_window: 10_000,
            max_concurrency: 6,
        },
    );

    let (cred_busy, tok_busy) = make_bearer("cred-busy", "tenant-shared");
    let (cred_quiet, tok_quiet) = make_bearer("cred-quiet", "tenant-shared");
    let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
    let (_, _, api) =
        build_server_components(store, 16 * 1024 * 1024, None, Some(admission.clone()));
    let verifier = Arc::new(
        SigV4Verifier::for_directory("us-east-1".into())
            .unwrap()
            .with_bearer_credentials(vec![cred_busy, cred_quiet])
            .unwrap(),
    );
    let server = NativeApiServer::bind("127.0.0.1:0".parse().unwrap(), true, api, verifier)
        .await
        .unwrap();
    let endpoint = format!("http://{}", server.local_addr());
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(16)
        .build()
        .unwrap();

    create_namespace_http(&client, &endpoint, &tok_quiet, "shared-ns", 8).await;
    upsert_docs_http(&client, &endpoint, &tok_quiet, "shared-ns", "shared", 16, 8).await;

    let query_body = Bytes::from(
        json!({
            "vector": make_unit_vec(8, 1),
            "top_k": 5,
            "consistency": "eventual",
        })
        .to_string(),
    );

    // Hold cred-busy's 2 allowed foreground permits while cred-quiet runs 2 concurrent workers.
    let held_busy_1 = admission
        .admit("tenant-shared", Some("cred-busy"), BudgetClass::Query, 1)
        .unwrap();
    let held_busy_2 = admission
        .admit("tenant-shared", Some("cred-busy"), BudgetClass::Query, 1)
        .unwrap();

    let busy_futs: Vec<_> = (0..12)
        .map(|_| {
            let c = client.clone();
            let ep = endpoint.clone();
            let tok = tok_busy.clone();
            let body = query_body.clone();
            tokio::spawn(async move { post_query_http(&c, &ep, &tok, "shared-ns", body).await.0 })
        })
        .collect();
    let quiet_futs: Vec<_> = (0..2)
        .map(|_| {
            let c = client.clone();
            let ep = endpoint.clone();
            let tok = tok_quiet.clone();
            let body = query_body.clone();
            tokio::spawn(async move {
                let mut out = Vec::with_capacity(12);
                for _ in 0..12 {
                    out.push(post_query_http(&c, &ep, &tok, "shared-ns", body.clone()).await);
                }
                out
            })
        })
        .collect();

    let mut busy_429 = 0usize;
    for h in busy_futs {
        if h.await.unwrap() == 429 {
            busy_429 += 1;
        }
    }
    assert_eq!(
        busy_429, 12,
        "cred-busy must be capped while slot is saturated"
    );

    for h in quiet_futs {
        for (status, hits, _) in h.await.unwrap() {
            assert_eq!(status, 200, "cred-quiet must never be starved by cred-busy");
            assert_eq!(hits.len(), 5);
        }
    }

    drop((held_busy_1, held_busy_2));
    let (after_release, hits, _) =
        post_query_http(&client, &endpoint, &tok_busy, "shared-ns", query_body).await;
    assert_eq!(
        after_release, 200,
        "cred-busy recovers immediately on permit drop"
    );
    assert_eq!(hits.len(), 5);
    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn multi_tenant_cache_and_admission_isolation_zero_cross_tenant_leak() {
    let tenants = vec!["tenant-hot".to_string(), "tenant-quiet".to_string()];
    let admission = Arc::new(
        LocalAdmission::new(
            AdmissionConfig {
                cell: "iso_cell".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants,
                tenant_foreground_concurrency: 6,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 4,
                clock_uncertainty: Duration::from_secs(1),
            },
            Arc::new(MonotonicClock::default()),
        )
        .unwrap(),
    );
    install_uniform_tenant_leases(
        &admission,
        "tenant-hot",
        1,
        &GrantShape {
            units: 12,
            burst: 12,
            units_per_window: 12,
            max_concurrency: 4,
        },
    );
    install_uniform_tenant_leases(
        &admission,
        "tenant-quiet",
        1,
        &GrantShape {
            units: 1_000,
            burst: 1_000,
            units_per_window: 1_000,
            max_concurrency: 4,
        },
    );

    let (cred_hot, tok_hot) = make_bearer("key-hot", "tenant-hot");
    let (cred_quiet, tok_quiet) = make_bearer("key-quiet", "tenant-quiet");
    let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
    let (_, _, api) = build_server_components(
        store,
        32 * 1024 * 1024,
        Some(8 * 1024 * 1024),
        Some(admission),
    );
    let verifier = Arc::new(
        SigV4Verifier::for_directory("us-east-1".into())
            .unwrap()
            .with_bearer_credentials(vec![cred_hot, cred_quiet])
            .unwrap(),
    );
    let server = NativeApiServer::bind("127.0.0.1:0".parse().unwrap(), true, api, verifier)
        .await
        .unwrap();
    let endpoint = format!("http://{}", server.local_addr());
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(16)
        .build()
        .unwrap();

    create_namespace_http(&client, &endpoint, &tok_hot, "shared-name", 8).await;
    upsert_docs_http(
        &client,
        &endpoint,
        &tok_hot,
        "shared-name",
        "hot-doc",
        24,
        8,
    )
    .await;

    create_namespace_http(&client, &endpoint, &tok_quiet, "shared-name", 8).await;
    upsert_docs_http(
        &client,
        &endpoint,
        &tok_quiet,
        "shared-name",
        "quiet-doc",
        24,
        8,
    )
    .await;

    let hot_filtered = Bytes::from(
        json!({
            "vector": make_unit_vec(8, 3),
            "top_k": 5,
            "filter": { "bucket10": 1 },
            "consistency": "eventual",
        })
        .to_string(),
    );
    let quiet_query = Bytes::from(
        json!({
            "vector": make_unit_vec(8, 3),
            "top_k": 5,
            "consistency": "eventual",
        })
        .to_string(),
    );

    let hot_futs: Vec<_> = (0..16)
        .map(|_| {
            let c = client.clone();
            let ep = endpoint.clone();
            let tok = tok_hot.clone();
            let body = hot_filtered.clone();
            tokio::spawn(async move { post_query_http(&c, &ep, &tok, "shared-name", body).await })
        })
        .collect();
    let quiet_futs: Vec<_> = (0..4)
        .map(|_| {
            let c = client.clone();
            let ep = endpoint.clone();
            let tok = tok_quiet.clone();
            let body = quiet_query.clone();
            tokio::spawn(async move {
                let mut out = Vec::with_capacity(6);
                for _ in 0..6 {
                    out.push(post_query_http(&c, &ep, &tok, "shared-name", body.clone()).await);
                }
                out
            })
        })
        .collect();

    let mut hot_429 = 0usize;
    for h in hot_futs {
        let (status, hits, _) = h.await.unwrap();
        if status == 429 {
            hot_429 += 1;
        } else {
            assert_eq!(status, 200);
            assert!(
                hits.iter().all(|k| k.starts_with("hot-doc-")),
                "cross-tenant leak into tenant-hot: {hits:?}"
            );
        }
    }
    assert!(
        hot_429 > 0,
        "expected weighted filtered burst on tenant-hot to trigger 429"
    );

    for h in quiet_futs {
        for (status, hits, _) in h.await.unwrap() {
            assert_eq!(status, 200, "tenant-quiet must see zero 429/errors");
            assert_eq!(hits.len(), 5);
            assert!(
                hits.iter().all(|k| k.starts_with("quiet-doc-")),
                "cross-tenant leak into tenant-quiet: {hits:?}"
            );
        }
    }

    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn concurrent_tenant_write_and_checkpoint_does_not_stall_neighbor_reader() {
    let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
    let (engine, catalog, api) = build_server_components(store, 16 * 1024 * 1024, None, None);
    let (cred_w, tok_w) = make_bearer("key-w", "tenant-writer");
    let (cred_r, tok_r) = make_bearer("key-r", "tenant-reader");
    let verifier = Arc::new(
        SigV4Verifier::for_directory("us-east-1".into())
            .unwrap()
            .with_bearer_credentials(vec![cred_w, cred_r])
            .unwrap(),
    );
    let server = NativeApiServer::bind("127.0.0.1:0".parse().unwrap(), true, api, verifier)
        .await
        .unwrap();
    let endpoint = format!("http://{}", server.local_addr());
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(16)
        .build()
        .unwrap();

    create_namespace_http(&client, &endpoint, &tok_r, "read-ns", 8).await;
    upsert_docs_http(&client, &endpoint, &tok_r, "read-ns", "rdoc", 64, 8).await;

    create_namespace_http(&client, &endpoint, &tok_w, "write-ns", 8).await;
    upsert_docs_http(&client, &endpoint, &tok_w, "write-ns", "wdoc", 32, 8).await;

    let writer_record = catalog
        .get_index(
            "tenant-writer",
            "write-ns",
            s3search::api::native::DEFAULT_INDEX_NAME,
        )
        .await
        .unwrap();
    let writer_principal = Principal::local("tenant-writer".into()).unwrap();

    let read_body = Bytes::from(
        json!({
            "vector": make_unit_vec(8, 2),
            "top_k": 5,
            "consistency": "strong",
        })
        .to_string(),
    );

    let reader_task = {
        let c = client.clone();
        let ep = endpoint.clone();
        let tok = tok_r.clone();
        let body = read_body.clone();
        tokio::spawn(async move {
            let mut ok = 0usize;
            for _ in 0..32 {
                let (status, hits, _) =
                    post_query_http(&c, &ep, &tok, "read-ns", body.clone()).await;
                assert_eq!(status, 200, "neighbor reader must not error");
                assert_eq!(hits.len(), 5);
                ok += 1;
            }
            ok
        })
    };

    let writer_task = {
        let c = client.clone();
        let ep = endpoint.clone();
        let tok = tok_w.clone();
        let eng = Arc::clone(&engine);
        let wp = writer_principal;
        let wid = writer_record.id.clone();
        tokio::spawn(async move {
            let _ = eng.enqueue_job(&wp, &wid, "job-w34-ckpt").await.unwrap();
            let _ = eng
                .run_job(&wp, &wid, "job-w34-ckpt", "isolation-ckpt-worker")
                .await
                .unwrap();
            let ticket_id = uuid::Uuid::new_v4().to_string();
            let _ = eng.compact(&wp, &wid, &ticket_id).await.unwrap();

            upsert_docs_http(&c, &ep, &tok, "write-ns", "wdoc-post", 8, 8).await;
            let del_url = format!("{ep}/v1/namespaces/write-ns/documents:delete");
            let (del_status, _) = send_json_http(
                &c,
                reqwest::Method::POST,
                &del_url,
                &tok,
                &json!({ "keys": ["wdoc-0000", "wdoc-0001"] }),
            )
            .await;
            assert_eq!(del_status, 200);

            let fetch_url = format!("{ep}/v1/namespaces/write-ns/documents:fetch");
            let (fetch_status, body) = send_json_http(
                &c,
                reqwest::Method::POST,
                &fetch_url,
                &tok,
                &json!({
                    "keys": ["wdoc-post-0000", "wdoc-post-0007", "wdoc-0000", "wdoc-0005"],
                    "include_vector": false,
                    "include_metadata": false,
                }),
            )
            .await;
            assert_eq!(fetch_status, 200);
            let fetched_keys: Vec<&str> = body["documents"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|d| d["key"].as_str())
                .collect();
            assert!(fetched_keys.contains(&"wdoc-post-0000"));
            assert!(fetched_keys.contains(&"wdoc-post-0007"));
            assert!(fetched_keys.contains(&"wdoc-0005"));
            assert!(!fetched_keys.contains(&"wdoc-0000"));
        })
    };

    assert_eq!(reader_task.await.unwrap(), 32);
    writer_task.await.unwrap();
    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn reader_failover_preserves_acknowledged_writes_and_recovers() {
    let store: Arc<dyn object_store::ObjectStore> = Arc::new(CalibratedSpacesStore::new(
        CalibratedSpacesConfig::zero_rtt_cpu_profile(4),
    ));
    let (cred_fo, tok_fo) = make_bearer("key-failover", "tenant-failover");
    let verifier = Arc::new(
        SigV4Verifier::for_directory("us-east-1".into())
            .unwrap()
            .with_bearer_credentials(vec![cred_fo])
            .unwrap(),
    );

    let (_, _, api_0) = build_server_components(store.clone(), 8 * 1024 * 1024, None, None);
    let (_, _, api_1) = build_server_components(store, 8 * 1024 * 1024, None, None);
    let srv_0 = NativeApiServer::bind(
        "127.0.0.1:0".parse().unwrap(),
        true,
        api_0,
        verifier.clone(),
    )
    .await
    .unwrap();
    let srv_1 = NativeApiServer::bind("127.0.0.1:0".parse().unwrap(), true, api_1, verifier)
        .await
        .unwrap();

    let endpoints = [
        format!("http://{}", srv_0.local_addr()),
        format!("http://{}", srv_1.local_addr()),
    ];
    let pool = ReaderPool::new(
        vec![
            ReaderNodeSpec {
                id: "reader-0".into(),
                endpoint: endpoints[0].clone(),
            },
            ReaderNodeSpec {
                id: "reader-1".into(),
                endpoint: endpoints[1].clone(),
            },
        ],
        ReaderAffinityConfig::default(),
    )
    .unwrap();

    let key = AffinityKey::new("tenant-failover", "ns-failover");
    let primary = pool.route(&key).unwrap();
    let primary_idx = primary.reader_index;
    let primary_ep = primary.endpoint.clone();
    drop(primary);

    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(8)
        .build()
        .unwrap();
    create_namespace_http(&client, &primary_ep, &tok_fo, "ns-failover", 8).await;
    upsert_docs_http(
        &client,
        &primary_ep,
        &tok_fo,
        "ns-failover",
        "fo-doc",
        16,
        8,
    )
    .await;

    let query_body = Bytes::from(
        json!({
            "vector": make_unit_vec(8, 4),
            "top_k": 5,
            "consistency": "strong",
        })
        .to_string(),
    );
    let (status, hits, _) = post_query_http(
        &client,
        &primary_ep,
        &tok_fo,
        "ns-failover",
        query_body.clone(),
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(hits.len(), 5);

    // Mark primary unhealthy and shut it down cleanly; verify failover to surviving reader.
    pool.set_node_health(primary_idx, false).unwrap();
    let survivor_server = if primary_idx == 0 {
        srv_0.shutdown().await.unwrap();
        srv_1
    } else {
        srv_1.shutdown().await.unwrap();
        srv_0
    };

    for _ in 0..12 {
        let dec = pool.route(&key).unwrap();
        assert_ne!(dec.reader_index, primary_idx);
        assert!(dec.used_fallback);
        let (st, h, _) = post_query_http(
            &client,
            &dec.endpoint,
            &tok_fo,
            "ns-failover",
            query_body.clone(),
        )
        .await;
        assert_eq!(st, 200);
        assert_eq!(h.len(), 5);
    }

    let post_decision = pool.route(&key).unwrap();
    upsert_docs_http(
        &client,
        &post_decision.endpoint,
        &tok_fo,
        "ns-failover",
        "fo-after",
        4,
        8,
    )
    .await;
    let fetch_url = format!(
        "{}/v1/namespaces/ns-failover/documents:fetch",
        post_decision.endpoint
    );
    let (fetch_status, fetch_json) = send_json_http(
        &client,
        reqwest::Method::POST,
        &fetch_url,
        &tok_fo,
        &json!({
            "keys": ["fo-after-0000", "fo-after-0003", "fo-doc-0000"],
            "include_vector": false,
            "include_metadata": false,
        }),
    )
    .await;
    assert_eq!(fetch_status, 200);
    assert_eq!(fetch_json["documents"].as_array().unwrap().len(), 3);
    drop(post_decision);
    assert!(pool.metrics_snapshot().unhealthy_fallbacks >= 13);
    survivor_server.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "Calibrated multi-tenant isolation p95 ratio and zero-starvation release simulation"]
async fn multi_tenant_isolation_gate_profile() {
    let tenants = vec![
        "tenant-hot".to_string(),
        "tenant-quiet-0".to_string(),
        "tenant-quiet-1".to_string(),
        "tenant-quiet-2".to_string(),
    ];
    let admission = Arc::new(
        LocalAdmission::new(
            AdmissionConfig {
                cell: "gate_cell".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: tenants.clone(),
                tenant_foreground_concurrency: 8,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 8,
                clock_uncertainty: Duration::from_secs(1),
            },
            Arc::new(MonotonicClock::default()),
        )
        .unwrap()
        .with_per_credential_concurrency(6)
        .unwrap(),
    );

    install_uniform_tenant_leases(
        &admission,
        "tenant-hot",
        1,
        &GrantShape {
            units: 120,
            burst: 32,
            units_per_window: 120,
            max_concurrency: 4,
        },
    );
    for t in &tenants[1..] {
        install_uniform_tenant_leases(
            &admission,
            t,
            1,
            &GrantShape {
                units: 100_000,
                burst: 100_000,
                units_per_window: 1_000_000,
                max_concurrency: 8,
            },
        );
    }

    let store: Arc<dyn object_store::ObjectStore> = Arc::new(CalibratedSpacesStore::new(
        CalibratedSpacesConfig::spaces_realistic(8, Some(64), None),
    ));
    let (_, _, api) = build_server_components(
        store,
        32 * 1024 * 1024,
        Some(4 * 1024 * 1024),
        Some(admission.clone()),
    );
    let mut creds = Vec::with_capacity(tenants.len());
    let mut tokens = Vec::with_capacity(tenants.len());
    for t in &tenants {
        let (cred, tok) = make_bearer(&format!("key-{t}"), t);
        creds.push(cred);
        tokens.push(tok);
    }
    let verifier = Arc::new(
        SigV4Verifier::for_directory("us-east-1".into())
            .unwrap()
            .with_bearer_credentials(creds)
            .unwrap(),
    );
    let server = NativeApiServer::bind("127.0.0.1:0".parse().unwrap(), true, api, verifier)
        .await
        .unwrap();
    let endpoint = format!("http://{}", server.local_addr());
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(32)
        .build()
        .unwrap();

    for (t, tok) in tenants.iter().zip(tokens.iter()) {
        create_namespace_http(&client, &endpoint, tok, "iso-ns", 128).await;
        upsert_docs_http(&client, &endpoint, tok, "iso-ns", t, 512, 128).await;
    }

    // Reinstall tenant-hot's tight budget after seeding so seeding never spent query budget.
    install_uniform_tenant_leases(
        &admission,
        "tenant-hot",
        2,
        &GrantShape {
            units: 40,
            burst: 16,
            units_per_window: 60,
            max_concurrency: 2,
        },
    );

    let run_quiet_sweep = |tenant: String, token: String, concurrency: usize, total: usize| {
        let c = client.clone();
        let ep = endpoint.clone();
        async move {
            let body = Bytes::from(
                json!({
                    "vector": make_unit_vec(128, 7),
                    "top_k": 10,
                    "consistency": "eventual",
                })
                .to_string(),
            );
            let counter = Arc::new(AtomicUsize::new(0));
            let t0 = Instant::now();
            let mut handles = Vec::with_capacity(concurrency);
            for _ in 0..concurrency {
                let c = c.clone();
                let ep = ep.clone();
                let token = token.clone();
                let tenant = tenant.clone();
                let body = body.clone();
                let counter = Arc::clone(&counter);
                handles.push(tokio::spawn(async move {
                    let mut lats = Vec::new();
                    let mut ok = 0usize;
                    let mut errs = 0usize;
                    loop {
                        let idx = counter.fetch_add(1, Ordering::Relaxed);
                        if idx >= total {
                            break;
                        }
                        let (st, hits, us) =
                            post_query_http(&c, &ep, &token, "iso-ns", body.clone()).await;
                        if st == 200 {
                            assert!(
                                hits.iter().all(|k| k.starts_with(&tenant)),
                                "cross-tenant leak for {tenant}: {hits:?}"
                            );
                            ok += 1;
                            lats.push(us);
                        } else {
                            errs += 1;
                        }
                    }
                    (lats, ok, errs)
                }));
            }
            let mut lats = Vec::new();
            let mut ok = 0usize;
            let mut errs = 0usize;
            for h in handles {
                let (l, o, e) = h.await.unwrap();
                lats.extend(l);
                ok += o;
                errs += e;
            }
            lats.sort_by(|a, b| a.total_cmp(b));
            let secs = t0.elapsed().as_secs_f64().max(1e-6);
            (ok, errs, ok as f64 / secs, lats)
        }
    };

    // Warm caches across quiet tenants before baseline measurement.
    for (q, tok) in tenants[1..].iter().zip(tokens[1..].iter()) {
        let (ok, errs, _, _) = run_quiet_sweep(q.clone(), tok.clone(), 4, 24).await;
        assert_eq!(ok, 24);
        assert_eq!(errs, 0);
    }

    // Measure matched concurrent isolated baseline across quiet tenants while tenant-hot is idle.
    let iso_results = futures::future::join_all(
        tenants[1..]
            .iter()
            .zip(tokens[1..].iter())
            .map(|(q, tok)| run_quiet_sweep(q.clone(), tok.clone(), 4, 120)),
    )
    .await;
    let mut iso_p95 = Vec::new();
    for (q, (ok, errs, qps, lats)) in tenants[1..].iter().zip(iso_results.iter()) {
        assert_eq!(*ok, 120);
        assert_eq!(*errs, 0);
        iso_p95.push((
            q.clone(),
            *qps,
            percentile_ms(lats, 0.50),
            percentile_ms(lats, 0.95),
            percentile_ms(lats, 0.99),
        ));
    }

    let hot_stop = Arc::new(AtomicUsize::new(0));
    let mut hot_handles = Vec::new();
    let hot_429 = Arc::new(AtomicUsize::new(0));
    let hot_ok = Arc::new(AtomicUsize::new(0));
    let hot_body = Bytes::from(
        json!({
            "vector": make_unit_vec(128, 9),
            "top_k": 10,
            "filter": { "bucket10": 1 },
            "consistency": "eventual",
        })
        .to_string(),
    );
    let hot_tok = tokens[0].clone();
    for _ in 0..8 {
        let c = client.clone();
        let ep = endpoint.clone();
        let tok = hot_tok.clone();
        let body = hot_body.clone();
        let stop = Arc::clone(&hot_stop);
        let h429 = Arc::clone(&hot_429);
        let hok = Arc::clone(&hot_ok);
        hot_handles.push(tokio::spawn(async move {
            while stop.load(Ordering::Relaxed) == 0 {
                let (st, _, _) = post_query_http(&c, &ep, &tok, "iso-ns", body.clone()).await;
                if st == 200 {
                    hok.fetch_add(1, Ordering::Relaxed);
                } else if st == 429 {
                    h429.fetch_add(1, Ordering::Relaxed);
                }
            }
        }));
    }

    let quiet_results = futures::future::join_all(
        tenants[1..]
            .iter()
            .zip(tokens[1..].iter())
            .map(|(q, tok)| run_quiet_sweep(q.clone(), tok.clone(), 4, 120)),
    )
    .await;
    hot_stop.store(1, Ordering::Relaxed);
    for h in hot_handles {
        h.await.unwrap();
    }

    println!(
        "\n=== Multi-Tenant Isolation Gate Profile (1 hot saturating + 3 quiet reserved tenants) ==="
    );
    println!(
        "{:<15} | {:>5} | {:>5} | {:>8} | {:>9} | {:>9} | {:>9} | {:>9}",
        "Tenant", "ok", "errs", "QPS", "iso_p95", "busy_p50", "busy_p95", "ratio"
    );
    println!("{}", "-".repeat(92));
    for ((tenant, _, _, baseline_p95, _), (ok, errs, qps, lats)) in
        iso_p95.iter().zip(quiet_results.iter())
    {
        let busy_p50 = percentile_ms(lats, 0.50);
        let busy_p95 = percentile_ms(lats, 0.95);
        let ratio = busy_p95 / baseline_p95.max(1e-3);
        println!(
            "{:<15} | {:>5} | {:>5} | {:>8.1} | {:>7.2}ms | {:>7.2}ms | {:>7.2}ms | {:>8.2}x",
            tenant, ok, errs, qps, baseline_p95, busy_p50, busy_p95, ratio
        );
        assert_eq!(*ok, 120);
        assert_eq!(*errs, 0);
        assert!(
            ratio <= 1.20,
            "{tenant} busy p95 {busy_p95:.2}ms exceeded 1.20x isolated baseline {baseline_p95:.2}ms (ratio={ratio:.2}x)"
        );
    }
    println!(
        "tenant-hot saturator: ok={} throttled_429={}",
        hot_ok.load(Ordering::Relaxed),
        hot_429.load(Ordering::Relaxed)
    );
    assert!(hot_429.load(Ordering::Relaxed) > 0);
    server.shutdown().await.unwrap();
}

struct FleetScenarioMetrics {
    scenario: &'static str,
    mode: ReaderRoutingMode,
    ok: usize,
    errs: usize,
    unique_resident_bytes: u64,
    summed_resident_bytes: u64,
    duplicate_fraction: f64,
    remote_fetch_bytes_per_success: f64,
    busiest_reader_ratio: f64,
    p95_ms: f64,
    p99_ms: f64,
    recovery_ms: Option<f64>,
    per_reader_counts: Vec<usize>,
    pool_metrics: ReaderAffinityMetrics,
    total_get_ops: u64,
    bytes_read: u64,
}

impl FleetScenarioMetrics {
    fn mode_name(&self) -> &'static str {
        match self.mode {
            ReaderRoutingMode::RoundRobin => "RoundRobin",
            ReaderRoutingMode::SoftNamespaceAffinity => "SoftNamespaceAffinity",
            ReaderRoutingMode::Adaptive => "Adaptive",
        }
    }
}

fn accumulate_pool_metrics(dst: &mut ReaderAffinityMetrics, src: ReaderAffinityMetrics) {
    dst.primary_hits = dst.primary_hits.saturating_add(src.primary_hits);
    dst.load_fallbacks = dst.load_fallbacks.saturating_add(src.load_fallbacks);
    dst.unhealthy_fallbacks = dst
        .unhealthy_fallbacks
        .saturating_add(src.unhealthy_fallbacks);
    dst.no_eligible = dst.no_eligible.saturating_add(src.no_eligible);
    dst.round_robin_dispatches = dst
        .round_robin_dispatches
        .saturating_add(src.round_robin_dispatches);
}

struct FleetCluster {
    obj_store: Arc<dyn object_store::ObjectStore>,
    verifier: Arc<SigV4Verifier>,
    cache_bytes: usize,
    affinity_cfg: ReaderAffinityConfig,
    engines: Vec<Option<Arc<Engine>>>,
    servers: Vec<Option<NativeApiServer>>,
    specs: Vec<ReaderNodeSpec>,
    active_pool: Arc<RwLock<Arc<ReaderPool>>>,
    retired_pools: Vec<Arc<ReaderPool>>,
    old_pool_drained: Arc<AtomicBool>,
}

impl FleetCluster {
    async fn start(
        obj_store: Arc<dyn object_store::ObjectStore>,
        verifier: Arc<SigV4Verifier>,
        reader_count: usize,
        cache_bytes: usize,
        affinity_cfg: ReaderAffinityConfig,
    ) -> Self {
        let mut engines = Vec::with_capacity(reader_count);
        let mut servers = Vec::with_capacity(reader_count);
        let mut specs = Vec::with_capacity(reader_count);
        for idx in 0..reader_count {
            let (engine, _, api) =
                build_server_components(obj_store.clone(), cache_bytes, None, None);
            let srv =
                NativeApiServer::bind("127.0.0.1:0".parse().unwrap(), true, api, verifier.clone())
                    .await
                    .unwrap();
            let ep = format!("http://{}", srv.local_addr());
            specs.push(ReaderNodeSpec {
                id: format!("fleet-reader-{idx}"),
                endpoint: ep,
            });
            engines.push(Some(engine));
            servers.push(Some(srv));
        }
        let pool = Arc::new(ReaderPool::new(specs.clone(), affinity_cfg).unwrap());
        Self {
            obj_store,
            verifier,
            cache_bytes,
            affinity_cfg,
            engines,
            servers,
            specs,
            active_pool: Arc::new(RwLock::new(pool)),
            retired_pools: Vec::new(),
            old_pool_drained: Arc::new(AtomicBool::new(false)),
        }
    }

    fn resident_inventories(&self) -> Vec<Vec<ResidentCacheEntry>> {
        self.engines
            .iter()
            .flatten()
            .map(|engine| engine.snapshot_cache_resident_inventory())
            .collect()
    }

    fn pool_snapshot(&self) -> Arc<ReaderPool> {
        Arc::clone(&self.active_pool.read())
    }

    fn combined_pool_metrics(&self) -> ReaderAffinityMetrics {
        let mut total = ReaderAffinityMetrics::default();
        for pool in &self.retired_pools {
            accumulate_pool_metrics(&mut total, pool.metrics_snapshot());
        }
        accumulate_pool_metrics(&mut total, self.pool_snapshot().metrics_snapshot());
        total
    }

    async fn wait_inflight_zero(pool: &ReaderPool, idx: usize) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while pool.snapshot()[idx].inflight > 0 {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for reader {idx} inflight requests to drain"
            );
            tokio::task::yield_now().await;
        }
    }

    async fn replace_with_cold_reader(&mut self, idx: usize) -> Instant {
        self.old_pool_drained.store(false, Ordering::Release);
        let (new_engine, _, api) =
            build_server_components(self.obj_store.clone(), self.cache_bytes, None, None);
        let new_srv = NativeApiServer::bind(
            "127.0.0.1:0".parse().unwrap(),
            true,
            api,
            self.verifier.clone(),
        )
        .await
        .unwrap();
        let new_ep = format!("http://{}", new_srv.local_addr());
        self.specs[idx].endpoint = new_ep;
        let new_pool = Arc::new(ReaderPool::new(self.specs.clone(), self.affinity_cfg).unwrap());
        let event_at = Instant::now();
        let old_pool = {
            let mut guard = self.active_pool.write();
            let prev = Arc::clone(&guard);
            *guard = new_pool;
            drop(guard);
            prev
        };
        old_pool.set_node_health(idx, false).unwrap();
        for node_idx in 0..old_pool.snapshot().len() {
            Self::wait_inflight_zero(&old_pool, node_idx).await;
        }
        self.old_pool_drained.store(true, Ordering::Release);
        if let Some(old_srv) = self.servers[idx].take() {
            old_srv.shutdown().await.unwrap();
        }
        self.retired_pools.push(old_pool);
        self.engines[idx] = Some(new_engine);
        self.servers[idx] = Some(new_srv);
        event_at
    }

    async fn fail_reader(&mut self, idx: usize) -> Instant {
        let pool = self.pool_snapshot();
        let event_at = Instant::now();
        pool.set_node_health(idx, false).unwrap();
        Self::wait_inflight_zero(&pool, idx).await;
        if let Some(srv) = self.servers[idx].take() {
            srv.shutdown().await.unwrap();
        }
        self.engines[idx] = None;
        event_at
    }

    async fn shutdown(self) {
        for srv in self.servers.into_iter().flatten() {
            srv.shutdown().await.unwrap();
        }
    }
}

#[derive(Clone, Copy)]
enum FleetFaultKind {
    None,
    ColdReplace {
        after_completed: usize,
        target_idx: usize,
        target_ns_idx: usize,
    },
    FailReader {
        after_completed: usize,
        target_idx: usize,
        target_ns_idx: usize,
    },
}

#[allow(clippy::too_many_arguments)]
async fn execute_fleet_scenario(
    scenario: &'static str,
    store: &Arc<CalibratedSpacesStore>,
    obj_store: Arc<dyn object_store::ObjectStore>,
    verifier: Arc<SigV4Verifier>,
    client: &reqwest::Client,
    token: &str,
    namespaces: &[String],
    seq: &[usize],
    query_body: &Bytes,
    top_k: usize,
    reader_count: usize,
    cache_bytes: usize,
    affinity_cfg: ReaderAffinityConfig,
    concurrency: usize,
    fault: FleetFaultKind,
) -> FleetScenarioMetrics {
    let mut cluster =
        FleetCluster::start(obj_store, verifier, reader_count, cache_bytes, affinity_cfg).await;

    store.telemetry().reset();
    let seq = Arc::new(seq.to_vec());
    let namespaces = Arc::new(namespaces.to_vec());
    let next_idx = Arc::new(AtomicUsize::new(0));
    let completed = Arc::new(AtomicUsize::new(0));
    let total_counts: Arc<Vec<AtomicUsize>> =
        Arc::new((0..reader_count).map(|_| AtomicUsize::new(0)).collect());
    let post_event_counts: Arc<Vec<AtomicUsize>> =
        Arc::new((0..reader_count).map(|_| AtomicUsize::new(0)).collect());

    let event_ready = Arc::new(AtomicBool::new(false));
    let event_done_notify = Arc::new(tokio::sync::Notify::new());
    let event_epoch_us = Arc::new(AtomicU64::new(0));
    let recovery_us = Arc::new(AtomicU64::new(0));
    let trigger_notify = Arc::new(tokio::sync::Notify::new());
    let run_started = Instant::now();

    let (trigger_threshold, post_phase_start) = match fault {
        FleetFaultKind::None => (usize::MAX, usize::MAX),
        FleetFaultKind::ColdReplace {
            after_completed, ..
        }
        | FleetFaultKind::FailReader {
            after_completed, ..
        } => {
            let phase_start = (seq.len() / 2).max(after_completed + concurrency);
            (after_completed, phase_start.min(seq.len()))
        }
    };

    let mut handles = Vec::with_capacity(concurrency);
    for _ in 0..concurrency {
        let active_pool = Arc::clone(&cluster.active_pool);
        let client = client.clone();
        let token = token.to_owned();
        let namespaces = Arc::clone(&namespaces);
        let seq = Arc::clone(&seq);
        let body = query_body.clone();
        let next_idx = Arc::clone(&next_idx);
        let completed = Arc::clone(&completed);
        let total_counts = Arc::clone(&total_counts);
        let post_event_counts = Arc::clone(&post_event_counts);
        let event_ready = Arc::clone(&event_ready);
        let event_done_notify = Arc::clone(&event_done_notify);
        let recovery_us = Arc::clone(&recovery_us);
        let trigger_notify = Arc::clone(&trigger_notify);
        handles.push(tokio::spawn(async move {
            let mut lats = Vec::new();
            let mut ok = 0usize;
            let mut errs = 0usize;
            loop {
                let i = next_idx.fetch_add(1, Ordering::Relaxed);
                if i >= seq.len() {
                    break;
                }
                if i >= post_phase_start {
                    while !event_ready.load(Ordering::Acquire) {
                        let notified = event_done_notify.notified();
                        if !event_ready.load(Ordering::Acquire) {
                            notified.await;
                        }
                    }
                }
                let ns = &namespaces[seq[i]];
                let dec = {
                    let pool = active_pool.read();
                    pool.route(&AffinityKey::new("tenant-fleet", ns)).unwrap()
                };
                let is_post_event = event_ready.load(Ordering::Acquire);
                total_counts[dec.reader_index].fetch_add(1, Ordering::Relaxed);
                if is_post_event {
                    post_event_counts[dec.reader_index].fetch_add(1, Ordering::Relaxed);
                }
                let (st, hits, us) =
                    post_query_http(&client, &dec.endpoint, &token, ns, body.clone()).await;
                let reader_idx = dec.reader_index;
                drop(dec);
                if st == 200 && hits.len() == top_k {
                    ok += 1;
                    lats.push(us);
                    if is_post_event {
                        let ns_idx = seq[i];
                        let matches_recovery_target = match fault {
                            FleetFaultKind::ColdReplace {
                                target_idx,
                                target_ns_idx,
                                ..
                            } => reader_idx == target_idx && ns_idx == target_ns_idx,
                            FleetFaultKind::FailReader {
                                target_idx,
                                target_ns_idx,
                                ..
                            } => reader_idx != target_idx && ns_idx == target_ns_idx,
                            FleetFaultKind::None => false,
                        };
                        if matches_recovery_target {
                            let elapsed_since_start =
                                run_started.elapsed().as_micros().max(1) as u64;
                            let _ = recovery_us.compare_exchange(
                                0,
                                elapsed_since_start,
                                Ordering::AcqRel,
                                Ordering::Acquire,
                            );
                        }
                    }
                } else {
                    errs += 1;
                    if is_post_event {
                        // Reset recovery marker if an error occurred after the fault event.
                        recovery_us.store(0, Ordering::Release);
                    }
                }
                let done = completed.fetch_add(1, Ordering::AcqRel) + 1;
                if done == trigger_threshold {
                    trigger_notify.notify_one();
                }
            }
            (lats, ok, errs)
        }));
    }

    match fault {
        FleetFaultKind::None => {}
        FleetFaultKind::ColdReplace {
            after_completed,
            target_idx,
            ..
        } => {
            while completed.load(Ordering::Acquire) < after_completed {
                let notified = trigger_notify.notified();
                if completed.load(Ordering::Acquire) < after_completed {
                    notified.await;
                }
            }
            let event_at = cluster.replace_with_cold_reader(target_idx).await;
            event_epoch_us.store(
                event_at.duration_since(run_started).as_micros() as u64,
                Ordering::Release,
            );
            event_ready.store(true, Ordering::Release);
            event_done_notify.notify_waiters();
        }
        FleetFaultKind::FailReader {
            after_completed,
            target_idx,
            ..
        } => {
            while completed.load(Ordering::Acquire) < after_completed {
                let notified = trigger_notify.notified();
                if completed.load(Ordering::Acquire) < after_completed {
                    notified.await;
                }
            }
            let event_at = cluster.fail_reader(target_idx).await;
            event_epoch_us.store(
                event_at.duration_since(run_started).as_micros() as u64,
                Ordering::Release,
            );
            event_ready.store(true, Ordering::Release);
            event_done_notify.notify_waiters();
        }
    }

    let mut lats = Vec::new();
    let mut ok = 0usize;
    let mut errs = 0usize;
    for h in handles {
        let (l, o, e) = h.await.unwrap();
        lats.extend(l);
        ok += o;
        errs += e;
    }
    lats.sort_by(|a, b| a.total_cmp(b));
    let snap = store.telemetry().snapshot();
    let inventories = cluster.resident_inventories();
    let dup = compute_fleet_duplicate_aggregate(&inventories);
    let pool_metrics = cluster.combined_pool_metrics();

    let per_reader_counts: Vec<usize> = total_counts
        .iter()
        .map(|c| c.load(Ordering::Relaxed))
        .collect();
    let active_counts: Vec<usize> = match fault {
        FleetFaultKind::FailReader { target_idx, .. } => post_event_counts
            .iter()
            .enumerate()
            .filter(|(idx, _)| *idx != target_idx)
            .map(|(_, c)| c.load(Ordering::Relaxed))
            .collect(),
        _ => per_reader_counts.clone(),
    };
    let busiest_reader_ratio = if active_counts.is_empty() {
        0.0
    } else {
        let total_active: usize = active_counts.iter().sum();
        let mean = total_active as f64 / active_counts.len() as f64;
        let max_load = *active_counts.iter().max().unwrap_or(&0) as f64;
        if mean == 0.0 { 0.0 } else { max_load / mean }
    };
    let computed_recovery_ms = match fault {
        FleetFaultKind::None => None,
        _ => {
            let rec = recovery_us.load(Ordering::Acquire);
            let ev = event_epoch_us.load(Ordering::Acquire);
            (rec > 0).then(|| rec.saturating_sub(ev) as f64 / 1000.0)
        }
    };
    let remote_fetch_bytes_per_success = if ok == 0 {
        0.0
    } else {
        snap.bytes_read as f64 / ok as f64
    };

    cluster.shutdown().await;

    FleetScenarioMetrics {
        scenario,
        mode: affinity_cfg.mode,
        ok,
        errs,
        unique_resident_bytes: dup.unique_resident_bytes,
        summed_resident_bytes: dup.summed_resident_bytes,
        duplicate_fraction: dup.duplicate_fraction,
        remote_fetch_bytes_per_success,
        busiest_reader_ratio,
        p95_ms: percentile_ms(&lats, 0.95),
        p99_ms: percentile_ms(&lats, 0.99),
        recovery_ms: computed_recovery_ms,
        per_reader_counts,
        pool_metrics,
        total_get_ops: snap.total_get_ops(),
        bytes_read: snap.bytes_read,
    }
}

fn print_fleet_metrics_table(title: &str, rows: &[FleetScenarioMetrics]) {
    println!("\n=== {title} ===");
    println!(
        "{:<22} | {:<21} | {:>4} | {:>4} | {:>10} | {:>10} | {:>8} | {:>11} | {:>8} | {:>7} | {:>7} | {:>9}",
        "Scenario",
        "Mode",
        "ok",
        "errs",
        "unique_B",
        "summed_B",
        "dup_frac",
        "fetch_B/ok",
        "busy/avg",
        "p95_ms",
        "p99_ms",
        "recov_ms"
    );
    println!("{}", "-".repeat(142));
    for r in rows {
        let recov = r
            .recovery_ms
            .map_or_else(|| "-".to_owned(), |ms| format!("{ms:.2}"));
        println!(
            "{:<22} | {:<21} | {:>4} | {:>4} | {:>10} | {:>10} | {:>8.3} | {:>11.1} | {:>8.2} | {:>7.2} | {:>7.2} | {:>9}  counts={:?} primary={} load_fb={} unhl_fb={}",
            r.scenario,
            r.mode_name(),
            r.ok,
            r.errs,
            r.unique_resident_bytes,
            r.summed_resident_bytes,
            r.duplicate_fraction,
            r.remote_fetch_bytes_per_success,
            r.busiest_reader_ratio,
            r.p95_ms,
            r.p99_ms,
            recov,
            r.per_reader_counts,
            r.pool_metrics.primary_hits,
            r.pool_metrics.load_fallbacks,
            r.pool_metrics.unhealthy_fallbacks,
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn fleet_cache_duplicate_fraction_and_reader_failover_scenarios() {
    let store = Arc::new(CalibratedSpacesStore::new(
        CalibratedSpacesConfig::zero_rtt_cpu_profile(4),
    ));
    let obj_store: Arc<dyn object_store::ObjectStore> = store.clone();
    let ns_count = 4usize;
    let namespaces: Vec<String> = (0..ns_count).map(|i| format!("ns-fast-{i}")).collect();
    let (cred_fleet, tok_fleet) = make_bearer("key-fast-fleet", "tenant-fleet");
    let verifier = Arc::new(
        SigV4Verifier::for_directory("us-east-1".into())
            .unwrap()
            .with_bearer_credentials(vec![cred_fleet])
            .unwrap(),
    );

    let (_, _, seed_api) = build_server_components(obj_store.clone(), 8 * 1024 * 1024, None, None);
    let seed_srv = NativeApiServer::bind(
        "127.0.0.1:0".parse().unwrap(),
        true,
        seed_api,
        verifier.clone(),
    )
    .await
    .unwrap();
    let seed_ep = format!("http://{}", seed_srv.local_addr());
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(32)
        .build()
        .unwrap();
    for (idx, ns) in namespaces.iter().enumerate() {
        create_namespace_http(&client, &seed_ep, &tok_fleet, ns, 32).await;
        upsert_docs_http(
            &client,
            &seed_ep,
            &tok_fleet,
            ns,
            &format!("f{idx}"),
            64,
            32,
        )
        .await;
    }
    seed_srv.shutdown().await.unwrap();

    let query_body = Bytes::from(
        json!({
            "vector": make_unit_vec(32, 7),
            "top_k": 5,
            "consistency": "eventual",
        })
        .to_string(),
    );
    // Fixed per-reader cache where WAL budget (~512 KiB) holds 3 namespaces,
    // while 4 namespaces (~635 KiB) exceed one reader's WAL budget and cause duplication under RR.
    let cache_bytes = 4 * 1024 * 1024;
    let reader_count = 4usize;

    // 1. Skewed workload across 4 namespaces: SoftNamespaceAffinity vs RoundRobin.
    let skewed_seq: Vec<usize> = (0..120)
        .map(|i| if i % 10 < 7 { i % 2 } else { 2 + (i % 2) })
        .collect();
    let rr_skewed = execute_fleet_scenario(
        "skewed",
        &store,
        obj_store.clone(),
        verifier.clone(),
        &client,
        &tok_fleet,
        &namespaces,
        &skewed_seq,
        &query_body,
        5,
        reader_count,
        cache_bytes,
        ReaderAffinityConfig {
            mode: ReaderRoutingMode::RoundRobin,
            max_primary_inflight: 8,
            ..ReaderAffinityConfig::default()
        },
        8,
        FleetFaultKind::None,
    )
    .await;
    let aff_skewed = execute_fleet_scenario(
        "skewed",
        &store,
        obj_store.clone(),
        verifier.clone(),
        &client,
        &tok_fleet,
        &namespaces,
        &skewed_seq,
        &query_body,
        5,
        reader_count,
        cache_bytes,
        ReaderAffinityConfig {
            mode: ReaderRoutingMode::SoftNamespaceAffinity,
            max_primary_inflight: 8,
            ..ReaderAffinityConfig::default()
        },
        8,
        FleetFaultKind::None,
    )
    .await;
    assert_eq!(rr_skewed.ok, skewed_seq.len());
    assert_eq!(rr_skewed.errs, 0);
    assert_eq!(aff_skewed.ok, skewed_seq.len());
    assert_eq!(aff_skewed.errs, 0);
    assert!(
        aff_skewed.summed_resident_bytes > 0 && rr_skewed.summed_resident_bytes > 0,
        "expected non-zero resident cache inventory"
    );
    assert!(
        aff_skewed.duplicate_fraction < rr_skewed.duplicate_fraction,
        "expected SoftNamespaceAffinity duplicate_fraction ({:.4}) < RoundRobin ({:.4})",
        aff_skewed.duplicate_fraction,
        rr_skewed.duplicate_fraction
    );
    assert!(
        aff_skewed.remote_fetch_bytes_per_success < rr_skewed.remote_fetch_bytes_per_success,
        "expected SoftNamespaceAffinity remote_fetch_bytes_per_success ({:.1}) < RoundRobin ({:.1})",
        aff_skewed.remote_fetch_bytes_per_success,
        rr_skewed.remote_fetch_bytes_per_success
    );

    // 2. Single hot namespace burst triggering load_fallbacks and bounded busiest-reader ratio.
    let hot_seq = vec![0usize; 128];
    let hot_burst = execute_fleet_scenario(
        "single_hot_burst",
        &store,
        obj_store.clone(),
        verifier.clone(),
        &client,
        &tok_fleet,
        &namespaces,
        &hot_seq,
        &query_body,
        5,
        reader_count,
        cache_bytes,
        ReaderAffinityConfig {
            mode: ReaderRoutingMode::SoftNamespaceAffinity,
            max_primary_inflight: 2,
            ..ReaderAffinityConfig::default()
        },
        8,
        FleetFaultKind::None,
    )
    .await;
    assert_eq!(hot_burst.ok, hot_seq.len());
    assert_eq!(hot_burst.errs, 0);
    assert!(
        hot_burst.pool_metrics.load_fallbacks > 0,
        "expected single hot-namespace burst to trigger load_fallbacks (got 0)"
    );
    assert!(
        hot_burst.busiest_reader_ratio < 3.5,
        "expected load fallbacks to bound busiest_reader_ratio < 3.5 (got {:.2})",
        hot_burst.busiest_reader_ratio
    );

    // Determine primary reader for namespace 0 for targeted cold-replacement and loss tests.
    let probe_specs: Vec<ReaderNodeSpec> = (0..reader_count)
        .map(|idx| ReaderNodeSpec {
            id: format!("fleet-reader-{idx}"),
            endpoint: format!("http://127.0.0.1:{}", 10_000 + idx),
        })
        .collect();
    let probe_pool = ReaderPool::new(
        probe_specs,
        ReaderAffinityConfig {
            mode: ReaderRoutingMode::SoftNamespaceAffinity,
            max_primary_inflight: 6,
            ..ReaderAffinityConfig::default()
        },
    )
    .unwrap();
    let hot_primary_idx = probe_pool
        .route(&AffinityKey::new("tenant-fleet", &namespaces[0]))
        .unwrap()
        .reader_index;

    // 3. Cold replacement reader under active traffic.
    let cold_seq: Vec<usize> = (0..120).map(|i| i % ns_count).collect();
    let cold_replace = execute_fleet_scenario(
        "cold_replacement",
        &store,
        obj_store.clone(),
        verifier.clone(),
        &client,
        &tok_fleet,
        &namespaces,
        &cold_seq,
        &query_body,
        5,
        reader_count,
        cache_bytes,
        ReaderAffinityConfig {
            mode: ReaderRoutingMode::SoftNamespaceAffinity,
            max_primary_inflight: 6,
            ..ReaderAffinityConfig::default()
        },
        8,
        FleetFaultKind::ColdReplace {
            after_completed: 40,
            target_idx: hot_primary_idx,
            target_ns_idx: 0,
        },
    )
    .await;
    assert_eq!(cold_replace.ok, cold_seq.len());
    assert_eq!(cold_replace.errs, 0);
    assert!(cold_replace.recovery_ms.is_some());
    assert_eq!(
        cold_replace.pool_metrics.primary_hits
            + cold_replace.pool_metrics.load_fallbacks
            + cold_replace.pool_metrics.unhealthy_fallbacks,
        cold_seq.len() as u64,
        "combined pool metrics must retain pre- and post-replacement dispatches"
    );

    // 4. Loss of preferred reader (unhealthy failover + shutdown).
    let fail_seq: Vec<usize> = (0..120)
        .map(|i| if i % 2 == 0 { 0 } else { i % ns_count })
        .collect();
    let reader_loss = execute_fleet_scenario(
        "preferred_reader_loss",
        &store,
        obj_store,
        verifier,
        &client,
        &tok_fleet,
        &namespaces,
        &fail_seq,
        &query_body,
        5,
        reader_count,
        cache_bytes,
        ReaderAffinityConfig {
            mode: ReaderRoutingMode::SoftNamespaceAffinity,
            max_primary_inflight: 6,
            ..ReaderAffinityConfig::default()
        },
        8,
        FleetFaultKind::FailReader {
            after_completed: 40,
            target_idx: hot_primary_idx,
            target_ns_idx: 0,
        },
    )
    .await;
    assert_eq!(reader_loss.ok, fail_seq.len());
    assert_eq!(reader_loss.errs, 0);
    assert!(
        reader_loss.pool_metrics.unhealthy_fallbacks > 0,
        "expected unhealthy_fallbacks > 0 when preferred reader fails"
    );
    assert!(reader_loss.recovery_ms.is_some());

    print_fleet_metrics_table(
        "Fast Deterministic Fleet Cache & Failover Scenarios (4 readers x 4MiB, 4 namespaces)",
        &[rr_skewed, aff_skewed, hot_burst, cold_replace, reader_loss],
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn cold_replacement_pool_swap_never_drops_in_flight_or_dispatched_metrics() {
    let store = Arc::new(CalibratedSpacesStore::new(
        CalibratedSpacesConfig::zero_rtt_cpu_profile(4),
    ));
    let obj_store: Arc<dyn object_store::ObjectStore> = store.clone();
    let ns_count = 4usize;
    let namespaces: Vec<String> = (0..ns_count).map(|i| format!("ns-swap-{i}")).collect();
    let (cred_fleet, tok_fleet) = make_bearer("key-swap-fleet", "tenant-fleet");
    let verifier = Arc::new(
        SigV4Verifier::for_directory("us-east-1".into())
            .unwrap()
            .with_bearer_credentials(vec![cred_fleet])
            .unwrap(),
    );

    let (_, _, seed_api) = build_server_components(obj_store.clone(), 8 * 1024 * 1024, None, None);
    let seed_srv = NativeApiServer::bind(
        "127.0.0.1:0".parse().unwrap(),
        true,
        seed_api,
        verifier.clone(),
    )
    .await
    .unwrap();
    let seed_ep = format!("http://{}", seed_srv.local_addr());
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(32)
        .build()
        .unwrap();
    for (idx, ns) in namespaces.iter().enumerate() {
        create_namespace_http(&client, &seed_ep, &tok_fleet, ns, 32).await;
        upsert_docs_http(
            &client,
            &seed_ep,
            &tok_fleet,
            ns,
            &format!("s{idx}"),
            64,
            32,
        )
        .await;
    }
    seed_srv.shutdown().await.unwrap();

    let query_body = Bytes::from(
        json!({
            "vector": make_unit_vec(32, 7),
            "top_k": 5,
            "consistency": "eventual",
        })
        .to_string(),
    );
    let reader_count = 4usize;
    let cache_bytes = 4 * 1024 * 1024;
    let affinity_cfg = ReaderAffinityConfig {
        mode: ReaderRoutingMode::SoftNamespaceAffinity,
        max_primary_inflight: 6,
        ..ReaderAffinityConfig::default()
    };
    let mut cluster =
        FleetCluster::start(obj_store, verifier, reader_count, cache_bytes, affinity_cfg).await;

    let active_pool = Arc::clone(&cluster.active_pool);
    let old_pool = cluster.pool_snapshot();
    let held_dec = {
        let pool = active_pool.read();
        pool.route(&AffinityKey::new("tenant-fleet", &namespaces[0]))
            .unwrap()
    };
    let target_idx = held_dec.reader_index;
    let (held_status, held_hits, _) = post_query_http(
        &client,
        &held_dec.endpoint,
        &tok_fleet,
        &namespaces[0],
        query_body.clone(),
    )
    .await;
    assert_eq!(held_status, 200);
    assert_eq!(held_hits.len(), 5);

    // Also hold an old-generation lease on a non-replaced node to prove replacement
    // waits for EVERY old-pool node to drain before completing.
    let (other_ns, non_replaced_dec) = {
        let mut found = None;
        let pool = active_pool.read();
        for ns in &namespaces[1..] {
            let dec = pool.route(&AffinityKey::new("tenant-fleet", ns)).unwrap();
            if dec.reader_index != target_idx {
                found = Some((ns.clone(), dec));
                break;
            }
        }
        found.expect("expected at least one namespace to route to a non-replaced reader")
    };
    let other_idx = non_replaced_dec.reader_index;
    assert_ne!(other_idx, target_idx);
    let (other_status, other_hits, _) = post_query_http(
        &client,
        &non_replaced_dec.endpoint,
        &tok_fleet,
        &other_ns,
        query_body.clone(),
    )
    .await;
    assert_eq!(other_status, 200);
    assert_eq!(other_hits.len(), 5);

    let race_workers = 4usize;
    let race_queries_per_worker = 8usize;
    let mid_workers = 8usize;
    let mid_queries_per_worker = 10usize;

    let race_barrier = Arc::new(tokio::sync::Barrier::new(race_workers + 1));
    let mid_swap_barrier = Arc::new(tokio::sync::Barrier::new(mid_workers + 1));
    let mid_started_barrier = Arc::new(tokio::sync::Barrier::new(mid_workers + 1));

    let namespaces = Arc::new(namespaces);
    let mut handles = Vec::with_capacity(race_workers + mid_workers);

    for w in 0..race_workers {
        let active_pool = Arc::clone(&active_pool);
        let client = client.clone();
        let token = tok_fleet.clone();
        let namespaces = Arc::clone(&namespaces);
        let body = query_body.clone();
        let race_barrier = Arc::clone(&race_barrier);
        handles.push(tokio::spawn(async move {
            tokio::time::timeout(Duration::from_secs(10), race_barrier.wait())
                .await
                .expect("race_barrier worker timed out");
            let mut ok = 0usize;
            let mut errs = 0usize;
            for q in 0..race_queries_per_worker {
                let ns = &namespaces[(w + q) % namespaces.len()];
                let dec = {
                    let pool = active_pool.read();
                    pool.route(&AffinityKey::new("tenant-fleet", ns)).unwrap()
                };
                let (st, hits, _) =
                    post_query_http(&client, &dec.endpoint, &token, ns, body.clone()).await;
                drop(dec);
                if st == 200 && hits.len() == 5 {
                    ok += 1;
                } else {
                    errs += 1;
                }
            }
            (ok, errs)
        }));
    }

    for w in 0..mid_workers {
        let active_pool = Arc::clone(&active_pool);
        let client = client.clone();
        let token = tok_fleet.clone();
        let namespaces = Arc::clone(&namespaces);
        let body = query_body.clone();
        let mid_swap_barrier = Arc::clone(&mid_swap_barrier);
        let mid_started_barrier = Arc::clone(&mid_started_barrier);
        handles.push(tokio::spawn(async move {
            tokio::time::timeout(Duration::from_secs(10), mid_swap_barrier.wait())
                .await
                .expect("mid_swap_barrier worker timed out");
            let mut ok = 0usize;
            let mut errs = 0usize;
            for q in 0..mid_queries_per_worker {
                let ns = &namespaces[(w + q) % namespaces.len()];
                let dec = {
                    let pool = active_pool.read();
                    pool.route(&AffinityKey::new("tenant-fleet", ns)).unwrap()
                };
                let (st, hits, _) =
                    post_query_http(&client, &dec.endpoint, &token, ns, body.clone()).await;
                drop(dec);
                if st == 200 && hits.len() == 5 {
                    ok += 1;
                } else {
                    errs += 1;
                }
                if q == 0 {
                    tokio::time::timeout(Duration::from_secs(10), mid_started_barrier.wait())
                        .await
                        .expect("mid_started_barrier worker timed out");
                }
            }
            (ok, errs)
        }));
    }

    let (total_ok, total_errs) = {
        let old_pool_drained = Arc::clone(&cluster.old_pool_drained);
        let replace_fut = cluster.replace_with_cold_reader(target_idx);
        tokio::pin!(replace_fut);

        // Phase A: Both replaced-node (`held_dec`) and non-replaced-node (`non_replaced_dec`)
        // old-generation leases remain held across pool swap and mid-swap traffic.
        let phase_a_fut = async {
            tokio::time::timeout(Duration::from_secs(10), race_barrier.wait())
                .await
                .expect("race_barrier driver timed out");

            let deadline = Instant::now() + Duration::from_secs(10);
            loop {
                let swapped = !Arc::ptr_eq(&*active_pool.read(), &old_pool);
                let marked_unhealthy = !old_pool.snapshot()[target_idx].healthy;
                if swapped && marked_unhealthy {
                    break;
                }
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for replace_with_cold_reader to swap active_pool"
                );
                tokio::task::yield_now().await;
            }
            assert!(
                old_pool.snapshot()[target_idx].inflight >= 1,
                "held RoutingDecision must keep replaced node inflight >= 1 across swap"
            );
            assert!(
                old_pool.snapshot()[other_idx].inflight >= 1,
                "non-replaced RoutingDecision must keep non-replaced node inflight >= 1 across swap"
            );

            tokio::time::timeout(Duration::from_secs(10), mid_swap_barrier.wait())
                .await
                .expect("mid_swap_barrier driver timed out");
            tokio::time::timeout(Duration::from_secs(10), mid_started_barrier.wait())
                .await
                .expect("mid_started_barrier driver timed out");
        };
        tokio::select! {
            biased;
            _ = &mut replace_fut => panic!(
                "replace_with_cold_reader completed while replaced and non-replaced old-pool leases were held"
            ),
            () = phase_a_fut => {}
        }
        assert!(
            !old_pool_drained.load(Ordering::Acquire),
            "old_pool must not reach post-drain shutdown while old-pool leases remain held"
        );

        // Phase B: Release only the replaced-node lease (`held_dec`) while `non_replaced_dec`
        // remains held; replacement must STILL stay inside the drain loop until `non_replaced_dec` drops.
        drop(held_dec);
        let phase_b_deadline = Instant::now() + Duration::from_secs(10);
        let phase_b_fut = async {
            while old_pool.snapshot()[target_idx].inflight > 0 {
                assert!(
                    !old_pool_drained.load(Ordering::Acquire),
                    "old_pool crossed drain boundary while non-replaced lease remained held"
                );
                assert!(
                    Instant::now() < phase_b_deadline,
                    "timed out waiting for target_idx inflight to drop to zero"
                );
                tokio::task::yield_now().await;
            }
            for _ in 0..32 {
                assert!(
                    old_pool.snapshot()[other_idx].inflight >= 1,
                    "non-replaced lease must remain active during Phase B"
                );
                assert!(
                    !old_pool_drained.load(Ordering::Acquire),
                    "old_pool crossed drain boundary while non-replaced lease remained held"
                );
                tokio::task::yield_now().await;
            }
        };
        tokio::select! {
            biased;
            _ = &mut replace_fut => panic!(
                "replace_with_cold_reader completed while non-replaced old-pool lease remained held"
            ),
            () = phase_b_fut => {}
        }
        assert!(
            !old_pool_drained.load(Ordering::Acquire),
            "old_pool crossed drain boundary before non_replaced_dec dropped"
        );

        // Phase C: Release final old-pool lease (`non_replaced_dec`); replacement must now drain and finish.
        drop(non_replaced_dec);
        tokio::time::timeout(Duration::from_secs(10), &mut replace_fut)
            .await
            .expect("replace_with_cold_reader must complete after releasing final old-pool lease");
        assert!(
            old_pool_drained.load(Ordering::Acquire),
            "old_pool_drained barrier must be set once replace_with_cold_reader completes"
        );

        // Phase D: Join all racing and mid-swap workers and tally exact counts.
        let mut ok = 2usize;
        let mut errs = 0usize;
        for h in handles {
            let (w_ok, w_errs) = h.await.unwrap();
            ok += w_ok;
            errs += w_errs;
        }
        (ok, errs)
    };

    let total_requests =
        2 + race_workers * race_queries_per_worker + mid_workers * mid_queries_per_worker;
    assert_eq!(total_ok, total_requests);
    assert_eq!(total_errs, 0);
    assert_eq!(cluster.retired_pools.len(), 1);
    assert!(Arc::ptr_eq(&cluster.retired_pools[0], &old_pool));
    assert!(
        old_pool.snapshot().iter().all(|s| s.inflight == 0),
        "all old_pool nodes must drain to zero inflight"
    );

    let combined = cluster.combined_pool_metrics();
    let total_dispatched =
        combined.primary_hits + combined.load_fallbacks + combined.unhealthy_fallbacks;
    assert_eq!(
        total_dispatched, total_requests as u64,
        "combined_pool_metrics must match exact total executed requests with zero lost counts"
    );
    assert_eq!(combined.no_eligible, 0);

    let new_snap = cluster.pool_snapshot().metrics_snapshot();
    let new_dispatched =
        new_snap.primary_hits + new_snap.load_fallbacks + new_snap.unhealthy_fallbacks;
    assert!(
        new_dispatched >= (mid_workers * mid_queries_per_worker) as u64,
        "expected new pool to serve all post-swap queries (got {new_dispatched})"
    );
    let old_snap = old_pool.metrics_snapshot();
    let old_dispatched =
        old_snap.primary_hits + old_snap.load_fallbacks + old_snap.unhealthy_fallbacks;
    assert!(
        old_dispatched >= 1,
        "expected retired pool to retain at least the held pre-swap dispatch"
    );

    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "Fleet soft reader affinity vs round-robin remote GET/byte comparison + failover"]
async fn soft_reader_affinity_fleet_profile() {
    let store = Arc::new(CalibratedSpacesStore::new(
        CalibratedSpacesConfig::spaces_realistic(8, None, None),
    ));
    let obj_store: Arc<dyn object_store::ObjectStore> = store.clone();

    let ns_count = 8usize;
    let namespaces: Vec<String> = (0..ns_count).map(|i| format!("ns-aff-{i}")).collect();
    let (cred_fleet, tok_fleet) = make_bearer("key-fleet", "tenant-fleet");
    let verifier = Arc::new(
        SigV4Verifier::for_directory("us-east-1".into())
            .unwrap()
            .with_bearer_credentials(vec![cred_fleet])
            .unwrap(),
    );

    // Seed 8 namespaces via a temporary setup server against shared object store.
    let (_, _, seed_api) = build_server_components(obj_store.clone(), 8 * 1024 * 1024, None, None);
    let seed_srv = NativeApiServer::bind(
        "127.0.0.1:0".parse().unwrap(),
        true,
        seed_api,
        verifier.clone(),
    )
    .await
    .unwrap();
    let seed_ep = format!("http://{}", seed_srv.local_addr());
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(32)
        .build()
        .unwrap();
    for (idx, ns) in namespaces.iter().enumerate() {
        create_namespace_http(&client, &seed_ep, &tok_fleet, ns, 128).await;
        upsert_docs_http(
            &client,
            &seed_ep,
            &tok_fleet,
            ns,
            &format!("n{idx}"),
            512,
            128,
        )
        .await;
    }
    seed_srv.shutdown().await.unwrap();

    let query_body = Bytes::from(
        json!({
            "vector": make_unit_vec(128, 11),
            "top_k": 10,
            "consistency": "eventual",
        })
        .to_string(),
    );
    let reader_count = 4usize;
    // Fixed per-reader RAM (96 MiB total, 12 MiB WAL sub-budget): holds ~13-14 decoded WAL
    // batches/reader (~896 KiB decoded batch charge, ~52-56 fleet-wide > 32 total corpus batches),
    // so SoftNamespaceAffinity fits each reader's assigned namespaces completely while RoundRobin
    // overflows and duplicates (~0.38+) across readers.
    let cache_bytes = 96 * 1024 * 1024;

    let probe_specs: Vec<ReaderNodeSpec> = (0..reader_count)
        .map(|idx| ReaderNodeSpec {
            id: format!("fleet-reader-{idx}"),
            endpoint: format!("http://127.0.0.1:{}", 11_000 + idx),
        })
        .collect();
    let probe_pool = ReaderPool::new(
        probe_specs,
        ReaderAffinityConfig {
            mode: ReaderRoutingMode::SoftNamespaceAffinity,
            max_primary_inflight: 4,
            ..ReaderAffinityConfig::default()
        },
    )
    .unwrap();
    let hot_primary_idx = probe_pool
        .route(&AffinityKey::new("tenant-fleet", &namespaces[0]))
        .unwrap()
        .reader_index;

    let mut uniform_seq: Vec<usize> = (0..256).map(|i| i % ns_count).collect();
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    for idx in (1..uniform_seq.len()).rev() {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let swap_idx = (seed >> 32) as usize % (idx + 1);
        uniform_seq.swap(idx, swap_idx);
    }
    let skewed_hot_seq: Vec<usize> = (0..320)
        .map(|i| {
            if i < 96 {
                // Single hot namespace burst triggering load_fallbacks.
                0
            } else if i % 10 < 7 {
                i % 3
            } else {
                3 + (i % 5)
            }
        })
        .collect();
    let mut cold_replace_seq: Vec<usize> = (0..240).map(|i| i % ns_count).collect();
    for idx in (1..cold_replace_seq.len()).rev() {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let swap_idx = (seed >> 32) as usize % (idx + 1);
        cold_replace_seq.swap(idx, swap_idx);
    }
    let failover_seq: Vec<usize> = (0..240)
        .map(|i| if i % 2 == 0 { 0 } else { i % ns_count })
        .collect();

    let scenarios: Vec<(&'static str, Vec<usize>, usize, usize, FleetFaultKind)> = vec![
        ("uniform_8ns", uniform_seq, 8, 8, FleetFaultKind::None),
        (
            "skewed_plus_hot_burst",
            skewed_hot_seq,
            12,
            4,
            FleetFaultKind::None,
        ),
        (
            "cold_replacement",
            cold_replace_seq,
            8,
            4,
            FleetFaultKind::ColdReplace {
                after_completed: 80,
                target_idx: hot_primary_idx,
                target_ns_idx: 0,
            },
        ),
        (
            "preferred_reader_loss",
            failover_seq,
            8,
            4,
            FleetFaultKind::FailReader {
                after_completed: 80,
                target_idx: hot_primary_idx,
                target_ns_idx: 0,
            },
        ),
    ];

    let mut all_rows = Vec::with_capacity(scenarios.len() * 2);
    for (name, seq, concurrency, max_primary_inflight, fault) in scenarios {
        let rr = execute_fleet_scenario(
            name,
            &store,
            obj_store.clone(),
            verifier.clone(),
            &client,
            &tok_fleet,
            &namespaces,
            &seq,
            &query_body,
            10,
            reader_count,
            cache_bytes,
            ReaderAffinityConfig {
                mode: ReaderRoutingMode::RoundRobin,
                max_primary_inflight,
                ..ReaderAffinityConfig::default()
            },
            concurrency,
            fault,
        )
        .await;
        let aff = execute_fleet_scenario(
            name,
            &store,
            obj_store.clone(),
            verifier.clone(),
            &client,
            &tok_fleet,
            &namespaces,
            &seq,
            &query_body,
            10,
            reader_count,
            cache_bytes,
            ReaderAffinityConfig {
                mode: ReaderRoutingMode::SoftNamespaceAffinity,
                max_primary_inflight,
                ..ReaderAffinityConfig::default()
            },
            concurrency,
            fault,
        )
        .await;

        assert_eq!(rr.ok, seq.len());
        assert_eq!(rr.errs, 0);
        assert_eq!(aff.ok, seq.len());
        assert_eq!(aff.errs, 0);

        if name == "uniform_8ns" || name == "skewed_plus_hot_burst" {
            assert!(
                aff.duplicate_fraction < rr.duplicate_fraction,
                "{name}: expected SoftNamespaceAffinity duplicate_fraction ({:.4}) < RoundRobin ({:.4})",
                aff.duplicate_fraction,
                rr.duplicate_fraction
            );
            assert!(
                aff.bytes_read < rr.bytes_read,
                "{name}: expected SoftNamespaceAffinity bytes_read ({}) < RoundRobin ({})",
                aff.bytes_read,
                rr.bytes_read
            );
            assert!(
                aff.total_get_ops < rr.total_get_ops,
                "{name}: expected SoftNamespaceAffinity total_get_ops ({}) < RoundRobin ({})",
                aff.total_get_ops,
                rr.total_get_ops
            );
        }
        if name == "skewed_plus_hot_burst" {
            assert!(
                aff.pool_metrics.load_fallbacks > 0,
                "skewed_plus_hot_burst expected load_fallbacks > 0"
            );
        }
        if name == "preferred_reader_loss" {
            assert!(
                aff.pool_metrics.unhealthy_fallbacks > 0,
                "preferred_reader_loss expected unhealthy_fallbacks > 0"
            );
        }

        all_rows.push(rr);
        all_rows.push(aff);
    }

    print_fleet_metrics_table(
        "Soft Reader Affinity Fleet Profile (4 readers x 96MiB, 8 namespaces)",
        &all_rows,
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn wfq_quiet_tenant_reclaims_borrowed_capacity_deterministically_and_reconciles_overestimates()
 {
    let clock = Arc::new(ManualClock::default());
    let tenants = vec!["tenant-busy".to_string(), "tenant-quiet".to_string()];
    let admission = Arc::new(
        LocalAdmission::new(
            AdmissionConfig {
                cell: "wfq_cell".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants,
                tenant_foreground_concurrency: 6,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 4,
                clock_uncertainty: Duration::from_secs(1),
            },
            clock.clone(),
        )
        .unwrap()
        .with_per_credential_concurrency(1)
        .unwrap()
        .with_wfq(WfqConfig {
            shared_foreground_concurrency: 4,
            default_reserved_concurrency: 2,
            reclaim_hold: Duration::from_millis(120),
            shared_excess_units_per_window: 0,
            shared_excess_burst: 0,
        })
        .unwrap(),
    );
    install_uniform_tenant_leases(
        &admission,
        "tenant-busy",
        1,
        &GrantShape {
            units: 10_000,
            burst: 10_000,
            units_per_window: 10_000,
            max_concurrency: 6,
        },
    );
    install_uniform_tenant_leases(
        &admission,
        "tenant-quiet",
        1,
        &GrantShape {
            units: 10_000,
            burst: 10_000,
            units_per_window: 10_000,
            max_concurrency: 6,
        },
    );

    let (cred_busy, tok_busy) = make_bearer("cred-busy-a", "tenant-busy");
    let (cred_busy_quiet, tok_busy_quiet) = make_bearer("cred-quiet-b", "tenant-busy");
    let (cred_quiet, tok_quiet) = make_bearer("cred-quiet-t", "tenant-quiet");

    let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
    let metadata = Arc::new(
        ObjectMetadata::new(store.clone(), "wfq_replay", None)
            .unwrap()
            .with_collapsed_direct_wal(true),
    );
    let catalog =
        Arc::new(ObjectCatalog::new(store.clone(), "wfq_replay", None, metadata.clone()).unwrap());
    let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
    let engine = Arc::new(
        Engine::with_limits(
            metadata,
            blobs,
            EngineLimits {
                operations: 8,
                cpu_tasks: 8,
                background_operations: 2,
            },
        )
        .unwrap()
        .with_checkpoint_cache_policy(32 * 1024 * 1024, true),
    );
    let api = Arc::new(
        Api::new(
            engine,
            catalog,
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "123456789012".into(),
                writer_owner: "wfq-node".into(),
            },
        )
        .unwrap()
        .with_operation_limit(8)
        .with_admission(admission.clone()),
    );
    let verifier = Arc::new(
        SigV4Verifier::for_directory("us-east-1".into())
            .unwrap()
            .with_bearer_credentials(vec![cred_busy, cred_busy_quiet, cred_quiet])
            .unwrap(),
    );
    let server = NativeApiServer::bind("127.0.0.1:0".parse().unwrap(), true, api.clone(), verifier)
        .await
        .unwrap();
    let endpoint = format!("http://{}", server.local_addr());
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(16)
        .build()
        .unwrap();

    // Seed 64 16-dim docs per tenant so debug-mode CPU jitter stays minimal while testing real HTTP+Engine paths.
    create_namespace_http(&client, &endpoint, &tok_busy, "ns-wfq", 16).await;
    upsert_docs_http(&client, &endpoint, &tok_busy, "ns-wfq", "bdoc", 64, 16).await;
    create_namespace_http(&client, &endpoint, &tok_quiet, "ns-wfq", 16).await;
    upsert_docs_http(&client, &endpoint, &tok_quiet, "ns-wfq", "qdoc", 64, 16).await;

    let query_body = Bytes::from(
        json!({
            "vector": make_unit_vec(16, 5),
            "top_k": 10,
            "consistency": "eventual",
        })
        .to_string(),
    );

    // Warmup both tenants via real HTTP+Engine path.
    for _ in 0..2 {
        let (st_b, _, _) =
            post_query_http(&client, &endpoint, &tok_busy, "ns-wfq", query_body.clone()).await;
        let (st_q, _, _) =
            post_query_http(&client, &endpoint, &tok_quiet, "ns-wfq", query_body.clone()).await;
        assert_eq!(st_b, 200);
        assert_eq!(st_q, 200);
    }

    // Advance deterministic ManualClock past reclaim_hold so tenant-busy can borrow tenant-quiet's idle slots.
    clock.advance_ms(140);

    // Hold all 4 shared_foreground_concurrency slots simultaneously on tenant-busy.
    let held_b1 = admission
        .admit("tenant-busy", Some("c1"), BudgetClass::Query, 1)
        .unwrap();
    let held_b2 = admission
        .admit("tenant-busy", Some("c2"), BudgetClass::Query, 1)
        .unwrap();
    let held_b3 = admission
        .admit("tenant-busy", Some("c3"), BudgetClass::Query, 1)
        .unwrap();
    let held_b4 = admission
        .admit("tenant-busy", Some("c4"), BudgetClass::Query, 1)
        .unwrap();
    assert!(!held_b1.used_borrowed_slot() && !held_b2.used_borrowed_slot());
    assert!(held_b3.used_borrowed_slot() && held_b4.used_borrowed_slot());
    let sat_snap = admission.wfq_snapshot().unwrap();
    assert_eq!(sat_snap.total_foreground_active, 4);
    assert!(sat_snap.total_foreground_active <= sat_snap.shared_foreground_concurrency);

    // While all 4 slots are held simultaneously, concurrent HTTP contenders for both
    // tenant-busy and tenant-quiet race behind a Barrier; none may breach
    // shared_foreground_concurrency, all receive 429, and tenant-quiet records reclaim.
    let sat_barrier = Arc::new(tokio::sync::Barrier::new(3));
    let sat_busy_a = tokio::spawn({
        let client = client.clone();
        let endpoint = endpoint.clone();
        let tok = tok_busy.clone();
        let body = query_body.clone();
        let barrier = sat_barrier.clone();
        async move {
            barrier.wait().await;
            post_query_http(&client, &endpoint, &tok, "ns-wfq", body).await
        }
    });
    let sat_busy_b = tokio::spawn({
        let client = client.clone();
        let endpoint = endpoint.clone();
        let tok = tok_busy_quiet.clone();
        let body = query_body.clone();
        let barrier = sat_barrier.clone();
        async move {
            barrier.wait().await;
            post_query_http(&client, &endpoint, &tok, "ns-wfq", body).await
        }
    });
    let sat_quiet = tokio::spawn({
        let client = client.clone();
        let endpoint = endpoint.clone();
        let tok = tok_quiet.clone();
        let body = query_body.clone();
        let barrier = sat_barrier.clone();
        async move {
            barrier.wait().await;
            post_query_http(&client, &endpoint, &tok, "ns-wfq", body).await
        }
    });
    let (sat_busy_a_res, sat_busy_b_res, sat_quiet_res) =
        tokio::join!(sat_busy_a, sat_busy_b, sat_quiet);
    assert_eq!(sat_busy_a_res.unwrap().0, 429);
    assert_eq!(sat_busy_b_res.unwrap().0, 429);
    assert_eq!(sat_quiet_res.unwrap().0, 429);
    assert_eq!(admission.wfq_snapshot().unwrap().total_foreground_active, 4);

    // Release 1 borrowed slot and race tenant-busy (2 credentials) + tenant-quiet concurrently
    // behind a Barrier: tenant-busy is blocked from re-borrowing due to tenant-quiet's active
    // reclaim, tenant-quiet acquires the freed slot with 200, and total_foreground_active <= 4.
    drop(held_b4);
    assert_eq!(admission.wfq_snapshot().unwrap().total_foreground_active, 3);
    let race_barrier = Arc::new(tokio::sync::Barrier::new(4));
    let race_busy_a = tokio::spawn({
        let client = client.clone();
        let endpoint = endpoint.clone();
        let tok = tok_busy.clone();
        let body = query_body.clone();
        let barrier = race_barrier.clone();
        async move {
            barrier.wait().await;
            post_query_http(&client, &endpoint, &tok, "ns-wfq", body).await
        }
    });
    let race_busy_b = tokio::spawn({
        let client = client.clone();
        let endpoint = endpoint.clone();
        let tok = tok_busy_quiet.clone();
        let body = query_body.clone();
        let barrier = race_barrier.clone();
        async move {
            barrier.wait().await;
            post_query_http(&client, &endpoint, &tok, "ns-wfq", body).await
        }
    });
    let race_quiet = tokio::spawn({
        let client = client.clone();
        let endpoint = endpoint.clone();
        let tok = tok_quiet.clone();
        let body = query_body.clone();
        let barrier = race_barrier.clone();
        async move {
            barrier.wait().await;
            post_query_http(&client, &endpoint, &tok, "ns-wfq", body).await
        }
    });
    let race_observer = tokio::spawn({
        let admission = admission.clone();
        let barrier = race_barrier.clone();
        async move {
            barrier.wait().await;
            let snap = admission.wfq_snapshot().unwrap();
            assert!(
                snap.total_foreground_active <= snap.shared_foreground_concurrency,
                "concurrent barrier race breached shared_foreground_concurrency: {snap:?}"
            );
        }
    });
    let (race_busy_a_res, race_busy_b_res, race_quiet_res, race_obs_res) =
        tokio::join!(race_busy_a, race_busy_b, race_quiet, race_observer);
    race_obs_res.unwrap();
    assert_eq!(
        race_busy_a_res.unwrap().0,
        429,
        "busy tenant must be blocked from re-borrowing while quiet tenant has active reclaim"
    );
    assert_eq!(
        race_busy_b_res.unwrap().0,
        429,
        "busy tenant's second credential must also be blocked from re-borrowing"
    );
    let (quiet_reclaim_st, quiet_reclaim_hits, _) = race_quiet_res.unwrap();
    assert_eq!(quiet_reclaim_st, 200);
    assert_eq!(quiet_reclaim_hits.len(), 10);
    let after_reclaim_snap = admission.wfq_snapshot().unwrap();
    assert!(
        after_reclaim_snap.reclaim_admissions >= 1,
        "expected reclaim_admissions >= 1, got {}",
        after_reclaim_snap.reclaim_admissions
    );
    assert!(
        after_reclaim_snap.total_foreground_active
            <= after_reclaim_snap.shared_foreground_concurrency
    );

    // Release second borrowed slot: busy remains capped at its 2 reserved slots while quiet runs
    // repeated queries with zero starvation.
    drop(held_b3);
    let (busy_capped_st, _, _) =
        post_query_http(&client, &endpoint, &tok_busy, "ns-wfq", query_body.clone()).await;
    assert_eq!(busy_capped_st, 429);
    for _ in 0..8 {
        let (st, hits, _) =
            post_query_http(&client, &endpoint, &tok_quiet, "ns-wfq", query_body.clone()).await;
        assert_eq!(
            st, 200,
            "quiet tenant must never starve under busy neighbor"
        );
        assert_eq!(hits.len(), 10);
    }

    // Release remaining busy slots; within reclaim_hold (120ms), busy stays capped at 2 reserved slots.
    drop((held_b1, held_b2));
    clock.advance_ms(50);
    let r1 = admission
        .admit("tenant-busy", Some("c1"), BudgetClass::Query, 1)
        .unwrap();
    let r2 = admission
        .admit("tenant-busy", Some("c2"), BudgetClass::Query, 1)
        .unwrap();
    assert_eq!(
        admission
            .admit("tenant-busy", Some("c3"), BudgetClass::Query, 1)
            .err(),
        Some(s3search::admission::AdmissionError::TenantConcurrency)
    );

    // Advance ManualClock past reclaim_hold: busy can borrow idle slots again.
    clock.advance_ms(130);
    let b3_again = admission
        .admit("tenant-busy", Some("c3"), BudgetClass::Query, 1)
        .unwrap();
    assert!(b3_again.used_borrowed_slot());
    drop((r1, r2, b3_again));

    let wfq_snap = admission.wfq_snapshot().unwrap();
    assert!(wfq_snap.borrow_admissions > 0);
    assert!(wfq_snap.reclaim_admissions >= 1);
    assert_eq!(wfq_snap.total_foreground_active, 0);

    // (b) Noisy credential cannot crowd out quiet credential on same tenant.
    let held_cred_busy = admission
        .admit("tenant-busy", Some("cred-busy-a"), BudgetClass::Query, 1)
        .unwrap();
    let (busy_st, _, _) =
        post_query_http(&client, &endpoint, &tok_busy, "ns-wfq", query_body.clone()).await;
    assert_eq!(busy_st, 429);
    let (quiet_st, quiet_hits, _) = post_query_http(
        &client,
        &endpoint,
        &tok_busy_quiet,
        "ns-wfq",
        query_body.clone(),
    )
    .await;
    assert_eq!(quiet_st, 200);
    assert_eq!(quiet_hits.len(), 10);
    drop(held_cred_busy);

    // (c) Over-estimated S3Vectors QueryVectors refunds unused budget; cancelled permit keeps
    // initial estimate and releases concurrency slots cleanly.
    let before_rem = admission
        .remaining_units("tenant-quiet", BudgetClass::Query)
        .unwrap()
        .unwrap();
    let p_over = admission
        .admit_estimated("tenant-quiet", Some("cred-quiet-t"), BudgetClass::Query, 9)
        .unwrap();
    let summary = p_over.reconcile_actual(1);
    assert_eq!(summary.refunded_units, 8);
    drop(p_over);
    assert_eq!(
        admission
            .remaining_units("tenant-quiet", BudgetClass::Query)
            .unwrap()
            .unwrap(),
        before_rem - 1
    );

    let before_cancel = admission
        .remaining_units("tenant-quiet", BudgetClass::Query)
        .unwrap()
        .unwrap();
    let p_cancel = admission
        .admit_estimated("tenant-quiet", Some("cred-quiet-t"), BudgetClass::Query, 5)
        .unwrap();
    drop(p_cancel);
    assert_eq!(
        admission
            .remaining_units("tenant-quiet", BudgetClass::Query)
            .unwrap()
            .unwrap(),
        before_cancel - 5
    );
    assert_eq!(admission.snapshot().unwrap().active_requests, 0);

    // (d) Concurrent Barrier race around excess slot release with unequal weights (1 vs 4):
    // contenders arrive simultaneously via tokio::sync::Barrier across 24 rounds without sleeps,
    // enforcing the hard shared_foreground_concurrency ceiling and weighted access share.
    let w_clock = Arc::new(ManualClock::default());
    let w_adm = Arc::new(
        LocalAdmission::new(
            AdmissionConfig {
                cell: "wfq_weighted_cell".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec!["t-low".into(), "t-high".into()],
                tenant_foreground_concurrency: 4,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 4,
                clock_uncertainty: Duration::from_secs(1),
            },
            w_clock.clone(),
        )
        .unwrap()
        .with_wfq(WfqConfig {
            shared_foreground_concurrency: 3,
            default_reserved_concurrency: 1,
            reclaim_hold: Duration::from_millis(50),
            shared_excess_units_per_window: 0,
            shared_excess_burst: 0,
        })
        .unwrap()
        .with_tenant_share("t-low", 1, 1)
        .unwrap()
        .with_tenant_share("t-high", 1, 4)
        .unwrap(),
    );
    let w_shape = GrantShape {
        units: 10_000,
        burst: 10_000,
        units_per_window: 10_000,
        max_concurrency: 4,
    };
    install_uniform_tenant_leases(&w_adm, "t-low", 1, &w_shape);
    install_uniform_tenant_leases(&w_adm, "t-high", 1, &w_shape);
    let low_res = w_adm.admit("t-low", None, BudgetClass::Query, 1).unwrap();
    let high_res = w_adm.admit("t-high", None, BudgetClass::Query, 1).unwrap();

    let first_low = w_adm.admit("t-low", None, BudgetClass::Query, 1).unwrap();
    assert!(first_low.used_borrowed_slot());
    assert_eq!(
        w_adm.admit("t-high", None, BudgetClass::Query, 1).err(),
        Some(s3search::admission::AdmissionError::TenantConcurrency)
    );
    drop(first_low);

    let mut low_wins = 1u64;
    let mut high_wins = 0u64;
    for _ in 0..24 {
        w_clock.advance_ms(2);
        let round_barrier = Arc::new(tokio::sync::Barrier::new(3));
        let t_low = tokio::spawn({
            let w_adm = w_adm.clone();
            let barrier = round_barrier.clone();
            async move {
                barrier.wait().await;
                w_adm.admit("t-low", None, BudgetClass::Query, 1)
            }
        });
        let t_high = tokio::spawn({
            let w_adm = w_adm.clone();
            let barrier = round_barrier.clone();
            async move {
                barrier.wait().await;
                w_adm.admit("t-high", None, BudgetClass::Query, 1)
            }
        });
        round_barrier.wait().await;
        let (r_low, r_high) = tokio::join!(t_low, t_high);
        let r_low = r_low.unwrap();
        let r_high = r_high.unwrap();
        let snap = w_adm.wfq_snapshot().unwrap();
        assert!(
            snap.total_foreground_active <= snap.shared_foreground_concurrency,
            "concurrent excess race breached hard ceiling: {snap:?}"
        );
        match (r_low, r_high) {
            (Ok(p), Err(s3search::admission::AdmissionError::TenantConcurrency)) => {
                assert!(p.used_borrowed_slot());
                low_wins += 1;
                drop(p);
            }
            (Err(s3search::admission::AdmissionError::TenantConcurrency), Ok(p)) => {
                assert!(p.used_borrowed_slot());
                high_wins += 1;
                drop(p);
            }
            (a, b) => panic!(
                "expected exactly one winner on single excess slot, got low={} high={}",
                a.is_ok(),
                b.is_ok()
            ),
        }
    }
    assert!(
        low_wins >= 4 && high_wins >= low_wins * 3,
        "expected ~4x weighted excess share under concurrent barrier race, got high={high_wins}, low={low_wins}"
    );
    drop((low_res, high_res));
    assert_eq!(w_adm.wfq_snapshot().unwrap().total_foreground_active, 0);

    server.shutdown().await.unwrap();
}

#[derive(Debug)]
struct SlowReaderStore {
    inner: Arc<dyn object_store::ObjectStore>,
    slow_enabled: Arc<AtomicBool>,
    delay: Duration,
}

impl std::fmt::Display for SlowReaderStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SlowReaderStore")
    }
}

#[async_trait::async_trait]
impl object_store::ObjectStore for SlowReaderStore {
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
        options: object_store::GetOptions,
    ) -> object_store::Result<object_store::GetResult> {
        if self.slow_enabled.load(Ordering::Acquire) {
            tokio::time::sleep(self.delay).await;
        }
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(
        &self,
        location: &object_store::path::Path,
        ranges: &[std::ops::Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        if self.slow_enabled.load(Ordering::Acquire) {
            tokio::time::sleep(self.delay).await;
        }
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
        options: object_store::CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adaptive_reader_vs_soft_affinity_and_residency_aware_under_skew_slow_reader_and_loss() {
    let base_store = Arc::new(CalibratedSpacesStore::new(
        CalibratedSpacesConfig::zero_rtt_cpu_profile(4),
    ));
    let obj_store: Arc<dyn object_store::ObjectStore> = base_store.clone();
    let namespaces: Vec<String> = (0..4).map(|i| format!("ns-adp-{i}")).collect();
    let (cred, token) = make_bearer("key-adp-fleet", "tenant-adp");
    let verifier = Arc::new(
        SigV4Verifier::for_directory("us-east-1".into())
            .unwrap()
            .with_bearer_credentials(vec![cred])
            .unwrap(),
    );

    let (_, _, seed_api) = build_server_components(obj_store.clone(), 8 * 1024 * 1024, None, None);
    let seed_srv = NativeApiServer::bind(
        "127.0.0.1:0".parse().unwrap(),
        true,
        seed_api,
        verifier.clone(),
    )
    .await
    .unwrap();
    let seed_ep = format!("http://{}", seed_srv.local_addr());
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(16)
        .build()
        .unwrap();
    for (idx, ns) in namespaces.iter().enumerate() {
        create_namespace_http(&client, &seed_ep, &token, ns, 32).await;
        upsert_docs_http(&client, &seed_ep, &token, ns, &format!("a{idx}"), 64, 32).await;
    }
    seed_srv.shutdown().await.unwrap();

    // Find HRW primary reader index for ns-adp-0 so we can degrade that exact reader.
    let probe_specs: Vec<ReaderNodeSpec> = (0..4)
        .map(|idx| ReaderNodeSpec {
            id: format!("adp-reader-{idx}"),
            endpoint: format!("http://127.0.0.1:{}", 12_000 + idx),
        })
        .collect();
    let probe_pool = ReaderPool::new(probe_specs, ReaderAffinityConfig::default()).unwrap();
    let hot_key = AffinityKey::new("tenant-adp", &namespaces[0]);
    let degraded_idx = probe_pool.preferred_warm_target(&hot_key).unwrap().0;
    let healthy_nvme_idx = (degraded_idx + 1) % 4;

    let slow_flag = Arc::new(AtomicBool::new(true));
    let mut specs = Vec::with_capacity(4);
    let mut servers = Vec::with_capacity(4);
    for idx in 0..4 {
        let reader_store: Arc<dyn object_store::ObjectStore> = if idx == degraded_idx {
            Arc::new(SlowReaderStore {
                inner: obj_store.clone(),
                slow_enabled: Arc::clone(&slow_flag),
                delay: Duration::from_millis(25),
            })
        } else {
            obj_store.clone()
        };
        // Uncached readers (cache_bytes=0) so every degraded read exercises the slow store cleanly.
        let (_, _, api) = build_server_components(reader_store, 0, None, None);
        let srv =
            NativeApiServer::bind("127.0.0.1:0".parse().unwrap(), true, api, verifier.clone())
                .await
                .unwrap();
        specs.push(ReaderNodeSpec {
            id: format!("adp-reader-{idx}"),
            endpoint: format!("http://{}", srv.local_addr()),
        });
        servers.push(Some(srv));
    }

    let query_body = Bytes::from(
        json!({
            "vector": make_unit_vec(32, 9),
            "top_k": 5,
            "consistency": "eventual",
        })
        .to_string(),
    );
    // Skewed workload: 75% ns-adp-0 (pinned to degraded_idx), 25% spread over other namespaces.
    // Use 52 requests so percentile_ms(..., 0.99) picks index 50 (excluding the single initial
    // probe on degraded_idx at index 51) instead of collapsing to p100/max as 48 requests did.
    let seq: Vec<usize> = (0..52)
        .map(|i| if i % 4 != 3 { 0 } else { 1 + (i % 3) })
        .collect();
    // Deterministic injected service times (us) calibrated to the pool's residency bonuses
    // (nvme=6_000 us, ram=15_000 us) and half_life=250 ms. Feeding these (with a deterministic
    // routing clock in Adaptive) decouples routing selection and comparative p99 assertions from
    // CI runner HTTP scheduling jitter while every query still executes over real HTTP.
    let injected_service_us = |reader_idx: usize| -> u64 {
        if reader_idx == degraded_idx {
            120_000
        } else if reader_idx == healthy_nvme_idx {
            3_000
        } else {
            12_000
        }
    };

    // 1. SoftNamespaceAffinity keeps hitting degraded_idx for hot namespace -> high p99.
    let soft_pool = ReaderPool::new(
        specs.clone(),
        ReaderAffinityConfig {
            mode: ReaderRoutingMode::SoftNamespaceAffinity,
            max_primary_inflight: 8,
            ..ReaderAffinityConfig::default()
        },
    )
    .unwrap();
    let mut soft_lats = Vec::with_capacity(seq.len());
    for &ns_idx in &seq {
        let ns = &namespaces[ns_idx];
        let dec = soft_pool
            .route(&AffinityKey::new("tenant-adp", ns))
            .unwrap();
        let (st, hits, _us) =
            post_query_http(&client, &dec.endpoint, &token, ns, query_body.clone()).await;
        assert_eq!(st, 200);
        assert_eq!(hits.len(), 5);
        soft_lats.push(injected_service_us(dec.reader_index) as f64);
    }
    soft_lats.sort_by(|a, b| a.total_cmp(b));
    let soft_p99 = percentile_ms(&soft_lats, 0.99);

    // 2. route_residency_aware with Ram hint on degraded_idx also keeps hitting degraded_idx -> high p99.
    let res_pool = ReaderPool::new(
        specs.clone(),
        ReaderAffinityConfig {
            mode: ReaderRoutingMode::SoftNamespaceAffinity,
            max_primary_inflight: 8,
            ..ReaderAffinityConfig::default()
        },
    )
    .unwrap();
    res_pool
        .record_residency(degraded_idx, &hot_key, ResidencyTier::Ram)
        .unwrap();
    res_pool
        .record_residency(healthy_nvme_idx, &hot_key, ResidencyTier::Nvme)
        .unwrap();
    let mut res_lats = Vec::with_capacity(seq.len());
    for &ns_idx in &seq {
        let ns = &namespaces[ns_idx];
        let dec = res_pool
            .route_residency_aware(&AffinityKey::new("tenant-adp", ns))
            .unwrap();
        let (st, hits, _us) =
            post_query_http(&client, &dec.endpoint, &token, ns, query_body.clone()).await;
        assert_eq!(st, 200);
        assert_eq!(hits.len(), 5);
        res_lats.push(injected_service_us(dec.reader_index) as f64);
    }
    res_lats.sort_by(|a, b| a.total_cmp(b));
    let res_p99 = percentile_ms(&res_lats, 0.99);

    // 3. Adaptive observes deterministic service times and diverts skewed hot traffic from
    // degraded_idx to healthy_nvme_idx. Advancing sim_ms by 1 ms/step keeps all 52 observations
    // within latency_half_life_ms (250 ms) regardless of wall-clock runner pauses.
    let adp_pool = ReaderPool::new(
        specs.clone(),
        ReaderAffinityConfig {
            mode: ReaderRoutingMode::Adaptive,
            max_primary_inflight: 8,
            queue_delay_weight_bps: 10_000,
            service_time_weight_bps: 10_000,
            nvme_residency_bonus_us: 6_000,
            ram_residency_bonus_us: 15_000,
            latency_half_life_ms: 250,
        },
    )
    .unwrap();
    adp_pool
        .record_residency(degraded_idx, &hot_key, ResidencyTier::Ram)
        .unwrap();
    adp_pool
        .record_residency(healthy_nvme_idx, &hot_key, ResidencyTier::Nvme)
        .unwrap();
    let mut adp_lats = Vec::with_capacity(seq.len());
    let mut adp_counts = [0usize; 4];
    for (step, &ns_idx) in seq.iter().enumerate() {
        let ns = &namespaces[ns_idx];
        let sim_ms = step as u64;
        let dec = adp_pool
            .route_adaptive_at_ms(&AffinityKey::new("tenant-adp", ns), sim_ms)
            .unwrap();
        adp_counts[dec.reader_index] += 1;
        let (st, hits, _us) =
            post_query_http(&client, &dec.endpoint, &token, ns, query_body.clone()).await;
        assert_eq!(st, 200);
        assert_eq!(hits.len(), 5);
        let service_us = injected_service_us(dec.reader_index);
        adp_pool
            .observe_reader_latency_at_ms(
                dec.reader_index,
                sim_ms,
                Duration::ZERO,
                Duration::from_micros(service_us),
            )
            .unwrap();
        adp_lats.push(service_us as f64);
    }
    adp_lats.sort_by(|a, b| a.total_cmp(b));
    let adp_p99 = percentile_ms(&adp_lats, 0.99);
    assert!(
        adp_p99 < soft_p99 && adp_p99 < res_p99,
        "expected Adaptive p99 ({adp_p99:.2}ms) < SoftAffinity ({soft_p99:.2}ms) and ResidencyAware ({res_p99:.2}ms)"
    );
    assert!(
        adp_counts[healthy_nvme_idx] > adp_counts[degraded_idx],
        "expected Adaptive to divert hot traffic from degraded node {degraded_idx} to healthy Nvme node {healthy_nvme_idx}: {adp_counts:?}"
    );
    let max_cold_count = (0..4)
        .filter(|&i| i != degraded_idx && i != healthy_nvme_idx)
        .map(|i| adp_counts[i])
        .max()
        .unwrap_or(0);
    assert!(
        adp_counts[healthy_nvme_idx] > max_cold_count,
        "expected Adaptive to prefer healthy Nvme node {healthy_nvme_idx} over cold nodes: {adp_counts:?}"
    );

    // 4. Reader loss on healthy_nvme_idx fails over cleanly to surviving healthy nodes with zero errors.
    let mut sim_ms = seq.len() as u64;
    adp_pool.set_node_health(healthy_nvme_idx, false).unwrap();
    if let Some(srv) = servers[healthy_nvme_idx].take() {
        srv.shutdown().await.unwrap();
    }
    for _ in 0..8 {
        let dec = adp_pool.route_adaptive_at_ms(&hot_key, sim_ms).unwrap();
        assert_ne!(dec.reader_index, healthy_nvme_idx);
        let (st, hits, _) = post_query_http(
            &client,
            &dec.endpoint,
            &token,
            &namespaces[0],
            query_body.clone(),
        )
        .await;
        assert_eq!(st, 200);
        assert_eq!(hits.len(), 5);
        sim_ms += 1;
    }

    // 5. Once degraded_idx recovers, staleness decay + normal samples return affinity to degraded_idx.
    slow_flag.store(false, Ordering::Release);
    sim_ms += 1_100;
    for _ in 0..4 {
        adp_pool
            .observe_reader_latency_at_ms(
                degraded_idx,
                sim_ms,
                Duration::from_millis(1),
                Duration::ZERO,
            )
            .unwrap();
        sim_ms += 1;
    }
    let recovered = adp_pool.route_adaptive_at_ms(&hot_key, sim_ms).unwrap();
    assert_eq!(recovered.reader_index, degraded_idx);
    drop(recovered);

    for srv in servers.into_iter().flatten() {
        srv.shutdown().await.unwrap();
    }
}

#[derive(Debug)]
struct GatedShardObjectStore {
    inner: Arc<dyn object_store::ObjectStore>,
    gate_shard: std::sync::Mutex<Option<String>>,
    gate_entered: Arc<tokio::sync::Notify>,
    gate_release: Arc<tokio::sync::Notify>,
    tail_watch_shard: std::sync::Mutex<Option<String>>,
    tail_hit: Arc<tokio::sync::Notify>,
}

impl std::fmt::Display for GatedShardObjectStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GatedShardObjectStore")
    }
}

#[async_trait::async_trait]
impl object_store::ObjectStore for GatedShardObjectStore {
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
        options: object_store::GetOptions,
    ) -> object_store::Result<object_store::GetResult> {
        let key = location.as_ref();
        let watch = self
            .tail_watch_shard
            .lock()
            .unwrap()
            .as_deref()
            .is_some_and(|s| key.contains(s));
        if watch {
            self.tail_hit.notify_waiters();
        }
        let gated = {
            let mut g = self.gate_shard.lock().unwrap();
            if g.as_deref().is_some_and(|s| key.contains(s)) && !key.contains("root") {
                *g = None;
                true
            } else {
                false
            }
        };
        if gated {
            let rel = self.gate_release.notified();
            tokio::pin!(rel);
            rel.as_mut().enable();
            self.gate_entered.notify_one();
            rel.await;
        }
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(
        &self,
        location: &object_store::path::Path,
        ranges: &[std::ops::Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        let key = location.as_ref();
        let watch = self
            .tail_watch_shard
            .lock()
            .unwrap()
            .as_deref()
            .is_some_and(|s| key.contains(s));
        if watch {
            self.tail_hit.notify_waiters();
        }
        let gated = {
            let mut g = self.gate_shard.lock().unwrap();
            if g.as_deref().is_some_and(|s| key.contains(s)) && !key.contains("root") {
                *g = None;
                true
            } else {
                false
            }
        };
        if gated {
            let rel = self.gate_release.notified();
            tokio::pin!(rel);
            rel.as_mut().enable();
            self.gate_entered.notify_one();
            rel.await;
        }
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
        options: object_store::CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn straggler_work_stealing_reduces_sharded_tail_latency_with_identical_results() {
    let mem: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
    let gated_store = Arc::new(GatedShardObjectStore {
        inner: mem.clone(),
        gate_shard: std::sync::Mutex::new(None),
        gate_entered: Arc::new(tokio::sync::Notify::new()),
        gate_release: Arc::new(tokio::sync::Notify::new()),
        tail_watch_shard: std::sync::Mutex::new(None),
        tail_hit: Arc::new(tokio::sync::Notify::new()),
    });

    let metadata = Arc::new(
        ObjectMetadata::new(mem.clone(), "sharded_steal_it", None)
            .unwrap()
            .with_collapsed_direct_wal(true),
    );
    let catalog = Arc::new(
        ObjectCatalog::new(mem.clone(), "sharded_steal_it", None, metadata.clone()).unwrap(),
    );
    let writer_blobs = Arc::new(ObjectStoreBlob::new(mem).with_conditional_blobs());
    let hier_opts = s3v_index::HierarchicalTrainingOptions {
        target_posting_bytes: 256 * 1024,
        l0_clusters: 1,
        l1_per_l0: 1,
        samples_per_centroid: 16,
        colocated_max_bytes: None,
        seed: 7,
        ..Default::default()
    };
    let writer_engine = Arc::new(
        Engine::with_limits(
            metadata.clone(),
            writer_blobs,
            EngineLimits {
                operations: 16,
                cpu_tasks: 8,
                background_operations: 2,
            },
        )
        .unwrap()
        .with_vector_only_checkpoints(true)
        .with_hierarchical_ivf(hier_opts)
        .unwrap()
        .with_rabitq_compact_candidates(Some(24), true)
        .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16)),
    );
    let principal = Principal::local("tenant-steal-it".into()).unwrap();
    catalog
        .create_bucket(principal.tenant(), "steal-ns")
        .await
        .unwrap();
    let schema = s3search::model::IndexSchema {
        version: s3search::model::FORMAT_VERSION,
        dimension: 64,
        metric: s3search::model::Metric::Euclidean,
    };
    let record = catalog
        .create_sharded_index(
            principal.tenant(),
            "steal-ns",
            "default",
            &schema,
            Vec::new(),
            8,
        )
        .await
        .unwrap();
    let shards = record.effective_shards().to_vec();
    let writer_api = Arc::new(
        Api::new(
            writer_engine.clone(),
            catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "123456789012".into(),
                writer_owner: "steal-writer".into(),
            },
        )
        .unwrap(),
    );
    let (cred, token) = make_bearer("key-steal-it", "tenant-steal-it");
    let verifier = Arc::new(
        SigV4Verifier::for_directory("us-east-1".into())
            .unwrap()
            .with_bearer_credentials(vec![cred])
            .unwrap(),
    );
    let writer_srv = NativeApiServer::bind(
        "127.0.0.1:0".parse().unwrap(),
        true,
        writer_api,
        verifier.clone(),
    )
    .await
    .unwrap();
    let writer_ep = format!("http://{}", writer_srv.local_addr());
    let client = reqwest::Client::new();
    upsert_docs_http(&client, &writer_ep, &token, "steal-ns", "doc", 512, 64).await;
    writer_srv.shutdown().await.unwrap();
    for shard in &shards {
        let writer_tok = writer_engine
            .ensure_api_writer(&principal, shard, "steal-writer")
            .await
            .unwrap();
        writer_engine
            .checkpoint(&principal, shard, &writer_tok, 0)
            .await
            .unwrap();
    }

    // Cold reader with operations=4 (chunk_width=4 over 8 shards) and gated_store.
    let reader_blobs = Arc::new(ObjectStoreBlob::new(gated_store.clone()).with_conditional_blobs());
    let reader_engine = Arc::new(
        Engine::with_limits(
            metadata,
            reader_blobs,
            EngineLimits {
                operations: 4,
                cpu_tasks: 8,
                background_operations: 2,
            },
        )
        .unwrap()
        .with_vector_only_checkpoints(true)
        .with_checkpoint_cache_policy(0, false)
        .with_hierarchical_ivf(hier_opts)
        .unwrap()
        .with_centroid_probes(4)
        .with_rabitq_compact_candidates(Some(24), true)
        .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16))
        .with_bounded_wave_overlap(true),
    );
    let reader_api = Arc::new(
        Api::new(
            reader_engine.clone(),
            catalog,
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "123456789012".into(),
                writer_owner: "steal-reader".into(),
            },
        )
        .unwrap(),
    );
    let server = NativeApiServer::bind("127.0.0.1:0".parse().unwrap(), true, reader_api, verifier)
        .await
        .unwrap();
    let endpoint = format!("http://{}", server.local_addr());

    let query_body = Bytes::from(
        json!({
            "vector": make_unit_vec(64, 1),
            "top_k": 5,
            "consistency": "eventual",
        })
        .to_string(),
    );
    let (st_base, base_keys, _) =
        post_query_http(&client, &endpoint, &token, "steal-ns", query_body.clone()).await;
    assert_eq!(st_base, 200);
    assert_eq!(base_keys.len(), 5);

    // Gate shard 0 and watch tail shard 7: work-stealing workers must pull tail shard 7
    // while shard 0 is still blocked, then return identical top-k keys once released.
    *gated_store.gate_shard.lock().unwrap() = Some(shards[0].index.clone());
    *gated_store.tail_watch_shard.lock().unwrap() = Some(shards[7].index.clone());
    let gate_entered = gated_store.gate_entered.notified();
    let tail_hit = gated_store.tail_hit.notified();
    tokio::pin!(gate_entered);
    tokio::pin!(tail_hit);
    gate_entered.as_mut().enable();
    tail_hit.as_mut().enable();

    let c_req = client.clone();
    let ep_req = endpoint.clone();
    let tok_req = token.clone();
    let body_req = query_body.clone();
    let req_task = tokio::spawn(async move {
        post_query_http(&c_req, &ep_req, &tok_req, "steal-ns", body_req).await
    });

    tokio::time::timeout(Duration::from_secs(5), gate_entered)
        .await
        .expect("shard 0 must hit gate");
    tokio::time::timeout(Duration::from_secs(5), tail_hit)
        .await
        .expect("work-stealing workers must reach tail shard 7 while shard 0 is gated");
    gated_store.gate_release.notify_waiters();

    let (st_stolen, stolen_keys, _) = tokio::time::timeout(Duration::from_secs(5), req_task)
        .await
        .expect("query completes after gate release")
        .unwrap();
    assert_eq!(st_stolen, 200);
    assert_eq!(stolen_keys, base_keys);
    server.shutdown().await.unwrap();
}
