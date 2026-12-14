//! Multi-tenant isolation, noisy-neighbor fairness, and soft reader affinity
//! integration + calibrated `--release` simulation profiles.

#[path = "e2e_serving_profile/spaces_store.rs"]
#[allow(dead_code)]
mod spaces_store;

use bytes::Bytes;
use object_store::memory::InMemory;
use s3search::{
    admission::{AdmissionClock, AdmissionConfig, LocalAdmission},
    api::{
        AffinityKey, Api, ApiConfig, ReaderAffinityConfig, ReaderNodeSpec, ReaderPool,
        ReaderRoutingMode, native_http::NativeApiServer,
    },
    auth::{BearerCredential, SigV4Verifier},
    catalog::{Catalog, ObjectCatalog},
    engine::{Engine, EngineLimits, Principal},
    metadata::object::ObjectMetadata,
    policy::{AllocationLease, BudgetClass, EffectivePolicy, Limits, TenantStatus, TierRef},
    storage::ObjectStoreBlob,
};
use serde_json::{Value, json};
use spaces_store::{CalibratedSpacesConfig, CalibratedSpacesStore};
use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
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

    // Skewed request sequence biased toward hot namespaces 0..3.
    let mut seq = Vec::with_capacity(320);
    for i in 0..320 {
        let ns_idx = if i % 10 < 7 { i % 3 } else { 3 + (i % 5) };
        seq.push(ns_idx);
    }
    let query_body = Bytes::from(
        json!({
            "vector": make_unit_vec(128, 11),
            "top_k": 10,
            "consistency": "eventual",
        })
        .to_string(),
    );

    let run_mode = |mode: ReaderRoutingMode| {
        let store = Arc::clone(&store);
        let obj_store = obj_store.clone();
        let verifier = Arc::clone(&verifier);
        let namespaces = namespaces.clone();
        let tok_fleet = tok_fleet.clone();
        let seq = seq.clone();
        let client = client.clone();
        let query_body = query_body.clone();
        async move {
            let mut servers = Vec::with_capacity(4);
            let mut specs = Vec::with_capacity(4);
            for idx in 0..4 {
                let (_, _, api) =
                    build_server_components(obj_store.clone(), 1600 * 1024, None, None);
                let srv = NativeApiServer::bind(
                    "127.0.0.1:0".parse().unwrap(),
                    true,
                    api,
                    verifier.clone(),
                )
                .await
                .unwrap();
                let ep = format!("http://{}", srv.local_addr());
                specs.push(ReaderNodeSpec {
                    id: format!("fleet-reader-{idx}"),
                    endpoint: ep,
                });
                servers.push(Some(srv));
            }
            let pool = ReaderPool::new(
                specs,
                ReaderAffinityConfig {
                    mode,
                    max_primary_inflight: 6,
                },
            )
            .unwrap();

            store.telemetry().reset();
            let counter = Arc::new(AtomicUsize::new(0));
            let per_reader = Arc::new([
                AtomicUsize::new(0),
                AtomicUsize::new(0),
                AtomicUsize::new(0),
                AtomicUsize::new(0),
            ]);
            let concurrency = 8;
            let mut handles = Vec::with_capacity(concurrency);
            for _ in 0..concurrency {
                let pool = pool.clone();
                let namespaces = namespaces.clone();
                let tok_fleet = tok_fleet.clone();
                let seq = seq.clone();
                let client = client.clone();
                let body = query_body.clone();
                let counter = Arc::clone(&counter);
                let per_reader = Arc::clone(&per_reader);
                handles.push(tokio::spawn(async move {
                    let mut lats = Vec::new();
                    let mut ok = 0usize;
                    let mut errs = 0usize;
                    loop {
                        let i = counter.fetch_add(1, Ordering::Relaxed);
                        if i >= seq.len() {
                            break;
                        }
                        let ns = &namespaces[seq[i]];
                        let dec = pool.route(&AffinityKey::new("tenant-fleet", ns)).unwrap();
                        per_reader[dec.reader_index].fetch_add(1, Ordering::Relaxed);
                        let (st, hits, us) =
                            post_query_http(&client, &dec.endpoint, &tok_fleet, ns, body.clone())
                                .await;
                        if st == 200 && hits.len() == 10 {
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
            let snap = store.telemetry().snapshot();
            let counts: Vec<usize> = per_reader
                .iter()
                .map(|c| c.load(Ordering::Relaxed))
                .collect();

            let mut failover_ok = 0usize;
            let mut failover_errs = 0usize;
            if mode == ReaderRoutingMode::SoftNamespaceAffinity {
                pool.set_node_health(0, false).unwrap();
                if let Some(srv) = servers[0].take() {
                    srv.shutdown().await.unwrap();
                }
                for i in 0..40 {
                    let ns = &namespaces[i % namespaces.len()];
                    let dec = pool.route(&AffinityKey::new("tenant-fleet", ns)).unwrap();
                    assert_ne!(dec.reader_index, 0);
                    let (st, hits, _) =
                        post_query_http(&client, &dec.endpoint, &tok_fleet, ns, query_body.clone())
                            .await;
                    if st == 200 && hits.len() == 10 {
                        failover_ok += 1;
                    } else {
                        failover_errs += 1;
                    }
                }
            }

            let metrics = pool.metrics_snapshot();
            for s in servers.into_iter().flatten() {
                s.shutdown().await.unwrap();
            }
            (
                ok,
                errs,
                lats,
                snap,
                counts,
                metrics,
                failover_ok,
                failover_errs,
            )
        }
    };

    let (rr_ok, rr_errs, rr_lats, rr_snap, rr_counts, _, _, _) =
        run_mode(ReaderRoutingMode::RoundRobin).await;
    let (aff_ok, aff_errs, aff_lats, aff_snap, aff_counts, aff_metrics, fo_ok, fo_errs) =
        run_mode(ReaderRoutingMode::SoftNamespaceAffinity).await;

    assert_eq!(rr_ok, seq.len());
    assert_eq!(rr_errs, 0);
    assert_eq!(aff_ok, seq.len());
    assert_eq!(aff_errs, 0);
    assert_eq!(fo_ok, 40);
    assert_eq!(fo_errs, 0);

    let rr_gets = rr_snap.total_get_ops() as f64 / rr_ok as f64;
    let aff_gets = aff_snap.total_get_ops() as f64 / aff_ok as f64;
    let rr_kib = rr_snap.bytes_read as f64 / 1024.0 / rr_ok as f64;
    let aff_kib = aff_snap.bytes_read as f64 / 1024.0 / aff_ok as f64;

    println!(
        "\n=== Soft Reader Affinity Fleet Profile (4 readers x 1.6MiB cache, 8 namespaces) ==="
    );
    println!(
        "{:<24} | {:>5} | {:>7} | {:>9} | {:>8} | {:>8} | PerReader / Metrics",
        "Mode", "ok", "GETs/q", "KiB/q", "p50", "p95"
    );
    println!("{}", "-".repeat(105));
    println!(
        "{:<24} | {:>5} | {:>7.2} | {:>9.1} | {:>6.2}ms | {:>6.2}ms | {:?}",
        "RoundRobin",
        rr_ok,
        rr_gets,
        rr_kib,
        percentile_ms(&rr_lats, 0.50),
        percentile_ms(&rr_lats, 0.95),
        rr_counts,
    );
    println!(
        "{:<24} | {:>5} | {:>7.2} | {:>9.1} | {:>6.2}ms | {:>6.2}ms | {:?} primary={} load_fb={} unhl_fb={}",
        "SoftNamespaceAffinity",
        aff_ok,
        aff_gets,
        aff_kib,
        percentile_ms(&aff_lats, 0.50),
        percentile_ms(&aff_lats, 0.95),
        aff_counts,
        aff_metrics.primary_hits,
        aff_metrics.load_fallbacks,
        aff_metrics.unhealthy_fallbacks,
    );

    assert!(
        aff_snap.bytes_read < rr_snap.bytes_read,
        "expected SoftNamespaceAffinity bytes_read ({}) < RoundRobin ({})",
        aff_snap.bytes_read,
        rr_snap.bytes_read
    );
    assert!(
        aff_snap.total_get_ops() < rr_snap.total_get_ops(),
        "expected SoftNamespaceAffinity total_get_ops ({}) < RoundRobin ({})",
        aff_snap.total_get_ops(),
        rr_snap.total_get_ops()
    );
}
