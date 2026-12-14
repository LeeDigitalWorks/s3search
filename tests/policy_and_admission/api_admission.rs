use async_trait::async_trait;
use axum::{body::Body, http::Request};
use bytes::Bytes;
use hmac::{Hmac, KeyInit, Mac};
use s3search::{
    admission::{AdmissionClock, AdmissionConfig, LocalAdmission},
    api::{Api, ApiConfig},
    auth::{LocalCredential, SigV4Verifier},
    catalog::MemoryCatalog,
    engine::{Engine, Principal},
    metadata::memory::MemoryMetadata,
    model::ObjectRef,
    policy::*,
    storage::{BlobStore, ObjectStoreBlob},
};
use sha2::{Digest, Sha256};
use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};
use tower::ServiceExt;
#[derive(Default)]
struct FixedClock;
impl AdmissionClock for FixedClock {
    fn now(&self) -> Duration {
        Duration::ZERO
    }
}
struct CountingBlob {
    inner: ObjectStoreBlob,
    calls: AtomicUsize,
}
#[async_trait]
impl BlobStore for CountingBlob {
    async fn put(&self, key: &str, bytes: Bytes) -> s3search::Result<ObjectRef> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.inner.put(key, bytes).await
    }
    async fn get(&self, reference: &ObjectRef) -> s3search::Result<Bytes> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.inner.get(reference).await
    }
}
#[allow(clippy::too_many_arguments)]
fn grant_with_limits(
    cache: &LocalAdmission,
    class: BudgetClass,
    units: u64,
    burst: u64,
    concurrency: u32,
    revision: u64,
    status: TenantStatus,
    revoked: bool,
) {
    let attempt = cache.begin_refresh("synthetic", class).unwrap();
    let mut limits = Limits::development();
    limits.max_concurrency = 4;
    for budget_limit in &mut limits.budgets {
        budget_limit.burst = budget_limit.burst.max(burst);
        budget_limit.units_per_window = budget_limit.units_per_window.max(6_000);
    }
    let wire = AllocationLease {
        allocation_id: attempt.allocation_id().into(),
        tenant: "synthetic".into(),
        cell: cache.cell().into(),
        process: cache.process().into(),
        budget: class,
        epoch: revision,
        policy_revision: revision,
        issued_at_ms: 60000,
        expires_at_ms: 90000,
        window: 1,
        units,
        concurrency,
        policy: EffectivePolicy {
            tenant: "synthetic".into(),
            revision,
            tier: TierRef {
                tenant: None,
                id: "synthetic".into(),
                version: 1,
            },
            status,
            limits,
            revoked_access_keys: if revoked {
                vec!["SYNTHETICKEY".into()]
            } else {
                vec![]
            },
            effective_by_ms: 30000,
        },
    };
    cache.install(&attempt, wire).unwrap();
}
fn grant(
    cache: &LocalAdmission,
    class: BudgetClass,
    units: u64,
    revision: u64,
    status: TenantStatus,
    revoked: bool,
) {
    grant_with_limits(cache, class, units, 16, 1, revision, status, revoked);
}
fn mac(key: &[u8], input: &str) -> Vec<u8> {
    let mut mac = Hmac::<Sha256>::new_from_slice(key).unwrap();
    mac.update(input.as_bytes());
    mac.finalize().into_bytes().to_vec()
}
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}
fn signed_with_key(path: &str, body: &str, access_key: &str, secret_key: &str) -> Request<Body> {
    let now = time::OffsetDateTime::now_utc();
    let date = format!("{:04}{:02}{:02}", now.year(), now.month() as u8, now.day());
    let timestamp = format!(
        "{date}T{:02}{:02}{:02}Z",
        now.hour(),
        now.minute(),
        now.second()
    );
    let scope = format!("{date}/us-west-2/s3vectors/aws4_request");
    let canonical = format!(
        "POST\n{path}\n\ncontent-type:application/json\nhost:localhost\nx-amz-date:{timestamp}\n\ncontent-type;host;x-amz-date\n{}",
        hex(&Sha256::digest(body.as_bytes()))
    );
    let string = format!(
        "AWS4-HMAC-SHA256\n{timestamp}\n{scope}\n{}",
        hex(&Sha256::digest(canonical.as_bytes()))
    );
    let mut aws4_secret = Vec::with_capacity(4 + secret_key.len());
    aws4_secret.extend_from_slice(b"AWS4");
    aws4_secret.extend_from_slice(secret_key.as_bytes());
    let day = mac(&aws4_secret, &date);
    let region = mac(&day, "us-west-2");
    let service = mac(&region, "s3vectors");
    let key = mac(&service, "aws4_request");
    Request::builder()
        .method("POST")
        .uri(path)
        .header("host", "localhost")
        .header("content-type", "application/json")
        .header("x-amz-date", timestamp)
        .header(
            "authorization",
            format!(
                "AWS4-HMAC-SHA256 Credential={access_key}/{scope}, SignedHeaders=content-type;host;x-amz-date, Signature={}",
                hex(&mac(&key, &string))
            ),
        )
        .body(Body::from(body.to_owned()))
        .unwrap()
}
fn signed(path: &str, body: &str) -> Request<Body> {
    signed_with_key(
        path,
        body,
        "SYNTHETICKEY",
        "synthetic-secret-for-local-testing",
    )
}

#[tokio::test]
async fn signed_http_throttles_before_blob_io_and_maintenance_survives_block() {
    let metadata = Arc::new(MemoryMetadata::new());
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
    let blob = Arc::new(CountingBlob {
        inner: ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new())),
        calls: AtomicUsize::new(0),
    });
    let engine = Arc::new(Engine::new(metadata, blob.clone()));
    let cache = Arc::new(
        LocalAdmission::new(
            AdmissionConfig {
                cell: "synthetic_cell".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec!["synthetic".into()],
                tenant_foreground_concurrency: 1,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 2,
                clock_uncertainty: Duration::from_secs(1),
            },
            Arc::new(FixedClock),
        )
        .unwrap(),
    );
    let api = Api::new(
        engine,
        catalog,
        ApiConfig {
            region: "us-west-2".into(),
            account_id: "000000000000".into(),
            writer_owner: "api".into(),
        },
    )
    .unwrap();
    let principal = Principal::local("synthetic".into()).unwrap();
    for (operation, body) in [
        (
            "CreateVectorBucket",
            r#"{"vectorBucketName":"synthetic-bucket"}"#,
        ),
        (
            "CreateIndex",
            r#"{"vectorBucketName":"synthetic-bucket","indexName":"synthetic-index","dataType":"float32","dimension":2,"distanceMetric":"euclidean"}"#,
        ),
        (
            "PutVectors",
            r#"{"vectorBucketName":"synthetic-bucket","indexName":"synthetic-index","vectors":[{"key":"one","data":{"float32":[1,2]}}]}"#,
        ),
    ] {
        assert_eq!(
            api.dispatch(&principal, operation, body.as_bytes())
                .await
                .status,
            200,
            "{operation}"
        );
    }
    let verifier = Arc::new(
        SigV4Verifier::new(
            "us-west-2".into(),
            vec![LocalCredential {
                access_key: "SYNTHETICKEY".into(),
                secret_key: "synthetic-secret-for-local-testing".into(),
                tenant: "synthetic".into(),
            }],
        )
        .unwrap(),
    );
    let app = s3search::http::router(Arc::new(api.with_admission(cache.clone())), verifier);
    let body =
        r#"{"vectorBucketName":"synthetic-bucket","indexName":"synthetic-index","keys":["one"]}"#;
    grant(
        &cache,
        BudgetClass::Query,
        1,
        1,
        TenantStatus::Active,
        false,
    );
    assert_eq!(
        app.clone()
            .oneshot(signed("/GetVectors", body))
            .await
            .unwrap()
            .status(),
        200
    );
    let before = blob.calls.load(Ordering::SeqCst);
    let response = app
        .clone()
        .oneshot(signed("/GetVectors", body))
        .await
        .unwrap();
    assert_eq!(response.status(), 429);
    assert!(response.headers().contains_key("retry-after"));
    assert_eq!(blob.calls.load(Ordering::SeqCst), before);
    grant(
        &cache,
        BudgetClass::Maintenance,
        2,
        2,
        TenantStatus::Suspended,
        false,
    );
    assert_eq!(
        app.clone()
            .oneshot(signed("/GetVectors", body))
            .await
            .unwrap()
            .status(),
        403
    );
    assert_eq!(blob.calls.load(Ordering::SeqCst), before);
    assert_eq!(
        app.clone()
            .oneshot(signed("/DeleteVectors", body))
            .await
            .unwrap()
            .status(),
        200
    );
    assert!(blob.calls.load(Ordering::SeqCst) > before);
    grant(
        &cache,
        BudgetClass::Maintenance,
        2,
        3,
        TenantStatus::Suspended,
        true,
    );
    let before = blob.calls.load(Ordering::SeqCst);
    assert_eq!(
        app.oneshot(signed("/DeleteVectors", body))
            .await
            .unwrap()
            .status(),
        403
    );
    assert_eq!(blob.calls.load(Ordering::SeqCst), before);
}

#[tokio::test]
async fn weighted_admission_credential_concurrency_and_zero_credential_telemetry() {
    struct ManualClock(Arc<AtomicU64>);
    impl AdmissionClock for ManualClock {
        fn now(&self) -> Duration {
            Duration::from_millis(self.0.load(Ordering::SeqCst))
        }
    }

    let metadata = Arc::new(MemoryMetadata::new());
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
    let blob = Arc::new(CountingBlob {
        inner: ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new())),
        calls: AtomicUsize::new(0),
    });
    let engine = Arc::new(Engine::new(metadata, blob));
    let clock_ms = Arc::new(AtomicU64::new(0));
    let cache = Arc::new(
        LocalAdmission::new(
            AdmissionConfig {
                cell: "synthetic_cell".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec!["synthetic".into()],
                tenant_foreground_concurrency: 4,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 2,
                clock_uncertainty: Duration::from_secs(1),
            },
            Arc::new(ManualClock(clock_ms.clone())),
        )
        .unwrap()
        .with_per_credential_concurrency(1)
        .unwrap(),
    );
    let plain_api = Api::new(
        engine,
        catalog,
        ApiConfig {
            region: "us-west-2".into(),
            account_id: "000000000000".into(),
            writer_owner: "api".into(),
        },
    )
    .unwrap();

    let principal = Principal::local("synthetic".into()).unwrap();
    for (operation, body) in [
        (
            "CreateVectorBucket",
            r#"{"vectorBucketName":"synthetic-bucket"}"#,
        ),
        (
            "CreateIndex",
            r#"{"vectorBucketName":"synthetic-bucket","indexName":"synthetic-index","dataType":"float32","dimension":2,"distanceMetric":"euclidean"}"#,
        ),
        (
            "PutVectors",
            r#"{"vectorBucketName":"synthetic-bucket","indexName":"synthetic-index","vectors":[{"key":"one","data":{"float32":[1,2]},"metadata":{"tag":"a"}}]}"#,
        ),
    ] {
        assert_eq!(
            plain_api
                .dispatch(&principal, operation, body.as_bytes())
                .await
                .status,
            200,
            "{operation}"
        );
    }

    let secret_1 = "synthetic-secret-for-local-testing";
    let secret_2 = "second-synthetic-secret-for-testing";
    let verifier = Arc::new(
        SigV4Verifier::new(
            "us-west-2".into(),
            vec![
                LocalCredential {
                    access_key: "SYNTHETICKEY".into(),
                    secret_key: secret_1.into(),
                    tenant: "synthetic".into(),
                },
                LocalCredential {
                    access_key: "SECONDKEY".into(),
                    secret_key: secret_2.into(),
                    tenant: "synthetic".into(),
                },
            ],
        )
        .unwrap(),
    );
    let api = Arc::new(plain_api.with_admission(cache.clone()));
    let app = s3search::http::router(api, verifier);

    // 1. Filtered QueryVectors costs 4 units out of a 4-unit lease, whereas 4 PointReads consume 1 each.
    let get_body =
        r#"{"vectorBucketName":"synthetic-bucket","indexName":"synthetic-index","keys":["one"]}"#;
    let filtered_query = r#"{"vectorBucketName":"synthetic-bucket","indexName":"synthetic-index","queryVector":{"float32":[1,2]},"topK":1,"filter":{"tag":"a"}}"#;
    grant_with_limits(
        &cache,
        BudgetClass::Query,
        4,
        4,
        4,
        1,
        TenantStatus::Active,
        false,
    );
    assert_eq!(
        app.clone()
            .oneshot(signed("/QueryVectors", filtered_query))
            .await
            .unwrap()
            .status(),
        200
    );
    assert_eq!(
        app.clone()
            .oneshot(signed("/GetVectors", get_body))
            .await
            .unwrap()
            .status(),
        429
    );

    clock_ms.fetch_add(1_000, Ordering::SeqCst);
    grant_with_limits(
        &cache,
        BudgetClass::Query,
        4,
        4,
        4,
        2,
        TenantStatus::Active,
        false,
    );
    for idx in 0..4 {
        assert_eq!(
            app.clone()
                .oneshot(signed("/GetVectors", get_body))
                .await
                .unwrap()
                .status(),
            200,
            "unfiltered point read #{idx}"
        );
    }
    assert_eq!(
        app.clone()
            .oneshot(signed("/GetVectors", get_body))
            .await
            .unwrap()
            .status(),
        429
    );

    // 2. 64-vector PutVectors costs 4 Write units and exhausts a 4-unit Write lease.
    let vecs_64: Vec<serde_json::Value> = (0..64)
        .map(|i| serde_json::json!({"key": format!("k-{i}"), "data": {"float32": [1.0, 2.0]}}))
        .collect();
    let put_64 = serde_json::json!({
        "vectorBucketName": "synthetic-bucket",
        "indexName": "synthetic-index",
        "vectors": vecs_64,
    })
    .to_string();
    let put_1 = r#"{"vectorBucketName":"synthetic-bucket","indexName":"synthetic-index","vectors":[{"key":"k-extra","data":{"float32":[1,2]}}]}"#;
    grant_with_limits(
        &cache,
        BudgetClass::Write,
        4,
        4,
        4,
        3,
        TenantStatus::Active,
        false,
    );
    assert_eq!(
        app.clone()
            .oneshot(signed("/PutVectors", &put_64))
            .await
            .unwrap()
            .status(),
        200
    );
    assert_eq!(
        app.clone()
            .oneshot(signed("/PutVectors", put_1))
            .await
            .unwrap()
            .status(),
        429
    );

    // 3. Per-credential concurrency=1 isolates SECONDKEY and Maintenance from SYNTHETICKEY, and drop releases it.
    grant_with_limits(
        &cache,
        BudgetClass::Query,
        16,
        16,
        4,
        4,
        TenantStatus::Active,
        false,
    );
    grant_with_limits(
        &cache,
        BudgetClass::Maintenance,
        4,
        16,
        1,
        4,
        TenantStatus::Active,
        false,
    );
    clock_ms.fetch_add(1_000, Ordering::SeqCst);
    let held_permit = cache
        .admit("synthetic", Some("SYNTHETICKEY"), BudgetClass::Query, 1)
        .unwrap();
    let blocked_resp = app
        .clone()
        .oneshot(signed("/GetVectors", get_body))
        .await
        .unwrap();
    assert_eq!(blocked_resp.status(), 429);
    let blocked_bytes = axum::body::to_bytes(blocked_resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let blocked_text = String::from_utf8(blocked_bytes.to_vec()).unwrap();
    assert!(
        blocked_text.contains("Credential concurrency exhausted"),
        "expected credential concurrency rejection message: {blocked_text}"
    );
    assert_eq!(
        app.clone()
            .oneshot(signed_with_key(
                "/GetVectors",
                get_body,
                "SECONDKEY",
                secret_2
            ))
            .await
            .unwrap()
            .status(),
        200
    );
    let del_body = r#"{"vectorBucketName":"synthetic-bucket","indexName":"synthetic-index","keys":["k-extra"]}"#;
    assert_eq!(
        app.clone()
            .oneshot(signed("/DeleteVectors", del_body))
            .await
            .unwrap()
            .status(),
        200
    );
    drop(held_permit);
    assert_eq!(
        app.clone()
            .oneshot(signed("/GetVectors", get_body))
            .await
            .unwrap()
            .status(),
        200
    );
}
