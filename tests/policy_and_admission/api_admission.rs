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
        atomic::{AtomicUsize, Ordering},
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
fn grant(
    cache: &LocalAdmission,
    class: BudgetClass,
    units: u64,
    revision: u64,
    status: TenantStatus,
    revoked: bool,
) {
    let attempt = cache.begin_refresh("synthetic", class).unwrap();
    let mut limits = Limits::development();
    limits.max_concurrency = 1;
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
        concurrency: 1,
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
fn mac(key: &[u8], input: &str) -> Vec<u8> {
    let mut mac = Hmac::<Sha256>::new_from_slice(key).unwrap();
    mac.update(input.as_bytes());
    mac.finalize().into_bytes().to_vec()
}
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}
fn signed(path: &str, body: &str) -> Request<Body> {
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
    let day = mac(b"AWS4synthetic-secret-for-local-testing", &date);
    let region = mac(&day, "us-west-2");
    let service = mac(&region, "s3vectors");
    let key = mac(&service, "aws4_request");
    Request::builder().method("POST").uri(path).header("host", "localhost").header("content-type", "application/json").header("x-amz-date", timestamp)
        .header("authorization", format!("AWS4-HMAC-SHA256 Credential=SYNTHETICKEY/{scope}, SignedHeaders=content-type;host;x-amz-date, Signature={}", hex(&mac(&key, &string))))
        .body(Body::from(body.to_owned())).unwrap()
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
