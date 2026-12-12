use super::*;
use s3search::{
    api::resolver::{
        CachedTenantResolver, LookupError, LookupResult, TenantContext, TenantResolver,
    },
    auth::CredentialBinding,
};
use std::{
    sync::{RwLock, atomic::AtomicBool},
    time::Duration,
};

struct Authority {
    binding: RwLock<Option<Arc<CredentialBinding>>>,
    context: RwLock<Arc<TenantContext>>,
    offline: AtomicBool,
}
#[async_trait::async_trait]
impl TenantResolver for Authority {
    async fn credential(&self, _: &str) -> LookupResult<Option<Arc<CredentialBinding>>> {
        if self.offline.load(Ordering::Relaxed) {
            return Err(LookupError::Unavailable);
        }
        Ok(self.binding.read().unwrap().clone())
    }
    async fn serving_context(&self, _: &str) -> LookupResult<Option<Arc<TenantContext>>> {
        if self.offline.load(Ordering::Relaxed) {
            return Err(LookupError::Unavailable);
        }
        Ok(Some(self.context.read().unwrap().clone()))
    }
}

fn setup() -> (axum::Router, Arc<Authority>, Arc<CachedTenantResolver>) {
    let (api, verifier, _) = fixture();
    let binding = CredentialBinding::try_from(LocalCredential {
        access_key: "SYNTHETICKEY".into(),
        secret_key: "synthetic-secret-for-local-testing".into(),
        tenant: "synthetic".into(),
    })
    .unwrap();
    let directory = Arc::new(Authority {
        binding: RwLock::new(Some(Arc::new(binding))),
        context: RwLock::new(Arc::new(TenantContext::new(
            "synthetic".into(),
            api.clone(),
        ))),
        offline: AtomicBool::new(false),
    });
    let resolver = Arc::new(
        CachedTenantResolver::new(
            directory.clone(),
            2,
            2,
            8192,
            Duration::from_secs(30),
            Duration::from_secs(1),
        )
        .unwrap(),
    );
    (
        s3search::http::router_with_resolver(api.metrics(), verifier, resolver.clone()),
        directory,
        resolver,
    )
}

async fn list(app: &axum::Router) -> (u16, serde_json::Value) {
    let response = app
        .clone()
        .oneshot(signed("/ListVectorBuckets", "{}"))
        .await
        .unwrap();
    let status = response.status().as_u16();
    let bytes = to_bytes(response.into_body(), 4096).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap())
}

#[tokio::test(start_paused = true)]
async fn signed_use_refreshes_placement_and_removes_revoked_key() {
    let (app, directory, cache) = setup();
    let created = app
        .clone()
        .oneshot(signed(
            "/CreateVectorBucket",
            r#"{"vectorBucketName":"old-store"}"#,
        ))
        .await
        .unwrap();
    assert_eq!(created.status(), 200);
    assert_eq!(
        list(&app).await.1["vectorBuckets"][0]["vectorBucketName"],
        "old-store"
    );
    let (new_api, _, _) = fixture();
    *directory.context.write().unwrap() = Arc::new(TenantContext::new("synthetic".into(), new_api));
    tokio::time::advance(Duration::from_secs(26)).await;
    // Bad signatures cannot keep either entry alive.
    let mut invalid = signed("/ListVectorBuckets", "{}");
    *invalid.body_mut() = Body::from("{ }");
    assert_eq!(app.clone().oneshot(invalid).await.unwrap().status(), 403);
    tokio::task::yield_now().await;
    assert_eq!(cache.stats().loads, 2);
    // Continue signed traffic through the refresh. The next reads use the new store.
    for _ in 0..4 {
        assert_eq!(list(&app).await.0, 200);
        tokio::task::yield_now().await;
    }
    assert_eq!(list(&app).await.1["vectorBuckets"], serde_json::json!([]));
    assert_eq!(cache.stats().refresh_completed, 2);
    assert_eq!(cache.stats().min_refresh_lead, Some(Duration::from_secs(4)));
    *directory.binding.write().unwrap() = None;
    tokio::time::advance(Duration::from_secs(26)).await;
    assert_eq!(list(&app).await.0, 200);
    tokio::task::yield_now().await;
    assert_eq!(list(&app).await.0, 403);
    assert_eq!(cache.stats().refresh_late, 0);
}

#[tokio::test(start_paused = true)]
async fn refresh_outage_never_extends_the_original_deadline() {
    let (app, directory, cache) = setup();
    assert_eq!(list(&app).await.0, 200);
    directory.offline.store(true, Ordering::Relaxed);
    tokio::time::advance(Duration::from_secs(26)).await;
    for _ in 0..8 {
        assert_eq!(list(&app).await.0, 200);
        tokio::task::yield_now().await;
    }
    assert_eq!(cache.stats().refresh_failed, 2);
    assert_eq!(cache.stats().refresh_completed, 0);
    tokio::time::advance(Duration::from_secs(4)).await;
    assert_eq!(list(&app).await.0, 503);
    directory.offline.store(false, Ordering::Relaxed);
    assert_eq!(list(&app).await.0, 200);
}

#[tokio::test(start_paused = true)]
async fn cold_work_lends_the_reserved_slot_and_refresh_gets_it_back() {
    use tokio::sync::Semaphore;
    // Hold both cold calls, then release only the borrower of the reserved slot.
    struct Gated {
        source: Arc<Authority>,
        entered: Semaphore,
        regular_release: Semaphore,
        borrower_release: Semaphore,
        refresh_release: Semaphore,
        refreshing: AtomicBool,
    }
    #[async_trait::async_trait]
    impl TenantResolver for Gated {
        async fn credential(&self, key: &str) -> LookupResult<Option<Arc<CredentialBinding>>> {
            let gate = match key {
                "first" => Some(&self.regular_release),
                "second" => Some(&self.borrower_release),
                "SYNTHETICKEY" if self.refreshing.load(Ordering::Relaxed) => {
                    Some(&self.refresh_release)
                }
                _ => None,
            };
            if let Some(gate) = gate {
                self.entered.add_permits(1);
                gate.acquire().await.unwrap().forget();
            }
            if key == "SYNTHETICKEY" {
                self.source.credential(key).await
            } else {
                Ok(None)
            }
        }
        async fn serving_context(&self, tenant: &str) -> LookupResult<Option<Arc<TenantContext>>> {
            self.source.serving_context(tenant).await
        }
    }

    let (_, source, _) = setup();
    let gates = Arc::new(Gated {
        source,
        entered: Semaphore::new(0),
        regular_release: Semaphore::new(0),
        borrower_release: Semaphore::new(0),
        refresh_release: Semaphore::new(0),
        refreshing: AtomicBool::new(false),
    });
    let cache = Arc::new(
        CachedTenantResolver::new(
            gates.clone(),
            2,
            0,
            8192,
            Duration::from_secs(30),
            Duration::from_secs(10),
        )
        .unwrap(),
    );
    cache.credential("SYNTHETICKEY").await.unwrap().unwrap();
    tokio::time::advance(Duration::from_secs(26)).await;
    let block = |key: &'static str| {
        let cache = cache.clone();
        tokio::spawn(async move { cache.credential(key).await })
    };
    let first = block("first");
    gates.entered.acquire().await.unwrap().forget();
    let second = block("second");
    gates.entered.acquire().await.unwrap().forget();
    gates.refreshing.store(true, Ordering::Relaxed);
    for _ in 0..8 {
        cache.authenticated_use("SYNTHETICKEY", "synthetic");
    }
    tokio::task::yield_now().await;
    assert_eq!(cache.stats().loads, 3);
    gates.borrower_release.add_permits(1);
    second.await.unwrap().unwrap();
    gates.entered.acquire().await.unwrap().forget();
    assert_eq!(cache.stats().loads, 4);
    tokio::time::advance(Duration::from_secs(4)).await;
    // Past the old expiry, the next reader joins the refresh and cannot get the old value.
    let mut waiting = Box::pin(cache.credential("SYNTHETICKEY"));
    assert!(futures::poll!(&mut waiting).is_pending());
    gates.refresh_release.add_permits(1);
    waiting.await.unwrap().unwrap();
    assert_eq!(cache.stats().refresh_completed, 1);
    assert_eq!(cache.stats().refresh_late, 1);
    gates.regular_release.add_permits(1);
    first.await.unwrap().unwrap();
}

#[tokio::test(start_paused = true)]
async fn same_length_secret_rotation_evicts_cached_credential_and_rejects_old_secret() {
    use hmac::{Hmac, KeyInit, Mac};
    use sha2::{Digest, Sha256};

    let (api, verifier, _) = fixture();
    let old_secret = "synthetic-secret-for-local-testing";
    let new_secret = "synthetic-secret-for-local-testin2";
    assert_eq!(old_secret.len(), new_secret.len());
    let directory = Arc::new(Authority {
        binding: RwLock::new(Some(Arc::new(
            CredentialBinding::try_from(LocalCredential {
                access_key: "SYNTHETICKEY".into(),
                secret_key: old_secret.into(),
                tenant: "synthetic".into(),
            })
            .unwrap(),
        ))),
        context: RwLock::new(Arc::new(TenantContext::new(
            "synthetic".into(),
            api.clone(),
        ))),
        offline: AtomicBool::new(false),
    });
    let evicted = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let hook_evicted = evicted.clone();
    let resolver = Arc::new(
        CachedTenantResolver::new(
            directory.clone(),
            2,
            2,
            8192,
            Duration::from_secs(30),
            Duration::from_secs(1),
        )
        .unwrap()
        .with_eviction_hook(Arc::new(move |tenant| {
            hook_evicted.lock().unwrap().push(tenant.to_owned());
        })),
    );
    let app = s3search::http::router_with_resolver(api.metrics(), verifier, resolver);

    assert_eq!(list(&app).await.0, 200);
    *directory.binding.write().unwrap() = Some(Arc::new(
        CredentialBinding::try_from(LocalCredential {
            access_key: "SYNTHETICKEY".into(),
            secret_key: new_secret.into(),
            tenant: "synthetic".into(),
        })
        .unwrap(),
    ));
    tokio::time::advance(Duration::from_secs(26)).await;
    assert_eq!(list(&app).await.0, 200);
    for _ in 0..10 {
        tokio::task::yield_now().await;
    }
    assert!(evicted.lock().unwrap().contains(&"synthetic".to_owned()));
    assert_eq!(list(&app).await.0, 403);

    // Request signed with the rotated same-length secret succeeds.
    let now = time::OffsetDateTime::now_utc();
    let date = format!("{:04}{:02}{:02}", now.year(), now.month() as u8, now.day());
    let timestamp = format!(
        "{date}T{:02}{:02}{:02}Z",
        now.hour(),
        now.minute(),
        now.second()
    );
    let scope = format!("{date}/us-west-2/s3vectors/aws4_request");
    let mac = |key: &[u8], data: &str| -> Vec<u8> {
        let mut m = Hmac::<Sha256>::new_from_slice(key).unwrap();
        m.update(data.as_bytes());
        m.finalize().into_bytes().to_vec()
    };
    let hex = |bytes: &[u8]| -> String { bytes.iter().map(|b| format!("{b:02x}")).collect() };
    let canonical = format!(
        "POST\n/ListVectorBuckets\n\ncontent-type:application/json\nhost:localhost\nx-amz-date:{timestamp}\n\ncontent-type;host;x-amz-date\n{}",
        hex(&Sha256::digest(b"{}"))
    );
    let to_sign = format!(
        "AWS4-HMAC-SHA256\n{timestamp}\n{scope}\n{}",
        hex(&Sha256::digest(canonical.as_bytes()))
    );
    let k_date = mac(format!("AWS4{new_secret}").as_bytes(), &date);
    let k_region = mac(&k_date, "us-west-2");
    let k_service = mac(&k_region, "s3vectors");
    let k_signing = mac(&k_service, "aws4_request");
    let req = Request::builder()
        .method("POST")
        .uri("/ListVectorBuckets")
        .header("host", "localhost")
        .header("content-type", "application/json")
        .header("x-amz-date", timestamp)
        .header(
            "authorization",
            format!(
                "AWS4-HMAC-SHA256 Credential=SYNTHETICKEY/{scope}, SignedHeaders=content-type;host;x-amz-date, Signature={}",
                hex(&mac(&k_signing, &to_sign))
            ),
        )
        .body(Body::from("{}"))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), 200);
}
