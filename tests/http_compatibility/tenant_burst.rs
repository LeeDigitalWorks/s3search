use super::*;
use s3search::{
    api::resolver::{
        CachedTenantResolver, FileTenantResolver, LookupResult, TenantContext, TenantResolver,
    },
    auth::CredentialBinding,
    crypto::{EnvelopeCodec, LocalKeyManager, SecretKey},
    engine::Principal,
};
use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};

const TENANTS: usize = 25;
const QUERY: &str = r#"{"vectorBucketName":"same-bucket","indexName":"same-index","topK":1,"queryVector":{"float32":[0,0]}}"#;

struct Directory {
    files: FileTenantResolver,
    tenants: BTreeMap<String, Arc<TenantContext>>,
}
#[async_trait::async_trait]
impl TenantResolver for Directory {
    async fn credential(&self, id: &str) -> LookupResult<Option<Arc<CredentialBinding>>> {
        tokio::time::sleep(Duration::from_millis(5)).await;
        self.files.credential(id).await
    }
    async fn serving_context(&self, id: &str) -> LookupResult<Option<Arc<TenantContext>>> {
        tokio::time::sleep(Duration::from_millis(5)).await;
        Ok(self.tenants.get(id).cloned())
    }
}
struct Fixture {
    verifier: Arc<SigV4Verifier>,
    directory: Arc<Directory>,
    _dir: tempfile::TempDir,
}
impl Fixture {
    async fn new(capacity_bytes: u64) -> Self {
        Self::with_tenants(capacity_bytes, TENANTS).await
    }
    async fn with_tenants(capacity_bytes: u64, tenant_count: usize) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let mut tenants = BTreeMap::new();
        let mut verifier_api = None;
        let mut credentials = Vec::new();
        let io_budget = s3search::storage::ImmutableIoBudget::default();
        let mut cache: Option<Arc<ObjectStoreBlob>> = None;
        for i in 0..tenant_count {
            let tenant = format!("tenant_{i}");
            credentials.push(LocalCredential {
                access_key: format!("key_{i}"),
                secret_key: "synthetic-secret-for-local-testing".into(),
                tenant: tenant.clone(),
            });
            // Each independent backend represents one tenant's physical object bucket.
            let backend = Arc::new(object_store::memory::InMemory::new());
            let codec = Arc::new(EnvelopeCodec::new(Arc::new(
                LocalKeyManager::new(tenant.clone(), "v1".into(), SecretKey::new([i as u8; 32]))
                    .unwrap(),
            )));
            let mut store = ObjectStoreBlob::new(backend.clone())
                .with_encryption(codec.clone())
                .with_shared_io_budget(&io_budget);
            if let Some(first) = cache.as_ref() {
                store = store.with_shared_checkpoint_disk_cache(first).unwrap();
            } else {
                store = store
                    .with_checkpoint_disk_cache_limits(
                        dir.path(),
                        s3v_objstore::CheckpointDiskCacheLimits {
                            capacity_bytes,
                            minimum_available_bytes: 0,
                        },
                    )
                    .unwrap();
            }
            let blobs = Arc::new(store);
            cache.get_or_insert_with(|| blobs.clone());
            let metadata = Arc::new(
                s3search::metadata::object::ObjectMetadata::new(
                    backend.clone(),
                    "burst",
                    Some(codec.clone()),
                )
                .unwrap(),
            );
            let catalog = Arc::new(
                s3search::catalog::ObjectCatalog::new(
                    backend,
                    "burst",
                    Some(codec),
                    metadata.clone(),
                )
                .unwrap(),
            );
            let engine = Arc::new(
                Engine::new(metadata.clone(), blobs)
                    .with_uncached_centroid_reads(1, 4)
                    .with_vector_only_checkpoints(true),
            );
            let api = Arc::new(
                Api::new(
                    engine.clone(),
                    catalog.clone(),
                    ApiConfig {
                        region: "us-west-2".into(),
                        account_id: "000000000000".into(),
                        writer_owner: "api".into(),
                    },
                )
                .unwrap(),
            );
            let principal = Principal::local(tenant.clone()).unwrap();
            let put=serde_json::json!({"vectorBucketName":"same-bucket","indexName":"same-index","vectors":[{"key":tenant,"data":{"float32":[0,0]}}]}).to_string();
            for (op, body) in [
                (
                    "CreateVectorBucket",
                    r#"{"vectorBucketName":"same-bucket"}"#,
                ),
                (
                    "CreateIndex",
                    r#"{"vectorBucketName":"same-bucket","indexName":"same-index","dimension":2,"dataType":"float32","distanceMetric":"euclidean"}"#,
                ),
                ("PutVectors", &put),
            ] {
                let r = api.dispatch(&principal, op, body.as_bytes()).await;
                assert_eq!(r.status, 200, "{op}: {}", r.body);
            }
            let id = catalog
                .get_index(&tenant, "same-bucket", "same-index")
                .await
                .unwrap()
                .id;
            let w = engine.claim_writer(&principal, &id, "api").await.unwrap();
            let generation = metadata
                .snapshot(&id)
                .await
                .unwrap()
                .manifest
                .map_or(0, |m| m.generation);
            engine
                .checkpoint(&principal, &id, &w, generation)
                .await
                .unwrap();
            verifier_api.get_or_insert_with(|| api.clone());
            tenants.insert(tenant.clone(), Arc::new(TenantContext::new(tenant, api)));
        }
        let verifier = Arc::new(SigV4Verifier::new("us-west-2".into(), credentials).unwrap());
        let files = FileTenantResolver::new(verifier.clone(), verifier_api.unwrap());
        let _ = cache;
        Self {
            verifier,
            directory: Arc::new(Directory { files, tenants }),
            _dir: dir,
        }
    }
    fn router(&self, pending: usize) -> (axum::Router, Arc<CachedTenantResolver>) {
        self.router_with_limits(4, pending, 8, 8)
    }
    fn router_with_limits(
        &self,
        directory: usize,
        pending: usize,
        cold: usize,
        waiting: usize,
    ) -> (axum::Router, Arc<CachedTenantResolver>) {
        let cache = Arc::new(
            CachedTenantResolver::new(
                self.directory.clone(),
                directory,
                pending,
                1024 * 1024,
                Duration::from_secs(30),
                Duration::from_secs(1),
            )
            .unwrap(),
        );
        (
            s3search::http::router_with_admission_limits(
                Arc::new(Default::default()),
                self.verifier.clone(),
                cache.clone(),
                cold,
                waiting,
            )
            .unwrap(),
            cache,
        )
    }
}
async fn read(app: axum::Router, i: usize) -> (u16, u64) {
    let req = signed_as(&format!("key_{i}"), "/QueryVectors", QUERY);
    let start = Instant::now();
    let r = app.oneshot(req).await.unwrap();
    let status = r.status().as_u16();
    if i == 0
        && let Some(reason) = r
            .extensions()
            .get::<s3search::http::HttpCapacityRejection>()
    {
        eprintln!("warm HTTP admission rejection {reason:?}");
    }
    let body = to_bytes(r.into_body(), 4096).await.unwrap();
    let micros = start.elapsed().as_micros() as u64;
    if status == 200 {
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["vectors"][0]["key"], format!("tenant_{i}"));
    } else {
        assert!([429, 503].contains(&status), "{status}: {body:?}");
        if i == 0 {
            eprintln!(
                "warm query returned {status}: {}",
                String::from_utf8_lossy(&body)
            );
        }
    }
    (status, micros)
}
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn signed_resolver_coalesces_and_selects_each_tenants_store() {
    let fixture = Fixture::new(256 * 1024 * 1024).await;
    let (app, cache) = fixture.router(8);
    let responses = futures::future::join_all((0..8).map(|_| read(app.clone(), 1))).await;
    assert!(responses.iter().all(|r| r.0 == 200), "{responses:?}");
    assert_eq!(cache.stats().loads, 2);
    assert!(cache.stats().joined > 0);
    assert_eq!(read(app, 2).await.0, 200);
}
#[tokio::test]
async fn warm_query_runs_while_cold_contexts_are_blocked() {
    use tokio::sync::Semaphore;

    struct GatedDirectory {
        source: Arc<Directory>,
        waiting: Semaphore,
        release: Semaphore,
    }
    #[async_trait::async_trait]
    impl TenantResolver for GatedDirectory {
        async fn credential(&self, id: &str) -> LookupResult<Option<Arc<CredentialBinding>>> {
            self.source.files.credential(id).await
        }
        async fn serving_context(&self, id: &str) -> LookupResult<Option<Arc<TenantContext>>> {
            if id != "tenant_0" {
                self.waiting.add_permits(1);
                self.release.acquire().await.unwrap().forget();
            }
            Ok(self.source.tenants.get(id).cloned())
        }
    }

    let fixture = Fixture::new(256 * 1024 * 1024).await;
    let source = Arc::new(GatedDirectory {
        source: fixture.directory,
        waiting: Semaphore::new(0),
        release: Semaphore::new(0),
    });
    let cache = Arc::new(
        CachedTenantResolver::new(
            source.clone(),
            8,
            12,
            1024 * 1024,
            Duration::from_secs(60),
            Duration::from_secs(30),
        )
        .unwrap(),
    );
    let app = s3search::http::router_with_resolver(
        Arc::new(Default::default()),
        fixture.verifier,
        cache.clone(),
    );
    assert_eq!(read(app.clone(), 0).await.0, 200);
    // Every blocked request has a warm credential but a cold context.
    let mut tasks = Vec::new();
    for i in 1..=8 {
        assert!(
            cache
                .credential(&format!("key_{i}"))
                .await
                .unwrap()
                .is_some()
        );
    }
    for i in 1..=8 {
        tasks.push(tokio::spawn(read(app.clone(), i)));
    }
    tokio::time::timeout(Duration::from_secs(5), source.waiting.acquire_many(8))
        .await
        .unwrap()
        .unwrap()
        .forget();
    let loads = cache.stats().loads;
    assert_eq!(read(app.clone(), 9).await.0, 429);
    assert_eq!(read(app.clone(), 1).await.0, 429);
    assert_eq!(read(app.clone(), 0).await.0, 200);
    assert_eq!(cache.stats().loads, loads);
    source.release.add_permits(9);
    for task in tasks {
        assert_eq!(task.await.unwrap().0, 200);
    }
    assert_eq!(read(app, 9).await.0, 200);
}

#[tokio::test]
async fn signed_resolver_fails_closed_before_dispatch() {
    struct FaultyDirectory {
        directory: Arc<Directory>,
        contexts: AtomicU64,
    }
    #[async_trait::async_trait]
    impl TenantResolver for FaultyDirectory {
        async fn credential(&self, id: &str) -> LookupResult<Option<Arc<CredentialBinding>>> {
            if id == "key_2" {
                return Err(s3search::api::resolver::LookupError::Unavailable);
            }
            self.directory.files.credential(id).await
        }
        async fn serving_context(&self, _: &str) -> LookupResult<Option<Arc<TenantContext>>> {
            self.contexts.fetch_add(1, Ordering::Relaxed);
            Ok(self.directory.tenants.get("tenant_1").cloned())
        }
    }
    let fixture = Fixture::new(256 * 1024 * 1024).await;
    let source = Arc::new(FaultyDirectory {
        directory: fixture.directory,
        contexts: AtomicU64::new(0),
    });
    let app = s3search::http::router_with_resolver(
        Arc::new(Default::default()),
        fixture.verifier,
        source.clone(),
    );
    for (id, expected) in [("key_2", 503), ("unknown", 403), ("key_0", 403)] {
        let response = app
            .clone()
            .oneshot(signed_as(id, "/QueryVectors", QUERY))
            .await
            .unwrap();
        assert_eq!(response.status().as_u16(), expected);
    }
    assert_eq!(source.contexts.load(Ordering::Relaxed), 1);
}
