//! External-crate acceptance tests exercising `s3search`'s public composable
//! runtime seams (`RuntimeBuilder`, `RuntimeHooks`, `BucketStoreOpener`,
//! `TenantResolver`, `TenantRoster`, `KeyManager`, `TenantKeyProvider`, and
//! `PlacementSource`) over real TCP loopback HTTP listeners.

use aes_gcm::{
    Aes256Gcm, KeyInit, Nonce,
    aead::{Aead, Payload},
};
use async_trait::async_trait;
use hmac::{Hmac, Mac};
use object_store::memory::InMemory;
use reqwest::Client;
use s3search::{
    BucketOpenRequest, BucketStoreOpener, Error, KeyManager, LookupError, LookupResult,
    PlacementAssignment, PlacementSnapshot, PlacementSource, PlacementUpdate, Result,
    RouteAuthority, RuntimeBuilder, RuntimeHooks, TenantChangeHook, TenantContext,
    TenantDirectoryCursor, TenantDirectoryPage, TenantKeyProvider, TenantResolver, TenantRoster,
    api::Api,
    auth::{CredentialBinding, LocalCredential},
    crypto::{DataKey, KeyContext, SecretKey, WrappedKey},
    model::IndexId,
    policy::TenantStatus,
    run_native_api_with_hooks,
    storage::ObjectStoreBlob,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap},
    net::SocketAddr,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};
use tempfile::NamedTempFile;
use tokio::sync::{Notify, oneshot, watch};

const REGION: &str = "us-west-2";
const TEST_SECRET: &str = "synthetic-secret-for-local-testing";
const ACTIVE_ACCESS_KEY: &str = "SYNTHETICHOOKKEY0001";
const SUSPENDED_ACCESS_KEY: &str = "SYNTHETICSUSPKEY0002";
const ACTIVE_TENANT: &str = "tenant-hook";
const SUSPENDED_TENANT: &str = "tenant-susp";

struct CustomBucketOpener {
    stores: Mutex<HashMap<String, Arc<InMemory>>>,
    opened: Mutex<Vec<BucketOpenRequest>>,
}

impl CustomBucketOpener {
    fn new() -> Self {
        Self {
            stores: Mutex::new(HashMap::new()),
            opened: Mutex::new(Vec::new()),
        }
    }

    fn opened_buckets(&self) -> Vec<String> {
        self.opened
            .lock()
            .unwrap()
            .iter()
            .map(|req| req.bucket.clone())
            .collect()
    }
}

#[async_trait]
impl BucketStoreOpener for CustomBucketOpener {
    async fn open(&self, request: BucketOpenRequest) -> Result<ObjectStoreBlob> {
        self.opened.lock().unwrap().push(request.clone());
        let store = self
            .stores
            .lock()
            .unwrap()
            .entry(request.bucket)
            .or_insert_with(|| Arc::new(InMemory::new()))
            .clone();
        Ok(ObjectStoreBlob::new(store).with_conditional_blobs())
    }
}

struct CustomKeyProvider {
    kek: [u8; 32],
    generated: AtomicUsize,
    unwrapped: AtomicUsize,
    manager_calls: AtomicUsize,
    eviction_hook: Mutex<Option<TenantChangeHook>>,
}

impl CustomKeyProvider {
    fn new(seed: u8) -> Self {
        Self {
            kek: [seed; 32],
            generated: AtomicUsize::new(0),
            unwrapped: AtomicUsize::new(0),
            manager_calls: AtomicUsize::new(0),
            eviction_hook: Mutex::new(None),
        }
    }

    fn aad(context: &KeyContext) -> Vec<u8> {
        format!(
            "hook-v1:{}:{}:{}",
            context.index.tenant, context.index.index, context.object_key
        )
        .into_bytes()
    }

    fn cipher(&self) -> Aes256Gcm {
        Aes256Gcm::new_from_slice(&self.kek).expect("32-byte KEK")
    }
}

#[async_trait]
impl KeyManager for CustomKeyProvider {
    async fn generate_data_key(&self, context: &KeyContext) -> Result<DataKey> {
        self.generated.fetch_add(1, Ordering::SeqCst);
        let mut dek = [0u8; 32];
        getrandom::fill(&mut dek).unwrap();
        let mut nonce_bytes = [0u8; 12];
        getrandom::fill(&mut nonce_bytes).unwrap();
        let aad = Self::aad(context);
        let ciphertext = self
            .cipher()
            .encrypt(
                &Nonce::from(nonce_bytes),
                Payload {
                    msg: &dek,
                    aad: &aad,
                },
            )
            .map_err(|_| Error::Dependency("hook key wrap failed".into()))?;
        let mut wrapped = Vec::with_capacity(12 + ciphertext.len());
        wrapped.extend_from_slice(&nonce_bytes);
        wrapped.extend_from_slice(&ciphertext);
        Ok(DataKey {
            plaintext: SecretKey::new(dek),
            wrapped: WrappedKey {
                key_id: "hook-kek-v1".into(),
                bytes: wrapped,
            },
        })
    }

    async fn unwrap_data_key(
        &self,
        context: &KeyContext,
        wrapped: &WrappedKey,
    ) -> Result<SecretKey> {
        self.unwrapped.fetch_add(1, Ordering::SeqCst);
        if wrapped.key_id != "hook-kek-v1" || wrapped.bytes.len() <= 12 {
            return Err(Error::Unauthorized);
        }
        let (nonce_bytes, ciphertext) = wrapped.bytes.split_at(12);
        let nonce_arr: [u8; 12] = nonce_bytes
            .try_into()
            .map_err(|_| Error::Corrupt("truncated nonce".into()))?;
        let aad = Self::aad(context);
        let plaintext = self
            .cipher()
            .decrypt(
                &Nonce::from(nonce_arr),
                Payload {
                    msg: ciphertext,
                    aad: &aad,
                },
            )
            .map_err(|_| Error::Unauthorized)?;
        let dek: [u8; 32] = plaintext
            .try_into()
            .map_err(|_| Error::Corrupt("invalid unwrapped DEK length".into()))?;
        Ok(SecretKey::new(dek))
    }
}

#[async_trait]
impl TenantKeyProvider for CustomKeyProvider {
    async fn manager(&self, _tenant: &str) -> Result<Arc<dyn KeyManager>> {
        self.manager_calls.fetch_add(1, Ordering::SeqCst);
        Ok(Arc::new(CustomKeyProvider {
            kek: self.kek,
            generated: AtomicUsize::new(0),
            unwrapped: AtomicUsize::new(0),
            manager_calls: AtomicUsize::new(0),
            eviction_hook: Mutex::new(None),
        }))
    }

    fn set_eviction_hook(&self, hook: TenantChangeHook) {
        *self.eviction_hook.lock().unwrap() = Some(hook);
    }
}

struct CustomRoster {
    tenants: Vec<String>,
    list_calls: AtomicUsize,
}

impl CustomRoster {
    fn new(tenants: Vec<String>) -> Self {
        Self {
            tenants,
            list_calls: AtomicUsize::new(0),
        }
    }
}

#[async_trait]
impl TenantRoster for CustomRoster {
    async fn list_tenants(
        &self,
        after: Option<&TenantDirectoryCursor>,
        _limit: usize,
    ) -> LookupResult<TenantDirectoryPage> {
        self.list_calls.fetch_add(1, Ordering::SeqCst);
        if after.is_none() {
            Ok(TenantDirectoryPage {
                tenants: self.tenants.clone(),
                next: Some(TenantDirectoryCursor::from_opaque("page-2")),
            })
        } else {
            Ok(TenantDirectoryPage {
                tenants: Vec::new(),
                next: None,
            })
        }
    }
}

struct CustomResolver {
    api: OnceLock<Arc<Api>>,
    credential_calls: AtomicUsize,
    context_calls: AtomicUsize,
    auth_use_calls: AtomicUsize,
}

impl CustomResolver {
    fn new() -> Self {
        Self {
            api: OnceLock::new(),
            credential_calls: AtomicUsize::new(0),
            context_calls: AtomicUsize::new(0),
            auth_use_calls: AtomicUsize::new(0),
        }
    }

    fn bind_api(&self, api: Arc<Api>) {
        let _ = self.api.set(api);
    }
}

#[async_trait]
impl TenantResolver for CustomResolver {
    fn authenticated_use(&self, _access_key: &str, _tenant: &str) {
        self.auth_use_calls.fetch_add(1, Ordering::SeqCst);
    }

    async fn credential(&self, key: &str) -> LookupResult<Option<Arc<CredentialBinding>>> {
        self.credential_calls.fetch_add(1, Ordering::SeqCst);
        let tenant = match key {
            ACTIVE_ACCESS_KEY => ACTIVE_TENANT,
            SUSPENDED_ACCESS_KEY => SUSPENDED_TENANT,
            _ => return Ok(None),
        };
        let binding = CredentialBinding::try_from(LocalCredential {
            access_key: key.into(),
            secret_key: TEST_SECRET.into(),
            tenant: tenant.into(),
        })
        .map_err(|_| LookupError::Unavailable)?;
        Ok(Some(Arc::new(binding)))
    }

    async fn serving_context(&self, tenant: &str) -> LookupResult<Option<Arc<TenantContext>>> {
        self.context_calls.fetch_add(1, Ordering::SeqCst);
        match tenant {
            ACTIVE_TENANT => {
                let api = self.api.get().ok_or(LookupError::Unavailable)?;
                Ok(Some(Arc::new(TenantContext::new(
                    tenant.into(),
                    api.clone(),
                ))))
            }
            SUSPENDED_TENANT => Err(LookupError::Denied(TenantStatus::Suspended)),
            _ => Ok(None),
        }
    }
}

struct CustomPlacementSource {
    snapshot_calls: AtomicUsize,
    next_calls: AtomicUsize,
    notify: Notify,
    processed: Notify,
    queued: Mutex<Option<PlacementUpdate>>,
    closed: AtomicBool,
}

impl CustomPlacementSource {
    fn new() -> Self {
        Self {
            snapshot_calls: AtomicUsize::new(0),
            next_calls: AtomicUsize::new(0),
            notify: Notify::new(),
            processed: Notify::new(),
            queued: Mutex::new(None),
            closed: AtomicBool::new(false),
        }
    }

    async fn push_update_and_wait(&self, update: PlacementUpdate) {
        let notified = self.processed.notified();
        *self.queued.lock().unwrap() = Some(update);
        self.notify.notify_one();
        tokio::time::timeout(Duration::from_secs(5), notified)
            .await
            .expect("placement watcher did not advance to next_update");
    }

    fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
        self.notify.notify_waiters();
    }
}

#[async_trait]
impl PlacementSource for CustomPlacementSource {
    async fn snapshot(&self) -> Result<PlacementUpdate> {
        self.snapshot_calls.fetch_add(1, Ordering::SeqCst);
        Ok(PlacementUpdate::Snapshot(PlacementSnapshot {
            revision: 1,
            assignments: vec![PlacementAssignment {
                id: IndexId {
                    tenant: ACTIVE_TENANT.into(),
                    index: "bootstrap-index".into(),
                },
                owner: "hook-writer-1".into(),
                endpoint: "http://127.0.0.1:1".into(),
                paused: false,
                authority: RouteAuthority::LeaseEpoch(1),
            }],
            finish_groups: None,
        }))
    }

    async fn next_update(&self) -> Result<Option<PlacementUpdate>> {
        if self.next_calls.fetch_add(1, Ordering::SeqCst) > 0 {
            self.processed.notify_waiters();
        }
        loop {
            if let Some(update) = self.queued.lock().unwrap().take() {
                return Ok(Some(update));
            }
            if self.closed.load(Ordering::SeqCst) {
                return Ok(None);
            }
            self.notify.notified().await;
        }
    }
}

fn write_server_config(buckets: &[&str], namespace: &str) -> NamedTempFile {
    let file = NamedTempFile::new().expect("create temp config");
    let cfg = json!({
        "format_version": 1,
        "server": {
            "listen": "127.0.0.1:0",
            "region": REGION,
            "writer_owner": "hook-writer-1"
        },
        "storage": {
            "namespace": namespace,
            "bucket_pool": buckets
        }
    });
    std::fs::write(file.path(), serde_json::to_vec(&cfg).unwrap()).expect("write config");
    file
}

fn mac(key: &[u8], data: &[u8]) -> Vec<u8> {
    let mut m = <Hmac<Sha256> as KeyInit>::new_from_slice(key).unwrap();
    m.update(data);
    m.finalize().into_bytes().to_vec()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

async fn send_sigv4(
    client: &Client,
    addr: SocketAddr,
    access_key: &str,
    method: &str,
    path: &str,
    body: Option<&Value>,
) -> (u16, Option<String>, Value) {
    let body_bytes = body.map(|v| serde_json::to_vec(v).unwrap());
    let payload_bytes = body_bytes.as_deref().unwrap_or(&[]);
    let payload_hash = hex(&Sha256::digest(payload_bytes));
    let now = time::OffsetDateTime::now_utc();
    let date = format!("{:04}{:02}{:02}", now.year(), now.month() as u8, now.day());
    let timestamp = format!(
        "{date}T{:02}{:02}{:02}Z",
        now.hour(),
        now.minute(),
        now.second()
    );
    let mut headers = BTreeMap::new();
    headers.insert("host", addr.to_string());
    headers.insert("x-amz-content-sha256", payload_hash.clone());
    headers.insert("x-amz-date", timestamp.clone());
    if body.is_some() {
        headers.insert("content-type", "application/json".to_owned());
    }
    let signed_headers = headers.keys().copied().collect::<Vec<_>>().join(";");
    let mut canonical = format!("{method}\n{path}\n\n");
    for (name, value) in &headers {
        canonical.push_str(name);
        canonical.push(':');
        canonical.push_str(value);
        canonical.push('\n');
    }
    canonical.push('\n');
    canonical.push_str(&signed_headers);
    canonical.push('\n');
    canonical.push_str(&payload_hash);

    let scope = format!("{date}/{REGION}/s3vectors/aws4_request");
    let to_sign = format!(
        "AWS4-HMAC-SHA256\n{timestamp}\n{scope}\n{}",
        hex(&Sha256::digest(canonical.as_bytes()))
    );
    let k_date = mac(format!("AWS4{TEST_SECRET}").as_bytes(), date.as_bytes());
    let k_region = mac(&k_date, REGION.as_bytes());
    let k_service = mac(&k_region, b"s3vectors");
    let k_signing = mac(&k_service, b"aws4_request");
    let sig = hex(&mac(&k_signing, to_sign.as_bytes()));
    let auth = format!(
        "AWS4-HMAC-SHA256 Credential={access_key}/{scope}, SignedHeaders={signed_headers}, Signature={sig}"
    );

    let mut req = client.request(method.parse().unwrap(), format!("http://{addr}{path}"));
    for (name, value) in &headers {
        req = req.header(*name, value.as_str());
    }
    req = req.header("authorization", auth);
    if let Some(bytes) = body_bytes {
        req = req.body(bytes);
    }
    let resp = req.send().await.expect("send http request");
    let status = resp.status().as_u16();
    let err_type = resp
        .headers()
        .get("x-amzn-errortype")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let bytes = resp.bytes().await.expect("read http response");
    let parsed = if bytes.is_empty() {
        json!({})
    } else {
        serde_json::from_slice(&bytes).expect("parse json response")
    };
    (status, err_type, parsed)
}

#[tokio::test]
async fn runtime_builder_composes_s3vectors_server_with_all_external_hooks() {
    let cfg = write_server_config(&["hook-b-0", "hook-b-1"], "hook-ns");
    let opener = Arc::new(CustomBucketOpener::new());
    let keys = Arc::new(CustomKeyProvider::new(0x42));
    let roster = Arc::new(CustomRoster::new(vec![ACTIVE_TENANT.into()]));
    let resolver = Arc::new(CustomResolver::new());
    let resolver_for_sink = Arc::clone(&resolver);

    let (addr_tx, addr_rx) = oneshot::channel();
    let addr_tx = Mutex::new(Some(addr_tx));
    let (shutdown_tx, shutdown_rx) = watch::channel(false);

    let builder = RuntimeBuilder::new()
        .with_args(["--config", cfg.path().to_str().unwrap()])
        .with_bucket_opener(opener.clone())
        .with_tenant_resolver(resolver.clone())
        .with_tenant_roster(roster.clone())
        .with_tenant_key_provider(keys.clone())
        .with_api_sink(Arc::new(move |api| resolver_for_sink.bind_api(api)))
        .with_on_listening(Arc::new(move |addr| {
            if let Some(tx) = addr_tx.lock().unwrap().take() {
                let _ = tx.send(addr);
            }
        }))
        .with_shutdown(shutdown_rx)
        .with_local_http(true);

    let server_fut = builder.run_api();
    tokio::pin!(server_fut);
    let addr = tokio::select! {
        res = &mut server_fut => panic!("S3Vectors server exited before listening: {res:?}"),
        addr = tokio::time::timeout(Duration::from_secs(10), addr_rx) => {
            addr.expect("timed out waiting for S3Vectors listener")
                .expect("on_listening dropped")
        }
    };

    let client_fut = async {
        let client = Client::new();
        let (status, err, body) = send_sigv4(
            &client,
            addr,
            ACTIVE_ACCESS_KEY,
            "POST",
            "/CreateVectorBucket",
            Some(&json!({ "vectorBucketName": "ext-bucket" })),
        )
        .await;
        assert_eq!(status, 200, "CreateVectorBucket failed: {err:?} {body}");

        let (status, err, body) = send_sigv4(
            &client,
            addr,
            ACTIVE_ACCESS_KEY,
            "POST",
            "/CreateIndex",
            Some(&json!({
                "vectorBucketName": "ext-bucket",
                "indexName": "ext-index",
                "dataType": "float32",
                "dimension": 2,
                "distanceMetric": "euclidean"
            })),
        )
        .await;
        assert_eq!(status, 200, "CreateIndex failed: {err:?} {body}");

        let (status, err, body) = send_sigv4(
            &client,
            addr,
            ACTIVE_ACCESS_KEY,
            "POST",
            "/PutVectors",
            Some(&json!({
                "vectorBucketName": "ext-bucket",
                "indexName": "ext-index",
                "vectors": [
                    { "key": "near", "data": { "float32": [1.0, 0.0] } },
                    { "key": "far", "data": { "float32": [3.0, 4.0] } }
                ]
            })),
        )
        .await;
        assert_eq!(status, 200, "PutVectors failed: {err:?} {body}");

        let (status, err, body) = send_sigv4(
            &client,
            addr,
            ACTIVE_ACCESS_KEY,
            "POST",
            "/QueryVectors",
            Some(&json!({
                "vectorBucketName": "ext-bucket",
                "indexName": "ext-index",
                "topK": 2,
                "queryVector": { "float32": [0.0, 0.0] }
            })),
        )
        .await;
        assert_eq!(status, 200, "QueryVectors failed: {err:?} {body}");
        let vectors = body["vectors"].as_array().expect("vectors array");
        assert_eq!(vectors.len(), 2);
        assert_eq!(vectors[0]["key"], "near");

        // Suspended tenant from external TenantResolver is denied with HTTP 403.
        let (status, err, _) = send_sigv4(
            &client,
            addr,
            SUSPENDED_ACCESS_KEY,
            "POST",
            "/ListVectorBuckets",
            Some(&json!({})),
        )
        .await;
        assert_eq!(status, 403);
        assert_eq!(err.as_deref(), Some("AccessDeniedException"));

        // Verify TenantKeyProvider received an eviction hook and invoking it is safe.
        let eviction_hook = keys
            .eviction_hook
            .lock()
            .unwrap()
            .clone()
            .expect("set_eviction_hook must be called");
        eviction_hook(ACTIVE_TENANT);

        shutdown_tx.send(true).unwrap();
    };
    let (res, ()) = tokio::join!(
        async {
            tokio::time::timeout(Duration::from_secs(10), server_fut)
                .await
                .expect("timed out waiting for S3Vectors shutdown")
        },
        client_fut
    );
    assert!(res.is_ok(), "run_api returned error: {res:?}");

    assert_eq!(opener.opened_buckets(), vec!["hook-b-0", "hook-b-1"]);
    assert!(roster.list_calls.load(Ordering::SeqCst) >= 2);
    assert!(keys.generated.load(Ordering::SeqCst) > 0);
    assert!(keys.unwrapped.load(Ordering::SeqCst) > 0);
    assert!(resolver.credential_calls.load(Ordering::SeqCst) >= 5);
    assert!(resolver.context_calls.load(Ordering::SeqCst) >= 5);
    assert!(resolver.auth_use_calls.load(Ordering::SeqCst) >= 4);
}

#[tokio::test]
async fn runtime_hooks_composes_native_http_with_key_manager_and_placement_source() {
    let cfg = write_server_config(&["native-b-0", "native-b-1"], "native-hook-ns");
    let opener = Arc::new(CustomBucketOpener::new());
    let key_manager = Arc::new(CustomKeyProvider::new(0x7A));
    let roster = Arc::new(CustomRoster::new(vec![ACTIVE_TENANT.into()]));
    let resolver = Arc::new(CustomResolver::new());
    let resolver_for_sink = Arc::clone(&resolver);
    let captured_api = Arc::new(OnceLock::<Arc<Api>>::new());
    let captured_api_for_sink = Arc::clone(&captured_api);
    let placement = Arc::new(CustomPlacementSource::new());

    let (addr_tx, addr_rx) = oneshot::channel();
    let addr_tx = Mutex::new(Some(addr_tx));
    let (shutdown_tx, shutdown_rx) = watch::channel(false);

    let hooks = RuntimeHooks {
        bucket_opener: Some(opener.clone()),
        tenant_resolver: Some(resolver.clone()),
        tenant_roster: Some(roster.clone()),
        key_manager: Some(key_manager.clone()),
        tenant_key_provider: None,
        placement_source: Some(placement.clone()),
        api_sink: Some(Arc::new(move |api| {
            resolver_for_sink.bind_api(api.clone());
            let _ = captured_api_for_sink.set(api);
        })),
        on_listening: Some(Arc::new(move |addr| {
            if let Some(tx) = addr_tx.lock().unwrap().take() {
                let _ = tx.send(addr);
            }
        })),
        shutdown: Some(shutdown_rx),
        local_http: true,
    };

    let args = vec![
        std::ffi::OsString::from("--config"),
        cfg.path().as_os_str().to_os_string(),
    ];
    let server_fut = run_native_api_with_hooks(&args, hooks);
    tokio::pin!(server_fut);
    let addr = tokio::select! {
        res = &mut server_fut => panic!("Native API server exited before listening: {res:?}"),
        addr = tokio::time::timeout(Duration::from_secs(10), addr_rx) => {
            addr.expect("timed out waiting for Native API listener")
                .expect("on_listening dropped")
        }
    };

    let client_fut = async {
        let client = Client::new();
        let (status, err, created) = send_sigv4(
            &client,
            addr,
            ACTIVE_ACCESS_KEY,
            "PUT",
            "/v1/namespaces/docs-hook",
            Some(&json!({
                "vector": { "dimension": 4, "metric": "cosine" }
            })),
        )
        .await;
        assert_eq!(status, 201, "create namespace failed: {err:?} {created}");

        let upsert_payload = json!({
            "documents": [
                { "key": "d1", "vector": [1.0, 0.0, 0.0, 0.0] },
                { "key": "d2", "vector": [0.0, 1.0, 0.0, 0.0] }
            ]
        });

        // Before PlacementSource assigns the new index, writes fail closed with 503.
        let (status, err, _) = send_sigv4(
            &client,
            addr,
            ACTIVE_ACCESS_KEY,
            "POST",
            "/v1/namespaces/docs-hook/documents",
            Some(&upsert_payload),
        )
        .await;
        assert_eq!(status, 503);
        assert_eq!(err.as_deref(), Some("ServiceUnavailableException"));

        // Publish placement assignment for the newly created namespace via PlacementSource::next_update.
        let index_id = captured_api
            .get()
            .expect("api_sink captured Api")
            .index_id(ACTIVE_TENANT, "docs-hook", "default")
            .await
            .expect("resolve created native index_id");
        placement
            .push_update_and_wait(PlacementUpdate::Assignments(vec![PlacementAssignment {
                id: index_id,
                owner: "hook-writer-1".into(),
                endpoint: format!("http://{addr}"),
                paused: false,
                authority: RouteAuthority::LeaseEpoch(2),
            }]))
            .await;
        placement.close();

        let (status, err, upserted) = send_sigv4(
            &client,
            addr,
            ACTIVE_ACCESS_KEY,
            "POST",
            "/v1/namespaces/docs-hook/documents",
            Some(&upsert_payload),
        )
        .await;
        assert_eq!(status, 200, "upsert documents failed: {err:?} {upserted}");
        assert_eq!(upserted["upserted"], 2);

        let (status, err, queried) = send_sigv4(
            &client,
            addr,
            ACTIVE_ACCESS_KEY,
            "POST",
            "/v1/namespaces/docs-hook/query",
            Some(&json!({
                "mode": "vector",
                "vector": [1.0, 0.0, 0.0, 0.0],
                "top_k": 2
            })),
        )
        .await;
        assert_eq!(status, 200, "native query failed: {err:?} {queried}");
        assert_eq!(queried["hits"][0]["key"], "d1");

        shutdown_tx.send(true).unwrap();
    };
    let (res, ()) = tokio::join!(
        async {
            tokio::time::timeout(Duration::from_secs(10), server_fut)
                .await
                .expect("timed out waiting for Native API shutdown")
        },
        client_fut
    );
    assert!(
        res.is_ok(),
        "run_native_api_with_hooks returned error: {res:?}"
    );

    assert_eq!(opener.opened_buckets(), vec!["native-b-0", "native-b-1"]);
    assert!(roster.list_calls.load(Ordering::SeqCst) >= 2);
    assert!(key_manager.generated.load(Ordering::SeqCst) > 0);
    assert!(key_manager.unwrapped.load(Ordering::SeqCst) > 0);
    assert_eq!(placement.snapshot_calls.load(Ordering::SeqCst), 1);
    assert!(placement.next_calls.load(Ordering::SeqCst) >= 1);
}
