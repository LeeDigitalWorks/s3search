//! Customer release-gate integration suite (memory backend + live SFO3 Spaces).
//!
//! Covers four core customer release gates on one shared harness:
//! 1. Multi-writer HA routing, expiry failover (`RPO = 0`), and stale-writer fencing.
//! 2. Caller HTTP idempotency (`x-s3search-idempotency-key` and `clientToken`) across
//!    forwarding and failover (`200` replay, `409` body mismatch).
//! 3. Zero-downtime SigV4 credential reload (`403` old key, `200` new key).
//! 4. Broad orphan reclamation across `ORPHAN_GRACE_MS` while preserving committed vectors.

use bytes::Bytes;
use hmac::{Hmac, KeyInit, Mac};
use object_store::{ObjectStore, ObjectStoreExt, path::Path, prefix::PrefixStore};
use s3search::{
    Error, Result,
    api::{Api, ApiConfig, WriterRoutes},
    auth::SigV4Verifier,
    catalog::{Catalog, ObjectCatalog},
    crypto::{EnvelopeCodec, LocalKeyManager, SecretKey},
    engine::{Engine, EngineLimits, Principal},
    http::ApiServer,
    metadata::object::ObjectMetadata,
    model::{Document, IndexId, Mutation, WriterToken},
    object_runtime::{OrphanScanReport, OrphanScanner, WriterLeaseSupervisor},
    storage::{ORPHAN_GRACE_MS, ObjectStoreBlob, S3Config},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    net::SocketAddr,
    sync::Arc,
    time::{Duration, Instant},
};
use uuid::Uuid;

const ENDPOINT: &str = "https://sfo3.digitaloceanspaces.com";
const REGION: &str = "sfo3";
const TENANT: &str = "gate-tenant";
const BUCKET: &str = "gate-bucket";
const INDEX: &str = "gate-index";
const NAMESPACE: &str = "release-gates";

const KEY1_ID: &str = "SYNTHETICGATEKEY1";
const KEY1_SECRET: &str = "synthetic-gate-secret-0001";
const KEY2_ID: &str = "SYNTHETICGATEKEY2";
const KEY2_SECRET: &str = "synthetic-gate-secret-0002";

fn env(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("required provider-test variable {name} missing"))
}

fn checked<T>(result: Result<T>) -> T {
    result.unwrap_or_else(|error| panic!("operation failed: {error}"))
}

fn credentials_json(access_key: &str, secret_key: &str) -> String {
    json!({
        "format_version": 1,
        "credentials": [{
            "access_key": access_key,
            "secret_key": secret_key,
            "tenant": TENANT
        }]
    })
    .to_string()
}

fn mac(key: &[u8], data: &str) -> Vec<u8> {
    let mut m = Hmac::<Sha256>::new_from_slice(key).unwrap();
    m.update(data.as_bytes());
    m.finalize().into_bytes().to_vec()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

async fn post_signed(
    client: &reqwest::Client,
    addr: SocketAddr,
    access_key: &str,
    secret_key: &str,
    path: &str,
    idempotency_key: Option<&str>,
    body: &Value,
) -> (u16, Value) {
    let raw = body.to_string();
    let now = time::OffsetDateTime::now_utc();
    let date = format!("{:04}{:02}{:02}", now.year(), now.month() as u8, now.day());
    let stamp = format!(
        "{date}T{:02}{:02}{:02}Z",
        now.hour(),
        now.minute(),
        now.second()
    );
    let (signed_headers, extra_canonical) = match idempotency_key {
        Some(key) => (
            "content-type;host;x-amz-date;x-s3search-idempotency-key",
            format!("x-s3search-idempotency-key:{key}\n"),
        ),
        None => ("content-type;host;x-amz-date", String::new()),
    };
    let payload_hash = hex(&Sha256::digest(raw.as_bytes()));
    let canonical = format!(
        "POST\n{path}\n\ncontent-type:application/json\nhost:localhost\nx-amz-date:{stamp}\n{extra_canonical}\n{signed_headers}\n{payload_hash}"
    );
    let scope = format!("{date}/{REGION}/s3vectors/aws4_request");
    let string_to_sign = format!(
        "AWS4-HMAC-SHA256\n{stamp}\n{scope}\n{}",
        hex(&Sha256::digest(canonical.as_bytes()))
    );
    let k_date = mac(format!("AWS4{secret_key}").as_bytes(), &date);
    let k_region = mac(&k_date, REGION);
    let k_service = mac(&k_region, "s3vectors");
    let k_signing = mac(&k_service, "aws4_request");
    let signature = hex(&mac(&k_signing, &string_to_sign));
    let auth = format!(
        "AWS4-HMAC-SHA256 Credential={access_key}/{scope}, SignedHeaders={signed_headers}, Signature={signature}"
    );

    let mut req = client
        .post(format!("http://{addr}{path}"))
        .header("host", "localhost")
        .header("content-type", "application/json")
        .header("x-amz-date", stamp)
        .header("authorization", auth);
    if let Some(key) = idempotency_key {
        req = req.header("x-s3search-idempotency-key", key);
    }
    let resp = req.body(raw).send().await.expect("http send failed");
    let status = resp.status().as_u16();
    let bytes = resp.bytes().await.expect("http response body");
    let json = serde_json::from_slice(&bytes).unwrap_or_else(|_| json!({}));
    (status, json)
}

struct GatePod {
    metadata: Arc<ObjectMetadata>,
    blobs: Arc<ObjectStoreBlob>,
    catalog: Arc<ObjectCatalog>,
    engine: Arc<Engine>,
    routes: Arc<WriterRoutes>,
    server: Option<ApiServer>,
    addr: SocketAddr,
}

impl GatePod {
    async fn spawn(
        backend: Arc<dyn ObjectStore>,
        spaces_etags: bool,
        codec: &Arc<EnvelopeCodec>,
        verifier: Arc<SigV4Verifier>,
        owner: &str,
    ) -> Self {
        let metadata = Arc::new(
            checked(ObjectMetadata::new(
                backend.clone(),
                NAMESPACE,
                Some(codec.clone()),
            ))
            .with_spaces_etags(spaces_etags)
            .with_production_defaults(),
        );
        let blobs = Arc::new(
            ObjectStoreBlob::new(backend.clone())
                .with_encryption(codec.clone())
                .with_conditional_blobs(),
        );
        let catalog = Arc::new(checked(ObjectCatalog::new(
            backend,
            NAMESPACE,
            Some(codec.clone()),
            metadata.clone(),
        )));
        let engine = Arc::new(
            checked(Engine::with_limits(
                metadata.clone(),
                blobs.clone(),
                EngineLimits {
                    operations: 64,
                    cpu_tasks: 8,
                    background_operations: 4,
                },
            ))
            .with_publication_writer_schema(true)
            .with_publication_base_reuse(),
        );
        let routes = Arc::new(checked(WriterRoutes::empty_with_mtls(8, None)));
        let api = Arc::new(
            checked(Api::new(
                engine.clone(),
                catalog.clone(),
                ApiConfig {
                    region: REGION.into(),
                    account_id: "000000000000".into(),
                    writer_owner: owner.into(),
                },
            ))
            .with_writer_routes(routes.clone()),
        );
        let server = ApiServer::bind("127.0.0.1:0".parse().unwrap(), true, api, verifier)
            .await
            .expect("bind local signed API");
        let addr = server.local_addr();
        Self {
            metadata,
            blobs,
            catalog,
            engine,
            routes,
            server: Some(server),
            addr,
        }
    }

    async fn shutdown(&mut self) {
        if let Some(server) = self.server.take() {
            server.shutdown().await.unwrap();
        }
    }
}

fn returned_keys(body: &Value) -> Vec<String> {
    body.get("vectors")
        .and_then(|v| v.as_array())
        .map(|items| {
            items
                .iter()
                .filter_map(|item| item.get("key").and_then(|k| k.as_str()).map(str::to_owned))
                .collect()
        })
        .unwrap_or_default()
}

fn scan_report_json(report: &OrphanScanReport) -> Value {
    json!({
        "scanned": report.scanned,
        "candidates": report.candidates,
        "deleted": report.deleted,
        "skipped_young": report.skipped_young,
        "skipped_protected": report.skipped_protected,
        "truncated": report.truncated,
    })
}

async fn run_release_gates(
    backend: Arc<dyn ObjectStore>,
    spaces_etags: bool,
    scope_label: &str,
) -> Value {
    let codec = Arc::new(EnvelopeCodec::new(Arc::new(checked(LocalKeyManager::new(
        TENANT.into(),
        "release-gates-kms".into(),
        SecretKey::new([31; 32]),
    )))));
    let verifier = Arc::new(
        SigV4Verifier::from_json(
            REGION.into(),
            credentials_json(KEY1_ID, KEY1_SECRET).as_bytes(),
        )
        .expect("initial sigv4 verifier"),
    );
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
        .expect("reqwest client");

    let mut pod_a = GatePod::spawn(
        backend.clone(),
        spaces_etags,
        &codec,
        verifier.clone(),
        "pod-a",
    )
    .await;
    let mut pod_b = GatePod::spawn(
        backend.clone(),
        spaces_etags,
        &codec,
        verifier.clone(),
        "pod-b",
    )
    .await;

    let (status, _) = post_signed(
        &client,
        pod_a.addr,
        KEY1_ID,
        KEY1_SECRET,
        "/CreateVectorBucket",
        None,
        &json!({ "vectorBucketName": BUCKET }),
    )
    .await;
    assert_eq!(status, 200);
    let (status, _) = post_signed(
        &client,
        pod_a.addr,
        KEY1_ID,
        KEY1_SECRET,
        "/CreateIndex",
        None,
        &json!({
            "vectorBucketName": BUCKET,
            "indexName": INDEX,
            "dataType": "float32",
            "dimension": 4,
            "distanceMetric": "euclidean"
        }),
    )
    .await;
    assert_eq!(status, 200);

    let id: IndexId = pod_a
        .catalog
        .get_index(TENANT, BUCKET, INDEX)
        .await
        .expect("index lookup")
        .id;

    // Gate 1: HA routing + lease failover + RPO=0 + stale Pod A fencing.
    let ttl = Duration::from_millis(1_100);
    let sup_a = checked(WriterLeaseSupervisor::new(
        pod_a.metadata.clone(),
        "pod-a".into(),
        format!("http://{}", pod_a.addr),
        ttl,
        vec![id.clone()],
    ))
    .with_routes(pod_a.routes.clone());
    let sup_b = checked(WriterLeaseSupervisor::new(
        pod_b.metadata.clone(),
        "pod-b".into(),
        format!("http://{}", pod_b.addr),
        ttl,
        vec![id.clone()],
    ))
    .with_routes(pod_b.routes.clone());

    let put_gate_1 = json!({
        "vectorBucketName": BUCKET,
        "indexName": INDEX,
        "vectors": [{ "key": "vec-gate-1", "data": { "float32": [1.0, 0.0, 0.0, 0.0] } }]
    });
    assert_eq!(
        post_signed(
            &client,
            pod_b.addr,
            KEY1_ID,
            KEY1_SECRET,
            "/PutVectors",
            Some("idem-gate-1"),
            &put_gate_1,
        )
        .await
        .0,
        503,
        "unassigned route must fail closed with 503 before lease acquisition"
    );

    let lease_a = checked(sup_a.step().await.remove(&id).unwrap());
    assert_eq!(lease_a.owner, "pod-a");
    assert_eq!(lease_a.epoch, 1);
    assert!(matches!(
        sup_b.step().await.get(&id),
        Some(Err(Error::GenerationConflict))
    ));
    assert!(sup_b.active_leases().is_empty());

    // Signed PutVectors arrives on Pod B and forwards to Pod A (`200`).
    let (fwd_status, _) = post_signed(
        &client,
        pod_b.addr,
        KEY1_ID,
        KEY1_SECRET,
        "/PutVectors",
        Some("idem-gate-1"),
        &put_gate_1,
    )
    .await;
    assert_eq!(
        fwd_status, 200,
        "forwarded PutVectors through Pod B must succeed"
    );

    // Simulate Pod A abrupt death (shutdown without release_all) and sleep past 1100 ms TTL.
    pod_a.shutdown().await;
    tokio::time::sleep(Duration::from_millis(1_300)).await;

    let failover_start = Instant::now();
    let lease_b = checked(sup_b.step().await.remove(&id).unwrap());
    let failover_ms = failover_start.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(lease_b.owner, "pod-b");
    assert_eq!(lease_b.epoch, 2);

    let put_gate_1b = json!({
        "vectorBucketName": BUCKET,
        "indexName": INDEX,
        "vectors": [{ "key": "vec-gate-1b", "data": { "float32": [0.0, 1.0, 0.0, 0.0] } }]
    });
    assert_eq!(
        post_signed(
            &client,
            pod_b.addr,
            KEY1_ID,
            KEY1_SECRET,
            "/PutVectors",
            None,
            &put_gate_1b,
        )
        .await
        .0,
        200,
        "post-failover local PutVectors on Pod B must succeed"
    );

    let (read_status, read_body) = post_signed(
        &client,
        pod_b.addr,
        KEY1_ID,
        KEY1_SECRET,
        "/GetVectors",
        None,
        &json!({
            "vectorBucketName": BUCKET,
            "indexName": INDEX,
            "keys": ["vec-gate-1", "vec-gate-1b"],
            "returnData": true
        }),
    )
    .await;
    assert_eq!(read_status, 200);
    let keys = returned_keys(&read_body);
    assert!(keys.iter().any(|k| k == "vec-gate-1"));
    assert!(keys.iter().any(|k| k == "vec-gate-1b"));

    // Stale Pod A lease renewal and stale-epoch write both fail closed.
    assert!(matches!(
        sup_a.step().await.get(&id),
        Some(Err(Error::GenerationConflict))
    ));
    assert!(sup_a.active_leases().is_empty());
    let principal = checked(Principal::local(TENANT.into()));
    let stale_apply = pod_a
        .engine
        .apply(
            &principal,
            &id,
            &WriterToken {
                owner: "pod-a".into(),
                epoch: 1,
            },
            "stale-put-a",
            vec![Mutation::Upsert {
                document: Document {
                    key: "vec-stale-a".into(),
                    vector: vec![9.0, 9.0, 9.0, 9.0],
                    metadata: BTreeMap::new(),
                    text: None,
                },
            }],
        )
        .await;
    assert!(
        matches!(stale_apply, Err(Error::Fenced)),
        "stale Pod A write after takeover must fail closed with Error::Fenced"
    );

    // Gate 2: Caller HTTP idempotency across forwarding & failover.
    let (idem_replay_status, _) = post_signed(
        &client,
        pod_b.addr,
        KEY1_ID,
        KEY1_SECRET,
        "/PutVectors",
        Some("idem-gate-1"),
        &put_gate_1,
    )
    .await;
    assert_eq!(
        idem_replay_status, 200,
        "idempotency header replay after forwarding + failover must return 200"
    );

    let (idem_mismatch_status, idem_mismatch_body) = post_signed(
        &client,
        pod_b.addr,
        KEY1_ID,
        KEY1_SECRET,
        "/PutVectors",
        Some("idem-gate-1"),
        &json!({
            "vectorBucketName": BUCKET,
            "indexName": INDEX,
            "vectors": [{ "key": "vec-gate-1", "data": { "float32": [7.0, 0.0, 0.0, 0.0] } }]
        }),
    )
    .await;
    assert_eq!(idem_mismatch_status, 409);

    let put_client_token = json!({
        "vectorBucketName": BUCKET,
        "indexName": INDEX,
        "vectors": [{ "key": "vec-gate-ct", "data": { "float32": [0.0, 0.0, 1.0, 0.0] } }],
        "clientToken": "tok-gate-2"
    });
    assert_eq!(
        post_signed(
            &client,
            pod_b.addr,
            KEY1_ID,
            KEY1_SECRET,
            "/PutVectors",
            None,
            &put_client_token,
        )
        .await
        .0,
        200
    );
    assert_eq!(
        post_signed(
            &client,
            pod_b.addr,
            KEY1_ID,
            KEY1_SECRET,
            "/PutVectors",
            None,
            &put_client_token,
        )
        .await
        .0,
        200
    );
    let (ct_mismatch_status, ct_mismatch_body) = post_signed(
        &client,
        pod_b.addr,
        KEY1_ID,
        KEY1_SECRET,
        "/PutVectors",
        None,
        &json!({
            "vectorBucketName": BUCKET,
            "indexName": INDEX,
            "vectors": [{ "key": "vec-gate-ct-conflict", "data": { "float32": [0.0, 0.0, 8.0, 0.0] } }],
            "clientToken": "tok-gate-2"
        }),
    )
    .await;
    assert_eq!(ct_mismatch_status, 409);

    // Gate 3: Zero-downtime credential reload on live Pod B.
    verifier
        .reload_from_json(credentials_json(KEY2_ID, KEY2_SECRET).as_bytes())
        .expect("credential reload");
    let get_body = json!({
        "vectorBucketName": BUCKET,
        "indexName": INDEX,
        "keys": ["vec-gate-1", "vec-gate-1b", "vec-gate-ct"],
        "returnData": true
    });
    assert_eq!(
        post_signed(
            &client,
            pod_b.addr,
            KEY1_ID,
            KEY1_SECRET,
            "/GetVectors",
            None,
            &get_body,
        )
        .await
        .0,
        403,
        "revoked credential Key 1 must fail closed with 403 immediately after reload"
    );
    let (key2_status, key2_body) = post_signed(
        &client,
        pod_b.addr,
        KEY2_ID,
        KEY2_SECRET,
        "/GetVectors",
        None,
        &get_body,
    )
    .await;
    assert_eq!(
        key2_status, 200,
        "rotated Key 2 must succeed without listener restart"
    );
    assert_eq!(returned_keys(&key2_body).len(), 3);

    // Gate 4: Broad orphan reclamation respects ORPHAN_GRACE_MS and preserves committed data.
    let scanner = checked(OrphanScanner::new(
        pod_b.blobs.clone(),
        pod_b.metadata.clone(),
        NAMESPACE,
    ))
    .with_max_listed_per_prefix(2_000)
    .with_max_deletes_per_scan(32)
    .with_scan_timeout(Duration::from_secs(10));
    let orphan_path = Path::from(format!(
        "v1/tenants/{}/indexes/{}/checkpoints/{}/packed-records/0",
        id.tenant,
        id.index,
        Uuid::new_v4()
    ));
    backend
        .put(
            &orphan_path,
            Bytes::from_static(b"synthetic-orphan-blob").into(),
        )
        .await
        .expect("upload synthetic orphan");
    let orphan_meta = backend
        .head(&orphan_path)
        .await
        .expect("head synthetic orphan");
    let uploaded_ms: u64 = orphan_meta
        .last_modified
        .timestamp_millis()
        .try_into()
        .expect("valid timestamp millis");

    let young_report = checked(
        scanner
            .scan_index(&id, uploaded_ms.saturating_add(1_000))
            .await,
    );
    assert_eq!(young_report.deleted, 0);
    assert!(young_report.skipped_young >= 1);

    let aged_report = checked(
        scanner
            .scan_index(&id, uploaded_ms.saturating_add(ORPHAN_GRACE_MS + 60_000))
            .await,
    );
    assert!(aged_report.deleted >= 1);
    assert!(matches!(
        backend.head(&orphan_path).await,
        Err(object_store::Error::NotFound { .. })
    ));

    let (post_gc_status, post_gc_body) = post_signed(
        &client,
        pod_b.addr,
        KEY2_ID,
        KEY2_SECRET,
        "/GetVectors",
        None,
        &get_body,
    )
    .await;
    assert_eq!(post_gc_status, 200);
    let final_keys = returned_keys(&post_gc_body);
    assert!(final_keys.iter().any(|k| k == "vec-gate-1"));
    assert!(final_keys.iter().any(|k| k == "vec-gate-1b"));
    assert!(final_keys.iter().any(|k| k == "vec-gate-ct"));

    sup_b.release_all().await;
    pod_b.shutdown().await;

    json!({
        "scope": scope_label,
        "gate1_ha_failover": {
            "pod_a_epoch": lease_a.epoch,
            "pod_b_epoch": lease_b.epoch,
            "failover_ms": (failover_ms * 100.0).round() / 100.0,
            "rpo_lost": 0,
            "stale_pod_a_fenced": true
        },
        "gate2_http_idempotency": {
            "header_replay_status": idem_replay_status,
            "header_mismatch_status": idem_mismatch_status,
            "header_mismatch_message": idem_mismatch_body.get("message"),
            "client_token_mismatch_status": ct_mismatch_status,
            "client_token_mismatch_message": ct_mismatch_body.get("message")
        },
        "gate3_credential_reload": {
            "revoked_key_status": 403,
            "rotated_key_status": key2_status
        },
        "gate4_orphan_gc": {
            "young_scan": scan_report_json(&young_report),
            "aged_scan": scan_report_json(&aged_report),
            "committed_keys_preserved": final_keys.len()
        }
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn release_gates_on_memory_backend() {
    let backend: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    let summary = tokio::time::timeout(
        Duration::from_secs(30),
        run_release_gates(backend, false, "in-memory"),
    )
    .await
    .expect("in-memory release gates exceeded 30-second watchdog");
    println!("RELEASE_GATES_SUMMARY {summary}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires S3SEARCH_SPACES_TESTS=1 and SFO3 Spaces credentials"]
async fn sfo3_release_gates_qualify_ha_routing_idempotency_reload_and_orphan_gc() {
    assert_eq!(
        env("S3SEARCH_SPACES_TESTS"),
        "1",
        "remote tests require explicit opt-in"
    );
    assert_eq!(
        env("S3SEARCH_ENDPOINT"),
        ENDPOINT,
        "only the selected regional HTTPS endpoint is permitted"
    );
    let prefix = env("S3SEARCH_SPACES_PREFIX");
    let unique = prefix
        .strip_prefix("s3search-provider-tests/")
        .expect("synthetic provider-test prefix required");
    let uuid = Uuid::parse_str(unique).expect("prefix must contain exactly one UUID");
    assert_eq!(
        uuid.to_string(),
        unique,
        "prefix must use canonical UUID spelling"
    );
    let bucket = env("S3SEARCH_BUCKET");
    assert!(!bucket.is_empty(), "explicit bucket required");

    let provider = checked(
        s3v_objstore::ObjectStoreBlob::s3(S3Config {
            endpoint: ENDPOINT.into(),
            region: REGION.into(),
            bucket,
            access_key_id: env("S3SEARCH_ACCESS_KEY_ID"),
            secret_access_key: env("S3SEARCH_SECRET_ACCESS_KEY"),
            allow_http: false,
            virtual_hosted_style: true,
        })
        .map_err(Error::from),
    );
    let scoped: Arc<dyn ObjectStore> = Arc::new(PrefixStore::new(
        provider.conditional_backend(),
        prefix.as_str(),
    ));
    let spaces_etags = provider.uses_spaces_etags();
    let summary = tokio::time::timeout(
        Duration::from_secs(180),
        run_release_gates(scoped, spaces_etags, &prefix),
    )
    .await
    .expect("SFO3 release gates exceeded 180-second watchdog");
    println!("RELEASE_GATES_SUMMARY {summary}");
}
