//! Live pinned local S3-compatible provider qualification suite (`versity/versitygw:v1.11.0`).
//!
//! Targets ONLY loopback `http://127.0.0.1:*` / `http://localhost:*` endpoints
//! when opted in via `S3SEARCH_LOCAL_S3_TESTS=1` (e.g. `scripts/local-s3.sh up`),
//! isolating all keys under a fresh `local-s3-provider-tests/<uuid>` prefix and
//! cleaning up all created objects on completion.

use bytes::Bytes;
use futures::StreamExt;
use hmac::{Hmac, KeyInit, Mac};
use object_store::{ObjectStore, ObjectStoreExt, path::Path, prefix::PrefixStore};
use s3search::{
    Error, Result,
    api::{Api, ApiConfig},
    auth::SigV4Verifier,
    catalog::{Catalog, ObjectCatalog},
    crypto::{EnvelopeCodec, LocalKeyManager, SecretKey},
    engine::{Engine, EngineLimits, Principal},
    http::ApiServer,
    metadata::{Metadata, object::ObjectMetadata},
    model::{Document, FORMAT_VERSION, IndexSchema, Metric, Mutation, ObjectRef},
    object_runtime::OrphanScanner,
    recovery::inventory::{
        InventoryPlan, UnverifiedCaptureBundle, capture_offline_inventory, plan_offline_inventory,
        verify_capture_inventory,
    },
    storage::{BlobStore, ObjectStoreBlob, S3Config, checksum, encode_envelope},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    net::SocketAddr,
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use uuid::Uuid;

const DEFAULT_ENDPOINT: &str = "http://127.0.0.1:4900";
const DEFAULT_REGION: &str = "us-east-1";
const DEFAULT_BUCKET: &str = "synthetic";
const DEFAULT_ACCESS_KEY: &str = "GK000000000000000000000001";
const DEFAULT_SECRET_KEY: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

const API_REGION: &str = "us-east-1";
const ACCOUNT_ID: &str = "123456789012";
const TENANT: &str = "local-s3-tenant";
const RECOVERY_TENANT: &str = "local-s3-recovery-tenant";
const BUCKET: &str = "local-s3-bucket";
const INDEX: &str = "local-s3.idx";
const NAMESPACE: &str = "local-s3";
const WRITER_OWNER: &str = "local-s3-api";

const API_ACCESS_KEY: &str = "SYNTHETICLOCALS3API1";
const API_SECRET_KEY: &str = "synthetic-local-s3-api-secret-0001";

fn validate_local_endpoint(endpoint: &str) -> Result<()> {
    if endpoint.starts_with("http://127.0.0.1:") || endpoint.starts_with("http://localhost:") {
        Ok(())
    } else {
        Err(Error::Invalid(
            "local S3 test endpoint must start with http://127.0.0.1: or http://localhost:".into(),
        ))
    }
}

fn env_or(name: &str, default: &str) -> String {
    std::env::var(name)
        .ok()
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| default.to_owned())
}

fn checked<T>(result: Result<T>) -> T {
    result.unwrap_or_else(|error| panic!("provider operation failed: {error}"))
}

fn mac(key: &[u8], data: &[u8]) -> Vec<u8> {
    let mut m = Hmac::<Sha256>::new_from_slice(key).unwrap();
    m.update(data);
    m.finalize().into_bytes().to_vec()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn uri_encode(input: &str) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(input.len());
    for &b in input.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~') {
            out.push(b as char);
        } else {
            let _ = write!(&mut out, "%{b:02X}");
        }
    }
    out
}

fn canonical_target(target: &str) -> (String, String) {
    let (raw_path, raw_query) = match target.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (target, None),
    };
    let canonical_uri = if let Some(raw_arn) = raw_path.strip_prefix("/tags/") {
        format!("/tags/{}", uri_encode(raw_arn))
    } else {
        raw_path.to_owned()
    };
    let canonical_query = match raw_query {
        None => String::new(),
        Some(q) => {
            let mut pairs: Vec<(String, String)> = q
                .split('&')
                .filter_map(|p| p.split_once('='))
                .map(|(k, v)| (k.to_owned(), v.to_owned()))
                .collect();
            pairs.sort();
            pairs
                .into_iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join("&")
        }
    };
    (canonical_uri, canonical_query)
}

async fn send_signed(
    client: &reqwest::Client,
    addr: SocketAddr,
    method: &str,
    target: &str,
    body: Option<&[u8]>,
) -> (u16, Option<String>, Value) {
    let body_bytes = body.unwrap_or(b"");
    let now = time::OffsetDateTime::now_utc();
    let date = format!("{:04}{:02}{:02}", now.year(), now.month() as u8, now.day());
    let stamp = format!(
        "{date}T{:02}{:02}{:02}Z",
        now.hour(),
        now.minute(),
        now.second()
    );
    let (canonical_uri, canonical_query) = canonical_target(target);

    let mut hdrs = vec![
        ("host".to_owned(), "localhost".to_owned()),
        ("x-amz-date".to_owned(), stamp.clone()),
    ];
    if body.is_some() {
        hdrs.push(("content-type".to_owned(), "application/json".to_owned()));
    }
    hdrs.sort_by(|a, b| a.0.cmp(&b.0));

    let signed_headers = hdrs
        .iter()
        .map(|(k, _)| k.as_str())
        .collect::<Vec<_>>()
        .join(";");
    let mut canonical_headers = String::new();
    for (k, v) in &hdrs {
        canonical_headers.push_str(k);
        canonical_headers.push(':');
        canonical_headers.push_str(v);
        canonical_headers.push('\n');
    }
    let payload_hash = hex(&Sha256::digest(body_bytes));
    let canonical = format!(
        "{method}\n{canonical_uri}\n{canonical_query}\n{canonical_headers}\n{signed_headers}\n{payload_hash}"
    );
    let scope = format!("{date}/{API_REGION}/s3vectors/aws4_request");
    let to_sign = format!(
        "AWS4-HMAC-SHA256\n{stamp}\n{scope}\n{}",
        hex(&Sha256::digest(canonical.as_bytes()))
    );
    let k_date = mac(format!("AWS4{API_SECRET_KEY}").as_bytes(), date.as_bytes());
    let k_region = mac(&k_date, API_REGION.as_bytes());
    let k_service = mac(&k_region, b"s3vectors");
    let k_signing = mac(&k_service, b"aws4_request");
    let sig = hex(&mac(&k_signing, to_sign.as_bytes()));
    let auth = format!(
        "AWS4-HMAC-SHA256 Credential={API_ACCESS_KEY}/{scope}, SignedHeaders={signed_headers}, Signature={sig}"
    );

    let req_method = method.parse::<reqwest::Method>().unwrap();
    let mut req = client
        .request(req_method, format!("http://{addr}{target}"))
        .header("authorization", auth);
    for (k, v) in &hdrs {
        req = req.header(k.as_str(), v.as_str());
    }
    if !body_bytes.is_empty() {
        req = req.body(body_bytes.to_vec());
    }
    let resp = req.send().await.expect("HTTP request failed");
    let status = resp.status().as_u16();
    let err_type = resp
        .headers()
        .get("x-amzn-errortype")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let bytes = resp.bytes().await.expect("HTTP response body");
    let parsed = serde_json::from_slice(&bytes).unwrap_or_else(|_| json!({}));
    (status, err_type, parsed)
}

async fn rpc(
    client: &reqwest::Client,
    addr: SocketAddr,
    op: &str,
    body: Value,
) -> (u16, Option<String>, Value) {
    let raw = body.to_string();
    send_signed(
        client,
        addr,
        "POST",
        &format!("/{op}"),
        Some(raw.as_bytes()),
    )
    .await
}

fn make_vec(seed: usize) -> Vec<f32> {
    let mut v = vec![0.0_f32; 128];
    v[seed % 128] = 1.0;
    v[(seed * 7 + 1) % 128] += 0.25;
    v
}

async fn cleanup_prefix(raw_store: &Arc<dyn ObjectStore>, prefix: &str) {
    let root = Path::from(prefix);
    let mut keys = Vec::new();
    let mut stream = raw_store.list(Some(&root));
    while let Some(item) = stream.next().await {
        let meta = item.expect("list synthetic local S3 prefix for cleanup");
        keys.push(meta.location);
    }
    for key in keys {
        raw_store
            .delete(&key)
            .await
            .expect("delete synthetic local S3 object during cleanup");
    }
    assert!(
        raw_store.list(Some(&root)).next().await.is_none(),
        "synthetic local S3 prefix {prefix} must be empty after cleanup"
    );
}

async fn run_local_s3_gates(scoped: Arc<dyn ObjectStore>, prefix: &str) {
    let codec = Arc::new(EnvelopeCodec::new(Arc::new(checked(LocalKeyManager::new(
        TENANT.into(),
        "local-s3-kms".into(),
        SecretKey::new([42; 32]),
    )))));

    // Gate 1: ObjectMetadata::verify_provider (If-None-Match, If-Match, bulk DeleteObjects).
    let probe_meta = checked(
        ObjectMetadata::new(scoped.clone(), NAMESPACE, None)
            .map(ObjectMetadata::with_production_defaults),
    )
    .with_collapsed_direct_wal(true);
    checked(probe_meta.verify_provider("local-s3-ci-probe").await);

    // Gate 2: ObjectStoreBlob roundtrip, idempotent retry, and differing-content conflict.
    let plain_blobs = ObjectStoreBlob::new(scoped.clone()).with_conditional_blobs();
    let payload = Bytes::from_static(b"s3search synthetic local S3 verification v1");
    let blob_key = format!("blob-probe/{}", Uuid::new_v4());
    let reference = checked(plain_blobs.put(&blob_key, payload.clone()).await);
    let expected = checked(encode_envelope(&payload));
    assert_eq!(reference.bytes, expected.len() as u64);
    assert_eq!(reference.sha256, checksum(&expected));
    assert_eq!(checked(plain_blobs.get(&reference).await), payload);
    assert_eq!(
        checked(plain_blobs.put(&blob_key, payload.clone()).await),
        reference
    );
    assert!(matches!(
        plain_blobs
            .put(&blob_key, Bytes::from_static(b"different local S3 bytes"))
            .await,
        Err(Error::IdempotencyConflict)
    ));
    assert!(matches!(
        plain_blobs
            .get(&ObjectRef {
                sha256: "0".repeat(64),
                ..reference
            })
            .await,
        Err(Error::Corrupt(_))
    ));

    // Gate 3: End-to-end direct-WAL conditional writes + S3 Vectors wire API on local S3 backend.
    let encrypted_blobs = Arc::new(
        ObjectStoreBlob::new(scoped.clone())
            .with_encryption(codec.clone())
            .with_conditional_blobs(),
    );
    let metadata = Arc::new(
        checked(ObjectMetadata::new(
            scoped.clone(),
            NAMESPACE,
            Some(codec.clone()),
        ))
        .with_production_defaults()
        .with_collapsed_direct_wal(true),
    );
    let catalog = Arc::new(checked(ObjectCatalog::new(
        scoped.clone(),
        NAMESPACE,
        Some(codec.clone()),
        metadata.clone(),
    )));
    let engine = Arc::new(
        checked(Engine::with_limits(
            metadata.clone(),
            encrypted_blobs.clone(),
            EngineLimits {
                operations: 64,
                cpu_tasks: 8,
                background_operations: 4,
            },
        ))
        .with_publication_writer_schema(true)
        .with_publication_base_reuse(),
    );
    let api = Arc::new(checked(Api::new(
        engine.clone(),
        catalog.clone(),
        ApiConfig {
            region: API_REGION.into(),
            account_id: ACCOUNT_ID.into(),
            writer_owner: WRITER_OWNER.into(),
        },
    )));
    let verifier = Arc::new(
        SigV4Verifier::from_json(
            API_REGION.into(),
            json!({
                "format_version": 1,
                "credentials": [{
                    "access_key": API_ACCESS_KEY,
                    "secret_key": API_SECRET_KEY,
                    "tenant": TENANT
                }]
            })
            .to_string()
            .as_bytes(),
        )
        .expect("verifier"),
    );
    let server = ApiServer::bind("127.0.0.1:0".parse().unwrap(), true, api, verifier)
        .await
        .expect("bind local API server");
    let addr = server.local_addr();
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
        .expect("reqwest client");

    let (status, _, bucket_body) = rpc(
        &client,
        addr,
        "CreateVectorBucket",
        json!({ "vectorBucketName": BUCKET }),
    )
    .await;
    assert_eq!(status, 200);
    let bucket_arn = bucket_body["vectorBucketArn"]
        .as_str()
        .expect("vectorBucketArn")
        .to_owned();

    let policy = r#"{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Action":"s3vectors:GetVectors"}]}"#;
    assert_eq!(
        rpc(
            &client,
            addr,
            "PutVectorBucketPolicy",
            json!({ "vectorBucketArn": bucket_arn, "policy": policy }),
        )
        .await
        .0,
        200
    );
    let (pol_status, _, pol_body) = rpc(
        &client,
        addr,
        "GetVectorBucketPolicy",
        json!({ "vectorBucketName": BUCKET }),
    )
    .await;
    assert_eq!(pol_status, 200);
    assert_eq!(pol_body["policy"], policy);

    assert_eq!(
        rpc(
            &client,
            addr,
            "CreateIndex",
            json!({
                "vectorBucketName": BUCKET,
                "indexName": INDEX,
                "dataType": "float32",
                "dimension": 128,
                "distanceMetric": "cosine",
                "metadataConfiguration": {
                    "nonFilterableMetadataKeys": ["note"]
                }
            }),
        )
        .await
        .0,
        200
    );

    let encoded_bucket_arn = uri_encode(&bucket_arn);
    assert_eq!(
        send_signed(
            &client,
            addr,
            "POST",
            &format!("/tags/{encoded_bucket_arn}"),
            Some(
                json!({ "tags": { "env": "local-s3-ci", "suite": "provider" } })
                    .to_string()
                    .as_bytes()
            ),
        )
        .await
        .0,
        200
    );
    let (tag_status, _, tag_body) = send_signed(
        &client,
        addr,
        "GET",
        &format!("/tags/{encoded_bucket_arn}"),
        None,
    )
    .await;
    assert_eq!(tag_status, 200);
    assert_eq!(
        tag_body["tags"],
        json!({ "env": "local-s3-ci", "suite": "provider" })
    );

    let vectors: Vec<Value> = (0..6)
        .map(|i| {
            json!({
                "key": format!("vec-{i}"),
                "data": { "float32": make_vec(i) },
                "metadata": {
                    "score": (i * 10) as u64,
                    "note": format!("secret-note-{i}")
                }
            })
        })
        .collect();
    let put_body = json!({
        "vectorBucketName": BUCKET,
        "indexName": INDEX,
        "vectors": vectors,
        "clientToken": "local-s3-ct-1"
    });
    assert_eq!(
        rpc(&client, addr, "PutVectors", put_body.clone()).await.0,
        200
    );
    assert_eq!(rpc(&client, addr, "PutVectors", put_body).await.0, 200);
    assert_eq!(
        rpc(
            &client,
            addr,
            "PutVectors",
            json!({
                "vectorBucketName": BUCKET,
                "indexName": INDEX,
                "vectors": [{
                    "key": "vec-conflict",
                    "data": { "float32": make_vec(99) }
                }],
                "clientToken": "local-s3-ct-1"
            }),
        )
        .await
        .0,
        409
    );

    let (query_status, _, query_body) = rpc(
        &client,
        addr,
        "QueryVectors",
        json!({
            "vectorBucketName": BUCKET,
            "indexName": INDEX,
            "topK": 6,
            "queryVector": { "float32": make_vec(5) },
            "filter": { "score": { "$gte": 40 } },
            "returnMetadata": true
        }),
    )
    .await;
    assert_eq!(query_status, 200);
    let hits = query_body["vectors"].as_array().expect("query vectors");
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0]["key"], "vec-5");
    assert_eq!(hits[0]["metadata"]["note"], "secret-note-5");

    let (nf_status, nf_err, _) = rpc(
        &client,
        addr,
        "QueryVectors",
        json!({
            "vectorBucketName": BUCKET,
            "indexName": INDEX,
            "topK": 3,
            "queryVector": { "float32": make_vec(5) },
            "filter": { "note": "secret-note-5" }
        }),
    )
    .await;
    assert_eq!(nf_status, 400);
    assert_eq!(nf_err.as_deref(), Some("ValidationException"));

    let record = catalog.get_index(TENANT, BUCKET, INDEX).await.unwrap();
    let principal = checked(Principal::local(TENANT.into()));
    let writer = checked(
        engine
            .ensure_api_writer(&principal, &record.id, WRITER_OWNER)
            .await,
    );
    checked(engine.checkpoint(&principal, &record.id, &writer, 0).await);
    let compacted = checked(engine.compact_if_needed(&principal, &record.id).await)
        .expect("compaction after initial checkpoint should run");
    assert!(compacted.wal_floor > 0);

    let scanner = checked(OrphanScanner::new(
        encrypted_blobs,
        metadata.clone(),
        NAMESPACE,
    ));
    let now_ms = u64::try_from(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_millis(),
    )
    .unwrap();
    let scan = checked(scanner.scan_index(&record.id, now_ms).await);
    assert_eq!(scan.deleted, 0);

    let (get_status, _, get_body) = rpc(
        &client,
        addr,
        "GetVectors",
        json!({
            "vectorBucketName": BUCKET,
            "indexName": INDEX,
            "keys": ["vec-0", "vec-1", "vec-2", "vec-3", "vec-4", "vec-5"],
            "returnData": true,
            "returnMetadata": true
        }),
    )
    .await;
    assert_eq!(get_status, 200);
    assert_eq!(get_body["vectors"].as_array().unwrap().len(), 6);

    server.shutdown().await.unwrap();

    // Gate 4: Offline cold-restore recovery inventory lifecycle (plan -> capture -> verify) on VersityGW.
    let rec_metadata = Arc::new(
        checked(ObjectMetadata::new(
            scoped.clone(),
            NAMESPACE,
            Some(codec.clone()),
        ))
        .with_production_defaults()
        .with_collapsed_direct_wal(true),
    );
    let rec_catalog = Arc::new(checked(ObjectCatalog::new(
        scoped.clone(),
        NAMESPACE,
        Some(codec),
        rec_metadata.clone() as Arc<dyn Metadata>,
    )));
    let deps_sha256 = "b".repeat(64);
    let fenced_plan = checked(
        plan_offline_inventory(
            rec_metadata.as_ref(),
            rec_catalog.as_ref(),
            &Uuid::new_v4().to_string(),
            NAMESPACE,
            &Uuid::new_v4().to_string(),
            &deps_sha256,
            &[TENANT.to_owned()],
        )
        .await,
    );
    assert_eq!(fenced_plan.resource_count(), 1);
    assert!(matches!(
        capture_offline_inventory(rec_metadata.as_ref(), rec_catalog.as_ref(), &fenced_plan).await,
        Err(Error::RecoveryProtected)
    ));

    let rec_codec = Arc::new(EnvelopeCodec::new(Arc::new(checked(LocalKeyManager::new(
        RECOVERY_TENANT.into(),
        "local-s3-rec-kms".into(),
        SecretKey::new([43; 32]),
    )))));
    let clean_blobs = Arc::new(
        ObjectStoreBlob::new(scoped.clone())
            .with_encryption(rec_codec.clone())
            .with_conditional_blobs(),
    );
    let clean_metadata = Arc::new(
        checked(ObjectMetadata::new(
            scoped.clone(),
            NAMESPACE,
            Some(rec_codec.clone()),
        ))
        .with_production_defaults()
        .with_collapsed_direct_wal(true),
    );
    let clean_catalog = Arc::new(checked(ObjectCatalog::new(
        scoped,
        NAMESPACE,
        Some(rec_codec),
        clean_metadata.clone() as Arc<dyn Metadata>,
    )));

    clean_catalog
        .create_bucket(RECOVERY_TENANT, "recovery-bucket")
        .await
        .unwrap();
    let rec_index = clean_catalog
        .create_index(
            RECOVERY_TENANT,
            "recovery-bucket",
            "recovery-idx",
            &IndexSchema {
                version: FORMAT_VERSION,
                dimension: 128,
                metric: Metric::Cosine,
            },
        )
        .await
        .unwrap();
    {
        let rec_engine = checked(Engine::with_limits(
            clean_metadata.clone(),
            clean_blobs,
            EngineLimits::default(),
        ));
        let rec_principal = checked(Principal::local(RECOVERY_TENANT.into()));
        let rec_writer = checked(
            rec_engine
                .ensure_api_writer(&rec_principal, &rec_index.id, WRITER_OWNER)
                .await,
        );
        let rec_muts: Vec<Mutation> = (0..2)
            .map(|i| Mutation::Upsert {
                document: Document {
                    key: format!("rec-vec-{i}"),
                    vector: make_vec(i),
                    metadata: BTreeMap::new(),
                    text: None,
                },
            })
            .collect();
        checked(
            rec_engine
                .apply(
                    &rec_principal,
                    &rec_index.id,
                    &rec_writer,
                    "gate4-seed",
                    rec_muts,
                )
                .await,
        );
        checked(
            rec_engine
                .checkpoint(&rec_principal, &rec_index.id, &rec_writer, 0)
                .await,
        );
    }

    let lineage = Uuid::new_v4().to_string();
    let point_id = Uuid::new_v4().to_string();
    let plan = checked(
        plan_offline_inventory(
            clean_metadata.as_ref(),
            clean_catalog.as_ref(),
            &lineage,
            NAMESPACE,
            &point_id,
            &deps_sha256,
            &[RECOVERY_TENANT.to_owned()],
        )
        .await,
    );
    assert_eq!(plan.resource_count(), 1);
    let parsed_plan = checked(InventoryPlan::from_json(
        &serde_json::to_vec(&plan).unwrap(),
    ));
    let bundle = checked(
        capture_offline_inventory(
            clean_metadata.as_ref(),
            clean_catalog.as_ref(),
            &parsed_plan,
        )
        .await,
    );
    assert_eq!(bundle.captures().len(), 1);
    let parsed_bundle = checked(UnverifiedCaptureBundle::from_json(
        &serde_json::to_vec(&bundle).unwrap(),
    ));
    checked(
        verify_capture_inventory(
            clean_metadata.as_ref(),
            clean_catalog.as_ref(),
            parsed_bundle.plan(),
            parsed_bundle.captures(),
        )
        .await,
    );
    println!(
        "LOCAL_S3_PROVIDER_SUMMARY prefix={prefix} wal_floor={} recovery_captures={}",
        compacted.wal_floor,
        parsed_bundle.captures().len(),
    );
}

#[test]
fn local_s3_endpoint_guard_rejects_remote_urls() {
    for bad in [
        "https://sfo3.digitaloceanspaces.com",
        "https://s3.us-east-1.amazonaws.com",
        "http://192.0.2.10:4900",
        "http://local-s3.internal:4900",
        "https://127.0.0.1:4900",
    ] {
        assert!(
            validate_local_endpoint(bad).is_err(),
            "endpoint guard must reject {bad}"
        );
    }
    for good in ["http://127.0.0.1:4900", "http://localhost:4900"] {
        assert!(
            validate_local_endpoint(good).is_ok(),
            "endpoint guard must accept {good}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires local S3 backend via scripts/local-s3.sh up and S3SEARCH_LOCAL_S3_TESTS=1"]
async fn local_s3_provider_qualifies_conditional_writes_and_recovery() {
    assert_eq!(
        std::env::var("S3SEARCH_LOCAL_S3_TESTS").as_deref(),
        Ok("1"),
        "local S3 qualification requires S3SEARCH_LOCAL_S3_TESTS=1"
    );
    let endpoint = env_or("S3SEARCH_ENDPOINT", DEFAULT_ENDPOINT);
    validate_local_endpoint(&endpoint).expect("local S3 test must target loopback HTTP only");
    let region = env_or("S3SEARCH_REGION", DEFAULT_REGION);
    let bucket = env_or("S3SEARCH_BUCKET", DEFAULT_BUCKET);
    let access_key_id = env_or("S3SEARCH_ACCESS_KEY_ID", DEFAULT_ACCESS_KEY);
    let secret_access_key = env_or("S3SEARCH_SECRET_ACCESS_KEY", DEFAULT_SECRET_KEY);

    let provider = checked(
        s3v_objstore::ObjectStoreBlob::s3(S3Config {
            endpoint,
            region,
            bucket,
            access_key_id,
            secret_access_key,
            allow_http: true,
            virtual_hosted_style: false,
        })
        .map_err(Error::from),
    );
    let raw_store = provider.conditional_backend();
    let prefix = format!("local-s3-provider-tests/{}", Uuid::new_v4());
    let scoped: Arc<dyn ObjectStore> =
        Arc::new(PrefixStore::new(raw_store.clone(), prefix.as_str()));

    let outcome =
        tokio::time::timeout(Duration::from_secs(90), run_local_s3_gates(scoped, &prefix)).await;
    cleanup_prefix(&raw_store, &prefix).await;
    outcome.expect("local S3 qualification exceeded 90-second watchdog");
}
