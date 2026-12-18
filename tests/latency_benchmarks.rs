//! Deterministic latency benchmark suite (`#[ignore]` release targets).
//!
//! Run on Linux in `--release`:
//!   `cargo test --locked --release --test latency_benchmarks -- --ignored --nocapture`

use hmac::{Hmac, KeyInit, Mac};
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory, path::Path,
};
#[cfg(feature = "lexical-search")]
use s3search::{
    api::native::{NativeQueryBatchItem, NativeQueryMode, NativeQueryOptions, NativeQueryRequest},
    engine::ReadConsistency,
    text::FusionStrategy,
};
use s3search::{
    api::{
        Api, ApiConfig, NativeApi,
        native::{DEFAULT_INDEX_NAME, NamespaceRef},
        native_http::NativeApiServer,
    },
    auth::{LocalCredential, SigV4Verifier, SignedRequest},
    catalog::{Catalog, ObjectCatalog},
    crypto::{EnvelopeCodec, LocalKeyManager, SecretKey},
    demo_dataset::DemoDataset,
    engine::{Engine, EngineLimits, FlatCutTrainingOptions, Principal},
    metadata::{Metadata, object::ObjectMetadata},
    model::{Document, FORMAT_VERSION, IndexSchema, Metric, Mutation},
    object_runtime::{configure_int8_compact_candidates, configure_one_bit_compact_candidates},
    storage::ObjectStoreBlob,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashSet},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

const REGION: &str = "us-east-1";
const ACCOUNT_ID: &str = "123456789012";
const ACCESS_KEY: &str = "SYNTHETICBENCHKEY1";
const SECRET_KEY: &str = "synthetic-bench-secret-0001";

fn print_percentiles(label: &str, mut samples_us: Vec<f64>) {
    samples_us.sort_by(|a, b| a.total_cmp(b));
    let n = samples_us.len();
    let pct = |p: f64| -> f64 {
        let idx = ((n as f64 - 1.0) * p).round() as usize;
        samples_us[idx.min(n - 1)] / 1000.0
    };
    let mean_ms = (samples_us.iter().sum::<f64>() / n as f64) / 1000.0;
    println!(
        "BENCHMARK label={label} n={n} mean_ms={mean_ms:.3} p50_ms={:.3} p95_ms={:.3} p99_ms={:.3}",
        pct(0.50),
        pct(0.95),
        pct(0.99)
    );
}

fn unit_vector(dim: usize, seed: usize) -> Vec<f32> {
    let mut vec = vec![0.01f32; dim];
    vec[seed % dim] = 1.0;
    vec[(seed * 7 + 3) % dim] += 0.5;
    let norm: f32 = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
    for x in &mut vec {
        *x /= norm;
    }
    vec
}

fn mac(key: &[u8], data: &[u8]) -> Vec<u8> {
    let mut m = Hmac::<Sha256>::new_from_slice(key).unwrap();
    m.update(data);
    m.finalize().into_bytes().to_vec()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn build_signed_native_query(
    host: &str,
    service: &str,
    target: &str,
    body: &[u8],
) -> (Vec<(String, String)>, i64) {
    let now = time::OffsetDateTime::now_utc();
    let date = format!("{:04}{:02}{:02}", now.year(), now.month() as u8, now.day());
    let stamp = format!(
        "{date}T{:02}{:02}{:02}Z",
        now.hour(),
        now.minute(),
        now.second()
    );
    let payload_hash = hex(&Sha256::digest(body));
    let header_map = BTreeMap::from([
        ("content-type".to_owned(), "application/json".to_owned()),
        ("host".to_owned(), host.to_owned()),
        ("x-amz-content-sha256".to_owned(), payload_hash.clone()),
        ("x-amz-date".to_owned(), stamp.clone()),
    ]);
    let signed_headers = "content-type;host;x-amz-content-sha256;x-amz-date";
    let mut canonical = format!("POST\n{target}\n\n");
    for (k, v) in &header_map {
        canonical.push_str(k);
        canonical.push(':');
        canonical.push_str(v);
        canonical.push('\n');
    }
    canonical.push('\n');
    canonical.push_str(signed_headers);
    canonical.push('\n');
    canonical.push_str(&payload_hash);
    let scope = format!("{date}/{REGION}/{service}/aws4_request");
    let to_sign = format!(
        "AWS4-HMAC-SHA256\n{stamp}\n{scope}\n{}",
        hex(&Sha256::digest(canonical.as_bytes()))
    );
    let k_date = mac(format!("AWS4{SECRET_KEY}").as_bytes(), date.as_bytes());
    let k_region = mac(&k_date, REGION.as_bytes());
    let k_service = mac(&k_region, service.as_bytes());
    let k_signing = mac(&k_service, b"aws4_request");
    let sig = hex(&mac(&k_signing, to_sign.as_bytes()));
    let auth = format!(
        "AWS4-HMAC-SHA256 Credential={ACCESS_KEY}/{scope}, SignedHeaders={signed_headers}, Signature={sig}"
    );
    let mut headers: Vec<(String, String)> = header_map.into_iter().collect();
    headers.push(("authorization".into(), auth));
    (headers, now.unix_timestamp())
}

#[tokio::test]
#[ignore = "deterministic latency benchmark; run in release mode"]
async fn bench_warm_768d_cosine_ann_latency() {
    let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
    let ns = "bench-768d";
    let metadata = Arc::new(
        ObjectMetadata::new(store.clone(), ns, None)
            .unwrap()
            .with_production_defaults()
            .with_collapsed_direct_wal(true),
    );
    let catalog = Arc::new(
        ObjectCatalog::new(
            store.clone(),
            ns,
            None,
            metadata.clone() as Arc<dyn Metadata>,
        )
        .unwrap(),
    );
    let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
    let mut flat = FlatCutTrainingOptions::default();
    flat.trainer.target_posting_bytes = 128 * 1024;
    let engine = Arc::new(
        Engine::with_limits(
            metadata,
            blobs,
            EngineLimits {
                operations: 64,
                cpu_tasks: 8,
                background_operations: 4,
            },
        )
        .unwrap()
        .with_checkpoint_cache_policy(64 * 1024 * 1024, true)
        .with_shared_checkpoint_loads(true)
        .with_vector_only_checkpoints(true)
        .with_scaled_flat_centroids(flat)
        .unwrap()
        .with_centroid_probes(50)
        .with_publication_writer_schema(true),
    );
    let api = Arc::new(
        Api::new(
            engine.clone(),
            catalog.clone(),
            ApiConfig {
                region: REGION.into(),
                account_id: ACCOUNT_ID.into(),
                writer_owner: "bench-writer".into(),
            },
        )
        .unwrap(),
    );

    let tenant = "bench-tenant";
    let bucket = "bench-bucket";
    let index = "cosine-768";
    let principal = Principal::local(tenant.into()).unwrap();
    catalog.create_bucket(tenant, bucket).await.unwrap();
    let record = catalog
        .create_index(
            tenant,
            bucket,
            index,
            &IndexSchema {
                version: FORMAT_VERSION,
                dimension: 768,
                metric: Metric::Cosine,
            },
        )
        .await
        .unwrap();
    let writer = engine
        .ensure_api_writer(&principal, &record.id, "bench-writer")
        .await
        .unwrap();

    let mut expected_generation = 0u64;
    for chunk_start in (0..2_000).step_by(50) {
        let muts: Vec<Mutation> = (chunk_start..chunk_start + 50)
            .map(|i| Mutation::Upsert {
                document: Document {
                    key: format!("vec-{i:04}"),
                    vector: unit_vector(768, i),
                    metadata: BTreeMap::from([("bucket".into(), json!(i % 8))]),
                    text: None,
                },
            })
            .collect();
        engine
            .apply(
                &principal,
                &record.id,
                &writer,
                &format!("seed-{chunk_start:04}"),
                muts,
            )
            .await
            .unwrap();
        if (chunk_start + 50) % 500 == 0 {
            expected_generation = engine
                .checkpoint(&principal, &record.id, &writer, expected_generation)
                .await
                .unwrap()
                .generation;
            engine
                .compact_if_needed(&principal, &record.id)
                .await
                .unwrap();
        }
    }

    // Warm caches.
    for i in 0..5 {
        let req = serde_json::to_vec(&json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "topK": 10,
            "queryVector": { "float32": unit_vector(768, i) },
            "returnDistance": true,
            "returnMetadata": true
        }))
        .unwrap();
        let resp = api.dispatch(&principal, "QueryVectors", &req).await;
        assert_eq!(resp.status, 200);
    }

    let mut samples = Vec::with_capacity(64);
    for i in 0..64 {
        let req = serde_json::to_vec(&json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "topK": 10,
            "queryVector": { "float32": unit_vector(768, i + 100) },
            "returnDistance": true,
            "returnMetadata": true
        }))
        .unwrap();
        let start = Instant::now();
        let resp = api.dispatch(&principal, "QueryVectors", &req).await;
        let elapsed_us = start.elapsed().as_secs_f64() * 1_000_000.0;
        assert_eq!(resp.status, 200);
        samples.push(elapsed_us);
    }
    print_percentiles("warm_768d_cosine_ann_query_vectors", samples);
}

#[tokio::test]
#[ignore = "deterministic latency benchmark; run in release mode"]
async fn bench_packed_key_lookup_latency() {
    let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
    let ns = "bench-get";
    let metadata = Arc::new(
        ObjectMetadata::new(store.clone(), ns, None)
            .unwrap()
            .with_production_defaults()
            .with_collapsed_direct_wal(true),
    );
    let catalog = Arc::new(
        ObjectCatalog::new(
            store.clone(),
            ns,
            None,
            metadata.clone() as Arc<dyn Metadata>,
        )
        .unwrap(),
    );
    let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
    let engine = Arc::new(
        Engine::with_limits(
            metadata,
            blobs,
            EngineLimits {
                operations: 64,
                cpu_tasks: 8,
                background_operations: 4,
            },
        )
        .unwrap()
        .with_checkpoint_cache_policy(32 * 1024 * 1024, true)
        .with_shared_checkpoint_loads(true)
        .with_vector_only_checkpoints(true),
    );
    let api = Arc::new(
        Api::new(
            engine.clone(),
            catalog.clone(),
            ApiConfig {
                region: REGION.into(),
                account_id: ACCOUNT_ID.into(),
                writer_owner: "bench-get-writer".into(),
            },
        )
        .unwrap(),
    );

    let tenant = "bench-tenant";
    let bucket = "bench-get-bucket";
    let index = "packed-128";
    let principal = Principal::local(tenant.into()).unwrap();
    catalog.create_bucket(tenant, bucket).await.unwrap();
    let record = catalog
        .create_index(
            tenant,
            bucket,
            index,
            &IndexSchema {
                version: FORMAT_VERSION,
                dimension: 128,
                metric: Metric::Cosine,
            },
        )
        .await
        .unwrap();
    let writer = engine
        .ensure_api_writer(&principal, &record.id, "bench-get-writer")
        .await
        .unwrap();

    let mut expected_generation = 0u64;
    for chunk_start in (0..1_200).step_by(200) {
        let muts: Vec<Mutation> = (chunk_start..chunk_start + 200)
            .map(|i| Mutation::Upsert {
                document: Document {
                    key: format!("key-{i:04}"),
                    vector: unit_vector(128, i),
                    metadata: BTreeMap::from([("group".into(), json!(i % 10))]),
                    text: None,
                },
            })
            .collect();
        engine
            .apply(
                &principal,
                &record.id,
                &writer,
                &format!("seed-{chunk_start:04}"),
                muts,
            )
            .await
            .unwrap();
        if (chunk_start + 200) % 600 == 0 {
            expected_generation = engine
                .checkpoint(&principal, &record.id, &writer, expected_generation)
                .await
                .unwrap()
                .generation;
            engine
                .compact_if_needed(&principal, &record.id)
                .await
                .unwrap();
        }
    }

    let warm_req = serde_json::to_vec(&json!({
        "vectorBucketName": bucket,
        "indexName": index,
        "keys": ["key-0001", "key-0500", "key-1100"],
        "returnData": true,
        "returnMetadata": true
    }))
    .unwrap();
    assert_eq!(
        api.dispatch(&principal, "GetVectors", &warm_req)
            .await
            .status,
        200
    );

    let mut samples = Vec::with_capacity(100);
    for i in 0..100 {
        let base = (i * 11) % 1190;
        let keys: Vec<String> = (base..base + 10).map(|k| format!("key-{k:04}")).collect();
        let req = serde_json::to_vec(&json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "keys": keys,
            "returnData": true,
            "returnMetadata": true
        }))
        .unwrap();
        let start = Instant::now();
        let resp = api.dispatch(&principal, "GetVectors", &req).await;
        let elapsed_us = start.elapsed().as_secs_f64() * 1_000_000.0;
        assert_eq!(resp.status, 200);
        samples.push(elapsed_us);
    }
    print_percentiles("packed_get_vectors_10_keys", samples);
}

#[cfg(feature = "lexical-search")]
#[tokio::test]
#[ignore = "deterministic latency benchmark; run in release mode"]
async fn bench_native_lexical_and_hybrid_latency() {
    let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
    let ns = "bench-hybrid";
    let metadata = Arc::new(
        ObjectMetadata::new(store.clone(), ns, None)
            .unwrap()
            .with_production_defaults()
            .with_collapsed_direct_wal(true),
    );
    let catalog = Arc::new(
        ObjectCatalog::new(
            store.clone(),
            ns,
            None,
            metadata.clone() as Arc<dyn Metadata>,
        )
        .unwrap(),
    );
    let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
    let engine = Arc::new(
        Engine::with_limits(
            metadata,
            blobs,
            EngineLimits {
                operations: 64,
                cpu_tasks: 8,
                background_operations: 4,
            },
        )
        .unwrap()
        .with_checkpoint_cache_policy(32 * 1024 * 1024, true)
        .with_shared_checkpoint_loads(true)
        .with_vector_only_checkpoints(true)
        .with_centroid_blocks(true)
        .with_centroid_probes(16),
    );
    let api = Arc::new(
        Api::new(
            engine.clone(),
            catalog,
            ApiConfig {
                region: REGION.into(),
                account_id: ACCOUNT_ID.into(),
                writer_owner: "bench-hybrid-writer".into(),
            },
        )
        .unwrap(),
    );
    let native = NativeApi::new(api);
    let principal = Principal::local("bench-tenant".into()).unwrap();
    let ns_ref = NamespaceRef {
        namespace: "hybrid-ns".into(),
        index: DEFAULT_INDEX_NAME.into(),
    };
    let record = native
        .create_namespace(
            &principal,
            &ns_ref,
            &IndexSchema {
                version: FORMAT_VERSION,
                dimension: 128,
                metric: Metric::Cosine,
            },
        )
        .await
        .unwrap();
    for chunk_start in (0..1_000).step_by(200) {
        let docs: Vec<Document> = (chunk_start..chunk_start + 200)
            .map(|i| Document {
                key: format!("doc-{i:04}"),
                vector: unit_vector(128, i),
                metadata: BTreeMap::from([(
                    "tier".into(),
                    json!(if i % 2 == 0 { "pro" } else { "free" }),
                )]),
                text: Some(format!(
                    "distributed object vector search cluster shard {} ranking benchmark",
                    i % 50
                )),
            })
            .collect();
        native
            .upsert(
                &principal,
                s3search::api::native::NativeUpsertRequest {
                    namespace: ns_ref.clone(),
                    documents: docs,
                    idempotency_key: None,
                },
            )
            .await
            .unwrap();
    }
    let writer = engine
        .ensure_api_writer(&principal, &record.id, "bench-hybrid-writer")
        .await
        .unwrap();
    engine
        .checkpoint(&principal, &record.id, &writer, 0)
        .await
        .unwrap();
    engine
        .compact_if_needed(&principal, &record.id)
        .await
        .unwrap();

    // Warm TextIndex & SnapshotCache.
    let _ = native
        .query(
            &principal,
            NativeQueryRequest {
                namespace: ns_ref.clone(),
                mode: NativeQueryMode::Hybrid,
                vector: Some(unit_vector(128, 10)),
                text_query: Some("object vector shard 10".into()),
                top_k: 10,
                filter: None,
                fusion: FusionStrategy::default(),
                include_vector: false,
                include_metadata: true,
                include_text: true,
            },
        )
        .await
        .unwrap();

    let mut lex_samples = Vec::with_capacity(64);
    let mut hyb_samples = Vec::with_capacity(64);
    for i in 0..64 {
        let term = format!("distributed object shard {}", i % 50);
        let start = Instant::now();
        let lex = native
            .query(
                &principal,
                NativeQueryRequest {
                    namespace: ns_ref.clone(),
                    mode: NativeQueryMode::Lexical,
                    vector: None,
                    text_query: Some(term.clone()),
                    top_k: 10,
                    filter: None,
                    fusion: FusionStrategy::default(),
                    include_vector: false,
                    include_metadata: true,
                    include_text: true,
                },
            )
            .await
            .unwrap();
        lex_samples.push(start.elapsed().as_secs_f64() * 1_000_000.0);
        assert!(!lex.hits.is_empty());

        let start = Instant::now();
        let hyb = native
            .query(
                &principal,
                NativeQueryRequest {
                    namespace: ns_ref.clone(),
                    mode: NativeQueryMode::Hybrid,
                    vector: Some(unit_vector(128, i)),
                    text_query: Some(term),
                    top_k: 10,
                    filter: None,
                    fusion: FusionStrategy::Rrf { k: 60 },
                    include_vector: false,
                    include_metadata: true,
                    include_text: true,
                },
            )
            .await
            .unwrap();
        hyb_samples.push(start.elapsed().as_secs_f64() * 1_000_000.0);
        assert!(!hyb.hits.is_empty());
    }
    print_percentiles("native_lexical_warm_hydrated", lex_samples);
    print_percentiles("native_hybrid_warm_hydrated", hyb_samples);
}

#[tokio::test]
#[ignore = "deterministic latency benchmark; run in release mode"]
async fn bench_sigv4_auth_and_http_dispatch_latency() {
    let verifier = Arc::new(
        SigV4Verifier::new(
            REGION.into(),
            vec![LocalCredential {
                access_key: ACCESS_KEY.into(),
                secret_key: SECRET_KEY.into(),
                tenant: "bench-tenant".into(),
            }],
        )
        .unwrap(),
    );
    let query_payload = serde_json::to_vec(&json!({
        "mode": "vector",
        "vector": unit_vector(64, 1),
        "top_k": 5,
        "include_metadata": true
    }))
    .unwrap();
    let (auth_headers, auth_now) = build_signed_native_query(
        "127.0.0.1:4900",
        "s3search",
        "/v1/namespaces/bench-ns/query",
        &query_payload,
    );
    // Warm signing key cache.
    verifier
        .verify_native(
            SignedRequest {
                method: "POST",
                target: "/v1/namespaces/bench-ns/query",
                headers: &auth_headers,
                body: &query_payload,
            },
            auth_now,
        )
        .unwrap();

    let mut sig_samples = Vec::with_capacity(500);
    for _ in 0..500 {
        let start = Instant::now();
        let auth = verifier
            .verify_native(
                SignedRequest {
                    method: "POST",
                    target: "/v1/namespaces/bench-ns/query",
                    headers: &auth_headers,
                    body: &query_payload,
                },
                auth_now,
            )
            .unwrap();
        sig_samples.push(start.elapsed().as_secs_f64() * 1_000_000.0);
        assert_eq!(auth.tenant, "bench-tenant");
    }
    print_percentiles("sigv4_verify_native_warm_key", sig_samples);

    let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
    let ns = "bench-http";
    let metadata = Arc::new(
        ObjectMetadata::new(store.clone(), ns, None)
            .unwrap()
            .with_production_defaults()
            .with_collapsed_direct_wal(true),
    );
    let catalog = Arc::new(
        ObjectCatalog::new(
            store.clone(),
            ns,
            None,
            metadata.clone() as Arc<dyn Metadata>,
        )
        .unwrap(),
    );
    let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
    let engine =
        Arc::new(Engine::new(metadata, blobs).with_checkpoint_cache_policy(16 * 1024 * 1024, true));
    let api = Arc::new(
        Api::new(
            engine,
            catalog,
            ApiConfig {
                region: REGION.into(),
                account_id: ACCOUNT_ID.into(),
                writer_owner: "bench-http-writer".into(),
            },
        )
        .unwrap(),
    );
    let native = NativeApi::new(api.clone());
    let principal = Principal::local("bench-tenant".into()).unwrap();
    let ns_ref = NamespaceRef {
        namespace: "bench-ns".into(),
        index: DEFAULT_INDEX_NAME.into(),
    };
    native
        .create_namespace(
            &principal,
            &ns_ref,
            &IndexSchema {
                version: FORMAT_VERSION,
                dimension: 64,
                metric: Metric::Cosine,
            },
        )
        .await
        .unwrap();
    let docs: Vec<Document> = (0..32)
        .map(|i| Document {
            key: format!("doc-{i:02}"),
            vector: unit_vector(64, i),
            metadata: BTreeMap::from([("id".into(), json!(i))]),
            text: None,
        })
        .collect();
    native
        .upsert(
            &principal,
            s3search::api::native::NativeUpsertRequest {
                namespace: ns_ref,
                documents: docs,
                idempotency_key: None,
            },
        )
        .await
        .unwrap();

    let server = NativeApiServer::bind("127.0.0.1:0".parse().unwrap(), true, api, verifier)
        .await
        .unwrap();
    let addr = server.local_addr();
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .build()
        .unwrap();
    let host = addr.to_string();

    let mut http_samples = Vec::with_capacity(100);
    for _ in 0..105 {
        let (headers, _) = build_signed_native_query(
            &host,
            "s3search",
            "/v1/namespaces/bench-ns/query",
            &query_payload,
        );
        let mut req = client.post(format!("http://{addr}/v1/namespaces/bench-ns/query"));
        for (k, v) in headers {
            req = req.header(k, v);
        }
        let start = Instant::now();
        let resp = req.body(query_payload.clone()).send().await.unwrap();
        let status = resp.status().as_u16();
        let bytes = resp.bytes().await.unwrap();
        let elapsed_us = start.elapsed().as_secs_f64() * 1_000_000.0;
        assert_eq!(status, 200);
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["hits"].as_array().unwrap().len(), 5);
        http_samples.push(elapsed_us);
    }
    // Discard 5 warmup iterations before summarizing.
    print_percentiles("native_http_loopback_query", http_samples.split_off(5));
    server.shutdown().await.unwrap();
}

fn summarize_us(samples_us: &mut [f64]) -> (f64, f64, f64, f64, f64) {
    samples_us.sort_by(|a, b| a.total_cmp(b));
    let n = samples_us.len();
    let pct = |p: f64| -> f64 {
        let idx = ((n as f64 - 1.0) * p).round() as usize;
        samples_us[idx.min(n - 1)] / 1000.0
    };
    let mean_ms = (samples_us.iter().sum::<f64>() / n as f64) / 1000.0;
    let max_ms = samples_us[n - 1] / 1000.0;
    (mean_ms, pct(0.50), pct(0.95), pct(0.99), max_ms)
}

fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn dense_unit_vector(dim: usize, seed: u64) -> Vec<f32> {
    let mut vec = Vec::with_capacity(dim);
    let mut sum_sq = 0.0f64;
    for d in 0..dim {
        let bits = mix64(
            seed.wrapping_mul(0x517c_c1b7_2722_0a95)
                .wrapping_add(d as u64),
        );
        let val = ((bits >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0;
        sum_sq += val * val;
        vec.push(val as f32);
    }
    let inv = 1.0f32 / (sum_sq.sqrt() as f32);
    for x in &mut vec {
        *x *= inv;
    }
    vec
}

fn normalize_weighted(a: &[f32], wa: f32, b: &[f32], wb: f32) -> Vec<f32> {
    let mut out: Vec<f32> = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| wa * x + wb * y)
        .collect();
    let norm: f64 = out
        .iter()
        .map(|v| f64::from(*v) * f64::from(*v))
        .sum::<f64>()
        .sqrt();
    let inv = (1.0 / norm) as f32;
    for x in &mut out {
        *x *= inv;
    }
    out
}

fn clustered_unit_vector(dim: usize, seed: usize) -> Vec<f32> {
    let center = dense_unit_vector(dim, (seed % 8) as u64);
    let noise = dense_unit_vector(dim, 1_000 + seed as u64);
    normalize_weighted(&center, 0.85, &noise, 0.15)
}

fn clustered_query_vector(dim: usize, q: usize) -> Vec<f32> {
    let center = dense_unit_vector(dim, (q % 8) as u64);
    let noise = dense_unit_vector(dim, 100_000 + q as u64);
    normalize_weighted(&center, 0.82, &noise, 0.18)
}

fn brute_force_cosine_top_k(corpus: &[Vec<f32>], query: &[f32], k: usize) -> HashSet<String> {
    let query_norm = query
        .iter()
        .map(|b| f64::from(*b) * f64::from(*b))
        .sum::<f64>()
        .sqrt();
    let mut scored: Vec<(usize, f64)> = corpus
        .iter()
        .enumerate()
        .map(|(idx, vec)| {
            let mut dot = 0.0f64;
            let mut vec_norm_sq = 0.0f64;
            for (a, b) in vec.iter().zip(query.iter()) {
                let fa = f64::from(*a);
                let fb = f64::from(*b);
                dot += fa * fb;
                vec_norm_sq += fa * fa;
            }
            let dist = 1.0 - dot / (vec_norm_sq.sqrt() * query_norm);
            (idx, dist)
        })
        .collect();
    scored.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    scored
        .into_iter()
        .take(k)
        .map(|(idx, _)| format!("vec-{idx:04}"))
        .collect()
}

#[derive(Debug)]
struct CountingStore {
    inner: Arc<dyn ObjectStore>,
    bytes_read: AtomicU64,
    checkpoint_bytes_read: AtomicU64,
    #[cfg(feature = "lexical-search")]
    gets: AtomicU64,
    #[cfg(feature = "lexical-search")]
    canonical_page_bytes_read: AtomicU64,
}

impl CountingStore {
    fn new(inner: Arc<dyn ObjectStore>) -> Self {
        Self {
            inner,
            bytes_read: AtomicU64::new(0),
            checkpoint_bytes_read: AtomicU64::new(0),
            #[cfg(feature = "lexical-search")]
            gets: AtomicU64::new(0),
            #[cfg(feature = "lexical-search")]
            canonical_page_bytes_read: AtomicU64::new(0),
        }
    }

    fn reset(&self) {
        self.bytes_read.store(0, Ordering::SeqCst);
        self.checkpoint_bytes_read.store(0, Ordering::SeqCst);
        #[cfg(feature = "lexical-search")]
        {
            self.gets.store(0, Ordering::SeqCst);
            self.canonical_page_bytes_read.store(0, Ordering::SeqCst);
        }
    }
}

impl std::fmt::Display for CountingStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CountingStore")
    }
}

#[async_trait::async_trait]
impl ObjectStore for CountingStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        let result = self.inner.get_opts(location, options).await?;
        let read = result.range.end.saturating_sub(result.range.start);
        self.bytes_read.fetch_add(read, Ordering::SeqCst);
        let path = location.as_ref();
        if path.split('/').nth(5) == Some("checkpoints") {
            self.checkpoint_bytes_read.fetch_add(read, Ordering::SeqCst);
        }
        #[cfg(feature = "lexical-search")]
        {
            self.gets.fetch_add(1, Ordering::SeqCst);
            if path.contains("/records/") || path.contains("/packed-records/") {
                self.canonical_page_bytes_read
                    .fetch_add(read, Ordering::SeqCst);
            }
        }
        Ok(result)
    }

    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&Path>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        opts: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, opts).await
    }
}

#[derive(Debug)]
struct DelayedStore {
    inner: Arc<dyn ObjectStore>,
    rtt: Duration,
}

impl std::fmt::Display for DelayedStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DelayedStore")
    }
}

#[async_trait::async_trait]
impl ObjectStore for DelayedStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        tokio::time::sleep(self.rtt).await;
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        tokio::time::sleep(self.rtt).await;
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        tokio::time::sleep(self.rtt).await;
        self.inner.get_opts(location, options).await
    }

    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&Path>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        tokio::time::sleep(self.rtt).await;
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        opts: CopyOptions,
    ) -> object_store::Result<()> {
        tokio::time::sleep(self.rtt).await;
        self.inner.copy_opts(from, to, opts).await
    }
}

async fn run_768d_cosine_arm(label: &str, int8_local_rerank: bool) {
    let store = Arc::new(CountingStore::new(Arc::new(InMemory::new())));
    let ns = format!("bench-{label}");
    let metadata = Arc::new(
        ObjectMetadata::new(store.clone(), &ns, None)
            .unwrap()
            .with_production_defaults()
            .with_collapsed_direct_wal(true),
    );
    let catalog = Arc::new(
        ObjectCatalog::new(
            store.clone(),
            &ns,
            None,
            metadata.clone() as Arc<dyn Metadata>,
        )
        .unwrap(),
    );
    let blobs = Arc::new(ObjectStoreBlob::new(store.clone()).with_conditional_blobs());

    let build_engine = |cache_bytes: usize| {
        let base = Engine::with_limits(
            metadata.clone(),
            blobs.clone(),
            EngineLimits {
                operations: 64,
                cpu_tasks: 8,
                background_operations: 4,
            },
        )
        .unwrap()
        .with_checkpoint_cache_policy(cache_bytes, true)
        .with_shared_checkpoint_loads(true)
        .with_centroid_probes(4);
        if int8_local_rerank {
            configure_int8_compact_candidates(
                base.with_vector_only_checkpoints(true)
                    .with_centroid_blocks(true),
                Some(64),
                true,
            )
        } else {
            let mut flat = FlatCutTrainingOptions::default();
            flat.trainer.target_posting_bytes = 768 * 1024;
            base.with_scaled_flat_centroids(flat).unwrap()
        }
    };

    let seed_engine = Arc::new(build_engine(32 * 1024 * 1024));
    let tenant = "bench-tenant";
    let bucket = "bench-bucket";
    let index = "cosine-768";
    let principal = Principal::local(tenant.into()).unwrap();
    catalog.create_bucket(tenant, bucket).await.unwrap();
    let record = catalog
        .create_index(
            tenant,
            bucket,
            index,
            &IndexSchema {
                version: FORMAT_VERSION,
                dimension: 768,
                metric: Metric::Cosine,
            },
        )
        .await
        .unwrap();
    let writer = seed_engine
        .ensure_api_writer(&principal, &record.id, "bench-writer")
        .await
        .unwrap();

    let corpus: Vec<Vec<f32>> = (0..2_000).map(|i| clustered_unit_vector(768, i)).collect();
    let mut expected_generation = 0u64;
    for chunk_start in (0..2_000).step_by(50) {
        let muts: Vec<Mutation> = (chunk_start..chunk_start + 50)
            .map(|i| Mutation::Upsert {
                document: Document {
                    key: format!("vec-{i:04}"),
                    vector: corpus[i].clone(),
                    metadata: BTreeMap::from([("cluster".into(), json!(i % 8))]),
                    text: None,
                },
            })
            .collect();
        seed_engine
            .apply(
                &principal,
                &record.id,
                &writer,
                &format!("seed-{chunk_start:04}"),
                muts,
            )
            .await
            .unwrap();
        if (chunk_start + 50) % 500 == 0 {
            expected_generation = seed_engine
                .checkpoint(&principal, &record.id, &writer, expected_generation)
                .await
                .unwrap()
                .generation;
            seed_engine
                .compact_if_needed(&principal, &record.id)
                .await
                .unwrap();
        }
    }
    drop(seed_engine);

    // Fresh query engine starts with an empty RAM cache so cold_bytes measures exact cold read cost.
    let query_engine = Arc::new(build_engine(32 * 1024 * 1024));
    let api = Arc::new(
        Api::new(
            query_engine,
            catalog,
            ApiConfig {
                region: REGION.into(),
                account_id: ACCOUNT_ID.into(),
                writer_owner: "bench-writer".into(),
            },
        )
        .unwrap(),
    );

    store.bytes_read.store(0, Ordering::SeqCst);
    let cold_req = serde_json::to_vec(&json!({
        "vectorBucketName": bucket,
        "indexName": index,
        "topK": 10,
        "queryVector": { "float32": clustered_query_vector(768, 999) },
        "returnDistance": true,
        "returnMetadata": true
    }))
    .unwrap();
    let cold_resp = api.dispatch(&principal, "QueryVectors", &cold_req).await;
    assert_eq!(cold_resp.status, 200);
    let cold_bytes = store.bytes_read.load(Ordering::SeqCst);

    for i in 0..4 {
        let req = serde_json::to_vec(&json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "topK": 10,
            "queryVector": { "float32": clustered_query_vector(768, i + 500) },
            "returnDistance": true,
            "returnMetadata": true
        }))
        .unwrap();
        let resp = api.dispatch(&principal, "QueryVectors", &req).await;
        assert_eq!(resp.status, 200);
    }

    let mut samples = Vec::with_capacity(32);
    let mut recall_sum = 0.0f64;
    for q in 0..32 {
        let query = clustered_query_vector(768, q);
        let expected = brute_force_cosine_top_k(&corpus, &query, 10);
        let req = serde_json::to_vec(&json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "topK": 10,
            "queryVector": { "float32": query },
            "returnDistance": true,
            "returnMetadata": true
        }))
        .unwrap();
        let start = Instant::now();
        let resp = api.dispatch(&principal, "QueryVectors", &req).await;
        let elapsed_us = start.elapsed().as_secs_f64() * 1_000_000.0;
        assert_eq!(resp.status, 200);
        samples.push(elapsed_us);
        let hits = resp.body["vectors"].as_array().unwrap();
        assert_eq!(hits.len(), 10);
        let overlap = hits
            .iter()
            .filter(|h| h["key"].as_str().is_some_and(|key| expected.contains(key)))
            .count();
        recall_sum += overlap as f64 / 10.0;
    }
    let recall_at_10 = recall_sum / 32.0;
    assert!(
        recall_at_10 >= 0.90,
        "{label} recall@10 dropped below 0.90: {recall_at_10:.4}"
    );
    let (mean_ms, p50_ms, p95_ms, p99_ms, _max_ms) = summarize_us(&mut samples);
    println!(
        "BENCHMARK label={label} n=32 cold_bytes={cold_bytes} warm_mean_ms={mean_ms:.3} warm_p50_ms={p50_ms:.3} warm_p95_ms={p95_ms:.3} warm_p99_ms={p99_ms:.3} recall_at_10={recall_at_10:.4}"
    );
}

#[tokio::test]
#[ignore = "deterministic latency benchmark; run in release mode"]
async fn bench_768d_cosine_int8_vs_full_precision() {
    run_768d_cosine_arm("cosine768_full_precision", false).await;
    run_768d_cosine_arm("cosine768_int8_local_rerank", true).await;
}

async fn run_collapsed_rollup_write_arm(label: &str, async_rollup: bool) {
    let store = Arc::new(DelayedStore {
        inner: Arc::new(InMemory::new()),
        rtt: Duration::from_millis(15),
    });
    let ns = format!("bench-{label}");
    let metadata = Arc::new(
        ObjectMetadata::new(store.clone(), &ns, None)
            .unwrap()
            .with_production_defaults()
            .with_collapsed_direct_wal(true)
            .with_collapsed_rollup_interval(8)
            .with_async_collapsed_rollup(async_rollup),
    );
    let catalog = Arc::new(
        ObjectCatalog::new(
            store.clone(),
            &ns,
            None,
            metadata.clone() as Arc<dyn Metadata>,
        )
        .unwrap(),
    );
    let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
    let engine = Arc::new(
        Engine::with_limits(
            metadata,
            blobs,
            EngineLimits {
                operations: 64,
                cpu_tasks: 8,
                background_operations: 4,
            },
        )
        .unwrap()
        .with_checkpoint_cache_policy(16 * 1024 * 1024, true),
    );
    let api = Arc::new(
        Api::new(
            engine,
            catalog,
            ApiConfig {
                region: REGION.into(),
                account_id: ACCOUNT_ID.into(),
                writer_owner: "bench-writer".into(),
            },
        )
        .unwrap(),
    );
    let tenant = "bench-tenant";
    let bucket = "bench-bucket";
    let index = "collapsed-128";
    let principal = Principal::local(tenant.into()).unwrap();
    assert_eq!(
        api.dispatch(
            &principal,
            "CreateVectorBucket",
            &serde_json::to_vec(&json!({ "vectorBucketName": bucket })).unwrap(),
        )
        .await
        .status,
        200
    );
    assert_eq!(
        api.dispatch(
            &principal,
            "CreateIndex",
            &serde_json::to_vec(&json!({
                "vectorBucketName": bucket,
                "indexName": index,
                "dataType": "float32",
                "dimension": 128,
                "distanceMetric": "cosine"
            }))
            .unwrap(),
        )
        .await
        .status,
        200
    );

    // Warm writer lease and seal 1 initial cut (8 writes) before timing 32 sequential PutVectors.
    for w in 0..8 {
        let req = serde_json::to_vec(&json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "vectors": [{
                "key": format!("warm-{w:02}"),
                "data": { "float32": unit_vector(128, w) },
                "metadata": { "phase": "warmup" }
            }]
        }))
        .unwrap();
        assert_eq!(
            api.dispatch(&principal, "PutVectors", &req).await.status,
            200
        );
    }

    let mut samples = Vec::with_capacity(32);
    let mut keys = Vec::with_capacity(32);
    for i in 0..32 {
        let key = format!("seq-{i:02}");
        keys.push(key.clone());
        let req = serde_json::to_vec(&json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "vectors": [{
                "key": key,
                "data": { "float32": unit_vector(128, i + 100) },
                "metadata": { "seq": i }
            }]
        }))
        .unwrap();
        let start = Instant::now();
        let resp = api.dispatch(&principal, "PutVectors", &req).await;
        let elapsed_us = start.elapsed().as_secs_f64() * 1_000_000.0;
        assert_eq!(resp.status, 200);
        samples.push(elapsed_us);
    }

    let get_req = serde_json::to_vec(&json!({
        "vectorBucketName": bucket,
        "indexName": index,
        "keys": keys,
        "returnData": true,
        "returnMetadata": true
    }))
    .unwrap();
    let get_resp = api.dispatch(&principal, "GetVectors", &get_req).await;
    assert_eq!(get_resp.status, 200);
    assert_eq!(get_resp.body["vectors"].as_array().unwrap().len(), 32);

    let (mean_ms, p50_ms, p95_ms, p99_ms, max_ms) = summarize_us(&mut samples);
    println!(
        "BENCHMARK label={label} n=32 mean_ms={mean_ms:.3} p50_ms={p50_ms:.3} p95_ms={p95_ms:.3} p99_ms={p99_ms:.3} max_ms={max_ms:.3}"
    );
}

#[tokio::test]
#[ignore = "deterministic latency benchmark; run in release mode"]
async fn bench_async_vs_sync_collapsed_rollup_write_latency() {
    run_collapsed_rollup_write_arm("collapsed_write_sync_rollup_15ms_rtt", false).await;
    run_collapsed_rollup_write_arm("collapsed_write_async_rollup_15ms_rtt", true).await;
}

#[cfg(feature = "lexical-search")]
async fn run_lexical_hybrid_wal_churn_arm(ram_cache: bool) {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let ns = format!("bench-churn-cache-{ram_cache}");
    let metadata = Arc::new(
        ObjectMetadata::new(store.clone(), &ns, None)
            .unwrap()
            .with_production_defaults()
            .with_collapsed_direct_wal(true),
    );
    let catalog = Arc::new(
        ObjectCatalog::new(
            store.clone(),
            &ns,
            None,
            metadata.clone() as Arc<dyn Metadata>,
        )
        .unwrap(),
    );
    let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
    let mut engine = Engine::with_limits(
        metadata,
        blobs,
        EngineLimits {
            operations: 64,
            cpu_tasks: 8,
            background_operations: 4,
        },
    )
    .unwrap()
    .with_vector_only_checkpoints(true)
    .with_centroid_blocks(true)
    .with_centroid_probes(16);
    if ram_cache {
        engine = engine
            .with_checkpoint_cache_policy(32 * 1024 * 1024, true)
            .with_shared_checkpoint_loads(true);
    } else {
        engine = engine.with_checkpoint_cache(0);
    }
    let engine = Arc::new(engine);
    let api = Arc::new(
        Api::new(
            engine.clone(),
            catalog,
            ApiConfig {
                region: REGION.into(),
                account_id: ACCOUNT_ID.into(),
                writer_owner: "bench-churn-writer".into(),
            },
        )
        .unwrap(),
    );
    let native = NativeApi::new(api);
    let principal = Principal::local("bench-tenant".into()).unwrap();
    let ns_ref = NamespaceRef {
        namespace: "churn-ns".into(),
        index: DEFAULT_INDEX_NAME.into(),
    };
    let record = native
        .create_namespace(
            &principal,
            &ns_ref,
            &IndexSchema {
                version: FORMAT_VERSION,
                dimension: 64,
                metric: Metric::Cosine,
            },
        )
        .await
        .unwrap();

    for chunk_start in (0..2_000).step_by(200) {
        let docs: Vec<Document> = (chunk_start..chunk_start + 200)
            .map(|i| Document {
                key: format!("base-{i:04}"),
                vector: unit_vector(64, i),
                metadata: BTreeMap::from([("shard".into(), json!(format!("s{:02}", i % 32)))]),
                text: Some(format!(
                    "distributed object storage vector search index shard {} checkpoint segment {}",
                    i % 40,
                    i / 40
                )),
            })
            .collect();
        native
            .upsert(
                &principal,
                s3search::api::native::NativeUpsertRequest {
                    namespace: ns_ref.clone(),
                    documents: docs,
                    idempotency_key: None,
                },
            )
            .await
            .unwrap();
    }
    let writer = engine
        .ensure_api_writer(&principal, &record.id, "bench-churn-writer")
        .await
        .unwrap();
    engine
        .checkpoint(&principal, &record.id, &writer, 0)
        .await
        .unwrap();
    engine
        .compact_if_needed(&principal, &record.id)
        .await
        .unwrap();

    // Warm base text index & snapshot cache once after checkpoint.
    let _ = native
        .query(
            &principal,
            NativeQueryRequest {
                namespace: ns_ref.clone(),
                mode: NativeQueryMode::Hybrid,
                vector: Some(unit_vector(64, 1)),
                text_query: Some("distributed object storage shard 1".into()),
                top_k: 10,
                filter: None,
                fusion: FusionStrategy::default(),
                include_vector: false,
                include_metadata: true,
                include_text: true,
            },
        )
        .await
        .unwrap();

    let mut lex_samples = Vec::with_capacity(32);
    let mut hyb_samples = Vec::with_capacity(32);
    for r in 0..32 {
        let round_token = format!("walchurn_{r:02}");
        let docs: Vec<Document> = (0..5)
            .map(|j| Document {
                key: format!("churn-{r:02}-{j}"),
                vector: unit_vector(64, 5_000 + r),
                metadata: BTreeMap::from([("round".into(), json!(r))]),
                text: Some(format!(
                    "{round_token} distributed object vector search live tail update {j}"
                )),
            })
            .collect();
        native
            .upsert(
                &principal,
                s3search::api::native::NativeUpsertRequest {
                    namespace: ns_ref.clone(),
                    documents: docs,
                    idempotency_key: None,
                },
            )
            .await
            .unwrap();

        let start = Instant::now();
        let lex = native
            .query(
                &principal,
                NativeQueryRequest {
                    namespace: ns_ref.clone(),
                    mode: NativeQueryMode::Lexical,
                    vector: None,
                    text_query: Some(round_token.clone()),
                    top_k: 10,
                    filter: None,
                    fusion: FusionStrategy::default(),
                    include_vector: false,
                    include_metadata: true,
                    include_text: true,
                },
            )
            .await
            .unwrap();
        lex_samples.push(start.elapsed().as_secs_f64() * 1_000_000.0);
        assert!(
            lex.hits.iter().any(|h| h.key == format!("churn-{r:02}-0")),
            "strong lexical read missed newly written doc for round {r}"
        );

        let start = Instant::now();
        let hyb = native
            .query(
                &principal,
                NativeQueryRequest {
                    namespace: ns_ref.clone(),
                    mode: NativeQueryMode::Hybrid,
                    vector: Some(unit_vector(64, 5_000 + r)),
                    text_query: Some(format!("{round_token} distributed object")),
                    top_k: 10,
                    filter: None,
                    fusion: FusionStrategy::Rrf { k: 60 },
                    include_vector: false,
                    include_metadata: true,
                    include_text: true,
                },
            )
            .await
            .unwrap();
        hyb_samples.push(start.elapsed().as_secs_f64() * 1_000_000.0);
        let expected_prefix = format!("churn-{r:02}-");
        assert!(
            hyb.hits.iter().any(|h| h.key.starts_with(&expected_prefix)),
            "strong hybrid read missed newly written doc for round {r}"
        );
    }
    print_percentiles(
        &format!("lexical_wal_churn_ram_cache_{ram_cache}"),
        lex_samples,
    );
    print_percentiles(
        &format!("hybrid_wal_churn_ram_cache_{ram_cache}"),
        hyb_samples,
    );
}

#[cfg(feature = "lexical-search")]
#[tokio::test]
#[ignore = "deterministic latency benchmark; run in release mode"]
async fn bench_lexical_and_hybrid_wal_churn_latency() {
    run_lexical_hybrid_wal_churn_arm(true).await;
    run_lexical_hybrid_wal_churn_arm(false).await;
}

fn brute_force_doc_top_k(
    docs: &[Document],
    query: &[f32],
    metric: Metric,
    k: usize,
) -> HashSet<String> {
    let query_norm = query
        .iter()
        .map(|b| f64::from(*b) * f64::from(*b))
        .sum::<f64>()
        .sqrt();
    let mut scored: Vec<(&str, f64)> = docs
        .iter()
        .map(|doc| {
            let dist = match metric {
                Metric::Cosine => {
                    let mut dot = 0.0f64;
                    let mut vec_norm_sq = 0.0f64;
                    for (a, b) in doc.vector.iter().zip(query.iter()) {
                        let fa = f64::from(*a);
                        let fb = f64::from(*b);
                        dot += fa * fb;
                        vec_norm_sq += fa * fa;
                    }
                    1.0 - dot / (vec_norm_sq.sqrt() * query_norm)
                }
                Metric::Euclidean => doc
                    .vector
                    .iter()
                    .zip(query.iter())
                    .map(|(a, b)| {
                        let diff = f64::from(*a) - f64::from(*b);
                        diff * diff
                    })
                    .sum(),
            };
            (doc.key.as_str(), dist)
        })
        .collect();
    scored.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(b.0)));
    scored
        .into_iter()
        .take(k)
        .map(|(key, _)| key.to_owned())
        .collect()
}

#[derive(Clone, Copy)]
enum RealVectorArmMode {
    FullPrecisionScaledFlat,
    CentroidBlocksInt8,
    CentroidBlocksOneBit,
    ScaledFlatInt8,
}

async fn run_real_cohere_wiki_vector_arm(
    dataset: &DemoDataset,
    label: &str,
    mode: RealVectorArmMode,
) {
    let store = Arc::new(CountingStore::new(Arc::new(InMemory::new())));
    let ns = format!("bench-{label}");
    let metadata = Arc::new(
        ObjectMetadata::new(store.clone(), &ns, None)
            .unwrap()
            .with_production_defaults()
            .with_collapsed_direct_wal(true),
    );
    let catalog = Arc::new(
        ObjectCatalog::new(
            store.clone(),
            &ns,
            None,
            metadata.clone() as Arc<dyn Metadata>,
        )
        .unwrap(),
    );
    let blobs = Arc::new(ObjectStoreBlob::new(store.clone()).with_conditional_blobs());

    let build_engine = |cache_bytes: usize| {
        let base = Engine::with_limits(
            metadata.clone(),
            blobs.clone(),
            EngineLimits {
                operations: 64,
                cpu_tasks: 8,
                background_operations: 4,
            },
        )
        .unwrap()
        .with_centroid_training_budget(64 * 1024 * 1024)
        .unwrap()
        .with_checkpoint_cache_policy(cache_bytes, true)
        .with_shared_checkpoint_loads(true)
        .with_centroid_probes(6);
        match mode {
            RealVectorArmMode::FullPrecisionScaledFlat => {
                let mut flat = FlatCutTrainingOptions::default();
                flat.trainer.target_posting_bytes = 1024 * 1024;
                base.with_scaled_flat_centroids(flat).unwrap()
            }
            RealVectorArmMode::CentroidBlocksInt8 => configure_int8_compact_candidates(
                base.with_vector_only_checkpoints(true)
                    .with_centroid_blocks(true),
                Some(64),
                true,
            ),
            RealVectorArmMode::CentroidBlocksOneBit => configure_one_bit_compact_candidates(
                base.with_vector_only_checkpoints(true)
                    .with_centroid_blocks(true),
                Some(128),
                true,
            ),
            RealVectorArmMode::ScaledFlatInt8 => {
                let mut flat = FlatCutTrainingOptions::default();
                flat.trainer.target_posting_bytes = 1024 * 1024;
                configure_int8_compact_candidates(
                    base.with_scaled_flat_centroids(flat).unwrap(),
                    Some(64),
                    true,
                )
            }
        }
    };

    let seed_engine = Arc::new(build_engine(64 * 1024 * 1024));
    let tenant = "bench-tenant";
    let bucket = "bench-bucket";
    let index = "cohere-wiki";
    let principal = Principal::local(tenant.into()).unwrap();
    catalog.create_bucket(tenant, bucket).await.unwrap();
    let record = catalog
        .create_index(
            tenant,
            bucket,
            index,
            &IndexSchema {
                version: FORMAT_VERSION,
                dimension: dataset.manifest.dimension,
                metric: dataset.manifest.metric,
            },
        )
        .await
        .unwrap();
    let writer = seed_engine
        .ensure_api_writer(&principal, &record.id, "bench-writer")
        .await
        .unwrap();

    let mut expected_generation = 0u64;
    let mut seeded = 0usize;
    let total = dataset.documents.len();
    for (chunk_idx, chunk) in dataset.documents.chunks(25).enumerate() {
        let muts: Vec<Mutation> = chunk
            .iter()
            .cloned()
            .map(|document| Mutation::Upsert { document })
            .collect();
        seed_engine
            .apply(
                &principal,
                &record.id,
                &writer,
                &format!("real-seed-{chunk_idx:04}"),
                muts,
            )
            .await
            .unwrap();
        seeded += chunk.len();
        if seeded.is_multiple_of(250) || seeded == total {
            expected_generation = seed_engine
                .checkpoint(&principal, &record.id, &writer, expected_generation)
                .await
                .unwrap()
                .generation;
            seed_engine
                .compact_if_needed(&principal, &record.id)
                .await
                .unwrap();
        }
    }
    drop(seed_engine);

    let query_engine = Arc::new(build_engine(64 * 1024 * 1024));
    let api = Arc::new(
        Api::new(
            query_engine,
            catalog,
            ApiConfig {
                region: REGION.into(),
                account_id: ACCOUNT_ID.into(),
                writer_owner: "bench-writer".into(),
            },
        )
        .unwrap(),
    );

    store.bytes_read.store(0, Ordering::SeqCst);
    let cold_req = serde_json::to_vec(&json!({
        "vectorBucketName": bucket,
        "indexName": index,
        "topK": 10,
        "queryVector": { "float32": dataset.queries[0].vector },
        "returnDistance": true,
        "returnMetadata": true
    }))
    .unwrap();
    let cold_resp = api.dispatch(&principal, "QueryVectors", &cold_req).await;
    assert_eq!(cold_resp.status, 200);
    let cold_bytes = store.bytes_read.load(Ordering::SeqCst);

    for q in dataset.queries.iter().take(4) {
        let req = serde_json::to_vec(&json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "topK": 10,
            "queryVector": { "float32": q.vector },
            "returnDistance": true,
            "returnMetadata": true
        }))
        .unwrap();
        let resp = api.dispatch(&principal, "QueryVectors", &req).await;
        assert_eq!(resp.status, 200);
    }

    let n = dataset.queries.len();
    let mut samples = Vec::with_capacity(n);
    let mut recall_sum = 0.0f64;
    for q in &dataset.queries {
        let expected =
            brute_force_doc_top_k(&dataset.documents, &q.vector, dataset.manifest.metric, 10);
        let req = serde_json::to_vec(&json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "topK": 10,
            "queryVector": { "float32": q.vector },
            "returnDistance": true,
            "returnMetadata": true
        }))
        .unwrap();
        let start = Instant::now();
        let resp = api.dispatch(&principal, "QueryVectors", &req).await;
        let elapsed_us = start.elapsed().as_secs_f64() * 1_000_000.0;
        assert_eq!(resp.status, 200);
        samples.push(elapsed_us);
        let hits = resp.body["vectors"].as_array().unwrap();
        assert_eq!(hits.len(), 10);
        let overlap = hits
            .iter()
            .filter(|h| h["key"].as_str().is_some_and(|key| expected.contains(key)))
            .count();
        recall_sum += overlap as f64 / 10.0;
    }
    let recall_at_10 = recall_sum / n as f64;
    assert!(
        recall_at_10 >= 0.85,
        "{label} recall@10 dropped below 0.85: {recall_at_10:.4}"
    );
    let (mean_ms, p50_ms, p95_ms, p99_ms, _max_ms) = summarize_us(&mut samples);
    println!(
        "BENCHMARK label={label} n={n} cold_bytes={cold_bytes} warm_mean_ms={mean_ms:.3} warm_p50_ms={p50_ms:.3} warm_p95_ms={p95_ms:.3} warm_p99_ms={p99_ms:.3} recall_at_10={recall_at_10:.4}"
    );
}

#[cfg(feature = "lexical-search")]
async fn run_real_cohere_wiki_churn_arm(dataset: &DemoDataset, ram_cache: bool) {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let ns = format!("bench-real-churn-{ram_cache}");
    let metadata = Arc::new(
        ObjectMetadata::new(store.clone(), &ns, None)
            .unwrap()
            .with_production_defaults()
            .with_collapsed_direct_wal(true),
    );
    let catalog = Arc::new(
        ObjectCatalog::new(
            store.clone(),
            &ns,
            None,
            metadata.clone() as Arc<dyn Metadata>,
        )
        .unwrap(),
    );
    let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
    let mut engine = Engine::with_limits(
        metadata,
        blobs,
        EngineLimits {
            operations: 64,
            cpu_tasks: 8,
            background_operations: 4,
        },
    )
    .unwrap()
    .with_centroid_training_budget(64 * 1024 * 1024)
    .unwrap()
    .with_vector_only_checkpoints(true)
    .with_centroid_blocks(true)
    .with_centroid_probes(6);
    if ram_cache {
        engine = engine
            .with_checkpoint_cache_policy(64 * 1024 * 1024, true)
            .with_shared_checkpoint_loads(true);
    } else {
        engine = engine.with_checkpoint_cache(0);
    }
    let engine = Arc::new(configure_int8_compact_candidates(engine, Some(64), true));
    let api = Arc::new(
        Api::new(
            engine.clone(),
            catalog,
            ApiConfig {
                region: REGION.into(),
                account_id: ACCOUNT_ID.into(),
                writer_owner: "bench-real-churn".into(),
            },
        )
        .unwrap(),
    );
    let native = NativeApi::new(api);
    let principal = Principal::local("bench-tenant".into()).unwrap();
    let ns_ref = NamespaceRef {
        namespace: "cohere-wiki-churn".into(),
        index: DEFAULT_INDEX_NAME.into(),
    };
    let record = native
        .create_namespace(
            &principal,
            &ns_ref,
            &IndexSchema {
                version: FORMAT_VERSION,
                dimension: dataset.manifest.dimension,
                metric: dataset.manifest.metric,
            },
        )
        .await
        .unwrap();
    let writer = engine
        .ensure_api_writer(&principal, &record.id, "bench-real-churn")
        .await
        .unwrap();

    let mut expected_generation = 0u64;
    let mut seeded = 0usize;
    let total = dataset.documents.len();
    for chunk in dataset.documents.chunks(25) {
        native
            .upsert(
                &principal,
                s3search::api::native::NativeUpsertRequest {
                    namespace: ns_ref.clone(),
                    documents: chunk.to_vec(),
                    idempotency_key: None,
                },
            )
            .await
            .unwrap();
        seeded += chunk.len();
        if seeded.is_multiple_of(250) || seeded == total {
            expected_generation = engine
                .checkpoint(&principal, &record.id, &writer, expected_generation)
                .await
                .unwrap()
                .generation;
            engine
                .compact_if_needed(&principal, &record.id)
                .await
                .unwrap();
        }
    }

    // Warm base text index & snapshot cache once after checkpoint.
    let _ = native
        .query(
            &principal,
            NativeQueryRequest {
                namespace: ns_ref.clone(),
                mode: NativeQueryMode::Hybrid,
                vector: Some(dataset.queries[0].vector.clone()),
                text_query: Some(dataset.queries[0].text_query.clone()),
                top_k: 10,
                filter: None,
                fusion: FusionStrategy::default(),
                include_vector: false,
                include_metadata: true,
                include_text: true,
            },
        )
        .await
        .unwrap();

    let mut lex_samples = Vec::with_capacity(dataset.live_inserts.len());
    let mut hyb_samples = Vec::with_capacity(dataset.live_inserts.len());
    for insert in &dataset.live_inserts {
        native
            .upsert(
                &principal,
                s3search::api::native::NativeUpsertRequest {
                    namespace: ns_ref.clone(),
                    documents: vec![insert.to_document()],
                    idempotency_key: None,
                },
            )
            .await
            .unwrap();

        let start = Instant::now();
        let lex = native
            .query(
                &principal,
                NativeQueryRequest {
                    namespace: ns_ref.clone(),
                    mode: NativeQueryMode::Lexical,
                    vector: None,
                    text_query: Some(insert.text_query.clone()),
                    top_k: 10,
                    filter: None,
                    fusion: FusionStrategy::default(),
                    include_vector: false,
                    include_metadata: true,
                    include_text: true,
                },
            )
            .await
            .unwrap();
        lex_samples.push(start.elapsed().as_secs_f64() * 1_000_000.0);
        assert!(
            lex.hits.iter().any(|h| h.key == insert.key),
            "strong lexical read missed live insert {}",
            insert.key
        );

        let start = Instant::now();
        let hyb = native
            .query(
                &principal,
                NativeQueryRequest {
                    namespace: ns_ref.clone(),
                    mode: NativeQueryMode::Hybrid,
                    vector: Some(insert.vector.clone()),
                    text_query: Some(insert.text_query.clone()),
                    top_k: 10,
                    filter: None,
                    fusion: FusionStrategy::Rrf { k: 60 },
                    include_vector: false,
                    include_metadata: true,
                    include_text: true,
                },
            )
            .await
            .unwrap();
        hyb_samples.push(start.elapsed().as_secs_f64() * 1_000_000.0);
        assert!(
            hyb.hits.iter().any(|h| h.key == insert.key),
            "strong hybrid read missed live insert {}",
            insert.key
        );
    }

    print_percentiles(
        &format!("real_cohere_wiki_lexical_wal_churn_ram_cache_{ram_cache}"),
        lex_samples,
    );
    print_percentiles(
        &format!("real_cohere_wiki_hybrid_wal_churn_ram_cache_{ram_cache}"),
        hyb_samples,
    );
}

struct L2ArmConfig<'a> {
    dataset: &'a DemoDataset,
    shared_mem: Arc<InMemory>,
    ns: &'a str,
    tenant: &'a str,
    bucket: &'a str,
    index: &'a str,
    codec: Arc<EnvelopeCodec>,
    label: &'a str,
    disk_cache_dir: Option<&'a std::path::Path>,
}

async fn run_real_cohere_wiki_l2_arm(cfg: L2ArmConfig<'_>) -> (u64, u64) {
    let L2ArmConfig {
        dataset,
        shared_mem,
        ns,
        tenant,
        bucket,
        index,
        codec,
        label,
        disk_cache_dir,
    } = cfg;
    let delayed: Arc<dyn ObjectStore> = Arc::new(DelayedStore {
        inner: shared_mem,
        rtt: Duration::from_millis(15),
    });
    let counting = Arc::new(CountingStore::new(delayed));
    let metadata = Arc::new(
        ObjectMetadata::new(counting.clone(), ns, Some(codec.clone()))
            .unwrap()
            .with_production_defaults()
            .with_collapsed_direct_wal(true),
    );
    let catalog = Arc::new(
        ObjectCatalog::new(
            counting.clone(),
            ns,
            Some(codec.clone()),
            metadata.clone() as Arc<dyn Metadata>,
        )
        .unwrap(),
    );
    let mut blob_builder = ObjectStoreBlob::new(counting.clone())
        .with_encryption(codec)
        .with_conditional_blobs();
    if let Some(dir) = disk_cache_dir {
        blob_builder = blob_builder
            .with_checkpoint_disk_cache_limits(
                dir,
                s3v_objstore::CheckpointDiskCacheLimits {
                    capacity_bytes: 64 * 1024 * 1024,
                    minimum_available_bytes: 0,
                },
            )
            .unwrap();
    }
    let blobs = Arc::new(blob_builder);
    let engine = Arc::new(configure_int8_compact_candidates(
        Engine::with_limits(
            metadata,
            blobs.clone(),
            EngineLimits {
                operations: 64,
                cpu_tasks: 8,
                background_operations: 4,
            },
        )
        .unwrap()
        .with_centroid_training_budget(64 * 1024 * 1024)
        .unwrap()
        .with_uncached_centroid_reads(6, 4)
        .with_vector_only_checkpoints(true)
        .with_centroid_blocks(true),
        Some(64),
        true,
    ));
    let api = Arc::new(
        Api::new(
            engine,
            catalog,
            ApiConfig {
                region: REGION.into(),
                account_id: ACCOUNT_ID.into(),
                writer_owner: "bench-l2-writer".into(),
            },
        )
        .unwrap(),
    );
    let principal = Principal::local(tenant.into()).unwrap();
    let queries: Vec<_> = dataset.queries.iter().take(8).collect();
    let n = queries.len();

    if disk_cache_dir.is_some() {
        for q in &queries {
            let req = serde_json::to_vec(&json!({
                "vectorBucketName": bucket,
                "indexName": index,
                "topK": 10,
                "queryVector": { "float32": q.vector },
                "returnDistance": true,
                "returnMetadata": true
            }))
            .unwrap();
            let resp = api.dispatch(&principal, "QueryVectors", &req).await;
            assert_eq!(resp.status, 200);
        }
        blobs.checkpoint_disk_cache_idle().await;
    }

    counting.reset();
    let mut samples = Vec::with_capacity(n);
    for q in &queries {
        let req = serde_json::to_vec(&json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "topK": 10,
            "queryVector": { "float32": q.vector },
            "returnDistance": true,
            "returnMetadata": true
        }))
        .unwrap();
        let start = Instant::now();
        let resp = api.dispatch(&principal, "QueryVectors", &req).await;
        let elapsed_us = start.elapsed().as_secs_f64() * 1_000_000.0;
        assert_eq!(resp.status, 200);
        assert_eq!(resp.body["vectors"].as_array().unwrap().len(), 10);
        samples.push(elapsed_us);
    }

    let total_s3_bytes = counting.bytes_read.load(Ordering::SeqCst);
    let checkpoint_s3_bytes = counting.checkpoint_bytes_read.load(Ordering::SeqCst);
    let avg_s3_bytes_per_query = total_s3_bytes / n.max(1) as u64;
    let (mean_ms, p50_ms, p95_ms, p99_ms, _max_ms) = summarize_us(&mut samples);
    println!(
        "BENCHMARK label={label} n={n} mean_ms={mean_ms:.3} p50_ms={p50_ms:.3} p95_ms={p95_ms:.3} p99_ms={p99_ms:.3} avg_s3_bytes_per_query={avg_s3_bytes_per_query} checkpoint_s3_bytes={checkpoint_s3_bytes}"
    );
    (total_s3_bytes, checkpoint_s3_bytes)
}

async fn run_real_cohere_wiki_l2_benchmark(dataset: &DemoDataset) {
    let shared_mem = Arc::new(InMemory::new());
    let ns = "bench-real-l2";
    let tenant = "bench-tenant";
    let bucket = "bench-bucket";
    let index = "cohere-wiki-l2";
    let codec = Arc::new(EnvelopeCodec::new(Arc::new(
        LocalKeyManager::new(
            tenant.into(),
            "bench-l2-kms".into(),
            SecretKey::new([47; 32]),
        )
        .unwrap(),
    )));

    let seed_metadata = Arc::new(
        ObjectMetadata::new(shared_mem.clone(), ns, Some(codec.clone()))
            .unwrap()
            .with_production_defaults()
            .with_collapsed_direct_wal(true),
    );
    let seed_catalog = Arc::new(
        ObjectCatalog::new(
            shared_mem.clone(),
            ns,
            Some(codec.clone()),
            seed_metadata.clone() as Arc<dyn Metadata>,
        )
        .unwrap(),
    );
    let seed_blobs = Arc::new(
        ObjectStoreBlob::new(shared_mem.clone())
            .with_encryption(codec.clone())
            .with_conditional_blobs(),
    );
    let seed_engine = Arc::new(configure_int8_compact_candidates(
        Engine::with_limits(
            seed_metadata,
            seed_blobs,
            EngineLimits {
                operations: 64,
                cpu_tasks: 8,
                background_operations: 4,
            },
        )
        .unwrap()
        .with_centroid_training_budget(64 * 1024 * 1024)
        .unwrap()
        .with_checkpoint_cache_policy(64 * 1024 * 1024, true)
        .with_shared_checkpoint_loads(true)
        .with_vector_only_checkpoints(true)
        .with_centroid_blocks(true)
        .with_centroid_probes(6),
        Some(64),
        true,
    ));

    let principal = Principal::local(tenant.into()).unwrap();
    seed_catalog.create_bucket(tenant, bucket).await.unwrap();
    let record = seed_catalog
        .create_index(
            tenant,
            bucket,
            index,
            &IndexSchema {
                version: FORMAT_VERSION,
                dimension: dataset.manifest.dimension,
                metric: dataset.manifest.metric,
            },
        )
        .await
        .unwrap();
    let writer = seed_engine
        .ensure_api_writer(&principal, &record.id, "bench-l2-writer")
        .await
        .unwrap();

    let mut expected_generation = 0u64;
    let mut seeded = 0usize;
    let total = dataset.documents.len();
    for (chunk_idx, chunk) in dataset.documents.chunks(25).enumerate() {
        let muts: Vec<Mutation> = chunk
            .iter()
            .cloned()
            .map(|document| Mutation::Upsert { document })
            .collect();
        seed_engine
            .apply(
                &principal,
                &record.id,
                &writer,
                &format!("l2-seed-{chunk_idx:04}"),
                muts,
            )
            .await
            .unwrap();
        seeded += chunk.len();
        if seeded.is_multiple_of(250) || seeded == total {
            expected_generation = seed_engine
                .checkpoint(&principal, &record.id, &writer, expected_generation)
                .await
                .unwrap()
                .generation;
            seed_engine
                .compact_if_needed(&principal, &record.id)
                .await
                .unwrap();
        }
    }
    drop(seed_engine);

    let (no_cache_total, no_cache_ckpt) = run_real_cohere_wiki_l2_arm(L2ArmConfig {
        dataset,
        shared_mem: shared_mem.clone(),
        ns,
        tenant,
        bucket,
        index,
        codec: codec.clone(),
        label: "real_cohere_wiki_s3_15ms_no_disk_cache",
        disk_cache_dir: None,
    })
    .await;

    let disk_dir = tempfile::tempdir().unwrap();
    let (l2_total, l2_ckpt) = run_real_cohere_wiki_l2_arm(L2ArmConfig {
        dataset,
        shared_mem,
        ns,
        tenant,
        bucket,
        index,
        codec,
        label: "real_cohere_wiki_nvme_l2_disk_cache_15ms_rtt",
        disk_cache_dir: Some(disk_dir.path()),
    })
    .await;

    assert!(
        no_cache_ckpt > 0,
        "baseline arm must read checkpoint blobs from S3"
    );
    assert_eq!(
        l2_ckpt, 0,
        "warm NVMe L2 disk cache must eliminate checkpoint S3 reads"
    );
    assert!(
        l2_total < no_cache_total,
        "NVMe L2 total S3 bytes ({l2_total}) must stay below uncached S3 bytes ({no_cache_total})"
    );
}

fn load_cohere_wiki_dataset(bench_name: &str) -> Option<DemoDataset> {
    let dir = std::env::var("S3SEARCH_COHERE_WIKI_DIR")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .or_else(|| {
            std::env::var("S3SEARCH_REAL_DATASET_DIR")
                .ok()
                .filter(|value| !value.trim().is_empty())
        })
        .unwrap_or_default();
    if dir.trim().is_empty() {
        println!("SKIP {bench_name} (set S3SEARCH_COHERE_WIKI_DIR or S3SEARCH_REAL_DATASET_DIR)");
        return None;
    }
    let dataset = DemoDataset::load(std::path::Path::new(&dir)).unwrap();
    assert!(!dataset.queries.is_empty());
    Some(dataset)
}

#[tokio::test]
#[ignore = "real Cohere Wikipedia dataset benchmark; set S3SEARCH_REAL_DATASET_DIR"]
async fn bench_real_cohere_wiki_int8_and_hybrid_wal_churn() {
    let Some(dataset) =
        load_cohere_wiki_dataset("bench_real_cohere_wiki_int8_and_hybrid_wal_churn")
    else {
        return;
    };
    run_real_cohere_wiki_vector_arm(
        &dataset,
        "real_cohere_wiki_full_precision",
        RealVectorArmMode::FullPrecisionScaledFlat,
    )
    .await;
    run_real_cohere_wiki_vector_arm(
        &dataset,
        "real_cohere_wiki_int8_local_rerank",
        RealVectorArmMode::CentroidBlocksInt8,
    )
    .await;
    run_real_cohere_wiki_vector_arm(
        &dataset,
        "real_cohere_wiki_one_bit_local_rerank",
        RealVectorArmMode::CentroidBlocksOneBit,
    )
    .await;
    run_real_cohere_wiki_vector_arm(
        &dataset,
        "real_cohere_wiki_scaled_flat_int8",
        RealVectorArmMode::ScaledFlatInt8,
    )
    .await;
    run_real_cohere_wiki_l2_benchmark(&dataset).await;
    #[cfg(feature = "lexical-search")]
    {
        run_real_cohere_wiki_churn_arm(&dataset, true).await;
        run_real_cohere_wiki_churn_arm(&dataset, false).await;
    }
}

#[cfg(feature = "lexical-search")]
#[tokio::test]
#[ignore = "requires S3SEARCH_COHERE_WIKI_DIR real dataset"]
async fn bench_real_cohere_wiki_v2_alignment() {
    let Some(dataset) = load_cohere_wiki_dataset("bench_real_cohere_wiki_v2_alignment") else {
        return;
    };

    let shared_mem = Arc::new(InMemory::new());
    let ns = "bench-real-v2";
    let tenant = "bench-tenant";
    let codec = Arc::new(EnvelopeCodec::new(Arc::new(
        LocalKeyManager::new(
            tenant.into(),
            "bench-v2-kms".into(),
            SecretKey::new([53; 32]),
        )
        .unwrap(),
    )));
    let build_native = |store: Arc<dyn ObjectStore>| -> (Arc<Engine>, NativeApi) {
        let metadata = Arc::new(
            ObjectMetadata::new(store.clone(), ns, Some(codec.clone()))
                .unwrap()
                .with_production_defaults()
                .with_collapsed_direct_wal(true),
        );
        let catalog = Arc::new(
            ObjectCatalog::new(
                store.clone(),
                ns,
                Some(codec.clone()),
                metadata.clone() as Arc<dyn Metadata>,
            )
            .unwrap(),
        );
        let blobs = Arc::new(
            ObjectStoreBlob::new(store)
                .with_encryption(codec.clone())
                .with_conditional_blobs(),
        );
        let engine = Arc::new(configure_int8_compact_candidates(
            Engine::with_limits(
                metadata,
                blobs,
                EngineLimits {
                    operations: 64,
                    cpu_tasks: 8,
                    background_operations: 4,
                },
            )
            .unwrap()
            .with_centroid_training_budget(64 * 1024 * 1024)
            .unwrap()
            .with_checkpoint_cache_policy(64 * 1024 * 1024, true)
            .with_shared_checkpoint_loads(true)
            .with_vector_only_checkpoints(true)
            .with_centroid_blocks(true)
            .with_centroid_probes(6),
            Some(64),
            true,
        ));
        let api = Arc::new(
            Api::new(
                engine.clone(),
                catalog,
                ApiConfig {
                    region: REGION.into(),
                    account_id: ACCOUNT_ID.into(),
                    writer_owner: "bench-v2-writer".into(),
                },
            )
            .unwrap(),
        );
        (engine, NativeApi::new(api))
    };

    let principal = Principal::local(tenant.into()).unwrap();
    let ns_ref = NamespaceRef {
        namespace: "cohere-wiki-v2".into(),
        index: DEFAULT_INDEX_NAME.into(),
    };
    {
        let (seed_engine, seed_native) = build_native(shared_mem.clone());
        let record = seed_native
            .create_namespace(
                &principal,
                &ns_ref,
                &IndexSchema {
                    version: FORMAT_VERSION,
                    dimension: dataset.manifest.dimension,
                    metric: dataset.manifest.metric,
                },
            )
            .await
            .unwrap();
        let writer = seed_engine
            .ensure_api_writer(&principal, &record.id, "bench-v2-writer")
            .await
            .unwrap();
        let mut expected_generation = 0u64;
        let mut seeded = 0usize;
        let total = dataset.documents.len();
        for chunk in dataset.documents.chunks(25) {
            seed_native
                .upsert(
                    &principal,
                    s3search::api::native::NativeUpsertRequest {
                        namespace: ns_ref.clone(),
                        documents: chunk.to_vec(),
                        idempotency_key: None,
                    },
                )
                .await
                .unwrap();
            seeded += chunk.len();
            if seeded.is_multiple_of(250) || seeded == total {
                expected_generation = seed_engine
                    .checkpoint(&principal, &record.id, &writer, expected_generation)
                    .await
                    .unwrap()
                    .generation;
                seed_engine
                    .compact_if_needed(&principal, &record.id)
                    .await
                    .unwrap();
            }
        }
    }

    let open_cold_native = || -> (Arc<CountingStore>, NativeApi) {
        let delayed: Arc<dyn ObjectStore> = Arc::new(DelayedStore {
            inner: shared_mem.clone(),
            rtt: Duration::from_millis(15),
        });
        let counting = Arc::new(CountingStore::new(delayed));
        let (_engine, native) = build_native(counting.clone());
        (counting, native)
    };
    let make_query = |q: &s3search::demo_dataset::DemoQuerySpec,
                      mode: NativeQueryMode,
                      include_metadata: bool| NativeQueryRequest {
        namespace: ns_ref.clone(),
        mode,
        vector: matches!(mode, NativeQueryMode::Vector | NativeQueryMode::Hybrid)
            .then(|| q.vector.clone()),
        text_query: matches!(mode, NativeQueryMode::Lexical | NativeQueryMode::Hybrid)
            .then(|| q.text_query.clone()),
        top_k: 10,
        filter: None,
        fusion: FusionStrategy::Rrf { k: 60 },
        include_vector: false,
        include_metadata,
        include_text: false,
    };

    // 1. Cold Lexical Open (15 ms simulated S3 RTT): lexical_pack skips canonical float32 pages.
    let mut cold_open_samples = Vec::with_capacity(5);
    let mut cold_gets = 0u64;
    let mut cold_bytes = 0u64;
    let mut warm_lex_samples = Vec::with_capacity(5);
    for run in 0..5 {
        let q = &dataset.queries[run % dataset.queries.len()];
        let (counting, native) = open_cold_native();
        let req = make_query(q, NativeQueryMode::Lexical, false);
        let start = Instant::now();
        let resp = native
            .query_with_options(&principal, req.clone(), NativeQueryOptions::default())
            .await
            .unwrap();
        cold_open_samples.push(start.elapsed().as_secs_f64() * 1_000_000.0);
        assert!(
            !resp.hits.is_empty(),
            "cold lexical query '{}' returned no hits",
            q.text_query
        );
        let canonical_bytes = counting.canonical_page_bytes_read.load(Ordering::SeqCst);
        assert_eq!(
            canonical_bytes, 0,
            "cold lexical_pack open must skip canonical float32 pages"
        );
        cold_gets += counting.gets.load(Ordering::SeqCst);
        cold_bytes += counting.bytes_read.load(Ordering::SeqCst);

        let warm_start = Instant::now();
        let warm_resp = native
            .query_with_options(&principal, req, NativeQueryOptions::default())
            .await
            .unwrap();
        warm_lex_samples.push(warm_start.elapsed().as_secs_f64() * 1_000_000.0);
        assert_eq!(warm_resp.hits.len(), resp.hits.len());
    }
    let (cold_mean, cold_p50, cold_p95, cold_p99, _) = summarize_us(&mut cold_open_samples);
    println!(
        "BENCHMARK label=real_cohere_wiki_v2_cold_lexical_pack_open_15ms n=5 mean_ms={cold_mean:.3} p50_ms={cold_p50:.3} p95_ms={cold_p95:.3} p99_ms={cold_p99:.3} s3_gets={cold_gets} s3_get_bytes={cold_bytes} canonical_page_bytes=0"
    );
    print_percentiles(
        "real_cohere_wiki_v2_warm_strong_lexical_15ms",
        warm_lex_samples,
    );

    // 2. Eventual vs Strong Query (15 ms simulated S3 RTT, 32 queries).
    let (counting, native) = open_cold_native();
    let warm_queries: Vec<_> = dataset.queries.iter().take(8).collect();
    let eventual_opts = NativeQueryOptions {
        text_fields: None,
        consistency: ReadConsistency::Eventual {
            max_staleness_ms: 5_000,
        },
        facets: Vec::new(),
        explain: false,
    };
    for q in &warm_queries {
        let resp = native
            .query_with_options(
                &principal,
                make_query(q, NativeQueryMode::Vector, false),
                NativeQueryOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(resp.hits.len(), 10);
    }

    counting.reset();
    let mut strong_samples = Vec::with_capacity(32);
    for q in warm_queries.iter().copied().cycle().take(32) {
        let start = Instant::now();
        let resp = native
            .query_with_options(
                &principal,
                make_query(q, NativeQueryMode::Vector, false),
                NativeQueryOptions::default(),
            )
            .await
            .unwrap();
        strong_samples.push(start.elapsed().as_secs_f64() * 1_000_000.0);
        assert_eq!(resp.consistency, ReadConsistency::Strong);
        assert_eq!(resp.snapshot_age_ms, 0);
        assert_eq!(resp.hits.len(), 10);
    }
    let strong_gets = counting.gets.load(Ordering::SeqCst);
    let strong_bytes = counting.bytes_read.load(Ordering::SeqCst);

    // Refresh eventual snapshot cache right before measuring eventual queries so the
    // ~5s Strong loop cannot expire the 5_000 ms staleness budget.
    let _ = native
        .query_with_options(
            &principal,
            make_query(warm_queries[0], NativeQueryMode::Vector, false),
            eventual_opts.clone(),
        )
        .await
        .unwrap();

    counting.reset();
    let mut eventual_samples = Vec::with_capacity(32);
    for q in warm_queries.iter().copied().cycle().take(32) {
        let start = Instant::now();
        let resp = native
            .query_with_options(
                &principal,
                make_query(q, NativeQueryMode::Vector, false),
                eventual_opts.clone(),
            )
            .await
            .unwrap();
        eventual_samples.push(start.elapsed().as_secs_f64() * 1_000_000.0);
        assert_eq!(resp.consistency, eventual_opts.consistency);
        assert!(resp.snapshot_age_ms <= 5_000);
        assert_eq!(resp.hits.len(), 10);
    }
    let eventual_gets = counting.gets.load(Ordering::SeqCst);
    let eventual_bytes = counting.bytes_read.load(Ordering::SeqCst);

    assert!(
        strong_gets >= 32,
        "strong consistency must verify snapshot/catalog reads on S3 (got {strong_gets})"
    );
    assert_eq!(
        eventual_gets, 0,
        "warm eventual consistency must perform 0 S3 GETs"
    );
    assert_eq!(
        eventual_bytes, 0,
        "warm eventual consistency must read 0 S3 bytes"
    );
    let (str_mean, str_p50, str_p95, str_p99, _) = summarize_us(&mut strong_samples);
    let (ev_mean, ev_p50, ev_p95, ev_p99, _) = summarize_us(&mut eventual_samples);
    let eventual_speedup = str_p50 / ev_p50.max(1e-6);
    println!(
        "BENCHMARK label=real_cohere_wiki_v2_strong_query_15ms n=32 mean_ms={str_mean:.3} p50_ms={str_p50:.3} p95_ms={str_p95:.3} p99_ms={str_p99:.3} s3_gets={strong_gets} s3_bytes={strong_bytes}"
    );
    println!(
        "BENCHMARK label=real_cohere_wiki_v2_eventual_query_15ms n=32 mean_ms={ev_mean:.3} p50_ms={ev_p50:.3} p95_ms={ev_p95:.3} p99_ms={ev_p99:.3} s3_gets={eventual_gets} s3_bytes={eventual_bytes} speedup={eventual_speedup:.1}x"
    );

    // 3. Multi-Query Batch (8 mixed queries on NativeApi::query_batch vs 8 sequential calls at 15 ms RTT).
    let batch_items: Vec<NativeQueryBatchItem> = (0..8)
        .map(|i| {
            let q = &dataset.queries[i % dataset.queries.len()];
            let mode = match i % 3 {
                0 => NativeQueryMode::Vector,
                1 => NativeQueryMode::Lexical,
                _ => NativeQueryMode::Hybrid,
            };
            NativeQueryBatchItem {
                request: make_query(q, mode, false),
                text_fields: None,
                facets: Vec::new(),
            }
        })
        .collect();
    let warm_batch = native
        .query_batch(
            &principal,
            &ns_ref,
            batch_items.clone(),
            ReadConsistency::Strong,
        )
        .await
        .unwrap();
    assert_eq!(warm_batch.results.len(), 8);

    counting.reset();
    let mut seq_samples = Vec::with_capacity(5);
    for _ in 0..5 {
        let start = Instant::now();
        for item in &batch_items {
            let resp = native
                .query(&principal, item.request.clone())
                .await
                .unwrap();
            assert!(!resp.hits.is_empty());
        }
        seq_samples.push(start.elapsed().as_secs_f64() * 1_000_000.0);
    }
    let seq_gets = counting.gets.load(Ordering::SeqCst);
    let seq_bytes = counting.bytes_read.load(Ordering::SeqCst);

    counting.reset();
    let mut batch_samples = Vec::with_capacity(5);
    for _ in 0..5 {
        let start = Instant::now();
        let batch = native
            .query_batch(
                &principal,
                &ns_ref,
                batch_items.clone(),
                ReadConsistency::Strong,
            )
            .await
            .unwrap();
        batch_samples.push(start.elapsed().as_secs_f64() * 1_000_000.0);
        assert_eq!(batch.results.len(), 8);
    }
    let batch_gets = counting.gets.load(Ordering::SeqCst);
    let batch_bytes = counting.bytes_read.load(Ordering::SeqCst);
    let (seq_mean, seq_p50, seq_p95, seq_p99, _) = summarize_us(&mut seq_samples);
    let (bat_mean, bat_p50, bat_p95, bat_p99, _) = summarize_us(&mut batch_samples);
    let batch_speedup = seq_p50 / bat_p50.max(1e-6);
    assert!(
        batch_gets < seq_gets,
        "query_batch must share snapshot/catalog reads ({batch_gets} vs {seq_gets})"
    );
    assert!(
        bat_p50 < seq_p50,
        "query_batch p50 ({bat_p50:.3} ms) must beat 8 sequential calls ({seq_p50:.3} ms)"
    );
    println!(
        "BENCHMARK label=real_cohere_wiki_v2_sequential_8_strong_15ms n=5 mean_ms={seq_mean:.3} p50_ms={seq_p50:.3} p95_ms={seq_p95:.3} p99_ms={seq_p99:.3} s3_gets={seq_gets} s3_bytes={seq_bytes}"
    );
    println!(
        "BENCHMARK label=real_cohere_wiki_v2_query_batch_8_strong_15ms n=5 mean_ms={bat_mean:.3} p50_ms={bat_p50:.3} p95_ms={bat_p95:.3} p99_ms={bat_p99:.3} s3_gets={batch_gets} s3_bytes={batch_bytes} speedup={batch_speedup:.2}x"
    );

    // 4. Parallel Hybrid + text_fields boost spot check.
    let boosted_opts = NativeQueryOptions {
        text_fields: Some(BTreeMap::from([
            ("title".into(), 3.0),
            ("text".into(), 1.0),
        ])),
        consistency: ReadConsistency::Eventual {
            max_staleness_ms: 5_000,
        },
        facets: Vec::new(),
        explain: false,
    };
    let unboosted_opts = NativeQueryOptions {
        text_fields: None,
        consistency: ReadConsistency::Eventual {
            max_staleness_ms: 5_000,
        },
        facets: Vec::new(),
        explain: false,
    };
    let hybrid_queries: Vec<_> = dataset.queries.iter().take(16).collect();
    let _ = native
        .query_with_options(
            &principal,
            make_query(hybrid_queries[0], NativeQueryMode::Hybrid, true),
            unboosted_opts.clone(),
        )
        .await
        .unwrap();
    let mut hybrid_samples = Vec::with_capacity(hybrid_queries.len());
    let mut boosted_samples = Vec::with_capacity(hybrid_queries.len());
    let mut dual_leg_hits = 0usize;
    let mut boosted_rank_changes = 0usize;
    for q in hybrid_queries {
        let req = make_query(q, NativeQueryMode::Hybrid, true);
        let start = Instant::now();
        let base_resp = native
            .query_with_options(&principal, req.clone(), unboosted_opts.clone())
            .await
            .unwrap();
        hybrid_samples.push(start.elapsed().as_secs_f64() * 1_000_000.0);

        let boost_start = Instant::now();
        let boosted_resp = native
            .query_with_options(&principal, req, boosted_opts.clone())
            .await
            .unwrap();
        boosted_samples.push(boost_start.elapsed().as_secs_f64() * 1_000_000.0);

        assert!(!base_resp.hits.is_empty());
        assert!(!boosted_resp.hits.is_empty());
        for hit in base_resp.hits.iter().chain(boosted_resp.hits.iter()) {
            assert!(hit.score.is_finite());
            assert!(hit.vector_score.is_some() || hit.lexical_score.is_some());
            if hit.vector_score.is_some() {
                assert!(hit.distance.is_some());
            }
            if hit.vector_score.is_some() && hit.lexical_score.is_some() && hit.distance.is_some() {
                dual_leg_hits += 1;
            }
        }
        let base_keys: Vec<_> = base_resp.hits.iter().map(|h| &h.key).collect();
        let boosted_keys: Vec<_> = boosted_resp.hits.iter().map(|h| &h.key).collect();
        if base_keys != boosted_keys {
            boosted_rank_changes += 1;
        }
    }
    assert!(
        dual_leg_hits > 0,
        "parallel hybrid queries must expose dual vector+lexical score breakdowns"
    );
    let (hyb_mean, hyb_p50, hyb_p95, hyb_p99, _) = summarize_us(&mut hybrid_samples);
    let (bst_mean, bst_p50, bst_p95, bst_p99, _) = summarize_us(&mut boosted_samples);
    println!(
        "BENCHMARK label=real_cohere_wiki_v2_hybrid_parallel n=16 mean_ms={hyb_mean:.3} p50_ms={hyb_p50:.3} p95_ms={hyb_p95:.3} p99_ms={hyb_p99:.3} dual_leg_hits={dual_leg_hits}"
    );
    println!(
        "BENCHMARK label=real_cohere_wiki_v2_hybrid_text_fields_boost n=16 mean_ms={bst_mean:.3} p50_ms={bst_p50:.3} p95_ms={bst_p95:.3} p99_ms={bst_p99:.3} boosted_rank_changes={boosted_rank_changes}"
    );
}

#[cfg(feature = "lexical-search")]
struct PrewarmArmStats {
    vec_samples: Vec<f64>,
    vec_gets: u64,
    vec_bytes: u64,
    vec_ckpt_bytes: u64,
    lex_samples: Vec<f64>,
    lex_gets: u64,
    lex_bytes: u64,
    lex_ckpt_bytes: u64,
}

#[cfg(feature = "lexical-search")]
async fn run_real_cohere_wiki_prewarm_arm(
    dataset: &DemoDataset,
    prewarm_enabled: bool,
) -> PrewarmArmStats {
    let shared_mem = Arc::new(InMemory::new());
    let ns = if prewarm_enabled {
        "bench-real-prewarm-on"
    } else {
        "bench-real-prewarm-off"
    };
    let tenant = "bench-tenant";
    let codec = Arc::new(EnvelopeCodec::new(Arc::new(
        LocalKeyManager::new(
            tenant.into(),
            "bench-prewarm-kms".into(),
            SecretKey::new([59; 32]),
        )
        .unwrap(),
    )));
    let build_engine_and_api =
        |store: Arc<dyn ObjectStore>, prewarm: bool| -> (Arc<Engine>, NativeApi) {
            let metadata = Arc::new(
                ObjectMetadata::new(store.clone(), ns, Some(codec.clone()))
                    .unwrap()
                    .with_production_defaults()
                    .with_collapsed_direct_wal(true),
            );
            let catalog = Arc::new(
                ObjectCatalog::new(
                    store.clone(),
                    ns,
                    Some(codec.clone()),
                    metadata.clone() as Arc<dyn Metadata>,
                )
                .unwrap(),
            );
            let blobs = Arc::new(
                ObjectStoreBlob::new(store)
                    .with_encryption(codec.clone())
                    .with_conditional_blobs(),
            );
            let engine = Arc::new(configure_int8_compact_candidates(
                Engine::with_limits(
                    metadata,
                    blobs,
                    EngineLimits {
                        operations: 64,
                        cpu_tasks: 8,
                        background_operations: 4,
                    },
                )
                .unwrap()
                .with_centroid_training_budget(64 * 1024 * 1024)
                .unwrap()
                .with_checkpoint_cache_policy(64 * 1024 * 1024, true)
                .with_shared_checkpoint_loads(true)
                .with_vector_only_checkpoints(true)
                .with_centroid_blocks(true)
                .with_centroid_probes(6)
                .with_prewarm_on_publish(prewarm),
                Some(64),
                true,
            ));
            let api = Arc::new(
                Api::new(
                    engine.clone(),
                    catalog,
                    ApiConfig {
                        region: REGION.into(),
                        account_id: ACCOUNT_ID.into(),
                        writer_owner: "bench-prewarm-writer".into(),
                    },
                )
                .unwrap(),
            );
            (engine, NativeApi::new(api))
        };

    let principal = Principal::local(tenant.into()).unwrap();
    let ns_ref = NamespaceRef {
        namespace: "cohere-wiki-prewarm".into(),
        index: DEFAULT_INDEX_NAME.into(),
    };
    let mut expected_generation = 0u64;
    let record_id = {
        let (seed_engine, seed_native) = build_engine_and_api(shared_mem.clone(), false);
        let record = seed_native
            .create_namespace(
                &principal,
                &ns_ref,
                &IndexSchema {
                    version: FORMAT_VERSION,
                    dimension: dataset.manifest.dimension,
                    metric: dataset.manifest.metric,
                },
            )
            .await
            .unwrap();
        let writer = seed_engine
            .ensure_api_writer(&principal, &record.id, "bench-prewarm-writer")
            .await
            .unwrap();
        let mut seeded = 0usize;
        let total = dataset.documents.len();
        for chunk in dataset.documents.chunks(25) {
            seed_native
                .upsert(
                    &principal,
                    s3search::api::native::NativeUpsertRequest {
                        namespace: ns_ref.clone(),
                        documents: chunk.to_vec(),
                        idempotency_key: None,
                    },
                )
                .await
                .unwrap();
            seeded += chunk.len();
            if seeded.is_multiple_of(250) || seeded == total {
                expected_generation = seed_engine
                    .checkpoint(&principal, &record.id, &writer, expected_generation)
                    .await
                    .unwrap()
                    .generation;
                seed_engine
                    .compact_if_needed(&principal, &record.id)
                    .await
                    .unwrap();
            }
        }
        record.id
    };

    let delayed: Arc<dyn ObjectStore> = Arc::new(DelayedStore {
        inner: shared_mem,
        rtt: Duration::from_millis(15),
    });
    let counting = Arc::new(CountingStore::new(delayed));
    let (engine, native) = build_engine_and_api(counting.clone(), prewarm_enabled);
    let writer = engine
        .ensure_api_writer(&principal, &record_id, "bench-prewarm-writer")
        .await
        .unwrap();

    let trials = 8usize;
    let mut stats = PrewarmArmStats {
        vec_samples: Vec::with_capacity(trials),
        vec_gets: 0,
        vec_bytes: 0,
        vec_ckpt_bytes: 0,
        lex_samples: Vec::with_capacity(trials),
        lex_gets: 0,
        lex_bytes: 0,
        lex_ckpt_bytes: 0,
    };
    let live_fallback = !dataset.live_inserts.is_empty();
    for trial in 0..trials {
        let mut doc = if live_fallback {
            dataset.live_inserts[trial % dataset.live_inserts.len()].to_document()
        } else {
            dataset.documents[trial % dataset.documents.len()].clone()
        };
        doc.key = format!("prewarm-probe-{trial:02}-{}", doc.key);
        native
            .upsert(
                &principal,
                s3search::api::native::NativeUpsertRequest {
                    namespace: ns_ref.clone(),
                    documents: vec![doc],
                    idempotency_key: None,
                },
            )
            .await
            .unwrap();

        counting.reset();
        expected_generation = engine
            .checkpoint(&principal, &record_id, &writer, expected_generation)
            .await
            .unwrap()
            .generation;

        if prewarm_enabled {
            // Wait deterministically for background prewarm S3 GETs + Tantivy open/insert
            // without hardcoding a wall-clock sleep for the whole operation.
            let deadline = Instant::now() + Duration::from_secs(3);
            let mut last_gets = counting.gets.load(Ordering::SeqCst);
            let mut last_bytes = counting.bytes_read.load(Ordering::SeqCst);
            let mut quiet_ticks = 0usize;
            while Instant::now() < deadline {
                tokio::time::sleep(Duration::from_millis(15)).await;
                let gets = counting.gets.load(Ordering::SeqCst);
                let bytes = counting.bytes_read.load(Ordering::SeqCst);
                if gets == last_gets && bytes == last_bytes {
                    quiet_ticks += 1;
                    if quiet_ticks >= 8 {
                        break;
                    }
                } else {
                    last_gets = gets;
                    last_bytes = bytes;
                    quiet_ticks = 0;
                }
            }
        } else {
            tokio::task::yield_now().await;
        }

        let q = &dataset.queries[trial % dataset.queries.len()];
        counting.reset();
        let vec_start = Instant::now();
        let vec_resp = native
            .query_with_options(
                &principal,
                NativeQueryRequest {
                    namespace: ns_ref.clone(),
                    mode: NativeQueryMode::Vector,
                    vector: Some(q.vector.clone()),
                    text_query: None,
                    top_k: 10,
                    filter: None,
                    fusion: FusionStrategy::default(),
                    include_vector: false,
                    include_metadata: false,
                    include_text: false,
                },
                NativeQueryOptions::default(),
            )
            .await
            .unwrap();
        stats
            .vec_samples
            .push(vec_start.elapsed().as_secs_f64() * 1_000_000.0);
        assert_eq!(vec_resp.hits.len(), 10);
        stats.vec_gets += counting.gets.load(Ordering::SeqCst);
        stats.vec_bytes += counting.bytes_read.load(Ordering::SeqCst);
        stats.vec_ckpt_bytes += counting.checkpoint_bytes_read.load(Ordering::SeqCst);

        counting.reset();
        let lex_start = Instant::now();
        let lex_resp = native
            .query_with_options(
                &principal,
                NativeQueryRequest {
                    namespace: ns_ref.clone(),
                    mode: NativeQueryMode::Lexical,
                    vector: None,
                    text_query: Some(q.text_query.clone()),
                    top_k: 10,
                    filter: None,
                    fusion: FusionStrategy::default(),
                    include_vector: false,
                    include_metadata: false,
                    include_text: false,
                },
                NativeQueryOptions::default(),
            )
            .await
            .unwrap();
        stats
            .lex_samples
            .push(lex_start.elapsed().as_secs_f64() * 1_000_000.0);
        assert!(!lex_resp.hits.is_empty());
        stats.lex_gets += counting.gets.load(Ordering::SeqCst);
        stats.lex_bytes += counting.bytes_read.load(Ordering::SeqCst);
        stats.lex_ckpt_bytes += counting.checkpoint_bytes_read.load(Ordering::SeqCst);
    }
    stats
}

#[cfg(feature = "lexical-search")]
#[tokio::test]
#[ignore = "requires S3SEARCH_COHERE_WIKI_DIR real dataset"]
async fn bench_real_cohere_wiki_prewarm_on_publish() {
    let Some(dataset) = load_cohere_wiki_dataset("bench_real_cohere_wiki_prewarm_on_publish")
    else {
        return;
    };
    let mut no_prewarm = run_real_cohere_wiki_prewarm_arm(&dataset, false).await;
    let mut with_prewarm = run_real_cohere_wiki_prewarm_arm(&dataset, true).await;

    let (vn_mean, vn_p50, vn_p95, vn_p99, _) = summarize_us(&mut no_prewarm.vec_samples);
    let (vw_mean, vw_p50, vw_p95, vw_p99, _) = summarize_us(&mut with_prewarm.vec_samples);
    let (ln_mean, ln_p50, ln_p95, ln_p99, _) = summarize_us(&mut no_prewarm.lex_samples);
    let (lw_mean, lw_p50, lw_p95, lw_p99, _) = summarize_us(&mut with_prewarm.lex_samples);

    println!(
        "BENCHMARK label=real_cohere_wiki_first_query_no_prewarm_15ms n=8 mean_ms={vn_mean:.3} p50_ms={vn_p50:.3} p95_ms={vn_p95:.3} p99_ms={vn_p99:.3} s3_gets={} s3_bytes={} checkpoint_s3_bytes={}",
        no_prewarm.vec_gets, no_prewarm.vec_bytes, no_prewarm.vec_ckpt_bytes
    );
    println!(
        "BENCHMARK label=real_cohere_wiki_first_query_with_prewarm_15ms n=8 mean_ms={vw_mean:.3} p50_ms={vw_p50:.3} p95_ms={vw_p95:.3} p99_ms={vw_p99:.3} s3_gets={} s3_bytes={} checkpoint_s3_bytes={}",
        with_prewarm.vec_gets, with_prewarm.vec_bytes, with_prewarm.vec_ckpt_bytes
    );
    println!(
        "BENCHMARK label=real_cohere_wiki_first_lexical_no_prewarm_15ms n=8 mean_ms={ln_mean:.3} p50_ms={ln_p50:.3} p95_ms={ln_p95:.3} p99_ms={ln_p99:.3} s3_gets={} s3_bytes={} checkpoint_s3_bytes={}",
        no_prewarm.lex_gets, no_prewarm.lex_bytes, no_prewarm.lex_ckpt_bytes
    );
    println!(
        "BENCHMARK label=real_cohere_wiki_first_lexical_with_prewarm_15ms n=8 mean_ms={lw_mean:.3} p50_ms={lw_p50:.3} p95_ms={lw_p95:.3} p99_ms={lw_p99:.3} s3_gets={} s3_bytes={} checkpoint_s3_bytes={}",
        with_prewarm.lex_gets, with_prewarm.lex_bytes, with_prewarm.lex_ckpt_bytes
    );

    assert!(
        with_prewarm.vec_ckpt_bytes < no_prewarm.vec_ckpt_bytes,
        "prewarm must reduce first vector query checkpoint bytes ({} vs {})",
        with_prewarm.vec_ckpt_bytes,
        no_prewarm.vec_ckpt_bytes
    );
    assert!(
        with_prewarm.lex_gets < no_prewarm.lex_gets,
        "prewarm must reduce first lexical query S3 GETs ({} vs {})",
        with_prewarm.lex_gets,
        no_prewarm.lex_gets
    );
    assert_eq!(
        with_prewarm.lex_ckpt_bytes, 0,
        "prewarmed lexical base index must serve first post-publish lexical query with 0 checkpoint bytes"
    );
}

#[cfg(feature = "lexical-search")]
#[test]
#[ignore = "synthetic benchmark comparing Tantivy metadata filter pushdown vs post-filter"]
fn filtered_lexical_pushdown_benchmark() {
    use s3search::{
        model::{Document, IndexSchema, Metric, VersionedDocument},
        query::Filter,
        text::TextIndex,
    };
    use serde_json::json;
    use std::collections::{BTreeMap, BTreeSet};

    let n = 10_000usize;
    let schema = IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Cosine,
    };
    let mut records = BTreeMap::new();
    for i in 0..n {
        let key = format!("doc-{i:05}");
        let mut metadata = BTreeMap::new();
        metadata.insert("bucket_10".into(), json!(format!("b{}", i % 10)));
        metadata.insert("bucket_100".into(), json!(format!("c{}", i % 100)));
        metadata.insert("bucket_1000".into(), json!(format!("d{}", i % 1000)));
        metadata.insert("tier_rank".into(), json!((i % 20) as u64));
        let text = if i % 7 == 0 {
            "distributed vector search storage engine shard"
        } else if i % 3 == 0 {
            "distributed vector database index"
        } else {
            "distributed vector cloud query"
        };
        records.insert(
            key.clone(),
            VersionedDocument {
                sequence: (i + 1) as u64,
                document: Document {
                    key,
                    vector: vec![1.0, 0.0],
                    text: Some(text.to_owned()),
                    metadata,
                },
            },
        );
    }

    let index = TextIndex::build(&schema, &records).unwrap();
    let archive = index.archive().unwrap();
    let opened = TextIndex::open(&schema, &records, &archive).unwrap();
    let archive_bytes: usize = archive.files.iter().map(|f| f.bytes.len()).sum();
    println!("filtered_lexical_pushdown docs={n} archive_bytes={archive_bytes}");

    let excluded = BTreeSet::new();
    for (label, field, value) in [
        ("10pct", "bucket_10", "b3"),
        ("1pct", "bucket_100", "c42"),
        ("0_1pct", "bucket_1000", "d777"),
    ] {
        let filter = Filter::Eq {
            field: field.into(),
            value: json!(value),
        };
        let iters = 200usize;
        let mut push_samples = Vec::with_capacity(iters);
        let mut base_samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let start = Instant::now();
            let push_hits = opened
                .search_excluding("distributed vector search", 10, Some(&filter), &excluded)
                .unwrap();
            push_samples.push(start.elapsed().as_secs_f64() * 1_000_000.0);

            let start = Instant::now();
            let base_hits = opened
                .search_excluding_without_pushdown(
                    "distributed vector search",
                    10,
                    Some(&filter),
                    &excluded,
                )
                .unwrap();
            base_samples.push(start.elapsed().as_secs_f64() * 1_000_000.0);
            assert_eq!(push_hits, base_hits);
        }
        let (p_mean, p_p50, p_p95, p_p99, _) = summarize_us(&mut push_samples);
        let (_, b_p50, b_p95, _, _) = summarize_us(&mut base_samples);
        let speedup = b_p50 / p_p50.max(1e-6);
        println!(
            "BENCHMARK label=lexical_filter_pushdown_{label}_n10000 n={iters} mean_ms={p_mean:.3} p50_ms={p_p50:.3} p95_ms={p_p95:.3} p99_ms={p_p99:.3} baseline_p50_ms={b_p50:.3} baseline_p95_ms={b_p95:.3} speedup={speedup:.2}x"
        );
    }
}
