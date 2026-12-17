//! End-to-end integration tests for K-shard logical index routing
//! across S3Vectors and Native HTTP/API data planes (`K = 8` and `K = 16`).

use futures::TryStreamExt;
use object_store::{ObjectStore, memory::InMemory};
use s3search::{
    api::{
        Api, ApiConfig, ApiResponse, NativeApi,
        native::{
            NamespaceRef, NativeDeleteRequest, NativeGetRequest, NativeQueryMode,
            NativeQueryOptions, NativeQueryRequest, NativeUpsertRequest,
        },
    },
    catalog::{Catalog, ListRequest, MemoryCatalog, ObjectCatalog},
    engine::{Engine, Principal},
    metadata::{memory::MemoryMetadata, object::ObjectMetadata},
    model::{Document, FORMAT_VERSION, IndexId, IndexSchema, Metric},
    storage::ObjectStoreBlob,
    text::FusionStrategy,
};
use s3v_format::{
    MAX_LOGICAL_SHARDS, ShardRouting, shard_for_key, shard_for_key_with_routing,
    shard_idempotency_token,
};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

fn api_config() -> ApiConfig {
    ApiConfig {
        region: "us-west-2".into(),
        account_id: "123456789012".into(),
        writer_owner: "sharded_test_writer".into(),
    }
}

struct MemoryFixture {
    api: Arc<Api>,
    catalog: Arc<MemoryCatalog>,
    principal: Principal,
}

fn memory_fixture_with_engine(engine: Arc<Engine>, metadata: Arc<MemoryMetadata>) -> MemoryFixture {
    let catalog = Arc::new(MemoryCatalog::new(metadata));
    let api = Arc::new(Api::new(engine, catalog.clone(), api_config()).unwrap());
    MemoryFixture {
        api,
        catalog,
        principal: Principal::local("tenant-sharded".into()).unwrap(),
    }
}

fn default_memory_fixture() -> MemoryFixture {
    let metadata = Arc::new(MemoryMetadata::default());
    let store = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())).with_conditional_blobs());
    let engine = Arc::new(Engine::new(metadata.clone(), store));
    memory_fixture_with_engine(engine, metadata)
}

async fn dispatch_ok(api: &Api, principal: &Principal, op: &str, input: Value) -> Value {
    let resp: ApiResponse = api
        .dispatch(principal, op, &serde_json::to_vec(&input).unwrap())
        .await;
    assert_eq!(
        resp.status, 200,
        "{op} failed ({}): {}",
        resp.status, resp.body
    );
    resp.body
}

async fn dispatch_raw(api: &Api, principal: &Principal, op: &str, input: Value) -> ApiResponse {
    api.dispatch(principal, op, &serde_json::to_vec(&input).unwrap())
        .await
}

fn unit_vector(dim: usize, seed_idx: usize, cluster: usize) -> Vec<f32> {
    let mut prng = (seed_idx as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(0xBF58_476D_1CE4_E5B9);
    let mut next_signed = || -> f32 {
        prng ^= prng << 13;
        prng ^= prng >> 7;
        prng ^= prng << 17;
        ((prng & 0xFFFF) as f32 / 32_768.0) - 1.0
    };
    let mut v = vec![0.0_f32; dim];
    let dominant = cluster % dim;
    let secondary = (cluster + 3) % dim;
    for (d, slot) in v.iter_mut().enumerate() {
        *slot = 0.05 * next_signed();
        if d == dominant {
            *slot += 1.0;
        } else if d == secondary {
            *slot += 0.35;
        }
    }
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    for slot in &mut v {
        *slot /= norm;
    }
    v
}

fn cosine_distance(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    1.0 - (dot / (na.sqrt() * nb.sqrt()))
}

#[tokio::test]
async fn sharded_k8_s3vectors_crud_idempotent_retry_and_bucket_retirement() {
    let store_backend: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
    let metadata = Arc::new(
        ObjectMetadata::new(store_backend.clone(), "sharded-crud", None)
            .unwrap()
            .with_collapsed_direct_wal(true),
    );
    let catalog = Arc::new(
        ObjectCatalog::new(
            store_backend.clone(),
            "sharded-crud",
            None,
            metadata.clone(),
        )
        .unwrap(),
    );
    let blobs = Arc::new(ObjectStoreBlob::new(store_backend).with_conditional_blobs());
    let engine = Arc::new(Engine::new(metadata.clone(), blobs));
    let api = Arc::new(Api::new(engine.clone(), catalog.clone(), api_config()).unwrap());
    let principal = Principal::local("tenant-k8-crud".into()).unwrap();

    let bucket = "sharded-crud-bucket";
    let index = "sharded-k8-index";
    dispatch_ok(
        &api,
        &principal,
        "CreateVectorBucket",
        json!({ "vectorBucketName": bucket }),
    )
    .await;
    dispatch_ok(
        &api,
        &principal,
        "CreateIndex",
        json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "dimension": 16,
            "distanceMetric": "cosine",
            "dataType": "float32",
            "shard_count": 8
        }),
    )
    .await;

    let record = catalog
        .get_index(principal.tenant(), bucket, index)
        .await
        .unwrap();
    assert!(record.is_sharded());
    assert_eq!(record.shard_count(), 8);
    assert_eq!(record.effective_shards().len(), 8);
    const { assert!(MAX_LOGICAL_SHARDS >= 128) };

    // Ensure keys distribute across all 8 shards and verify deterministic idempotency tokens.
    let mut shard_coverage = BTreeSet::new();
    let mut vectors_payload = Vec::with_capacity(96);
    let mut expected: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    for i in 0..96usize {
        let key = format!("doc-{i:04}");
        let shard = shard_for_key(&key, 8);
        shard_coverage.insert(shard);
        let token_a = shard_idempotency_token("write-batch-001", shard);
        let token_b = shard_idempotency_token("write-batch-001", shard);
        assert_eq!(token_a, token_b);
        assert!(token_a.len() <= 64);

        let vec = unit_vector(16, i + 1, i % 8);
        expected.insert(key.clone(), vec.clone());
        vectors_payload.push(json!({
            "key": key,
            "data": { "float32": vec },
            "metadata": { "shard_hint": shard as i64, "slot": i as i64 }
        }));
    }
    assert_eq!(
        shard_coverage.len(),
        8,
        "all 8 physical shards must be covered"
    );

    // PutVectors + idempotent replay with matching clientToken across all 8 shards.
    let put_req = json!({
        "vectorBucketName": bucket,
        "indexName": index,
        "vectors": vectors_payload,
        "clientToken": "put-sharded-token-000001"
    });
    dispatch_ok(&api, &principal, "PutVectors", put_req.clone()).await;
    dispatch_ok(&api, &principal, "PutVectors", put_req).await;

    // Update a cross-shard subset + read all 96 keys (plus a missing key) via GetVectors.
    let mut all_keys: Vec<String> = expected.keys().cloned().collect();
    all_keys.push("missing-key-9999".into());
    let got = dispatch_ok(
        &api,
        &principal,
        "GetVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "keys": all_keys,
            "returnData": true,
            "returnMetadata": true
        }),
    )
    .await;
    let returned = got["vectors"].as_array().unwrap();
    assert_eq!(returned.len(), 96);
    for entry in returned {
        let key = entry["key"].as_str().unwrap();
        let data: Vec<f32> = entry["data"]["float32"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        assert_eq!(data, expected[key]);
        assert_eq!(
            entry["metadata"]["shard_hint"].as_i64().unwrap(),
            shard_for_key(key, 8) as i64
        );
    }

    // Delete 16 keys spanning shards + idempotent replay.
    let deleted_keys: Vec<String> = (0..16).map(|i| format!("doc-{:04}", i * 5)).collect();
    let del_req = json!({
        "vectorBucketName": bucket,
        "indexName": index,
        "keys": deleted_keys,
        "clientToken": "del-sharded-token-000001"
    });
    dispatch_ok(&api, &principal, "DeleteVectors", del_req.clone()).await;
    dispatch_ok(&api, &principal, "DeleteVectors", del_req).await;

    let check_keys: Vec<String> = (0..32).map(|i| format!("doc-{i:04}")).collect();
    let after_del = dispatch_ok(
        &api,
        &principal,
        "GetVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "keys": check_keys,
            "returnData": false,
            "returnMetadata": true
        }),
    )
    .await;
    let survived_keys: BTreeSet<String> = after_del["vectors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["key"].as_str().unwrap().to_string())
        .collect();
    for dk in &deleted_keys {
        assert!(
            !survived_keys.contains(dk),
            "deleted key {dk} leaked in GetVectors"
        );
    }

    // DeleteIndex must queue all 8 physical shards for retirement and DeleteVectorBucket must succeed.
    dispatch_ok(
        &api,
        &principal,
        "DeleteIndex",
        json!({
            "vectorBucketName": bucket,
            "indexName": index
        }),
    )
    .await;
    let retired = catalog
        .list_retired_indexes(
            principal.tenant(),
            ListRequest {
                prefix: "",
                max_results: 64,
                next_token: None,
            },
        )
        .await
        .unwrap();
    let retired_ids: BTreeSet<IndexId> =
        retired.items.iter().map(|entry| entry.id.clone()).collect();
    for shard_id in record.effective_shards() {
        assert!(
            retired_ids.contains(shard_id),
            "retired catalog list must contain shard {}",
            shard_id.index
        );
    }
    dispatch_ok(
        &api,
        &principal,
        "DeleteVectorBucket",
        json!({ "vectorBucketName": bucket }),
    )
    .await;
    let get_bucket = dispatch_raw(
        &api,
        &principal,
        "GetVectorBucket",
        json!({ "vectorBucketName": bucket }),
    )
    .await;
    assert_eq!(get_bucket.status, 404);
}

#[tokio::test]
async fn sharded_k16_list_vectors_stateless_pagination_and_segments() {
    let fixture = default_memory_fixture();
    let bucket = "sharded-k16-list-bucket";
    let index = "sharded-k16-list";
    dispatch_ok(
        &fixture.api,
        &fixture.principal,
        "CreateVectorBucket",
        json!({ "vectorBucketName": bucket }),
    )
    .await;
    dispatch_ok(
        &fixture.api,
        &fixture.principal,
        "CreateIndex",
        json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "dimension": 8,
            "distanceMetric": "cosine",
            "dataType": "float32",
            "shard_count": 16
        }),
    )
    .await;

    let mut coverage = BTreeSet::new();
    let mut batch = Vec::with_capacity(120);
    let mut live_keys = BTreeSet::new();
    for i in 0..120usize {
        let key = format!("item-{i:04}");
        coverage.insert(shard_for_key(&key, 16));
        live_keys.insert(key.clone());
        batch.push(json!({
            "key": key,
            "data": { "float32": unit_vector(8, i + 10, i % 16) },
            "metadata": { "seq": i as i64 }
        }));
    }
    assert_eq!(coverage.len(), 16, "all 16 shards must receive keys");
    dispatch_ok(
        &fixture.api,
        &fixture.principal,
        "PutVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "vectors": batch
        }),
    )
    .await;

    let deletes: Vec<String> = (0..24).map(|i| format!("item-{:04}", i * 5)).collect();
    for key in &deletes {
        live_keys.remove(key);
    }
    dispatch_ok(
        &fixture.api,
        &fixture.principal,
        "DeleteVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "keys": deletes
        }),
    )
    .await;

    // Unaligned page size (11 across 16 shards) must traverse exact sorted order with 0 duplicates/skips.
    let mut observed = Vec::new();
    let mut next_token: Option<String> = None;
    loop {
        let mut req = json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "maxResults": 11,
            "returnMetadata": true
        });
        if let Some(tok) = &next_token {
            req["nextToken"] = json!(tok);
        }
        let page = dispatch_ok(&fixture.api, &fixture.principal, "ListVectors", req).await;
        let entries = page["vectors"].as_array().unwrap();
        for entry in entries {
            let k = entry["key"].as_str().unwrap().to_string();
            if let Some(prev) = observed.last() {
                assert!(
                    prev < &k,
                    "keys must be strictly ascending across shards: {prev} vs {k}"
                );
            }
            observed.push(k);
        }
        next_token = page
            .get("nextToken")
            .and_then(Value::as_str)
            .map(str::to_owned);
        if next_token.is_none() {
            break;
        }
    }
    let expected: Vec<String> = live_keys.iter().cloned().collect();
    assert_eq!(observed, expected);

    // Parallel segmented listing across 4 segments must partition the live corpus cleanly.
    let mut segmented = BTreeSet::new();
    for segment_idx in 0..4 {
        let mut seg_token: Option<String> = None;
        loop {
            let mut req = json!({
                "vectorBucketName": bucket,
                "indexName": index,
                "maxResults": 13,
                "segmentCount": 4,
                "segmentIndex": segment_idx
            });
            if let Some(tok) = &seg_token {
                req["nextToken"] = json!(tok);
            }
            let page = dispatch_ok(&fixture.api, &fixture.principal, "ListVectors", req).await;
            for entry in page["vectors"].as_array().unwrap() {
                let k = entry["key"].as_str().unwrap().to_string();
                assert!(segmented.insert(k), "duplicate key across segments");
            }
            seg_token = page
                .get("nextToken")
                .and_then(Value::as_str)
                .map(str::to_owned);
            if seg_token.is_none() {
                break;
            }
        }
    }
    assert_eq!(segmented, live_keys);
}

#[tokio::test]
async fn sharded_k8_query_vectors_exact_and_rabitq_hierarchical_ivf_recall_and_filters() {
    let metadata = Arc::new(MemoryMetadata::default());
    let store = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())).with_conditional_blobs());
    let hier_options = s3v_index::HierarchicalTrainingOptions {
        target_posting_bytes: 512,
        l0_clusters: 4,
        l1_per_l0: 4,
        samples_per_centroid: 16,
        max_distance_coordinates: 100_000_000_000,
        seed: 2029,
        ..Default::default()
    };
    let engine = Arc::new(
        Engine::new(metadata.clone(), store)
            .with_hierarchical_ivf(hier_options)
            .unwrap()
            .with_hierarchical_l0_probes(4)
            .unwrap()
            .with_rabitq_compact_candidates(Some(64), true)
            .with_centroid_probes(8)
            .with_max_l1_delta_segments(4)
            .unwrap()
            .with_checkpoint_cache_policy(64 * 1024 * 1024, true)
            .with_shared_checkpoint_loads(true)
            .with_centroid_training_budget(64 * 1024 * 1024)
            .unwrap(),
    );
    let fixture = memory_fixture_with_engine(engine.clone(), metadata.clone());
    let bucket = "sharded-k8-query-bucket";
    let index = "sharded-k8-query";

    dispatch_ok(
        &fixture.api,
        &fixture.principal,
        "CreateVectorBucket",
        json!({ "vectorBucketName": bucket }),
    )
    .await;
    dispatch_ok(
        &fixture.api,
        &fixture.principal,
        "CreateIndex",
        json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "dimension": 64,
            "distanceMetric": "cosine",
            "dataType": "float32",
            "shard_count": 8
        }),
    )
    .await;

    let mut live_docs: BTreeMap<String, (Vec<f32>, String)> = BTreeMap::new();
    let total = 384usize;
    let mut batch = Vec::with_capacity(total);
    for i in 0..total {
        let key = format!("vec-{i:04}");
        let cluster = i % 16;
        let group = if i % 2 == 0 { "even" } else { "odd" }.to_string();
        let vec = unit_vector(64, i + 100, cluster);
        live_docs.insert(key.clone(), (vec.clone(), group.clone()));
        batch.push(json!({
            "key": key,
            "data": { "float32": vec },
            "metadata": { "group": group, "cluster": cluster as i64 }
        }));
    }
    dispatch_ok(
        &fixture.api,
        &fixture.principal,
        "PutVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "vectors": batch
        }),
    )
    .await;

    // 1. Pre-checkpoint WAL exact scatter-gather query parity.
    let probe_vec = unit_vector(64, 100, 0);
    let wal_resp = dispatch_ok(
        &fixture.api,
        &fixture.principal,
        "QueryVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "queryVector": { "float32": probe_vec },
            "topK": 10,
            "returnDistance": true,
            "returnMetadata": true
        }),
    )
    .await;
    let wal_hits: Vec<String> = wal_resp["vectors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["key"].as_str().unwrap().to_string())
        .collect();
    let mut exact_all: Vec<(String, f64)> = live_docs
        .iter()
        .map(|(k, (v, _))| (k.clone(), cosine_distance(&probe_vec, v)))
        .collect();
    exact_all.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    let exact_top10: Vec<String> = exact_all.into_iter().take(10).map(|(k, _)| k).collect();
    assert_eq!(wal_hits, exact_top10);

    // 2. Checkpoint all 8 physical shards into Format 16 RaBitQ Hierarchical IVF.
    let record = fixture
        .catalog
        .get_index(fixture.principal.tenant(), bucket, index)
        .await
        .unwrap();
    for shard_id in record.effective_shards() {
        let writer = engine
            .ensure_api_writer(&fixture.principal, shard_id, "sharded_test_writer")
            .await
            .unwrap();
        engine
            .checkpoint(&fixture.principal, shard_id, &writer, 0)
            .await
            .unwrap();
    }

    // 3. Delete 16 keys and upsert 8 keys across shards -> L1 delta checkpoint + live WAL overlay.
    let del_keys: Vec<String> = (0..16).map(|i| format!("vec-{:04}", i * 24)).collect();
    for k in &del_keys {
        live_docs.remove(k);
    }
    dispatch_ok(
        &fixture.api,
        &fixture.principal,
        "DeleteVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "keys": del_keys
        }),
    )
    .await;
    let upd_payload: Vec<Value> = (0..8)
        .map(|i| {
            let key = format!("vec-{:04}", i * 24 + 1);
            let vec = unit_vector(64, 9000 + i, i % 16);
            live_docs.insert(key.clone(), (vec.clone(), "even".into()));
            json!({
                "key": key,
                "data": { "float32": vec },
                "metadata": { "group": "even", "cluster": (i % 16) as i64 }
            })
        })
        .collect();
    dispatch_ok(
        &fixture.api,
        &fixture.principal,
        "PutVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "vectors": upd_payload
        }),
    )
    .await;
    for shard_id in record.effective_shards() {
        let writer = engine
            .ensure_api_writer(&fixture.principal, shard_id, "sharded_test_writer")
            .await
            .unwrap();
        let _ = engine
            .checkpoint(&fixture.principal, shard_id, &writer, 0)
            .await;
    }

    // Add live L0 WAL tail write on top of L1 delta + L2 base.
    let wal_key = "vec-0001".to_string();
    let wal_vec = unit_vector(64, 50000, 0);
    live_docs.insert(wal_key.clone(), (wal_vec.clone(), "even".into()));
    dispatch_ok(
        &fixture.api,
        &fixture.principal,
        "PutVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "vectors": [{
                "key": wal_key,
                "data": { "float32": wal_vec },
                "metadata": { "group": "even", "cluster": 0 }
            }]
        }),
    )
    .await;

    // Verify high recall@10 across 12 queries (both unfiltered and metadata-filtered) and zero deleted keys.
    let deleted_set: BTreeSet<String> = del_keys.into_iter().collect();
    let mut hits = 0usize;
    let queries = 12usize;
    for q in 0..queries {
        let query_vec = unit_vector(64, 20_000 + q, q % 16);
        let resp = dispatch_ok(
            &fixture.api,
            &fixture.principal,
            "QueryVectors",
            json!({
                "vectorBucketName": bucket,
                "indexName": index,
                "queryVector": { "float32": query_vec },
                "topK": 10,
                "returnDistance": true
            }),
        )
        .await;
        let ann_keys: BTreeSet<String> = resp["vectors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v["key"].as_str().unwrap().to_string())
            .collect();
        for k in &ann_keys {
            assert!(
                !deleted_set.contains(k),
                "deleted key {k} returned by QueryVectors"
            );
        }
        let mut oracle: Vec<(String, f64)> = live_docs
            .iter()
            .map(|(k, (v, _))| (k.clone(), cosine_distance(&query_vec, v)))
            .collect();
        oracle.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        let truth: BTreeSet<String> = oracle.into_iter().take(10).map(|(k, _)| k).collect();
        hits += ann_keys.intersection(&truth).count();
    }
    let recall = hits as f64 / (queries * 10) as f64;
    assert!(
        recall >= 0.95,
        "expected K=8 RaBitQ Hierarchical IVF recall@10 >= 0.95, got {recall:.3}"
    );

    // Filtered QueryVectors across K=8 shards.
    let filter_vec = unit_vector(64, 50_000, 0);
    let filtered = dispatch_ok(
        &fixture.api,
        &fixture.principal,
        "QueryVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "queryVector": { "float32": filter_vec },
            "topK": 10,
            "filter": { "group": { "$eq": "even" } },
            "returnMetadata": true
        }),
    )
    .await;
    let filtered_hits = filtered["vectors"].as_array().unwrap();
    assert_eq!(filtered_hits.len(), 10);
    for entry in filtered_hits {
        let key = entry["key"].as_str().unwrap();
        assert!(!deleted_set.contains(key));
        assert_eq!(entry["metadata"]["group"].as_str().unwrap(), "even");
    }
    assert_eq!(filtered_hits[0]["key"].as_str().unwrap(), "vec-0001");
}

#[tokio::test]
async fn sharded_k8_native_api_vector_facets_and_parallel_bm25_rrf_linear_hybrid() {
    let fixture = default_memory_fixture();
    let native = NativeApi::new(fixture.api.clone());
    let ns = NamespaceRef {
        namespace: "native-sharded-k8".into(),
        index: NativeApi::DEFAULT_INDEX_NAME.into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };

    let created = native
        .create_namespace_with_shards(&fixture.principal, &ns, &schema, Vec::new(), Some(8))
        .await
        .unwrap();
    assert!(created.is_sharded());
    assert_eq!(created.shard_count(), 8);

    let mut docs = Vec::with_capacity(96);
    let mut coverage = BTreeSet::new();
    let mut expected_categories: BTreeMap<String, u64> = BTreeMap::new();
    let mut expected_tiers: BTreeMap<String, u64> = BTreeMap::new();
    let categories = ["rust", "storage", "search"];
    for i in 0..96usize {
        let key = format!("nat-{i:04}");
        coverage.insert(shard_for_key(&key, 8));
        let cat = categories[i % categories.len()].to_string();
        let tier = if i % 4 == 0 { "pro" } else { "free" }.to_string();
        *expected_categories.entry(cat.clone()).or_insert(0) += 1;
        *expected_tiers.entry(tier.clone()).or_insert(0) += 1;
        let text = match i {
            7 => "raft distributed storage consensus quorum fast shard".to_string(),
            31 => "distributed object storage compaction shards".to_string(),
            59 => "rust vector search quantization".to_string(),
            _ => format!("s3search {cat} document ordinal {i}"),
        };
        docs.push(Document {
            key,
            vector: unit_vector(8, i + 1, i % 8),
            metadata: BTreeMap::from([
                ("category".into(), json!(cat)),
                ("tier".into(), json!(tier)),
                ("ord".into(), json!(i as i64)),
            ]),
            text: Some(text),
        });
    }
    assert_eq!(coverage.len(), 8);

    let upsert_req = NativeUpsertRequest {
        namespace: ns.clone(),
        documents: docs,
        idempotency_key: Some("native-sharded-upsert-1".into()),
    };
    native
        .upsert(&fixture.principal, upsert_req.clone())
        .await
        .unwrap();
    native.upsert(&fixture.principal, upsert_req).await.unwrap();

    // Verify Get spanning multiple shards.
    let fetched = native
        .get(
            &fixture.principal,
            NativeGetRequest {
                namespace: ns.clone(),
                keys: vec!["nat-0007".into(), "nat-0031".into(), "nat-0059".into()],
                include_vector: true,
                include_metadata: true,
                include_text: true,
            },
        )
        .await
        .unwrap();
    assert_eq!(fetched.len(), 3);

    // Vector query with facet sums aggregated across all 8 shards (`top_k = 100` covers all 96 docs).
    let vec_resp = native
        .query_with_options(
            &fixture.principal,
            NativeQueryRequest {
                namespace: ns.clone(),
                mode: NativeQueryMode::Vector,
                vector: Some(unit_vector(8, 8, 7)),
                text_query: None,
                top_k: 100,
                filter: None,
                fusion: FusionStrategy::default(),
                include_vector: false,
                include_metadata: true,
                include_text: true,
            },
            NativeQueryOptions {
                facets: vec!["category".into(), "tier".into()],
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(vec_resp.hits.len(), 96);
    let cat_facets: BTreeMap<String, u64> = vec_resp.facets["category"]
        .iter()
        .map(|b| (b.value.as_str().unwrap().to_string(), b.count))
        .collect();
    let tier_facets: BTreeMap<String, u64> = vec_resp.facets["tier"]
        .iter()
        .map(|b| (b.value.as_str().unwrap().to_string(), b.count))
        .collect();
    assert_eq!(cat_facets, expected_categories);
    assert_eq!(tier_facets, expected_tiers);

    #[cfg(feature = "lexical-search")]
    {
        // Parallel BM25 lexical search + cross-shard score calibration + facets.
        let lex_resp = native
            .query_with_options(
                &fixture.principal,
                NativeQueryRequest {
                    namespace: ns.clone(),
                    mode: NativeQueryMode::Lexical,
                    vector: None,
                    text_query: Some("raft distributed storage consensus".into()),
                    top_k: 5,
                    filter: None,
                    fusion: FusionStrategy::default(),
                    include_vector: false,
                    include_metadata: true,
                    include_text: true,
                },
                NativeQueryOptions {
                    facets: vec!["category".into()],
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert!(!lex_resp.hits.is_empty());
        assert_eq!(lex_resp.hits[0].key, "nat-0007");
        let lex_cat_sum: u64 = lex_resp.facets["category"].iter().map(|b| b.count).sum();
        assert_eq!(lex_cat_sum, lex_resp.hits.len() as u64);

        // Hybrid RRF across all 8 shards (`top_k = 10` matches across shards).
        let rrf_resp = native
            .query_with_options(
                &fixture.principal,
                NativeQueryRequest {
                    namespace: ns.clone(),
                    mode: NativeQueryMode::Hybrid,
                    vector: Some(unit_vector(8, 8, 7)),
                    text_query: Some("raft distributed storage".into()),
                    top_k: 10,
                    filter: None,
                    fusion: FusionStrategy::Rrf { k: 60 },
                    include_vector: false,
                    include_metadata: true,
                    include_text: true,
                },
                NativeQueryOptions {
                    facets: vec!["tier".into()],
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert!(!rrf_resp.hits.is_empty());
        assert_eq!(rrf_resp.hits[0].key, "nat-0007");
        assert!(rrf_resp.hits[0].lexical_rank.is_some());
        assert!(rrf_resp.hits[0].vector_rank.is_some());
        let tier_sum: u64 = rrf_resp.facets["tier"].iter().map(|b| b.count).sum();
        assert_eq!(tier_sum, rrf_resp.hits.len() as u64);

        // Hybrid Linear fusion across all 8 shards.
        let linear_resp = native
            .query_with_options(
                &fixture.principal,
                NativeQueryRequest {
                    namespace: ns.clone(),
                    mode: NativeQueryMode::Hybrid,
                    vector: Some(unit_vector(8, 8, 7)),
                    text_query: Some("raft distributed storage".into()),
                    top_k: 10,
                    filter: None,
                    fusion: FusionStrategy::Linear { alpha: 0.6 },
                    include_vector: false,
                    include_metadata: false,
                    include_text: false,
                },
                NativeQueryOptions::default(),
            )
            .await
            .unwrap();
        assert!(!linear_resp.hits.is_empty());
        assert_eq!(linear_resp.hits[0].key, "nat-0007");
    }

    // Delete across shards and verify deletion + namespace cleanup.
    let del_req = NativeDeleteRequest {
        namespace: ns.clone(),
        keys: vec!["nat-0007".into(), "nat-0031".into()],
        idempotency_key: Some("native-sharded-del-1".into()),
    };
    native
        .delete(&fixture.principal, del_req.clone())
        .await
        .unwrap();
    native.delete(&fixture.principal, del_req).await.unwrap();
    let after_del = native
        .get(
            &fixture.principal,
            NativeGetRequest {
                namespace: ns.clone(),
                keys: vec!["nat-0007".into(), "nat-0031".into(), "nat-0059".into()],
                include_vector: false,
                include_metadata: false,
                include_text: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(after_del.len(), 1);
    assert_eq!(after_del[0].key, "nat-0059");

    native
        .delete_namespace(&fixture.principal, &ns)
        .await
        .unwrap();
    assert!(
        fixture
            .catalog
            .get_index(fixture.principal.tenant(), &ns.namespace, &ns.index)
            .await
            .is_err()
    );
}

#[tokio::test]
async fn logical_shard_boundary_lifecycle_and_invalid_count_rejection() {
    assert_eq!(MAX_LOGICAL_SHARDS, 4096);
    let backend = Arc::new(InMemory::new());
    let metadata = Arc::new(ObjectMetadata::new(backend.clone(), "sh-boundary", None).unwrap());
    let catalog = Arc::new(
        ObjectCatalog::new(backend.clone(), "sh-boundary", None, metadata.clone()).unwrap(),
    );
    let store = Arc::new(ObjectStoreBlob::new(backend.clone()).with_conditional_blobs());
    let engine = Arc::new(Engine::new(metadata.clone(), store.clone()));
    let api = Arc::new(
        Api::new(engine, catalog.clone(), api_config())
            .unwrap()
            .with_default_index_shards(8)
            .unwrap()
            .with_global_tree_shard_probes(16),
    );
    let native = NativeApi::new(Arc::clone(&api));
    let principal = Principal::local("tenant-boundary".into()).unwrap();
    let bucket = "boundary-bkt";
    dispatch_ok(
        &api,
        &principal,
        "CreateVectorBucket",
        json!({ "vectorBucketName": bucket }),
    )
    .await;

    // Invalid shard_count (0 and MAX_LOGICAL_SHARDS + 1) must fail before allocating shards or catalog entries.
    let objs_before: Vec<_> = backend.list(None).try_collect().await.unwrap();
    let list_before = catalog
        .list_indexes(principal.tenant(), bucket, ListRequest::default())
        .await
        .unwrap();
    assert!(list_before.items.is_empty());

    for bad in [0usize, MAX_LOGICAL_SHARDS + 1] {
        let s3v_resp = dispatch_raw(
            &api,
            &principal,
            "CreateIndex",
            json!({
                "vectorBucketName": bucket,
                "indexName": format!("bad-s3v-{bad}"),
                "dimension": 4,
                "distanceMetric": "cosine",
                "dataType": "float32",
                "shard_count": bad,
            }),
        )
        .await;
        assert_eq!(
            s3v_resp.status, 400,
            "S3Vectors expected 400 for shard_count={bad}"
        );

        let nat_err = native
            .create_namespace_with_options(
                &principal,
                &NamespaceRef {
                    namespace: bucket.into(),
                    index: format!("bad-nat-{bad}"),
                },
                &IndexSchema {
                    version: FORMAT_VERSION,
                    dimension: 4,
                    metric: Metric::Cosine,
                },
                Vec::new(),
                Some(bad),
                ShardRouting::HashTag,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(nat_err, s3search::Error::Invalid(_)),
            "Native expected Invalid for shard_count={bad}, got {nat_err:?}"
        );
    }
    let objs_after: Vec<_> = backend.list(None).try_collect().await.unwrap();
    assert_eq!(
        objs_before.len(),
        objs_after.len(),
        "rejected invalid shard_count must not allocate metadata objects"
    );
    assert!(
        catalog
            .list_indexes(principal.tenant(), bucket, ListRequest::default())
            .await
            .unwrap()
            .items
            .is_empty()
    );

    // Lifecycle across boundary shard counts: [1, 511, 512, 513, 768, 1023, 1024].
    // Each shard count runs in its own isolated tenant so accumulated pending retirement receipts
    // do not trip one tenant's MAX_TENANT_RESOURCES ceiling across independent test cases.
    for &shards in &[1usize, 511, 512, 513, 768, 1024, 4095, 4096] {
        let principal = Principal::local(format!("tenant-boundary-{shards}")).unwrap();
        dispatch_ok(
            &api,
            &principal,
            "CreateVectorBucket",
            json!({ "vectorBucketName": bucket }),
        )
        .await;
        let idx_name = format!("bndry-{shards}");
        dispatch_ok(
            &api,
            &principal,
            "CreateIndex",
            json!({
                "vectorBucketName": bucket,
                "indexName": idx_name,
                "dimension": 4,
                "distanceMetric": "cosine",
                "dataType": "float32",
                "shard_count": shards,
                "shard_routing": "hash_tag",
            }),
        )
        .await;

        let rec = catalog
            .get_index(principal.tenant(), bucket, &idx_name)
            .await
            .unwrap();
        assert_eq!(rec.shard_count(), shards);
        assert_eq!(rec.effective_shards().len(), shards);

        // Route keys touching ordinal 0, middle, and highest ordinal `shards - 1`, plus key_hash/hash_tag.
        let low_key = "s0__low-doc".to_owned();
        let mid_ord = shards / 2;
        let mid_key = format!("s{mid_ord}__mid-doc");
        let high_ord = shards - 1;
        let high_key = format!("s{high_ord}__high-doc");
        let tag_key = "ht_group-a__tagged".to_owned();
        assert_eq!(
            shard_for_key_with_routing(&low_key, shards, ShardRouting::HashTag),
            0
        );
        assert_eq!(
            shard_for_key_with_routing(&mid_key, shards, ShardRouting::HashTag),
            mid_ord
        );
        assert_eq!(
            shard_for_key_with_routing(&high_key, shards, ShardRouting::HashTag),
            high_ord
        );
        assert_eq!(
            shard_for_key_with_routing(&tag_key, shards, ShardRouting::HashTag),
            shard_for_key("group-a", shards)
        );

        let keys = vec![
            low_key.clone(),
            mid_key.clone(),
            high_key.clone(),
            tag_key.clone(),
        ];
        let vecs: Vec<Value> = keys
            .iter()
            .enumerate()
            .map(|(i, k)| {
                json!({
                    "key": k,
                    "data": { "float32": unit_vector(4, i + 1, i % 4) },
                    "metadata": { "shard_count": shards as i64 }
                })
            })
            .collect();
        dispatch_ok(
            &api,
            &principal,
            "PutVectors",
            json!({
                "vectorBucketName": bucket,
                "indexName": idx_name,
                "vectors": vecs,
            }),
        )
        .await;

        let got = dispatch_ok(
            &api,
            &principal,
            "GetVectors",
            json!({
                "vectorBucketName": bucket,
                "indexName": idx_name,
                "keys": keys,
                "returnData": true,
                "returnMetadata": true,
            }),
        )
        .await;
        assert_eq!(got["vectors"].as_array().unwrap().len(), 4);

        let listed = dispatch_ok(
            &api,
            &principal,
            "ListIndexes",
            json!({ "vectorBucketName": bucket, "prefix": idx_name }),
        )
        .await;
        assert_eq!(listed["indexes"].as_array().unwrap().len(), 1);

        // Reopen catalog + Api on same backend to verify recovery/reopen state.
        let reopened_meta =
            Arc::new(ObjectMetadata::new(backend.clone(), "sh-boundary", None).unwrap());
        let reopened_cat = Arc::new(
            ObjectCatalog::new(backend.clone(), "sh-boundary", None, reopened_meta.clone())
                .unwrap(),
        );
        let reopened_store =
            Arc::new(ObjectStoreBlob::new(backend.clone()).with_conditional_blobs());
        let reopened_engine = Arc::new(Engine::new(reopened_meta, reopened_store));
        let reopened_api =
            Arc::new(Api::new(reopened_engine, reopened_cat.clone(), api_config()).unwrap());
        let after_reopen = dispatch_ok(
            &reopened_api,
            &principal,
            "GetVectors",
            json!({
                "vectorBucketName": bucket,
                "indexName": idx_name,
                "keys": [high_key],
                "returnData": false,
                "returnMetadata": true,
            }),
        )
        .await;
        assert_eq!(after_reopen["vectors"].as_array().unwrap().len(), 1);

        // Clean retirement.
        dispatch_ok(
            &reopened_api,
            &principal,
            "DeleteIndex",
            json!({
                "vectorBucketName": bucket,
                "indexName": idx_name,
            }),
        )
        .await;
        assert!(
            reopened_cat
                .get_index(principal.tenant(), bucket, &idx_name)
                .await
                .is_err()
        );
    }
}
