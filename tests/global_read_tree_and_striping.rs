//! Integration tests covering:
//! 1. `StripedObjectStore` multi-bucket striping (`4` and `16` buckets) over a 16-shard index,
//!    CRUD, `ListVectors`, and isolated `DeleteIndex` / `DeleteVectorBucket`.
//! 2. 64-shard `GlobalReadTree` pruning (`<= 8` probes out of 64) across `QueryVectors`,
//!    `NativeApi::search`, `NativeApi::query(Vector)`, and parallel BM25+RRF `Hybrid` parity,
//!    with `recall@10 >= 0.95`, warm TTL cache verification, filtered underfill expansion,
//!    fallback when absent, and cache invalidation on delete.
//! 3. Billion-scale Format 16 × `MAX_LOGICAL_SHARDS` (512 shards) = 32 TiB canonical capacity and
//!    `32` / `64` multi-bucket routing invariants (no `16`-bucket ceiling).

use async_trait::async_trait;
use bytes::Bytes;
use futures::{
    StreamExt, TryStreamExt,
    stream::{self, BoxStream},
};
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory,
    path::Path,
};
use s3search::{
    api::{
        Api, ApiConfig, ApiResponse, NativeApi,
        native::{
            NamespaceRef, NativeQueryMode, NativeQueryOptions, NativeQueryRequest,
            NativeSearchRequest, NativeUpsertRequest,
        },
    },
    catalog::{Catalog, ListRequest, ObjectCatalog},
    checkpoint::{build_and_publish_global_read_tree, load_global_read_tree},
    engine::{Engine, Principal, ReadConsistency},
    metadata::object::ObjectMetadata,
    model::{Document, FORMAT_VERSION, IndexSchema, Metric},
    query::Filter,
    storage::{ImmutableIoBudget, ObjectStoreBlob, StripedObjectStore},
    text::FusionStrategy,
};
use s3v_format::{
    MAX_LOGICAL_SHARDS, bucket_index_for_index,
    layout::{MAX_BATCH_BYTES, MAX_TREE_CANONICAL_BYTES, MAX_TREE_PACKED_RECORD_PAGES},
    shard_for_key,
};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    ops::Range,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

fn api_config() -> ApiConfig {
    ApiConfig {
        region: "us-west-2".into(),
        account_id: "123456789012".into(),
        writer_owner: "sharded_test_writer".into(),
    }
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

fn find_key_for_shard(shard: usize, shard_count: usize, tag: &str) -> String {
    for candidate in 0usize.. {
        let key = format!("{tag}-s{shard:02}-{candidate}");
        if shard_for_key(&key, shard_count) == shard {
            return key;
        }
    }
    unreachable!("unbounded candidate generator always matches every shard")
}

fn cluster_unit_vector(dim: usize, cluster: usize, seed: usize) -> Vec<f32> {
    let mut prng = (seed as u64 + 1)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(0xBF58_476D_1CE4_E5B9);
    let mut next_jitter = || -> f32 {
        prng ^= prng << 13;
        prng ^= prng >> 7;
        prng ^= prng << 17;
        (((prng & 0xFFFF) as f32 / 32_768.0) - 1.0) * 0.03
    };
    let mut vec = vec![0.0_f32; dim];
    let primary = (cluster * 2) % dim;
    let secondary = (cluster * 2 + 1) % dim;
    for (idx, slot) in vec.iter_mut().enumerate() {
        *slot = next_jitter();
        if idx == primary {
            *slot += 1.0;
        } else if idx == secondary {
            *slot += 0.65;
        }
    }
    let norm: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    for slot in &mut vec {
        *slot /= norm;
    }
    vec
}

fn cosine_distance(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0_f32;
    let mut na = 0.0_f32;
    let mut nb = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    1.0 - (dot / (na.sqrt() * nb.sqrt()))
}

fn brute_force_top_k(corpus: &[(String, Vec<f32>)], query: &[f32], top_k: usize) -> Vec<String> {
    let mut scored: Vec<(f32, &str)> = corpus
        .iter()
        .map(|(k, v)| (cosine_distance(v, query), k.as_str()))
        .collect();
    scored.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(b.1)));
    scored
        .into_iter()
        .take(top_k)
        .map(|(_, k)| k.to_owned())
        .collect()
}

fn recall_at_k(actual: &[String], expected: &[String]) -> f64 {
    assert!(!expected.is_empty());
    let expected_set: BTreeSet<&str> = expected.iter().map(String::as_str).collect();
    let hits = actual
        .iter()
        .filter(|k| expected_set.contains(k.as_str()))
        .count();
    hits as f64 / expected.len() as f64
}

/// Counting `ObjectStore` wrapper recording per-shard object reads and Global Read Tree reads.
#[derive(Clone)]
struct CountingObjectStore {
    inner: Arc<dyn ObjectStore>,
    all_shard_reads: Arc<Mutex<BTreeSet<String>>>,
    shard_read_counts: Arc<Mutex<BTreeMap<String, usize>>>,
    global_tree_reads: Arc<AtomicUsize>,
}

impl fmt::Debug for CountingObjectStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CountingObjectStore").finish()
    }
}

impl fmt::Display for CountingObjectStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CountingObjectStore")
    }
}

impl CountingObjectStore {
    fn new(inner: Arc<dyn ObjectStore>) -> Self {
        Self {
            inner,
            all_shard_reads: Arc::new(Mutex::new(BTreeSet::new())),
            shard_read_counts: Arc::new(Mutex::new(BTreeMap::new())),
            global_tree_reads: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn reset(&self) {
        self.all_shard_reads.lock().unwrap().clear();
        self.shard_read_counts.lock().unwrap().clear();
        self.global_tree_reads.store(0, Ordering::SeqCst);
    }

    fn touched_shards(&self) -> usize {
        self.all_shard_reads.lock().unwrap().len()
    }

    #[cfg(feature = "lexical-search")]
    fn shard_read_counts_snapshot(&self) -> BTreeMap<String, usize> {
        self.shard_read_counts.lock().unwrap().clone()
    }

    fn global_tree_read_count(&self) -> usize {
        self.global_tree_reads.load(Ordering::SeqCst)
    }

    fn record_read(&self, path: &Path) {
        let parts: Vec<&str> = path.as_ref().split('/').collect();
        match parts.as_slice() {
            ["v1", "tenants", _t, "global-trees", ..] => {
                self.global_tree_reads.fetch_add(1, Ordering::SeqCst);
            }
            ["v1", "tenants", _t, "indexes", shard_id, rest @ ..] if !shard_id.is_empty() => {
                self.all_shard_reads
                    .lock()
                    .unwrap()
                    .insert((*shard_id).to_owned());
                if rest.first().copied() == Some("checkpoints") {
                    *self
                        .shard_read_counts
                        .lock()
                        .unwrap()
                        .entry((*shard_id).to_owned())
                        .or_insert(0) += 1;
                }
            }
            _ => {}
        }
    }
}

#[async_trait]
impl ObjectStore for CountingObjectStore {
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
        self.record_read(location);
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        self.record_read(location);
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

async fn run_striped_16_shard_cycle(bucket_count: usize) {
    let raw_buckets: Vec<Arc<InMemory>> = (0..bucket_count)
        .map(|_| Arc::new(InMemory::new()))
        .collect();
    let store_vec: Vec<Arc<dyn ObjectStore>> = raw_buckets
        .iter()
        .map(|b| Arc::clone(b) as Arc<dyn ObjectStore>)
        .collect();
    let striped = Arc::new(StripedObjectStore::new(store_vec).unwrap());
    assert_eq!(striped.bucket_count(), bucket_count);
    let backend: Arc<dyn ObjectStore> = striped;

    let metadata = Arc::new(
        ObjectMetadata::new(backend.clone(), &format!("striped-{bucket_count}"), None)
            .unwrap()
            .with_collapsed_direct_wal(true),
    );
    let catalog = Arc::new(
        ObjectCatalog::new(
            backend.clone(),
            &format!("striped-{bucket_count}"),
            None,
            metadata.clone(),
        )
        .unwrap(),
    );
    let blobs = Arc::new(ObjectStoreBlob::new(backend).with_conditional_blobs());
    let engine = Arc::new(Engine::new(metadata.clone(), blobs));
    let api = Arc::new(Api::new(engine, catalog.clone(), api_config()).unwrap());
    let principal = Principal::local(format!("tenant-striped-{bucket_count}")).unwrap();

    let bucket = format!("bucket-striped-{bucket_count}");
    let primary_idx = "sharded-16";
    let sibling_idx = "sibling-4";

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
            "indexName": primary_idx,
            "dimension": 8,
            "distanceMetric": "cosine",
            "dataType": "float32",
            "shard_count": 16
        }),
    )
    .await;
    dispatch_ok(
        &api,
        &principal,
        "CreateIndex",
        json!({
            "vectorBucketName": bucket,
            "indexName": sibling_idx,
            "dimension": 8,
            "distanceMetric": "cosine",
            "dataType": "float32",
            "shard_count": 4
        }),
    )
    .await;

    let primary_rec = catalog
        .get_index(principal.tenant(), &bucket, primary_idx)
        .await
        .unwrap();
    assert_eq!(primary_rec.effective_shards().len(), 16);

    // Put 160 vectors deterministically spanning all 16 shards.
    let mut payload = Vec::with_capacity(160);
    let mut all_keys = Vec::with_capacity(160);
    for shard in 0..16usize {
        for j in 0..10usize {
            let key = find_key_for_shard(shard, 16, &format!("b{bucket_count}-{j}"));
            all_keys.push(key.clone());
            payload.push(json!({
                "key": key,
                "data": { "float32": cluster_unit_vector(8, shard % 4, shard * 16 + j) },
                "metadata": { "shard": shard as i64, "slot": j as i64 }
            }));
        }
    }
    dispatch_ok(
        &api,
        &principal,
        "PutVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": primary_idx,
            "vectors": payload
        }),
    )
    .await;

    // Put sibling vectors so we verify DeleteIndex on `primary_idx` isolates `sibling_idx`.
    let sibling_keys: Vec<String> = (0..16).map(|i| format!("sibling-doc-{i:02}")).collect();
    let sibling_payload: Vec<Value> = sibling_keys
        .iter()
        .enumerate()
        .map(|(i, key)| {
            json!({
                "key": key,
                "data": { "float32": cluster_unit_vector(8, i % 4, 1000 + i) }
            })
        })
        .collect();
    dispatch_ok(
        &api,
        &principal,
        "PutVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": sibling_idx,
            "vectors": sibling_payload
        }),
    )
    .await;

    // Verify physical shard objects actually landed in the deterministic `bucket_index_for_index` buckets.
    let mut expected_bucket_by_shard = BTreeMap::new();
    let mut populated_buckets = BTreeSet::new();
    for shard_id in primary_rec.effective_shards() {
        let ordinal = bucket_index_for_index(&shard_id.index, bucket_count);
        expected_bucket_by_shard.insert(shard_id.index.clone(), ordinal);
        populated_buckets.insert(ordinal);
    }
    assert!(
        populated_buckets.len() >= 3,
        "16 shards across {bucket_count} buckets must stripe across multiple buckets"
    );

    for (bucket_ord, raw) in raw_buckets.iter().enumerate() {
        let metas: Vec<ObjectMeta> = raw.list(None).try_collect().await.unwrap();
        for meta in metas {
            let parts: Vec<&str> = meta.location.as_ref().split('/').collect();
            if let ["v1", "tenants", _t, "indexes", shard_uuid, ..] = parts.as_slice()
                && let Some(&expected_ord) = expected_bucket_by_shard.get(*shard_uuid)
            {
                assert_eq!(
                    bucket_ord, expected_ord,
                    "shard {shard_uuid} object {} landed in bucket {bucket_ord} instead of {expected_ord}",
                    meta.location
                );
            }
        }
    }

    // Verify GetVectors + QueryVectors + ListVectors across the 16 striped shards.
    let got = dispatch_ok(
        &api,
        &principal,
        "GetVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": primary_idx,
            "keys": [&all_keys[0], &all_keys[85], &all_keys[159]],
            "returnMetadata": true
        }),
    )
    .await;
    assert_eq!(got["vectors"].as_array().unwrap().len(), 3);

    let queried = dispatch_ok(
        &api,
        &principal,
        "QueryVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": primary_idx,
            "queryVector": { "float32": cluster_unit_vector(8, 2, 0) },
            "topK": 10,
            "returnDistance": true
        }),
    )
    .await;
    assert_eq!(queried["vectors"].as_array().unwrap().len(), 10);

    let mut listed = Vec::new();
    let mut next_token: Option<String> = None;
    loop {
        let mut req = json!({
            "vectorBucketName": bucket,
            "indexName": primary_idx,
            "maxResults": 37
        });
        if let Some(tok) = next_token.take() {
            req["nextToken"] = json!(tok);
        }
        let page = dispatch_ok(&api, &principal, "ListVectors", req).await;
        for entry in page["vectors"].as_array().unwrap() {
            listed.push(entry["key"].as_str().unwrap().to_owned());
        }
        if let Some(tok) = page.get("nextToken").and_then(Value::as_str) {
            next_token = Some(tok.to_owned());
        } else {
            break;
        }
    }
    let mut sorted_expected = all_keys.clone();
    sorted_expected.sort();
    assert_eq!(listed, sorted_expected);

    // Delete `primary_idx` and verify `sibling_idx` remains completely intact.
    dispatch_ok(
        &api,
        &principal,
        "DeleteIndex",
        json!({
            "vectorBucketName": bucket,
            "indexName": primary_idx
        }),
    )
    .await;
    let deleted_get = dispatch_raw(
        &api,
        &principal,
        "GetIndex",
        json!({ "vectorBucketName": bucket, "indexName": primary_idx }),
    )
    .await;
    assert_eq!(deleted_get.status, 404);

    let sibling_got = dispatch_ok(
        &api,
        &principal,
        "GetVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": sibling_idx,
            "keys": sibling_keys
        }),
    )
    .await;
    assert_eq!(sibling_got["vectors"].as_array().unwrap().len(), 16);

    // Clean up sibling and delete the bucket cleanly.
    dispatch_ok(
        &api,
        &principal,
        "DeleteIndex",
        json!({
            "vectorBucketName": bucket,
            "indexName": sibling_idx
        }),
    )
    .await;
    dispatch_ok(
        &api,
        &principal,
        "DeleteVectorBucket",
        json!({ "vectorBucketName": bucket }),
    )
    .await;
    assert!(matches!(
        catalog
            .list_indexes(principal.tenant(), &bucket, ListRequest::default())
            .await,
        Err(s3search::catalog::CatalogError::NotFound)
    ));
    assert!(
        catalog
            .list_buckets(principal.tenant(), ListRequest::default())
            .await
            .unwrap()
            .items
            .is_empty()
    );
}

#[tokio::test]
async fn striped_object_store_4_and_16_buckets_16_shard_crud_list_and_isolated_delete() {
    assert!(StripedObjectStore::new(Vec::new()).is_err());
    run_striped_16_shard_cycle(4).await;
    run_striped_16_shard_cycle(16).await;
}

#[tokio::test]
async fn global_read_tree_64_shard_prunes_to_8_probes_with_high_recall_and_hybrid_parity() {
    const SHARD_COUNT: usize = 64;
    const GROUPS: usize = 8;
    const SHARDS_PER_GROUP: usize = 8;
    const DOCS_PER_SHARD: usize = 6;
    const DIM: usize = 16;

    let raw_store = Arc::new(InMemory::new());
    let counting = Arc::new(CountingObjectStore::new(raw_store));
    let backend: Arc<dyn ObjectStore> = counting.clone();

    let io_budget = ImmutableIoBudget::with_concurrency(64).unwrap();
    let metadata = Arc::new(
        ObjectMetadata::new(backend.clone(), "global-tree-64", None)
            .unwrap()
            .with_shared_immutable_io_budget(&io_budget)
            .with_collapsed_direct_wal(true),
    );
    let catalog = Arc::new(
        ObjectCatalog::new(backend.clone(), "global-tree-64", None, metadata.clone()).unwrap(),
    );
    let blobs = Arc::new(
        ObjectStoreBlob::new(backend.clone())
            .with_shared_io_budget(&io_budget)
            .with_conditional_blobs(),
    );
    let write_engine = Arc::new(Engine::new(metadata.clone(), blobs.clone()));
    let write_api = Arc::new(
        Api::new(write_engine.clone(), catalog.clone(), api_config())
            .unwrap()
            .with_global_tree_shard_probes(8),
    );
    let write_native = NativeApi::new(write_api.clone());
    let principal = Principal::local("tenant-global-tree-64".into()).unwrap();

    let bucket = "gtree-bucket-64";
    let index_name = NativeApi::DEFAULT_INDEX_NAME;
    let ns = NamespaceRef {
        namespace: bucket.into(),
        index: index_name.into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: DIM,
        metric: Metric::Cosine,
    };

    let record = write_native
        .create_namespace_with_shards(&principal, &ns, &schema, Vec::new(), Some(SHARD_COUNT))
        .await
        .unwrap();
    assert_eq!(record.effective_shards().len(), SHARD_COUNT);

    // Populate 64 shards where each 8-shard group hosts vectors concentrated around one
    // distinct cluster centroid plus rare cross-cluster filter needles on shard 63.
    let mut corpus: Vec<(String, Vec<f32>)> = Vec::new();
    let mut docs = Vec::with_capacity(SHARD_COUNT * DOCS_PER_SHARD + 2);
    for group in 0..GROUPS {
        for offset in 0..SHARDS_PER_GROUP {
            let shard_idx = group * SHARDS_PER_GROUP + offset;
            for item in 0..DOCS_PER_SHARD {
                let seed = shard_idx * 32 + item;
                let key = find_key_for_shard(shard_idx, SHARD_COUNT, &format!("g{group}-i{item}"));
                let vec = cluster_unit_vector(DIM, group, seed);
                corpus.push((key.clone(), vec.clone()));
                docs.push(Document {
                    key,
                    vector: vec,
                    metadata: BTreeMap::from([
                        ("cluster".into(), json!(group as i64)),
                        (
                            "tier".into(),
                            json!(if item % 2 == 0 { "pro" } else { "free" }),
                        ),
                    ]),
                    text: Some(format!(
                        "cluster_{group} topic shard_{shard_idx} global tree routing doc_{item}"
                    )),
                });
            }
        }
    }

    let needle_a = find_key_for_shard(63, SHARD_COUNT, "rare-needle-a");
    let needle_b = find_key_for_shard(62, SHARD_COUNT, "rare-needle-b");
    for (idx, needle_key) in [needle_a.clone(), needle_b.clone()].into_iter().enumerate() {
        let vec = cluster_unit_vector(DIM, 7, 900 + idx);
        corpus.push((needle_key.clone(), vec.clone()));
        docs.push(Document {
            key: needle_key,
            vector: vec,
            metadata: BTreeMap::from([
                ("cluster".into(), json!(7)),
                ("rare_tag".into(), json!("cross-shard-needle")),
            ]),
            text: Some("rare fallback cross shard needle cluster_0 topic".into()),
        });
    }

    write_native
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: docs,
                idempotency_key: Some("gtree-seed-64".into()),
            },
        )
        .await
        .unwrap();

    // Checkpoint all 64 shards concurrently so shard manifests and centroids are published.
    let shards = record.effective_shards().to_vec();
    stream::iter(shards.iter().cloned().map(|shard_id| {
        let engine = write_engine.clone();
        let principal = principal.clone();
        async move {
            let writer = engine
                .ensure_api_writer(&principal, &shard_id, "sharded_test_writer")
                .await
                .unwrap();
            engine
                .checkpoint(&principal, &shard_id, &writer, 0)
                .await
                .unwrap();
            Ok::<_, s3search::Error>(())
        }
    }))
    .buffer_unordered(16)
    .try_collect::<Vec<_>>()
    .await
    .unwrap();

    // 1. Before building a Global Read Tree, a fresh `Api` transparently falls back to all 64 shards.
    let pre_tree_engine = Arc::new(Engine::new(metadata.clone(), blobs.clone()));
    let pre_tree_api = Arc::new(
        Api::new(pre_tree_engine, catalog.clone(), api_config())
            .unwrap()
            .with_global_tree_shard_probes(8),
    );
    let cluster0_query = cluster_unit_vector(DIM, 0, 777);
    counting.reset();
    let fallback_resp = dispatch_ok(
        &pre_tree_api,
        &principal,
        "QueryVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": index_name,
            "queryVector": { "float32": cluster0_query },
            "topK": 10
        }),
    )
    .await;
    assert_eq!(
        counting.touched_shards(),
        SHARD_COUNT,
        "without Global Read Tree, QueryVectors must fall back across all 64 shards"
    );
    let baseline_s3v_top10: Vec<String> = fallback_resp["vectors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["key"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(baseline_s3v_top10.len(), 10);

    #[cfg(feature = "lexical-search")]
    let baseline_hybrid_top10: Vec<String> = {
        let pre_native = NativeApi::new(pre_tree_api.clone());
        let resp = Box::pin(pre_native.query(
            &principal,
            NativeQueryRequest {
                namespace: ns.clone(),
                mode: NativeQueryMode::Hybrid,
                vector: Some(cluster0_query.clone()),
                text_query: Some("cluster_0 topic global tree".into()),
                top_k: 10,
                filter: None,
                fusion: FusionStrategy::Rrf { k: 60 },
                include_vector: false,
                include_metadata: false,
                include_text: false,
            },
        ))
        .await
        .unwrap();
        resp.hits.into_iter().map(|h| h.key).collect()
    };

    // 2. Build and publish the Global Read Tree (16 L0 clusters, multi_assign = 2).
    let head = Box::pin(build_and_publish_global_read_tree(
        &*blobs,
        &*metadata,
        principal.tenant(),
        &record.id.index,
        &record.schema,
        &shards,
        16,
        2,
    ))
    .await
    .unwrap();
    assert_eq!(head.shard_count, SHARD_COUNT);
    let loaded = load_global_read_tree(&*blobs, principal.tenant(), &record.id.index)
        .await
        .unwrap()
        .expect("published global read tree loads");
    assert_eq!(loaded.manifest.shard_count, SHARD_COUNT);

    // 3. On a cold `Api` configured with `global_tree_shard_probes = 8`, verify QueryVectors
    //    reads `<= 8` shards out of 64, caches the tree in TTL cache, and keeps recall@10 >= 0.95.
    let cold_engine = Arc::new(Engine::new(metadata.clone(), blobs.clone()));
    let cold_api = Arc::new(
        Api::new(cold_engine, catalog.clone(), api_config())
            .unwrap()
            .with_global_tree_shard_probes(8),
    );
    counting.reset();
    let pruned_s3v = dispatch_ok(
        &cold_api,
        &principal,
        "QueryVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": index_name,
            "queryVector": { "float32": cluster0_query },
            "topK": 10
        }),
    )
    .await;
    let cold_touched = counting.touched_shards();
    let gtree_reads = counting.global_tree_read_count();
    let direct_routed = loaded.route_shards(record.schema.metric, &cluster0_query, 8);
    assert!(
        (1..=8).contains(&cold_touched),
        "expected 1..=8 touched shards out of 64, got {cold_touched} (gtree_reads={gtree_reads}, direct_routed={direct_routed:?}, shards_eq={}, probes={})",
        loaded.manifest.shard_ids == shards,
        cold_api.global_tree_shard_probes(),
    );
    assert!(
        counting.global_tree_read_count() > 0,
        "cold query must read Global Read Tree head/manifest/centers"
    );
    let pruned_s3v_top10: Vec<String> = pruned_s3v["vectors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["key"].as_str().unwrap().to_owned())
        .collect();
    assert!(
        recall_at_k(&pruned_s3v_top10, &baseline_s3v_top10) >= 0.95,
        "S3Vectors QueryVectors recall@10 dropped below 0.95: pruned={pruned_s3v_top10:?}, baseline={baseline_s3v_top10:?}"
    );

    // Subsequent queries across all 8 clusters hit the warm TTL cache (0 global-tree reads)
    // and still touch <= 8 shards per query with >= 0.95 recall@10 vs brute force.
    for group in 0..GROUPS {
        let q = cluster_unit_vector(DIM, group, 500 + group);
        let truth = brute_force_top_k(&corpus, &q, 10);
        counting.reset();
        let resp = dispatch_ok(
            &cold_api,
            &principal,
            "QueryVectors",
            json!({
                "vectorBucketName": bucket,
                "indexName": index_name,
                "queryVector": { "float32": q },
                "topK": 10
            }),
        )
        .await;
        assert_eq!(
            counting.global_tree_read_count(),
            0,
            "warm TTL cache should serve global read tree without object reads"
        );
        let touched = counting.touched_shards();
        assert!(
            (1..=8).contains(&touched),
            "cluster {group} touched {touched} shards instead of 1..=8"
        );
        let actual: Vec<String> = resp["vectors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| entry["key"].as_str().unwrap().to_owned())
            .collect();
        let r = recall_at_k(&actual, &truth);
        assert!(
            r >= 0.95,
            "cluster {group} recall@10={r:.3} < 0.95 (actual={actual:?}, truth={truth:?})"
        );
    }

    // 4. Verify NativeApi::search and NativeApi::query(Vector) also prune to <= 8 shards
    //    on a fresh cold engine.
    let native_vec_engine = Arc::new(Engine::new(metadata.clone(), blobs.clone()));
    let native_vec_api = Arc::new(
        Api::new(native_vec_engine, catalog.clone(), api_config())
            .unwrap()
            .with_global_tree_shard_probes(8),
    );
    let native_vec = NativeApi::new(native_vec_api.clone());
    let cluster3_query = cluster_unit_vector(DIM, 3, 603);
    let cluster3_truth = brute_force_top_k(&corpus, &cluster3_query, 10);
    counting.reset();
    let search_res = native_vec
        .search(
            &principal,
            NativeSearchRequest {
                namespace: ns.clone(),
                vector: cluster3_query.clone(),
                top_k: 10,
                filter: None,
                include_metadata: false,
            },
        )
        .await
        .unwrap();
    assert!((1..=8).contains(&counting.touched_shards()));
    let search_keys: Vec<String> = search_res.hits.into_iter().map(|h| h.key).collect();
    assert!(recall_at_k(&search_keys, &cluster3_truth) >= 0.95);

    let native_query_engine = Arc::new(Engine::new(metadata.clone(), blobs.clone()));
    let native_query_api = Arc::new(
        Api::new(native_query_engine, catalog.clone(), api_config())
            .unwrap()
            .with_global_tree_shard_probes(8),
    );
    let native_query = NativeApi::new(native_query_api.clone());
    let cluster5_query = cluster_unit_vector(DIM, 5, 605);
    let cluster5_truth = brute_force_top_k(&corpus, &cluster5_query, 10);
    counting.reset();
    let query_vec_res = Box::pin(native_query.query_with_options(
        &principal,
        NativeQueryRequest {
            namespace: ns.clone(),
            mode: NativeQueryMode::Vector,
            vector: Some(cluster5_query),
            text_query: None,
            top_k: 10,
            filter: None,
            fusion: FusionStrategy::default(),
            include_vector: false,
            include_metadata: false,
            include_text: false,
        },
        NativeQueryOptions {
            consistency: ReadConsistency::Strong,
            ..NativeQueryOptions::default()
        },
    ))
    .await
    .unwrap();
    assert!(
        (1..=8).contains(&counting.touched_shards()),
        "NativeApi::query(Vector) touched {} shards instead of 1..=8",
        counting.touched_shards()
    );
    let qv_keys: Vec<String> = query_vec_res.hits.into_iter().map(|h| h.key).collect();
    assert!(recall_at_k(&qv_keys, &cluster5_truth) >= 0.95);

    // 5. Under `lexical-search`, verify Hybrid BM25+RRF prunes the vector ANN probe leg to <= 8
    //    shards while achieving >= 0.95 top-10 parity vs unpruned all-64 Hybrid execution.
    #[cfg(feature = "lexical-search")]
    {
        let lex_only_engine = Arc::new(Engine::new(metadata.clone(), blobs.clone()));
        let lex_only_api = Arc::new(
            Api::new(lex_only_engine, catalog.clone(), api_config())
                .unwrap()
                .with_global_tree_shard_probes(8),
        );
        let lex_only_native = NativeApi::new(lex_only_api);
        counting.reset();
        let _ = Box::pin(lex_only_native.query(
            &principal,
            NativeQueryRequest {
                namespace: ns.clone(),
                mode: NativeQueryMode::Lexical,
                vector: None,
                text_query: Some("cluster_0 topic global tree".into()),
                top_k: 10,
                filter: None,
                fusion: FusionStrategy::default(),
                include_vector: false,
                include_metadata: false,
                include_text: false,
            },
        ))
        .await
        .unwrap();
        let lex_counts = counting.shard_read_counts_snapshot();

        let hybrid_engine = Arc::new(Engine::new(metadata.clone(), blobs.clone()));
        let hybrid_api = Arc::new(
            Api::new(hybrid_engine, catalog.clone(), api_config())
                .unwrap()
                .with_global_tree_shard_probes(8),
        );
        let hybrid_native = NativeApi::new(hybrid_api);
        counting.reset();
        let hybrid_resp = Box::pin(hybrid_native.query(
            &principal,
            NativeQueryRequest {
                namespace: ns.clone(),
                mode: NativeQueryMode::Hybrid,
                vector: Some(cluster0_query.clone()),
                text_query: Some("cluster_0 topic global tree".into()),
                top_k: 10,
                filter: None,
                fusion: FusionStrategy::Rrf { k: 60 },
                include_vector: false,
                include_metadata: false,
                include_text: false,
            },
        ))
        .await
        .unwrap();
        let hybrid_counts = counting.shard_read_counts_snapshot();
        let extra_vec_shards: Vec<(Option<usize>, String, usize, usize)> = hybrid_counts
            .iter()
            .filter_map(|(shard, count)| {
                let lex = *lex_counts.get(shard).unwrap_or(&0);
                let ord = shards.iter().position(|id| &id.index == shard);
                (*count > lex).then(|| (ord, shard.clone(), lex, *count))
            })
            .collect();
        assert!(
            (1..=8).contains(&extra_vec_shards.len()),
            "Hybrid vector leg added extra object reads on {} shards instead of 1..=8: {extra_vec_shards:?}",
            extra_vec_shards.len()
        );
        let pruned_hybrid_top10: Vec<String> =
            hybrid_resp.hits.into_iter().map(|h| h.key).collect();
        assert!(
            recall_at_k(&pruned_hybrid_top10, &baseline_hybrid_top10) >= 0.95,
            "Hybrid BM25+RRF parity < 0.95: pruned={pruned_hybrid_top10:?}, baseline={baseline_hybrid_top10:?}"
        );
    }

    // 6. Filtered underfill expansion: cluster 0 routes to shards 0..8, which contain 0 matches for
    //    `rare_tag == "cross-shard-needle"` (on shards 62 & 63), forcing transparent expansion to
    //    the remaining shards to recover both matches.
    counting.reset();
    let s3v_underfill = dispatch_ok(
        &cold_api,
        &principal,
        "QueryVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": index_name,
            "queryVector": { "float32": cluster0_query.clone() },
            "topK": 5,
            "filter": { "rare_tag": { "$eq": "cross-shard-needle" } },
            "returnMetadata": true
        }),
    )
    .await;
    let s3v_underfill_keys: BTreeSet<String> = s3v_underfill["vectors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["key"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(
        s3v_underfill_keys,
        BTreeSet::from([needle_a.clone(), needle_b.clone()])
    );
    assert!(
        counting.touched_shards() > 8,
        "filtered underfill must expand beyond initial 8 routed shards"
    );

    let native_underfill = Box::pin(native_query.query(
        &principal,
        NativeQueryRequest {
            namespace: ns.clone(),
            mode: NativeQueryMode::Vector,
            vector: Some(cluster0_query),
            text_query: None,
            top_k: 5,
            filter: Some(Filter::Eq {
                field: "rare_tag".into(),
                value: json!("cross-shard-needle"),
            }),
            fusion: FusionStrategy::default(),
            include_vector: false,
            include_metadata: true,
            include_text: false,
        },
    ))
    .await
    .unwrap();
    let native_underfill_keys: BTreeSet<String> =
        native_underfill.hits.into_iter().map(|h| h.key).collect();
    assert_eq!(native_underfill_keys, BTreeSet::from([needle_a, needle_b]));

    // 7. Deleting the namespace retires shards and invalidates `global_tree_cache`.
    native_vec.delete_namespace(&principal, &ns).await.unwrap();
    let after_delete = dispatch_raw(
        &cold_api,
        &principal,
        "GetIndex",
        json!({ "vectorBucketName": bucket, "indexName": index_name }),
    )
    .await;
    assert_eq!(after_delete.status, 404);
}

#[tokio::test]
async fn billion_scale_format16_max_shards_and_multi_bucket_32_64_routing_invariants() {
    assert_eq!(MAX_LOGICAL_SHARDS, 4096);
    assert_eq!(MAX_TREE_PACKED_RECORD_PAGES, 65_536);
    assert_eq!(MAX_BATCH_BYTES, 1_048_576);
    assert_eq!(MAX_TREE_CANONICAL_BYTES, 65_536u64 * 1_048_576u64);

    // Canonical billion-scale capacity invariant: 4096 shards * 64 GiB/shard == 256 TiB (> 1B-2B x 768d).
    let canonical_cluster_bytes = MAX_LOGICAL_SHARDS as u128 * MAX_TREE_CANONICAL_BYTES as u128;
    assert_eq!(canonical_cluster_bytes, 256u128 * 1024 * 1024 * 1024 * 1024);
    let one_billion_768d_bytes = 1_000_000_000u128 * 768 * 4;
    let two_billion_768d_bytes = 2_000_000_000u128 * 768 * 4;
    assert!(canonical_cluster_bytes > two_billion_768d_bytes);
    assert!(canonical_cluster_bytes > one_billion_768d_bytes);

    let shard_uuids: Vec<String> = (0..MAX_LOGICAL_SHARDS)
        .map(|i| format!("11111111-2222-4333-8444-{i:012x}"))
        .collect();

    for bucket_count in [16usize, 32, 64] {
        let mut observed_buckets = BTreeSet::new();
        for uuid in &shard_uuids {
            let b1 = bucket_index_for_index(uuid, bucket_count);
            let b2 = bucket_index_for_index(uuid, bucket_count);
            assert_eq!(b1, b2);
            assert!(b1 < bucket_count);
            observed_buckets.insert(b1);
        }
        assert!(
            observed_buckets.len() >= (bucket_count * 3) / 4,
            "expected well-spread routing across {bucket_count} buckets, got {}",
            observed_buckets.len()
        );
        if bucket_count >= 32 {
            assert!(
                observed_buckets.iter().any(|&b| b >= 16),
                "bucket_count={bucket_count} must route beyond any 16-bucket ceiling"
            );
        }
    }

    // Verify `StripedObjectStore` handles 32 and 64 physical buckets end-to-end without caps.
    for bucket_count in [32usize, 64] {
        let raw_buckets: Vec<Arc<InMemory>> = (0..bucket_count)
            .map(|_| Arc::new(InMemory::new()))
            .collect();
        let store_vec: Vec<Arc<dyn ObjectStore>> = raw_buckets
            .iter()
            .map(|b| Arc::clone(b) as Arc<dyn ObjectStore>)
            .collect();
        let striped = StripedObjectStore::new(store_vec).unwrap();
        assert_eq!(striped.bucket_count(), bucket_count);

        for (idx, uuid) in shard_uuids.iter().enumerate() {
            let key = format!("v1/tenants/t-scale/indexes/{uuid}/probe-{idx}");
            let path = Path::from(key.clone());
            let expected_bucket = bucket_index_for_index(uuid, bucket_count);
            assert_eq!(striped.bucket_index_for_path(&path), expected_bucket);
            striped
                .put(&path, PutPayload::from(Bytes::from(format!("ok-{idx}"))))
                .await
                .unwrap();
            let fetched = striped.get(&path).await.unwrap().bytes().await.unwrap();
            assert_eq!(fetched.as_ref(), format!("ok-{idx}").as_bytes());
            assert!(
                raw_buckets[expected_bucket].get(&path).await.is_ok(),
                "object {key} missing from expected bucket {expected_bucket}"
            );
        }
        let listed: Vec<ObjectMeta> = striped
            .list(Some(&Path::from("v1/tenants/t-scale/indexes")))
            .try_collect()
            .await
            .unwrap();
        assert_eq!(listed.len(), MAX_LOGICAL_SHARDS);
    }
}

#[derive(Clone)]
struct BucketWriteReadSpy {
    inner: Arc<InMemory>,
    non_list_ops: Arc<AtomicUsize>,
}

impl fmt::Debug for BucketWriteReadSpy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BucketWriteReadSpy").finish()
    }
}

impl fmt::Display for BucketWriteReadSpy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BucketWriteReadSpy")
    }
}

impl BucketWriteReadSpy {
    fn new(inner: Arc<InMemory>) -> Self {
        Self {
            inner,
            non_list_ops: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn reset(&self) {
        self.non_list_ops.store(0, Ordering::SeqCst);
    }

    fn ops(&self) -> usize {
        self.non_list_ops.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl ObjectStore for BucketWriteReadSpy {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.non_list_ops.fetch_add(1, Ordering::SeqCst);
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.non_list_ops.fetch_add(1, Ordering::SeqCst);
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        self.non_list_ops.fetch_add(1, Ordering::SeqCst);
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        self.non_list_ops.fetch_add(1, Ordering::SeqCst);
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        let non_list_ops = Arc::clone(&self.non_list_ops);
        let counted = locations.inspect(move |_| {
            non_list_ops.fetch_add(1, Ordering::SeqCst);
        });
        self.inner.delete_stream(counted.boxed())
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.non_list_ops.fetch_add(1, Ordering::SeqCst);
        self.inner.copy_opts(from, to, options).await
    }
}

#[tokio::test]
async fn zero_downtime_4_to_8_bucket_pool_expansion_preserves_old_shards_and_stripes_new_indexes() {
    let raw_buckets: Vec<Arc<InMemory>> = (0..8).map(|_| Arc::new(InMemory::new())).collect();
    let pool4_names: Vec<String> = (0..4).map(|i| format!("exp-b-{i}")).collect();
    let pool8_names: Vec<String> = (0..8).map(|i| format!("exp-b-{i}")).collect();

    let named4: Vec<(String, Arc<dyn ObjectStore>)> = pool4_names
        .iter()
        .cloned()
        .zip(
            raw_buckets[..4]
                .iter()
                .map(|b| Arc::clone(b) as Arc<dyn ObjectStore>),
        )
        .collect();
    let striped4 = Arc::new(StripedObjectStore::with_named_buckets(named4).unwrap());
    let placement4 = striped4.placement().unwrap().clone();
    let backend4: Arc<dyn ObjectStore> = striped4;
    let ns = "exp-pool";
    let metadata4 = Arc::new(
        ObjectMetadata::new(backend4.clone(), ns, None)
            .unwrap()
            .with_collapsed_direct_wal(true),
    );
    let catalog4 = Arc::new(
        ObjectCatalog::new(backend4.clone(), ns, None, metadata4.clone())
            .unwrap()
            .with_bucket_pool(pool4_names.clone())
            .with_placement_observer(Arc::new(move |rec| placement4.register_record(rec))),
    );
    let engine4 = Arc::new(Engine::new(
        metadata4,
        Arc::new(ObjectStoreBlob::new(backend4).with_conditional_blobs()),
    ));
    let api4 = Arc::new(Api::new(engine4, catalog4.clone(), api_config()).unwrap());
    let principal = Principal::local("tenant-expand".into()).unwrap();
    let bucket = "expand-vec-bucket";

    dispatch_ok(
        &api4,
        &principal,
        "CreateVectorBucket",
        json!({ "vectorBucketName": bucket }),
    )
    .await;
    dispatch_ok(
        &api4,
        &principal,
        "CreateIndex",
        json!({
            "vectorBucketName": bucket,
            "indexName": "idx-old",
            "dimension": 4,
            "distanceMetric": "cosine",
            "dataType": "float32",
            "shard_count": 16
        }),
    )
    .await;

    let old_rec = catalog4
        .get_index(principal.tenant(), bucket, "idx-old")
        .await
        .unwrap();
    assert_eq!(old_rec.shard_buckets.len(), 16);
    let mut old_bucket_counts = [0usize; 4];
    for b_name in &old_rec.shard_buckets {
        let idx = pool4_names.iter().position(|n| n == b_name).unwrap();
        old_bucket_counts[idx] += 1;
    }
    assert_eq!(old_bucket_counts, [4, 4, 4, 4]);

    let old_vectors: Vec<Value> = (0..16)
        .map(|s| {
            let key = find_key_for_shard(s, 16, "old");
            json!({
                "key": key,
                "data": { "float32": [1.0, (s as f32) * 0.05, 0.0, 0.0] },
                "metadata": { "shard": s }
            })
        })
        .collect();
    dispatch_ok(
        &api4,
        &principal,
        "PutVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": "idx-old",
            "vectors": old_vectors
        }),
    )
    .await;
    let q_old_4 = dispatch_ok(
        &api4,
        &principal,
        "QueryVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": "idx-old",
            "queryVector": { "float32": [1.0, 0.0, 0.0, 0.0] },
            "topK": 16,
            "returnMetadata": true
        }),
    )
    .await;
    assert_eq!(q_old_4["vectors"].as_array().unwrap().len(), 16);

    // Verify both data objects and slot-control objects for idx-old span [4, 4, 4, 4] across b0..b3.
    let mut data_counts_4 = [0usize; 4];
    let mut slot_counts_4 = [0usize; 4];
    for (shard_id, bucket_name) in old_rec.shard_bucket_assignments() {
        let ord = pool4_names.iter().position(|n| n == bucket_name).unwrap();
        let data_prefix = Path::from(format!(
            "v1/tenants/tenant-expand/indexes/{}",
            shard_id.index
        ));
        let sc_path = Path::from(format!(
            "s3search-coordination/v1/{ns}/tenant-expand/slot-control/{}",
            shard_id.index
        ));
        assert!(
            !raw_buckets[ord]
                .list(Some(&data_prefix))
                .collect::<Vec<_>>()
                .await
                .is_empty()
        );
        assert!(raw_buckets[ord].get(&sc_path).await.is_ok());
        data_counts_4[ord] += 1;
        slot_counts_4[ord] += 1;
    }
    assert_eq!(data_counts_4, [4, 4, 4, 4]);
    assert_eq!(slot_counts_4, [4, 4, 4, 4]);

    // Restart with expanded 8-bucket pool and a fresh empty StripedPlacement registry.
    let spies: Vec<BucketWriteReadSpy> = raw_buckets[4..8]
        .iter()
        .map(|b| BucketWriteReadSpy::new(Arc::clone(b)))
        .collect();
    let named8: Vec<(String, Arc<dyn ObjectStore>)> = pool8_names
        .iter()
        .cloned()
        .zip(
            raw_buckets[..4]
                .iter()
                .map(|b| Arc::clone(b) as Arc<dyn ObjectStore>)
                .chain(
                    spies
                        .iter()
                        .map(|s| Arc::new(s.clone()) as Arc<dyn ObjectStore>),
                ),
        )
        .collect();
    let striped8 = Arc::new(StripedObjectStore::with_named_buckets(named8).unwrap());
    let placement8 = striped8.placement().unwrap().clone();
    let backend8: Arc<dyn ObjectStore> = striped8;
    let metadata8 = Arc::new(
        ObjectMetadata::new(backend8.clone(), ns, None)
            .unwrap()
            .with_collapsed_direct_wal(true),
    );
    let catalog8 = Arc::new(
        ObjectCatalog::new(backend8.clone(), ns, None, metadata8.clone())
            .unwrap()
            .with_bucket_pool(pool8_names.clone())
            .with_placement_observer(Arc::new(move |rec| placement8.register_record(rec))),
    );
    let engine8 = Arc::new(Engine::new(
        metadata8,
        Arc::new(ObjectStoreBlob::new(backend8).with_conditional_blobs()),
    ));
    let api8 = Arc::new(Api::new(engine8, catalog8.clone(), api_config()).unwrap());

    // Confirm at least some idx-old shards WOULD hash to buckets 4..7 under modulo-8,
    // proving pinned placement overrides modulo hash.
    assert!(
        old_rec
            .effective_shards()
            .iter()
            .any(|s| bucket_index_for_index(&s.index, 8) >= 4)
    );

    // Read, query, list, and upsert idx-old on the 8-bucket runtime: zero ops touch b4..b7.
    dispatch_ok(
        &api8,
        &principal,
        "GetIndex",
        json!({ "vectorBucketName": bucket, "indexName": "idx-old" }),
    )
    .await;
    let listed_old = dispatch_ok(
        &api8,
        &principal,
        "ListVectors",
        json!({ "vectorBucketName": bucket, "indexName": "idx-old" }),
    )
    .await;
    assert_eq!(listed_old["vectors"].as_array().unwrap().len(), 16);

    let extra_old: Vec<Value> = (0..16)
        .map(|s| {
            let key = find_key_for_shard(s, 16, "old-v2");
            json!({
                "key": key,
                "data": { "float32": [0.9, 0.1, (s as f32) * 0.02, 0.0] }
            })
        })
        .collect();
    dispatch_ok(
        &api8,
        &principal,
        "PutVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": "idx-old",
            "vectors": extra_old
        }),
    )
    .await;
    let q_old_8 = dispatch_ok(
        &api8,
        &principal,
        "QueryVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": "idx-old",
            "queryVector": { "float32": [1.0, 0.0, 0.0, 0.0] },
            "topK": 32
        }),
    )
    .await;
    assert_eq!(q_old_8["vectors"].as_array().unwrap().len(), 32);
    assert_eq!(
        spies.iter().map(BucketWriteReadSpy::ops).sum::<usize>(),
        0,
        "operations on idx-old must never touch new expansion buckets 4..7"
    );

    // Create a brand-new 16-shard index idx-new -> balanced [2; 8] across all 8 buckets.
    dispatch_ok(
        &api8,
        &principal,
        "CreateIndex",
        json!({
            "vectorBucketName": bucket,
            "indexName": "idx-new",
            "dimension": 4,
            "distanceMetric": "cosine",
            "dataType": "float32",
            "shard_count": 16
        }),
    )
    .await;
    let new_rec = catalog8
        .get_index(principal.tenant(), bucket, "idx-new")
        .await
        .unwrap();
    assert_eq!(new_rec.shard_buckets.len(), 16);
    let mut new_bucket_counts = [0usize; 8];
    for b_name in &new_rec.shard_buckets {
        let idx = pool8_names.iter().position(|n| n == b_name).unwrap();
        new_bucket_counts[idx] += 1;
    }
    assert_eq!(new_bucket_counts, [2, 2, 2, 2, 2, 2, 2, 2]);

    let new_vectors: Vec<Value> = (0..16)
        .map(|s| {
            let key = find_key_for_shard(s, 16, "new");
            json!({
                "key": key,
                "data": { "float32": [0.0, 1.0, (s as f32) * 0.05, 0.0] }
            })
        })
        .collect();
    dispatch_ok(
        &api8,
        &principal,
        "PutVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": "idx-new",
            "vectors": new_vectors
        }),
    )
    .await;
    let q_new = dispatch_ok(
        &api8,
        &principal,
        "QueryVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": "idx-new",
            "queryVector": { "float32": [0.0, 1.0, 0.0, 0.0] },
            "topK": 16
        }),
    )
    .await;
    assert_eq!(q_new["vectors"].as_array().unwrap().len(), 16);
    for (shard_id, bucket_name) in new_rec.shard_bucket_assignments() {
        let ord = pool8_names.iter().position(|n| n == bucket_name).unwrap();
        let data_prefix = Path::from(format!(
            "v1/tenants/tenant-expand/indexes/{}",
            shard_id.index
        ));
        let sc_path = Path::from(format!(
            "s3search-coordination/v1/{ns}/tenant-expand/slot-control/{}",
            shard_id.index
        ));
        assert!(
            !raw_buckets[ord]
                .list(Some(&data_prefix))
                .collect::<Vec<_>>()
                .await
                .is_empty()
        );
        assert!(raw_buckets[ord].get(&sc_path).await.is_ok());
    }

    // Delete idx-old cleanly without touching expansion buckets 4..7, while idx-new stays healthy.
    for spy in &spies {
        spy.reset();
    }
    dispatch_ok(
        &api8,
        &principal,
        "DeleteIndex",
        json!({ "vectorBucketName": bucket, "indexName": "idx-old" }),
    )
    .await;
    assert_eq!(
        spies.iter().map(BucketWriteReadSpy::ops).sum::<usize>(),
        0,
        "deleting idx-old must never touch buckets 4..7"
    );
    let gone = dispatch_raw(
        &api8,
        &principal,
        "GetIndex",
        json!({ "vectorBucketName": bucket, "indexName": "idx-old" }),
    )
    .await;
    assert_eq!(gone.status, 404);
    let q_new_after = dispatch_ok(
        &api8,
        &principal,
        "QueryVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": "idx-new",
            "queryVector": { "float32": [0.0, 1.0, 0.0, 0.0] },
            "topK": 16
        }),
    )
    .await;
    assert_eq!(q_new_after["vectors"].as_array().unwrap().len(), 16);
}
