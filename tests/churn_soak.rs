//! Sustained multi-round churn soak integration test covering:
//! 1. 8-shard hierarchical IVF (`ExRaBitQ4` + `S3CB`/`S3VR` colocated/columnar rerank)
//!    seeded via `bulk_load_shards` + `GlobalReadTree` over `InMemory` `ObjectStore` wrapped
//!    with a counting store.
//! 2. Round 0 no-op `GlobalReadTree` rebuild asserting 0 PUTs and identical `GlobalReadTreeHead`.
//! 3. Rounds 1-3 targeted 1-2 shard churn (upserts, overwrites, deletes) triggering incremental
//!    localized `L1` compaction & 2-means overflow splits (`l1_partition_watermarks` preserved;
//!    untouched `L0` partitions keep identical `ObjectRef`), plus `GlobalReadTree` delta updates
//!    reusing `l0_centers` and updating changed shard routing cleanly.
//! 4. Post-churn `OrphanScanner` (`scan_index` + `scan_global_tree_orphans` past bounded grace)
//!    protecting 100% of live `L0`/`L1`/tree objects, followed by cold strong queries verifying
//!    updated keys, absent deleted keys, and high recall.

use async_trait::async_trait;
use bytes::Bytes;
use futures::stream::BoxStream;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory, path::Path,
};
use s3search::{
    api::{
        Api, ApiConfig, NativeApi,
        native::{
            NamespaceRef, NativeDeleteRequest, NativeQueryMode, NativeQueryOptions,
            NativeQueryRequest, NativeUpsertRequest,
        },
    },
    catalog::{ObjectCatalog, ShardRouting},
    checkpoint::{
        BulkEncoding, BulkInputSource, BulkLoadConfig, BulkPlacement, bulk_load_shards,
        global_read_tree::{
            GlobalReadTreeHead, build_and_publish_global_read_tree, load_global_read_tree,
            scan_global_tree_orphans,
        },
    },
    crypto::{EnvelopeCodec, LocalKeyManager, SecretKey},
    engine::{Engine, EngineLimits, Principal, ReadConsistency},
    metadata::{Metadata, object::ObjectMetadata},
    metrics::Metrics,
    model::{Document, FORMAT_VERSION, IndexId, IndexSchema, Metric, ObjectRef},
    object_runtime::OrphanScanner,
    storage::{BlobStore, ImmutableIoBudget, ORPHAN_GRACE_MS, ObjectStoreBlob},
};
use s3v_format::{VectorStoragePrecision, shard_for_key};
use s3v_index::{HierarchicalTrainingOptions, rank_centers};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    io::Write,
    ops::Range,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::sync::Semaphore;

const SHARD_COUNT: usize = 8;
const DIM: usize = 64;
const CLUSTERS_PER_SHARD: usize = 4;
const TENANT: &str = "churn-tenant";
const NAMESPACE: &str = "churn-ns";
const INDEX_NAME: &str = "churn-soak-idx";
const COORD_NS: &str = "churn-coord";
const WRITER_OWNER: &str = "churn-writer-0";

#[derive(Clone)]
struct CountingStore {
    inner: Arc<dyn ObjectStore>,
    put_calls: Arc<AtomicUsize>,
    put_bytes: Arc<AtomicUsize>,
    get_calls: Arc<AtomicUsize>,
    global_tree_put_calls: Arc<AtomicUsize>,
    global_tree_get_calls: Arc<AtomicUsize>,
    deleted_keys: Arc<Mutex<Vec<String>>>,
}

impl fmt::Debug for CountingStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CountingStore").finish()
    }
}

impl fmt::Display for CountingStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CountingStore")
    }
}

impl CountingStore {
    fn new(inner: Arc<dyn ObjectStore>) -> Self {
        Self {
            inner,
            put_calls: Arc::new(AtomicUsize::new(0)),
            put_bytes: Arc::new(AtomicUsize::new(0)),
            get_calls: Arc::new(AtomicUsize::new(0)),
            global_tree_put_calls: Arc::new(AtomicUsize::new(0)),
            global_tree_get_calls: Arc::new(AtomicUsize::new(0)),
            deleted_keys: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn reset_counts(&self) {
        self.put_calls.store(0, Ordering::SeqCst);
        self.put_bytes.store(0, Ordering::SeqCst);
        self.get_calls.store(0, Ordering::SeqCst);
        self.global_tree_put_calls.store(0, Ordering::SeqCst);
        self.global_tree_get_calls.store(0, Ordering::SeqCst);
    }

    fn puts(&self) -> usize {
        self.put_calls.load(Ordering::SeqCst)
    }

    fn put_bytes(&self) -> usize {
        self.put_bytes.load(Ordering::SeqCst)
    }

    fn gets(&self) -> usize {
        self.get_calls.load(Ordering::SeqCst)
    }

    fn global_tree_puts(&self) -> usize {
        self.global_tree_put_calls.load(Ordering::SeqCst)
    }

    fn record_put(&self, path: &Path) {
        self.put_calls.fetch_add(1, Ordering::SeqCst);
        if path.as_ref().contains("/global-trees/") {
            self.global_tree_put_calls.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn record_get(&self, path: &Path) {
        self.get_calls.fetch_add(1, Ordering::SeqCst);
        if path.as_ref().contains("/global-trees/") {
            self.global_tree_get_calls.fetch_add(1, Ordering::SeqCst);
        }
    }
}

#[async_trait]
impl ObjectStore for CountingStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.put_bytes
            .fetch_add(payload.content_length(), Ordering::SeqCst);
        self.record_put(location);
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.record_put(location);
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        self.record_get(location);
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        self.record_get(location);
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        let deleted_keys = self.deleted_keys.clone();
        let tracked = futures::StreamExt::map(locations, move |res| {
            if let Ok(ref path) = res {
                deleted_keys.lock().unwrap().push(path.to_string());
            }
            res
        });
        self.inner.delete_stream(Box::pin(tracked))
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

fn find_key_for_shard(shard: usize, prefix: &str, ordinal: usize) -> String {
    for salt in 0usize.. {
        let candidate = format!("{prefix}-s{shard:02}-{ordinal:04}-{salt}");
        if shard_for_key(&candidate, SHARD_COUNT) == shard {
            return candidate;
        }
    }
    unreachable!("unbounded candidate loop always finds a shard match")
}

/// Builds unit vectors in disjoint 2D subspaces `(shard * 4 + cluster) * 2` of 64d space.
fn orthogonal_shard_cluster_vector(
    shard: usize,
    cluster: usize,
    variant: usize,
    sub_bias: f32,
) -> Vec<f32> {
    let mut vec = vec![0.001_f32; DIM];
    let base = ((shard * CLUSTERS_PER_SHARD + cluster) * 2) % DIM;
    vec[base] = 10.0 + (variant % 7) as f32 * 0.05;
    vec[base + 1] = sub_bias + (variant % 13) as f32 * 0.03;
    let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
    for v in &mut vec {
        *v /= norm;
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

fn brute_force_top_k(corpus: &BTreeMap<String, Document>, query: &[f32], k: usize) -> Vec<String> {
    let mut scored: Vec<(f32, &str)> = corpus
        .iter()
        .map(|(key, doc)| (cosine_distance(query, &doc.vector), key.as_str()))
        .collect();
    scored.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(b.1)));
    scored
        .into_iter()
        .take(k)
        .map(|(_, key)| key.to_owned())
        .collect()
}

fn recall_at_k(actual: &[String], expected: &[String]) -> f64 {
    let expected_set: BTreeSet<&str> = expected.iter().map(String::as_str).collect();
    let hits = actual
        .iter()
        .filter(|key| expected_set.contains(key.as_str()))
        .count();
    hits as f64 / expected.len().max(1) as f64
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64
}

#[derive(Clone, Debug)]
struct ShardManifestView {
    indexed_through: u64,
    l0_centers: Vec<ObjectRef>,
    l1_partitions: Vec<ObjectRef>,
    watermarks: Vec<u64>,
    has_deltas: bool,
}

async fn read_shard_manifest_view(
    blobs: &ObjectStoreBlob,
    metadata: &ObjectMetadata,
    shard_id: &IndexId,
) -> ShardManifestView {
    let snap = metadata.snapshot(shard_id).await.unwrap();
    let manifest = snap.manifest.expect("shard checkpoint manifest present");
    let cp_bytes = blobs.get(&manifest.object).await.unwrap();
    let cp_json: serde_json::Value = serde_json::from_slice(&cp_bytes).unwrap();
    assert_eq!(cp_json["format_version"], 16);
    let hier = &cp_json["hierarchical_ivf"];
    let l0_centers: Vec<ObjectRef> = serde_json::from_value(hier["l0_centers"].clone()).unwrap();
    let l1_partitions: Vec<ObjectRef> =
        serde_json::from_value(hier["l1_partitions"].clone()).unwrap();
    let watermarks: Vec<u64> = hier
        .get("l1_partition_watermarks")
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .unwrap_or_default();
    let has_deltas = !cp_json["delta_segments"].is_null();
    ShardManifestView {
        indexed_through: manifest.indexed_through,
        l0_centers,
        l1_partitions,
        watermarks,
        has_deltas,
    }
}

async fn hydrate_l0_centers(blobs: &ObjectStoreBlob, refs: &[ObjectRef]) -> Vec<Vec<f64>> {
    let mut raw = Vec::new();
    for obj in refs {
        raw.extend_from_slice(&blobs.get(obj).await.unwrap());
    }
    assert_eq!(raw.len() % (DIM * 4), 0);
    raw.chunks_exact(DIM * 4)
        .map(|chunk| {
            chunk
                .chunks_exact(4)
                .map(|b| f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])))
                .collect()
        })
        .collect()
}

async fn read_l1_partition_json(
    blobs: &ObjectStoreBlob,
    part_ref: &ObjectRef,
) -> serde_json::Value {
    let bytes = blobs.get(part_ref).await.unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

async fn collect_shard_live_refs(
    blobs: &ObjectStoreBlob,
    metadata: &ObjectMetadata,
    shard_id: &IndexId,
) -> Vec<ObjectRef> {
    let snap = metadata.snapshot(shard_id).await.unwrap();
    let manifest = snap.manifest.expect("shard manifest");
    let cp_json: serde_json::Value =
        serde_json::from_slice(&blobs.get(&manifest.object).await.unwrap()).unwrap();
    let mut live = vec![manifest.object];
    if let Ok(rec_pages) =
        serde_json::from_value::<Vec<ObjectRef>>(cp_json["records_pages"].clone())
    {
        live.extend(rec_pages);
    }
    if let Some(rec_dir) = cp_json.get("record_directory").and_then(|v| {
        if v.is_null() {
            None
        } else {
            serde_json::from_value::<Vec<ObjectRef>>(v.clone()).ok()
        }
    }) {
        live.extend(rec_dir);
    }
    let hier = &cp_json["hierarchical_ivf"];
    let l0_centers: Vec<ObjectRef> = serde_json::from_value(hier["l0_centers"].clone()).unwrap();
    let l1_partitions: Vec<ObjectRef> =
        serde_json::from_value(hier["l1_partitions"].clone()).unwrap();
    live.extend(l0_centers);
    for l1_ref in l1_partitions {
        let part_json = read_l1_partition_json(blobs, &l1_ref).await;
        live.push(l1_ref);
        if let Ok(l1_centers) =
            serde_json::from_value::<Vec<ObjectRef>>(part_json["l1_centers"].clone())
        {
            live.extend(l1_centers);
        }
        for cluster in part_json["clusters"].as_array().unwrap() {
            if let Ok(pages) = serde_json::from_value::<Vec<ObjectRef>>(cluster["pages"].clone()) {
                live.extend(pages);
            }
            if let Some(rerank) = cluster
                .get("rerank_pages")
                .and_then(|v| serde_json::from_value::<Vec<ObjectRef>>(v.clone()).ok())
            {
                live.extend(rerank);
            }
        }
    }
    live
}

async fn checkpoint_shard(
    engine: &Engine,
    metadata: &ObjectMetadata,
    principal: &Principal,
    shard_id: &IndexId,
) {
    let writer = engine
        .ensure_api_writer(principal, shard_id, WRITER_OWNER)
        .await
        .unwrap();
    let expected_gen = metadata
        .snapshot(shard_id)
        .await
        .unwrap()
        .manifest
        .map_or(0, |m| m.generation);
    engine
        .checkpoint(principal, shard_id, &writer, expected_gen)
        .await
        .unwrap();
}

struct ChurnCtx<'a> {
    engine: &'a Engine,
    native: &'a NativeApi,
    blobs: &'a ObjectStoreBlob,
    metadata: &'a ObjectMetadata,
    principal: &'a Principal,
    ns: &'a NamespaceRef,
}

async fn apply_mutations(
    ctx: &ChurnCtx<'_>,
    corpus: &mut BTreeMap<String, Document>,
    deleted_keys: &mut BTreeSet<String>,
    upserts: Vec<Document>,
    deletes: Vec<String>,
    req_tag: &str,
) {
    if !upserts.is_empty() {
        for doc in &upserts {
            deleted_keys.remove(&doc.key);
            corpus.insert(doc.key.clone(), doc.clone());
        }
        ctx.native
            .upsert(
                ctx.principal,
                NativeUpsertRequest {
                    namespace: ctx.ns.clone(),
                    documents: upserts,
                    idempotency_key: Some(format!("{req_tag}-up")),
                },
            )
            .await
            .unwrap();
    }
    if !deletes.is_empty() {
        for key in &deletes {
            corpus.remove(key);
            deleted_keys.insert(key.clone());
        }
        ctx.native
            .delete(
                ctx.principal,
                NativeDeleteRequest {
                    namespace: ctx.ns.clone(),
                    keys: deletes,
                    idempotency_key: Some(format!("{req_tag}-del")),
                },
            )
            .await
            .unwrap();
    }
}

struct ChurnPass<'a> {
    shard_id: &'a IndexId,
    shard_ord: usize,
    round_tag: &'a str,
    with_overflow_split: bool,
    extra_cross_vectors: Vec<Document>,
}

/// Runs localized L1 compaction on a churned shard via a 1-delta checkpoint followed by
/// an overflow/compaction batch that exceeds `max_l1_delta_segments = 1`.
async fn execute_localized_l1_churn_pass(
    ctx: &ChurnCtx<'_>,
    pass: ChurnPass<'_>,
    corpus: &mut BTreeMap<String, Document>,
    deleted_keys: &mut BTreeSet<String>,
) -> (ShardManifestView, ShardManifestView, usize) {
    let ChurnPass {
        shard_id,
        shard_ord,
        round_tag,
        with_overflow_split,
        extra_cross_vectors,
    } = pass;
    let base_view = read_shard_manifest_view(ctx.blobs, ctx.metadata, shard_id).await;
    let l0_centers = hydrate_l0_centers(ctx.blobs, &base_view.l0_centers).await;
    assert_eq!(l0_centers.len(), CLUSTERS_PER_SHARD);

    let shard_keys: Vec<String> = corpus
        .keys()
        .filter(|k| shard_for_key(k, SHARD_COUNT) == shard_ord)
        .cloned()
        .collect();
    let l0_a = rank_centers(
        Metric::Cosine,
        &l0_centers,
        &orthogonal_shard_cluster_vector(shard_ord, 0, 0, 0.0),
        1,
    )[0];
    let l0_b = rank_centers(
        Metric::Cosine,
        &l0_centers,
        &orthogonal_shard_cluster_vector(shard_ord, 1, 0, 0.0),
        1,
    )[0];
    assert_ne!(l0_a, l0_b);

    let key_in_l0_a = shard_keys
        .iter()
        .find(|k| {
            k.starts_with("seed-")
                && rank_centers(Metric::Cosine, &l0_centers, &corpus[*k].vector, 1)[0] == l0_a
        })
        .or_else(|| {
            shard_keys.iter().find(|k| {
                rank_centers(Metric::Cosine, &l0_centers, &corpus[*k].vector, 1)[0] == l0_a
            })
        })
        .expect("key in l0_a")
        .clone();
    let key_in_l0_b = shard_keys
        .iter()
        .find(|k| {
            k.starts_with("seed-")
                && rank_centers(Metric::Cosine, &l0_centers, &corpus[*k].vector, 1)[0] == l0_b
        })
        .or_else(|| {
            shard_keys.iter().find(|k| {
                rank_centers(Metric::Cosine, &l0_centers, &corpus[*k].vector, 1)[0] == l0_b
            })
        })
        .expect("key in l0_b")
        .clone();

    // Delta checkpoint: delete 1 key in l0_a and overwrite 1 key in l0_b.
    let mut updated_b = corpus[&key_in_l0_b].clone();
    updated_b.vector = orthogonal_shard_cluster_vector(shard_ord, 1, 99, 0.35);
    updated_b
        .metadata
        .insert("churn_round".into(), serde_json::json!(round_tag));
    Box::pin(apply_mutations(
        ctx,
        corpus,
        deleted_keys,
        vec![updated_b],
        vec![key_in_l0_a],
        &format!("{round_tag}-d0"),
    ))
    .await;
    checkpoint_shard(ctx.engine, ctx.metadata, ctx.principal, shard_id).await;

    let delta_view = read_shard_manifest_view(ctx.blobs, ctx.metadata, shard_id).await;
    assert!(
        delta_view.has_deltas,
        "expected 1 delta segment before compaction"
    );
    assert_eq!(delta_view.l0_centers, base_view.l0_centers);

    // Compaction batch (> max_l1_delta_segments = 1): trigger incremental localized L1 compaction.
    let mut batch_upserts = Vec::new();
    let mut batch_deletes = Vec::new();
    if with_overflow_split {
        // Insert 72 vectors (> split_limit = 64) into l0_a across 2 distinct sub-clusters.
        for i in 0..72usize {
            let sub_bias = if i % 2 == 0 { 0.0 } else { 2.5 };
            let vec = orthogonal_shard_cluster_vector(shard_ord, 0, i + 10, sub_bias);
            assert_eq!(rank_centers(Metric::Cosine, &l0_centers, &vec, 1)[0], l0_a);
            batch_upserts.push(Document {
                key: find_key_for_shard(shard_ord, &format!("{round_tag}-ov"), i),
                vector: vec,
                metadata: BTreeMap::from([
                    ("churn_round".into(), serde_json::json!(round_tag)),
                    ("kind".into(), serde_json::json!("overflow")),
                ]),
                text: None,
            });
        }
    } else {
        let fresh_key = find_key_for_shard(shard_ord, &format!("{round_tag}-up"), 0);
        batch_upserts.push(Document {
            key: fresh_key,
            vector: orthogonal_shard_cluster_vector(shard_ord, 0, 77, 0.25),
            metadata: BTreeMap::from([("churn_round".into(), serde_json::json!(round_tag))]),
            text: None,
        });
    }
    // Also delete one more key in l0_b if available (preferring seed keys so tracked keys stay live).
    if let Some(second_b) = shard_keys.iter().find(|k| {
        k.starts_with("seed-")
            && **k != key_in_l0_b
            && corpus.contains_key(*k)
            && rank_centers(Metric::Cosine, &l0_centers, &corpus[*k].vector, 1)[0] == l0_b
    }) {
        batch_deletes.push(second_b.clone());
    }
    batch_upserts.extend(extra_cross_vectors);

    Box::pin(apply_mutations(
        ctx,
        corpus,
        deleted_keys,
        batch_upserts,
        batch_deletes,
        &format!("{round_tag}-compact"),
    ))
    .await;
    checkpoint_shard(ctx.engine, ctx.metadata, ctx.principal, shard_id).await;

    let compacted_view = read_shard_manifest_view(ctx.blobs, ctx.metadata, shard_id).await;
    assert!(
        !compacted_view.has_deltas,
        "compacted manifest clears delta segments"
    );
    assert_eq!(
        compacted_view.l0_centers, base_view.l0_centers,
        "incremental L1 compaction must preserve l0_centers"
    );
    assert_eq!(compacted_view.watermarks.len(), CLUSTERS_PER_SHARD);

    for l0 in 0..CLUSTERS_PER_SHARD {
        if l0 != l0_a && l0 != l0_b {
            assert_eq!(
                compacted_view.l1_partitions[l0], base_view.l1_partitions[l0],
                "untouched L0 {l0} on shard {shard_ord} must keep identical ObjectRef"
            );
            let expected_wm = if base_view.watermarks.is_empty() {
                base_view.indexed_through
            } else {
                base_view.watermarks[l0]
            };
            assert_eq!(
                compacted_view.watermarks[l0], expected_wm,
                "untouched L0 {l0} on shard {shard_ord} must preserve watermark"
            );
        }
    }
    assert_eq!(
        compacted_view.watermarks[l0_a],
        compacted_view.indexed_through
    );

    if with_overflow_split {
        let split_dir =
            read_l1_partition_json(ctx.blobs, &compacted_view.l1_partitions[l0_a]).await;
        let cluster_count = split_dir["clusters"].as_array().unwrap().len();
        assert!(
            cluster_count >= 2,
            "overflowing L0 {l0_a} on shard {shard_ord} must split via 2-means (got {cluster_count})"
        );
    }

    (base_view, compacted_view, l0_a)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sustained_eight_shard_churn_soak_preserves_l1_watermarks_global_tree_and_recall() {
    let raw_store = Arc::new(InMemory::new());
    let counting = Arc::new(CountingStore::new(raw_store.clone()));
    let backend: Arc<dyn ObjectStore> = counting.clone();

    let keys = LocalKeyManager::new(
        TENANT.into(),
        "kek-churn-v1".into(),
        SecretKey::new([19u8; 32]),
    )
    .unwrap();
    let codec = Arc::new(
        EnvelopeCodec::with_cpu_budget(Arc::new(keys), Arc::new(Semaphore::new(64)))
            .with_operation_limit(128),
    );
    let io_budget = ImmutableIoBudget::with_concurrency(128).unwrap();

    let metadata = Arc::new(
        ObjectMetadata::new(backend.clone(), COORD_NS, Some(codec.clone()))
            .unwrap()
            .with_production_defaults()
            .with_collapsed_direct_wal(true)
            .with_shared_immutable_io_budget(&io_budget),
    );
    let catalog = Arc::new(
        ObjectCatalog::new(
            backend.clone(),
            COORD_NS,
            Some(codec.clone()),
            metadata.clone(),
        )
        .unwrap(),
    );
    let blobs = Arc::new(
        ObjectStoreBlob::with_limits(backend.clone(), 128, Duration::from_secs(30))
            .unwrap()
            .with_shared_io_budget(&io_budget)
            .with_encryption(codec.clone())
            .with_conditional_blobs(),
    );

    let hier_opts = HierarchicalTrainingOptions {
        target_posting_bytes: 1024,
        l0_clusters: CLUSTERS_PER_SHARD,
        l1_per_l0: 1,
        samples_per_centroid: 32,
        seed: 2026,
        colocated_max_bytes: Some(6_144),
        ..HierarchicalTrainingOptions::default()
    };
    let engine = Arc::new(
        Engine::with_limits(
            metadata.clone(),
            blobs.clone(),
            EngineLimits {
                operations: 128,
                cpu_tasks: 8,
                background_operations: 4,
            },
        )
        .unwrap()
        .with_hierarchical_ivf(hier_opts)
        .unwrap()
        .with_hierarchical_l0_probes(2)
        .unwrap()
        .with_exrabitq4_compact_candidates(Some(64), true)
        .with_centroid_probes(8)
        .with_max_l1_delta_segments(1)
        .unwrap()
        .with_checkpoint_cache_policy(64 * 1024 * 1024, true)
        .with_shared_checkpoint_loads(true)
        .with_centroid_training_budget(64 * 1024 * 1024)
        .unwrap(),
    );
    let api = Arc::new(
        Api::new(
            engine.clone(),
            catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "123456789012".into(),
                writer_owner: WRITER_OWNER.into(),
            },
        )
        .unwrap()
        .with_global_tree_shard_probes(4)
        .with_operation_limit(128),
    );
    let native = NativeApi::new(api.clone());

    let principal = Principal::local(TENANT.into()).unwrap();
    let ns = NamespaceRef {
        namespace: NAMESPACE.into(),
        index: INDEX_NAME.into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: DIM,
        metric: Metric::Cosine,
    };
    let record = native
        .create_namespace_with_options(
            &principal,
            &ns,
            &schema,
            Vec::new(),
            Some(SHARD_COUNT),
            ShardRouting::HashTag,
        )
        .await
        .unwrap();
    let shard_ids = record.effective_shards().to_vec();
    assert_eq!(shard_ids.len(), SHARD_COUNT);

    // Seed 8 shards via bulk_load_shards with ExRaBitQ4 + S3CB/S3VR colocated/columnar rerank:
    // clusters 0..3 have 8 vectors each (colocated S3CB), cluster 3 has 24 vectors (columnar S3VR).
    let tmp = tempfile::TempDir::new().unwrap();
    let jsonl_path = tmp.path().join("seed_8shards.jsonl");
    let mut corpus: BTreeMap<String, Document> = BTreeMap::new();
    {
        let mut f = std::fs::File::create(&jsonl_path).unwrap();
        for shard in 0..SHARD_COUNT {
            for cluster in 0..CLUSTERS_PER_SHARD {
                let count = if shard < 2 {
                    16
                } else if cluster == 3 {
                    48
                } else {
                    8
                };
                for v_idx in 0..count {
                    let key = find_key_for_shard(shard, &format!("seed-c{cluster}"), v_idx);
                    let vec = orthogonal_shard_cluster_vector(
                        shard,
                        cluster,
                        v_idx,
                        (v_idx % 3) as f32 * 0.2,
                    );
                    let doc = Document {
                        key: key.clone(),
                        vector: vec.clone(),
                        metadata: BTreeMap::from([
                            ("shard".into(), serde_json::json!(shard)),
                            ("cluster".into(), serde_json::json!(cluster)),
                            ("churn_round".into(), serde_json::json!("seed")),
                        ]),
                        text: None,
                    };
                    let line = serde_json::json!({
                        "key": doc.key,
                        "vector": doc.vector,
                        "metadata": doc.metadata,
                    });
                    writeln!(f, "{line}").unwrap();
                    corpus.insert(key, doc);
                }
            }
        }
    }

    let spill_dir = tmp.path().join("bulk_spill");
    let bulk_report = Box::pin(bulk_load_shards(
        blobs.as_ref(),
        metadata.as_ref(),
        &record,
        0,
        SHARD_COUNT as u16,
        &BulkInputSource::Jsonl {
            path: jsonl_path,
            max_records: None,
        },
        &BulkLoadConfig {
            encoding: BulkEncoding::ExRaBitQ4,
            placement: BulkPlacement::KeyHash,
            local_rerank: true,
            columnar_rerank: Some(VectorStoragePrecision::F16),
            seed: 2026,
            sort_run_bytes: 32 * 1024,
            spill_dir: Some(spill_dir.clone()),
            writer_owner: WRITER_OWNER.into(),
            hierarchical_options: hier_opts,
            ..BulkLoadConfig::default()
        },
        Arc::new(Semaphore::new(4)),
        Arc::new(Metrics::default()),
    ))
    .await
    .unwrap();
    assert_eq!(bulk_report.total_records_loaded as usize, corpus.len());
    assert_eq!(std::fs::read_dir(&spill_dir).unwrap().count(), 0);

    // Verify seeded shards contain both S3CB (colocated) and S3VR (columnar rerank) payloads.
    let mut saw_s3cb = false;
    let mut saw_s3vr = false;
    for shard_id in &shard_ids {
        let view = read_shard_manifest_view(blobs.as_ref(), metadata.as_ref(), shard_id).await;
        for l1_ref in &view.l1_partitions {
            let l1_json = read_l1_partition_json(blobs.as_ref(), l1_ref).await;
            for cluster in l1_json["clusters"].as_array().unwrap() {
                let pages: Vec<ObjectRef> =
                    serde_json::from_value(cluster["pages"].clone()).unwrap();
                let first_bytes = blobs.get(&pages[0]).await.unwrap();
                if first_bytes.starts_with(b"S3CB\x01") {
                    saw_s3cb = true;
                }
                if let Some(rerank_pages) = cluster
                    .get("rerank_pages")
                    .and_then(|v| serde_json::from_value::<Vec<ObjectRef>>(v.clone()).ok())
                    && let Some(rr_ref) = rerank_pages.first()
                {
                    let rr_bytes = blobs.get(rr_ref).await.unwrap();
                    if rr_bytes.starts_with(b"S3VR\x01") {
                        saw_s3vr = true;
                    }
                }
            }
        }
    }
    assert!(
        saw_s3cb,
        "expected S3CB colocated cluster block in seeded index"
    );
    assert!(
        saw_s3vr,
        "expected S3VR columnar rerank page in seeded index"
    );

    // Build initial GlobalReadTree.
    let head_initial = Box::pin(build_and_publish_global_read_tree(
        blobs.as_ref(),
        metadata.as_ref(),
        TENANT,
        &record.id.index,
        &schema,
        &shard_ids,
        16,
        2,
    ))
    .await
    .unwrap();
    let tree_initial = load_global_read_tree(blobs.as_ref(), TENANT, &record.id.index)
        .await
        .unwrap()
        .expect("initial GlobalReadTree");

    // Round 0 (no-op rebuild): 0 PUTs and identical GlobalReadTreeHead.
    counting.reset_counts();
    let head_r0: GlobalReadTreeHead = Box::pin(build_and_publish_global_read_tree(
        blobs.as_ref(),
        metadata.as_ref(),
        TENANT,
        &record.id.index,
        &schema,
        &shard_ids,
        16,
        2,
    ))
    .await
    .unwrap();
    assert_eq!(
        counting.puts(),
        0,
        "no-op GlobalReadTree rebuild must issue 0 PUTs"
    );
    assert_eq!(
        counting.global_tree_puts(),
        0,
        "no-op GlobalReadTree rebuild must issue 0 global tree PUTs"
    );
    assert_eq!(head_r0, head_initial);

    let mut deleted_keys: BTreeSet<String> = BTreeSet::new();
    let mut tracked_updated_keys: Vec<(String, Vec<f32>, String)> = Vec::new();

    // Establish Engine tree-manifest baseline on shard 0 before Round 1 incremental L1 pass,
    // keeping shards 2..7 untouched with their initial S3CB/S3VR layouts.
    let engine_hier_opts = HierarchicalTrainingOptions {
        colocated_max_bytes: None,
        ..hier_opts
    };
    let churn_engine = Arc::new(
        Engine::with_limits(
            metadata.clone(),
            blobs.clone(),
            EngineLimits {
                operations: 128,
                cpu_tasks: 8,
                background_operations: 4,
            },
        )
        .unwrap()
        .with_hierarchical_ivf(engine_hier_opts)
        .unwrap()
        .with_hierarchical_l0_probes(2)
        .unwrap()
        .with_exrabitq4_compact_candidates(Some(64), true)
        .with_centroid_probes(8)
        .with_max_l1_delta_segments(1)
        .unwrap()
        .with_checkpoint_cache_policy(64 * 1024 * 1024, true)
        .with_shared_checkpoint_loads(true)
        .with_centroid_training_budget(64 * 1024 * 1024)
        .unwrap(),
    );
    let churn_api = Arc::new(
        Api::new(
            churn_engine.clone(),
            catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "123456789012".into(),
                writer_owner: WRITER_OWNER.into(),
            },
        )
        .unwrap()
        .with_global_tree_shard_probes(4)
        .with_operation_limit(128),
    );
    let churn_native = NativeApi::new(churn_api);
    let churn_ctx = ChurnCtx {
        engine: &churn_engine,
        native: &churn_native,
        blobs: &blobs,
        metadata: &metadata,
        principal: &principal,
        ns: &ns,
    };

    // Round 1: targeted churn on shard 0 (base conversion + delta + 2-means overflow split).
    let s0_init_key = find_key_for_shard(0, "r1-init", 0);
    let s0_init_vec = orthogonal_shard_cluster_vector(0, 0, 50, 0.1);
    Box::pin(apply_mutations(
        &churn_ctx,
        &mut corpus,
        &mut deleted_keys,
        vec![Document {
            key: s0_init_key,
            vector: s0_init_vec,
            metadata: BTreeMap::from([("churn_round".into(), serde_json::json!("r1-init"))]),
            text: None,
        }],
        Vec::new(),
        "r1-s0-init",
    ))
    .await;
    checkpoint_shard(&churn_engine, &metadata, &principal, &shard_ids[0]).await;

    let (r1_s0_base, r1_s0_compacted, _) = Box::pin(execute_localized_l1_churn_pass(
        &churn_ctx,
        ChurnPass {
            shard_id: &shard_ids[0],
            shard_ord: 0,
            round_tag: "round1-s0",
            with_overflow_split: true,
            extra_cross_vectors: Vec::new(),
        },
        &mut corpus,
        &mut deleted_keys,
    ))
    .await;

    counting.reset_counts();
    let head_r1 = Box::pin(build_and_publish_global_read_tree(
        blobs.as_ref(),
        metadata.as_ref(),
        TENANT,
        &record.id.index,
        &schema,
        &shard_ids,
        16,
        2,
    ))
    .await
    .unwrap();
    assert_ne!(head_r1.tree_uuid, head_r0.tree_uuid);
    assert!(counting.puts() > 0 && counting.gets() > 0);
    let tree_r1 = load_global_read_tree(blobs.as_ref(), TENANT, &record.id.index)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        tree_r1.l0_centers, tree_initial.l0_centers,
        "Round 1 GlobalReadTree delta update (1/8 shards) must reuse l0_centers"
    );

    // Round 2: targeted churn on shard 0 (second consecutive incremental compaction preserving
    // watermarks & untouched L0 ObjectRefs) + shard 1 (base + delta + 2-means overflow split).
    let r2_fresh_s0 = find_key_for_shard(0, "r2-fresh", 0);
    let r2_fresh_s0_vec = orthogonal_shard_cluster_vector(0, 1, 88, 0.3);
    tracked_updated_keys.push((
        r2_fresh_s0.clone(),
        r2_fresh_s0_vec.clone(),
        "round2-s0".into(),
    ));
    let (_, r2_s0_compacted, _) = Box::pin(execute_localized_l1_churn_pass(
        &churn_ctx,
        ChurnPass {
            shard_id: &shard_ids[0],
            shard_ord: 0,
            round_tag: "round2-s0",
            with_overflow_split: false,
            extra_cross_vectors: vec![Document {
                key: r2_fresh_s0,
                vector: r2_fresh_s0_vec,
                metadata: BTreeMap::from([("churn_round".into(), serde_json::json!("round2-s0"))]),
                text: None,
            }],
        },
        &mut corpus,
        &mut deleted_keys,
    ))
    .await;
    assert_eq!(r2_s0_compacted.l0_centers, r1_s0_base.l0_centers);
    // Untouched L0s on shard 0 must match Round 1 untouched ObjectRefs and watermarks.
    let mut reused_l0_count = 0usize;
    for l0 in 0..CLUSTERS_PER_SHARD {
        if r2_s0_compacted.l1_partitions[l0] == r1_s0_compacted.l1_partitions[l0] {
            reused_l0_count += 1;
            assert_eq!(
                r2_s0_compacted.watermarks[l0],
                r1_s0_compacted.watermarks[l0]
            );
        }
    }
    assert!(
        reused_l0_count >= 2,
        "Round 2 must reuse >= 2 untouched L0 partitions on shard 0"
    );

    // Prepare and compact shard 1 with overflow split.
    let s1_init_key = find_key_for_shard(1, "r2-init", 0);
    Box::pin(apply_mutations(
        &churn_ctx,
        &mut corpus,
        &mut deleted_keys,
        vec![Document {
            key: s1_init_key,
            vector: orthogonal_shard_cluster_vector(1, 0, 50, 0.1),
            metadata: BTreeMap::from([("churn_round".into(), serde_json::json!("r2-init"))]),
            text: None,
        }],
        Vec::new(),
        "r2-s1-init",
    ))
    .await;
    checkpoint_shard(&churn_engine, &metadata, &principal, &shard_ids[1]).await;

    let (_, r2_s1_compacted, _) = Box::pin(execute_localized_l1_churn_pass(
        &churn_ctx,
        ChurnPass {
            shard_id: &shard_ids[1],
            shard_ord: 1,
            round_tag: "round2-s1",
            with_overflow_split: true,
            extra_cross_vectors: Vec::new(),
        },
        &mut corpus,
        &mut deleted_keys,
    ))
    .await;

    let head_r2 = Box::pin(build_and_publish_global_read_tree(
        blobs.as_ref(),
        metadata.as_ref(),
        TENANT,
        &record.id.index,
        &schema,
        &shard_ids,
        16,
        2,
    ))
    .await
    .unwrap();
    assert_ne!(head_r2.tree_uuid, head_r1.tree_uuid);
    let tree_r2 = load_global_read_tree(blobs.as_ref(), TENANT, &record.id.index)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        tree_r2.l0_centers, tree_initial.l0_centers,
        "Round 2 GlobalReadTree delta update (2/8 shards) must reuse l0_centers"
    );

    // Round 3: churn shards 0 and 1 again, plus add a shard-5-aligned vector on shard 1
    // to verify GlobalReadTree delta routing updates cleanly while reusing l0_centers.
    let r3_fresh_s0 = find_key_for_shard(0, "r3-fresh", 0);
    let r3_fresh_s0_vec = orthogonal_shard_cluster_vector(0, 0, 91, 0.15);
    tracked_updated_keys.push((
        r3_fresh_s0.clone(),
        r3_fresh_s0_vec.clone(),
        "round3-s0".into(),
    ));
    let (_, r3_s0_compacted, _) = Box::pin(execute_localized_l1_churn_pass(
        &churn_ctx,
        ChurnPass {
            shard_id: &shard_ids[0],
            shard_ord: 0,
            round_tag: "round3-s0",
            with_overflow_split: false,
            extra_cross_vectors: vec![Document {
                key: r3_fresh_s0,
                vector: r3_fresh_s0_vec,
                metadata: BTreeMap::from([("churn_round".into(), serde_json::json!("round3-s0"))]),
                text: None,
            }],
        },
        &mut corpus,
        &mut deleted_keys,
    ))
    .await;
    assert_eq!(r3_s0_compacted.l0_centers, r2_s0_compacted.l0_centers);

    let r3_cross_s1 = find_key_for_shard(1, "r3-cross", 0);
    let r3_cross_s1_vec = orthogonal_shard_cluster_vector(5, 0, 95, 0.05);
    tracked_updated_keys.push((
        r3_cross_s1.clone(),
        r3_cross_s1_vec.clone(),
        "round3-s1".into(),
    ));
    let (_, r3_s1_compacted, _) = Box::pin(execute_localized_l1_churn_pass(
        &churn_ctx,
        ChurnPass {
            shard_id: &shard_ids[1],
            shard_ord: 1,
            round_tag: "round3-s1",
            with_overflow_split: false,
            extra_cross_vectors: vec![Document {
                key: r3_cross_s1,
                vector: r3_cross_s1_vec.clone(),
                metadata: BTreeMap::from([("churn_round".into(), serde_json::json!("round3-s1"))]),
                text: None,
            }],
        },
        &mut corpus,
        &mut deleted_keys,
    ))
    .await;
    assert_eq!(r3_s1_compacted.l0_centers, r2_s1_compacted.l0_centers);

    let head_r3 = Box::pin(build_and_publish_global_read_tree(
        blobs.as_ref(),
        metadata.as_ref(),
        TENANT,
        &record.id.index,
        &schema,
        &shard_ids,
        16,
        2,
    ))
    .await
    .unwrap();
    assert_ne!(head_r3.tree_uuid, head_r2.tree_uuid);
    let tree_r3 = load_global_read_tree(blobs.as_ref(), TENANT, &record.id.index)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        tree_r3.l0_centers, tree_initial.l0_centers,
        "Round 3 GlobalReadTree delta update (2/8 shards) must reuse l0_centers"
    );
    // Untouched shards 2..7 must retain their original routing slots cleanly.
    let s5_probe = orthogonal_shard_cluster_vector(5, 0, 0, 0.0);
    let routed_s5 = tree_r3.route_shards(Metric::Cosine, &s5_probe, 4);
    assert!(
        routed_s5.contains(&5),
        "untouched shard 5 must remain routed for cluster 5: {routed_s5:?}"
    );
    assert!(
        tree_r3
            .manifest
            .coarse_shard_routing
            .iter()
            .any(|group| group.contains(&1)),
        "changed shard 1 must remain present in coarse_shard_routing"
    );

    // Collect every live L0/L1/checkpoint object across all 8 shards plus active GlobalReadTree.
    let mut live_refs = Vec::new();
    for shard_id in &shard_ids {
        live_refs.extend(collect_shard_live_refs(&blobs, &metadata, shard_id).await);
        let _ = churn_engine
            .compact_if_needed(&principal, shard_id)
            .await
            .unwrap();
    }
    let active_tree_refs = {
        let mut refs = vec![head_r3.manifest.clone()];
        refs.extend(tree_r3.manifest.l0_centers.clone());
        refs.extend(tree_r3.manifest.shard_rep_objects.clone());
        refs
    };

    // Run OrphanScanner at current time (0 deletes) and past ORPHAN_GRACE_MS (bounded grace).
    let scanner = OrphanScanner::new(blobs.clone(), metadata.clone(), COORD_NS)
        .unwrap()
        .with_max_listed_per_prefix(2_000)
        .with_max_deletes_per_scan(256);
    let current_ms = now_epoch_ms();
    let aged_ms = current_ms + ORPHAN_GRACE_MS + 60_000;

    for shard_id in &shard_ids {
        let young_report = scanner.scan_index(shard_id, current_ms).await.unwrap();
        assert_eq!(
            young_report.deleted, 0,
            "young scan within grace must delete 0 objects on {}",
            shard_id.index
        );
        let aged_report = scanner.scan_index(shard_id, aged_ms).await.unwrap();
        assert!(
            aged_report.skipped_protected > 0,
            "aged scan must protect live objects on {}",
            shard_id.index
        );
    }

    let tree_orphan_report = scan_global_tree_orphans(
        blobs.as_ref(),
        TENANT,
        &record.id.index,
        aged_ms,
        1_000,
        100,
    )
    .await
    .unwrap();
    assert!(
        tree_orphan_report.skipped_protected >= 1,
        "active GlobalReadTree must be protected: {tree_orphan_report:?}"
    );
    assert!(
        tree_orphan_report.deleted >= 1,
        "aged superseded GlobalReadTree versions should be reclaimed: {tree_orphan_report:?}"
    );

    // Every live L0, L1, checkpoint, and active GlobalReadTree object must remain readable.
    for obj_ref in live_refs.iter().chain(active_tree_refs.iter()) {
        blobs.get(obj_ref).await.unwrap_or_else(|err| {
            panic!(
                "live object {} flagged/deleted as orphan: {err}",
                obj_ref.key
            )
        });
    }
    let post_scan_tree = load_global_read_tree(blobs.as_ref(), TENANT, &record.id.index)
        .await
        .unwrap()
        .expect("active GlobalReadTree survives orphan scan");
    assert_eq!(
        post_scan_tree.manifest.l0_centers,
        tree_r3.manifest.l0_centers
    );

    // Cold reader with ReadConsistency::Strong across churned shards (0..2) and untouched S3CB/S3VR shards (2..8).
    let reader_engine = Arc::new(
        Engine::with_limits(
            metadata.clone(),
            blobs.clone(),
            EngineLimits {
                operations: 128,
                cpu_tasks: 8,
                background_operations: 4,
            },
        )
        .unwrap()
        .with_vector_only_checkpoints(true)
        .with_hierarchical_l0_probes(CLUSTERS_PER_SHARD)
        .unwrap()
        .with_exrabitq4_compact_candidates(Some(64), true)
        .with_centroid_probes(16)
        .with_checkpoint_cache_policy(64 * 1024 * 1024, true)
        .with_shared_checkpoint_loads(true),
    );
    let reader_api = Arc::new(
        Api::new(
            reader_engine,
            catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "123456789012".into(),
                writer_owner: "churn-reader-0".into(),
            },
        )
        .unwrap()
        .with_global_tree_shard_probes(SHARD_COUNT),
    );
    let reader_native = NativeApi::new(reader_api);

    // 1. Fresh updated keys must appear in strong queries with updated metadata, and deleted keys absent.
    for (fresh_key, fresh_vec, expected_round) in &tracked_updated_keys {
        let expected_meta_round = corpus
            .get(fresh_key)
            .and_then(|d| d.metadata.get("churn_round"))
            .cloned();
        assert_eq!(expected_meta_round, Some(serde_json::json!(expected_round)));
        let resp = Box::pin(reader_native.query_with_options(
            &principal,
            NativeQueryRequest {
                namespace: ns.clone(),
                mode: NativeQueryMode::Vector,
                vector: Some(fresh_vec.clone()),
                text_query: None,
                top_k: 10,
                filter: None,
                fusion: Default::default(),
                include_vector: false,
                include_metadata: true,
                include_text: false,
            },
            NativeQueryOptions {
                consistency: ReadConsistency::Strong,
                ..NativeQueryOptions::default()
            },
        ))
        .await
        .unwrap();
        let hit = resp
            .hits
            .iter()
            .find(|h| &h.key == fresh_key)
            .unwrap_or_else(|| panic!("fresh key {fresh_key} missing from strong query hits"));
        assert_eq!(
            hit.metadata
                .as_ref()
                .and_then(|m| m.get("churn_round"))
                .cloned(),
            expected_meta_round
        );
        for h in &resp.hits {
            assert!(
                !deleted_keys.contains(&h.key),
                "deleted key {} leaked into strong query response",
                h.key
            );
        }
    }

    // 2. Deleted keys must remain absent when querying near deleted shard/cluster directions.
    for (shard, cluster) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
        let q = orthogonal_shard_cluster_vector(shard, cluster, 0, 0.0);
        let resp = Box::pin(reader_native.query_with_options(
            &principal,
            NativeQueryRequest {
                namespace: ns.clone(),
                mode: NativeQueryMode::Vector,
                vector: Some(q),
                text_query: None,
                top_k: 20,
                filter: None,
                fusion: Default::default(),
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
        for h in &resp.hits {
            assert!(
                !deleted_keys.contains(&h.key),
                "deleted key {} leaked in shard {shard} cluster {cluster} query",
                h.key
            );
        }
    }

    // 3. Recall@10 across churned (0, 1) and untouched S3CB/S3VR shards (2..7) under Strong reads.
    let mut total_recall = 0.0_f64;
    let mut query_count = 0usize;
    for shard in 0..SHARD_COUNT {
        for cluster in [0usize, 3] {
            let query_vec = orthogonal_shard_cluster_vector(shard, cluster, 1, 0.1);
            let expected = brute_force_top_k(&corpus, &query_vec, 10);
            let resp = Box::pin(reader_native.query_with_options(
                &principal,
                NativeQueryRequest {
                    namespace: ns.clone(),
                    mode: NativeQueryMode::Vector,
                    vector: Some(query_vec),
                    text_query: None,
                    top_k: 10,
                    filter: None,
                    fusion: Default::default(),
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
            let actual: Vec<String> = resp.hits.into_iter().map(|h| h.key).collect();
            for k in &actual {
                assert!(!deleted_keys.contains(k), "deleted key {k} returned");
            }
            total_recall += recall_at_k(&actual, &expected);
            query_count += 1;
        }
    }
    let mean_recall = total_recall / query_count as f64;
    assert!(
        mean_recall >= 0.85,
        "post-churn strong query mean recall@10 too low: {mean_recall:.3}"
    );
}

#[tokio::test]
async fn fixed_size_continuous_mutation_amplification_and_stability() {
    use s3search::model::Mutation;

    fn cluster_vector(cluster: usize, idx: usize, salt: f32) -> Vec<f32> {
        let mut v = vec![0.0_f32; 16];
        v[cluster * 4] = 1.0;
        v[cluster * 4 + 1] = 0.05 * ((idx % 5) as f32) + salt * 0.001;
        v[cluster * 4 + 2] = 0.02 * ((idx / 5) as f32);
        v[cluster * 4 + 3] = 0.01;
        v
    }

    fn metric_counter_value(rendered: &str, metric: &str) -> u64 {
        rendered
            .lines()
            .find_map(|line| {
                let rest = line.strip_prefix(metric)?;
                rest.strip_prefix(' ')?.trim().parse::<u64>().ok()
            })
            .unwrap_or(0)
    }

    async fn run_fixed_size_workload(
        with_text: bool,
    ) -> (String, Vec<usize>, Vec<usize>, Vec<usize>) {
        let label = if with_text { "text" } else { "vec" };
        let mem: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let counting = CountingStore::new(mem);
        let store: Arc<dyn ObjectStore> = Arc::new(counting.clone());
        let blobs = Arc::new(ObjectStoreBlob::new(store.clone()));
        let metadata = Arc::new(
            ObjectMetadata::new(store, &format!("fixed-churn-{label}"), None)
                .unwrap()
                .with_checkpoint_retention_store(blobs.clone()),
        );
        let metrics = Arc::new(Metrics::default());
        let hier_opts = HierarchicalTrainingOptions {
            l0_clusters: 4,
            l1_per_l0: 2,
            target_posting_bytes: 256,
            samples_per_centroid: 16,
            max_distance_coordinates: 1_000_000,
            seed: 7,
            colocated_max_bytes: None,
        };
        let engine = Arc::new(
            Engine::with_limits_and_metrics(
                metadata.clone(),
                blobs.clone(),
                EngineLimits {
                    operations: 64,
                    cpu_tasks: 8,
                    background_operations: 4,
                },
                metrics.clone(),
            )
            .unwrap()
            .with_vector_only_checkpoints(true)
            .with_hierarchical_ivf(hier_opts)
            .unwrap()
            .with_hierarchical_l0_probes(2)
            .unwrap()
            .with_exrabitq4_compact_candidates(Some(64), true)
            .with_centroid_probes(8)
            .with_max_l1_delta_segments(2)
            .unwrap()
            .with_text_delta_segments(true)
            .with_centroid_training_budget(64 * 1024 * 1024)
            .unwrap(),
        );
        let id = IndexId {
            tenant: format!("fixed-tenant-{label}"),
            index: format!("fixed-idx-{label}"),
        };
        let principal = Principal::local(id.tenant.clone()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 16,
            metric: Metric::Cosine,
        };
        engine.create_index(&principal, &id, &schema).await.unwrap();
        let writer = engine
            .claim_writer(&principal, &id, "fixed-writer")
            .await
            .unwrap();

        // Seed fixed N = 64 docs across 4 L0 clusters (16 docs each).
        let mut live: BTreeMap<String, Document> = BTreeMap::new();
        let mut seed_mutations = Vec::new();
        for c in 0..4usize {
            for j in 0..16usize {
                let key = format!("c{c}-doc-{j:02}");
                let doc = Document {
                    key: key.clone(),
                    vector: cluster_vector(c, j, 0.0),
                    metadata: BTreeMap::from([("cluster".into(), serde_json::json!(c as i64))]),
                    text: with_text.then(|| format!("fixed soak cluster {c} doc {j}")),
                };
                live.insert(key, doc.clone());
                seed_mutations.push(Mutation::Upsert { document: doc });
            }
        }
        engine
            .apply(&principal, &id, &writer, "seed-0", seed_mutations)
            .await
            .unwrap();
        let mut cp_gen = 0u64;
        engine
            .checkpoint(&principal, &id, &writer, cp_gen)
            .await
            .unwrap();
        cp_gen += 1;

        let mut prev_l1_partitions: Option<Vec<ObjectRef>> = None;
        let mut round_puts = Vec::new();
        let mut round_bytes = Vec::new();
        let mut round_query_gets = Vec::new();
        let mut deleted_keys = BTreeSet::new();

        for round in 1..=8usize {
            // Mutate only cluster 0: overwrite 2 keys, delete 1 key, insert 1 replacement -> N stays 64.
            let ow1 = format!("c0-doc-{:02}", (round * 2) % 10);
            let ow2 = format!("c0-doc-{:02}", (round * 2 + 1) % 10);
            let del_key = if round == 1 {
                "c0-doc-10".to_string()
            } else {
                format!("c0-rep-{}", round - 1)
            };
            let ins_key = format!("c0-rep-{round}");
            let mut muts = Vec::new();
            for (k, salt) in [(ow1, round as f32), (ow2, round as f32 + 0.5)] {
                let doc = Document {
                    key: k.clone(),
                    vector: cluster_vector(0, round % 10, salt),
                    metadata: BTreeMap::from([
                        ("cluster".into(), serde_json::json!(0i64)),
                        ("round".into(), serde_json::json!(round as i64)),
                    ]),
                    text: with_text.then(|| format!("fixed updated round {round} key {k}")),
                };
                live.insert(k, doc.clone());
                muts.push(Mutation::Upsert { document: doc });
            }
            live.remove(&del_key);
            deleted_keys.insert(del_key.clone());
            muts.push(Mutation::Delete { key: del_key });
            let rep_doc = Document {
                key: ins_key.clone(),
                vector: cluster_vector(0, 12 + (round % 4), round as f32),
                metadata: BTreeMap::from([
                    ("cluster".into(), serde_json::json!(0i64)),
                    ("round".into(), serde_json::json!(round as i64)),
                ]),
                text: with_text.then(|| format!("fixed replacement round {round} token{round}")),
            };
            live.insert(ins_key.clone(), rep_doc.clone());
            muts.push(Mutation::Upsert { document: rep_doc });
            assert_eq!(live.len(), 64, "{label} round {round}: live count drifted");

            engine
                .apply(&principal, &id, &writer, &format!("fixed-r{round}"), muts)
                .await
                .unwrap();

            counting.reset_counts();
            engine
                .checkpoint(&principal, &id, &writer, cp_gen)
                .await
                .unwrap();
            cp_gen += 1;
            round_puts.push(counting.puts());
            round_bytes.push(counting.put_bytes());

            // Verify untouched L0 partitions stay identical across incremental rounds.
            let snap = metadata.snapshot(&id).await.unwrap();
            let manifest_ref = snap.manifest.expect("manifest present");
            let mut l1_partitions = Vec::new();
            let raw_manifest = blobs.get(&manifest_ref.object).await.unwrap();
            let parsed_json: serde_json::Value = serde_json::from_slice(&raw_manifest).unwrap();
            if let Some(parts) = parsed_json
                .get("hierarchical_ivf")
                .and_then(|h| h.get("l1_partitions"))
                .and_then(|p| p.as_array())
            {
                for p in parts {
                    l1_partitions.push(serde_json::from_value::<ObjectRef>(p.clone()).unwrap());
                }
            }
            assert_eq!(l1_partitions.len(), 4, "{label} round {round}");
            if let Some(prev) = &prev_l1_partitions {
                let unchanged = l1_partitions
                    .iter()
                    .zip(prev.iter())
                    .filter(|(a, b)| a == b)
                    .count();
                assert!(
                    unchanged >= 2,
                    "{label} round {round}: expected untouched L0 partitions to be reused (unchanged={unchanged})"
                );
            }
            #[cfg(feature = "lexical-search")]
            if with_text && round == 1 {
                let lex_mid = engine
                    .lexical_search(&principal, &id, &format!("token{round}"), 5, None)
                    .await
                    .unwrap();
                assert!(
                    lex_mid.hits.iter().any(|h| h.key == ins_key),
                    "{label} round {round}: mid-churn delta lexical hit missing for {ins_key}: {:?}",
                    lex_mid.hits
                );
            }
            prev_l1_partitions = Some(l1_partitions);

            // Cold-ish strong query GET tracking.
            counting.reset_counts();
            let q = cluster_vector(0, 12 + (round % 4), round as f32);
            let search_res = engine.search(&principal, &id, &q, 10, None).await.unwrap();
            round_query_gets.push(counting.gets());
            assert!(
                search_res.hits.iter().any(|h| h.key == ins_key),
                "{label} round {round}: inserted replacement {ins_key} missing from search hits"
            );
            for h in &search_res.hits {
                assert!(
                    !deleted_keys.contains(&h.key),
                    "{label} round {round}: deleted key {} resurrected",
                    h.key
                );
            }
        }

        // Verify OrphanScanner protects 100% of live objects after churn.
        let scanner = OrphanScanner::new(
            blobs.clone(),
            metadata.clone(),
            format!("fixed-churn-{label}"),
        )
        .unwrap();
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64
            + ORPHAN_GRACE_MS
            + 60_000;
        let scan_report = scanner.scan_index(&id, now_ms).await.unwrap();
        let final_manifest = metadata
            .snapshot(&id)
            .await
            .unwrap()
            .manifest
            .expect("final manifest present");
        let live_refs = s3search::checkpoint::checkpoint_references(
            blobs.as_ref(),
            &id,
            &schema,
            final_manifest.indexed_through,
            &final_manifest.object,
        )
        .await
        .unwrap();
        assert!(
            !live_refs.is_empty(),
            "{label}: expected non-empty live closure after orphan scan (report={scan_report:?})"
        );
        for live_ref in &live_refs {
            assert!(
                blobs.get(live_ref).await.is_ok(),
                "{label}: live object {} missing after orphan scan (report={scan_report:?})",
                live_ref.key
            );
        }

        // Final parity: latest replacement visible, no deleted keys returned.
        let final_q = cluster_vector(0, 12, 8.0);
        let final_res = engine
            .search(&principal, &id, &final_q, 10, None)
            .await
            .unwrap();
        assert!(final_res.hits.iter().any(|h| h.key == "c0-rep-8"));
        assert!(
            final_res
                .hits
                .iter()
                .all(|h| !deleted_keys.contains(&h.key))
        );

        #[cfg(feature = "lexical-search")]
        if with_text {
            let lex_res = engine
                .lexical_search(&principal, &id, "token8", 5, None)
                .await
                .unwrap();
            assert!(
                lex_res.hits.iter().any(|h| h.key == "c0-rep-8"),
                "{label}: latest lexical doc c0-rep-8 missing: {:?}",
                lex_res.hits
            );
            let stale_res = engine
                .lexical_search(&principal, &id, "token7", 5, None)
                .await
                .unwrap();
            assert!(
                stale_res.hits.iter().all(|h| h.key != "c0-rep-7"),
                "{label}: deleted lexical doc c0-rep-7 leaked: {:?}",
                stale_res.hits
            );
        }

        let rendered = metrics.render_prometheus_text().unwrap();
        (rendered, round_puts, round_bytes, round_query_gets)
    }

    // 1. Pure-vector fixed-size churn.
    let (vec_metrics, vec_puts, vec_bytes, vec_q_gets) = run_fixed_size_workload(false).await;
    assert!(
        metric_counter_value(
            &vec_metrics,
            "s3search_checkpoint_builds_total{fallback_reason=\"none\",mode=\"delta_segment\"}"
        ) >= 1,
        "pure-vector churn must build delta segments:\n{vec_metrics}"
    );
    assert!(
        metric_counter_value(
            &vec_metrics,
            "s3search_checkpoint_builds_total{fallback_reason=\"delta_limit_reached\",mode=\"incremental_l1\"}"
        ) >= 1,
        "pure-vector churn must roll delta limit into incremental_l1:\n{vec_metrics}"
    );
    assert_eq!(
        metric_counter_value(
            &vec_metrics,
            "s3search_maintenance_item_observations_total{kind=\"retirement\",outcome=\"timeout\"}"
        ),
        0
    );
    let vec_early_bytes = vec_bytes[1..4].iter().sum::<usize>() as f64 / 3.0;
    let vec_late_bytes = vec_bytes[4..8].iter().sum::<usize>() as f64 / 4.0;
    let vec_early_puts = vec_puts[1..4].iter().sum::<usize>() as f64 / 3.0;
    let vec_late_puts = vec_puts[4..8].iter().sum::<usize>() as f64 / 4.0;
    assert!(
        vec_late_bytes <= vec_early_bytes * 1.25 + 1.0,
        "pure-vector upload bytes drifted: early={vec_early_bytes:.1}, late={vec_late_bytes:.1}, all={vec_bytes:?}"
    );
    assert!(
        vec_late_puts <= vec_early_puts * 1.25 + 1.0,
        "pure-vector PUT count drifted: early={vec_early_puts:.1}, late={vec_late_puts:.1}, all={vec_puts:?}"
    );
    assert!(
        (vec_q_gets[7] as f64) <= (vec_q_gets[1] as f64) * 1.25 + 1.0,
        "pure-vector query GETs drifted: all={vec_q_gets:?}"
    );

    // 2. Text-bearing fixed-size churn (proves incremental_l1 reuse works under lexical base).
    let (txt_metrics, txt_puts, txt_bytes, txt_q_gets) = run_fixed_size_workload(true).await;
    #[cfg(feature = "lexical-search")]
    {
        let txt_deltas = metric_counter_value(
            &txt_metrics,
            "s3search_checkpoint_builds_total{fallback_reason=\"none\",mode=\"delta_segment\"}",
        );
        let txt_rollovers = metric_counter_value(
            &txt_metrics,
            "s3search_checkpoint_builds_total{fallback_reason=\"delta_limit_reached\",mode=\"incremental_l1\"}",
        );
        assert!(
            txt_deltas >= 4,
            "text-bearing churn must emit delta_segment >= 4 times (got {txt_deltas}):\n{txt_metrics}"
        );
        assert!(
            txt_rollovers >= 1,
            "text-bearing churn must roll delta limit into incremental_l1 >= 1 time (got {txt_rollovers}):\n{txt_metrics}"
        );
    }
    #[cfg(not(feature = "lexical-search"))]
    {
        let txt_inc = metric_counter_value(
            &txt_metrics,
            "s3search_checkpoint_builds_total{fallback_reason=\"has_new_text\",mode=\"incremental_l1\"}",
        );
        assert!(
            txt_inc >= 6,
            "text-bearing churn must reuse L0/L1 partitions via incremental_l1 >= 6 times (got {txt_inc}):\n{txt_metrics}"
        );
    }
    assert_eq!(
        metric_counter_value(
            &txt_metrics,
            "s3search_maintenance_item_observations_total{kind=\"retirement\",outcome=\"timeout\"}"
        ),
        0
    );
    let txt_early_bytes = txt_bytes[1..4].iter().sum::<usize>() as f64 / 3.0;
    let txt_late_bytes = txt_bytes[4..8].iter().sum::<usize>() as f64 / 4.0;
    let txt_early_puts = txt_puts[1..4].iter().sum::<usize>() as f64 / 3.0;
    let txt_late_puts = txt_puts[4..8].iter().sum::<usize>() as f64 / 4.0;
    assert!(
        txt_late_bytes <= txt_early_bytes * 1.25 + 1.0,
        "text-bearing upload bytes drifted: early={txt_early_bytes:.1}, late={txt_late_bytes:.1}, all={txt_bytes:?}"
    );
    assert!(
        txt_late_puts <= txt_early_puts * 1.25 + 1.0,
        "text-bearing PUT count drifted: early={txt_early_puts:.1}, late={txt_late_puts:.1}, all={txt_puts:?}"
    );
    assert!(
        (txt_q_gets[7] as f64) <= (txt_q_gets[1] as f64) * 1.25 + 1.0,
        "text-bearing query GETs drifted: all={txt_q_gets:?}"
    );
    eprintln!(
        "fixed_size_churn summary: vec_bytes={vec_bytes:?} vec_puts={vec_puts:?} vec_q_gets={vec_q_gets:?} | txt_bytes={txt_bytes:?} txt_puts={txt_puts:?} txt_q_gets={txt_q_gets:?}"
    );
}
