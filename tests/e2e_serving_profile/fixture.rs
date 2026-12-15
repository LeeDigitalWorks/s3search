//! Real 16-shard encrypted (`S3SE`) `768d` `RaBitQ` hierarchical IVF +
//! `GlobalReadTree` + `StripedObjectStore` + `NativeApiServer` E2E serving fixture
//! and HTTP/1.1 + HTTP/2 (`h2c`) load drivers.

use crate::spaces_store::{
    CalibratedSpacesConfig, CalibratedSpacesStore, SpacesTelemetry, SpacesTelemetrySnapshot,
};
use axum::{
    body::{Body, to_bytes},
    http::{Request, Version},
};
use bytes::Bytes;
use futures::{TryStreamExt, future::join_all};
use hmac::{Hmac, KeyInit, Mac};
use hyper_util::rt::{TokioExecutor, TokioIo};
use object_store::{ObjectMeta, ObjectStore, ObjectStoreExt, memory::InMemory};
use s3search::{
    api::{
        Api, ApiConfig, NativeApi,
        native::{DEFAULT_INDEX_NAME, NamespaceRef, NativeGetRequest},
        native_http::NativeApiServer,
    },
    auth::{BearerCredential, LocalCredential, SigV4Verifier},
    catalog::{IndexRecord, ObjectCatalog},
    checkpoint::{
        BulkEncoding, BulkInputSource, BulkLoadConfig, BulkPlacement,
        build_and_publish_global_read_tree, bulk_load_shards,
    },
    crypto::{EnvelopeCodec, LocalKeyManager, SecretKey},
    engine::{Engine, EngineLimits, Principal, ReadConsistency},
    metadata::object::ObjectMetadata,
    metrics::Metrics,
    model::{IndexSchema, Metric},
    storage::{ImmutableIoBudget, ObjectStoreBlob},
};
use s3v_format::ShardRouting;
use s3v_index::HierarchicalTrainingOptions;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    net::SocketAddr,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::{net::TcpStream, sync::Semaphore};

pub const REGION: &str = "us-east-1";
pub const ACCOUNT_ID: &str = "123456789012";
pub const TENANT: &str = "e2e-profile-tenant";
pub const NAMESPACE: &str = "e2e-rabitq-16sh";
pub const COORD_NS: &str = "e2e-profile-coord";
pub const SHARD_COUNT: usize = 16;
pub const DIM: usize = 768;
pub const ACCESS_KEY: &str = "SYNTHETICE2EKEY001";
pub const SECRET_KEY_SIGV4: &str = "synthetic-e2e-sigv4-secret-0001";
pub const BEARER_TOKEN: &str = "s3s_live_e2e-profiler_synthetic-secret-0001";
const KEK_ID: &str = "e2e-profile-kek-v1";
const KEK_BYTES: [u8; 32] = [0x5Au8; 32];
const BULK_SEED: u64 = 2026_0420;
const S3SE_MAGIC: &[u8; 4] = b"S3SE";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HttpProtocol {
    Http1,
    Http2,
}

impl HttpProtocol {
    pub fn label(self) -> &'static str {
        match self {
            Self::Http1 => "HTTP/1.1",
            Self::Http2 => "HTTP/2(h2c)",
        }
    }
}

/// Deterministic XorShift64 PRNG for query perturbations.
pub struct XorShift64(pub u64);

impl XorShift64 {
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    pub fn next_signed_f32(&mut self) -> f32 {
        let u = (self.next_u64() & 0xFFFF) as f32 / 32_768.0;
        u - 1.0
    }
}

pub fn normalize_l2(vec: &mut [f32]) {
    let norm = vec.iter().map(|&x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for slot in vec {
            *slot /= norm;
        }
    }
}

pub fn cosine_distance(a: &[f32], b: &[f32]) -> f64 {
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

pub fn brute_force_top_k(
    corpus: &[(String, Vec<f32>)],
    query: &[f32],
    top_k: usize,
) -> Vec<String> {
    let mut scored: Vec<(f64, &str)> = corpus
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

pub fn recall_at_k(actual: &[String], expected: &[String]) -> f64 {
    if expected.is_empty() {
        return 1.0;
    }
    let expected_set: BTreeSet<&str> = expected.iter().map(String::as_str).collect();
    let hits = actual
        .iter()
        .filter(|k| expected_set.contains(k.as_str()))
        .count();
    hits as f64 / expected.len() as f64
}

#[derive(Clone, Debug)]
pub struct QueryCase {
    pub vector: Vec<f32>,
    pub ground_truth_top10: Vec<String>,
}

/// Reusable pre-seeded 16-shard encrypted (`S3SE`) `768d` `RaBitQ` hierarchical
/// IVF corpus + `GlobalReadTree`, backed by a master `InMemory` store.
pub struct SeededCorpus {
    pub master_store: Arc<InMemory>,
    pub codec: Arc<EnvelopeCodec>,
    pub record: IndexRecord,
    pub total_vectors: usize,
    pub encrypted_shard_objects: usize,
    pub queries: Vec<QueryCase>,
}

#[derive(Clone, Debug)]
pub struct SeedOptions {
    pub total_vectors: usize,
    pub num_queries: usize,
    pub l0_clusters: usize,
    pub l1_per_l0: usize,
    pub target_posting_bytes: usize,
    pub samples_per_centroid: usize,
    pub global_tree_groups: usize,
    pub global_tree_multi_assign: usize,
    pub shard_concurrency: usize,
    pub encoding: BulkEncoding,
    pub columnar_rerank: Option<s3v_format::VectorStoragePrecision>,
    pub colocated_max_bytes: Option<usize>,
}

impl SeedOptions {
    /// Fast debug-friendly 16-shard `768d` `RaBitQ` seed (< 3s in debug).
    pub fn smoke() -> Self {
        Self {
            total_vectors: 256,
            num_queries: 16,
            l0_clusters: 2,
            l1_per_l0: 4,
            target_posting_bytes: 16_384,
            samples_per_centroid: 16,
            global_tree_groups: 16,
            global_tree_multi_assign: 4,
            shard_concurrency: 8,
            encoding: BulkEncoding::RaBitQ,
            columnar_rerank: None,
            colocated_max_bytes: Some(s3v_format::layout::MAX_BATCH_BYTES),
        }
    }

    /// Fast debug-friendly 16-shard `768d` `ExRaBitQ4` + `S3VR\x01` (`F32`) seed sized so
    /// every `l1-rerank` page exceeds the single-chunk threshold and exercises `S3SE` `get_ranges`.
    pub fn smoke_columnar_exrabitq4() -> Self {
        Self {
            total_vectors: 1_536,
            num_queries: 16,
            l0_clusters: 1,
            l1_per_l0: 1,
            target_posting_bytes: 16_384,
            samples_per_centroid: 16,
            global_tree_groups: 16,
            global_tree_multi_assign: 4,
            shard_concurrency: 8,
            encoding: BulkEncoding::ExRaBitQ4,
            columnar_rerank: Some(s3v_format::VectorStoragePrecision::F32),
            colocated_max_bytes: None,
        }
    }

    /// Release-mode 16-shard `768d` H-IVF corpus sized so each of the `4` clusters/shard
    /// holds `~256` vectors (`~800 KiB` `F32` / `~408 KiB` `F16` > `256 KiB` selective threshold,
    /// and `~544 KiB` colocated `S3CB` <= `1 MiB` `MAX_BATCH_BYTES` with ~2x skew headroom).
    pub fn release_benchmark() -> Self {
        let total_vectors = std::env::var("S3SEARCH_E2E_VECTOR_COUNT")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(16_384);
        Self {
            total_vectors: total_vectors.max(SHARD_COUNT * 16),
            num_queries: 32,
            l0_clusters: 2,
            l1_per_l0: 2,
            target_posting_bytes: 32_768,
            samples_per_centroid: 32,
            global_tree_groups: 16,
            global_tree_multi_assign: 4,
            shard_concurrency: 8,
            encoding: BulkEncoding::RaBitQ,
            columnar_rerank: None,
            colocated_max_bytes: Some(s3v_format::layout::MAX_BATCH_BYTES),
        }
    }

    /// Override compact candidate encoding and optional columnar rerank precision.
    pub fn with_compact_format(
        mut self,
        encoding: BulkEncoding,
        columnar_rerank: Option<s3v_format::VectorStoragePrecision>,
    ) -> Self {
        self.encoding = encoding;
        self.columnar_rerank = columnar_rerank;
        self
    }

    /// Override the maximum plaintext size for colocated cluster blocks (`S3CB\x01`).
    pub fn with_colocated_max_bytes(mut self, v: Option<usize>) -> Self {
        self.colocated_max_bytes = v;
        self
    }

    /// Override hierarchical IVF cluster grid dimensions per shard.
    pub fn with_clusters(mut self, l0_clusters: usize, l1_per_l0: usize) -> Self {
        self.l0_clusters = l0_clusters;
        self.l1_per_l0 = l1_per_l0;
        self
    }
}

pub fn make_test_codec(dek_cache: bool) -> Arc<EnvelopeCodec> {
    let keys =
        LocalKeyManager::new(TENANT.into(), KEK_ID.into(), SecretKey::new(KEK_BYTES)).unwrap();
    let mut codec = EnvelopeCodec::with_cpu_budget(Arc::new(keys), Arc::new(Semaphore::new(256)))
        .with_operation_limit(256);
    if dek_cache {
        codec = codec.with_dek_cache(1_024, Duration::from_secs(300));
    }
    Arc::new(codec)
}

pub fn make_api_config(writer_owner: &str) -> ApiConfig {
    ApiConfig {
        region: REGION.into(),
        account_id: ACCOUNT_ID.into(),
        writer_owner: writer_owner.into(),
    }
}

/// Seeds 16 encrypted (`S3SE`) `768d` `RaBitQ` hierarchical IVF shards and a
/// published `GlobalReadTree`, verifies ciphertext headers, and computes exact
/// brute-force top-10 ground truth for `opts.num_queries` query vectors.
pub async fn seed_encrypted_16_shard_corpus(opts: &SeedOptions) -> SeededCorpus {
    let master_store = Arc::new(InMemory::new());
    let codec = make_test_codec(false);
    let backend: Arc<dyn ObjectStore> = master_store.clone();
    let io_budget = ImmutableIoBudget::with_concurrency(256).unwrap();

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
        ObjectStoreBlob::with_limits(backend.clone(), 256, Duration::from_secs(30))
            .unwrap()
            .with_shared_io_budget(&io_budget)
            .with_encryption(codec.clone())
            .with_conditional_blobs(),
    );

    let setup_engine = Arc::new(
        Engine::with_limits(
            metadata.clone(),
            blobs.clone(),
            EngineLimits {
                operations: 512,
                cpu_tasks: 16,
                background_operations: 8,
            },
        )
        .unwrap()
        .with_vector_only_checkpoints(true)
        .with_checkpoint_cache_policy(128 * 1024 * 1024, true)
        .with_shared_checkpoint_loads(true),
    );
    let setup_api = Arc::new(
        Api::new(setup_engine, catalog, make_api_config("e2e-profile-seeder"))
            .unwrap()
            .with_operation_limit(256),
    );
    let setup_native = NativeApi::new(setup_api);
    let principal = Principal::local(TENANT.into()).unwrap();
    let ns = NamespaceRef {
        namespace: NAMESPACE.into(),
        index: DEFAULT_INDEX_NAME.into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: DIM,
        metric: Metric::Cosine,
    };

    let record = setup_native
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
    assert_eq!(record.effective_shards().len(), SHARD_COUNT);

    let hier_opts = HierarchicalTrainingOptions {
        target_posting_bytes: opts.target_posting_bytes,
        l0_clusters: opts.l0_clusters,
        l1_per_l0: opts.l1_per_l0,
        samples_per_centroid: opts.samples_per_centroid,
        seed: BULK_SEED,
        colocated_max_bytes: opts.colocated_max_bytes,
        ..HierarchicalTrainingOptions::default()
    };
    let bulk_cfg = BulkLoadConfig {
        encoding: opts.encoding,
        placement: BulkPlacement::ClusterAffinity,
        local_rerank: true,
        columnar_rerank: opts.columnar_rerank,
        seed: BULK_SEED,
        writer_owner: "e2e-profile-seeder".into(),
        hierarchical_options: hier_opts,
        ..BulkLoadConfig::default()
    };

    let bulk_report = bulk_load_shards(
        blobs.as_ref(),
        metadata.as_ref(),
        &record,
        0,
        SHARD_COUNT as u16,
        &BulkInputSource::Synthetic {
            count: opts.total_vectors,
        },
        &bulk_cfg,
        Arc::new(Semaphore::new(opts.shard_concurrency)),
        Arc::new(Metrics::default()),
    )
    .await
    .unwrap();
    assert_eq!(bulk_report.total_records_loaded, opts.total_vectors as u64);

    let tree_head = build_and_publish_global_read_tree(
        blobs.as_ref(),
        metadata.as_ref(),
        principal.tenant(),
        &record.id.index,
        &record.schema,
        record.effective_shards(),
        opts.global_tree_groups,
        opts.global_tree_multi_assign,
    )
    .await
    .unwrap();
    assert_eq!(tree_head.shard_count, SHARD_COUNT);

    // Verify genuine S3SE encryption across stored shard checkpoint objects.
    let metas: Vec<ObjectMeta> = master_store.list(None).try_collect().await.unwrap();
    let mut encrypted_shard_objects = 0usize;
    for meta in &metas {
        if meta.location.as_ref().contains("/checkpoints/") {
            let bytes = master_store
                .get(&meta.location)
                .await
                .unwrap()
                .bytes()
                .await
                .unwrap();
            assert!(
                bytes.len() >= 4 && &bytes[..4] == S3SE_MAGIC,
                "expected S3SE ciphertext magic on {}, got {:?}",
                meta.location,
                &bytes[..bytes.len().min(8)]
            );
            encrypted_shard_objects += 1;
        }
    }
    assert!(
        encrypted_shard_objects >= SHARD_COUNT,
        "expected encrypted checkpoint objects across all {SHARD_COUNT} shards, got {encrypted_shard_objects}"
    );

    // Collect every seeded vector via NativeApi::get in batches of 64 to build exact brute-force top-10 ground truth.
    let base_per_shard = opts.total_vectors / SHARD_COUNT;
    let extra = opts.total_vectors % SHARD_COUNT;
    let mut all_keys = Vec::with_capacity(opts.total_vectors);
    for shard in 0..SHARD_COUNT {
        let local_count = base_per_shard + usize::from(shard < extra);
        for local_i in 0..local_count {
            all_keys.push(format!("s{shard}__bulk-{BULK_SEED:016x}-{local_i:012}"));
        }
    }

    let mut corpus: Vec<(String, Vec<f32>)> = Vec::with_capacity(opts.total_vectors);
    for chunk in all_keys.chunks(64) {
        let docs = setup_native
            .get(
                &principal,
                NativeGetRequest {
                    namespace: ns.clone(),
                    keys: chunk.to_vec(),
                    include_vector: true,
                    include_metadata: false,
                    include_text: false,
                },
            )
            .await
            .unwrap();
        for doc in docs {
            corpus.push((doc.key, doc.vector));
        }
    }
    assert_eq!(corpus.len(), opts.total_vectors);

    let mut rng = XorShift64(2026_1214);
    let mut queries = Vec::with_capacity(opts.num_queries);
    let stride = (corpus.len() / opts.num_queries.max(1)).max(1);
    for q in 0..opts.num_queries {
        let anchor_idx = (q * stride) % corpus.len();
        let mut qvec = corpus[anchor_idx].1.clone();
        for slot in &mut qvec {
            *slot += rng.next_signed_f32() * 0.015;
        }
        normalize_l2(&mut qvec);
        let gt = brute_force_top_k(&corpus, &qvec, 10);
        queries.push(QueryCase {
            vector: qvec,
            ground_truth_top10: gt,
        });
    }

    SeededCorpus {
        master_store,
        codec,
        record,
        total_vectors: opts.total_vectors,
        encrypted_shard_objects,
        queries,
    }
}

#[derive(Clone, Debug)]
pub struct ServingOptions {
    pub cache_bytes: usize,
    pub cache_packed_pages: bool,
    pub global_tree_probes: usize,
    pub centroid_probes: usize,
    pub l0_probes: usize,
    pub compact_rerank: Option<usize>,
    pub protected_ann_reads: usize,
    pub cpu_tasks: usize,
    pub dek_cache: bool,
}

impl Default for ServingOptions {
    fn default() -> Self {
        Self {
            cache_bytes: 256 * 1024 * 1024,
            cache_packed_pages: true,
            global_tree_probes: 8,
            centroid_probes: 16,
            l0_probes: 4,
            compact_rerank: None,
            protected_ann_reads: 64,
            cpu_tasks: 16,
            dek_cache: false,
        }
    }
}

/// Live multi-shard serving cluster bound to a real loopback TCP socket via
/// [`NativeApiServer`] (HTTP/1.1 + HTTP/2 auto-negotiation).
pub struct ServingCluster {
    pub server: NativeApiServer,
    pub addr: SocketAddr,
    pub api: Arc<Api>,
    pub telemetry: Arc<SpacesTelemetry>,
}

impl ServingCluster {
    pub async fn start(
        corpus: &SeededCorpus,
        spaces_cfg: CalibratedSpacesConfig,
        opts: &ServingOptions,
    ) -> Self {
        let (striped, telemetry) =
            CalibratedSpacesStore::build_striped_from_master(&corpus.master_store, spaces_cfg)
                .await;
        let backend: Arc<dyn ObjectStore> = striped;
        let codec = if opts.dek_cache {
            make_test_codec(true)
        } else {
            Arc::clone(&corpus.codec)
        };
        let io_budget = ImmutableIoBudget::with_concurrency(256).unwrap();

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
            ObjectStoreBlob::with_limits(backend.clone(), 256, Duration::from_secs(30))
                .unwrap()
                .with_shared_io_budget(&io_budget)
                .with_encryption(codec)
                .with_conditional_blobs(),
        );

        let engine = Arc::new(
            Engine::with_limits(
                metadata,
                blobs,
                EngineLimits {
                    operations: 512,
                    cpu_tasks: opts.cpu_tasks,
                    background_operations: 8,
                },
            )
            .unwrap()
            .with_vector_only_checkpoints(true)
            .with_checkpoint_cache_policy(opts.cache_bytes, opts.cache_packed_pages)
            .with_shared_checkpoint_loads(true)
            .with_centroid_probes(opts.centroid_probes)
            .with_hierarchical_l0_probes(opts.l0_probes)
            .unwrap()
            .with_compact_rerank(opts.compact_rerank)
            .with_centroid_scoring_cpu_wait(Duration::from_secs(5))
            .unwrap()
            .with_protected_posting_cpu_wait(Duration::from_secs(5))
            .unwrap()
            .with_protected_ann_reads(opts.protected_ann_reads),
        );
        let api = Arc::new(
            Api::new(engine, catalog, make_api_config("e2e-profile-reader"))
                .unwrap()
                .with_operation_limit(256)
                .with_global_tree_shard_probes(opts.global_tree_probes),
        );
        let verifier = Arc::new(
            SigV4Verifier::new(
                REGION.into(),
                vec![LocalCredential {
                    access_key: ACCESS_KEY.into(),
                    secret_key: SECRET_KEY_SIGV4.into(),
                    tenant: TENANT.into(),
                }],
            )
            .unwrap()
            .with_bearer_credentials(vec![BearerCredential::new(
                "e2e-profiler".into(),
                BEARER_TOKEN.into(),
                TENANT.into(),
            )])
            .unwrap(),
        );
        let server = NativeApiServer::bind(
            "127.0.0.1:0".parse().unwrap(),
            true,
            Arc::clone(&api),
            verifier,
        )
        .await
        .unwrap();
        let addr = server.local_addr();
        Self {
            server,
            addr,
            api,
            telemetry,
        }
    }

    pub fn evict_cache(&self) {
        self.api.evict_tenant_cache(TENANT);
    }

    pub async fn shutdown(self) {
        self.server.shutdown().await.unwrap();
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueryEncoding {
    Json,
    BinaryS3qb,
}

impl QueryEncoding {
    pub fn content_type(self) -> &'static str {
        match self {
            Self::Json => "application/json",
            Self::BinaryS3qb => s3search::api::native_http::NATIVE_BINARY_QUERY_CONTENT_TYPE,
        }
    }
}

pub fn build_query_payload(vector: &[f32], top_k: usize, consistency: ReadConsistency) -> Bytes {
    build_query_payload_with_encoding(vector, top_k, consistency, QueryEncoding::Json)
}

pub fn build_query_payload_with_encoding(
    vector: &[f32],
    top_k: usize,
    consistency: ReadConsistency,
    encoding: QueryEncoding,
) -> Bytes {
    match encoding {
        QueryEncoding::Json => {
            let body = match consistency {
                ReadConsistency::Strong => json!({
                    "mode": "vector",
                    "vector": vector,
                    "top_k": top_k,
                    "consistency": "strong",
                    "include_metadata": false,
                    "include_vector": false
                }),
                ReadConsistency::Eventual { max_staleness_ms } => json!({
                    "mode": "vector",
                    "vector": vector,
                    "top_k": top_k,
                    "consistency": "eventual",
                    "max_staleness_ms": max_staleness_ms,
                    "include_metadata": false,
                    "include_vector": false
                }),
            };
            Bytes::from(serde_json::to_vec(&body).unwrap())
        }
        QueryEncoding::BinaryS3qb => {
            let meta = match consistency {
                ReadConsistency::Strong => json!({
                    "mode": "vector",
                    "top_k": top_k,
                    "consistency": "strong",
                    "include_metadata": false,
                    "include_vector": false
                }),
                ReadConsistency::Eventual { max_staleness_ms } => json!({
                    "mode": "vector",
                    "top_k": top_k,
                    "consistency": "eventual",
                    "max_staleness_ms": max_staleness_ms,
                    "include_metadata": false,
                    "include_vector": false
                }),
            };
            let meta_bytes = serde_json::to_vec(&meta).unwrap();
            Bytes::from(
                s3search::api::native_http::encode_binary_query_body(&meta_bytes, vector).unwrap(),
            )
        }
    }
}

fn hmac_sha256(key: &[u8], data: &[u8]) -> Vec<u8> {
    let mut mac = Hmac::<Sha256>::new_from_slice(key).unwrap();
    mac.update(data);
    mac.finalize().into_bytes().to_vec()
}

fn hex_lower(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn build_sigv4_headers(
    host: &str,
    service: &str,
    target: &str,
    body: &[u8],
) -> Vec<(String, String)> {
    let now = time::OffsetDateTime::now_utc();
    let date = format!("{:04}{:02}{:02}", now.year(), now.month() as u8, now.day());
    let stamp = format!(
        "{date}T{:02}{:02}{:02}Z",
        now.hour(),
        now.minute(),
        now.second()
    );
    let payload_hash = hex_lower(&Sha256::digest(body));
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
        hex_lower(&Sha256::digest(canonical.as_bytes()))
    );
    let k_date = hmac_sha256(
        format!("AWS4{SECRET_KEY_SIGV4}").as_bytes(),
        date.as_bytes(),
    );
    let k_region = hmac_sha256(&k_date, REGION.as_bytes());
    let k_service = hmac_sha256(&k_region, service.as_bytes());
    let k_signing = hmac_sha256(&k_service, b"aws4_request");
    let sig = hex_lower(&hmac_sha256(&k_signing, to_sign.as_bytes()));
    let auth = format!(
        "AWS4-HMAC-SHA256 Credential={ACCESS_KEY}/{scope}, SignedHeaders={signed_headers}, Signature={sig}"
    );
    let mut headers: Vec<(String, String)> = header_map.into_iter().collect();
    headers.push(("authorization".into(), auth));
    headers
}

/// Sends a single SigV4-authenticated HTTP/1.1 query over loopback TCP.
pub async fn send_sigv4_http1_query(
    client: &reqwest::Client,
    addr: SocketAddr,
    payload: Bytes,
) -> (u16, Vec<String>) {
    let path = format!("/v1/namespaces/{NAMESPACE}/query");
    let host = addr.to_string();
    let headers = build_sigv4_headers(&host, "s3search", &path, &payload);
    let mut req = client.post(format!("http://{addr}{path}"));
    for (k, v) in headers {
        req = req.header(k, v);
    }
    let resp = req.body(payload).send().await.unwrap();
    let status = resp.status().as_u16();
    let bytes = resp.bytes().await.unwrap();
    if status == 200 {
        (status, extract_hit_keys(&bytes))
    } else {
        (status, Vec::new())
    }
}

pub fn extract_hit_keys(body: &[u8]) -> Vec<String> {
    let parsed: Value = serde_json::from_slice(body).unwrap();
    parsed["hits"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|item| item["key"].as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default()
}

#[derive(Clone, Debug, Default)]
pub struct LatencySummary {
    pub count: usize,
    pub mean_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub max_ms: f64,
}

pub fn summarize_latencies_us(mut samples_us: Vec<f64>) -> LatencySummary {
    if samples_us.is_empty() {
        return LatencySummary::default();
    }
    samples_us.sort_by(|a, b| a.total_cmp(b));
    let n = samples_us.len();
    let p50 = percentile_ms(&samples_us, 0.50);
    let p95 = percentile_ms(&samples_us, 0.95);
    let p99 = percentile_ms(&samples_us, 0.99);
    let mean_ms = (samples_us.iter().sum::<f64>() / n as f64) / 1_000.0;
    let max_ms = samples_us[n - 1] / 1_000.0;
    LatencySummary {
        count: n,
        mean_ms,
        p50_ms: p50,
        p95_ms: p95,
        p99_ms: p99,
        max_ms,
    }
}

fn percentile_ms(sorted_us: &[f64], p: f64) -> f64 {
    let n = sorted_us.len();
    let idx = ((n as f64 - 1.0) * p).round() as usize;
    sorted_us[idx.min(n - 1)] / 1_000.0
}

#[derive(Clone, Debug)]
pub struct QueryLoadResult {
    pub protocol: HttpProtocol,
    pub ok_count: usize,
    pub status_429_count: usize,
    pub status_503_count: usize,
    pub other_err_count: usize,
    pub elapsed: Duration,
    pub qps: f64,
    pub latency: LatencySummary,
    pub mean_recall_at_10: f64,
    pub telemetry: SpacesTelemetrySnapshot,
}

impl QueryLoadResult {
    pub fn total_requests(&self) -> usize {
        self.ok_count + self.status_429_count + self.status_503_count + self.other_err_count
    }

    pub fn gets_per_query(&self) -> f64 {
        let denom = self.ok_count.max(1) as f64;
        self.telemetry.total_get_ops() as f64 / denom
    }

    pub fn physical_gets_per_query(&self) -> f64 {
        let denom = self.ok_count.max(1) as f64;
        self.telemetry.physical_get_ops() as f64 / denom
    }

    pub fn rtt_ops_per_query(&self) -> f64 {
        let denom = self.ok_count.max(1) as f64;
        self.telemetry.admitted_rtt_ops as f64 / denom
    }

    pub fn get_ranges_per_query(&self) -> f64 {
        let denom = self.ok_count.max(1) as f64;
        self.telemetry.get_ranges_calls as f64 / denom
    }

    pub fn heads_per_query(&self) -> f64 {
        let denom = self.ok_count.max(1) as f64;
        self.telemetry.head_calls as f64 / denom
    }

    pub fn bytes_per_query(&self) -> f64 {
        let denom = self.ok_count.max(1) as f64;
        self.telemetry.bytes_read as f64 / denom
    }
}

struct WorkerOutcome {
    latencies_us: Vec<f64>,
    ok_count: usize,
    status_429_count: usize,
    status_503_count: usize,
    other_err_count: usize,
    recall_sum: f64,
    recall_samples: usize,
}

impl WorkerOutcome {
    fn new() -> Self {
        Self {
            latencies_us: Vec::new(),
            ok_count: 0,
            status_429_count: 0,
            status_503_count: 0,
            other_err_count: 0,
            recall_sum: 0.0,
            recall_samples: 0,
        }
    }

    fn record(&mut self, status: u16, elapsed_us: f64, body: &[u8], expected_top10: &[String]) {
        match status {
            200 => {
                self.ok_count += 1;
                self.latencies_us.push(elapsed_us);
                let hits = extract_hit_keys(body);
                self.recall_sum += recall_at_k(&hits, expected_top10);
                self.recall_samples += 1;
            }
            429 => self.status_429_count += 1,
            503 => self.status_503_count += 1,
            _ => self.other_err_count += 1,
        }
    }
}

fn aggregate_outcomes(
    protocol: HttpProtocol,
    outcomes: Vec<WorkerOutcome>,
    elapsed: Duration,
    telemetry: SpacesTelemetrySnapshot,
) -> QueryLoadResult {
    let mut latencies_us = Vec::new();
    let mut ok_count = 0usize;
    let mut status_429_count = 0usize;
    let mut status_503_count = 0usize;
    let mut other_err_count = 0usize;
    let mut recall_sum = 0.0_f64;
    let mut recall_samples = 0usize;
    for outcome in outcomes {
        latencies_us.extend(outcome.latencies_us);
        ok_count += outcome.ok_count;
        status_429_count += outcome.status_429_count;
        status_503_count += outcome.status_503_count;
        other_err_count += outcome.other_err_count;
        recall_sum += outcome.recall_sum;
        recall_samples += outcome.recall_samples;
    }
    let secs = elapsed.as_secs_f64().max(1e-6);
    let qps = ok_count as f64 / secs;
    let mean_recall_at_10 = if recall_samples > 0 {
        recall_sum / recall_samples as f64
    } else {
        0.0
    };
    QueryLoadResult {
        protocol,
        ok_count,
        status_429_count,
        status_503_count,
        other_err_count,
        elapsed,
        qps,
        latency: summarize_latencies_us(latencies_us),
        mean_recall_at_10,
        telemetry,
    }
}

pub fn build_http1_client(pool_size: usize) -> reqwest::Client {
    reqwest::Client::builder()
        .pool_max_idle_per_host(pool_size.max(1))
        .timeout(Duration::from_secs(30))
        .build()
        .unwrap()
}

/// Opens `count` prior-knowledge HTTP/2 (`h2c`) multiplexed loopback clients.
pub async fn open_h2_senders(
    addr: SocketAddr,
    count: usize,
) -> (
    Vec<hyper::client::conn::http2::SendRequest<Body>>,
    Vec<tokio::task::JoinHandle<()>>,
) {
    let mut senders = Vec::with_capacity(count.max(1));
    let mut drivers = Vec::with_capacity(count.max(1));
    for _ in 0..count.max(1) {
        let stream = TcpStream::connect(addr).await.unwrap();
        let _ = stream.set_nodelay(true);
        let (sender, conn) =
            hyper::client::conn::http2::handshake(TokioExecutor::new(), TokioIo::new(stream))
                .await
                .unwrap();
        let driver = tokio::spawn(async move {
            let _ = conn.await;
        });
        senders.push(sender);
        drivers.push(driver);
    }
    (senders, drivers)
}

async fn send_http1_bearer_once(
    client: &reqwest::Client,
    url: &str,
    auth_header: &str,
    content_type: &str,
    payload: Bytes,
) -> (u16, Bytes) {
    let resp = client
        .post(url)
        .header("authorization", auth_header)
        .header("content-type", content_type)
        .body(payload)
        .send()
        .await
        .unwrap();
    let status = resp.status().as_u16();
    let bytes = resp.bytes().await.unwrap();
    (status, bytes)
}

async fn send_h2_bearer_once(
    sender: &mut hyper::client::conn::http2::SendRequest<Body>,
    uri: &str,
    auth_header: &str,
    content_type: &str,
    payload: Bytes,
) -> (u16, Bytes) {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .version(Version::HTTP_2)
        .header("authorization", auth_header)
        .header("content-type", content_type)
        .body(Body::from(payload))
        .unwrap();
    sender.ready().await.unwrap();
    let resp = sender.send_request(req).await.unwrap();
    assert_eq!(resp.version(), Version::HTTP_2);
    let status = resp.status().as_u16();
    let bytes = to_bytes(Body::new(resp.into_body()), 4 * 1024 * 1024)
        .await
        .unwrap();
    (status, bytes)
}

/// Runs a fixed total number of requests (`total_requests`) across `concurrency`
/// real HTTP/1.1 or HTTP/2 clients and captures latency, recall@10, and telemetry.
pub async fn run_fixed_http_queries(
    cluster: &ServingCluster,
    queries: &[QueryCase],
    consistency: ReadConsistency,
    protocol: HttpProtocol,
    concurrency: usize,
    total_requests: usize,
) -> QueryLoadResult {
    run_fixed_http_queries_with_encoding(
        cluster,
        queries,
        consistency,
        protocol,
        QueryEncoding::Json,
        concurrency,
        total_requests,
    )
    .await
}

/// Runs a fixed total number of requests using the given [`QueryEncoding`].
pub async fn run_fixed_http_queries_with_encoding(
    cluster: &ServingCluster,
    queries: &[QueryCase],
    consistency: ReadConsistency,
    protocol: HttpProtocol,
    encoding: QueryEncoding,
    concurrency: usize,
    total_requests: usize,
) -> QueryLoadResult {
    let concurrency = concurrency.max(1);
    let content_type = encoding.content_type();
    let payloads: Arc<Vec<(Bytes, Vec<String>)>> = Arc::new(
        queries
            .iter()
            .map(|q| {
                (
                    build_query_payload_with_encoding(&q.vector, 10, consistency, encoding),
                    q.ground_truth_top10.clone(),
                )
            })
            .collect(),
    );
    let url = Arc::new(format!(
        "http://{}/v1/namespaces/{NAMESPACE}/query",
        cluster.addr
    ));
    let auth_header = Arc::new(format!("Bearer {BEARER_TOKEN}"));
    let counter = Arc::new(AtomicUsize::new(0));

    cluster.telemetry.reset();
    let start = Instant::now();

    let outcomes = match protocol {
        HttpProtocol::Http1 => {
            let client = build_http1_client(concurrency);
            let mut handles = Vec::with_capacity(concurrency);
            for _ in 0..concurrency {
                let client = client.clone();
                let payloads = Arc::clone(&payloads);
                let url = Arc::clone(&url);
                let auth_header = Arc::clone(&auth_header);
                let counter = Arc::clone(&counter);
                handles.push(tokio::spawn(async move {
                    let mut out = WorkerOutcome::new();
                    loop {
                        let idx = counter.fetch_add(1, Ordering::Relaxed);
                        if idx >= total_requests {
                            break;
                        }
                        let (ref body, ref gt) = payloads[idx % payloads.len()];
                        let t0 = Instant::now();
                        let (status, resp_bytes) = send_http1_bearer_once(
                            &client,
                            &url,
                            &auth_header,
                            content_type,
                            body.clone(),
                        )
                        .await;
                        out.record(
                            status,
                            t0.elapsed().as_secs_f64() * 1_000_000.0,
                            &resp_bytes,
                            gt,
                        );
                    }
                    out
                }));
            }
            join_all(handles)
                .await
                .into_iter()
                .map(|r| r.unwrap())
                .collect()
        }
        HttpProtocol::Http2 => {
            let conn_count = concurrency.min(2);
            let (senders, drivers) = open_h2_senders(cluster.addr, conn_count).await;
            let mut handles = Vec::with_capacity(concurrency);
            for worker_id in 0..concurrency {
                let mut sender = senders[worker_id % senders.len()].clone();
                let payloads = Arc::clone(&payloads);
                let url = Arc::clone(&url);
                let auth_header = Arc::clone(&auth_header);
                let counter = Arc::clone(&counter);
                handles.push(tokio::spawn(async move {
                    let mut out = WorkerOutcome::new();
                    loop {
                        let idx = counter.fetch_add(1, Ordering::Relaxed);
                        if idx >= total_requests {
                            break;
                        }
                        let (ref body, ref gt) = payloads[idx % payloads.len()];
                        let t0 = Instant::now();
                        let (status, resp_bytes) = send_h2_bearer_once(
                            &mut sender,
                            &url,
                            &auth_header,
                            content_type,
                            body.clone(),
                        )
                        .await;
                        out.record(
                            status,
                            t0.elapsed().as_secs_f64() * 1_000_000.0,
                            &resp_bytes,
                            gt,
                        );
                    }
                    out
                }));
            }
            let results: Vec<WorkerOutcome> = join_all(handles)
                .await
                .into_iter()
                .map(|r| r.unwrap())
                .collect();
            drop(senders);
            for d in drivers {
                d.abort();
            }
            results
        }
    };

    let elapsed = start.elapsed();
    let telemetry = cluster.telemetry.snapshot();
    aggregate_outcomes(protocol, outcomes, elapsed, telemetry)
}

/// Runs sustained concurrent real HTTP/1.1 or HTTP/2 queries for `duration`,
/// designed for `perf record -F 999 -g` CPU profiling.
pub async fn run_timed_http_load(
    cluster: &ServingCluster,
    queries: &[QueryCase],
    consistency: ReadConsistency,
    protocol: HttpProtocol,
    concurrency: usize,
    duration: Duration,
) -> QueryLoadResult {
    run_timed_http_load_with_encoding(
        cluster,
        queries,
        consistency,
        protocol,
        QueryEncoding::Json,
        concurrency,
        duration,
    )
    .await
}

/// Runs sustained concurrent HTTP queries for `duration` using the given [`QueryEncoding`].
pub async fn run_timed_http_load_with_encoding(
    cluster: &ServingCluster,
    queries: &[QueryCase],
    consistency: ReadConsistency,
    protocol: HttpProtocol,
    encoding: QueryEncoding,
    concurrency: usize,
    duration: Duration,
) -> QueryLoadResult {
    let concurrency = concurrency.max(1);
    let content_type = encoding.content_type();
    let payloads: Arc<Vec<(Bytes, Vec<String>)>> = Arc::new(
        queries
            .iter()
            .map(|q| {
                (
                    build_query_payload_with_encoding(&q.vector, 10, consistency, encoding),
                    q.ground_truth_top10.clone(),
                )
            })
            .collect(),
    );
    let url = Arc::new(format!(
        "http://{}/v1/namespaces/{NAMESPACE}/query",
        cluster.addr
    ));
    let auth_header = Arc::new(format!("Bearer {BEARER_TOKEN}"));

    cluster.telemetry.reset();
    let start = Instant::now();
    let deadline = start + duration;

    let outcomes = match protocol {
        HttpProtocol::Http1 => {
            let client = build_http1_client(concurrency);
            let mut handles = Vec::with_capacity(concurrency);
            for worker_id in 0..concurrency {
                let client = client.clone();
                let payloads = Arc::clone(&payloads);
                let url = Arc::clone(&url);
                let auth_header = Arc::clone(&auth_header);
                handles.push(tokio::spawn(async move {
                    let mut out = WorkerOutcome::new();
                    let mut iter = worker_id;
                    while Instant::now() < deadline {
                        let (ref body, ref gt) = payloads[iter % payloads.len()];
                        iter = iter.wrapping_add(1);
                        let t0 = Instant::now();
                        let (status, resp_bytes) = send_http1_bearer_once(
                            &client,
                            &url,
                            &auth_header,
                            content_type,
                            body.clone(),
                        )
                        .await;
                        out.record(
                            status,
                            t0.elapsed().as_secs_f64() * 1_000_000.0,
                            &resp_bytes,
                            gt,
                        );
                    }
                    out
                }));
            }
            join_all(handles)
                .await
                .into_iter()
                .map(|r| r.unwrap())
                .collect()
        }
        HttpProtocol::Http2 => {
            let conn_count = concurrency.min(2);
            let (senders, drivers) = open_h2_senders(cluster.addr, conn_count).await;
            let mut handles = Vec::with_capacity(concurrency);
            for worker_id in 0..concurrency {
                let mut sender = senders[worker_id % senders.len()].clone();
                let payloads = Arc::clone(&payloads);
                let url = Arc::clone(&url);
                let auth_header = Arc::clone(&auth_header);
                handles.push(tokio::spawn(async move {
                    let mut out = WorkerOutcome::new();
                    let mut iter = worker_id;
                    while Instant::now() < deadline {
                        let (ref body, ref gt) = payloads[iter % payloads.len()];
                        iter = iter.wrapping_add(1);
                        let t0 = Instant::now();
                        let (status, resp_bytes) = send_h2_bearer_once(
                            &mut sender,
                            &url,
                            &auth_header,
                            content_type,
                            body.clone(),
                        )
                        .await;
                        out.record(
                            status,
                            t0.elapsed().as_secs_f64() * 1_000_000.0,
                            &resp_bytes,
                            gt,
                        );
                    }
                    out
                }));
            }
            let results: Vec<WorkerOutcome> = join_all(handles)
                .await
                .into_iter()
                .map(|r| r.unwrap())
                .collect();
            drop(senders);
            for d in drivers {
                d.abort();
            }
            results
        }
    };

    let elapsed = start.elapsed();
    let telemetry = cluster.telemetry.snapshot();
    aggregate_outcomes(protocol, outcomes, elapsed, telemetry)
}

/// Warms `GlobalReadTree`, index catalog, and `SnapshotCache` across all query clusters.
pub async fn warm_cluster_cache(
    cluster: &ServingCluster,
    queries: &[QueryCase],
    consistency: ReadConsistency,
) {
    // Two passes ensure two-hit admission promotes columnar `S3VR\x01` rerank pages
    // into the in-memory `ReadCache` alongside packed `S3VP\x01` pages.
    let total = queries.len().saturating_mul(2);
    let warm_res =
        run_fixed_http_queries(cluster, queries, consistency, HttpProtocol::Http1, 4, total).await;
    assert_eq!(
        warm_res.ok_count,
        total,
        "warmup failed: ok={} 429={} 503={} other={}",
        warm_res.ok_count,
        warm_res.status_429_count,
        warm_res.status_503_count,
        warm_res.other_err_count
    );
    cluster.telemetry.reset();
}
