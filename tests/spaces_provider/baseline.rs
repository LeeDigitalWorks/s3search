//! SFO3 Spaces baseline harness (plus deterministic InMemory smoke test).
use bytes::Bytes;
use object_store::{
    ObjectStore, ObjectStoreExt, PutMode, PutOptions, UpdateVersion, path::Path,
    prefix::PrefixStore,
};
use s3search::{
    Error, Result,
    api::{Api, ApiConfig, ApiResponse},
    catalog::{Catalog, ObjectCatalog},
    crypto::{EnvelopeCodec, LocalKeyManager, SecretKey},
    engine::{Engine, EngineLimits, Principal},
    metadata::{Metadata, object::ObjectMetadata},
    metrics::MetricsServer,
    model::{Document, IndexId, IndexSchema, Metric, Mutation},
    storage::{ObjectStoreBlob, S3Config},
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

const ENDPOINT: &str = "https://sfo3.digitaloceanspaces.com";
const TENANT: &str = "spaces-baseline";
const DIM: usize = 128;

fn env(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("required provider-test variable {name} missing"))
}

fn checked<T>(result: Result<T>) -> T {
    // Error::Display is sanitized; avoid Debug formatting SDK/provider chains.
    result.unwrap_or_else(|error| panic!("operation failed: {error}"))
}

fn schema_128() -> IndexSchema {
    IndexSchema {
        version: 1,
        dimension: DIM,
        metric: Metric::Euclidean,
    }
}

fn synthetic_vector(seed: usize) -> Vec<f32> {
    let mut v = vec![0.0_f32; DIM];
    v[0] = 1.0 + (seed % 97) as f32 * 0.01;
    v[1] = (seed % 251) as f32 * 0.1;
    v[seed % DIM] += 0.5;
    v
}

fn normalize_etag(etag: Option<String>, spaces_etags: bool) -> String {
    let raw = etag.expect("provider conditional response must include an ETag");
    if spaces_etags {
        raw.strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .unwrap_or(&raw)
            .to_owned()
    } else {
        raw
    }
}

#[derive(Clone, Copy)]
struct BaselineConfig {
    spaces_etags: bool,
    rtt_samples: usize,
    bulk_put_window: Duration,
    small_put_window: Duration,
    g4_window: Duration,
    g4_workers: usize,
    g4_wide_window: Duration,
    g4_wide_workers: usize,
    lease_ttl: Duration,
    sleep_past_ttl: Duration,
    cpu_tasks: usize,
    crypto_operations: usize,
    compaction_min_batches: usize,
    compaction_poll_interval: Duration,
}

impl BaselineConfig {
    fn memory() -> Self {
        Self {
            spaces_etags: false,
            rtt_samples: 5,
            bulk_put_window: Duration::from_millis(800),
            small_put_window: Duration::from_millis(500),
            g4_window: Duration::from_secs(1),
            g4_workers: 8,
            g4_wide_window: Duration::from_secs(2),
            g4_wide_workers: 8,
            lease_ttl: Duration::from_millis(100),
            sleep_past_ttl: Duration::from_millis(130),
            cpu_tasks: 8,
            crypto_operations: 64,
            compaction_min_batches: 4,
            compaction_poll_interval: Duration::from_millis(50),
        }
    }

    fn sfo3() -> Self {
        Self {
            spaces_etags: true,
            rtt_samples: 20,
            bulk_put_window: Duration::from_secs(15),
            small_put_window: Duration::from_secs(10),
            g4_window: Duration::from_secs(20),
            g4_workers: 24,
            g4_wide_window: Duration::from_secs(20),
            g4_wide_workers: 64,
            lease_ttl: Duration::from_secs(2),
            sleep_past_ttl: Duration::from_millis(2150),
            cpu_tasks: 16,
            crypto_operations: 128,
            compaction_min_batches: 16,
            compaction_poll_interval: Duration::from_millis(250),
        }
    }
}

struct LatencyStats {
    count: usize,
    p50_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
}

fn summarize_us(samples_us: &mut [u128]) -> LatencyStats {
    if samples_us.is_empty() {
        return LatencyStats {
            count: 0,
            p50_ms: 0.0,
            p95_ms: 0.0,
            p99_ms: 0.0,
        };
    }
    samples_us.sort_unstable();
    let pct = |p: usize| -> f64 {
        let idx = (samples_us.len() * p).div_ceil(100).saturating_sub(1);
        samples_us[idx] as f64 / 1000.0
    };
    LatencyStats {
        count: samples_us.len(),
        p50_ms: pct(50),
        p95_ms: pct(95),
        p99_ms: pct(99),
    }
}

fn stats_json(stats: &LatencyStats) -> Value {
    json!({
        "count": stats.count,
        "p50_ms": (stats.p50_ms * 100.0).round() / 100.0,
        "p95_ms": (stats.p95_ms * 100.0).round() / 100.0,
        "p99_ms": (stats.p99_ms * 100.0).round() / 100.0,
    })
}

fn synthetic_codec_with_budgets(cpu_tasks: usize, crypto_operations: usize) -> Arc<EnvelopeCodec> {
    Arc::new(
        EnvelopeCodec::with_cpu_budget(
            Arc::new(checked(LocalKeyManager::new(
                TENANT.into(),
                "spaces-baseline".into(),
                SecretKey::new([23; 32]),
            ))),
            Arc::new(tokio::sync::Semaphore::new(cpu_tasks)),
        )
        .with_operation_limit(crypto_operations),
    )
}

fn build_stack(
    backend: Arc<dyn ObjectStore>,
    spaces_etags: bool,
    codec: &Arc<EnvelopeCodec>,
    writer_owner: &str,
) -> (Arc<ObjectMetadata>, Arc<ObjectCatalog>, Arc<Engine>, Api) {
    build_stack_with_budgets(backend, spaces_etags, codec, writer_owner, None, None, 16)
}

fn build_stack_with_budgets(
    backend: Arc<dyn ObjectStore>,
    spaces_etags: bool,
    codec: &Arc<EnvelopeCodec>,
    writer_owner: &str,
    conditional_permits: Option<usize>,
    immutable_concurrency: Option<usize>,
    cpu_tasks: usize,
) -> (Arc<ObjectMetadata>, Arc<ObjectCatalog>, Arc<Engine>, Api) {
    let mut metadata = checked(ObjectMetadata::new(
        backend.clone(),
        "spaces-baseline",
        Some(codec.clone()),
    ))
    .with_spaces_etags(spaces_etags)
    .with_production_defaults();
    let mut blobs = ObjectStoreBlob::new(backend.clone())
        .with_encryption(codec.clone())
        .with_conditional_blobs();
    if let Some(permits) = conditional_permits {
        let budget = s3v_objstore::ConditionalOperationBudget::from_shared_operations(Arc::new(
            tokio::sync::Semaphore::new(permits),
        ));
        metadata = metadata.with_shared_conditional_budget(&budget);
    }
    if let Some(concurrency) = immutable_concurrency {
        let io = checked(
            s3v_objstore::ImmutableIoBudget::with_concurrency(concurrency).map_err(Error::from),
        );
        metadata = metadata.with_shared_immutable_io_budget(&io);
        blobs = blobs.with_shared_io_budget(&io);
    }
    let metadata = Arc::new(metadata);
    let blobs = Arc::new(blobs);
    let mut engine = checked(Engine::with_limits(
        metadata.clone(),
        blobs,
        EngineLimits {
            operations: conditional_permits.unwrap_or(64).min(256),
            cpu_tasks,
            background_operations: 4,
        },
    ))
    .with_checkpoint_cache_policy(128 * 1024 * 1024, true)
    .with_per_tenant_cache_budget(64 * 1024 * 1024)
    .with_shared_checkpoint_loads(true)
    .with_publication_writer_schema(true)
    .with_publication_base_reuse()
    .with_vector_only_checkpoints(true)
    .with_centroid_blocks(true);
    engine.enable_append_replay();
    engine.enable_newest_first_keys();
    let engine = Arc::new(checked(engine.with_wal_read_sharing()));
    let catalog = Arc::new(
        checked(ObjectCatalog::new(
            backend,
            "spaces-baseline",
            Some(codec.clone()),
            metadata.clone(),
        ))
        .with_spaces_etags(spaces_etags),
    );
    let api = checked(Api::new(
        engine.clone(),
        catalog.clone(),
        ApiConfig {
            region: "sfo3".into(),
            account_id: "000000000000".into(),
            writer_owner: writer_owner.into(),
        },
    ));
    (metadata, catalog, engine, api)
}

async fn api_call(api: &Api, principal: &Principal, op: &str, input: Value) -> ApiResponse {
    api.dispatch_authenticated(
        principal,
        TENANT,
        op,
        &serde_json::to_vec(&input).unwrap(),
        None,
    )
    .await
}

async fn api_ok(api: &Api, principal: &Principal, op: &str, input: Value) -> Value {
    let response = api_call(api, principal, op, input).await;
    assert_eq!(
        response.status, 200,
        "{op} failed with {}: {:?}",
        response.status, response.error_code
    );
    response.body
}

async fn create_bucket_and_index(api: &Api, principal: &Principal, bucket: &str, index: &str) {
    api_ok(
        api,
        principal,
        "/CreateVectorBucket",
        json!({ "vectorBucketName": bucket }),
    )
    .await;
    api_ok(
        api,
        principal,
        "CreateIndex",
        json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "dataType": "float32",
            "dimension": DIM,
            "distanceMetric": "euclidean",
        }),
    )
    .await;
}

fn put_vectors_payload(bucket: &str, index: &str, vectors: Vec<Value>) -> Value {
    json!({
        "vectorBucketName": bucket,
        "indexName": index,
        "vectors": vectors,
    })
}

fn spawn_query_loop(
    api: Arc<Api>,
    principal: Principal,
    bucket: String,
    index: String,
    stop: Arc<AtomicBool>,
) -> tokio::task::JoinHandle<(Vec<u128>, usize)> {
    tokio::spawn(async move {
        let mut latencies_us = Vec::new();
        let mut errors = 0usize;
        let query_vec = synthetic_vector(7);
        let mut interval = tokio::time::interval(Duration::from_millis(250));
        while !stop.load(Ordering::Relaxed) {
            interval.tick().await;
            if stop.load(Ordering::Relaxed) {
                break;
            }
            let started = Instant::now();
            let resp = api_call(
                &api,
                &principal,
                "QueryVectors",
                json!({
                    "vectorBucketName": bucket,
                    "indexName": index,
                    "topK": 10,
                    "queryVector": { "float32": query_vec },
                    "returnDistance": true,
                    "returnMetadata": false,
                }),
            )
            .await;
            let elapsed_us = started.elapsed().as_micros();
            if resp.status == 200 {
                latencies_us.push(elapsed_us);
            } else {
                errors += 1;
            }
        }
        (latencies_us, errors)
    })
}

#[allow(clippy::too_many_arguments)]
fn spawn_compaction_loop(
    metadata: Arc<ObjectMetadata>,
    engine: Arc<Engine>,
    principal: Principal,
    index_id: IndexId,
    writer_owner: String,
    min_batches: usize,
    poll_interval: Duration,
    stop: Arc<AtomicBool>,
) -> tokio::task::JoinHandle<(usize, usize, usize)> {
    tokio::spawn(async move {
        let writer = checked(
            engine
                .ensure_api_writer(&principal, &index_id, &writer_owner)
                .await,
        );
        let mut checkpoints_completed = 0usize;
        let mut compactions_completed = 0usize;
        let mut maintenance_errors = 0usize;
        while !stop.load(Ordering::Relaxed) {
            tokio::time::sleep(poll_interval).await;
            if stop.load(Ordering::Relaxed) {
                break;
            }
            match metadata.snapshot(&index_id).await {
                Ok(snap) => {
                    let indexed_through = snap.manifest.as_ref().map_or(0, |m| m.indexed_through);
                    let expected_generation = snap.manifest.as_ref().map_or(0, |m| m.generation);
                    let unindexed_batches = snap
                        .wal
                        .iter()
                        .filter(|batch| batch.token.last_sequence > indexed_through)
                        .count();
                    if unindexed_batches >= min_batches {
                        match engine
                            .checkpoint(&principal, &index_id, &writer, expected_generation)
                            .await
                        {
                            Ok(_) => checkpoints_completed += 1,
                            Err(Error::GenerationConflict) => {}
                            Err(_) => maintenance_errors += 1,
                        }
                    }
                }
                Err(_) => maintenance_errors += 1,
            }
            match engine.compact_if_needed(&principal, &index_id).await {
                Ok(Some(_)) => compactions_completed += 1,
                Ok(None) => {}
                Err(_) => maintenance_errors += 1,
            }
        }
        (
            checkpoints_completed,
            compactions_completed,
            maintenance_errors,
        )
    })
}

async fn subbench1_raw_spaces_rtt(backend: &Arc<dyn ObjectStore>, cfg: BaselineConfig) -> Value {
    let payload_a = Bytes::from(vec![0x5a_u8; 4096]);
    let payload_b = Bytes::from(vec![0x3c_u8; 4096]);
    let mut put_us = Vec::with_capacity(cfg.rtt_samples);
    let mut get_us = Vec::with_capacity(cfg.rtt_samples);
    let mut create_us = Vec::with_capacity(cfg.rtt_samples);
    let mut update_us = Vec::with_capacity(cfg.rtt_samples);

    for i in 0..cfg.rtt_samples {
        let raw_path = Path::from(format!("sub1/raw-{i}"));
        let t = Instant::now();
        backend
            .put(&raw_path, payload_a.clone().into())
            .await
            .unwrap_or_else(|e| panic!("raw put failed at sample {i}: {e}"));
        put_us.push(t.elapsed().as_micros());

        let t = Instant::now();
        let got = backend
            .get(&raw_path)
            .await
            .unwrap_or_else(|e| panic!("raw get failed at sample {i}: {e}"));
        let got_bytes = got
            .bytes()
            .await
            .unwrap_or_else(|e| panic!("raw get body failed at sample {i}: {e}"));
        get_us.push(t.elapsed().as_micros());
        assert_eq!(got_bytes, payload_a);

        let cas_path = Path::from(format!("sub1/cas-{i}"));
        let t = Instant::now();
        let created = backend
            .put_opts(
                &cas_path,
                payload_a.clone().into(),
                PutOptions {
                    mode: PutMode::Create,
                    ..Default::default()
                },
            )
            .await
            .unwrap_or_else(|e| panic!("conditional create failed at sample {i}: {e}"));
        create_us.push(t.elapsed().as_micros());

        let etag = if created.e_tag.is_some() {
            normalize_etag(created.e_tag, cfg.spaces_etags)
        } else {
            let meta = backend
                .head(&cas_path)
                .await
                .unwrap_or_else(|e| panic!("head for ETag failed at sample {i}: {e}"));
            normalize_etag(meta.e_tag, cfg.spaces_etags)
        };

        let t = Instant::now();
        backend
            .put_opts(
                &cas_path,
                payload_b.clone().into(),
                PutOptions {
                    mode: PutMode::Update(UpdateVersion {
                        e_tag: Some(etag),
                        version: created.version,
                    }),
                    ..Default::default()
                },
            )
            .await
            .unwrap_or_else(|e| panic!("conditional If-Match update failed at sample {i}: {e}"));
        update_us.push(t.elapsed().as_micros());
    }

    json!({
        "put_4k": stats_json(&summarize_us(&mut put_us)),
        "get_4k": stats_json(&summarize_us(&mut get_us)),
        "if_none_match_create": stats_json(&summarize_us(&mut create_us)),
        "if_match_update": stats_json(&summarize_us(&mut update_us)),
    })
}

async fn subbench2_encrypted_packed_lookup(
    backend: &Arc<dyn ObjectStore>,
    codec: &Arc<EnvelopeCodec>,
    cfg: BaselineConfig,
) -> Value {
    let principal = checked(Principal::local(TENANT.into()));
    let (metadata, catalog, engine, api) = build_stack_with_budgets(
        backend.clone(),
        cfg.spaces_etags,
        codec,
        "spaces-sub2",
        None,
        None,
        cfg.cpu_tasks,
    );
    let api = Arc::new(api);
    let bucket = "bench-b2";
    let index = "idx-b2";
    create_bucket_and_index(&api, &principal, bucket, index).await;

    // Seed 512 vectors (4 x 128-vec puts, 128-dim) and build 1 checkpoint.
    for batch_idx in 0..4usize {
        let vectors = (0..128)
            .map(|offset| {
                let global = batch_idx * 128 + offset;
                json!({
                    "key": format!("seed-{global:04}"),
                    "data": { "float32": synthetic_vector(global) },
                    "metadata": { "phase": "seed", "batch": batch_idx },
                })
            })
            .collect();
        api_ok(
            &api,
            &principal,
            "PutVectors",
            put_vectors_payload(bucket, index, vectors),
        )
        .await;
    }
    let record = catalog
        .get_index(TENANT, bucket, index)
        .await
        .expect("seeded index record");
    let writer = checked(
        engine
            .ensure_api_writer(&principal, &record.id, "spaces-sub2")
            .await,
    );
    let manifest = checked(engine.checkpoint(&principal, &record.id, &writer, 0).await);
    assert_eq!(manifest.indexed_through, 512);

    let stop_compaction = Arc::new(AtomicBool::new(false));
    let compaction_task = spawn_compaction_loop(
        metadata.clone(),
        engine.clone(),
        principal.clone(),
        record.id.clone(),
        "spaces-sub2".into(),
        cfg.compaction_min_batches,
        cfg.compaction_poll_interval,
        stop_compaction.clone(),
    );

    // 1) Ungrouped 128-vec puts + concurrent 4 QPS QueryVectors + immediate exact GetVectors on ACK.
    let stop_queries = Arc::new(AtomicBool::new(false));
    let query_task = spawn_query_loop(
        api.clone(),
        principal.clone(),
        bucket.into(),
        index.into(),
        stop_queries.clone(),
    );

    let mut bulk_put_us = Vec::new();
    let mut exact_get_us = Vec::new();
    let mut bulk_put_errors = 0usize;
    let mut exact_get_errors = 0usize;
    let mut bulk_acked_batches = 0usize;
    let mut bulk_acked_vecs = 0usize;
    let bulk_start = Instant::now();
    let bulk_deadline = bulk_start + cfg.bulk_put_window;
    let mut batch_seq = 0usize;

    while batch_seq < 2 || Instant::now() < bulk_deadline {
        let first_key = format!("bulk-{batch_seq:06}-000");
        let vectors = (0..128)
            .map(|offset| {
                let global = 10_000 + batch_seq * 128 + offset;
                json!({
                    "key": format!("bulk-{batch_seq:06}-{offset:03}"),
                    "data": { "float32": synthetic_vector(global) },
                    "metadata": { "batch": batch_seq },
                })
            })
            .collect();
        let t_put = Instant::now();
        let resp = api_call(
            &api,
            &principal,
            "PutVectors",
            put_vectors_payload(bucket, index, vectors),
        )
        .await;
        let put_elapsed = t_put.elapsed().as_micros();
        if resp.status == 200 {
            bulk_put_us.push(put_elapsed);
            bulk_acked_batches += 1;
            bulk_acked_vecs += 128;

            let t_get = Instant::now();
            let get_resp = api_call(
                &api,
                &principal,
                "GetVectors",
                json!({
                    "vectorBucketName": bucket,
                    "indexName": index,
                    "keys": [first_key],
                    "returnData": true,
                    "returnMetadata": true,
                }),
            )
            .await;
            let get_elapsed = t_get.elapsed().as_micros();
            if get_resp.status == 200 {
                let returned = get_resp.body["vectors"]
                    .as_array()
                    .expect("GetVectors vectors array");
                assert_eq!(returned.len(), 1, "immediate GetVectors after ACK");
                assert_eq!(returned[0]["key"], first_key);
                assert_eq!(
                    returned[0]["data"]["float32"].as_array().unwrap().len(),
                    DIM
                );
                assert_eq!(returned[0]["metadata"]["batch"], batch_seq);
                exact_get_us.push(get_elapsed);
            } else {
                exact_get_errors += 1;
            }
        } else {
            bulk_put_errors += 1;
        }
        batch_seq += 1;
    }
    let bulk_elapsed_s = bulk_start.elapsed().as_secs_f64();
    stop_queries.store(true, Ordering::Relaxed);
    let (mut query_us, query_errors) = query_task.await.expect("query loop join");

    let snap = checked(metadata.snapshot(&record.id).await);
    assert_eq!(snap.cursor, 512 + bulk_acked_vecs as u64);

    // 2) Ungrouped 1-vec small puts (serial single-writer ceiling).
    let mut small_put_us = Vec::new();
    let mut small_put_errors = 0usize;
    let mut small_acked = 0usize;
    let small_start = Instant::now();
    let small_deadline = small_start + cfg.small_put_window;
    let mut small_seq = 0usize;
    while small_seq < 2 || Instant::now() < small_deadline {
        let key = format!("small-{small_seq:06}");
        let vectors = vec![json!({
            "key": key,
            "data": { "float32": synthetic_vector(50_000 + small_seq) },
        })];
        let t = Instant::now();
        let resp = api_call(
            &api,
            &principal,
            "PutVectors",
            put_vectors_payload(bucket, index, vectors),
        )
        .await;
        let elapsed = t.elapsed().as_micros();
        if resp.status == 200 {
            small_put_us.push(elapsed);
            small_acked += 1;
        } else {
            small_put_errors += 1;
        }
        small_seq += 1;
    }
    let small_elapsed_s = small_start.elapsed().as_secs_f64();

    let snap_after_small = checked(metadata.snapshot(&record.id).await);
    assert_eq!(
        snap_after_small.cursor,
        512 + bulk_acked_vecs as u64 + small_acked as u64
    );

    stop_compaction.store(true, Ordering::Relaxed);
    let (checkpoints_completed, compactions_completed, maintenance_errors) =
        compaction_task.await.expect("sub2 compaction loop join");

    json!({
        "seed_checkpoint_cursor": manifest.indexed_through,
        "checkpoints_completed": checkpoints_completed,
        "compactions_completed": compactions_completed,
        "maintenance_errors": maintenance_errors,
        "ungrouped_128vec": {
            "duration_s": (bulk_elapsed_s * 100.0).round() / 100.0,
            "put_req_s": (bulk_acked_batches as f64 / bulk_elapsed_s * 100.0).round() / 100.0,
            "vec_s": (bulk_acked_vecs as f64 / bulk_elapsed_s * 100.0).round() / 100.0,
            "put_errors": bulk_put_errors,
            "exact_get_errors": exact_get_errors,
            "query_errors": query_errors,
            "durable_cursor": snap.cursor,
            "put": stats_json(&summarize_us(&mut bulk_put_us)),
            "exact_get": stats_json(&summarize_us(&mut exact_get_us)),
            "query": stats_json(&summarize_us(&mut query_us)),
        },
        "ungrouped_1vec": {
            "duration_s": (small_elapsed_s * 100.0).round() / 100.0,
            "put_req_s": (small_acked as f64 / small_elapsed_s * 100.0).round() / 100.0,
            "put_errors": small_put_errors,
            "durable_cursor": snap_after_small.cursor,
            "put": stats_json(&summarize_us(&mut small_put_us)),
        },
    })
}

fn parse_put_groups_buckets(metrics_text: &str) -> BTreeMap<String, u64> {
    let mut out = BTreeMap::new();
    for line in metrics_text.lines() {
        let Some(rest) = line.strip_prefix("s3search_put_groups_total{members=\"") else {
            continue;
        };
        let Some((bucket, val_str)) = rest.split_once("\"} ") else {
            continue;
        };
        if let Ok(count) = val_str.trim().parse::<f64>() {
            out.insert(bucket.to_owned(), count.round() as u64);
        }
    }
    out
}

struct G4RunConfig<'a> {
    spaces_etags: bool,
    writer_owner: &'a str,
    bucket: &'a str,
    index: &'a str,
    conditional_permits: Option<usize>,
    immutable_concurrency: Option<usize>,
    cpu_tasks: usize,
    compaction_min_batches: usize,
    compaction_poll_interval: Duration,
    operation_limit: usize,
    queue_bytes: usize,
    max_members: usize,
    workers: usize,
    window: Duration,
}

async fn run_g4_subbench(
    backend: &Arc<dyn ObjectStore>,
    codec: &Arc<EnvelopeCodec>,
    run: G4RunConfig<'_>,
) -> Value {
    let principal = checked(Principal::local(TENANT.into()));
    let (metadata, catalog, engine, api) = build_stack_with_budgets(
        backend.clone(),
        run.spaces_etags,
        codec,
        run.writer_owner,
        run.conditional_permits,
        run.immutable_concurrency,
        run.cpu_tasks,
    );
    let metrics_server =
        checked(MetricsServer::bind("127.0.0.1:0".parse().unwrap(), engine.metrics()).await);
    let api = Arc::new(checked(
        api.with_operation_limit(run.operation_limit)
            .with_index_write_wait(Duration::from_millis(2000))
            .with_opportunistic_group_commit_queue(
                Duration::from_millis(1500),
                run.queue_bytes,
                Duration::from_millis(25),
            )
            .with_group_commit_members(run.max_members),
    ));
    let bucket = run.bucket;
    let index = run.index;
    create_bucket_and_index(&api, &principal, bucket, index).await;

    // Warm writer claim once so workers start against a claimed slot writer.
    api_ok(
        &api,
        &principal,
        "PutVectors",
        put_vectors_payload(
            bucket,
            index,
            vec![json!({
                "key": "g4-seed",
                "data": { "float32": synthetic_vector(0) },
            })],
        ),
    )
    .await;

    let stop_queries = Arc::new(AtomicBool::new(false));
    let query_task = spawn_query_loop(
        api.clone(),
        principal.clone(),
        bucket.into(),
        index.into(),
        stop_queries.clone(),
    );

    let g4_record = catalog
        .get_index(TENANT, bucket, index)
        .await
        .expect("g4 index record");
    let stop_compaction = Arc::new(AtomicBool::new(false));
    let compaction_task = spawn_compaction_loop(
        metadata.clone(),
        engine.clone(),
        principal.clone(),
        g4_record.id,
        run.writer_owner.into(),
        run.compaction_min_batches,
        run.compaction_poll_interval,
        stop_compaction.clone(),
    );

    let g4_start = Instant::now();
    let deadline = g4_start + run.window;
    let mut worker_handles = Vec::with_capacity(run.workers);
    let bucket_owned = bucket.to_owned();
    let index_owned = index.to_owned();
    for worker_id in 0..run.workers {
        let api = api.clone();
        let principal = principal.clone();
        let bucket = bucket_owned.clone();
        let index = index_owned.clone();
        worker_handles.push(tokio::spawn(async move {
            let mut lat_us = Vec::new();
            let mut acked_keys = Vec::new();
            let mut errors = 0usize;
            let mut error_statuses: BTreeMap<u16, usize> = BTreeMap::new();
            let mut seq = 0usize;
            while seq < 1 || Instant::now() < deadline {
                let key = format!("g4-w{worker_id:02}-{seq:06}");
                let vectors = vec![json!({
                    "key": key,
                    "data": { "float32": synthetic_vector(200_000 + worker_id * 10_000 + seq) },
                })];
                let t = Instant::now();
                let resp = api_call(
                    &api,
                    &principal,
                    "PutVectors",
                    put_vectors_payload(&bucket, &index, vectors),
                )
                .await;
                let elapsed = t.elapsed().as_micros();
                if resp.status == 200 {
                    lat_us.push(elapsed);
                    acked_keys.push(key);
                } else {
                    errors += 1;
                    *error_statuses.entry(resp.status).or_default() += 1;
                }
                seq += 1;
            }
            (lat_us, acked_keys, errors, error_statuses)
        }));
    }

    let mut all_put_us = Vec::new();
    let mut all_acked_keys = Vec::new();
    let mut total_put_errors = 0usize;
    let mut error_statuses: BTreeMap<u16, usize> = BTreeMap::new();
    for handle in worker_handles {
        let (lat_us, keys, errors, worker_error_statuses) = handle.await.expect("g4 worker join");
        all_put_us.extend(lat_us);
        all_acked_keys.extend(keys);
        total_put_errors += errors;
        for (status, count) in worker_error_statuses {
            *error_statuses.entry(status).or_default() += count;
        }
    }
    let g4_elapsed_s = g4_start.elapsed().as_secs_f64();

    stop_queries.store(true, Ordering::Relaxed);
    let (mut query_us, query_errors) = query_task.await.expect("g4 query join");
    stop_compaction.store(true, Ordering::Relaxed);
    let (checkpoints_completed, compactions_completed, maintenance_errors) =
        compaction_task.await.expect("g4 compaction loop join");

    let metrics_text = reqwest::get(format!("http://{}/metrics", metrics_server.local_addr()))
        .await
        .expect("scrape local metrics endpoint")
        .text()
        .await
        .expect("read local metrics body");
    let put_group_buckets = parse_put_groups_buckets(&metrics_text);
    checked(metrics_server.shutdown().await);

    // Verify every acknowledged request's durable presence via batched GetVectors.
    let mut verified_acked = 0usize;
    for chunk in all_acked_keys.chunks(100) {
        let body = api_ok(
            &api,
            &principal,
            "GetVectors",
            json!({
                "vectorBucketName": bucket,
                "indexName": index,
                "keys": chunk,
                "returnData": false,
                "returnMetadata": false,
            }),
        )
        .await;
        let returned = body["vectors"]
            .as_array()
            .expect("GetVectors verification array");
        assert_eq!(
            returned.len(),
            chunk.len(),
            "every acknowledged g4 put must be durably readable"
        );
        verified_acked += returned.len();
    }

    json!({
        "workers": run.workers,
        "duration_s": (g4_elapsed_s * 100.0).round() / 100.0,
        "acked_reqs": all_acked_keys.len(),
        "verified_acked": verified_acked,
        "write_req_s": (all_acked_keys.len() as f64 / g4_elapsed_s * 100.0).round() / 100.0,
        "vec_s": (all_acked_keys.len() as f64 / g4_elapsed_s * 100.0).round() / 100.0,
        "put_errors": total_put_errors,
        "error_statuses": error_statuses,
        "query_errors": query_errors,
        "checkpoints_completed": checkpoints_completed,
        "compactions_completed": compactions_completed,
        "maintenance_errors": maintenance_errors,
        "put": stats_json(&summarize_us(&mut all_put_us)),
        "query": stats_json(&summarize_us(&mut query_us)),
        "s3search_put_groups_total": put_group_buckets,
    })
}

async fn subbench3_g4_group_commit(
    backend: &Arc<dyn ObjectStore>,
    codec: &Arc<EnvelopeCodec>,
    cfg: BaselineConfig,
) -> Value {
    run_g4_subbench(
        backend,
        codec,
        G4RunConfig {
            spaces_etags: cfg.spaces_etags,
            writer_owner: "spaces-g4",
            bucket: "bench-b3",
            index: "idx-b3",
            conditional_permits: None,
            immutable_concurrency: None,
            cpu_tasks: cfg.cpu_tasks,
            compaction_min_batches: cfg.compaction_min_batches,
            compaction_poll_interval: cfg.compaction_poll_interval,
            operation_limit: 64,
            queue_bytes: 512 * 1024,
            max_members: 32,
            workers: cfg.g4_workers,
            window: cfg.g4_window,
        },
    )
    .await
}

async fn subbench3b_g4_wide_128(
    backend: &Arc<dyn ObjectStore>,
    codec: &Arc<EnvelopeCodec>,
    cfg: BaselineConfig,
) -> Value {
    run_g4_subbench(
        backend,
        codec,
        G4RunConfig {
            spaces_etags: cfg.spaces_etags,
            writer_owner: "spaces-g4-wide",
            bucket: "bench-b3b",
            index: "idx-b3b",
            conditional_permits: Some(256),
            immutable_concurrency: Some(32),
            cpu_tasks: cfg.cpu_tasks,
            compaction_min_batches: cfg.compaction_min_batches,
            compaction_poll_interval: cfg.compaction_poll_interval,
            operation_limit: 256,
            queue_bytes: 1024 * 1024,
            max_members: 128,
            workers: cfg.g4_wide_workers,
            window: cfg.g4_wide_window,
        },
    )
    .await
}

fn vec_upsert(key: &str, seed: usize) -> Mutation {
    Mutation::Upsert {
        document: Document {
            key: key.into(),
            vector: synthetic_vector(seed),
            metadata: BTreeMap::new(),
            text: None,
        },
    }
}

async fn subbench4_failover_and_cold_restore(
    backend: &Arc<dyn ObjectStore>,
    codec: &Arc<EnvelopeCodec>,
    cfg: BaselineConfig,
) -> Value {
    let principal = checked(Principal::local(TENANT.into()));
    let id = IndexId {
        tenant: TENANT.into(),
        index: "idx-b4".into(),
    };
    let schema = schema_128();

    let (metadata_a, _cat_a, engine_a, _api_a) =
        build_stack(backend.clone(), cfg.spaces_etags, codec, "owner-a");
    checked(engine_a.create_index(&principal, &id, &schema).await);
    let lease_a = checked(
        metadata_a
            .acquire_writer_lease(
                &id,
                "owner-a",
                "https://owner-a.internal:8443",
                cfg.lease_ttl,
            )
            .await,
    );
    let writer_a = checked(engine_a.claim_writer(&principal, &id, "owner-a").await);
    let _ = checked(
        engine_a
            .apply(
                &principal,
                &id,
                &writer_a,
                "owner-a-1",
                vec![vec_upsert("a-0", 1), vec_upsert("a-1", 2)],
            )
            .await,
    );
    let _ = checked(
        engine_a
            .apply(
                &principal,
                &id,
                &writer_a,
                "owner-a-2",
                vec![vec_upsert("a-2", 3), vec_upsert("a-3", 4)],
            )
            .await,
    );
    // Simulate unplanned crash of Owner A (drop without releasing lease).
    drop(engine_a);
    tokio::time::sleep(cfg.sleep_past_ttl).await;

    let (metadata_b, _cat_b, engine_b, _api_b) =
        build_stack(backend.clone(), cfg.spaces_etags, codec, "owner-b");
    let failover_start = Instant::now();
    let lease_b = checked(
        metadata_b
            .takeover_expired_writer_lease(
                &id,
                "owner-b",
                "https://owner-b.internal:8443",
                cfg.lease_ttl,
            )
            .await,
    );
    assert!(lease_b.epoch > lease_a.epoch);
    let writer_b = checked(engine_b.claim_writer(&principal, &id, "owner-b").await);
    assert!(writer_b.epoch > writer_a.epoch);
    let ack_b = checked(
        engine_b
            .apply(
                &principal,
                &id,
                &writer_b,
                "owner-b-1",
                vec![vec_upsert("b-0", 5), vec_upsert("b-1", 6)],
            )
            .await,
    );
    let failover_rto_ms = failover_start.elapsed().as_secs_f64() * 1000.0;

    // Verify stale Owner A lease renewal & write fail closed.
    let stale_renew = metadata_a
        .renew_writer_lease(
            &id,
            "owner-a",
            lease_a.epoch,
            "https://owner-a.internal:8443",
            cfg.lease_ttl,
        )
        .await;
    assert!(
        matches!(stale_renew, Err(Error::GenerationConflict)),
        "stale lease renew must fail closed with GenerationConflict"
    );
    let stale_apply = engine_b
        .apply(
            &principal,
            &id,
            &writer_a,
            "owner-a-stale",
            vec![vec_upsert("a-stale", 99)],
        )
        .await;
    assert!(
        matches!(stale_apply, Err(Error::Fenced | Error::GenerationConflict)),
        "stale writer apply must fail closed after takeover"
    );
    drop(engine_b);
    drop(metadata_b);
    drop(metadata_a);

    // Cold independent restore against the same scoped backend.
    let cold_start = Instant::now();
    let (_metadata_cold, _cat_cold, engine_cold, _api_cold) =
        build_stack(backend.clone(), cfg.spaces_etags, codec, "cold-reader");
    let restored = checked(engine_cold.read(&principal, &id).await);
    let cold_restore_ms = cold_start.elapsed().as_secs_f64() * 1000.0;

    assert_eq!(restored.cursor, ack_b.last_sequence);
    for (key, seed) in [
        ("a-0", 1usize),
        ("a-1", 2),
        ("a-2", 3),
        ("a-3", 4),
        ("b-0", 5),
        ("b-1", 6),
    ] {
        let doc = restored
            .records
            .get(key)
            .unwrap_or_else(|| panic!("missing restored vector {key}"));
        assert_eq!(doc.document.vector, synthetic_vector(seed));
    }
    assert!(!restored.records.contains_key("a-stale"));

    json!({
        "failover_rto_ms": (failover_rto_ms * 100.0).round() / 100.0,
        "cold_restore_ms": (cold_restore_ms * 100.0).round() / 100.0,
        "restored_cursor": restored.cursor,
        "restored_vectors": restored.records.len(),
        "rpo_zero": restored.records.len() == 6 && restored.cursor == 6,
        "stale_owner_fenced": true,
    })
}

async fn run_baseline(backend: Arc<dyn ObjectStore>, cfg: BaselineConfig, scope: &str) -> Value {
    let codec = synthetic_codec_with_budgets(cfg.cpu_tasks, cfg.crypto_operations);
    let sub1 = subbench1_raw_spaces_rtt(&backend, cfg).await;
    let sub2 = subbench2_encrypted_packed_lookup(&backend, &codec, cfg).await;
    let sub3 = subbench3_g4_group_commit(&backend, &codec, cfg).await;
    let sub3b = subbench3b_g4_wide_128(&backend, &codec, cfg).await;
    let sub4 = subbench4_failover_and_cold_restore(&backend, &codec, cfg).await;
    json!({
        "scope": scope,
        "spaces_etags": cfg.spaces_etags,
        "sub1_raw_rtt": sub1,
        "sub2_encrypted_packed_lookup": sub2,
        "sub3_g4_group_commit": sub3,
        "sub3b_g4_wide_128": sub3b,
        "sub4_failover_and_cold_restore": sub4,
    })
}

#[tokio::test]
async fn spaces_baseline_scenario_on_memory_backend() {
    let backend: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    let summary = tokio::time::timeout(
        Duration::from_secs(30),
        run_baseline(backend, BaselineConfig::memory(), "in-memory"),
    )
    .await
    .expect("in-memory spaces baseline exceeded 30s watchdog");
    assert!(
        summary["sub3_g4_group_commit"]["verified_acked"]
            .as_u64()
            .unwrap()
            >= 8
    );
    assert!(
        summary["sub3_g4_group_commit"]["s3search_put_groups_total"]
            .as_object()
            .unwrap()
            .values()
            .filter_map(|v| v.as_u64())
            .sum::<u64>()
            > 0
    );
    assert!(
        summary["sub3b_g4_wide_128"]["verified_acked"]
            .as_u64()
            .unwrap()
            >= 8
    );
    assert!(
        summary["sub3b_g4_wide_128"]["s3search_put_groups_total"]
            .as_object()
            .unwrap()
            .values()
            .filter_map(|v| v.as_u64())
            .sum::<u64>()
            > 0
    );
    for section in [
        "sub2_encrypted_packed_lookup",
        "sub3_g4_group_commit",
        "sub3b_g4_wide_128",
    ] {
        assert_eq!(
            summary[section]["maintenance_errors"].as_u64().unwrap(),
            0,
            "{section} hit maintenance errors: {}",
            summary[section]
        );
    }
    for section in ["sub3_g4_group_commit", "sub3b_g4_wide_128"] {
        assert_eq!(
            summary[section]["error_statuses"]
                .get("400")
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
            0,
            "{section} must not hit HTTP 400 errors: {}",
            summary[section]
        );
    }
    assert_eq!(
        summary["sub4_failover_and_cold_restore"]["rpo_zero"],
        json!(true)
    );
}

fn assert_committed_multi_member_g4(summary: &Value, section: &str) {
    let sub = &summary[section];
    let verified_acked = sub["verified_acked"].as_u64().unwrap();
    let buckets = sub["s3search_put_groups_total"].as_object().unwrap();
    let solo_1 = buckets.get("1").and_then(|v| v.as_u64()).unwrap_or(0);
    let multi_member_groups: u64 = buckets
        .iter()
        .filter(|(bucket, _)| bucket.as_str() != "1")
        .filter_map(|(_, count)| count.as_u64())
        .sum();
    assert!(
        multi_member_groups > 0,
        "{section} must attempt multi-member g4 groups: {sub}"
    );
    assert!(
        verified_acked > solo_1,
        "{section} must commit multi-member g4 writes beyond solo groups (verified_acked={verified_acked}, solo_1={solo_1}): {sub}"
    );
}

#[tokio::test]
#[ignore = "requires an explicitly authorized SFO3 bucket and unique synthetic prefix"]
async fn sfo3_spaces_throughput_latency_and_failover() {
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
    let uuid = uuid::Uuid::parse_str(unique).expect("prefix must contain exactly one UUID");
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
            region: "sfo3".into(),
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
    let mut cfg = BaselineConfig::sfo3();
    cfg.spaces_etags = provider.uses_spaces_etags();
    let summary =
        tokio::time::timeout(Duration::from_secs(420), run_baseline(scoped, cfg, &prefix))
            .await
            .expect("SFO3 Spaces baseline exceeded 420-second watchdog");
    println!("SPACES_BASELINE_SUMMARY {summary}");
    assert_committed_multi_member_g4(&summary, "sub3_g4_group_commit");
    assert_committed_multi_member_g4(&summary, "sub3b_g4_wide_128");
}
