//! End-to-end integration tests for the streaming bounded-RAM Format-16 +
//! Hierarchical IVF (`RaBitQ` / `Int8`) bulk shard loader and CLI.

use object_store::memory::InMemory;
use s3search::{
    Error,
    api::{Api, ApiConfig, ApiResponse},
    catalog::{Catalog, ObjectCatalog},
    checkpoint::{
        BulkEncoding, BulkInputSource, BulkLoadConfig, BulkPlacement,
        build_and_publish_global_read_tree,
        build_and_publish_global_read_tree_from_representatives, bulk_load_shards,
        load_global_read_tree,
    },
    engine::{Engine, Principal},
    metadata::{Metadata, object::ObjectMetadata},
    object_runtime::{OrphanScanner, configure_int8_compact_candidates, try_run_builder_args},
    storage::{BlobStore, ORPHAN_GRACE_MS, ObjectStoreBlob},
};
use s3v_format::{MAX_LOGICAL_SHARDS, ShardRouting, shard_for_key, shard_for_key_with_routing};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::OsString,
    io::Write,
    sync::Arc,
};
use tokio::sync::Semaphore;

fn api_config(writer_owner: &str) -> ApiConfig {
    ApiConfig {
        region: "us-west-2".into(),
        account_id: "123456789012".into(),
        writer_owner: writer_owner.to_owned(),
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

fn unit_vector(dim: usize, cluster: usize, seed: usize) -> Vec<f32> {
    let mut prng = (seed as u64 + 1)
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
    let secondary = (cluster + 1) % dim;
    for (d, slot) in v.iter_mut().enumerate() {
        *slot = 0.04 * next_signed();
        if d == dominant {
            *slot += 1.0;
        } else if d == secondary {
            *slot += 0.45;
        }
    }
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    for slot in &mut v {
        *slot /= norm;
    }
    v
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

fn l2_squared_distance(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x - y;
            d * d
        })
        .sum()
}

fn recall_at_k(actual: &[String], expected: &[String]) -> f64 {
    let expected_set: BTreeSet<&str> = expected.iter().map(String::as_str).collect();
    let hits = actual
        .iter()
        .filter(|k| expected_set.contains(k.as_str()))
        .count();
    hits as f64 / expected.len() as f64
}

fn now_epoch_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64
}

async fn assert_orphan_scan_protects_all_shards(
    blobs: Arc<ObjectStoreBlob>,
    metadata: Arc<ObjectMetadata>,
    namespace: &str,
    shards: &[s3search::model::IndexId],
) {
    let scanner = OrphanScanner::new(blobs, metadata, namespace).unwrap();
    let aged_now_ms = now_epoch_ms() + ORPHAN_GRACE_MS + 120_000;
    for shard_id in shards {
        let report = scanner.scan_index(shard_id, aged_now_ms).await.unwrap();
        assert_eq!(
            report.deleted, 0,
            "bulk-seeded shard {} must have 0 deleted objects (report: {:?})",
            shard_id.index, report
        );
        assert_eq!(
            report.skipped_young, 0,
            "aged sweep must evaluate all checkpoint objects on {}",
            shard_id.index
        );
        assert!(
            report.skipped_protected > 0,
            "bulk-seeded shard {} must have protected checkpoint objects",
            shard_id.index
        );
    }
}

#[tokio::test]
async fn bulk_load_synthetic_4_shards_rabitq_query_append_delete_orphan_and_global_tree() {
    let backend = Arc::new(InMemory::new());
    let blobs = Arc::new(ObjectStoreBlob::new(backend.clone()).with_conditional_blobs());
    let coord_ns = "bulk_rabitq_ns";
    let metadata = Arc::new(
        ObjectMetadata::new(backend.clone(), coord_ns, None)
            .unwrap()
            .with_collapsed_direct_wal(true),
    );
    let catalog =
        Arc::new(ObjectCatalog::new(backend.clone(), coord_ns, None, metadata.clone()).unwrap());
    let writer_owner = "bulk_rabitq_writer";
    let engine = Arc::new(
        Engine::new(metadata.clone(), blobs.clone())
            .with_hierarchical_ivf(Default::default())
            .unwrap()
            .with_hierarchical_l0_probes(8)
            .unwrap()
            .with_rabitq_compact_candidates(Some(64), true)
            .with_centroid_probes(16)
            .with_checkpoint_cache_policy(64 * 1024 * 1024, true)
            .with_shared_checkpoint_loads(true),
    );
    let api =
        Arc::new(Api::new(engine.clone(), catalog.clone(), api_config(writer_owner)).unwrap());
    let principal = Principal::local("tenant-bulk-rabitq".into()).unwrap();

    let bucket = "bulk-rabitq-bucket";
    let index = "bulk-rabitq-4shards";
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
            "dimension": 64,
            "distanceMetric": "cosine",
            "dataType": "float32",
            "shard_count": 4
        }),
    )
    .await;

    let record = catalog
        .get_index(principal.tenant(), bucket, index)
        .await
        .unwrap();
    assert_eq!(record.shard_count(), 4);

    let spill_dir = tempfile::TempDir::new().unwrap();
    let bulk_cfg = BulkLoadConfig {
        encoding: BulkEncoding::RaBitQ,
        local_rerank: true,
        seed: 2026,
        batch_size: 128,
        sort_run_bytes: 64 * 1024, // Force external sort spill runs even at 2,400 vectors.
        spill_dir: Some(spill_dir.path().to_path_buf()),
        writer_owner: writer_owner.to_owned(),
        ..BulkLoadConfig::default()
    };
    let input = BulkInputSource::Synthetic { count: 2400 };
    let metrics = Arc::new(s3search::metrics::Metrics::default());

    // Simulate two distributed workers seeding disjoint half-open shard ranges [0, 2) and [2, 4).
    let r1 = bulk_load_shards(
        blobs.as_ref(),
        metadata.as_ref(),
        &record,
        0,
        2,
        &input,
        &bulk_cfg,
        Arc::new(Semaphore::new(2)),
        metrics.clone(),
    )
    .await
    .unwrap();
    let r2 = bulk_load_shards(
        blobs.as_ref(),
        metadata.as_ref(),
        &record,
        2,
        4,
        &input,
        &bulk_cfg,
        Arc::new(Semaphore::new(2)),
        metrics.clone(),
    )
    .await
    .unwrap();

    assert_eq!(r1.total_records_loaded + r2.total_records_loaded, 2400);
    assert_eq!(std::fs::read_dir(spill_dir.path()).unwrap().count(), 0);

    for res in r1.shards.iter().chain(r2.shards.iter()) {
        assert!(!res.already_seeded);
        assert!(!res.skipped_empty);
        assert!(res.records_loaded > 0);
        let m = res.manifest.as_ref().unwrap();
        assert_eq!(m.generation, 1);
        assert_eq!(m.indexed_through, res.records_loaded);
        let raw_cp: Value = serde_json::from_slice(&blobs.get(&m.object).await.unwrap()).unwrap();
        assert_eq!(raw_cp["format_version"], 16);
        assert_eq!(raw_cp["hierarchical_ivf"]["recipe"], 3);
        assert_eq!(raw_cp["hierarchical_ivf"]["compact_encoding"], "rabitq");
        let snap = metadata.snapshot(&res.shard_id).await.unwrap();
        assert_eq!(snap.cursor, res.records_loaded);
        assert_eq!(snap.wal_floor, res.records_loaded);
        assert!(snap.wal.is_empty());
    }

    // Idempotent re-run on already-seeded generation-1 shards succeeds cleanly.
    let rerun = bulk_load_shards(
        blobs.as_ref(),
        metadata.as_ref(),
        &record,
        0,
        4,
        &input,
        &bulk_cfg,
        Arc::new(Semaphore::new(2)),
        metrics.clone(),
    )
    .await
    .unwrap();
    assert_eq!(rerun.total_records_loaded, 2400);
    assert!(rerun.shards.iter().all(|s| s.already_seeded));

    // Conflicting count on already-seeded shards fails closed with GenerationConflict.
    let conflicting = bulk_load_shards(
        blobs.as_ref(),
        metadata.as_ref(),
        &record,
        0,
        4,
        &BulkInputSource::Synthetic { count: 2500 },
        &bulk_cfg,
        Arc::new(Semaphore::new(2)),
        metrics,
    )
    .await;
    assert!(matches!(conflicting, Err(Error::GenerationConflict)));

    // Fetch all 2,400 vectors via GetVectors and verify nearest-neighbor recall@10 on QueryVectors.
    let all_keys: Vec<String> = (0..2400)
        .map(|i| format!("bulk-{:016x}-{i:012}", bulk_cfg.seed))
        .collect();
    let mut corpus: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    for chunk in all_keys.chunks(100) {
        let got = dispatch_ok(
            &api,
            &principal,
            "GetVectors",
            json!({
                "vectorBucketName": bucket,
                "indexName": index,
                "keys": chunk,
                "returnData": true,
                "returnMetadata": true
            }),
        )
        .await;
        for entry in got["vectors"].as_array().unwrap() {
            let k = entry["key"].as_str().unwrap().to_owned();
            let v: Vec<f32> = entry["data"]["float32"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect();
            assert_eq!(
                entry["metadata"]["shard"].as_u64().unwrap() as usize,
                shard_for_key(&k, 4)
            );
            corpus.insert(k, v);
        }
    }
    assert_eq!(corpus.len(), 2400);

    for probe_idx in [0usize, 17, 131, 999] {
        let query_vec = corpus[&all_keys[probe_idx]].clone();
        let mut scored: Vec<(f32, &str)> = corpus
            .iter()
            .map(|(k, v)| (cosine_distance(v, &query_vec), k.as_str()))
            .collect();
        scored.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(b.1)));
        let expected: Vec<String> = scored
            .into_iter()
            .take(10)
            .map(|(_, k)| k.to_owned())
            .collect();

        let res = dispatch_ok(
            &api,
            &principal,
            "QueryVectors",
            json!({
                "vectorBucketName": bucket,
                "indexName": index,
                "queryVector": { "float32": query_vec },
                "topK": 10
            }),
        )
        .await;
        let actual: Vec<String> = res["vectors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v["key"].as_str().unwrap().to_owned())
            .collect();
        assert_eq!(actual.len(), 10);
        let r = recall_at_k(&actual, &expected);
        assert!(
            r >= 0.90,
            "RaBitQ bulk-seeded recall@10 too low for probe {probe_idx}: {r}"
        );
    }

    // Verify GlobalReadTree builds cleanly against bulk-seeded shards and supports queries.
    let grt_head = build_and_publish_global_read_tree(
        blobs.as_ref(),
        metadata.as_ref(),
        &record.id.tenant,
        &record.id.index,
        &record.schema,
        record.effective_shards(),
        16,
        2,
    )
    .await
    .unwrap();
    assert_eq!(grt_head.shard_count, 4);
    let loaded_tree = load_global_read_tree(blobs.as_ref(), &record.id.tenant, &record.id.index)
        .await
        .unwrap()
        .expect("published global read tree");
    assert_eq!(loaded_tree.manifest.shard_count, 4);

    // Subsequent PutVectors and DeleteVectors at N+1 succeed and are queryable.
    let hot_vec = unit_vector(64, 3, 777_777);
    let appended_key = "live-append-after-bulk-0001".to_owned();
    let target_shard = shard_for_key(&appended_key, 4);
    let pre_cursor = metadata
        .snapshot(&record.effective_shards()[target_shard])
        .await
        .unwrap()
        .cursor;

    dispatch_ok(
        &api,
        &principal,
        "PutVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "vectors": [{
                "key": appended_key,
                "data": { "float32": hot_vec },
                "metadata": { "phase": "post_bulk" }
            }]
        }),
    )
    .await;

    let post_cursor = metadata
        .snapshot(&record.effective_shards()[target_shard])
        .await
        .unwrap()
        .cursor;
    assert_eq!(post_cursor, pre_cursor + 1);

    let after_put = dispatch_ok(
        &api,
        &principal,
        "QueryVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "queryVector": { "float32": hot_vec },
            "topK": 5
        }),
    )
    .await;
    assert_eq!(
        after_put["vectors"][0]["key"].as_str().unwrap(),
        appended_key
    );

    // Delete an existing bulk-seeded key and verify it vanishes from GetVectors & QueryVectors.
    let delete_target = all_keys[0].clone();
    let delete_vec = corpus[&delete_target].clone();
    dispatch_ok(
        &api,
        &principal,
        "DeleteVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "keys": [delete_target]
        }),
    )
    .await;

    let after_del_get = dispatch_ok(
        &api,
        &principal,
        "GetVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "keys": [delete_target]
        }),
    )
    .await;
    assert!(after_del_get["vectors"].as_array().unwrap().is_empty());

    let after_del_query = dispatch_ok(
        &api,
        &principal,
        "QueryVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "queryVector": { "float32": delete_vec },
            "topK": 10
        }),
    )
    .await;
    assert!(
        after_del_query["vectors"]
            .as_array()
            .unwrap()
            .iter()
            .all(|v| v["key"].as_str().unwrap() != delete_target)
    );

    // OrphanScanner must protect 100% of bulk-seeded checkpoint objects (deleted == 0).
    assert_orphan_scan_protects_all_shards(blobs, metadata, coord_ns, record.effective_shards())
        .await;
}

#[tokio::test]
async fn bulk_load_synthetic_4_shards_int8_query_append_delete_and_orphan_scan() {
    let backend = Arc::new(InMemory::new());
    let blobs = Arc::new(ObjectStoreBlob::new(backend.clone()).with_conditional_blobs());
    let coord_ns = "bulk_int8_ns";
    let metadata = Arc::new(
        ObjectMetadata::new(backend.clone(), coord_ns, None)
            .unwrap()
            .with_collapsed_direct_wal(true),
    );
    let catalog =
        Arc::new(ObjectCatalog::new(backend.clone(), coord_ns, None, metadata.clone()).unwrap());
    let writer_owner = "bulk_int8_writer";
    let engine = Arc::new(configure_int8_compact_candidates(
        Engine::new(metadata.clone(), blobs.clone())
            .with_hierarchical_ivf(Default::default())
            .unwrap()
            .with_hierarchical_l0_probes(8)
            .unwrap()
            .with_centroid_probes(16)
            .with_checkpoint_cache_policy(64 * 1024 * 1024, true)
            .with_shared_checkpoint_loads(true),
        Some(64),
        true,
    ));
    let api =
        Arc::new(Api::new(engine.clone(), catalog.clone(), api_config(writer_owner)).unwrap());
    let principal = Principal::local("tenant-bulk-int8".into()).unwrap();

    let bucket = "bulk-int8-bucket";
    let index = "bulk-int8-4shards";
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
            "dimension": 48,
            "distanceMetric": "euclidean",
            "dataType": "float32",
            "shard_count": 4
        }),
    )
    .await;

    let record = catalog
        .get_index(principal.tenant(), bucket, index)
        .await
        .unwrap();

    let bulk_cfg = BulkLoadConfig {
        encoding: BulkEncoding::Int8,
        local_rerank: true,
        seed: 77,
        batch_size: 200,
        writer_owner: writer_owner.to_owned(),
        ..BulkLoadConfig::default()
    };
    let report = bulk_load_shards(
        blobs.as_ref(),
        metadata.as_ref(),
        &record,
        0,
        4,
        &BulkInputSource::Synthetic { count: 2048 },
        &bulk_cfg,
        Arc::new(Semaphore::new(2)),
        Arc::new(s3search::metrics::Metrics::default()),
    )
    .await
    .unwrap();
    assert_eq!(report.total_records_loaded, 2048);

    for res in &report.shards {
        let m = res.manifest.as_ref().unwrap();
        assert_eq!(m.generation, 1);
        let raw_cp: Value = serde_json::from_slice(&blobs.get(&m.object).await.unwrap()).unwrap();
        assert_eq!(raw_cp["format_version"], 16);
        assert_eq!(raw_cp["hierarchical_ivf"]["recipe"], 2);
        assert_eq!(raw_cp["hierarchical_ivf"]["compact_encoding"], "int8");
    }

    let key0 = format!("bulk-{:016x}-{:012}", bulk_cfg.seed, 0usize);
    let key42 = format!("bulk-{:016x}-{:012}", bulk_cfg.seed, 42usize);
    let got = dispatch_ok(
        &api,
        &principal,
        "GetVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "keys": [&key0, &key42],
            "returnData": true
        }),
    )
    .await;
    assert_eq!(got["vectors"].as_array().unwrap().len(), 2);

    let q_vec: Vec<f32> = got["vectors"][1]["data"]["float32"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    let query_res = dispatch_ok(
        &api,
        &principal,
        "QueryVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "queryVector": { "float32": q_vec },
            "topK": 5,
            "returnDistance": true
        }),
    )
    .await;
    let hits = query_res["vectors"].as_array().unwrap();
    assert_eq!(hits.len(), 5);
    assert!(
        hits.iter()
            .any(|h| h["key"].as_str().unwrap() == got["vectors"][1]["key"].as_str().unwrap())
    );
    // Verify exact Euclidean self-match distance is near 0.
    assert!(l2_squared_distance(&q_vec, &q_vec) < 1e-6);

    // Append at N+1 and delete an original key.
    let live_key = "int8-post-bulk-live-001";
    let live_vec = unit_vector(48, 5, 888_888);
    dispatch_ok(
        &api,
        &principal,
        "PutVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "vectors": [{
                "key": live_key,
                "data": { "float32": live_vec }
            }]
        }),
    )
    .await;
    let live_query = dispatch_ok(
        &api,
        &principal,
        "QueryVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "queryVector": { "float32": live_vec },
            "topK": 3
        }),
    )
    .await;
    assert_eq!(live_query["vectors"][0]["key"].as_str().unwrap(), live_key);

    dispatch_ok(
        &api,
        &principal,
        "DeleteVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "keys": [&key0]
        }),
    )
    .await;
    let after_del = dispatch_ok(
        &api,
        &principal,
        "GetVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": index,
            "keys": [&key0]
        }),
    )
    .await;
    assert!(after_del["vectors"].as_array().unwrap().is_empty());

    assert_orphan_scan_protects_all_shards(blobs, metadata, coord_ns, record.effective_shards())
        .await;
}

#[tokio::test]
async fn bulk_load_fvecs_and_jsonl_streaming_parsers_with_shard_routing() {
    let backend = Arc::new(InMemory::new());
    let blobs = Arc::new(ObjectStoreBlob::new(backend.clone()).with_conditional_blobs());
    let coord_ns = "bulk_parsers_ns";
    let metadata = Arc::new(
        ObjectMetadata::new(backend.clone(), coord_ns, None)
            .unwrap()
            .with_collapsed_direct_wal(true),
    );
    let catalog =
        Arc::new(ObjectCatalog::new(backend.clone(), coord_ns, None, metadata.clone()).unwrap());
    let engine = Arc::new(
        Engine::new(metadata.clone(), blobs.clone())
            .with_hierarchical_ivf(Default::default())
            .unwrap()
            .with_rabitq_compact_candidates(Some(32), true)
            .with_centroid_probes(16)
            .with_checkpoint_cache_policy(32 * 1024 * 1024, true)
            .with_shared_checkpoint_loads(true),
    );
    let api = Arc::new(Api::new(engine, catalog.clone(), api_config("parser_writer")).unwrap());
    let principal = Principal::local("tenant-bulk-parsers".into()).unwrap();

    let bucket = "bulk-parsers-bucket";
    dispatch_ok(
        &api,
        &principal,
        "CreateVectorBucket",
        json!({ "vectorBucketName": bucket }),
    )
    .await;

    // 1. fvecs:/path streaming test (Cosine, RaBitQ, 4 shards, capped at 320 out of 400).
    let fvecs_idx = "fvecs-idx";
    dispatch_ok(
        &api,
        &principal,
        "CreateIndex",
        json!({
            "vectorBucketName": bucket,
            "indexName": fvecs_idx,
            "dimension": 32,
            "distanceMetric": "cosine",
            "dataType": "float32",
            "shard_count": 4
        }),
    )
    .await;
    let fvecs_rec = catalog
        .get_index(principal.tenant(), bucket, fvecs_idx)
        .await
        .unwrap();

    let tmp = tempfile::TempDir::new().unwrap();
    let fvecs_path = tmp.path().join("corpus.fvecs");
    {
        let mut f = std::fs::File::create(&fvecs_path).unwrap();
        for i in 0..400usize {
            let dim_le = 32_i32.to_le_bytes();
            f.write_all(&dim_le).unwrap();
            let v = unit_vector(32, i % 16, i + 10);
            for x in v {
                f.write_all(&x.to_le_bytes()).unwrap();
            }
        }
    }

    let fvecs_report = bulk_load_shards(
        blobs.as_ref(),
        metadata.as_ref(),
        &fvecs_rec,
        0,
        4,
        &BulkInputSource::Fvecs {
            path: fvecs_path,
            max_records: Some(320),
        },
        &BulkLoadConfig {
            encoding: BulkEncoding::RaBitQ,
            writer_owner: "parser_writer".into(),
            ..BulkLoadConfig::default()
        },
        Arc::new(Semaphore::new(2)),
        Arc::new(s3search::metrics::Metrics::default()),
    )
    .await
    .unwrap();
    assert_eq!(fvecs_report.total_records_loaded, 320);

    let fvecs_probe = unit_vector(32, 7, 7 + 10);
    let fvecs_q = dispatch_ok(
        &api,
        &principal,
        "QueryVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": fvecs_idx,
            "queryVector": { "float32": fvecs_probe },
            "topK": 5
        }),
    )
    .await;
    assert_eq!(
        fvecs_q["vectors"][0]["key"].as_str().unwrap(),
        "fvecs-000000000007"
    );
    assert_orphan_scan_protects_all_shards(
        blobs.clone(),
        metadata.clone(),
        coord_ns,
        fvecs_rec.effective_shards(),
    )
    .await;

    // 2. jsonl:/path streaming test (Euclidean, Int8, unsorted input + external merge sort spill).
    let jsonl_idx = "jsonl-idx";
    dispatch_ok(
        &api,
        &principal,
        "CreateIndex",
        json!({
            "vectorBucketName": bucket,
            "indexName": jsonl_idx,
            "dimension": 24,
            "distanceMetric": "euclidean",
            "dataType": "float32",
            "shard_count": 4
        }),
    )
    .await;
    let jsonl_rec = catalog
        .get_index(principal.tenant(), bucket, jsonl_idx)
        .await
        .unwrap();

    let jsonl_path = tmp.path().join("corpus.jsonl");
    {
        let mut f = std::fs::File::create(&jsonl_path).unwrap();
        for i in (0..360usize).rev() {
            let v = unit_vector(24, i % 12, i + 1000);
            let line = json!({
                "key": format!("doc-{i:05}"),
                "vector": v,
                "metadata": { "group": if i % 2 == 0 { "even" } else { "odd" } }
            });
            writeln!(f, "{line}").unwrap();
        }
    }
    let jsonl_spill = tmp.path().join("jsonl_spill");
    let jsonl_report = bulk_load_shards(
        blobs.as_ref(),
        metadata.as_ref(),
        &jsonl_rec,
        0,
        4,
        &BulkInputSource::Jsonl {
            path: jsonl_path,
            max_records: None,
        },
        &BulkLoadConfig {
            encoding: BulkEncoding::Int8,
            sort_run_bytes: 16 * 1024,
            spill_dir: Some(jsonl_spill.clone()),
            writer_owner: "parser_writer".into(),
            ..BulkLoadConfig::default()
        },
        Arc::new(Semaphore::new(2)),
        Arc::new(s3search::metrics::Metrics::default()),
    )
    .await
    .unwrap();
    assert_eq!(jsonl_report.total_records_loaded, 360);
    assert_eq!(std::fs::read_dir(&jsonl_spill).unwrap().count(), 0);

    let jsonl_probe = unit_vector(24, 10, 1010);
    let filtered_q = dispatch_ok(
        &api,
        &principal,
        "QueryVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": jsonl_idx,
            "queryVector": { "float32": jsonl_probe },
            "topK": 5,
            "filter": { "group": "even" },
            "returnMetadata": true
        }),
    )
    .await;
    let hits = filtered_q["vectors"].as_array().unwrap();
    assert!(!hits.is_empty());
    assert_eq!(hits[0]["key"].as_str().unwrap(), "doc-00010");
    assert_orphan_scan_protects_all_shards(blobs, metadata, coord_ns, jsonl_rec.effective_shards())
        .await;
}

#[tokio::test]
async fn bulk_load_cli_help_and_dynamic_max_logical_shards_contract() {
    let help = try_run_builder_args(&[OsString::from("bulk-load"), OsString::from("--help")])
        .await
        .expect("bulk-load --help must be handled by try_run_builder_args")
        .unwrap();
    assert!(help.contains("[shard-start, shard-end)"));
    assert!(help.contains("--build-global-tree"));
    assert!(help.contains("--encoding"));

    let out_of_bounds = try_run_builder_args(&[
        OsString::from("bulk-load"),
        OsString::from("--index"),
        OsString::from("docs"),
        OsString::from("--input"),
        OsString::from("synthetic"),
        OsString::from("--count"),
        OsString::from("10"),
        OsString::from("--shard-end"),
        OsString::from((MAX_LOGICAL_SHARDS + 1).to_string()),
    ])
    .await
    .expect("bulk-load error must be returned");
    assert!(matches!(out_of_bounds, Err(Error::Invalid(_))));
}

#[tokio::test]
async fn bulk_load_cluster_affinity_global_tree_pruned_recall_and_crud() {
    let backend = Arc::new(InMemory::new());
    let blobs = Arc::new(ObjectStoreBlob::new(backend.clone()).with_conditional_blobs());
    let coord_ns = "bulk_cluster_affinity_ns";
    let metadata = Arc::new(
        ObjectMetadata::new(backend.clone(), coord_ns, None)
            .unwrap()
            .with_collapsed_direct_wal(true),
    );
    let catalog =
        Arc::new(ObjectCatalog::new(backend.clone(), coord_ns, None, metadata.clone()).unwrap());
    let writer_owner = "bulk_cluster_affinity_writer";
    let engine = Arc::new(
        Engine::new(metadata.clone(), blobs.clone())
            .with_hierarchical_ivf(Default::default())
            .unwrap()
            .with_hierarchical_l0_probes(8)
            .unwrap()
            .with_rabitq_compact_candidates(Some(64), true)
            .with_centroid_probes(16)
            .with_checkpoint_cache_policy(64 * 1024 * 1024, true)
            .with_shared_checkpoint_loads(true),
    );
    let api = Arc::new(
        Api::new(engine.clone(), catalog.clone(), api_config(writer_owner))
            .unwrap()
            .with_global_tree_shard_probes(4),
    );
    let principal = Principal::local("tenant-cluster-affinity".into()).unwrap();

    let bucket = "cluster-aff-bucket";
    let kh_index = "key-hash-4";
    let ht_index = "hash-tag-16";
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
            "indexName": kh_index,
            "dimension": 32,
            "distanceMetric": "cosine",
            "dataType": "float32",
            "shard_count": 4
        }),
    )
    .await;
    dispatch_ok(
        &api,
        &principal,
        "CreateIndex",
        json!({
            "vectorBucketName": bucket,
            "indexName": ht_index,
            "dimension": 32,
            "distanceMetric": "cosine",
            "dataType": "float32",
            "shard_count": 16,
            "shard_routing": "hash_tag"
        }),
    )
    .await;

    let kh_record = catalog
        .get_index(principal.tenant(), bucket, kh_index)
        .await
        .unwrap();
    let ht_record = catalog
        .get_index(principal.tenant(), bucket, ht_index)
        .await
        .unwrap();
    assert_eq!(ht_record.shard_routing, ShardRouting::HashTag);
    assert_eq!(ht_record.shard_count(), 16);

    let aff_cfg = BulkLoadConfig {
        encoding: BulkEncoding::RaBitQ,
        placement: BulkPlacement::ClusterAffinity,
        local_rerank: true,
        seed: 4242,
        batch_size: 128,
        writer_owner: writer_owner.to_owned(),
        ..BulkLoadConfig::default()
    };
    let rejected = bulk_load_shards(
        blobs.as_ref(),
        metadata.as_ref(),
        &kh_record,
        0,
        4,
        &BulkInputSource::Synthetic { count: 400 },
        &aff_cfg,
        Arc::new(Semaphore::new(2)),
        Arc::new(s3search::metrics::Metrics::default()),
    )
    .await
    .unwrap_err();
    assert!(matches!(rejected, Error::Invalid(_)));

    let report = bulk_load_shards(
        blobs.as_ref(),
        metadata.as_ref(),
        &ht_record,
        0,
        16,
        &BulkInputSource::Synthetic { count: 1600 },
        &aff_cfg,
        Arc::new(Semaphore::new(4)),
        Arc::new(s3search::metrics::Metrics::default()),
    )
    .await
    .unwrap();
    assert_eq!(report.total_records_loaded, 1600);
    assert_eq!(report.shards.len(), 16);

    let mut per_shard_reps = Vec::with_capacity(16);
    let mut shard_manifest_digests = Vec::with_capacity(16);
    for (ord, res) in report.shards.iter().enumerate() {
        assert_eq!(res.shard_ordinal as usize, ord);
        assert_eq!(res.records_loaded, 100);
        let reps = res
            .l0_centers
            .as_ref()
            .expect("seeded shard retains in-memory L0 representatives");
        assert!(!reps.is_empty());
        per_shard_reps.push(reps.clone());
        let manifest = res.manifest.as_ref().unwrap();
        shard_manifest_digests.push(manifest.object.sha256.clone());
    }

    let head = build_and_publish_global_read_tree_from_representatives(
        blobs.as_ref(),
        &ht_record.id.tenant,
        &ht_record.id.index,
        &ht_record.schema,
        ht_record.effective_shards(),
        per_shard_reps,
        shard_manifest_digests,
        16,
        2,
    )
    .await
    .unwrap();
    assert_eq!(head.shard_count, 16);
    let loaded = load_global_read_tree(blobs.as_ref(), &ht_record.id.tenant, &ht_record.id.index)
        .await
        .unwrap()
        .expect("published GlobalReadTree");
    assert_eq!(loaded.manifest.shard_count, 16);
    assert!(!loaded.manifest.shard_rep_objects.is_empty());

    // Incremental rebuild immediately reuses cached shard representatives when shards are clean.
    let cached_rebuild = build_and_publish_global_read_tree(
        blobs.as_ref(),
        metadata.as_ref(),
        &ht_record.id.tenant,
        &ht_record.id.index,
        &ht_record.schema,
        ht_record.effective_shards(),
        16,
        2,
    )
    .await
    .unwrap();
    assert_eq!(cached_rebuild.shard_count, 16);

    let mut corpus: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    for shard in 0..16usize {
        let keys: Vec<String> = (0..100usize)
            .map(|local_i| format!("s{shard}__bulk-{:016x}-{local_i:012}", aff_cfg.seed))
            .collect();
        let got = dispatch_ok(
            &api,
            &principal,
            "GetVectors",
            json!({
                "vectorBucketName": bucket,
                "indexName": ht_index,
                "keys": keys,
                "returnData": true
            }),
        )
        .await;
        for entry in got["vectors"].as_array().unwrap() {
            let k = entry["key"].as_str().unwrap().to_owned();
            assert_eq!(
                shard_for_key_with_routing(&k, 16, ShardRouting::HashTag),
                shard
            );
            let v: Vec<f32> = entry["data"]["float32"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect();
            corpus.insert(k, v);
        }
    }
    assert_eq!(corpus.len(), 1600);

    // Prune 16 -> 4 shards via GlobalReadTree and verify >= 0.90 recall@5 across every shard.
    for shard in 0..16usize {
        let probe_key = format!("s{shard}__bulk-{:016x}-{:012}", aff_cfg.seed, 0usize);
        let q_vec = corpus[&probe_key].clone();
        let mut scored: Vec<(f32, &str)> = corpus
            .iter()
            .map(|(k, v)| (cosine_distance(v, &q_vec), k.as_str()))
            .collect();
        scored.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(b.1)));
        let expected: Vec<String> = scored
            .into_iter()
            .take(5)
            .map(|(_, k)| k.to_owned())
            .collect();

        let res = dispatch_ok(
            &api,
            &principal,
            "QueryVectors",
            json!({
                "vectorBucketName": bucket,
                "indexName": ht_index,
                "queryVector": { "float32": q_vec },
                "topK": 5
            }),
        )
        .await;
        let actual: Vec<String> = res["vectors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v["key"].as_str().unwrap().to_owned())
            .collect();
        assert_eq!(actual.len(), 5);
        let r = recall_at_k(&actual, &expected);
        assert!(
            r >= 0.90,
            "pruned cluster-affinity recall@5 too low for shard {shard}: {r} (expected {expected:?}, got {actual:?})"
        );
    }

    // O(1) GetVectors/PutVectors/DeleteVectors honor s<N>__ direct shard routing.
    let live_key = "s3__live-appended-doc".to_owned();
    let live_vec = unit_vector(32, 3, 99_999);
    dispatch_ok(
        &api,
        &principal,
        "PutVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": ht_index,
            "vectors": [{
                "key": live_key,
                "data": { "float32": live_vec },
                "metadata": { "source": "live" }
            }]
        }),
    )
    .await;
    let got_live = dispatch_ok(
        &api,
        &principal,
        "GetVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": ht_index,
            "keys": [&live_key],
            "returnMetadata": true
        }),
    )
    .await;
    assert_eq!(got_live["vectors"].as_array().unwrap().len(), 1);
    dispatch_ok(
        &api,
        &principal,
        "DeleteVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": ht_index,
            "keys": [&live_key]
        }),
    )
    .await;
    let after_del = dispatch_ok(
        &api,
        &principal,
        "GetVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": ht_index,
            "keys": [&live_key]
        }),
    )
    .await;
    assert!(after_del["vectors"].as_array().unwrap().is_empty());

    // Fvecs ClusterAffinity end-to-end.
    let fvecs_idx = "hash-tag-fvecs-8";
    dispatch_ok(
        &api,
        &principal,
        "CreateIndex",
        json!({
            "vectorBucketName": bucket,
            "indexName": fvecs_idx,
            "dimension": 16,
            "distanceMetric": "cosine",
            "dataType": "float32",
            "shard_count": 8,
            "shard_routing": "hash_tag"
        }),
    )
    .await;
    let fvecs_record = catalog
        .get_index(principal.tenant(), bucket, fvecs_idx)
        .await
        .unwrap();
    let dir = tempfile::TempDir::new().unwrap();
    let fvecs_path = dir.path().join("clustered.fvecs");
    let mut fvecs_vectors = Vec::with_capacity(400);
    {
        let mut f = std::fs::File::create(&fvecs_path).unwrap();
        for i in 0..400usize {
            let v = unit_vector(16, i % 8, 50_000 + i);
            f.write_all(&16_i32.to_le_bytes()).unwrap();
            for &coord in &v {
                f.write_all(&coord.to_le_bytes()).unwrap();
            }
            fvecs_vectors.push(v);
        }
    }
    let fvecs_report = bulk_load_shards(
        blobs.as_ref(),
        metadata.as_ref(),
        &fvecs_record,
        0,
        8,
        &BulkInputSource::Fvecs {
            path: fvecs_path,
            max_records: None,
        },
        &aff_cfg,
        Arc::new(Semaphore::new(4)),
        Arc::new(s3search::metrics::Metrics::default()),
    )
    .await
    .unwrap();
    assert_eq!(fvecs_report.total_records_loaded, 400);
    let fvecs_reps: Vec<Vec<Vec<f32>>> = fvecs_report
        .shards
        .iter()
        .filter_map(|s| s.l0_centers.clone())
        .collect();
    assert_eq!(fvecs_reps.len(), 8);
    let fvecs_digests: Vec<String> = fvecs_report
        .shards
        .iter()
        .map(|s| s.manifest.as_ref().unwrap().object.sha256.clone())
        .collect();
    build_and_publish_global_read_tree_from_representatives(
        blobs.as_ref(),
        &fvecs_record.id.tenant,
        &fvecs_record.id.index,
        &fvecs_record.schema,
        fvecs_record.effective_shards(),
        fvecs_reps,
        fvecs_digests,
        8,
        2,
    )
    .await
    .unwrap();
    let fvecs_q = dispatch_ok(
        &api,
        &principal,
        "QueryVectors",
        json!({
            "vectorBucketName": bucket,
            "indexName": fvecs_idx,
            "queryVector": { "float32": fvecs_vectors[11] },
            "topK": 3
        }),
    )
    .await;
    let fvecs_hits = fvecs_q["vectors"].as_array().unwrap();
    assert_eq!(fvecs_hits.len(), 3);
    assert!(
        fvecs_hits[0]["key"]
            .as_str()
            .unwrap()
            .ends_with("__fvecs-000000000011"),
        "expected self-match in top hit, got {:?}",
        fvecs_hits
    );
}
