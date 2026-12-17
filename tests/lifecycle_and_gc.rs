#[path = "support/read_gate.rs"]
#[allow(dead_code)]
mod read_gate;

#[path = "lifecycle_and_gc/garbage_collection.rs"]
mod garbage_collection;
#[path = "lifecycle_and_gc/lifecycle.rs"]
mod lifecycle;
#[path = "lifecycle_and_gc/lifecycle_contracts.rs"]
mod lifecycle_contracts;
#[path = "lifecycle_and_gc/lifecycle_metadata.rs"]
mod lifecycle_metadata;
#[path = "lifecycle_and_gc/resource_engine.rs"]
mod resource_engine;
#[path = "lifecycle_and_gc/resource_lifecycle.rs"]
mod resource_lifecycle;
#[path = "lifecycle_and_gc/resource_metadata.rs"]
mod resource_metadata;

mod wave33_wave34_retention_and_coexistence {
    use bytes::Bytes;
    use futures::TryStreamExt;
    use object_store::{ObjectStore, ObjectStoreExt, memory::InMemory, path::Path};
    use s3search::{
        Error, Result,
        api::{Api, ApiConfig},
        catalog::{Catalog, ObjectCatalog},
        engine::{Engine, Principal},
        metadata::{Metadata, object::ObjectMetadata},
        model::{
            Document, FORMAT_VERSION, IndexId, IndexSchema, MAX_MANIFEST_GENERATIONS, Metric,
            Mutation, PinKind,
        },
        object_runtime::OrphanScanner,
        storage::{BlobStore, ORPHAN_GRACE_MS, ObjectStoreBlob},
    };
    use s3v_format::{
        MAX_LOGICAL_SHARDS, ShardRouting, layout::slot_key, shard_for_key,
        shard_for_key_with_routing,
    };
    use serde_json::{Value, json};
    use std::{
        collections::BTreeSet,
        sync::{
            Arc,
            atomic::{AtomicU64, Ordering},
        },
        time::Duration,
    };

    struct TestClock {
        base_ms: AtomicU64,
        started: tokio::time::Instant,
    }

    impl TestClock {
        fn new(base_ms: u64) -> Self {
            Self {
                base_ms: AtomicU64::new(base_ms),
                started: tokio::time::Instant::now(),
            }
        }
    }

    impl s3search::metadata::Clock for TestClock {
        fn now_ms(&self) -> Result<u64> {
            let elapsed = u64::try_from(
                tokio::time::Instant::now()
                    .duration_since(self.started)
                    .as_millis(),
            )
            .map_err(|_| Error::Capacity("test clock duration".into()))?;
            self.base_ms
                .load(Ordering::SeqCst)
                .checked_add(elapsed)
                .ok_or_else(|| Error::Capacity("test clock duration".into()))
        }
    }

    impl s3v_commit::Clock for TestClock {
        fn now_ms(&self) -> s3v_commit::Result<u64> {
            s3search::metadata::Clock::now_ms(self)
                .map_err(|error| s3v_commit::CommitError::Inspection(Box::new(error)))
        }
    }

    fn doc_put(key: &str, x: f32) -> Mutation {
        Mutation::Upsert {
            document: Document {
                key: key.into(),
                text: Some(format!("doc {key}")),
                vector: vec![x, 1.0 - x],
                metadata: Default::default(),
            },
        }
    }

    #[tokio::test(start_paused = true)]
    async fn deliberate_retirement_hold_enforces_256_generation_cap_and_recovers_on_sweep() {
        assert_eq!(MAX_MANIFEST_GENERATIONS, 256);
        assert_eq!(s3v_commit::MAX_PENDING_RETIREMENT_TICKETS, 256);

        let backend = Arc::new(InMemory::new());
        let blobs = Arc::new(ObjectStoreBlob::new(backend.clone()).with_conditional_blobs());
        let clock = Arc::new(TestClock::new(1_000));
        let namespace = "wave34_hold_256_boundary";
        let metadata = Arc::new(
            ObjectMetadata::new(backend.clone(), namespace, None)
                .unwrap()
                .with_clock(clock.clone())
                .with_checkpoint_retention_store(blobs.clone())
                .with_retirement_pages(true),
        );
        let engine = Engine::new(metadata.clone(), blobs.clone()).with_wal_ticket_priority(true);

        let id = IndexId {
            tenant: "synthetic".into(),
            index: "hold-256-cap".into(),
        };
        let principal = Principal::local(id.tenant.clone()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Euclidean,
        };

        engine.create_index(&principal, &id, &schema).await.unwrap();
        let writer = engine
            .claim_writer(&principal, &id, "hold-writer")
            .await
            .unwrap();

        let mut expected_keys = Vec::new();
        for idx in 0..4 {
            let key = format!("k-init-{idx:03}");
            expected_keys.push(key.clone());
            engine
                .apply(
                    &principal,
                    &id,
                    &writer,
                    &format!("req-init-{idx:03}"),
                    vec![doc_put(&key, idx as f32 * 0.1)],
                )
                .await
                .unwrap();
        }
        let gen1 = engine
            .checkpoint(&principal, &id, &writer, 0)
            .await
            .unwrap();
        assert_eq!(gen1.generation, 1);

        // Stage aged-eligible abandoned WAL + checkpoint objects to prove orphan sweeps
        // also fail closed while the hold is active and reclaim cleanly only after release.
        let orphan_wal_key = slot_key(&id, 999).unwrap();
        let orphan_wal_ref = blobs
            .put(&orphan_wal_key, Bytes::from_static(b"abandoned-wal-slot"))
            .await
            .unwrap();
        let orphan_cp_key = format!(
            "v1/tenants/{}/indexes/{}/checkpoints/{}/packed-records/0",
            id.tenant,
            id.index,
            uuid::Uuid::new_v4()
        );
        let orphan_cp_ref = blobs
            .put(&orphan_cp_key, Bytes::from_static(b"abandoned-cp-page"))
            .await
            .unwrap();
        let orphan_meta = backend
            .head(&Path::from(orphan_cp_key.as_str()))
            .await
            .unwrap();
        let aged_now_ms = u64::try_from(orphan_meta.last_modified.timestamp_millis())
            .unwrap()
            .saturating_add(ORPHAN_GRACE_MS + 60_000);
        let scanner = OrphanScanner::new(blobs.clone(), metadata.clone(), namespace).unwrap();

        // Establish a deliberate recovery hold and a checkpoint snapshot pin on generation 1.
        let hold_point = uuid::Uuid::new_v4().to_string();
        metadata
            .capture_recovery_hold(&id, &hold_point)
            .await
            .unwrap();
        let pin = engine
            .pin_snapshot(
                &principal,
                &id,
                &uuid::Uuid::new_v4().to_string(),
                PinKind::Checkpoint,
                Duration::from_secs(300),
            )
            .await
            .unwrap();

        for generation in 2..=MAX_MANIFEST_GENERATIONS {
            if generation % 4 == 0 {
                let key = format!("k-gen-{generation:03}");
                expected_keys.push(key.clone());
                engine
                    .apply(
                        &principal,
                        &id,
                        &writer,
                        &format!("req-gen-{generation:03}"),
                        vec![doc_put(&key, (generation % 10) as f32 * 0.05)],
                    )
                    .await
                    .unwrap();
            }
            let published = engine
                .checkpoint(&principal, &id, &writer, generation - 1)
                .await
                .unwrap();
            assert_eq!(published.generation, generation);

            if matches!(generation, 2 | 64 | 128 | 255 | 256) {
                let view = metadata.lifecycle_view(&id).await.unwrap();
                assert_eq!(view.retained_manifests.len(), generation as usize);
                assert_eq!(view.retained_manifests.first().unwrap().generation, 1);
                assert_eq!(
                    view.retained_manifests.last().unwrap().generation,
                    generation
                );
                assert!(view.pending_tickets.is_empty());

                // Active recovery hold must block manifest retirement, compaction, maintenance, and orphan sweeps.
                if generation >= 64 {
                    assert!(matches!(
                        engine
                            .retire_manifests(
                                &principal,
                                &id,
                                &uuid::Uuid::new_v4().to_string(),
                                &[2]
                            )
                            .await,
                        Err(Error::RecoveryProtected)
                    ));
                }
                assert!(matches!(
                    engine
                        .compact(&principal, &id, &uuid::Uuid::new_v4().to_string())
                        .await,
                    Err(Error::RecoveryProtected)
                ));
                assert!(matches!(
                    engine.maintenance_cycle(&principal, &id).await,
                    Err(Error::RecoveryProtected)
                ));
                assert!(matches!(
                    scanner.scan_index(&id, aged_now_ms).await,
                    Err(Error::RecoveryProtected)
                ));
                assert!(blobs.get(&orphan_wal_ref).await.is_ok());
                assert!(blobs.get(&orphan_cp_ref).await.is_ok());
            }
        }

        // Write one more document at the 256-generation boundary and confirm advancing to
        // generation 257 fails closed while preserving committed state and live reads.
        expected_keys.push("k-at-cap".into());
        let at_cap_ack = engine
            .apply(
                &principal,
                &id,
                &writer,
                "req-at-cap",
                vec![doc_put("k-at-cap", 0.42)],
            )
            .await
            .unwrap();

        let keys_before_cap: BTreeSet<String> = backend
            .list(None)
            .map_ok(|meta| meta.location.to_string())
            .try_collect()
            .await
            .unwrap();

        let direct_cap_err = engine
            .checkpoint(&principal, &id, &writer, MAX_MANIFEST_GENERATIONS)
            .await
            .unwrap_err();
        assert!(
            matches!(direct_cap_err, Error::Capacity(ref msg) if msg == "retained manifest generations"),
            "expected retained-generation capacity error on checkpoint 257, got {direct_cap_err:?}"
        );
        let worker_cap_err = match engine.worker_cycle(&principal, &id, "worker").await {
            Ok(_) => panic!("expected worker_cycle to fail closed at 256-generation cap"),
            Err(err) => err,
        };
        assert!(
            matches!(worker_cap_err, Error::Capacity(ref msg) if msg == "retained manifest generations"),
            "expected retained-generation capacity error on worker_cycle at cap 256, got {worker_cap_err:?}"
        );

        let keys_after_cap: BTreeSet<String> = backend
            .list(None)
            .map_ok(|meta| meta.location.to_string())
            .try_collect()
            .await
            .unwrap();
        let cp_prefix = format!("v1/tenants/{}/indexes/{}/checkpoints/", id.tenant, id.index);
        let abandoned_cap_keys: Vec<String> = keys_after_cap
            .difference(&keys_before_cap)
            .filter(|key| key.starts_with(&cp_prefix))
            .cloned()
            .collect();
        assert!(
            !abandoned_cap_keys.is_empty(),
            "expected cap-rejected generation-257 attempts to leave abandoned checkpoint artifacts"
        );
        let mut sweep_now_ms = aged_now_ms;
        for key in &abandoned_cap_keys {
            let meta = backend.head(&Path::from(key.as_str())).await.unwrap();
            let candidate_ms = u64::try_from(meta.last_modified.timestamp_millis())
                .unwrap()
                .saturating_add(ORPHAN_GRACE_MS + 60_000);
            sweep_now_ms = sweep_now_ms.max(candidate_ms);
        }
        assert!(matches!(
            scanner.scan_index(&id, sweep_now_ms).await,
            Err(Error::RecoveryProtected)
        ));
        assert!(blobs.get(&orphan_wal_ref).await.is_ok());
        assert!(blobs.get(&orphan_cp_ref).await.is_ok());
        for key in &abandoned_cap_keys {
            assert!(
                backend.get(&Path::from(key.as_str())).await.is_ok(),
                "abandoned cap artifact {key} must remain protected while recovery hold is active"
            );
        }

        let at_cap_view = metadata.lifecycle_view(&id).await.unwrap();
        assert_eq!(
            at_cap_view.retained_manifests.len(),
            MAX_MANIFEST_GENERATIONS as usize
        );
        assert_eq!(
            at_cap_view.current.manifest.as_ref().unwrap().generation,
            MAX_MANIFEST_GENERATIONS
        );
        assert_eq!(at_cap_view.current.cursor, at_cap_ack.last_sequence);
        assert!(
            metadata
                .validate_recovery_hold(&id, &hold_point)
                .await
                .is_ok()
        );

        let live_read_at_cap = engine.read(&principal, &id).await.unwrap();
        assert_eq!(live_read_at_cap.records.len(), expected_keys.len());
        for key in &expected_keys {
            assert!(
                live_read_at_cap.records.contains_key(key),
                "missing committed key {key} while blocked at 256-generation cap"
            );
        }

        // Release the recovery hold while keeping the generation-1 snapshot pin intact:
        // maintenance must drain generations 2..=255 while keeping pinned generation 1 + current 256.
        metadata
            .release_recovery_hold(&id, &hold_point)
            .await
            .unwrap();
        assert!(matches!(
            metadata.validate_recovery_hold(&id, &hold_point).await,
            Err(Error::LeaseExpired)
        ));

        for _ in 0..96 {
            engine.maintenance_cycle(&principal, &id).await.unwrap();
            let view = metadata.lifecycle_view(&id).await.unwrap();
            let plan = engine.gc_plan(&principal, &id).await.unwrap();
            if plan.retireable_generations.is_empty() && view.pending_tickets.is_empty() {
                break;
            }
        }
        let pinned_view = metadata.lifecycle_view(&id).await.unwrap();
        let pinned_gens: Vec<u64> = pinned_view
            .retained_manifests
            .iter()
            .map(|m| m.generation)
            .collect();
        assert_eq!(pinned_gens, vec![1, MAX_MANIFEST_GENERATIONS]);
        assert!(pinned_view.pending_tickets.is_empty());

        // Release the snapshot pin on generation 1 and finish maintenance + orphan sweep.
        engine
            .release_pin(&principal, &id, &pin.token)
            .await
            .unwrap();
        for _ in 0..16 {
            engine.maintenance_cycle(&principal, &id).await.unwrap();
            let view = metadata.lifecycle_view(&id).await.unwrap();
            let plan = engine.gc_plan(&principal, &id).await.unwrap();
            if plan.retireable_generations.is_empty()
                && view.pending_tickets.is_empty()
                && view.current.wal_floor == view.current.manifest.as_ref().unwrap().indexed_through
            {
                break;
            }
        }
        let drained_view = metadata.lifecycle_view(&id).await.unwrap();
        assert_eq!(drained_view.retained_manifests.len(), 1);
        assert_eq!(
            drained_view.retained_manifests[0].generation,
            MAX_MANIFEST_GENERATIONS
        );
        assert!(drained_view.pending_tickets.is_empty());
        assert_eq!(drained_view.current.wal.len(), 1);
        assert_eq!(drained_view.current.wal[0].token, at_cap_ack);
        assert_eq!(
            drained_view.current.wal_floor,
            drained_view
                .current
                .manifest
                .as_ref()
                .unwrap()
                .indexed_through
        );

        let sweep = scanner.scan_index(&id, sweep_now_ms).await.unwrap();
        assert!(!sweep.truncated);
        assert!(
            sweep.deleted >= 2 + abandoned_cap_keys.len(),
            "expected staged orphans and {} cap-abandoned checkpoint artifacts to be swept, deleted={}",
            abandoned_cap_keys.len(),
            sweep.deleted
        );
        assert!(matches!(
            backend.get(&Path::from(orphan_wal_key.as_str())).await,
            Err(object_store::Error::NotFound { .. })
        ));
        assert!(matches!(
            backend.get(&Path::from(orphan_cp_key.as_str())).await,
            Err(object_store::Error::NotFound { .. })
        ));
        assert!(blobs.get(&orphan_wal_ref).await.is_err());
        assert!(blobs.get(&orphan_cp_ref).await.is_err());
        let keys_after_sweep: BTreeSet<String> = backend
            .list(None)
            .map_ok(|meta| meta.location.to_string())
            .try_collect()
            .await
            .unwrap();
        assert!(!keys_after_sweep.contains(&orphan_wal_key));
        assert!(!keys_after_sweep.contains(&orphan_cp_key));
        for key in &abandoned_cap_keys {
            assert!(
                matches!(
                    backend.get(&Path::from(key.as_str())).await,
                    Err(object_store::Error::NotFound { .. })
                ),
                "abandoned cap artifact {key} should return NotFound after sweep"
            );
            assert!(
                !keys_after_sweep.contains(key),
                "abandoned cap artifact {key} should be absent from store listing after sweep"
            );
        }
        let resweep = scanner.scan_index(&id, sweep_now_ms).await.unwrap();
        assert!(!resweep.truncated);
        assert_eq!(resweep.deleted, 0);

        // Verify subsequent writes, checkpoints, and compactions succeed and all reads stay intact.
        expected_keys.push("k-post-recovery".into());
        let post_ack = engine
            .apply(
                &principal,
                &id,
                &writer,
                "req-post-recovery",
                vec![doc_put("k-post-recovery", 0.77)],
            )
            .await
            .unwrap();
        let tick = engine
            .worker_cycle(&principal, &id, "worker")
            .await
            .unwrap();
        let gen257 = tick
            .manifest
            .expect("worker_cycle must publish generation 257");
        assert_eq!(gen257.generation, MAX_MANIFEST_GENERATIONS + 1);
        assert_eq!(gen257.indexed_through, post_ack.last_sequence);

        for _ in 0..8 {
            engine.maintenance_cycle(&principal, &id).await.unwrap();
            let view = metadata.lifecycle_view(&id).await.unwrap();
            if view.retained_manifests.len() == 1
                && view.pending_tickets.is_empty()
                && view.current.wal.is_empty()
            {
                break;
            }
        }
        let final_view = metadata.lifecycle_view(&id).await.unwrap();
        assert_eq!(final_view.retained_manifests.len(), 1);
        assert_eq!(
            final_view.retained_manifests[0].generation,
            MAX_MANIFEST_GENERATIONS + 1
        );
        assert!(final_view.pending_tickets.is_empty());
        assert!(final_view.current.wal.is_empty());

        let final_read = engine.read(&principal, &id).await.unwrap();
        assert_eq!(final_read.records.len(), expected_keys.len());
        for key in &expected_keys {
            assert!(
                final_read.records.contains_key(key),
                "missing committed key {key} after full recovery"
            );
        }
        assert_eq!(
            final_read.records["k-at-cap"].sequence,
            at_cap_ack.last_sequence
        );
        assert_eq!(
            final_read.records["k-post-recovery"].sequence,
            post_ack.last_sequence
        );
    }

    async fn dispatch_ok(api: &Api, principal: &Principal, op: &str, input: Value) -> Value {
        let resp = api
            .dispatch(principal, op, &serde_json::to_vec(&input).unwrap())
            .await;
        assert_eq!(
            resp.status, 200,
            "{op} failed ({}): {}",
            resp.status, resp.body
        );
        resp.body
    }

    fn api_config() -> ApiConfig {
        ApiConfig {
            region: "us-west-2".into(),
            account_id: "123456789012".into(),
            writer_owner: "mixed_shard_writer".into(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn assert_1024_key_payload(
        engine: &Engine,
        principal: &Principal,
        record: &s3search::catalog::IndexRecord,
        vectors: &[Value],
        ord: usize,
        key: &str,
        expected_vec: &[f32],
        expected_phase: &str,
    ) {
        let entry = vectors
            .iter()
            .find(|v| v["key"].as_str() == Some(key))
            .unwrap_or_else(|| panic!("missing key {key} in GetVectors response"));
        assert_eq!(
            entry["metadata"],
            json!({ "ord": ord as i64, "phase": expected_phase })
        );
        let vec_vals: Vec<f32> = entry["data"]["float32"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        assert_eq!(vec_vals, expected_vec);

        let shard_snap = engine
            .read(principal, &record.effective_shards()[ord])
            .await
            .unwrap();
        let doc_record = shard_snap
            .records
            .get(key)
            .unwrap_or_else(|| panic!("missing key {key} on physical shard {ord}"));
        assert_eq!(
            doc_record.document.metadata.get("ord"),
            Some(&json!(ord as i64))
        );
        assert_eq!(
            doc_record.document.metadata.get("phase"),
            Some(&json!(expected_phase))
        );
        assert_eq!(doc_record.document.vector, expected_vec);
        if ord > 0 {
            let prev_snap = engine
                .read(principal, &record.effective_shards()[ord - 1])
                .await
                .unwrap();
            assert!(!prev_snap.records.contains_key(key));
        }
    }

    #[tokio::test]
    async fn mixed_16_and_1024_shard_indexes_coexist_with_preserved_routing_and_reads() {
        assert_eq!(MAX_LOGICAL_SHARDS, 4096);

        let backend = Arc::new(InMemory::new());
        let namespace = "wave33_mixed_16_1024";
        let metadata = Arc::new(ObjectMetadata::new(backend.clone(), namespace, None).unwrap());
        let catalog = Arc::new(
            ObjectCatalog::new(backend.clone(), namespace, None, metadata.clone()).unwrap(),
        );
        let store = Arc::new(ObjectStoreBlob::new(backend.clone()).with_conditional_blobs());
        let engine = Arc::new(Engine::new(metadata.clone(), store.clone()));
        let api = Arc::new(
            Api::new(engine.clone(), catalog.clone(), api_config())
                .unwrap()
                .with_global_tree_shard_probes(16),
        );

        let principal = Principal::local("tenant-mixed-shards".into()).unwrap();
        let bucket = "coexistence-bkt";
        dispatch_ok(
            &api,
            &principal,
            "CreateVectorBucket",
            json!({ "vectorBucketName": bucket }),
        )
        .await;

        // 1. Create existing 16-shard indexes (KeyHash and HashTag) and seed keys across both.
        let idx16_kh = "idx-16-keyhash";
        let idx16_ht = "idx-16-hashtag";
        for (name, routing) in [(idx16_kh, "key_hash"), (idx16_ht, "hash_tag")] {
            dispatch_ok(
                &api,
                &principal,
                "CreateIndex",
                json!({
                    "vectorBucketName": bucket,
                    "indexName": name,
                    "dimension": 4,
                    "distanceMetric": "cosine",
                    "dataType": "float32",
                    "shard_count": 16,
                    "shard_routing": routing,
                }),
            )
            .await;
        }

        let rec16_kh_before = catalog
            .get_index(principal.tenant(), bucket, idx16_kh)
            .await
            .unwrap();
        let rec16_ht_before = catalog
            .get_index(principal.tenant(), bucket, idx16_ht)
            .await
            .unwrap();
        assert_eq!(rec16_kh_before.shard_count(), 16);
        assert_eq!(rec16_kh_before.shard_routing, ShardRouting::KeyHash);
        assert_eq!(rec16_ht_before.shard_count(), 16);
        assert_eq!(rec16_ht_before.shard_routing, ShardRouting::HashTag);

        let kh_keys: Vec<String> = (0..32).map(|i| format!("kh16-doc-{i:03}")).collect();
        let kh_vecs: Vec<Value> = kh_keys
            .iter()
            .enumerate()
            .map(|(i, k)| {
                json!({
                    "key": k,
                    "data": { "float32": [1.0, (i as f32) * 0.01, 0.25, 0.0] },
                    "metadata": { "index": "16-kh", "ord": shard_for_key(k, 16) as i64 }
                })
            })
            .collect();
        dispatch_ok(
            &api,
            &principal,
            "PutVectors",
            json!({ "vectorBucketName": bucket, "indexName": idx16_kh, "vectors": kh_vecs }),
        )
        .await;

        let ht_keys = vec![
            "s0__ht16-zero".to_owned(),
            "s15__ht16-fifteen".to_owned(),
            "ht_alpha__ht16-tagged-a".to_owned(),
            "ht_alpha__ht16-tagged-b".to_owned(),
            "plain-fallback-16".to_owned(),
        ];
        let ht_vecs: Vec<Value> = ht_keys
            .iter()
            .enumerate()
            .map(|(i, k)| {
                json!({
                    "key": k,
                    "data": { "float32": [0.0, 1.0, (i as f32) * 0.02, 0.1] },
                    "metadata": {
                        "index": "16-ht",
                        "ord": shard_for_key_with_routing(k, 16, ShardRouting::HashTag) as i64
                    }
                })
            })
            .collect();
        dispatch_ok(
            &api,
            &principal,
            "PutVectors",
            json!({ "vectorBucketName": bucket, "indexName": idx16_ht, "vectors": ht_vecs }),
        )
        .await;
        assert_eq!(
            shard_for_key_with_routing(&ht_keys[2], 16, ShardRouting::HashTag),
            shard_for_key("alpha", 16)
        );
        assert_eq!(
            shard_for_key_with_routing(&ht_keys[3], 16, ShardRouting::HashTag),
            shard_for_key("alpha", 16)
        );

        let kh_get_before = dispatch_ok(
            &api,
            &principal,
            "GetVectors",
            json!({
                "vectorBucketName": bucket,
                "indexName": idx16_kh,
                "keys": kh_keys,
                "returnData": true,
                "returnMetadata": true,
            }),
        )
        .await;
        let ht_get_before = dispatch_ok(
            &api,
            &principal,
            "GetVectors",
            json!({
                "vectorBucketName": bucket,
                "indexName": idx16_ht,
                "keys": ht_keys,
                "returnData": true,
                "returnMetadata": true,
            }),
        )
        .await;
        assert_eq!(kh_get_before["vectors"].as_array().unwrap().len(), 32);
        assert_eq!(ht_get_before["vectors"].as_array().unwrap().len(), 5);

        // 2. Create a 1,024-shard index in the exact same catalog/runtime/bucket.
        let idx1024 = "idx-1024-max";
        dispatch_ok(
            &api,
            &principal,
            "CreateIndex",
            json!({
                "vectorBucketName": bucket,
                "indexName": idx1024,
                "dimension": 4,
                "distanceMetric": "cosine",
                "dataType": "float32",
                "shard_count": MAX_LOGICAL_SHARDS,
                "shard_routing": "hash_tag",
            }),
        )
        .await;
        let rec1024 = catalog
            .get_index(principal.tenant(), bucket, idx1024)
            .await
            .unwrap();
        assert_eq!(rec1024.shard_count(), MAX_LOGICAL_SHARDS);
        assert_eq!(rec1024.effective_shards().len(), MAX_LOGICAL_SHARDS);

        let boundary_ordinals = [0usize, 511, 512, 1023, 4095];
        let mut boundary_keys = Vec::new();
        for &ord in &boundary_ordinals {
            let key = format!("s{ord}__boundary-doc");
            assert_eq!(
                shard_for_key_with_routing(&key, MAX_LOGICAL_SHARDS, ShardRouting::HashTag),
                ord
            );
            boundary_keys.push((ord, key));
        }
        let tagged_1024_key = "ht_beta__coexist-tag".to_owned();
        let tagged_1024_ord =
            shard_for_key_with_routing(&tagged_1024_key, MAX_LOGICAL_SHARDS, ShardRouting::HashTag);
        assert_eq!(tagged_1024_ord, shard_for_key("beta", MAX_LOGICAL_SHARDS));

        let mut vecs_1024: Vec<Value> = boundary_keys
            .iter()
            .map(|(ord, k)| {
                json!({
                    "key": k,
                    "data": { "float32": [0.25, 0.5, (*ord as f32) / 1024.0, 1.0] },
                    "metadata": { "ord": *ord as i64, "phase": "seed" }
                })
            })
            .collect();
        vecs_1024.push(json!({
            "key": tagged_1024_key,
            "data": { "float32": [0.9, 0.1, 0.0, 0.2] },
            "metadata": { "ord": tagged_1024_ord as i64, "phase": "seed" }
        }));
        dispatch_ok(
            &api,
            &principal,
            "PutVectors",
            json!({ "vectorBucketName": bucket, "indexName": idx1024, "vectors": vecs_1024 }),
        )
        .await;

        // Verify exact physical shard placement on the 1,024-shard index for boundary ordinals.
        for (ord, key) in &boundary_keys {
            let shard_snap = engine
                .read(&principal, &rec1024.effective_shards()[*ord])
                .await
                .unwrap();
            assert!(
                shard_snap.records.contains_key(key),
                "expected boundary key {key} on shard ordinal {ord}"
            );
            if *ord > 0 {
                let prev_snap = engine
                    .read(&principal, &rec1024.effective_shards()[*ord - 1])
                    .await
                    .unwrap();
                assert!(!prev_snap.records.contains_key(key));
            }
        }
        let tagged_shard_snap = engine
            .read(&principal, &rec1024.effective_shards()[tagged_1024_ord])
            .await
            .unwrap();
        assert!(tagged_shard_snap.records.contains_key(&tagged_1024_key));

        // Update boundary ordinals on idx_1024 and verify GetVectors reflects the updates.
        let update_1024: Vec<Value> = boundary_keys
            .iter()
            .map(|(ord, k)| {
                json!({
                    "key": k,
                    "data": { "float32": [0.75, 0.25, (*ord as f32) / 1024.0, 0.5] },
                    "metadata": { "ord": *ord as i64, "phase": "updated" }
                })
            })
            .collect();
        dispatch_ok(
            &api,
            &principal,
            "PutVectors",
            json!({ "vectorBucketName": bucket, "indexName": idx1024, "vectors": update_1024 }),
        )
        .await;

        let mut all_1024_keys: Vec<String> = boundary_keys.iter().map(|(_, k)| k.clone()).collect();
        all_1024_keys.push(tagged_1024_key.clone());
        let got_1024 = dispatch_ok(
            &api,
            &principal,
            "GetVectors",
            json!({
                "vectorBucketName": bucket,
                "indexName": idx1024,
                "keys": all_1024_keys,
                "returnData": true,
                "returnMetadata": true,
            }),
        )
        .await;
        assert_eq!(
            got_1024["vectors"].as_array().unwrap().len(),
            all_1024_keys.len()
        );
        for vec_entry in got_1024["vectors"].as_array().unwrap() {
            let key = vec_entry["key"].as_str().unwrap();
            if key != tagged_1024_key {
                assert_eq!(vec_entry["metadata"]["phase"], "updated");
            }
        }

        // 3. Reopen runtime/catalog on the same backend and prove the 16-shard indexes
        // retain exact shard mappings, key lookup parity, and untouched reads alongside 1,024 shards.
        let reopened_meta =
            Arc::new(ObjectMetadata::new(backend.clone(), namespace, None).unwrap());
        let reopened_cat = Arc::new(
            ObjectCatalog::new(backend.clone(), namespace, None, reopened_meta.clone()).unwrap(),
        );
        let reopened_store = Arc::new(ObjectStoreBlob::new(backend).with_conditional_blobs());
        let reopened_engine = Arc::new(Engine::new(reopened_meta, reopened_store));
        let reopened_api = Arc::new(
            Api::new(reopened_engine.clone(), reopened_cat.clone(), api_config())
                .unwrap()
                .with_global_tree_shard_probes(16),
        );

        let rec16_kh_after = reopened_cat
            .get_index(principal.tenant(), bucket, idx16_kh)
            .await
            .unwrap();
        let rec16_ht_after = reopened_cat
            .get_index(principal.tenant(), bucket, idx16_ht)
            .await
            .unwrap();
        let rec1024_after = reopened_cat
            .get_index(principal.tenant(), bucket, idx1024)
            .await
            .unwrap();
        assert_eq!(rec16_kh_after.shard_ids, rec16_kh_before.shard_ids);
        assert_eq!(rec16_kh_after.shard_count(), 16);
        assert_eq!(rec16_kh_after.shard_routing, ShardRouting::KeyHash);
        assert_eq!(rec16_ht_after.shard_ids, rec16_ht_before.shard_ids);
        assert_eq!(rec16_ht_after.shard_count(), 16);
        assert_eq!(rec16_ht_after.shard_routing, ShardRouting::HashTag);
        assert_eq!(rec1024_after.shard_count(), MAX_LOGICAL_SHARDS);
        assert_eq!(rec1024_after.shard_routing, ShardRouting::HashTag);
        assert_eq!(rec1024_after.effective_shards(), rec1024.effective_shards());
        assert_eq!(rec1024_after.shard_ids, rec1024.shard_ids);

        // Verify post-reopen GetVectors and physical per-shard payloads for idx_1024.
        let got_1024_after = dispatch_ok(
            &reopened_api,
            &principal,
            "GetVectors",
            json!({
                "vectorBucketName": bucket,
                "indexName": idx1024,
                "keys": all_1024_keys,
                "returnData": true,
                "returnMetadata": true,
            }),
        )
        .await;
        assert_eq!(got_1024_after, got_1024);
        let got_1024_vectors = got_1024_after["vectors"].as_array().unwrap();
        assert_eq!(got_1024_vectors.len(), all_1024_keys.len());
        for (ord, key) in &boundary_keys {
            let expected_vec = [0.75, 0.25, (*ord as f32) / 1024.0, 0.5];
            assert_1024_key_payload(
                &reopened_engine,
                &principal,
                &rec1024_after,
                got_1024_vectors,
                *ord,
                key,
                &expected_vec,
                "updated",
            )
            .await;
        }
        let tagged_expected_vec = [0.9, 0.1, 0.0, 0.2];
        assert_1024_key_payload(
            &reopened_engine,
            &principal,
            &rec1024_after,
            got_1024_vectors,
            tagged_1024_ord,
            &tagged_1024_key,
            &tagged_expected_vec,
            "seed",
        )
        .await;

        // Perform a fresh post-reopen PutVectors update and insert across boundary ordinals on idx_1024.
        let mut post_insert_keys = Vec::new();
        let mut post_vecs_1024 = Vec::new();
        for (ord, existing_key) in &boundary_keys {
            let updated_vec = [0.5, 0.5, (*ord as f32) / 1024.0, 0.75];
            post_vecs_1024.push(json!({
                "key": existing_key,
                "data": { "float32": updated_vec },
                "metadata": { "ord": *ord as i64, "phase": "post_reopen_updated" }
            }));
            let insert_key = format!("s{ord}__post-reopen-insert");
            assert_eq!(
                shard_for_key_with_routing(&insert_key, MAX_LOGICAL_SHARDS, ShardRouting::HashTag),
                *ord
            );
            let insert_vec = [0.25, 0.75, (*ord as f32) / 1024.0, 0.25];
            post_vecs_1024.push(json!({
                "key": insert_key,
                "data": { "float32": insert_vec },
                "metadata": { "ord": *ord as i64, "phase": "post_reopen_inserted" }
            }));
            post_insert_keys.push((*ord, insert_key, insert_vec));
        }
        dispatch_ok(
            &reopened_api,
            &principal,
            "PutVectors",
            json!({
                "vectorBucketName": bucket,
                "indexName": idx1024,
                "vectors": post_vecs_1024,
            }),
        )
        .await;

        let mut post_all_1024_keys = all_1024_keys.clone();
        for (_, insert_key, _) in &post_insert_keys {
            post_all_1024_keys.push(insert_key.clone());
        }
        let post_got_1024 = dispatch_ok(
            &reopened_api,
            &principal,
            "GetVectors",
            json!({
                "vectorBucketName": bucket,
                "indexName": idx1024,
                "keys": post_all_1024_keys,
                "returnData": true,
                "returnMetadata": true,
            }),
        )
        .await;
        let post_got_1024_vectors = post_got_1024["vectors"].as_array().unwrap();
        assert_eq!(post_got_1024_vectors.len(), post_all_1024_keys.len());
        for (ord, key) in &boundary_keys {
            let expected_vec = [0.5, 0.5, (*ord as f32) / 1024.0, 0.75];
            assert_1024_key_payload(
                &reopened_engine,
                &principal,
                &rec1024_after,
                post_got_1024_vectors,
                *ord,
                key,
                &expected_vec,
                "post_reopen_updated",
            )
            .await;
        }
        for (ord, insert_key, insert_vec) in &post_insert_keys {
            assert_1024_key_payload(
                &reopened_engine,
                &principal,
                &rec1024_after,
                post_got_1024_vectors,
                *ord,
                insert_key,
                insert_vec,
                "post_reopen_inserted",
            )
            .await;
        }
        assert_1024_key_payload(
            &reopened_engine,
            &principal,
            &rec1024_after,
            post_got_1024_vectors,
            tagged_1024_ord,
            &tagged_1024_key,
            &tagged_expected_vec,
            "seed",
        )
        .await;

        let kh_get_after = dispatch_ok(
            &reopened_api,
            &principal,
            "GetVectors",
            json!({
                "vectorBucketName": bucket,
                "indexName": idx16_kh,
                "keys": kh_keys,
                "returnData": true,
                "returnMetadata": true,
            }),
        )
        .await;
        assert_eq!(kh_get_after, kh_get_before);

        let ht_get_after = dispatch_ok(
            &reopened_api,
            &principal,
            "GetVectors",
            json!({
                "vectorBucketName": bucket,
                "indexName": idx16_ht,
                "keys": ht_keys,
                "returnData": true,
                "returnMetadata": true,
            }),
        )
        .await;
        assert_eq!(ht_get_after, ht_get_before);

        // Verify direct physical shard parity for every 16-shard key.
        for key in &kh_keys {
            let expected_ord = shard_for_key_with_routing(key, 16, ShardRouting::KeyHash);
            let snap = reopened_engine
                .read(&principal, &rec16_kh_after.effective_shards()[expected_ord])
                .await
                .unwrap();
            assert!(
                snap.records.contains_key(key),
                "16-shard KeyHash key {key} missing from expected shard {expected_ord}"
            );
        }
        for key in &ht_keys {
            let expected_ord = shard_for_key_with_routing(key, 16, ShardRouting::HashTag);
            let snap = reopened_engine
                .read(&principal, &rec16_ht_after.effective_shards()[expected_ord])
                .await
                .unwrap();
            assert!(
                snap.records.contains_key(key),
                "16-shard HashTag key {key} missing from expected shard {expected_ord}"
            );
        }

        // Subsequent writes to the 16-shard index continue routing to 16-shard ordinals cleanly.
        let post_16_key = "kh16-post-coexist";
        dispatch_ok(
            &reopened_api,
            &principal,
            "PutVectors",
            json!({
                "vectorBucketName": bucket,
                "indexName": idx16_kh,
                "vectors": [{
                    "key": post_16_key,
                    "data": { "float32": [0.1, 0.2, 0.3, 0.4] },
                    "metadata": { "post": true }
                }],
            }),
        )
        .await;
        let post_16_ord = shard_for_key(post_16_key, 16);
        assert!(
            reopened_engine
                .read(&principal, &rec16_kh_after.effective_shards()[post_16_ord])
                .await
                .unwrap()
                .records
                .contains_key(post_16_key)
        );
    }
}
