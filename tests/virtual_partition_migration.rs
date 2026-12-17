//! Single-process migration harness exercising `VirtualPartitionMap` and
//! `RebalancePlan` across `4 -> 8` expansion and single hot-shard split (`4 -> 5`).
//!
//! This harness uses real `Engine` shards, `ObjectMetadata`, `ObjectCatalog`
//! bucket-pool pins, and `s3v_objstore::ConditionalState` ETag-fenced CAS
//! map cutover over a shared `InMemory` `ObjectStore`. Concurrent upserts and
//! deletions are derived strictly from persisted `engine.read()` shard state
//! against pre-copy shard key snapshots (without any external deletion oracle).
//! Search parity uses explicit harness-level shard ownership filtering over
//! per-shard `Engine::search` calls prior to source reclamation.

use bytes::Bytes;
use object_store::memory::InMemory;
use s3search::{
    catalog::{Catalog, ObjectCatalog},
    crypto::EnvelopeCodec,
    engine::{Engine, Principal},
    metadata::{Metadata, object::ObjectMetadata},
    model::{Document, FORMAT_VERSION, IndexId, IndexSchema, Metric, Mutation, WriterToken},
    storage::ObjectStoreBlob,
};
use s3v_format::{
    PartitionMove, RebalancePlan, ShardRouting, VirtualPartitionMap, bucket_index_for_index,
};
use s3v_objstore::{ConditionalState, Versioned};
use s3v_query::{SearchHit, compare_search_hits};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

const MAP_COORD_NAMESPACE: &str = "vpm-mig-map";
const MAP_COORD_KIND: &str = "head";

#[derive(Debug, Clone, PartialEq, Eq)]
enum FenceError {
    StaleMapVersion { expected: u64, active: u64 },
    InvalidPlan(String),
    CasConflict,
}

struct ShardCopySnapshot {
    watermark: u64,
    keys: BTreeSet<String>,
}

struct FencedCluster {
    store: Arc<dyn object_store::ObjectStore>,
    conditional: ConditionalState,
    map_coord_id: IndexId,
    engine: Arc<Engine>,
    principal: Principal,
    shard_ids: Vec<IndexId>,
    shard_buckets: Vec<String>,
    writers: Vec<WriterToken>,
    generations: Vec<u64>,
    active_map: VirtualPartitionMap,
    active_map_versioned: Versioned,
    request_seq: u64,
}

impl FencedCluster {
    async fn new(
        tenant: &str,
        initial_shards: usize,
        max_shards: usize,
        virtual_partitions: usize,
        routing: ShardRouting,
        bucket_pool: &[String],
    ) -> Self {
        let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
        let metadata = Arc::new(ObjectMetadata::new(store.clone(), "vpm-mig", None).unwrap());
        let catalog = Arc::new(
            ObjectCatalog::new(store.clone(), "vpm-mig", None, metadata.clone())
                .unwrap()
                .with_bucket_pool(bucket_pool.to_vec()),
        );
        let blobs = Arc::new(ObjectStoreBlob::new(store.clone()).with_conditional_blobs());
        let engine = Arc::new(Engine::new(metadata, blobs).with_checkpoint_cache(8 * 1024 * 1024));
        let principal = Principal::local(tenant.into()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 8,
            metric: Metric::Cosine,
        };

        catalog.create_bucket(tenant, "bkt").await.unwrap();
        let record = catalog
            .create_sharded_index_with_routing(
                tenant,
                "bkt",
                "logical-vpm",
                &schema,
                Vec::new(),
                initial_shards,
                routing,
            )
            .await
            .unwrap();

        let mut shard_ids = record.effective_shards().to_vec();
        let mut shard_buckets = record.shard_buckets.clone();
        assert_eq!(shard_ids.len(), initial_shards);
        assert_eq!(shard_buckets.len(), initial_shards);

        // Pre-allocate destination shard slots with deterministic bucket-pool pins.
        for _ in initial_shards..max_shards {
            let extra_id = IndexId {
                tenant: tenant.into(),
                index: uuid::Uuid::new_v4().simple().to_string(),
            };
            engine
                .create_index(&principal, &extra_id, &schema)
                .await
                .unwrap();
            let pin =
                bucket_pool[bucket_index_for_index(&extra_id.index, bucket_pool.len())].clone();
            shard_ids.push(extra_id);
            shard_buckets.push(pin);
        }

        let mut writers = Vec::with_capacity(max_shards);
        for (idx, shard_id) in shard_ids.iter().enumerate() {
            let writer = engine
                .claim_writer(&principal, shard_id, &format!("vpm-writer-{idx}"))
                .await
                .unwrap();
            writers.push(writer);
        }

        let active_map =
            VirtualPartitionMap::uniform(initial_shards, virtual_partitions, routing).unwrap();
        let conditional =
            ConditionalState::new::<EnvelopeCodec>(store.clone(), MAP_COORD_NAMESPACE, None)
                .unwrap();
        let map_coord_id = IndexId {
            tenant: tenant.into(),
            index: "logical-vpm-map".into(),
        };
        let encoded_map = Bytes::from(serde_json::to_vec(&active_map).unwrap());
        assert!(
            conditional
                .write(&map_coord_id, MAP_COORD_KIND, None, encoded_map)
                .await
                .unwrap()
        );
        let active_map_versioned = conditional
            .read(&map_coord_id, MAP_COORD_KIND)
            .await
            .unwrap()
            .expect("initial virtual partition map must persist in ConditionalState");
        let persisted_map: VirtualPartitionMap =
            serde_json::from_slice(&active_map_versioned.bytes).unwrap();
        assert_eq!(persisted_map, active_map);

        let generations = vec![0u64; max_shards];

        Self {
            store,
            conditional,
            map_coord_id,
            engine,
            principal,
            shard_ids,
            shard_buckets,
            writers,
            generations,
            active_map,
            active_map_versioned,
            request_seq: 0,
        }
    }

    async fn reopen(
        store: Arc<dyn object_store::ObjectStore>,
        tenant: &str,
        shard_ids: Vec<IndexId>,
        shard_buckets: Vec<String>,
        request_seq: u64,
    ) -> Self {
        let metadata = Arc::new(ObjectMetadata::new(store.clone(), "vpm-mig", None).unwrap());
        let blobs = Arc::new(ObjectStoreBlob::new(store.clone()).with_conditional_blobs());
        let engine =
            Arc::new(Engine::new(metadata.clone(), blobs).with_checkpoint_cache(8 * 1024 * 1024));
        let principal = Principal::local(tenant.into()).unwrap();
        let conditional =
            ConditionalState::new::<EnvelopeCodec>(store.clone(), MAP_COORD_NAMESPACE, None)
                .unwrap();
        let map_coord_id = IndexId {
            tenant: tenant.into(),
            index: "logical-vpm-map".into(),
        };
        let active_map_versioned = conditional
            .read(&map_coord_id, MAP_COORD_KIND)
            .await
            .unwrap()
            .expect("durable virtual partition map must exist on reopen");
        let active_map: VirtualPartitionMap =
            serde_json::from_slice(&active_map_versioned.bytes).unwrap();

        let mut writers = Vec::with_capacity(shard_ids.len());
        let mut generations = Vec::with_capacity(shard_ids.len());
        for (idx, shard_id) in shard_ids.iter().enumerate() {
            let writer = engine
                .claim_writer(
                    &principal,
                    shard_id,
                    &format!("vpm-reopen-writer-{idx}-{request_seq}"),
                )
                .await
                .unwrap();
            let snapshot = metadata.snapshot(shard_id).await.unwrap();
            generations.push(snapshot.manifest.as_ref().map_or(0, |m| m.generation));
            writers.push(writer);
        }

        Self {
            store,
            conditional,
            map_coord_id,
            engine,
            principal,
            shard_ids,
            shard_buckets,
            writers,
            generations,
            active_map,
            active_map_versioned,
            request_seq,
        }
    }

    fn next_req_id(&mut self, tag: &str) -> String {
        self.request_seq += 1;
        format!("{tag}-{:06}", self.request_seq)
    }

    fn route_fenced_write(&self, caller_map_version: u64, key: &str) -> Result<usize, FenceError> {
        if caller_map_version != self.active_map.map_version() {
            return Err(FenceError::StaleMapVersion {
                expected: caller_map_version,
                active: self.active_map.map_version(),
            });
        }
        Ok(self.active_map.shard_for_key(key))
    }

    async fn fenced_upsert(
        &mut self,
        caller_map_version: u64,
        doc: Document,
        oracle: &mut BTreeMap<String, Document>,
    ) -> Result<usize, FenceError> {
        let shard = self.route_fenced_write(caller_map_version, &doc.key)?;
        let req_id = self.next_req_id("upsert");
        self.engine
            .apply(
                &self.principal,
                &self.shard_ids[shard],
                &self.writers[shard],
                &req_id,
                vec![Mutation::Upsert {
                    document: doc.clone(),
                }],
            )
            .await
            .unwrap();
        oracle.insert(doc.key.clone(), doc);
        Ok(shard)
    }

    async fn fenced_delete(
        &mut self,
        caller_map_version: u64,
        key: &str,
        oracle: &mut BTreeMap<String, Document>,
    ) -> Result<usize, FenceError> {
        let shard = self.route_fenced_write(caller_map_version, key)?;
        let req_id = self.next_req_id("delete");
        self.engine
            .apply(
                &self.principal,
                &self.shard_ids[shard],
                &self.writers[shard],
                &req_id,
                vec![Mutation::Delete {
                    key: key.to_string(),
                }],
            )
            .await
            .unwrap();
        oracle.remove(key);
        Ok(shard)
    }

    async fn checkpoint_active_shards(&mut self) {
        for shard in 0..self.active_map.shard_count() {
            let expected_gen = self.generations[shard];
            let manifest = self
                .engine
                .checkpoint(
                    &self.principal,
                    &self.shard_ids[shard],
                    &self.writers[shard],
                    expected_gen,
                )
                .await
                .unwrap();
            self.generations[shard] = manifest.generation;
        }
    }

    async fn copy_moved_partitions(
        &mut self,
        plan: &RebalancePlan,
    ) -> (BTreeMap<usize, ShardCopySnapshot>, BTreeMap<usize, usize>) {
        let next_map = plan.next_map();
        let src_shards: BTreeSet<usize> = plan
            .moves()
            .iter()
            .map(|mv| usize::from(mv.from_shard))
            .collect();

        let mut copy_snapshots = BTreeMap::new();
        let mut copied_per_dst: BTreeMap<usize, Vec<Mutation>> = BTreeMap::new();
        let mut copied_counts = BTreeMap::new();

        for src in src_shards {
            let read_res = self
                .engine
                .read(&self.principal, &self.shard_ids[src])
                .await
                .unwrap();
            copy_snapshots.insert(
                src,
                ShardCopySnapshot {
                    watermark: read_res.cursor,
                    keys: read_res.records.keys().cloned().collect(),
                },
            );
            for versioned in read_res.records.values() {
                let target = next_map.shard_for_key(&versioned.document.key);
                if target != src {
                    copied_per_dst
                        .entry(target)
                        .or_default()
                        .push(Mutation::Upsert {
                            document: versioned.document.clone(),
                        });
                    *copied_counts.entry(target).or_insert(0usize) += 1;
                }
            }
        }

        for (dst, mutations) in copied_per_dst {
            for chunk in mutations.chunks(64) {
                let req_id = self.next_req_id("copy");
                self.engine
                    .apply(
                        &self.principal,
                        &self.shard_ids[dst],
                        &self.writers[dst],
                        &req_id,
                        chunk.to_vec(),
                    )
                    .await
                    .unwrap();
            }
        }

        (copy_snapshots, copied_counts)
    }

    async fn replay_concurrent_delta(
        &mut self,
        plan: &RebalancePlan,
        copy_snapshots: &BTreeMap<usize, ShardCopySnapshot>,
    ) {
        let next_map = plan.next_map();
        let mut dst_mutations: BTreeMap<usize, Vec<Mutation>> = BTreeMap::new();

        for (&src, snapshot) in copy_snapshots {
            let read_res = self
                .engine
                .read(&self.principal, &self.shard_ids[src])
                .await
                .unwrap();
            for versioned in read_res.records.values() {
                if versioned.sequence > snapshot.watermark {
                    let target = next_map.shard_for_key(&versioned.document.key);
                    if target != src {
                        dst_mutations
                            .entry(target)
                            .or_default()
                            .push(Mutation::Upsert {
                                document: versioned.document.clone(),
                            });
                    }
                }
            }
            for key in &snapshot.keys {
                let dst = next_map.shard_for_key(key);
                if dst != src && !read_res.records.contains_key(key) {
                    dst_mutations
                        .entry(dst)
                        .or_default()
                        .push(Mutation::Delete { key: key.clone() });
                }
            }
        }

        for (dst, mutations) in dst_mutations {
            for chunk in mutations.chunks(64) {
                let req_id = self.next_req_id("replay");
                self.engine
                    .apply(
                        &self.principal,
                        &self.shard_ids[dst],
                        &self.writers[dst],
                        &req_id,
                        chunk.to_vec(),
                    )
                    .await
                    .unwrap();
            }
        }
    }

    async fn try_cutover(
        &mut self,
        expected_version: u64,
        plan: &RebalancePlan,
    ) -> Result<(), FenceError> {
        if expected_version != self.active_map.map_version() {
            return Err(FenceError::StaleMapVersion {
                expected: expected_version,
                active: self.active_map.map_version(),
            });
        }
        plan.validate_against(&self.active_map)
            .map_err(FenceError::InvalidPlan)?;
        let encoded_next = Bytes::from(serde_json::to_vec(plan.next_map()).unwrap());
        let committed = self
            .conditional
            .write(
                &self.map_coord_id,
                MAP_COORD_KIND,
                Some(&self.active_map_versioned),
                encoded_next,
            )
            .await
            .unwrap();
        if !committed {
            return Err(FenceError::CasConflict);
        }
        let persisted = self
            .conditional
            .read(&self.map_coord_id, MAP_COORD_KIND)
            .await
            .unwrap()
            .expect("committed map must be readable");
        let decoded: VirtualPartitionMap = serde_json::from_slice(&persisted.bytes).unwrap();
        assert_eq!(decoded, *plan.next_map());
        self.active_map = decoded;
        self.active_map_versioned = persisted;
        Ok(())
    }

    async fn try_create_cutover_conflict(&self, plan: &RebalancePlan) -> Result<(), FenceError> {
        let encoded_next = Bytes::from(serde_json::to_vec(plan.next_map()).unwrap());
        let committed = self
            .conditional
            .write(&self.map_coord_id, MAP_COORD_KIND, None, encoded_next)
            .await
            .unwrap();
        if !committed {
            return Err(FenceError::CasConflict);
        }
        Ok(())
    }

    async fn advance_competing_v1_cas_etag(&self) {
        let competing =
            ConditionalState::new::<EnvelopeCodec>(self.store.clone(), MAP_COORD_NAMESPACE, None)
                .unwrap();
        let current = competing
            .read(&self.map_coord_id, MAP_COORD_KIND)
            .await
            .unwrap()
            .expect("v1 map must exist");
        assert!(
            competing
                .write(
                    &self.map_coord_id,
                    MAP_COORD_KIND,
                    Some(&current),
                    current.bytes.clone(),
                )
                .await
                .unwrap(),
            "competing ConditionalState CAS write must advance ETag"
        );
    }

    async fn reclaim_moved_source_keys(&mut self, previous_map: &VirtualPartitionMap) {
        let mut reclaim_per_src: BTreeMap<usize, Vec<Mutation>> = BTreeMap::new();
        for src in 0..previous_map.shard_count() {
            let read_res = self
                .engine
                .read(&self.principal, &self.shard_ids[src])
                .await
                .unwrap();
            for key in read_res.records.keys() {
                if self.active_map.shard_for_key(key) != src {
                    reclaim_per_src
                        .entry(src)
                        .or_default()
                        .push(Mutation::Delete { key: key.clone() });
                }
            }
        }
        for (src, deletions) in reclaim_per_src {
            for chunk in deletions.chunks(64) {
                let req_id = self.next_req_id("reclaim");
                self.engine
                    .apply(
                        &self.principal,
                        &self.shard_ids[src],
                        &self.writers[src],
                        &req_id,
                        chunk.to_vec(),
                    )
                    .await
                    .unwrap();
            }
            let expected_gen = self.generations[src];
            let manifest = self
                .engine
                .checkpoint(
                    &self.principal,
                    &self.shard_ids[src],
                    &self.writers[src],
                    expected_gen,
                )
                .await
                .unwrap();
            self.generations[src] = manifest.generation;
        }
    }

    async fn point_read_via_active_map(&self, key: &str) -> Option<Document> {
        let shard = self.active_map.shard_for_key(key);
        let read_res = self
            .engine
            .read(&self.principal, &self.shard_ids[shard])
            .await
            .unwrap();
        read_res.records.get(key).map(|v| v.document.clone())
    }

    async fn distributed_vector_search(
        &self,
        query: &[f32],
        top_k: usize,
        per_shard_fetch_limit: usize,
    ) -> Vec<SearchHit> {
        let mut all_hits: Vec<SearchHit> = Vec::new();
        for shard in 0..self.active_map.shard_count() {
            let res = self
                .engine
                .search(
                    &self.principal,
                    &self.shard_ids[shard],
                    query,
                    per_shard_fetch_limit,
                    None,
                )
                .await
                .unwrap();
            // Fence search hits to keys currently owned by `shard` under `active_map` so
            // pre-reclamation copies on source shards do not emit duplicates or stale hits.
            for hit in res.hits {
                if self.active_map.shard_for_key(&hit.key) == shard {
                    all_hits.push(hit);
                }
            }
        }
        all_hits.sort_by(compare_search_hits);
        all_hits.truncate(top_k);
        all_hits
    }

    async fn verify_point_read_and_search_parity(
        &self,
        oracle: &BTreeMap<String, Document>,
        checked_keys: &[String],
        queries: &[Vec<f32>],
        top_k: usize,
    ) {
        for key in checked_keys {
            let got = self.point_read_via_active_map(key).await;
            let expected = oracle.get(key).cloned();
            assert_eq!(got, expected, "point-read parity mismatch for key={key}");
        }

        let per_shard_fetch_limit = oracle.len().clamp(top_k, 100);
        for query in queries {
            let got_hits = self
                .distributed_vector_search(query, top_k, per_shard_fetch_limit)
                .await;
            let expected_hits = reference_cosine_search(oracle, query, top_k);
            assert_eq!(got_hits.len(), expected_hits.len());
            for (got, (exp_key, exp_dist)) in got_hits.iter().zip(expected_hits.iter()) {
                assert_eq!(
                    got.key, *exp_key,
                    "vector-search key parity mismatch: got={got_hits:?}, expected={expected_hits:?}"
                );
                assert!(
                    (got.distance - *exp_dist).abs() < 1e-4,
                    "vector-search distance mismatch for key={exp_key}: got={}, expected={exp_dist}",
                    got.distance
                );
            }
        }
    }
}

fn unit_vec(dim: usize, seed: usize) -> Vec<f32> {
    let mut v = vec![0.05_f32; dim];
    let primary = seed % dim;
    let secondary = (seed * 3 + 1) % dim;
    v[primary] += 1.0 + ((seed % 11) as f32) * 0.03;
    v[secondary] += 0.4 + ((seed % 7) as f32) * 0.02;
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    for x in &mut v {
        *x /= norm;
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

fn reference_cosine_search(
    oracle: &BTreeMap<String, Document>,
    query: &[f32],
    top_k: usize,
) -> Vec<(String, f64)> {
    let mut scored: Vec<(String, f64)> = oracle
        .values()
        .map(|doc| (doc.key.clone(), cosine_distance(&doc.vector, query)))
        .collect();
    scored.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(top_k);
    scored
}

fn make_doc(key: &str, seed: usize) -> Document {
    let mut metadata = BTreeMap::new();
    metadata.insert("seed".into(), serde_json::json!(seed));
    Document {
        key: key.to_string(),
        vector: unit_vec(8, seed),
        metadata,
        text: None,
    }
}

fn assert_moves_cover_only_expected_shards(
    moves: &[PartitionMove],
    expected_from: &BTreeSet<u16>,
    expected_to: &BTreeSet<u16>,
) {
    assert!(!moves.is_empty());
    for mv in moves {
        assert!(expected_from.contains(&mv.from_shard));
        assert!(expected_to.contains(&mv.to_shard));
    }
}

#[tokio::test]
async fn virtual_partition_4_to_8_expansion_copy_replay_fenced_cutover_rollback_and_pins() {
    let bucket_pool: Vec<String> = (0..16).map(|i| format!("pool-bkt-{i:02}")).collect();
    let mut cluster = FencedCluster::new(
        "tenant-vpm-4to8",
        4,
        8,
        64,
        ShardRouting::HashTag,
        &bucket_pool,
    )
    .await;
    let initial_bucket_pins = cluster.shard_buckets.clone();
    let initial_shard_ids = cluster.shard_ids.clone();
    let mut oracle = BTreeMap::new();
    let mut all_keys = Vec::new();

    // Seed initial documents across virtual partitions, explicit shard pins, and hash tags.
    for i in 0..96usize {
        let key = format!("doc-{i:04}");
        cluster
            .fenced_upsert(1, make_doc(&key, i), &mut oracle)
            .await
            .unwrap();
        all_keys.push(key);
    }
    for (s, key) in [
        (0usize, "s0__explicit-pin-alpha"),
        (1, "s1__explicit-pin-beta"),
        (2, "s2__explicit-pin-gamma"),
        (3, "s3__explicit-pin-delta"),
        (0, "s4__above-initial-pin-epsilon"),
    ] {
        let actual_shard = cluster
            .fenced_upsert(1, make_doc(key, 500 + s), &mut oracle)
            .await
            .unwrap();
        if !key.starts_with("s4__") {
            assert_eq!(actual_shard, s);
        }
        all_keys.push(key.to_string());
    }
    for tag_doc in [
        "ht_customer-77__a",
        "ht_customer-77__b",
        "ht_customer-77__c",
    ] {
        cluster
            .fenced_upsert(1, make_doc(tag_doc, 700), &mut oracle)
            .await
            .unwrap();
        all_keys.push(tag_doc.to_string());
    }
    cluster.checkpoint_active_shards().await;

    let queries = vec![unit_vec(8, 2), unit_vec(8, 19), unit_vec(8, 503)];
    cluster
        .verify_point_read_and_search_parity(&oracle, &all_keys, &queries, 10)
        .await;

    let v1_map = cluster.active_map.clone();
    let plan = v1_map.plan_expand(8).unwrap();
    plan.validate_against(&v1_map).unwrap();
    assert_eq!(plan.next_map().map_version(), 2);
    assert_eq!(plan.next_map().shard_count(), 8);
    assert_eq!(plan.next_map().pin_shard_count(), 4);
    assert_moves_cover_only_expected_shards(
        plan.moves(),
        &BTreeSet::from([0, 1, 2, 3]),
        &BTreeSet::from([4, 5, 6, 7]),
    );

    // Phase 1: Copy selected VPs from shards 0..4 to destination shards 4..8.
    let (copy_snapshots, copied_counts) = cluster.copy_moved_partitions(&plan).await;
    assert!(copied_counts.values().sum::<usize>() > 0);

    // Phase 2: Concurrent writes and deletes under v1 while copy was taken.
    // Stale v0 write must be rejected/fenced even during v1.
    assert!(matches!(
        cluster
            .fenced_upsert(0, make_doc("stale-v0", 999), &mut oracle)
            .await,
        Err(FenceError::StaleMapVersion {
            expected: 0,
            active: 1
        })
    ));
    assert!(!oracle.contains_key("stale-v0"));

    // Pick keys that definitely move to destination shards 4..8 as well as unmoved and pinned keys.
    let mut moved_upserts = 0usize;
    let mut moved_deletes = 0usize;
    for k in &all_keys {
        let src = v1_map.shard_for_key(k);
        let dst = plan.next_map().shard_for_key(k);
        if src != dst && moved_deletes < 6 {
            cluster.fenced_delete(1, k, &mut oracle).await.unwrap();
            moved_deletes += 1;
        } else if src != dst && moved_upserts < 6 {
            cluster
                .fenced_upsert(1, make_doc(k, 1_200 + moved_upserts), &mut oracle)
                .await
                .unwrap();
            moved_upserts += 1;
        }
    }
    assert_eq!(moved_deletes, 6);
    assert_eq!(moved_upserts, 6);

    for j in 0..24usize {
        let key = format!("conc-new-{j:04}");
        cluster
            .fenced_upsert(1, make_doc(&key, 2_000 + j), &mut oracle)
            .await
            .unwrap();
        all_keys.push(key);
    }
    // Concurrent update to explicit pin & hash-tag co-located key.
    cluster
        .fenced_upsert(1, make_doc("s2__explicit-pin-gamma", 2_500), &mut oracle)
        .await
        .unwrap();
    cluster
        .fenced_upsert(1, make_doc("ht_customer-77__d", 2_501), &mut oracle)
        .await
        .unwrap();
    all_keys.push("ht_customer-77__d".into());

    // Phase 3: Real ConditionalState CAS conflict/failure + durable rollback verified across reopen.
    // 1) A competing ConditionalState writer advances the v1 ETag in the shared ObjectStore,
    //    so cluster.try_cutover(1, &plan) fails with a genuine ETag CAS mismatch.
    cluster.advance_competing_v1_cas_etag().await;
    assert_eq!(
        cluster.try_cutover(1, &plan).await,
        Err(FenceError::CasConflict)
    );
    // 2) PutMode::Create (prior = None) also fails closed when v1 already exists.
    assert_eq!(
        cluster.try_create_cutover_conflict(&plan).await,
        Err(FenceError::CasConflict)
    );
    assert_eq!(cluster.active_map.map_version(), 1);

    // Reopen a fresh harness view from the shared ObjectStore to verify durable v1 rollback.
    cluster = FencedCluster::reopen(
        cluster.store.clone(),
        "tenant-vpm-4to8",
        cluster.shard_ids.clone(),
        cluster.shard_buckets.clone(),
        cluster.request_seq,
    )
    .await;
    assert_eq!(cluster.active_map.map_version(), 1);
    cluster
        .verify_point_read_and_search_parity(&oracle, &all_keys, &queries, 10)
        .await;

    // Replay concurrent writes/deletes derived strictly from persisted shard state.
    cluster
        .replay_concurrent_delta(&plan, &copy_snapshots)
        .await;

    // Stale cutover attempt (expected_version = 0) is rejected/fenced.
    assert_eq!(
        cluster.try_cutover(0, &plan).await,
        Err(FenceError::StaleMapVersion {
            expected: 0,
            active: 1
        })
    );

    // Phase 4: Fenced ConditionalState CAS cutover v1 -> v2 succeeds; stale v1 ETag CAS fails.
    let v1_prior_before_cutover = cluster
        .conditional
        .read(&cluster.map_coord_id, MAP_COORD_KIND)
        .await
        .unwrap()
        .unwrap();
    cluster.try_cutover(1, &plan).await.unwrap();
    assert_eq!(cluster.active_map.map_version(), 2);
    assert!(
        !cluster
            .conditional
            .write(
                &cluster.map_coord_id,
                MAP_COORD_KIND,
                Some(&v1_prior_before_cutover),
                Bytes::from(serde_json::to_vec(&v1_map).unwrap()),
            )
            .await
            .unwrap()
    );

    // Reopen fresh harness view from the shared ObjectStore to verify durable v2 cutover.
    cluster = FencedCluster::reopen(
        cluster.store.clone(),
        "tenant-vpm-4to8",
        cluster.shard_ids.clone(),
        cluster.shard_buckets.clone(),
        cluster.request_seq,
    )
    .await;
    assert_eq!(cluster.active_map.map_version(), 2);

    // Stale v1 write after cutover is rejected/fenced.
    assert!(matches!(
        cluster
            .fenced_upsert(1, make_doc("stale-v1", 9_999), &mut oracle)
            .await,
        Err(FenceError::StaleMapVersion {
            expected: 1,
            active: 2
        })
    ));
    assert!(!oracle.contains_key("stale-v1"));

    // Exact point-read & vector-search parity AFTER cutover BEFORE old-object reclamation.
    cluster
        .verify_point_read_and_search_parity(&oracle, &all_keys, &queries, 10)
        .await;

    // Verify explicit shard tags, hash-tag colocation, and bucket pins are preserved unchanged.
    assert_eq!(
        cluster.active_map.shard_for_key("s0__explicit-pin-alpha"),
        0
    );
    assert_eq!(cluster.active_map.shard_for_key("s1__explicit-pin-beta"), 1);
    assert_eq!(
        cluster.active_map.shard_for_key("s2__explicit-pin-gamma"),
        2
    );
    assert_eq!(
        cluster.active_map.shard_for_key("s3__explicit-pin-delta"),
        3
    );
    assert_eq!(
        cluster
            .active_map
            .shard_for_key("s4__above-initial-pin-epsilon"),
        usize::from(
            cluster.active_map.owners()[cluster
                .active_map
                .virtual_partition_for_key("s4__above-initial-pin-epsilon")]
        )
    );
    let ht_shard = cluster.active_map.shard_for_key("ht_customer-77__a");
    for tag_doc in [
        "ht_customer-77__b",
        "ht_customer-77__c",
        "ht_customer-77__d",
    ] {
        assert_eq!(cluster.active_map.shard_for_key(tag_doc), ht_shard);
    }
    assert_eq!(cluster.shard_buckets, initial_bucket_pins);
    assert_eq!(cluster.shard_ids, initial_shard_ids);

    // Reclaim moved VPs on old shards 0..4 and re-verify full parity + new v2 writes.
    cluster.reclaim_moved_source_keys(&v1_map).await;
    cluster
        .fenced_upsert(2, make_doc("post-cutover-v2", 3_000), &mut oracle)
        .await
        .unwrap();
    all_keys.push("post-cutover-v2".into());
    cluster
        .verify_point_read_and_search_parity(&oracle, &all_keys, &queries, 10)
        .await;
}

#[tokio::test]
async fn virtual_partition_hot_shard_split_isolates_cold_shards_and_enforces_fencing() {
    let bucket_pool: Vec<String> = (0..16).map(|i| format!("hot-bkt-{i:02}")).collect();
    let mut cluster = FencedCluster::new(
        "tenant-vpm-hot",
        4,
        5,
        64,
        ShardRouting::HashTag,
        &bucket_pool,
    )
    .await;
    let initial_bucket_pins = cluster.shard_buckets.clone();
    let mut oracle = BTreeMap::new();
    let mut all_keys = Vec::new();

    for i in 0..120usize {
        let key = format!("hot-doc-{i:04}");
        cluster
            .fenced_upsert(1, make_doc(&key, i), &mut oracle)
            .await
            .unwrap();
        all_keys.push(key);
    }
    cluster
        .fenced_upsert(1, make_doc("s1__pinned-hot-shard", 801), &mut oracle)
        .await
        .unwrap();
    all_keys.push("s1__pinned-hot-shard".into());
    cluster
        .fenced_upsert(1, make_doc("ht_group-1__x", 802), &mut oracle)
        .await
        .unwrap();
    cluster
        .fenced_upsert(1, make_doc("ht_group-1__y", 803), &mut oracle)
        .await
        .unwrap();
    all_keys.push("ht_group-1__x".into());
    all_keys.push("ht_group-1__y".into());
    cluster.checkpoint_active_shards().await;

    let hot_shard = 1usize;
    let v1_map = cluster.active_map.clone();
    let plan = v1_map.plan_hot_shard_split(hot_shard, 5).unwrap();
    plan.validate_against(&v1_map).unwrap();
    assert_eq!(plan.next_map().shard_count(), 5);
    assert_eq!(plan.next_map().pin_shard_count(), 4);
    assert_moves_cover_only_expected_shards(
        plan.moves(),
        &BTreeSet::from([hot_shard as u16]),
        &BTreeSet::from([4u16]),
    );

    let cold_before: BTreeMap<usize, BTreeMap<String, Document>> = [0usize, 2, 3]
        .into_iter()
        .map(|s| {
            let docs: BTreeMap<String, Document> = oracle
                .iter()
                .filter(|(k, _)| v1_map.shard_for_key(k) == s)
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            (s, docs)
        })
        .collect();

    let (copy_snapshots, copied_counts) = cluster.copy_moved_partitions(&plan).await;
    assert_eq!(
        copy_snapshots.keys().copied().collect::<Vec<_>>(),
        vec![hot_shard]
    );
    assert!(copied_counts.get(&4).copied().unwrap_or(0) > 0);

    // Concurrent writes/deletes targeting hot_shard's moved VPs during copy.
    let mut deleted_on_moved = 0usize;
    let mut updated_on_moved = 0usize;
    for k in &all_keys {
        let src = v1_map.shard_for_key(k);
        let dst = plan.next_map().shard_for_key(k);
        if src == hot_shard && dst == 4 {
            if deleted_on_moved < 3 {
                cluster.fenced_delete(1, k, &mut oracle).await.unwrap();
                deleted_on_moved += 1;
            } else if updated_on_moved < 3 {
                cluster
                    .fenced_upsert(1, make_doc(k, 4_000 + updated_on_moved), &mut oracle)
                    .await
                    .unwrap();
                updated_on_moved += 1;
            }
        }
    }
    assert!(deleted_on_moved > 0 && updated_on_moved > 0);

    // Real ConditionalState CAS conflict rolls back cleanly and persists across reopen.
    cluster.advance_competing_v1_cas_etag().await;
    assert_eq!(
        cluster.try_cutover(1, &plan).await,
        Err(FenceError::CasConflict)
    );
    cluster = FencedCluster::reopen(
        cluster.store.clone(),
        "tenant-vpm-hot",
        cluster.shard_ids.clone(),
        cluster.shard_buckets.clone(),
        cluster.request_seq,
    )
    .await;
    assert_eq!(cluster.active_map.map_version(), 1);
    let queries = vec![unit_vec(8, 1), unit_vec(8, 5), unit_vec(8, 802)];
    cluster
        .verify_point_read_and_search_parity(&oracle, &all_keys, &queries, 10)
        .await;

    // Replay concurrent deltas from persisted shard state, commit CAS cutover v1 -> v2,
    // verify durable cutover across reopen before reclaim.
    cluster
        .replay_concurrent_delta(&plan, &copy_snapshots)
        .await;
    cluster.try_cutover(1, &plan).await.unwrap();
    cluster = FencedCluster::reopen(
        cluster.store.clone(),
        "tenant-vpm-hot",
        cluster.shard_ids.clone(),
        cluster.shard_buckets.clone(),
        cluster.request_seq,
    )
    .await;
    assert_eq!(cluster.active_map.map_version(), 2);

    cluster
        .verify_point_read_and_search_parity(&oracle, &all_keys, &queries, 10)
        .await;

    // Verify cold shards 0, 2, 3 were completely untouched and shard pin + bucket pins hold.
    for (cold_shard, expected_docs) in cold_before {
        let read_res = cluster
            .engine
            .read(&cluster.principal, &cluster.shard_ids[cold_shard])
            .await
            .unwrap();
        let actual_docs: BTreeMap<String, Document> = read_res
            .records
            .into_iter()
            .map(|(k, v)| (k, v.document))
            .collect();
        assert_eq!(
            actual_docs, expected_docs,
            "cold shard {cold_shard} mutated"
        );
    }
    assert_eq!(cluster.active_map.shard_for_key("s1__pinned-hot-shard"), 1);
    assert_eq!(
        cluster.active_map.shard_for_key("ht_group-1__x"),
        cluster.active_map.shard_for_key("ht_group-1__y")
    );
    assert_eq!(cluster.shard_buckets, initial_bucket_pins);

    // Reclaim moved VPs from hot_shard and verify post-reclamation parity.
    cluster.reclaim_moved_source_keys(&v1_map).await;
    cluster
        .verify_point_read_and_search_parity(&oracle, &all_keys, &queries, 10)
        .await;
}
