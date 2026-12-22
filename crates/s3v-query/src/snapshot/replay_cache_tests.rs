use super::replay_cache::ReplayKey;
use super::*;
use bytes::Bytes;
use std::sync::atomic::{AtomicUsize, Ordering};

struct CountingWalStore {
    payloads: Mutex<HashMap<(String, String), Bytes>>,
    gets: AtomicUsize,
}

impl CountingWalStore {
    fn new() -> Self {
        Self {
            payloads: Mutex::new(HashMap::new()),
            gets: AtomicUsize::new(0),
        }
    }

    fn insert(&self, key: &str, sha256: &str, payload: Bytes) {
        self.payloads
            .lock()
            .expect("payload store")
            .insert((key.to_owned(), sha256.to_owned()), payload);
    }

    fn take_gets(&self) -> usize {
        self.gets.swap(0, Ordering::SeqCst)
    }
}

#[async_trait::async_trait]
impl SnapshotRead for CountingWalStore {
    async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
        self.gets.fetch_add(1, Ordering::SeqCst);
        self.payloads
            .lock()
            .expect("payload store")
            .get(&(reference.key.clone(), reference.sha256.clone()))
            .cloned()
            .ok_or_else(|| Error::Corrupt(format!("missing WAL object {}", reference.key)))
    }
}

fn test_schema() -> IndexSchema {
    IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    }
}

fn test_index() -> IndexId {
    IndexId {
        tenant: "tenant-replay".into(),
        index: "idx-replay".into(),
    }
}

fn test_checkpoint(id: &IndexId, generation: u64, indexed_through: u64) -> CheckpointKey {
    CheckpointKey::new(
        id.clone(),
        test_schema(),
        ManifestRef {
            format_version: FORMAT_VERSION,
            generation,
            indexed_through,
            object: ObjectRef {
                key: format!(
                    "v1/tenants/{}/indexes/{}/checkpoints/{generation}/manifest",
                    id.tenant, id.index
                ),
                sha256: format!("{generation:0>64}"),
                bytes: 64,
            },
        },
    )
}

fn test_cut(
    id: &IndexId,
    cut_id: &str,
    terminal_slot: u64,
    compaction_gen: u64,
) -> SlotCutIdentity {
    SlotCutIdentity {
        cut_id: cut_id.into(),
        terminal_slot,
        compaction_generation: compaction_gen,
        object: ObjectRef {
            key: format!(
                "v1/tenants/{}/indexes/{}/cuts/{cut_id}/{compaction_gen}/{terminal_slot}",
                id.tenant, id.index
            ),
            sha256: format!("{compaction_gen:0>64}"),
            bytes: 64,
        },
    }
}

fn make_batch(
    store: &CountingWalStore,
    id: &IndexId,
    slot: u64,
    first_seq: u64,
    mutations: Vec<Mutation>,
    tag: &str,
) -> WalRef {
    let last_seq = first_seq + mutations.len().saturating_sub(1) as u64;
    let schema = test_schema();
    let request_id = format!("req-{tag}-{slot}-{first_seq}");
    let batch = WalBatch {
        format_version: FORMAT_VERSION,
        index: id.clone(),
        schema_version: schema.version,
        request_id: request_id.clone(),
        mutations,
    };
    let raw_batch = serde_json::to_vec(&batch).unwrap();
    let batch_digest = s3v_format::layout::checksum(&raw_batch);
    let token = CommitToken {
        first_sequence: first_seq,
        last_sequence: last_seq,
    };
    let record = SlotRecord::Data(SlotData {
        plan: SlotPlan {
            header: SlotHeader {
                slot_format_version: SLOT_FORMAT_VERSION,
                index: id.clone(),
                slot,
                kind: SlotKind::Data,
                epoch: 1,
                owner: "writer".into(),
                attempt_id: "00000000-0000-4000-8000-000000000001".into(),
            },
            schema_version: schema.version,
            request_id: request_id.clone(),
            batch_digest: batch_digest.clone(),
            token: token.clone(),
        },
        batch,
    });
    let payload = s3v_format::slot::encode_slot(&record, id, &schema).unwrap();
    let object_sha256 = s3v_format::layout::checksum(&payload);
    let key = s3v_format::layout::slot_key(id, slot).unwrap();
    let bytes = payload.len() as u64;
    store.insert(&key, &object_sha256, payload);
    WalRef {
        object: ObjectRef {
            key,
            sha256: object_sha256,
            bytes,
        },
        token,
        request_id,
        digest: batch_digest,
        slot: Some(slot),
    }
}

fn upsert_mutation(key: &str, x: f32) -> Mutation {
    Mutation::Upsert {
        document: Document {
            key: key.into(),
            vector: vec![x, 0.0],
            text: None,
            metadata: BTreeMap::new(),
        },
    }
}

#[test]
fn replay_cache_budget_allocation_reserves_quarter_for_replay() {
    let mut enabled = SnapshotCache::new_with_replay_cache(
        128 * 1024 * 1024,
        Arc::new(super::cache_tests::NoopFactory),
        Arc::new(UnitObserver),
        true,
    );
    assert_eq!(enabled.wal.budget, 16 * 1024 * 1024);
    assert_eq!(enabled.replayed.as_ref().unwrap().budget, 32 * 1024 * 1024);
    assert_eq!(enabled.filtered_pages.budget, 16 * 1024 * 1024);
    assert_eq!(enabled.checkpoints.budget, 64 * 1024 * 1024);

    enabled.set_per_tenant_budget(64 * 1024 * 1024);
    assert_eq!(
        enabled.replayed.as_ref().unwrap().per_tenant_budget,
        Some(16 * 1024 * 1024)
    );

    let disabled = SnapshotCache::new_with_replay_cache(
        128 * 1024 * 1024,
        Arc::new(super::cache_tests::NoopFactory),
        Arc::new(UnitObserver),
        false,
    );
    assert_eq!(disabled.wal.budget, 16 * 1024 * 1024);
    assert!(disabled.replayed.is_none());
    assert_eq!(disabled.filtered_pages.budget, 32 * 1024 * 1024);
    assert_eq!(disabled.checkpoints.budget, 80 * 1024 * 1024);
}

#[tokio::test]
async fn ann_overlay_zero_copy_prefix_reuse_compaction_safety_and_eviction() {
    let store = CountingWalStore::new();
    let id = test_index();
    let mut cache = SnapshotCache::new_with_replay_cache(
        8 * 1024 * 1024,
        Arc::new(super::cache_tests::NoopFactory),
        Arc::new(UnitObserver),
        true,
    );
    cache.enable_append_replay();
    let budget = SharedWalBatchBudget::new(Arc::new(UnitObserver));

    // 2 pre-watermark batches (seqs 1..=2 <= indexed_through 2) + 10 post-watermark batches (seqs 3..=12).
    let cp1 = test_checkpoint(&id, 1, 2);
    let mut all_wal = vec![
        make_batch(
            &store,
            &id,
            1,
            1,
            vec![upsert_mutation("pre-1", 1.0)],
            "pre",
        ),
        make_batch(
            &store,
            &id,
            2,
            2,
            vec![upsert_mutation("pre-2", 2.0)],
            "pre",
        ),
    ];
    for i in 3_u64..=12 {
        let mutations = if i == 10 {
            vec![Mutation::Delete {
                key: "doc-4".into(),
            }]
        } else {
            vec![upsert_mutation(&format!("doc-{i}"), i as f32)]
        };
        all_wal.push(make_batch(&store, &id, i, i, mutations, "tail"));
    }

    let snap10 = Snapshot {
        schema: test_schema(),
        cursor: 12,
        wal_floor: 0,
        manifest: Some(cp1.manifest.clone()),
        slot_cut: Some(test_cut(&id, "cut-a", 12, 1)),
        wal: all_wal.clone(),
    };

    // (a) First lookup fetches the 10 post-watermark batches; identical cut returns Arc::ptr_eq with 0 GETs.
    let mut t1 = MaterializationTiming::default();
    let overlay1 = cache
        .ann_overlay(&store, &cp1, &snap10, &budget, Some(&mut t1))
        .await
        .unwrap();
    assert_eq!(store.take_gets(), 10);
    assert!(!t1.ann_replay_cache_hit);
    assert_eq!(t1.ann_prefix_batches, 0);
    assert!(!overlay1.records.contains_key("doc-4"));
    assert!(overlay1.changed.contains("doc-4"));
    assert_eq!(overlay1.records.len(), 8);

    let mut t2 = MaterializationTiming::default();
    let overlay2 = cache
        .ann_overlay(&store, &cp1, &snap10, &budget, Some(&mut t2))
        .await
        .unwrap();
    assert_eq!(store.take_gets(), 0);
    assert!(t2.ann_replay_cache_hit);
    assert!(TrackedArc::ptr_eq(&overlay1, &overlay2));

    // (b) Append 2 new batches onto the 10-batch cached prefix -> fetches ONLY the 2 new batches.
    all_wal.push(make_batch(
        &store,
        &id,
        13,
        13,
        vec![upsert_mutation("doc-5", 50.0)],
        "tail",
    ));
    all_wal.push(make_batch(
        &store,
        &id,
        14,
        14,
        vec![upsert_mutation("doc-14", 14.0)],
        "tail",
    ));
    let snap12 = Snapshot {
        schema: test_schema(),
        cursor: 14,
        wal_floor: 0,
        manifest: Some(cp1.manifest.clone()),
        slot_cut: Some(test_cut(&id, "cut-a", 14, 1)),
        wal: all_wal.clone(),
    };
    let mut t3 = MaterializationTiming::default();
    let overlay3 = cache
        .ann_overlay(&store, &cp1, &snap12, &budget, Some(&mut t3))
        .await
        .unwrap();
    assert_eq!(store.take_gets(), 2);
    assert!(!t3.ann_replay_cache_hit);
    assert_eq!(t3.ann_prefix_batches, 10);
    assert!(!TrackedArc::ptr_eq(&overlay1, &overlay3));
    assert_eq!(overlay3.records["doc-5"].sequence, 13);
    assert_eq!(overlay3.records["doc-5"].document.vector[0], 50.0);
    assert_eq!(overlay3.records["doc-14"].sequence, 14);
    assert!(!overlay3.records.contains_key("doc-4"));
    assert!(overlay3.changed.contains("doc-14"));
    assert!(overlay3.changed.contains("doc-4"));
    // Prior cached overlay remained immutable.
    assert_eq!(overlay1.records["doc-5"].sequence, 5);

    // (c) Advancing wal_floor, compaction_generation, and cut_id with the same checkpoint still hits & extends.
    let trimmed_same_tail = Snapshot {
        schema: test_schema(),
        cursor: 14,
        wal_floor: 1,
        manifest: Some(cp1.manifest.clone()),
        slot_cut: Some(test_cut(&id, "cut-compacted-1", 14, 2)),
        wal: all_wal[1..].to_vec(),
    };
    let mut t4 = MaterializationTiming::default();
    let overlay4 = cache
        .ann_overlay(&store, &cp1, &trimmed_same_tail, &budget, Some(&mut t4))
        .await
        .unwrap();
    assert_eq!(store.take_gets(), 0);
    assert!(t4.ann_replay_cache_hit);
    assert!(TrackedArc::ptr_eq(&overlay3, &overlay4));

    let mut extended_after_compact = all_wal[1..].to_vec();
    extended_after_compact.push(make_batch(
        &store,
        &id,
        15,
        15,
        vec![upsert_mutation("doc-15", 15.0)],
        "tail",
    ));
    let compacted_plus_one = Snapshot {
        schema: test_schema(),
        cursor: 15,
        wal_floor: 1,
        manifest: Some(cp1.manifest.clone()),
        slot_cut: Some(test_cut(&id, "cut-compacted-1", 15, 2)),
        wal: extended_after_compact.clone(),
    };
    let mut t5 = MaterializationTiming::default();
    let overlay5 = cache
        .ann_overlay(&store, &cp1, &compacted_plus_one, &budget, Some(&mut t5))
        .await
        .unwrap();
    assert_eq!(store.take_gets(), 1);
    assert!(!t5.ann_replay_cache_hit);
    assert_eq!(t5.ann_prefix_batches, 12);
    assert_eq!(overlay5.records["doc-15"].sequence, 15);

    // (d) Fail closed on checkpoint change, WalRef digest change, and writer-fence slot gap.
    let prior_key = ReplayKey {
        checkpoint: cp1.clone(),
        cut: snap12.slot_cut.clone().unwrap(),
        cursor: 14,
        wal: all_wal[2..].to_vec(),
    };
    let mut valid_next_key = ReplayKey {
        checkpoint: cp1.clone(),
        cut: compacted_plus_one.slot_cut.clone().unwrap(),
        cursor: 15,
        wal: extended_after_compact[1..].to_vec(),
    };
    assert!(valid_next_key.extends(&prior_key));

    let mut bad_cp = valid_next_key.clone();
    bad_cp.checkpoint = test_checkpoint(&id, 2, 2);
    assert!(!bad_cp.extends(&prior_key));

    let mut bad_digest = valid_next_key.clone();
    bad_digest.wal[0].digest = "0".repeat(64);
    assert!(!bad_digest.extends(&prior_key));

    let mut bad_slot_gap = valid_next_key.clone();
    bad_slot_gap.wal.last_mut().unwrap().slot = Some(16);
    bad_slot_gap.cut.terminal_slot = 16;
    assert!(!bad_slot_gap.extends(&prior_key));

    let mut trailing_fence = valid_next_key.clone();
    trailing_fence.cut.terminal_slot = 16;
    assert!(!trailing_fence.extends(&prior_key));

    valid_next_key.wal.last_mut().unwrap().token.first_sequence = 16;
    valid_next_key.wal.last_mut().unwrap().token.last_sequence = 16;
    valid_next_key.cursor = 16;
    assert!(!valid_next_key.extends(&prior_key));

    // End-to-end rebuild from watermark when checkpoint changes.
    let cp2 = test_checkpoint(&id, 2, 2);
    let cp2_snap = Snapshot {
        schema: test_schema(),
        cursor: 15,
        wal_floor: 1,
        manifest: Some(cp2.manifest.clone()),
        slot_cut: Some(test_cut(&id, "cut-compacted-1", 15, 2)),
        wal: extended_after_compact.clone(),
    };
    let mut t_cp2 = MaterializationTiming::default();
    let _ = cache
        .ann_overlay(&store, &cp2, &cp2_snap, &budget, Some(&mut t_cp2))
        .await
        .unwrap();
    assert_eq!(t_cp2.ann_prefix_batches, 0);
    assert_eq!(t_cp2.wal_blob_fetches + t_cp2.wal_cache_hits, 13);
    let _ = store.take_gets();

    // End-to-end rebuild from watermark when a writer fence leaves a slot gap (15 -> 17).
    let mut fenced_wal = extended_after_compact.clone();
    fenced_wal.push(make_batch(
        &store,
        &id,
        17,
        16,
        vec![upsert_mutation("doc-16", 16.0)],
        "fence",
    ));
    let fenced_snap = Snapshot {
        schema: test_schema(),
        cursor: 16,
        wal_floor: 1,
        manifest: Some(cp1.manifest.clone()),
        slot_cut: Some(test_cut(&id, "cut-fenced", 17, 2)),
        wal: fenced_wal,
    };
    let mut t_fenced = MaterializationTiming::default();
    let overlay_fenced = cache
        .ann_overlay(&store, &cp1, &fenced_snap, &budget, Some(&mut t_fenced))
        .await
        .unwrap();
    assert_eq!(t_fenced.ann_prefix_batches, 0);
    assert_eq!(store.take_gets(), 1);
    assert_eq!(t_fenced.wal_blob_fetches + t_fenced.wal_cache_hits, 14);
    assert_eq!(overlay_fenced.records["doc-16"].sequence, 16);

    // End-to-end rebuild from watermark when an earlier WalRef changes digest/content.
    let mut rewritten_wal = all_wal[2..].to_vec();
    rewritten_wal[0] = make_batch(
        &store,
        &id,
        3,
        3,
        vec![upsert_mutation("doc-3", 33.0)],
        "rewritten",
    );
    let rewritten_snap = Snapshot {
        schema: test_schema(),
        cursor: 14,
        wal_floor: 0,
        manifest: Some(cp1.manifest.clone()),
        slot_cut: Some(test_cut(&id, "cut-rewritten", 14, 1)),
        wal: rewritten_wal,
    };
    let mut t_rewritten = MaterializationTiming::default();
    let overlay_rewritten = cache
        .ann_overlay(
            &store,
            &cp1,
            &rewritten_snap,
            &budget,
            Some(&mut t_rewritten),
        )
        .await
        .unwrap();
    assert_eq!(t_rewritten.ann_prefix_batches, 0);
    assert_eq!(store.take_gets(), 1);
    assert_eq!(
        t_rewritten.wal_blob_fetches + t_rewritten.wal_cache_hits,
        12
    );
    assert_eq!(overlay_rewritten.records["doc-3"].document.vector[0], 33.0);

    // Distinct WalRef digests with identical checkpoint, terminal_slot, cursor, and WAL suffix
    // length must emit distinct "replayed" inventory keys and not falsely deduplicate across readers.
    let mut cache_orig = SnapshotCache::new_with_replay_cache(
        8 * 1024 * 1024,
        Arc::new(super::cache_tests::NoopFactory),
        Arc::new(UnitObserver),
        true,
    );
    cache_orig.enable_append_replay();
    cache_orig
        .ann_overlay(&store, &cp1, &snap12, &budget, None)
        .await
        .unwrap();
    let mut cache_rewritten = SnapshotCache::new_with_replay_cache(
        8 * 1024 * 1024,
        Arc::new(super::cache_tests::NoopFactory),
        Arc::new(UnitObserver),
        true,
    );
    cache_rewritten.enable_append_replay();
    cache_rewritten
        .ann_overlay(&store, &cp1, &rewritten_snap, &budget, None)
        .await
        .unwrap();
    let _ = store.take_gets();
    let inv1 = cache_orig.resident_inventory();
    let inv2 = cache_rewritten.resident_inventory();
    let rep1: Vec<&ResidentCacheEntry> = inv1.iter().filter(|e| e.tier == "replayed").collect();
    let rep2: Vec<&ResidentCacheEntry> = inv2.iter().filter(|e| e.tier == "replayed").collect();
    assert_eq!(rep1.len(), 1);
    assert_eq!(rep2.len(), 1);
    assert!(
        rep1[0]
            .object_key
            .contains(":slot=14:cursor=14:wal_digest=")
    );
    assert!(
        rep2[0]
            .object_key
            .contains(":slot=14:cursor=14:wal_digest=")
    );
    assert_ne!(rep1[0].object_key, rep2[0].object_key);
    let replay_stats = compute_fleet_duplicate_stats(&[inv1, inv2])["replayed"];
    assert_eq!(replay_stats.unique_entries, 2);
    assert_eq!(replay_stats.duplicate_fraction, 0.0);

    // (e) evict_index and evict_tenant clear replayed entries.
    assert!(cache.evict_index(&id) > 0);
    let mut t_after_idx_evict = MaterializationTiming::default();
    let _ = cache
        .ann_overlay(&store, &cp1, &snap12, &budget, Some(&mut t_after_idx_evict))
        .await
        .unwrap();
    assert!(!t_after_idx_evict.ann_replay_cache_hit);
    assert_eq!(t_after_idx_evict.ann_prefix_batches, 0);
    assert_eq!(store.take_gets(), 12);

    assert!(cache.evict_tenant(&id.tenant) > 0);
    let mut t_after_tenant_evict = MaterializationTiming::default();
    let _ = cache
        .ann_overlay(
            &store,
            &cp1,
            &snap12,
            &budget,
            Some(&mut t_after_tenant_evict),
        )
        .await
        .unwrap();
    assert!(!t_after_tenant_evict.ann_replay_cache_hit);
    assert_eq!(t_after_tenant_evict.ann_prefix_batches, 0);
    assert_eq!(store.take_gets(), 12);
}

#[tokio::test]
async fn ann_overlay_prefix_spill_fallback_under_tight_per_tenant_cap() {
    let store = CountingWalStore::new();
    let id = test_index();
    // 128 KiB total -> 32 KiB replay budget; 8 KiB per-tenant -> 2 KiB replay cap for this tenant.
    let mut cache = SnapshotCache::new_with_replay_cache(
        128 * 1024,
        Arc::new(super::cache_tests::NoopFactory),
        Arc::new(UnitObserver),
        true,
    );
    cache.set_per_tenant_budget(8 * 1024);
    cache.enable_append_replay();
    let budget = SharedWalBatchBudget::new(Arc::new(UnitObserver));

    let cp = test_checkpoint(&id, 1, 0);
    let batch1 = make_batch(
        &store,
        &id,
        1,
        1,
        vec![upsert_mutation("doc-1", 1.0)],
        "small",
    );
    let snap1 = Snapshot {
        schema: test_schema(),
        cursor: 1,
        wal_floor: 0,
        manifest: Some(cp.manifest.clone()),
        slot_cut: Some(test_cut(&id, "cut-cap", 1, 1)),
        wal: vec![batch1.clone()],
    };
    let mut t1 = MaterializationTiming::default();
    let small = cache
        .ann_overlay(&store, &cp, &snap1, &budget, Some(&mut t1))
        .await
        .unwrap();
    assert_eq!(store.take_gets(), 1);
    assert_eq!(small.records.len(), 1);

    // Confirm small prefix fits inside the 2 KiB per-tenant cap.
    let mut t1_warm = MaterializationTiming::default();
    let small_warm = cache
        .ann_overlay(&store, &cp, &snap1, &budget, Some(&mut t1_warm))
        .await
        .unwrap();
    assert_eq!(store.take_gets(), 0);
    assert!(t1_warm.ann_replay_cache_hit);
    assert!(t1_warm.ann_replay_entry_bytes > 512 && t1_warm.ann_replay_entry_bytes <= 2048);
    assert!(TrackedArc::ptr_eq(&small, &small_warm));

    // Append an 8-document batch so the extended overlay exceeds the 2 KiB per-tenant cap.
    let large_mutations = (2..=9)
        .map(|i| upsert_mutation(&format!("doc-{i}"), i as f32))
        .collect();
    let batch2 = make_batch(&store, &id, 2, 2, large_mutations, "spill");
    let snap2 = Snapshot {
        schema: test_schema(),
        cursor: 9,
        wal_floor: 0,
        manifest: Some(cp.manifest.clone()),
        slot_cut: Some(test_cut(&id, "cut-cap", 2, 1)),
        wal: vec![batch1, batch2],
    };
    let mut t2 = MaterializationTiming::default();
    let spilled = cache
        .ann_overlay(&store, &cp, &snap2, &budget, Some(&mut t2))
        .await
        .unwrap();
    // Reused the small cached prefix cleanly, fetching only batch2, then bypassed caching the oversized overlay.
    assert_eq!(t2.ann_prefix_batches, 1);
    assert_eq!(store.take_gets(), 1);
    assert_eq!(spilled.records.len(), 9);
    assert_eq!(cache.replayed.as_ref().unwrap().len(), 1);

    // Repeating the oversized cut falls back cleanly without breaking prefix reuse of snap1.
    let mut t2_repeat = MaterializationTiming::default();
    let spilled_repeat = cache
        .ann_overlay(&store, &cp, &snap2, &budget, Some(&mut t2_repeat))
        .await
        .unwrap();
    assert!(!t2_repeat.ann_replay_cache_hit);
    assert_eq!(t2_repeat.ann_prefix_batches, 1);
    assert_eq!(t2_repeat.wal_blob_fetches + t2_repeat.wal_cache_hits, 1);
    assert_eq!(spilled_repeat.records.len(), 9);
}

#[test]
fn json_value_charge_covers_all_json_variants_without_allocating() {
    let obj = serde_json::json!({
        "flag": true,
        "empty": null,
        "num": 42,
        "str": "hello",
        "arr": [1, "ab", false],
    });
    assert_eq!(json_value_charge(&serde_json::Value::Null), 5);
    assert_eq!(json_value_charge(&serde_json::Value::Bool(true)), 5);
    assert_eq!(json_value_charge(&serde_json::json!(123)), 16);
    assert_eq!(json_value_charge(&serde_json::json!("hello")), 7);
    assert!(json_value_charge(&obj) > 40);
}

#[tokio::test]
async fn materialization_keys_uses_packed_manifest_and_caches_matched_pages() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct PackedKeyTestView {
        pages: Vec<(ObjectRef, &'static str, &'static str, Records)>,
        page_reads: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl ProtectedCheckpointView for PackedKeyTestView {
        fn packed(&self) -> bool {
            true
        }
        fn page_count(&self) -> usize {
            self.pages.len()
        }
        fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
            true
        }
        fn page_identity(&self, ordinal: usize) -> CanonicalPageIdentity<'_> {
            let (object, first, last, _) = &self.pages[ordinal];
            CanonicalPageIdentity {
                object: std::borrow::Cow::Borrowed(object),
                watermark: 1,
                first,
                last,
                bytes: object.bytes,
                summary: None,
            }
        }
        fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
            None
        }
        fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
            None
        }
        async fn read_page(&self, _: SnapshotReadRef<'_>, ordinal: usize) -> Result<Records> {
            self.page_reads.fetch_add(1, Ordering::SeqCst);
            Ok(self.pages[ordinal].3.clone())
        }
        async fn read_centroid_page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
        ) -> Result<CentroidPageData> {
            unreachable!()
        }
        async fn read_centroid_page_with_budget(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: &SharedDecodedCentroidPageBudget,
        ) -> Result<CentroidPageData> {
            unreachable!()
        }
        async fn read_rerank_page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
        ) -> Result<Vec<VersionedDocument>> {
            unreachable!()
        }
        async fn read_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _: usize,
            _: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            unreachable!()
        }
        async fn read_rerank_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            unreachable!()
        }
        async fn read_candidate_batch(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: s3v_index::Encoding,
        ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
            unreachable!()
        }
    }

    struct PackedKeyTestFactory {
        view: Arc<PackedKeyTestView>,
    }

    #[async_trait::async_trait]
    impl ProtectedCheckpointFactory for PackedKeyTestFactory {
        async fn original(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<(Records, Option<TextArchiveData>)> {
            unreachable!()
        }
        async fn records(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<(Records, u64)> {
            unreachable!()
        }
        async fn keys(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
            _: &BTreeSet<&str>,
        ) -> Result<Records> {
            panic!("packed Materialization::Keys fast path should bypass factory::keys");
        }
        async fn page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
            _: &str,
            _: usize,
            _: &BTreeSet<&str>,
        ) -> Result<Records> {
            unreachable!()
        }
        async fn open_view(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<ProtectedView> {
            Ok(self.view.clone())
        }
    }

    let make_rec = |k: &str, seq: u64| VersionedDocument {
        sequence: seq,
        document: Document {
            key: k.into(),
            vector: vec![seq as f32, 0.0],
            metadata: BTreeMap::new(),
            text: None,
        },
    };
    let obj = |ordinal: usize| ObjectRef {
        key: format!("page-{ordinal}"),
        sha256: format!("sha-{ordinal}"),
        bytes: 64,
    };
    let view = Arc::new(PackedKeyTestView {
        pages: vec![
            (
                obj(0),
                "a",
                "b",
                BTreeMap::from([
                    ("a".into(), make_rec("a", 1)),
                    ("b".into(), make_rec("b", 2)),
                ]),
            ),
            (
                obj(1),
                "c",
                "d",
                BTreeMap::from([
                    ("c".into(), make_rec("c", 3)),
                    ("d".into(), make_rec("d", 4)),
                ]),
            ),
            (
                obj(2),
                "e",
                "f",
                BTreeMap::from([
                    ("e".into(), make_rec("e", 5)),
                    ("f".into(), make_rec("f", 6)),
                ]),
            ),
        ],
        page_reads: AtomicUsize::new(0),
    });
    let factory = Arc::new(PackedKeyTestFactory { view: view.clone() });
    let mut cache = SnapshotCache::new(1024 * 1024, factory.clone(), Arc::new(UnitObserver));
    cache.share_checkpoint_loads(true);
    let id = test_index();
    let snapshot = Snapshot {
        schema: test_schema(),
        cursor: 6,
        wal_floor: 6,
        manifest: Some(ManifestRef {
            format_version: 1,
            generation: 1,
            indexed_through: 6,
            object: ObjectRef {
                key: "manifest".into(),
                sha256: "m".into(),
                bytes: 64,
            },
        }),
        slot_cut: None,
        wal: Vec::new(),
    };
    let store = CountingWalStore::new();
    let cpu = Arc::new(Semaphore::new(4));
    let budget = SharedWalBatchBudget::new(Arc::new(UnitObserver));
    let keys = vec!["a".to_string(), "f".to_string()];

    let first = materialize_vector_keys(
        &store,
        factory.as_ref(),
        &id,
        snapshot.clone(),
        cpu.clone(),
        &keys,
        Some(&cache),
        &budget,
        None,
    )
    .await
    .unwrap();
    assert_eq!(first.records.len(), 2);
    assert!(first.records.contains_key("a") && first.records.contains_key("f"));
    assert_eq!(view.page_reads.load(Ordering::SeqCst), 2);

    let second = materialize_vector_keys(
        &store,
        factory.as_ref(),
        &id,
        snapshot,
        cpu,
        &keys,
        Some(&cache),
        &budget,
        None,
    )
    .await
    .unwrap();
    assert_eq!(second.records.len(), 2);
    assert_eq!(view.page_reads.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn compact_candidates_and_rerank_pages_cache_hits_eviction_and_zero_budget() {
    use s3v_index::Encoding;
    use s3v_index::centroid_blocks::Cluster;
    use std::sync::atomic::AtomicUsize;

    struct LocalBatch(Vec<u8>);

    impl ProtectedCandidateBatch for LocalBatch {
        fn frames(&self, _: usize) -> Result<Vec<(usize, CandidateFrame<'_>)>> {
            Ok(vec![(
                0,
                CandidateFrame::from_plaintext(&self.0, Encoding::Int8),
            )])
        }
    }

    struct LocalFactory;

    #[async_trait::async_trait]
    impl ProtectedCheckpointFactory for LocalFactory {
        async fn original(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<(Records, Option<TextArchiveData>)> {
            unreachable!()
        }
        async fn records(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<(Records, u64)> {
            unreachable!()
        }
        async fn keys(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
            _: &BTreeSet<&str>,
        ) -> Result<Records> {
            unreachable!()
        }
        async fn page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
            _: &str,
            _: usize,
            _: &BTreeSet<&str>,
        ) -> Result<Records> {
            unreachable!()
        }
        async fn open_view(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<ProtectedView> {
            unreachable!()
        }
    }

    struct CachedCompactView {
        id: IndexId,
        schema: IndexSchema,
        payload: Bytes,
        records: Records,
        candidate_reads: AtomicUsize,
        rerank_reads: AtomicUsize,
        workspace_rerank_reads: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl ProtectedCheckpointView for CachedCompactView {
        fn packed(&self) -> bool {
            true
        }
        fn page_count(&self) -> usize {
            1
        }
        fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
            true
        }
        fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
            unreachable!()
        }
        fn clusters(&self) -> Option<&[Cluster]> {
            None
        }
        fn compact_encoding(&self) -> Option<Encoding> {
            Some(Encoding::Int8)
        }
        async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
            unreachable!()
        }
        async fn read_centroid_page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
        ) -> Result<CentroidPageData> {
            unreachable!()
        }
        async fn read_centroid_page_with_budget(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: &SharedDecodedCentroidPageBudget,
        ) -> Result<CentroidPageData> {
            unreachable!()
        }
        async fn read_rerank_page(
            &self,
            _: SnapshotReadRef<'_>,
            reference: &ObjectRef,
        ) -> Result<Vec<VersionedDocument>> {
            assert_eq!(reference.key, "rerank-0");
            self.rerank_reads
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(self.records.values().cloned().collect())
        }
        async fn read_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _: usize,
            _: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            unreachable!()
        }
        async fn read_rerank_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            reference: &ObjectRef,
            workspace: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            assert_eq!(reference.key, "rerank-0");
            self.workspace_rerank_reads
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let page = s3v_format::checkpoint::encode_packed_pages(
                &self.id,
                &self.schema,
                2,
                self.records.values(),
            )
            .unwrap()
            .pop()
            .unwrap()
            .0;
            let stats =
                s3v_format::checkpoint::inspect_packed_records(&page, &self.id, &self.schema, 2)
                    .unwrap();
            let reservation = workspace.retain_page_records(
                stats,
                2,
                compact_workspace::CompactPageKind::LocalRerank,
            )?;
            Ok(CompactPageRecords::new(self.records.clone(), reservation))
        }
        async fn read_candidate_batch(
            &self,
            _: SnapshotReadRef<'_>,
            reference: &ObjectRef,
            encoding: Encoding,
        ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
            assert_eq!(reference.key, "cand-0");
            assert_eq!(encoding, Encoding::Int8);
            self.candidate_reads
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(Arc::new(LocalBatch(self.payload.to_vec())))
        }
    }

    let id = IndexId {
        tenant: "t-compact".into(),
        index: "idx-compact".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    let doc_a = VersionedDocument {
        sequence: 1,
        document: Document {
            key: "a".into(),
            vector: vec![0.0, 0.0],
            metadata: BTreeMap::new(),
            text: None,
        },
    };
    let doc_b = VersionedDocument {
        sequence: 2,
        document: Document {
            key: "b".into(),
            vector: vec![5.0, 5.0],
            metadata: BTreeMap::new(),
            text: None,
        },
    };
    let records = BTreeMap::from([("a".into(), doc_a.clone()), ("b".into(), doc_b.clone())]);
    let payload = s3v_index::compact_candidates::encode(
        Encoding::Int8,
        &[0.0, 0.0],
        2,
        [(0, &doc_a), (0, &doc_b)],
    )
    .unwrap();
    let view = CachedCompactView {
        id: id.clone(),
        schema: schema.clone(),
        payload,
        records,
        candidate_reads: AtomicUsize::new(0),
        rerank_reads: AtomicUsize::new(0),
        workspace_rerank_reads: AtomicUsize::new(0),
    };
    let cluster = Cluster {
        center: vec![0.0, 0.0],
        pages: vec![ObjectRef {
            key: "cand-0".into(),
            sha256: "c".repeat(64),
            bytes: 256,
        }],
        encoding: Some(Encoding::Int8),
        rerank_pages: vec![ObjectRef {
            key: "rerank-0".into(),
            sha256: "r".repeat(64),
            bytes: 256,
        }],
        filter_terms: None,
        filter_hints: None,
        colocated_rerank: false,
        columnar_rerank_meta: Vec::new(),
        posting_row_offsets: Vec::new(),
        rerank_range_descriptors: Vec::new(),
    };
    let key = CheckpointKey::new(
        id.clone(),
        schema,
        ManifestRef {
            format_version: 1,
            generation: 1,
            indexed_through: 2,
            object: ObjectRef {
                key: "manifest".into(),
                sha256: "m".repeat(64),
                bytes: 64,
            },
        },
    );
    let store = CountingWalStore::new();
    let cpu = Arc::new(Semaphore::new(2));
    let workspace =
        SharedCompactWorkspaceBudget::with_capacity(4 * 1024 * 1024, Arc::new(UnitObserver))
            .unwrap();
    let mut cache = SnapshotCache::new_with_replay_cache(
        4 * 1024 * 1024,
        Arc::new(LocalFactory),
        Arc::new(UnitObserver),
        true,
    );
    cache.share_checkpoint_loads(true);

    let clusters = [&cluster];
    async fn run_compact(
        store: &CountingWalStore,
        c: &SnapshotCache,
        cpu: &Arc<Semaphore>,
        workspace: &SharedCompactWorkspaceBudget,
        key: &CheckpointKey,
        view: &CachedCompactView,
        clusters: &[&Cluster],
    ) -> Result<(Vec<crate::SearchHit>, Arc<Records>)> {
        search_compact_pages(
            store,
            c,
            cpu.clone(),
            workspace,
            key,
            view,
            Encoding::Int8,
            clusters,
            crate::CentroidQuery {
                vector: &[0.0, 0.0],
                top_k: 2,
                probes: 1,
                filter: None,
            },
            Some(2),
            Records::new(),
            &BTreeSet::new(),
        )
        .await
    }

    let (hits1, _) = run_compact(&store, &cache, &cpu, &workspace, &key, &view, &clusters)
        .await
        .unwrap();
    assert_eq!(hits1[0].key, "a");
    assert_eq!(
        view.candidate_reads
            .load(std::sync::atomic::Ordering::SeqCst),
        1
    );
    assert_eq!(
        view.rerank_reads.load(std::sync::atomic::Ordering::SeqCst),
        1
    );

    // Warm query hits both compact_candidates and compact_rerank_pages with zero new reads.
    let (hits2, _) = run_compact(&store, &cache, &cpu, &workspace, &key, &view, &clusters)
        .await
        .unwrap();
    assert_eq!(hits2, hits1);
    assert_eq!(
        view.candidate_reads
            .load(std::sync::atomic::Ordering::SeqCst),
        1
    );
    assert_eq!(
        view.rerank_reads.load(std::sync::atomic::Ordering::SeqCst),
        1
    );

    // Index eviction forces re-fetch on next query.
    assert_eq!(cache.evict_index(&id), 2);
    run_compact(&store, &cache, &cpu, &workspace, &key, &view, &clusters)
        .await
        .unwrap();
    assert_eq!(
        view.candidate_reads
            .load(std::sync::atomic::Ordering::SeqCst),
        2
    );
    assert_eq!(
        view.rerank_reads.load(std::sync::atomic::Ordering::SeqCst),
        2
    );

    // Tenant eviction clears both caches cleanly too.
    assert_eq!(cache.evict_tenant(&id.tenant), 2);
    run_compact(&store, &cache, &cpu, &workspace, &key, &view, &clusters)
        .await
        .unwrap();
    assert_eq!(
        view.candidate_reads
            .load(std::sync::atomic::Ordering::SeqCst),
        3
    );
    assert_eq!(
        view.rerank_reads.load(std::sync::atomic::Ordering::SeqCst),
        3
    );

    // Zero-budget cache strictly bypasses caching and keeps zero resident entries.
    let uncached = SnapshotCache::new(0, Arc::new(LocalFactory), Arc::new(UnitObserver));
    run_compact(&store, &uncached, &cpu, &workspace, &key, &view, &clusters)
        .await
        .unwrap();
    run_compact(&store, &uncached, &cpu, &workspace, &key, &view, &clusters)
        .await
        .unwrap();
    assert_eq!(
        view.candidate_reads
            .load(std::sync::atomic::Ordering::SeqCst),
        5
    );
    assert_eq!(
        view.workspace_rerank_reads
            .load(std::sync::atomic::Ordering::SeqCst),
        2
    );
}

#[tokio::test]
async fn compact_misses_coalesce_without_holding_read_semaphore_and_enforce_bounded_cpu_wait() {
    use s3v_index::Encoding;
    use s3v_index::centroid_blocks::Cluster;
    use tokio::sync::Notify;

    struct LocalBatch(Vec<u8>);

    impl ProtectedCandidateBatch for LocalBatch {
        fn frames(&self, _: usize) -> Result<Vec<(usize, CandidateFrame<'_>)>> {
            Ok(vec![(
                0,
                CandidateFrame::from_plaintext(&self.0, Encoding::Int8),
            )])
        }
    }

    struct LocalFactory;

    #[async_trait::async_trait]
    impl ProtectedCheckpointFactory for LocalFactory {
        async fn original(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<(Records, Option<TextArchiveData>)> {
            unreachable!()
        }
        async fn records(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<(Records, u64)> {
            unreachable!()
        }
        async fn keys(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
            _: &BTreeSet<&str>,
        ) -> Result<Records> {
            unreachable!()
        }
        async fn page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
            _: &str,
            _: usize,
            _: &BTreeSet<&str>,
        ) -> Result<Records> {
            unreachable!()
        }
        async fn open_view(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<ProtectedView> {
            unreachable!()
        }
    }

    struct CoalescingCompactView {
        schema: IndexSchema,
        payload: Bytes,
        records: Records,
        candidate_reads: AtomicUsize,
        rerank_reads: AtomicUsize,
        cand_release: Notify,
        rerank_release: Notify,
        pause_candidates: std::sync::atomic::AtomicBool,
        pause_rerank: std::sync::atomic::AtomicBool,
    }

    #[async_trait::async_trait]
    impl ProtectedCheckpointView for CoalescingCompactView {
        fn packed(&self) -> bool {
            true
        }
        fn page_count(&self) -> usize {
            1
        }
        fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
            true
        }
        fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
            unreachable!()
        }
        fn clusters(&self) -> Option<&[Cluster]> {
            None
        }
        fn compact_encoding(&self) -> Option<Encoding> {
            Some(Encoding::Int8)
        }
        async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
            unreachable!()
        }
        async fn read_centroid_page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
        ) -> Result<CentroidPageData> {
            unreachable!()
        }
        async fn read_centroid_page_with_budget(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: &SharedDecodedCentroidPageBudget,
        ) -> Result<CentroidPageData> {
            unreachable!()
        }
        async fn read_rerank_page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
        ) -> Result<Vec<VersionedDocument>> {
            self.rerank_reads
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            while self.pause_rerank.load(std::sync::atomic::Ordering::SeqCst) {
                let released = self.rerank_release.notified();
                if !self.pause_rerank.load(std::sync::atomic::Ordering::SeqCst) {
                    break;
                }
                released.await;
            }
            Ok(self.records.values().cloned().collect())
        }
        async fn read_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _: usize,
            _: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            unreachable!()
        }
        async fn read_rerank_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            unreachable!()
        }
        async fn read_candidate_batch(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            encoding: Encoding,
        ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
            assert_eq!(encoding, Encoding::Int8);
            self.candidate_reads
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            while self
                .pause_candidates
                .load(std::sync::atomic::Ordering::SeqCst)
            {
                let released = self.cand_release.notified();
                if !self
                    .pause_candidates
                    .load(std::sync::atomic::Ordering::SeqCst)
                {
                    break;
                }
                released.await;
            }
            let _ = self.schema.dimension;
            Ok(Arc::new(LocalBatch(self.payload.to_vec())))
        }
    }

    let id = IndexId {
        tenant: "tenant".into(),
        index: "compact-coalesce".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    let doc_a = VersionedDocument {
        sequence: 1,
        document: Document {
            key: "a".into(),
            vector: vec![0.0, 0.0],
            metadata: BTreeMap::new(),
            text: None,
        },
    };
    let doc_b = VersionedDocument {
        sequence: 2,
        document: Document {
            key: "b".into(),
            vector: vec![5.0, 5.0],
            metadata: BTreeMap::new(),
            text: None,
        },
    };
    let mut records = Records::new();
    records.insert("a".into(), doc_a.clone());
    records.insert("b".into(), doc_b.clone());
    let payload = s3v_index::compact_candidates::encode(
        Encoding::Int8,
        &[0.0, 0.0],
        2,
        [(0, &doc_a), (0, &doc_b)],
    )
    .unwrap();
    let view = Arc::new(CoalescingCompactView {
        schema: schema.clone(),
        payload,
        records,
        candidate_reads: AtomicUsize::new(0),
        rerank_reads: AtomicUsize::new(0),
        cand_release: Notify::new(),
        rerank_release: Notify::new(),
        pause_candidates: std::sync::atomic::AtomicBool::new(true),
        pause_rerank: std::sync::atomic::AtomicBool::new(true),
    });
    let cluster = Cluster {
        center: vec![0.0, 0.0],
        pages: vec![ObjectRef {
            key: "cand-0".into(),
            sha256: "c".repeat(64),
            bytes: 256,
        }],
        encoding: Some(Encoding::Int8),
        rerank_pages: vec![ObjectRef {
            key: "rerank-0".into(),
            sha256: "r".repeat(64),
            bytes: 256,
        }],
        filter_terms: None,
        filter_hints: None,
        colocated_rerank: false,
        columnar_rerank_meta: Vec::new(),
        posting_row_offsets: Vec::new(),
        rerank_range_descriptors: Vec::new(),
    };
    let key = CheckpointKey::new(
        id,
        schema,
        ManifestRef {
            format_version: 1,
            generation: 1,
            indexed_through: 2,
            object: ObjectRef {
                key: "manifest".into(),
                sha256: "m".repeat(64),
                bytes: 64,
            },
        },
    );
    let store = Arc::new(CountingWalStore::new());
    let cpu = Arc::new(Semaphore::new(3));
    let workspace =
        SharedCompactWorkspaceBudget::with_capacity(4 * 1024 * 1024, Arc::new(UnitObserver))
            .unwrap();
    // centroid_read_window=1 leaves only 1 centroid_reads permit; if waiters held centroid_reads
    // while awaiting the single flight, 3 concurrent queries would deadlock.
    let mut cache = SnapshotCache::new_with_replay_cache(
        4 * 1024 * 1024,
        Arc::new(LocalFactory),
        Arc::new(UnitObserver),
        true,
    )
    .with_centroid_read_window(1);
    cache.share_checkpoint_loads(true);
    let cache = Arc::new(cache);

    let mut handles = Vec::new();
    for _ in 0..3 {
        let store = Arc::clone(&store);
        let cache = Arc::clone(&cache);
        let cpu = Arc::clone(&cpu);
        let workspace = workspace.clone();
        let key = key.clone();
        let view = Arc::clone(&view);
        let cluster = cluster.clone();
        handles.push(tokio::spawn(async move {
            let clusters = [&cluster];
            search_compact_pages(
                store.as_ref(),
                &cache,
                cpu,
                &workspace,
                &key,
                view.as_ref(),
                Encoding::Int8,
                &clusters,
                crate::CentroidQuery {
                    vector: &[0.0, 0.0],
                    top_k: 2,
                    probes: 1,
                    filter: None,
                },
                Some(2),
                Records::new(),
                &BTreeSet::new(),
            )
            .await
        }));
    }

    async fn wait_within(label: &str, mut ready: impl FnMut() -> bool) {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while !ready() {
            assert!(
                tokio::time::Instant::now() < deadline,
                "timed out waiting for {label}"
            );
            tokio::task::yield_now().await;
        }
    }

    wait_within("initial candidate read", || {
        view.candidate_reads
            .load(std::sync::atomic::Ordering::SeqCst)
            >= 1
    })
    .await;
    wait_within("2 candidate coalescing waiters", || {
        cache.compact_candidate_loads.telemetry().active_waiters >= 2
    })
    .await;
    view.pause_candidates
        .store(false, std::sync::atomic::Ordering::SeqCst);
    view.cand_release.notify_waiters();

    wait_within("initial rerank read", || {
        view.rerank_reads.load(std::sync::atomic::Ordering::SeqCst) >= 1
    })
    .await;
    wait_within("2 rerank coalescing waiters", || {
        cache.compact_rerank_loads.telemetry().active_waiters >= 2
    })
    .await;
    view.pause_rerank
        .store(false, std::sync::atomic::Ordering::SeqCst);
    view.rerank_release.notify_waiters();

    for handle in handles {
        let (hits, _) = handle.await.unwrap().unwrap();
        assert_eq!(hits[0].key, "a");
    }
    assert_eq!(
        view.candidate_reads
            .load(std::sync::atomic::Ordering::SeqCst),
        1
    );
    assert_eq!(
        view.rerank_reads.load(std::sync::atomic::Ordering::SeqCst),
        1
    );
    assert_eq!(cache.compact_candidate_loads.telemetry().overlaps, 2);
    assert_eq!(cache.compact_rerank_loads.telemetry().overlaps, 2);

    // Exhausted CPU with zero wait fails closed immediately instead of hanging in scoring.
    let single_cpu = Arc::new(Semaphore::new(1));
    let held_cpu = single_cpu.clone().acquire_owned().await.unwrap();
    let clusters = [&cluster];
    let err = search_compact_pages(
        store.as_ref(),
        &cache,
        single_cpu.clone(),
        &workspace,
        &key,
        view.as_ref(),
        Encoding::Int8,
        &clusters,
        crate::CentroidQuery {
            vector: &[0.0, 0.0],
            top_k: 2,
            probes: 1,
            filter: None,
        },
        Some(2),
        Records::new(),
        &BTreeSet::new(),
    )
    .await
    .unwrap_err();
    assert!(matches!(err, Error::Capacity(_)));

    // Bounded CPU wait succeeds once permit is released within budget.
    let releaser = tokio::spawn(async move {
        tokio::task::yield_now().await;
        drop(held_cpu);
    });
    let (hits, _) = with_materialized_read_cpu_wait(
        Duration::from_secs(1),
        search_compact_pages(
            store.as_ref(),
            &cache,
            single_cpu,
            &workspace,
            &key,
            view.as_ref(),
            Encoding::Int8,
            &clusters,
            crate::CentroidQuery {
                vector: &[0.0, 0.0],
                top_k: 2,
                probes: 1,
                filter: None,
            },
            Some(2),
            Records::new(),
            &BTreeSet::new(),
        ),
    )
    .await
    .unwrap();
    assert_eq!(hits[0].key, "a");
    releaser.await.unwrap();
}

#[test]
fn compact_wave_scratch_enforces_byte_budget_and_drops_under_pool_pressure() {
    use super::cache_tests::NoopFactory;
    use super::compact_search::CompactWaveScratch;
    use s3v_index::Encoding;

    let budget = 64 * 1024usize;
    let cache = SnapshotCache::new(budget, Arc::new(NoopFactory), Arc::new(UnitObserver));

    // Both table-based and cluster-scratch-backed variants account retained bytes accurately.
    let rabitq_scratch = CompactWaveScratch::new(Encoding::RaBitQ, true, 128);
    let int8_scratch = CompactWaveScratch::new(Encoding::Int8, false, 128);
    assert!(rabitq_scratch.retained_bytes() > 0);
    assert!(int8_scratch.retained_bytes() > 0);

    cache.checkin_compact_wave_scratch(rabitq_scratch);
    let first_retained = cache.stats().scratch_retained_bytes;
    assert!(first_retained > 0);

    let reused = cache.checkout_compact_wave_scratch(Encoding::RaBitQ, true, 128);
    assert_eq!(cache.stats().scratch_retained_bytes, 0);
    drop(reused);

    // Filling up to MAX_COMPACT_WAVE_SCRATCH_POOL with ~600 KiB retained per scratch hits the
    // 32 MiB byte budget before reaching 64 pooled entries.
    let mut single_bytes = 0usize;
    let mut admitted_expected = 0usize;
    for _ in 0..64 {
        let mut s = CompactWaveScratch::new(Encoding::RaBitQ, true, 4096);
        s.reserve_ranked_for_test(16_384);
        s.reserve_eligible_mask_words_for_test(16_384);
        s.reserve_targets_for_test(1_024);
        s.reserve_f32_buf_for_test(8_192);
        single_bytes = s.retained_bytes();
        assert!(single_bytes > 512 * 1024);
        cache.checkin_compact_wave_scratch(s);
        if admitted_expected.saturating_add(single_bytes) <= 32 * 1024 * 1024 {
            admitted_expected += single_bytes;
        }
    }
    let after_budget = cache.stats().scratch_retained_bytes;
    assert_eq!(after_budget, admitted_expected);
    assert!(after_budget > 31 * 1024 * 1024);
    assert!(after_budget <= 32 * 1024 * 1024);
    assert!(admitted_expected / single_bytes < 64);

    // Drain pooled scratches cleanly.
    let drained_count = admitted_expected / single_bytes;
    for _ in 0..drained_count {
        let _ = cache.checkout_compact_wave_scratch(Encoding::Int8, false, 128);
    }
    assert_eq!(cache.stats().scratch_retained_bytes, 0);

    // Under >= 7/8 byte_pool pressure (56 KiB of 64 KiB), incoming idle scratch is dropped.
    let pressure_bytes = budget - budget / 8;
    assert!(
        cache
            .byte_pool
            .try_reserve(super::read_cache::PoolEvictionTier::Bulk, pressure_bytes)
    );
    assert!(cache.stats().total_bytes >= pressure_bytes);

    cache.checkin_compact_wave_scratch(int8_scratch);
    assert_eq!(cache.stats().scratch_retained_bytes, 0);
    cache
        .byte_pool
        .release(super::read_cache::PoolEvictionTier::Bulk, pressure_bytes);
}

#[test]
fn compact_wave_scratch_retained_bytes_tracks_mixed_int8_and_one_bit_reuse() {
    use super::compact_search::CompactWaveScratch;
    use s3v_index::Encoding;
    use s3v_proto::{Document, Metric, VersionedDocument};

    let dimension = 64usize;
    let center = vec![0.0_f64; dimension];
    let query = vec![1.0_f32; dimension];
    let doc = VersionedDocument {
        sequence: 1,
        document: Document {
            key: "k1".into(),
            vector: vec![1.0_f32; dimension],
            metadata: BTreeMap::new(),
            text: None,
        },
    };
    let int8_payload = s3v_index::compact_candidates::encode_with_metric(
        Encoding::Int8,
        Metric::Euclidean,
        &center,
        dimension,
        [(0_u32, &doc)],
    )
    .unwrap();
    let one_bit_payload = s3v_index::compact_candidates::encode_with_metric(
        Encoding::OneBit,
        Metric::Euclidean,
        &center,
        dimension,
        [(0_u32, &doc)],
    )
    .unwrap();
    let int8_page =
        s3v_index::compact_candidates::decode_owned(&int8_payload, Encoding::Int8, dimension)
            .unwrap();
    let one_bit_page =
        s3v_index::compact_candidates::decode_owned(&one_bit_payload, Encoding::OneBit, dimension)
            .unwrap();

    let mut scratch = CompactWaveScratch::new(Encoding::Int8, false, dimension);
    let initial_cluster_bytes = scratch.cluster_scratch_retained_bytes();
    let initial_total_bytes = scratch.retained_bytes();
    assert!(initial_cluster_bytes > 0);

    let int8_hits = scratch
        .score_owned_page_for_test(
            Encoding::Int8,
            dimension,
            Some(&center),
            Metric::Euclidean,
            &query,
            None,
            None,
            None,
            &int8_page,
        )
        .unwrap();
    assert_eq!(int8_hits.len(), 1);
    let after_int8_cluster_bytes = scratch.cluster_scratch_retained_bytes();
    let after_int8_total_bytes = scratch.retained_bytes();
    assert!(after_int8_cluster_bytes >= initial_cluster_bytes);
    assert!(after_int8_total_bytes >= initial_total_bytes);

    scratch.prepare_for_search(Encoding::OneBit, false, dimension);
    let one_bit_hits = scratch
        .score_owned_page_for_test(
            Encoding::OneBit,
            dimension,
            Some(&center),
            Metric::Euclidean,
            &query,
            None,
            None,
            None,
            &one_bit_page,
        )
        .unwrap();
    assert_eq!(one_bit_hits.len(), 1);
    let after_one_bit_cluster_bytes = scratch.cluster_scratch_retained_bytes();
    let after_one_bit_total_bytes = scratch.retained_bytes();
    assert!(
        after_one_bit_cluster_bytes > after_int8_cluster_bytes,
        "mixed Int8 -> OneBit reuse must account combined vector capacities ({after_int8_cluster_bytes} -> {after_one_bit_cluster_bytes})"
    );
    assert_eq!(
        after_one_bit_total_bytes - after_int8_total_bytes,
        after_one_bit_cluster_bytes - after_int8_cluster_bytes
    );
}

#[tokio::test]
async fn ann_overlay_with_cpu_coalesces_misses_survives_cancel_and_acquires_wal_replay_permit() {
    struct GatedWalStore {
        payloads: HashMap<(String, String), Bytes>,
        gets: AtomicUsize,
        gate_key: String,
        entered: Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
        release: tokio::sync::Mutex<Option<tokio::sync::oneshot::Receiver<()>>>,
    }
    #[async_trait::async_trait]
    impl SnapshotRead for GatedWalStore {
        async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
            self.gets.fetch_add(1, Ordering::SeqCst);
            let entered_tx = if reference.key == self.gate_key {
                self.entered.lock().unwrap().take()
            } else {
                None
            };
            if let Some(tx) = entered_tx {
                let _ = tx.send(());
                if let Some(rx) = self.release.lock().await.take() {
                    let _ = rx.await;
                }
            }
            self.payloads
                .get(&(reference.key.clone(), reference.sha256.clone()))
                .cloned()
                .ok_or_else(|| Error::Corrupt(format!("missing {}", reference.key)))
        }
    }
    struct PermitRecorder {
        events: Mutex<Vec<(&'static str, &'static str)>>,
    }
    impl SnapshotObserver for PermitRecorder {
        fn observe_checkpoint_load(&self, _: &'static str) {}
        fn observe_centroid_page_lookup(&self, _: bool) {}
        fn observe_centroid_page_read(&self, _: usize) {}
        fn observe_compact_page_read(&self, _: &'static str) {}
        fn observe_filtered_page_lookup(&self, _: bool) {}
        fn observe_centroid_query_route(&self, _: &'static str) {}
        fn observe_cpu_permit_event(&self, stage: &'static str, outcome: &'static str) {
            self.events.lock().unwrap().push((stage, outcome));
        }
    }

    for cancel_leader in [false, true] {
        let id = test_index();
        let cp = test_checkpoint(&id, 1, 0);
        let setup_store = CountingWalStore::new();
        let wal: Vec<WalRef> = (1..=4)
            .map(|seq| {
                make_batch(
                    &setup_store,
                    &id,
                    seq,
                    seq,
                    vec![upsert_mutation(&format!("doc-{seq}"), seq as f32)],
                    "coalesce",
                )
            })
            .collect();
        let snap = Snapshot {
            schema: test_schema(),
            cursor: 4,
            wal_floor: 0,
            manifest: Some(cp.manifest.clone()),
            slot_cut: Some(test_cut(&id, "cut-c", 4, 1)),
            wal: wal.clone(),
        };
        let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = tokio::sync::oneshot::channel();
        let store = GatedWalStore {
            payloads: setup_store.payloads.lock().unwrap().clone(),
            gets: AtomicUsize::new(0),
            gate_key: wal[0].object.key.clone(),
            entered: Mutex::new(Some(entered_tx)),
            release: tokio::sync::Mutex::new(Some(release_rx)),
        };
        let obs = Arc::new(PermitRecorder {
            events: Mutex::new(Vec::new()),
        });
        let budget = SharedWalBatchBudget::new(obs.clone());
        let cache = SnapshotCache::new_with_replay_cache(
            8 * 1024 * 1024,
            Arc::new(crate::snapshot::cache_tests::NoopFactory),
            obs.clone(),
            true,
        );
        let cpu = Arc::new(Semaphore::new(4));

        let mut leader =
            Box::pin(cache.ann_overlay_with_cpu(&store, &cp, &snap, &budget, Some(&cpu), None));
        assert!(futures::poll!(&mut leader).is_pending());
        entered_rx.await.unwrap();

        let mut followers = Vec::new();
        for _ in 0..3 {
            let mut f =
                Box::pin(cache.ann_overlay_with_cpu(&store, &cp, &snap, &budget, Some(&cpu), None));
            assert!(futures::poll!(&mut f).is_pending());
            followers.push(f);
        }

        let primary = if cancel_leader {
            drop(leader);
            drop(release_tx);
            let mut out = None;
            for f in followers {
                let res = f.await.unwrap();
                assert_eq!(res.records.len(), 4);
                out = Some(res);
            }
            out.unwrap()
        } else {
            release_tx.send(()).unwrap();
            let first = leader.await.unwrap();
            for f in followers {
                let res = f.await.unwrap();
                assert!(TrackedArc::ptr_eq(&first, &res));
            }
            first
        };
        assert_eq!(primary.records.len(), 4);
        let expected_gets = if cancel_leader { 5 } else { 4 };
        assert_eq!(
            store.gets.load(Ordering::SeqCst),
            expected_gets,
            "cancel_leader={cancel_leader} must coalesce concurrent ann_overlay builds"
        );
        let events = obs.events.lock().unwrap().clone();
        assert_eq!(
            events.iter().filter(|(s, _)| *s == "wal_replay").count(),
            1,
            "expected exactly one wal_replay permit acquisition for 4-batch overlay, got {events:?}"
        );
        assert_eq!(
            cache.ann_overlay_flights.lock().unwrap().len(),
            0,
            "flight map must be empty after all participants drop"
        );
    }
}
