use super::*;

#[test]
fn shard_target_indices_filters_dedups_and_bounds() {
    assert_eq!(shard_target_indices(4, None), vec![0, 1, 2, 3]);
    assert!(shard_target_indices(0, None).is_empty());
    assert!(shard_target_indices(4, Some(&[])).is_empty());
    assert_eq!(
        shard_target_indices(4, Some(&[3, 1, 3, 9, 0])),
        vec![0, 1, 3]
    );
    assert!(shard_target_indices(4, Some(&[8, 9])).is_empty());
    assert_eq!(
        shard_target_indices(6, Some(&[5, 2, 4, 2, 0, 5, 6, 100])),
        vec![0, 2, 4, 5]
    );
}

#[test]
fn remaining_shard_indices_handles_inline_and_heap_bitsets() {
    assert_eq!(remaining_shard_indices(4, &[]), vec![0, 1, 2, 3]);
    assert_eq!(remaining_shard_indices(4, &[3, 1, 3, 9]), vec![0, 2]);
    assert!(remaining_shard_indices(4, &[0, 1, 2, 3]).is_empty());

    let rem_512 = remaining_shard_indices(512, &[0, 63, 64, 511, 999]);
    assert_eq!(rem_512.len(), 508);
    assert!(!rem_512.contains(&0));
    assert!(!rem_512.contains(&63));
    assert!(!rem_512.contains(&64));
    assert!(!rem_512.contains(&511));
    assert!(rem_512.contains(&510));

    let rem_600 = remaining_shard_indices(600, &[0, 511, 512, 599, 700]);
    assert_eq!(rem_600.len(), 596);
    assert!(!rem_600.contains(&512));
    assert!(!rem_600.contains(&599));
    assert!(rem_600.contains(&513));

    let rem_1024 = remaining_shard_indices(1024, &[0, 511, 512, 1023, 2048]);
    assert_eq!(rem_1024.len(), 1020);
    assert!(!rem_1024.contains(&0));
    assert!(!rem_1024.contains(&511));
    assert!(!rem_1024.contains(&512));
    assert!(!rem_1024.contains(&1023));
    assert!(rem_1024.contains(&513));
    assert!(rem_1024.contains(&1022));
}

#[test]
fn merge_shard_list_page_stays_bounded_dedups_and_tracks_has_more() {
    let doc = |key: &str, seq: u64| VersionedDocument {
        document: crate::model::Document {
            key: key.into(),
            vector: vec![1.0, 0.0],
            metadata: BTreeMap::new(),
            text: None,
        },
        sequence: seq,
    };
    let mut merged = Vec::with_capacity(4);
    crate::query::snapshot::MaterializedVectorPage::merge_sorted_vec(
        &mut merged,
        vec![doc("k-05", 1), doc("k-02", 2), doc("k-08", 3)],
        4,
    );
    assert_eq!(merged.len(), 3);
    // Interleaved and duplicate keys across subsequent pages must stay bounded at max_results + 1 = 4.
    crate::query::snapshot::MaterializedVectorPage::merge_sorted_vec(
        &mut merged,
        vec![doc("k-02", 9), doc("k-01", 4), doc("k-04", 5)],
        4,
    );
    assert_eq!(merged.len(), 4);
    let keys: Vec<&str> = merged.iter().map(|d| d.document.key.as_str()).collect();
    assert_eq!(keys, vec!["k-01", "k-02", "k-04", "k-05"]);

    crate::query::snapshot::MaterializedVectorPage::merge_sorted_vec(
        &mut merged,
        vec![doc("k-03", 6), doc("k-00", 7)],
        4,
    );
    assert_eq!(merged.len(), 4);
    let has_more = merged.len() > 3;
    merged.truncate(3);
    assert!(has_more);
    let final_keys: Vec<&str> = merged.iter().map(|d| d.document.key.as_str()).collect();
    assert_eq!(final_keys, vec!["k-00", "k-01", "k-02"]);
}

#[test]
fn merge_vector_hits_orders_deterministically_dedups_and_truncates() {
    let hits = vec![
        SearchHit {
            key: "k-b".into(),
            distance: 0.25,
            sequence: 1,
        },
        SearchHit {
            key: "k-a".into(),
            distance: 0.25,
            sequence: 2,
        },
        SearchHit {
            key: "k-c".into(),
            distance: 0.1,
            sequence: 3,
        },
        SearchHit {
            key: "k-a".into(),
            distance: 0.25,
            sequence: 2,
        },
    ];
    let merged = merge_vector_hits(hits, 2);
    assert_eq!(
        merged,
        vec![
            SearchHit {
                key: "k-c".into(),
                distance: 0.1,
                sequence: 3,
            },
            SearchHit {
                key: "k-a".into(),
                distance: 0.25,
                sequence: 2,
            },
        ]
    );

    let mut large = Vec::new();
    for i in (0..45).rev() {
        large.push(SearchHit {
            key: format!("k-{i:02}"),
            distance: (i as f64) * 0.1,
            sequence: i as u64,
        });
        large.push(SearchHit {
            key: format!("k-{i:02}"),
            distance: (i as f64) * 0.1 + 1.0,
            sequence: (i as u64) + 100,
        });
    }
    let merged_large = merge_vector_hits(large, 40);
    assert_eq!(merged_large.len(), 40);
    assert_eq!(merged_large[0].key, "k-00");
    assert_eq!(merged_large[39].key, "k-39");

    // Equal-distance duplicate keys preserve first-hit provenance, and -0.0 < +0.0.
    let tie_hits = vec![
        SearchHit {
            key: "k-dup".into(),
            distance: 0.25,
            sequence: 10,
        },
        SearchHit {
            key: "k-dup".into(),
            distance: 0.25,
            sequence: 20,
        },
        SearchHit {
            key: "k-pos".into(),
            distance: 0.0,
            sequence: 30,
        },
        SearchHit {
            key: "k-neg".into(),
            distance: -0.0,
            sequence: 40,
        },
    ];
    assert_eq!(
        merge_vector_hits(tie_hits, 3),
        vec![
            SearchHit {
                key: "k-neg".into(),
                distance: -0.0,
                sequence: 40,
            },
            SearchHit {
                key: "k-pos".into(),
                distance: 0.0,
                sequence: 30,
            },
            SearchHit {
                key: "k-dup".into(),
                distance: 0.25,
                sequence: 10,
            },
        ]
    );
    assert!(merge_vector_hits(Vec::new(), 5).is_empty());
}

#[tokio::test]
async fn select_sharded_query_snapshots_for_handles_16_shards_with_single_operation_permit() {
    use crate::{
        engine::EngineLimits,
        metadata::memory::MemoryMetadata,
        model::{FORMAT_VERSION, IndexSchema, Metric},
        storage::ObjectStoreBlob,
    };
    use object_store::memory::InMemory;

    let metadata = Arc::new(MemoryMetadata::default());
    let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
    let engine = Engine::with_limits(
        metadata,
        blobs,
        EngineLimits {
            operations: 1,
            background_operations: 1,
            ..EngineLimits::default()
        },
    )
    .unwrap();
    let principal = Principal::local("tenant-single-permit".into()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 8,
        metric: Metric::Cosine,
    };
    let mut shard_ids = Vec::with_capacity(16);
    for i in 0..16 {
        let shard_id = IndexId {
            tenant: principal.tenant().to_owned(),
            index: format!("shard-{i:02}"),
        };
        engine
            .create_index(&principal, &shard_id, &schema)
            .await
            .unwrap();
        shard_ids.push(shard_id);
    }
    let record = IndexRecord {
        bucket: "bucket".into(),
        name: "idx".into(),
        id: shard_ids[0].clone(),
        shard_ids,
        shard_buckets: Vec::new(),
        shard_routing: Default::default(),
        virtual_partition_map: None,
        write_fence_epoch: 0,
        last_committed_rebalance: None,
        schema,
        created_at_ms: 1,
        non_filterable_metadata_keys: Vec::new(),
        tags: BTreeMap::new(),
    };
    let (selected, _) = select_sharded_query_snapshots_for(
        &engine,
        &principal,
        &record,
        ReadConsistency::Strong,
        None,
    )
    .await
    .expect("16-shard snapshot selection must succeed with max_operations = 1");
    assert_eq!(selected.len(), 16);
}

#[tokio::test]
async fn progressive_filtered_shard_expansion_stops_early_and_exhausts_safely() {
    use super::{NativeQueryMode, NativeQueryRequest};
    use crate::{
        api::{ApiConfig, native::NamespaceRef},
        catalog::MemoryCatalog,
        metadata::memory::MemoryMetadata,
        model::{Document, FORMAT_VERSION, IndexSchema, Metric, Mutation},
        storage::ObjectStoreBlob,
        text::FusionStrategy,
    };
    use object_store::memory::InMemory;

    let metadata = Arc::new(MemoryMetadata::default());
    let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
    let engine = Arc::new(Engine::new(metadata, blobs).with_checkpoint_cache(4 * 1024 * 1024));
    let api = Arc::new(
        Api::new(
            engine.clone(),
            catalog,
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "progressive-sharded-test".into(),
            },
        )
        .unwrap(),
    );
    let principal = Principal::local("tenant-progressive".into()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Cosine,
    };
    let shard_count = 20usize;
    let mut shard_ids = Vec::with_capacity(shard_count);
    for i in 0..shard_count {
        let shard_id = IndexId {
            tenant: principal.tenant().to_owned(),
            index: format!("ps-{i:02}"),
        };
        engine
            .create_index(&principal, &shard_id, &schema)
            .await
            .unwrap();
        let writer = engine
            .claim_writer(&principal, &shard_id, "w-prog")
            .await
            .unwrap();
        let rarity = match i {
            3 => "wave1",
            19 => "last",
            _ => "common",
        };
        let vec_x = if i == 3 { 0.9 } else { 1.0 };
        engine
            .apply(
                &principal,
                &shard_id,
                &writer,
                &format!("req-{i}"),
                vec![Mutation::Upsert {
                    document: Document {
                        key: format!("doc-{i}"),
                        vector: vec![vec_x, 0.1, 0.0, 0.0],
                        metadata: BTreeMap::from([("rare".to_string(), serde_json::json!(rarity))]),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();
        shard_ids.push(shard_id);
    }
    let record = IndexRecord {
        bucket: "bucket".into(),
        name: "idx-prog".into(),
        id: shard_ids[0].clone(),
        shard_ids,
        shard_buckets: Vec::new(),
        shard_routing: Default::default(),
        virtual_partition_map: None,
        write_fence_epoch: 0,
        last_committed_rebalance: None,
        schema,
        created_at_ms: 1,
        non_filterable_metadata_keys: Vec::new(),
        tags: BTreeMap::new(),
    };

    // Case 1: Routed shards [0, 1] miss filter="wave1"; wave 1 expands 8 shards (2..10),
    // finds shard 3, and stops early at 10 total probed shards instead of fanning out to all 20!
    let initial_routed = vec![0usize, 1usize];
    let (initial_snaps, initial_age) = select_sharded_query_snapshots_for(
        &engine,
        &principal,
        &record,
        ReadConsistency::Strong,
        Some(&initial_routed),
    )
    .await
    .unwrap();
    let (resp1, _, probed1) = execute_native_vector_query_sharded(
        &api,
        &principal,
        &record,
        Some(initial_routed.clone()),
        initial_snaps,
        ReadConsistency::Strong,
        initial_age,
        NativeQueryRequest {
            namespace: NamespaceRef {
                namespace: "bucket".into(),
                index: "idx-prog".into(),
            },
            mode: NativeQueryMode::Vector,
            vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
            text_query: None,
            top_k: 1,
            filter: Some(Filter::Eq {
                field: "rare".into(),
                value: serde_json::json!("wave1"),
            }),
            fusion: FusionStrategy::default(),
            include_vector: false,
            include_metadata: false,
            include_text: false,
        },
        Vec::new(),
        0,
    )
    .await
    .unwrap();
    assert_eq!(resp1.hits.len(), 1);
    assert_eq!(resp1.hits[0].key, "doc-3");
    assert_eq!(probed1.len(), 10);

    // Case 2: Match sits on last shard 19 -> expands wave 1 (8) + wave 2 (10) = 20 and finds it.
    let (initial_snaps2, initial_age2) = select_sharded_query_snapshots_for(
        &engine,
        &principal,
        &record,
        ReadConsistency::Eventual {
            max_staleness_ms: 1000,
        },
        Some(&initial_routed),
    )
    .await
    .unwrap();
    let (resp2, _, probed2) = execute_native_vector_query_sharded(
        &api,
        &principal,
        &record,
        Some(initial_routed),
        initial_snaps2,
        ReadConsistency::Eventual {
            max_staleness_ms: 1000,
        },
        initial_age2,
        NativeQueryRequest {
            namespace: NamespaceRef {
                namespace: "bucket".into(),
                index: "idx-prog".into(),
            },
            mode: NativeQueryMode::Vector,
            vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
            text_query: None,
            top_k: 1,
            filter: Some(Filter::Eq {
                field: "rare".into(),
                value: serde_json::json!("last"),
            }),
            fusion: FusionStrategy::default(),
            include_vector: false,
            include_metadata: false,
            include_text: false,
        },
        Vec::new(),
        0,
    )
    .await
    .unwrap();
    assert_eq!(resp2.hits.len(), 1);
    assert_eq!(resp2.hits[0].key, "doc-19");
    assert_eq!(probed2.len(), shard_count);
}

#[test]
fn sharded_per_shard_rerank_scales_above_two_shards() {
    struct RerankCase {
        global_rerank: usize,
        probed_shards: usize,
        top_k: usize,
        expected: Option<usize>,
    }
    let cases = [
        RerankCase {
            global_rerank: 128,
            probed_shards: 1,
            top_k: 10,
            expected: None,
        },
        RerankCase {
            global_rerank: 128,
            probed_shards: 2,
            top_k: 10,
            expected: None,
        },
        RerankCase {
            global_rerank: 128,
            probed_shards: 4,
            top_k: 10,
            expected: Some(64),
        },
        RerankCase {
            global_rerank: 128,
            probed_shards: 8,
            top_k: 10,
            expected: Some(32),
        },
        RerankCase {
            global_rerank: 128,
            probed_shards: 16,
            top_k: 10,
            expected: Some(20),
        },
        RerankCase {
            global_rerank: 128,
            probed_shards: 8,
            top_k: 50,
            expected: Some(100),
        },
    ];
    for case in &cases {
        assert_eq!(
            sharded_per_shard_rerank(case.global_rerank, case.probed_shards, case.top_k),
            case.expected
        );
    }
    assert_eq!(global_rerank_limits(None, 10), (96, 48));
    assert_eq!(global_rerank_limits(Some(64), 10), (128, 64));
    assert_eq!(global_rerank_limits(Some(128), 10), (256, 128));
    assert_eq!(global_rerank_limits(None, 50), (200, 100));
    // Both unfiltered and filtered sharded probes coordinate across wave_width chunks via
    // GlobalApproxCutoff even beyond 64 shards (filtered cutoff only advances on proven matches).
    assert!(!should_use_global_rerank(2));
    assert!(should_use_global_rerank(3));
    assert!(should_use_global_rerank(17));
    assert!(should_use_global_rerank(64));
    assert!(should_use_global_rerank(65));
    assert!(should_use_global_rerank(512));

    let meta_w = Arc::new(crate::metadata::memory::MemoryMetadata::default());
    let blobs_w = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
        object_store::memory::InMemory::new(),
    )));
    let wave_engine = Engine::with_limits(
        meta_w,
        blobs_w,
        crate::engine::EngineLimits {
            operations: 16,
            cpu_tasks: 2,
            background_operations: 1,
        },
    )
    .unwrap();
    assert_eq!(global_rerank_wave_width(&wave_engine, true), 2);
    assert_eq!(global_rerank_wave_width(&wave_engine, false), 16);

    let schedule_cases = [
        ("empty_remaining", 0usize, 4usize, Vec::<usize>::new()),
        ("single_tail", 5, 4, vec![5]),
        ("double_from_4_clamped_8", 150, 4, vec![8, 16, 32, 64, 30]),
        ("double_from_16", 200, 16, vec![16, 32, 64, 64, 24]),
    ];
    for (name, total_remaining, initial_probed, expected) in schedule_cases {
        let policy = ExpansionBatchPolicy::for_flat(initial_probed, 128);
        let mut sched = FlatExpansionPlan::new(
            (0..total_remaining).map(|i| (i, i as f64)).collect(),
            policy,
            initial_probed,
            0,
        );
        let mut actual = Vec::new();
        while let Some(batch) = sched.next_batch(0, None, 10) {
            let len = batch.len();
            actual.push(len);
            sched.record_round(len, 0, len);
        }
        assert_eq!(actual, expected, "schedule case '{name}' mismatch");
    }

    // FlatExpansionPlan widens to metadata_verify_width after an all-pruned round,
    // without advancing next_probe_width or skipping pre-pruning saturation accounting.
    let mut planner = FlatExpansionPlan::new(
        (0..256).map(|i| (i, i as f64)).collect(),
        ExpansionBatchPolicy::for_flat(8, 128),
        8,
        0,
    );
    let b1 = planner.next_batch(0, None, 10).unwrap();
    assert_eq!(b1.len(), 8);
    assert_eq!(planner.next_probe_width, 16);
    planner.record_round(b1.len(), 0, 0);
    assert!(planner.last_round_all_pruned);

    let b2 = planner.next_batch(0, None, 10).unwrap();
    assert_eq!(b2.len(), 128);
    assert_eq!(planner.next_probe_width, 16);
    planner.record_round(b2.len(), 0, 3);
    assert!(!planner.last_round_all_pruned);

    let b3 = planner.next_batch(0, None, 10).unwrap();
    assert_eq!(b3.len(), 16);
    assert_eq!(planner.next_probe_width, 32);

    // Pre-pruning saturation check: round_probed=128 with top_k=10 has capacity=1280.
    // With a full 10-hit merged result and non-improving next_dist (1.0 vs kth 1.0):
    // - 1000 raw hits (78.1% >= 75%) stops expansion.
    // - 100 raw hits (7.81% < 75%) continues sparse expansion.
    let make_sat_planner = |raw_hits: usize| FlatExpansionPlan {
        remaining: (0..16).map(|i| (i, 1.0)).collect(),
        offset: 0,
        next_probe_width: 8,
        max_probe_width: SHARD_FANOUT_CONCURRENCY,
        metadata_verify_width: 128,
        last_round_all_pruned: false,
        prev_kth_dist: Some(1.0),
        curr_kth_dist: Some(1.0),
        round_probed: 128,
        round_raw_hits: raw_hits,
        high_sat_expansions: 0,
    };
    let mut high_sat = make_sat_planner(1000);
    assert!(
        high_sat.next_batch(10, Some(1.0), 10).is_none(),
        "78.1% pre-pruning saturation with non-improving kth must stop expansion"
    );
    let mut low_sat = make_sat_planner(100);
    assert!(
        low_sat.next_batch(10, Some(1.0), 10).is_some(),
        "7.81% saturation with zero distance gap must keep expanding"
    );
    planner.record_round(128, 1000, 1);
    assert_eq!(planner.round_probed, 128);
    assert_eq!(planner.round_raw_hits, 1000);
    assert!(!planner.last_round_all_pruned);

    // Shared cross-round cutoff propagates into a 1-target follow-up plan, while small
    // (1-2 shard) filtered probes preserve local encoding rerank defaults identically
    // to cutoff-disabled execution.
    let meta_c = Arc::new(crate::metadata::memory::MemoryMetadata::default());
    let blobs_c = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
        object_store::memory::InMemory::new(),
    )));
    let cutoff_engine = Engine::new(meta_c, blobs_c);
    let cutoff_disabled_engine = Engine::new(
        Arc::new(crate::metadata::memory::MemoryMetadata::default()),
        Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        ))),
    )
    .with_global_approx_cutoff_enabled(false);
    assert!(new_query_shared_cutoff(&cutoff_disabled_engine, 10).is_none());
    let shared = new_query_shared_cutoff(&cutoff_engine, 10).expect("cutoff enabled");
    for target_len in [1usize, 2] {
        let plan_small = GlobalRerankPlan::new_with_shared_cutoff(
            &cutoff_engine,
            target_len,
            10,
            true,
            Some(Arc::clone(&shared)),
        );
        assert!(plan_small.suppress_local_pruning);
        assert_eq!(
            plan_small.per_shard_rerank_override(target_len),
            sharded_per_shard_rerank(
                cutoff_disabled_engine.compact_rerank().unwrap_or(128),
                target_len,
                10,
            ),
            "target_len={target_len} must keep encoding-specific default rerank budget"
        );
    }
    // Width-1 split of a 2-target probe with an empty shared cutoff: both coordinators
    // capture suppress_local_pruning=true from plan creation so shard 0 seeding `shared`
    // never causes shard 1 to prune against it.
    let plan_split = GlobalRerankPlan::new_with_shared_cutoff(
        &cutoff_engine,
        2,
        10,
        true,
        Some(Arc::clone(&shared)),
    );
    assert!(plan_split.suppress_local_pruning);
    let plan_r1 = GlobalRerankPlan::new_with_shared_cutoff(
        &cutoff_engine,
        1,
        10,
        true,
        Some(Arc::clone(&shared)),
    );
    assert!(plan_r1.shared_cutoff().is_some());
    let coord_r1 = plan_r1.coordinator(1, true);
    assert_eq!(coord_r1.expected_shards(), 1);
    assert!(
        Arc::ptr_eq(plan_r1.shared_cutoff().unwrap(), &shared),
        "1-target follow-up plan must retain caller's shared cutoff"
    );
    let budget = global_rerank_limits(cutoff_engine.compact_rerank(), 10).0;
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let seed_coord = Arc::new(
            s3v_query::snapshot::GlobalRerankCoordinator::new_filtered_with_cutoff(
                budget,
                budget,
                Some(Arc::clone(&shared)),
            ),
        );
        let seed_futs = (0..budget).map(|slot| {
            let c = Arc::clone(&seed_coord);
            let sid = IndexId {
                tenant: "t-seed".into(),
                index: format!("s{slot}"),
            };
            c.set_slot_shard_id(slot, &sid);
            async move {
                c.submit_test_candidate(slot, 0.10, slot as u64 + 1, true)
                    .await
            }
        });
        let _ = futures::future::join_all(seed_futs).await;
        assert!(shared.is_seeded());
        let plan_after_seed = GlobalRerankPlan::new_with_shared_cutoff(
            &cutoff_engine,
            1,
            10,
            true,
            Some(Arc::clone(&shared)),
        );
        assert!(
            !plan_after_seed.suppress_local_pruning,
            "follow-up plan created after shared cutoff is seeded must enable pruning"
        );
        let coord_after_seed = plan_after_seed.coordinator(1, true);
        let got_selection = coord_after_seed
            .submit_test_candidate(0, 0.50, 9999, true)
            .await;
        assert!(
            got_selection,
            "1-target follow-up coordinator must execute pruning selection against shared cutoff"
        );
        let entries = shared.snapshot_entries_for_test();
        assert_eq!(entries.len(), budget);
        assert!(
            entries
                .iter()
                .all(|&(dist, seq, _)| dist <= 0.10 && seq != 9999),
            "worse follow-up candidate (0.50, 9999) must not displace seeded 0.10 entries"
        );
    });

    struct PlanCase {
        name: &'static str,
        compact_rerank: Option<usize>,
        target_len: usize,
        top_k: usize,
        filtered: bool,
        expected_global_budget: usize,
        expected_per_shard_gather: usize,
    }
    let plan_cases = [
        PlanCase {
            name: "filtered_explicit_16_p8_topk10",
            compact_rerank: Some(16),
            target_len: 8,
            top_k: 10,
            filtered: true,
            expected_global_budget: 40,
            expected_per_shard_gather: 20,
        },
        PlanCase {
            name: "filtered_explicit_16_p32_topk10",
            compact_rerank: Some(16),
            target_len: 32,
            top_k: 10,
            filtered: true,
            expected_global_budget: 40,
            expected_per_shard_gather: 20,
        },
        PlanCase {
            name: "filtered_explicit_16_p8_topk50",
            compact_rerank: Some(16),
            target_len: 8,
            top_k: 50,
            filtered: true,
            expected_global_budget: 200,
            expected_per_shard_gather: 100,
        },
        PlanCase {
            name: "filtered_default_p8_topk10",
            compact_rerank: None,
            target_len: 8,
            top_k: 10,
            filtered: true,
            expected_global_budget: 96,
            expected_per_shard_gather: 32,
        },
        PlanCase {
            name: "filtered_default_p16_topk10",
            compact_rerank: None,
            target_len: 16,
            top_k: 10,
            filtered: true,
            expected_global_budget: 96,
            expected_per_shard_gather: 20,
        },
        PlanCase {
            name: "unfiltered_explicit_16_p8_topk10",
            compact_rerank: Some(16),
            target_len: 8,
            top_k: 10,
            filtered: false,
            expected_global_budget: 40,
            expected_per_shard_gather: 20,
        },
    ];
    for case in &plan_cases {
        let meta_p = Arc::new(crate::metadata::memory::MemoryMetadata::default());
        let blobs_p = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let plan_engine = Engine::new(meta_p, blobs_p).with_compact_rerank(case.compact_rerank);
        let plan = GlobalRerankPlan::new(&plan_engine, case.target_len, case.top_k, case.filtered);
        assert_eq!(
            (plan.global_rerank_budget, plan.per_shard_gather),
            (case.expected_global_budget, case.expected_per_shard_gather),
            "case '{}' mismatch",
            case.name
        );
    }
}

#[cfg(feature = "lexical-search")]
#[tokio::test]
async fn sharded_lexical_search_eliminates_cursor_dependent_bm25_drift() {
    use crate::{
        api::ApiConfig,
        catalog::MemoryCatalog,
        metadata::memory::MemoryMetadata,
        model::{Document, FORMAT_VERSION, IndexSchema, Metric},
        storage::ObjectStoreBlob,
    };
    use object_store::memory::InMemory;

    let metadata = Arc::new(MemoryMetadata::default());
    let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
    let engine = Arc::new(Engine::new(metadata, blobs).with_checkpoint_cache(4 * 1024 * 1024));
    let api = Arc::new(
        Api::new(
            engine.clone(),
            catalog,
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "sharded-lexical-test".into(),
            },
        )
        .unwrap(),
    );
    let principal = Principal::local("tenant-sharded-lexical-drift".into()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Cosine,
    };

    let make_doc = |key: &str, text: &str| Document {
        key: key.into(),
        vector: vec![1.0, 0.0],
        metadata: BTreeMap::new(),
        text: Some(text.into()),
    };

    // Setup 1 ("fresh"): 2 shards, 2 live docs per shard, single batch per shard (low cursor).
    let fresh_shards = [
        IndexId {
            tenant: principal.tenant().to_owned(),
            index: "fresh-s0".into(),
        },
        IndexId {
            tenant: principal.tenant().to_owned(),
            index: "fresh-s1".into(),
        },
    ];
    for shard_id in &fresh_shards {
        engine
            .create_index(&principal, shard_id, &schema)
            .await
            .unwrap();
    }
    let fresh_w0 = engine
        .claim_writer(&principal, &fresh_shards[0], "w")
        .await
        .unwrap();
    engine
        .apply(
            &principal,
            &fresh_shards[0],
            &fresh_w0,
            "seed-fresh-0",
            vec![
                Mutation::Upsert {
                    document: make_doc("s0-keep", "common filler words"),
                },
                Mutation::Upsert {
                    document: make_doc("s0-target", "quantum search engine"),
                },
            ],
        )
        .await
        .unwrap();
    let fresh_w1 = engine
        .claim_writer(&principal, &fresh_shards[1], "w")
        .await
        .unwrap();
    engine
        .apply(
            &principal,
            &fresh_shards[1],
            &fresh_w1,
            "seed-fresh-1",
            vec![
                Mutation::Upsert {
                    document: make_doc("s1-keep", "common filler words"),
                },
                Mutation::Upsert {
                    document: make_doc("s1-target", "quantum lexical guide"),
                },
            ],
        )
        .await
        .unwrap();

    // Setup 2 ("churned"): identical final live docs, but shard 0 undergoes 200 overwrites of `s0-target`.
    let churned_shards = [
        IndexId {
            tenant: principal.tenant().to_owned(),
            index: "churned-s0".into(),
        },
        IndexId {
            tenant: principal.tenant().to_owned(),
            index: "churned-s1".into(),
        },
    ];
    for shard_id in &churned_shards {
        engine
            .create_index(&principal, shard_id, &schema)
            .await
            .unwrap();
    }
    let churned_w0 = engine
        .claim_writer(&principal, &churned_shards[0], "w")
        .await
        .unwrap();
    engine
        .apply(
            &principal,
            &churned_shards[0],
            &churned_w0,
            "seed-churned-0",
            vec![
                Mutation::Upsert {
                    document: make_doc("s0-keep", "common filler words"),
                },
                Mutation::Upsert {
                    document: make_doc("s0-target", "initial placeholder text"),
                },
            ],
        )
        .await
        .unwrap();
    for i in 0..200u64 {
        let text = if i == 199 {
            "quantum search engine".to_string()
        } else {
            format!("transient overwrite revision {i}")
        };
        engine
            .apply(
                &principal,
                &churned_shards[0],
                &churned_w0,
                &format!("overwrite-{i:03}"),
                vec![Mutation::Upsert {
                    document: make_doc("s0-target", &text),
                }],
            )
            .await
            .unwrap();
    }
    let churned_w1 = engine
        .claim_writer(&principal, &churned_shards[1], "w")
        .await
        .unwrap();
    engine
        .apply(
            &principal,
            &churned_shards[1],
            &churned_w1,
            "seed-churned-1",
            vec![
                Mutation::Upsert {
                    document: make_doc("s1-keep", "common filler words"),
                },
                Mutation::Upsert {
                    document: make_doc("s1-target", "quantum lexical guide"),
                },
            ],
        )
        .await
        .unwrap();

    let fresh_record = IndexRecord {
        bucket: "bucket".into(),
        name: "fresh-idx".into(),
        id: fresh_shards[0].clone(),
        shard_ids: fresh_shards.to_vec(),
        shard_buckets: Vec::new(),
        shard_routing: Default::default(),
        virtual_partition_map: None,
        write_fence_epoch: 0,
        last_committed_rebalance: None,
        schema: schema.clone(),
        created_at_ms: 1,
        non_filterable_metadata_keys: Vec::new(),
        tags: BTreeMap::new(),
    };
    let churned_record = IndexRecord {
        bucket: "bucket".into(),
        name: "churned-idx".into(),
        id: churned_shards[0].clone(),
        shard_ids: churned_shards.to_vec(),
        shard_buckets: Vec::new(),
        shard_routing: Default::default(),
        virtual_partition_map: None,
        write_fence_epoch: 0,
        last_committed_rebalance: None,
        schema: schema.clone(),
        created_at_ms: 1,
        non_filterable_metadata_keys: Vec::new(),
        tags: BTreeMap::new(),
    };

    let fresh_snaps: Vec<Snapshot> = select_sharded_query_snapshots_for(
        &engine,
        &principal,
        &fresh_record,
        ReadConsistency::Strong,
        None,
    )
    .await
    .unwrap()
    .0
    .into_values()
    .collect();
    let churned_snaps: Vec<Snapshot> = select_sharded_query_snapshots_for(
        &engine,
        &principal,
        &churned_record,
        ReadConsistency::Strong,
        None,
    )
    .await
    .unwrap()
    .0
    .into_values()
    .collect();
    assert_eq!(fresh_snaps[0].cursor, 2);
    assert_eq!(churned_snaps[0].cursor, 202);

    let request = NativeQueryRequest {
        namespace: crate::api::native::NamespaceRef {
            namespace: "bucket".into(),
            index: "idx".into(),
        },
        mode: NativeQueryMode::Lexical,
        vector: None,
        text_query: Some("quantum search".into()),
        top_k: 5,
        filter: None,
        fusion: crate::text::FusionStrategy::default(),
        include_vector: false,
        include_metadata: false,
        include_text: false,
    };

    let (fresh_resp, _) = execute_native_query_sharded(
        &api,
        &fresh_record,
        &fresh_snaps,
        ReadConsistency::Strong,
        0,
        request.clone(),
        None,
        Vec::new(),
        0,
    )
    .await
    .unwrap();
    let (churned_resp, _) = execute_native_query_sharded(
        &api,
        &churned_record,
        &churned_snaps,
        ReadConsistency::Strong,
        0,
        request.clone(),
        None,
        Vec::new(),
        0,
    )
    .await
    .unwrap();

    assert_eq!(fresh_resp.hits.len(), 2);
    assert_eq!(churned_resp.hits.len(), 2);
    let fresh_keys: Vec<&str> = fresh_resp.hits.iter().map(|h| h.key.as_str()).collect();
    let churned_keys: Vec<&str> = churned_resp.hits.iter().map(|h| h.key.as_str()).collect();
    assert_eq!(fresh_keys, vec!["s0-target", "s1-target"]);
    assert_eq!(churned_keys, fresh_keys);
    for (actual, expected) in churned_resp.hits.iter().zip(&fresh_resp.hits) {
        assert!(
            (actual.score - expected.score).abs() < 1e-12,
            "BM25 score drifted for {}: churned={} fresh={}",
            actual.key,
            actual.score,
            expected.score
        );
    }

    // Also verify the checkpointed path and incremental WAL tail path (`live_corpus_stats`).
    engine
        .checkpoint(&principal, &churned_shards[0], &churned_w0, 0)
        .await
        .unwrap();
    let post_cp_snaps: Vec<Snapshot> = select_sharded_query_snapshots_for(
        &engine,
        &principal,
        &churned_record,
        ReadConsistency::Strong,
        None,
    )
    .await
    .unwrap()
    .0
    .into_values()
    .collect();
    let (post_cp_lex_res, _) = engine
        .lexical_snapshot_observed(
            &churned_shards[0],
            post_cp_snaps[0].clone(),
            "quantum search",
            5,
            None,
            None,
            false,
        )
        .await
        .unwrap();
    assert_eq!(
        post_cp_lex_res.lexical_stats,
        crate::text::ShardLexicalStats {
            doc_count: 2,
            total_tokens: 6,
        }
    );
    let (post_cp_resp, _) = execute_native_query_sharded(
        &api,
        &churned_record,
        &post_cp_snaps,
        ReadConsistency::Strong,
        0,
        request.clone(),
        None,
        Vec::new(),
        0,
    )
    .await
    .unwrap();
    let post_cp_keys: Vec<&str> = post_cp_resp.hits.iter().map(|h| h.key.as_str()).collect();
    assert_eq!(post_cp_keys, fresh_keys);
    for (actual, expected) in post_cp_resp.hits.iter().zip(&fresh_resp.hits) {
        assert!(
            (actual.score - expected.score).abs() < 1e-12,
            "post-checkpoint BM25 score drifted for {}: actual={} fresh={}",
            actual.key,
            actual.score,
            expected.score
        );
    }

    // Now add a post-checkpoint overwrite so shard 0 takes the incremental live_corpus_stats path.
    engine
        .apply(
            &principal,
            &churned_shards[0],
            &churned_w0,
            "overwrite-post-cp",
            vec![Mutation::Upsert {
                document: make_doc("s0-target", "quantum search engine"),
            }],
        )
        .await
        .unwrap();
    let tail_snaps: Vec<Snapshot> = select_sharded_query_snapshots_for(
        &engine,
        &principal,
        &churned_record,
        ReadConsistency::Strong,
        None,
    )
    .await
    .unwrap()
    .0
    .into_values()
    .collect();
    let (tail_lex_res, _) = engine
        .lexical_snapshot_observed(
            &churned_shards[0],
            tail_snaps[0].clone(),
            "quantum search",
            5,
            None,
            None,
            false,
        )
        .await
        .unwrap();
    assert_eq!(
        tail_lex_res.lexical_stats,
        crate::text::ShardLexicalStats {
            doc_count: 2,
            total_tokens: 6,
        }
    );
    let (tail_resp, _) = execute_native_query_sharded(
        &api,
        &churned_record,
        &tail_snaps,
        ReadConsistency::Strong,
        0,
        request,
        None,
        Vec::new(),
        0,
    )
    .await
    .unwrap();
    let tail_keys: Vec<&str> = tail_resp.hits.iter().map(|h| h.key.as_str()).collect();
    assert_eq!(tail_keys, fresh_keys);
}

#[tokio::test]
async fn shard_filter_definitely_empty_cached_eventual_respects_staleness_and_merges_age() {
    use crate::{
        api::ApiConfig,
        catalog::MemoryCatalog,
        metadata::memory::MemoryMetadata,
        model::{Document, FORMAT_VERSION, IndexSchema, Metric, Mutation},
        storage::ObjectStoreBlob,
    };
    use object_store::memory::InMemory;

    let metadata = Arc::new(MemoryMetadata::default());
    let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
    let hier_opts = s3v_index::HierarchicalTrainingOptions {
        target_posting_bytes: 4_096,
        l0_clusters: 1,
        l1_per_l0: 1,
        samples_per_centroid: 16,
        seed: 42,
        ..Default::default()
    };
    let engine = Arc::new(
        Engine::new(metadata.clone(), blobs.clone())
            .with_checkpoint_cache(16 * 1024 * 1024)
            .with_shared_checkpoint_loads(true)
            .with_hierarchical_ivf(hier_opts)
            .unwrap()
            .with_centroid_probes(64)
            .with_exrabitq4_compact_candidates(Some(64), true),
    );
    let api = Arc::new(
        Api::new(
            engine.clone(),
            catalog,
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "shard-empty-eventual-test".into(),
            },
        )
        .unwrap(),
    );
    let principal = Principal::local("tenant-shard-empty-eventual".into()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Cosine,
    };
    let shards = [
        IndexId {
            tenant: principal.tenant().to_owned(),
            index: "se-s0".into(),
        },
        IndexId {
            tenant: principal.tenant().to_owned(),
            index: "se-s1".into(),
        },
    ];
    for (shard_idx, shard_id) in shards.iter().enumerate() {
        engine
            .create_index(&principal, shard_id, &schema)
            .await
            .unwrap();
        let writer = engine
            .claim_writer(&principal, shard_id, "w")
            .await
            .unwrap();
        let mut mutations = Vec::with_capacity(s3v_index::MIN_RECORDS);
        for i in 0..s3v_index::MIN_RECORDS {
            let tag = if shard_idx == 0 && i < 8 {
                "alpha"
            } else {
                "beta"
            };
            let vector = if shard_idx == 0 && i < 8 {
                vec![1.0, (i as f32) * 0.001, 0.0, 0.0]
            } else {
                vec![0.0, 1.0, (i % 7) as f32 * 0.01, (i % 5) as f32 * 0.01]
            };
            mutations.push(Mutation::Upsert {
                document: Document {
                    key: format!("s{shard_idx}-doc-{i:04}"),
                    vector,
                    metadata: BTreeMap::from([("tag".into(), serde_json::json!(tag))]),
                    text: None,
                },
            });
        }
        for (chunk_idx, chunk) in mutations.chunks(256).enumerate() {
            engine
                .apply(
                    &principal,
                    shard_id,
                    &writer,
                    &format!("seed-{shard_idx}-{chunk_idx}"),
                    chunk.to_vec(),
                )
                .await
                .unwrap();
        }
        engine
            .checkpoint(&principal, shard_id, &writer, 0)
            .await
            .unwrap();
    }
    let record = IndexRecord {
        bucket: "bucket".into(),
        name: "se-idx".into(),
        id: shards[0].clone(),
        shard_ids: shards.to_vec(),
        shard_buckets: Vec::new(),
        shard_routing: Default::default(),
        virtual_partition_map: None,
        write_fence_epoch: 0,
        last_committed_rebalance: None,
        schema,
        created_at_ms: 1,
        non_filterable_metadata_keys: Vec::new(),
        tags: BTreeMap::new(),
    };

    let alpha_filter = Filter::Eq {
        field: "tag".into(),
        value: serde_json::json!("alpha"),
    };
    let consistency = ReadConsistency::Eventual {
        max_staleness_ms: 10_000,
    };
    let (initial_snaps, _initial_age) =
        select_sharded_query_snapshots_for(&engine, &principal, &record, consistency, None)
            .await
            .unwrap();
    assert_eq!(initial_snaps.len(), 2);

    // Warm centroid/directory cache on both shards via an initial search.
    let mut stage = VectorReadStage::default();
    let _ = engine
        .query_vector_documents_on_snapshot(
            &shards[0],
            initial_snaps[&0].clone(),
            &[1.0, 0.0, 0.0, 0.0],
            10,
            None,
            &mut stage,
        )
        .await
        .unwrap();
    let _ = engine
        .query_vector_documents_on_snapshot(
            &shards[1],
            initial_snaps[&1].clone(),
            &[1.0, 0.0, 0.0, 0.0],
            10,
            None,
            &mut stage,
        )
        .await
        .unwrap();
    assert!(engine.shard_filter_definitely_empty_on_snapshot(
        &shards[1],
        &initial_snaps[&1],
        &alpha_filter,
    ));

    // Let wall-clock age of cached eventual snapshot exceed 5ms: expired (5ms) refuses to
    // skip, while fresh (10_000ms) returns Some(skipped_age) and merges into snapshot_age_ms.
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    assert_eq!(
        engine.shard_filter_definitely_empty_cached_eventual(&shards[1], 5, &alpha_filter),
        None,
        "expired cached eventual snapshot must never short-circuit shard"
    );
    let skipped_age = engine
        .shard_filter_definitely_empty_cached_eventual(&shards[1], 10_000, &alpha_filter)
        .expect("fresh cached eventual snapshot must prove shard 1 skips tag=alpha");
    assert!(
        skipped_age >= 15,
        "expected skipped age >= 15ms, got {skipped_age}"
    );

    // Evict centroid directories and verify sharded routing still prunes an impossible
    // numeric range (where `CompiledPageFilter::is_always_true()` is true) via merged hints.
    let impossible_range = Filter::Gt {
        field: "missing_rank".into(),
        value: serde_json::Number::from(100),
    };
    assert!(
        s3v_format::checkpoint::CompiledPageFilter::compile(&impossible_range).is_always_true()
    );
    assert!(engine.evict_centroid_directories_for_test(&shards[1]) > 0);
    let ev_elig = ShardFilterEligibility::from_eventual_cache(
        &engine,
        &shards,
        10_000,
        Some(&impossible_range),
    )
    .expect("eventual eligibility must evaluate range filters");
    assert!(
        !ev_elig.allows(1),
        "evicted shard 1 must be pruned by merged hints on impossible range (eventual)"
    );
    let snaps_vec = vec![initial_snaps[&0].clone(), initial_snaps[&1].clone()];
    let snap_elig = ShardFilterEligibility::from_snapshots(
        &engine,
        &shards,
        &snaps_vec,
        Some(&impossible_range),
    )
    .expect("snapshot eligibility must evaluate range filters");
    assert!(
        !snap_elig.allows(1),
        "evicted shard 1 must be pruned by merged hints on impossible range (snapshot)"
    );

    let initial_only_s0 = BTreeMap::from([(0usize, initial_snaps[&0].clone())]);
    let req = NativeQueryRequest {
        namespace: crate::api::native::NamespaceRef {
            namespace: "bucket".into(),
            index: "se-idx".into(),
        },
        mode: NativeQueryMode::Vector,
        vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
        text_query: None,
        top_k: 20,
        filter: Some(alpha_filter),
        fusion: crate::text::FusionStrategy::default(),
        include_metadata: false,
        include_vector: false,
        include_text: false,
    };
    let (resp, _meter, probed) = execute_native_vector_query_sharded(
        &api,
        &principal,
        &record,
        Some(vec![0]),
        initial_only_s0,
        consistency,
        0,
        req,
        Vec::new(),
        0,
    )
    .await
    .unwrap();
    assert_eq!(resp.hits.len(), 8);
    assert_eq!(
        probed,
        vec![0],
        "shard 1 must be skipped cleanly during progressive expansion"
    );
    assert!(
        resp.snapshot_age_ms >= skipped_age,
        "response snapshot_age_ms ({}) must incorporate skipped shard age >= {skipped_age}ms",
        resp.snapshot_age_ms
    );
}

#[test]
fn filtered_global_tree_routing_disables_adaptive_distance_pruning() {
    use crate::{
        checkpoint::{
            GlobalReadTreeManifest, LoadedGlobalReadTree,
            global_read_tree::GLOBAL_READ_TREE_FORMAT_VERSION,
        },
        model::Metric,
    };

    let mut centers = Vec::with_capacity(8);
    let mut routing = Vec::with_capacity(8);
    // 2 L0 centers close to [1, 0, 0, 0] and 6 farther away so adaptive distance-ratio pruning
    // stops at min_probes (=2) while filtered queries probe up to the full max_probes (=6).
    for shard in 0..8usize {
        let center = match shard {
            0 => vec![1.0, 0.0, 0.0, 0.0],
            1 => vec![0.99, 0.14, 0.0, 0.0],
            _ => vec![0.2, 0.9 + shard as f64 * 0.05, 0.0, 0.0],
        };
        centers.push(center);
        routing.push(vec![shard]);
    }
    let tree = LoadedGlobalReadTree {
        manifest: GlobalReadTreeManifest {
            format_version: GLOBAL_READ_TREE_FORMAT_VERSION,
            tenant: "t".into(),
            logical_index: "i".into(),
            shard_count: 8,
            shard_ids: (0..8)
                .map(|i| IndexId {
                    tenant: "t".into(),
                    index: format!("s{i}"),
                })
                .collect(),
            l0_count: 8,
            l0_centers: Vec::new(),
            coarse_shard_routing: routing,
            shard_manifest_digests: Vec::new(),
            shard_rep_counts: Vec::new(),
            shard_rep_objects: Vec::new(),
            partition_map_version: None,
            partition_map_digest: None,
            created_at_ms: 1,
        },
        l0_centers_f32: s3v_index::FlatCentersF32::from_f64_rows(&centers),
        l0_centers: centers,
    };
    let query = [1.0_f32, 0.0, 0.0, 0.0];
    let unfiltered = route_shards_for_tree(&tree, Metric::Euclidean, &query, 6, false);
    assert_eq!(unfiltered, vec![0, 1]);
    let filtered = route_shards_for_tree(&tree, Metric::Euclidean, &query, 6, true);
    assert_eq!(filtered.len(), 6);
    assert_eq!(&filtered[..2], &[0, 1]);
}

#[tokio::test]
async fn sharded_eligibility_prunes_empty_singleton_and_preserves_unindexed_wal() {
    use crate::{
        api::ApiConfig,
        model::{Document, FORMAT_VERSION, IndexSchema, Metric},
    };
    let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
    let blobs = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
        object_store::memory::InMemory::new(),
    )));
    let catalog = Arc::new(crate::catalog::MemoryCatalog::new(metadata.clone()));
    let hier_opts = s3v_index::HierarchicalTrainingOptions {
        l0_clusters: 2,
        ..s3v_index::HierarchicalTrainingOptions::default()
    };
    let engine = Arc::new(
        Engine::new(metadata.clone(), blobs.clone())
            .with_checkpoint_cache(16 * 1024 * 1024)
            .with_shared_checkpoint_loads(true)
            .with_hierarchical_ivf(hier_opts)
            .unwrap()
            .with_centroid_probes(64)
            .with_exrabitq4_compact_candidates(Some(64), true),
    );
    let api = Arc::new(
        Api::new(
            engine.clone(),
            catalog,
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "elig-test".into(),
            },
        )
        .unwrap()
        .with_global_tree_shard_probes(1),
    );
    let principal = Principal::local("tenant-elig".into()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Cosine,
    };
    let shards = [
        IndexId {
            tenant: principal.tenant().to_owned(),
            index: "el-s0".into(),
        },
        IndexId {
            tenant: principal.tenant().to_owned(),
            index: "el-s1".into(),
        },
        IndexId {
            tenant: principal.tenant().to_owned(),
            index: "el-s2".into(),
        },
    ];
    for (shard_idx, shard_id) in shards.iter().enumerate() {
        engine
            .create_index(&principal, shard_id, &schema)
            .await
            .unwrap();
        let writer = engine
            .claim_writer(&principal, shard_id, "w")
            .await
            .unwrap();
        let mut mutations = Vec::with_capacity(s3v_index::MIN_RECORDS);
        for i in 0..s3v_index::MIN_RECORDS {
            let tag = if shard_idx == 0 && i < 4 {
                "only-s0"
            } else {
                "other"
            };
            mutations.push(Mutation::Upsert {
                document: Document {
                    key: format!("s{shard_idx}-doc-{i:04}"),
                    vector: vec![1.0, (i % 7) as f32 * 0.01, 0.0, 0.0],
                    metadata: BTreeMap::from([("tag".into(), serde_json::json!(tag))]),
                    text: None,
                },
            });
        }
        for (chunk_idx, chunk) in mutations.chunks(256).enumerate() {
            engine
                .apply(
                    &principal,
                    shard_id,
                    &writer,
                    &format!("seed-{shard_idx}-{chunk_idx}"),
                    chunk.to_vec(),
                )
                .await
                .unwrap();
        }
        engine
            .checkpoint(&principal, shard_id, &writer, 0)
            .await
            .unwrap();
    }
    let record = IndexRecord {
        bucket: "bucket".into(),
        name: "el-idx".into(),
        id: shards[0].clone(),
        shard_ids: shards.to_vec(),
        shard_buckets: Vec::new(),
        shard_routing: Default::default(),
        virtual_partition_map: None,
        write_fence_epoch: 0,
        last_committed_rebalance: None,
        schema,
        created_at_ms: 1,
        non_filterable_metadata_keys: Vec::new(),
        tags: BTreeMap::new(),
    };

    // Warm centroid directories for all 3 shards.
    let (snaps_map, _) = select_sharded_query_snapshots_for(
        &engine,
        &principal,
        &record,
        ReadConsistency::Eventual {
            max_staleness_ms: 10_000,
        },
        None,
    )
    .await
    .unwrap();
    let mut stage = VectorReadStage::default();
    for idx in 0..shards.len() {
        let _ = engine
            .query_vector_documents_on_snapshot(
                &shards[idx],
                snaps_map[&idx].clone(),
                &[1.0, 0.0, 0.0, 0.0],
                4,
                None,
                &mut stage,
            )
            .await
            .unwrap();
    }

    // 1. Proven-empty filter across all cached shards returns Some([]) and zero hits without probing.
    let zero_filter = Filter::Eq {
        field: "tag".into(),
        value: serde_json::json!("missing-everywhere"),
    };
    let empty_elig =
        ShardFilterEligibility::from_eventual_cache(&engine, &shards, 10_000, Some(&zero_filter))
            .expect("compiled filter must produce eligibility");
    assert!(empty_elig.is_empty());
    let (routed_empty, _) = resolve_global_tree_routes_with_eligibility(
        &api,
        &record,
        &[1.0, 0.0, 0.0, 0.0],
        true,
        Some(&empty_elig),
    )
    .await
    .unwrap();
    assert_eq!(routed_empty, Some(Vec::new()));

    // 2. Singleton filter (`only-s0`) selects only shard 0 before routing even with max_probes=1.
    let s0_filter = Filter::Eq {
        field: "tag".into(),
        value: serde_json::json!("only-s0"),
    };
    let s0_elig =
        ShardFilterEligibility::from_eventual_cache(&engine, &shards, 10_000, Some(&s0_filter))
            .unwrap();
    assert_eq!(s0_elig.eligible_indices(), vec![0]);
    let (routed_s0, _) = resolve_global_tree_routes_with_eligibility(
        &api,
        &record,
        &[1.0, 0.0, 0.0, 0.0],
        true,
        Some(&s0_elig),
    )
    .await
    .unwrap();
    assert_eq!(routed_s0, Some(vec![0]));

    // 3. Unindexed WAL upsert on shard 2 prevents false-negative pruning on stronger snapshot cut.
    let writer2 = engine
        .claim_writer(&principal, &shards[2], "w")
        .await
        .unwrap();
    engine
        .apply(
            &principal,
            &shards[2],
            &writer2,
            "unindexed-hit",
            vec![Mutation::Upsert {
                document: Document {
                    key: "s2-unindexed-match".into(),
                    vector: vec![1.0, 0.0, 0.0, 0.0],
                    metadata: BTreeMap::from([(
                        "tag".into(),
                        serde_json::json!("missing-everywhere"),
                    )]),
                    text: None,
                },
            }],
        )
        .await
        .unwrap();
    let (strong_snaps, _) =
        select_sharded_query_snapshots(&engine, &principal, &record, ReadConsistency::Strong)
            .await
            .unwrap();
    let strong_elig =
        ShardFilterEligibility::from_snapshots(&engine, &shards, &strong_snaps, Some(&zero_filter))
            .unwrap();
    assert!(
        !strong_elig.is_empty() && strong_elig.allows(2),
        "shard with unindexed WAL must remain eligible for zero false negatives"
    );
    let req = NativeQueryRequest {
        namespace: crate::api::native::NamespaceRef {
            namespace: "bucket".into(),
            index: "el-idx".into(),
        },
        mode: NativeQueryMode::Vector,
        vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
        text_query: None,
        top_k: 4,
        filter: Some(zero_filter),
        fusion: crate::text::FusionStrategy::default(),
        include_metadata: false,
        include_vector: false,
        include_text: false,
    };
    let (resp, _) = execute_native_query_sharded(
        &api,
        &record,
        &strong_snaps,
        ReadConsistency::Strong,
        0,
        req,
        None,
        Vec::new(),
        0,
    )
    .await
    .unwrap();
    assert_eq!(resp.hits.len(), 1);
    assert_eq!(resp.hits[0].key, "s2-unindexed-match");
}

#[test]
fn should_expand_filtered_wave_covers_selectivity_and_signed_distance_cases() {
    use crate::model::Metric;

    struct ExpandCase {
        name: &'static str,
        merged_len: usize,
        top_k: usize,
        has_remaining: bool,
        round_probed: usize,
        round_raw_hits: usize,
        high_sat_expansions: usize,
        prev_kth_dist: Option<f64>,
        curr_kth_dist: Option<f64>,
        next_shard_dist: Option<f64>,
        expected: bool,
    }

    let cases = [
        ExpandCase {
            name: "broad_10pct_high_saturation_stops",
            merged_len: 10,
            top_k: 10,
            has_remaining: true,
            round_probed: 8,
            round_raw_hits: 80,
            high_sat_expansions: 0,
            prev_kth_dist: None,
            curr_kth_dist: Some(0.35),
            next_shard_dist: Some(0.80),
            expected: false,
        },
        ExpandCase {
            name: "broad_10pct_tight_centroid_overlap_expands",
            merged_len: 10,
            top_k: 10,
            has_remaining: true,
            round_probed: 8,
            round_raw_hits: 72,
            high_sat_expansions: 0,
            prev_kth_dist: None,
            curr_kth_dist: Some(0.50),
            next_shard_dist: Some(0.40),
            expected: true,
        },
        ExpandCase {
            name: "broad_high_saturation_stops_after_one_extra_wave",
            merged_len: 10,
            top_k: 10,
            has_remaining: true,
            round_probed: 8,
            round_raw_hits: 80,
            high_sat_expansions: 1,
            prev_kth_dist: Some(0.60),
            curr_kth_dist: Some(0.50),
            next_shard_dist: Some(0.40),
            expected: false,
        },
        ExpandCase {
            name: "broad_100pct_near_centroid_stops",
            merged_len: 10,
            top_k: 10,
            has_remaining: true,
            round_probed: 8,
            round_raw_hits: 80,
            high_sat_expansions: 0,
            prev_kth_dist: None,
            curr_kth_dist: Some(0.50),
            next_shard_dist: Some(0.48),
            expected: false,
        },
        ExpandCase {
            name: "sparse_scattered_1pct_expands",
            merged_len: 10,
            top_k: 10,
            has_remaining: true,
            round_probed: 8,
            round_raw_hits: 32,
            high_sat_expansions: 0,
            prev_kth_dist: None,
            curr_kth_dist: Some(0.65),
            next_shard_dist: Some(0.80),
            expected: true,
        },
        ExpandCase {
            name: "clustered_1pct_all_cluster_shards_covered_stops",
            merged_len: 10,
            top_k: 10,
            has_remaining: true,
            round_probed: 8,
            round_raw_hits: 32,
            high_sat_expansions: 0,
            prev_kth_dist: None,
            curr_kth_dist: Some(0.30),
            next_shard_dist: Some(0.90),
            expected: false,
        },
        ExpandCase {
            name: "clustered_1pct_close_unprobed_centroid_expands",
            merged_len: 10,
            top_k: 10,
            has_remaining: true,
            round_probed: 8,
            round_raw_hits: 20,
            high_sat_expansions: 0,
            prev_kth_dist: None,
            curr_kth_dist: Some(0.55),
            next_shard_dist: Some(0.75),
            expected: true,
        },
        ExpandCase {
            name: "clustered_1pct_expansion_improved_kth_continues",
            merged_len: 10,
            top_k: 10,
            has_remaining: true,
            round_probed: 8,
            round_raw_hits: 10,
            high_sat_expansions: 0,
            prev_kth_dist: Some(0.95),
            curr_kth_dist: Some(0.40),
            next_shard_dist: Some(0.92),
            expected: true,
        },
        ExpandCase {
            name: "flat_distance_1pct_expands",
            merged_len: 10,
            top_k: 10,
            has_remaining: true,
            round_probed: 8,
            round_raw_hits: 32,
            high_sat_expansions: 0,
            prev_kth_dist: None,
            curr_kth_dist: Some(0.85),
            next_shard_dist: Some(0.88),
            expected: true,
        },
        ExpandCase {
            name: "proven_empty_0pct_stops_even_underfilled",
            merged_len: 0,
            top_k: 10,
            has_remaining: false,
            round_probed: 8,
            round_raw_hits: 0,
            high_sat_expansions: 0,
            prev_kth_dist: None,
            curr_kth_dist: None,
            next_shard_dist: None,
            expected: false,
        },
        ExpandCase {
            name: "underfilled_with_remaining_always_expands",
            merged_len: 4,
            top_k: 10,
            has_remaining: true,
            round_probed: 8,
            round_raw_hits: 4,
            high_sat_expansions: 0,
            prev_kth_dist: None,
            curr_kth_dist: Some(0.20),
            next_shard_dist: Some(5.00),
            expected: true,
        },
        ExpandCase {
            name: "signed_dot_product_close_negative_expands",
            merged_len: 10,
            top_k: 10,
            has_remaining: true,
            round_probed: 8,
            round_raw_hits: 24,
            high_sat_expansions: 0,
            prev_kth_dist: None,
            curr_kth_dist: Some(-0.80),
            next_shard_dist: Some(-0.70),
            expected: true,
        },
        ExpandCase {
            name: "signed_dot_product_separated_small_negative_stops",
            merged_len: 10,
            top_k: 10,
            has_remaining: true,
            round_probed: 8,
            round_raw_hits: 24,
            high_sat_expansions: 0,
            prev_kth_dist: None,
            curr_kth_dist: Some(-0.80),
            next_shard_dist: Some(-0.10),
            expected: false,
        },
        ExpandCase {
            name: "signed_dot_product_separated_large_negative_stops",
            merged_len: 10,
            top_k: 10,
            has_remaining: true,
            round_probed: 8,
            round_raw_hits: 24,
            high_sat_expansions: 0,
            prev_kth_dist: None,
            curr_kth_dist: Some(-100.0),
            next_shard_dist: Some(-20.0),
            expected: false,
        },
        ExpandCase {
            name: "signed_dot_product_close_large_negative_expands",
            merged_len: 10,
            top_k: 10,
            has_remaining: true,
            round_probed: 8,
            round_raw_hits: 24,
            high_sat_expansions: 0,
            prev_kth_dist: None,
            curr_kth_dist: Some(-100.0),
            next_shard_dist: Some(-95.0),
            expected: true,
        },
        ExpandCase {
            name: "non_finite_next_centroid_stops_when_full",
            merged_len: 10,
            top_k: 10,
            has_remaining: true,
            round_probed: 8,
            round_raw_hits: 10,
            high_sat_expansions: 0,
            prev_kth_dist: None,
            curr_kth_dist: Some(0.10),
            next_shard_dist: Some(f64::INFINITY),
            expected: false,
        },
    ];

    for case in &cases {
        let actual = should_expand_filtered_wave(
            case.merged_len,
            case.top_k,
            case.has_remaining,
            case.round_probed,
            case.round_raw_hits,
            case.high_sat_expansions,
            case.prev_kth_dist,
            case.curr_kth_dist,
            case.next_shard_dist,
        );
        assert_eq!(actual, case.expected, "case '{}' mismatch", case.name);
    }

    assert_eq!(normalize_l0_centroid_distance(Metric::Cosine, 1.6), 0.8);
    assert_eq!(normalize_l0_centroid_distance(Metric::Euclidean, 1.6), 1.6);
    assert_eq!(
        normalize_l0_centroid_distance(Metric::Cosine, f64::INFINITY),
        f64::INFINITY
    );
}

async fn setup_freshness_sharded_fixture(
    tenant_name: &str,
    global_tree_probes: usize,
) -> (
    Arc<crate::metadata::memory::MemoryMetadata>,
    Arc<crate::storage::ObjectStoreBlob>,
    Arc<Engine>,
    Arc<Api>,
    Principal,
    IndexRecord,
    Vec<IndexId>,
) {
    use crate::{
        api::ApiConfig,
        catalog::MemoryCatalog,
        metadata::memory::MemoryMetadata,
        model::{Document, FORMAT_VERSION, IndexSchema, Metric, Mutation},
        storage::ObjectStoreBlob,
    };
    use object_store::memory::InMemory;

    let metadata = Arc::new(MemoryMetadata::default());
    let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
    let hier_opts = s3v_index::HierarchicalTrainingOptions {
        target_posting_bytes: 4_096,
        l0_clusters: 1,
        l1_per_l0: 1,
        samples_per_centroid: 16,
        seed: 99,
        ..Default::default()
    };
    let engine = Arc::new(
        Engine::new(metadata.clone(), blobs.clone())
            .with_checkpoint_cache(16 * 1024 * 1024)
            .with_shared_checkpoint_loads(true)
            .with_hierarchical_ivf(hier_opts)
            .unwrap()
            .with_centroid_probes(64)
            .with_exrabitq4_compact_candidates(Some(64), true),
    );
    let api = Arc::new(
        Api::new(
            engine.clone(),
            catalog,
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "freshness-gate3".into(),
            },
        )
        .unwrap()
        .with_global_tree_shard_probes(global_tree_probes),
    );
    let principal = Principal::local(tenant_name.into()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Cosine,
    };
    let shards = vec![
        IndexId {
            tenant: principal.tenant().to_owned(),
            index: "fr-s0".into(),
        },
        IndexId {
            tenant: principal.tenant().to_owned(),
            index: "fr-s1".into(),
        },
        IndexId {
            tenant: principal.tenant().to_owned(),
            index: "fr-s2".into(),
        },
    ];
    for (shard_idx, shard_id) in shards.iter().enumerate() {
        engine
            .create_index(&principal, shard_id, &schema)
            .await
            .unwrap();
        let writer = engine
            .claim_writer(&principal, shard_id, "w1")
            .await
            .unwrap();
        let mut mutations = Vec::with_capacity(s3v_index::MIN_RECORDS);
        for i in 0..s3v_index::MIN_RECORDS {
            let tag = if shard_idx == 0 && i == 0 {
                "alpha"
            } else {
                "beta"
            };
            let vector = if shard_idx == 0 {
                vec![1.0, (i % 5) as f32 * 0.01, 0.0, 0.0]
            } else if shard_idx == 1 {
                vec![0.0, 1.0, (i % 5) as f32 * 0.01, 0.0]
            } else {
                vec![0.0, 0.0, 1.0, (i % 5) as f32 * 0.01]
            };
            mutations.push(Mutation::Upsert {
                document: Document {
                    key: format!("s{shard_idx}-doc-{i:04}"),
                    vector,
                    metadata: BTreeMap::from([("tag".into(), serde_json::json!(tag))]),
                    text: None,
                },
            });
        }
        for (chunk_idx, chunk) in mutations.chunks(256).enumerate() {
            engine
                .apply(
                    &principal,
                    shard_id,
                    &writer,
                    &format!("seed-{shard_idx}-{chunk_idx}"),
                    chunk.to_vec(),
                )
                .await
                .unwrap();
        }
        engine
            .checkpoint(&principal, shard_id, &writer, 0)
            .await
            .unwrap();
    }
    let record = IndexRecord {
        bucket: "bucket".into(),
        name: "fr-idx".into(),
        id: shards[0].clone(),
        shard_ids: shards.clone(),
        shard_buckets: Vec::new(),
        shard_routing: Default::default(),
        virtual_partition_map: None,
        write_fence_epoch: 0,
        last_committed_rebalance: None,
        schema,
        created_at_ms: 1,
        non_filterable_metadata_keys: Vec::new(),
        tags: BTreeMap::new(),
    };
    api.refresh_index_after_rebalance(
        principal.tenant(),
        &record.bucket,
        &record.name,
        Arc::new(record.clone()),
    );
    (metadata, blobs, engine, api, principal, record, shards)
}

async fn warm_shard_dirs_and_eventual_cache(
    engine: &Engine,
    principal: &Principal,
    record: &IndexRecord,
    shards: &[IndexId],
) -> BTreeMap<usize, Snapshot> {
    let (snaps, _) = select_sharded_query_snapshots_for(
        engine,
        principal,
        record,
        ReadConsistency::Eventual {
            max_staleness_ms: 30_000,
        },
        None,
    )
    .await
    .unwrap();
    let mut stage = VectorReadStage::default();
    for (idx, shard_id) in shards.iter().enumerate() {
        let _ = engine
            .query_vector_documents_on_snapshot(
                shard_id,
                snaps[&idx].clone(),
                &[1.0, 0.0, 0.0, 0.0],
                4,
                None,
                &mut stage,
            )
            .await
            .unwrap();
    }
    snaps
}

fn make_alpha_query_request(
    index_name: &str,
    vector: Vec<f32>,
    filter: Filter,
) -> NativeQueryRequest {
    NativeQueryRequest {
        namespace: crate::api::native::NamespaceRef {
            namespace: "bucket".into(),
            index: index_name.into(),
        },
        mode: NativeQueryMode::Vector,
        vector: Some(vector),
        text_query: None,
        top_k: 10,
        filter: Some(filter),
        fusion: crate::text::FusionStrategy::default(),
        include_metadata: false,
        include_vector: false,
        include_text: false,
    }
}

#[tokio::test]
async fn gate3_freshness_insert_into_empty_shard_strong_and_eventual() {
    use crate::model::{Document, Mutation};

    let (_, _, engine, api, principal, record, shards) =
        setup_freshness_sharded_fixture("tenant-gate3-insert", 1).await;
    let initial_snaps =
        warm_shard_dirs_and_eventual_cache(&engine, &principal, &record, &shards).await;

    let alpha_filter = Filter::Eq {
        field: "tag".into(),
        value: serde_json::json!("alpha"),
    };
    let compiled = s3v_format::checkpoint::CompiledPageFilter::compile(&alpha_filter);

    // Baseline: shards 1 and 2 are proven empty in both snapshot and cached eventual views.
    assert!(engine.shard_filter_definitely_empty_on_snapshot_compiled(
        &shards[1],
        &initial_snaps[&1],
        &compiled,
        &alpha_filter,
    ));
    assert!(
        engine
            .shard_filter_definitely_empty_cached_eventual_compiled(
                &shards[1],
                30_000,
                &compiled,
                &alpha_filter,
            )
            .is_some()
    );

    // Insert a matching document into previously empty shard 1 (WAL tail > indexed_through).
    let writer1 = engine
        .claim_writer(&principal, &shards[1], "w1")
        .await
        .unwrap();
    engine
        .apply(
            &principal,
            &shards[1],
            &writer1,
            "insert-s1-alpha",
            vec![Mutation::Upsert {
                document: Document {
                    key: "s1-fresh-alpha".into(),
                    vector: vec![0.0, 1.0, 0.0, 0.0],
                    metadata: BTreeMap::from([("tag".into(), serde_json::json!("alpha"))]),
                    text: None,
                },
            }],
        )
        .await
        .unwrap();

    // Strong read path: zero false exclusions on snapshot + eligibility + full sharded query.
    let (strong_snaps, _) =
        select_sharded_query_snapshots(&engine, &principal, &record, ReadConsistency::Strong)
            .await
            .unwrap();
    assert!(!engine.shard_filter_definitely_empty_on_snapshot_compiled(
        &shards[1],
        &strong_snaps[1],
        &compiled,
        &alpha_filter,
    ));
    let strong_elig = ShardFilterEligibility::from_snapshots(
        &engine,
        &shards,
        &strong_snaps,
        Some(&alpha_filter),
    )
    .unwrap();
    assert!(strong_elig.allows(1));
    let (strong_resp, _) = execute_native_query_sharded(
        &api,
        &record,
        &strong_snaps,
        ReadConsistency::Strong,
        0,
        make_alpha_query_request(&record.name, vec![0.0, 1.0, 0.0, 0.0], alpha_filter.clone()),
        None,
        Vec::new(),
        0,
    )
    .await
    .unwrap();
    assert!(
        strong_resp.hits.iter().any(|h| h.key == "s1-fresh-alpha"),
        "strong query must return newly inserted s1 match, got {:?}",
        strong_resp.hits
    );

    // Eventual path: expired staleness refuses stale exclusion, refreshes snapshot with WAL tail,
    // and subsequent Eventual queries also see WAL tail > indexed_through with zero false exclusions.
    tokio::time::sleep(std::time::Duration::from_millis(110)).await;
    assert_eq!(
        engine.shard_filter_definitely_empty_cached_eventual_compiled(
            &shards[1],
            100,
            &compiled,
            &alpha_filter,
        ),
        None
    );
    let expired_elig =
        ShardFilterEligibility::from_eventual_cache(&engine, &shards, 100, Some(&alpha_filter))
            .unwrap();
    assert!(expired_elig.allows(1));

    let (fresh_eventual_snaps, fresh_age) = select_sharded_query_snapshots_for(
        &engine,
        &principal,
        &record,
        ReadConsistency::Eventual {
            max_staleness_ms: 100,
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(
        engine.shard_filter_definitely_empty_cached_eventual_compiled(
            &shards[1],
            30_000,
            &compiled,
            &alpha_filter,
        ),
        None,
        "refreshed cached eventual snapshot with WAL tail must never exclude shard 1"
    );
    let refreshed_elig =
        ShardFilterEligibility::from_eventual_cache(&engine, &shards, 30_000, Some(&alpha_filter))
            .unwrap();
    assert!(refreshed_elig.allows(1));
    let (ev_resp, _, _) = execute_native_vector_query_sharded_with_eligibility(
        &api,
        &principal,
        &record,
        Some(vec![0]),
        BTreeMap::from([(0usize, fresh_eventual_snaps[&0].clone())]),
        ReadConsistency::Eventual {
            max_staleness_ms: 30_000,
        },
        fresh_age,
        Some(refreshed_elig),
        make_alpha_query_request(&record.name, vec![0.0, 1.0, 0.0, 0.0], alpha_filter),
        Vec::new(),
        0,
    )
    .await
    .unwrap();
    assert!(
        ev_resp.hits.iter().any(|h| h.key == "s1-fresh-alpha"),
        "eventual query after refresh must return s1 match, got {:?}",
        ev_resp.hits
    );
}

#[tokio::test]
async fn gate3_freshness_metadata_update_and_compaction_transition() {
    use crate::model::{Document, Mutation};

    let (_, _, engine, api, principal, record, shards) =
        setup_freshness_sharded_fixture("tenant-gate3-update-compact", 1).await;
    let _initial_snaps =
        warm_shard_dirs_and_eventual_cache(&engine, &principal, &record, &shards).await;

    let alpha_filter = Filter::Eq {
        field: "tag".into(),
        value: serde_json::json!("alpha"),
    };
    let compiled = s3v_format::checkpoint::CompiledPageFilter::compile(&alpha_filter);

    // 1. Metadata update turning a previously non-matching doc in shard 2 into a match.
    let writer2 = engine
        .claim_writer(&principal, &shards[2], "w1")
        .await
        .unwrap();
    engine
        .apply(
            &principal,
            &shards[2],
            &writer2,
            "update-s2-to-alpha",
            vec![Mutation::Upsert {
                document: Document {
                    key: "s2-doc-0000".into(),
                    vector: vec![0.0, 0.0, 1.0, 0.0],
                    metadata: BTreeMap::from([("tag".into(), serde_json::json!("alpha"))]),
                    text: None,
                },
            }],
        )
        .await
        .unwrap();

    let (strong_snaps, _) =
        select_sharded_query_snapshots(&engine, &principal, &record, ReadConsistency::Strong)
            .await
            .unwrap();
    assert!(!engine.shard_filter_definitely_empty_on_snapshot_compiled(
        &shards[2],
        &strong_snaps[2],
        &compiled,
        &alpha_filter,
    ));
    let strong_elig = ShardFilterEligibility::from_snapshots(
        &engine,
        &shards,
        &strong_snaps,
        Some(&alpha_filter),
    )
    .unwrap();
    assert!(strong_elig.allows(2));

    tokio::time::sleep(std::time::Duration::from_millis(110)).await;
    let _ = select_sharded_query_snapshots_for(
        &engine,
        &principal,
        &record,
        ReadConsistency::Eventual {
            max_staleness_ms: 100,
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(
        engine.shard_filter_definitely_empty_cached_eventual_compiled(
            &shards[2],
            30_000,
            &compiled,
            &alpha_filter,
        ),
        None
    );

    let (strong_resp, _) = execute_native_query_sharded(
        &api,
        &record,
        &strong_snaps,
        ReadConsistency::Strong,
        0,
        make_alpha_query_request(&record.name, vec![0.0, 0.0, 1.0, 0.0], alpha_filter.clone()),
        None,
        Vec::new(),
        0,
    )
    .await
    .unwrap();
    assert!(
        strong_resp.hits.iter().any(|h| h.key == "s2-doc-0000"),
        "metadata update to match must be returned on Strong, got {:?}",
        strong_resp.hits
    );

    // 2. Delete + re-insert followed by checkpoint compaction transition.
    engine
        .apply(
            &principal,
            &shards[2],
            &writer2,
            "delete-s2-doc-0000",
            vec![Mutation::Delete {
                key: "s2-doc-0000".into(),
            }],
        )
        .await
        .unwrap();
    engine
        .checkpoint(&principal, &shards[2], &writer2, 1)
        .await
        .unwrap();
    engine
        .apply(
            &principal,
            &shards[2],
            &writer2,
            "reinsert-s2-doc-0000",
            vec![Mutation::Upsert {
                document: Document {
                    key: "s2-doc-0000".into(),
                    vector: vec![0.0, 0.0, 1.0, 0.0],
                    metadata: BTreeMap::from([("tag".into(), serde_json::json!("alpha"))]),
                    text: None,
                },
            }],
        )
        .await
        .unwrap();
    engine
        .checkpoint(&principal, &shards[2], &writer2, 2)
        .await
        .unwrap();

    let (post_cp_snaps, _) =
        select_sharded_query_snapshots(&engine, &principal, &record, ReadConsistency::Strong)
            .await
            .unwrap();
    // Before directory warmup on new manifest C2: cache miss must fail open (not exclude).
    assert!(!engine.shard_filter_definitely_empty_on_snapshot_compiled(
        &shards[2],
        &post_cp_snaps[2],
        &compiled,
        &alpha_filter,
    ));
    // Warm new checkpoint C2 directory and refresh eventual snapshot cache.
    tokio::time::sleep(std::time::Duration::from_millis(110)).await;
    let _ = select_sharded_query_snapshots_for(
        &engine,
        &principal,
        &record,
        ReadConsistency::Eventual {
            max_staleness_ms: 100,
        },
        None,
    )
    .await
    .unwrap();
    let mut stage = VectorReadStage::default();
    let _ = engine
        .query_vector_documents_on_snapshot(
            &shards[2],
            post_cp_snaps[2].clone(),
            &[0.0, 0.0, 1.0, 0.0],
            4,
            None,
            &mut stage,
        )
        .await
        .unwrap();

    assert!(!engine.shard_filter_definitely_empty_on_snapshot_compiled(
        &shards[2],
        &post_cp_snaps[2],
        &compiled,
        &alpha_filter,
    ));
    assert_eq!(
        engine.shard_filter_definitely_empty_cached_eventual_compiled(
            &shards[2],
            30_000,
            &compiled,
            &alpha_filter,
        ),
        None
    );
    let post_cp_elig =
        ShardFilterEligibility::from_eventual_cache(&engine, &shards, 30_000, Some(&alpha_filter))
            .unwrap();
    assert!(post_cp_elig.allows(2));

    let (post_cp_resp, _) = execute_native_query_sharded(
        &api,
        &record,
        &post_cp_snaps,
        ReadConsistency::Strong,
        0,
        make_alpha_query_request(&record.name, vec![0.0, 0.0, 1.0, 0.0], alpha_filter),
        None,
        Vec::new(),
        0,
    )
    .await
    .unwrap();
    assert!(
        post_cp_resp.hits.iter().any(|h| h.key == "s2-doc-0000"),
        "compacted post-reinsert match must be returned, got {:?}",
        post_cp_resp.hits
    );
}

#[tokio::test(start_paused = true)]
async fn gate3_freshness_global_read_tree_refresh_and_writer_lease_handoff() {
    use crate::{
        checkpoint::build_and_publish_global_read_tree,
        model::{Document, Mutation},
    };

    let (metadata, blobs, engine, api, principal, record, shards) =
        setup_freshness_sharded_fixture("tenant-gate3-tree-handoff", 1).await;

    let tree1 = build_and_publish_global_read_tree(
        blobs.as_ref(),
        metadata.as_ref(),
        principal.tenant(),
        &record.id.index,
        &record.schema,
        &shards,
        3,
        1,
    )
    .await
    .unwrap();
    assert_eq!(tree1.shard_count, 3);

    // Warm GlobalReadTree cache (v1) and shard directories + eventual snapshot cache.
    let loaded1 = api
        .load_cached_global_tree(principal.tenant(), &record.id.index)
        .await
        .unwrap()
        .expect("tree v1 cached");
    let _ = warm_shard_dirs_and_eventual_cache(&engine, &principal, &record, &shards).await;

    let alpha_filter = Filter::Eq {
        field: "tag".into(),
        value: serde_json::json!("alpha"),
    };
    let compiled = s3v_format::checkpoint::CompiledPageFilter::compile(&alpha_filter);

    // Writer loss / lease handoff: new owner w2 claims lease on shard 2, fencing old owner w1.
    let stale_w1 = engine
        .claim_writer(&principal, &shards[2], "w1")
        .await
        .unwrap();
    let w2 = engine
        .claim_writer(&principal, &shards[2], "w2")
        .await
        .unwrap();
    assert!(
        engine
            .apply(
                &principal,
                &shards[2],
                &stale_w1,
                "fenced-write",
                vec![Mutation::Upsert {
                    document: Document {
                        key: "s2-fenced".into(),
                        vector: vec![0.0, 0.0, 1.0, 0.0],
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                }],
            )
            .await
            .is_err(),
        "old writer w1 must be fenced after lease handoff to w2"
    );

    engine
        .apply(
            &principal,
            &shards[2],
            &w2,
            "handoff-w2-alpha",
            vec![Mutation::Upsert {
                document: Document {
                    key: "s2-w2-handoff-alpha".into(),
                    vector: vec![0.0, 0.0, 1.0, 0.0],
                    metadata: BTreeMap::from([("tag".into(), serde_json::json!("alpha"))]),
                    text: None,
                },
            }],
        )
        .await
        .unwrap();

    // Verify Strong path sees w2 write immediately before checkpoint or tree refresh.
    let (strong_snaps, _) =
        select_sharded_query_snapshots(&engine, &principal, &record, ReadConsistency::Strong)
            .await
            .unwrap();
    assert!(!engine.shard_filter_definitely_empty_on_snapshot_compiled(
        &shards[2],
        &strong_snaps[2],
        &compiled,
        &alpha_filter,
    ));
    let strong_elig = ShardFilterEligibility::from_snapshots(
        &engine,
        &shards,
        &strong_snaps,
        Some(&alpha_filter),
    )
    .unwrap();
    assert!(strong_elig.allows(2));
    let (pre_tree_resp, _) = execute_native_query_sharded(
        &api,
        &record,
        &strong_snaps,
        ReadConsistency::Strong,
        0,
        make_alpha_query_request(&record.name, vec![0.0, 0.0, 1.0, 0.0], alpha_filter.clone()),
        None,
        Vec::new(),
        0,
    )
    .await
    .unwrap();
    assert!(
        pre_tree_resp
            .hits
            .iter()
            .any(|h| h.key == "s2-w2-handoff-alpha"),
        "stale GlobalReadTree v1 must still expand to w2 handoff doc, got {:?}",
        pre_tree_resp.hits
    );

    // Checkpoint via w2 and publish refreshed GlobalReadTree v2.
    engine
        .checkpoint(&principal, &shards[2], &w2, 1)
        .await
        .unwrap();
    let tree2 = build_and_publish_global_read_tree(
        blobs.as_ref(),
        metadata.as_ref(),
        principal.tenant(),
        &record.id.index,
        &record.schema,
        &shards,
        3,
        1,
    )
    .await
    .unwrap();

    // Advance tokio clock past GlobalTreeCache TTL so api loads refreshed GlobalReadTree v2.
    tokio::time::advance(std::time::Duration::from_secs(61)).await;
    let loaded2 = api
        .load_cached_global_tree(principal.tenant(), &record.id.index)
        .await
        .unwrap()
        .expect("tree v2 loaded after TTL");
    assert!(!Arc::ptr_eq(&loaded1, &loaded2));
    assert!(loaded2.manifest.created_at_ms >= loaded1.manifest.created_at_ms);
    assert_eq!(loaded2.manifest.shard_count, tree2.shard_count);

    // Refresh Strong snapshots and verify post-checkpoint + post-tree-refresh query returns w2 match.
    let (post_snaps, _) =
        select_sharded_query_snapshots(&engine, &principal, &record, ReadConsistency::Strong)
            .await
            .unwrap();
    assert!(!engine.shard_filter_definitely_empty_on_snapshot_compiled(
        &shards[2],
        &post_snaps[2],
        &compiled,
        &alpha_filter,
    ));
    let (post_tree_resp, _) = execute_native_query_sharded(
        &api,
        &record,
        &post_snaps,
        ReadConsistency::Strong,
        0,
        make_alpha_query_request(&record.name, vec![0.0, 0.0, 1.0, 0.0], alpha_filter),
        None,
        Vec::new(),
        0,
    )
    .await
    .unwrap();
    assert!(
        post_tree_resp
            .hits
            .iter()
            .any(|h| h.key == "s2-w2-handoff-alpha"),
        "refreshed GlobalReadTree v2 query must return w2 match, got {:?}",
        post_tree_resp.hits
    );
}

#[tokio::test]
async fn filtered_expansion_covers_query_vectors_and_hybrid_paths() {
    use crate::{
        checkpoint::build_and_publish_global_read_tree,
        model::{Document, Mutation},
    };

    let (metadata, blobs, engine, api, principal, record, shards) =
        setup_freshness_sharded_fixture("tenant-gate2-all-paths", 1).await;

    let writer2 = engine
        .claim_writer(&principal, &shards[2], "w1")
        .await
        .unwrap();
    engine
        .apply(
            &principal,
            &shards[2],
            &writer2,
            "seed-s2-target",
            vec![Mutation::Upsert {
                document: Document {
                    key: "s2-sparse-hit".into(),
                    vector: vec![1.0, 0.0, 0.0, 0.0],
                    metadata: BTreeMap::from([("tag".into(), serde_json::json!("rare-hit"))]),
                    text: Some("quantum retrieval signal".into()),
                },
            }],
        )
        .await
        .unwrap();
    engine
        .checkpoint(&principal, &shards[2], &writer2, 1)
        .await
        .unwrap();

    let _ = build_and_publish_global_read_tree(
        blobs.as_ref(),
        metadata.as_ref(),
        principal.tenant(),
        &record.id.index,
        &record.schema,
        &shards,
        3,
        1,
    )
    .await
    .unwrap();

    let rare_filter = Filter::Eq {
        field: "tag".into(),
        value: serde_json::json!("rare-hit"),
    };
    let mut stage = VectorReadStage::default();
    let (vec_hits, vec_docs, _) = query_vectors_sharded(
        &api,
        &principal,
        &record,
        &[0.0, 1.0, 0.0, 0.0],
        5,
        Some(&rare_filter),
        None,
        &mut stage,
    )
    .await
    .unwrap();
    assert_eq!(vec_hits.len(), 1);
    assert_eq!(vec_hits[0].key, "s2-sparse-hit");
    assert!(vec_docs.contains_key("s2-sparse-hit"));

    #[cfg(feature = "lexical-search")]
    {
        let (strong_snaps, _) =
            select_sharded_query_snapshots(&engine, &principal, &record, ReadConsistency::Strong)
                .await
                .unwrap();
        let hybrid_req = NativeQueryRequest {
            namespace: crate::api::native::NamespaceRef {
                namespace: "bucket".into(),
                index: record.name.clone(),
            },
            mode: NativeQueryMode::Hybrid,
            vector: Some(vec![0.0, 1.0, 0.0, 0.0]),
            text_query: Some("quantum".into()),
            top_k: 5,
            filter: Some(rare_filter),
            fusion: crate::text::FusionStrategy::default(),
            include_metadata: false,
            include_vector: false,
            include_text: false,
        };
        let (hybrid_resp, _) = execute_native_query_sharded(
            &api,
            &record,
            &strong_snaps,
            ReadConsistency::Strong,
            0,
            hybrid_req,
            None,
            Vec::new(),
            0,
        )
        .await
        .unwrap();
        assert_eq!(hybrid_resp.hits.len(), 1);
        assert_eq!(hybrid_resp.hits[0].key, "s2-sparse-hit");
    }
}

#[test]
fn shard_filter_eligibility_512_and_1024_inline_iter_ones_parity() {
    for shard_count in [512usize, 1_024] {
        // 1. Empty (all shards pruned).
        let empty = ShardFilterEligibility::from_predicate(shard_count, |idx| Some(idx as u64));
        assert!(
            empty.bits.is_inline(),
            "shard_count={shard_count} must stay inline"
        );
        assert!(empty.is_empty());
        assert!(empty.pruned_any());
        assert_eq!(empty.eligible_count(), 0);
        assert_eq!(empty.skipped_max_age_ms(), (shard_count - 1) as u64);
        assert!(empty.eligible_indices().is_empty());
        assert!(!empty.allows(0));
        assert!(!empty.allows(shard_count));
        assert!(!empty.allows(usize::MAX));

        // 2. Sparse (~1% eligible).
        let sparse = ShardFilterEligibility::from_predicate(shard_count, |idx| {
            (idx % 100 != 0).then_some(50)
        });
        assert!(sparse.bits.is_inline());
        let sparse_expected: Vec<usize> = (0..shard_count).filter(|i| i % 100 == 0).collect();
        assert_eq!(sparse.eligible_count(), sparse_expected.len());
        assert_eq!(sparse.eligible_indices(), sparse_expected);
        assert_eq!(
            sparse.eligible_indices(),
            sparse.bits.iter_ones().collect::<Vec<_>>()
        );

        // 3. Dense (~99% eligible).
        let dense = ShardFilterEligibility::from_predicate(shard_count, |idx| {
            (idx % 100 == 0).then_some(75)
        });
        assert!(dense.bits.is_inline());
        let dense_expected: Vec<usize> = (0..shard_count).filter(|i| i % 100 != 0).collect();
        assert_eq!(dense.eligible_count(), dense_expected.len());
        assert_eq!(dense.eligible_indices(), dense_expected);
        assert_eq!(
            dense.eligible_indices(),
            dense.bits.iter_ones().collect::<Vec<_>>()
        );

        // 4. Boundary ordinals across 64-bit word and 512/1024 limits.
        let boundary_set = [0usize, 63, 64, 511, 512, 1_023];
        let boundary = ShardFilterEligibility::from_predicate(shard_count, |idx| {
            (!boundary_set.contains(&idx)).then_some(10)
        });
        assert!(boundary.bits.is_inline());
        let boundary_expected: Vec<usize> = boundary_set
            .iter()
            .copied()
            .filter(|&idx| idx < shard_count)
            .collect();
        assert_eq!(boundary.eligible_count(), boundary_expected.len());
        assert_eq!(boundary.eligible_indices(), boundary_expected);
        assert_eq!(
            boundary.eligible_indices(),
            boundary.bits.iter_ones().collect::<Vec<_>>()
        );
        for &ord in &boundary_expected {
            assert!(boundary.allows(ord));
        }
        assert!(!boundary.allows(shard_count));
        assert!(!boundary.allows(usize::MAX));
    }
}

#[tokio::test]
async fn filtered_global_rerank_respects_cpu_admission_across_multiple_waves() {
    use crate::{
        api::ApiConfig,
        catalog::MemoryCatalog,
        checkpoint::build_and_publish_global_read_tree,
        engine::EngineLimits,
        metadata::memory::MemoryMetadata,
        model::{Document, FORMAT_VERSION, IndexSchema, Metric, Mutation},
        storage::ObjectStoreBlob,
    };
    use object_store::memory::InMemory;

    for cpu_tasks in [1usize, 2usize] {
        let metadata = Arc::new(MemoryMetadata::default());
        let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
        let hier_opts = s3v_index::HierarchicalTrainingOptions {
            target_posting_bytes: 4_096,
            l0_clusters: 1,
            l1_per_l0: 1,
            samples_per_centroid: 16,
            seed: 7,
            ..Default::default()
        };
        let engine = Arc::new(
            Engine::with_limits(
                metadata.clone(),
                blobs.clone(),
                EngineLimits {
                    operations: 8,
                    cpu_tasks,
                    background_operations: 1,
                },
            )
            .unwrap()
            .with_checkpoint_cache(16 * 1024 * 1024)
            .with_centroid_scoring_cpu_wait(std::time::Duration::ZERO)
            .unwrap()
            .with_shared_checkpoint_loads(true)
            .with_hierarchical_ivf(hier_opts)
            .unwrap()
            .with_centroid_probes(16)
            .with_exrabitq4_compact_candidates(Some(16), true),
        );
        let api = Arc::new(
            Api::new(
                engine.clone(),
                catalog,
                ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "filtered-wave-test".into(),
                },
            )
            .unwrap()
            .with_global_tree_shard_probes(4),
        );
        let principal = Principal::local(format!("tenant-wave-cpu{cpu_tasks}")).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        let mut shards = Vec::with_capacity(4);
        for s in 0..4usize {
            let id = IndexId {
                tenant: principal.tenant().to_owned(),
                index: format!("wave-s{s}"),
            };
            engine.create_index(&principal, &id, &schema).await.unwrap();
            let w = engine.claim_writer(&principal, &id, "w").await.unwrap();
            let mut mutations = Vec::with_capacity(s3v_index::MIN_RECORDS);
            for i in 0..s3v_index::MIN_RECORDS {
                let is_match = i == 0;
                mutations.push(Mutation::Upsert {
                    document: Document {
                        key: format!("s{s}-d{i:04}"),
                        vector: if is_match {
                            vec![1.0 - (s as f32) * 0.1, 0.1 * (s as f32 + 1.0), 0.0, 0.0]
                        } else {
                            vec![0.0, 0.0, 1.0, ((i % 7) as f32) * 0.1]
                        },
                        metadata: BTreeMap::from([(
                            "tag".into(),
                            serde_json::json!(if is_match { "target" } else { "skip" }),
                        )]),
                        text: None,
                    },
                });
            }
            for (chunk_idx, chunk) in mutations.chunks(256).enumerate() {
                engine
                    .apply(
                        &principal,
                        &id,
                        &w,
                        &format!("seed-{s}-{chunk_idx}"),
                        chunk.to_vec(),
                    )
                    .await
                    .unwrap();
            }
            engine.checkpoint(&principal, &id, &w, 0).await.unwrap();
            shards.push(id);
        }
        let record = IndexRecord {
            bucket: "bucket".into(),
            name: "idx".into(),
            id: shards[0].clone(),
            shard_ids: shards.clone(),
            shard_buckets: Vec::new(),
            shard_routing: Default::default(),
            virtual_partition_map: None,
            write_fence_epoch: 0,
            last_committed_rebalance: None,
            schema: schema.clone(),
            created_at_ms: 1,
            non_filterable_metadata_keys: Vec::new(),
            tags: BTreeMap::new(),
        };
        api.refresh_index_after_rebalance(
            principal.tenant(),
            &record.bucket,
            &record.name,
            Arc::new(record.clone()),
        );
        let _ = build_and_publish_global_read_tree(
            blobs.as_ref(),
            metadata.as_ref(),
            principal.tenant(),
            &record.id.index,
            &schema,
            &shards,
            4,
            1,
        )
        .await
        .unwrap();

        let filter = Filter::Eq {
            field: "tag".into(),
            value: serde_json::json!("target"),
        };
        let query = [1.0_f32, 0.0, 0.0, 0.0];
        let mut stage = VectorReadStage::default();
        let (ev_hits, _, _) = query_vectors_sharded(
            &api,
            &principal,
            &record,
            &query,
            4,
            Some(&filter),
            None,
            &mut stage,
        )
        .await
        .expect("eventual filtered multi-wave search must not trigger capacity error");
        assert_eq!(ev_hits.len(), 4, "cpu_tasks={cpu_tasks}");
        assert_eq!(ev_hits[0].key, "s0-d0000");

        let (strong_snaps, _) =
            select_sharded_query_snapshots(&engine, &principal, &record, ReadConsistency::Strong)
                .await
                .unwrap();
        let mut deferred_contexts = Vec::new();
        let hedge_budget = new_request_hedge_budget(&engine, ReadConsistency::Strong);
        let st_probe = probe_vector_snapshots(
            &engine,
            shards.into_iter().zip(strong_snaps).collect(),
            &query,
            4,
            Some(&filter),
            ReadConsistency::Strong,
            vector_read_deadline(),
            &mut deferred_contexts,
            &hedge_budget,
        )
        .await
        .expect("strong filtered multi-wave search must not trigger capacity error");
        assert_eq!(st_probe.payloads.len(), 4, "cpu_tasks={cpu_tasks}");
        assert_eq!(st_probe.payloads[0].search_hit().key, "s0-d0000");
    }
}

mod deferred_sharded_tests {
    use super::*;
    use crate::{
        api::{
            ApiConfig,
            native::{NamespaceRef, NativeApi, NativeSearchRequest},
        },
        catalog::MemoryCatalog,
        checkpoint::build_and_publish_global_read_tree,
        crypto::{EnvelopeCodec, LocalKeyManager, SecretKey},
        engine::EngineLimits,
        metadata::memory::MemoryMetadata,
        model::{Document, FORMAT_VERSION, IndexSchema, Metric, Mutation, ObjectRef},
        storage::{BlobStore, ObjectStoreBlob, PlaintextRangeTarget, PreparedBlob, UploadedObject},
        text::FusionStrategy,
    };
    use bytes::Bytes;
    use object_store::memory::InMemory;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use tokio::sync::Notify;

    struct CountingReadObjectStore {
        inner: Arc<InMemory>,
        get_calls: AtomicUsize,
        rerank_get_calls: AtomicUsize,
        rerank_range_calls: AtomicUsize,
    }

    impl CountingReadObjectStore {
        fn new(inner: Arc<InMemory>) -> Self {
            Self {
                inner,
                get_calls: AtomicUsize::new(0),
                rerank_get_calls: AtomicUsize::new(0),
                rerank_range_calls: AtomicUsize::new(0),
            }
        }

        fn reset(&self) {
            self.get_calls.store(0, Ordering::SeqCst);
            self.rerank_get_calls.store(0, Ordering::SeqCst);
            self.rerank_range_calls.store(0, Ordering::SeqCst);
        }
    }

    impl std::fmt::Display for CountingReadObjectStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "CountingReadObjectStore")
        }
    }

    impl std::fmt::Debug for CountingReadObjectStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "CountingReadObjectStore")
        }
    }

    #[async_trait::async_trait]
    impl object_store::ObjectStore for CountingReadObjectStore {
        async fn put_opts(
            &self,
            location: &object_store::path::Path,
            payload: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &object_store::path::Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &object_store::path::Path,
            opts: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            let is_head = opts.head;
            let res = self.inner.get_opts(location, opts).await?;
            if !is_head {
                self.get_calls.fetch_add(1, Ordering::SeqCst);
                if location.as_ref().contains("l1-rerank") {
                    self.rerank_get_calls.fetch_add(1, Ordering::SeqCst);
                }
            }
            Ok(res)
        }

        async fn get_ranges(
            &self,
            location: &object_store::path::Path,
            ranges: &[std::ops::Range<u64>],
        ) -> object_store::Result<Vec<Bytes>> {
            if location.as_ref().contains("l1-rerank") {
                self.rerank_range_calls.fetch_add(1, Ordering::SeqCst);
            }
            self.inner.get_ranges(location, ranges).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<
                'static,
                object_store::Result<object_store::path::Path>,
            >,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
        {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &object_store::path::Path,
            to: &object_store::path::Path,
            opts: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, opts).await
        }
    }

    struct CountingReadStore {
        inner: Arc<dyn BlobStore>,
        rerank_gets: AtomicUsize,
        rerank_range_calls: AtomicUsize,
        rerank_range_slices: AtomicUsize,
        rerank_range_bytes: AtomicUsize,
        rerank_range_keys: Mutex<Vec<String>>,
        stage_a_range_calls: AtomicUsize,
        stage_a_range_slices: AtomicUsize,
        stage_b_range_calls: AtomicUsize,
        stage_b_range_slices: AtomicUsize,
        stage_b_shards: Mutex<std::collections::BTreeSet<String>>,
        stage_b_fetched_slices: Mutex<Vec<Bytes>>,
        max_rerank_object_bytes: AtomicUsize,
        stage_b_gate_key: Mutex<Option<String>>,
        stage_b_entered: Arc<Notify>,
        stage_b_release: Arc<Notify>,
        range_gate_shard: Mutex<Option<String>>,
        range_gate_primary_only: AtomicBool,
        range_gate_remaining: AtomicUsize,
        range_gate_entered_count: AtomicUsize,
        range_gate_release_epoch: AtomicUsize,
        range_gate_entered: Arc<Notify>,
        range_gate_release: Arc<Notify>,
        range_fail_shard: Mutex<Option<String>>,
        range_fail_duplicate_only: AtomicBool,
        range_fail_entered: Arc<Notify>,
        range_not_found_shard: Mutex<Option<String>>,
        wave_watch_prefixes: Mutex<Vec<String>>,
        wave_watch_hit: Arc<Notify>,
        stage_b_inflight: AtomicUsize,
        stage_b_max_inflight: AtomicUsize,
    }

    struct InflightCounterGuard<'a>(Option<&'a AtomicUsize>);

    impl Drop for InflightCounterGuard<'_> {
        fn drop(&mut self) {
            if let Some(counter) = self.0 {
                counter.fetch_sub(1, Ordering::SeqCst);
            }
        }
    }

    impl CountingReadStore {
        fn new(inner: Arc<dyn BlobStore>) -> Self {
            Self {
                inner,
                rerank_gets: AtomicUsize::new(0),
                rerank_range_calls: AtomicUsize::new(0),
                rerank_range_slices: AtomicUsize::new(0),
                rerank_range_bytes: AtomicUsize::new(0),
                rerank_range_keys: Mutex::new(Vec::new()),
                stage_a_range_calls: AtomicUsize::new(0),
                stage_a_range_slices: AtomicUsize::new(0),
                stage_b_range_calls: AtomicUsize::new(0),
                stage_b_range_slices: AtomicUsize::new(0),
                stage_b_shards: Mutex::new(std::collections::BTreeSet::new()),
                stage_b_fetched_slices: Mutex::new(Vec::new()),
                max_rerank_object_bytes: AtomicUsize::new(0),
                stage_b_gate_key: Mutex::new(None),
                stage_b_entered: Arc::new(Notify::new()),
                stage_b_release: Arc::new(Notify::new()),
                range_gate_shard: Mutex::new(None),
                range_gate_primary_only: AtomicBool::new(false),
                range_gate_remaining: AtomicUsize::new(1),
                range_gate_entered_count: AtomicUsize::new(0),
                range_gate_release_epoch: AtomicUsize::new(0),
                range_gate_entered: Arc::new(Notify::new()),
                range_gate_release: Arc::new(Notify::new()),
                range_fail_shard: Mutex::new(None),
                range_fail_duplicate_only: AtomicBool::new(false),
                range_fail_entered: Arc::new(Notify::new()),
                range_not_found_shard: Mutex::new(None),
                wave_watch_prefixes: Mutex::new(Vec::new()),
                wave_watch_hit: Arc::new(Notify::new()),
                stage_b_inflight: AtomicUsize::new(0),
                stage_b_max_inflight: AtomicUsize::new(0),
            }
        }

        fn reset(&self) {
            self.rerank_gets.store(0, Ordering::SeqCst);
            self.rerank_range_calls.store(0, Ordering::SeqCst);
            self.rerank_range_slices.store(0, Ordering::SeqCst);
            self.rerank_range_bytes.store(0, Ordering::SeqCst);
            self.rerank_range_keys.lock().unwrap().clear();
            self.stage_a_range_calls.store(0, Ordering::SeqCst);
            self.stage_a_range_slices.store(0, Ordering::SeqCst);
            self.stage_b_range_calls.store(0, Ordering::SeqCst);
            self.stage_b_range_slices.store(0, Ordering::SeqCst);
            self.stage_b_shards.lock().unwrap().clear();
            self.stage_b_fetched_slices.lock().unwrap().clear();
        }

        fn release_range_gate(&self) {
            let _gate = self.range_gate_shard.lock().unwrap();
            self.range_gate_release_epoch.fetch_add(1, Ordering::SeqCst);
            self.range_gate_release.notify_waiters();
        }

        fn release_and_clear_range_gate(&self) {
            let mut gate = self.range_gate_shard.lock().unwrap();
            *gate = None;
            self.range_gate_release_epoch.fetch_add(1, Ordering::SeqCst);
            self.range_gate_release.notify_waiters();
        }

        fn rerank_totals(&self) -> (usize, usize, usize, usize) {
            (
                self.rerank_gets.load(Ordering::SeqCst),
                self.rerank_range_calls.load(Ordering::SeqCst),
                self.rerank_range_slices.load(Ordering::SeqCst),
                self.rerank_range_bytes.load(Ordering::SeqCst),
            )
        }

        fn stage_a_totals(&self) -> (usize, usize) {
            (
                self.stage_a_range_calls.load(Ordering::SeqCst),
                self.stage_a_range_slices.load(Ordering::SeqCst),
            )
        }

        fn stage_b_totals(&self) -> (usize, usize) {
            (
                self.stage_b_range_calls.load(Ordering::SeqCst),
                self.stage_b_range_slices.load(Ordering::SeqCst),
            )
        }

        fn stage_b_shards(&self) -> std::collections::BTreeSet<String> {
            self.stage_b_shards.lock().unwrap().clone()
        }

        fn stage_b_fetched_row_tags(
            &self,
            shard_count: usize,
            total_docs: usize,
        ) -> std::collections::BTreeSet<(usize, usize)> {
            let slices = self.stage_b_fetched_slices.lock().unwrap();
            let mut found = std::collections::BTreeSet::new();
            for slice in slices.iter() {
                let bytes = slice.as_ref();
                for s in 0..shard_count {
                    for row in 0..total_docs {
                        let pat = format!("common-token shard-{s} row-{row}");
                        let pbytes = pat.as_bytes();
                        let mut pos = 0;
                        while let Some(offset) =
                            bytes[pos..].windows(pbytes.len()).position(|w| w == pbytes)
                        {
                            let after = pos + offset + pbytes.len();
                            let next_is_digit =
                                bytes.get(after).is_some_and(|b| b.is_ascii_digit());
                            if !next_is_digit {
                                found.insert((s, row));
                                break;
                            }
                            pos += offset + 1;
                        }
                    }
                }
            }
            found
        }

        async fn enter_rerank_range_call(
            &self,
            key: &str,
            ranges: &[std::ops::Range<u64>],
        ) -> (bool, bool, InflightCounterGuard<'_>, bool) {
            self.rerank_range_calls.fetch_add(1, Ordering::SeqCst);
            self.rerank_range_slices
                .fetch_add(ranges.len(), Ordering::SeqCst);
            let bytes: usize = ranges.iter().map(|r| (r.end - r.start) as usize).sum();
            self.rerank_range_bytes.fetch_add(bytes, Ordering::SeqCst);
            self.rerank_range_keys.lock().unwrap().push(key.to_owned());
            let is_offset_probe = !ranges.is_empty() && ranges.iter().all(|r| r.end - r.start == 8);
            // Stage B winner materialization begins on each winning shard with an 8-byte
            // metadata offset-entry read, followed by the winning metadata blob read(s).
            let is_stage_b = {
                let mut shards = self.stage_b_shards.lock().unwrap();
                if shards.contains(key) || is_offset_probe {
                    shards.insert(key.to_owned());
                    true
                } else {
                    false
                }
            };
            let guard = if is_stage_b {
                self.stage_b_range_calls.fetch_add(1, Ordering::SeqCst);
                self.stage_b_range_slices
                    .fetch_add(ranges.len(), Ordering::SeqCst);
                let active = self.stage_b_inflight.fetch_add(1, Ordering::SeqCst) + 1;
                self.stage_b_max_inflight
                    .fetch_max(active, Ordering::SeqCst);
                InflightCounterGuard(Some(&self.stage_b_inflight))
            } else {
                self.stage_a_range_calls.fetch_add(1, Ordering::SeqCst);
                self.stage_a_range_slices
                    .fetch_add(ranges.len(), Ordering::SeqCst);
                InflightCounterGuard(None)
            };
            if !is_stage_b {
                let watch_hit = self
                    .wave_watch_prefixes
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|prefix| key.contains(prefix));
                if watch_hit {
                    self.wave_watch_hit.notify_waiters();
                }
                let is_dup = is_hedge_duplicate_attempt();
                let gate_wait_epoch =
                    if !self.range_gate_primary_only.load(Ordering::SeqCst) || !is_dup {
                        let mut gate = self.range_gate_shard.lock().unwrap();
                        if gate.as_deref().is_some_and(|sub| key.contains(sub)) {
                            let rem = self
                                .range_gate_remaining
                                .load(Ordering::SeqCst)
                                .saturating_sub(1);
                            self.range_gate_remaining.store(rem, Ordering::SeqCst);
                            if rem == 0 {
                                *gate = None;
                            }
                            Some(self.range_gate_release_epoch.load(Ordering::SeqCst))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                if let Some(wait_epoch) = gate_wait_epoch {
                    self.range_gate_entered_count.fetch_add(1, Ordering::SeqCst);
                    self.range_gate_entered.notify_waiters();
                    loop {
                        let released = self.range_gate_release.notified();
                        tokio::pin!(released);
                        released.as_mut().enable();
                        if self.range_gate_release_epoch.load(Ordering::SeqCst) != wait_epoch {
                            break;
                        }
                        released.await;
                    }
                }
                let fail_hit = if !self.range_fail_duplicate_only.load(Ordering::SeqCst) || is_dup {
                    let mut fail = self.range_fail_shard.lock().unwrap();
                    if fail.as_deref().is_some_and(|sub| key.contains(sub)) {
                        *fail = None;
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                if fail_hit {
                    self.range_fail_entered.notify_waiters();
                    return (is_stage_b, is_offset_probe, guard, true);
                }
            }
            self.maybe_gate_stage_b(key, ranges).await;
            (is_stage_b, is_offset_probe, guard, false)
        }

        async fn maybe_gate_stage_b(&self, key: &str, ranges: &[std::ops::Range<u64>]) {
            let matches = {
                let guard = self.stage_b_gate_key.lock().unwrap();
                guard.as_deref().is_some_and(|sub| {
                    key.contains("l1-rerank")
                        && key.contains(sub)
                        && !ranges.is_empty()
                        && ranges.iter().all(|r| r.end - r.start == 8)
                })
            };
            if matches {
                {
                    let mut guard = self.stage_b_gate_key.lock().unwrap();
                    *guard = None;
                }
                let released = self.stage_b_release.notified();
                tokio::pin!(released);
                released.as_mut().enable();
                self.stage_b_entered.notify_one();
                released.await;
            }
        }
    }

    #[async_trait::async_trait]
    impl BlobStore for CountingReadStore {
        async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
            if key.contains("l1-rerank") {
                self.max_rerank_object_bytes
                    .fetch_max(bytes.len(), Ordering::SeqCst);
            }
            self.inner.put(key, bytes).await
        }

        async fn put_with_range_descriptor(
            &self,
            key: &str,
            bytes: Bytes,
        ) -> Result<UploadedObject> {
            if key.contains("l1-rerank") {
                self.max_rerank_object_bytes
                    .fetch_max(bytes.len(), Ordering::SeqCst);
            }
            self.inner.put_with_range_descriptor(key, bytes).await
        }

        async fn prepare_put(&self, key: &str, payload: Bytes) -> Result<PreparedBlob> {
            self.inner.prepare_put(key, payload).await
        }

        async fn put_prepared(&self, prepared: PreparedBlob) -> Result<ObjectRef> {
            if prepared.reference().key.contains("l1-rerank") {
                self.max_rerank_object_bytes
                    .fetch_max(prepared.payload().len(), Ordering::SeqCst);
            }
            self.inner.put_prepared(prepared).await
        }

        async fn put_prepared_with_range_descriptor(
            &self,
            prepared: PreparedBlob,
        ) -> Result<UploadedObject> {
            let payload_len = prepared.payload().len();
            let uploaded = self
                .inner
                .put_prepared_with_range_descriptor(prepared)
                .await?;
            if uploaded.reference.key.contains("l1-rerank") {
                self.max_rerank_object_bytes
                    .fetch_max(payload_len, Ordering::SeqCst);
            }
            Ok(uploaded)
        }

        async fn delete(&self, id: &IndexId, reference: &ObjectRef) -> Result<()> {
            self.inner.delete(id, reference).await
        }

        fn evict_tenant_cipher_cache(&self, tenant: &str) {
            self.inner.evict_tenant_cipher_cache(tenant);
        }

        async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
            if reference.key.contains("l1-rerank") {
                self.rerank_gets.fetch_add(1, Ordering::SeqCst);
            }
            self.inner.get(reference).await
        }

        async fn get_plaintext_ranges(
            &self,
            reference: &ObjectRef,
            ranges: &[std::ops::Range<u64>],
        ) -> Result<Vec<Bytes>> {
            if reference.key.contains("l1-rerank") {
                let (is_stage_b, is_offset_probe, _guard, inject_fail) =
                    self.enter_rerank_range_call(&reference.key, ranges).await;
                if self
                    .range_not_found_shard
                    .lock()
                    .unwrap()
                    .as_deref()
                    .is_some_and(|sub| reference.key.contains(sub))
                {
                    *self.range_not_found_shard.lock().unwrap() = None;
                    return Err(Error::NotFound);
                }
                if inject_fail {
                    return Err(Error::Dependency("injected range failure".into()));
                }
                let res = self.inner.get_plaintext_ranges(reference, ranges).await;
                if is_stage_b
                    && !is_offset_probe
                    && let Ok(slices) = &res
                {
                    self.stage_b_fetched_slices
                        .lock()
                        .unwrap()
                        .extend(slices.iter().cloned());
                }
                return res;
            }
            self.inner.get_plaintext_ranges(reference, ranges).await
        }

        async fn get_plaintext_ranges_with_descriptor(
            &self,
            target: PlaintextRangeTarget<'_>,
            ranges: &[std::ops::Range<u64>],
        ) -> Result<Vec<Bytes>> {
            if target.reference.key.contains("l1-rerank") {
                let (is_stage_b, is_offset_probe, _guard, inject_fail) = self
                    .enter_rerank_range_call(&target.reference.key, ranges)
                    .await;
                if self
                    .range_not_found_shard
                    .lock()
                    .unwrap()
                    .as_deref()
                    .is_some_and(|sub| target.reference.key.contains(sub))
                {
                    *self.range_not_found_shard.lock().unwrap() = None;
                    return Err(Error::NotFound);
                }
                if inject_fail {
                    return Err(Error::Dependency("injected range failure".into()));
                }
                let res = self
                    .inner
                    .get_plaintext_ranges_with_descriptor(target, ranges)
                    .await;
                if is_stage_b
                    && !is_offset_probe
                    && let Ok(slices) = &res
                {
                    self.stage_b_fetched_slices
                        .lock()
                        .unwrap()
                        .extend(slices.iter().cloned());
                }
                return res;
            }
            self.inner
                .get_plaintext_ranges_with_descriptor(target, ranges)
                .await
        }

        fn max_concurrent_range_batches(&self) -> usize {
            self.inner.max_concurrent_range_batches()
        }

        async fn read_global_tree_head(
            &self,
            key: &str,
        ) -> Result<Option<(Bytes, Option<String>)>> {
            self.inner.read_global_tree_head(key).await
        }

        async fn cas_put_global_tree_head(
            &self,
            key: &str,
            bytes: Bytes,
            expected_etag: Option<&str>,
        ) -> Result<ObjectRef> {
            self.inner
                .cas_put_global_tree_head(key, bytes, expected_etag)
                .await
        }
    }

    struct ShardedColdFixture {
        metadata: Arc<MemoryMetadata>,
        catalog: Arc<MemoryCatalog>,
        obj_store: Arc<CountingReadObjectStore>,
        _blobs: Arc<CountingReadStore>,
        keys: Arc<LocalKeyManager>,
        principal: Principal,
        schema: IndexSchema,
        _record: IndexRecord,
        shards: Vec<IndexId>,
        writers: Vec<crate::model::WriterToken>,
        all_docs: BTreeMap<String, VersionedDocument>,
    }

    async fn dispatch_query_vectors(
        api: &Api,
        principal: &Principal,
        body: serde_json::Value,
    ) -> serde_json::Value {
        let bytes = serde_json::to_vec(&body).unwrap();
        let resp = api.dispatch(principal, "QueryVectors", &bytes).await;
        assert_eq!(
            resp.status, 200,
            "QueryVectors failed with status {}: {}",
            resp.status, resp.body
        );
        resp.body
    }

    fn build_cold_reader_api(
        fixture: &ShardedColdFixture,
        limits: EngineLimits,
        rerank_limit: usize,
    ) -> (Arc<Engine>, Arc<Api>) {
        let cold_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
        let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
            ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(cold_codec),
        )));
        build_cold_reader_api_with_store(fixture, reader_blobs, limits, rerank_limit)
    }

    fn build_cold_reader_api_with_store(
        fixture: &ShardedColdFixture,
        reader_blobs: Arc<CountingReadStore>,
        limits: EngineLimits,
        rerank_limit: usize,
    ) -> (Arc<Engine>, Arc<Api>) {
        let hier_opts = s3v_index::HierarchicalTrainingOptions {
            target_posting_bytes: 256 * 1024,
            l0_clusters: 1,
            l1_per_l0: 1,
            samples_per_centroid: 16,
            colocated_max_bytes: None,
            seed: 7,
            ..Default::default()
        };
        let engine = Arc::new(
            Engine::with_limits(fixture.metadata.clone(), reader_blobs, limits)
                .unwrap()
                .with_vector_only_checkpoints(true)
                .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
                .with_hierarchical_ivf(hier_opts)
                .unwrap()
                .with_centroid_probes(4)
                .with_rabitq_compact_candidates(Some(rerank_limit), true)
                .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16)),
        );
        let api = Arc::new(
            Api::new(
                engine.clone(),
                fixture.catalog.clone(),
                ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "cold-reader-test".into(),
                },
            )
            .unwrap(),
        );
        (engine, api)
    }

    async fn setup_cold_encrypted_sharded_fixture(
        tenant: &str,
        shard_count: usize,
        rerank_limit: usize,
    ) -> ShardedColdFixture {
        setup_cold_encrypted_sharded_fixture_named(
            tenant,
            "bucket",
            "idx",
            shard_count,
            rerank_limit,
        )
        .await
    }

    async fn setup_cold_encrypted_sharded_fixture_named(
        tenant: &str,
        bucket_name: &str,
        index_name: &str,
        shard_count: usize,
        rerank_limit: usize,
    ) -> ShardedColdFixture {
        use crate::catalog::Catalog;

        let metadata = Arc::new(MemoryMetadata::default());
        let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
        let mem = Arc::new(InMemory::new());
        let obj_store = Arc::new(CountingReadObjectStore::new(mem));
        let principal = Principal::local(tenant.to_owned()).unwrap();
        let keys = Arc::new(
            LocalKeyManager::new(
                principal.tenant().to_owned(),
                "kek-sharded-deferred".into(),
                SecretKey::new([9; 32]),
            )
            .unwrap(),
        );
        let write_codec = Arc::new(EnvelopeCodec::new(keys.clone()));
        let blobs = Arc::new(CountingReadStore::new(Arc::new(
            ObjectStoreBlob::new(obj_store.clone()).with_encryption(write_codec),
        )));
        let hier_opts = s3v_index::HierarchicalTrainingOptions {
            target_posting_bytes: 256 * 1024,
            l0_clusters: 1,
            l1_per_l0: 1,
            samples_per_centroid: 16,
            colocated_max_bytes: None,
            seed: 7,
            ..Default::default()
        };
        let writer_engine = Arc::new(
            Engine::new(metadata.clone(), blobs.clone())
                .with_hierarchical_ivf(hier_opts)
                .unwrap()
                .with_rabitq_compact_candidates(Some(rerank_limit), true)
                .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16)),
        );
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 64,
            metric: Metric::Euclidean,
        };
        catalog
            .create_bucket(principal.tenant(), bucket_name)
            .await
            .unwrap();
        let record = catalog
            .create_sharded_index(
                principal.tenant(),
                bucket_name,
                index_name,
                &schema,
                Vec::new(),
                shard_count,
            )
            .await
            .unwrap();
        let shards = record.effective_shards().to_vec();
        let mut writers = Vec::with_capacity(shard_count);
        let mut all_docs = BTreeMap::new();
        let total_docs = s3v_index::MIN_RECORDS.max(256);
        for (s, id) in shards.iter().enumerate() {
            let w = writer_engine
                .claim_writer(&principal, id, "w-cold")
                .await
                .unwrap();
            for start in (0..total_docs).step_by(16) {
                let mutations: Vec<Mutation> = (start..(start + 16).min(total_docs))
                    .map(|row| {
                        let mut vector = vec![0.0_f32; schema.dimension];
                        // Row 0 on each shard sits near the query origin with unique distance.
                        vector[0] = if row == 0 {
                            0.05 * (s as f32 + 1.0)
                        } else {
                            (row + 1) as f32
                        };
                        vector[1] = (row % 7) as f32;
                        let doc = Document {
                            key: format!("s{s}-doc-{row:04}"),
                            vector,
                            text: Some(format!("common-token shard-{s} row-{row}")),
                            metadata: BTreeMap::from([
                                ("shard".into(), serde_json::json!(s)),
                                ("row".into(), serde_json::json!(row)),
                                (
                                    "group".into(),
                                    serde_json::json!(if row % 2 == 0 { "even" } else { "odd" }),
                                ),
                                ("pad".into(), serde_json::json!("p".repeat(320))),
                            ]),
                        };
                        Mutation::Upsert { document: doc }
                    })
                    .collect();
                let token = writer_engine
                    .apply(
                        &principal,
                        id,
                        &w,
                        &format!("seed-{s}-{start}"),
                        mutations.clone(),
                    )
                    .await
                    .unwrap();
                for mutation in mutations {
                    if let Mutation::Upsert { document } = mutation {
                        all_docs.insert(
                            document.key.clone(),
                            VersionedDocument {
                                document,
                                sequence: token.last_sequence,
                            },
                        );
                    }
                }
            }
            writer_engine
                .checkpoint(&principal, id, &w, 0)
                .await
                .unwrap();
            writers.push(w);
        }
        assert!(
            blobs.max_rerank_object_bytes.load(Ordering::SeqCst) > 64 * 1024,
            "fixture rerank page must exceed 64 KiB threshold"
        );
        let _ = build_and_publish_global_read_tree(
            blobs.as_ref(),
            metadata.as_ref(),
            principal.tenant(),
            &record.id.index,
            &schema,
            &shards,
            shard_count,
            1,
        )
        .await
        .unwrap();
        obj_store.reset();
        blobs.reset();
        ShardedColdFixture {
            metadata,
            catalog,
            obj_store,
            _blobs: blobs,
            keys,
            principal,
            schema,
            _record: record,
            shards,
            writers,
            all_docs,
        }
    }

    #[tokio::test]
    async fn sharded_cold_encrypted_late_materialization_reads_only_top_k_winners() {
        let fixture = setup_cold_encrypted_sharded_fixture("tenant-late-mat", 4, 24).await;
        let query_vec = vec![0.0_f32; fixture.schema.dimension];
        let top_k = 3usize;
        let expected =
            crate::query::exact_search(&fixture.schema, &fixture.all_docs, &query_vec, top_k, None)
                .unwrap();
        assert_eq!(expected.len(), top_k);

        // Baseline cold run with skip_matched_records=true (Stage A only, 0 metadata reads).
        let skip_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
        let skip_blobs = Arc::new(CountingReadStore::new(Arc::new(
            ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(skip_codec),
        )));
        let (_, skip_api) = build_cold_reader_api_with_store(
            &fixture,
            skip_blobs.clone(),
            EngineLimits::default(),
            24,
        );
        fixture.obj_store.reset();
        let skip_res = dispatch_query_vectors(
            &skip_api,
            &fixture.principal,
            serde_json::json!({
                "vectorBucketName": "bucket",
                "indexName": "idx",
                "topK": top_k,
                "queryVector": { "float32": query_vec },
                "returnDistance": true,
                "returnMetadata": false
            }),
        )
        .await;
        let (_, skip_range_calls, skip_slices, _) = skip_blobs.rerank_totals();
        assert_eq!(
            skip_blobs.stage_b_totals(),
            (0, 0),
            "cold skip query must perform zero Stage B metadata reads (skip_range_calls={skip_range_calls}, skip_slices={skip_slices})"
        );
        assert_eq!(
            fixture.obj_store.rerank_get_calls.load(Ordering::SeqCst),
            0,
            "cold skip query must make zero S3SE header probe GETs"
        );
        let skip_keys: Vec<String> = skip_res["vectors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v["key"].as_str().unwrap().to_owned())
            .collect();
        let expected_keys: Vec<String> = expected.iter().map(|h| h.key.clone()).collect();
        assert_eq!(skip_keys, expected_keys);

        // Cold run with returnMetadata=true: Stage A + Stage B only on top_k=3 winners.
        let meta_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
        let meta_blobs = Arc::new(CountingReadStore::new(Arc::new(
            ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(meta_codec),
        )));
        let (_, meta_api) = build_cold_reader_api_with_store(
            &fixture,
            meta_blobs.clone(),
            EngineLimits::default(),
            24,
        );
        fixture.obj_store.reset();
        let meta_res = dispatch_query_vectors(
            &meta_api,
            &fixture.principal,
            serde_json::json!({
                "vectorBucketName": "bucket",
                "indexName": "idx",
                "topK": top_k,
                "queryVector": { "float32": query_vec },
                "returnDistance": true,
                "returnMetadata": true
            }),
        )
        .await;
        assert_eq!(
            fixture.obj_store.rerank_get_calls.load(Ordering::SeqCst),
            0,
            "cold returnMetadata=true must make zero S3SE header probe GETs"
        );
        let (meta_gets, meta_range_calls, meta_slices, _) = meta_blobs.rerank_totals();
        assert_eq!(meta_gets, 0);
        let (meta_stage_a_calls, meta_stage_a_slices) = meta_blobs.stage_a_totals();
        let (meta_stage_b_calls, meta_stage_b_slices) = meta_blobs.stage_b_totals();
        assert!(
            meta_stage_b_calls > 0
                && meta_stage_b_calls <= top_k * 2
                && meta_stage_b_slices > 0
                && meta_stage_b_slices <= top_k * 2,
            "Stage B must materialize <= top_k ({top_k}) winner rows across all 4 shards (stage_b_calls={meta_stage_b_calls}, stage_b_slices={meta_stage_b_slices}, stage_a_calls={meta_stage_a_calls}, stage_a_slices={meta_stage_a_slices}, total_calls={meta_range_calls}, total_slices={meta_slices})"
        );
        let meta_stage_b_shards = meta_blobs.stage_b_shards();
        for s in 0..3 {
            assert!(
                meta_stage_b_shards
                    .iter()
                    .any(|k| k.contains(&fixture.shards[s].index)),
                "Stage B missing winning shard {s}: {meta_stage_b_shards:?}"
            );
        }
        assert!(
            !meta_stage_b_shards
                .iter()
                .any(|k| k.contains(&fixture.shards[3].index)),
            "Stage B must not touch non-winning shard 3: {meta_stage_b_shards:?}"
        );
        let expected_winner_rows =
            std::collections::BTreeSet::from([(0usize, 0usize), (1, 0), (2, 0)]);
        let fetched_meta_rows = meta_blobs
            .stage_b_fetched_row_tags(fixture.shards.len(), s3v_index::MIN_RECORDS.max(256));
        assert_eq!(
            fetched_meta_rows, expected_winner_rows,
            "Stage B must fetch metadata ONLY for exact winning rows"
        );

        let vectors = meta_res["vectors"].as_array().unwrap();
        assert_eq!(vectors.len(), top_k);
        for (actual, exp) in vectors.iter().zip(expected.iter()) {
            assert_eq!(actual["key"].as_str().unwrap(), exp.key);
            assert!((actual["distance"].as_f64().unwrap() - exp.distance).abs() < 1e-4);
            let exp_meta =
                serde_json::to_value(&fixture.all_docs[&exp.key].document.metadata).unwrap();
            assert_eq!(actual["metadata"], exp_meta);
        }

        // NativeApi::query path on cold encrypted reader with include_metadata=false vs true.
        let native_skip_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
        let native_skip_blobs = Arc::new(CountingReadStore::new(Arc::new(
            ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(native_skip_codec),
        )));
        let (_, native_skip_api) = build_cold_reader_api_with_store(
            &fixture,
            native_skip_blobs.clone(),
            EngineLimits::default(),
            24,
        );
        fixture.obj_store.reset();
        let native_skip = NativeApi::new(native_skip_api);
        let native_skip_resp = native_skip
            .query(
                &fixture.principal,
                NativeQueryRequest {
                    namespace: NamespaceRef {
                        namespace: "bucket".into(),
                        index: "idx".into(),
                    },
                    mode: NativeQueryMode::Vector,
                    vector: Some(query_vec.clone()),
                    text_query: None,
                    top_k,
                    filter: None,
                    fusion: FusionStrategy::default(),
                    include_metadata: false,
                    include_vector: false,
                    include_text: false,
                },
            )
            .await
            .unwrap();
        assert_eq!(fixture.obj_store.rerank_get_calls.load(Ordering::SeqCst), 0);
        assert_eq!(
            native_skip_blobs.stage_b_totals(),
            (0, 0),
            "cold NativeApi include_metadata=false must perform zero Stage B reads"
        );
        assert_eq!(native_skip_resp.hits.len(), top_k);
        for (hit, exp) in native_skip_resp.hits.iter().zip(expected.iter()) {
            assert_eq!(hit.key, exp.key);
            assert!(hit.metadata.is_none());
        }

        let native_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
        let native_blobs = Arc::new(CountingReadStore::new(Arc::new(
            ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(native_codec),
        )));
        let (_, native_api) = build_cold_reader_api_with_store(
            &fixture,
            native_blobs.clone(),
            EngineLimits::default(),
            24,
        );
        fixture.obj_store.reset();
        let native = NativeApi::new(native_api);
        let native_resp = native
            .query(
                &fixture.principal,
                NativeQueryRequest {
                    namespace: NamespaceRef {
                        namespace: "bucket".into(),
                        index: "idx".into(),
                    },
                    mode: NativeQueryMode::Vector,
                    vector: Some(query_vec),
                    text_query: None,
                    top_k,
                    filter: None,
                    fusion: FusionStrategy::default(),
                    include_metadata: true,
                    include_vector: false,
                    include_text: false,
                },
            )
            .await
            .unwrap();
        assert_eq!(fixture.obj_store.rerank_get_calls.load(Ordering::SeqCst), 0);
        let (native_gets, native_range_calls, native_slices, _) = native_blobs.rerank_totals();
        assert_eq!(native_gets, 0);
        let (native_stage_a_calls, native_stage_a_slices) = native_blobs.stage_a_totals();
        let (native_stage_b_calls, native_stage_b_slices) = native_blobs.stage_b_totals();
        assert!(
            native_stage_b_calls > 0
                && native_stage_b_calls <= top_k * 2
                && native_stage_b_slices > 0
                && native_stage_b_slices <= top_k * 2,
            "NativeApi Stage B must materialize <= top_k ({top_k}) winner rows across all 4 shards (stage_b_calls={native_stage_b_calls}, stage_b_slices={native_stage_b_slices}, stage_a_calls={native_stage_a_calls}, stage_a_slices={native_stage_a_slices}, total_calls={native_range_calls}, total_slices={native_slices})"
        );
        let native_stage_b_shards = native_blobs.stage_b_shards();
        for s in 0..3 {
            assert!(
                native_stage_b_shards
                    .iter()
                    .any(|k| k.contains(&fixture.shards[s].index)),
                "NativeApi Stage B missing winning shard {s}: {native_stage_b_shards:?}"
            );
        }
        assert!(
            !native_stage_b_shards
                .iter()
                .any(|k| k.contains(&fixture.shards[3].index)),
            "NativeApi Stage B must not touch non-winning shard 3: {native_stage_b_shards:?}"
        );
        let fetched_native_rows = native_blobs
            .stage_b_fetched_row_tags(fixture.shards.len(), s3v_index::MIN_RECORDS.max(256));
        assert_eq!(
            fetched_native_rows, expected_winner_rows,
            "NativeApi Stage B must fetch metadata ONLY for exact winning rows"
        );
        assert_eq!(native_resp.hits.len(), top_k);
        for (hit, exp) in native_resp.hits.iter().zip(expected.iter()) {
            assert_eq!(hit.key, exp.key);
            assert_eq!(
                hit.metadata.as_ref().unwrap(),
                &fixture.all_docs[&exp.key].document.metadata
            );
        }
    }

    #[tokio::test]
    async fn sharded_skip_matched_records_fast_path_reads_zero_metadata() {
        let fixture = setup_cold_encrypted_sharded_fixture("tenant-skip-fast", 4, 24).await;
        let query_vec = vec![0.0_f32; fixture.schema.dimension];
        let top_k = 3usize;
        let expected =
            crate::query::exact_search(&fixture.schema, &fixture.all_docs, &query_vec, top_k, None)
                .unwrap();

        // 1. QueryVectors with returnMetadata=false.
        let qv_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
        let qv_blobs = Arc::new(CountingReadStore::new(Arc::new(
            ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(qv_codec),
        )));
        let (_, qv_api) = build_cold_reader_api_with_store(
            &fixture,
            qv_blobs.clone(),
            EngineLimits::default(),
            24,
        );
        fixture.obj_store.reset();
        let qv_res = dispatch_query_vectors(
            &qv_api,
            &fixture.principal,
            serde_json::json!({
                "vectorBucketName": "bucket",
                "indexName": "idx",
                "topK": top_k,
                "queryVector": { "float32": query_vec },
                "returnDistance": true,
                "returnMetadata": false
            }),
        )
        .await;
        let qv_totals = qv_blobs.rerank_totals();
        assert_eq!(qv_totals.0, 0);
        assert_eq!(
            qv_totals.1, 4,
            "skip fast path must only issue Stage A vector reads"
        );
        assert_eq!(qv_blobs.stage_b_totals(), (0, 0));
        assert_eq!(qv_blobs.stage_a_totals().0, 4);
        assert_eq!(qv_blobs.stage_a_totals().1, qv_totals.2);
        assert_eq!(fixture.obj_store.rerank_get_calls.load(Ordering::SeqCst), 0);

        // 2. NativeApi::search with include_metadata=false.
        let ns_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
        let ns_blobs = Arc::new(CountingReadStore::new(Arc::new(
            ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(ns_codec),
        )));
        let (_, ns_api) = build_cold_reader_api_with_store(
            &fixture,
            ns_blobs.clone(),
            EngineLimits::default(),
            24,
        );
        fixture.obj_store.reset();
        let native = NativeApi::new(ns_api);
        let ns_resp = native
            .search(
                &fixture.principal,
                NativeSearchRequest {
                    namespace: NamespaceRef {
                        namespace: "bucket".into(),
                        index: "idx".into(),
                    },
                    vector: query_vec.clone(),
                    top_k,
                    filter: None,
                    include_metadata: false,
                },
            )
            .await
            .unwrap();
        let ns_totals = ns_blobs.rerank_totals();
        assert_eq!(
            ns_totals.0, 0,
            "NativeApi skip fast path must do 0 full rerank GETs"
        );
        assert_eq!(
            ns_blobs.stage_b_totals(),
            (0, 0),
            "NativeApi skip fast path must read zero Stage B metadata ranges"
        );
        assert_eq!(
            ns_blobs.stage_a_totals().0,
            4,
            "NativeApi skip fast path must issue Stage A vector reads across shards"
        );
        assert_eq!(ns_totals.1, 4);
        assert!(ns_totals.2 > 0);
        assert_eq!(
            ns_blobs.stage_a_totals().1,
            ns_totals.2,
            "every rerank range slice must be a Stage A vector slice"
        );
        assert_eq!(fixture.obj_store.rerank_get_calls.load(Ordering::SeqCst), 0);
        assert_eq!(ns_resp.hits.len(), top_k);
        let qv_keys: Vec<String> = qv_res["vectors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v["key"].as_str().unwrap().to_owned())
            .collect();
        let ns_keys: Vec<String> = ns_resp.hits.iter().map(|h| h.key.clone()).collect();
        let exp_keys: Vec<String> = expected.iter().map(|h| h.key.clone()).collect();
        assert_eq!(qv_keys, exp_keys);
        assert_eq!(ns_keys, exp_keys);
        assert!(ns_resp.hits.iter().all(|h| h.metadata.is_none()));

        // 3. NativeApi::search with include_metadata=true materializes metadata on the exact same hits.
        let ns_meta_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
        let ns_meta_blobs = Arc::new(CountingReadStore::new(Arc::new(
            ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(ns_meta_codec),
        )));
        let (_, ns_meta_api) = build_cold_reader_api_with_store(
            &fixture,
            ns_meta_blobs.clone(),
            EngineLimits::default(),
            24,
        );
        let native_meta = NativeApi::new(ns_meta_api);
        let ns_meta_resp = native_meta
            .search(
                &fixture.principal,
                NativeSearchRequest {
                    namespace: NamespaceRef {
                        namespace: "bucket".into(),
                        index: "idx".into(),
                    },
                    vector: query_vec,
                    top_k,
                    filter: None,
                    include_metadata: true,
                },
            )
            .await
            .unwrap();
        let ns_meta_stage_b = ns_meta_blobs.stage_b_totals();
        assert!(
            ns_meta_stage_b.0 > 0 && ns_meta_stage_b.1 > 0,
            "include_metadata=true must execute Stage B metadata reads"
        );
        for (hit, exp) in ns_meta_resp.hits.iter().zip(expected.iter()) {
            assert_eq!(hit.key, exp.key);
            assert_eq!(
                hit.metadata.as_ref().unwrap(),
                &fixture.all_docs[&exp.key].document.metadata
            );
        }
    }

    #[cfg(feature = "lexical-search")]
    #[tokio::test]
    async fn sharded_hybrid_post_fusion_stage_b_skips_fusion_losers() {
        use crate::catalog::Catalog;

        let metadata = Arc::new(MemoryMetadata::default());
        let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
        let mem = Arc::new(InMemory::new());
        let obj_store = Arc::new(CountingReadObjectStore::new(mem));
        let principal = Principal::local("tenant-hybrid-post-fusion".into()).unwrap();
        let keys = Arc::new(
            LocalKeyManager::new(
                principal.tenant().to_owned(),
                "kek-hybrid-stage-b".into(),
                SecretKey::new([5; 32]),
            )
            .unwrap(),
        );
        let write_codec = Arc::new(EnvelopeCodec::new(keys.clone()));
        let blobs = Arc::new(CountingReadStore::new(Arc::new(
            ObjectStoreBlob::new(obj_store.clone()).with_encryption(write_codec),
        )));
        let hier_opts = s3v_index::HierarchicalTrainingOptions {
            target_posting_bytes: 256 * 1024,
            l0_clusters: 1,
            l1_per_l0: 1,
            samples_per_centroid: 16,
            colocated_max_bytes: None,
            seed: 7,
            ..Default::default()
        };
        let writer_engine = Arc::new(
            Engine::new(metadata.clone(), blobs.clone())
                .with_hierarchical_ivf(hier_opts)
                .unwrap()
                .with_rabitq_compact_candidates(Some(24), true)
                .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16)),
        );
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 64,
            metric: Metric::Euclidean,
        };
        catalog
            .create_bucket(principal.tenant(), "bucket")
            .await
            .unwrap();
        let record = catalog
            .create_sharded_index(
                principal.tenant(),
                "bucket",
                "hybrid-idx",
                &schema,
                Vec::new(),
                4,
            )
            .await
            .unwrap();
        let shards = record.effective_shards().to_vec();
        let total_docs = s3v_index::MIN_RECORDS.max(256);
        for (s, id) in shards.iter().enumerate() {
            let w = writer_engine
                .claim_writer(&principal, id, "w-hyb")
                .await
                .unwrap();
            for start in (0..total_docs).step_by(16) {
                let mutations: Vec<Mutation> = (start..(start + 16).min(total_docs))
                    .map(|row| {
                        let mut vector = vec![0.0_f32; schema.dimension];
                        // Shard 2 row 0 and Shard 3 row 0 sit at query origin (top vector hits),
                        // while Shard 0 row 0 and Shard 1 row 0 match the rare lexical query
                        // and sit far from the query vector so they lose vector top-k.
                        let (key, text) = if s == 0 && row == 0 {
                            vector[0] = 500.0;
                            (
                                "lex-win-0".to_owned(),
                                "rarekeyword rarealpha signal".to_owned(),
                            )
                        } else if s == 1 && row == 0 {
                            vector[0] = 501.0;
                            (
                                "lex-win-1".to_owned(),
                                "rarekeyword rarebeta signal".to_owned(),
                            )
                        } else if s == 2 && row == 0 {
                            vector[0] = 0.0;
                            ("vec-win-2".to_owned(), "background filler words".to_owned())
                        } else if s == 3 && row == 0 {
                            vector[0] = 0.5;
                            (
                                "vec-loser-3".to_owned(),
                                "background filler words".to_owned(),
                            )
                        } else {
                            vector[0] = (row + 10) as f32;
                            (format!("s{s}-r{row:04}"), "background filler".to_owned())
                        };
                        Mutation::Upsert {
                            document: Document {
                                key,
                                vector,
                                text: Some(text),
                                metadata: BTreeMap::from([
                                    ("shard".into(), serde_json::json!(s)),
                                    ("pad".into(), serde_json::json!("h".repeat(320))),
                                ]),
                            },
                        }
                    })
                    .collect();
                writer_engine
                    .apply(&principal, id, &w, &format!("hyb-{s}-{start}"), mutations)
                    .await
                    .unwrap();
            }
            writer_engine
                .checkpoint(&principal, id, &w, 0)
                .await
                .unwrap();
        }
        assert!(blobs.max_rerank_object_bytes.load(Ordering::SeqCst) > 64 * 1024);

        let _ = build_and_publish_global_read_tree(
            blobs.as_ref(),
            metadata.as_ref(),
            principal.tenant(),
            &record.id.index,
            &schema,
            &shards,
            4,
            1,
        )
        .await
        .unwrap();
        let fixture = ShardedColdFixture {
            metadata,
            catalog,
            obj_store,
            _blobs: blobs,
            keys,
            principal: principal.clone(),
            schema: schema.clone(),
            _record: record.clone(),
            shards: shards.clone(),
            writers: Vec::new(),
            all_docs: BTreeMap::new(),
        };
        let query_vec = vec![0.0_f32; schema.dimension];

        // Cold Stage A baseline (include_metadata=false): zero Stage B reads.
        let skip_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
        let skip_blobs = Arc::new(CountingReadStore::new(Arc::new(
            ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(skip_codec),
        )));
        let (_, skip_api) = build_cold_reader_api_with_store(
            &fixture,
            skip_blobs.clone(),
            EngineLimits::default(),
            24,
        );
        let skip_native = NativeApi::new(skip_api);
        let skip_resp = skip_native
            .query(
                &principal,
                NativeQueryRequest {
                    namespace: NamespaceRef {
                        namespace: "bucket".into(),
                        index: "hybrid-idx".into(),
                    },
                    mode: NativeQueryMode::Hybrid,
                    vector: Some(query_vec.clone()),
                    text_query: Some("rarekeyword".into()),
                    top_k: 2,
                    filter: None,
                    fusion: FusionStrategy::Linear { alpha: 0.1 },
                    include_metadata: false,
                    include_vector: false,
                    include_text: false,
                },
            )
            .await
            .unwrap();
        let (_, skip_calls, skip_slices, _) = skip_blobs.rerank_totals();

        // Cold include_metadata=true: lexical winners take top_k=2; vector top hits lose fusion!
        // Stage B must NOT read any l1-rerank metadata ranges for those vector fusion losers.
        let meta_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
        let meta_blobs = Arc::new(CountingReadStore::new(Arc::new(
            ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(meta_codec),
        )));
        let (_, meta_api) = build_cold_reader_api_with_store(
            &fixture,
            meta_blobs.clone(),
            EngineLimits::default(),
            24,
        );
        let meta_native = NativeApi::new(meta_api);
        let meta_resp = meta_native
            .query(
                &principal,
                NativeQueryRequest {
                    namespace: NamespaceRef {
                        namespace: "bucket".into(),
                        index: "hybrid-idx".into(),
                    },
                    mode: NativeQueryMode::Hybrid,
                    vector: Some(query_vec.clone()),
                    text_query: Some("rarekeyword".into()),
                    top_k: 2,
                    filter: None,
                    fusion: FusionStrategy::Linear { alpha: 0.1 },
                    include_metadata: true,
                    include_vector: false,
                    include_text: false,
                },
            )
            .await
            .unwrap();
        assert_eq!(meta_resp.hits.len(), 2);
        assert_eq!(skip_resp.hits.len(), 2);
        assert!(
            meta_resp
                .hits
                .iter()
                .all(|h| h.key.starts_with("lex-win-") && h.vector_rank.is_none()),
            "expected lexical winners to displace vector candidates in fusion: {:?}",
            meta_resp
                .hits
                .iter()
                .map(|h| (&h.key, h.vector_rank, h.lexical_rank))
                .collect::<Vec<_>>()
        );
        assert!(
            meta_resp.hits.iter().all(|h| h.metadata.is_some()),
            "winning lexical hits must retain metadata"
        );
        assert_eq!(
            meta_blobs.rerank_totals(),
            (0, skip_calls, skip_slices, skip_blobs.rerank_totals().3),
            "Stage B must perform zero l1-rerank metadata reads when all vector hits lose fusion"
        );

        // Second case: one lexical winner ("lex-win-0") and one vector winner ("vec-win-2")
        // survive top_k=2 fusion while "vec-loser-3" loses fusion.
        // Stage B must materialize ONLY shard 2 ("vec-win-2") and never touch shard 3 ("vec-loser-3").
        let mixed_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
        let mixed_blobs = Arc::new(CountingReadStore::new(Arc::new(
            ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(mixed_codec),
        )));
        let (_, mixed_api) = build_cold_reader_api_with_store(
            &fixture,
            mixed_blobs.clone(),
            EngineLimits::default(),
            24,
        );
        let mixed_native = NativeApi::new(mixed_api);
        let mixed_resp = mixed_native
            .query(
                &principal,
                NativeQueryRequest {
                    namespace: NamespaceRef {
                        namespace: "bucket".into(),
                        index: "hybrid-idx".into(),
                    },
                    mode: NativeQueryMode::Hybrid,
                    vector: Some(query_vec),
                    text_query: Some("rarealpha".into()),
                    top_k: 2,
                    filter: None,
                    fusion: FusionStrategy::Linear { alpha: 0.5 },
                    include_metadata: true,
                    include_vector: false,
                    include_text: false,
                },
            )
            .await
            .unwrap();
        assert_eq!(mixed_resp.hits.len(), 2);
        let mixed_keys: Vec<&str> = mixed_resp.hits.iter().map(|h| h.key.as_str()).collect();
        assert!(mixed_keys.contains(&"lex-win-0"));
        assert!(mixed_keys.contains(&"vec-win-2"));
        assert!(!mixed_keys.contains(&"vec-loser-3"));
        assert!(mixed_resp.hits.iter().all(|h| h.metadata.is_some()));

        let (_, mixed_calls, mixed_slices, _) = mixed_blobs.rerank_totals();
        assert!(
            mixed_calls.saturating_sub(skip_calls) <= 2
                && mixed_slices.saturating_sub(skip_slices) <= 2,
            "Stage B must materialize only the single surviving vector winner (calls={mixed_calls} vs skip={skip_calls}, slices={mixed_slices} vs skip={skip_slices})"
        );
        let touched = mixed_blobs.rerank_range_keys.lock().unwrap();
        let s2_touches = touched
            .iter()
            .filter(|k| k.contains(&shards[2].index))
            .count();
        let s3_touches = touched
            .iter()
            .filter(|k| k.contains(&shards[3].index))
            .count();
        assert!(
            s2_touches > 1,
            "winning vector shard 2 must undergo Stage B"
        );
        assert_eq!(
            s3_touches, 1,
            "fusion-losing vector shard 3 must only be read in Stage A (never Stage B)"
        );
    }

    #[tokio::test]
    async fn sharded_stage_a_to_stage_b_cut_isolation_under_concurrent_mutation() {
        use crate::metadata::Metadata;

        let mut fixture = setup_cold_encrypted_sharded_fixture("tenant-cut-iso", 4, 24).await;
        let query_vec = vec![0.0_f32; fixture.schema.dimension];
        let top_k = 3usize;
        let expected =
            crate::query::exact_search(&fixture.schema, &fixture.all_docs, &query_vec, top_k, None)
                .unwrap();
        assert_eq!(expected[0].key, "s0-doc-0000");
        assert_eq!(expected[1].key, "s1-doc-0000");

        // Gate Stage B on shard 0's l1-rerank metadata offset read.
        let reader_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
        let gated_blobs = Arc::new(CountingReadStore::new(Arc::new(
            ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(reader_codec),
        )));
        {
            let mut guard = gated_blobs.stage_b_gate_key.lock().unwrap();
            *guard = Some(fixture.shards[0].index.clone());
        }
        let stage_b_entered = Arc::clone(&gated_blobs.stage_b_entered);
        let stage_b_release = Arc::clone(&gated_blobs.stage_b_release);

        let (_, reader_api) = build_cold_reader_api_with_store(
            &fixture,
            gated_blobs.clone(),
            EngineLimits::default(),
            24,
        );
        let principal = fixture.principal.clone();
        let qv_fut = tokio::spawn({
            let api = Arc::clone(&reader_api);
            let principal = principal.clone();
            let query_vec = query_vec.clone();
            async move {
                dispatch_query_vectors(
                    &api,
                    &principal,
                    serde_json::json!({
                        "vectorBucketName": "bucket",
                        "indexName": "idx",
                        "topK": top_k,
                        "queryVector": { "float32": query_vec },
                        "returnDistance": true,
                        "returnMetadata": true
                    }),
                )
                .await
            }
        });

        // Wait until Stage A has completed and Stage B is about to read shard 0 metadata.
        tokio::time::timeout(
            std::time::Duration::from_secs(10),
            stage_b_entered.notified(),
        )
        .await
        .expect("Stage B barrier must be reached");

        // Mutate shard 0 (delete winner #0) and shard 1 (overwrite winner #1) + checkpoint shard 0.
        let mut_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
        let mut_blobs =
            Arc::new(ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(mut_codec));
        let writer_engine = Engine::new(fixture.metadata.clone(), mut_blobs)
            .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16));
        writer_engine
            .apply(
                &fixture.principal,
                &fixture.shards[0],
                &fixture.writers[0],
                "between-stage-a-and-b-delete",
                vec![Mutation::Delete {
                    key: "s0-doc-0000".into(),
                }],
            )
            .await
            .unwrap();
        let snap_s0 = fixture.metadata.snapshot(&fixture.shards[0]).await.unwrap();
        writer_engine
            .checkpoint(
                &fixture.principal,
                &fixture.shards[0],
                &fixture.writers[0],
                snap_s0.manifest.map_or(0, |m| m.generation),
            )
            .await
            .unwrap();
        writer_engine
            .apply(
                &fixture.principal,
                &fixture.shards[1],
                &fixture.writers[1],
                "between-stage-a-and-b-overwrite",
                vec![Mutation::Upsert {
                    document: Document {
                        key: "s1-doc-0000".into(),
                        vector: vec![0.0_f32; fixture.schema.dimension],
                        text: Some("mutated-after-stage-a".into()),
                        metadata: BTreeMap::from([("mutated".into(), serde_json::json!(true))]),
                    },
                }],
            )
            .await
            .unwrap();

        // Release Stage B and verify it materialized the exact Stage A snapshot cut.
        stage_b_release.notify_one();
        let res = tokio::time::timeout(std::time::Duration::from_secs(10), qv_fut)
            .await
            .expect("query must complete after barrier release")
            .unwrap();
        let vectors = res["vectors"].as_array().unwrap();
        assert_eq!(vectors.len(), top_k);
        for (actual, exp) in vectors.iter().zip(expected.iter()) {
            assert_eq!(actual["key"].as_str().unwrap(), exp.key);
            let exp_meta =
                serde_json::to_value(&fixture.all_docs[&exp.key].document.metadata).unwrap();
            assert_eq!(
                actual["metadata"], exp_meta,
                "Stage B must reflect Stage A cut for {}",
                exp.key
            );
        }
        // Also drop unused writer tokens cleanly.
        fixture.writers.clear();
    }

    #[tokio::test]
    async fn sharded_adaptive_wave_admission_under_tight_limits() {
        let fixture = setup_cold_encrypted_sharded_fixture("tenant-tight-limits", 6, 24).await;
        let query_vec = vec![0.0_f32; fixture.schema.dimension];
        let top_k = 3usize;
        let even_filter = Filter::Eq {
            field: "group".into(),
            value: serde_json::json!("even"),
        };
        let expected_unfiltered =
            crate::query::exact_search(&fixture.schema, &fixture.all_docs, &query_vec, top_k, None)
                .unwrap();
        let expected_filtered = crate::query::exact_search(
            &fixture.schema,
            &fixture.all_docs,
            &query_vec,
            top_k,
            Some(&even_filter),
        )
        .unwrap();

        let tight_limits = EngineLimits {
            operations: 1,
            cpu_tasks: 1,
            background_operations: 1,
        };
        let (_, tight_api) = build_cold_reader_api(&fixture, tight_limits, 24);
        let native = NativeApi::new(Arc::clone(&tight_api));

        // 1. Unfiltered & filtered QueryVectors (probe_vector_shards, enforces_per_shard_ops=true).
        let qv_unfiltered = tokio::time::timeout(
            std::time::Duration::from_secs(15),
            dispatch_query_vectors(
                &tight_api,
                &fixture.principal,
                serde_json::json!({
                    "vectorBucketName": "bucket",
                    "indexName": "idx",
                    "topK": top_k,
                    "queryVector": { "float32": query_vec },
                    "returnDistance": true,
                    "returnMetadata": true
                }),
            ),
        )
        .await
        .expect("QueryVectors unfiltered under tight limits must not deadlock");
        let qv_keys: Vec<String> = qv_unfiltered["vectors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v["key"].as_str().unwrap().to_owned())
            .collect();
        assert_eq!(
            qv_keys,
            expected_unfiltered
                .iter()
                .map(|h| h.key.clone())
                .collect::<Vec<_>>()
        );

        let qv_filtered = tokio::time::timeout(
            std::time::Duration::from_secs(15),
            dispatch_query_vectors(
                &tight_api,
                &fixture.principal,
                serde_json::json!({
                    "vectorBucketName": "bucket",
                    "indexName": "idx",
                    "topK": top_k,
                    "queryVector": { "float32": query_vec },
                    "filter": { "group": "even" },
                    "returnDistance": true,
                    "returnMetadata": true
                }),
            ),
        )
        .await
        .expect("QueryVectors filtered under tight limits must not deadlock");
        let qv_f_keys: Vec<String> = qv_filtered["vectors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v["key"].as_str().unwrap().to_owned())
            .collect();
        assert_eq!(
            qv_f_keys,
            expected_filtered
                .iter()
                .map(|h| h.key.clone())
                .collect::<Vec<_>>()
        );

        // 2. Unfiltered & filtered NativeApi::query (probe_vector_snapshots, outer permit held).
        for (filter, expected) in [
            (None, &expected_unfiltered),
            (Some(even_filter), &expected_filtered),
        ] {
            let resp = tokio::time::timeout(
                std::time::Duration::from_secs(15),
                native.query(
                    &fixture.principal,
                    NativeQueryRequest {
                        namespace: NamespaceRef {
                            namespace: "bucket".into(),
                            index: "idx".into(),
                        },
                        mode: NativeQueryMode::Vector,
                        vector: Some(query_vec.clone()),
                        text_query: None,
                        top_k,
                        filter,
                        fusion: FusionStrategy::default(),
                        include_metadata: true,
                        include_vector: false,
                        include_text: false,
                    },
                ),
            )
            .await
            .expect("NativeApi::query under tight limits must not deadlock")
            .expect("NativeApi::query must not return capacity error");
            assert_eq!(resp.hits.len(), expected.len());
            for (hit, exp) in resp.hits.iter().zip(expected.iter()) {
                assert_eq!(hit.key, exp.key);
                assert_eq!(
                    hit.metadata.as_ref().unwrap(),
                    &fixture.all_docs[&exp.key].document.metadata
                );
            }
        }
    }

    #[cfg(feature = "lexical-search")]
    #[tokio::test]
    async fn sharded_hybrid_preserves_shard_and_sequence_provenance() {
        use crate::api::native::{FacetBucket, NativeQueryOptions};
        use crate::catalog::Catalog;

        let metadata = Arc::new(MemoryMetadata::default());
        let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
        let mem = Arc::new(InMemory::new());
        let obj_store = Arc::new(CountingReadObjectStore::new(mem));
        let principal = Principal::local("tenant-hybrid-provenance".into()).unwrap();
        let keys = Arc::new(
            LocalKeyManager::new(
                principal.tenant().to_owned(),
                "kek-hybrid-prov".into(),
                SecretKey::new([11; 32]),
            )
            .unwrap(),
        );
        let write_codec = Arc::new(EnvelopeCodec::new(keys.clone()));
        let blobs = Arc::new(CountingReadStore::new(Arc::new(
            ObjectStoreBlob::new(obj_store.clone()).with_encryption(write_codec),
        )));
        let hier_opts = s3v_index::HierarchicalTrainingOptions {
            target_posting_bytes: 256 * 1024,
            l0_clusters: 1,
            l1_per_l0: 1,
            samples_per_centroid: 16,
            colocated_max_bytes: None,
            seed: 7,
            ..Default::default()
        };
        let writer_engine = Arc::new(
            Engine::new(metadata.clone(), blobs.clone())
                .with_hierarchical_ivf(hier_opts)
                .unwrap()
                .with_rabitq_compact_candidates(Some(24), true)
                .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16)),
        );
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 64,
            metric: Metric::Euclidean,
        };
        catalog
            .create_bucket(principal.tenant(), "bucket")
            .await
            .unwrap();
        let record = catalog
            .create_sharded_index(
                principal.tenant(),
                "bucket",
                "hybrid-prov",
                &schema,
                Vec::new(),
                2,
            )
            .await
            .unwrap();
        let shards = record.effective_shards().to_vec();
        let total_docs = s3v_index::MIN_RECORDS.max(256);

        // Seed shard 0: "shared-doc" at sequence 1 near origin; "s0-same-doc" for same-shard overlap.
        let w0 = writer_engine
            .claim_writer(&principal, &shards[0], "w-s0")
            .await
            .unwrap();
        for start in (0..total_docs).step_by(32) {
            let mutations: Vec<Mutation> = (start..(start + 32).min(total_docs))
                .map(|row| {
                    let mut vector = vec![0.0_f32; schema.dimension];
                    let (key, text, tag) = match row {
                        0 => (
                            "shared-doc".to_owned(),
                            "shard0 shared body commonwords".to_owned(),
                            "from-shard-0",
                        ),
                        1 => {
                            vector[0] = 0.2;
                            (
                                "s0-same-doc".to_owned(),
                                "sameoverlap_unique shard0".to_owned(),
                                "same-shard-0",
                            )
                        }
                        2 => {
                            vector[0] = 100.0;
                            (
                                "s0-lex-top1".to_owned(),
                                "lextrunc_tok lextrunc_tok lextrunc_tok lextrunc_tok".to_owned(),
                                "s0-lex",
                            )
                        }
                        3 => {
                            vector[0] = 101.0;
                            (
                                "s0-lex-top2".to_owned(),
                                "lextrunc_tok lextrunc_tok lextrunc_tok".to_owned(),
                                "s0-lex",
                            )
                        }
                        4 => {
                            vector[1] = 10.0;
                            (
                                "trunc-diffseq".to_owned(),
                                "shard0 trunc body commonwords".to_owned(),
                                "from-shard-0",
                            )
                        }
                        _ => {
                            vector[0] = (row + 20) as f32;
                            (
                                format!("s0-bg-{row:04}"),
                                "background filler".to_owned(),
                                "bg-0",
                            )
                        }
                    };
                    Mutation::Upsert {
                        document: Document {
                            key,
                            vector,
                            text: Some(text),
                            metadata: BTreeMap::from([
                                ("tag".into(), serde_json::json!(tag)),
                                ("shard".into(), serde_json::json!(0)),
                                ("pad".into(), serde_json::json!("a".repeat(320))),
                            ]),
                        },
                    }
                })
                .collect();
            writer_engine
                .apply(
                    &principal,
                    &shards[0],
                    &w0,
                    &format!("s0-{start}"),
                    mutations,
                )
                .await
                .unwrap();
        }
        writer_engine
            .checkpoint(&principal, &shards[0], &w0, 0)
            .await
            .unwrap();

        // Seed shard 1: "shared-doc" at matching sequence 1 for cross-shard fusion overlap, plus
        // a later apply giving shard 1's "trunc-diffseq" a strictly higher sequence.
        let w1 = writer_engine
            .claim_writer(&principal, &shards[1], "w-s1")
            .await
            .unwrap();
        for start in (0..total_docs).step_by(32) {
            let mutations: Vec<Mutation> = (start..(start + 32).min(total_docs))
                .map(|row| {
                    let mut vector = vec![0.0_f32; schema.dimension];
                    let (key, text, tag) = if row == 0 {
                        vector[0] = 50.0;
                        (
                            "shared-doc".to_owned(),
                            "lexwin_a lexwin_a lexwin_a".to_owned(),
                            "from-shard-1",
                        )
                    } else if row == 1 {
                        vector[0] = 200.0;
                        (
                            "s1-lex-top1".to_owned(),
                            "lextrunc_tok lextrunc_tok lextrunc_tok lextrunc_tok".to_owned(),
                            "s1-lex",
                        )
                    } else {
                        vector[0] = (row + 30) as f32;
                        (
                            format!("s1-bg-{row:04}"),
                            "background filler".to_owned(),
                            "bg-1",
                        )
                    };
                    Mutation::Upsert {
                        document: Document {
                            key,
                            vector,
                            text: Some(text),
                            metadata: BTreeMap::from([
                                ("tag".into(), serde_json::json!(tag)),
                                ("shard".into(), serde_json::json!(1)),
                                ("pad".into(), serde_json::json!("b".repeat(320))),
                            ]),
                        },
                    }
                })
                .collect();
            writer_engine
                .apply(
                    &principal,
                    &shards[1],
                    &w1,
                    &format!("s1-{start}"),
                    mutations,
                )
                .await
                .unwrap();
        }
        let mut s1_trunc_vec = vec![0.0_f32; schema.dimension];
        s1_trunc_vec[0] = 50.0;
        let s1_shared_tok = writer_engine
            .apply(
                &principal,
                &shards[1],
                &w1,
                "s1-trunc-higher-seq",
                vec![Mutation::Upsert {
                    document: Document {
                        key: "trunc-diffseq".to_owned(),
                        vector: s1_trunc_vec,
                        text: Some("lextrunc_tok".to_owned()),
                        metadata: BTreeMap::from([
                            ("tag".into(), serde_json::json!("from-shard-1")),
                            ("shard".into(), serde_json::json!(1)),
                            ("pad".into(), serde_json::json!("f".repeat(320))),
                        ]),
                    },
                }],
            )
            .await
            .unwrap();
        assert!(s1_shared_tok.last_sequence > 1);
        writer_engine
            .checkpoint(&principal, &shards[1], &w1, 0)
            .await
            .unwrap();
        assert!(blobs.max_rerank_object_bytes.load(Ordering::SeqCst) > 64 * 1024);

        let fixture = ShardedColdFixture {
            metadata,
            catalog,
            obj_store,
            _blobs: blobs,
            keys,
            principal: principal.clone(),
            schema: schema.clone(),
            _record: record,
            shards: shards.clone(),
            writers: Vec::new(),
            all_docs: BTreeMap::new(),
        };

        // (a) Overlapping vector (shard 0) + lexical (shard 1, higher sequence) winner:
        // fused hit for "shared-doc" must retain shard 0's distance, vector, metadata, text, and facets.
        let overlap_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
        let overlap_blobs = Arc::new(CountingReadStore::new(Arc::new(
            ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(overlap_codec),
        )));
        let (_, overlap_api) = build_cold_reader_api_with_store(
            &fixture,
            overlap_blobs.clone(),
            EngineLimits::default(),
            24,
        );
        let overlap_native = NativeApi::new(overlap_api);
        let overlap_resp = overlap_native
            .query_with_options(
                &principal,
                NativeQueryRequest {
                    namespace: NamespaceRef {
                        namespace: "bucket".into(),
                        index: "hybrid-prov".into(),
                    },
                    mode: NativeQueryMode::Hybrid,
                    vector: Some(vec![0.0_f32; schema.dimension]),
                    text_query: Some("lexwin_a".into()),
                    top_k: 2,
                    filter: None,
                    fusion: FusionStrategy::Rrf { k: 60 },
                    include_vector: true,
                    include_metadata: true,
                    include_text: true,
                },
                NativeQueryOptions {
                    text_fields: None,
                    consistency: ReadConsistency::Strong,
                    facets: vec!["tag".into()],
                    explain: false,
                },
            )
            .await
            .unwrap();
        let shared_a = overlap_resp
            .hits
            .iter()
            .find(|h| h.key == "shared-doc")
            .expect("shared-doc must appear in overlap hybrid result");
        assert_eq!(shared_a.vector_rank, Some(1));
        assert_eq!(shared_a.lexical_rank, Some(1));
        assert!(shared_a.distance.unwrap().abs() < 1e-5);
        assert!(shared_a.vector.as_ref().unwrap()[0].abs() < 1e-5);
        assert_eq!(
            shared_a.metadata.as_ref().unwrap().get("tag"),
            Some(&serde_json::json!("from-shard-0"))
        );
        assert_eq!(
            shared_a.text.as_deref(),
            Some("shard0 shared body commonwords")
        );
        assert_eq!(
            overlap_resp.facets.get("tag"),
            Some(&vec![
                FacetBucket {
                    value: serde_json::json!("from-shard-0"),
                    count: 1,
                },
                FacetBucket {
                    value: serde_json::json!("same-shard-0"),
                    count: 1,
                },
            ])
        );

        // (b) Shard 1 lexical candidate "trunc-diffseq" (strictly higher sequence) is returned by
        // shard 1's local lexical search but truncated out of global lexical top_k=2; shard 0 wins vector rank 1.
        // Stage B must materialize shard 0's document (never shard 1's lex_docs!).
        let mut trunc_qvec = vec![0.0_f32; schema.dimension];
        trunc_qvec[1] = 10.0;
        let trunc_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
        let trunc_blobs = Arc::new(CountingReadStore::new(Arc::new(
            ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(trunc_codec),
        )));
        let (_, trunc_api) = build_cold_reader_api_with_store(
            &fixture,
            trunc_blobs.clone(),
            EngineLimits::default(),
            24,
        );
        let trunc_native = NativeApi::new(trunc_api);
        let trunc_resp = trunc_native
            .query_with_options(
                &principal,
                NativeQueryRequest {
                    namespace: NamespaceRef {
                        namespace: "bucket".into(),
                        index: "hybrid-prov".into(),
                    },
                    mode: NativeQueryMode::Hybrid,
                    vector: Some(trunc_qvec),
                    text_query: Some("lextrunc_tok".into()),
                    top_k: 2,
                    filter: None,
                    fusion: FusionStrategy::Linear { alpha: 0.9 },
                    include_vector: true,
                    include_metadata: true,
                    include_text: true,
                },
                NativeQueryOptions {
                    text_fields: None,
                    consistency: ReadConsistency::Strong,
                    facets: vec!["tag".into()],
                    explain: false,
                },
            )
            .await
            .unwrap();
        let shared_b = trunc_resp
            .hits
            .iter()
            .find(|h| h.key == "trunc-diffseq")
            .expect("trunc-diffseq must win fused top_k via vector branch");
        assert_eq!(shared_b.vector_rank, Some(1));
        assert_eq!(shared_b.lexical_rank, None);
        assert!(shared_b.distance.unwrap().abs() < 1e-5);
        assert!((shared_b.vector.as_ref().unwrap()[1] - 10.0).abs() < 1e-5);
        assert_eq!(
            shared_b.metadata.as_ref().unwrap().get("tag"),
            Some(&serde_json::json!("from-shard-0"))
        );
        assert_eq!(
            shared_b.text.as_deref(),
            Some("shard0 trunc body commonwords")
        );
        let tag_facets_b = trunc_resp.facets.get("tag").unwrap();
        assert!(
            tag_facets_b
                .iter()
                .any(|b| b.value == serde_json::json!("from-shard-0") && b.count == 1)
        );
        assert!(
            !tag_facets_b
                .iter()
                .any(|b| b.value == serde_json::json!("from-shard-1"))
        );
        let s0_touches_b = trunc_blobs
            .rerank_range_keys
            .lock()
            .unwrap()
            .iter()
            .filter(|k| k.contains(&shards[0].index))
            .count();
        assert!(
            s0_touches_b > 1,
            "shard 0 must undergo Stage B when shard 1 lexical hit was truncated"
        );

        // (c) Same-shard, same-sequence overlap reuses lexical doc with zero Stage B reads.
        let mut same_qvec = vec![0.0_f32; schema.dimension];
        same_qvec[0] = 0.2;
        let skip_same_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
        let skip_same_blobs = Arc::new(CountingReadStore::new(Arc::new(
            ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(skip_same_codec),
        )));
        let (_, skip_same_api) = build_cold_reader_api_with_store(
            &fixture,
            skip_same_blobs.clone(),
            EngineLimits::default(),
            24,
        );
        let skip_same_native = NativeApi::new(skip_same_api);
        let _ = skip_same_native
            .query_with_options(
                &principal,
                NativeQueryRequest {
                    namespace: NamespaceRef {
                        namespace: "bucket".into(),
                        index: "hybrid-prov".into(),
                    },
                    mode: NativeQueryMode::Hybrid,
                    vector: Some(same_qvec.clone()),
                    text_query: Some("sameoverlap_unique".into()),
                    top_k: 1,
                    filter: None,
                    fusion: FusionStrategy::Rrf { k: 60 },
                    include_vector: false,
                    include_metadata: false,
                    include_text: false,
                },
                NativeQueryOptions::default(),
            )
            .await
            .unwrap();

        let reuse_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
        let reuse_blobs = Arc::new(CountingReadStore::new(Arc::new(
            ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(reuse_codec),
        )));
        let (_, reuse_api) = build_cold_reader_api_with_store(
            &fixture,
            reuse_blobs.clone(),
            EngineLimits::default(),
            24,
        );
        let reuse_native = NativeApi::new(reuse_api);
        let reuse_resp = reuse_native
            .query_with_options(
                &principal,
                NativeQueryRequest {
                    namespace: NamespaceRef {
                        namespace: "bucket".into(),
                        index: "hybrid-prov".into(),
                    },
                    mode: NativeQueryMode::Hybrid,
                    vector: Some(same_qvec),
                    text_query: Some("sameoverlap_unique".into()),
                    top_k: 1,
                    filter: None,
                    fusion: FusionStrategy::Rrf { k: 60 },
                    include_vector: true,
                    include_metadata: true,
                    include_text: true,
                },
                NativeQueryOptions {
                    text_fields: None,
                    consistency: ReadConsistency::Strong,
                    facets: vec!["tag".into()],
                    explain: false,
                },
            )
            .await
            .unwrap();
        assert_eq!(reuse_resp.hits.len(), 1);
        let same_hit = &reuse_resp.hits[0];
        assert_eq!(same_hit.key, "s0-same-doc");
        assert_eq!(same_hit.vector_rank, Some(1));
        assert_eq!(same_hit.lexical_rank, Some(1));
        assert!((same_hit.vector.as_ref().unwrap()[0] - 0.2).abs() < 1e-5);
        assert_eq!(
            same_hit.metadata.as_ref().unwrap().get("tag"),
            Some(&serde_json::json!("same-shard-0"))
        );
        assert_eq!(same_hit.text.as_deref(), Some("sameoverlap_unique shard0"));
        assert_eq!(
            reuse_resp.facets.get("tag"),
            Some(&vec![FacetBucket {
                value: serde_json::json!("same-shard-0"),
                count: 1,
            }])
        );
        assert_eq!(
            reuse_blobs.rerank_totals(),
            skip_same_blobs.rerank_totals(),
            "same-shard same-sequence hybrid hit must reuse lexical doc with zero Stage B reads"
        );
    }

    #[tokio::test]
    async fn sharded_incremental_wave_pruning_bounds_unproven_ready_workspace() {
        use crate::catalog::Catalog;

        let metadata = Arc::new(MemoryMetadata::default());
        let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
        let mem = Arc::new(InMemory::new());
        let obj_store = Arc::new(CountingReadObjectStore::new(mem));
        let principal = Principal::local("tenant-wave-prune-budget".into()).unwrap();
        let keys = Arc::new(
            LocalKeyManager::new(
                principal.tenant().to_owned(),
                "kek-wave-prune".into(),
                SecretKey::new([13; 32]),
            )
            .unwrap(),
        );
        let write_codec = Arc::new(EnvelopeCodec::new(keys.clone()));
        let blobs = Arc::new(CountingReadStore::new(Arc::new(
            ObjectStoreBlob::new(obj_store.clone()).with_encryption(write_codec),
        )));
        let hier_opts = s3v_index::HierarchicalTrainingOptions {
            target_posting_bytes: 256 * 1024,
            l0_clusters: 1,
            l1_per_l0: 1,
            samples_per_centroid: 16,
            colocated_max_bytes: None,
            seed: 7,
            ..Default::default()
        };
        let writer_engine = Arc::new(
            Engine::new(metadata.clone(), blobs.clone())
                .with_hierarchical_ivf(hier_opts)
                .unwrap()
                .with_rabitq_compact_candidates(Some(8), true)
                .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16)),
        );
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 64,
            metric: Metric::Euclidean,
        };
        catalog
            .create_bucket(principal.tenant(), "bucket")
            .await
            .unwrap();
        let shard_count = 10usize;
        let record = catalog
            .create_sharded_index(
                principal.tenant(),
                "bucket",
                "wave-prune-idx",
                &schema,
                Vec::new(),
                shard_count,
            )
            .await
            .unwrap();
        let shards = record.effective_shards().to_vec();
        let total_docs = s3v_index::MIN_RECORDS.max(256);
        let big_text = "t".repeat(56 * 1024);
        let big_nine_text = format!("shard_nine_lex {}", "t".repeat(55 * 1024));
        let big_pad = "p".repeat(12 * 1024);

        for (s, id) in shards.iter().enumerate() {
            let w = writer_engine
                .claim_writer(&principal, id, "w-wave")
                .await
                .unwrap();
            for start in (0..total_docs).step_by(32) {
                let mutations: Vec<Mutation> = (start..(start + 32).min(total_docs))
                    .map(|row| {
                        let mut vector = vec![0.0_f32; schema.dimension];
                        vector[0] = if row == 0 {
                            0.05 * (s as f32 + 1.0)
                        } else {
                            (row + 10) as f32
                        };
                        let (tag, text, pad) = if row == 0 {
                            let body = if s == 9 {
                                big_nine_text.clone()
                            } else {
                                big_text.clone()
                            };
                            ("keep", Some(body), big_pad.clone())
                        } else {
                            ("drop", None, String::new())
                        };
                        let mut meta_map = BTreeMap::from([
                            ("tag".into(), serde_json::json!(tag)),
                            (
                                "n".into(),
                                serde_json::json!(if row == 0 { 10 } else { row }),
                            ),
                            ("shard".into(), serde_json::json!(s)),
                        ]);
                        if !pad.is_empty() {
                            meta_map.insert("pad".into(), serde_json::json!(pad));
                        }
                        Mutation::Upsert {
                            document: Document {
                                key: format!("s{s}-doc-{row:04}"),
                                vector,
                                text,
                                metadata: meta_map,
                            },
                        }
                    })
                    .collect();
                writer_engine
                    .apply(&principal, id, &w, &format!("wp-{s}-{start}"), mutations)
                    .await
                    .unwrap();
            }
            writer_engine
                .checkpoint(&principal, id, &w, 0)
                .await
                .unwrap();
        }

        let fixture = ShardedColdFixture {
            metadata,
            catalog,
            obj_store,
            _blobs: blobs,
            keys,
            principal: principal.clone(),
            schema: schema.clone(),
            _record: record.clone(),
            shards,
            writers: Vec::new(),
            all_docs: BTreeMap::new(),
        };

        let build_tight_api = |workspace_bytes: u64| {
            let codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
            let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
                ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(codec),
            )));
            let hier_opts = s3v_index::HierarchicalTrainingOptions {
                target_posting_bytes: 256 * 1024,
                l0_clusters: 1,
                l1_per_l0: 1,
                samples_per_centroid: 16,
                colocated_max_bytes: None,
                seed: 7,
                ..Default::default()
            };
            let tight_limits = EngineLimits {
                operations: 1,
                cpu_tasks: 1,
                background_operations: 1,
            };
            let engine = Arc::new(
                Engine::with_limits(fixture.metadata.clone(), reader_blobs, tight_limits)
                    .unwrap()
                    .with_vector_only_checkpoints(true)
                    .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
                    .with_hierarchical_ivf(hier_opts)
                    .unwrap()
                    .with_centroid_probes(4)
                    .with_rabitq_compact_candidates(Some(8), true)
                    .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16))
                    .with_compact_workspace_budget(workspace_bytes)
                    .unwrap(),
            );
            let api = Arc::new(
                Api::new(
                    engine.clone(),
                    fixture.catalog.clone(),
                    ApiConfig {
                        region: "us-east-1".into(),
                        account_id: "000000000000".into(),
                        writer_owner: "wave-prune-reader".into(),
                    },
                )
                .unwrap(),
            );
            (engine, api)
        };

        let query_vec = vec![0.0_f32; schema.dimension];
        let unresolved_filter = Filter::And {
            filters: vec![
                Filter::Eq {
                    field: "tag".into(),
                    value: serde_json::json!("keep"),
                },
                Filter::NumericEq {
                    field: "n".into(),
                    value: serde_json::Number::from(10),
                },
            ],
        };

        // 1. Narrow waves (1 shard/wave across 10 shards) succeed for top_k=3 when
        // surviving 3 Ready docs (~207 KiB) + 1 active wave (~220 KiB transient) fit inside 520 KiB,
        // whereas unpruned accumulation across all 10 waves (~690 KiB retained alone) would exceed it.
        let (shards_engine, shards_api) = build_tight_api(520 * 1024);
        let mut stage = VectorReadStage::default();
        let (shard_hits, shard_docs, _) = query_vectors_sharded(
            &shards_api,
            &principal,
            &record,
            &query_vec,
            3,
            Some(&unresolved_filter),
            None,
            &mut stage,
        )
        .await
        .expect("multi-wave probe_vector_shards must succeed with incremental pruning");
        let shard_keys: Vec<&str> = shard_hits.iter().map(|h| h.key.as_str()).collect();
        assert_eq!(
            shard_keys,
            vec!["s0-doc-0000", "s1-doc-0000", "s2-doc-0000"]
        );
        assert!(shard_docs.contains_key("s0-doc-0000"));
        assert_eq!(
            shards_engine.compact_workspace_budget().reserved_bytes(),
            0,
            "workspace reservations must return to zero after probe_vector_shards completion"
        );

        let (snap_engine, snap_api) = build_tight_api(520 * 1024);
        let snap_native = NativeApi::new(snap_api);
        let snap_resp = snap_native
            .query(
                &principal,
                NativeQueryRequest {
                    namespace: NamespaceRef {
                        namespace: "bucket".into(),
                        index: "wave-prune-idx".into(),
                    },
                    mode: NativeQueryMode::Vector,
                    vector: Some(query_vec.clone()),
                    text_query: None,
                    top_k: 3,
                    filter: Some(unresolved_filter.clone()),
                    fusion: FusionStrategy::default(),
                    include_vector: false,
                    include_metadata: true,
                    include_text: true,
                },
            )
            .await
            .expect("multi-wave probe_vector_snapshots must succeed with incremental pruning");
        let snap_keys: Vec<&str> = snap_resp.hits.iter().map(|h| h.key.as_str()).collect();
        assert_eq!(snap_keys, vec!["s0-doc-0000", "s1-doc-0000", "s2-doc-0000"]);
        assert!(snap_resp.hits.iter().all(|h| h.metadata.is_some()));
        assert!(snap_resp.hits.iter().all(|h| h.text.is_some()));
        assert_eq!(
            snap_engine.compact_workspace_budget().reserved_bytes(),
            0,
            "workspace reservations must return to zero after probe_vector_snapshots completion"
        );

        // 2. Tightening the workspace below surviving retained Ready docs + active wave (280 KiB)
        // allows Wave 0 (~220 KiB) but fails cleanly with Error::Capacity once retained Ready docs
        // accumulate across waves, leaking zero reserved bytes.
        let (cap_shards_engine, cap_shards_api) = build_tight_api(280 * 1024);
        let mut cap_stage = VectorReadStage::default();
        let cap_shards_err = query_vectors_sharded(
            &cap_shards_api,
            &principal,
            &record,
            &query_vec,
            3,
            Some(&unresolved_filter),
            None,
            &mut cap_stage,
        )
        .await
        .expect_err("tight workspace below surviving Ready docs must fail probe_vector_shards");
        assert!(
            matches!(cap_shards_err, Error::Capacity(_)),
            "expected Error::Capacity, got {cap_shards_err:?}"
        );
        assert_eq!(
            cap_shards_engine
                .compact_workspace_budget()
                .reserved_bytes(),
            0
        );

        let (cap_snap_engine, cap_snap_api) = build_tight_api(280 * 1024);
        let cap_snap_native = NativeApi::new(cap_snap_api);
        let cap_snap_err = cap_snap_native
            .query(
                &principal,
                NativeQueryRequest {
                    namespace: NamespaceRef {
                        namespace: "bucket".into(),
                        index: "wave-prune-idx".into(),
                    },
                    mode: NativeQueryMode::Vector,
                    vector: Some(query_vec.clone()),
                    text_query: None,
                    top_k: 3,
                    filter: Some(unresolved_filter.clone()),
                    fusion: FusionStrategy::default(),
                    include_vector: false,
                    include_metadata: true,
                    include_text: true,
                },
            )
            .await
            .expect_err(
                "tight workspace below surviving Ready docs must fail probe_vector_snapshots",
            );
        assert!(
            matches!(cap_snap_err, Error::Capacity(_)),
            "expected Error::Capacity, got {cap_snap_err:?}"
        );
        assert_eq!(
            cap_snap_engine.compact_workspace_budget().reserved_bytes(),
            0
        );

        #[cfg(feature = "lexical-search")]
        {
            let (hyb_engine, hyb_api) = build_tight_api(520 * 1024);
            let hyb_native = NativeApi::new(hyb_api);
            let hyb_resp = hyb_native
                .query(
                    &principal,
                    NativeQueryRequest {
                        namespace: NamespaceRef {
                            namespace: "bucket".into(),
                            index: "wave-prune-idx".into(),
                        },
                        mode: NativeQueryMode::Hybrid,
                        vector: Some(query_vec.clone()),
                        text_query: Some("shard_nine_lex".into()),
                        top_k: 3,
                        filter: Some(unresolved_filter.clone()),
                        fusion: FusionStrategy::Rrf { k: 60 },
                        include_vector: false,
                        include_metadata: true,
                        include_text: true,
                    },
                )
                .await
                .expect("hybrid scatter must succeed with incremental wave pruning");
            assert_eq!(hyb_resp.hits.len(), 3);
            assert!(hyb_resp.hits.iter().all(|h| h.metadata.is_some()));
            assert!(hyb_resp.hits.iter().all(|h| h.text.is_some()));
            assert_eq!(hyb_engine.compact_workspace_budget().reserved_bytes(), 0);

            let (cap_hyb_engine, cap_hyb_api) = build_tight_api(280 * 1024);
            let cap_hyb_native = NativeApi::new(cap_hyb_api);
            let cap_hyb_err = cap_hyb_native
                .query(
                    &principal,
                    NativeQueryRequest {
                        namespace: NamespaceRef {
                            namespace: "bucket".into(),
                            index: "wave-prune-idx".into(),
                        },
                        mode: NativeQueryMode::Hybrid,
                        vector: Some(query_vec),
                        text_query: Some("shard_nine_lex".into()),
                        top_k: 3,
                        filter: Some(unresolved_filter),
                        fusion: FusionStrategy::Rrf { k: 60 },
                        include_vector: false,
                        include_metadata: true,
                        include_text: true,
                    },
                )
                .await
                .expect_err("tight workspace below surviving Ready docs must fail hybrid");
            assert!(
                matches!(cap_hyb_err, Error::Capacity(_)),
                "expected Error::Capacity, got {cap_hyb_err:?}"
            );
            assert_eq!(
                cap_hyb_engine.compact_workspace_budget().reserved_bytes(),
                0
            );
        }
        #[cfg(not(feature = "lexical-search"))]
        let _ = (query_vec, unresolved_filter);
    }

    #[tokio::test]
    async fn sharded_stage_b_shared_page_budget_bounds_concurrent_page_reads() {
        let shard_count = 16usize;
        let top_k = 32usize;
        let fixture =
            setup_cold_encrypted_sharded_fixture("tenant-stage-b-page-budget", shard_count, 32)
                .await;
        let codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
        let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
            ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(codec),
        )));
        let limits = EngineLimits {
            operations: 64,
            cpu_tasks: 16,
            background_operations: 4,
        };
        let (engine, api) =
            build_cold_reader_api_with_store(&fixture, Arc::clone(&reader_blobs), limits, 32);
        let mut query_vec = vec![0.0_f32; fixture.schema.dimension];
        query_vec[0] = 1.0;

        let body = dispatch_query_vectors(
            &api,
            &fixture.principal,
            serde_json::json!({
                "vectorBucketName": "bucket",
                "indexName": "idx",
                "queryVector": { "float32": query_vec },
                "topK": top_k,
                "returnDistance": true,
                "returnMetadata": true
            }),
        )
        .await;
        let vectors = body["vectors"].as_array().unwrap();
        assert_eq!(vectors.len(), top_k);
        assert!(
            (1..=STAGE_B_SHARED_PAGE_BUDGET)
                .contains(&reader_blobs.stage_b_max_inflight.load(Ordering::SeqCst)),
            "Stage B inflight out of expected [1, {STAGE_B_SHARED_PAGE_BUDGET}] range"
        );

        let metrics_text = String::from_utf8(engine.metrics().encode_for_test().unwrap()).unwrap();
        assert!(
            metrics_text.contains(
                "s3search_sharded_stage_duration_seconds_count{stage=\"stage_b_merge\"} 1"
            )
        );
        let stage_b_pages_val: u64 = metrics_text
            .lines()
            .find_map(|line| {
                line.strip_prefix("s3search_sharded_fanout_shards_total{kind=\"stage_b_pages\"} ")
                    .and_then(|v| v.trim().parse::<u64>().ok())
            })
            .expect("stage_b_pages counter exported");
        assert!(stage_b_pages_val > 0, "expected positive stage_b_pages");
        assert!(
            metrics_text.contains(
                "s3search_sharded_stage_duration_seconds_count{stage=\"wave_quorum_gap\"}"
            )
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn sharded_bounded_wave_overlap_dispatches_next_wave_while_straggler_gated() {
        let shard_count = 8usize;
        let top_k = 3usize;
        let fixture =
            setup_cold_encrypted_sharded_fixture("tenant-overlap-gate", shard_count, 24).await;
        let mut query_vec = vec![0.0_f32; fixture.schema.dimension];
        query_vec[0] = 0.01;

        for overlap_enabled in [false, true] {
            let codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
            let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
                ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(codec),
            )));
            let limits = EngineLimits {
                operations: 4,
                cpu_tasks: 8,
                background_operations: 2,
            };
            let hier_opts = s3v_index::HierarchicalTrainingOptions {
                target_posting_bytes: 256 * 1024,
                l0_clusters: 1,
                l1_per_l0: 1,
                samples_per_centroid: 16,
                colocated_max_bytes: None,
                seed: 7,
                ..Default::default()
            };
            let engine = Arc::new(
                Engine::with_limits(fixture.metadata.clone(), reader_blobs.clone(), limits)
                    .unwrap()
                    .with_vector_only_checkpoints(true)
                    .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
                    .with_hierarchical_ivf(hier_opts)
                    .unwrap()
                    .with_centroid_probes(4)
                    .with_rabitq_compact_candidates(Some(24), true)
                    .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16))
                    .with_bounded_wave_overlap(overlap_enabled),
            );
            let api = Arc::new(
                Api::new(
                    engine.clone(),
                    fixture.catalog.clone(),
                    ApiConfig {
                        region: "us-east-1".into(),
                        account_id: "000000000000".into(),
                        writer_owner: "overlap-test".into(),
                    },
                )
                .unwrap(),
            );

            // Gate shard 0 in wave 0 and watch wave 1 shards (4..8).
            *reader_blobs.range_gate_shard.lock().unwrap() = Some(fixture.shards[0].index.clone());
            *reader_blobs.wave_watch_prefixes.lock().unwrap() = fixture.shards[4..]
                .iter()
                .map(|id| id.index.clone())
                .collect();

            let gate_entered = reader_blobs.range_gate_entered.notified();
            let wave1_hit = reader_blobs.wave_watch_hit.notified();
            tokio::pin!(gate_entered);
            tokio::pin!(wave1_hit);
            gate_entered.as_mut().enable();
            wave1_hit.as_mut().enable();

            let api_clone = Arc::clone(&api);
            let principal = fixture.principal.clone();
            let qvec = query_vec.clone();
            let query_task = tokio::spawn(async move {
                dispatch_query_vectors(
                    &api_clone,
                    &principal,
                    serde_json::json!({
                        "vectorBucketName": "bucket",
                        "indexName": "idx",
                        "queryVector": { "float32": qvec },
                        "topK": top_k,
                        "returnDistance": true,
                        "returnMetadata": true
                    }),
                )
                .await
            });

            tokio::time::timeout(std::time::Duration::from_secs(5), gate_entered)
                .await
                .expect("wave 0 gated shard must reach range read");

            if overlap_enabled {
                tokio::time::timeout(std::time::Duration::from_secs(5), wave1_hit)
                    .await
                    .expect("wave 1 must dispatch while wave 0 straggler is gated");
            } else {
                assert!(
                    tokio::time::timeout(std::time::Duration::from_millis(80), wave1_hit)
                        .await
                        .is_err(),
                    "wave 1 must wait for wave 0 when bounded overlap is disabled"
                );
            }

            reader_blobs.release_and_clear_range_gate();
            let body = tokio::time::timeout(std::time::Duration::from_secs(5), query_task)
                .await
                .expect("query finishes after releasing gate")
                .unwrap();
            let vectors = body["vectors"].as_array().unwrap();
            assert_eq!(vectors.len(), top_k);
            assert_eq!(vectors[0]["key"].as_str().unwrap(), "s0-doc-0000");

            let prom = String::from_utf8(engine.metrics().encode_for_test().unwrap()).unwrap();
            let overlap_events: u64 = prom
                .lines()
                .find_map(|line| {
                    line.strip_prefix(
                        "s3search_sharded_stage_events_total{stage=\"wave_overlap\"} ",
                    )
                    .and_then(|v| v.trim().parse::<u64>().ok())
                })
                .unwrap_or(0);
            if overlap_enabled {
                assert!(overlap_events > 0);
            } else {
                assert_eq!(overlap_events, 0);
            }
        }
    }

    fn stage_event_count(prom: &str, stage: &str) -> u64 {
        let prefix = format!("s3search_sharded_stage_events_total{{stage=\"{stage}\"}} ");
        prom.lines()
            .find_map(|line| {
                line.strip_prefix(&prefix)
                    .and_then(|v| v.trim().parse::<u64>().ok())
            })
            .unwrap_or(0)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn work_stealing_completes_remaining_shards_while_earlier_shard_gated_and_preserves_results()
     {
        let shard_count = 8usize;
        let top_k = 3usize;
        let fixture =
            setup_cold_encrypted_sharded_fixture("tenant-work-steal", shard_count, 24).await;
        let mut query_vec = vec![0.0_f32; fixture.schema.dimension];
        query_vec[0] = 0.01;

        let build_api = || {
            let codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
            let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
                ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(codec),
            )));
            let limits = EngineLimits {
                operations: 4,
                cpu_tasks: 8,
                background_operations: 2,
            };
            let hier_opts = s3v_index::HierarchicalTrainingOptions {
                target_posting_bytes: 256 * 1024,
                l0_clusters: 1,
                l1_per_l0: 1,
                samples_per_centroid: 16,
                colocated_max_bytes: None,
                seed: 7,
                ..Default::default()
            };
            let engine = Arc::new(
                Engine::with_limits(fixture.metadata.clone(), reader_blobs.clone(), limits)
                    .unwrap()
                    .with_vector_only_checkpoints(true)
                    .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
                    .with_hierarchical_ivf(hier_opts)
                    .unwrap()
                    .with_centroid_probes(4)
                    .with_rabitq_compact_candidates(Some(24), true)
                    .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16))
                    .with_bounded_wave_overlap(true),
            );
            let api = Arc::new(
                Api::new(
                    engine.clone(),
                    fixture.catalog.clone(),
                    ApiConfig {
                        region: "us-east-1".into(),
                        account_id: "000000000000".into(),
                        writer_owner: "work-steal-test".into(),
                    },
                )
                .unwrap(),
            );
            (engine, api, reader_blobs)
        };

        // Baseline without fault injection.
        let (_, baseline_api, _) = build_api();
        let baseline = dispatch_query_vectors(
            &baseline_api,
            &fixture.principal,
            serde_json::json!({
                "vectorBucketName": "bucket",
                "indexName": "idx",
                "queryVector": { "float32": query_vec },
                "topK": top_k,
                "returnDistance": true,
                "returnMetadata": true
            }),
        )
        .await;

        // Gate shard 0 and watch the last shard (index 7): worker slots must steal shard 7
        // before shard 0 unblocks.
        let (engine, api, reader_blobs) = build_api();
        *reader_blobs.range_gate_shard.lock().unwrap() = Some(fixture.shards[0].index.clone());
        *reader_blobs.wave_watch_prefixes.lock().unwrap() = vec![fixture.shards[7].index.clone()];

        let gate_entered = reader_blobs.range_gate_entered.notified();
        let tail_shard_hit = reader_blobs.wave_watch_hit.notified();
        tokio::pin!(gate_entered);
        tokio::pin!(tail_shard_hit);
        gate_entered.as_mut().enable();
        tail_shard_hit.as_mut().enable();

        let api_clone = Arc::clone(&api);
        let principal = fixture.principal.clone();
        let qvec = query_vec.clone();
        let query_task = tokio::spawn(async move {
            dispatch_query_vectors(
                &api_clone,
                &principal,
                serde_json::json!({
                    "vectorBucketName": "bucket",
                    "indexName": "idx",
                    "queryVector": { "float32": qvec },
                    "topK": top_k,
                    "returnDistance": true,
                    "returnMetadata": true
                }),
            )
            .await
        });

        tokio::time::timeout(std::time::Duration::from_secs(5), gate_entered)
            .await
            .expect("gated shard 0 must enter range read");
        tokio::time::timeout(std::time::Duration::from_secs(5), tail_shard_hit)
            .await
            .expect("work-stealing workers must pull tail shard 7 while shard 0 is gated");

        reader_blobs.release_and_clear_range_gate();
        let stolen_body = tokio::time::timeout(std::time::Duration::from_secs(5), query_task)
            .await
            .expect("query completes after gate release")
            .unwrap();
        assert_eq!(stolen_body["vectors"], baseline["vectors"]);

        let prom = String::from_utf8(engine.metrics().encode_for_test().unwrap()).unwrap();
        assert!(
            stage_event_count(&prom, "work_steal") > 0,
            "expected work_steal counter > 0: {prom}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn snapshot_pinned_eventual_hedge_cuts_straggler_and_cancels_loser_and_charges_work() {
        use crate::admission::{AdmissionClock, AdmissionConfig, LocalAdmission};
        use crate::api::wave_policy::{StragglerHedgeConfig, StragglerHedgePolicy};
        use crate::catalog::Catalog;
        use crate::policy::{
            AllocationLease, BudgetClass, EffectivePolicy, Limits, TenantStatus, TierRef,
        };

        struct FixedZeroClock;
        impl AdmissionClock for FixedZeroClock {
            fn now(&self) -> Duration {
                Duration::ZERO
            }
        }

        let shard_count = 4usize;
        let top_k = 3usize;
        let fixture =
            setup_cold_encrypted_sharded_fixture("tenant-hedge-win", shard_count, 24).await;
        let mut query_vec = vec![0.0_f32; fixture.schema.dimension];
        query_vec[0] = 0.01;

        let codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
        let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
            ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(codec),
        )));
        let limits = EngineLimits {
            operations: 8,
            cpu_tasks: 8,
            background_operations: 2,
        };
        let hier_opts = s3v_index::HierarchicalTrainingOptions {
            target_posting_bytes: 256 * 1024,
            l0_clusters: 1,
            l1_per_l0: 1,
            samples_per_centroid: 16,
            colocated_max_bytes: None,
            seed: 7,
            ..Default::default()
        };
        let policy = Arc::new(
            StragglerHedgePolicy::new(StragglerHedgeConfig {
                enabled: true,
                min_hedge_delay: Duration::from_millis(20),
                max_hedge_delay: Duration::from_millis(40),
                ewma_multiplier_bps: 20_000,
                ewma_half_life_ms: 2_000,
                max_hedges_per_request: 1,
                max_global_inflight_hedges: 4,
                max_queue_delay: Duration::from_millis(5),
                min_headroom_pct: 50,
            })
            .with_test_allowed_shard(fixture.shards[0].index.clone()),
        );
        let build_engine = |with_policy: bool| {
            let mut eng =
                Engine::with_limits(fixture.metadata.clone(), reader_blobs.clone(), limits)
                    .unwrap()
                    .with_vector_only_checkpoints(true)
                    .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
                    .with_hierarchical_ivf(hier_opts)
                    .unwrap()
                    .with_centroid_probes(4)
                    .with_rabitq_compact_candidates(Some(24), true)
                    .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16));
            if with_policy {
                eng = eng.with_straggler_hedge_policy(Arc::clone(&policy));
            }
            Arc::new(eng)
        };
        let engine = build_engine(false);

        let record = fixture
            .catalog
            .get_index(fixture.principal.tenant(), "bucket", "idx")
            .await
            .unwrap();
        let eventual = ReadConsistency::Eventual {
            max_staleness_ms: 5_000,
        };
        let (snapshots, _) =
            select_sharded_query_snapshots(&engine, &fixture.principal, &record, eventual)
                .await
                .unwrap();
        let targets: Vec<(IndexId, Snapshot)> = record
            .effective_shards()
            .iter()
            .cloned()
            .zip(snapshots)
            .collect();

        // Ungated baseline.
        let mut base_deferred = Vec::new();
        let base_budget = new_request_hedge_budget(&engine, eventual);
        let baseline = probe_vector_snapshots(
            &engine,
            targets.clone(),
            &query_vec,
            top_k,
            None,
            eventual,
            vector_read_deadline(),
            &mut base_deferred,
            &base_budget,
        )
        .await
        .unwrap();
        let hedged_engine = build_engine(true);

        // Setup AdmissionPermit to confirm both primary + hedge attempts are charged.
        let proc_id = uuid::Uuid::new_v4().to_string();
        let admission = LocalAdmission::new(
            AdmissionConfig {
                cell: "hedge_cell".into(),
                process: proc_id.clone(),
                tenants: vec![fixture.principal.tenant().to_owned()],
                tenant_foreground_concurrency: 4,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 2,
                clock_uncertainty: Duration::from_secs(1),
            },
            Arc::new(FixedZeroClock),
        )
        .unwrap();
        let attempt = admission
            .begin_refresh(fixture.principal.tenant(), BudgetClass::Query)
            .unwrap();
        let mut pol_limits = Limits::development();
        pol_limits.max_concurrency = 4;
        pol_limits.budgets[BudgetClass::Query.index()].burst = 20;
        pol_limits.budgets[BudgetClass::Query.index()].max_grant_units = 20;
        admission
            .install(
                &attempt,
                AllocationLease {
                    allocation_id: attempt.allocation_id().into(),
                    tenant: fixture.principal.tenant().to_owned(),
                    cell: "hedge_cell".into(),
                    process: proc_id,
                    budget: BudgetClass::Query,
                    epoch: 1,
                    policy_revision: 1,
                    issued_at_ms: 60_000,
                    expires_at_ms: 90_000,
                    window: 1,
                    units: 20,
                    concurrency: 4,
                    policy: EffectivePolicy {
                        tenant: fixture.principal.tenant().to_owned(),
                        revision: 1,
                        tier: TierRef {
                            tenant: None,
                            id: "pro".into(),
                            version: 1,
                        },
                        status: TenantStatus::Active,
                        limits: pol_limits,
                        revoked_access_keys: vec![],
                        effective_by_ms: 30_000,
                    },
                },
            )
            .unwrap();
        let permit = admission
            .admit_estimated(fixture.principal.tenant(), None, BudgetClass::Query, 2)
            .unwrap();

        reader_blobs
            .range_gate_primary_only
            .store(true, Ordering::SeqCst);
        *reader_blobs.range_gate_shard.lock().unwrap() = Some(fixture.shards[0].index.clone());

        let mut hedged_deferred = Vec::new();
        let hedged_budget = new_request_hedge_budget(&hedged_engine, eventual);
        let hedged = tokio::time::timeout(
            Duration::from_secs(3),
            crate::api::ACTIVE_WORK_ACCOUNTING.scope(
                permit.work_handle(),
                probe_vector_snapshots(
                    &hedged_engine,
                    targets,
                    &query_vec,
                    top_k,
                    None,
                    eventual,
                    vector_read_deadline(),
                    &mut hedged_deferred,
                    &hedged_budget,
                ),
            ),
        )
        .await
        .expect("hedged read must finish before gated primary releases")
        .unwrap();

        // Release any waiter and check metrics, results, accounting, and clean loser cancellation.
        reader_blobs.release_and_clear_range_gate();
        assert_eq!(hedged.payloads.len(), baseline.payloads.len());
        for (h, b) in hedged.payloads.iter().zip(baseline.payloads.iter()) {
            assert_eq!(h.search_hit().key, b.search_hit().key);
        }

        let summary = permit.reconcile_actual(2);
        // 2 base + 1 duplicate hedge attempt = 3 units total charged.
        assert_eq!(summary.effective_actual_units, 3);
        assert_eq!(summary.overrun_debited_units, 1);

        let prom = String::from_utf8(hedged_engine.metrics().encode_for_test().unwrap()).unwrap();
        assert_eq!(stage_event_count(&prom, "hedge_launched"), 1);
        assert_eq!(stage_event_count(&prom, "hedge_won"), 1);
        assert_eq!(stage_event_count(&prom, "hedge_suppressed_pressure"), 0);

        // Cancelled loser released all engine permits cleanly.
        drop(hedged_deferred);
        drop(base_deferred);
        let pressure = hedged_engine.wave_pressure();
        assert_eq!(pressure.operation_headroom, pressure.max_operations);
        assert_eq!(pressure.cpu_headroom, pressure.cpu_tasks);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn straggler_hedging_suppressed_under_pressure_and_strong_reads_never_hedge() {
        use crate::api::wave_policy::{StragglerHedgeConfig, StragglerHedgePolicy};
        use crate::catalog::Catalog;

        let shard_count = 4usize;
        let top_k = 3usize;
        let fixture =
            setup_cold_encrypted_sharded_fixture("tenant-hedge-gates", shard_count, 24).await;
        let mut query_vec = vec![0.0_f32; fixture.schema.dimension];
        query_vec[0] = 0.01;

        let codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
        let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
            ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(codec),
        )));
        let limits = EngineLimits {
            operations: 8,
            cpu_tasks: 8,
            background_operations: 2,
        };
        let hier_opts = s3v_index::HierarchicalTrainingOptions {
            target_posting_bytes: 256 * 1024,
            l0_clusters: 1,
            l1_per_l0: 1,
            samples_per_centroid: 16,
            colocated_max_bytes: None,
            seed: 7,
            ..Default::default()
        };
        let policy = Arc::new(
            StragglerHedgePolicy::new(StragglerHedgeConfig {
                enabled: true,
                min_hedge_delay: Duration::from_millis(5),
                max_hedge_delay: Duration::from_millis(10),
                ewma_multiplier_bps: 20_000,
                ewma_half_life_ms: 2_000,
                max_hedges_per_request: 2,
                max_global_inflight_hedges: 4,
                max_queue_delay: Duration::from_millis(5),
                min_headroom_pct: 50,
            })
            .with_test_allowed_shard(fixture.shards[0].index.clone()),
        );
        let engine = Arc::new(
            Engine::with_limits(fixture.metadata.clone(), reader_blobs.clone(), limits)
                .unwrap()
                .with_vector_only_checkpoints(true)
                .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
                .with_hierarchical_ivf(hier_opts)
                .unwrap()
                .with_centroid_probes(4)
                .with_rabitq_compact_candidates(Some(24), true)
                .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16))
                .with_straggler_hedge_policy(Arc::clone(&policy)),
        );

        let record = fixture
            .catalog
            .get_index(fixture.principal.tenant(), "bucket", "idx")
            .await
            .unwrap();
        let eventual = ReadConsistency::Eventual {
            max_staleness_ms: 5_000,
        };
        let (ev_snaps, _) =
            select_sharded_query_snapshots(&engine, &fixture.principal, &record, eventual)
                .await
                .unwrap();
        let ev_targets: Vec<(IndexId, Snapshot)> = record
            .effective_shards()
            .iter()
            .cloned()
            .zip(ev_snaps)
            .collect();

        // 1. Pressure suppression: hold 5/8 operation permits (< 50% headroom).
        let held_ops: Vec<_> = (0..5).map(|_| engine.admit_operation().unwrap()).collect();
        reader_blobs
            .range_gate_primary_only
            .store(true, Ordering::SeqCst);
        *reader_blobs.range_gate_shard.lock().unwrap() = Some(fixture.shards[0].index.clone());
        let gate_entered = reader_blobs.range_gate_entered.notified();
        tokio::pin!(gate_entered);
        gate_entered.as_mut().enable();

        let eng1 = Arc::clone(&engine);
        let qv1 = query_vec.clone();
        let task_pressure = tokio::spawn(async move {
            let mut def = Vec::new();
            let budget = new_request_hedge_budget(&eng1, eventual);
            probe_vector_snapshots(
                &eng1,
                ev_targets,
                &qv1,
                top_k,
                None,
                eventual,
                vector_read_deadline(),
                &mut def,
                &budget,
            )
            .await
        });
        tokio::time::timeout(Duration::from_secs(5), gate_entered)
            .await
            .unwrap();
        let pressure_deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            let prom_mid = String::from_utf8(engine.metrics().encode_for_test().unwrap()).unwrap();
            if stage_event_count(&prom_mid, "hedge_suppressed_pressure") >= 1 {
                break;
            }
            assert!(
                tokio::time::Instant::now() < pressure_deadline,
                "timed out waiting for hedge_suppressed_pressure >= 1: {prom_mid}"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(
            !task_pressure.is_finished(),
            "under pressure, hedge must not launch to bypass gate"
        );
        reader_blobs.release_and_clear_range_gate();
        let res_pressure = task_pressure.await.unwrap().unwrap();
        assert_eq!(res_pressure.payloads.len(), top_k);
        drop(held_ops);

        let prom_after_pressure =
            String::from_utf8(engine.metrics().encode_for_test().unwrap()).unwrap();
        assert_eq!(stage_event_count(&prom_after_pressure, "hedge_launched"), 0);
        assert!(
            stage_event_count(&prom_after_pressure, "hedge_suppressed_pressure") >= 1,
            "expected hedge_suppressed_pressure >= 1: {prom_after_pressure}"
        );

        // 2. Strong reads NEVER hedge even with healthy pressure and gated straggler.
        let (strong_snaps, _) = select_sharded_query_snapshots(
            &engine,
            &fixture.principal,
            &record,
            ReadConsistency::Strong,
        )
        .await
        .unwrap();
        let strong_targets: Vec<(IndexId, Snapshot)> = record
            .effective_shards()
            .iter()
            .cloned()
            .zip(strong_snaps)
            .collect();
        *reader_blobs.range_gate_shard.lock().unwrap() = Some(fixture.shards[0].index.clone());
        let gate_entered2 = reader_blobs.range_gate_entered.notified();
        tokio::pin!(gate_entered2);
        gate_entered2.as_mut().enable();

        let eng2 = Arc::clone(&engine);
        let qv2 = query_vec.clone();
        let task_strong = tokio::spawn(async move {
            let mut def = Vec::new();
            let budget = new_request_hedge_budget(&eng2, ReadConsistency::Strong);
            probe_vector_snapshots(
                &eng2,
                strong_targets,
                &qv2,
                top_k,
                None,
                ReadConsistency::Strong,
                vector_read_deadline(),
                &mut def,
                &budget,
            )
            .await
        });
        tokio::time::timeout(Duration::from_secs(5), gate_entered2)
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(25)).await;
        assert!(
            !task_strong.is_finished(),
            "Strong read must never hedge past gate"
        );
        reader_blobs.release_and_clear_range_gate();
        let res_strong = task_strong.await.unwrap().unwrap();
        assert_eq!(res_strong.payloads.len(), top_k);

        // 3. Mutable absence probe / non-snapshot-pinned gate check: never eligible to hedge.
        assert!(!StragglerHedgePolicy::can_hedge_read(
            ReadConsistency::Strong,
            true
        ));
        assert!(!StragglerHedgePolicy::can_hedge_read(eventual, false));

        let prom_final = String::from_utf8(engine.metrics().encode_for_test().unwrap()).unwrap();
        assert_eq!(stage_event_count(&prom_final, "hedge_launched"), 0);
        assert_eq!(stage_event_count(&prom_final, "hedge_won"), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn h1_bounded_replenishing_scheduler_completes_hundreds_of_shards_while_shard_zero_gated()
    {
        use crate::catalog::Catalog;

        let shard_count = 4usize;
        let total_probed = 200usize;
        let top_k = 3usize;
        let metadata = Arc::new(MemoryMetadata::new());
        let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
        let obj_store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
        let keys = Arc::new(
            LocalKeyManager::new(
                "tenant-h1-bounded".into(),
                "kek-h1".into(),
                SecretKey::new([9; 32]),
            )
            .unwrap(),
        );
        let write_codec = Arc::new(EnvelopeCodec::new(keys.clone()));
        let blobs = Arc::new(ObjectStoreBlob::new(obj_store.clone()).with_encryption(write_codec));
        let principal = Principal::local("tenant-h1-bounded".into()).unwrap();
        catalog
            .create_bucket(principal.tenant(), "bucket")
            .await
            .unwrap();

        let dim = 16usize;
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: dim,
            metric: Metric::Euclidean,
        };
        let hier_opts = s3v_index::HierarchicalTrainingOptions {
            target_posting_bytes: 256 * 1024,
            l0_clusters: 1,
            l1_per_l0: 1,
            samples_per_centroid: 16,
            colocated_max_bytes: None,
            seed: 7,
            ..Default::default()
        };
        let writer_engine = Engine::with_limits(
            metadata.clone(),
            blobs,
            EngineLimits {
                operations: 8,
                cpu_tasks: 4,
                background_operations: 2,
            },
        )
        .unwrap()
        .with_vector_only_checkpoints(true)
        .with_hierarchical_ivf(hier_opts)
        .unwrap()
        .with_rabitq_compact_candidates(Some(16), true)
        .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16));

        let record = catalog
            .create_sharded_index(
                principal.tenant(),
                "bucket",
                "h1-idx",
                &schema,
                Vec::new(),
                shard_count,
            )
            .await
            .unwrap();
        let shards = record.effective_shards().to_vec();
        let total_docs = s3v_index::MIN_RECORDS.max(256);
        let big_text = "t".repeat(20 * 1024);
        for (s, id) in shards.iter().enumerate() {
            let w = writer_engine
                .claim_writer(&principal, id, "w-h1")
                .await
                .unwrap();
            for start in (0..total_docs).step_by(32) {
                let mutations: Vec<Mutation> = (start..(start + 32).min(total_docs))
                    .map(|row| {
                        let mut vector = vec![0.0_f32; dim];
                        vector[0] = if row == 0 {
                            0.05 * (s as f32 + 1.0)
                        } else {
                            (row + 10) as f32
                        };
                        let (tag, text) = if row == 0 {
                            ("keep", Some(big_text.clone()))
                        } else {
                            ("drop", None)
                        };
                        Mutation::Upsert {
                            document: Document {
                                key: format!("s{s}-doc-{row:04}"),
                                vector,
                                text,
                                metadata: BTreeMap::from([
                                    ("tag".into(), serde_json::json!(tag)),
                                    (
                                        "n".into(),
                                        serde_json::json!(if row == 0 { 10 } else { row }),
                                    ),
                                ]),
                            },
                        }
                    })
                    .collect();
                writer_engine
                    .apply(&principal, id, &w, &format!("h1-{s}-{start}"), mutations)
                    .await
                    .unwrap();
            }
            writer_engine
                .checkpoint(&principal, id, &w, 0)
                .await
                .unwrap();
        }

        let codec = Arc::new(EnvelopeCodec::new(keys));
        let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
            ObjectStoreBlob::new(obj_store).with_encryption(codec),
        )));
        let workspace_limit = 1024 * 1024_u64;
        let engine = Arc::new(
            Engine::with_limits(
                metadata,
                reader_blobs.clone(),
                EngineLimits {
                    operations: 4,
                    cpu_tasks: 4,
                    background_operations: 1,
                },
            )
            .unwrap()
            .with_vector_only_checkpoints(true)
            .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
            .with_hierarchical_ivf(hier_opts)
            .unwrap()
            .with_centroid_probes(4)
            .with_rabitq_compact_candidates(Some(16), true)
            .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16))
            .with_compact_workspace_budget(workspace_limit)
            .unwrap()
            .with_bounded_wave_overlap(true),
        );

        let (snaps, _) = select_sharded_query_snapshots(
            &engine,
            &principal,
            &record,
            ReadConsistency::Eventual {
                max_staleness_ms: 5_000,
            },
        )
        .await
        .unwrap();
        let targets: Vec<(IndexId, Snapshot)> = (0..total_probed)
            .map(|i| {
                let idx = i % shard_count;
                (shards[idx].clone(), snaps[idx].clone())
            })
            .collect();

        // Gate shard 0 on first entry; remaining 199 targets must complete incrementally
        // within the tight workspace without accumulating unpruned WaveShardResults.
        *reader_blobs.range_gate_shard.lock().unwrap() = Some(shards[0].index.clone());
        let gate_entered = reader_blobs.range_gate_entered.notified();
        tokio::pin!(gate_entered);
        gate_entered.as_mut().enable();

        let query_vec = vec![0.0_f32; dim];
        let unresolved_filter = Filter::And {
            filters: vec![
                Filter::Eq {
                    field: "tag".into(),
                    value: serde_json::json!("keep"),
                },
                Filter::NumericEq {
                    field: "n".into(),
                    value: serde_json::Number::from(10),
                },
            ],
        };
        let eng_probe = Arc::clone(&engine);
        let qv_probe = query_vec.clone();
        let probe_task = tokio::spawn(async move {
            let mut deferred = Vec::new();
            let budget = new_request_hedge_budget(
                &eng_probe,
                ReadConsistency::Eventual {
                    max_staleness_ms: 5_000,
                },
            );
            let out = probe_vector_snapshots(
                &eng_probe,
                targets,
                &qv_probe,
                top_k,
                Some(&unresolved_filter),
                ReadConsistency::Eventual {
                    max_staleness_ms: 5_000,
                },
                vector_read_deadline(),
                &mut deferred,
                &budget,
            )
            .await;
            (out, deferred)
        });

        tokio::time::timeout(Duration::from_secs(5), gate_entered)
            .await
            .expect("shard 0 must enter gate");

        let mut peak_reserved = 0usize;
        let wait_start = tokio::time::Instant::now();
        while reader_blobs.stage_a_totals().0 < total_probed {
            peak_reserved = peak_reserved.max(engine.compact_workspace_budget().reserved_bytes());
            assert!(
                wait_start.elapsed() < Duration::from_secs(10),
                "remaining shards must make progress while shard 0 is gated; stage_a={:?}",
                reader_blobs.stage_a_totals()
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        // Wait briefly for in-flight non-gated shards to finish folding while shard 0 stays gated.
        let fold_start = tokio::time::Instant::now();
        while engine.compact_workspace_budget().reserved_bytes() > 256 * 1024 {
            if fold_start.elapsed() > Duration::from_secs(2) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let retained_while_gated = engine.compact_workspace_budget().reserved_bytes();
        assert!(
            retained_while_gated <= (workspace_limit as usize),
            "retained workspace {retained_while_gated} exceeded budget {workspace_limit}"
        );
        assert!(
            peak_reserved <= (workspace_limit as usize),
            "peak workspace {peak_reserved} exceeded budget {workspace_limit}"
        );

        reader_blobs.release_and_clear_range_gate();
        let (probe_res, deferred) = tokio::time::timeout(Duration::from_secs(5), probe_task)
            .await
            .expect("probe completes after gate release")
            .unwrap();
        let outcome = probe_res.expect("bounded scheduler must succeed under tight workspace");
        assert_eq!(outcome.payloads.len(), top_k);
        assert_eq!(outcome.payloads[0].search_hit().key, "s0-doc-0000");
        drop(outcome);
        drop(deferred);
        assert_eq!(engine.compact_workspace_budget().reserved_bytes(), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn m1_mid_query_pressure_spike_throttles_replenishment() {
        let obj_store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
        let engine = Arc::new(
            Engine::with_limits(
                Arc::new(MemoryMetadata::new()),
                Arc::new(ObjectStoreBlob::new(obj_store)),
                EngineLimits {
                    operations: 8,
                    cpu_tasks: 8,
                    background_operations: 2,
                },
            )
            .unwrap()
            .with_bounded_wave_overlap(true),
        );
        let plan = GlobalRerankPlan::new(&engine, 24, 3, false);
        let mut payloads = Vec::new();
        let mut deferred = Vec::new();
        let mut scanned = 0u64;
        let mut raw_hits = 0usize;

        let shard0_entered = Arc::new(Notify::new());
        let shard0_release = Arc::new(Notify::new());
        let batch2_entered = Arc::new(Notify::new());
        let batch2_release = Arc::new(Notify::new());
        let active_count = Arc::new(AtomicUsize::new(0));
        let started_count = Arc::new(AtomicUsize::new(0));
        let max_inflight_after_spike = Arc::new(AtomicUsize::new(0));
        let spike_injected = Arc::new(std::sync::atomic::AtomicBool::new(false));

        let s0_ent = shard0_entered.clone();
        let s0_rel = shard0_release.clone();
        let b2_ent = batch2_entered.clone();
        let b2_rel = batch2_release.clone();
        let act_ref = active_count.clone();
        let start_ref = started_count.clone();
        let max_after_ref = max_inflight_after_spike.clone();
        let spike_ref = spike_injected.clone();

        let targets: Vec<usize> = (0..24).collect();
        let eng_run = Arc::clone(&engine);
        let runner = tokio::spawn(async move {
            run_coordinated_waves(
                &eng_run,
                targets,
                &plan,
                false,
                false,
                &mut payloads,
                &mut deferred,
                &mut scanned,
                &mut raw_hits,
                None,
                3,
                0,
                move |_, item, _| {
                    let s0_ent = s0_ent.clone();
                    let s0_rel = s0_rel.clone();
                    let b2_ent = b2_ent.clone();
                    let b2_rel = b2_rel.clone();
                    let act = act_ref.clone();
                    let started = start_ref.clone();
                    let max_after = max_after_ref.clone();
                    let spike = spike_ref.clone();
                    async move {
                        started.fetch_add(1, Ordering::SeqCst);
                        let cur = act.fetch_add(1, Ordering::SeqCst) + 1;
                        if spike.load(Ordering::SeqCst) {
                            max_after.fetch_max(cur, Ordering::SeqCst);
                        }
                        if item == 0 {
                            let rel = s0_rel.notified();
                            tokio::pin!(rel);
                            rel.as_mut().enable();
                            s0_ent.notify_one();
                            rel.await;
                        } else if (8..15).contains(&item) {
                            let rel = b2_rel.notified();
                            tokio::pin!(rel);
                            rel.as_mut().enable();
                            b2_ent.notify_waiters();
                            rel.await;
                        }
                        act.fetch_sub(1, Ordering::SeqCst);
                        let id = IndexId {
                            tenant: "t".into(),
                            index: format!("s{item}"),
                        };
                        Ok((
                            id,
                            EngineVectorOutcome::HitsOnly(crate::engine::SearchResult {
                                cursor: 0,
                                hits: Vec::new(),
                            }),
                            None,
                            0,
                            Duration::from_millis(1),
                        ))
                    }
                    .boxed()
                },
            )
            .await
        });

        // Wait for shard 0 and overlap shards (8..15) to be concurrently active.
        let s0_wait = shard0_entered.notified();
        tokio::pin!(s0_wait);
        s0_wait.as_mut().enable();
        tokio::time::timeout(Duration::from_secs(2), s0_wait)
            .await
            .unwrap();

        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        while active_count.load(Ordering::SeqCst) < 5 {
            assert!(tokio::time::Instant::now() < deadline);
            tokio::time::sleep(Duration::from_millis(2)).await;
        }

        // Inject mid-query pressure spike: hold 6/8 operation permits and record queue delay.
        let held_ops: Vec<_> = (0..6).map(|_| engine.admit_operation().unwrap()).collect();
        engine.record_permit_wait(Duration::from_millis(50));
        spike_injected.store(true, Ordering::SeqCst);

        // Release overlap batch (8..15): under pressure (admitted width <= 2), scheduler must
        // let active shards drain and throttle replenishment rather than launching up to 8.
        batch2_release.notify_waiters();
        tokio::time::sleep(Duration::from_millis(40)).await;

        assert!(
            active_count.load(Ordering::SeqCst) <= 2,
            "active shards must drain to throttled width <= 2, got {}",
            active_count.load(Ordering::SeqCst)
        );
        assert!(
            started_count.load(Ordering::SeqCst) < 24,
            "replenishment must throttle instead of draining remaining targets under pressure"
        );

        // Clear pressure spike and release shard 0: all remaining targets complete.
        drop(held_ops);
        let _ = engine.admit_operation().unwrap();
        shard0_release.notify_waiters();
        tokio::time::timeout(Duration::from_secs(2), runner)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(started_count.load(Ordering::SeqCst), 24);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn m2_large_worker_pool_propagates_error_immediately_while_worker_zero_gated() {
        struct DropFlag(Arc<std::sync::atomic::AtomicBool>);
        impl Drop for DropFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }

        let obj_store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
        let engine = Arc::new(
            Engine::with_limits(
                Arc::new(MemoryMetadata::new()),
                Arc::new(ObjectStoreBlob::new(obj_store)),
                EngineLimits {
                    operations: 32,
                    cpu_tasks: 32,
                    background_operations: 2,
                },
            )
            .unwrap(),
        );

        // 1. run_work_stealing_fanout with 32+ workers: worker 0 gated forever, worker 31 errors.
        let fanout_dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let fanout_dropped_clone = fanout_dropped.clone();
        let fanout_targets: Vec<usize> = (0..36).collect();
        let fanout_res = tokio::time::timeout(
            Duration::from_secs(2),
            run_work_stealing_fanout(&engine, fanout_targets, 32, move |idx, _| {
                let dropped = fanout_dropped_clone.clone();
                async move {
                    if idx == 0 {
                        let _guard = DropFlag(dropped);
                        futures::future::pending::<()>().await;
                    } else if idx == 31 {
                        return Err(Error::Dependency("worker 31 immediate failure".into()));
                    }
                    Ok((
                        IndexId {
                            tenant: "t".into(),
                            index: format!("s{idx}"),
                        },
                        EngineVectorOutcome::HitsOnly(crate::engine::SearchResult {
                            cursor: 0,
                            hits: Vec::new(),
                        }),
                        None,
                        0,
                        Duration::from_millis(1),
                    ))
                }
                .boxed()
            }),
        )
        .await
        .expect("work-stealing fanout must propagate worker 31 error without waiting on worker 0");
        assert!(matches!(fanout_res, Err(Error::Dependency(_))));
        assert!(
            fanout_dropped.load(Ordering::SeqCst),
            "gated worker 0 future must be dropped promptly on error"
        );

        // 2. run_coordinated_waves with 32+ workers: shard 0 gated forever, shard 31 errors.
        let coord_dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let coord_dropped_clone = coord_dropped.clone();
        let plan = GlobalRerankPlan::new(&engine, 36, 3, false);
        let mut payloads = Vec::new();
        let mut deferred = Vec::new();
        let mut scanned = 0u64;
        let mut raw_hits = 0usize;
        let coord_targets: Vec<usize> = (0..36).collect();
        let coord_res = tokio::time::timeout(
            Duration::from_secs(2),
            run_coordinated_waves(
                &engine,
                coord_targets,
                &plan,
                false,
                false,
                &mut payloads,
                &mut deferred,
                &mut scanned,
                &mut raw_hits,
                None,
                3,
                0,
                move |_, item, _| {
                    let dropped = coord_dropped_clone.clone();
                    async move {
                        if item == 0 {
                            let _guard = DropFlag(dropped);
                            futures::future::pending::<()>().await;
                        } else if item == 31 {
                            return Err(Error::Dependency("shard 31 immediate failure".into()));
                        }
                        Ok((
                            IndexId {
                                tenant: "t".into(),
                                index: format!("s{item}"),
                            },
                            EngineVectorOutcome::HitsOnly(crate::engine::SearchResult {
                                cursor: 0,
                                hits: Vec::new(),
                            }),
                            None,
                            0,
                            Duration::from_millis(1),
                        ))
                    }
                    .boxed()
                },
            ),
        )
        .await
        .expect("coordinated waves must propagate shard 31 error without waiting on shard 0");
        assert!(matches!(coord_res, Err(Error::Dependency(_))));
        assert!(
            coord_dropped.load(Ordering::SeqCst),
            "gated shard 0 future must be dropped promptly on error"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn h2_hedged_shared_cutoff_with_three_plus_shards_matches_unhedged_tie_keys() {
        use crate::api::wave_policy::{StragglerHedgeConfig, StragglerHedgePolicy};
        use crate::catalog::Catalog;

        let shard_count = 6usize;
        let top_k = 4usize;
        let metadata = Arc::new(MemoryMetadata::new());
        let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
        let obj_store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
        let keys = Arc::new(
            LocalKeyManager::new(
                "tenant-h2-cutoff-ties".into(),
                "kek-h2".into(),
                SecretKey::new([9; 32]),
            )
            .unwrap(),
        );
        let write_codec = Arc::new(EnvelopeCodec::new(keys.clone()));
        let blobs = Arc::new(ObjectStoreBlob::new(obj_store.clone()).with_encryption(write_codec));
        let principal = Principal::local("tenant-h2-cutoff-ties".into()).unwrap();
        catalog
            .create_bucket(principal.tenant(), "bucket")
            .await
            .unwrap();

        let dim = 16usize;
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: dim,
            metric: Metric::Euclidean,
        };
        let hier_opts = s3v_index::HierarchicalTrainingOptions {
            target_posting_bytes: 256 * 1024,
            l0_clusters: 1,
            l1_per_l0: 1,
            samples_per_centroid: 16,
            colocated_max_bytes: None,
            seed: 7,
            ..Default::default()
        };
        let writer_engine = Engine::with_limits(
            metadata.clone(),
            blobs,
            EngineLimits {
                operations: 8,
                cpu_tasks: 6,
                background_operations: 2,
            },
        )
        .unwrap()
        .with_vector_only_checkpoints(true)
        .with_hierarchical_ivf(hier_opts)
        .unwrap()
        .with_rabitq_compact_candidates(Some(16), true)
        .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16));

        let record = catalog
            .create_sharded_index(
                principal.tenant(),
                "bucket",
                "h2-idx",
                &schema,
                Vec::new(),
                shard_count,
            )
            .await
            .unwrap();
        let shards = record.effective_shards().to_vec();
        let total_docs = s3v_index::MIN_RECORDS.max(128);
        for (s, id) in shards.iter().enumerate() {
            let w = writer_engine
                .claim_writer(&principal, id, "w-h2")
                .await
                .unwrap();
            for start in (0..total_docs).step_by(32) {
                let mutations: Vec<Mutation> = (start..(start + 32).min(total_docs))
                    .map(|row| {
                        let mut vector = vec![0.0_f32; dim];
                        // Equal-distance tie across all 6 shards for row == 0.
                        vector[0] = if row == 0 {
                            0.50
                        } else if row == 1 {
                            0.25 + 0.05 * (s as f32)
                        } else {
                            (row + 10) as f32
                        };
                        Mutation::Upsert {
                            document: Document {
                                key: format!("s{s}-doc-{row:04}"),
                                vector,
                                text: None,
                                metadata: BTreeMap::new(),
                            },
                        }
                    })
                    .collect();
                writer_engine
                    .apply(&principal, id, &w, &format!("h2-{s}-{start}"), mutations)
                    .await
                    .unwrap();
            }
            writer_engine
                .checkpoint(&principal, id, &w, 0)
                .await
                .unwrap();
        }

        let codec = Arc::new(EnvelopeCodec::new(keys));
        let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
            ObjectStoreBlob::new(obj_store).with_encryption(codec),
        )));
        let limits = EngineLimits {
            operations: 3,
            cpu_tasks: 6,
            background_operations: 2,
        };
        let policy = Arc::new(
            StragglerHedgePolicy::new(StragglerHedgeConfig {
                enabled: true,
                min_hedge_delay: Duration::from_millis(10),
                max_hedge_delay: Duration::from_millis(20),
                ewma_multiplier_bps: 20_000,
                ewma_half_life_ms: 2_000,
                max_hedges_per_request: 1,
                max_global_inflight_hedges: 4,
                max_queue_delay: Duration::from_millis(5),
                min_headroom_pct: 50,
            })
            .with_test_allowed_shard(shards[0].index.clone()),
        );
        let build_engine = |with_policy: bool| {
            let mut eng = Engine::with_limits(metadata.clone(), reader_blobs.clone(), limits)
                .unwrap()
                .with_vector_only_checkpoints(true)
                .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
                .with_hierarchical_ivf(hier_opts)
                .unwrap()
                .with_centroid_probes(4)
                .with_rabitq_compact_candidates(Some(4), true)
                .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16));
            if with_policy {
                eng = eng.with_straggler_hedge_policy(Arc::clone(&policy));
            }
            Arc::new(eng)
        };

        let eventual = ReadConsistency::Eventual {
            max_staleness_ms: 5_000,
        };
        let unhedged_engine = build_engine(false);
        let (snapshots, _) =
            select_sharded_query_snapshots(&unhedged_engine, &principal, &record, eventual)
                .await
                .unwrap();
        let targets: Vec<(IndexId, Snapshot)> = shards.iter().cloned().zip(snapshots).collect();
        let query_vec = vec![0.0_f32; dim];

        let mut base_deferred = Vec::new();
        let base_budget = new_request_hedge_budget(&unhedged_engine, eventual);
        let baseline = probe_vector_snapshots(
            &unhedged_engine,
            targets.clone(),
            &query_vec,
            top_k,
            None,
            eventual,
            vector_read_deadline(),
            &mut base_deferred,
            &base_budget,
        )
        .await
        .unwrap();
        let baseline_keys: Vec<String> = baseline
            .payloads
            .iter()
            .map(|p| p.search_hit().key.clone())
            .collect();

        // Gate BOTH primary and duplicate attempts on shard 0 after candidate submission
        // (Stage A rerank range read happens after GlobalRerankCoordinator::submit_and_wait).
        let hedged_engine = build_engine(true);
        reader_blobs.range_gate_remaining.store(2, Ordering::SeqCst);
        reader_blobs
            .range_gate_entered_count
            .store(0, Ordering::SeqCst);
        *reader_blobs.range_gate_shard.lock().unwrap() = Some(shards[0].index.clone());

        let eng_run = Arc::clone(&hedged_engine);
        let qv_run = query_vec.clone();
        let hedged_task = tokio::spawn(async move {
            let mut def = Vec::new();
            let budget = new_request_hedge_budget(&eng_run, eventual);
            probe_vector_snapshots(
                &eng_run,
                targets,
                &qv_run,
                top_k,
                None,
                eventual,
                vector_read_deadline(),
                &mut def,
                &budget,
            )
            .await
        });

        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while reader_blobs.range_gate_entered_count.load(Ordering::SeqCst) < 2 {
            assert!(
                tokio::time::Instant::now() < deadline,
                "both primary and speculative duplicate must enter Stage A gate after submit"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        reader_blobs.release_and_clear_range_gate();

        let hedged = tokio::time::timeout(Duration::from_secs(5), hedged_task)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let hedged_keys: Vec<String> = hedged
            .payloads
            .iter()
            .map(|p| p.search_hit().key.clone())
            .collect();
        assert_eq!(hedged_keys, baseline_keys);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn m8_request_hedge_budget_bounds_total_hedges_across_initial_and_expansion_waves() {
        use crate::api::wave_policy::{StragglerHedgeConfig, StragglerHedgePolicy};
        use crate::catalog::Catalog;

        let shard_count = 6usize;
        let top_k = 3usize;
        let metadata = Arc::new(MemoryMetadata::new());
        let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
        let obj_store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
        let keys = Arc::new(
            LocalKeyManager::new(
                "tenant-m8-budget".into(),
                "kek-m8".into(),
                SecretKey::new([9; 32]),
            )
            .unwrap(),
        );
        let write_codec = Arc::new(EnvelopeCodec::new(keys.clone()));
        let blobs = Arc::new(ObjectStoreBlob::new(obj_store.clone()).with_encryption(write_codec));
        let principal = Principal::local("tenant-m8-budget".into()).unwrap();
        catalog
            .create_bucket(principal.tenant(), "bucket")
            .await
            .unwrap();

        let dim = 16usize;
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: dim,
            metric: Metric::Euclidean,
        };
        let hier_opts = s3v_index::HierarchicalTrainingOptions {
            target_posting_bytes: 256 * 1024,
            l0_clusters: 1,
            l1_per_l0: 1,
            samples_per_centroid: 16,
            colocated_max_bytes: None,
            seed: 7,
            ..Default::default()
        };
        let writer_engine = Engine::with_limits(
            metadata.clone(),
            blobs,
            EngineLimits {
                operations: 8,
                cpu_tasks: 6,
                background_operations: 2,
            },
        )
        .unwrap()
        .with_vector_only_checkpoints(true)
        .with_hierarchical_ivf(hier_opts)
        .unwrap()
        .with_rabitq_compact_candidates(Some(16), true)
        .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16));

        let record = catalog
            .create_sharded_index(
                principal.tenant(),
                "bucket",
                "m8-idx",
                &schema,
                Vec::new(),
                shard_count,
            )
            .await
            .unwrap();
        let shards = record.effective_shards().to_vec();
        let total_docs = s3v_index::MIN_RECORDS.max(128);
        for (s, id) in shards.iter().enumerate() {
            let w = writer_engine
                .claim_writer(&principal, id, "w-m8")
                .await
                .unwrap();
            for start in (0..total_docs).step_by(32) {
                let mutations: Vec<Mutation> = (start..(start + 32).min(total_docs))
                    .map(|row| {
                        let mut vector = vec![0.0_f32; dim];
                        vector[0] = (row + 1) as f32;
                        // Give shard 0 a single match (< top_k=3) so it is not pruned
                        // before Stage A while still triggering filtered expansion.
                        let group_val = if s >= 2 || (s == 0 && row == 0) { 1 } else { 0 };
                        Mutation::Upsert {
                            document: Document {
                                key: format!("s{s}-doc-{row:04}"),
                                vector,
                                text: None,
                                metadata: BTreeMap::from([(
                                    "group".into(),
                                    serde_json::json!(group_val),
                                )]),
                            },
                        }
                    })
                    .collect();
                writer_engine
                    .apply(&principal, id, &w, &format!("m8-{s}-{start}"), mutations)
                    .await
                    .unwrap();
            }
            writer_engine
                .checkpoint(&principal, id, &w, 0)
                .await
                .unwrap();
        }

        let codec = Arc::new(EnvelopeCodec::new(keys));
        let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
            ObjectStoreBlob::new(obj_store).with_encryption(codec),
        )));
        let policy = Arc::new(StragglerHedgePolicy::new(StragglerHedgeConfig {
            enabled: true,
            min_hedge_delay: Duration::from_millis(10),
            max_hedge_delay: Duration::from_millis(15),
            ewma_multiplier_bps: 20_000,
            ewma_half_life_ms: 2_000,
            max_hedges_per_request: 1,
            max_global_inflight_hedges: 4,
            max_queue_delay: Duration::from_millis(5),
            min_headroom_pct: 50,
        }));
        policy
            .set_test_allowed_shards(Some(vec![shards[0].index.clone(), shards[2].index.clone()]));
        let engine = Arc::new(
            Engine::with_limits(
                metadata,
                reader_blobs.clone(),
                EngineLimits {
                    operations: 8,
                    cpu_tasks: 6,
                    background_operations: 2,
                },
            )
            .unwrap()
            .with_vector_only_checkpoints(true)
            .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
            .with_hierarchical_ivf(hier_opts)
            .unwrap()
            .with_centroid_probes(4)
            .with_rabitq_compact_candidates(Some(16), true)
            .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16))
            .with_straggler_hedge_policy(Arc::clone(&policy)),
        );
        let api = Arc::new(
            Api::new(
                engine.clone(),
                catalog,
                ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "m8-reader".into(),
                },
            )
            .unwrap(),
        );

        let eventual = ReadConsistency::Eventual {
            max_staleness_ms: 5_000,
        };
        let (initial_snaps, snapshot_age_ms) = select_sharded_query_snapshots_for(
            &engine,
            &principal,
            &record,
            eventual,
            Some(&[0, 1]),
        )
        .await
        .unwrap();

        // Gate both primary and duplicate on shard 0 so neither exits Stage A before
        // shard 2 is armed for the expansion wave, deterministically eliminating any race.
        reader_blobs.range_gate_remaining.store(2, Ordering::SeqCst);
        reader_blobs
            .range_gate_entered_count
            .store(0, Ordering::SeqCst);
        *reader_blobs.range_gate_shard.lock().unwrap() = Some(shards[0].index.clone());

        let req = NativeQueryRequest {
            namespace: NamespaceRef {
                namespace: "bucket".into(),
                index: "m8-idx".into(),
            },
            mode: NativeQueryMode::Vector,
            vector: Some(vec![0.0_f32; dim]),
            text_query: None,
            top_k,
            filter: Some(Filter::NumericEq {
                field: "group".into(),
                value: serde_json::Number::from(1),
            }),
            fusion: FusionStrategy::default(),
            include_vector: false,
            include_metadata: false,
            include_text: false,
        };

        let api_run = Arc::clone(&api);
        let principal_run = principal.clone();
        let rec_run = record.clone();
        let query_task = tokio::spawn(async move {
            execute_native_vector_query_sharded_with_eligibility(
                &api_run,
                &principal_run,
                &rec_run,
                Some(vec![0, 1]),
                initial_snaps,
                eventual,
                snapshot_age_ms,
                None,
                req,
                Vec::new(),
                0,
            )
            .await
        });

        // Wait until BOTH primary and duplicate attempts on shard 0 have entered the gate,
        // then arm shard 2 before releasing shard 0 so the expansion gate is guaranteed armed.
        let wait_launch = tokio::time::Instant::now();
        while reader_blobs.range_gate_entered_count.load(Ordering::SeqCst) < 2 {
            assert!(
                wait_launch.elapsed() < Duration::from_secs(5),
                "timed out waiting for primary + duplicate shard 0 attempts"
            );
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        reader_blobs.range_gate_remaining.store(1, Ordering::SeqCst);
        *reader_blobs.range_gate_shard.lock().unwrap() = Some(shards[2].index.clone());
        reader_blobs.release_range_gate();

        // Wait for expansion wave to gate shard 2; confirm budget=1 prevents a 2nd hedge.
        let gate2_deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while reader_blobs.range_gate_entered_count.load(Ordering::SeqCst) < 3 {
            let remaining = gate2_deadline.saturating_duration_since(tokio::time::Instant::now());
            assert!(
                !remaining.is_zero(),
                "timed out waiting for expansion wave shard 2 gate"
            );
            let gate_entered2 = reader_blobs.range_gate_entered.notified();
            tokio::pin!(gate_entered2);
            gate_entered2.as_mut().enable();
            if reader_blobs.range_gate_entered_count.load(Ordering::SeqCst) >= 3 {
                break;
            }
            tokio::time::timeout(remaining, gate_entered2)
                .await
                .unwrap();
        }
        let m8_deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            let prom_mid = String::from_utf8(engine.metrics().encode_for_test().unwrap()).unwrap();
            if stage_event_count(&prom_mid, "hedge_budget_exhausted") >= 1 {
                assert_eq!(stage_event_count(&prom_mid, "hedge_launched"), 1);
                break;
            }
            assert!(
                tokio::time::Instant::now() < m8_deadline,
                "timed out waiting for expansion-wave hedge_budget_exhausted >= 1: {prom_mid}"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        reader_blobs.release_and_clear_range_gate();

        let (resp, _, probed) = tokio::time::timeout(Duration::from_secs(5), query_task)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(resp.hits.len(), top_k);
        assert!(probed.len() > 2, "must have expanded past initial shards");
        let prom_final = String::from_utf8(engine.metrics().encode_for_test().unwrap()).unwrap();
        assert_eq!(
            stage_event_count(&prom_final, "hedge_launched"),
            1,
            "max_hedges_per_request=1 must bound total hedges across initial + expansion probes"
        );
        assert!(
            stage_event_count(&prom_final, "hedge_budget_exhausted") >= 1,
            "expected expansion-wave hedge_budget_exhausted >= 1: {prom_final}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn m9_failed_duplicate_preserves_successful_primary_without_counting_hedge_win() {
        use crate::api::wave_policy::{StragglerHedgeConfig, StragglerHedgePolicy};
        use crate::catalog::Catalog;

        let shard_count = 4usize;
        let top_k = 3usize;
        let fixture =
            setup_cold_encrypted_sharded_fixture("tenant-m9-dup-fail", shard_count, 24).await;
        let mut query_vec = vec![0.0_f32; fixture.schema.dimension];
        query_vec[0] = 0.01;

        let codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
        let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
            ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(codec),
        )));
        let limits = EngineLimits {
            operations: 8,
            cpu_tasks: 8,
            background_operations: 2,
        };
        let hier_opts = s3v_index::HierarchicalTrainingOptions {
            target_posting_bytes: 256 * 1024,
            l0_clusters: 1,
            l1_per_l0: 1,
            samples_per_centroid: 16,
            colocated_max_bytes: None,
            seed: 7,
            ..Default::default()
        };
        let policy = Arc::new(
            StragglerHedgePolicy::new(StragglerHedgeConfig {
                enabled: true,
                min_hedge_delay: Duration::from_millis(10),
                max_hedge_delay: Duration::from_millis(20),
                ewma_multiplier_bps: 20_000,
                ewma_half_life_ms: 2_000,
                max_hedges_per_request: 1,
                max_global_inflight_hedges: 4,
                max_queue_delay: Duration::from_millis(5),
                min_headroom_pct: 50,
            })
            .with_test_allowed_shard(fixture.shards[0].index.clone()),
        );
        let build_engine = |with_policy: bool| {
            let mut eng =
                Engine::with_limits(fixture.metadata.clone(), reader_blobs.clone(), limits)
                    .unwrap()
                    .with_vector_only_checkpoints(true)
                    .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
                    .with_hierarchical_ivf(hier_opts)
                    .unwrap()
                    .with_centroid_probes(4)
                    .with_rabitq_compact_candidates(Some(24), true)
                    .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16));
            if with_policy {
                eng = eng.with_straggler_hedge_policy(Arc::clone(&policy));
            }
            Arc::new(eng)
        };
        let base_engine = build_engine(false);
        let engine = build_engine(true);

        let record = fixture
            .catalog
            .get_index(fixture.principal.tenant(), "bucket", "idx")
            .await
            .unwrap();
        let eventual = ReadConsistency::Eventual {
            max_staleness_ms: 5_000,
        };
        let (snapshots, _) =
            select_sharded_query_snapshots(&base_engine, &fixture.principal, &record, eventual)
                .await
                .unwrap();
        let targets: Vec<(IndexId, Snapshot)> = record
            .effective_shards()
            .iter()
            .cloned()
            .zip(snapshots)
            .collect();

        // Ungated baseline keys.
        let mut base_def = Vec::new();
        let base_budget = new_request_hedge_budget(&base_engine, eventual);
        let baseline = probe_vector_snapshots(
            &base_engine,
            targets.clone(),
            &query_vec,
            top_k,
            None,
            eventual,
            vector_read_deadline(),
            &mut base_def,
            &base_budget,
        )
        .await
        .unwrap();
        let baseline_keys: Vec<String> = baseline
            .payloads
            .iter()
            .map(|p| p.search_hit().key.clone())
            .collect();

        // Gate only primary shard 0 and inject failure only on the speculative duplicate,
        // making attempt routing and failure order independent of task scheduling.
        reader_blobs
            .range_gate_primary_only
            .store(true, Ordering::SeqCst);
        reader_blobs
            .range_fail_duplicate_only
            .store(true, Ordering::SeqCst);
        *reader_blobs.range_gate_shard.lock().unwrap() = Some(fixture.shards[0].index.clone());
        *reader_blobs.range_fail_shard.lock().unwrap() = Some(fixture.shards[0].index.clone());
        let gate_entered = reader_blobs.range_gate_entered.notified();
        let fail_entered = reader_blobs.range_fail_entered.notified();
        tokio::pin!(gate_entered);
        tokio::pin!(fail_entered);
        gate_entered.as_mut().enable();
        fail_entered.as_mut().enable();

        let eng_run = Arc::clone(&engine);
        let qv_run = query_vec.clone();
        let targets_run = targets.clone();
        let query_task = tokio::spawn(async move {
            let mut def = Vec::new();
            let budget = new_request_hedge_budget(&eng_run, eventual);
            probe_vector_snapshots(
                &eng_run,
                targets_run,
                &qv_run,
                top_k,
                None,
                eventual,
                vector_read_deadline(),
                &mut def,
                &budget,
            )
            .await
        });

        tokio::time::timeout(Duration::from_secs(5), gate_entered)
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), fail_entered)
            .await
            .expect("duplicate attempt must hit injected immediate failure");
        tokio::time::timeout(Duration::from_secs(5), policy.wait_global_inflight_zero())
            .await
            .expect("select loop must process duplicate failure and release hedge slot");
        reader_blobs.release_and_clear_range_gate();

        let res = tokio::time::timeout(Duration::from_secs(5), query_task)
            .await
            .unwrap()
            .unwrap()
            .expect("failed duplicate must fall back to primary and succeed");
        let res_keys: Vec<String> = res
            .payloads
            .iter()
            .map(|p| p.search_hit().key.clone())
            .collect();
        assert_eq!(res_keys, baseline_keys);

        let prom = String::from_utf8(engine.metrics().encode_for_test().unwrap()).unwrap();
        assert_eq!(stage_event_count(&prom, "hedge_launched"), 1);
        assert_eq!(stage_event_count(&prom, "hedge_won"), 0);
    }

    struct NativeHttpHedgeZeroClock;

    impl crate::admission::AdmissionClock for NativeHttpHedgeZeroClock {
        fn now(&self) -> Duration {
            Duration::ZERO
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn native_http_query_route_executes_straggler_hedge_and_reconciles_extra_work() {
        use crate::admission::{AdmissionConfig, LocalAdmission};
        use crate::api::auth::{BearerCredential, SigV4Verifier};
        use crate::api::{Api, ApiConfig, NativeApi, native_http};
        use crate::config::server::{ConfigResolver, ServerConfig};
        use crate::policy::{
            AllocationLease, BudgetClass, EffectivePolicy, Limits, TenantStatus, TierRef,
        };
        use axum::{
            body::{Body, to_bytes},
            http::Request,
        };
        use tower::ServiceExt;

        let shard_count = 4usize;
        let fixture = setup_cold_encrypted_sharded_fixture_named(
            "tenant-http-hedge",
            "http-ns",
            NativeApi::DEFAULT_INDEX_NAME,
            shard_count,
            24,
        )
        .await;

        let codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
        let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
            ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(codec),
        )));
        let limits = EngineLimits {
            operations: 16,
            cpu_tasks: 16,
            background_operations: 2,
        };
        let hier_opts = s3v_index::HierarchicalTrainingOptions {
            target_posting_bytes: 256 * 1024,
            l0_clusters: 1,
            l1_per_l0: 1,
            samples_per_centroid: 16,
            colocated_max_bytes: None,
            seed: 7,
            ..Default::default()
        };
        let server_cfg = ServerConfig::from_json_str(
            r#"{
                    "indexing": {
                        "straggler_hedge": {
                            "enabled": true,
                            "min_hedge_delay_ms": 15,
                            "max_hedge_delay_ms": 30,
                            "ewma_multiplier_bps": 20000,
                            "ewma_half_life_ms": 2000,
                            "max_hedges_per_request": 1,
                            "max_global_inflight_hedges": 4,
                            "max_queue_delay_ms": 5,
                            "min_headroom_pct": 50
                        }
                    }
                }"#,
        )
        .expect("valid server config with straggler_hedge");
        let empty_env = std::collections::BTreeMap::<String, String>::new();
        let hedge_cfg = ConfigResolver::new(Some(&server_cfg), &empty_env)
            .resolve_straggler_hedge_config()
            .expect("resolved straggler hedge config");
        let hedged_engine = Arc::new(
            Engine::with_limits(fixture.metadata.clone(), reader_blobs.clone(), limits)
                .unwrap()
                .with_vector_only_checkpoints(true)
                .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
                .with_hierarchical_ivf(hier_opts)
                .unwrap()
                .with_centroid_probes(4)
                .with_rabitq_compact_candidates(Some(24), true)
                .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16))
                .with_straggler_hedge_config(hedge_cfg),
        );
        hedged_engine
            .straggler_hedge_policy()
            .unwrap()
            .set_test_allowed_shards(Some(vec![fixture.shards[0].index.clone()]));
        reader_blobs
            .range_gate_primary_only
            .store(true, Ordering::SeqCst);

        let proc_id = uuid::Uuid::new_v4().to_string();
        let admission = Arc::new(
            LocalAdmission::new(
                AdmissionConfig {
                    cell: "hedge_http_cell".into(),
                    process: proc_id.clone(),
                    tenants: vec![fixture.principal.tenant().to_owned()],
                    tenant_foreground_concurrency: 4,
                    tenant_maintenance_concurrency: 1,
                    refresh_concurrency: 2,
                    clock_uncertainty: Duration::from_secs(1),
                },
                Arc::new(NativeHttpHedgeZeroClock),
            )
            .unwrap(),
        );
        let attempt = admission
            .begin_refresh(fixture.principal.tenant(), BudgetClass::Query)
            .unwrap();
        let mut pol_limits = Limits::development();
        pol_limits.max_concurrency = 4;
        pol_limits.budgets[BudgetClass::Query.index()].burst = 100;
        pol_limits.budgets[BudgetClass::Query.index()].max_grant_units = 100;
        admission
            .install(
                &attempt,
                AllocationLease {
                    allocation_id: attempt.allocation_id().into(),
                    tenant: fixture.principal.tenant().to_owned(),
                    cell: "hedge_http_cell".into(),
                    process: proc_id,
                    budget: BudgetClass::Query,
                    epoch: 1,
                    policy_revision: 1,
                    issued_at_ms: 60_000,
                    expires_at_ms: 90_000,
                    window: 1,
                    units: 100,
                    concurrency: 4,
                    policy: EffectivePolicy {
                        tenant: fixture.principal.tenant().to_owned(),
                        revision: 1,
                        tier: TierRef {
                            tenant: None,
                            id: "pro".into(),
                            version: 1,
                        },
                        status: TenantStatus::Active,
                        limits: pol_limits,
                        revoked_access_keys: vec![],
                        effective_by_ms: 30_000,
                    },
                },
            )
            .unwrap();

        let api = Arc::new(
            Api::new(
                hedged_engine.clone(),
                fixture.catalog.clone(),
                ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "native-http-hedge".into(),
                },
            )
            .unwrap()
            .with_admission(admission.clone()),
        );
        let tok_secret = "s3s_live_httphedge_secretvalue0001".to_string();
        let verifier = Arc::new(
            SigV4Verifier::for_directory("us-east-1".into())
                .unwrap()
                .with_bearer_credentials(vec![BearerCredential::new(
                    "httphedge".into(),
                    tok_secret.clone(),
                    fixture.principal.tenant().to_owned(),
                )])
                .unwrap(),
        );
        let router = native_http::router(api.clone(), verifier);

        let mut query_vec = vec![0.0_f32; fixture.schema.dimension];
        query_vec[0] = 0.01;
        let body_json = serde_json::json!({
            "mode": "vector",
            "vector": query_vec,
            "top_k": 3,
            "consistency": "eventual",
            "max_staleness_ms": 5000
        });
        *reader_blobs.range_gate_shard.lock().unwrap() = Some(fixture.shards[0].index.clone());

        let req = Request::builder()
            .method("POST")
            .uri("/v1/namespaces/http-ns/query")
            .header("authorization", format!("Bearer {tok_secret}"))
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(&body_json).unwrap()))
            .unwrap();
        let resp = tokio::time::timeout(Duration::from_secs(5), router.oneshot(req))
            .await
            .expect("native HTTP query with hedged straggler must complete before gate opens")
            .unwrap();
        reader_blobs.release_and_clear_range_gate();

        assert_eq!(resp.status(), 200);
        let resp_bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let resp_json: serde_json::Value = serde_json::from_slice(&resp_bytes).unwrap();
        let hits = resp_json["hits"].as_array().expect("hits array");
        assert_eq!(hits.len(), 3);
        assert!(
            hits.iter().any(|h| h["key"] == "s0-doc-0000"),
            "expected hedged shard 0 nearest hit s0-doc-0000 in HTTP results: {resp_json}"
        );

        // Base vector query costs 1 unit + 1 duplicate hedge attempt = 2 units total (98 remaining).
        assert_eq!(
            admission
                .remaining_units(fixture.principal.tenant(), BudgetClass::Query)
                .unwrap(),
            Some(98)
        );
        assert_eq!(admission.snapshot().unwrap().active_requests, 0);

        let prom = String::from_utf8(api.metrics().encode_for_test().unwrap()).unwrap();
        assert_eq!(stage_event_count(&prom, "hedge_launched"), 1);
        assert_eq!(stage_event_count(&prom, "hedge_won"), 1);
        assert!(prom.contains(r#"s3search_admission_reconcile_total{outcome="overrun"} 1"#));
    }

    #[test]
    fn h1_current_thread_scheduler_makes_progress_when_stage_a_done_and_stage_b_gated() {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("current_thread runtime");
            let res = rt.block_on(async {
                let obj_store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
                let engine = Arc::new(
                    Engine::with_limits(
                        Arc::new(MemoryMetadata::new()),
                        Arc::new(ObjectStoreBlob::new(obj_store)),
                        EngineLimits {
                            operations: 4,
                            cpu_tasks: 4,
                            background_operations: 2,
                        },
                    )
                    .unwrap()
                    .with_bounded_wave_overlap(true),
                );
                let plan = GlobalRerankPlan::new(&engine, 8, 3, false);
                let targets: Vec<usize> = (0..8).collect();
                let stage_a_done = Arc::new(AtomicUsize::new(0));
                let stage_b_entered = Arc::new(AtomicUsize::new(0));
                let stage_b_release = Arc::new(tokio::sync::Notify::new());
                let stage_b_notify = Arc::new(tokio::sync::Notify::new());
                let completed_shards = Arc::new(AtomicUsize::new(0));

                let entered_check = Arc::clone(&stage_b_entered);
                let notify_check = Arc::clone(&stage_b_notify);
                let release_handle = Arc::clone(&stage_b_release);
                let releaser = tokio::spawn(async move {
                    while entered_check.load(Ordering::SeqCst) < 4 {
                        notify_check.notified().await;
                    }
                    // Yield once on current_thread so run_coordinated_waves must reach
                    // active_futs.next().await without spinning on wait_quorum_or_done().
                    tokio::task::yield_now().await;
                    release_handle.notify_waiters();
                });

                let mut payloads = Vec::new();
                let mut deferred = Vec::new();
                let mut scanned = 0u64;
                let mut raw_hits = 0usize;
                let sa_ref = &stage_a_done;
                let sb_entered_ref = &stage_b_entered;
                let sb_notify_ref = &stage_b_notify;
                let sb_release_ref = &stage_b_release;
                let done_ref = &completed_shards;

                run_coordinated_waves(
                    &engine,
                    targets,
                    &plan,
                    false,
                    false,
                    &mut payloads,
                    &mut deferred,
                    &mut scanned,
                    &mut raw_hits,
                    None,
                    3,
                    0,
                    |slot, item, coord| {
                        async move {
                            // Complete Stage A coordinator submission/exit so pending_count == 0
                            // for the first wave before entering the Stage B gate.
                            s3v_query::snapshot::with_global_rerank_shard(
                                Arc::clone(&coord),
                                slot,
                                async {},
                            )
                            .await;
                            sa_ref.fetch_add(1, Ordering::SeqCst);
                            if item < 4 {
                                let released = sb_release_ref.notified();
                                tokio::pin!(released);
                                released.as_mut().enable();
                                sb_entered_ref.fetch_add(1, Ordering::SeqCst);
                                sb_notify_ref.notify_one();
                                released.await;
                            }
                            done_ref.fetch_add(1, Ordering::SeqCst);
                            Ok((
                                IndexId {
                                    tenant: "t".into(),
                                    index: format!("s{item}"),
                                },
                                EngineVectorOutcome::HitsOnly(crate::engine::SearchResult {
                                    cursor: 0,
                                    hits: Vec::new(),
                                }),
                                None,
                                0,
                                Duration::from_millis(1),
                            ))
                        }
                        .boxed()
                    },
                )
                .await?;
                releaser.await.expect("releaser joins");
                assert_eq!(stage_a_done.load(Ordering::SeqCst), 8);
                assert_eq!(completed_shards.load(Ordering::SeqCst), 8);
                Ok::<_, Error>(())
            });
            let _ = tx.send(res);
        });
        rx.recv_timeout(Duration::from_secs(5))
            .expect("current_thread scheduler must yield and complete without spinning")
            .expect("coordinated waves succeed");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn h2_multi_shard_losing_primary_never_contaminates_shared_cutoff() {
        let obj_store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
        let engine = Arc::new(
            Engine::with_limits(
                Arc::new(MemoryMetadata::new()),
                Arc::new(ObjectStoreBlob::new(obj_store)),
                EngineLimits {
                    operations: 8,
                    cpu_tasks: 8,
                    background_operations: 2,
                },
            )
            .unwrap(),
        );
        let plan = GlobalRerankPlan::new(&engine, 6, 2, false).with_isolated_wave_cutoff(true);
        let shared = plan.shared_cutoff().expect("shared cutoff enabled");
        let coord = plan.coordinator(3, false);
        assert_eq!(coord.expected_shards(), 3);

        let s0 = IndexId {
            tenant: "t".into(),
            index: "s0".into(),
        };
        let s1 = IndexId {
            tenant: "t".into(),
            index: "s1".into(),
        };
        let s2 = IndexId {
            tenant: "t".into(),
            index: "s2".into(),
        };
        coord.set_slot_shard_id(0, &s0);
        coord.set_slot_shard_id(1, &s1);
        coord.set_slot_shard_id(2, &s2);

        // Multi-shard coordinator finalizes all 3 primary slots; slot 0 has distance 0.05 (seq 111)
        // which would displace all worse entries if primary contaminated shared_cutoff.
        let (ok0, ok1, ok2) = tokio::join!(
            coord.submit_test_candidate(0, 0.05, 111, true),
            coord.submit_test_candidate(1, 0.25, 333, true),
            coord.submit_test_candidate(2, 0.35, 444, true),
        );
        assert!(ok0 && ok1 && ok2);
        assert!(
            shared.snapshot_entries_for_test().is_empty(),
            "coordinator finalization alone must not mutate shared_cutoff"
        );

        // Slot 0 stalls in Stage B and loses to a hedge duplicate returning (0.15, seq=222);
        // slots 1 & 2 win as primaries.
        let dup_iso = shared.snapshot_isolated();
        let dup_coord = plan.coordinator_with_cutoff(1, false, Some(Arc::clone(&dup_iso)));
        dup_coord.set_slot_shard_id(0, &s0);
        assert!(dup_coord.submit_test_candidate(0, 0.15, 222, true).await);

        publish_duplicate_cutoff(Some(shared), Some(&dup_iso));
        publish_primary_cutoff(Some(shared), Some(&(1usize, Arc::clone(&coord))));
        publish_primary_cutoff(Some(shared), Some(&(2usize, Arc::clone(&coord))));

        let entries = shared.snapshot_entries_for_test();
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0].1, 222);
        assert!((entries[0].0 - 0.15).abs() < 1e-12);
        assert_eq!(entries[1].1, 333);
        assert!((entries[1].0 - 0.25).abs() < 1e-12);
        assert_eq!(entries[2].1, 444);
        assert!((entries[2].0 - 0.35).abs() < 1e-12);
        assert!(
            entries.iter().all(|(_, seq, _)| *seq != 111),
            "losing primary candidate seq=111 must never appear in shared_cutoff: {entries:?}"
        );

        // A failed primary slot in another multi-shard coordinator also leaves shared_cutoff clean.
        let coord_next = plan.coordinator(2, false);
        let s3 = IndexId {
            tenant: "t".into(),
            index: "s3".into(),
        };
        let s4 = IndexId {
            tenant: "t".into(),
            index: "s4".into(),
        };
        coord_next.set_slot_shard_id(0, &s3);
        coord_next.set_slot_shard_id(1, &s4);
        let (next0, next1) = tokio::join!(
            coord_next.submit_test_candidate(0, 0.01, 555, true),
            coord_next.submit_test_candidate(1, 0.50, 666, true),
        );
        assert!(next0 && next1);
        // Slot 0 errors in Stage B before winning -> neither slot 0 nor failed data enters shared.
        assert_eq!(shared.snapshot_entries_for_test(), entries);
    }

    #[tokio::test]
    async fn split_two_shard_width_one_probe_preserves_siblings_and_seeds_followup() {
        use crate::catalog::Catalog;

        let metadata = Arc::new(MemoryMetadata::default());
        let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
        let mem = Arc::new(InMemory::new());
        let blobs = Arc::new(ObjectStoreBlob::new(mem));
        let principal = Principal::local("tenant-split-cutoff".to_owned()).unwrap();
        let hier_opts = s3v_index::HierarchicalTrainingOptions {
            target_posting_bytes: 256 * 1024,
            l0_clusters: 1,
            l1_per_l0: 1,
            samples_per_centroid: 16,
            colocated_max_bytes: None,
            seed: 11,
            ..Default::default()
        };
        let writer_engine = Arc::new(
            Engine::new(metadata.clone(), blobs.clone())
                .with_hierarchical_ivf(hier_opts)
                .unwrap()
                .with_rabitq_compact_candidates(Some(4), true)
                .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16)),
        );
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 64,
            metric: Metric::Euclidean,
        };
        catalog
            .create_bucket(principal.tenant(), "bucket")
            .await
            .unwrap();
        let record = catalog
            .create_sharded_index(principal.tenant(), "bucket", "idx", &schema, Vec::new(), 2)
            .await
            .unwrap();
        let shards = record.effective_shards().to_vec();
        let total_docs = s3v_index::MIN_RECORDS.max(256);
        for (s, id) in shards.iter().enumerate() {
            let w = writer_engine
                .claim_writer(&principal, id, "w-split")
                .await
                .unwrap();
            for start in (0..total_docs).step_by(16) {
                let mutations: Vec<Mutation> = (start..(start + 16).min(total_docs))
                    .map(|row| {
                        let mut vector = vec![0.0_f32; schema.dimension];
                        // Shard 0 sits close to origin; shard 1 sits far away (> 50.0).
                        vector[0] = if s == 0 {
                            0.01 * (row as f32 + 1.0)
                        } else {
                            50.0 + row as f32
                        };
                        Mutation::Upsert {
                            document: Document {
                                key: format!("s{s}-doc-{row:04}"),
                                vector,
                                text: None,
                                metadata: BTreeMap::from([("row".into(), serde_json::json!(row))]),
                            },
                        }
                    })
                    .collect();
                writer_engine
                    .apply(&principal, id, &w, &format!("split-{s}-{start}"), mutations)
                    .await
                    .unwrap();
            }
            writer_engine
                .checkpoint(&principal, id, &w, 0)
                .await
                .unwrap();
        }

        // cpu_tasks=1 forces the 2-shard initial probe to execute as two width-1 coordinators.
        let reader_hier = s3v_index::HierarchicalTrainingOptions {
            target_posting_bytes: 256 * 1024,
            l0_clusters: 1,
            l1_per_l0: 1,
            samples_per_centroid: 16,
            colocated_max_bytes: None,
            seed: 11,
            ..Default::default()
        };
        let reader = Engine::with_limits(
            metadata,
            blobs,
            EngineLimits {
                operations: 8,
                cpu_tasks: 1,
                background_operations: 1,
            },
        )
        .unwrap()
        .with_vector_only_checkpoints(true)
        .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
        .with_hierarchical_ivf(reader_hier)
        .unwrap()
        .with_centroid_probes(4)
        .with_rabitq_compact_candidates(None, true)
        .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16))
        .with_global_approx_cutoff_enabled(true);
        let snap0 = reader
            .select_list_snapshot(&principal, &shards[0])
            .await
            .unwrap();
        let snap1 = reader
            .select_list_snapshot(&principal, &shards[1])
            .await
            .unwrap();
        let query_vec = vec![0.0_f32; schema.dimension];
        let filter = Filter::Gte {
            field: "row".into(),
            value: serde_json::Number::from(0),
        };
        let shared_cutoff = new_query_shared_cutoff(&reader, 1).expect("cutoff enabled");
        assert!(!shared_cutoff.is_seeded());

        let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
        let budget = std::sync::atomic::AtomicUsize::new(0);
        let mut deferred = Vec::new();
        let collector1 = Arc::new(s3v_query::snapshot::QueryExplainCollector::new());
        let _pass1 = s3v_query::snapshot::explain::scope(Arc::clone(&collector1), async {
            probe_vector_snapshots_with_owner(
                &reader,
                vec![
                    (shards[0].clone(), snap0.clone()),
                    (shards[1].clone(), snap1.clone()),
                ],
                &query_vec,
                1,
                Some(&filter),
                ReadConsistency::Strong,
                deadline,
                None,
                &mut deferred,
                &budget,
                Some(Arc::clone(&shared_cutoff)),
            )
            .await
        })
        .await
        .unwrap();
        assert!(
            shared_cutoff.is_seeded(),
            "initial 2-shard width-1 probe must seed shared_cutoff"
        );
        let reranked_pass1 = collector1.finish().observed.reranked_rows;
        assert!(
            reranked_pass1 > 128,
            "both width-1 coordinators in initial 2-shard probe must rerank without pruning against shard 0 (got {reranked_pass1})"
        );

        // Follow-up 1-shard probe of far shard 1 reuses the seeded cutoff and prunes it.
        let mut deferred2 = Vec::new();
        let collector2 = Arc::new(s3v_query::snapshot::QueryExplainCollector::new());
        let pass2 = s3v_query::snapshot::explain::scope(Arc::clone(&collector2), async {
            probe_vector_snapshots_with_owner(
                &reader,
                vec![(shards[1].clone(), snap1)],
                &query_vec,
                1,
                Some(&filter),
                ReadConsistency::Strong,
                deadline,
                None,
                &mut deferred2,
                &budget,
                Some(Arc::clone(&shared_cutoff)),
            )
            .await
        })
        .await
        .unwrap();
        assert!(
            pass2.payloads.is_empty(),
            "follow-up probe of far shard 1 must be pruned against seeded shared_cutoff, got {} hits",
            pass2.payloads.len()
        );
        assert_eq!(
            collector2.finish().observed.reranked_rows,
            0,
            "follow-up probe of far shard 1 must be pruned before reranking"
        );
        assert_eq!(
            pass2.effective_raw_hits, 1,
            "pruned follow-up shard must still report proven saturation count"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn native_http_query_batch_route_enforces_batch_wide_hedge_budget_and_reconciles() {
        use crate::admission::{AdmissionConfig, LocalAdmission};
        use crate::api::auth::{BearerCredential, SigV4Verifier};
        use crate::api::{Api, ApiConfig, NativeApi, native_http};
        use crate::config::server::{ConfigResolver, ServerConfig};
        use crate::policy::{
            AllocationLease, BudgetClass, EffectivePolicy, Limits, TenantStatus, TierRef,
        };
        use axum::{
            body::{Body, to_bytes},
            http::Request,
        };
        use tower::ServiceExt;

        let shard_count = 4usize;
        let fixture = setup_cold_encrypted_sharded_fixture_named(
            "tenant-http-batch-hedge",
            "http-batch-ns",
            NativeApi::DEFAULT_INDEX_NAME,
            shard_count,
            24,
        )
        .await;

        let codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
        let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
            ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(codec),
        )));
        let limits = EngineLimits {
            operations: 16,
            cpu_tasks: 16,
            background_operations: 2,
        };
        let hier_opts = s3v_index::HierarchicalTrainingOptions {
            target_posting_bytes: 256 * 1024,
            l0_clusters: 1,
            l1_per_l0: 1,
            samples_per_centroid: 16,
            colocated_max_bytes: None,
            seed: 7,
            ..Default::default()
        };
        let server_cfg = ServerConfig::from_json_str(
            r#"{
                    "indexing": {
                        "straggler_hedge": {
                            "enabled": true,
                            "min_hedge_delay_ms": 200,
                            "max_hedge_delay_ms": 250,
                            "ewma_multiplier_bps": 20000,
                            "ewma_half_life_ms": 2000,
                            "max_hedges_per_request": 1,
                            "max_global_inflight_hedges": 4,
                            "max_queue_delay_ms": 5,
                            "min_headroom_pct": 50
                        }
                    }
                }"#,
        )
        .expect("valid server config with straggler_hedge");
        let empty_env = std::collections::BTreeMap::<String, String>::new();
        let hedge_cfg = ConfigResolver::new(Some(&server_cfg), &empty_env)
            .resolve_straggler_hedge_config()
            .expect("resolved straggler hedge config");
        let hedged_engine = Arc::new(
            Engine::with_limits(fixture.metadata.clone(), reader_blobs.clone(), limits)
                .unwrap()
                .with_vector_only_checkpoints(true)
                .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
                .with_hierarchical_ivf(hier_opts)
                .unwrap()
                .with_centroid_probes(4)
                .with_rabitq_compact_candidates(Some(24), true)
                .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16))
                .with_straggler_hedge_config(hedge_cfg),
        );
        hedged_engine
            .straggler_hedge_policy()
            .unwrap()
            .set_test_allowed_shards(Some(vec![fixture.shards[0].index.clone()]));
        reader_blobs
            .range_gate_primary_only
            .store(true, Ordering::SeqCst);

        let proc_id = uuid::Uuid::new_v4().to_string();
        let admission = Arc::new(
            LocalAdmission::new(
                AdmissionConfig {
                    cell: "hedge_batch_cell".into(),
                    process: proc_id.clone(),
                    tenants: vec![fixture.principal.tenant().to_owned()],
                    tenant_foreground_concurrency: 4,
                    tenant_maintenance_concurrency: 1,
                    refresh_concurrency: 2,
                    clock_uncertainty: Duration::from_secs(1),
                },
                Arc::new(NativeHttpHedgeZeroClock),
            )
            .unwrap(),
        );
        let attempt = admission
            .begin_refresh(fixture.principal.tenant(), BudgetClass::Query)
            .unwrap();
        let mut pol_limits = Limits::development();
        pol_limits.max_concurrency = 4;
        pol_limits.budgets[BudgetClass::Query.index()].burst = 100;
        pol_limits.budgets[BudgetClass::Query.index()].max_grant_units = 100;
        admission
            .install(
                &attempt,
                AllocationLease {
                    allocation_id: attempt.allocation_id().into(),
                    tenant: fixture.principal.tenant().to_owned(),
                    cell: "hedge_batch_cell".into(),
                    process: proc_id,
                    budget: BudgetClass::Query,
                    epoch: 1,
                    policy_revision: 1,
                    issued_at_ms: 60_000,
                    expires_at_ms: 90_000,
                    window: 1,
                    units: 100,
                    concurrency: 4,
                    policy: EffectivePolicy {
                        tenant: fixture.principal.tenant().to_owned(),
                        revision: 1,
                        tier: TierRef {
                            tenant: None,
                            id: "pro".into(),
                            version: 1,
                        },
                        status: TenantStatus::Active,
                        limits: pol_limits,
                        revoked_access_keys: vec![],
                        effective_by_ms: 30_000,
                    },
                },
            )
            .unwrap();

        let api = Arc::new(
            Api::new(
                hedged_engine.clone(),
                fixture.catalog.clone(),
                ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "native-http-batch-hedge".into(),
                },
            )
            .unwrap()
            .with_admission(admission.clone()),
        );
        let tok_secret = "s3s_live_httpbatchhedge_secret01".to_string();
        let verifier = Arc::new(
            SigV4Verifier::for_directory("us-east-1".into())
                .unwrap()
                .with_bearer_credentials(vec![BearerCredential::new(
                    "httpbatchhedge".into(),
                    tok_secret.clone(),
                    fixture.principal.tenant().to_owned(),
                )])
                .unwrap(),
        );
        let router = native_http::router(api.clone(), verifier);

        let mut query_vec = vec![0.0_f32; fixture.schema.dimension];
        query_vec[0] = 0.01;
        let body_json = serde_json::json!({
            "consistency": "eventual",
            "max_staleness_ms": 5000,
            "queries": [
                { "mode": "vector", "vector": query_vec, "top_k": 3 },
                { "mode": "vector", "vector": query_vec, "top_k": 3 },
                { "mode": "vector", "vector": query_vec, "top_k": 3 }
            ]
        });

        // Gate shard 0 primaries for all 3 batch items so only 1 item acquires the
        // batch-wide max_hedges_per_request=1 budget while the other 2 items wait.
        reader_blobs.range_gate_remaining.store(3, Ordering::SeqCst);
        reader_blobs
            .range_gate_entered_count
            .store(0, Ordering::SeqCst);
        *reader_blobs.range_gate_shard.lock().unwrap() = Some(fixture.shards[0].index.clone());

        let req = Request::builder()
            .method("POST")
            .uri("/v1/namespaces/http-batch-ns/queries")
            .header("authorization", format!("Bearer {tok_secret}"))
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(&body_json).unwrap()))
            .unwrap();
        let batch_task = tokio::spawn(async move { router.oneshot(req).await });

        let wait_deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while reader_blobs.range_gate_entered_count.load(Ordering::SeqCst) < 3 {
            assert!(
                tokio::time::Instant::now() < wait_deadline,
                "all 3 batch item primaries must enter shard 0 gate"
            );
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        // Wait deterministically until the single batch-wide hedge duplicate launches and wins,
        // AND both remaining gated items hit BudgetExhausted before releasing primaries.
        let hedge_deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            let prom_mid = String::from_utf8(api.metrics().encode_for_test().unwrap()).unwrap();
            if stage_event_count(&prom_mid, "hedge_won") >= 1
                && stage_event_count(&prom_mid, "hedge_budget_exhausted") >= 2
            {
                assert_eq!(stage_event_count(&prom_mid, "hedge_launched"), 1);
                break;
            }
            assert!(
                tokio::time::Instant::now() < hedge_deadline,
                "expected 1 batch-wide hedge win and 2 budget_exhausted observations: {prom_mid}"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(
            !batch_task.is_finished(),
            "batch must wait on remaining gated items once batch-wide hedge budget=1 is spent"
        );
        reader_blobs.release_and_clear_range_gate();

        let resp = tokio::time::timeout(Duration::from_secs(5), batch_task)
            .await
            .expect("HTTP batch query finishes once gated primaries release")
            .unwrap()
            .unwrap();
        assert_eq!(resp.status(), 200);
        let resp_bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let resp_json: serde_json::Value = serde_json::from_slice(&resp_bytes).unwrap();
        let results = resp_json["results"].as_array().expect("results array");
        assert_eq!(results.len(), 3);
        for item_res in results {
            let hits = item_res["hits"].as_array().expect("hits array");
            assert_eq!(hits.len(), 3);
            assert!(hits.iter().any(|h| h["key"] == "s0-doc-0000"));
        }

        // 3 base batch query units + 1 batch-wide duplicate hedge attempt = 4 units (96 remaining).
        assert_eq!(
            admission
                .remaining_units(fixture.principal.tenant(), BudgetClass::Query)
                .unwrap(),
            Some(96)
        );
        assert_eq!(admission.snapshot().unwrap().active_requests, 0);

        let prom = String::from_utf8(api.metrics().encode_for_test().unwrap()).unwrap();
        assert_eq!(stage_event_count(&prom, "hedge_launched"), 1);
        assert_eq!(stage_event_count(&prom, "hedge_won"), 1);
        assert_eq!(stage_event_count(&prom, "hedge_budget_exhausted"), 2);
        assert!(prom.contains(r#"s3search_admission_reconcile_total{outcome="overrun"} 1"#));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn native_query_batch_catalog_refresh_retry_shares_hedge_budget() {
        use crate::api::native::{
            NamespaceRef, NativeApi, NativeQueryBatchItem, NativeQueryMode, NativeQueryRequest,
        };
        use crate::catalog::Catalog;
        use crate::config::server::{ConfigResolver, ServerConfig};
        use crate::text::FusionStrategy;

        let fixture = setup_cold_encrypted_sharded_fixture_named(
            "tenant-hedge-retry",
            "retry-bkt",
            "idx",
            2,
            24,
        )
        .await;

        let hedge_json = r#"{
                "indexing": {
                    "straggler_hedge": {
                        "enabled": true,
                        "min_hedge_delay_ms": 15,
                        "max_hedge_delay_ms": 30,
                        "ewma_multiplier_bps": 20000,
                        "ewma_half_life_ms": 2000,
                        "max_hedges_per_request": 1,
                        "max_global_inflight_hedges": 4,
                        "max_queue_delay_ms": 5,
                        "min_headroom_pct": 50
                    }
                }
            }"#;
        let cfg = ServerConfig::from_json_str(hedge_json).unwrap();
        let empty_env = std::collections::BTreeMap::<String, String>::new();
        let hedge_cfg = ConfigResolver::new(Some(&cfg), &empty_env)
            .resolve_straggler_hedge_config()
            .unwrap();

        let reader_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
        let reader_blobs = Arc::new(CountingReadStore::new(Arc::new(
            ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(reader_codec),
        )));
        let hier_opts = s3v_index::HierarchicalTrainingOptions {
            target_posting_bytes: 256 * 1024,
            l0_clusters: 1,
            l1_per_l0: 1,
            samples_per_centroid: 16,
            colocated_max_bytes: None,
            seed: 7,
            ..Default::default()
        };
        let reader_engine = Arc::new(
            Engine::with_limits(
                fixture.metadata.clone(),
                reader_blobs.clone(),
                EngineLimits::default(),
            )
            .unwrap()
            .with_vector_only_checkpoints(true)
            .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
            .with_hierarchical_ivf(hier_opts)
            .unwrap()
            .with_centroid_probes(4)
            .with_rabitq_compact_candidates(Some(24), true)
            .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16))
            .with_straggler_hedge_config(hedge_cfg),
        );
        let reader_api = Arc::new(
            Api::new(
                reader_engine,
                fixture.catalog.clone(),
                ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "api-hedge-retry".into(),
                },
            )
            .unwrap(),
        );
        let native = Arc::new(NativeApi::new(reader_api.clone()));
        let ns_ref = NamespaceRef {
            namespace: "retry-bkt".into(),
            index: "idx".into(),
        };
        let mut query_vec = vec![0.0_f32; fixture.schema.dimension];
        query_vec[0] = 0.01;
        let base_req = NativeQueryRequest {
            namespace: ns_ref.clone(),
            mode: NativeQueryMode::Vector,
            vector: Some(query_vec.clone()),
            text_query: None,
            top_k: 3,
            filter: None,
            fusion: FusionStrategy::default(),
            include_vector: false,
            include_metadata: true,
            include_text: false,
        };

        // Warm read-index cache via a Lexical miss (`from_cache == true` on next batch query)
        // without polluting the vector/rerank cache on `old_shards`.
        let _warm = native
            .query(
                &fixture.principal,
                NativeQueryRequest {
                    namespace: ns_ref.clone(),
                    mode: NativeQueryMode::Lexical,
                    vector: None,
                    text_query: Some("warm-cache-miss-token".into()),
                    top_k: 1,
                    filter: None,
                    fusion: FusionStrategy::default(),
                    include_vector: false,
                    include_metadata: false,
                    include_text: false,
                },
            )
            .await
            .unwrap();
        let old_shards = fixture.shards.clone();

        // Gate `old_shards[0]` Stage A primary (`range_gate_shard`) so it spends the single
        // batch hedge (`hedge_launched == 1, hedge_won == 1`), while holding `old_shards[1]`
        // at its Stage B 8-byte offset read (`stage_b_gate_key`).
        reader_blobs
            .range_gate_primary_only
            .store(true, Ordering::SeqCst);
        reader_api
            .engine
            .straggler_hedge_policy()
            .unwrap()
            .set_test_allowed_shards(Some(vec![old_shards[0].index.clone()]));
        *reader_blobs.range_gate_shard.lock().unwrap() = Some(old_shards[0].index.clone());
        reader_blobs.range_gate_remaining.store(1, Ordering::SeqCst);
        *reader_blobs.stage_b_gate_key.lock().unwrap() = Some(old_shards[1].index.clone());
        let stage_b_hit = reader_blobs.stage_b_entered.notified();
        tokio::pin!(stage_b_hit);
        stage_b_hit.as_mut().enable();

        let native_clone = Arc::clone(&native);
        let principal = fixture.principal.clone();
        let item = NativeQueryBatchItem {
            request: base_req,
            text_fields: None,
            facets: Vec::new(),
        };
        let ns_clone = ns_ref.clone();
        let batch_task = tokio::spawn(async move {
            native_clone
                .query_batch(
                    &principal,
                    &ns_clone,
                    vec![item],
                    ReadConsistency::Eventual {
                        max_staleness_ms: 5_000,
                    },
                )
                .await
        });

        let hedge_deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            let prom_mid =
                String::from_utf8(reader_api.metrics().encode_for_test().unwrap()).unwrap();
            if stage_event_count(&prom_mid, "hedge_won") >= 1 {
                assert_eq!(stage_event_count(&prom_mid, "hedge_launched"), 1);
                break;
            }
            if batch_task.is_finished() {
                let outcome = batch_task.await.unwrap();
                panic!(
                    "batch_task finished unexpectedly before hedge won: outcome={outcome:?}\n{prom_mid}"
                );
            }
            assert!(
                tokio::time::Instant::now() < hedge_deadline,
                "expected attempt 1 hedge to launch and win: {prom_mid}"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        tokio::time::timeout(Duration::from_secs(5), stage_b_hit)
            .await
            .expect("old_shards[1] must enter Stage B gate");

        // While `old_shards[1]` is paused, replace `"retry-bkt"/"idx"` in the catalog and seed
        // + checkpoint `new_shards` so `refresh_read_index` resolves the new shards.
        fixture
            .catalog
            .delete_index(fixture.principal.tenant(), "retry-bkt", "idx")
            .await
            .unwrap();
        let new_record = fixture
            .catalog
            .create_sharded_index(
                fixture.principal.tenant(),
                "retry-bkt",
                "idx",
                &fixture.schema,
                Vec::new(),
                2,
            )
            .await
            .unwrap();
        let new_shards = new_record.effective_shards().to_vec();
        let writer_codec = Arc::new(EnvelopeCodec::new(fixture.keys.clone()));
        let writer_blobs = Arc::new(CountingReadStore::new(Arc::new(
            ObjectStoreBlob::new(fixture.obj_store.clone()).with_encryption(writer_codec),
        )));
        let writer_engine = Arc::new(
            Engine::new(fixture.metadata.clone(), writer_blobs)
                .with_hierarchical_ivf(hier_opts)
                .unwrap()
                .with_rabitq_compact_candidates(Some(24), true)
                .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16)),
        );
        let total_docs = s3v_index::MIN_RECORDS.max(256);
        for (s, id) in new_shards.iter().enumerate() {
            let w = writer_engine
                .claim_writer(&fixture.principal, id, "w-fresh")
                .await
                .unwrap();
            for start in (0..total_docs).step_by(16) {
                let mutations: Vec<Mutation> = (start..(start + 16).min(total_docs))
                    .map(|row| {
                        let mut vector = vec![0.0_f32; fixture.schema.dimension];
                        vector[0] = if row == 0 {
                            0.05 * (s as f32 + 1.0)
                        } else {
                            (row + 1) as f32
                        };
                        vector[1] = (row % 7) as f32;
                        Mutation::Upsert {
                            document: Document {
                                key: format!("fresh-s{s}-doc-{row:04}"),
                                vector,
                                text: None,
                                metadata: BTreeMap::from([(
                                    "pad".into(),
                                    serde_json::json!("p".repeat(320)),
                                )]),
                            },
                        }
                    })
                    .collect();
                writer_engine
                    .apply(
                        &fixture.principal,
                        id,
                        &w,
                        &format!("fresh-{s}-{start}"),
                        mutations,
                    )
                    .await
                    .unwrap();
            }
            writer_engine
                .checkpoint(&fixture.principal, id, &w, 0)
                .await
                .unwrap();
        }

        // Now arm `old_shards[1]` to fail with NotFound on its subsequent Stage B metadata read
        // (triggering `refresh_read_index`), and arm `new_shards[0]` slow gate for Attempt 2.
        reader_blobs.release_and_clear_range_gate();
        reader_api
            .engine
            .straggler_hedge_policy()
            .unwrap()
            .set_test_allowed_shards(Some(vec![new_shards[0].index.clone()]));
        *reader_blobs.range_not_found_shard.lock().unwrap() = Some(old_shards[1].index.clone());
        *reader_blobs.range_gate_shard.lock().unwrap() = Some(new_shards[0].index.clone());
        reader_blobs.range_gate_remaining.store(1, Ordering::SeqCst);
        reader_blobs.stage_b_release.notify_waiters();

        let retry_deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            let prom_retry =
                String::from_utf8(reader_api.metrics().encode_for_test().unwrap()).unwrap();
            if stage_event_count(&prom_retry, "hedge_budget_exhausted") >= 1 {
                assert_eq!(stage_event_count(&prom_retry, "hedge_launched"), 1);
                reader_blobs.release_and_clear_range_gate();
                break;
            }
            assert!(
                tokio::time::Instant::now() < retry_deadline,
                "expected catalog-refresh retry attempt 2 to hit hedge_budget_exhausted: {prom_retry}"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }

        let batch_res = tokio::time::timeout(Duration::from_secs(5), batch_task)
            .await
            .expect("catalog-refresh retry completes")
            .unwrap()
            .unwrap();
        assert_eq!(batch_res.results.len(), 1);
        assert!(
            batch_res.results[0]
                .hits
                .iter()
                .any(|h| h.key.starts_with("fresh-s")),
            "retry must return docs from refreshed index: {:?}",
            batch_res.results[0].hits
        );
        let prom_end = String::from_utf8(reader_api.metrics().encode_for_test().unwrap()).unwrap();
        assert_eq!(
            stage_event_count(&prom_end, "hedge_launched"),
            1,
            "catalog-refresh retry must share the same batch hedge budget (expected 1 launch total): {prom_end}"
        );
        assert_eq!(stage_event_count(&prom_end, "hedge_budget_exhausted"), 1);
    }

    #[tokio::test]
    async fn fenced_sharded_entrypoints_reload_authoritative_record_after_cache_eviction() {
        use crate::{
            api::ApiConfig,
            catalog::ObjectCatalog,
            metadata::object::ObjectMetadata,
            model::{Document, FORMAT_VERSION, IndexSchema, Metric},
            storage::ObjectStoreBlob,
        };
        use object_store::memory::InMemory;
        use s3v_catalog::Catalog;
        use s3v_format::ShardRouting;

        let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
        let metadata = Arc::new(ObjectMetadata::new(store.clone(), "h1-unit", None).unwrap());
        let catalog =
            Arc::new(ObjectCatalog::new(store.clone(), "h1-unit", None, metadata.clone()).unwrap());
        let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
        let engine = Arc::new(Engine::new(metadata, blobs));
        let api = Arc::new(
            Api::new(
                engine.clone(),
                catalog.clone(),
                ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "h1-test-writer".into(),
                },
            )
            .unwrap(),
        );
        let principal = Principal::local("tenant-h1-unit".into()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        catalog
            .create_bucket(principal.tenant(), "bkt")
            .await
            .unwrap();
        let v1 = catalog
            .create_sharded_index_with_virtual_partitions(
                principal.tenant(),
                "bkt",
                "idx",
                &schema,
                Vec::new(),
                4,
                32,
                ShardRouting::KeyHash,
            )
            .await
            .unwrap();
        let plan = v1
            .virtual_partition_map
            .as_ref()
            .unwrap()
            .plan_expand(8)
            .unwrap();
        let staged = catalog
            .prepare_index_rebalance(principal.tenant(), "bkt", "idx", 1, "h1-tok", &plan)
            .await
            .unwrap();
        let cutover = catalog
            .begin_index_rebalance_cutover(
                principal.tenant(),
                "bkt",
                "idx",
                1,
                "h1-tok",
                staged.pending.executor_epoch,
            )
            .await
            .unwrap();
        let v2 = catalog
            .commit_index_rebalance(
                principal.tenant(),
                "bkt",
                "idx",
                1,
                "h1-tok",
                cutover.executor_epoch,
            )
            .await
            .unwrap();

        // Evict both index_cache and fence.authoritative before calling fenced entrypoints with stale v1.
        api.invalidate_cached_index(principal.tenant(), "bkt", "idx");
        api.clear_rebalance_fence_key(principal.tenant(), "bkt", "idx");

        let moved_key = (0..500usize)
            .map(|i| format!("h1-key-{i:04}"))
            .find(|k| v1.shard_for_key(k) != v2.shard_for_key(k))
            .expect("expected key whose owner changed in 4 -> 8 expansion");
        let old_shard_idx = v1.shard_for_key(&moved_key);
        let new_shard_idx = v2.shard_for_key(&moved_key);
        let doc = Document {
            key: moved_key.clone(),
            vector: vec![1.0, 0.0, 0.0, 0.0],
            metadata: BTreeMap::new(),
            text: None,
        };

        write_mutations_sharded(
            &api,
            &principal,
            &v1,
            "h1-client-write-1",
            vec![Mutation::Upsert {
                document: doc.clone(),
            }],
            false,
            true,
        )
        .await
        .unwrap();

        let old_snap = engine
            .read(&principal, &v1.shard_ids[old_shard_idx])
            .await
            .unwrap();
        assert!(
            !old_snap.records.contains_key(&moved_key),
            "write with stale v1 snapshot after eviction must NOT land on old shard {old_shard_idx}"
        );
        let new_snap = engine
            .read(&principal, &v2.shard_ids[new_shard_idx])
            .await
            .unwrap();
        assert!(
            new_snap.records.contains_key(&moved_key),
            "write with stale v1 snapshot after eviction must reload v2 and land on new shard {new_shard_idx}"
        );

        // Repeat eviction and pass stale v1 to get_vectors_sharded.
        api.invalidate_cached_index(principal.tenant(), "bkt", "idx");
        api.clear_rebalance_fence_key(principal.tenant(), "bkt", "idx");
        let mut stage = VectorReadStage::default();
        let got = get_vectors_sharded(
            &api,
            &principal,
            &v1,
            std::slice::from_ref(&moved_key),
            &mut stage,
        )
        .await
        .unwrap();
        assert_eq!(got.get(&moved_key).map(|v| &v.document), Some(&doc));
    }

    #[test]
    fn m_01_logical_idempotency_receipt_enforces_attempt_and_size_bounds() {
        let mk_attempt = |version: u64, key_len: usize| LogicalIdempotencyAttempt {
            map_version: version,
            chunks: vec![LogicalIdempotencyChunk {
                shard_id: IndexId {
                    tenant: "t".into(),
                    index: "shard-0".into(),
                },
                write_id: format!("w-{version}"),
                digest: "00".repeat(32),
                keys: vec!["k".repeat(key_len)],
            }],
        };

        let at_limit = LogicalIdempotencyReceipt {
            digest: "11".repeat(32),
            completed: false,
            attempts: (1..=MAX_LOGICAL_IDEMPOTENCY_ATTEMPTS as u64)
                .map(|v| mk_attempt(v, 8))
                .collect(),
        };
        let encoded = encode_logical_receipt(&at_limit).expect("at-limit receipt encodes");
        let decoded = decode_logical_receipt(&encoded).expect("at-limit receipt decodes");
        assert_eq!(decoded.attempts.len(), MAX_LOGICAL_IDEMPOTENCY_ATTEMPTS);

        let too_many_attempts = LogicalIdempotencyReceipt {
            digest: "11".repeat(32),
            completed: false,
            attempts: (1..=(MAX_LOGICAL_IDEMPOTENCY_ATTEMPTS as u64 + 1))
                .map(|v| mk_attempt(v, 4))
                .collect(),
        };
        assert!(matches!(
            encode_logical_receipt(&too_many_attempts),
            Err(Error::Invalid(_))
        ));
        let too_many_raw = serde_json::to_vec(&too_many_attempts).unwrap();
        assert!(matches!(
            decode_logical_receipt(&too_many_raw),
            Err(Error::Corrupt(_))
        ));

        let oversized = LogicalIdempotencyReceipt {
            digest: "11".repeat(32),
            completed: false,
            attempts: vec![mk_attempt(1, MAX_LOGICAL_IDEMPOTENCY_RECEIPT_BYTES)],
        };
        assert!(matches!(
            encode_logical_receipt(&oversized),
            Err(Error::Invalid(_))
        ));
        let oversized_raw = vec![b'{'; MAX_LOGICAL_IDEMPOTENCY_RECEIPT_BYTES + 1];
        assert!(matches!(
            decode_logical_receipt(&oversized_raw),
            Err(Error::Corrupt(_))
        ));

        use std::io::Write;
        let mut bounded = BoundedVecWriter {
            buf: Vec::new(),
            max_bytes: 16,
        };
        bounded.write_all(b"0123456789abcdef").unwrap();
        let err = bounded.write_all(b"x").unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::WriteZero);
        assert_eq!(bounded.buf.len(), 16);
    }

    #[tokio::test]
    async fn m_02_write_fenced_engine_preserves_capacity_error_direct_and_queued() {
        use crate::{
            api::ApiConfig,
            catalog::ObjectCatalog,
            engine::EngineLimits,
            metadata::object::ObjectMetadata,
            model::{Document, FORMAT_VERSION, IndexSchema, Metric},
            storage::ObjectStoreBlob,
        };
        use object_store::memory::InMemory;
        use s3v_catalog::Catalog;
        use std::time::Duration;

        let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
        let metadata = Arc::new(ObjectMetadata::new(store.clone(), "m02-unit", None).unwrap());
        let catalog = Arc::new(
            ObjectCatalog::new(store.clone(), "m02-unit", None, metadata.clone()).unwrap(),
        );
        let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
        let engine = Arc::new(
            Engine::with_limits(
                metadata,
                blobs,
                EngineLimits {
                    operations: 1,
                    cpu_tasks: 1,
                    background_operations: 1,
                },
            )
            .unwrap(),
        );
        let principal = Principal::local("tenant-m02-unit".into()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        catalog
            .create_bucket(principal.tenant(), "bkt")
            .await
            .unwrap();
        let rec = catalog
            .create_index(principal.tenant(), "bkt", "idx", &schema)
            .await
            .unwrap();

        let doc = Document {
            key: "k-m02".into(),
            vector: vec![1.0, 0.0, 0.0, 0.0],
            metadata: BTreeMap::new(),
            text: None,
        };
        let make_cfg = || ApiConfig {
            region: "us-east-1".into(),
            account_id: "000000000000".into(),
            writer_owner: "m02-writer".into(),
        };
        let direct_api = Arc::new(Api::new(engine.clone(), catalog.clone(), make_cfg()).unwrap());
        let queued_api = Arc::new(
            Api::new(engine.clone(), catalog, make_cfg())
                .unwrap()
                .with_group_commit_queue(Duration::from_millis(1), 64 * 1024),
        );

        // Hold the sole Engine::operations permit so commit_mutations_inner returns Error::Capacity.
        let _permit = engine.admit().unwrap();
        let direct_err = direct_api
            .write_fenced_engine(
                &principal,
                &rec.id,
                "m02-direct",
                vec![Mutation::Upsert {
                    document: doc.clone(),
                }],
                Some(64),
                false,
                None,
                None,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(direct_err, Error::Capacity(_)),
            "direct write_fenced_engine must preserve Error::Capacity, got {direct_err:?}"
        );

        let queued_err = queued_api
            .write_fenced_engine(
                &principal,
                &rec.id,
                "m02-queued",
                vec![Mutation::Upsert { document: doc }],
                Some(64),
                false,
                None,
                None,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(queued_err, Error::Capacity(_)),
            "queued write_fenced_engine must preserve Error::Capacity, got {queued_err:?}"
        );
    }

    #[tokio::test]
    async fn m6_02_sharded_list_vectors_retained_page_capacity_returns_429_with_metrics_and_recovers()
     {
        use crate::{
            catalog::{Catalog, ObjectCatalog},
            metadata::object::ObjectMetadata,
        };
        use serde_json::json;

        let store = Arc::new(InMemory::new());
        let meta = Arc::new(ObjectMetadata::new(store.clone(), "m6-02", None).unwrap());
        let blobs = Arc::new(ObjectStoreBlob::new(store.clone()).with_conditional_blobs());
        let catalog = Arc::new(
            ObjectCatalog::new(store, "m6-02", None, meta.clone())
                .unwrap()
                .with_bucket_pool(vec!["p0".into(), "p1".into()]),
        );
        let engine = Arc::new(
            Engine::new(meta, blobs)
                .with_decoded_wal_batch_budget(64 * 1024)
                .unwrap(),
        );
        let api = Arc::new(
            Api::new(
                engine.clone(),
                catalog.clone(),
                ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "m602-writer".into(),
                },
            )
            .unwrap(),
        );
        let native = NativeApi::new(api.clone());
        let principal = Principal::local("tenant-m6-02".into()).unwrap();
        catalog
            .create_bucket(principal.tenant(), "bkt")
            .await
            .unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        let ns = crate::api::native::NamespaceRef {
            namespace: "bkt".into(),
            index: "idx".into(),
        };
        let sharded = native
            .create_namespace_with_virtual_partitions(
                &principal,
                &ns,
                &schema,
                vec!["blob".to_string()],
                2,
                16,
                s3v_format::ShardRouting::KeyHash,
            )
            .await
            .unwrap();

        // `document_charge` applies an 8x metadata multiplier: 1.3 KiB metadata ≈ 10.8 KiB charge.
        // 3 docs on shard 0 (~32.5 KiB retained) + 1 on shard 1 (~10.9 KiB) fit inside 64 KiB solo,
        // while holding shard 0's 3-doc page (~32.5 KiB) leaves ~31.5 KiB and rejects ListVectors (429).
        let shard0_keys: Vec<String> = (0..1000usize)
            .map(|i| format!("m602-k-{i:04}"))
            .filter(|k| sharded.shard_for_key(k) == 0)
            .take(3)
            .collect();
        let shard1_keys: Vec<String> = (0..1000usize)
            .map(|i| format!("m602-k-{i:04}"))
            .filter(|k| sharded.shard_for_key(k) == 1)
            .take(1)
            .collect();
        let large_pad = "x".repeat(1300);
        let mut vectors = Vec::new();
        for key in shard0_keys.iter().chain(shard1_keys.iter()) {
            vectors.push(json!({
                "key": key,
                "data": { "float32": [1.0, 0.0, 0.0, 0.0] },
                "metadata": { "blob": large_pad },
            }));
        }
        let put_body = serde_json::to_vec(&json!({
            "vectorBucketName": "bkt",
            "indexName": "idx",
            "vectors": vectors,
        }))
        .unwrap();
        let put_resp = api
            .dispatch_authenticated(&principal, "m602-seed", "PutVectors", &put_body, None)
            .await;
        assert_eq!(
            put_resp.status, 200,
            "seed PutVectors failed: {}",
            put_resp.body
        );

        // Hold shard 0's retained page (~32.5 KiB of the 64 KiB budget) alive across ListVectors.
        let cut = engine
            .select_list_snapshot(&principal, &sharded.shard_ids[0])
            .await
            .unwrap();
        let held_page = engine
            .read_vector_page(&principal, &sharded.shard_ids[0], &cut, "", 3)
            .await
            .unwrap();
        assert_eq!(held_page.len(), 3);

        let list_body = serde_json::to_vec(&json!({
            "vectorBucketName": "bkt",
            "indexName": "idx",
            "maxResults": 10,
            "returnMetadata": true,
        }))
        .unwrap();
        let rejected = api
            .dispatch_authenticated(&principal, "m602-list-1", "ListVectors", &list_body, None)
            .await;
        assert_eq!(
            rejected.status, 429,
            "sharded ListVectors under retained-page capacity exhaustion must return 429: status={} error={:?} body={}",
            rejected.status, rejected.error_code, rejected.body
        );
        assert_eq!(rejected.error_code, Some("TooManyRequestsException"));

        let metrics_text = engine.metrics().render_prometheus_text().unwrap();
        let metric_at_least_one = |prefix: &str| {
            metrics_text.lines().any(|line| {
                line.strip_prefix(prefix)
                    .and_then(|rest| rest.trim().parse::<f64>().ok())
                    .is_some_and(|val| val >= 1.0)
            })
        };
        assert!(
            metric_at_least_one(
                "s3search_operations_total{operation=\"read\",outcome=\"capacity\"}"
            ),
            "expected read capacity outcome metric >= 1: {metrics_text}"
        );
        assert!(
            metric_at_least_one(
                "s3search_decoded_wal_batch_reservations_total{outcome=\"rejected\"}"
            ),
            "expected rejected WAL batch reservation metric >= 1: {metrics_text}"
        );

        // Releasing the held page restores headroom so retrying ListVectors succeeds.
        drop(held_page);
        let retry = api
            .dispatch_authenticated(&principal, "m602-list-2", "ListVectors", &list_body, None)
            .await;
        assert_eq!(
            retry.status, 200,
            "ListVectors retry after releasing page must succeed: status={} body={}",
            retry.status, retry.body
        );
        let listed_keys: Vec<&str> = retry.body["vectors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v["key"].as_str().unwrap())
            .collect();
        assert_eq!(listed_keys.len(), 4);
    }

    #[test]
    fn wave_overlap_healthy_checks_workspace_and_hydration_thresholds() {
        use s3v_query::snapshot::ColdHydrationPressure;
        let base = crate::api::wave_policy::WavePressure {
            operation_headroom: 16,
            max_operations: 16,
            cpu_headroom: 16,
            cpu_tasks: 16,
            workspace_headroom_bytes: 1_000,
            workspace_limit_bytes: 1_000,
            pool_used_bytes: 0,
            pool_limit_bytes: 1_000,
            hydration: ColdHydrationPressure::default(),
            queue_delay: Duration::ZERO,
        };
        for (name, limit, headroom, expected) in [
            ("unbounded_workspace", 0usize, 0usize, true),
            ("below_25_pct", 1_000, 249, false),
            ("at_25_pct", 1_000, 250, true),
            ("between_25_and_50_pct", 1_000, 300, true),
            ("at_50_pct", 1_000, 500, true),
            ("full_headroom", 1_000, 1_000, true),
        ] {
            let mut pressure = base;
            pressure.workspace_limit_bytes = limit;
            pressure.workspace_headroom_bytes = headroom;
            assert_eq!(
                super::super::is_wave_overlap_healthy(pressure),
                expected,
                "workspace case={name}"
            );
        }
        for (name, hydration, expected) in [
            ("default_unbounded", ColdHydrationPressure::default(), true),
            (
                "healthy_hydration",
                ColdHydrationPressure {
                    leader_headroom: 2,
                    leader_limit: 8,
                    metadata_headroom: 2,
                    metadata_limit: 8,
                    non_metadata_bytes_used: 74,
                    non_metadata_bytes_limit: 100,
                    total_bytes_used: 74,
                    total_bytes_limit: 100,
                    active_waiters: 0,
                },
                true,
            ),
            (
                "active_waiter",
                ColdHydrationPressure {
                    leader_headroom: 8,
                    leader_limit: 8,
                    active_waiters: 1,
                    ..Default::default()
                },
                false,
            ),
            (
                "leader_below_25_pct",
                ColdHydrationPressure {
                    leader_headroom: 24,
                    leader_limit: 100,
                    ..Default::default()
                },
                false,
            ),
            (
                "metadata_below_25_pct",
                ColdHydrationPressure {
                    metadata_headroom: 24,
                    metadata_limit: 100,
                    ..Default::default()
                },
                false,
            ),
            (
                "non_metadata_bytes_at_75_pct",
                ColdHydrationPressure {
                    non_metadata_bytes_used: 75,
                    non_metadata_bytes_limit: 100,
                    ..Default::default()
                },
                false,
            ),
            (
                "total_bytes_at_75_pct",
                ColdHydrationPressure {
                    total_bytes_used: 75,
                    total_bytes_limit: 100,
                    ..Default::default()
                },
                false,
            ),
        ] {
            let mut pressure = base;
            pressure.hydration = hydration;
            assert_eq!(
                super::super::is_wave_overlap_healthy(pressure),
                expected,
                "hydration case={name}"
            );
        }
    }

    #[tokio::test]
    async fn filtered_expansion_planner_reuses_loaded_global_tree_without_cache_fetch() {
        use crate::{
            checkpoint::{
                GlobalReadTreeManifest, LoadedGlobalReadTree,
                global_read_tree::GLOBAL_READ_TREE_FORMAT_VERSION,
            },
            model::Metric,
        };

        let metadata = Arc::new(MemoryMetadata::default());
        let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        let catalog = Arc::new(crate::catalog::MemoryCatalog::new(metadata.clone()));
        let engine = Arc::new(Engine::new(metadata, blobs));
        let api = Api::new(
            engine,
            catalog,
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "tree-reuse-test".into(),
            },
        )
        .expect("api init");
        let shards: Vec<IndexId> = (0..4)
            .map(|i| IndexId {
                tenant: "t-reuse".into(),
                index: format!("s{i}"),
            })
            .collect();
        let record = IndexRecord {
            bucket: "bucket".into(),
            name: "logical".into(),
            id: shards[0].clone(),
            shard_ids: shards.clone(),
            shard_buckets: Vec::new(),
            shard_routing: Default::default(),
            virtual_partition_map: None,
            write_fence_epoch: 0,
            last_committed_rebalance: None,
            schema: IndexSchema {
                version: crate::model::FORMAT_VERSION,
                dimension: 4,
                metric: Metric::Cosine,
            },
            created_at_ms: 1,
            non_filterable_metadata_keys: Vec::new(),
            tags: BTreeMap::new(),
        };
        let centers = vec![
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0],
            vec![0.8, 0.6, 0.0, 0.0],
            vec![0.95, 0.31, 0.0, 0.0],
        ];
        let tree = LoadedGlobalReadTree {
            manifest: GlobalReadTreeManifest {
                format_version: GLOBAL_READ_TREE_FORMAT_VERSION,
                tenant: "t-reuse".into(),
                logical_index: "logical".into(),
                shard_count: 4,
                shard_ids: shards,
                l0_count: 4,
                l0_centers: Vec::new(),
                coarse_shard_routing: vec![vec![0], vec![1], vec![2], vec![3]],
                shard_manifest_digests: Vec::new(),
                shard_rep_counts: Vec::new(),
                shard_rep_objects: Vec::new(),
                partition_map_version: None,
                partition_map_digest: None,
                created_at_ms: 1,
            },
            l0_centers_f32: s3v_index::FlatCentersF32::from_f64_rows(&centers),
            l0_centers: centers,
        };
        let mut age_ms = 0u64;
        let planner = super::super::FilteredExpansionPlanner::new(
            &api,
            &record,
            Some(&tree),
            &[1.0, 0.0, 0.0, 0.0],
            &[0],
            None,
            None,
            ReadConsistency::Eventual {
                max_staleness_ms: 10_000,
            },
            &mut age_ms,
            1,
            0,
        )
        .await
        .expect("planner should succeed using pre-loaded tree");
        let ordered: Vec<usize> = planner.plan.remaining.iter().map(|&(idx, _)| idx).collect();
        assert_eq!(
            ordered,
            vec![3, 2, 1],
            "pre-loaded tree must order remaining shards closest-first without cache refetch"
        );
        assert!(
            api.global_tree_cache
                .read()
                .expect("global tree cache lock")
                .slot_version(&("t-reuse", "logical") as &dyn crate::api::GlobalTreeKeyRef)
                == 0,
            "passing Some(tree) must not trigger a cache fetch/insert"
        );
    }
}

#[tokio::test]
async fn explain_shard_ordinals_skips_wrap_when_disabled_and_maps_logical_ids_when_active() {
    let shards = vec![
        IndexId {
            tenant: "t-ord".into(),
            index: "s0".into(),
        },
        IndexId {
            tenant: "t-ord".into(),
            index: "s1".into(),
        },
        IndexId {
            tenant: "t-ord".into(),
            index: "s2".into(),
        },
    ];

    // Disabled path returns Either::Left without allocating/boxing a shard ordinal map.
    let disabled = with_explain_shard_ordinals(&shards, async { 7usize });
    assert!(matches!(disabled, futures::future::Either::Left(_)));
    assert_eq!(disabled.await, 7);

    // Active path preserves stable logical shard ordinals regardless of probe slot.
    let collector = Arc::new(s3v_query::snapshot::QueryExplainCollector::new());
    let (ord2, ord0, fallback) = s3v_query::snapshot::explain::scope(collector, async {
        with_explain_shard_ordinals(&shards, async {
            (
                explain_shard_ordinal(&shards[2], 0),
                explain_shard_ordinal(&shards[0], 9),
                explain_shard_ordinal(
                    &IndexId {
                        tenant: "t-ord".into(),
                        index: "unknown".into(),
                    },
                    5,
                ),
            )
        })
        .await
    })
    .await;
    assert_eq!((ord2, ord0, fallback), (2, 0, 5));
}

#[test]
fn pure_planner_initial_routes_and_rerank_budget_table() {
    use super::planner::{InitialRouteDecision, decide_initial_routes, finalize_tree_routes};

    struct RouteCase {
        name: &'static str,
        shard_count: usize,
        max_probes: usize,
        filtered: bool,
        eligible_count: Option<usize>,
        expected: InitialRouteDecision,
    }
    let route_cases = [
        RouteCase {
            name: "empty_eligible_short_circuits",
            shard_count: 16,
            max_probes: 4,
            filtered: true,
            eligible_count: Some(0),
            expected: InitialRouteDecision::ShortCircuitEmpty,
        },
        RouteCase {
            name: "filtered_pruned_fits_max_probes",
            shard_count: 16,
            max_probes: 4,
            filtered: true,
            eligible_count: Some(4),
            expected: InitialRouteDecision::DirectEligible,
        },
        RouteCase {
            name: "filtered_pruned_exceeds_max_probes_consults_tree",
            shard_count: 16,
            max_probes: 4,
            filtered: true,
            eligible_count: Some(5),
            expected: InitialRouteDecision::ConsultTree,
        },
        RouteCase {
            name: "filtered_unpruned_fits_all_shards",
            shard_count: 4,
            max_probes: 4,
            filtered: true,
            eligible_count: Some(4),
            expected: InitialRouteDecision::AllShards,
        },
        RouteCase {
            name: "unfiltered_small_cluster_probes_all",
            shard_count: 8,
            max_probes: 8,
            filtered: false,
            eligible_count: None,
            expected: InitialRouteDecision::AllShards,
        },
        RouteCase {
            name: "unfiltered_large_cluster_consults_tree",
            shard_count: 9,
            max_probes: 8,
            filtered: false,
            eligible_count: None,
            expected: InitialRouteDecision::ConsultTree,
        },
    ];
    for case in &route_cases {
        assert_eq!(
            decide_initial_routes(
                case.shard_count,
                case.max_probes,
                case.filtered,
                case.eligible_count,
            ),
            case.expected,
            "route case '{}' mismatch",
            case.name
        );
    }

    assert_eq!(finalize_tree_routes(4, false, vec![0, 1, 2, 3]), None);
    assert_eq!(finalize_tree_routes(4, false, vec![0, 2]), Some(vec![0, 2]));
    assert_eq!(
        finalize_tree_routes(4, true, vec![0, 1, 2, 3]),
        Some(vec![0, 1, 2, 3])
    );

    let budget_unseeded = RerankBudgetPlan::compute(RerankBudgetInput {
        configured_rerank: Some(16),
        target_len: 2,
        top_k: 10,
        filtered: true,
        op_fanout: 16,
        cpu_fanout: 4,
        global_approx_cutoff_enabled: true,
        has_caller_cutoff: true,
        caller_cutoff_seeded: false,
    });
    assert_eq!(budget_unseeded.global_rerank_budget, 40);
    assert_eq!(budget_unseeded.per_shard_gather, 20);
    assert_eq!(budget_unseeded.chunk_width, 4);
    assert!(!budget_unseeded.create_shared_cutoff);
    assert!(budget_unseeded.suppress_local_pruning);
    assert_eq!(budget_unseeded.per_shard_rerank_override(2), None);
    assert_eq!(
        RerankBudgetPlan::uncoordinated_per_shard_rerank(Some(16), 2, 10),
        None
    );

    let budget_seeded = RerankBudgetPlan::compute(RerankBudgetInput {
        configured_rerank: None,
        target_len: 1,
        top_k: 10,
        filtered: true,
        op_fanout: 16,
        cpu_fanout: 4,
        global_approx_cutoff_enabled: true,
        has_caller_cutoff: true,
        caller_cutoff_seeded: true,
    });
    assert!(!budget_seeded.suppress_local_pruning);
    assert!(RerankBudgetPlan::should_coordinate(1, true, true));
    assert!(!RerankBudgetPlan::should_coordinate(1, false, true));
    assert!(RerankBudgetPlan::should_coordinate(3, false, false));

    let budget_create = RerankBudgetPlan::compute(RerankBudgetInput {
        configured_rerank: None,
        target_len: 8,
        top_k: 10,
        filtered: false,
        op_fanout: 16,
        cpu_fanout: 4,
        global_approx_cutoff_enabled: true,
        has_caller_cutoff: false,
        caller_cutoff_seeded: false,
    });
    assert!(budget_create.create_shared_cutoff);
    assert_eq!(budget_create.chunk_width, 16);
    assert_eq!(budget_create.per_shard_rerank_override(8), Some(48));
}

#[tokio::test]
async fn stage_b_page_stats_guard_observes_partial_metrics_on_drop_without_double_count() {
    use super::probing::StageBPageStatsGuard;
    use crate::{metadata::memory::MemoryMetadata, storage::ObjectStoreBlob};
    use object_store::memory::InMemory;
    use std::sync::atomic::Ordering::Relaxed;

    let engine = Engine::new(
        Arc::new(MemoryMetadata::default()),
        Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new()))),
    );
    let collector = Arc::new(s3v_query::snapshot::QueryExplainCollector::new());
    let stats = Arc::new(s3v_query::snapshot::StageBPageStats::default());
    stats.pages.fetch_add(7, Relaxed);
    stats.record_wait(Duration::from_millis(3));
    stats.record_wait(Duration::from_millis(5));

    // Simulate early exit / error / cancellation by dropping the guard without explicit finish.
    s3v_query::snapshot::explain::scope(Arc::clone(&collector), async {
        let _guard = StageBPageStatsGuard {
            engine: &engine,
            page_stats: Arc::clone(&stats),
            observed: false,
        };
    })
    .await;

    let metrics_text = engine.metrics().render_prometheus_text().unwrap();
    let pages_val: u64 = metrics_text
        .lines()
        .find_map(|line| {
            line.strip_prefix("s3search_sharded_fanout_shards_total{kind=\"stage_b_pages\"} ")
        })
        .and_then(|v| v.parse().ok())
        .expect("stage_b_pages exported");
    let waits_val: u64 = metrics_text
        .lines()
        .find_map(|line| {
            line.strip_prefix("s3search_sharded_stage_events_total{stage=\"stage_b_page_wait\"} ")
        })
        .and_then(|v| v.parse().ok())
        .expect("stage_b_page_wait exported");
    assert_eq!(pages_val, 7);
    assert_eq!(waits_val, 2);
    assert_eq!(collector.finish().observed.stage_b_pages, 7);
    assert!(
        stats.take_wait_samples().is_empty(),
        "wait samples must be drained once on drop"
    );
}

#[tokio::test]
async fn unified_flat_planner_parity_across_signed_native_and_hybrid_paths() {
    use super::{NativeQueryMode, NativeQueryRequest};
    use crate::{
        api::ApiConfig,
        catalog::MemoryCatalog,
        checkpoint::build_and_publish_global_read_tree,
        metadata::memory::MemoryMetadata,
        model::{Document, FORMAT_VERSION, IndexSchema, Metric, Mutation},
        storage::ObjectStoreBlob,
        text::FusionStrategy,
    };
    use object_store::memory::InMemory;

    let metadata = Arc::new(MemoryMetadata::default());
    let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
    let engine = Arc::new(
        Engine::new(metadata.clone(), blobs.clone()).with_checkpoint_cache(4 * 1024 * 1024),
    );
    let api = Arc::new(
        Api::new(
            engine.clone(),
            catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "flat-planner-parity".into(),
            },
        )
        .unwrap()
        .with_global_tree_shard_probes(2),
    );
    let principal = Principal::local("tenant-parity".into()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Cosine,
    };
    let shard_count = 6usize;
    let query_vec = [1.0f32, 0.0, 0.0, 0.0];
    {
        use s3v_catalog::Catalog;
        catalog
            .create_bucket(principal.tenant(), "bucket")
            .await
            .unwrap();
    }
    let record = {
        use s3v_catalog::Catalog;
        catalog
            .create_sharded_index(
                principal.tenant(),
                "bucket",
                "parity-idx",
                &schema,
                Vec::new(),
                shard_count,
            )
            .await
            .unwrap()
    };
    let shards = record.effective_shards().to_vec();
    for (i, shard_id) in shards.iter().enumerate() {
        engine
            .create_index(&principal, shard_id, &schema)
            .await
            .unwrap();
        let writer = engine
            .claim_writer(&principal, shard_id, "w-par")
            .await
            .unwrap();
        // Seed checkpointed base vectors across shards with exact cutoff ties (`[0.8, 0.6, 0, 0]`).
        let base_vec = match i {
            0 => vec![0.8, 0.6, 0.0, 0.0],
            1 => vec![0.0, 1.0, 0.0, 0.0],
            2 => vec![0.8, 0.6, 0.0, 0.0],
            3 => vec![0.6, 0.8, 0.0, 0.0],
            4 => vec![0.9, 0.435_889_9, 0.0, 0.0],
            _ => vec![0.8, 0.6, 0.0, 0.0],
        };
        let group = match i {
            0 | 2 | 4 | 5 => "target",
            _ => "other",
        };
        let mut meta = BTreeMap::new();
        meta.insert("group".into(), serde_json::json!(group));
        engine
            .apply(
                &principal,
                shard_id,
                &writer,
                &format!("par-req-{i}"),
                vec![Mutation::Upsert {
                    document: Document {
                        key: format!("base-{i:02}"),
                        vector: base_vec,
                        metadata: meta,
                        text: Some("parity token".into()),
                    },
                }],
            )
            .await
            .unwrap();
        engine
            .checkpoint(&principal, shard_id, &writer, 0)
            .await
            .unwrap();
    }
    let _tree = build_and_publish_global_read_tree(
        blobs.as_ref(),
        metadata.as_ref(),
        principal.tenant(),
        &record.id.index,
        &record.schema,
        &shards,
        4,
        1,
    )
    .await
    .unwrap();

    // Add unindexed WAL tail records (one on shard 3, which had only "other" in checkpoint)
    // to verify WAL visibility and expansion parity across all paths.
    let writer3 = engine
        .claim_writer(&principal, &shards[3], "w-par-wal")
        .await
        .unwrap();
    let mut wal_meta = BTreeMap::new();
    wal_meta.insert("group".into(), serde_json::json!("target"));
    engine
        .apply(
            &principal,
            &shards[3],
            &writer3,
            "par-wal-req",
            vec![Mutation::Upsert {
                document: Document {
                    key: "wal-03".into(),
                    vector: vec![0.99, 0.141_067_36, 0.0, 0.0],
                    metadata: wal_meta,
                    text: Some("parity token".into()),
                },
            }],
        )
        .await
        .unwrap();

    let filter = Filter::Eq {
        field: "group".into(),
        value: serde_json::json!("target"),
    };
    let top_k = 4usize;

    // 1. Signed S3 Vectors path (`query_vectors_sharded`).
    let mut stage = VectorReadStage::default();
    let (signed_hits, _, _) = query_vectors_sharded(
        &api,
        &principal,
        &record,
        &query_vec,
        top_k,
        Some(&filter),
        None,
        &mut stage,
    )
    .await
    .unwrap();
    let signed_keys: Vec<String> = signed_hits.iter().map(|h| h.key.clone()).collect();
    let signed_dists: Vec<u64> = signed_hits.iter().map(|h| h.distance.to_bits()).collect();
    assert_eq!(signed_keys.len(), top_k);
    assert!(
        signed_keys.contains(&"wal-03".to_string()),
        "WAL tail match must be visible on signed path: {signed_keys:?}"
    );

    // 2. Native vector path with dynamic snapshot selection.
    let (routed_indices, routed_tree) =
        resolve_global_tree_routes_with_eligibility(&api, &record, &query_vec, true, None)
            .await
            .unwrap();
    let (initial_snaps, snap_age) = select_sharded_query_snapshots_for(
        &engine,
        &principal,
        &record,
        ReadConsistency::Strong,
        routed_indices.as_deref(),
    )
    .await
    .unwrap();
    let native_req = NativeQueryRequest {
        namespace: crate::api::native::NamespaceRef {
            namespace: "bucket".into(),
            index: "parity-idx".into(),
        },
        mode: NativeQueryMode::Vector,
        vector: Some(query_vec.to_vec()),
        text_query: None,
        top_k,
        filter: Some(filter.clone()),
        include_vector: false,
        include_metadata: true,
        include_text: false,
        fusion: FusionStrategy::Rrf { k: 60 },
    };
    let (native_dyn_resp, _, _) = execute_native_vector_query_sharded_with_eligibility(
        &api,
        &principal,
        &record,
        routed_indices.clone(),
        initial_snaps,
        ReadConsistency::Strong,
        snap_age,
        None,
        native_req.clone(),
        Vec::new(),
        0,
    )
    .await
    .unwrap();
    let native_dyn_keys: Vec<String> = native_dyn_resp.hits.iter().map(|h| h.key.clone()).collect();
    let native_dyn_dists: Vec<u64> = native_dyn_resp
        .hits
        .iter()
        .map(|h| h.distance.unwrap().to_bits())
        .collect();
    assert_eq!(native_dyn_keys, signed_keys);
    assert_eq!(native_dyn_dists, signed_dists);

    // 3. Native vector path with pre-selected snapshots.
    let (all_snaps_map, all_age) = select_sharded_query_snapshots_for(
        &engine,
        &principal,
        &record,
        ReadConsistency::Strong,
        None,
    )
    .await
    .unwrap();
    let all_snaps: Vec<Snapshot> = all_snaps_map.into_values().collect();
    let (native_pre_resp, _) = execute_native_query_sharded(
        &api,
        &record,
        &all_snaps,
        ReadConsistency::Strong,
        all_age,
        native_req,
        None,
        Vec::new(),
        0,
    )
    .await
    .unwrap();
    let native_pre_keys: Vec<String> = native_pre_resp.hits.iter().map(|h| h.key.clone()).collect();
    let native_pre_dists: Vec<u64> = native_pre_resp
        .hits
        .iter()
        .map(|h| h.distance.unwrap().to_bits())
        .collect();
    assert_eq!(native_pre_keys, signed_keys);
    assert_eq!(native_pre_dists, signed_dists);

    // 4. Native hybrid path: vector expansion order, cutoff tie ordering, and WAL visibility match.
    #[cfg(feature = "lexical-search")]
    {
        let hybrid_req = NativeQueryRequest {
            namespace: crate::api::native::NamespaceRef {
                namespace: "bucket".into(),
                index: "parity-idx".into(),
            },
            mode: NativeQueryMode::Hybrid,
            vector: Some(query_vec.to_vec()),
            text_query: Some("parity".into()),
            top_k,
            filter: Some(filter.clone()),
            include_vector: false,
            include_metadata: true,
            include_text: false,
            fusion: FusionStrategy::Rrf { k: 60 },
        };
        let (hybrid_resp, _) = execute_native_query_sharded(
            &api,
            &record,
            &all_snaps,
            ReadConsistency::Strong,
            all_age,
            hybrid_req,
            None,
            Vec::new(),
            0,
        )
        .await
        .unwrap();
        let mut hybrid_by_vec_rank: Vec<(usize, String, u64)> = hybrid_resp
            .hits
            .iter()
            .filter_map(|h| Some((h.vector_rank?, h.key.clone(), h.distance?.to_bits())))
            .collect();
        hybrid_by_vec_rank.sort_by_key(|(rank, _, _)| *rank);
        let hybrid_vec_keys: Vec<String> = hybrid_by_vec_rank
            .iter()
            .map(|(_, k, _)| k.clone())
            .collect();
        let hybrid_vec_dists: Vec<u64> = hybrid_by_vec_rank.iter().map(|(_, _, d)| *d).collect();
        assert_eq!(hybrid_vec_keys, signed_keys);
        assert_eq!(hybrid_vec_dists, signed_dists);
    }

    // 5. Planner remaining target order is deterministic for the shared tree.
    let mut ignored_age = 0u64;
    let plan_a = FilteredExpansionPlanner::new(
        &api,
        &record,
        routed_tree.as_deref(),
        &query_vec,
        routed_indices.as_deref().expect("tree routed"),
        Some(&filter),
        None,
        ReadConsistency::Strong,
        &mut ignored_age,
        routed_indices.as_ref().unwrap().len(),
        0,
    )
    .await
    .unwrap();
    let plan_b = FilteredExpansionPlanner::new(
        &api,
        &record,
        None,
        &query_vec,
        routed_indices.as_deref().expect("tree routed"),
        Some(&filter),
        None,
        ReadConsistency::Strong,
        &mut ignored_age,
        routed_indices.as_ref().unwrap().len(),
        0,
    )
    .await
    .unwrap();
    assert_eq!(plan_a.plan.remaining, plan_b.plan.remaining);
}

#[tokio::test]
async fn group_directory_wiring_excludes_proven_empty_and_matches_rollback_parity() {
    use crate::api::ApiConfig;
    use crate::checkpoint::{MemberShardSummaryInput, build_group_directory};
    use crate::metadata::Metadata;
    use crate::model::{Document, IndexSchema, Metric};
    use s3v_format::checkpoint::PageFilter;
    use s3v_index::centroid_blocks::ClusterFilterHints;

    let store = Arc::new(object_store::memory::InMemory::new());
    let blobs = Arc::new(
        crate::storage::ObjectStoreBlob::with_limits(store, 32, Duration::from_secs(5)).unwrap(),
    );
    let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
    let catalog = Arc::new(crate::catalog::MemoryCatalog::new(metadata.clone()));
    let engine = Arc::new(
        Engine::new(metadata.clone(), blobs.clone()).with_checkpoint_cache(32 * 1024 * 1024),
    );
    let principal = Principal::local("gd-parity-tenant".into()).unwrap();
    let schema = IndexSchema {
        version: 1,
        dimension: 4,
        metric: Metric::Cosine,
    };
    let shard_count = 8usize;
    let record = {
        use s3v_catalog::Catalog;
        catalog
            .create_bucket(principal.tenant(), "bucket")
            .await
            .unwrap();
        catalog
            .create_sharded_index(
                principal.tenant(),
                "bucket",
                "gd-idx",
                &schema,
                Vec::new(),
                shard_count,
            )
            .await
            .unwrap()
    };
    let shards = record.effective_shards().to_vec();
    let tags = [
        "alpha", "alpha", "beta", "beta", "gamma", "gamma", "alpha", "alpha",
    ];
    let mut members = Vec::with_capacity(shard_count);

    for (i, shard_id) in shards.iter().enumerate() {
        engine
            .create_index(&principal, shard_id, &schema)
            .await
            .unwrap();
        let writer = engine
            .claim_writer(&principal, shard_id, "w-gd")
            .await
            .unwrap();
        let mut meta = BTreeMap::new();
        meta.insert("tag".into(), serde_json::json!(tags[i]));
        let doc = Document {
            key: format!("doc-{i}"),
            vector: vec![1.0, 0.0, 0.0, 0.0],
            metadata: meta,
            text: None,
        };
        engine
            .apply(
                &principal,
                shard_id,
                &writer,
                &format!("gd-req-{i}"),
                vec![Mutation::Upsert {
                    document: doc.clone(),
                }],
            )
            .await
            .unwrap();
        engine
            .checkpoint(&principal, shard_id, &writer, 0)
            .await
            .unwrap();
        let snap = metadata.snapshot(shard_id).await.unwrap();
        let manifest = snap.manifest.as_ref().expect("checkpoint manifest");
        let vdoc = crate::model::VersionedDocument {
            sequence: snap.cursor,
            document: doc,
        };
        let pf = PageFilter::from_records(std::iter::once(&vdoc));
        let mut hints = ClusterFilterHints::default();
        hints.observe_metadata(&vdoc.document.metadata);
        members.push(MemberShardSummaryInput {
            shard: i as u16,
            generation: manifest.generation,
            covered_wal_position: manifest.indexed_through,
            has_delta_overlay: false,
            page_filter: Some(pf),
            filter_hints: Some(hints),
        });
        engine.seed_cached_eventual_snapshot_for_test(shard_id, snap);
    }

    let api_on = Arc::new(
        Api::new(
            engine.clone(),
            catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "gd-reader".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true),
    );
    let api_off = Arc::new(
        Api::new(
            engine.clone(),
            catalog,
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "gd-reader-off".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(false),
    );
    assert!(api_on.group_directory_enabled());
    assert!(!api_off.group_directory_enabled());

    let binding = Api::group_directory_binding_for_record(&record);
    let (dir, rebuilt_initial) = api_on
        .refresh_group_directory_from_member_summaries(binding.clone(), 2, &members, 1_000)
        .unwrap();
    assert_eq!(rebuilt_initial, 4);
    assert_eq!(dir.groups().len(), 4);

    // Unchanged refresh rebuilds 0 groups.
    let (_, rebuilt_noop) = api_on
        .refresh_group_directory_from_member_summaries(binding.clone(), 2, &members, 1_100)
        .unwrap();
    assert_eq!(rebuilt_noop, 0);

    // Changing one member's covered WAL position rebuilds only its group.
    let mut updated_members = members.clone();
    updated_members[2].covered_wal_position += 1;
    let (_, rebuilt_one) = api_on
        .refresh_group_directory_from_member_summaries(binding.clone(), 2, &updated_members, 1_200)
        .unwrap();
    assert_eq!(rebuilt_one, 1);
    // Restore exact covered_wal_position for the checkpointed state.
    let (dir, _) = api_on
        .refresh_group_directory_from_member_summaries(binding.clone(), 2, &members, 1_300)
        .unwrap();

    // Even before per-shard filter summaries are warmed in `checkpoint_cache`,
    // `from_eventual_cache_with_group_directory` excludes proven-empty groups.
    let absent_filter = Filter::Eq {
        field: "tag".into(),
        value: serde_json::json!("absent"),
    };
    let gd_elig = ShardFilterEligibility::from_eventual_cache_with_group_directory(
        &engine,
        &shards,
        10_000,
        Some(&absent_filter),
        Some((dir.as_ref(), &binding)),
    )
    .expect("eligibility");
    assert!(gd_elig.is_empty());
    assert_eq!(gd_elig.skipped_count(), shard_count);

    let alpha_filter = Filter::Eq {
        field: "tag".into(),
        value: serde_json::json!("alpha"),
    };
    let gd_alpha = ShardFilterEligibility::from_eventual_cache_with_group_directory(
        &engine,
        &shards,
        10_000,
        Some(&alpha_filter),
        Some((dir.as_ref(), &binding)),
    )
    .expect("eligibility");
    assert_eq!(gd_alpha.eligible_indices(), vec![0, 1, 6, 7]);

    // Compare live NativeApi query parity between enabled=true and enabled=false.
    let native_on = crate::api::NativeApi::new(api_on.clone());
    let native_off = crate::api::NativeApi::new(api_off);
    let ns = crate::api::native::NamespaceRef {
        namespace: "bucket".into(),
        index: "gd-idx".into(),
    };
    let opts = crate::api::native::NativeQueryOptions {
        consistency: ReadConsistency::Eventual {
            max_staleness_ms: 10_000,
        },
        explain: true,
        ..Default::default()
    };

    for filter in [absent_filter, alpha_filter] {
        let req = crate::api::native::NativeQueryRequest {
            namespace: ns.clone(),
            mode: crate::api::native::NativeQueryMode::Vector,
            vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
            text_query: None,
            top_k: 10,
            filter: Some(filter),
            fusion: Default::default(),
            include_vector: false,
            include_metadata: true,
            include_text: false,
        };
        let resp_on = native_on
            .query_with_options(&principal, req.clone(), opts.clone())
            .await
            .unwrap();
        let resp_off = native_off
            .query_with_options(&principal, req, opts.clone())
            .await
            .unwrap();
        let keys_on: Vec<&str> = resp_on.hits.iter().map(|h| h.key.as_str()).collect();
        let keys_off: Vec<&str> = resp_off.hits.iter().map(|h| h.key.as_str()).collect();
        assert_eq!(keys_on, keys_off);
    }

    // Binding mismatch (different shard count or digest) fails closed.
    let wrong_binding = crate::checkpoint::GroupDirectoryBinding::new(
        binding.tenant.clone(),
        binding.logical_index.clone(),
        shard_count,
        Some(99),
        Some("wrong-digest".into()),
    );
    let mismatched_dir =
        build_group_directory(wrong_binding, 2, &members, 1_400).expect("build mismatched dir");
    let elig_mismatch = ShardFilterEligibility::from_eventual_cache_with_group_directory(
        &engine,
        &shards,
        10_000,
        Some(&Filter::Eq {
            field: "tag".into(),
            value: serde_json::json!("absent"),
        }),
        Some((mismatched_dir.as_ref(), &binding)),
    )
    .expect("eligibility");
    assert_eq!(
        elig_mismatch.eligible_count(),
        ShardFilterEligibility::from_eventual_cache(
            &engine,
            &shards,
            10_000,
            Some(&Filter::Eq {
                field: "tag".into(),
                value: serde_json::json!("absent"),
            }),
        )
        .unwrap()
        .eligible_count()
    );
}

#[tokio::test]
async fn group_directory_wiring_zero_false_exclusions_on_late_wal_delete_ttl_and_rebalance() {
    use crate::api::ApiConfig;
    use crate::checkpoint::MemberShardSummaryInput;
    use crate::metadata::Metadata;
    use crate::model::{Document, IndexSchema, Metric};
    use s3v_format::checkpoint::PageFilter;
    use s3v_index::centroid_blocks::ClusterFilterHints;

    let store = Arc::new(object_store::memory::InMemory::new());
    let blobs = Arc::new(
        crate::storage::ObjectStoreBlob::with_limits(store, 32, Duration::from_secs(5)).unwrap(),
    );
    let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
    let catalog = Arc::new(crate::catalog::MemoryCatalog::new(metadata.clone()));
    let engine = Arc::new(
        Engine::new(metadata.clone(), blobs.clone()).with_checkpoint_cache(32 * 1024 * 1024),
    );
    let principal = Principal::local("gd-safety-tenant".into()).unwrap();
    let schema = IndexSchema {
        version: 1,
        dimension: 4,
        metric: Metric::Cosine,
    };
    let shard_count = 4usize;
    let record = {
        use s3v_catalog::Catalog;
        catalog
            .create_bucket(principal.tenant(), "bucket")
            .await
            .unwrap();
        catalog
            .create_sharded_index(
                principal.tenant(),
                "bucket",
                "gd-safety",
                &schema,
                Vec::new(),
                shard_count,
            )
            .await
            .unwrap()
    };
    let shards = record.effective_shards().to_vec();
    let mut members = Vec::with_capacity(shard_count);
    let mut writers = Vec::with_capacity(shard_count);

    for (i, shard_id) in shards.iter().enumerate() {
        engine
            .create_index(&principal, shard_id, &schema)
            .await
            .unwrap();
        let writer = engine
            .claim_writer(&principal, shard_id, "w-gd-safe")
            .await
            .unwrap();
        let mut meta = BTreeMap::new();
        meta.insert("tag".into(), serde_json::json!("base"));
        let doc = Document {
            key: format!("base-{i}"),
            vector: vec![1.0, 0.0, 0.0, 0.0],
            metadata: meta,
            text: None,
        };
        engine
            .apply(
                &principal,
                shard_id,
                &writer,
                &format!("safe-base-{i}"),
                vec![Mutation::Upsert {
                    document: doc.clone(),
                }],
            )
            .await
            .unwrap();
        engine
            .checkpoint(&principal, shard_id, &writer, 0)
            .await
            .unwrap();
        let snap = metadata.snapshot(shard_id).await.unwrap();
        let manifest = snap.manifest.as_ref().expect("manifest");
        let vdoc = crate::model::VersionedDocument {
            sequence: snap.cursor,
            document: doc,
        };
        let pf = PageFilter::from_records(std::iter::once(&vdoc));
        let mut hints = ClusterFilterHints::default();
        hints.observe_metadata(&vdoc.document.metadata);
        members.push(MemberShardSummaryInput {
            shard: i as u16,
            generation: manifest.generation,
            covered_wal_position: manifest.indexed_through,
            has_delta_overlay: false,
            page_filter: Some(pf),
            filter_hints: Some(hints),
        });
        engine.seed_cached_eventual_snapshot_for_test(shard_id, snap);
        writers.push(writer);
    }

    let api = Arc::new(
        Api::new(
            engine.clone(),
            catalog,
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "gd-safe-reader".into(),
            },
        )
        .unwrap(),
    );
    let binding = Api::group_directory_binding_for_record(&record);
    let (dir, _) = api
        .refresh_group_directory_from_member_summaries(binding.clone(), 2, &members, 1_000)
        .unwrap();
    let native = crate::api::NativeApi::new(api.clone());
    let ns = crate::api::native::NamespaceRef {
        namespace: "bucket".into(),
        index: "gd-safety".into(),
    };
    let opts = crate::api::native::NativeQueryOptions {
        consistency: ReadConsistency::Eventual {
            max_staleness_ms: 10_000,
        },
        explain: true,
        ..Default::default()
    };
    let rare_filter = Filter::Eq {
        field: "tag".into(),
        value: serde_json::json!("rare"),
    };

    // Baseline: all groups proven empty for tag=="rare".
    let baseline_elig = ShardFilterEligibility::from_eventual_cache_with_group_directory(
        &engine,
        &shards,
        10_000,
        Some(&rare_filter),
        Some((dir.as_ref(), &binding)),
    )
    .unwrap();
    assert!(baseline_elig.is_empty());

    // 1. Late WAL insert on shard 2 (same generation, cursor > covered_wal_position).
    let mut rare_meta = BTreeMap::new();
    rare_meta.insert("tag".into(), serde_json::json!("rare"));
    engine
        .apply(
            &principal,
            &shards[2],
            &writers[2],
            "late-wal-rare",
            vec![Mutation::Upsert {
                document: Document {
                    key: "wal-rare-2".into(),
                    vector: vec![1.0, 0.0, 0.0, 0.0],
                    metadata: rare_meta.clone(),
                    text: None,
                },
            }],
        )
        .await
        .unwrap();
    let snap2_wal = metadata.snapshot(&shards[2]).await.unwrap();
    engine.seed_cached_eventual_snapshot_for_test(&shards[2], snap2_wal);

    let wal_elig = ShardFilterEligibility::from_eventual_cache_with_group_directory(
        &engine,
        &shards,
        10_000,
        Some(&rare_filter),
        Some((dir.as_ref(), &binding)),
    )
    .unwrap();
    // Group 0 (shards 0, 1) stays excluded; group 1 (shards 2, 3) falls back eligible.
    assert_eq!(wal_elig.eligible_indices(), vec![2, 3]);
    let wal_resp = native
        .query_with_options(
            &principal,
            crate::api::native::NativeQueryRequest {
                namespace: ns.clone(),
                mode: crate::api::native::NativeQueryMode::Vector,
                vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                text_query: None,
                top_k: 5,
                filter: Some(rare_filter.clone()),
                fusion: Default::default(),
                include_vector: false,
                include_metadata: false,
                include_text: false,
            },
            opts.clone(),
        )
        .await
        .unwrap();
    assert_eq!(
        wal_resp
            .hits
            .iter()
            .map(|h| h.key.as_str())
            .collect::<Vec<_>>(),
        vec!["wal-rare-2"]
    );

    // 2. Delete + new checkpoint generation on shard 0 invalidates stale generation fence.
    engine
        .apply(
            &principal,
            &shards[0],
            &writers[0],
            "del-base-0",
            vec![
                Mutation::Delete {
                    key: "base-0".into(),
                },
                Mutation::Upsert {
                    document: Document {
                        key: "gen2-rare-0".into(),
                        vector: vec![1.0, 0.0, 0.0, 0.0],
                        metadata: rare_meta,
                        text: None,
                    },
                },
            ],
        )
        .await
        .unwrap();
    engine
        .checkpoint(&principal, &shards[0], &writers[0], members[0].generation)
        .await
        .unwrap();
    let snap0_gen2 = metadata.snapshot(&shards[0]).await.unwrap();
    assert!(snap0_gen2.manifest.as_ref().unwrap().generation > members[0].generation);
    engine.seed_cached_eventual_snapshot_for_test(&shards[0], snap0_gen2);

    let gen_elig = ShardFilterEligibility::from_eventual_cache_with_group_directory(
        &engine,
        &shards,
        10_000,
        Some(&rare_filter),
        Some((dir.as_ref(), &binding)),
    )
    .unwrap();
    assert!(gen_elig.allows(0));
    assert!(gen_elig.allows(2));
    let gen_resp = native
        .query_with_options(
            &principal,
            crate::api::native::NativeQueryRequest {
                namespace: ns.clone(),
                mode: crate::api::native::NativeQueryMode::Vector,
                vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                text_query: None,
                top_k: 5,
                filter: Some(rare_filter.clone()),
                fusion: Default::default(),
                include_vector: false,
                include_metadata: false,
                include_text: false,
            },
            opts,
        )
        .await
        .unwrap();
    let mut got_keys: Vec<&str> = gen_resp.hits.iter().map(|h| h.key.as_str()).collect();
    got_keys.sort_unstable();
    assert_eq!(got_keys, vec!["gen2-rare-0", "wal-rare-2"]);

    // 3. TTL expiry keeps every shard eligible (zero false exclusions).
    engine.backdate_eventual_snapshot_timestamps(Duration::from_secs(30));
    let ttl_elig = ShardFilterEligibility::from_eventual_cache_with_group_directory(
        &engine,
        &shards,
        10_000,
        Some(&rare_filter),
        Some((dir.as_ref(), &binding)),
    )
    .unwrap();
    assert_eq!(ttl_elig.eligible_count(), shard_count);

    // 4. Rebalance cutover invalidates the cached group directory.
    assert!(
        api.cached_group_directory(&record.id.tenant, &record.id.index)
            .is_some()
    );
    let mut rebalanced = record.clone();
    rebalanced.virtual_partition_map = Some(
        s3v_format::VirtualPartitionMap::uniform(4, 8, s3v_format::ShardRouting::HashTag).unwrap(),
    );
    api.refresh_index_after_rebalance(
        principal.tenant(),
        "bucket",
        "gd-safety",
        Arc::new(rebalanced),
    );
    assert!(
        api.cached_group_directory(&record.id.tenant, &record.id.index)
            .is_none()
    );

    // 5. Tenant cache eviction invalidates the cached group directory.
    api.refresh_group_directory_from_member_summaries(binding, 2, &members, 2_000)
        .unwrap();
    assert!(
        api.cached_group_directory(&record.id.tenant, &record.id.index)
            .is_some()
    );
    api.evict_tenant_cache(principal.tenant());
    assert!(
        api.cached_group_directory(&record.id.tenant, &record.id.index)
            .is_none()
    );
}

#[tokio::test]
async fn group_directory_eligibility_releases_snapshot_cache_lock_for_concurrent_foreground_hits() {
    use crate::api::ApiConfig;
    use crate::checkpoint::MemberShardSummaryInput;
    use crate::metadata::Metadata;
    use crate::model::{Document, IndexSchema, Metric};
    use s3v_format::checkpoint::PageFilter;
    use s3v_index::centroid_blocks::ClusterFilterHints;

    let store = Arc::new(object_store::memory::InMemory::new());
    let blobs = Arc::new(
        crate::storage::ObjectStoreBlob::with_limits(store, 32, Duration::from_secs(5)).unwrap(),
    );
    let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
    let catalog = Arc::new(crate::catalog::MemoryCatalog::new(metadata.clone()));
    let engine = Arc::new(
        Engine::new(metadata.clone(), blobs.clone()).with_checkpoint_cache(32 * 1024 * 1024),
    );
    let principal = Principal::local("gd-lock-tenant".into()).unwrap();
    let other_principal = Principal::local("unrelated-tenant".into()).unwrap();
    let schema = IndexSchema {
        version: 1,
        dimension: 4,
        metric: Metric::Cosine,
    };

    // Seed an unrelated foreground index in the eventual snapshot cache.
    let other_id = IndexId {
        tenant: "unrelated-tenant".into(),
        index: "foreground-idx".into(),
    };
    engine
        .create_index(&other_principal, &other_id, &schema)
        .await
        .unwrap();
    let other_snap = metadata.snapshot(&other_id).await.unwrap();
    engine.seed_cached_eventual_snapshot_for_test(&other_id, other_snap);

    let shard_count = 4usize;
    let record = {
        use s3v_catalog::Catalog;
        catalog
            .create_bucket(principal.tenant(), "bucket")
            .await
            .unwrap();
        catalog
            .create_sharded_index(
                principal.tenant(),
                "bucket",
                "gd-lock",
                &schema,
                Vec::new(),
                shard_count,
            )
            .await
            .unwrap()
    };
    let shards = record.effective_shards().to_vec();
    let mut members = Vec::with_capacity(shard_count);
    let mut writers = Vec::with_capacity(shard_count);

    for (i, shard_id) in shards.iter().enumerate() {
        engine
            .create_index(&principal, shard_id, &schema)
            .await
            .unwrap();
        let writer = engine
            .claim_writer(&principal, shard_id, "w-gd-lock")
            .await
            .unwrap();
        let mut meta = BTreeMap::new();
        meta.insert("tag".into(), serde_json::json!("base"));
        let doc = Document {
            key: format!("base-{i}"),
            vector: vec![1.0, 0.0, 0.0, 0.0],
            metadata: meta,
            text: None,
        };
        engine
            .apply(
                &principal,
                shard_id,
                &writer,
                &format!("lock-base-{i}"),
                vec![Mutation::Upsert {
                    document: doc.clone(),
                }],
            )
            .await
            .unwrap();
        engine
            .checkpoint(&principal, shard_id, &writer, 0)
            .await
            .unwrap();
        let snap = metadata.snapshot(shard_id).await.unwrap();
        let manifest = snap.manifest.as_ref().expect("manifest");
        let vdoc = crate::model::VersionedDocument {
            sequence: snap.cursor,
            document: doc,
        };
        let pf = PageFilter::from_records(std::iter::once(&vdoc));
        let mut hints = ClusterFilterHints::default();
        hints.observe_metadata(&vdoc.document.metadata);
        members.push(MemberShardSummaryInput {
            shard: i as u16,
            generation: manifest.generation,
            covered_wal_position: manifest.indexed_through,
            has_delta_overlay: false,
            page_filter: Some(pf),
            filter_hints: Some(hints),
        });
        engine.seed_cached_eventual_snapshot_for_test(shard_id, snap);
        writers.push(writer);
    }

    // Advance shard 2 with a late WAL write so group 1 (shards 2,3) must stay eligible
    // while group 0 (shards 0,1) is proven empty.
    let mut rare_meta = BTreeMap::new();
    rare_meta.insert("tag".into(), serde_json::json!("rare"));
    engine
        .apply(
            &principal,
            &shards[2],
            &writers[2],
            "lock-late-wal",
            vec![Mutation::Upsert {
                document: Document {
                    key: "late-rare-2".into(),
                    vector: vec![1.0, 0.0, 0.0, 0.0],
                    metadata: rare_meta,
                    text: None,
                },
            }],
        )
        .await
        .unwrap();
    let stale_snap = metadata.snapshot(&shards[2]).await.unwrap();
    engine.seed_cached_eventual_snapshot_for_test(&shards[2], stale_snap);

    let api = Arc::new(
        Api::new(
            engine.clone(),
            catalog,
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "gd-lock-reader".into(),
            },
        )
        .unwrap(),
    );
    let binding = Api::group_directory_binding_for_record(&record);
    let (dir, _) = api
        .refresh_group_directory_from_member_summaries(binding.clone(), 2, &members, 1_000)
        .unwrap();
    let rare_filter = Filter::Eq {
        field: "tag".into(),
        value: serde_json::json!("rare"),
    };

    // During group eligibility evaluation, a concurrent foreground eventual-cache
    // hit (which takes the write lock for LRU promotion) completes immediately.
    let (hook_tx, hook_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let eval_engine = engine.clone();
    let eval_shards = shards.clone();
    let eval_dir = dir.clone();
    let eval_binding = binding.clone();
    let eval_filter = rare_filter.clone();
    let eval_handle = std::thread::spawn(move || {
        ShardFilterEligibility::from_eventual_cache_with_group_directory_with_hook(
            &eval_engine,
            &eval_shards,
            10_000,
            Some(&eval_filter),
            Some((eval_dir.as_ref(), &eval_binding)),
            move || {
                hook_tx.send(()).unwrap();
                release_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            },
        )
    });

    hook_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    let fg_hit = tokio::time::timeout(
        Duration::from_secs(2),
        engine.select_query_snapshot_admitted(
            &other_principal,
            &other_id,
            ReadConsistency::Eventual {
                max_staleness_ms: 10_000,
            },
        ),
    )
    .await
    .expect("foreground eventual-cache hit must not block on group evaluation")
    .expect("foreground eventual-cache hit succeeds");
    assert_eq!(fg_hit.0.cursor, 0);
    release_tx.send(()).unwrap();

    let elig = eval_handle.join().unwrap().unwrap();
    assert!(!elig.allows(0));
    assert!(!elig.allows(1));
    assert!(elig.allows(2));
    assert!(elig.allows(3));
}

struct GdGetCountStore {
    inner: Arc<object_store::memory::InMemory>,
    get_calls: std::sync::atomic::AtomicUsize,
    range_calls: std::sync::atomic::AtomicUsize,
}

impl GdGetCountStore {
    fn new(inner: Arc<object_store::memory::InMemory>) -> Self {
        Self {
            inner,
            get_calls: std::sync::atomic::AtomicUsize::new(0),
            range_calls: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    fn reset(&self) {
        self.get_calls.store(0, std::sync::atomic::Ordering::SeqCst);
        self.range_calls
            .store(0, std::sync::atomic::Ordering::SeqCst);
    }

    fn total_reads(&self) -> usize {
        self.get_calls.load(std::sync::atomic::Ordering::SeqCst)
            + self.range_calls.load(std::sync::atomic::Ordering::SeqCst)
    }
}

impl std::fmt::Display for GdGetCountStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GdGetCountStore")
    }
}

impl std::fmt::Debug for GdGetCountStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GdGetCountStore")
    }
}

#[async_trait::async_trait]
impl object_store::ObjectStore for GdGetCountStore {
    async fn put_opts(
        &self,
        location: &object_store::path::Path,
        payload: object_store::PutPayload,
        opts: object_store::PutOptions,
    ) -> object_store::Result<object_store::PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &object_store::path::Path,
        opts: object_store::PutMultipartOptions,
    ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &object_store::path::Path,
        opts: object_store::GetOptions,
    ) -> object_store::Result<object_store::GetResult> {
        let is_head = opts.head;
        let res = self.inner.get_opts(location, opts).await?;
        if !is_head {
            self.get_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
        Ok(res)
    }

    async fn get_ranges(
        &self,
        location: &object_store::path::Path,
        ranges: &[std::ops::Range<u64>],
    ) -> object_store::Result<Vec<bytes::Bytes>> {
        self.range_calls
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<
            'static,
            object_store::Result<object_store::path::Path>,
        >,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> object_store::Result<object_store::ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &object_store::path::Path,
        to: &object_store::path::Path,
        opts: object_store::CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, opts).await
    }
}

struct AutoGdFixture {
    metadata: Arc<crate::metadata::memory::MemoryMetadata>,
    catalog: Arc<crate::catalog::MemoryCatalog>,
    counter: Arc<GdGetCountStore>,
    writer_engine: Arc<Engine>,
    engine: Arc<Engine>,
    api: Arc<Api>,
    principal: Principal,
    record: IndexRecord,
    shards: Vec<IndexId>,
    writers: Vec<crate::model::WriterToken>,
}

async fn setup_auto_gd_fixture(tenant: &str, shard_count: usize) -> AutoGdFixture {
    use crate::api::ApiConfig;
    use crate::metadata::Metadata;
    use crate::model::{Document, IndexSchema, Metric};
    use s3v_catalog::Catalog;

    let inner = Arc::new(object_store::memory::InMemory::new());
    let counter = Arc::new(GdGetCountStore::new(inner));
    let blobs = Arc::new(
        crate::storage::ObjectStoreBlob::with_limits(counter.clone(), 64, Duration::from_secs(5))
            .unwrap(),
    );
    let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
    let catalog = Arc::new(crate::catalog::MemoryCatalog::new(metadata.clone()));
    let writer_engine = Arc::new(
        Engine::with_limits_and_metrics(
            metadata.clone(),
            blobs.clone(),
            crate::engine::EngineLimits {
                cpu_tasks: 8,
                background_operations: 8,
                ..crate::engine::EngineLimits::default()
            },
            Arc::new(crate::metrics::Metrics::default()),
        )
        .unwrap()
        .with_vector_only_checkpoints(true)
        .with_centroid_blocks(true),
    );
    let engine = Arc::new(
        Engine::with_limits_and_metrics(
            metadata.clone(),
            blobs,
            crate::engine::EngineLimits {
                cpu_tasks: 8,
                background_operations: 8,
                ..crate::engine::EngineLimits::default()
            },
            Arc::new(crate::metrics::Metrics::default()),
        )
        .unwrap()
        .with_checkpoint_cache(64 * 1024 * 1024)
        .with_vector_only_checkpoints(true)
        .with_centroid_blocks(true)
        .with_centroid_probes(4),
    );
    let principal = Principal::local(tenant.into()).unwrap();
    let schema = IndexSchema {
        version: 1,
        dimension: 4,
        metric: Metric::Cosine,
    };
    catalog
        .create_bucket(principal.tenant(), "bucket")
        .await
        .unwrap();
    let record = catalog
        .create_sharded_index(
            principal.tenant(),
            "bucket",
            "auto-gd",
            &schema,
            Vec::new(),
            shard_count,
        )
        .await
        .unwrap();
    let shards = record.effective_shards().to_vec();
    let mut writers = vec![None; shard_count];
    let results: Vec<(usize, crate::model::WriterToken, Snapshot)> =
        futures::stream::iter(shards.iter().cloned().enumerate())
            .map(|(i, shard_id)| {
                let writer_engine = writer_engine.clone();
                let metadata = metadata.clone();
                let principal = principal.clone();
                let schema = schema.clone();
                async move {
                    writer_engine
                        .create_index(&principal, &shard_id, &schema)
                        .await
                        .unwrap();
                    let writer = writer_engine
                        .claim_writer(&principal, &shard_id, "w-auto-gd")
                        .await
                        .unwrap();
                    let tag = if i < 16 { "alpha" } else { "beta" };
                    let mut mutations = Vec::with_capacity(s3v_index::MIN_RECORDS);
                    for d in 0..s3v_index::MIN_RECORDS {
                        let mut meta = BTreeMap::new();
                        meta.insert("tag".into(), serde_json::json!(tag));
                        meta.insert(
                            "bucket_id".into(),
                            serde_json::json!(if i < 16 { 10 } else { 100 }),
                        );
                        let vector = if i < 16 {
                            vec![1.0, (d % 13) as f32 * 0.01, 0.0, 0.0]
                        } else {
                            vec![0.0, 1.0, (d % 13) as f32 * 0.01, 0.0]
                        };
                        mutations.push(Mutation::Upsert {
                            document: Document {
                                key: format!("s{i}-doc-{d:04}"),
                                vector,
                                metadata: meta,
                                text: None,
                            },
                        });
                    }
                    for (chunk_idx, chunk) in mutations.chunks(256).enumerate() {
                        writer_engine
                            .apply(
                                &principal,
                                &shard_id,
                                &writer,
                                &format!("auto-gd-req-{i}-{chunk_idx}"),
                                chunk.to_vec(),
                            )
                            .await
                            .unwrap();
                    }
                    writer_engine
                        .checkpoint(&principal, &shard_id, &writer, 0)
                        .await
                        .unwrap();
                    let snap = metadata.snapshot(&shard_id).await.unwrap();
                    (i, writer, snap)
                }
            })
            .buffer_unordered(8)
            .collect()
            .await;
    for (i, writer, snap) in results {
        engine.seed_cached_eventual_snapshot_for_test(&shards[i], snap);
        writers[i] = Some(writer);
    }
    let writers: Vec<_> = writers.into_iter().map(Option::unwrap).collect();
    let api = Arc::new(
        Api::new(
            engine.clone(),
            catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "auto-gd-reader".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true),
    );
    AutoGdFixture {
        metadata,
        catalog,
        counter,
        writer_engine,
        engine,
        api,
        principal,
        record,
        shards,
        writers,
    }
}

#[tokio::test]
async fn hint_cache_warm_populates_group_directory_with_zero_extra_gets() {
    let fx = setup_auto_gd_fixture("gd-warm-tenant", 32).await;
    let res = fx
        .api
        .hint_cache_warm_lookup_and_trigger(fx.principal.tenant(), "bucket", "auto-gd")
        .await
        .expect("hint_cache_warm succeeds");
    assert_eq!(res.status, crate::api::CacheWarmStatus::Accepted);
    fx.api
        .wait_for_warm_hint(fx.principal.tenant(), "bucket", "auto-gd")
        .await;

    let dir = fx
        .api
        .cached_group_directory(&fx.record.id.tenant, &fx.record.id.index)
        .expect("hint_cache_warm must populate GroupDirectoryCache");
    assert_eq!(dir.shard_count(), 32);
    assert_eq!(dir.group_size(), 16);
    assert_eq!(dir.groups().len(), 2);
    assert!(dir.groups()[0].complete);
    assert!(dir.groups()[1].complete);

    // Clear only the GroupDirectoryCache and confirm auto-refresh rebuilds from
    // resident summaries with zero S3 GETs or range reads.
    fx.api
        .invalidate_cached_group_directory(&fx.record.id.tenant, &fx.record.id.index);
    assert!(
        fx.api
            .cached_group_directory(&fx.record.id.tenant, &fx.record.id.index)
            .is_none()
    );
    fx.counter.reset();
    fx.api
        .maybe_refresh_group_directory_from_resident_cache(&fx.record, 30_000);
    let rebuilt = tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if let Some(d) = fx
                .api
                .cached_group_directory(&fx.record.id.tenant, &fx.record.id.index)
            {
                break d;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("auto-refresh must repopulate GroupDirectoryCache");
    assert_eq!(fx.counter.total_reads(), 0);
    assert!(rebuilt.groups().iter().all(|g| g.complete));
    assert_eq!(
        fx.api
            .group_directory_refresh_in_flight
            .load(std::sync::atomic::Ordering::Acquire),
        0
    );
}

#[tokio::test]
async fn auto_refreshed_group_directory_excludes_proven_empty_groups_without_false_exclusions() {
    use crate::api::native::{
        NamespaceRef, NativeApi, NativeQueryMode, NativeQueryOptions, NativeQueryRequest,
    };

    let fx = setup_auto_gd_fixture("gd-prune-tenant", 32).await;
    fx.api
        .hint_cache_warm_lookup_and_trigger(fx.principal.tenant(), "bucket", "auto-gd")
        .await
        .unwrap();
    fx.api
        .wait_for_warm_hint(fx.principal.tenant(), "bucket", "auto-gd")
        .await;

    let dir = fx
        .api
        .cached_group_directory(&fx.record.id.tenant, &fx.record.id.index)
        .expect("group directory cached after warm");
    let binding = Api::group_directory_binding_for_record(&fx.record);

    let filter_beta = Filter::Eq {
        field: "tag".into(),
        value: serde_json::json!("beta"),
    };
    let elig_beta = ShardFilterEligibility::from_eventual_cache_with_group_directory(
        &fx.engine,
        &fx.shards,
        30_000,
        Some(&filter_beta),
        Some((dir.as_ref(), &binding)),
    )
    .expect("beta eligibility");
    assert_eq!(elig_beta.skipped_count(), 16);
    assert_eq!(elig_beta.eligible_count(), 16);
    for i in 0..16 {
        assert!(!elig_beta.allows(i), "group 0 shard {i} must be excluded");
    }
    for i in 16..32 {
        assert!(elig_beta.allows(i), "group 1 shard {i} must stay eligible");
    }

    let filter_alpha = Filter::Eq {
        field: "tag".into(),
        value: serde_json::json!("alpha"),
    };
    let elig_alpha = ShardFilterEligibility::from_eventual_cache_with_group_directory(
        &fx.engine,
        &fx.shards,
        30_000,
        Some(&filter_alpha),
        Some((dir.as_ref(), &binding)),
    )
    .expect("alpha eligibility");
    assert_eq!(elig_alpha.eligible_count(), 16);
    for i in 0..16 {
        assert!(elig_alpha.allows(i));
    }
    for i in 16..32 {
        assert!(!elig_alpha.allows(i));
    }

    let filter_none = Filter::Eq {
        field: "tag".into(),
        value: serde_json::json!("nonexistent"),
    };
    let elig_none = ShardFilterEligibility::from_eventual_cache_with_group_directory(
        &fx.engine,
        &fx.shards,
        30_000,
        Some(&filter_none),
        Some((dir.as_ref(), &binding)),
    )
    .expect("none eligibility");
    assert!(elig_none.is_empty());

    // Confirm end-to-end filtered eventual query returns all 16 matching docs.
    let native = NativeApi::new(fx.api.clone());
    let resp = native
        .query_with_options(
            &fx.principal,
            NativeQueryRequest {
                namespace: NamespaceRef {
                    namespace: "bucket".into(),
                    index: "auto-gd".into(),
                },
                mode: NativeQueryMode::Vector,
                vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                text_query: None,
                top_k: 32,
                filter: Some(filter_beta),
                fusion: crate::text::FusionStrategy::default(),
                include_vector: false,
                include_metadata: true,
                include_text: false,
            },
            NativeQueryOptions {
                consistency: ReadConsistency::Eventual {
                    max_staleness_ms: 30_000,
                },
                ..NativeQueryOptions::default()
            },
        )
        .await
        .expect("filtered eventual query succeeds");
    assert_eq!(resp.hits.len(), 32);
    for hit in &resp.hits {
        let shard_str = hit
            .key
            .strip_prefix('s')
            .unwrap()
            .split('-')
            .next()
            .unwrap();
        let ordinal: usize = shard_str.parse().unwrap();
        assert!(
            (16..32).contains(&ordinal),
            "unexpected hit {} from group 0",
            hit.key
        );
    }
}

#[tokio::test]
async fn auto_refresh_keeps_stale_missing_and_wal_dirty_groups_incomplete() {
    use crate::metadata::Metadata;
    use crate::model::Document;

    let fx = setup_auto_gd_fixture("gd-incomplete-tenant", 32).await;
    // Warm all 32 shard summaries first.
    for shard_id in &fx.shards {
        assert!(fx.engine.prewarm_index_from_storage(shard_id).await);
    }

    // Make shard 16 (group 1) WAL-dirty with a late write matching "alpha".
    let mut meta = BTreeMap::new();
    meta.insert("tag".into(), serde_json::json!("alpha"));
    fx.writer_engine
        .apply(
            &fx.principal,
            &fx.shards[16],
            &fx.writers[16],
            "late-wal-16",
            vec![Mutation::Upsert {
                document: Document {
                    key: "late-16".into(),
                    vector: vec![1.0, 0.0, 0.0, 0.0],
                    metadata: meta,
                    text: None,
                },
            }],
        )
        .await
        .unwrap();
    let dirty_snap = fx.metadata.snapshot(&fx.shards[16]).await.unwrap();
    fx.engine
        .seed_cached_eventual_snapshot_for_test(&fx.shards[16], dirty_snap);

    // Trigger refresh: group 0 (shards 0..16) is clean/complete; group 1 has a WAL-dirty shard.
    fx.api
        .maybe_refresh_group_directory_from_resident_cache(&fx.record, 30_000);
    let dir = tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if let Some(d) = fx
                .api
                .cached_group_directory(&fx.record.id.tenant, &fx.record.id.index)
            {
                break d;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert!(dir.groups()[0].complete, "group 0 must remain complete");
    assert!(
        !dir.groups()[1].complete,
        "group 1 with WAL-dirty shard must stay incomplete fail-closed"
    );

    // Backdate all cached snapshots past max_staleness_ms: refresh omits them all,
    // keeping previously cached directory from excluding stale shards.
    fx.engine
        .backdate_eventual_snapshot_timestamps(Duration::from_secs(60));
    let stale_members = fx
        .engine
        .collect_resident_group_directory_members(&fx.shards, 5_000);
    assert!(stale_members.is_empty());

    // Evicting shard-level snapshot/summary cache and refreshing leaves missing shards incomplete.
    fx.engine.evict_tenant_cache(fx.principal.tenant());
    for shard_id in &fx.shards[..15] {
        assert!(fx.engine.prewarm_index_from_storage(shard_id).await);
        let snap = fx.metadata.snapshot(shard_id).await.unwrap();
        fx.engine
            .seed_cached_eventual_snapshot_for_test(shard_id, snap);
    }
    fx.api
        .invalidate_cached_group_directory(&fx.record.id.tenant, &fx.record.id.index);
    fx.api
        .maybe_refresh_group_directory_from_resident_cache(&fx.record, 30_000);
    let missing_dir = tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if let Some(d) = fx
                .api
                .cached_group_directory(&fx.record.id.tenant, &fx.record.id.index)
            {
                break d;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert!(
        !missing_dir.groups()[0].complete,
        "group 0 missing shard 15 must stay incomplete"
    );
    assert!(
        !missing_dir.groups()[1].complete,
        "group 1 missing all shards must stay incomplete"
    );
}

#[tokio::test]
async fn group_directory_eviction_invalidates_and_fences_concurrent_refresh() {
    let fx = setup_auto_gd_fixture("gd-fence-tenant", 32).await;
    fx.api
        .hint_cache_warm_lookup_and_trigger(fx.principal.tenant(), "bucket", "auto-gd")
        .await
        .unwrap();
    fx.api
        .wait_for_warm_hint(fx.principal.tenant(), "bucket", "auto-gd")
        .await;
    assert!(
        fx.api
            .cached_group_directory(&fx.record.id.tenant, &fx.record.id.index)
            .is_some()
    );

    let key =
        crate::checkpoint::GroupDirectoryCacheKey::new(&fx.record.id.tenant, &fx.record.id.index);
    let stale_epoch = fx
        .api
        .group_directory_cache
        .read()
        .expect("group directory cache lock")
        .current_epoch(&key);
    let present = fx
        .engine
        .collect_resident_group_directory_members(&fx.shards, 30_000);
    let full = crate::api::expand_resident_group_directory_members(32, present);
    let binding = Api::group_directory_binding_for_record(&fx.record);

    // Tenant eviction clears cached directory and advances fencing epoch.
    fx.api.evict_tenant_cache(fx.principal.tenant());
    assert!(
        fx.api
            .cached_group_directory(&fx.record.id.tenant, &fx.record.id.index)
            .is_none()
    );

    // Pre-eviction refresh attempt must be fenced and must not repopulate.
    let err = fx
        .api
        .refresh_group_directory_from_member_summaries_at_epoch(
            binding.clone(),
            16,
            &full,
            2_000,
            stale_epoch,
        )
        .unwrap_err();
    assert!(matches!(err, Error::Fenced));
    assert!(
        fx.api
            .cached_group_directory(&fx.record.id.tenant, &fx.record.id.index)
            .is_none()
    );

    // Fresh post-eviction refresh succeeds and index invalidation fences again.
    let new_epoch = fx
        .api
        .group_directory_cache
        .read()
        .expect("group directory cache lock")
        .current_epoch(&key);
    assert_ne!(new_epoch, stale_epoch);
    assert!(
        fx.api
            .refresh_group_directory_from_member_summaries_at_epoch(
                binding.clone(),
                16,
                &full,
                2_100,
                new_epoch,
            )
            .is_ok()
    );
    fx.api
        .invalidate_cached_group_directory(&fx.record.id.tenant, &fx.record.id.index);
    assert!(
        fx.api
            .cached_group_directory(&fx.record.id.tenant, &fx.record.id.index)
            .is_none()
    );
    let err2 = fx
        .api
        .refresh_group_directory_from_member_summaries_at_epoch(
            binding, 16, &full, 2_200, new_epoch,
        )
        .unwrap_err();
    assert!(matches!(err2, Error::Fenced));
    assert_eq!(
        fx.api
            .group_directory_refresh_in_flight
            .load(std::sync::atomic::Ordering::Acquire),
        0
    );
}

#[derive(Debug, Default)]
struct FreshnessTestCounters {
    snapshot_calls: std::sync::atomic::AtomicUsize,
    freshness_gets: std::sync::atomic::AtomicUsize,
    pause_snapshot: std::sync::atomic::AtomicBool,
    snapshot_entered: tokio::sync::Notify,
    snapshot_release: tokio::sync::Notify,
}

impl FreshnessTestCounters {
    fn reset(&self) {
        self.snapshot_calls
            .store(0, std::sync::atomic::Ordering::SeqCst);
        self.freshness_gets
            .store(0, std::sync::atomic::Ordering::SeqCst);
    }

    fn snapshot_calls(&self) -> usize {
        self.snapshot_calls
            .load(std::sync::atomic::Ordering::SeqCst)
    }

    fn freshness_gets(&self) -> usize {
        self.freshness_gets
            .load(std::sync::atomic::Ordering::SeqCst)
    }
}

#[derive(Debug)]
struct FreshnessCountingStore {
    inner: Arc<object_store::memory::InMemory>,
    counters: Arc<FreshnessTestCounters>,
}

impl std::fmt::Display for FreshnessCountingStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FreshnessCountingStore")
    }
}

#[async_trait::async_trait]
impl object_store::ObjectStore for FreshnessCountingStore {
    async fn put_opts(
        &self,
        location: &object_store::path::Path,
        payload: object_store::PutPayload,
        opts: object_store::PutOptions,
    ) -> object_store::Result<object_store::PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &object_store::path::Path,
        opts: object_store::PutMultipartOptions,
    ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &object_store::path::Path,
        opts: object_store::GetOptions,
    ) -> object_store::Result<object_store::GetResult> {
        let is_head = opts.head;
        let res = self.inner.get_opts(location, opts).await?;
        if !is_head && location.as_ref().contains("/snapshot-freshness/") {
            self.counters
                .freshness_gets
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
        Ok(res)
    }

    async fn get_ranges(
        &self,
        location: &object_store::path::Path,
        ranges: &[std::ops::Range<u64>],
    ) -> object_store::Result<Vec<bytes::Bytes>> {
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<
            'static,
            object_store::Result<object_store::path::Path>,
        >,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> object_store::Result<object_store::ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &object_store::path::Path,
        to: &object_store::path::Path,
        opts: object_store::CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, opts).await
    }
}

struct FreshnessCountingMetadata {
    inner: Arc<crate::metadata::memory::MemoryMetadata>,
    counters: Arc<FreshnessTestCounters>,
}

#[async_trait::async_trait]
impl crate::metadata::Metadata for FreshnessCountingMetadata {
    fn freshness_write_fence(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
    ) -> Option<Arc<tokio::sync::RwLock<()>>> {
        self.inner.freshness_write_fence(tenant, bucket, name)
    }

    async fn create_index(&self, id: &IndexId, schema: &crate::model::IndexSchema) -> Result<()> {
        self.inner.create_index(id, schema).await
    }

    async fn schema(&self, id: &IndexId) -> Result<crate::model::IndexSchema> {
        self.inner.schema(id).await
    }

    async fn claim_writer(&self, id: &IndexId, owner: &str) -> Result<crate::model::WriterToken> {
        self.inner.claim_writer(id, owner).await
    }

    async fn ensure_api_writer(
        &self,
        id: &IndexId,
        owner: &str,
    ) -> Result<crate::model::WriterToken> {
        self.inner.ensure_api_writer(id, owner).await
    }

    async fn assigned_api_writer(
        &self,
        id: &IndexId,
        expected: &crate::model::WriterToken,
        successor: &str,
    ) -> Result<crate::model::WriterToken> {
        self.inner
            .assigned_api_writer(id, expected, successor)
            .await
    }

    async fn claim_writer_for_fence_epochs(
        &self,
        id: &IndexId,
        owner: &str,
        required: s3v_commit::WriterFenceEpochs,
    ) -> Result<crate::model::WriterToken> {
        self.inner
            .claim_writer_for_fence_epochs(id, owner, required)
            .await
    }

    async fn lookup_request(
        &self,
        id: &IndexId,
        request_id: &str,
        digest: &str,
    ) -> Result<Option<crate::model::CommitToken>> {
        self.inner.lookup_request(id, request_id, digest).await
    }

    async fn commit(
        &self,
        request: crate::metadata::CommitRequest<'_>,
    ) -> Result<crate::model::CommitToken> {
        self.inner.commit(request).await
    }

    async fn snapshot(&self, id: &IndexId) -> Result<Snapshot> {
        use std::sync::atomic::Ordering;
        self.counters.snapshot_calls.fetch_add(1, Ordering::SeqCst);
        if self.counters.pause_snapshot.load(Ordering::SeqCst) {
            self.counters.snapshot_entered.notify_waiters();
            while self.counters.pause_snapshot.load(Ordering::SeqCst) {
                let notified = self.counters.snapshot_release.notified();
                if !self.counters.pause_snapshot.load(Ordering::SeqCst) {
                    break;
                }
                notified.await;
            }
        }
        self.inner.snapshot(id).await
    }
}

#[tokio::test]
async fn freshness_authority_end_to_end_post_ttl_and_write_fencing() {
    use crate::api::ApiConfig;
    use crate::api::native::{
        NamespaceRef, NativeApi, NativeQueryMode, NativeQueryOptions, NativeQueryRequest,
    };
    use crate::metadata::Metadata;
    use crate::model::{Document, IndexSchema, Metric};
    use crate::query::Filter;
    use s3v_catalog::Catalog;
    use std::sync::atomic::Ordering;

    const SHARD_COUNT: usize = 32;
    let counters = Arc::new(FreshnessTestCounters::default());
    let inner_store = Arc::new(object_store::memory::InMemory::new());
    let counting_store = Arc::new(FreshnessCountingStore {
        inner: inner_store,
        counters: counters.clone(),
    });
    let blobs = Arc::new(
        crate::storage::ObjectStoreBlob::with_limits(
            counting_store.clone(),
            64,
            Duration::from_secs(5),
        )
        .unwrap(),
    );
    let inner_meta = Arc::new(crate::metadata::memory::MemoryMetadata::default());
    let counting_meta = Arc::new(FreshnessCountingMetadata {
        inner: inner_meta.clone(),
        counters: counters.clone(),
    });
    let catalog = Arc::new(crate::catalog::MemoryCatalog::new(inner_meta.clone()));
    let writer_engine = Arc::new(
        Engine::with_limits_and_metrics(
            inner_meta.clone(),
            blobs.clone(),
            crate::engine::EngineLimits {
                cpu_tasks: 8,
                background_operations: 8,
                ..crate::engine::EngineLimits::default()
            },
            Arc::new(crate::metrics::Metrics::default()),
        )
        .unwrap()
        .with_vector_only_checkpoints(true)
        .with_centroid_blocks(true),
    );
    let reader_engine = Arc::new(
        Engine::with_limits_and_metrics(
            counting_meta.clone(),
            blobs.clone(),
            crate::engine::EngineLimits {
                cpu_tasks: 8,
                background_operations: 8,
                ..crate::engine::EngineLimits::default()
            },
            Arc::new(crate::metrics::Metrics::default()),
        )
        .unwrap()
        .with_checkpoint_cache(64 * 1024 * 1024)
        .with_vector_only_checkpoints(true)
        .with_centroid_blocks(true)
        .with_centroid_probes(4),
    );
    let principal = Principal::local("fresh-e2e-tenant".into()).unwrap();
    let schema = IndexSchema {
        version: 1,
        dimension: 4,
        metric: Metric::Cosine,
    };
    catalog
        .create_bucket(principal.tenant(), "bucket")
        .await
        .unwrap();
    let record = catalog
        .create_sharded_index(
            principal.tenant(),
            "bucket",
            "fresh-idx",
            &schema,
            Vec::new(),
            SHARD_COUNT,
        )
        .await
        .unwrap();
    let shards = record.effective_shards().to_vec();
    let results: Vec<(usize, Snapshot)> = futures::stream::iter(shards.iter().cloned().enumerate())
        .map(|(i, shard_id)| {
            let writer_engine = writer_engine.clone();
            let inner_meta = inner_meta.clone();
            let principal = principal.clone();
            let schema = schema.clone();
            async move {
                writer_engine
                    .create_index(&principal, &shard_id, &schema)
                    .await
                    .unwrap();
                let writer = writer_engine
                    .claim_writer(&principal, &shard_id, "w-fresh")
                    .await
                    .unwrap();
                let mut mutations = Vec::with_capacity(s3v_index::MIN_RECORDS);
                for d in 0..s3v_index::MIN_RECORDS {
                    let mut meta = BTreeMap::new();
                    meta.insert("shard_id".into(), serde_json::json!(i as i64));
                    mutations.push(Mutation::Upsert {
                        document: Document {
                            key: format!("s{i}-doc-{d:04}"),
                            vector: vec![1.0, (d % 13) as f32 * 0.01, 0.0, 0.0],
                            metadata: meta,
                            text: None,
                        },
                    });
                }
                for (chunk_idx, chunk) in mutations.chunks(256).enumerate() {
                    writer_engine
                        .apply(
                            &principal,
                            &shard_id,
                            &writer,
                            &format!("fresh-req-{i}-{chunk_idx}"),
                            chunk.to_vec(),
                        )
                        .await
                        .unwrap();
                }
                writer_engine
                    .checkpoint(&principal, &shard_id, &writer, 0)
                    .await
                    .unwrap();
                (i, inner_meta.snapshot(&shard_id).await.unwrap())
            }
        })
        .buffer_unordered(8)
        .collect()
        .await;

    let api = Arc::new(
        Api::new(
            reader_engine.clone(),
            catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-fresh".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true)
        .with_freshness_authority_enabled(true),
    );
    let native = NativeApi::new(api.clone());
    let ns_ref = NamespaceRef {
        namespace: "bucket".into(),
        index: "fresh-idx".into(),
    };

    // (a) Prewarm all 32 shards (populates snapshot + checkpoint summary caches),
    // build GroupDirectory, then backdate resident snapshots as expired (10s old).
    for (i, snap) in &results {
        reader_engine.seed_cached_eventual_snapshot_for_test(&shards[*i], snap.clone());
        assert!(reader_engine.prewarm_index_from_storage(&shards[*i]).await);
    }
    let members = reader_engine.collect_resident_group_directory_members(&shards, 3_600_000);
    assert_eq!(members.len(), SHARD_COUNT);
    let gd_binding = Api::group_directory_binding_for_record(&record);
    api.refresh_group_directory_from_member_summaries(gd_binding, 16, &members, 1_000)
        .unwrap();
    reader_engine.backdate_eventual_snapshot_timestamps(Duration::from_secs(10));

    // Publish authoritative FreshnessHead (all 32 shards clean).
    let pub_res = native
        .publish_freshness_authority(&principal, &ns_ref)
        .await
        .unwrap();
    assert_eq!(pub_res.shard_count, SHARD_COUNT);
    assert_eq!(pub_res.active_shards, 0);
    assert_eq!(pub_res.clean_shards, SHARD_COUNT);

    let filter_s0 = Filter::Eq {
        field: "shard_id".into(),
        value: serde_json::json!(0),
    };
    let make_req = |filter: Option<Filter>| NativeQueryRequest {
        namespace: ns_ref.clone(),
        mode: NativeQueryMode::Vector,
        vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
        text_query: None,
        top_k: 4,
        filter,
        fusion: crate::text::FusionStrategy::default(),
        include_vector: false,
        include_metadata: true,
        include_text: false,
    };

    // (b1) First post-TTL selective_shard0 loads head + bitmap (2 GETs), 0 snapshot GETs.
    counters.reset();
    let resp1 = native
        .query_with_options(
            &principal,
            make_req(Some(filter_s0.clone())),
            NativeQueryOptions {
                consistency: ReadConsistency::Eventual {
                    max_staleness_ms: 500,
                },
                explain: true,
                ..NativeQueryOptions::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(
        counters.snapshot_calls(),
        0,
        "must issue 0 per-shard snapshot GETs"
    );
    assert_eq!(
        counters.freshness_gets(),
        2,
        "first refresh fetches head + bitmap"
    );
    assert!(!resp1.hits.is_empty());
    assert!(resp1.hits.iter().all(|h| h.key.starts_with("s0-")));
    if let Some(ex) = resp1.explain.as_ref() {
        assert_eq!(ex.observed.eligible_shards, 1);
        assert_eq!(ex.observed.pruned_empty_shards, 31);
    }

    // (c) Within TTL: brand-new filter (shard_id == 1) AND unfiltered query use 0 GETs.
    let filter_s1 = Filter::Eq {
        field: "shard_id".into(),
        value: serde_json::json!(1),
    };
    counters.reset();
    let resp_s1 = native
        .query_with_options(
            &principal,
            make_req(Some(filter_s1)),
            NativeQueryOptions {
                consistency: ReadConsistency::Eventual {
                    max_staleness_ms: 500,
                },
                explain: true,
                ..NativeQueryOptions::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(counters.snapshot_calls(), 0);
    assert_eq!(counters.freshness_gets(), 0);
    assert!(resp_s1.hits.iter().all(|h| h.key.starts_with("s1-")));
    if let Some(ex) = resp_s1.explain.as_ref() {
        assert_eq!(ex.observed.eligible_shards, 1);
        assert_eq!(ex.observed.pruned_empty_shards, 31);
    }
    counters.reset();
    let resp_unfiltered = native
        .query_with_options(
            &principal,
            make_req(None),
            NativeQueryOptions {
                consistency: ReadConsistency::Eventual {
                    max_staleness_ms: 500,
                },
                ..NativeQueryOptions::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(counters.snapshot_calls(), 0);
    assert_eq!(counters.freshness_gets(), 0);
    assert_eq!(resp_unfiltered.hits.len(), 4);

    // (b2) Second post-TTL refresh reuses cached bitmap (1 head GET), 0 snapshot GETs.
    tokio::time::sleep(Duration::from_millis(130)).await;
    counters.reset();
    let resp2 = native
        .query_with_options(
            &principal,
            make_req(Some(filter_s0)),
            NativeQueryOptions {
                consistency: ReadConsistency::Eventual {
                    max_staleness_ms: 100,
                },
                explain: true,
                ..NativeQueryOptions::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(counters.snapshot_calls(), 0);
    assert_eq!(
        counters.freshness_gets(),
        1,
        "unchanged head must reuse bitmap"
    );
    assert!(resp2.hits.iter().all(|h| h.key.starts_with("s0-")));
    if let Some(ex) = resp2.explain.as_ref() {
        assert_eq!(ex.observed.eligible_shards, 1);
        assert_eq!(ex.observed.pruned_empty_shards, 31);
    }

    // (d) Mutate shard 17 via write_mutations_sharded -> marks shard 17 active before write.
    let mut late_meta = BTreeMap::new();
    late_meta.insert("shard_id".into(), serde_json::json!(17_i64));
    let late_doc = Document {
        key: "s17-late-fresh-doc".into(),
        vector: vec![1.0, 0.0, 0.0, 0.0],
        metadata: late_meta,
        text: None,
    };
    let mut write_res = None;
    for candidate_idx in 0..1000 {
        let candidate_key = format!("late-key-{candidate_idx}");
        if s3v_format::shard_for_key(&candidate_key, SHARD_COUNT) == 17 {
            let mut doc = late_doc.clone();
            doc.key = candidate_key.clone();
            let writer_api = Api::new(
                writer_engine.clone(),
                catalog.clone(),
                ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "w-fresh".into(),
                },
            )
            .unwrap()
            .with_group_directory_enabled(true)
            .with_freshness_authority_enabled(true);
            super::write_mutations_sharded(
                &writer_api,
                &principal,
                &record,
                "late-mut-17",
                vec![Mutation::Upsert { document: doc }],
                false,
                true,
            )
            .await
            .unwrap();
            write_res = Some(candidate_key);
            break;
        }
    }
    let late_key = write_res.expect("found key hashing to shard 17");
    let binding = Api::freshness_binding_for_record(&record);
    let incarnation = Api::freshness_incarnation_for_record(&record);
    let (head_after_write, _) = crate::checkpoint::snapshot_freshness::load_freshness_head(
        blobs.as_ref(),
        &binding.tenant,
        &binding.logical_index,
    )
    .await
    .unwrap()
    .expect("head exists");
    let bitmap_after_write = crate::checkpoint::snapshot_freshness::load_freshness_bitmap(
        blobs.as_ref(),
        &binding,
        head_after_write.epoch,
        &head_after_write.bitmap_ref,
    )
    .await
    .unwrap();
    assert!(
        bitmap_after_write.active_writer_mask().contains(17),
        "shard 17 must be marked active before write"
    );
    assert!(
        !bitmap_after_write.active_writer_mask().contains(0),
        "unrelated shard 0 must stay clean"
    );

    // Post-TTL eventual query sees the new doc on shard 17 while keeping group 0 pruned.
    let filter_s17 = Filter::Eq {
        field: "shard_id".into(),
        value: serde_json::json!(17),
    };
    tokio::time::sleep(Duration::from_millis(130)).await;
    counters.reset();
    let resp_s17 = native
        .query_with_options(
            &principal,
            make_req(Some(filter_s17.clone())),
            NativeQueryOptions {
                consistency: ReadConsistency::Eventual {
                    max_staleness_ms: 100,
                },
                ..NativeQueryOptions::default()
            },
        )
        .await
        .unwrap();
    assert!(
        resp_s17.hits.iter().any(|h| h.key == late_key),
        "post-TTL eventual query must observe mutated shard 17 doc"
    );

    // (e) Strong read immediately sees mutated doc bypassing IndexFreshnessCache.
    let resp_strong = native
        .query_with_options(
            &principal,
            make_req(Some(filter_s17)),
            NativeQueryOptions {
                consistency: ReadConsistency::Strong,
                ..NativeQueryOptions::default()
            },
        )
        .await
        .unwrap();
    assert!(resp_strong.hits.iter().any(|h| h.key == late_key));

    // (f) Concurrent cas_mark_shards_active during publish_freshness_authority fails with GenerationConflict.
    counters.pause_snapshot.store(true, Ordering::SeqCst);
    let native_pub = NativeApi::new(api.clone());
    let principal_pub = principal.clone();
    let ns_pub = ns_ref.clone();
    let pub_task = tokio::spawn(async move {
        native_pub
            .publish_freshness_authority(&principal_pub, &ns_pub)
            .await
    });
    tokio::time::timeout(Duration::from_secs(5), counters.snapshot_entered.notified())
        .await
        .expect("publish entered snapshot scan");
    crate::checkpoint::snapshot_freshness::cas_mark_shards_active(
        blobs.as_ref(),
        &binding,
        &incarnation,
        &[5],
        2_000,
    )
    .await
    .unwrap();
    counters.pause_snapshot.store(false, Ordering::SeqCst);
    counters.snapshot_release.notify_waiters();
    let conflict = pub_task.await.unwrap().unwrap_err();
    assert!(
        matches!(conflict, Error::GenerationConflict),
        "expected GenerationConflict, got {conflict:?}"
    );
}

#[tokio::test]
async fn freshness_publish_waits_for_paused_writer_and_preserves_dirty_bit() {
    use crate::api::ApiConfig;
    use crate::api::native::{
        NamespaceRef, NativeApi, NativeQueryMode, NativeQueryOptions, NativeQueryRequest,
    };
    use crate::checkpoint::snapshot_freshness::{
        cas_mark_shards_active, load_freshness_bitmap, load_freshness_head,
    };
    use crate::model::Document;
    use crate::query::Filter;

    for scenario in ["clean_shard", "already_active_shard", "absent_head"] {
        let tenant = format!("fresh-c1-{scenario}");
        let fx = setup_auto_gd_fixture(&tenant, 32).await;
        let blobs = fx.engine.blob_store();
        let binding = Api::freshness_binding_for_record(&fx.record);
        let incarnation = Api::freshness_incarnation_for_record(&fx.record);
        let ns_ref = NamespaceRef {
            namespace: "bucket".into(),
            index: "auto-gd".into(),
        };
        let enabled_api = Arc::new(
            Api::new(
                fx.writer_engine.clone(),
                fx.catalog.clone(),
                ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "w-auto-gd".into(),
                },
            )
            .unwrap()
            .with_group_directory_enabled(true)
            .with_freshness_authority_enabled(true),
        );
        let native_pub = NativeApi::new(enabled_api.clone());

        if scenario != "absent_head" {
            let pub0 = native_pub
                .publish_freshness_authority(&fx.principal, &ns_ref)
                .await
                .unwrap();
            assert_eq!(
                pub0.active_shards, 0,
                "{scenario}: initial head must be clean"
            );
        }
        if scenario == "already_active_shard" {
            cas_mark_shards_active(blobs, &binding, &incarnation, &[7], 1_500)
                .await
                .unwrap();
        }

        // Find a key hashing to shard 7.
        let key7 = (0..2000)
            .map(|i| format!("c1-{scenario}-{i}"))
            .find(|k| s3v_format::shard_for_key(k, 32) == 7)
            .expect("key hashing to shard 7");
        let mut meta = BTreeMap::new();
        meta.insert("tag".into(), serde_json::json!("gamma_c1"));
        let doc = Document {
            key: key7.clone(),
            vector: vec![0.5, 0.5, 0.0, 0.0],
            metadata: meta,
            text: None,
        };

        let pause = super::mutations::FreshnessPostMarkPause::new();
        let pause_writer = pause.clone();
        let writer_api = enabled_api.clone();
        let principal_w = fx.principal.clone();
        let record_w = fx.record.clone();
        let writer_task = tokio::spawn(super::mutations::FRESHNESS_POST_MARK_HOOK.scope(
            pause_writer,
            async move {
                super::write_mutations_sharded(
                    &writer_api,
                    &principal_w,
                    &record_w,
                    "c1-mut-7",
                    vec![Mutation::Upsert { document: doc }],
                    false,
                    true,
                )
                .await
            },
        ));

        tokio::time::timeout(Duration::from_secs(5), pause.entered.notified())
            .await
            .expect("writer paused after freshness mark");

        // Publisher must wait on freshness_write_fence until writer finishes committing.
        let pub_api = enabled_api.clone();
        let principal_p = fx.principal.clone();
        let ns_p = ns_ref.clone();
        let pub_task = tokio::spawn(async move {
            NativeApi::new(pub_api)
                .publish_freshness_authority(&principal_p, &ns_p)
                .await
        });
        tokio::task::yield_now().await;
        assert!(
            !pub_task.is_finished(),
            "{scenario}: publisher must block on writer holding freshness_write_fence"
        );

        pause.release();
        writer_task.await.unwrap().unwrap();
        let pub_res = pub_task.await.unwrap().unwrap();
        assert!(
            pub_res.active_shards >= 1,
            "{scenario}: publisher must observe uncompacted WAL on shard 7"
        );

        let (head, _) = load_freshness_head(blobs, &binding.tenant, &binding.logical_index)
            .await
            .unwrap()
            .expect("head exists");
        let bitmap = load_freshness_bitmap(blobs, &binding, head.epoch, &head.bitmap_ref)
            .await
            .unwrap();
        assert!(
            bitmap.active_writer_mask().contains(7),
            "{scenario}: shard 7 must remain active after publication"
        );

        // Expire resident snapshots and confirm eventual filtered query sees the new doc.
        fx.engine
            .backdate_eventual_snapshot_timestamps(Duration::from_secs(10));
        let reader_api = Arc::new(
            Api::new(
                fx.engine.clone(),
                fx.catalog.clone(),
                ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "r-c1".into(),
                },
            )
            .unwrap()
            .with_group_directory_enabled(true)
            .with_freshness_authority_enabled(true),
        );
        let resp = NativeApi::new(reader_api)
            .query_with_options(
                &fx.principal,
                NativeQueryRequest {
                    namespace: ns_ref,
                    mode: NativeQueryMode::Vector,
                    vector: Some(vec![0.5, 0.5, 0.0, 0.0]),
                    text_query: None,
                    top_k: 4,
                    filter: Some(Filter::Eq {
                        field: "tag".into(),
                        value: serde_json::json!("gamma_c1"),
                    }),
                    fusion: crate::text::FusionStrategy::default(),
                    include_vector: false,
                    include_metadata: true,
                    include_text: false,
                },
                NativeQueryOptions {
                    consistency: ReadConsistency::Eventual {
                        max_staleness_ms: 500,
                    },
                    ..NativeQueryOptions::default()
                },
            )
            .await
            .unwrap();
        assert!(
            resp.hits.iter().any(|h| h.key == key7),
            "{scenario}: eventual query must observe mutated doc on shard 7"
        );
    }
}

#[tokio::test]
async fn verified_group_directory_fast_path_no_deadlock_and_epoch_fenced() {
    use crate::query::Filter;

    let fx = setup_auto_gd_fixture("gd-h1-m1-tenant", 32).await;
    for shard_id in &fx.shards {
        assert!(fx.engine.prewarm_index_from_storage(shard_id).await);
    }
    let members = fx
        .engine
        .collect_resident_group_directory_members(&fx.shards, 30_000);
    let binding = Api::group_directory_binding_for_record(&fx.record);
    fx.api
        .refresh_group_directory_from_member_summaries(binding.clone(), 16, &members, 1_000)
        .unwrap();

    // Populate verified view + eligibility cache.
    let view = fx
        .api
        .get_or_build_verified_group_directory_view(&fx.record, 30_000)
        .expect("verified view");
    let filter_beta = Filter::Eq {
        field: "tag".into(),
        value: serde_json::json!("beta"),
    };
    let (elig, _) = ShardFilterEligibility::from_verified_view_and_cache_with_freshness_proof(
        &fx.engine,
        &fx.shards,
        30_000,
        &filter_beta,
        &view,
        &fx.api.filter_eligibility_cache,
        None,
    )
    .expect("eligibility miss populates cache");
    assert_eq!(elig.eligible_count(), 16);

    // Concurrent loader + fast-path query loop must complete within deadline (no lock inversion).
    let api_q = fx.api.clone();
    let rec_q = fx.record.clone();
    let query_task = tokio::spawn(async move {
        for _ in 0..200 {
            let _ = api_q.get_or_build_verified_group_directory_view(&rec_q, 30_000);
            tokio::task::yield_now().await;
        }
    });
    let api_l = fx.api.clone();
    let members_l = members.clone();
    let binding_l = binding.clone();
    let loader_task = tokio::spawn(async move {
        for step in 0..200u64 {
            let _ = api_l.refresh_group_directory_from_member_summaries(
                binding_l.clone(),
                16,
                &members_l,
                2_000 + step,
            );
            tokio::task::yield_now().await;
        }
    });
    tokio::time::timeout(Duration::from_secs(5), async {
        query_task.await.unwrap();
        loader_task.await.unwrap();
    })
    .await
    .expect("verified view fast path and loader must not deadlock");

    // Mutate snapshot cache epoch between view capture and eligibility cache hit -> must fail closed.
    let stale_view = fx
        .api
        .get_or_build_verified_group_directory_view(&fx.record, 30_000)
        .expect("fresh verified view");
    let _ = ShardFilterEligibility::from_verified_view_and_cache_with_freshness_proof(
        &fx.engine,
        &fx.shards,
        30_000,
        &filter_beta,
        &stale_view,
        &fx.api.filter_eligibility_cache,
        None,
    )
    .expect("cache populated");
    fx.engine
        .backdate_eventual_snapshot_timestamps(Duration::from_secs(1));
    use crate::metadata::Metadata;
    let snap0 = fx.metadata.snapshot(&fx.shards[0]).await.unwrap();
    let mut bumped = snap0.clone();
    bumped.cursor = bumped.cursor.saturating_add(1);
    fx.engine
        .seed_cached_eventual_snapshot_for_test(&fx.shards[0], bumped);
    assert!(
        ShardFilterEligibility::from_verified_view_and_cache_with_freshness_proof(
            &fx.engine,
            &fx.shards,
            30_000,
            &filter_beta,
            &stale_view,
            &fx.api.filter_eligibility_cache,
            None,
        )
        .is_none(),
        "eligibility cache hit must fail closed after content_epoch change"
    );
}

#[tokio::test]
async fn disabled_freshness_authority_blocks_publish_and_marks_all_active_on_first_write() {
    use crate::api::ApiConfig;
    use crate::api::native::{NamespaceRef, NativeApi};
    use crate::checkpoint::snapshot_freshness::{load_freshness_bitmap, load_freshness_head};
    use crate::model::Document;

    let fx = setup_auto_gd_fixture("fresh-h2-tenant", 32).await;
    let ns_ref = NamespaceRef {
        namespace: "bucket".into(),
        index: "auto-gd".into(),
    };
    let enabled_api = Arc::new(
        Api::new(
            fx.writer_engine.clone(),
            fx.catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-auto-gd".into(),
            },
        )
        .unwrap()
        .with_freshness_authority_enabled(true),
    );
    let pub0 = NativeApi::new(enabled_api)
        .publish_freshness_authority(&fx.principal, &ns_ref)
        .await
        .unwrap();
    assert_eq!(pub0.active_shards, 0);

    let disabled_api = Arc::new(
        Api::new(
            fx.writer_engine.clone(),
            fx.catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-auto-gd".into(),
            },
        )
        .unwrap()
        .with_freshness_authority_enabled(false),
    );
    let disabled_err = NativeApi::new(disabled_api.clone())
        .publish_freshness_authority(&fx.principal, &ns_ref)
        .await
        .unwrap_err();
    assert!(matches!(disabled_err, Error::Invalid(_)));

    // First write on a disabled writer must mark ALL shards active in the existing head.
    super::write_mutations_sharded(
        &disabled_api,
        &fx.principal,
        &fx.record,
        "disabled-mut-1",
        vec![Mutation::Upsert {
            document: Document {
                key: "disabled-doc-1".into(),
                vector: vec![1.0, 0.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        }],
        false,
        true,
    )
    .await
    .unwrap();

    let binding = Api::freshness_binding_for_record(&fx.record);
    let (head, _) = load_freshness_head(
        fx.engine.blob_store(),
        &binding.tenant,
        &binding.logical_index,
    )
    .await
    .unwrap()
    .expect("head exists");
    let bitmap = load_freshness_bitmap(
        fx.engine.blob_store(),
        &binding,
        head.epoch,
        &head.bitmap_ref,
    )
    .await
    .unwrap();
    assert_eq!(
        bitmap.active_writer_mask().count_ones(),
        32,
        "disabled writer must mark all shards active before writing under an existing head"
    );

    // Checkpoint the mutated shard so the subsequent publish establishes an all-clean head.
    let s1 = s3v_format::shard_for_key("disabled-doc-1", 32);
    let shard1_id = fx.record.effective_shards()[s1].clone();
    let w1 = fx
        .writer_engine
        .claim_writer(&fx.principal, &shard1_id, "w-auto-gd")
        .await
        .unwrap();
    fx.writer_engine
        .checkpoint(&fx.principal, &shard1_id, &w1, 1)
        .await
        .unwrap();

    // Publish a fresh clean head between writes on a separate enabled API instance.
    let enabled_api2 = Arc::new(
        Api::new(
            fx.writer_engine.clone(),
            fx.catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-auto-gd".into(),
            },
        )
        .unwrap()
        .with_freshness_authority_enabled(true),
    );
    let pub1 = NativeApi::new(enabled_api2)
        .publish_freshness_authority(&fx.principal, &ns_ref)
        .await
        .unwrap();
    assert_eq!(pub1.active_shards, 0);

    // Immediate second write on the disabled writer must re-check and mark all shards active.
    super::write_mutations_sharded(
        &disabled_api,
        &fx.principal,
        &fx.record,
        "disabled-mut-2",
        vec![Mutation::Upsert {
            document: Document {
                key: "disabled-doc-2".into(),
                vector: vec![0.0, 1.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        }],
        false,
        true,
    )
    .await
    .unwrap();
    let (head2, _) = load_freshness_head(
        fx.engine.blob_store(),
        &binding.tenant,
        &binding.logical_index,
    )
    .await
    .unwrap()
    .expect("head exists after second disabled write");
    let bitmap2 = load_freshness_bitmap(
        fx.engine.blob_store(),
        &binding,
        head2.epoch,
        &head2.bitmap_ref,
    )
    .await
    .unwrap();
    assert_eq!(
        bitmap2.active_writer_mask().count_ones(),
        32,
        "disabled writer must re-mark all shards active after intervening clean publish"
    );
}

struct ObjectFreshnessNode {
    metadata: Arc<crate::metadata::object::ObjectMetadata>,
    engine: Arc<Engine>,
    api: Arc<Api>,
}

struct ObjectFreshnessCluster {
    store: Arc<dyn object_store::ObjectStore>,
    blobs: Arc<crate::storage::ObjectStoreBlob>,
    bucket_prefix: String,
    principal: Principal,
    ns_ref: crate::api::native::NamespaceRef,
    record: IndexRecord,
}

impl ObjectFreshnessCluster {
    async fn new(tenant: &str, shard_count: usize) -> Self {
        let store: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let blobs =
            Arc::new(crate::storage::ObjectStoreBlob::new(store.clone()).with_conditional_blobs());
        let bucket_prefix = format!("obj-fresh-{tenant}");
        let principal = Principal::local(tenant.into()).unwrap();
        let ns_ref = crate::api::native::NamespaceRef {
            namespace: "bucket".into(),
            index: "docs".into(),
        };
        let bootstrap_meta = Arc::new(
            crate::metadata::object::ObjectMetadata::new(store.clone(), &bucket_prefix, None)
                .unwrap(),
        );
        let bootstrap_cat = Arc::new(
            crate::catalog::ObjectCatalog::new(
                store.clone(),
                &bucket_prefix,
                None,
                bootstrap_meta.clone(),
            )
            .unwrap(),
        );
        let bootstrap_eng = Arc::new(Engine::new(bootstrap_meta, blobs.clone()));
        let bootstrap_api = Arc::new(
            Api::new(
                bootstrap_eng,
                bootstrap_cat,
                crate::api::ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "bootstrap-owner".into(),
                },
            )
            .unwrap()
            .with_group_directory_enabled(true)
            .with_freshness_authority_enabled(true),
        );
        let record = crate::api::native::NativeApi::new(bootstrap_api)
            .create_namespace_with_shards(
                &principal,
                &ns_ref,
                &crate::model::IndexSchema {
                    version: crate::model::FORMAT_VERSION,
                    dimension: 4,
                    metric: crate::model::Metric::Cosine,
                },
                Vec::new(),
                Some(shard_count),
            )
            .await
            .unwrap();
        Self {
            store,
            blobs,
            bucket_prefix,
            principal,
            ns_ref,
            record,
        }
    }

    fn open_node(&self, enabled: bool, writer_owner: &str) -> ObjectFreshnessNode {
        let metadata = Arc::new(
            crate::metadata::object::ObjectMetadata::new(
                self.store.clone(),
                &self.bucket_prefix,
                None,
            )
            .unwrap(),
        );
        let catalog = Arc::new(
            crate::catalog::ObjectCatalog::new(
                self.store.clone(),
                &self.bucket_prefix,
                None,
                metadata.clone(),
            )
            .unwrap(),
        );
        let engine = Arc::new(Engine::new(metadata.clone(), self.blobs.clone()));
        let api = Arc::new(
            Api::new(
                engine.clone(),
                catalog,
                crate::api::ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: writer_owner.into(),
                },
            )
            .unwrap()
            .with_group_directory_enabled(true)
            .with_freshness_authority_enabled(enabled),
        );
        ObjectFreshnessNode {
            metadata,
            engine,
            api,
        }
    }
}

impl ObjectFreshnessNode {
    async fn seed_and_checkpoint_all_shards(
        &self,
        cluster: &ObjectFreshnessCluster,
        writer_owner: &str,
    ) {
        use crate::metadata::Metadata;
        use crate::model::Document;
        let shards = cluster.record.effective_shards();
        for (idx, shard_id) in shards.iter().enumerate() {
            let key = (0..2000)
                .map(|i| format!("seed-s{idx}-{i}"))
                .find(|k| s3v_format::shard_for_key(k, shards.len()) == idx)
                .expect("seed key for shard");
            let tok = self
                .metadata
                .ensure_api_writer(shard_id, writer_owner)
                .await
                .unwrap();
            let snap = self.metadata.snapshot(shard_id).await.unwrap();
            let expected_gen = snap.manifest.as_ref().map_or(0, |m| m.generation);
            self.engine
                .apply(
                    &cluster.principal,
                    shard_id,
                    &tok,
                    &format!("seed-{idx}"),
                    vec![Mutation::Upsert {
                        document: Document {
                            key,
                            vector: vec![1.0, 0.0, 0.0, 0.0],
                            metadata: BTreeMap::new(),
                            text: None,
                        },
                    }],
                )
                .await
                .unwrap();
            self.engine
                .checkpoint(&cluster.principal, shard_id, &tok, expected_gen)
                .await
                .unwrap();
        }
    }
}

#[tokio::test]
async fn disabled_writer_concurrent_publish_after_mark_re_marks_active_before_apply() {
    use crate::api::native::{NativeApi, NativeQueryMode, NativeQueryOptions, NativeQueryRequest};
    use crate::checkpoint::snapshot_freshness::{load_freshness_bitmap, load_freshness_head};
    use crate::engine::ReadConsistency;
    use crate::model::Document;
    use crate::query::Filter;

    let cluster = ObjectFreshnessCluster::new("fresh-cross-post-mark", 4).await;
    let pub_node = cluster.open_node(true, "w-fresh");
    pub_node
        .seed_and_checkpoint_all_shards(&cluster, "w-fresh")
        .await;
    let disabled_node = cluster.open_node(false, "w-fresh");
    let pub0 = NativeApi::new(pub_node.api.clone())
        .publish_freshness_authority(&cluster.principal, &cluster.ns_ref)
        .await
        .unwrap();
    assert_eq!(pub0.active_shards, 0);

    let key = (0..2000)
        .map(|i| format!("cross-post-mark-{i}"))
        .find(|k| s3v_format::shard_for_key(k, 4) == 2)
        .expect("key hashing to shard 2");
    let mut meta = BTreeMap::new();
    meta.insert("tag".into(), serde_json::json!("cross_post_mark"));
    let doc = Document {
        key: key.clone(),
        vector: vec![0.5, 0.5, 0.0, 0.0],
        metadata: meta,
        text: None,
    };

    let pause = super::mutations::FreshnessPostMarkPause::new();
    let pause_writer = pause.clone();
    let writer_api = disabled_node.api.clone();
    let principal_w = cluster.principal.clone();
    let record_w = cluster.record.clone();
    let writer_task = tokio::spawn(super::mutations::FRESHNESS_POST_MARK_HOOK.scope(
        pause_writer,
        async move {
            super::write_mutations_sharded(
                &writer_api,
                &principal_w,
                &record_w,
                "cross-post-mark-mut",
                vec![Mutation::Upsert { document: doc }],
                false,
                true,
            )
            .await
        },
    ));

    tokio::time::timeout(Duration::from_secs(5), pause.entered.notified())
        .await
        .expect("disabled writer paused after active mark");

    // Separate ObjectMetadata/Engine/Api process publishes a clean head while writer is paused.
    let pub1 = NativeApi::new(pub_node.api.clone())
        .publish_freshness_authority(&cluster.principal, &cluster.ns_ref)
        .await
        .unwrap();
    assert_eq!(pub1.active_shards, 0);

    pause.release();
    writer_task
        .await
        .unwrap()
        .expect("disabled writer must re-mark active after writer resolve and commit");

    let binding = Api::freshness_binding_for_record(&cluster.record);
    let blobs = cluster.blobs.as_ref();
    let (head, _) = load_freshness_head(blobs, &binding.tenant, &binding.logical_index)
        .await
        .unwrap()
        .expect("head exists");
    assert!(
        head.epoch > pub1.epoch,
        "disabled writer must advance head past intervening clean publish ({} > {})",
        head.epoch,
        pub1.epoch
    );
    assert!(!head.publish_fencing);
    let bitmap = load_freshness_bitmap(blobs, &binding, head.epoch, &head.bitmap_ref)
        .await
        .unwrap();
    assert_eq!(
        bitmap.active_writer_mask().count_ones(),
        4,
        "all shards must be active after resumed disabled write"
    );

    let reader_node = cluster.open_node(true, "r-cross-post-mark");
    let resp = NativeApi::new(reader_node.api)
        .query_with_options(
            &cluster.principal,
            NativeQueryRequest {
                namespace: cluster.ns_ref,
                mode: NativeQueryMode::Vector,
                vector: Some(vec![0.5, 0.5, 0.0, 0.0]),
                text_query: None,
                top_k: 4,
                filter: Some(Filter::Eq {
                    field: "tag".into(),
                    value: serde_json::json!("cross_post_mark"),
                }),
                fusion: crate::text::FusionStrategy::default(),
                include_vector: false,
                include_metadata: true,
                include_text: false,
            },
            NativeQueryOptions {
                consistency: ReadConsistency::Eventual {
                    max_staleness_ms: 5_000,
                },
                ..NativeQueryOptions::default()
            },
        )
        .await
        .unwrap();
    assert!(
        resp.hits.iter().any(|h| h.key == key),
        "cold reader must observe doc written after concurrent clean publish"
    );
}

#[tokio::test]
async fn disabled_writer_paused_before_apply_is_fenced_by_concurrent_publish() {
    use crate::api::native::NativeApi;
    use crate::checkpoint::snapshot_freshness::{load_freshness_bitmap, load_freshness_head};
    use crate::model::Document;

    let cluster = ObjectFreshnessCluster::new("fresh-cross-pre-apply", 4).await;
    let pub_node = cluster.open_node(true, "w-fresh");
    pub_node
        .seed_and_checkpoint_all_shards(&cluster, "w-fresh")
        .await;
    let disabled_node = cluster.open_node(false, "w-fresh");
    let pub0 = NativeApi::new(pub_node.api.clone())
        .publish_freshness_authority(&cluster.principal, &cluster.ns_ref)
        .await
        .unwrap();
    assert_eq!(pub0.active_shards, 0);

    let key = (0..2000)
        .map(|i| format!("cross-pre-apply-{i}"))
        .find(|k| s3v_format::shard_for_key(k, 4) == 2)
        .expect("key hashing to shard 2");
    let doc = Document {
        key,
        vector: vec![0.5, 0.5, 0.0, 0.0],
        metadata: BTreeMap::new(),
        text: None,
    };

    let pause = super::mutations::FreshnessPostMarkPause::new();
    let pause_writer = pause.clone();
    let writer_api = disabled_node.api.clone();
    let principal_w = cluster.principal.clone();
    let record_w = cluster.record.clone();
    let writer_task = tokio::spawn(super::mutations::FRESHNESS_PRE_APPLY_HOOK.scope(
        pause_writer,
        async move {
            super::write_mutations_sharded(
                &writer_api,
                &principal_w,
                &record_w,
                "cross-pre-apply-mut",
                vec![Mutation::Upsert { document: doc }],
                false,
                true,
            )
            .await
        },
    ));

    tokio::time::timeout(Duration::from_secs(5), pause.entered.notified())
        .await
        .expect("disabled writer paused before apply");

    // Superseded publisher whose local writer attempt was displaced by disabled_node
    // must fail closed with Error::Fenced rather than publishing over the newer writer.
    let stale_pub_err = NativeApi::new(pub_node.api.clone())
        .publish_freshness_authority(&cluster.principal, &cluster.ns_ref)
        .await
        .expect_err("superseded publisher must fail closed with Error::Fenced");
    assert!(
        matches!(stale_pub_err, Error::Fenced),
        "expected Error::Fenced from superseded publisher, got {stale_pub_err:?}"
    );

    // Fresh publisher process taking over writer_owner claims epoch + 1, fencing
    // the paused disabled writer's token before publishing a clean head.
    let pub_node2 = cluster.open_node(true, "w-fresh");
    let pub1 = NativeApi::new(pub_node2.api.clone())
        .publish_freshness_authority(&cluster.principal, &cluster.ns_ref)
        .await
        .unwrap();
    assert_eq!(pub1.active_shards, 0);

    pause.release();
    let write_err = writer_task
        .await
        .unwrap()
        .expect_err("paused disabled writer must be fenced after concurrent publish");
    assert!(
        matches!(write_err.error.as_ref(), Error::Fenced),
        "expected Error::Fenced, got {:?}",
        write_err.error
    );

    let binding = Api::freshness_binding_for_record(&cluster.record);
    let blobs = cluster.blobs.as_ref();
    let (head, _) = load_freshness_head(blobs, &binding.tenant, &binding.logical_index)
        .await
        .unwrap()
        .expect("head exists");
    assert_eq!(head.epoch, pub1.epoch);
    assert!(!head.publish_fencing);
    let bitmap = load_freshness_bitmap(blobs, &binding, head.epoch, &head.bitmap_ref)
        .await
        .unwrap();
    assert_eq!(
        bitmap.active_writer_mask().count_ones(),
        0,
        "clean head must remain clean when fenced write was rejected"
    );
}

#[tokio::test]
async fn publish_paused_before_cas_conflicts_with_concurrent_cross_instance_writes() {
    use crate::api::native::{NativeApi, NativeQueryMode, NativeQueryOptions, NativeQueryRequest};
    use crate::checkpoint::snapshot_freshness::{
        cas_mark_all_shards_active, load_freshness_bitmap, load_freshness_head,
    };
    use crate::engine::ReadConsistency;
    use crate::model::Document;
    use crate::query::Filter;

    for (scenario, writer_enabled) in [
        ("disabled_writer_all_active", false),
        ("enabled_writer_all_active", true),
    ] {
        let cluster = ObjectFreshnessCluster::new(&format!("fresh-pub-cas-{scenario}"), 4).await;
        let pub_node = cluster.open_node(true, "w-fresh");
        pub_node
            .seed_and_checkpoint_all_shards(&cluster, "w-fresh")
            .await;
        let writer_node = cluster.open_node(writer_enabled, "w-fresh");
        let pub0 = NativeApi::new(pub_node.api.clone())
            .publish_freshness_authority(&cluster.principal, &cluster.ns_ref)
            .await
            .unwrap();
        assert_eq!(pub0.active_shards, 0, "{scenario}: initial head clean");

        // Mark all shards active so the concurrent writer would take the 0-PUT fast path
        // without publish_fencing = true.
        let binding = Api::freshness_binding_for_record(&cluster.record);
        let blobs = cluster.blobs.as_ref();
        cas_mark_all_shards_active(blobs, &binding.tenant, &binding.logical_index, 1_500)
            .await
            .unwrap();

        let pause = super::mutations::FreshnessPostMarkPause::new();
        let pause_pub = pause.clone();
        let pub_api_task = pub_node.api.clone();
        let principal_p = cluster.principal.clone();
        let ns_p = cluster.ns_ref.clone();
        let pub_task = tokio::spawn(super::mutations::FRESHNESS_PUBLISH_PRE_CAS_HOOK.scope(
            pause_pub,
            async move {
                NativeApi::new(pub_api_task)
                    .publish_freshness_authority(&principal_p, &ns_p)
                    .await
            },
        ));

        tokio::time::timeout(Duration::from_secs(5), pause.entered.notified())
            .await
            .expect("publish paused before final CAS");

        let (fenced_head, _) = load_freshness_head(blobs, &binding.tenant, &binding.logical_index)
            .await
            .unwrap()
            .expect("fenced head exists");
        assert!(
            fenced_head.publish_fencing,
            "{scenario}: publish must set publish_fencing before writer resolve and sample"
        );

        let tag = format!("pub_cas_{scenario}");
        let key = (0..2000)
            .map(|i| format!("pub-cas-{scenario}-{i}"))
            .find(|k| s3v_format::shard_for_key(k, 4) == 2)
            .expect("key hashing to shard 2");
        let mut meta = BTreeMap::new();
        meta.insert("tag".into(), serde_json::json!(tag));
        let doc = Document {
            key: key.clone(),
            vector: vec![0.5, 0.5, 0.0, 0.0],
            metadata: meta,
            text: None,
        };
        super::write_mutations_sharded(
            &writer_node.api,
            &cluster.principal,
            &cluster.record,
            &format!("pub-cas-mut-{scenario}"),
            vec![Mutation::Upsert { document: doc }],
            false,
            true,
        )
        .await
        .expect("concurrent cross-process write must advance fenced head and commit");

        pause.release();
        let pub_err = pub_task
            .await
            .unwrap()
            .expect_err("publish must conflict with concurrent write during publish_fencing");
        assert!(
            matches!(pub_err, Error::GenerationConflict),
            "{scenario}: expected GenerationConflict, got {pub_err:?}"
        );

        let (final_head, _) = load_freshness_head(blobs, &binding.tenant, &binding.logical_index)
            .await
            .unwrap()
            .expect("final head exists");
        assert!(
            !final_head.publish_fencing,
            "{scenario}: write must clear publish_fencing"
        );
        let final_bitmap =
            load_freshness_bitmap(blobs, &binding, final_head.epoch, &final_head.bitmap_ref)
                .await
                .unwrap();
        assert!(
            final_bitmap.active_writer_mask().contains(2),
            "{scenario}: shard 2 must remain active after conflicted publish"
        );

        let reader_node = cluster.open_node(true, "r-pub-cas");
        let resp = NativeApi::new(reader_node.api)
            .query_with_options(
                &cluster.principal,
                NativeQueryRequest {
                    namespace: cluster.ns_ref,
                    mode: NativeQueryMode::Vector,
                    vector: Some(vec![0.5, 0.5, 0.0, 0.0]),
                    text_query: None,
                    top_k: 4,
                    filter: Some(Filter::Eq {
                        field: "tag".into(),
                        value: serde_json::json!(tag),
                    }),
                    fusion: crate::text::FusionStrategy::default(),
                    include_vector: false,
                    include_metadata: true,
                    include_text: false,
                },
                NativeQueryOptions {
                    consistency: ReadConsistency::Eventual {
                        max_staleness_ms: 5_000,
                    },
                    ..NativeQueryOptions::default()
                },
            )
            .await
            .unwrap();
        assert!(
            resp.hits.iter().any(|h| h.key == key),
            "{scenario}: cold reader must observe doc written during fenced publish"
        );
    }
}

#[tokio::test]
async fn repeated_freshness_publish_does_not_consume_writer_claims() {
    use crate::api::native::NativeApi;
    use crate::checkpoint::snapshot_freshness::cas_mark_shards_active;
    use crate::metadata::Metadata;
    use crate::model::Document;

    let cluster = ObjectFreshnessCluster::new("fresh-no-claim-burn", 4).await;
    let node = cluster.open_node(true, "w-steady");
    node.seed_and_checkpoint_all_shards(&cluster, "w-steady")
        .await;
    let shard_ids = cluster.record.effective_shards();
    let shard2_id = shard_ids[2].clone();
    let binding = Api::freshness_binding_for_record(&cluster.record);
    let incarnation = Api::freshness_incarnation_for_record(&cluster.record);
    let blobs = cluster.blobs.as_ref();

    let key = (0..2000)
        .map(|i| format!("claim-check-{i}"))
        .find(|k| s3v_format::shard_for_key(k, 4) == 2)
        .expect("key hashing to shard 2");
    super::write_mutations_sharded(
        &node.api,
        &cluster.principal,
        &cluster.record,
        "claim-init-mut",
        vec![Mutation::Upsert {
            document: Document {
                key,
                vector: vec![1.0, 0.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        }],
        false,
        true,
    )
    .await
    .unwrap();
    let initial_tok = node
        .metadata
        .ensure_api_writer(&shard2_id, "w-steady")
        .await
        .unwrap();
    let snap2 = node.metadata.snapshot(&shard2_id).await.unwrap();
    let gen2 = snap2.manifest.as_ref().map_or(0, |m| m.generation);
    node.engine
        .checkpoint(&cluster.principal, &shard2_id, &initial_tok, gen2)
        .await
        .unwrap();

    for cycle in 0..20u64 {
        let _ = cas_mark_shards_active(blobs, &binding, &incarnation, &[2], 2_000 + cycle * 10)
            .await
            .unwrap();
        let pub_res = NativeApi::new(node.api.clone())
            .publish_freshness_authority(&cluster.principal, &cluster.ns_ref)
            .await
            .unwrap();
        assert_eq!(
            pub_res.active_shards, 0,
            "cycle {cycle}: shard 2 must publish clean"
        );
        let (current_tok, _) = node
            .metadata
            .publication_writer_schema(&shard2_id, "w-steady", None)
            .await
            .unwrap()
            .expect("writer remains reusable without claiming");
        assert_eq!(
            current_tok.epoch, initial_tok.epoch,
            "cycle {cycle}: freshness publish must not consume writer claim epochs"
        );
    }

    let key2 = (0..2000)
        .map(|i| format!("claim-after-{i}"))
        .find(|k| s3v_format::shard_for_key(k, 4) == 2)
        .expect("second key hashing to shard 2");
    super::write_mutations_sharded(
        &node.api,
        &cluster.principal,
        &cluster.record,
        "claim-after-mut",
        vec![Mutation::Upsert {
            document: Document {
                key: key2,
                vector: vec![0.0, 1.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        }],
        false,
        true,
    )
    .await
    .unwrap();
}

#[tokio::test]
async fn assigned_predecessor_writer_survives_freshness_publish_under_unchanged_route() {
    use crate::api::native::NativeApi;
    use crate::api::writer_routes::{
        PlacementAssignment, PlacementSnapshot, PlacementSource, PlacementUpdate, RouteAuthority,
        WriterRoutes,
    };
    use crate::checkpoint::snapshot_freshness::cas_mark_shards_active;
    use crate::metadata::Metadata;
    use crate::model::Document;

    struct StaticPlacementSource {
        snapshot: PlacementSnapshot,
    }

    #[async_trait::async_trait]
    impl PlacementSource for StaticPlacementSource {
        async fn snapshot(&self) -> crate::Result<PlacementUpdate> {
            Ok(PlacementUpdate::Snapshot(self.snapshot.clone()))
        }

        async fn next_update(&self) -> crate::Result<Option<PlacementUpdate>> {
            std::future::pending::<()>().await;
            Ok(None)
        }
    }

    let cluster = ObjectFreshnessCluster::new("fresh-predecessor-route", 4).await;
    let shard_ids = cluster.record.effective_shards();
    let shard2_id = shard_ids[2].clone();
    let seed_node = cluster.open_node(true, "prior-owner");
    seed_node
        .seed_and_checkpoint_all_shards(&cluster, "prior-owner")
        .await;
    let mut assignments = Vec::with_capacity(shard_ids.len());
    let mut shard2_prior_epoch = 0u64;
    for (idx, shard_id) in shard_ids.iter().enumerate() {
        let prior = seed_node
            .metadata
            .ensure_api_writer(shard_id, "prior-owner")
            .await
            .unwrap();
        if idx == 2 {
            shard2_prior_epoch = prior.epoch;
        }
        assignments.push(PlacementAssignment {
            id: shard_id.clone(),
            owner: "w-assigned".into(),
            endpoint: "http://127.0.0.1:8411".into(),
            paused: false,
            authority: RouteAuthority::Predecessor(prior),
        });
    }
    let source = StaticPlacementSource {
        snapshot: PlacementSnapshot {
            revision: 1,
            assignments,
            finish_groups: None,
        },
    };
    let routes = Arc::new(WriterRoutes::empty_with_mtls(4, None).unwrap());
    routes.sync_from(&source).await.unwrap();

    let node_meta = Arc::new(
        crate::metadata::object::ObjectMetadata::new(
            cluster.store.clone(),
            &cluster.bucket_prefix,
            None,
        )
        .unwrap(),
    );
    let node_cat = Arc::new(
        crate::catalog::ObjectCatalog::new(
            cluster.store.clone(),
            &cluster.bucket_prefix,
            None,
            node_meta.clone(),
        )
        .unwrap(),
    );
    let node_eng = Arc::new(Engine::new(node_meta.clone(), cluster.blobs.clone()));
    let node_api = Arc::new(
        Api::new(
            node_eng.clone(),
            node_cat,
            crate::api::ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-assigned".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true)
        .with_freshness_authority_enabled(true)
        .with_writer_routes(routes),
    );

    let key1 = (0..2000)
        .map(|i| format!("pred-route-1-{i}"))
        .find(|k| s3v_format::shard_for_key(k, 4) == 2)
        .expect("key1 hashing to shard 2");
    super::write_mutations_sharded(
        &node_api,
        &cluster.principal,
        &cluster.record,
        "pred-route-mut-1",
        vec![Mutation::Upsert {
            document: Document {
                key: key1,
                vector: vec![1.0, 0.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        }],
        false,
        true,
    )
    .await
    .unwrap();

    let (tok_after_write1, _) = node_meta
        .publication_writer_schema(&shard2_id, "w-assigned", None)
        .await
        .unwrap()
        .expect("assigned writer active after write 1");
    assert_eq!(tok_after_write1.epoch, shard2_prior_epoch + 1);

    let snap2 = node_meta.snapshot(&shard2_id).await.unwrap();
    let gen2 = snap2.manifest.as_ref().map_or(0, |m| m.generation);
    node_eng
        .checkpoint(&cluster.principal, &shard2_id, &tok_after_write1, gen2)
        .await
        .unwrap();

    let binding = Api::freshness_binding_for_record(&cluster.record);
    let incarnation = Api::freshness_incarnation_for_record(&cluster.record);
    let pub0 = NativeApi::new(node_api.clone())
        .publish_freshness_authority(&cluster.principal, &cluster.ns_ref)
        .await
        .unwrap();
    assert_eq!(pub0.active_shards, 0);

    cas_mark_shards_active(cluster.blobs.as_ref(), &binding, &incarnation, &[2], 3_000)
        .await
        .unwrap();
    let pub1 = NativeApi::new(node_api.clone())
        .publish_freshness_authority(&cluster.principal, &cluster.ns_ref)
        .await
        .unwrap();
    assert_eq!(pub1.active_shards, 0);

    // Second assigned write under the exact same unchanged route must succeed.
    let key2 = (0..2000)
        .map(|i| format!("pred-route-2-{i}"))
        .find(|k| s3v_format::shard_for_key(k, 4) == 2)
        .expect("key2 hashing to shard 2");
    super::write_mutations_sharded(
        &node_api,
        &cluster.principal,
        &cluster.record,
        "pred-route-mut-2",
        vec![Mutation::Upsert {
            document: Document {
                key: key2,
                vector: vec![0.0, 1.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        }],
        false,
        true,
    )
    .await
    .unwrap();

    let (tok_after_write2, _) = node_meta
        .publication_writer_schema(&shard2_id, "w-assigned", None)
        .await
        .unwrap()
        .expect("assigned writer remains active after publish and write 2");
    assert_eq!(tok_after_write2.epoch, shard2_prior_epoch + 1);
}

#[tokio::test]
async fn separate_engines_sharing_object_metadata_serialize_publish_and_pre_apply_write() {
    use crate::api::native::{NativeApi, NativeQueryMode, NativeQueryOptions, NativeQueryRequest};
    use crate::checkpoint::snapshot_freshness::{load_freshness_bitmap, load_freshness_head};
    use crate::engine::ReadConsistency;
    use crate::model::Document;
    use crate::query::Filter;

    let cluster = ObjectFreshnessCluster::new("fresh-shared-meta-two-eng", 4).await;
    let shared_meta = Arc::new(
        crate::metadata::object::ObjectMetadata::new(
            cluster.store.clone(),
            &cluster.bucket_prefix,
            None,
        )
        .unwrap(),
    );
    let shared_cat = Arc::new(
        crate::catalog::ObjectCatalog::new(
            cluster.store.clone(),
            &cluster.bucket_prefix,
            None,
            shared_meta.clone(),
        )
        .unwrap(),
    );
    let writer_engine = Arc::new(Engine::new(shared_meta.clone(), cluster.blobs.clone()));
    let pub_engine = Arc::new(Engine::new(shared_meta.clone(), cluster.blobs.clone()));
    let make_api = |engine: Arc<Engine>, enabled: bool| {
        Arc::new(
            Api::new(
                engine,
                shared_cat.clone(),
                crate::api::ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "w-shared-meta".into(),
                },
            )
            .unwrap()
            .with_group_directory_enabled(true)
            .with_freshness_authority_enabled(enabled),
        )
    };
    let pub_api = make_api(pub_engine, true);
    let disabled_api = make_api(writer_engine.clone(), false);

    // Seed and checkpoint all 4 shards through shared_meta.
    let seed_node = ObjectFreshnessNode {
        metadata: shared_meta,
        engine: writer_engine,
        api: disabled_api.clone(),
    };
    seed_node
        .seed_and_checkpoint_all_shards(&cluster, "w-shared-meta")
        .await;

    let pub0 = NativeApi::new(pub_api.clone())
        .publish_freshness_authority(&cluster.principal, &cluster.ns_ref)
        .await
        .unwrap();
    assert_eq!(pub0.active_shards, 0);

    let key = (0..2000)
        .map(|i| format!("shared-meta-{i}"))
        .find(|k| s3v_format::shard_for_key(k, 4) == 2)
        .expect("key hashing to shard 2");
    let mut meta = BTreeMap::new();
    meta.insert("tag".into(), serde_json::json!("shared_meta_tag"));
    let doc = Document {
        key: key.clone(),
        vector: vec![0.5, 0.5, 0.0, 0.0],
        metadata: meta,
        text: None,
    };

    let pause = super::mutations::FreshnessPostMarkPause::new();
    let pause_writer = pause.clone();
    let writer_api = disabled_api.clone();
    let principal_w = cluster.principal.clone();
    let record_w = cluster.record.clone();
    let writer_task = tokio::spawn(super::mutations::FRESHNESS_PRE_APPLY_HOOK.scope(
        pause_writer,
        async move {
            super::write_mutations_sharded(
                &writer_api,
                &principal_w,
                &record_w,
                "shared-meta-mut",
                vec![Mutation::Upsert { document: doc }],
                false,
                true,
            )
            .await
        },
    ));

    tokio::time::timeout(Duration::from_secs(5), pause.entered.notified())
        .await
        .expect("disabled writer paused before apply");

    // Publisher on a DIFFERENT Engine sharing the same ObjectMetadata must share the exact
    // metadata-scoped freshness_write_fence and reject try_write while the pre-apply writer holds it.
    let pub_fence = pub_api
        .freshness_write_fence(
            &cluster.record.id.tenant,
            &cluster.record.bucket,
            &cluster.record.name,
        )
        .expect("shared metadata provides freshness write fence");
    assert!(
        pub_fence.try_write().is_err(),
        "publisher fence must reject try_write while pre-apply writer on separate Engine holds read guard"
    );
    drop(pub_fence);

    let pub_api_task = pub_api.clone();
    let principal_p = cluster.principal.clone();
    let ns_p = cluster.ns_ref.clone();
    let pub_task = tokio::spawn(async move {
        NativeApi::new(pub_api_task)
            .publish_freshness_authority(&principal_p, &ns_p)
            .await
    });
    tokio::task::yield_now().await;
    assert!(
        !pub_task.is_finished(),
        "publisher on separate Engine sharing ObjectMetadata must wait for pre-apply writer"
    );

    pause.release();
    writer_task.await.unwrap().unwrap();
    let pub1 = pub_task.await.unwrap().unwrap();
    assert!(
        pub1.active_shards >= 1,
        "publisher must observe uncompacted WAL on shard 2 after writer finishes"
    );

    let binding = Api::freshness_binding_for_record(&cluster.record);
    let blobs = cluster.blobs.as_ref();
    let (head, _) = load_freshness_head(blobs, &binding.tenant, &binding.logical_index)
        .await
        .unwrap()
        .expect("head exists");
    let bitmap = load_freshness_bitmap(blobs, &binding, head.epoch, &head.bitmap_ref)
        .await
        .unwrap();
    assert!(
        bitmap.active_writer_mask().contains(2),
        "shard 2 must remain active in published bitmap"
    );

    let reader_node = cluster.open_node(true, "r-shared-meta");
    let resp = NativeApi::new(reader_node.api)
        .query_with_options(
            &cluster.principal,
            NativeQueryRequest {
                namespace: cluster.ns_ref,
                mode: NativeQueryMode::Vector,
                vector: Some(vec![0.5, 0.5, 0.0, 0.0]),
                text_query: None,
                top_k: 4,
                filter: Some(Filter::Eq {
                    field: "tag".into(),
                    value: serde_json::json!("shared_meta_tag"),
                }),
                fusion: crate::text::FusionStrategy::default(),
                include_vector: false,
                include_metadata: true,
                include_text: false,
            },
            NativeQueryOptions {
                consistency: ReadConsistency::Eventual {
                    max_staleness_ms: 5_000,
                },
                ..NativeQueryOptions::default()
            },
        )
        .await
        .unwrap();
    assert!(
        resp.hits.iter().any(|h| h.key == key),
        "cold reader must observe doc written on shared-metadata Engine"
    );
}

#[tokio::test]
async fn custom_metadata_wrapper_without_freshness_fence_fails_closed() {
    use crate::api::native::NativeApi;
    use crate::checkpoint::snapshot_freshness::load_freshness_head;
    use crate::model::Document;

    struct UnfencedDelegatingMetadata {
        inner: Arc<crate::metadata::object::ObjectMetadata>,
    }

    #[async_trait::async_trait]
    impl crate::metadata::Metadata for UnfencedDelegatingMetadata {
        async fn create_index(
            &self,
            id: &IndexId,
            schema: &crate::model::IndexSchema,
        ) -> Result<()> {
            self.inner.create_index(id, schema).await
        }

        async fn schema(&self, id: &IndexId) -> Result<crate::model::IndexSchema> {
            self.inner.schema(id).await
        }

        async fn claim_writer(
            &self,
            id: &IndexId,
            owner: &str,
        ) -> Result<crate::model::WriterToken> {
            self.inner.claim_writer(id, owner).await
        }

        async fn ensure_api_writer(
            &self,
            id: &IndexId,
            owner: &str,
        ) -> Result<crate::model::WriterToken> {
            self.inner.ensure_api_writer(id, owner).await
        }

        async fn assigned_api_writer(
            &self,
            id: &IndexId,
            expected: &crate::model::WriterToken,
            successor: &str,
        ) -> Result<crate::model::WriterToken> {
            self.inner
                .assigned_api_writer(id, expected, successor)
                .await
        }

        async fn lookup_request(
            &self,
            id: &IndexId,
            request_id: &str,
            digest: &str,
        ) -> Result<Option<crate::model::CommitToken>> {
            self.inner.lookup_request(id, request_id, digest).await
        }

        async fn commit(
            &self,
            request: crate::metadata::CommitRequest<'_>,
        ) -> Result<crate::model::CommitToken> {
            self.inner.commit(request).await
        }

        async fn snapshot(&self, id: &IndexId) -> Result<crate::model::Snapshot> {
            self.inner.snapshot(id).await
        }
    }

    let cluster = ObjectFreshnessCluster::new("fresh-unfenced-wrapper", 4).await;
    let inner_meta = Arc::new(
        crate::metadata::object::ObjectMetadata::new(
            cluster.store.clone(),
            &cluster.bucket_prefix,
            None,
        )
        .unwrap(),
    );
    let catalog = Arc::new(
        crate::catalog::ObjectCatalog::new(
            cluster.store.clone(),
            &cluster.bucket_prefix,
            None,
            inner_meta.clone(),
        )
        .unwrap(),
    );
    let wrapped_meta: Arc<dyn crate::metadata::Metadata> =
        Arc::new(UnfencedDelegatingMetadata { inner: inner_meta });
    let engine = Arc::new(Engine::new(wrapped_meta, cluster.blobs.clone()));
    let api = Arc::new(
        Api::new(
            engine,
            catalog,
            crate::api::ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-unfenced".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true)
        .with_freshness_authority_enabled(true),
    );

    // 1. publish_freshness_authority fails closed with Error::Unsupported and creates no head.
    let pub_err = NativeApi::new(api.clone())
        .publish_freshness_authority(&cluster.principal, &cluster.ns_ref)
        .await
        .expect_err("unfenced metadata wrapper must fail closed on publish");
    assert!(
        matches!(pub_err, Error::Unsupported(_)),
        "expected Error::Unsupported on publish, got {pub_err:?}"
    );
    let binding = Api::freshness_binding_for_record(&cluster.record);
    assert!(
        load_freshness_head(
            cluster.blobs.as_ref(),
            &binding.tenant,
            &binding.logical_index
        )
        .await
        .unwrap()
        .is_none(),
        "rejected publish must not create a FreshnessHead"
    );

    // 2. Sharded write also fails closed with Error::Unsupported before mutating any shard.
    let key = (0..2000)
        .map(|i| format!("unfenced-{i}"))
        .find(|k| s3v_format::shard_for_key(k, 4) == 2)
        .expect("key hashing to shard 2");
    let write_err = super::write_mutations_sharded(
        &api,
        &cluster.principal,
        &cluster.record,
        "unfenced-mut",
        vec![Mutation::Upsert {
            document: Document {
                key,
                vector: vec![1.0, 0.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        }],
        false,
        true,
    )
    .await
    .expect_err("unfenced metadata wrapper must fail closed on sharded write");
    assert!(
        matches!(write_err.error.as_ref(), Error::Unsupported(_)),
        "expected Error::Unsupported on write, got {:?}",
        write_err.error
    );
    let shard2_id = cluster.record.effective_shards()[2].clone();
    use crate::metadata::Metadata;
    let snap = crate::metadata::object::ObjectMetadata::new(
        cluster.store.clone(),
        &cluster.bucket_prefix,
        None,
    )
    .unwrap()
    .snapshot(&shard2_id)
    .await
    .unwrap();
    assert_eq!(snap.cursor, 0, "rejected write must not mutate shard 2");
}

#[tokio::test]
async fn queued_write_holds_freshness_guard_across_caller_drop_and_publish_checks_engine_capacity()
{
    use crate::api::ApiConfig;
    use crate::api::native::{NamespaceRef, NativeApi};
    use crate::checkpoint::snapshot_freshness::load_freshness_head;

    // 1. Freshness guard held inside a queued group_commit::Write blocks exclusive publish lock
    //    even after the submitting caller drops its handle.
    let fx = setup_auto_gd_fixture("fresh-c1-queue-m5", 32).await;
    let api = Arc::new(
        Api::new(
            fx.writer_engine.clone(),
            fx.catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-auto-gd".into(),
            },
        )
        .unwrap()
        .with_freshness_authority_enabled(true),
    );
    let fence = api
        .freshness_write_fence(&fx.record.id.tenant, &fx.record.bucket, &fx.record.name)
        .unwrap();
    let guard = Arc::new(fence.clone().read_owned().await);
    let queued = crate::api::group_commit::Write {
        _rebalance_guard: None,
        _freshness_guard: Some(Arc::clone(&guard)),
        freshness_fence: None,
        min_fence_epoch: None,
        _route_permit: None,
        predecessor: None,
        id: "queued-guard-test".into(),
        mutations: Vec::new(),
        arrived: std::time::Instant::now(),
        put_bytes: Some(1),
        fresh_server_id: false,
    };
    drop(guard); // Caller released its clone; queued Write still owns the read guard.
    assert!(
        fence.try_write().is_err(),
        "exclusive freshness publish lock must stay blocked while queued write owns guard"
    );
    drop(queued); // Publisher completes durable write and drops Write.
    assert!(
        fence.try_write().is_ok(),
        "exclusive freshness publish lock must succeed once queued write drops guard"
    );

    // 2. Engine permit exhaustion rejects publish_freshness_authority BEFORE creating a head.
    let mut held_permits = Vec::new();
    for _ in 0..fx.writer_engine.max_operations() {
        held_permits.push(fx.writer_engine.admit_operation().unwrap());
    }
    let ns_ref = NamespaceRef {
        namespace: "bucket".into(),
        index: "auto-gd".into(),
    };
    let err = NativeApi::new(api)
        .publish_freshness_authority(&fx.principal, &ns_ref)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::Capacity(_)),
        "expected Capacity error under exhausted engine permits, got {err:?}"
    );
    assert!(
        load_freshness_head(
            fx.writer_engine.blob_store(),
            &fx.record.id.tenant,
            &fx.record.id.index,
        )
        .await
        .unwrap()
        .is_none(),
        "rejected publish must not create a durable FreshnessHead"
    );
    drop(held_permits);
}

#[tokio::test]
async fn concurrent_writers_recover_lagging_freshness_authority_without_spurious_fencing() {
    use super::mutations::{
        FRESHNESS_BEFORE_RECOVERY_HOOK, FreshnessPostMarkPause, FreshnessRecoveryHook,
        FreshnessRecoveryOutcome, recover_lagging_freshness_authority,
    };
    use crate::api::ApiConfig;
    use crate::checkpoint::snapshot_freshness::{
        load_freshness_bitmap, load_freshness_head, publish_initial_freshness_authority,
    };
    use crate::model::{Document, Mutation};
    use s3v_format::{ShardRouting, VirtualPartitionMap};

    let shard_count = 32usize;
    let map_v1 = VirtualPartitionMap::uniform(shard_count, 64, ShardRouting::HashTag).unwrap();
    let map_v2 = VirtualPartitionMap::from_parts(
        2,
        shard_count,
        shard_count,
        ShardRouting::HashTag,
        map_v1.owners().to_vec(),
    )
    .unwrap();
    let map_v3 = VirtualPartitionMap::from_parts(
        3,
        shard_count,
        shard_count,
        ShardRouting::HashTag,
        map_v1.owners().to_vec(),
    )
    .unwrap();
    let key_s3 = (0..2000)
        .map(|i| format!("concurrent-rec-a-{i}"))
        .find(|k| map_v2.shard_for_key(k) == 3)
        .expect("key for shard 3");
    let key_s9 = (0..2000)
        .map(|i| format!("concurrent-rec-b-{i}"))
        .find(|k| map_v2.shard_for_key(k) == 9)
        .expect("key for shard 9");

    // Helper to build a clean v1 head behind a v2 catalog record.
    let setup_lagging_case = |tenant: &'static str| {
        let map_v1 = map_v1.clone();
        let map_v2 = map_v2.clone();
        async move {
            let fx = setup_auto_gd_fixture(tenant, shard_count).await;
            let mut record_v1 = fx.record.clone();
            record_v1.virtual_partition_map = Some(map_v1);
            let mut record_v2 = fx.record.clone();
            record_v2.virtual_partition_map = Some(map_v2);
            let binding_v1 = Api::freshness_binding_for_record(&record_v1);
            let incarnation = Api::freshness_incarnation_for_record(&record_v1);
            let api = Arc::new(
                Api::new(
                    fx.writer_engine.clone(),
                    fx.catalog.clone(),
                    ApiConfig {
                        region: "us-east-1".into(),
                        account_id: "000000000000".into(),
                        writer_owner: "w-auto-gd".into(),
                    },
                )
                .unwrap()
                .with_freshness_authority_enabled(true),
            );
            (fx, api, record_v1, record_v2, binding_v1, incarnation)
        }
    };

    // 1. Sequential interleaving: Writer B hits Error::Fenced, pauses before recovery,
    //    Writer A transitions v1 -> v2 and commits, then Writer B resumes, observes
    //    AlreadyCurrent, retries active marking, and also commits.
    {
        let (fx, api, _record_v1, record_v2, binding_v1, incarnation) =
            setup_lagging_case("fresh-rec-pause").await;
        let blobs = fx.writer_engine.blob_store();
        publish_initial_freshness_authority(
            blobs,
            &binding_v1,
            &incarnation,
            &vec![(0u64, 0u64, false); shard_count],
            1_000,
        )
        .await
        .unwrap();

        let pause = FreshnessPostMarkPause::new();
        let pause_b = pause.clone();
        let api_b = api.clone();
        let principal_b = fx.principal.clone();
        let record_b = record_v2.clone();
        let key_b = key_s9.clone();
        let writer_b = tokio::spawn(FRESHNESS_BEFORE_RECOVERY_HOOK.scope(
            FreshnessRecoveryHook::Pause(pause_b),
            async move {
                super::write_mutations_sharded(
                    &api_b,
                    &principal_b,
                    &record_b,
                    "rec-pause-b",
                    vec![Mutation::Upsert {
                        document: Document {
                            key: key_b,
                            vector: vec![0.0, 0.0, 0.0, 1.0],
                            metadata: BTreeMap::new(),
                            text: None,
                        },
                    }],
                    false,
                    true,
                )
                .await
            },
        ));

        tokio::time::timeout(Duration::from_secs(5), pause.entered.notified())
            .await
            .expect("writer B paused after initial Error::Fenced");

        // Writer A transitions v1 -> v2 and commits while Writer B is paused before recovery.
        super::write_mutations_sharded(
            &api,
            &fx.principal,
            &record_v2,
            "rec-pause-a",
            vec![Mutation::Upsert {
                document: Document {
                    key: key_s3.clone(),
                    vector: vec![0.0, 0.0, 1.0, 0.0],
                    metadata: BTreeMap::new(),
                    text: None,
                },
            }],
            false,
            true,
        )
        .await
        .unwrap();

        let binding_v2 = Api::freshness_binding_for_record(&record_v2);
        let (head_after_a, _) =
            load_freshness_head(blobs, &binding_v2.tenant, &binding_v2.logical_index)
                .await
                .unwrap()
                .expect("head exists after writer A");
        assert_eq!(head_after_a.binding, binding_v2);

        pause.release();
        writer_b
            .await
            .unwrap()
            .expect("writer B must succeed after AlreadyCurrent recovery");

        let (head_final, _) =
            load_freshness_head(blobs, &binding_v2.tenant, &binding_v2.logical_index)
                .await
                .unwrap()
                .expect("head exists after both writers");
        let bm =
            load_freshness_bitmap(blobs, &binding_v2, head_final.epoch, &head_final.bitmap_ref)
                .await
                .unwrap();
        assert!(bm.active_writer_mask().contains(3));
        assert!(bm.active_writer_mask().contains(9));
        let shard3 = &record_v2.effective_shards()[3];
        let shard9 = &record_v2.effective_shards()[9];
        assert!(
            fx.writer_engine
                .search_documents(&fx.principal, shard3, &[0.0, 0.0, 1.0, 0.0], 4, None)
                .await
                .unwrap()
                .1
                .contains_key(&key_s3)
        );
        assert!(
            fx.writer_engine
                .search_documents(&fx.principal, shard9, &[0.0, 0.0, 0.0, 1.0], 4, None)
                .await
                .unwrap()
                .1
                .contains_key(&key_s9)
        );
    }

    // 2. Simultaneous barrier race: both writers hit Error::Fenced on v1, synchronize
    //    at the barrier before recovery, race into recovery, and both succeed.
    {
        let (fx, api, _record_v1, record_v2, binding_v1, incarnation) =
            setup_lagging_case("fresh-rec-barrier").await;
        let blobs = fx.writer_engine.blob_store();
        publish_initial_freshness_authority(
            blobs,
            &binding_v1,
            &incarnation,
            &vec![(0u64, 0u64, false); shard_count],
            1_000,
        )
        .await
        .unwrap();

        let barrier = Arc::new(tokio::sync::Barrier::new(2));
        let spawn_writer = |write_id: &'static str, key: String, vector: Vec<f32>| {
            let api = api.clone();
            let principal = fx.principal.clone();
            let record = record_v2.clone();
            let barrier = barrier.clone();
            tokio::spawn(FRESHNESS_BEFORE_RECOVERY_HOOK.scope(
                FreshnessRecoveryHook::Barrier(barrier),
                async move {
                    super::write_mutations_sharded(
                        &api,
                        &principal,
                        &record,
                        write_id,
                        vec![Mutation::Upsert {
                            document: Document {
                                key,
                                vector,
                                metadata: BTreeMap::new(),
                                text: None,
                            },
                        }],
                        false,
                        true,
                    )
                    .await
                },
            ))
        };

        let wa = spawn_writer("rec-bar-a", key_s3.clone(), vec![1.0, 0.0, 0.0, 0.0]);
        let wb = spawn_writer("rec-bar-b", key_s9.clone(), vec![0.0, 1.0, 0.0, 0.0]);
        let (ra, rb) =
            tokio::time::timeout(Duration::from_secs(10), async { tokio::join!(wa, wb) })
                .await
                .expect("barrier recovery writers finished");
        ra.unwrap().expect("barrier writer A must succeed");
        rb.unwrap().expect("barrier writer B must succeed");

        let binding_v2 = Api::freshness_binding_for_record(&record_v2);
        let (head_final, _) =
            load_freshness_head(blobs, &binding_v2.tenant, &binding_v2.logical_index)
                .await
                .unwrap()
                .expect("head exists");
        assert_eq!(head_final.binding, binding_v2);
        let bm =
            load_freshness_bitmap(blobs, &binding_v2, head_final.epoch, &head_final.bitmap_ref)
                .await
                .unwrap();
        assert_eq!(bm.active_writer_mask().count_ones(), shard_count);
    }

    // 3. Fail-closed contract checks on recover_lagging_freshness_authority.
    {
        let (fx, _api, record_v1, record_v2, binding_v1, incarnation) =
            setup_lagging_case("fresh-rec-fenced").await;
        let blobs = fx.writer_engine.blob_store();
        assert_eq!(
            recover_lagging_freshness_authority(blobs, &record_v2, 1_100)
                .await
                .unwrap(),
            FreshnessRecoveryOutcome::NoHead
        );
        assert!(!FreshnessRecoveryOutcome::NoHead.should_retry_active_mark());

        // Head at v3 -> record at v2 is a version regression (must fail closed).
        let mut record_v3 = fx.record.clone();
        record_v3.virtual_partition_map = Some(map_v3);
        let binding_v3 = Api::freshness_binding_for_record(&record_v3);
        publish_initial_freshness_authority(
            blobs,
            &binding_v3,
            &incarnation,
            &vec![(0u64, 0u64, false); shard_count],
            1_000,
        )
        .await
        .unwrap();
        assert!(matches!(
            recover_lagging_freshness_authority(blobs, &record_v2, 1_200).await,
            Err(Error::Fenced)
        ));

        // Same version v3 with mismatched shard_count/map_hash must fail closed.
        let mut bad_same_ver = record_v3.clone();
        bad_same_ver.virtual_partition_map = Some(
            VirtualPartitionMap::from_parts(3, shard_count, shard_count, ShardRouting::HashTag, {
                let mut owners = record_v3
                    .virtual_partition_map
                    .as_ref()
                    .unwrap()
                    .owners()
                    .to_vec();
                owners.swap(0, 1);
                owners
            })
            .unwrap(),
        );
        assert!(matches!(
            recover_lagging_freshness_authority(blobs, &bad_same_ver, 1_250).await,
            Err(Error::Fenced)
        ));

        // Incarnation mismatch must fail closed.
        let mut other_inc = fx.record.clone();
        other_inc.virtual_partition_map = record_v1.virtual_partition_map.clone();
        other_inc.created_at_ms = other_inc.created_at_ms.saturating_add(1);
        assert!(matches!(
            recover_lagging_freshness_authority(blobs, &other_inc, 1_300).await,
            Err(Error::Fenced)
        ));
        let _ = binding_v1;
    }
}

#[tokio::test]
async fn encrypted_freshness_authority_publish_write_and_post_ttl_read_roundtrip() {
    use crate::api::ApiConfig;
    use crate::api::native::{NamespaceRef, NativeApi, NativeQueryMode, NativeQueryRequest};
    use crate::checkpoint::snapshot_freshness::{
        gc_unreferenced_freshness_bitmaps, load_freshness_bitmap, load_freshness_head,
    };
    use crate::crypto::{EnvelopeCodec, LocalKeyManager, SecretKey};
    use crate::engine::ReadConsistency;
    use crate::model::{Document, IndexSchema, Metric, Mutation};
    use crate::query::Filter;
    use s3v_catalog::Catalog;

    let shard_count = 32usize;
    let tenant = "fresh-encrypted-e2e";
    let inner = Arc::new(object_store::memory::InMemory::new());
    let counter = Arc::new(GdGetCountStore::new(inner));
    let keys =
        LocalKeyManager::new(tenant.into(), "kek-v1".into(), SecretKey::new([42u8; 32])).unwrap();
    let codec = Arc::new(EnvelopeCodec::with_cpu_budget(
        Arc::new(keys),
        Arc::new(tokio::sync::Semaphore::new(16)),
    ));
    let blobs = Arc::new(
        crate::storage::ObjectStoreBlob::with_limits(counter.clone(), 64, Duration::from_secs(5))
            .unwrap()
            .with_encryption(codec.clone())
            .with_conditional_blobs(),
    );
    let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
    let catalog = Arc::new(crate::catalog::MemoryCatalog::new(metadata.clone()));
    let writer_engine = Arc::new(
        Engine::with_limits_and_metrics(
            metadata.clone(),
            blobs.clone(),
            crate::engine::EngineLimits {
                cpu_tasks: 8,
                background_operations: 8,
                ..crate::engine::EngineLimits::default()
            },
            Arc::new(crate::metrics::Metrics::default()),
        )
        .unwrap()
        .with_vector_only_checkpoints(true)
        .with_centroid_blocks(true),
    );
    let reader_engine = Arc::new(
        Engine::with_limits_and_metrics(
            metadata.clone(),
            blobs.clone(),
            crate::engine::EngineLimits {
                cpu_tasks: 8,
                background_operations: 8,
                ..crate::engine::EngineLimits::default()
            },
            Arc::new(crate::metrics::Metrics::default()),
        )
        .unwrap()
        .with_checkpoint_cache(64 * 1024 * 1024)
        .with_vector_only_checkpoints(true)
        .with_centroid_blocks(true)
        .with_centroid_probes(4),
    );

    let principal = Principal::local(tenant.into()).unwrap();
    let schema = IndexSchema {
        version: 1,
        dimension: 4,
        metric: Metric::Cosine,
    };
    catalog
        .create_bucket(principal.tenant(), "bucket")
        .await
        .unwrap();
    let record = catalog
        .create_sharded_index(
            principal.tenant(),
            "bucket",
            "enc-idx",
            &schema,
            Vec::new(),
            shard_count,
        )
        .await
        .unwrap();
    let shards = record.effective_shards().to_vec();
    for (i, shard_id) in shards.iter().enumerate() {
        writer_engine
            .create_index(&principal, shard_id, &schema)
            .await
            .unwrap();
        let writer = writer_engine
            .claim_writer(&principal, shard_id, "w-enc")
            .await
            .unwrap();
        let mut docs = Vec::with_capacity(s3v_index::MIN_RECORDS);
        for d in 0..s3v_index::MIN_RECORDS {
            let mut meta = BTreeMap::new();
            meta.insert(
                "tag".into(),
                serde_json::json!(if i == 0 { "s0" } else { "other" }),
            );
            docs.push(Mutation::Upsert {
                document: Document {
                    key: format!("enc-s{i}-d{d}"),
                    vector: vec![1.0, (d % 11) as f32 * 0.01, 0.0, 0.0],
                    metadata: meta,
                    text: None,
                },
            });
        }
        for (chunk_idx, chunk) in docs.chunks(256).enumerate() {
            writer_engine
                .apply(
                    &principal,
                    shard_id,
                    &writer,
                    &format!("seed-{i}-{chunk_idx}"),
                    chunk.to_vec(),
                )
                .await
                .unwrap();
        }
        writer_engine
            .checkpoint(&principal, shard_id, &writer, 0)
            .await
            .unwrap();
    }

    let writer_api = Arc::new(
        Api::new(
            writer_engine.clone(),
            catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-enc".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true)
        .with_freshness_authority_enabled(true),
    );
    let ns_ref = NamespaceRef {
        namespace: "bucket".into(),
        index: "enc-idx".into(),
    };
    let pub0 = NativeApi::new(writer_api.clone())
        .publish_freshness_authority(&principal, &ns_ref)
        .await
        .expect("encrypted publish_freshness_authority must succeed");
    assert_eq!(pub0.shard_count, shard_count);
    assert_eq!(pub0.active_shards, 0);
    assert_eq!(pub0.clean_shards, shard_count);
    assert!(pub0.epoch >= 2);

    // Write under encryption to shard 5 and confirm encrypted head marks shard 5 active.
    let key5 = (0..2000)
        .map(|i| format!("enc-live-{i}"))
        .find(|k| s3v_format::shard_for_key(k, shard_count) == 5)
        .expect("key hashing to shard 5");
    let mut new_meta = BTreeMap::new();
    new_meta.insert("tag".into(), serde_json::json!("enc_fresh_tag"));
    super::write_mutations_sharded(
        &writer_api,
        &principal,
        &record,
        "enc-write-5",
        vec![Mutation::Upsert {
            document: Document {
                key: key5.clone(),
                vector: vec![0.0, 0.0, 1.0, 0.0],
                metadata: new_meta,
                text: None,
            },
        }],
        false,
        true,
    )
    .await
    .expect("encrypted write_mutations_sharded must succeed");

    let binding = Api::freshness_binding_for_record(&record);
    let (head, _) = load_freshness_head(blobs.as_ref(), &binding.tenant, &binding.logical_index)
        .await
        .unwrap()
        .expect("encrypted head exists");
    let bitmap = load_freshness_bitmap(blobs.as_ref(), &binding, head.epoch, &head.bitmap_ref)
        .await
        .unwrap();
    assert!(bitmap.active_writer_mask().contains(5));
    assert!(!bitmap.active_writer_mask().contains(0));

    // Reader prewarms all 32 shards, populates GroupDirectory, expires TTL, and
    // proves the encrypted post-TTL query consumes the decrypted FreshnessHead +
    // ChangedShardBitmap instead of falling back.
    for shard_id in &shards {
        assert!(reader_engine.prewarm_index_from_storage(shard_id).await);
    }
    let reader_api = Arc::new(
        Api::new(
            reader_engine.clone(),
            catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "r-enc".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true)
        .with_freshness_authority_enabled(true),
    );
    let reader_native = NativeApi::new(reader_api.clone());
    let _warm = reader_native
        .query_with_options(
            &principal,
            NativeQueryRequest {
                namespace: ns_ref.clone(),
                mode: NativeQueryMode::Vector,
                vector: Some(vec![0.0, 0.0, 1.0, 0.0]),
                text_query: None,
                top_k: 4,
                filter: Some(Filter::Eq {
                    field: "tag".into(),
                    value: serde_json::json!("enc_fresh_tag"),
                }),
                fusion: crate::text::FusionStrategy::default(),
                include_metadata: true,
                include_vector: false,
                include_text: false,
            },
            crate::api::native::NativeQueryOptions {
                consistency: ReadConsistency::Eventual {
                    max_staleness_ms: 500,
                },
                ..crate::api::native::NativeQueryOptions::default()
            },
        )
        .await
        .unwrap();
    let parse_metric_sum = |rendered: &str, prefix: &str| -> u64 {
        rendered
            .lines()
            .filter(|line| line.starts_with(prefix))
            .filter_map(|line| line.rsplit_once(' ')?.1.parse::<u64>().ok())
            .sum()
    };
    let parse_metric_line = |rendered: &str, exact_prefix: &str| -> u64 {
        rendered
            .lines()
            .filter(|line| line.starts_with(exact_prefix))
            .filter_map(|line| line.rsplit_once(' ')?.1.parse::<u64>().ok())
            .sum()
    };
    // Ensure a fresh proof TTL expiry forces a real encrypted head+bitmap refresh.
    reader_api
        .index_freshness_cache
        .invalidate_index(&record.id.tenant, &record.id.index);
    reader_engine.backdate_eventual_snapshot_timestamps(Duration::from_secs(10));
    let before_metrics = reader_engine.metrics().render_prometheus_text().unwrap();
    let gets_before = parse_metric_sum(&before_metrics, "s3search_index_freshness_gets_total");
    let verified_before = parse_metric_line(
        &before_metrics,
        "s3search_index_freshness_shards_total{outcome=\"verified\"}",
    );
    let active_before = parse_metric_line(
        &before_metrics,
        "s3search_index_freshness_shards_total{outcome=\"active_writer\"}",
    );
    let post_ttl = reader_native
        .query_with_options(
            &principal,
            NativeQueryRequest {
                namespace: ns_ref,
                mode: NativeQueryMode::Vector,
                vector: Some(vec![0.0, 0.0, 1.0, 0.0]),
                text_query: None,
                top_k: 4,
                filter: Some(Filter::Eq {
                    field: "tag".into(),
                    value: serde_json::json!("enc_fresh_tag"),
                }),
                fusion: crate::text::FusionStrategy::default(),
                include_metadata: true,
                include_vector: false,
                include_text: false,
            },
            crate::api::native::NativeQueryOptions {
                consistency: ReadConsistency::Eventual {
                    max_staleness_ms: 500,
                },
                explain: true,
                ..crate::api::native::NativeQueryOptions::default()
            },
        )
        .await
        .unwrap();
    let after_metrics = reader_engine.metrics().render_prometheus_text().unwrap();
    let gets_delta =
        parse_metric_sum(&after_metrics, "s3search_index_freshness_gets_total") - gets_before;
    let verified_delta = parse_metric_line(
        &after_metrics,
        "s3search_index_freshness_shards_total{outcome=\"verified\"}",
    ) - verified_before;
    let active_delta = parse_metric_line(
        &after_metrics,
        "s3search_index_freshness_shards_total{outcome=\"active_writer\"}",
    ) - active_before;
    assert_eq!(
        parse_metric_line(
            &after_metrics,
            "s3search_index_freshness_refresh_total{outcome=\"error\"}"
        ),
        0,
        "encrypted freshness refresh must have 0 errors"
    );
    assert_eq!(
        parse_metric_line(
            &after_metrics,
            "s3search_index_freshness_refresh_total{outcome=\"fallback\"}"
        ),
        0,
        "encrypted freshness refresh must have 0 fallbacks"
    );
    assert!(
        gets_delta >= 2,
        "expected encrypted post-TTL query to fetch head + bitmap, got delta={gets_delta}"
    );
    assert!(
        verified_delta >= 1 && active_delta >= 1,
        "expected encrypted proof to verify clean shards and observe active shard 5, got verified_delta={verified_delta} active_delta={active_delta}\nmetrics:\n{after_metrics}"
    );
    assert!(
        post_ttl.hits.iter().any(|h| h.key == key5),
        "encrypted post-TTL query must observe newly written key on active shard 5"
    );

    // Encrypted orphan bitmap GC pass succeeds cleanly.
    let gc = gc_unreferenced_freshness_bitmaps(
        blobs.as_ref(),
        &binding.tenant,
        &binding.logical_index,
        writer_api.now_ms(),
        crate::storage::ORPHAN_GRACE_MS,
        64,
    )
    .await
    .expect("encrypted gc_unreferenced_freshness_bitmaps must succeed");
    assert!(gc.skipped_live >= 1);
}

#[tokio::test]
async fn encrypted_rebalance_idempotency_receipt_create_replay_and_conflict() {
    use crate::api::ApiConfig;
    use crate::crypto::{EnvelopeCodec, LocalKeyManager, SecretKey};
    use crate::model::{Document, IndexSchema, Metric, Mutation};
    use crate::storage::BlobStore;
    use s3v_catalog::Catalog;
    use s3v_format::{ShardRouting, VirtualPartitionMap};

    let shard_count = 32usize;
    let tenant = "enc-receipt-tenant";
    let inner = Arc::new(object_store::memory::InMemory::new());
    let keys =
        LocalKeyManager::new(tenant.into(), "kek-v1".into(), SecretKey::new([77u8; 32])).unwrap();
    let codec = Arc::new(EnvelopeCodec::with_cpu_budget(
        Arc::new(keys),
        Arc::new(tokio::sync::Semaphore::new(16)),
    ));
    let blobs = Arc::new(
        crate::storage::ObjectStoreBlob::with_limits(inner, 64, Duration::from_secs(5))
            .unwrap()
            .with_encryption(codec)
            .with_conditional_blobs(),
    );
    let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
    let catalog = Arc::new(crate::catalog::MemoryCatalog::new(metadata.clone()));
    let writer_engine = Arc::new(
        Engine::with_limits_and_metrics(
            metadata,
            blobs.clone(),
            crate::engine::EngineLimits {
                cpu_tasks: 8,
                background_operations: 8,
                ..crate::engine::EngineLimits::default()
            },
            Arc::new(crate::metrics::Metrics::default()),
        )
        .unwrap(),
    );
    let principal = Principal::local(tenant.into()).unwrap();
    let schema = IndexSchema {
        version: 1,
        dimension: 4,
        metric: Metric::Cosine,
    };
    catalog
        .create_bucket(principal.tenant(), "bucket")
        .await
        .unwrap();
    let mut record = catalog
        .create_sharded_index(
            principal.tenant(),
            "bucket",
            "enc-rec-idx",
            &schema,
            Vec::new(),
            shard_count,
        )
        .await
        .unwrap();
    for shard_id in record.effective_shards() {
        writer_engine
            .create_index(&principal, shard_id, &schema)
            .await
            .unwrap();
    }
    record.virtual_partition_map =
        Some(VirtualPartitionMap::uniform(shard_count, 64, ShardRouting::HashTag).unwrap());
    let api = Arc::new(
        Api::new(
            writer_engine,
            catalog,
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-enc-rec".into(),
            },
        )
        .unwrap(),
    );

    let write_id = "enc-receipt-req-1";
    let muts = vec![Mutation::Upsert {
        document: Document {
            key: "enc-rec-doc-1".into(),
            vector: vec![1.0, 0.0, 0.0, 0.0],
            metadata: BTreeMap::new(),
            text: None,
        },
    }];
    super::write_mutations_sharded(
        &api,
        &principal,
        &record,
        write_id,
        muts.clone(),
        false,
        true,
    )
    .await
    .expect("encrypted receipt creation and completion must succeed");

    let receipt_key = format!(
        "v1/tenants/{}/indexes/{}/rebalance-idempotency/{write_id}",
        record.id.tenant, record.id.index
    );
    let (raw, _) = blobs
        .read_cas_bytes(&receipt_key)
        .await
        .expect("encrypted receipt read must succeed")
        .expect("encrypted receipt must exist");
    let text = String::from_utf8(raw.to_vec()).unwrap();
    assert!(
        text.contains("\"completed\":true"),
        "expected completed encrypted receipt, got: {text}"
    );

    // Exact replay succeeds idempotently.
    super::write_mutations_sharded(&api, &principal, &record, write_id, muts, false, true)
        .await
        .expect("encrypted receipt replay must succeed");

    // Conflicting payload under the same write_id fails closed with IdempotencyConflict.
    let conflict_muts = vec![Mutation::Upsert {
        document: Document {
            key: "enc-rec-doc-1".into(),
            vector: vec![0.0, 1.0, 0.0, 0.0],
            metadata: BTreeMap::new(),
            text: None,
        },
    }];
    let err = super::write_mutations_sharded(
        &api,
        &principal,
        &record,
        write_id,
        conflict_muts,
        false,
        true,
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err.error.as_ref(), Error::IdempotencyConflict),
        "expected IdempotencyConflict on conflicting replay, got {err:?}"
    );
}

#[tokio::test]
async fn freshness_proof_propagates_through_filtered_expansion_without_shard_metadata_gets() {
    use crate::api::ApiConfig;
    use crate::api::native::{NativeQueryMode, NativeQueryRequest};
    use crate::checkpoint::{
        GlobalReadTreeManifest, LoadedGlobalReadTree,
        global_read_tree::GLOBAL_READ_TREE_FORMAT_VERSION,
    };
    use crate::metadata::Metadata;
    use crate::model::{Document, IndexSchema, Metric};
    use crate::query::Filter;
    use s3v_catalog::Catalog;
    use std::sync::atomic::AtomicUsize;

    const SHARD_COUNT: usize = 16;
    let counters = Arc::new(FreshnessTestCounters::default());
    let inner_store = Arc::new(object_store::memory::InMemory::new());
    let counting_store = Arc::new(FreshnessCountingStore {
        inner: inner_store,
        counters: counters.clone(),
    });
    let blobs = Arc::new(
        crate::storage::ObjectStoreBlob::with_limits(counting_store, 64, Duration::from_secs(5))
            .unwrap(),
    );
    let inner_meta = Arc::new(crate::metadata::memory::MemoryMetadata::default());
    let counting_meta = Arc::new(FreshnessCountingMetadata {
        inner: inner_meta.clone(),
        counters: counters.clone(),
    });
    let catalog = Arc::new(crate::catalog::MemoryCatalog::new(inner_meta.clone()));
    let writer_engine = Arc::new(
        Engine::with_limits_and_metrics(
            inner_meta.clone(),
            blobs.clone(),
            crate::engine::EngineLimits {
                cpu_tasks: 8,
                background_operations: 8,
                ..crate::engine::EngineLimits::default()
            },
            Arc::new(crate::metrics::Metrics::default()),
        )
        .unwrap()
        .with_vector_only_checkpoints(true)
        .with_centroid_blocks(true),
    );
    let reader_engine = Arc::new(
        Engine::with_limits_and_metrics(
            counting_meta,
            blobs.clone(),
            crate::engine::EngineLimits {
                cpu_tasks: 8,
                background_operations: 8,
                ..crate::engine::EngineLimits::default()
            },
            Arc::new(crate::metrics::Metrics::default()),
        )
        .unwrap()
        .with_checkpoint_cache(64 * 1024 * 1024)
        .with_vector_only_checkpoints(true)
        .with_centroid_blocks(true)
        .with_centroid_probes(4),
    );
    let principal = Principal::local("fresh-exp-tenant".into()).unwrap();
    let schema = IndexSchema {
        version: 1,
        dimension: 4,
        metric: Metric::Cosine,
    };
    catalog
        .create_bucket(principal.tenant(), "bucket")
        .await
        .unwrap();
    let record = catalog
        .create_sharded_index(
            principal.tenant(),
            "bucket",
            "fresh-exp-idx",
            &schema,
            Vec::new(),
            SHARD_COUNT,
        )
        .await
        .unwrap();
    let shards = record.effective_shards().to_vec();
    let mut snaps = Vec::with_capacity(SHARD_COUNT);
    for (i, shard_id) in shards.iter().enumerate() {
        writer_engine
            .create_index(&principal, shard_id, &schema)
            .await
            .unwrap();
        let writer = writer_engine
            .claim_writer(&principal, shard_id, "w-exp")
            .await
            .unwrap();
        let mut mutations = Vec::with_capacity(s3v_index::MIN_RECORDS);
        for d in 0..s3v_index::MIN_RECORDS {
            let mut meta = BTreeMap::new();
            meta.insert("shard_id".into(), serde_json::json!(i as i64));
            mutations.push(Mutation::Upsert {
                document: Document {
                    key: format!("s{i}-doc-{d:04}"),
                    vector: vec![1.0, (d % 13) as f32 * 0.01, 0.0, 0.0],
                    metadata: meta,
                    text: None,
                },
            });
        }
        for (chunk_idx, chunk) in mutations.chunks(256).enumerate() {
            writer_engine
                .apply(
                    &principal,
                    shard_id,
                    &writer,
                    &format!("exp-req-{i}-{chunk_idx}"),
                    chunk.to_vec(),
                )
                .await
                .unwrap();
        }
        writer_engine
            .checkpoint(&principal, shard_id, &writer, 0)
            .await
            .unwrap();
        snaps.push(inner_meta.snapshot(shard_id).await.unwrap());
    }

    let api = Arc::new(
        Api::new(
            reader_engine.clone(),
            catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-exp".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true)
        .with_freshness_authority_enabled(true)
        .with_global_tree_shard_probes(8),
    );
    for (i, snap) in snaps.iter().enumerate() {
        reader_engine.seed_cached_eventual_snapshot_for_test(&shards[i], snap.clone());
        assert!(reader_engine.prewarm_index_from_storage(&shards[i]).await);
    }
    reader_engine.backdate_eventual_snapshot_timestamps(Duration::from_secs(10));

    let native = crate::api::native::NativeApi::new(api.clone());
    let ns_ref = crate::api::native::NamespaceRef {
        namespace: "bucket".into(),
        index: "fresh-exp-idx".into(),
    };
    let pub_res = native
        .publish_freshness_authority(&principal, &ns_ref)
        .await
        .unwrap();
    assert_eq!(pub_res.clean_shards, SHARD_COUNT);
    assert_eq!(pub_res.active_shards, 0);

    let proof = api
        .refresh_index_freshness_proof(&record, 500)
        .await
        .expect("clean freshness proof must load");

    let centers: Vec<Vec<f64>> = (0..SHARD_COUNT)
        .map(|i| vec![if i < 8 { 1.0 } else { -1.0 }, 0.0, 0.0, 0.0])
        .collect();
    let tree = Arc::new(LoadedGlobalReadTree {
        manifest: GlobalReadTreeManifest {
            format_version: GLOBAL_READ_TREE_FORMAT_VERSION,
            tenant: record.id.tenant.clone(),
            logical_index: record.id.index.clone(),
            shard_count: SHARD_COUNT,
            shard_ids: shards.clone(),
            l0_count: SHARD_COUNT,
            l0_centers: Vec::new(),
            coarse_shard_routing: (0..SHARD_COUNT).map(|i| vec![i]).collect(),
            shard_manifest_digests: Vec::new(),
            shard_rep_counts: Vec::new(),
            shard_rep_objects: Vec::new(),
            partition_map_version: None,
            partition_map_digest: None,
            created_at_ms: 1,
        },
        l0_centers_f32: s3v_index::FlatCentersF32::from_f64_rows(&centers),
        l0_centers: centers,
    });

    let all_eligible = || {
        let mut bits = s3v_format::ShardBitSet::new(SHARD_COUNT);
        let sparse: Vec<usize> = (0..SHARD_COUNT).collect();
        for &idx in &sparse {
            bits.insert(idx);
        }
        super::ShardFilterEligibility::from_cached_parts(
            Arc::new(bits),
            Arc::from(sparse.into_boxed_slice()),
            SHARD_COUNT,
            SHARD_COUNT,
            0,
        )
    };
    let initial_indices: Vec<usize> = (0..8).collect();
    let initial_snaps: BTreeMap<usize, Snapshot> = (0..8).map(|i| (i, snaps[i].clone())).collect();
    let make_req = |filter: Filter| NativeQueryRequest {
        namespace: ns_ref.clone(),
        mode: NativeQueryMode::Vector,
        vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
        text_query: None,
        top_k: 4,
        filter: Some(filter),
        fusion: crate::text::FusionStrategy::default(),
        include_vector: false,
        include_metadata: true,
        include_text: false,
    };

    // (1) Clean post-TTL expansion: zero-match forces expanding shards 8..16 with 0 metadata GETs.
    counters.reset();
    let collector = Arc::new(s3v_query::snapshot::explain::QueryExplainCollector::new());
    let hedge_budget = AtomicUsize::new(0);
    let (resp, _, _) = s3v_query::snapshot::explain::scope(
        Arc::clone(&collector),
        super::execute_native_vector_query_sharded_with_eligibility_and_budget(
            &api,
            &principal,
            &record,
            Some(initial_indices.clone()),
            Some(Arc::clone(&tree)),
            initial_snaps.clone(),
            ReadConsistency::Eventual {
                max_staleness_ms: 500,
            },
            0,
            Some(all_eligible()),
            Some(&proof),
            make_req(Filter::Eq {
                field: "shard_id".into(),
                value: serde_json::json!(-1),
            }),
            Vec::new(),
            0,
            &hedge_budget,
            tokio::time::Instant::now() + Duration::from_secs(10),
        ),
    )
    .await
    .unwrap();
    let explain = collector.finish();
    assert!(resp.hits.is_empty());
    assert!(explain.plan.expansion_rounds > 0, "expansion must execute");
    assert_eq!(explain.observed.initial_selected_shards, Some(8));
    assert_eq!(explain.observed.expansion_selected_shards, Some(8));
    assert_eq!(
        explain.observed.proof_verified_expansion_shards,
        Some(8),
        "all 8 expired clean expansion shards must verify via freshness proof"
    );
    assert_eq!(
        counters.snapshot_calls(),
        0,
        "proof-verified expansion shards must issue 0 ordinary snapshot metadata GETs"
    );

    // (2) Active/changed member in the expansion set (shard 12) MUST fall back authoritatively.
    let late_key = (0..1000)
        .map(|k| format!("exp-late-key-{k}"))
        .find(|k| s3v_format::shard_for_key(k, SHARD_COUNT) == 12)
        .expect("find key hashing to shard 12");
    let mut late_meta = BTreeMap::new();
    late_meta.insert("shard_id".into(), serde_json::json!(12_i64));
    late_meta.insert("tag".into(), serde_json::json!("late-s12"));
    super::write_mutations_sharded(
        &api,
        &principal,
        &record,
        "exp-active-s12",
        vec![Mutation::Upsert {
            document: Document {
                key: late_key.clone(),
                vector: vec![1.0, 0.0, 0.0, 0.0],
                metadata: late_meta,
                text: None,
            },
        }],
        false,
        true,
    )
    .await
    .unwrap();
    let binding = Api::freshness_binding_for_record(&record);
    let incarnation = Api::freshness_incarnation_for_record(&record);
    let (active_proof, _) = api
        .index_freshness_cache
        .get_or_refresh(blobs.as_ref(), &binding, &incarnation, Duration::ZERO)
        .await
        .unwrap()
        .expect("updated proof with active shard 12 must load");
    assert!(
        active_proof.bitmap.active_writer_mask().contains(12),
        "shard 12 must be marked active in updated freshness proof"
    );
    counters.reset();
    let collector2 = Arc::new(s3v_query::snapshot::explain::QueryExplainCollector::new());
    let (resp2, _, _) = s3v_query::snapshot::explain::scope(
        Arc::clone(&collector2),
        super::execute_native_vector_query_sharded_with_eligibility_and_budget(
            &api,
            &principal,
            &record,
            Some(initial_indices.clone()),
            Some(Arc::clone(&tree)),
            initial_snaps.clone(),
            ReadConsistency::Eventual {
                max_staleness_ms: 500,
            },
            0,
            Some(all_eligible()),
            Some(&active_proof),
            make_req(Filter::Eq {
                field: "tag".into(),
                value: serde_json::json!("late-s12"),
            }),
            Vec::new(),
            0,
            &hedge_budget,
            tokio::time::Instant::now() + Duration::from_secs(10),
        ),
    )
    .await
    .unwrap();
    let explain2 = collector2.finish();
    assert!(
        resp2.hits.iter().any(|h| h.key == late_key),
        "active shard in expansion set must return newly written doc {late_key}, got {:?}",
        resp2.hits
    );
    assert!(
        counters.snapshot_calls() >= 1,
        "active shard 12 must fall back to authoritative snapshot read"
    );
    assert!(
        explain2
            .observed
            .proof_verified_expansion_shards
            .unwrap_or(0)
            < 8,
        "active shard 12 must not be counted as proof-verified"
    );
    assert!(
        active_proof.verified_at.elapsed() < Duration::from_secs(10),
        "proof sanity check"
    );

    // (3) Expired proof cannot authorize stale reuse during expansion.
    reader_engine.backdate_eventual_snapshot_timestamps(Duration::from_secs(10));
    let mut expired_proof = (*proof).clone();
    expired_proof.verified_at = std::time::Instant::now() - Duration::from_secs(10);
    counters.reset();
    let collector3 = Arc::new(s3v_query::snapshot::explain::QueryExplainCollector::new());
    let _ = s3v_query::snapshot::explain::scope(
        Arc::clone(&collector3),
        super::execute_native_vector_query_sharded_with_eligibility_and_budget(
            &api,
            &principal,
            &record,
            Some(initial_indices),
            Some(tree),
            initial_snaps,
            ReadConsistency::Eventual {
                max_staleness_ms: 500,
            },
            0,
            Some(all_eligible()),
            Some(&expired_proof),
            make_req(Filter::Eq {
                field: "shard_id".into(),
                value: serde_json::json!(-1),
            }),
            Vec::new(),
            0,
            &hedge_budget,
            tokio::time::Instant::now() + Duration::from_secs(10),
        ),
    )
    .await
    .unwrap();
    let explain3 = collector3.finish();
    assert!(
        counters.snapshot_calls() >= 8,
        "expired proof must not suppress expansion snapshot GETs, got {}",
        counters.snapshot_calls()
    );
    assert_eq!(
        explain3.observed.proof_verified_expansion_shards,
        Some(0),
        "expired proof must verify 0 expansion shards"
    );
}

#[tokio::test]
async fn fallback_eligibility_preserves_pruning_with_freshness_proof() {
    use crate::api::ApiConfig;
    use crate::metadata::Metadata;
    use crate::model::{Document, IndexSchema, Metric};
    use crate::query::Filter;
    use s3v_catalog::Catalog;

    const SHARD_COUNT: usize = 16;
    let inner_store = Arc::new(object_store::memory::InMemory::new());
    let blobs = Arc::new(
        crate::storage::ObjectStoreBlob::with_limits(inner_store, 64, Duration::from_secs(5))
            .unwrap(),
    );
    let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
    let catalog = Arc::new(crate::catalog::MemoryCatalog::new(metadata.clone()));
    let writer_engine = Arc::new(
        Engine::with_limits_and_metrics(
            metadata.clone(),
            blobs.clone(),
            crate::engine::EngineLimits {
                cpu_tasks: 8,
                background_operations: 8,
                ..crate::engine::EngineLimits::default()
            },
            Arc::new(crate::metrics::Metrics::default()),
        )
        .unwrap()
        .with_vector_only_checkpoints(true)
        .with_centroid_blocks(true),
    );
    let engine = Arc::new(
        Engine::with_limits_and_metrics(
            metadata.clone(),
            blobs.clone(),
            crate::engine::EngineLimits {
                cpu_tasks: 8,
                background_operations: 8,
                ..crate::engine::EngineLimits::default()
            },
            Arc::new(crate::metrics::Metrics::default()),
        )
        .unwrap()
        .with_checkpoint_cache(64 * 1024 * 1024)
        .with_vector_only_checkpoints(true)
        .with_centroid_blocks(true)
        .with_centroid_probes(4),
    );
    let principal = Principal::local("fresh-fb-tenant".into()).unwrap();
    let schema = IndexSchema {
        version: 1,
        dimension: 4,
        metric: Metric::Cosine,
    };
    catalog
        .create_bucket(principal.tenant(), "bucket")
        .await
        .unwrap();
    let record = catalog
        .create_sharded_index(
            principal.tenant(),
            "bucket",
            "fresh-fb-idx",
            &schema,
            Vec::new(),
            SHARD_COUNT,
        )
        .await
        .unwrap();
    let shards = record.effective_shards().to_vec();
    for (i, shard_id) in shards.iter().enumerate() {
        writer_engine
            .create_index(&principal, shard_id, &schema)
            .await
            .unwrap();
        let writer = writer_engine
            .claim_writer(&principal, shard_id, "w-fb")
            .await
            .unwrap();
        let mut mutations = Vec::with_capacity(s3v_index::MIN_RECORDS);
        for d in 0..s3v_index::MIN_RECORDS {
            let mut meta = BTreeMap::new();
            meta.insert("shard_id".into(), serde_json::json!(i as i64));
            mutations.push(Mutation::Upsert {
                document: Document {
                    key: format!("fb-s{i}-doc-{d:04}"),
                    vector: vec![1.0, (d % 11) as f32 * 0.01, 0.0, 0.0],
                    metadata: meta,
                    text: None,
                },
            });
        }
        for (chunk_idx, chunk) in mutations.chunks(256).enumerate() {
            writer_engine
                .apply(
                    &principal,
                    shard_id,
                    &writer,
                    &format!("fb-req-{i}-{chunk_idx}"),
                    chunk.to_vec(),
                )
                .await
                .unwrap();
        }
        writer_engine
            .checkpoint(&principal, shard_id, &writer, 0)
            .await
            .unwrap();
        let snap = metadata.snapshot(shard_id).await.unwrap();
        engine.seed_cached_eventual_snapshot_for_test(shard_id, snap);
        assert!(engine.prewarm_index_from_storage(shard_id).await);
    }

    let api = Arc::new(
        Api::new(
            engine.clone(),
            catalog,
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-fb".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true)
        .with_freshness_authority_enabled(true),
    );
    let native = crate::api::native::NativeApi::new(api.clone());
    let ns_ref = crate::api::native::NamespaceRef {
        namespace: "bucket".into(),
        index: "fresh-fb-idx".into(),
    };
    let members = engine.collect_resident_group_directory_members(&shards, 3_600_000);
    let gd_binding = Api::group_directory_binding_for_record(&record);
    let (gd, _) = api
        .refresh_group_directory_from_member_summaries(gd_binding.clone(), 8, &members, 1_000)
        .unwrap();
    engine.backdate_eventual_snapshot_timestamps(Duration::from_secs(10));

    native
        .publish_freshness_authority(&principal, &ns_ref)
        .await
        .unwrap();
    let proof = api
        .refresh_index_freshness_proof(&record, 500)
        .await
        .unwrap();

    let zero_filter = Filter::Eq {
        field: "shard_id".into(),
        value: serde_json::json!(-1),
    };
    let s0_filter = Filter::Eq {
        field: "shard_id".into(),
        value: serde_json::json!(0),
    };

    // (a) Absent group directory: proof-aware fallback still prunes expired clean shards.
    let elig_absent =
        super::ShardFilterEligibility::from_eventual_cache_with_group_directory_with_proof(
            &engine,
            &shards,
            500,
            Some(&zero_filter),
            None,
            Some(&proof),
        )
        .unwrap();
    assert_eq!(elig_absent.eligible_count(), 0);
    assert!(elig_absent.skipped_max_age_ms() < 500);

    let elig_absent_s0 =
        super::ShardFilterEligibility::from_eventual_cache_with_group_directory_with_proof(
            &engine,
            &shards,
            500,
            Some(&s0_filter),
            None,
            Some(&proof),
        )
        .unwrap();
    assert_eq!(elig_absent_s0.eligible_count(), 1);
    assert!(elig_absent_s0.allows(0));

    // (b) Present group directory with expired resident snapshots: proof verifies groups cleanly.
    let elig_gd =
        super::ShardFilterEligibility::from_eventual_cache_with_group_directory_with_proof(
            &engine,
            &shards,
            500,
            Some(&s0_filter),
            Some((&gd, &gd_binding)),
            Some(&proof),
        )
        .unwrap();
    assert_eq!(elig_gd.eligible_count(), 1);
    assert!(elig_gd.allows(0));

    // (c) Mismatched directory binding falls back to proof-aware per-shard pruning.
    let mut bad_binding = gd_binding.clone();
    bad_binding.logical_index = "other-index".into();
    let elig_bad_dir =
        super::ShardFilterEligibility::from_eventual_cache_with_group_directory_with_proof(
            &engine,
            &shards,
            500,
            Some(&s0_filter),
            Some((&gd, &bad_binding)),
            Some(&proof),
        )
        .unwrap();
    assert_eq!(elig_bad_dir.eligible_count(), 1);
    assert!(elig_bad_dir.allows(0));

    // (d) Without proof, expired snapshots lose pruning conservatively.
    let elig_no_proof =
        super::ShardFilterEligibility::from_eventual_cache_with_group_directory_with_proof(
            &engine,
            &shards,
            500,
            Some(&s0_filter),
            Some((&gd, &gd_binding)),
            None,
        )
        .unwrap();
    assert_eq!(elig_no_proof.eligible_count(), SHARD_COUNT);
}

#[tokio::test]
async fn proof_aware_group_directory_bootstrap_and_eligibility_cache_hit() {
    use crate::api::ApiConfig;
    use crate::api::native::{NamespaceRef, NativeApi, NativeQueryMode, NativeQueryRequest};
    use crate::engine::ReadConsistency;
    use crate::query::Filter;

    let fx = setup_auto_gd_fixture("proof-gd-boot", 32).await;
    for shard_id in &fx.shards {
        assert!(fx.engine.prewarm_index_from_storage(shard_id).await);
    }
    let api = Arc::new(
        Api::new(
            fx.engine.clone(),
            fx.catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "auto-gd-reader".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true)
        .with_freshness_authority_enabled(true),
    );
    let writer_api = Arc::new(
        Api::new(
            fx.writer_engine.clone(),
            fx.catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-auto-gd".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true)
        .with_freshness_authority_enabled(true),
    );
    let writer_native = NativeApi::new(writer_api);
    let native = NativeApi::new(api.clone());
    let ns_ref = NamespaceRef {
        namespace: "bucket".into(),
        index: "auto-gd".into(),
    };
    writer_native
        .publish_freshness_authority(&fx.principal, &ns_ref)
        .await
        .unwrap();

    // Expire all resident snapshots past max_staleness_ms=5_000 while keeping them clean.
    fx.engine
        .backdate_eventual_snapshot_timestamps(Duration::from_secs(30));
    let proof = api
        .refresh_index_freshness_proof(&fx.record, 5_000)
        .await
        .unwrap();

    // Legacy proof-less collector still omits expired snapshots.
    assert!(
        fx.engine
            .collect_resident_group_directory_members(&fx.shards, 5_000)
            .is_empty()
    );
    // Proof-aware collector admits expired clean snapshots without mutating fetched_at.
    assert_eq!(
        fx.engine
            .collect_resident_group_directory_members_with_proof(&fx.shards, 5_000, Some(&proof))
            .len(),
        32
    );
    assert!(
        fx.engine
            .collect_resident_group_directory_members(&fx.shards, 5_000)
            .is_empty(),
        "proof-aware collection must not refresh original fetched_at"
    );
    assert!(
        api.cached_group_directory(fx.record.id.tenant.as_str(), fx.record.id.index.as_str())
            .is_none()
    );

    let filter_beta = Filter::Eq {
        field: "tag".into(),
        value: serde_json::json!("beta"),
    };
    let make_req = || NativeQueryRequest {
        namespace: ns_ref.clone(),
        mode: NativeQueryMode::Vector,
        vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
        text_query: None,
        top_k: 4,
        filter: Some(filter_beta.clone()),
        fusion: crate::text::FusionStrategy::default(),
        include_metadata: false,
        include_text: false,
        include_vector: false,
    };
    let make_opts = || crate::api::native::NativeQueryOptions {
        consistency: ReadConsistency::Eventual {
            max_staleness_ms: 5_000,
        },
        explain: true,
        ..crate::api::native::NativeQueryOptions::default()
    };
    // First filtered query triggers proof-aware background GroupDirectory bootstrap.
    let _ = native
        .query_with_options(&fx.principal, make_req(), make_opts())
        .await
        .unwrap();

    let key = crate::checkpoint::GroupDirectoryCacheKey::new(
        fx.record.id.tenant.as_str(),
        fx.record.id.index.as_str(),
    );
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if api
                .cached_group_directory(&key.tenant, &key.logical_index)
                .is_some_and(|d| d.groups().iter().all(|g| g.complete))
            {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("proof-aware background refresh must populate a complete GroupDirectory");

    // Subsequent filtered query resolves via proof_view / warm_view and caches eligibility.
    let second = native
        .query_with_options(&fx.principal, make_req(), make_opts())
        .await
        .unwrap();
    let second_obs = &second.explain.as_ref().expect("explain on second").observed;
    assert!(
        matches!(
            second_obs.eligibility_source.as_deref(),
            Some("proof_view" | "warm_view")
        ),
        "expected proof_view/warm_view after bootstrap, got {:?}",
        second_obs.eligibility_source
    );
    assert_eq!(second_obs.io.by_family.wal.attempts, 0);
    assert_eq!(second_obs.io.by_family.other.attempts, 0);
    let hits_before_third = api
        .filter_eligibility_cache
        .hits
        .load(std::sync::atomic::Ordering::Relaxed);
    let third = native
        .query_with_options(&fx.principal, make_req(), make_opts())
        .await
        .unwrap();
    let third_obs = &third.explain.as_ref().expect("explain on third").observed;
    assert!(
        api.filter_eligibility_cache
            .hits
            .load(std::sync::atomic::Ordering::Relaxed)
            > hits_before_third,
        "repeated identical filter must hit filter_eligibility_cache"
    );
    assert_eq!(third_obs.io.by_family.wal.attempts, 0);
    assert_eq!(third_obs.io.by_family.other.attempts, 0);

    // A no-op incremental refresh with unchanged resident members must preserve
    // publish_seq and keep filter_eligibility_cache warm.
    let seq_before = api
        .group_directory_publish_order
        .lock()
        .published_seq_of(&key)
        .expect("published_seq after bootstrap");
    let full_members = fx
        .engine
        .collect_resident_group_directory_members_with_proof(&fx.shards, 5_000, Some(&proof));
    let binding = Api::group_directory_binding_for_record(&fx.record);
    let (_, rebuilt) = api
        .refresh_group_directory_from_member_summaries(binding, 16, &full_members, 9_999)
        .unwrap();
    assert_eq!(
        rebuilt, 0,
        "unchanged members must be a no-op incremental refresh"
    );
    assert_eq!(
        api.group_directory_publish_order
            .lock()
            .published_seq_of(&key),
        Some(seq_before),
        "no-op incremental refresh must not bump publish_seq"
    );
    let hits_before_fourth = api
        .filter_eligibility_cache
        .hits
        .load(std::sync::atomic::Ordering::Relaxed);
    let _fourth = native
        .query_with_options(&fx.principal, make_req(), make_opts())
        .await
        .unwrap();
    assert!(
        api.filter_eligibility_cache
            .hits
            .load(std::sync::atomic::Ordering::Relaxed)
            > hits_before_fourth,
        "public no-op refresh must keep filter_eligibility_cache warm"
    );
    let rendered = String::from_utf8(fx.engine.metrics().encode_for_test().unwrap()).unwrap();
    let metric_val = |metric: &str, outcome: &str| -> u64 {
        let needle = format!("{metric}{{outcome=\"{outcome}\"}} ");
        rendered
            .lines()
            .find_map(|line| line.strip_prefix(&needle))
            .unwrap_or_else(|| panic!("missing metric series {needle} in:\n{rendered}"))
            .parse::<u64>()
            .unwrap_or_else(|e| panic!("invalid counter value for {needle}: {e}"))
    };
    assert_eq!(
        metric_val(
            "s3search_group_directory_member_collect_total",
            "stale_without_proof"
        ),
        64,
        "two legacy proof-less collections of 32 stale shards must record exactly 64 stale_without_proof"
    );
    assert_eq!(
        metric_val(
            "s3search_group_directory_member_collect_total",
            "missing_snapshot"
        ),
        0
    );
    assert!(
        metric_val(
            "s3search_group_directory_member_collect_total",
            "complete_member"
        ) >= 64,
        "two explicit proof-aware collections of 32 shards must record at least 64 complete_member"
    );
    assert!(
        metric_val(
            "s3search_group_directory_group_verify_total",
            "verified_group"
        ) >= 2,
        "proof_view verification over two 16-shard groups must record at least 2 verified_group"
    );
    assert_eq!(
        metric_val(
            "s3search_group_directory_group_verify_total",
            "incomplete_group"
        ),
        0
    );
}

#[tokio::test]
async fn proof_aware_partial_group_directory_upgrades_without_bg_refresh() {
    use crate::api::ApiConfig;
    use crate::api::native::{NamespaceRef, NativeApi, NativeQueryMode, NativeQueryRequest};
    use crate::engine::ReadConsistency;
    use crate::query::Filter;

    let fx = setup_auto_gd_fixture("proof-gd-upgrade", 32).await;
    for shard_id in &fx.shards {
        assert!(fx.engine.prewarm_index_from_storage(shard_id).await);
    }
    let all_members = fx
        .engine
        .collect_resident_group_directory_members(&fx.shards, 30_000);
    assert_eq!(all_members.len(), 32);

    let api = Arc::new(
        Api::new(
            fx.engine.clone(),
            fx.catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "auto-gd-reader".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true)
        .with_freshness_authority_enabled(true),
    );
    // Seed a partial directory (only shards 0..8 complete; remaining groups incomplete).
    let partial_members: Vec<_> = all_members
        .iter()
        .cloned()
        .map(|mut m| {
            if m.shard >= 8 {
                m.page_filter = None;
                m.filter_hints = None;
            }
            m
        })
        .collect();
    let binding = Api::group_directory_binding_for_record(&fx.record);
    let (partial_dir, _) = api
        .refresh_group_directory_from_member_summaries(binding, 8, &partial_members, 1_000)
        .unwrap();
    assert!(partial_dir.groups().iter().any(|g| !g.complete));

    let writer_api = Arc::new(
        Api::new(
            fx.writer_engine.clone(),
            fx.catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-auto-gd".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true)
        .with_freshness_authority_enabled(true),
    );
    let writer_native = NativeApi::new(writer_api);
    let native = NativeApi::new(api.clone());
    let ns_ref = NamespaceRef {
        namespace: "bucket".into(),
        index: "auto-gd".into(),
    };
    writer_native
        .publish_freshness_authority(&fx.principal, &ns_ref)
        .await
        .unwrap();
    fx.engine
        .backdate_eventual_snapshot_timestamps(Duration::from_secs(10));

    let req = NativeQueryRequest {
        namespace: ns_ref.clone(),
        mode: NativeQueryMode::Vector,
        vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
        text_query: None,
        top_k: 4,
        filter: Some(Filter::Eq {
            field: "tag".into(),
            value: serde_json::json!("beta"),
        }),
        fusion: crate::text::FusionStrategy::default(),
        include_metadata: false,
        include_text: false,
        include_vector: false,
    };
    let res = native
        .query_with_options(
            &fx.principal,
            req,
            crate::api::native::NativeQueryOptions {
                consistency: ReadConsistency::Eventual {
                    max_staleness_ms: 500,
                },
                explain: true,
                ..crate::api::native::NativeQueryOptions::default()
            },
        )
        .await
        .unwrap();
    let elig_src = res
        .explain
        .as_ref()
        .and_then(|e| e.observed.eligibility_source.as_deref());
    assert_eq!(elig_src, Some("proof_view"));

    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if api
                .cached_group_directory(fx.record.id.tenant.as_str(), fx.record.id.index.as_str())
                .is_some_and(|d| d.groups().iter().all(|g| g.complete))
            {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("partial GroupDirectory must upgrade to complete groups under freshness authority");
}

#[tokio::test]
async fn collect_resident_group_directory_members_with_proof_negative_controls() {
    use crate::api::ApiConfig;
    use crate::api::native::{NamespaceRef, NativeApi};
    use crate::checkpoint::snapshot_freshness::{ChangedShardBitmap, VerifiedIndexFreshnessProof};

    let fx = setup_auto_gd_fixture("proof-gd-neg", 32).await;
    for shard_id in &fx.shards {
        assert!(fx.engine.prewarm_index_from_storage(shard_id).await);
    }
    let api = Arc::new(
        Api::new(
            fx.engine.clone(),
            fx.catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "auto-gd-reader".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true)
        .with_freshness_authority_enabled(true),
    );
    let writer_api = Arc::new(
        Api::new(
            fx.writer_engine.clone(),
            fx.catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-auto-gd".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true)
        .with_freshness_authority_enabled(true),
    );
    let writer_native = NativeApi::new(writer_api);
    let ns_ref = NamespaceRef {
        namespace: "bucket".into(),
        index: "auto-gd".into(),
    };
    writer_native
        .publish_freshness_authority(&fx.principal, &ns_ref)
        .await
        .unwrap();
    fx.engine
        .backdate_eventual_snapshot_timestamps(Duration::from_secs(10));
    let base = api
        .refresh_index_freshness_proof(&fx.record, 500)
        .await
        .unwrap();

    let mut active_mask = base.bitmap.active_writer_mask().clone();
    active_mask.insert(0);
    let active_bitmap = ChangedShardBitmap::new(
        base.binding.clone(),
        base.epoch,
        active_mask,
        base.bitmap.shard_generations().to_vec(),
        base.bitmap.covered_wal_positions().to_vec(),
    )
    .unwrap();
    let mut changed_gens = base.bitmap.shard_generations().to_vec();
    changed_gens[1] = changed_gens[1].saturating_add(1);
    let changed_bitmap = ChangedShardBitmap::new(
        base.binding.clone(),
        base.epoch,
        base.bitmap.active_writer_mask().clone(),
        changed_gens,
        base.bitmap.covered_wal_positions().to_vec(),
    )
    .unwrap();

    let make_proof =
        |binding, incarnation, epoch, bitmap, verified_at| VerifiedIndexFreshnessProof {
            binding,
            incarnation,
            epoch,
            bitmap_ref: base.bitmap_ref.clone(),
            bitmap: Arc::new(bitmap),
            verified_at,
        };
    let mut bad_idx_binding = base.binding.clone();
    bad_idx_binding.logical_index = "other-idx".into();
    let bad_idx_bitmap = ChangedShardBitmap::new(
        bad_idx_binding.clone(),
        base.epoch,
        base.bitmap.active_writer_mask().clone(),
        base.bitmap.shard_generations().to_vec(),
        base.bitmap.covered_wal_positions().to_vec(),
    )
    .unwrap();
    let bad_idx_proof = Arc::new(make_proof(
        bad_idx_binding.clone(),
        base.incarnation.clone(),
        base.epoch,
        bad_idx_bitmap,
        std::time::Instant::now(),
    ));
    let mut bad_tenant_binding = base.binding.clone();
    bad_tenant_binding.tenant = "other-tenant".into();
    let mut bad_count_binding = base.binding.clone();
    bad_count_binding.shard_count = 16;

    let cases: Vec<(&str, Option<VerifiedIndexFreshnessProof>, usize)> = vec![
        ("missing_proof", None, 0),
        (
            "expired_proof",
            Some(make_proof(
                base.binding.clone(),
                base.incarnation.clone(),
                base.epoch,
                (*base.bitmap).clone(),
                std::time::Instant::now()
                    .checked_sub(Duration::from_secs(10))
                    .unwrap(),
            )),
            0,
        ),
        (
            "active_writer_shard0",
            Some(make_proof(
                base.binding.clone(),
                base.incarnation.clone(),
                base.epoch,
                active_bitmap,
                std::time::Instant::now(),
            )),
            31,
        ),
        (
            "changed_shard1",
            Some(make_proof(
                base.binding.clone(),
                base.incarnation.clone(),
                base.epoch,
                changed_bitmap,
                std::time::Instant::now(),
            )),
            31,
        ),
        (
            "mismatched_logical_index_bitmap",
            Some(make_proof(
                bad_idx_binding.clone(),
                base.incarnation.clone(),
                base.epoch,
                (*base.bitmap).clone(),
                std::time::Instant::now(),
            )),
            0,
        ),
        (
            "mismatched_tenant",
            Some(make_proof(
                bad_tenant_binding,
                base.incarnation.clone(),
                base.epoch,
                (*base.bitmap).clone(),
                std::time::Instant::now(),
            )),
            0,
        ),
        (
            "mismatched_shard_count",
            Some(make_proof(
                bad_count_binding,
                base.incarnation.clone(),
                base.epoch,
                (*base.bitmap).clone(),
                std::time::Instant::now(),
            )),
            0,
        ),
    ];

    for (name, proof, expected_len) in cases {
        let got = fx
            .engine
            .collect_resident_group_directory_members_with_proof(&fx.shards, 500, proof.as_ref());
        assert_eq!(
            got.len(),
            expected_len,
            "case {name}: unexpected member count"
        );
        if name == "active_writer_shard0" {
            assert!(
                got.iter().all(|m| m.shard != 0),
                "case {name}: shard 0 must be omitted"
            );
        }
        if name == "changed_shard1" {
            assert!(
                got.iter().all(|m| m.shard != 1),
                "case {name}: shard 1 must be omitted"
            );
        }
    }

    // Mismatched incarnation passed to maybe_refresh_group_directory_from_resident_cache_with_proof
    // must be dropped so expired snapshots cannot publish a directory.
    let bad_inc_proof = Arc::new(make_proof(
        base.binding.clone(),
        format!("{}-mismatch", base.incarnation),
        base.epoch,
        (*base.bitmap).clone(),
        std::time::Instant::now(),
    ));
    let handle = api
        .maybe_refresh_group_directory_from_resident_cache_with_proof_handle(
            &fx.record,
            500,
            Some(bad_inc_proof),
        )
        .expect("refresh task should be admitted and scheduled");
    tokio::time::timeout(Duration::from_secs(5), handle)
        .await
        .expect("scheduled refresh must finish within deadline")
        .expect("scheduled refresh must not panic");
    assert!(
        api.cached_group_directory(fx.record.id.tenant.as_str(), fx.record.id.index.as_str())
            .is_none(),
        "mismatched incarnation proof must be dropped before directory refresh"
    );

    // Self-consistent foreign logical_index proof + bitmap must also be dropped at
    // the refresh boundary before collecting expired resident snapshots.
    let api_foreign_idx = Api::new(
        fx.engine.clone(),
        fx.catalog.clone(),
        ApiConfig {
            region: "us-east-1".into(),
            account_id: "000000000000".into(),
            writer_owner: "auto-gd-reader".into(),
        },
    )
    .unwrap()
    .with_group_directory_enabled(true)
    .with_freshness_authority_enabled(true);
    let foreign_handle = api_foreign_idx
        .maybe_refresh_group_directory_from_resident_cache_with_proof_handle(
            &fx.record,
            500,
            Some(bad_idx_proof),
        )
        .expect("foreign-index refresh task should be admitted and scheduled");
    tokio::time::timeout(Duration::from_secs(5), foreign_handle)
        .await
        .expect("foreign-index refresh must finish within deadline")
        .expect("foreign-index refresh must not panic");
    assert!(
        api_foreign_idx
            .cached_group_directory(fx.record.id.tenant.as_str(), fx.record.id.index.as_str())
            .is_none(),
        "self-consistent foreign logical_index proof must be dropped before directory refresh"
    );
}

#[tokio::test]
async fn all_unmergeable_directory_suppresses_fallback_refresh_until_cut_changes() {
    use crate::api::ApiConfig;
    use crate::api::native::{NamespaceRef, NativeApi, NativeQueryMode, NativeQueryRequest};
    use crate::engine::ReadConsistency;
    use crate::query::Filter;

    let fx = setup_auto_gd_fixture("all-unmerge-fb", 32).await;
    for shard_id in &fx.shards {
        assert!(fx.engine.prewarm_index_from_storage(shard_id).await);
    }
    let writer_api = Arc::new(
        Api::new(
            fx.writer_engine.clone(),
            fx.catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-auto-gd".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true)
        .with_freshness_authority_enabled(true),
    );
    let api = Arc::new(
        Api::new(
            fx.engine.clone(),
            fx.catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "auto-gd-reader".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true)
        .with_freshness_authority_enabled(true),
    );
    let writer_native = NativeApi::new(writer_api);
    let native = NativeApi::new(api.clone());
    let ns_ref = NamespaceRef {
        namespace: "bucket".into(),
        index: "auto-gd".into(),
    };
    writer_native
        .publish_freshness_authority(&fx.principal, &ns_ref)
        .await
        .unwrap();

    // Build an all-unmergeable 32-shard directory where every group has valid
    // member summaries whose combined field count exceeds 64.
    let mut hints_a = s3v_index::centroid_blocks::ClusterFilterHints::default();
    let mut hints_b = s3v_index::centroid_blocks::ClusterFilterHints::default();
    let mut meta_a = BTreeMap::new();
    let mut meta_b = BTreeMap::new();
    for i in 0..40 {
        meta_a.insert(format!("fa_{i}"), serde_json::json!(i));
        meta_b.insert(format!("fb_{i}"), serde_json::json!(i));
    }
    hints_a.observe_metadata(&meta_a);
    hints_b.observe_metadata(&meta_b);
    let mut members = fx
        .engine
        .collect_resident_group_directory_members(&fx.shards, 30_000);
    assert_eq!(members.len(), 32);
    for (idx, m) in members.iter_mut().enumerate() {
        m.filter_hints = Some(if idx % 2 == 0 {
            hints_a.clone()
        } else {
            hints_b.clone()
        });
    }
    let binding = Api::group_directory_binding_for_record(&fx.record);
    let (dir, _) = api
        .refresh_group_directory_from_member_summaries(binding, 16, &members, 1_000)
        .unwrap();
    assert!(
        dir.groups()
            .iter()
            .all(|g| g.complete && g.aggregate_page_filter.is_some() && g.merged_hints.is_none()),
        "every group must be Bloom-only complete when hints exceed 64 merged fields"
    );

    fx.engine
        .backdate_eventual_snapshot_timestamps(Duration::from_secs(10));
    let proof = api
        .refresh_index_freshness_proof(&fx.record, 500)
        .await
        .unwrap();
    let filter_beta = Filter::Eq {
        field: "tag".into(),
        value: serde_json::json!("beta"),
    };
    let (res, reason) = api.resolve_warm_filter_eligibility_with_proof_detailed(
        &fx.record,
        500,
        &filter_beta,
        &proof,
    );
    assert!(
        res.is_some(),
        "Bloom-only complete groups must stay eligible through verified proof view"
    );
    assert_eq!(reason, None);

    let key = crate::checkpoint::GroupDirectoryCacheKey::new(
        fx.record.id.tenant.as_str(),
        fx.record.id.index.as_str(),
    );
    let cached = api.cached_group_directory(&key.tenant, &key.logical_index);
    assert!(
        !api.cached_group_directory_needs_refresh(&fx.record, cached.as_deref()),
        "all-unmergeable Bloom-only directory with unchanged member cuts must suppress fallback refresh"
    );
    let seq_before = api
        .group_directory_publish_order
        .lock()
        .published_seq_of(&key);
    let out = native
        .query_with_options(
            &fx.principal,
            NativeQueryRequest {
                namespace: ns_ref,
                mode: NativeQueryMode::Vector,
                vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                text_query: None,
                top_k: 4,
                filter: Some(filter_beta),
                fusion: crate::text::FusionStrategy::default(),
                include_metadata: false,
                include_text: false,
                include_vector: false,
            },
            crate::api::native::NativeQueryOptions {
                consistency: ReadConsistency::Eventual {
                    max_staleness_ms: 500,
                },
                explain: true,
                ..crate::api::native::NativeQueryOptions::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(
        out.explain
            .as_ref()
            .and_then(|e| e.observed.proof_eligibility_fallback_reason.as_deref()),
        None
    );
    assert!(
        api.group_directory_refresh_last_ms
            .lock()
            .peek(&key)
            .is_none(),
        "proof view path must not schedule a background refresh for unchanged all-unmergeable groups"
    );
    assert_eq!(
        api.group_directory_publish_order
            .lock()
            .published_seq_of(&key),
        seq_before
    );

    // Advancing shard 0's cached snapshot cut must re-enable refresh.
    use crate::metadata::Metadata;
    let mut updated_snap = fx.metadata.snapshot(&fx.shards[0]).await.unwrap();
    if let Some(m) = updated_snap.manifest.as_mut() {
        m.generation = m.generation.saturating_add(1);
    }
    fx.engine
        .seed_cached_eventual_snapshot_for_test(&fx.shards[0], updated_snap);
    assert!(
        api.cached_group_directory_needs_refresh(&fx.record, cached.as_deref()),
        "changed member cut must re-enable fallback directory refresh"
    );
}

#[tokio::test]
async fn bloom_only_collection_metrics_and_same_cut_hint_upgrade_through_proof_view() {
    use crate::api::ApiConfig;
    use crate::api::native::{NamespaceRef, NativeApi, NativeQueryMode, NativeQueryRequest};
    use crate::engine::ReadConsistency;
    use crate::metadata::Metadata;
    use crate::query::Filter;

    let fx = setup_auto_gd_fixture("bloom-same-cut", 32).await;
    for shard_id in &fx.shards {
        assert!(fx.engine.prewarm_index_from_storage(shard_id).await);
    }

    let full_members = fx
        .engine
        .collect_resident_group_directory_members(&fx.shards, 30_000);
    assert_eq!(full_members.len(), 32);
    assert!(
        full_members
            .iter()
            .all(|m| m.page_filter.is_some() && m.filter_hints.is_some())
    );

    // Override shard 0 as PageFilterOnly and shard 1 as truncated hints (with valid PageFilter).
    let snap0 = fx.metadata.snapshot(&fx.shards[0]).await.unwrap();
    let snap1 = fx.metadata.snapshot(&fx.shards[1]).await.unwrap();
    let pf0 = full_members[0].page_filter.clone();
    let pf1 = full_members[1].page_filter.clone();
    let mut truncated_hints = full_members[1].filter_hints.clone().unwrap();
    truncated_hints.fields_truncated = true;
    fx.engine.override_shard_filter_summary_for_test(
        &fx.shards[0],
        &snap0,
        pf0.clone(),
        None,
        false,
    );
    fx.engine.override_shard_filter_summary_for_test(
        &fx.shards[1],
        &snap1,
        pf1.clone(),
        Some(truncated_hints),
        false,
    );

    let metric_val = |rendered: &str, outcome: &str| -> u64 {
        let needle =
            format!("s3search_group_directory_member_collect_total{{outcome=\"{outcome}\"}} ");
        rendered
            .lines()
            .find_map(|line| line.strip_prefix(&needle))
            .unwrap_or_else(|| panic!("missing metric series {needle} in:\n{rendered}"))
            .parse::<u64>()
            .unwrap()
    };
    let before_rendered =
        String::from_utf8(fx.engine.metrics().encode_for_test().unwrap()).unwrap();
    let pfo_before = metric_val(&before_rendered, "page_filter_only");
    let invalid_before = metric_val(&before_rendered, "invalid_or_truncated_hints");
    let complete_before = metric_val(&before_rendered, "complete_member");

    let degraded_members = fx
        .engine
        .collect_resident_group_directory_members(&fx.shards, 30_000);
    assert_eq!(degraded_members.len(), 32);
    assert!(degraded_members[0].page_filter.is_some());
    assert!(degraded_members[0].filter_hints.is_none());
    assert!(degraded_members[1].page_filter.is_some());
    assert!(degraded_members[1].filter_hints.is_none());

    let after_rendered = String::from_utf8(fx.engine.metrics().encode_for_test().unwrap()).unwrap();
    assert_eq!(
        metric_val(&after_rendered, "page_filter_only") - pfo_before,
        1,
        "shard 0 must emit exactly one page_filter_only collection outcome"
    );
    assert_eq!(
        metric_val(&after_rendered, "invalid_or_truncated_hints") - invalid_before,
        1,
        "shard 1 must emit exactly one invalid_or_truncated_hints collection outcome"
    );
    assert_eq!(
        metric_val(&after_rendered, "complete_member") - complete_before,
        30
    );

    // Seed verified GroupDirectory with group 0 Bloom-only complete (not unmergeable).
    let writer_api = Arc::new(
        Api::new(
            fx.writer_engine.clone(),
            fx.catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-auto-gd".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true)
        .with_freshness_authority_enabled(true),
    );
    let api = Arc::new(
        Api::new(
            fx.engine.clone(),
            fx.catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "auto-gd-reader".into(),
            },
        )
        .unwrap()
        .with_group_directory_enabled(true)
        .with_freshness_authority_enabled(true),
    );
    let writer_native = NativeApi::new(writer_api);
    let native = NativeApi::new(api.clone());
    let ns_ref = NamespaceRef {
        namespace: "bucket".into(),
        index: "auto-gd".into(),
    };
    writer_native
        .publish_freshness_authority(&fx.principal, &ns_ref)
        .await
        .unwrap();
    fx.engine
        .backdate_eventual_snapshot_timestamps(Duration::from_secs(10));

    // Bootstrap the initial Bloom-only GroupDirectory via the resident-cache refresh path
    // so the pre-collection scoped hint-upgrade token is captured by production code.
    let key = crate::checkpoint::GroupDirectoryCacheKey::new(
        fx.record.id.tenant.as_str(),
        fx.record.id.index.as_str(),
    );
    let proof = api
        .refresh_index_freshness_proof(&fx.record, 500)
        .await
        .unwrap();
    api.maybe_refresh_group_directory_from_resident_cache_with_proof(&fx.record, 500, Some(proof));
    let seeded_dir = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if let Some(d) = api.cached_group_directory(&key.tenant, &key.logical_index) {
                break d;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("resident-cache refresh must publish initial Bloom-only GroupDirectory");
    assert!(seeded_dir.groups()[0].complete);
    assert!(seeded_dir.groups()[0].aggregate_page_filter.is_some());
    assert!(seeded_dir.groups()[0].merged_hints.is_none());

    // Before hint promotion, verified query stays Bloom-only and does not churn.
    assert!(
        !api.cached_group_directory_needs_refresh(&fx.record, Some(seeded_dir.as_ref())),
        "Bloom-only directory without hint promotion must stay quiet"
    );

    // Unrelated hint upgrades (different tenant AND different index in same tenant)
    // must NOT mark this Bloom-only directory for refresh.
    let unrelated_other_tenant = IndexId {
        tenant: "unrelated-tenant".into(),
        index: "other-s0".into(),
    };
    let unrelated_same_tenant = IndexId {
        tenant: fx.record.id.tenant.clone(),
        index: "other-logical-s0".into(),
    };
    fx.engine.override_shard_filter_summary_for_test(
        &unrelated_other_tenant,
        &snap0,
        pf0.clone(),
        full_members[0].filter_hints.clone(),
        true,
    );
    fx.engine.override_shard_filter_summary_for_test(
        &unrelated_same_tenant,
        &snap0,
        pf0.clone(),
        full_members[0].filter_hints.clone(),
        true,
    );
    assert!(
        !api.cached_group_directory_needs_refresh(&fx.record, Some(seeded_dir.as_ref())),
        "unrelated tenant or sibling index hint upgrades must not churn Bloom-only directory"
    );

    // Promote hints for shards 0 and 1 on the SAME cut (generation & WAL unchanged).
    fx.engine.override_shard_filter_summary_for_test(
        &fx.shards[0],
        &snap0,
        pf0.clone(),
        full_members[0].filter_hints.clone(),
        true,
    );
    fx.engine.override_shard_filter_summary_for_test(
        &fx.shards[1],
        &snap1,
        pf1.clone(),
        full_members[1].filter_hints.clone(),
        true,
    );
    assert!(
        api.cached_group_directory_needs_refresh(&fx.record, Some(seeded_dir.as_ref())),
        "hint upgrade token bump on member shard must mark Bloom-only directory for refresh"
    );

    // Caller-supplied refresh_group_directory_from_member_summaries with stale Bloom-only
    // members must NOT swallow the already-committed same-cut hint upgrade.
    let binding = Api::group_directory_binding_for_record(&fx.record);
    let (caller_seeded, _) = api
        .refresh_group_directory_from_member_summaries(binding, 16, &degraded_members, 1_500)
        .unwrap();
    assert!(caller_seeded.groups()[0].merged_hints.is_none());
    assert!(
        api.cached_group_directory_needs_refresh(&fx.record, Some(caller_seeded.as_ref())),
        "caller-supplied stale summaries must not acknowledge newer same-cut hint upgrades"
    );

    // Clear the bootstrap refresh cooldown so the proof_view query can immediately
    // schedule the same-cut hint upgrade refresh without waiting 2s in the test.
    api.group_directory_refresh_last_ms.lock().pop(&key);

    let req = NativeQueryRequest {
        namespace: ns_ref,
        mode: NativeQueryMode::Vector,
        vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
        text_query: None,
        top_k: 4,
        filter: Some(Filter::Eq {
            field: "tag".into(),
            value: serde_json::json!("beta"),
        }),
        fusion: crate::text::FusionStrategy::default(),
        include_metadata: false,
        include_text: false,
        include_vector: false,
    };
    let out = native
        .query_with_options(
            &fx.principal,
            req,
            crate::api::native::NativeQueryOptions {
                consistency: ReadConsistency::Eventual {
                    max_staleness_ms: 500,
                },
                explain: true,
                ..crate::api::native::NativeQueryOptions::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(
        out.explain
            .as_ref()
            .and_then(|e| e.observed.eligibility_source.as_deref()),
        Some("proof_view")
    );

    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if api
                .cached_group_directory(&key.tenant, &key.logical_index)
                .is_some_and(|d| {
                    d.groups()
                        .iter()
                        .all(|g| g.complete && g.merged_hints.is_some())
                })
            {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("same-cut hint promotion must upgrade Bloom-only GroupDirectory via proof_view");
}

#[tokio::test]
async fn sharded_write_escalates_partial_commit_capacity_to_unknown_outcome() {
    use crate::catalog::MemoryCatalog;
    use crate::metadata::{CommitRequest, Metadata};
    use crate::model::{
        CommitToken, Document, FORMAT_VERSION, IndexSchema, Metric, Snapshot, WriterToken,
    };
    use std::collections::HashSet;

    struct CapacityOnShardsMetadata {
        inner: Arc<crate::metadata::memory::MemoryMetadata>,
        fail_shards: HashSet<String>,
        commit_calls: Arc<std::sync::atomic::AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl Metadata for CapacityOnShardsMetadata {
        fn freshness_write_fence(
            &self,
            tenant: &str,
            bucket: &str,
            name: &str,
        ) -> Option<Arc<tokio::sync::RwLock<()>>> {
            self.inner.freshness_write_fence(tenant, bucket, name)
        }
        async fn create_index(&self, id: &IndexId, schema: &IndexSchema) -> Result<()> {
            self.inner.create_index(id, schema).await
        }
        async fn schema(&self, id: &IndexId) -> Result<IndexSchema> {
            self.inner.schema(id).await
        }
        async fn claim_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
            self.inner.claim_writer(id, owner).await
        }
        async fn ensure_api_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
            self.inner.ensure_api_writer(id, owner).await
        }
        async fn assigned_api_writer(
            &self,
            id: &IndexId,
            expected: &WriterToken,
            successor: &str,
        ) -> Result<WriterToken> {
            self.inner
                .assigned_api_writer(id, expected, successor)
                .await
        }
        async fn claim_writer_for_fence_epochs(
            &self,
            id: &IndexId,
            owner: &str,
            required: s3v_commit::WriterFenceEpochs,
        ) -> Result<WriterToken> {
            self.inner
                .claim_writer_for_fence_epochs(id, owner, required)
                .await
        }
        async fn lookup_request(
            &self,
            id: &IndexId,
            request_id: &str,
            digest: &str,
        ) -> Result<Option<CommitToken>> {
            self.inner.lookup_request(id, request_id, digest).await
        }
        async fn commit(&self, request: CommitRequest<'_>) -> Result<CommitToken> {
            self.commit_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if self.fail_shards.contains(&request.id.index) {
                return Err(Error::Capacity(crate::metadata::WAL_BATCH_CAPACITY.into()));
            }
            self.inner.commit(request).await
        }
        async fn snapshot(&self, id: &IndexId) -> Result<Snapshot> {
            self.inner.snapshot(id).await
        }
    }

    fn key_for_shard(target: usize, shards: usize) -> String {
        (0..20_000)
            .map(|i| format!("partial-{i}"))
            .find(|k| s3v_format::shard_for_key(k, shards) == target)
            .expect("key hashing to target shard")
    }

    fn upsert_for(key: String) -> Mutation {
        Mutation::Upsert {
            document: Document {
                key,
                vector: vec![1.0, 0.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        }
    }

    enum Case {
        PartialCommit,
        AllFail,
        SingleShardFail,
    }

    for (name, case, expected_unknown, expected_calls) in [
        (
            "partial_commit_escalates_to_unknown",
            Case::PartialCommit,
            true,
            2,
        ),
        ("all_fail_preserves_capacity", Case::AllFail, false, 2),
        (
            "single_shard_preserves_capacity",
            Case::SingleShardFail,
            false,
            1,
        ),
    ] {
        let store: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let blobs: Arc<dyn crate::storage::BlobStore> =
            Arc::new(crate::storage::ObjectStoreBlob::new(store.clone()));
        let inner = Arc::new(crate::metadata::memory::MemoryMetadata::default());
        let catalog_store = Arc::new(MemoryCatalog::new(inner.clone()));
        let principal = Principal::local("tenant-partial".into()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        use crate::catalog::Catalog;
        catalog_store
            .create_bucket(principal.tenant(), "bucket")
            .await
            .unwrap();
        let record = catalog_store
            .create_sharded_index(principal.tenant(), "bucket", "idx", &schema, Vec::new(), 4)
            .await
            .unwrap();
        let shards = record.effective_shards().to_vec();
        let fail_shards: HashSet<String> = match case {
            Case::PartialCommit => [shards[1].index.clone()].into_iter().collect(),
            Case::AllFail => [shards[0].index.clone(), shards[1].index.clone()]
                .into_iter()
                .collect(),
            Case::SingleShardFail => [shards[0].index.clone()].into_iter().collect(),
        };
        let commit_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let wrapped: Arc<dyn Metadata> = Arc::new(CapacityOnShardsMetadata {
            inner,
            fail_shards,
            commit_calls: commit_calls.clone(),
        });
        let engine = Arc::new(Engine::new(wrapped, blobs));
        let api = Arc::new(
            Api::new(
                engine,
                catalog_store,
                crate::api::ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "w-partial".into(),
                },
            )
            .unwrap(),
        );
        let muts = match case {
            Case::PartialCommit | Case::AllFail => {
                vec![
                    upsert_for(key_for_shard(0, 4)),
                    upsert_for(key_for_shard(1, 4)),
                ]
            }
            Case::SingleShardFail => vec![upsert_for(key_for_shard(0, 4))],
        };
        let err = super::write_mutations_sharded(
            &api,
            &principal,
            &record,
            "partial-write-1",
            muts,
            true,
            true,
        )
        .await
        .expect_err(name);
        if expected_unknown {
            assert!(
                matches!(err.error.as_ref(), Error::UnknownOutcome),
                "{name}: expected Error::UnknownOutcome, got {:?}",
                err.error
            );
        } else {
            assert!(
                matches!(err.error.as_ref(), Error::Capacity(_)),
                "{name}: expected Error::Capacity, got {:?}",
                err.error
            );
        }
        assert_eq!(
            commit_calls.load(std::sync::atomic::Ordering::SeqCst),
            expected_calls,
            "{name}: stream must drain all in-flight shard writes"
        );
    }
}

#[tokio::test]
async fn sharded_write_unknown_outcome_takes_precedence_over_capacity_both_orders() {
    use crate::catalog::MemoryCatalog;
    use crate::metadata::{CommitRequest, Metadata};
    use crate::model::{
        CommitToken, Document, FORMAT_VERSION, IndexSchema, Metric, Snapshot, WriterToken,
    };

    struct OrderedErrorMetadata {
        inner: Arc<crate::metadata::memory::MemoryMetadata>,
        capacity_shard: String,
        unknown_shard: String,
        capacity_first: bool,
        first_done: Arc<tokio::sync::Notify>,
    }

    #[async_trait::async_trait]
    impl Metadata for OrderedErrorMetadata {
        fn freshness_write_fence(
            &self,
            tenant: &str,
            bucket: &str,
            name: &str,
        ) -> Option<Arc<tokio::sync::RwLock<()>>> {
            self.inner.freshness_write_fence(tenant, bucket, name)
        }
        async fn create_index(&self, id: &IndexId, schema: &IndexSchema) -> Result<()> {
            self.inner.create_index(id, schema).await
        }
        async fn schema(&self, id: &IndexId) -> Result<IndexSchema> {
            self.inner.schema(id).await
        }
        async fn claim_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
            self.inner.claim_writer(id, owner).await
        }
        async fn ensure_api_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
            self.inner.ensure_api_writer(id, owner).await
        }
        async fn assigned_api_writer(
            &self,
            id: &IndexId,
            expected: &WriterToken,
            successor: &str,
        ) -> Result<WriterToken> {
            self.inner
                .assigned_api_writer(id, expected, successor)
                .await
        }
        async fn claim_writer_for_fence_epochs(
            &self,
            id: &IndexId,
            owner: &str,
            required: s3v_commit::WriterFenceEpochs,
        ) -> Result<WriterToken> {
            self.inner
                .claim_writer_for_fence_epochs(id, owner, required)
                .await
        }
        async fn lookup_request(
            &self,
            id: &IndexId,
            request_id: &str,
            digest: &str,
        ) -> Result<Option<CommitToken>> {
            self.inner.lookup_request(id, request_id, digest).await
        }
        async fn commit(&self, request: CommitRequest<'_>) -> Result<CommitToken> {
            if request.id.index == self.capacity_shard {
                if !self.capacity_first {
                    self.first_done.notified().await;
                }
                if self.capacity_first {
                    self.first_done.notify_one();
                }
                return Err(Error::Capacity(crate::metadata::WAL_BATCH_CAPACITY.into()));
            }
            if request.id.index == self.unknown_shard {
                if self.capacity_first {
                    self.first_done.notified().await;
                }
                if !self.capacity_first {
                    self.first_done.notify_one();
                }
                return Err(Error::UnknownOutcome);
            }
            self.inner.commit(request).await
        }
        async fn snapshot(&self, id: &IndexId) -> Result<Snapshot> {
            self.inner.snapshot(id).await
        }
    }

    fn key_for_shard(target: usize, shards: usize) -> String {
        (0..20_000)
            .map(|i| format!("order-{i}"))
            .find(|k| s3v_format::shard_for_key(k, shards) == target)
            .unwrap()
    }

    for (label, capacity_first) in [
        ("capacity_then_unknown", true),
        ("unknown_then_capacity", false),
    ] {
        use crate::catalog::Catalog;
        let store: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let blobs: Arc<dyn crate::storage::BlobStore> =
            Arc::new(crate::storage::ObjectStoreBlob::new(store));
        let inner = Arc::new(crate::metadata::memory::MemoryMetadata::default());
        let catalog_store = Arc::new(MemoryCatalog::new(inner.clone()));
        let principal = Principal::local("tenant-order".into()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        catalog_store
            .create_bucket(principal.tenant(), "bucket")
            .await
            .unwrap();
        let record = catalog_store
            .create_sharded_index(principal.tenant(), "bucket", "idx", &schema, Vec::new(), 4)
            .await
            .unwrap();
        let shards = record.effective_shards().to_vec();
        let wrapped: Arc<dyn Metadata> = Arc::new(OrderedErrorMetadata {
            inner,
            capacity_shard: shards[0].index.clone(),
            unknown_shard: shards[1].index.clone(),
            capacity_first,
            first_done: Arc::new(tokio::sync::Notify::new()),
        });
        let engine = Arc::new(Engine::new(wrapped, blobs));
        let api = Arc::new(
            Api::new(
                engine,
                catalog_store,
                crate::api::ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "w-order".into(),
                },
            )
            .unwrap(),
        );
        let muts = vec![
            Mutation::Upsert {
                document: Document {
                    key: key_for_shard(0, 4),
                    vector: vec![1.0, 0.0, 0.0, 0.0],
                    metadata: BTreeMap::new(),
                    text: None,
                },
            },
            Mutation::Upsert {
                document: Document {
                    key: key_for_shard(1, 4),
                    vector: vec![0.0, 1.0, 0.0, 0.0],
                    metadata: BTreeMap::new(),
                    text: None,
                },
            },
        ];
        let err = super::write_mutations_sharded(
            &api,
            &principal,
            &record,
            "order-write-1",
            muts,
            true,
            true,
        )
        .await
        .expect_err(label);
        assert!(
            matches!(err.error.as_ref(), Error::UnknownOutcome),
            "{label}: UnknownOutcome must take precedence regardless of order, got {:?}",
            err.error
        );
    }
}

#[tokio::test]
async fn sharded_write_receipt_partial_failure_retry_and_post_commit_capacity() {
    use crate::catalog::{Catalog, MemoryCatalog};
    use crate::metadata::{CommitRequest, Metadata};
    use crate::model::{
        CommitToken, Document, FORMAT_VERSION, IndexSchema, Metric, ObjectRef, Snapshot,
        WriterToken,
    };
    use crate::storage::{BlobStore, ObjectStoreBlob};
    use bytes::Bytes;
    use s3v_format::{ShardRouting, VirtualPartitionMap};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct ToggleShardCapacityMetadata {
        inner: Arc<crate::metadata::memory::MemoryMetadata>,
        fail_shard: String,
        fail_enabled: Arc<AtomicBool>,
        shard0_index: String,
        shard0_commits: Arc<AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl Metadata for ToggleShardCapacityMetadata {
        fn freshness_write_fence(
            &self,
            tenant: &str,
            bucket: &str,
            name: &str,
        ) -> Option<Arc<tokio::sync::RwLock<()>>> {
            self.inner.freshness_write_fence(tenant, bucket, name)
        }
        async fn create_index(&self, id: &IndexId, schema: &IndexSchema) -> Result<()> {
            self.inner.create_index(id, schema).await
        }
        async fn schema(&self, id: &IndexId) -> Result<IndexSchema> {
            self.inner.schema(id).await
        }
        async fn claim_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
            self.inner.claim_writer(id, owner).await
        }
        async fn ensure_api_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
            self.inner.ensure_api_writer(id, owner).await
        }
        async fn assigned_api_writer(
            &self,
            id: &IndexId,
            expected: &WriterToken,
            successor: &str,
        ) -> Result<WriterToken> {
            self.inner
                .assigned_api_writer(id, expected, successor)
                .await
        }
        async fn claim_writer_for_fence_epochs(
            &self,
            id: &IndexId,
            owner: &str,
            required: s3v_commit::WriterFenceEpochs,
        ) -> Result<WriterToken> {
            self.inner
                .claim_writer_for_fence_epochs(id, owner, required)
                .await
        }
        async fn lookup_request(
            &self,
            id: &IndexId,
            request_id: &str,
            digest: &str,
        ) -> Result<Option<CommitToken>> {
            self.inner.lookup_request(id, request_id, digest).await
        }
        async fn commit(&self, request: CommitRequest<'_>) -> Result<CommitToken> {
            if request.id.index == self.shard0_index {
                self.shard0_commits.fetch_add(1, Ordering::SeqCst);
            }
            if request.id.index == self.fail_shard && self.fail_enabled.load(Ordering::SeqCst) {
                return Err(Error::Capacity(crate::metadata::WAL_BATCH_CAPACITY.into()));
            }
            self.inner.commit(request).await
        }
        async fn snapshot(&self, id: &IndexId) -> Result<Snapshot> {
            self.inner.snapshot(id).await
        }
    }

    struct ReceiptFailOnceBlobStore {
        inner: Arc<ObjectStoreBlob>,
        fail_complete_cas: Arc<AtomicBool>,
        conflict_then_read_err: Arc<AtomicBool>,
        fail_next_receipt_read: Arc<AtomicBool>,
    }

    #[async_trait::async_trait]
    impl BlobStore for ReceiptFailOnceBlobStore {
        async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
            self.inner.put(key, bytes).await
        }
        async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
            self.inner.get(reference).await
        }
        async fn read_cas_bytes(&self, key: &str) -> Result<Option<(Bytes, Option<String>)>> {
            if key.contains("/rebalance-idempotency/")
                && self.fail_next_receipt_read.swap(false, Ordering::SeqCst)
            {
                return Err(Error::Capacity("simulated verify read capacity".into()));
            }
            self.inner.read_cas_bytes(key).await
        }
        async fn cas_put_bytes(
            &self,
            key: &str,
            bytes: Bytes,
            expected_etag: Option<&str>,
        ) -> Result<()> {
            if key.contains("/rebalance-idempotency/")
                && bytes
                    .windows(b"\"completed\":true".len())
                    .any(|w| w == b"\"completed\":true")
            {
                if self.conflict_then_read_err.swap(false, Ordering::SeqCst) {
                    self.fail_next_receipt_read.store(true, Ordering::SeqCst);
                    return Err(Error::GenerationConflict);
                }
                if self.fail_complete_cas.swap(false, Ordering::SeqCst) {
                    return Err(Error::Capacity("simulated receipt CAS capacity".into()));
                }
            }
            self.inner.cas_put_bytes(key, bytes, expected_etag).await
        }
    }

    let store: Arc<dyn object_store::ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    let raw_blobs = Arc::new(ObjectStoreBlob::new(store));
    let fail_complete_cas = Arc::new(AtomicBool::new(false));
    let conflict_then_read_err = Arc::new(AtomicBool::new(false));
    let fail_next_receipt_read = Arc::new(AtomicBool::new(false));
    let blobs: Arc<dyn BlobStore> = Arc::new(ReceiptFailOnceBlobStore {
        inner: raw_blobs.clone(),
        fail_complete_cas: fail_complete_cas.clone(),
        conflict_then_read_err: conflict_then_read_err.clone(),
        fail_next_receipt_read: fail_next_receipt_read.clone(),
    });
    let inner = Arc::new(crate::metadata::memory::MemoryMetadata::default());
    let catalog_store = Arc::new(MemoryCatalog::new(inner.clone()));
    let principal = Principal::local("tenant-receipt".into()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Cosine,
    };
    catalog_store
        .create_bucket(principal.tenant(), "bucket")
        .await
        .unwrap();
    let mut record = catalog_store
        .create_sharded_index(principal.tenant(), "bucket", "idx", &schema, Vec::new(), 4)
        .await
        .unwrap();
    record.virtual_partition_map =
        Some(VirtualPartitionMap::uniform(4, 16, ShardRouting::HashTag).unwrap());
    let shards = record.effective_shards().to_vec();
    let fail_enabled = Arc::new(AtomicBool::new(true));
    let shard0_commits = Arc::new(AtomicUsize::new(0));
    let wrapped: Arc<dyn Metadata> = Arc::new(ToggleShardCapacityMetadata {
        inner,
        fail_shard: shards[1].index.clone(),
        fail_enabled: fail_enabled.clone(),
        shard0_index: shards[0].index.clone(),
        shard0_commits: shard0_commits.clone(),
    });
    let engine = Arc::new(Engine::new(wrapped, blobs));
    let api = Arc::new(
        Api::new(
            engine,
            catalog_store,
            crate::api::ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-receipt".into(),
            },
        )
        .unwrap(),
    );

    let key0 = "s0__receipt-k0".to_owned();
    let key1 = "s1__receipt-k1".to_owned();
    assert_eq!(record.shard_for_key(&key0), 0);
    assert_eq!(record.shard_for_key(&key1), 1);
    let muts = vec![
        Mutation::Upsert {
            document: Document {
                key: key0,
                vector: vec![1.0, 0.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        },
        Mutation::Upsert {
            document: Document {
                key: key1,
                vector: vec![0.0, 1.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        },
    ];
    let write_id = "receipt-partial-1";
    let receipt_key = format!(
        "v1/tenants/{}/indexes/{}/rebalance-idempotency/{write_id}",
        record.id.tenant, record.id.index
    );

    // 1. Partial failure (shard 0 commits, shard 1 returns Capacity) -> UnknownOutcome & receipt incomplete.
    let err1 = super::write_mutations_sharded(
        &api,
        &principal,
        &record,
        write_id,
        muts.clone(),
        false,
        true,
    )
    .await
    .expect_err("partial failure must return UnknownOutcome");
    assert!(
        matches!(err1.error.as_ref(), Error::UnknownOutcome),
        "expected UnknownOutcome on partial failure, got {:?}",
        err1.error
    );
    assert_eq!(shard0_commits.load(Ordering::SeqCst), 1);
    let (raw1, _) = raw_blobs
        .read_cas_bytes(&receipt_key)
        .await
        .unwrap()
        .expect("incomplete receipt must persist");
    assert!(
        String::from_utf8(raw1.to_vec())
            .unwrap()
            .contains("\"completed\":false"),
        "partial failure must leave receipt incomplete"
    );

    // 2. Retry skips shard 0, commits shard 1, and post-commit receipt CAS Capacity -> UnknownOutcome (not 429).
    fail_enabled.store(false, Ordering::SeqCst);
    fail_complete_cas.store(true, Ordering::SeqCst);
    let err2 = super::write_mutations_sharded(
        &api,
        &principal,
        &record,
        write_id,
        muts.clone(),
        false,
        true,
    )
    .await
    .expect_err("post-commit receipt CAS Capacity must return UnknownOutcome");
    assert!(
        matches!(err2.error.as_ref(), Error::UnknownOutcome),
        "expected UnknownOutcome on post-commit receipt Capacity, got {:?}",
        err2.error
    );
    assert_eq!(
        shard0_commits.load(Ordering::SeqCst),
        1,
        "retry must skip already-committed shard 0 chunk"
    );

    // 2b. GenerationConflict followed by verify-read Capacity must also return UnknownOutcome.
    conflict_then_read_err.store(true, Ordering::SeqCst);
    let err2b = super::write_mutations_sharded(
        &api,
        &principal,
        &record,
        write_id,
        muts.clone(),
        false,
        true,
    )
    .await
    .expect_err("GenerationConflict verify-read Capacity must return UnknownOutcome");
    assert!(
        matches!(err2b.error.as_ref(), Error::UnknownOutcome),
        "expected UnknownOutcome on verify-read Capacity, got {:?}",
        err2b.error
    );
    assert!(!fail_next_receipt_read.load(Ordering::SeqCst));
    assert_eq!(shard0_commits.load(Ordering::SeqCst), 1);

    // 3. Final retry completes receipt idempotently without re-committing shard 0.
    super::write_mutations_sharded(&api, &principal, &record, write_id, muts, false, true)
        .await
        .expect("final retry must complete receipt");
    assert_eq!(shard0_commits.load(Ordering::SeqCst), 1);
    let (raw3, _) = raw_blobs
        .read_cas_bytes(&receipt_key)
        .await
        .unwrap()
        .expect("completed receipt must exist");
    assert!(
        String::from_utf8(raw3.to_vec())
            .unwrap()
            .contains("\"completed\":true"),
        "final retry must mark receipt completed"
    );
}

#[tokio::test]
async fn sharded_write_preflight_conflict_blocks_sibling_group_commit_publication() {
    use crate::catalog::{Catalog, MemoryCatalog};
    use crate::metadata::{CommitRequest, Metadata};
    use crate::model::{
        CommitToken, Document, FORMAT_VERSION, IndexSchema, Metric, Snapshot, WriterToken,
    };
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct PreflightGateMetadata {
        inner: Arc<crate::metadata::memory::MemoryMetadata>,
        shard0: String,
        shard1: String,
        fail_shard1_capacity: AtomicBool,
        fail_shard1_gen_conflict: AtomicBool,
        gate_shard0_lookup: AtomicBool,
        notify_shard1_lookup: AtomicBool,
        shard0_lookup_entered: Arc<tokio::sync::Notify>,
        shard1_lookup_done: Arc<tokio::sync::Notify>,
        release_shard0_lookup: Arc<tokio::sync::Notify>,
        shard0_commits: AtomicUsize,
        shard1_commits: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl Metadata for PreflightGateMetadata {
        fn freshness_write_fence(
            &self,
            tenant: &str,
            bucket: &str,
            name: &str,
        ) -> Option<Arc<tokio::sync::RwLock<()>>> {
            self.inner.freshness_write_fence(tenant, bucket, name)
        }
        async fn create_index(&self, id: &IndexId, schema: &IndexSchema) -> Result<()> {
            self.inner.create_index(id, schema).await
        }
        async fn schema(&self, id: &IndexId) -> Result<IndexSchema> {
            self.inner.schema(id).await
        }
        async fn claim_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
            self.inner.claim_writer(id, owner).await
        }
        async fn ensure_api_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
            self.inner.ensure_api_writer(id, owner).await
        }
        async fn assigned_api_writer(
            &self,
            id: &IndexId,
            expected: &WriterToken,
            successor: &str,
        ) -> Result<WriterToken> {
            self.inner
                .assigned_api_writer(id, expected, successor)
                .await
        }
        async fn claim_writer_for_fence_epochs(
            &self,
            id: &IndexId,
            owner: &str,
            required: s3v_commit::WriterFenceEpochs,
        ) -> Result<WriterToken> {
            self.inner
                .claim_writer_for_fence_epochs(id, owner, required)
                .await
        }
        async fn lookup_request(
            &self,
            id: &IndexId,
            request_id: &str,
            digest: &str,
        ) -> Result<Option<CommitToken>> {
            self.inner.lookup_request(id, request_id, digest).await
        }
        async fn lookup_before_append(
            &self,
            id: &IndexId,
            request_id: &str,
            digest: &str,
        ) -> Result<Option<CommitToken>> {
            if id.index == self.shard0 && self.gate_shard0_lookup.swap(false, Ordering::SeqCst) {
                self.shard0_lookup_entered.notify_one();
                self.release_shard0_lookup.notified().await;
            }
            let result = self.inner.lookup_request(id, request_id, digest).await;
            if id.index == self.shard1 && self.notify_shard1_lookup.swap(false, Ordering::SeqCst) {
                self.shard1_lookup_done.notify_one();
            }
            result
        }
        async fn commit(&self, request: CommitRequest<'_>) -> Result<CommitToken> {
            if request.id.index == self.shard1 {
                if self.fail_shard1_capacity.load(Ordering::SeqCst) {
                    return Err(Error::Capacity(crate::metadata::WAL_BATCH_CAPACITY.into()));
                }
                if self.fail_shard1_gen_conflict.load(Ordering::SeqCst) {
                    return Err(Error::GenerationConflict);
                }
                self.shard1_commits.fetch_add(1, Ordering::SeqCst);
            } else if request.id.index == self.shard0 {
                self.shard0_commits.fetch_add(1, Ordering::SeqCst);
            }
            self.inner.commit(request).await
        }
        async fn snapshot(&self, id: &IndexId) -> Result<Snapshot> {
            self.inner.snapshot(id).await
        }
    }

    fn key_for_shard(target: usize, shards: usize) -> String {
        (0..20_000)
            .map(|i| format!("preflight-{i}"))
            .find(|k| s3v_format::shard_for_key(k, shards) == target)
            .expect("key hashing to target shard")
    }

    fn upsert(key: String, vec: [f32; 4], tag: &str) -> Mutation {
        let mut metadata = BTreeMap::new();
        metadata.insert("tag".into(), serde_json::json!(tag));
        Mutation::Upsert {
            document: Document {
                key,
                vector: vec.to_vec(),
                metadata,
                text: None,
            },
        }
    }

    let store: Arc<dyn object_store::ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    let blobs: Arc<dyn crate::storage::BlobStore> =
        Arc::new(crate::storage::ObjectStoreBlob::new(store.clone()));
    let inner = Arc::new(crate::metadata::memory::MemoryMetadata::default());
    let catalog_store = Arc::new(MemoryCatalog::new(inner.clone()));
    let principal = Principal::local("tenant-preflight".into()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Cosine,
    };
    catalog_store
        .create_bucket(principal.tenant(), "bucket")
        .await
        .unwrap();
    let record = catalog_store
        .create_sharded_index(principal.tenant(), "bucket", "idx", &schema, Vec::new(), 4)
        .await
        .unwrap();
    let shards = record.effective_shards().to_vec();
    let meta = Arc::new(PreflightGateMetadata {
        inner,
        shard0: shards[0].index.clone(),
        shard1: shards[1].index.clone(),
        fail_shard1_capacity: AtomicBool::new(true),
        fail_shard1_gen_conflict: AtomicBool::new(false),
        gate_shard0_lookup: AtomicBool::new(false),
        notify_shard1_lookup: AtomicBool::new(false),
        shard0_lookup_entered: Arc::new(tokio::sync::Notify::new()),
        shard1_lookup_done: Arc::new(tokio::sync::Notify::new()),
        release_shard0_lookup: Arc::new(tokio::sync::Notify::new()),
        shard0_commits: AtomicUsize::new(0),
        shard1_commits: AtomicUsize::new(0),
    });
    let wrapped: Arc<dyn Metadata> = meta.clone();
    let engine = Arc::new(Engine::new(wrapped, blobs));
    let api = Arc::new(
        Api::new(
            engine,
            catalog_store,
            crate::api::ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-preflight".into(),
            },
        )
        .unwrap()
        .with_group_commit_queue(Duration::from_millis(1), 64 * 1024),
    );
    let k0 = key_for_shard(0, 4);
    let k1 = key_for_shard(1, 4);
    let orig_muts = vec![
        upsert(k0.clone(), [1.0, 0.0, 0.0, 0.0], "orig"),
        upsert(k1.clone(), [0.0, 1.0, 0.0, 0.0], "orig"),
    ];
    let write_id = "preflight-conflict-req";

    // Step A: Partial commit where shard 0 commits and shard 1 fails with Capacity -> UnknownOutcome.
    let err_a = super::write_mutations_sharded(
        &api,
        &principal,
        &record,
        write_id,
        orig_muts.clone(),
        false,
        true,
    )
    .await
    .expect_err("partial commit must fail with UnknownOutcome");
    assert!(
        matches!(err_a.error.as_ref(), Error::UnknownOutcome),
        "expected UnknownOutcome on partial commit, got {:?}",
        err_a.error
    );
    assert_eq!(meta.shard0_commits.load(Ordering::SeqCst), 1);
    assert_eq!(meta.shard1_commits.load(Ordering::SeqCst), 0);

    // Delete the logical receipt written by Step A so Step B specifically exercises the
    // receipt-absent pre-1.5.59 preflight conflict barrier.
    use object_store::ObjectStoreExt;
    let receipt_path = object_store::path::Path::from(format!(
        "v1/tenants/{}/indexes/{}/rebalance-idempotency/{write_id}",
        record.id.tenant, record.id.index
    ));
    store.delete(&receipt_path).await.unwrap();

    // Step B: Deterministic gate holding shard 0's conflict lookup until shard 1's lookup finishes.
    meta.fail_shard1_capacity.store(false, Ordering::SeqCst);
    meta.gate_shard0_lookup.store(true, Ordering::SeqCst);
    meta.notify_shard1_lookup.store(true, Ordering::SeqCst);
    let s0_entered = meta.shard0_lookup_entered.notified();
    let s1_done = meta.shard1_lookup_done.notified();
    let api_c = api.clone();
    let principal_c = principal.clone();
    let record_c = record.clone();
    let tampered_muts = vec![
        upsert(k0.clone(), [0.6, 0.8, 0.0, 0.0], "tampered"),
        upsert(k1.clone(), [0.0, 1.0, 0.0, 0.0], "orig"),
    ];
    let conflict_task = tokio::spawn(async move {
        super::write_mutations_sharded(
            &api_c,
            &principal_c,
            &record_c,
            write_id,
            tampered_muts,
            false,
            true,
        )
        .await
    });
    tokio::time::timeout(Duration::from_secs(5), s0_entered)
        .await
        .expect("shard 0 lookup must enter");
    tokio::time::timeout(Duration::from_secs(5), s1_done)
        .await
        .expect("shard 1 lookup must finish");
    assert_eq!(
        meta.shard1_commits.load(Ordering::SeqCst),
        0,
        "shard 1 must not enter publication while shard 0 preflight is still running"
    );
    meta.release_shard0_lookup.notify_one();
    let err_b = tokio::time::timeout(Duration::from_secs(5), conflict_task)
        .await
        .expect("conflict task must finish")
        .expect("conflict task must not panic")
        .expect_err("conflicting retry must fail closed");
    assert!(
        matches!(err_b.error.as_ref(), Error::IdempotencyConflict),
        "expected IdempotencyConflict, got {:?}",
        err_b.error
    );
    assert_eq!(meta.shard0_commits.load(Ordering::SeqCst), 1);
    assert_eq!(meta.shard1_commits.load(Ordering::SeqCst), 0);

    // Verify shard 0 still holds original doc and shard 1 is empty.
    let s0_snap = meta.snapshot(&shards[0]).await.unwrap();
    let s0_page = api
        .engine
        .read_vector_page(&principal, &shards[0], &s0_snap, "", 16)
        .await
        .unwrap();
    let s0_docs = s0_page.documents();
    assert_eq!(s0_docs.len(), 1);
    assert_eq!(s0_docs[0].document.key, k0);
    assert_eq!(s0_docs[0].document.vector, vec![1.0, 0.0, 0.0, 0.0]);
    assert_eq!(
        s0_docs[0].document.metadata["tag"],
        serde_json::json!("orig")
    );
    let s1_snap = meta.snapshot(&shards[1]).await.unwrap();
    let s1_page = api
        .engine
        .read_vector_page(&principal, &shards[1], &s1_snap, "", 16)
        .await
        .unwrap();
    assert!(s1_page.documents().is_empty(), "shard 1 must remain empty");

    // Step C: Retry original payload with shard 1 failing with Capacity -> preflight skips shard 0
    // and populates already_committed_keys so shard 1's failure returns UnknownOutcome.
    meta.fail_shard1_capacity.store(true, Ordering::SeqCst);
    let err_c = super::write_mutations_sharded(
        &api,
        &principal,
        &record,
        write_id,
        orig_muts.clone(),
        false,
        true,
    )
    .await
    .expect_err("retry with shard 0 already committed must escalate shard 1 failure");
    assert!(
        matches!(err_c.error.as_ref(), Error::UnknownOutcome),
        "expected UnknownOutcome on retry Capacity, got {:?}",
        err_c.error
    );
    assert_eq!(meta.shard0_commits.load(Ordering::SeqCst), 1);
    assert_eq!(meta.shard1_commits.load(Ordering::SeqCst), 0);

    // Step C2: Retry original payload with shard 1 failing with GenerationConflict -> must also
    // escalate to UnknownOutcome (not short-circuit or surface retryable conflict).
    meta.fail_shard1_capacity.store(false, Ordering::SeqCst);
    meta.fail_shard1_gen_conflict.store(true, Ordering::SeqCst);
    let err_c2 = super::write_mutations_sharded(
        &api,
        &principal,
        &record,
        write_id,
        orig_muts.clone(),
        false,
        true,
    )
    .await
    .expect_err("retry with shard 1 GenerationConflict must escalate to UnknownOutcome");
    assert!(
        matches!(err_c2.error.as_ref(), Error::UnknownOutcome),
        "expected UnknownOutcome on retry GenerationConflict, got {:?}",
        err_c2.error
    );
    assert_eq!(meta.shard0_commits.load(Ordering::SeqCst), 1);
    assert_eq!(meta.shard1_commits.load(Ordering::SeqCst), 0);

    // Step D: Retry original payload with shard 1 healthy -> commits shard 1 only.
    meta.fail_shard1_gen_conflict.store(false, Ordering::SeqCst);
    super::write_mutations_sharded(&api, &principal, &record, write_id, orig_muts, false, true)
        .await
        .expect("idempotent retry must succeed");
    assert_eq!(meta.shard0_commits.load(Ordering::SeqCst), 1);
    assert_eq!(meta.shard1_commits.load(Ordering::SeqCst), 1);
    let s1_snap_after = meta.snapshot(&shards[1]).await.unwrap();
    let s1_page_after = api
        .engine
        .read_vector_page(&principal, &shards[1], &s1_snap_after, "", 16)
        .await
        .unwrap();
    let s1_docs_after = s1_page_after.documents();
    assert_eq!(s1_docs_after.len(), 1);
    assert_eq!(s1_docs_after[0].document.key, k1);
    assert_eq!(s1_docs_after[0].document.vector, vec![0.0, 1.0, 0.0, 0.0]);
}

#[tokio::test]
async fn sharded_write_partial_commit_generation_conflict_escalates_to_unknown_outcome() {
    use crate::catalog::{Catalog, MemoryCatalog};
    use crate::metadata::{CommitRequest, Metadata};
    use crate::model::{
        CommitToken, Document, FORMAT_VERSION, IndexSchema, Metric, Snapshot, WriterToken,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct GenConflictOnShard1Metadata {
        inner: Arc<crate::metadata::memory::MemoryMetadata>,
        shard1: String,
        commit_calls: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl Metadata for GenConflictOnShard1Metadata {
        fn freshness_write_fence(
            &self,
            tenant: &str,
            bucket: &str,
            name: &str,
        ) -> Option<Arc<tokio::sync::RwLock<()>>> {
            self.inner.freshness_write_fence(tenant, bucket, name)
        }
        async fn create_index(&self, id: &IndexId, schema: &IndexSchema) -> Result<()> {
            self.inner.create_index(id, schema).await
        }
        async fn schema(&self, id: &IndexId) -> Result<IndexSchema> {
            self.inner.schema(id).await
        }
        async fn claim_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
            self.inner.claim_writer(id, owner).await
        }
        async fn ensure_api_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
            self.inner.ensure_api_writer(id, owner).await
        }
        async fn assigned_api_writer(
            &self,
            id: &IndexId,
            expected: &WriterToken,
            successor: &str,
        ) -> Result<WriterToken> {
            self.inner
                .assigned_api_writer(id, expected, successor)
                .await
        }
        async fn claim_writer_for_fence_epochs(
            &self,
            id: &IndexId,
            owner: &str,
            required: s3v_commit::WriterFenceEpochs,
        ) -> Result<WriterToken> {
            self.inner
                .claim_writer_for_fence_epochs(id, owner, required)
                .await
        }
        async fn lookup_request(
            &self,
            id: &IndexId,
            request_id: &str,
            digest: &str,
        ) -> Result<Option<CommitToken>> {
            self.inner.lookup_request(id, request_id, digest).await
        }
        async fn commit(&self, request: CommitRequest<'_>) -> Result<CommitToken> {
            self.commit_calls.fetch_add(1, Ordering::SeqCst);
            if request.id.index == self.shard1 {
                return Err(Error::GenerationConflict);
            }
            self.inner.commit(request).await
        }
        async fn snapshot(&self, id: &IndexId) -> Result<Snapshot> {
            self.inner.snapshot(id).await
        }
    }

    fn key_for_shard(target: usize, shards: usize) -> String {
        (0..20_000)
            .map(|i| format!("genc-{i}"))
            .find(|k| s3v_format::shard_for_key(k, shards) == target)
            .expect("key hashing to target shard")
    }

    let store: Arc<dyn object_store::ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    let blobs: Arc<dyn crate::storage::BlobStore> =
        Arc::new(crate::storage::ObjectStoreBlob::new(store.clone()));
    let inner = Arc::new(crate::metadata::memory::MemoryMetadata::default());
    let catalog_store = Arc::new(MemoryCatalog::new(inner.clone()));
    let principal = Principal::local("tenant-genc".into()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Cosine,
    };
    catalog_store
        .create_bucket(principal.tenant(), "bucket")
        .await
        .unwrap();
    let record = catalog_store
        .create_sharded_index(principal.tenant(), "bucket", "idx", &schema, Vec::new(), 4)
        .await
        .unwrap();
    let shards = record.effective_shards().to_vec();
    let meta = Arc::new(GenConflictOnShard1Metadata {
        inner,
        shard1: shards[1].index.clone(),
        commit_calls: AtomicUsize::new(0),
    });
    let wrapped: Arc<dyn Metadata> = meta.clone();
    let engine = Arc::new(Engine::new(wrapped, blobs));
    let api = Arc::new(
        Api::new(
            engine,
            catalog_store,
            crate::api::ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-genc".into(),
            },
        )
        .unwrap(),
    );
    let muts = vec![
        Mutation::Upsert {
            document: Document {
                key: key_for_shard(0, 4),
                vector: vec![1.0, 0.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        },
        Mutation::Upsert {
            document: Document {
                key: key_for_shard(1, 4),
                vector: vec![0.0, 1.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        },
    ];
    let err =
        super::write_mutations_sharded(&api, &principal, &record, "genc-write-1", muts, true, true)
            .await
            .expect_err("partial commit with GenerationConflict must return UnknownOutcome");
    assert!(
        matches!(err.error.as_ref(), Error::UnknownOutcome),
        "expected UnknownOutcome on partial GenerationConflict, got {:?}",
        err.error
    );
    assert_eq!(
        meta.commit_calls.load(Ordering::SeqCst),
        2,
        "stream must drain both shard writes"
    );
}

#[tokio::test]
async fn sharded_write_concurrent_conflicting_requests_never_publish_mixed_shards() {
    use crate::catalog::{Catalog, MemoryCatalog};
    use crate::metadata::{CommitRequest, Metadata};
    use crate::model::{
        CommitToken, Document, FORMAT_VERSION, IndexSchema, Metric, ObjectRef, Snapshot,
        WriterToken,
    };
    use crate::storage::{BlobStore, ObjectStoreBlob};
    use bytes::Bytes;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct BarrierReceiptBlobStore {
        inner: ObjectStoreBlob,
        receipt_reads: AtomicUsize,
        gen_conflicts: AtomicUsize,
        initial_barrier: Arc<tokio::sync::Barrier>,
        pre_cas_barrier: Arc<tokio::sync::Barrier>,
    }

    #[async_trait::async_trait]
    impl BlobStore for BarrierReceiptBlobStore {
        async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
            self.inner.put(key, bytes).await
        }
        async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
            self.inner.get(reference).await
        }
        async fn read_cas_bytes(&self, key: &str) -> Result<Option<(Bytes, Option<String>)>> {
            let res = self.inner.read_cas_bytes(key).await;
            if key.contains("/rebalance-idempotency/") {
                let hit = self.receipt_reads.fetch_add(1, Ordering::SeqCst);
                // Synchronize both read pairs independently so both initial reads (0, 1) finish
                // before either pre-CAS read (2, 3), guaranteeing both callers observe None right
                // before racing If-None-Match CAS creation.
                if hit == 0 || hit == 1 {
                    assert!(
                        res.as_ref().is_ok_and(|v| v.is_none()),
                        "initial receipt read must observe absent receipt before barrier"
                    );
                    self.initial_barrier.wait().await;
                } else if hit == 2 || hit == 3 {
                    assert!(
                        res.as_ref().is_ok_and(|v| v.is_none()),
                        "pre-CAS read must observe absent receipt before barrier"
                    );
                    self.pre_cas_barrier.wait().await;
                }
            }
            res
        }
        async fn cas_put_bytes(
            &self,
            key: &str,
            bytes: Bytes,
            expected_etag: Option<&str>,
        ) -> Result<()> {
            let res = self.inner.cas_put_bytes(key, bytes, expected_etag).await;
            if key.contains("/rebalance-idempotency/")
                && expected_etag.is_none()
                && matches!(res, Err(Error::GenerationConflict))
            {
                self.gen_conflicts.fetch_add(1, Ordering::SeqCst);
            }
            res
        }
    }

    struct CountingCommitMetadata {
        inner: Arc<crate::metadata::memory::MemoryMetadata>,
        shard0: String,
        shard1: String,
        shard0_commits: AtomicUsize,
        shard1_commits: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl Metadata for CountingCommitMetadata {
        fn freshness_write_fence(
            &self,
            tenant: &str,
            bucket: &str,
            name: &str,
        ) -> Option<Arc<tokio::sync::RwLock<()>>> {
            self.inner.freshness_write_fence(tenant, bucket, name)
        }
        async fn create_index(&self, id: &IndexId, schema: &IndexSchema) -> Result<()> {
            self.inner.create_index(id, schema).await
        }
        async fn schema(&self, id: &IndexId) -> Result<IndexSchema> {
            self.inner.schema(id).await
        }
        async fn claim_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
            self.inner.claim_writer(id, owner).await
        }
        async fn ensure_api_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
            self.inner.ensure_api_writer(id, owner).await
        }
        async fn assigned_api_writer(
            &self,
            id: &IndexId,
            expected: &WriterToken,
            successor: &str,
        ) -> Result<WriterToken> {
            self.inner
                .assigned_api_writer(id, expected, successor)
                .await
        }
        async fn claim_writer_for_fence_epochs(
            &self,
            id: &IndexId,
            owner: &str,
            required: s3v_commit::WriterFenceEpochs,
        ) -> Result<WriterToken> {
            self.inner
                .claim_writer_for_fence_epochs(id, owner, required)
                .await
        }
        async fn lookup_request(
            &self,
            id: &IndexId,
            request_id: &str,
            digest: &str,
        ) -> Result<Option<CommitToken>> {
            self.inner.lookup_request(id, request_id, digest).await
        }
        async fn commit(&self, request: CommitRequest<'_>) -> Result<CommitToken> {
            if request.id.index == self.shard0 {
                self.shard0_commits.fetch_add(1, Ordering::SeqCst);
            } else if request.id.index == self.shard1 {
                self.shard1_commits.fetch_add(1, Ordering::SeqCst);
            }
            self.inner.commit(request).await
        }
        async fn snapshot(&self, id: &IndexId) -> Result<Snapshot> {
            self.inner.snapshot(id).await
        }
    }

    fn key_for_shard(target: usize, shards: usize) -> String {
        (0..20_000)
            .map(|i| format!("concurrent-conflict-{i}"))
            .find(|k| s3v_format::shard_for_key(k, shards) == target)
            .expect("key hashing to target shard")
    }

    fn upsert(key: String, vec: [f32; 4], tag: &str) -> Mutation {
        let mut metadata = BTreeMap::new();
        metadata.insert("tag".into(), serde_json::json!(tag));
        Mutation::Upsert {
            document: Document {
                key,
                vector: vec.to_vec(),
                metadata,
                text: None,
            },
        }
    }

    let store: Arc<dyn object_store::ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    let receipt_store = Arc::new(BarrierReceiptBlobStore {
        inner: ObjectStoreBlob::new(store),
        receipt_reads: AtomicUsize::new(0),
        gen_conflicts: AtomicUsize::new(0),
        initial_barrier: Arc::new(tokio::sync::Barrier::new(2)),
        pre_cas_barrier: Arc::new(tokio::sync::Barrier::new(2)),
    });
    let blobs: Arc<dyn BlobStore> = receipt_store.clone();
    let inner = Arc::new(crate::metadata::memory::MemoryMetadata::default());
    let catalog_store = Arc::new(MemoryCatalog::new(inner.clone()));
    let principal = Principal::local("tenant-concurrent-conflict".into()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Cosine,
    };
    catalog_store
        .create_bucket(principal.tenant(), "bucket")
        .await
        .unwrap();
    let record = catalog_store
        .create_sharded_index(principal.tenant(), "bucket", "idx", &schema, Vec::new(), 4)
        .await
        .unwrap();
    assert!(record.virtual_partition_map.is_none());
    let shards = record.effective_shards().to_vec();
    let meta = Arc::new(CountingCommitMetadata {
        inner,
        shard0: shards[0].index.clone(),
        shard1: shards[1].index.clone(),
        shard0_commits: AtomicUsize::new(0),
        shard1_commits: AtomicUsize::new(0),
    });
    let engine = Arc::new(Engine::new(meta.clone(), blobs));
    let api = Arc::new(
        Api::new(
            engine,
            catalog_store,
            crate::api::ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-concurrent-conflict".into(),
            },
        )
        .unwrap()
        .with_group_commit_queue(Duration::from_millis(1), 64 * 1024),
    );
    let k0 = key_for_shard(0, 4);
    let k1 = key_for_shard(1, 4);
    let write_id = "concurrent-conflict-req";
    let muts_a = vec![
        upsert(k0.clone(), [1.0, 0.0, 0.0, 0.0], "A"),
        upsert(k1.clone(), [1.0, 0.0, 0.0, 0.0], "A"),
    ];
    let muts_b = vec![
        upsert(k0.clone(), [0.0, 1.0, 0.0, 0.0], "B"),
        upsert(k1.clone(), [0.0, 1.0, 0.0, 0.0], "B"),
    ];
    let (res_a, res_b) = tokio::join!(
        tokio::time::timeout(
            Duration::from_secs(5),
            super::write_mutations_sharded(
                &api, &principal, &record, write_id, muts_a, false, true
            ),
        ),
        tokio::time::timeout(
            Duration::from_secs(5),
            super::write_mutations_sharded(
                &api, &principal, &record, write_id, muts_b, false, true
            ),
        ),
    );
    let res_a = res_a.expect("request A must finish");
    let res_b = res_b.expect("request B must finish");
    let winner_tag = match (&res_a, &res_b) {
        (Ok(_), Err(err)) => {
            assert!(
                matches!(err.error.as_ref(), Error::IdempotencyConflict),
                "expected IdempotencyConflict for B, got {:?}",
                err.error
            );
            "A"
        }
        (Err(err), Ok(_)) => {
            assert!(
                matches!(err.error.as_ref(), Error::IdempotencyConflict),
                "expected IdempotencyConflict for A, got {:?}",
                err.error
            );
            "B"
        }
        other => panic!("expected exactly one Ok and one IdempotencyConflict, got {other:?}"),
    };
    assert_eq!(
        receipt_store.gen_conflicts.load(Ordering::SeqCst),
        1,
        "exactly one conditional receipt creation must lose with GenerationConflict"
    );
    assert_eq!(meta.shard0_commits.load(Ordering::SeqCst), 1);
    assert_eq!(meta.shard1_commits.load(Ordering::SeqCst), 1);
    let s0_snap = meta.snapshot(&shards[0]).await.unwrap();
    let s0_page = api
        .engine
        .read_vector_page(&principal, &shards[0], &s0_snap, "", 16)
        .await
        .unwrap();
    let s1_snap = meta.snapshot(&shards[1]).await.unwrap();
    let s1_page = api
        .engine
        .read_vector_page(&principal, &shards[1], &s1_snap, "", 16)
        .await
        .unwrap();
    assert_eq!(s0_page.documents().len(), 1);
    assert_eq!(s1_page.documents().len(), 1);
    assert_eq!(
        s0_page.documents()[0].document.metadata["tag"],
        serde_json::json!(winner_tag)
    );
    assert_eq!(
        s1_page.documents()[0].document.metadata["tag"],
        serde_json::json!(winner_tag)
    );
}

#[tokio::test]
async fn sharded_write_preflight_partial_commit_error_escalates_to_unknown_outcome() {
    use crate::catalog::{Catalog, MemoryCatalog};
    use crate::metadata::{CommitRequest, Metadata};
    use crate::model::{
        CommitToken, Document, FORMAT_VERSION, IndexSchema, Metric, Snapshot, WriterToken,
    };
    use std::sync::atomic::{AtomicBool, Ordering};

    struct PreflightErrMetadata {
        inner: Arc<crate::metadata::memory::MemoryMetadata>,
        shard0: String,
        shard1: String,
        fail_shard1_lookup_capacity: AtomicBool,
        fail_shard0_lookup_conflict: AtomicBool,
    }

    #[async_trait::async_trait]
    impl Metadata for PreflightErrMetadata {
        fn freshness_write_fence(
            &self,
            tenant: &str,
            bucket: &str,
            name: &str,
        ) -> Option<Arc<tokio::sync::RwLock<()>>> {
            self.inner.freshness_write_fence(tenant, bucket, name)
        }
        async fn create_index(&self, id: &IndexId, schema: &IndexSchema) -> Result<()> {
            self.inner.create_index(id, schema).await
        }
        async fn schema(&self, id: &IndexId) -> Result<IndexSchema> {
            self.inner.schema(id).await
        }
        async fn claim_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
            self.inner.claim_writer(id, owner).await
        }
        async fn ensure_api_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
            self.inner.ensure_api_writer(id, owner).await
        }
        async fn assigned_api_writer(
            &self,
            id: &IndexId,
            expected: &WriterToken,
            successor: &str,
        ) -> Result<WriterToken> {
            self.inner
                .assigned_api_writer(id, expected, successor)
                .await
        }
        async fn claim_writer_for_fence_epochs(
            &self,
            id: &IndexId,
            owner: &str,
            required: s3v_commit::WriterFenceEpochs,
        ) -> Result<WriterToken> {
            self.inner
                .claim_writer_for_fence_epochs(id, owner, required)
                .await
        }
        async fn lookup_request(
            &self,
            id: &IndexId,
            request_id: &str,
            digest: &str,
        ) -> Result<Option<CommitToken>> {
            self.inner.lookup_request(id, request_id, digest).await
        }
        async fn lookup_before_append(
            &self,
            id: &IndexId,
            request_id: &str,
            digest: &str,
        ) -> Result<Option<CommitToken>> {
            if id.index == self.shard0 && self.fail_shard0_lookup_conflict.load(Ordering::SeqCst) {
                return Err(Error::IdempotencyConflict);
            }
            if id.index == self.shard1 && self.fail_shard1_lookup_capacity.load(Ordering::SeqCst) {
                return Err(Error::Capacity(crate::metadata::WAL_BATCH_CAPACITY.into()));
            }
            self.inner.lookup_request(id, request_id, digest).await
        }
        async fn commit(&self, request: CommitRequest<'_>) -> Result<CommitToken> {
            if request.id.index == self.shard1 {
                return Err(Error::Capacity(crate::metadata::WAL_BATCH_CAPACITY.into()));
            }
            self.inner.commit(request).await
        }
        async fn snapshot(&self, id: &IndexId) -> Result<Snapshot> {
            self.inner.snapshot(id).await
        }
    }

    fn key_for_shard(target: usize, shards: usize) -> String {
        (0..20_000)
            .map(|i| format!("preflight-err-{i}"))
            .find(|k| s3v_format::shard_for_key(k, shards) == target)
            .expect("key hashing to target shard")
    }

    let store: Arc<dyn object_store::ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    let blobs: Arc<dyn crate::storage::BlobStore> =
        Arc::new(crate::storage::ObjectStoreBlob::new(store));
    let inner = Arc::new(crate::metadata::memory::MemoryMetadata::default());
    let catalog_store = Arc::new(MemoryCatalog::new(inner.clone()));
    let principal = Principal::local("tenant-preflight-err".into()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Cosine,
    };
    catalog_store
        .create_bucket(principal.tenant(), "bucket")
        .await
        .unwrap();
    let record = catalog_store
        .create_sharded_index(principal.tenant(), "bucket", "idx", &schema, Vec::new(), 4)
        .await
        .unwrap();
    let shards = record.effective_shards().to_vec();
    let meta = Arc::new(PreflightErrMetadata {
        inner,
        shard0: shards[0].index.clone(),
        shard1: shards[1].index.clone(),
        fail_shard1_lookup_capacity: AtomicBool::new(false),
        fail_shard0_lookup_conflict: AtomicBool::new(false),
    });
    let engine = Arc::new(Engine::new(meta.clone(), blobs));
    let api = Arc::new(
        Api::new(
            engine,
            catalog_store,
            crate::api::ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-preflight-err".into(),
            },
        )
        .unwrap(),
    );
    let muts = vec![
        Mutation::Upsert {
            document: Document {
                key: key_for_shard(0, 4),
                vector: vec![1.0, 0.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        },
        Mutation::Upsert {
            document: Document {
                key: key_for_shard(1, 4),
                vector: vec![0.0, 1.0, 0.0, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        },
    ];
    let write_id = "preflight-err-req";
    let err_initial = super::write_mutations_sharded(
        &api,
        &principal,
        &record,
        write_id,
        muts.clone(),
        false,
        true,
    )
    .await
    .expect_err("initial partial commit must fail");
    assert!(matches!(err_initial.error.as_ref(), Error::UnknownOutcome));

    // (a) shard 0 already committed (Ok(true)) + shard 1 preflight Capacity -> UnknownOutcome.
    meta.fail_shard1_lookup_capacity
        .store(true, Ordering::SeqCst);
    let err_a = super::write_mutations_sharded(
        &api,
        &principal,
        &record,
        write_id,
        muts.clone(),
        false,
        true,
    )
    .await
    .expect_err("preflight Capacity alongside committed shard must escalate");
    assert!(
        matches!(err_a.error.as_ref(), Error::UnknownOutcome),
        "expected UnknownOutcome, got {:?}",
        err_a.error
    );

    // (b) shard 0 IdempotencyConflict + shard 1 preflight Capacity -> IdempotencyConflict wins.
    meta.fail_shard0_lookup_conflict
        .store(true, Ordering::SeqCst);
    let err_b =
        super::write_mutations_sharded(&api, &principal, &record, write_id, muts, false, true)
            .await
            .expect_err("IdempotencyConflict must take precedence over Capacity");
    assert!(
        matches!(err_b.error.as_ref(), Error::IdempotencyConflict),
        "expected IdempotencyConflict, got {:?}",
        err_b.error
    );
}

#[tokio::test]
async fn sharded_write_single_chunk_conflict_does_not_poison_legacy_receipt() {
    use crate::catalog::{Catalog, MemoryCatalog};
    use crate::model::{Document, FORMAT_VERSION, IndexSchema, Metric};
    use crate::storage::{BlobStore, ObjectStoreBlob};
    use object_store::ObjectStoreExt;

    let store: Arc<dyn object_store::ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    let blobs: Arc<dyn BlobStore> = Arc::new(ObjectStoreBlob::new(store.clone()));
    let inner = Arc::new(crate::metadata::memory::MemoryMetadata::default());
    let catalog_store = Arc::new(MemoryCatalog::new(inner.clone()));
    let principal = Principal::local("tenant-legacy-single".into()).unwrap();
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 4,
        metric: Metric::Cosine,
    };
    catalog_store
        .create_bucket(principal.tenant(), "bucket")
        .await
        .unwrap();
    let record = catalog_store
        .create_sharded_index(principal.tenant(), "bucket", "idx", &schema, Vec::new(), 4)
        .await
        .unwrap();
    let engine = Arc::new(Engine::new(inner, blobs.clone()));
    let api = Arc::new(
        Api::new(
            engine,
            catalog_store,
            crate::api::ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "w-legacy-single".into(),
            },
        )
        .unwrap(),
    );
    let write_id = "legacy-single-req";
    let orig = vec![Mutation::Upsert {
        document: Document {
            key: "single-k".into(),
            vector: vec![1.0, 0.0, 0.0, 0.0],
            metadata: BTreeMap::new(),
            text: None,
        },
    }];
    let tampered = vec![Mutation::Upsert {
        document: Document {
            key: "single-k".into(),
            vector: vec![0.0, 1.0, 0.0, 0.0],
            metadata: BTreeMap::new(),
            text: None,
        },
    }];
    // Simulate a pre-1.5.59 single-chunk commit (shard receipt present, no logical receipt).
    super::write_mutations_sharded(
        &api,
        &principal,
        &record,
        write_id,
        orig.clone(),
        false,
        true,
    )
    .await
    .expect("initial single-chunk write must succeed");
    let receipt_key = format!(
        "v1/tenants/{}/indexes/{}/rebalance-idempotency/{write_id}",
        record.id.tenant, record.id.index
    );
    store
        .delete(&object_store::path::Path::from(receipt_key.as_str()))
        .await
        .unwrap();

    // Conflicting retry B must fail closed without creating a logical receipt for B.
    let err =
        super::write_mutations_sharded(&api, &principal, &record, write_id, tampered, false, true)
            .await
            .expect_err("conflicting single-chunk retry must fail");
    assert!(
        matches!(err.error.as_ref(), Error::IdempotencyConflict),
        "expected IdempotencyConflict, got {:?}",
        err.error
    );
    assert!(
        blobs.read_cas_bytes(&receipt_key).await.unwrap().is_none(),
        "conflicting retry must not poison absent legacy logical receipt"
    );

    // Legitimate replay of A must still succeed and record the completed receipt.
    super::write_mutations_sharded(&api, &principal, &record, write_id, orig, false, true)
        .await
        .expect("original single-chunk replay must succeed");
    let (raw, _) = blobs
        .read_cas_bytes(&receipt_key)
        .await
        .unwrap()
        .expect("completed receipt must be recorded after replay");
    assert!(
        String::from_utf8(raw.to_vec())
            .unwrap()
            .contains("\"completed\":true")
    );
}
