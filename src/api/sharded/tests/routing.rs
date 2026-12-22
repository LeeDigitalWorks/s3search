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
