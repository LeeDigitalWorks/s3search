use super::*;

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
