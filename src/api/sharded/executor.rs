//! Shared flat and grouped sharded execution boundary.
//!
//! Pure group eligibility, locality ordering, and exact lower-bound pruning live
//! in [`super::planner`]. This module executes planned shard sets through a
//! single contract reusing `WaveAdmission`, `GlobalRerankCoordinator`,
//! `GlobalApproxCutoff`, work stealing, shared deadlines/hedge budgets, early
//! deferred-context pruning, and [`materialize_merged_winners`].

use super::{
    ShardOwnershipMap,
    planner::{
        GroupExecutionFallback, GroupTargetHint, GroupedEligibilityInput, ShardGroupPlan,
        can_prune_group_exact, resolve_grouped_execution,
    },
    probing::{
        PayloadOrdinal, ShardDeferredContext, SharedRerankPlan, VectorProbeOutcome,
        has_active_hedge_policy, merge_sharded_hit_payloads_with_ordinals,
        probe_vector_shards_with_plan, probe_vector_snapshots_with_owner_and_plan,
        prune_unreferenced_deferred_contexts, prune_unreferenced_deferred_contexts_from,
        rebase_and_append_deferred_contexts,
    },
};
use crate::{
    Error, Result,
    engine::{Engine, Principal, ReadConsistency, VectorReadStage},
    model::{IndexId, Snapshot},
    query::Filter,
};
use futures::FutureExt;
use std::{
    future::Future,
    sync::{Arc, atomic::AtomicUsize},
};

pub(super) use super::probing::materialize_merged_winners;

/// Execution topology selected for a sharded vector probe.
///
/// [`ShardedExecutionMode::Flat`] is the default control path.
/// [`ShardedExecutionMode::Grouped`] partitions eligible targets into bounded
/// locality groups, reduces each group to at most `top_k` deduplicated winners,
/// releases losing deferred views per group, and folds survivors into the root
/// merge under one shared deadline, hedge budget, and [`s3v_query::snapshot::GlobalApproxCutoff`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum ShardedExecutionMode {
    #[default]
    Flat,
    #[cfg_attr(not(test), allow(dead_code))]
    Grouped { group_size: usize },
}

/// Shared execution parameters carried across flat and grouped shard probes.
pub(super) struct ShardedExecutionContext<'a> {
    pub(super) mode: ShardedExecutionMode,
    pub(super) top_k: usize,
    pub(super) has_facets: bool,
    pub(super) is_hybrid_pre_fusion: bool,
    pub(super) scores_globally_comparable: bool,
    pub(super) tie_dedup_safe: bool,
    pub(super) deadline: tokio::time::Instant,
    pub(super) request_hedge_budget: &'a AtomicUsize,
    pub(super) shared_cutoff: Option<Arc<s3v_query::snapshot::GlobalApproxCutoff>>,
}

impl<'a> ShardedExecutionContext<'a> {
    /// Builds the default flat control context for a sharded vector probe.
    pub(super) fn flat(
        top_k: usize,
        has_facets: bool,
        deadline: tokio::time::Instant,
        request_hedge_budget: &'a AtomicUsize,
        shared_cutoff: Option<Arc<s3v_query::snapshot::GlobalApproxCutoff>>,
    ) -> Self {
        Self {
            mode: ShardedExecutionMode::Flat,
            top_k,
            has_facets,
            is_hybrid_pre_fusion: false,
            scores_globally_comparable: true,
            tie_dedup_safe: true,
            deadline,
            request_hedge_budget,
            shared_cutoff,
        }
    }
}

/// Per-group resources passed into the group execution closure.
///
/// Every group shares the same request `deadline`, `request_hedge_budget`, and
/// `GlobalApproxCutoff` instance.
#[derive(Clone)]
pub(super) struct GroupProbeContext<'a> {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) group_id: usize,
    /// Indices into the original un-reordered target list corresponding to `group_targets`.
    pub(super) member_orig_ordinals: Vec<usize>,
    pub(super) deadline: tokio::time::Instant,
    pub(super) request_hedge_budget: &'a AtomicUsize,
    pub(super) shared_cutoff: Option<Arc<s3v_query::snapshot::GlobalApproxCutoff>>,
}

/// Result returned by executing one flat batch or one locality group.
pub(super) struct GroupProbeOutput {
    pub(super) outcome: VectorProbeOutcome,
    pub(super) deferred_contexts: Vec<Option<ShardDeferredContext>>,
}

/// Observable execution and merge-work accounting for flat vs. grouped comparison.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ShardedExecutionStats {
    pub(super) requested_mode: ShardedExecutionMode,
    pub(super) effective_mode: ShardedExecutionMode,
    pub(super) fallback_reason: Option<GroupExecutionFallback>,
    pub(super) groups_planned: usize,
    pub(super) groups_executed: usize,
    pub(super) groups_pruned_exact: usize,
    pub(super) raw_candidates_emitted: usize,
    pub(super) group_merge_input_candidates: usize,
    pub(super) root_merge_input_candidates: usize,
    pub(super) deferred_contexts_pruned_early: usize,
}

/// Combined probe hits, counts, and execution telemetry returned by the boundary.
pub(super) struct ShardedExecutionOutcome {
    pub(super) probe: VectorProbeOutcome,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) stats: ShardedExecutionStats,
}

#[inline]
fn deadline_exceeded() -> Error {
    Error::Dependency("query deadline exceeded".into())
}

async fn run_with_deadline<Fut, T>(deadline: tokio::time::Instant, fut: Fut) -> Result<T>
where
    Fut: Future<Output = Result<T>>,
{
    if tokio::time::Instant::now() >= deadline {
        return Err(deadline_exceeded());
    }
    tokio::time::timeout_at(deadline, fut)
        .await
        .map_err(|_| deadline_exceeded())?
}

/// Executes a flat or grouped target plan under one shared deadline, hedge budget,
/// and optional `GlobalApproxCutoff`.
///
/// In `Grouped` mode:
/// - Automatically bypasses/falls back to `Flat` when `planner::resolve_grouped_execution`
///   determines local truncation cannot guarantee exact global top-K results.
/// - Orders eligible targets by `(route_distance, position)` before chunking into groups.
/// - Prunes a group only when `planner::can_prune_group_exact` proves its finite lower
///   bound is strictly greater than the current finite `k`-th best distance.
/// - Reduces each group with [`merge_sharded_hit_payloads_with_ordinals`] (preserving each
///   target's original un-reordered ordinal on equal-`(key, distance)` ties) and immediately
///   drops losing `ShardDeferredContext` views via [`prune_unreferenced_deferred_contexts`]
///   before rebasing survivors into the root accumulator.
/// - Propagates cancellation and deadline expiration across remaining groups and never
///   returns a partial result when a group fails or times out.
pub(super) async fn execute_target_plan<'a, T, F, Fut>(
    targets: Vec<T>,
    hints: Option<&[GroupTargetHint]>,
    ctx: &ShardedExecutionContext<'a>,
    deferred_contexts: &mut Vec<Option<ShardDeferredContext>>,
    mut probe_group: F,
) -> Result<ShardedExecutionOutcome>
where
    F: FnMut(Vec<T>, GroupProbeContext<'a>) -> Fut,
    Fut: Future<Output = Result<GroupProbeOutput>>,
{
    let mut stats = ShardedExecutionStats {
        requested_mode: ctx.mode,
        effective_mode: ShardedExecutionMode::Flat,
        fallback_reason: None,
        ..ShardedExecutionStats::default()
    };
    if targets.is_empty() {
        return Ok(ShardedExecutionOutcome {
            probe: VectorProbeOutcome::default(),
            stats,
        });
    }

    let group_plan = match ctx.mode {
        ShardedExecutionMode::Flat => None,
        ShardedExecutionMode::Grouped { group_size } => {
            let input = GroupedEligibilityInput {
                target_count: targets.len(),
                group_size,
                top_k: ctx.top_k,
                has_facets: ctx.has_facets,
                is_hybrid_pre_fusion: ctx.is_hybrid_pre_fusion,
                scores_globally_comparable: ctx.scores_globally_comparable,
                tie_dedup_safe: ctx.tie_dedup_safe,
            };
            match resolve_grouped_execution(input) {
                Ok(()) => {
                    let owned_hints;
                    let hint_slice = match hints {
                        Some(provided) if provided.len() == targets.len() => provided,
                        _ => {
                            owned_hints = (0..targets.len())
                                .map(GroupTargetHint::opaque)
                                .collect::<Vec<_>>();
                            &owned_hints
                        }
                    };
                    let plan = ShardGroupPlan::build(hint_slice, group_size);
                    if plan.eligible_count() == 0 {
                        stats.effective_mode = ShardedExecutionMode::Grouped { group_size };
                        return Ok(ShardedExecutionOutcome {
                            probe: VectorProbeOutcome::default(),
                            stats,
                        });
                    }
                    if plan.eligible_count() <= group_size {
                        stats.fallback_reason = Some(GroupExecutionFallback::FitsSingleGroup);
                        Some((plan, true))
                    } else {
                        stats.effective_mode = ShardedExecutionMode::Grouped { group_size };
                        Some((plan, false))
                    }
                }
                Err(reason) => {
                    stats.fallback_reason = Some(reason);
                    None
                }
            }
        }
    };

    let (plan, run_as_single_flat) = match group_plan {
        Some((plan, single)) => (Some(plan), single),
        None => (None, true),
    };

    if run_as_single_flat {
        let (flat_targets, member_orig_ordinals) = match plan {
            Some(ref p) => {
                let mut slots: Vec<Option<T>> = targets.into_iter().map(Some).collect();
                let mut ordered = Vec::with_capacity(p.eligible_count());
                let mut ordinals = Vec::with_capacity(p.eligible_count());
                for group in p.groups() {
                    for &pos in &group.member_positions {
                        if let Some(item) = slots.get_mut(pos).and_then(Option::take) {
                            ordered.push(item);
                            ordinals.push(pos);
                        }
                    }
                }
                (ordered, ordinals)
            }
            None => {
                let ordinals: Vec<usize> = (0..targets.len()).collect();
                (targets, ordinals)
            }
        };
        stats.groups_planned = 1;
        let group_ctx = GroupProbeContext {
            group_id: 0,
            member_orig_ordinals,
            deadline: ctx.deadline,
            request_hedge_budget: ctx.request_hedge_budget,
            shared_cutoff: ctx.shared_cutoff.clone(),
        };
        let mut out = run_with_deadline(ctx.deadline, probe_group(flat_targets, group_ctx)).await?;
        stats.groups_executed = 1;
        let raw_len = out.outcome.payloads.len();
        stats.raw_candidates_emitted = raw_len;
        stats.root_merge_input_candidates = raw_len;
        let (mut merged, merged_ordinals) = merge_sharded_hit_payloads_with_ordinals(
            out.outcome.payloads,
            out.outcome.payload_ordinals,
            ctx.top_k,
        );
        let pruned_local =
            prune_unreferenced_deferred_contexts(&mut out.deferred_contexts, &merged);
        let pruned_rebase = rebase_and_append_deferred_contexts(
            deferred_contexts,
            &mut out.deferred_contexts,
            &mut merged,
        );
        stats.deferred_contexts_pruned_early = pruned_local.saturating_add(pruned_rebase);
        return Ok(ShardedExecutionOutcome {
            probe: VectorProbeOutcome {
                payloads: merged,
                payload_ordinals: merged_ordinals,
                scanned: out.outcome.scanned,
                effective_raw_hits: out.outcome.effective_raw_hits,
                probed_shards: out.outcome.probed_shards,
            },
            stats,
        });
    }

    let plan = plan.expect("grouped execution plan present");
    stats.groups_planned = plan.groups().len();
    let mut slots: Vec<Option<T>> = targets.into_iter().map(Some).collect();
    let mut root_payloads = Vec::new();
    let mut root_ordinals: Vec<PayloadOrdinal> = Vec::new();
    let mut root_deferred: Vec<Option<ShardDeferredContext>> = Vec::new();
    let mut root_kth_dist: Option<f64> = None;
    let mut total_scanned = 0u64;
    let mut total_effective_raw_hits = 0usize;
    let mut total_probed_shards = 0usize;

    for group in plan.groups() {
        if can_prune_group_exact(
            root_payloads.len(),
            ctx.top_k,
            root_kth_dist,
            group.exact_lower_bound,
        ) {
            stats.groups_pruned_exact = stats.groups_pruned_exact.saturating_add(1);
            continue;
        }
        let mut group_targets = Vec::with_capacity(group.member_positions.len());
        let mut member_orig_ordinals = Vec::with_capacity(group.member_positions.len());
        for &pos in &group.member_positions {
            if let Some(item) = slots.get_mut(pos).and_then(Option::take) {
                group_targets.push(item);
                member_orig_ordinals.push(pos);
            }
        }
        if group_targets.is_empty() {
            continue;
        }
        let group_ctx = GroupProbeContext {
            group_id: group.group_id,
            member_orig_ordinals,
            deadline: ctx.deadline,
            request_hedge_budget: ctx.request_hedge_budget,
            shared_cutoff: ctx.shared_cutoff.clone(),
        };
        let mut group_out =
            run_with_deadline(ctx.deadline, probe_group(group_targets, group_ctx)).await?;
        stats.groups_executed = stats.groups_executed.saturating_add(1);
        total_scanned = total_scanned.saturating_add(group_out.outcome.scanned);
        total_effective_raw_hits =
            total_effective_raw_hits.saturating_add(group_out.outcome.effective_raw_hits);
        total_probed_shards = total_probed_shards.saturating_add(group_out.outcome.probed_shards);

        let raw_len = group_out.outcome.payloads.len();
        stats.raw_candidates_emitted = stats.raw_candidates_emitted.saturating_add(raw_len);
        stats.group_merge_input_candidates =
            stats.group_merge_input_candidates.saturating_add(raw_len);

        // Local group top-K reduction releases losing ProtectedViews immediately
        // before moving on to subsequent groups while preserving original target ordinals.
        let (mut group_winners, group_winner_ordinals) = merge_sharded_hit_payloads_with_ordinals(
            group_out.outcome.payloads,
            group_out.outcome.payload_ordinals,
            ctx.top_k,
        );
        let group_pruned =
            prune_unreferenced_deferred_contexts(&mut group_out.deferred_contexts, &group_winners);
        let rebase_pruned = rebase_and_append_deferred_contexts(
            &mut root_deferred,
            &mut group_out.deferred_contexts,
            &mut group_winners,
        );
        stats.deferred_contexts_pruned_early = stats
            .deferred_contexts_pruned_early
            .saturating_add(group_pruned)
            .saturating_add(rebase_pruned);

        stats.root_merge_input_candidates = stats
            .root_merge_input_candidates
            .saturating_add(group_winners.len());
        root_payloads.extend(group_winners);
        root_ordinals.extend(group_winner_ordinals);
        let (merged_root, merged_root_ordinals) =
            merge_sharded_hit_payloads_with_ordinals(root_payloads, root_ordinals, ctx.top_k);
        root_payloads = merged_root;
        root_ordinals = merged_root_ordinals;
        let root_pruned =
            prune_unreferenced_deferred_contexts_from(&mut root_deferred, &root_payloads, 0);
        stats.deferred_contexts_pruned_early = stats
            .deferred_contexts_pruned_early
            .saturating_add(root_pruned);
        root_kth_dist = root_payloads.last().map(|p| p.search_hit().distance);
    }

    let final_pruned = rebase_and_append_deferred_contexts(
        deferred_contexts,
        &mut root_deferred,
        &mut root_payloads,
    );
    stats.deferred_contexts_pruned_early = stats
        .deferred_contexts_pruned_early
        .saturating_add(final_pruned);

    Ok(ShardedExecutionOutcome {
        probe: VectorProbeOutcome {
            payloads: root_payloads,
            payload_ordinals: root_ordinals,
            scanned: total_scanned,
            effective_raw_hits: total_effective_raw_hits,
            probed_shards: total_probed_shards,
        },
        stats,
    })
}

fn maybe_build_shared_rerank_plan(
    engine: &Engine,
    target_len: usize,
    hints: Option<&[GroupTargetHint]>,
    top_k: usize,
    filtered: bool,
    ctx: &ShardedExecutionContext<'_>,
    isolate_wave_cutoff: bool,
) -> Option<Arc<SharedRerankPlan>> {
    let ShardedExecutionMode::Grouped { group_size } = ctx.mode else {
        return None;
    };
    if target_len == 0 {
        return None;
    }
    let input = GroupedEligibilityInput {
        target_count: target_len,
        group_size,
        top_k: ctx.top_k,
        has_facets: ctx.has_facets,
        is_hybrid_pre_fusion: ctx.is_hybrid_pre_fusion,
        scores_globally_comparable: ctx.scores_globally_comparable,
        tie_dedup_safe: ctx.tie_dedup_safe,
    };
    if resolve_grouped_execution(input).is_err() {
        return None;
    }
    let eligible_count = match hints {
        Some(provided) if provided.len() == target_len => {
            provided.iter().filter(|h| h.eligible).count()
        }
        _ => target_len,
    };
    if eligible_count <= group_size {
        return None;
    }
    Some(Arc::new(SharedRerankPlan::for_request(
        engine,
        target_len,
        top_k,
        filtered,
        ctx.shared_cutoff.clone(),
        isolate_wave_cutoff,
    )))
}

/// Snapshot-pinned execution entry point reusing `WaveAdmission`,
/// `GlobalRerankCoordinator`, `GlobalApproxCutoff`, work stealing, and straggler hedging.
#[allow(clippy::too_many_arguments)]
pub(super) async fn execute_vector_snapshot_probe(
    engine: &Engine,
    targets: Vec<(IndexId, Snapshot)>,
    hints: Option<&[GroupTargetHint]>,
    vector: &[f32],
    top_k: usize,
    filter: Option<&Filter>,
    consistency: ReadConsistency,
    owner_map: Option<&ShardOwnershipMap<'_>>,
    ctx: &ShardedExecutionContext<'_>,
    deferred_contexts: &mut Vec<Option<ShardDeferredContext>>,
) -> Result<ShardedExecutionOutcome> {
    let shared_rerank_plan = maybe_build_shared_rerank_plan(
        engine,
        targets.len(),
        hints,
        top_k,
        filter.is_some(),
        ctx,
        has_active_hedge_policy(engine, consistency),
    );
    execute_target_plan(
        targets,
        hints,
        ctx,
        deferred_contexts,
        |group_targets, group_ctx| {
            let shared_plan = shared_rerank_plan.clone();
            async move {
                let mut local_deferred = Vec::new();
                let outcome = probe_vector_snapshots_with_owner_and_plan(
                    engine,
                    group_targets,
                    Some(&group_ctx.member_orig_ordinals),
                    vector,
                    top_k,
                    filter,
                    consistency,
                    group_ctx.deadline,
                    owner_map,
                    &mut local_deferred,
                    group_ctx.request_hedge_budget,
                    group_ctx.shared_cutoff,
                    shared_plan.as_deref(),
                )
                .boxed()
                .await?;
                Ok(GroupProbeOutput {
                    outcome,
                    deferred_contexts: local_deferred,
                })
            }
        },
    )
    .await
}

/// Live-shard execution entry point reusing `WaveAdmission`,
/// `GlobalRerankCoordinator`, `GlobalApproxCutoff`, and work stealing.
#[allow(clippy::too_many_arguments)]
pub(super) async fn execute_vector_shard_probe(
    engine: &Engine,
    principal: &Principal,
    shards: &[IndexId],
    indices: Vec<usize>,
    hints: Option<&[GroupTargetHint]>,
    vector: &[f32],
    top_k: usize,
    filter: Option<&Filter>,
    owner_map: Option<&ShardOwnershipMap<'_>>,
    ctx: &ShardedExecutionContext<'_>,
    deferred_contexts: &mut Vec<Option<ShardDeferredContext>>,
    stage: &mut VectorReadStage,
) -> Result<ShardedExecutionOutcome> {
    let shared_rerank_plan = maybe_build_shared_rerank_plan(
        engine,
        indices.len(),
        hints,
        top_k,
        filter.is_some(),
        ctx,
        false,
    );
    let last_stage = std::sync::Mutex::new(std::mem::take(stage));
    let result = execute_target_plan(
        indices,
        hints,
        ctx,
        deferred_contexts,
        |group_indices, group_ctx| {
            let last_stage = &last_stage;
            let shared_plan = shared_rerank_plan.clone();
            async move {
                let mut local_deferred = Vec::new();
                let mut local_stage = VectorReadStage::default();
                let outcome = probe_vector_shards_with_plan(
                    engine,
                    principal,
                    shards,
                    &group_indices,
                    Some(&group_ctx.member_orig_ordinals),
                    vector,
                    top_k,
                    filter,
                    group_ctx.deadline,
                    owner_map,
                    &mut local_deferred,
                    &mut local_stage,
                    group_ctx.shared_cutoff,
                    shared_plan.as_deref(),
                )
                .boxed()
                .await?;
                if let Ok(mut guard) = last_stage.lock() {
                    *guard = local_stage;
                }
                Ok(GroupProbeOutput {
                    outcome,
                    deferred_contexts: local_deferred,
                })
            }
        },
    )
    .await;
    if let Ok(mut guard) = last_stage.lock() {
        *stage = std::mem::take(&mut *guard);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        api::sharded::probing::ShardHitPayload,
        catalog::{Catalog, MemoryCatalog},
        engine::{Engine, EngineLimits, ReadConsistency},
        metadata::memory::MemoryMetadata,
        model::{
            Document, FORMAT_VERSION, IndexId, IndexSchema, Metric, Mutation, VersionedDocument,
        },
        query::SearchHit,
        storage::ObjectStoreBlob,
    };
    use object_store::memory::InMemory;
    use std::{
        collections::BTreeMap,
        sync::atomic::{AtomicBool, AtomicUsize, Ordering},
        time::Duration,
    };
    use tokio::sync::Notify;

    fn mat_payload(key: &str, distance: f64, shard_tag: &str, seq: u64) -> ShardHitPayload {
        let doc = VersionedDocument {
            document: Document {
                key: key.to_string(),
                vector: vec![distance as f32],
                text: None,
                metadata: BTreeMap::from([
                    ("src_shard".into(), serde_json::json!(shard_tag)),
                    ("seq".into(), serde_json::json!(seq)),
                ]),
            },
            sequence: seq,
        };
        ShardHitPayload::Materialized {
            hit: SearchHit {
                key: key.to_string(),
                distance,
                sequence: seq,
            },
            shard_id: IndexId {
                tenant: "t".into(),
                index: shard_tag.to_string(),
            },
            doc: Some(Arc::new(doc)),
        }
    }

    fn hit_summary(payloads: &[ShardHitPayload]) -> Vec<(String, u64, String)> {
        payloads
            .iter()
            .map(|p| match p {
                ShardHitPayload::Materialized { hit, shard_id, .. } => (
                    hit.key.clone(),
                    hit.distance.to_bits(),
                    shard_id.index.clone(),
                ),
                _ => {
                    let h = p.search_hit();
                    (h.key.clone(), h.distance.to_bits(), String::new())
                }
            })
            .collect()
    }

    #[tokio::test]
    async fn flat_vs_grouped_exact_parity_ties_and_duplicates() {
        let shard_specs: Vec<Vec<(&'static str, f64, &'static str, u64)>> = vec![
            vec![
                ("k-tie-b", 0.50, "s0", 1),
                ("k-dup", 0.40, "s0", 1),
                ("k-far-0", 0.90, "s0", 1),
            ],
            vec![
                ("k-tie-a", 0.50, "s1", 2),
                ("k-dup", 0.20, "s1", 2),
                ("k-neg-zero", -0.0, "s1", 2),
            ],
            vec![
                ("k-pos-zero", 0.0, "s2", 3),
                ("k-dup-eq", 0.30, "s2", 3),
                ("k-mid", 0.60, "s2", 3),
            ],
            vec![
                ("k-dup-eq", 0.30, "s3", 4),
                ("k-tie-c", 0.50, "s3", 4),
                ("k-best", 0.10, "s3", 4),
            ],
            vec![("k-dup", 0.25, "s4", 5), ("k-far-4", 1.20, "s4", 5)],
            vec![("k-tie-0", 0.50, "s5", 6), ("k-second", 0.15, "s5", 6)],
        ];
        let build_shards = || -> Vec<Vec<ShardHitPayload>> {
            shard_specs
                .iter()
                .map(|entries| {
                    entries
                        .iter()
                        .map(|&(k, d, s, q)| mat_payload(k, d, s, q))
                        .collect()
                })
                .collect()
        };
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        let hedge_flat = AtomicUsize::new(2);
        let hedge_grouped = AtomicUsize::new(2);
        let flat_ctx = ShardedExecutionContext::flat(6, false, deadline, &hedge_flat, None);
        let grouped_ctx = ShardedExecutionContext {
            mode: ShardedExecutionMode::Grouped { group_size: 2 },
            top_k: 6,
            has_facets: false,
            is_hybrid_pre_fusion: false,
            scores_globally_comparable: true,
            tie_dedup_safe: true,
            deadline,
            request_hedge_budget: &hedge_grouped,
            shared_cutoff: None,
        };

        let mut flat_deferred = Vec::new();
        let flat = execute_target_plan(
            build_shards(),
            None,
            &flat_ctx,
            &mut flat_deferred,
            |group, _| async move {
                let payloads: Vec<_> = group.into_iter().flatten().collect();
                let probed_shards = payloads.len();
                Ok(GroupProbeOutput {
                    outcome: VectorProbeOutcome {
                        payloads,
                        payload_ordinals: Vec::new(),
                        scanned: probed_shards as u64,
                        effective_raw_hits: probed_shards,
                        probed_shards,
                    },
                    deferred_contexts: Vec::new(),
                })
            },
        )
        .await
        .unwrap();

        let mut grouped_deferred = Vec::new();
        let grouped = execute_target_plan(
            build_shards(),
            None,
            &grouped_ctx,
            &mut grouped_deferred,
            |group, _| async move {
                let probed_shards = group.len();
                let payloads: Vec<_> = group.into_iter().flatten().collect();
                let payload_count = payloads.len();
                Ok(GroupProbeOutput {
                    outcome: VectorProbeOutcome {
                        payloads,
                        payload_ordinals: Vec::new(),
                        scanned: payload_count as u64,
                        effective_raw_hits: payload_count,
                        probed_shards,
                    },
                    deferred_contexts: Vec::new(),
                })
            },
        )
        .await
        .unwrap();

        assert_eq!(flat.stats.effective_mode, ShardedExecutionMode::Flat);
        assert_eq!(
            grouped.stats.effective_mode,
            ShardedExecutionMode::Grouped { group_size: 2 }
        );
        assert_eq!(grouped.stats.groups_planned, 3);
        assert_eq!(grouped.stats.groups_executed, 3);
        assert_eq!(
            hit_summary(&grouped.probe.payloads),
            hit_summary(&flat.probe.payloads),
            "grouped output (including exact tie-breaking, -0.0/+0.0 total_cmp, and duplicate winning payload) must match flat"
        );
        // Verify k-dup kept the strictly closer copy from s1 (0.20), not s0 (0.40) or s4 (0.25).
        let kdup = grouped
            .probe
            .payloads
            .iter()
            .find(|p| p.search_hit().key == "k-dup")
            .unwrap();
        assert_eq!(kdup.search_hit().distance.to_bits(), 0.20_f64.to_bits());
        // Verify k-dup-eq kept the earlier shard s2 deterministically.
        let kdup_eq = grouped
            .probe
            .payloads
            .iter()
            .find(|p| p.search_hit().key == "k-dup-eq")
            .unwrap();
        match kdup_eq {
            ShardHitPayload::Materialized { shard_id, .. } => assert_eq!(shard_id.index, "s2"),
            _ => panic!("expected materialized payload"),
        }
    }

    #[tokio::test]
    async fn grouped_fallback_and_bypass_contracts() {
        struct Case {
            name: &'static str,
            targets: usize,
            group_size: usize,
            top_k: usize,
            has_facets: bool,
            hybrid: bool,
            comparable: bool,
            tie_safe: bool,
            expected_reason: GroupExecutionFallback,
        }
        let cases = [
            Case {
                name: "zero_top_k",
                targets: 8,
                group_size: 2,
                top_k: 0,
                has_facets: false,
                hybrid: false,
                comparable: true,
                tie_safe: true,
                expected_reason: GroupExecutionFallback::ZeroTopK,
            },
            Case {
                name: "facets_fallback",
                targets: 8,
                group_size: 2,
                top_k: 4,
                has_facets: true,
                hybrid: false,
                comparable: true,
                tie_safe: true,
                expected_reason: GroupExecutionFallback::FacetsUnsupported,
            },
            Case {
                name: "hybrid_pre_fusion_fallback",
                targets: 8,
                group_size: 2,
                top_k: 4,
                has_facets: false,
                hybrid: true,
                comparable: true,
                tie_safe: true,
                expected_reason: GroupExecutionFallback::HybridPreFusion,
            },
            Case {
                name: "incomparable_scores_fallback",
                targets: 8,
                group_size: 2,
                top_k: 4,
                has_facets: false,
                hybrid: false,
                comparable: false,
                tie_safe: true,
                expected_reason: GroupExecutionFallback::ScoresNotComparable,
            },
            Case {
                name: "tie_dedup_unsafe_fallback",
                targets: 8,
                group_size: 2,
                top_k: 4,
                has_facets: false,
                hybrid: false,
                comparable: true,
                tie_safe: false,
                expected_reason: GroupExecutionFallback::TieDedupUnsafe,
            },
            Case {
                name: "group_size_zero_bypass",
                targets: 8,
                group_size: 0,
                top_k: 4,
                has_facets: false,
                hybrid: false,
                comparable: true,
                tie_safe: true,
                expected_reason: GroupExecutionFallback::TrivialGroupSize,
            },
            Case {
                name: "group_size_one_bypass",
                targets: 8,
                group_size: 1,
                top_k: 4,
                has_facets: false,
                hybrid: false,
                comparable: true,
                tie_safe: true,
                expected_reason: GroupExecutionFallback::TrivialGroupSize,
            },
            Case {
                name: "targets_equal_group_size_bypass",
                targets: 4,
                group_size: 4,
                top_k: 4,
                has_facets: false,
                hybrid: false,
                comparable: true,
                tie_safe: true,
                expected_reason: GroupExecutionFallback::FitsSingleGroup,
            },
            Case {
                name: "targets_below_group_size_bypass",
                targets: 3,
                group_size: 4,
                top_k: 4,
                has_facets: false,
                hybrid: false,
                comparable: true,
                tie_safe: true,
                expected_reason: GroupExecutionFallback::FitsSingleGroup,
            },
        ];

        for case in cases {
            let targets: Vec<usize> = (0..case.targets).collect();
            let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
            let hedge = AtomicUsize::new(1);
            let ctx = ShardedExecutionContext {
                mode: ShardedExecutionMode::Grouped {
                    group_size: case.group_size,
                },
                top_k: case.top_k,
                has_facets: case.has_facets,
                is_hybrid_pre_fusion: case.hybrid,
                scores_globally_comparable: case.comparable,
                tie_dedup_safe: case.tie_safe,
                deadline,
                request_hedge_budget: &hedge,
                shared_cutoff: None,
            };
            let mut deferred = Vec::new();
            let out =
                execute_target_plan(targets, None, &ctx, &mut deferred, |group, _| async move {
                    let payloads = group
                        .iter()
                        .map(|&idx| {
                            mat_payload(&format!("doc-{idx}"), idx as f64, &format!("s{idx}"), 1)
                        })
                        .collect();
                    Ok(GroupProbeOutput {
                        outcome: VectorProbeOutcome {
                            payloads,
                            payload_ordinals: Vec::new(),
                            scanned: group.len() as u64,
                            effective_raw_hits: group.len(),
                            probed_shards: group.len(),
                        },
                        deferred_contexts: Vec::new(),
                    })
                })
                .await
                .unwrap();
            assert_eq!(
                out.stats.effective_mode,
                ShardedExecutionMode::Flat,
                "case '{}' must fall back to flat",
                case.name
            );
            assert_eq!(
                out.stats.fallback_reason,
                Some(case.expected_reason),
                "case '{}' fallback reason mismatch",
                case.name
            );
            assert_eq!(
                out.stats.groups_executed, 1,
                "case '{}' must execute as one flat batch",
                case.name
            );
            assert_eq!(
                out.probe.payloads.len(),
                case.targets.min(case.top_k),
                "case '{}' result len mismatch",
                case.name
            );
        }
    }

    #[tokio::test]
    async fn grouped_exact_pruning_preserves_ties_and_slow_final_group_wins() {
        // 4 groups of 2 shards (8 shards total), top_k = 2.
        // Group 0 (near): distances 0.20 ("m2"), 0.30 ("m3") -> fills top_k with kth = 0.30.
        // Group 1 (proven exact_lower_bound = 0.31 > 0.30): MUST be pruned.
        // Group 2 (exact_lower_bound = 0.30 == kth): MUST execute so "a-tie" wins tie-break over "m3".
        // Group 3 (slow final group, approx route_distance = 100.0, exact_lower_bound = None):
        //   MUST NEVER be dropped and holds the global top-1 hit (0.01, "slow-winner")!
        let hints = vec![
            GroupTargetHint {
                position: 0,
                route_distance: 0.1,
                exact_lower_bound: Some(0.1),
                eligible: true,
            },
            GroupTargetHint {
                position: 1,
                route_distance: 0.2,
                exact_lower_bound: Some(0.2),
                eligible: true,
            },
            GroupTargetHint {
                position: 2,
                route_distance: 1.0,
                exact_lower_bound: Some(0.31),
                eligible: true,
            },
            GroupTargetHint {
                position: 3,
                route_distance: 1.1,
                exact_lower_bound: Some(0.50),
                eligible: true,
            },
            GroupTargetHint {
                position: 4,
                route_distance: 2.0,
                exact_lower_bound: Some(0.30),
                eligible: true,
            },
            GroupTargetHint {
                position: 5,
                route_distance: 2.1,
                exact_lower_bound: Some(0.30),
                eligible: true,
            },
            GroupTargetHint {
                position: 6,
                route_distance: 100.0,
                exact_lower_bound: None,
                eligible: true,
            },
            GroupTargetHint {
                position: 7,
                route_distance: 101.0,
                exact_lower_bound: Some(0.01),
                eligible: true,
            },
        ];
        let payload_for = |idx: usize| -> ShardHitPayload {
            match idx {
                0 => mat_payload("m2", 0.20, "s0", 1),
                1 => mat_payload("m3", 0.30, "s1", 1),
                2 => mat_payload("pruned-2", 0.31, "s2", 1),
                3 => mat_payload("pruned-3", 0.50, "s3", 1),
                4 => mat_payload("a-tie", 0.30, "s4", 1),
                5 => mat_payload("z-tie", 0.30, "s5", 1),
                6 => mat_payload("slow-winner", 0.01, "s6", 1),
                7 => mat_payload("s7-far", 5.00, "s7", 1),
                _ => unreachable!(),
            }
        };

        let slow_entered = Arc::new(Notify::new());
        let slow_release = Arc::new(Notify::new());
        let executed_groups = Arc::new(std::sync::Mutex::new(Vec::<usize>::new()));
        let seen_cutoffs = Arc::new(std::sync::Mutex::new(Vec::<usize>::new()));
        let shared_cutoff = Arc::new(s3v_query::snapshot::GlobalApproxCutoff::new(8));
        let expected_cutoff_ptr = Arc::as_ptr(&shared_cutoff) as usize;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        let hedge_grouped = Arc::new(AtomicUsize::new(3));
        let hedge_flat = AtomicUsize::new(3);

        let hedge_grouped_bg = Arc::clone(&hedge_grouped);
        let slow_entered_bg = Arc::clone(&slow_entered);
        let slow_release_bg = Arc::clone(&slow_release);
        let executed_bg = Arc::clone(&executed_groups);
        let cutoffs_bg = Arc::clone(&seen_cutoffs);
        let shared_cutoff_bg = Arc::clone(&shared_cutoff);
        let grouped_task = tokio::spawn(async move {
            let grouped_ctx = ShardedExecutionContext {
                mode: ShardedExecutionMode::Grouped { group_size: 2 },
                top_k: 2,
                has_facets: false,
                is_hybrid_pre_fusion: false,
                scores_globally_comparable: true,
                tie_dedup_safe: true,
                deadline,
                request_hedge_budget: hedge_grouped_bg.as_ref(),
                shared_cutoff: Some(shared_cutoff_bg),
            };
            let mut grouped_deferred = Vec::new();
            let targets: Vec<usize> = (0..8).collect();
            execute_target_plan(
                targets,
                Some(&hints),
                &grouped_ctx,
                &mut grouped_deferred,
                |group, gctx| {
                    let slow_entered = Arc::clone(&slow_entered_bg);
                    let slow_release = Arc::clone(&slow_release_bg);
                    let executed = Arc::clone(&executed_bg);
                    let cutoffs = Arc::clone(&cutoffs_bg);
                    async move {
                        executed.lock().unwrap().push(gctx.group_id);
                        cutoffs
                            .lock()
                            .unwrap()
                            .push(Arc::as_ptr(gctx.shared_cutoff.as_ref().unwrap()) as usize);
                        // Prove the single request_hedge_budget is shared across groups.
                        gctx.request_hedge_budget.fetch_sub(1, Ordering::AcqRel);
                        if gctx.group_id == 3 {
                            slow_entered.notify_one();
                            slow_release.notified().await;
                        }
                        let payloads = group.iter().map(|&idx| payload_for(idx)).collect();
                        Ok(GroupProbeOutput {
                            outcome: VectorProbeOutcome {
                                payloads,
                                payload_ordinals: Vec::new(),
                                scanned: group.len() as u64,
                                effective_raw_hits: group.len(),
                                probed_shards: group.len(),
                            },
                            deferred_contexts: Vec::new(),
                        })
                    }
                },
            )
            .await
        });

        // Deterministic barrier: wait until slow final group actually starts, then release.
        slow_entered.notified().await;
        slow_release.notify_one();
        let grouped = grouped_task.await.unwrap().unwrap();

        let flat_ctx = ShardedExecutionContext::flat(2, false, deadline, &hedge_flat, None);
        let mut flat_deferred = Vec::new();
        let flat = execute_target_plan(
            (0..8).collect::<Vec<usize>>(),
            None,
            &flat_ctx,
            &mut flat_deferred,
            |group, _| async move {
                let payloads = group.iter().map(|&idx| payload_for(idx)).collect();
                Ok(GroupProbeOutput {
                    outcome: VectorProbeOutcome {
                        payloads,
                        payload_ordinals: Vec::new(),
                        scanned: group.len() as u64,
                        effective_raw_hits: group.len(),
                        probed_shards: group.len(),
                    },
                    deferred_contexts: Vec::new(),
                })
            },
        )
        .await
        .unwrap();

        assert_eq!(*executed_groups.lock().unwrap(), vec![0, 2, 3]);
        assert_eq!(grouped.stats.groups_planned, 4);
        assert_eq!(grouped.stats.groups_executed, 3);
        assert_eq!(grouped.stats.groups_pruned_exact, 1);
        assert!(
            seen_cutoffs
                .lock()
                .unwrap()
                .iter()
                .all(|&ptr| ptr == expected_cutoff_ptr),
            "every group must receive the exact same GlobalApproxCutoff instance"
        );
        assert_eq!(
            hedge_grouped.load(Ordering::Acquire),
            0,
            "all 3 executed groups must share the single request_hedge_budget"
        );
        assert_eq!(
            hit_summary(&grouped.probe.payloads),
            hit_summary(&flat.probe.payloads),
            "slow final group holding top-1 must never be dropped"
        );
        assert_eq!(grouped.probe.payloads[0].search_hit().key, "slow-winner");
        assert_eq!(grouped.probe.payloads[1].search_hit().key, "m2");
    }

    #[tokio::test(start_paused = true)]
    async fn grouped_deadline_and_cancellation_propagate_without_starting_later_groups() {
        struct DropFlag(Arc<AtomicBool>);
        impl Drop for DropFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        // Case 1: Shared deadline expires while group 1 is in flight -> group 2 never starts.
        let started_groups = Arc::new(AtomicUsize::new(0));
        let dropped_in_flight = Arc::new(AtomicBool::new(false));
        let hedge = AtomicUsize::new(4);
        let deadline = tokio::time::Instant::now() + Duration::from_millis(50);
        let ctx = ShardedExecutionContext {
            mode: ShardedExecutionMode::Grouped { group_size: 2 },
            top_k: 4,
            has_facets: false,
            is_hybrid_pre_fusion: false,
            scores_globally_comparable: true,
            tie_dedup_safe: true,
            deadline,
            request_hedge_budget: &hedge,
            shared_cutoff: None,
        };
        let mut deferred = Vec::new();
        let err = execute_target_plan(
            (0..6).collect::<Vec<usize>>(),
            None,
            &ctx,
            &mut deferred,
            |group, gctx| {
                let started = Arc::clone(&started_groups);
                let dropped = Arc::clone(&dropped_in_flight);
                async move {
                    started.fetch_add(1, Ordering::AcqRel);
                    if gctx.group_id == 1 {
                        let _guard = DropFlag(dropped);
                        tokio::time::sleep(Duration::from_secs(10)).await;
                    }
                    let payloads = group
                        .iter()
                        .map(|&idx| mat_payload(&format!("k-{idx}"), idx as f64, "s", 1))
                        .collect();
                    Ok(GroupProbeOutput {
                        outcome: VectorProbeOutcome {
                            payloads,
                            payload_ordinals: Vec::new(),
                            scanned: group.len() as u64,
                            effective_raw_hits: group.len(),
                            probed_shards: group.len(),
                        },
                        deferred_contexts: Vec::new(),
                    })
                }
            },
        )
        .await
        .err()
        .expect("deadline must fail the grouped query");
        assert!(
            matches!(err, Error::Dependency(ref msg) if msg == "query deadline exceeded"),
            "unexpected deadline error: {err:?}"
        );
        assert_eq!(started_groups.load(Ordering::Acquire), 2);
        assert!(dropped_in_flight.load(Ordering::Acquire));

        // Case 2: Caller cancels (drops) the outer future while group 1 is parked.
        let cancel_entered = Arc::new(Notify::new());
        let cancel_started = Arc::new(AtomicUsize::new(0));
        let cancel_dropped = Arc::new(AtomicBool::new(false));
        let long_deadline = tokio::time::Instant::now() + Duration::from_secs(60);
        let cancel_ctx = ShardedExecutionContext {
            mode: ShardedExecutionMode::Grouped { group_size: 2 },
            top_k: 4,
            has_facets: false,
            is_hybrid_pre_fusion: false,
            scores_globally_comparable: true,
            tie_dedup_safe: true,
            deadline: long_deadline,
            request_hedge_budget: &hedge,
            shared_cutoff: None,
        };
        let mut cancel_deferred = Vec::new();
        {
            let fut = execute_target_plan(
                (0..6).collect::<Vec<usize>>(),
                None,
                &cancel_ctx,
                &mut cancel_deferred,
                |group, gctx| {
                    let entered = Arc::clone(&cancel_entered);
                    let started = Arc::clone(&cancel_started);
                    let dropped = Arc::clone(&cancel_dropped);
                    async move {
                        started.fetch_add(1, Ordering::AcqRel);
                        if gctx.group_id == 1 {
                            let _guard = DropFlag(dropped);
                            entered.notify_one();
                            std::future::pending::<()>().await;
                        }
                        let payloads = group
                            .iter()
                            .map(|&idx| mat_payload(&format!("c-{idx}"), idx as f64, "s", 1))
                            .collect();
                        Ok(GroupProbeOutput {
                            outcome: VectorProbeOutcome {
                                payloads,
                                payload_ordinals: Vec::new(),
                                scanned: group.len() as u64,
                                effective_raw_hits: group.len(),
                                probed_shards: group.len(),
                            },
                            deferred_contexts: Vec::new(),
                        })
                    }
                },
            );
            tokio::pin!(fut);
            tokio::select! {
                _ = &mut fut => panic!("future must remain parked in group 1"),
                _ = cancel_entered.notified() => {}
            }
        }
        // Dropping `fut` at block exit cancels group 1 immediately without starting group 2.
        assert_eq!(cancel_started.load(Ordering::Acquire), 2);
        assert!(cancel_dropped.load(Ordering::Acquire));
    }

    #[tokio::test]
    async fn grouped_vs_flat_root_merge_work_comparison() {
        const SHARDS: usize = 16;
        const GROUP_SIZE: usize = 4;
        const TOP_K: usize = 10;
        let build_shards = || -> Vec<Vec<ShardHitPayload>> {
            (0..SHARDS)
                .map(|s| {
                    (0..TOP_K)
                        .map(|r| {
                            let dist = (s as f64) * 0.01 + (r as f64) * 0.1 + 0.001;
                            mat_payload(&format!("s{s:02}-r{r:02}"), dist, &format!("s{s}"), 1)
                        })
                        .collect()
                })
                .collect()
        };
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        let hedge_flat = AtomicUsize::new(0);
        let hedge_grouped = AtomicUsize::new(0);
        let flat_ctx = ShardedExecutionContext::flat(TOP_K, false, deadline, &hedge_flat, None);
        let grouped_ctx = ShardedExecutionContext {
            mode: ShardedExecutionMode::Grouped {
                group_size: GROUP_SIZE,
            },
            top_k: TOP_K,
            has_facets: false,
            is_hybrid_pre_fusion: false,
            scores_globally_comparable: true,
            tie_dedup_safe: true,
            deadline,
            request_hedge_budget: &hedge_grouped,
            shared_cutoff: None,
        };
        let mut flat_deferred = Vec::new();
        let flat = execute_target_plan(
            build_shards(),
            None,
            &flat_ctx,
            &mut flat_deferred,
            |group, _| async move {
                let probed_shards = group.len();
                let payloads: Vec<_> = group.into_iter().flatten().collect();
                Ok(GroupProbeOutput {
                    outcome: VectorProbeOutcome {
                        payloads,
                        payload_ordinals: Vec::new(),
                        scanned: (probed_shards * TOP_K) as u64,
                        effective_raw_hits: probed_shards * TOP_K,
                        probed_shards,
                    },
                    deferred_contexts: Vec::new(),
                })
            },
        )
        .await
        .unwrap();
        let mut grouped_deferred = Vec::new();
        let grouped = execute_target_plan(
            build_shards(),
            None,
            &grouped_ctx,
            &mut grouped_deferred,
            |group, _| async move {
                let probed_shards = group.len();
                let payloads: Vec<_> = group.into_iter().flatten().collect();
                Ok(GroupProbeOutput {
                    outcome: VectorProbeOutcome {
                        payloads,
                        payload_ordinals: Vec::new(),
                        scanned: (probed_shards * TOP_K) as u64,
                        effective_raw_hits: probed_shards * TOP_K,
                        probed_shards,
                    },
                    deferred_contexts: Vec::new(),
                })
            },
        )
        .await
        .unwrap();

        assert_eq!(
            hit_summary(&grouped.probe.payloads),
            hit_summary(&flat.probe.payloads)
        );
        assert_eq!(flat.stats.raw_candidates_emitted, SHARDS * TOP_K);
        assert_eq!(grouped.stats.raw_candidates_emitted, SHARDS * TOP_K);
        assert_eq!(flat.stats.group_merge_input_candidates, 0);
        assert_eq!(flat.stats.root_merge_input_candidates, SHARDS * TOP_K);
        assert_eq!(grouped.stats.group_merge_input_candidates, SHARDS * TOP_K);
        assert_eq!(
            grouped.stats.root_merge_input_candidates,
            (SHARDS / GROUP_SIZE) * TOP_K
        );
        assert!(
            grouped.stats.root_merge_input_candidates * 4 == flat.stats.root_merge_input_candidates
        );
    }

    #[tokio::test]
    async fn deferred_winner_metadata_parity_and_early_pruning_real_engine() {
        let metadata = Arc::new(MemoryMetadata::default());
        let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        let hier_opts = s3v_index::HierarchicalTrainingOptions {
            target_posting_bytes: 256 * 1024,
            l0_clusters: 1,
            l1_per_l0: 1,
            samples_per_centroid: 16,
            colocated_max_bytes: None,
            seed: 11,
            ..Default::default()
        };
        let engine = Arc::new(
            Engine::with_limits(
                metadata.clone(),
                blobs.clone(),
                EngineLimits {
                    operations: 16,
                    cpu_tasks: 8,
                    background_operations: 2,
                },
            )
            .unwrap()
            .with_vector_only_checkpoints(true)
            .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
            .with_hierarchical_ivf(hier_opts)
            .unwrap()
            .with_centroid_probes(4)
            .with_rabitq_compact_candidates(Some(64), true)
            .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16)),
        );
        let catalog = MemoryCatalog::new(metadata.clone());
        let principal = crate::engine::Principal::local("t-grouped-exec".into()).unwrap();
        catalog
            .create_bucket(principal.tenant(), "bucket")
            .await
            .unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 64,
            metric: Metric::Euclidean,
        };
        let shard_count = 6usize;
        let record = catalog
            .create_sharded_index(
                principal.tenant(),
                "bucket",
                "idx",
                &schema,
                Vec::new(),
                shard_count,
            )
            .await
            .unwrap();
        let shards = record.effective_shards().to_vec();
        let total_docs = s3v_index::MIN_RECORDS.max(256);
        for (s, shard_id) in shards.iter().enumerate() {
            let writer = engine
                .claim_writer(&principal, shard_id, "w-exec")
                .await
                .unwrap();
            for start in (0..total_docs).step_by(32) {
                let mutations: Vec<Mutation> = (start..(start + 32).min(total_docs))
                    .map(|row| {
                        let mut vector = vec![0.0_f32; schema.dimension];
                        vector[0] = if row == 0 {
                            0.05 * (s as f32 + 1.0)
                        } else {
                            (row + 1) as f32
                        };
                        vector[1] = (row % 5) as f32;
                        Mutation::Upsert {
                            document: Document {
                                key: format!("s{s}-doc-{row:04}"),
                                vector,
                                text: None,
                                metadata: BTreeMap::from([
                                    ("shard".into(), serde_json::json!(s)),
                                    ("row".into(), serde_json::json!(row)),
                                    ("pad".into(), serde_json::json!("x".repeat(320))),
                                ]),
                            },
                        }
                    })
                    .collect();
                engine
                    .apply(
                        &principal,
                        shard_id,
                        &writer,
                        &format!("b-{s}-{start}"),
                        mutations,
                    )
                    .await
                    .unwrap();
            }
            engine
                .checkpoint(&principal, shard_id, &writer, 0)
                .await
                .unwrap();
        }
        let (selected, _) = crate::api::sharded::snapshots::select_sharded_query_snapshots_for(
            &engine,
            &principal,
            &record,
            ReadConsistency::Strong,
            None,
        )
        .await
        .unwrap();
        let snapshots: Vec<(IndexId, Snapshot)> = selected
            .into_iter()
            .map(|(idx, cut)| (shards[idx].clone(), cut))
            .collect();

        let query = vec![0.0_f32; schema.dimension];
        let top_k = 3usize;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
        let hedge_flat = AtomicUsize::new(0);
        let hedge_grouped = AtomicUsize::new(0);
        let flat_ctx = ShardedExecutionContext::flat(top_k, false, deadline, &hedge_flat, None);
        let grouped_ctx = ShardedExecutionContext {
            mode: ShardedExecutionMode::Grouped { group_size: 2 },
            top_k,
            has_facets: false,
            is_hybrid_pre_fusion: false,
            scores_globally_comparable: true,
            tie_dedup_safe: true,
            deadline,
            request_hedge_budget: &hedge_grouped,
            shared_cutoff: None,
        };

        let mut flat_deferred = Vec::new();
        let flat_out = execute_vector_snapshot_probe(
            &engine,
            snapshots.clone(),
            None,
            &query,
            top_k,
            None,
            ReadConsistency::Strong,
            None,
            &flat_ctx,
            &mut flat_deferred,
        )
        .await
        .unwrap();
        assert!(
            matches!(
                flat_out.probe.payloads.first(),
                Some(ShardHitPayload::Deferred { .. })
            ),
            "expected deferred payload in flat engine probe"
        );
        let (flat_hits, flat_docs) = materialize_merged_winners(
            &engine,
            flat_out.probe.payloads,
            &mut flat_deferred,
            true,
            deadline,
        )
        .await
        .unwrap();

        let mut grouped_deferred = Vec::new();
        let grouped_out = execute_vector_snapshot_probe(
            &engine,
            snapshots,
            None,
            &query,
            top_k,
            None,
            ReadConsistency::Strong,
            None,
            &grouped_ctx,
            &mut grouped_deferred,
        )
        .await
        .unwrap();
        assert!(
            matches!(
                grouped_out.probe.payloads.first(),
                Some(ShardHitPayload::Deferred { .. })
            ),
            "expected deferred payload in grouped engine probe"
        );
        assert_eq!(grouped_out.stats.groups_planned, 3);
        assert_eq!(grouped_out.stats.groups_executed, 3);
        assert!(
            grouped_out.stats.deferred_contexts_pruned_early > 0,
            "losing group deferred contexts must be pruned early before root materialization"
        );
        let (grouped_hits, grouped_docs) = materialize_merged_winners(
            &engine,
            grouped_out.probe.payloads,
            &mut grouped_deferred,
            true,
            deadline,
        )
        .await
        .unwrap();

        assert_eq!(flat_hits.len(), top_k);
        assert_eq!(grouped_hits.len(), top_k);
        for (g, f) in grouped_hits.iter().zip(flat_hits.iter()) {
            assert_eq!(g.key, f.key);
            assert_eq!(g.distance.to_bits(), f.distance.to_bits());
            assert_eq!(
                grouped_docs.get(&g.key).map(|d| &d.document.metadata),
                flat_docs.get(&f.key).map(|d| &d.document.metadata),
            );
        }
        assert_eq!(grouped_docs.len(), top_k);
    }

    fn parse_stage_event_count(rendered: &str, event: &str) -> u64 {
        let needle = format!("stage=\"{event}\"");
        for line in rendered.lines() {
            if line.starts_with("s3search_sharded_stage_events_total{")
                && line.contains(&needle)
                && let Some(val) = line.split_whitespace().last()
            {
                return val.parse::<f64>().unwrap_or(0.0) as u64;
            }
        }
        0
    }

    fn wave_event_counts(engine: &Engine) -> (u64, u64) {
        let rendered = engine
            .metrics()
            .render_prometheus_text()
            .unwrap_or_default();
        (
            parse_stage_event_count(&rendered, "coordinated_wave"),
            parse_stage_event_count(&rendered, "uncoordinated_scatter"),
        )
    }

    #[tokio::test]
    async fn flat_vs_grouped_reversed_route_ordering_duplicate_key_metadata_parity() {
        let build_shards = || -> Vec<Vec<ShardHitPayload>> {
            (0..6usize)
                .map(|s| {
                    let doc = VersionedDocument {
                        document: Document {
                            key: "dup-key".into(),
                            vector: vec![0.25],
                            text: None,
                            metadata: BTreeMap::from([
                                ("version".into(), serde_json::json!(format!("v{s}"))),
                                ("shard".into(), serde_json::json!(s)),
                            ]),
                        },
                        sequence: (s + 1) as u64,
                    };
                    vec![ShardHitPayload::Materialized {
                        hit: SearchHit {
                            key: "dup-key".into(),
                            distance: 0.25,
                            sequence: (s + 1) as u64,
                        },
                        shard_id: IndexId {
                            tenant: "t".into(),
                            index: format!("s{s}"),
                        },
                        doc: Some(Arc::new(doc)),
                    }]
                })
                .collect()
        };
        // Reverse route ordering so shard 5 enters group 0 and shard 0 enters the last group.
        let reversed_hints: Vec<GroupTargetHint> = (0..6usize)
            .map(|pos| GroupTargetHint {
                position: pos,
                route_distance: (6 - pos) as f64,
                exact_lower_bound: None,
                eligible: true,
            })
            .collect();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        let hedge_flat = AtomicUsize::new(0);
        let hedge_grouped = AtomicUsize::new(0);
        let flat_ctx = ShardedExecutionContext::flat(3, false, deadline, &hedge_flat, None);
        let grouped_ctx = ShardedExecutionContext {
            mode: ShardedExecutionMode::Grouped { group_size: 2 },
            top_k: 3,
            has_facets: false,
            is_hybrid_pre_fusion: false,
            scores_globally_comparable: true,
            tie_dedup_safe: true,
            deadline,
            request_hedge_budget: &hedge_grouped,
            shared_cutoff: None,
        };
        let run_mock = |group: Vec<Vec<ShardHitPayload>>, gctx: GroupProbeContext<'_>| async move {
            let mut payloads = Vec::new();
            let mut payload_ordinals = Vec::new();
            let probed_shards = group.len();
            for (i, entries) in group.into_iter().enumerate() {
                let orig_ordinal = gctx.member_orig_ordinals[i];
                for (local_ordinal, p) in entries.into_iter().enumerate() {
                    payloads.push(p);
                    payload_ordinals.push(PayloadOrdinal {
                        orig_ordinal,
                        local_ordinal,
                    });
                }
            }
            let count = payloads.len();
            Ok(GroupProbeOutput {
                outcome: VectorProbeOutcome {
                    payloads,
                    payload_ordinals,
                    scanned: count as u64,
                    effective_raw_hits: count,
                    probed_shards,
                },
                deferred_contexts: Vec::new(),
            })
        };

        let mut flat_deferred = Vec::new();
        let flat = execute_target_plan(
            build_shards(),
            None,
            &flat_ctx,
            &mut flat_deferred,
            run_mock,
        )
        .await
        .unwrap();
        let mut grouped_deferred = Vec::new();
        let grouped = execute_target_plan(
            build_shards(),
            Some(&reversed_hints),
            &grouped_ctx,
            &mut grouped_deferred,
            run_mock,
        )
        .await
        .unwrap();

        assert_eq!(grouped.stats.groups_planned, 3);
        assert_eq!(grouped.stats.groups_executed, 3);
        assert_eq!(flat.probe.payloads.len(), 1);
        assert_eq!(grouped.probe.payloads.len(), 1);
        let extract = |p: &ShardHitPayload| match p {
            ShardHitPayload::Materialized { hit, shard_id, doc } => (
                hit.key.clone(),
                hit.distance.to_bits(),
                shard_id.index.clone(),
                doc.as_ref().map(|d| d.document.metadata.clone()),
            ),
            _ => panic!("expected materialized payload"),
        };
        assert_eq!(
            extract(&grouped.probe.payloads[0]),
            extract(&flat.probe.payloads[0]),
            "reversed route ordering must preserve original Flat winner and metadata"
        );
        assert_eq!(extract(&grouped.probe.payloads[0]).2, "s0");

        // Also cover the single-group fallback path where ShardGroupPlan reorders eligible targets.
        let subset_hints: Vec<GroupTargetHint> = (0..6usize)
            .map(|pos| GroupTargetHint {
                position: pos,
                route_distance: (6 - pos) as f64,
                exact_lower_bound: None,
                eligible: pos >= 2,
            })
            .collect();
        let single_ctx = ShardedExecutionContext {
            mode: ShardedExecutionMode::Grouped { group_size: 5 },
            top_k: 3,
            has_facets: false,
            is_hybrid_pre_fusion: false,
            scores_globally_comparable: true,
            tie_dedup_safe: true,
            deadline,
            request_hedge_budget: &hedge_grouped,
            shared_cutoff: None,
        };
        let mut single_deferred = Vec::new();
        let single = execute_target_plan(
            build_shards(),
            Some(&subset_hints),
            &single_ctx,
            &mut single_deferred,
            run_mock,
        )
        .await
        .unwrap();
        assert_eq!(
            single.stats.fallback_reason,
            Some(GroupExecutionFallback::FitsSingleGroup)
        );
        assert_eq!(extract(&single.probe.payloads[0]).2, "s2");
    }

    async fn build_compact_sharded_engine(
        tenant: &str,
        shard_count: usize,
        compact_rerank: usize,
        docs_per_shard: impl Fn(usize, usize) -> (String, Vec<f32>, BTreeMap<String, serde_json::Value>),
    ) -> (
        Arc<Engine>,
        Principal,
        crate::catalog::IndexRecord,
        Vec<IndexId>,
        Vec<(IndexId, Snapshot)>,
    ) {
        let metadata = Arc::new(MemoryMetadata::default());
        let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        let hier_opts = s3v_index::HierarchicalTrainingOptions {
            target_posting_bytes: 256 * 1024,
            l0_clusters: 1,
            l1_per_l0: 1,
            samples_per_centroid: 16,
            colocated_max_bytes: None,
            seed: 17,
            ..Default::default()
        };
        let engine = Arc::new(
            Engine::with_limits(
                metadata.clone(),
                blobs.clone(),
                EngineLimits {
                    operations: 16,
                    cpu_tasks: 8,
                    background_operations: 2,
                },
            )
            .unwrap()
            .with_vector_only_checkpoints(true)
            .with_checkpoint_cache_policy(64 * 1024 * 1024, false)
            .with_hierarchical_ivf(hier_opts)
            .unwrap()
            .with_centroid_probes(4)
            .with_rabitq_compact_candidates(Some(compact_rerank), true)
            .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16))
            .with_global_approx_cutoff_enabled(true),
        );
        let catalog = MemoryCatalog::new(metadata.clone());
        let principal = crate::engine::Principal::local(tenant.into()).unwrap();
        catalog
            .create_bucket(principal.tenant(), "bucket")
            .await
            .unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 64,
            metric: Metric::Euclidean,
        };
        let record = catalog
            .create_sharded_index(
                principal.tenant(),
                "bucket",
                "idx",
                &schema,
                Vec::new(),
                shard_count,
            )
            .await
            .unwrap();
        let shards = record.effective_shards().to_vec();
        let total_docs = s3v_index::MIN_RECORDS.max(256);
        for (s, shard_id) in shards.iter().enumerate() {
            let writer = engine
                .claim_writer(&principal, shard_id, "w-exec")
                .await
                .unwrap();
            for start in (0..total_docs).step_by(32) {
                let mutations: Vec<Mutation> = (start..(start + 32).min(total_docs))
                    .map(|row| {
                        let (key, vector, metadata) = docs_per_shard(s, row);
                        Mutation::Upsert {
                            document: Document {
                                key,
                                vector,
                                text: None,
                                metadata,
                            },
                        }
                    })
                    .collect();
                engine
                    .apply(
                        &principal,
                        shard_id,
                        &writer,
                        &format!("b-{s}-{start}"),
                        mutations,
                    )
                    .await
                    .unwrap();
            }
            engine
                .checkpoint(&principal, shard_id, &writer, 0)
                .await
                .unwrap();
        }
        let (selected, _) = crate::api::sharded::snapshots::select_sharded_query_snapshots_for(
            &engine,
            &principal,
            &record,
            ReadConsistency::Strong,
            None,
        )
        .await
        .unwrap();
        let snapshots: Vec<(IndexId, Snapshot)> = selected
            .into_iter()
            .map(|(idx, cut)| (shards[idx].clone(), cut))
            .collect();
        (engine, principal, record, shards, snapshots)
    }

    #[tokio::test]
    async fn deferred_winner_reversed_route_duplicate_key_metadata_parity_real_engine() {
        let shard_count = 6usize;
        let (engine, _principal, _record, _shards, snapshots) =
            build_compact_sharded_engine("t-grouped-dup-ord", shard_count, 64, |s, row| {
                let mut vector = vec![0.0_f32; 64];
                let key = if row == 0 {
                    vector[0] = 0.05;
                    "shared-dup".to_string()
                } else {
                    vector[0] = (row + 1) as f32 + (s as f32 * 0.01);
                    format!("s{s}-doc-{row:04}")
                };
                vector[1] = (row % 5) as f32;
                let metadata = BTreeMap::from([
                    ("shard".into(), serde_json::json!(s)),
                    ("version".into(), serde_json::json!(format!("v{s}"))),
                    ("pad".into(), serde_json::json!("x".repeat(320))),
                ]);
                (key, vector, metadata)
            })
            .await;

        let reversed_hints: Vec<GroupTargetHint> = (0..shard_count)
            .map(|pos| GroupTargetHint {
                position: pos,
                route_distance: (shard_count - pos) as f64,
                exact_lower_bound: None,
                eligible: true,
            })
            .collect();
        let query = vec![0.0_f32; 64];
        let top_k = 3usize;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
        let hedge_flat = AtomicUsize::new(0);
        let hedge_grouped = AtomicUsize::new(0);
        let flat_ctx = ShardedExecutionContext::flat(top_k, false, deadline, &hedge_flat, None);
        let grouped_ctx = ShardedExecutionContext {
            mode: ShardedExecutionMode::Grouped { group_size: 2 },
            top_k,
            has_facets: false,
            is_hybrid_pre_fusion: false,
            scores_globally_comparable: true,
            tie_dedup_safe: true,
            deadline,
            request_hedge_budget: &hedge_grouped,
            shared_cutoff: None,
        };

        let mut flat_deferred = Vec::new();
        let flat_out = execute_vector_snapshot_probe(
            &engine,
            snapshots.clone(),
            None,
            &query,
            top_k,
            None,
            ReadConsistency::Strong,
            None,
            &flat_ctx,
            &mut flat_deferred,
        )
        .await
        .unwrap();
        assert!(matches!(
            flat_out.probe.payloads.first(),
            Some(ShardHitPayload::Deferred { .. })
        ));
        let (flat_hits, flat_docs) = materialize_merged_winners(
            &engine,
            flat_out.probe.payloads,
            &mut flat_deferred,
            true,
            deadline,
        )
        .await
        .unwrap();

        let mut grouped_deferred = Vec::new();
        let grouped_out = execute_vector_snapshot_probe(
            &engine,
            snapshots,
            Some(&reversed_hints),
            &query,
            top_k,
            None,
            ReadConsistency::Strong,
            None,
            &grouped_ctx,
            &mut grouped_deferred,
        )
        .await
        .unwrap();
        assert!(matches!(
            grouped_out.probe.payloads.first(),
            Some(ShardHitPayload::Deferred { .. })
        ));
        assert_eq!(grouped_out.stats.groups_planned, 3);
        assert_eq!(grouped_out.stats.groups_executed, 3);
        assert!(grouped_out.stats.deferred_contexts_pruned_early > 0);
        let (grouped_hits, grouped_docs) = materialize_merged_winners(
            &engine,
            grouped_out.probe.payloads,
            &mut grouped_deferred,
            true,
            deadline,
        )
        .await
        .unwrap();

        assert_eq!(flat_hits[0].key, "shared-dup");
        assert_eq!(grouped_hits.len(), flat_hits.len());
        for (g, f) in grouped_hits.iter().zip(flat_hits.iter()) {
            assert_eq!(g.key, f.key);
            assert_eq!(g.distance.to_bits(), f.distance.to_bits());
            assert_eq!(
                grouped_docs.get(&g.key).map(|d| &d.document.metadata),
                flat_docs.get(&f.key).map(|d| &d.document.metadata),
                "metadata must match Flat winner even when route ordering is reversed"
            );
        }
        assert_eq!(
            grouped_docs
                .get("shared-dup")
                .and_then(|d| d.document.metadata.get("version")),
            Some(&serde_json::json!("v0")),
            "shard 0 must win equal-distance duplicate-key tie over shard 5"
        );
    }

    #[tokio::test]
    async fn request_wide_rerank_plan_and_budget_parity_real_engine() {
        let shard_count = 8usize;
        let compact_rerank = 32usize;
        let top_k = 3usize;
        let (engine, principal, _record, shards, snapshots) = build_compact_sharded_engine(
            "t-grouped-budget",
            shard_count,
            compact_rerank,
            |s, row| {
                let mut vector = vec![0.0_f32; 64];
                // Near shards (0, 1) cluster tightly around the origin; farther shards
                // sit significantly farther away so a shared GlobalApproxCutoff prunes them.
                vector[0] = (s as f32) * 0.5 + (row as f32) * 0.01 + 0.05;
                vector[1] = (row % 7) as f32 * 0.02;
                let metadata = BTreeMap::from([
                    ("shard".into(), serde_json::json!(s)),
                    ("row".into(), serde_json::json!(row)),
                ]);
                (format!("s{s}-doc-{row:04}"), vector, metadata)
            },
        )
        .await;

        // Verify SharedRerankPlan uses total request target count rather than local group size.
        let plan_full_unfiltered =
            SharedRerankPlan::for_request(&engine, 8, top_k, false, None, false);
        let plan_local_two = SharedRerankPlan::for_request(&engine, 2, top_k, false, None, false);
        assert!(plan_full_unfiltered.is_coordinated());
        assert_eq!(plan_full_unfiltered.global_rerank_budget(), Some(64));
        assert_eq!(plan_full_unfiltered.per_shard_rerank(), Some(32));
        assert!(plan_full_unfiltered.shared_cutoff().is_some());
        assert!(
            !plan_local_two.is_coordinated(),
            "local group len 2 would mistakenly drop to uncoordinated path"
        );
        assert_eq!(plan_local_two.per_shard_rerank(), None);

        let plan_full_filtered =
            SharedRerankPlan::for_request(&engine, 8, top_k, true, None, false);
        let plan_local_four_filtered =
            SharedRerankPlan::for_request(&engine, 4, top_k, true, None, false);
        // configured_rerank = Some(32), top_k = 3 -> (32 * 2 / target_len).max(3 * 2)
        assert_eq!(plan_full_filtered.per_shard_rerank(), Some(8));
        assert_eq!(plan_local_four_filtered.per_shard_rerank(), Some(16));

        let query = vec![0.0_f32; 64];
        let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
        let hedge_flat = AtomicUsize::new(0);
        let hedge_g2 = AtomicUsize::new(0);
        let hedge_g4 = AtomicUsize::new(0);
        let hedge_live = AtomicUsize::new(0);

        // 1. Flat baseline (8 shards).
        let (coord0, uncoord0) = wave_event_counts(&engine);
        let flat_collector = Arc::new(s3v_query::snapshot::QueryExplainCollector::new());
        let mut flat_deferred = Vec::new();
        let flat_out = s3v_query::snapshot::explain::scope(Arc::clone(&flat_collector), async {
            let flat_ctx = ShardedExecutionContext::flat(top_k, false, deadline, &hedge_flat, None);
            execute_vector_snapshot_probe(
                &engine,
                snapshots.clone(),
                None,
                &query,
                top_k,
                None,
                ReadConsistency::Strong,
                None,
                &flat_ctx,
                &mut flat_deferred,
            )
            .await
        })
        .await
        .unwrap();
        let (coord1, uncoord1) = wave_event_counts(&engine);
        let flat_reranked = flat_collector.finish().observed.reranked_rows;
        assert!(coord1 > coord0, "flat 8-shard query must coordinate");
        assert_eq!(
            uncoord1, uncoord0,
            "flat 8-shard query must not scatter uncoordinated"
        );
        let (flat_hits, flat_docs) = materialize_merged_winners(
            &engine,
            flat_out.probe.payloads,
            &mut flat_deferred,
            true,
            deadline,
        )
        .await
        .unwrap();

        // 2. Grouped with group_size = 2 (4 groups of 2, near-to-far).
        let near_to_far_hints: Vec<GroupTargetHint> = (0..shard_count)
            .map(|pos| GroupTargetHint {
                position: pos,
                route_distance: pos as f64,
                exact_lower_bound: None,
                eligible: true,
            })
            .collect();
        let g2_collector = Arc::new(s3v_query::snapshot::QueryExplainCollector::new());
        let mut g2_deferred = Vec::new();
        let g2_out = s3v_query::snapshot::explain::scope(Arc::clone(&g2_collector), async {
            let g2_ctx = ShardedExecutionContext {
                mode: ShardedExecutionMode::Grouped { group_size: 2 },
                top_k,
                has_facets: false,
                is_hybrid_pre_fusion: false,
                scores_globally_comparable: true,
                tie_dedup_safe: true,
                deadline,
                request_hedge_budget: &hedge_g2,
                shared_cutoff: None,
            };
            execute_vector_snapshot_probe(
                &engine,
                snapshots.clone(),
                Some(&near_to_far_hints),
                &query,
                top_k,
                None,
                ReadConsistency::Strong,
                None,
                &g2_ctx,
                &mut g2_deferred,
            )
            .await
        })
        .await
        .unwrap();
        let (coord2, uncoord2) = wave_event_counts(&engine);
        let g2_reranked = g2_collector.finish().observed.reranked_rows;
        assert_eq!(g2_out.stats.groups_planned, 4);
        assert_eq!(g2_out.stats.groups_executed, 4);
        assert_eq!(
            coord2 - coord1,
            4,
            "every group of 2 in an 8-shard request must run coordinated"
        );
        assert_eq!(
            uncoord2, uncoord1,
            "grouped 8/2 must never fall back to uncoordinated scatter"
        );
        assert!(
            g2_reranked < (shard_count * compact_rerank) as u64,
            "shared request-wide cutoff must prevent uncoordinated rerank multiplication (flat={flat_reranked}, g2={g2_reranked})"
        );
        let (g2_hits, g2_docs) = materialize_merged_winners(
            &engine,
            g2_out.probe.payloads,
            &mut g2_deferred,
            true,
            deadline,
        )
        .await
        .unwrap();

        // 3. Grouped with group_size = 4 (2 groups of 4, near-to-far).
        let g4_collector = Arc::new(s3v_query::snapshot::QueryExplainCollector::new());
        let mut g4_deferred = Vec::new();
        let g4_out = s3v_query::snapshot::explain::scope(Arc::clone(&g4_collector), async {
            let g4_ctx = ShardedExecutionContext {
                mode: ShardedExecutionMode::Grouped { group_size: 4 },
                top_k,
                has_facets: false,
                is_hybrid_pre_fusion: false,
                scores_globally_comparable: true,
                tie_dedup_safe: true,
                deadline,
                request_hedge_budget: &hedge_g4,
                shared_cutoff: None,
            };
            execute_vector_snapshot_probe(
                &engine,
                snapshots,
                Some(&near_to_far_hints),
                &query,
                top_k,
                None,
                ReadConsistency::Strong,
                None,
                &g4_ctx,
                &mut g4_deferred,
            )
            .await
        })
        .await
        .unwrap();
        let (coord3, uncoord3) = wave_event_counts(&engine);
        let g4_reranked = g4_collector.finish().observed.reranked_rows;
        assert_eq!(g4_out.stats.groups_planned, 2);
        assert_eq!(g4_out.stats.groups_executed, 2);
        assert_eq!(coord3 - coord2, 2);
        assert_eq!(uncoord3, uncoord2);
        assert!(
            g4_reranked < (shard_count * compact_rerank) as u64,
            "shared request-wide cutoff must prevent per-group budget multiplication (flat={flat_reranked}, g4={g4_reranked})"
        );
        let (g4_hits, g4_docs) = materialize_merged_winners(
            &engine,
            g4_out.probe.payloads,
            &mut g4_deferred,
            true,
            deadline,
        )
        .await
        .unwrap();

        // 4. Live-shard entry point with group_size = 2 (4 groups of 2).
        let mut live_deferred = Vec::new();
        let mut live_stage = VectorReadStage::default();
        let live_ctx = ShardedExecutionContext {
            mode: ShardedExecutionMode::Grouped { group_size: 2 },
            top_k,
            has_facets: false,
            is_hybrid_pre_fusion: false,
            scores_globally_comparable: true,
            tie_dedup_safe: true,
            deadline,
            request_hedge_budget: &hedge_live,
            shared_cutoff: None,
        };
        let live_out = execute_vector_shard_probe(
            &engine,
            &principal,
            &shards,
            (0..shard_count).collect(),
            Some(&near_to_far_hints),
            &query,
            top_k,
            None,
            None,
            &live_ctx,
            &mut live_deferred,
            &mut live_stage,
        )
        .await
        .unwrap();
        let (coord4, uncoord4) = wave_event_counts(&engine);
        assert_eq!(coord4 - coord3, 4);
        assert_eq!(uncoord4, uncoord3);
        let (live_hits, live_docs) = materialize_merged_winners(
            &engine,
            live_out.probe.payloads,
            &mut live_deferred,
            true,
            deadline,
        )
        .await
        .unwrap();

        for (label, hits, docs) in [
            ("grouped_2", &g2_hits, &g2_docs),
            ("grouped_4", &g4_hits, &g4_docs),
            ("live_grouped_2", &live_hits, &live_docs),
        ] {
            assert_eq!(hits.len(), flat_hits.len(), "{label} hit count mismatch");
            for (g, f) in hits.iter().zip(flat_hits.iter()) {
                assert_eq!(g.key, f.key, "{label} key mismatch");
                assert_eq!(
                    g.distance.to_bits(),
                    f.distance.to_bits(),
                    "{label} distance mismatch"
                );
                assert_eq!(
                    docs.get(&g.key).map(|d| &d.document.metadata),
                    flat_docs.get(&f.key).map(|d| &d.document.metadata),
                    "{label} metadata mismatch"
                );
            }
        }
    }
}
