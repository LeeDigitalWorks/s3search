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
        GroupExecutionFallback, GroupTargetHint, GroupedEligibilityInput, RerankBudgetPlan,
        ShardGroupPlan, can_prune_group_exact, resolve_grouped_execution,
    },
    probing::{
        PayloadOrdinal, ShardDeferredContext, VectorProbeOutcome,
        filter_non_empty_snapshot_targets, merge_sharded_hit_payloads_with_ordinals,
        probe_vector_shards_with_ordinals, probe_vector_snapshots_prefiltered,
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
#[allow(clippy::too_many_arguments)]
pub(super) async fn execute_target_plan<'a, T, F, Fut>(
    targets: Vec<T>,
    hints: Option<&[GroupTargetHint]>,
    uses_coordinated_rerank: bool,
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
                uses_coordinated_rerank,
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
    let original_len = targets.len();
    if tokio::time::Instant::now() >= ctx.deadline {
        return Err(deadline_exceeded());
    }
    let (surviving_ordinals, surviving_targets, surviving_hints) = if filter.is_some() {
        let (ords, filtered_targets) =
            filter_non_empty_snapshot_targets(engine, targets, None, filter, ctx.deadline)?;
        if filtered_targets.is_empty() {
            if tokio::time::Instant::now() >= ctx.deadline {
                return Err(deadline_exceeded());
            }
            return Ok(ShardedExecutionOutcome {
                probe: VectorProbeOutcome::default(),
                stats: ShardedExecutionStats {
                    requested_mode: ctx.mode,
                    effective_mode: ShardedExecutionMode::Flat,
                    fallback_reason: None,
                    ..ShardedExecutionStats::default()
                },
            });
        }
        let aligned_hints =
            hints
                .filter(|provided| provided.len() == original_len)
                .map(|provided| {
                    ords.iter()
                        .enumerate()
                        .map(|(new_pos, &orig_ord)| GroupTargetHint {
                            position: new_pos,
                            ..provided[orig_ord]
                        })
                        .collect::<Vec<_>>()
                });
        (Some(ords), filtered_targets, aligned_hints)
    } else {
        (None, targets, None)
    };
    let effective_hints = if filter.is_some() {
        surviving_hints.as_deref()
    } else {
        hints
    };
    let surviving_len = surviving_targets.len();
    let uses_coordinated_rerank = RerankBudgetPlan::should_coordinate(
        surviving_len,
        filter.is_some(),
        ctx.shared_cutoff.is_some(),
    );
    let surviving_ordinals_ref = surviving_ordinals.as_deref();
    execute_target_plan(
        surviving_targets,
        effective_hints,
        uses_coordinated_rerank,
        ctx,
        deferred_contexts,
        |group_targets, group_ctx| async move {
            let mut local_deferred = Vec::new();
            let mapped_ordinals: Vec<usize> = match surviving_ordinals_ref {
                Some(ords) => group_ctx
                    .member_orig_ordinals
                    .iter()
                    .map(|&idx| ords[idx])
                    .collect(),
                None => group_ctx.member_orig_ordinals,
            };
            let outcome = probe_vector_snapshots_prefiltered(
                engine,
                group_targets,
                &mapped_ordinals,
                vector,
                top_k,
                filter,
                consistency,
                group_ctx.deadline,
                owner_map,
                &mut local_deferred,
                group_ctx.request_hedge_budget,
                group_ctx.shared_cutoff,
            )
            .boxed()
            .await?;
            Ok(GroupProbeOutput {
                outcome,
                deferred_contexts: local_deferred,
            })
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
    let uses_coordinated_rerank = RerankBudgetPlan::should_coordinate(
        indices.len(),
        filter.is_some(),
        ctx.shared_cutoff.is_some(),
    );
    let last_stage = std::sync::Mutex::new(std::mem::take(stage));
    let result = execute_target_plan(
        indices,
        hints,
        uses_coordinated_rerank,
        ctx,
        deferred_contexts,
        |group_indices, group_ctx| {
            let last_stage = &last_stage;
            async move {
                let mut local_deferred = Vec::new();
                let mut local_stage = VectorReadStage::default();
                let outcome = probe_vector_shards_with_ordinals(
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
            false,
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
            false,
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
            uses_coordinated_rerank: bool,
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
                uses_coordinated_rerank: false,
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
                uses_coordinated_rerank: false,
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
                uses_coordinated_rerank: false,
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
                uses_coordinated_rerank: false,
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
                uses_coordinated_rerank: false,
                expected_reason: GroupExecutionFallback::TieDedupUnsafe,
            },
            Case {
                name: "coordinated_global_rerank_fallback",
                targets: 8,
                group_size: 2,
                top_k: 4,
                has_facets: false,
                hybrid: false,
                comparable: true,
                tie_safe: true,
                uses_coordinated_rerank: true,
                expected_reason: GroupExecutionFallback::CoordinatedGlobalRerank,
            },
            Case {
                name: "coordinated_global_rerank_precedes_single_group",
                targets: 2,
                group_size: 2,
                top_k: 4,
                has_facets: false,
                hybrid: false,
                comparable: true,
                tie_safe: true,
                uses_coordinated_rerank: true,
                expected_reason: GroupExecutionFallback::CoordinatedGlobalRerank,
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
                uses_coordinated_rerank: false,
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
                uses_coordinated_rerank: false,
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
                uses_coordinated_rerank: false,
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
                uses_coordinated_rerank: false,
                expected_reason: GroupExecutionFallback::FitsSingleGroup,
            },
        ];

        for case in cases {
            let input = GroupedEligibilityInput {
                target_count: case.targets,
                group_size: case.group_size,
                top_k: case.top_k,
                has_facets: case.has_facets,
                is_hybrid_pre_fusion: case.hybrid,
                scores_globally_comparable: case.comparable,
                tie_dedup_safe: case.tie_safe,
                uses_coordinated_rerank: case.uses_coordinated_rerank,
            };
            assert_eq!(
                resolve_grouped_execution(input),
                Err(case.expected_reason),
                "case '{}' resolve_grouped_execution mismatch",
                case.name
            );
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
            let out = execute_target_plan(
                targets,
                None,
                case.uses_coordinated_rerank,
                &ctx,
                &mut deferred,
                |group, _| async move {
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
                },
            )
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
                false,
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
            false,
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
            false,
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
                false,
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
            false,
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
            false,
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
        assert_eq!(grouped_out.stats.effective_mode, ShardedExecutionMode::Flat);
        assert_eq!(
            grouped_out.stats.fallback_reason,
            Some(GroupExecutionFallback::CoordinatedGlobalRerank)
        );
        assert_eq!(grouped_out.stats.groups_planned, 1);
        assert_eq!(grouped_out.stats.groups_executed, 1);
        assert_eq!(
            grouped_out.stats.deferred_contexts_pruned_early,
            flat_out.stats.deferred_contexts_pruned_early,
        );
        assert!(
            grouped_deferred.iter().flatten().count() <= top_k,
            "only surviving winner deferred contexts must remain before materialization"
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
            false,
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
            false,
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
            false,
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
        global_approx_cutoff_enabled: bool,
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
            .with_global_approx_cutoff_enabled(global_approx_cutoff_enabled),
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
            build_compact_sharded_engine("t-grouped-dup-ord", shard_count, 64, true, |s, row| {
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
            snapshots.clone(),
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
        assert_eq!(grouped_out.stats.effective_mode, ShardedExecutionMode::Flat);
        assert_eq!(
            grouped_out.stats.fallback_reason,
            Some(GroupExecutionFallback::CoordinatedGlobalRerank)
        );
        assert_eq!(grouped_out.stats.groups_planned, 1);
        assert_eq!(grouped_out.stats.groups_executed, 1);
        assert_eq!(
            grouped_out.stats.deferred_contexts_pruned_early,
            flat_out.stats.deferred_contexts_pruned_early,
        );
        assert!(grouped_deferred.iter().flatten().count() <= top_k);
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

        // Also exercise multi-group reversed-route reduction over real Deferred payloads.
        let mut mg_deferred = Vec::new();
        let mg_out = execute_target_plan(
            snapshots,
            Some(&reversed_hints),
            false,
            &grouped_ctx,
            &mut mg_deferred,
            |group_targets, gctx| {
                let engine = Arc::clone(&engine);
                let query = query.clone();
                async move {
                    let mut local_deferred = Vec::new();
                    let outcome = crate::api::sharded::probing::probe_vector_snapshots_prefiltered(
                        &engine,
                        group_targets,
                        &gctx.member_orig_ordinals,
                        &query,
                        top_k,
                        None,
                        ReadConsistency::Strong,
                        gctx.deadline,
                        None,
                        &mut local_deferred,
                        gctx.request_hedge_budget,
                        gctx.shared_cutoff,
                    )
                    .await?;
                    Ok(GroupProbeOutput {
                        outcome,
                        deferred_contexts: local_deferred,
                    })
                }
            },
        )
        .await
        .unwrap();
        assert_eq!(
            mg_out.stats.effective_mode,
            ShardedExecutionMode::Grouped { group_size: 2 }
        );
        assert_eq!(mg_out.stats.groups_planned, 3);
        assert_eq!(mg_out.stats.groups_executed, 3);
        assert!(mg_out.stats.deferred_contexts_pruned_early > 0);
        let (mg_hits, mg_docs) = materialize_merged_winners(
            &engine,
            mg_out.probe.payloads,
            &mut mg_deferred,
            true,
            deadline,
        )
        .await
        .unwrap();
        assert_eq!(mg_hits.len(), flat_hits.len());
        for (g, f) in mg_hits.iter().zip(flat_hits.iter()) {
            assert_eq!(g.key, f.key);
            assert_eq!(g.distance.to_bits(), f.distance.to_bits());
            assert_eq!(
                mg_docs.get(&g.key).map(|d| &d.document.metadata),
                flat_docs.get(&f.key).map(|d| &d.document.metadata),
            );
        }
        assert_eq!(
            mg_docs
                .get("shared-dup")
                .and_then(|d| d.document.metadata.get("version")),
            Some(&serde_json::json!("v0"))
        );
    }

    #[tokio::test]
    async fn request_wide_rerank_plan_and_budget_parity_real_engine() {
        let shard_count = 8usize;
        let compact_rerank = 32usize;
        let top_k = 3usize;
        let doc_fn = |s: usize, row: usize| {
            let mut vector = vec![0.0_f32; 64];
            vector[0] = (s as f32) * 0.5 + (row as f32) * 0.01 + 0.05;
            vector[1] = (row % 7) as f32 * 0.02;
            let metadata = BTreeMap::from([
                ("shard".into(), serde_json::json!(s)),
                ("row".into(), serde_json::json!(row)),
            ]);
            (format!("s{s}-doc-{row:04}"), vector, metadata)
        };
        let (engine, principal, _record, shards, snapshots) = build_compact_sharded_engine(
            "t-grouped-budget",
            shard_count,
            compact_rerank,
            true,
            doc_fn,
        )
        .await;

        assert_eq!(
            resolve_grouped_execution(GroupedEligibilityInput {
                target_count: 8,
                group_size: 2,
                top_k,
                has_facets: false,
                is_hybrid_pre_fusion: false,
                scores_globally_comparable: true,
                tie_dedup_safe: true,
                uses_coordinated_rerank: RerankBudgetPlan::should_coordinate(8, false, false),
            }),
            Err(GroupExecutionFallback::CoordinatedGlobalRerank)
        );
        assert_eq!(
            resolve_grouped_execution(GroupedEligibilityInput {
                target_count: 2,
                group_size: 2,
                top_k,
                has_facets: false,
                is_hybrid_pre_fusion: false,
                scores_globally_comparable: true,
                tie_dedup_safe: true,
                uses_coordinated_rerank: RerankBudgetPlan::should_coordinate(2, true, true),
            }),
            Err(GroupExecutionFallback::CoordinatedGlobalRerank)
        );
        assert_eq!(
            resolve_grouped_execution(GroupedEligibilityInput {
                target_count: 2,
                group_size: 2,
                top_k,
                has_facets: false,
                is_hybrid_pre_fusion: false,
                scores_globally_comparable: true,
                tie_dedup_safe: true,
                uses_coordinated_rerank: RerankBudgetPlan::should_coordinate(2, true, false),
            }),
            Err(GroupExecutionFallback::FitsSingleGroup)
        );

        let query = vec![0.0_f32; 64];
        let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
        let near_to_far_hints: Vec<GroupTargetHint> = (0..shard_count)
            .map(|pos| GroupTargetHint {
                position: pos,
                route_distance: pos as f64,
                exact_lower_bound: None,
                eligible: true,
            })
            .collect();
        let far_to_near_hints: Vec<GroupTargetHint> = (0..shard_count)
            .map(|pos| GroupTargetHint {
                position: pos,
                route_distance: (shard_count - pos) as f64,
                exact_lower_bound: None,
                eligible: true,
            })
            .collect();

        let assert_exact_parity =
            |label: &str,
             flat_hits: &[SearchHit],
             flat_docs: &BTreeMap<String, VersionedDocument>,
             cand_hits: &[SearchHit],
             cand_docs: &BTreeMap<String, VersionedDocument>| {
                assert_eq!(
                    cand_hits.len(),
                    flat_hits.len(),
                    "{label} hit count mismatch"
                );
                for (g, f) in cand_hits.iter().zip(flat_hits.iter()) {
                    assert_eq!(g.key, f.key, "{label} key mismatch");
                    assert_eq!(
                        g.distance.to_bits(),
                        f.distance.to_bits(),
                        "{label} distance mismatch"
                    );
                    assert_eq!(
                        cand_docs.get(&g.key).map(|d| &d.document.metadata),
                        flat_docs.get(&f.key).map(|d| &d.document.metadata),
                        "{label} metadata mismatch"
                    );
                }
            };

        // Baseline: Flat (8 shards, global_approx_cutoff_enabled = true).
        let (coord0, uncoord0) = wave_event_counts(&engine);
        let hedge_flat = AtomicUsize::new(0);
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
        let flat_coord_delta = coord1 - coord0;
        let flat_reranked = flat_collector.finish().observed.reranked_rows;
        assert!(flat_coord_delta > 0, "flat 8-shard query must coordinate");
        assert_eq!(uncoord1, uncoord0);
        let (flat_hits, flat_docs) = materialize_merged_winners(
            &engine,
            flat_out.probe.payloads,
            &mut flat_deferred,
            true,
            deadline,
        )
        .await
        .unwrap();

        // (a) Near-to-far (group_size = 2 and 4) and (b) Far-to-near reverse order.
        let mut prev_coord = coord1;
        let mut prev_uncoord = uncoord1;
        for (label, group_size, hints) in [
            ("near_to_far_g2", 2usize, &near_to_far_hints),
            ("near_to_far_g4", 4usize, &near_to_far_hints),
            ("far_to_near_g2", 2usize, &far_to_near_hints),
        ] {
            let hedge = AtomicUsize::new(0);
            let collector = Arc::new(s3v_query::snapshot::QueryExplainCollector::new());
            let mut deferred = Vec::new();
            let out = s3v_query::snapshot::explain::scope(Arc::clone(&collector), async {
                let ctx = ShardedExecutionContext {
                    mode: ShardedExecutionMode::Grouped { group_size },
                    top_k,
                    has_facets: false,
                    is_hybrid_pre_fusion: false,
                    scores_globally_comparable: true,
                    tie_dedup_safe: true,
                    deadline,
                    request_hedge_budget: &hedge,
                    shared_cutoff: None,
                };
                execute_vector_snapshot_probe(
                    &engine,
                    snapshots.clone(),
                    Some(hints),
                    &query,
                    top_k,
                    None,
                    ReadConsistency::Strong,
                    None,
                    &ctx,
                    &mut deferred,
                )
                .await
            })
            .await
            .unwrap();
            let (c_now, u_now) = wave_event_counts(&engine);
            let reranked = collector.finish().observed.reranked_rows;
            assert_eq!(
                out.stats.effective_mode,
                ShardedExecutionMode::Flat,
                "{label}"
            );
            assert_eq!(
                out.stats.fallback_reason,
                Some(GroupExecutionFallback::CoordinatedGlobalRerank),
                "{label}"
            );
            assert_eq!(out.stats.groups_planned, 1, "{label}");
            assert_eq!(out.stats.groups_executed, 1, "{label}");
            assert_eq!(c_now - prev_coord, flat_coord_delta, "{label}");
            assert_eq!(u_now, prev_uncoord, "{label}");
            assert_eq!(
                reranked, flat_reranked,
                "{label} must match Flat reranked_rows exactly"
            );
            prev_coord = c_now;
            prev_uncoord = u_now;
            let (hits, docs) = materialize_merged_winners(
                &engine,
                out.probe.payloads,
                &mut deferred,
                true,
                deadline,
            )
            .await
            .unwrap();
            assert_exact_parity(label, &flat_hits, &flat_docs, &hits, &docs);
        }

        // Live-shard entry point also falls back cleanly with CoordinatedGlobalRerank.
        let hedge_live = AtomicUsize::new(0);
        let live_collector = Arc::new(s3v_query::snapshot::QueryExplainCollector::new());
        let mut live_deferred = Vec::new();
        let mut live_stage = VectorReadStage::default();
        let live_out = s3v_query::snapshot::explain::scope(Arc::clone(&live_collector), async {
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
            execute_vector_shard_probe(
                &engine,
                &principal,
                &shards,
                (0..shard_count).collect(),
                Some(&far_to_near_hints),
                &query,
                top_k,
                None,
                None,
                &live_ctx,
                &mut live_deferred,
                &mut live_stage,
            )
            .await
        })
        .await
        .unwrap();
        let (c_live, u_live) = wave_event_counts(&engine);
        let live_reranked = live_collector.finish().observed.reranked_rows;
        assert_eq!(live_out.stats.effective_mode, ShardedExecutionMode::Flat);
        assert_eq!(
            live_out.stats.fallback_reason,
            Some(GroupExecutionFallback::CoordinatedGlobalRerank)
        );
        assert_eq!(live_out.stats.groups_planned, 1);
        assert_eq!(live_out.stats.groups_executed, 1);
        assert_eq!(c_live - prev_coord, flat_coord_delta);
        assert_eq!(u_live, prev_uncoord);
        assert_eq!(live_reranked, flat_reranked);
        let (live_hits, live_docs) = materialize_merged_winners(
            &engine,
            live_out.probe.payloads,
            &mut live_deferred,
            true,
            deadline,
        )
        .await
        .unwrap();
        assert_exact_parity(
            "live_far_to_near_g2",
            &flat_hits,
            &flat_docs,
            &live_hits,
            &live_docs,
        );

        // (c) global_approx_cutoff_enabled = false: exact Flat parity across both orders.
        let (no_cut_engine, _p2, _r2, _s2, no_cut_snapshots) = build_compact_sharded_engine(
            "t-grouped-budget-nocut",
            shard_count,
            compact_rerank,
            false,
            doc_fn,
        )
        .await;
        let (nc0, nu0) = wave_event_counts(&no_cut_engine);
        let hedge_nc_flat = AtomicUsize::new(0);
        let nc_flat_collector = Arc::new(s3v_query::snapshot::QueryExplainCollector::new());
        let mut nc_flat_deferred = Vec::new();
        let nc_flat_out =
            s3v_query::snapshot::explain::scope(Arc::clone(&nc_flat_collector), async {
                let ctx =
                    ShardedExecutionContext::flat(top_k, false, deadline, &hedge_nc_flat, None);
                execute_vector_snapshot_probe(
                    &no_cut_engine,
                    no_cut_snapshots.clone(),
                    None,
                    &query,
                    top_k,
                    None,
                    ReadConsistency::Strong,
                    None,
                    &ctx,
                    &mut nc_flat_deferred,
                )
                .await
            })
            .await
            .unwrap();
        let (nc1, nu1) = wave_event_counts(&no_cut_engine);
        let nc_flat_coord_delta = nc1 - nc0;
        let nc_flat_reranked = nc_flat_collector.finish().observed.reranked_rows;
        assert!(nc_flat_coord_delta > 0);
        assert_eq!(nu1, nu0);
        let (nc_flat_hits, nc_flat_docs) = materialize_merged_winners(
            &no_cut_engine,
            nc_flat_out.probe.payloads,
            &mut nc_flat_deferred,
            true,
            deadline,
        )
        .await
        .unwrap();
        let mut nc_prev_coord = nc1;
        let mut nc_prev_uncoord = nu1;
        for (label, hints) in [
            ("nocut_near_to_far_g2", &near_to_far_hints),
            ("nocut_far_to_near_g2", &far_to_near_hints),
        ] {
            let hedge = AtomicUsize::new(0);
            let collector = Arc::new(s3v_query::snapshot::QueryExplainCollector::new());
            let mut deferred = Vec::new();
            let out = s3v_query::snapshot::explain::scope(Arc::clone(&collector), async {
                let ctx = ShardedExecutionContext {
                    mode: ShardedExecutionMode::Grouped { group_size: 2 },
                    top_k,
                    has_facets: false,
                    is_hybrid_pre_fusion: false,
                    scores_globally_comparable: true,
                    tie_dedup_safe: true,
                    deadline,
                    request_hedge_budget: &hedge,
                    shared_cutoff: None,
                };
                execute_vector_snapshot_probe(
                    &no_cut_engine,
                    no_cut_snapshots.clone(),
                    Some(hints),
                    &query,
                    top_k,
                    None,
                    ReadConsistency::Strong,
                    None,
                    &ctx,
                    &mut deferred,
                )
                .await
            })
            .await
            .unwrap();
            let (c_now, u_now) = wave_event_counts(&no_cut_engine);
            let reranked = collector.finish().observed.reranked_rows;
            assert_eq!(
                out.stats.effective_mode,
                ShardedExecutionMode::Flat,
                "{label}"
            );
            assert_eq!(
                out.stats.fallback_reason,
                Some(GroupExecutionFallback::CoordinatedGlobalRerank),
                "{label}"
            );
            assert_eq!(c_now - nc_prev_coord, nc_flat_coord_delta, "{label}");
            assert_eq!(u_now, nc_prev_uncoord, "{label}");
            assert_eq!(reranked, nc_flat_reranked, "{label}");
            nc_prev_coord = c_now;
            nc_prev_uncoord = u_now;
            let (hits, docs) = materialize_merged_winners(
                &no_cut_engine,
                out.probe.payloads,
                &mut deferred,
                true,
                deadline,
            )
            .await
            .unwrap();
            assert_exact_parity(label, &nc_flat_hits, &nc_flat_docs, &hits, &docs);
        }

        // (d) Filtered 8 -> 2 post-pruning survivors (exact uncoordinated parity).
        // Warm checkpoint summaries across all 8 shards first with the filter predicate.
        let filter_two = Filter::Or {
            filters: vec![
                Filter::Eq {
                    field: "shard".into(),
                    value: serde_json::json!(2),
                },
                Filter::Eq {
                    field: "shard".into(),
                    value: serde_json::json!(5),
                },
            ],
        };
        let hedge_warm = AtomicUsize::new(0);
        let warm_ctx = ShardedExecutionContext::flat(top_k, false, deadline, &hedge_warm, None);
        let mut warm_deferred = Vec::new();
        let _ = execute_vector_snapshot_probe(
            &engine,
            snapshots.clone(),
            None,
            &query,
            top_k,
            Some(&filter_two),
            ReadConsistency::Strong,
            None,
            &warm_ctx,
            &mut warm_deferred,
        )
        .await
        .unwrap();

        let (fc0, fu0) = wave_event_counts(&engine);
        let hedge_f_flat = AtomicUsize::new(0);
        let f_flat_collector = Arc::new(s3v_query::snapshot::QueryExplainCollector::new());
        let mut f_flat_deferred = Vec::new();
        let f_flat_out =
            s3v_query::snapshot::explain::scope(Arc::clone(&f_flat_collector), async {
                let ctx =
                    ShardedExecutionContext::flat(top_k, false, deadline, &hedge_f_flat, None);
                execute_vector_snapshot_probe(
                    &engine,
                    snapshots.clone(),
                    None,
                    &query,
                    top_k,
                    Some(&filter_two),
                    ReadConsistency::Strong,
                    None,
                    &ctx,
                    &mut f_flat_deferred,
                )
                .await
            })
            .await
            .unwrap();
        let (fc1, fu1) = wave_event_counts(&engine);
        let f_flat_reranked = f_flat_collector.finish().observed.reranked_rows;
        assert_eq!(
            f_flat_out.probe.probed_shards, 2,
            "6 of 8 shards must be pruned"
        );
        assert_eq!(
            fc1, fc0,
            "2 surviving shards without shared_cutoff must run uncoordinated"
        );
        assert_eq!(fu1 - fu0, 1);
        let (f_flat_hits, f_flat_docs) = materialize_merged_winners(
            &engine,
            f_flat_out.probe.payloads,
            &mut f_flat_deferred,
            true,
            deadline,
        )
        .await
        .unwrap();

        let hedge_f_grouped = AtomicUsize::new(0);
        let f_grouped_collector = Arc::new(s3v_query::snapshot::QueryExplainCollector::new());
        let mut f_grouped_deferred = Vec::new();
        let f_grouped_out =
            s3v_query::snapshot::explain::scope(Arc::clone(&f_grouped_collector), async {
                let ctx = ShardedExecutionContext {
                    mode: ShardedExecutionMode::Grouped { group_size: 2 },
                    top_k,
                    has_facets: false,
                    is_hybrid_pre_fusion: false,
                    scores_globally_comparable: true,
                    tie_dedup_safe: true,
                    deadline,
                    request_hedge_budget: &hedge_f_grouped,
                    shared_cutoff: None,
                };
                execute_vector_snapshot_probe(
                    &engine,
                    snapshots.clone(),
                    Some(&far_to_near_hints),
                    &query,
                    top_k,
                    Some(&filter_two),
                    ReadConsistency::Strong,
                    None,
                    &ctx,
                    &mut f_grouped_deferred,
                )
                .await
            })
            .await
            .unwrap();
        let (fc2, fu2) = wave_event_counts(&engine);
        let f_grouped_reranked = f_grouped_collector.finish().observed.reranked_rows;
        assert_eq!(f_grouped_out.probe.probed_shards, 2);
        assert_eq!(
            f_grouped_out.stats.effective_mode,
            ShardedExecutionMode::Flat
        );
        assert_eq!(
            f_grouped_out.stats.fallback_reason,
            Some(GroupExecutionFallback::FitsSingleGroup),
            "8 -> 2 post-filter survivors must evaluate eligibility on the 2 survivors"
        );
        assert_eq!(
            fc2, fc1,
            "filtered 8 -> 2 grouped must stay uncoordinated like Flat"
        );
        assert_eq!(fu2 - fu1, 1);
        assert_eq!(f_grouped_reranked, f_flat_reranked);
        let (f_grouped_hits, f_grouped_docs) = materialize_merged_winners(
            &engine,
            f_grouped_out.probe.payloads,
            &mut f_grouped_deferred,
            true,
            deadline,
        )
        .await
        .unwrap();
        assert_exact_parity(
            "filtered_8_to_2_uncoordinated",
            &f_flat_hits,
            &f_flat_docs,
            &f_grouped_hits,
            &f_grouped_docs,
        );

        // Filtered 8 -> 2 WITH shared_cutoff must fall back with CoordinatedGlobalRerank.
        let shared_cutoff = Arc::new(s3v_query::snapshot::GlobalApproxCutoff::new(2));
        let hedge_f_sc = AtomicUsize::new(0);
        let mut f_sc_deferred = Vec::new();
        let f_sc_ctx = ShardedExecutionContext {
            mode: ShardedExecutionMode::Grouped { group_size: 2 },
            top_k,
            has_facets: false,
            is_hybrid_pre_fusion: false,
            scores_globally_comparable: true,
            tie_dedup_safe: true,
            deadline,
            request_hedge_budget: &hedge_f_sc,
            shared_cutoff: Some(shared_cutoff),
        };
        let f_sc_out = execute_vector_snapshot_probe(
            &engine,
            snapshots,
            Some(&far_to_near_hints),
            &query,
            top_k,
            Some(&filter_two),
            ReadConsistency::Strong,
            None,
            &f_sc_ctx,
            &mut f_sc_deferred,
        )
        .await
        .unwrap();
        assert_eq!(f_sc_out.probe.probed_shards, 2);
        assert_eq!(f_sc_out.stats.effective_mode, ShardedExecutionMode::Flat);
        assert_eq!(
            f_sc_out.stats.fallback_reason,
            Some(GroupExecutionFallback::CoordinatedGlobalRerank)
        );
    }

    #[tokio::test]
    async fn filtered_snapshot_prefilter_enforces_deadline_across_exclusion_states() {
        let shard_count = 6usize;
        let (engine, _principal, _record, _shards, snapshots) = build_compact_sharded_engine(
            "t-prefilter-deadline",
            shard_count,
            32,
            true,
            |s, row| {
                let mut vector = vec![0.0_f32; 64];
                vector[0] = (s as f32) * 0.25 + (row as f32) * 0.01 + 0.05;
                let metadata = BTreeMap::from([
                    ("shard".into(), serde_json::json!(s)),
                    ("row".into(), serde_json::json!(row)),
                ]);
                (format!("s{s}-doc-{row:04}"), vector, metadata)
            },
        )
        .await;

        let filter_exclude_all = Filter::Eq {
            field: "shard".into(),
            value: serde_json::json!(999),
        };
        let filter_some_survive = Filter::Eq {
            field: "shard".into(),
            value: serde_json::json!(2),
        };
        let query = vec![0.0_f32; 64];
        let top_k = 3usize;
        let valid_deadline = tokio::time::Instant::now() + Duration::from_secs(30);

        // Warm shard filter summaries so both filters prune deterministically.
        for filter in [&filter_exclude_all, &filter_some_survive] {
            let hedge = AtomicUsize::new(0);
            let ctx = ShardedExecutionContext::flat(top_k, false, valid_deadline, &hedge, None);
            let mut deferred = Vec::new();
            let _ = execute_vector_snapshot_probe(
                &engine,
                snapshots.clone(),
                None,
                &query,
                top_k,
                Some(filter),
                ReadConsistency::Strong,
                None,
                &ctx,
                &mut deferred,
            )
            .await
            .expect("warmup with valid deadline must succeed");
        }

        // Valid deadline with all targets excluded returns empty outcome with zero probes.
        let hedge_ok = AtomicUsize::new(0);
        let ctx_ok = ShardedExecutionContext::flat(top_k, false, valid_deadline, &hedge_ok, None);
        let mut deferred_ok = Vec::new();
        let out_ok = execute_vector_snapshot_probe(
            &engine,
            snapshots.clone(),
            None,
            &query,
            top_k,
            Some(&filter_exclude_all),
            ReadConsistency::Strong,
            None,
            &ctx_ok,
            &mut deferred_ok,
        )
        .await
        .expect("valid deadline all-excluded must succeed");
        assert_eq!(out_ok.probe.probed_shards, 0);
        assert!(out_ok.probe.payloads.is_empty());

        let expired_deadline = tokio::time::Instant::now() - Duration::from_millis(1);
        let cases: &[(&str, ShardedExecutionMode, &Filter)] = &[
            (
                "flat_expired_all_excluded",
                ShardedExecutionMode::Flat,
                &filter_exclude_all,
            ),
            (
                "flat_expired_some_survive",
                ShardedExecutionMode::Flat,
                &filter_some_survive,
            ),
            (
                "grouped_fallback_expired_all_excluded",
                ShardedExecutionMode::Grouped { group_size: 2 },
                &filter_exclude_all,
            ),
            (
                "grouped_fallback_expired_some_survive",
                ShardedExecutionMode::Grouped { group_size: 2 },
                &filter_some_survive,
            ),
        ];

        for &(name, mode, filter) in cases {
            let hedge = AtomicUsize::new(0);
            let ctx = ShardedExecutionContext {
                mode,
                top_k,
                has_facets: false,
                is_hybrid_pre_fusion: false,
                scores_globally_comparable: true,
                tie_dedup_safe: true,
                deadline: expired_deadline,
                request_hedge_budget: &hedge,
                shared_cutoff: None,
            };
            let mut deferred = Vec::new();
            let err = match execute_vector_snapshot_probe(
                &engine,
                snapshots.clone(),
                None,
                &query,
                top_k,
                Some(filter),
                ReadConsistency::Strong,
                None,
                &ctx,
                &mut deferred,
            )
            .await
            {
                Ok(_) => panic!("case '{name}' must fail with deadline error"),
                Err(err) => err,
            };
            assert!(
                matches!(&err, Error::Dependency(msg) if msg == "query deadline exceeded"),
                "case '{name}' returned unexpected error: {err:?}"
            );
        }

        // Direct expansion probe helper also enforces the deadline when all targets are excluded.
        let hedge_direct = AtomicUsize::new(0);
        let mut deferred_direct = Vec::new();
        let direct_err = match crate::api::sharded::probing::probe_vector_snapshots_with_owner(
            &engine,
            snapshots,
            &query,
            top_k,
            Some(&filter_exclude_all),
            ReadConsistency::Strong,
            expired_deadline,
            None,
            &mut deferred_direct,
            &hedge_direct,
            None,
        )
        .await
        {
            Ok(_) => panic!("direct probe with expired deadline must fail"),
            Err(err) => err,
        };
        assert!(
            matches!(&direct_err, Error::Dependency(msg) if msg == "query deadline exceeded"),
            "direct probe returned unexpected error: {direct_err:?}"
        );
    }

    // 36E.2: Property-based equivalence between Grouped and exhaustive Flat reduction
    // across arbitrary shard partitions, route permutations, duplicate keys, score ties,
    // empty groups, and varying K.
    proptest::proptest! {
        #[test]
        fn proptest_grouped_matches_flat_exhaustive_reference(
            shard_count in 1usize..=32,
            group_size in 1usize..=8,
            top_k in 1usize..=16,
            seed in 0u64..10_000,
            raw_hits in proptest::collection::vec(
                (0usize..32, 0u8..20, 0i8..=6, proptest::bool::ANY),
                0..64,
            ),
        ) {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_time()
                .build()
                .unwrap();
            let mut target_order: Vec<usize> = (0..shard_count).collect();
            // Deterministic Fisher-Yates permutation from seed.
            let mut st = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            for i in (1..target_order.len()).rev() {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let j = (st as usize) % (i + 1);
                target_order.swap(i, j);
            }
            let mut per_shard: Vec<Vec<s3v_query::SearchHit>> = vec![Vec::new(); shard_count];
            for (shard_raw, key_id, dist_bucket, _has_meta) in raw_hits {
                let s = shard_raw % shard_count;
                // Deliberate duplicate keys and distance ties across shards.
                let distance = (dist_bucket as f64) * 0.25;
                per_shard[s].push(s3v_query::SearchHit {
                    key: format!("k-{key_id}"),
                    distance,
                    sequence: u64::from(key_id) + 1,
                });
            }

            let per_shard_ref = &per_shard;
            let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
            let run_mode = |mode: ShardedExecutionMode| {
                let hedge = AtomicUsize::new(0);
                let targets = target_order.clone();
                let ctx = ShardedExecutionContext {
                    mode,
                    top_k,
                    has_facets: false,
                    is_hybrid_pre_fusion: false,
                    scores_globally_comparable: true,
                    tie_dedup_safe: true,
                    deadline,
                    request_hedge_budget: &hedge,
                    shared_cutoff: None,
                };
                rt.block_on(async {
                    let mut deferred = Vec::new();
                    execute_target_plan(
                        targets,
                        None,
                        false,
                        &ctx,
                        &mut deferred,
                        |group, gctx| async move {
                            let mut outcome = VectorProbeOutcome::default();
                            for (shard_idx, orig_ordinal) in group
                                .into_iter()
                                .zip(gctx.member_orig_ordinals.into_iter())
                            {
                                for (local_ordinal, h) in
                                    per_shard_ref[shard_idx].iter().enumerate()
                                {
                                    outcome.payloads.push(
                                        crate::api::sharded::probing::ShardHitPayload::HitsOnly(
                                            h.clone(),
                                        ),
                                    );
                                    outcome.payload_ordinals.push(PayloadOrdinal {
                                        orig_ordinal,
                                        local_ordinal,
                                    });
                                }
                            }
                            Ok(GroupProbeOutput {
                                outcome,
                                deferred_contexts: Vec::new(),
                            })
                        },
                    )
                    .await
                    .unwrap()
                })
            };

            let flat = run_mode(ShardedExecutionMode::Flat);
            let grouped = run_mode(ShardedExecutionMode::Grouped { group_size });

            let to_hits = |payloads: Vec<crate::api::sharded::probing::ShardHitPayload>| {
                payloads
                    .into_iter()
                    .map(crate::api::sharded::probing::ShardHitPayload::into_search_hit)
                    .collect::<Vec<_>>()
            };
            let flat_winners = to_hits(flat.probe.payloads);
            let grouped_winners = to_hits(grouped.probe.payloads);

            // Exhaustive reference over every emitted hit across all shards in target_order.
            let mut exhaustive_payloads = Vec::new();
            let mut exhaustive_ordinals = Vec::new();
            for (orig_ordinal, &shard_idx) in target_order.iter().enumerate() {
                for (local_ordinal, h) in per_shard[shard_idx].iter().enumerate() {
                    exhaustive_payloads.push(
                        crate::api::sharded::probing::ShardHitPayload::HitsOnly(h.clone()),
                    );
                    exhaustive_ordinals.push(PayloadOrdinal {
                        orig_ordinal,
                        local_ordinal,
                    });
                }
            }
            let (exhaustive_merged, _) = merge_sharded_hit_payloads_with_ordinals(
                exhaustive_payloads,
                exhaustive_ordinals,
                top_k,
            );
            let exhaustive = to_hits(exhaustive_merged);

            let key_dist = |hits: &[s3v_query::SearchHit]| -> Vec<(String, u64)> {
                hits.iter()
                    .map(|h| (h.key.clone(), h.distance.to_bits()))
                    .collect()
            };
            proptest::prop_assert_eq!(key_dist(&grouped_winners), key_dist(&flat_winners));
            proptest::prop_assert_eq!(key_dist(&grouped_winners), key_dist(&exhaustive));
            proptest::prop_assert!(grouped_winners.len() <= top_k);
        }
    }
}
