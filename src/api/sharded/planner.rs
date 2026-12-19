//! Pure coordinator-level flat shard planning types and functions.
//!
//! This module contains only deterministic sizing, initial route decision,
//! distance normalization, and filtered expansion scheduling logic computed from
//! plain inputs (eligibility counts, shard distances, `top_k`, and fan-out/rerank
//! limits). It has zero `Api`, `Engine`, snapshot, async runtime, or transport
//! dependencies so the same boundary can feed both the flat executor and a
//! future grouped executor.
//!
//! Per-shard `PackedExact` vs. `FilteredAnn` route selection remains inside
//! `s3v_query::snapshot::plan_filtered_query`, which inspects each shard's
//! authenticated checkpoint directory and cache residency when opened.

use crate::model::Metric;

pub(super) const SHARD_FANOUT_CONCURRENCY: usize = 64;

pub(super) const FILTERED_HIGH_SATURATION_THRESHOLD: f64 = 0.75;
const FILTERED_HIGH_SATURATION_MAX_EXTRA_WAVES: usize = 1;
const FILTERED_HIGH_SATURATION_IMPROVE_RATIO: f64 = 0.90;
const FILTERED_SPARSE_SEPARATION_RATIO: f64 = 0.45;

#[inline]
pub(super) fn should_use_global_rerank(target_len: usize) -> bool {
    target_len > 2
}

pub(super) fn shard_target_indices(
    shard_count: usize,
    allowed_shards: Option<&[usize]>,
) -> Vec<usize> {
    match allowed_shards {
        None => (0..shard_count).collect(),
        Some(allowed) => {
            let mut out: Vec<usize> = allowed
                .iter()
                .copied()
                .filter(|&idx| idx < shard_count)
                .collect();
            out.sort_unstable();
            out.dedup();
            out
        }
    }
}

pub(super) fn remaining_shard_indices(shard_count: usize, probed: &[usize]) -> Vec<usize> {
    let mut inline = [0u64; 8];
    let mut heap = if shard_count > inline.len() * 64 {
        vec![0u64; shard_count.div_ceil(64)]
    } else {
        Vec::new()
    };
    let words: &mut [u64] = if heap.is_empty() {
        &mut inline
    } else {
        &mut heap
    };
    for &idx in probed {
        if idx < shard_count {
            words[idx >> 6] |= 1u64 << (idx & 63);
        }
    }
    let mut out = Vec::with_capacity(shard_count.saturating_sub(probed.len().min(shard_count)));
    for idx in 0..shard_count {
        if (words[idx >> 6] & (1u64 << (idx & 63))) == 0 {
            out.push(idx);
        }
    }
    out
}

#[inline]
pub(super) fn normalize_l0_centroid_distance(metric: Metric, l0_dist: f64) -> f64 {
    match metric {
        Metric::Cosine if l0_dist.is_finite() => 0.5 * l0_dist,
        _ => l0_dist,
    }
}

/// Pure coordinator-level decision for selecting the initial shard probe set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum InitialRouteDecision {
    /// Summary eligibility proved zero shards can match; short-circuit empty.
    ShortCircuitEmpty,
    /// Filtered eligibility pruned enough shards to probe all eligible directly.
    DirectEligible,
    /// Shard count fits within `max_probes`; probe every shard without a tree.
    AllShards,
    /// Consult the global read tree, falling back to eligible/all shards.
    ConsultTree,
}

pub(super) fn decide_initial_routes(
    shard_count: usize,
    max_probes: usize,
    filtered: bool,
    eligible_count: Option<usize>,
) -> InitialRouteDecision {
    if eligible_count == Some(0) {
        return InitialRouteDecision::ShortCircuitEmpty;
    }
    if filtered && let Some(eligible) = eligible_count.filter(|&c| c < shard_count) {
        return if eligible <= max_probes {
            InitialRouteDecision::DirectEligible
        } else {
            InitialRouteDecision::ConsultTree
        };
    }
    if shard_count <= max_probes {
        InitialRouteDecision::AllShards
    } else {
        InitialRouteDecision::ConsultTree
    }
}

/// Normalize tree-routed shard indices: returns `None` when unfiltered routing
/// covers all shards (meaning probe all without tree attachment).
pub(super) fn finalize_tree_routes(
    shard_count: usize,
    filtered: bool,
    routed: Vec<usize>,
) -> Option<Vec<usize>> {
    if !filtered && routed.len() >= shard_count {
        None
    } else {
        Some(routed)
    }
}

/// Pure rerank budget sizing for coordinated and uncoordinated shard probes.
pub(in crate::api) fn global_rerank_limits(
    configured_rerank: Option<usize>,
    top_k: usize,
) -> (usize, usize) {
    let base = configured_rerank.unwrap_or(96);
    // Explicit per-shard configs (e.g. Some(64)) expect single-shard headroom; grant 2x
    // across multi-shard pools before global pruning so recall stays high while capping
    // total rerank work far below `targets.len() * base`.
    let global_budget = if configured_rerank.is_some() {
        base.saturating_mul(2)
    } else {
        base
    }
    .max(top_k.saturating_mul(4));
    let per_shard_gather = (global_budget / 2)
        .max(top_k.saturating_mul(2))
        .min(global_budget);
    (global_budget, per_shard_gather)
}

pub(in crate::api) fn sharded_per_shard_rerank(
    global_rerank: usize,
    probed_shards: usize,
    top_k: usize,
) -> Option<usize> {
    if probed_shards <= 2 || global_rerank == 0 {
        return None;
    }
    Some(
        (global_rerank.saturating_mul(2) / probed_shards)
            .max(top_k.saturating_mul(2))
            .min(global_rerank),
    )
}

#[inline]
pub(super) fn rerank_wave_width(op_fanout: usize, cpu_fanout: usize, filtered: bool) -> usize {
    if filtered {
        op_fanout.min(cpu_fanout).max(1)
    } else {
        op_fanout.max(1)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RerankBudgetInput {
    pub(super) configured_rerank: Option<usize>,
    pub(super) target_len: usize,
    pub(super) top_k: usize,
    pub(super) filtered: bool,
    pub(super) op_fanout: usize,
    pub(super) cpu_fanout: usize,
    pub(super) global_approx_cutoff_enabled: bool,
    pub(super) has_caller_cutoff: bool,
    pub(super) caller_cutoff_seeded: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RerankBudgetPlan {
    pub(super) global_rerank_budget: usize,
    pub(super) per_shard_gather: usize,
    pub(super) chunk_width: usize,
    pub(super) create_shared_cutoff: bool,
    pub(super) suppress_local_pruning: bool,
}

impl RerankBudgetPlan {
    pub(super) fn compute(input: RerankBudgetInput) -> Self {
        let (global_rerank_budget, unfiltered_gather) =
            global_rerank_limits(input.configured_rerank, input.top_k);
        let per_shard_gather = if input.filtered {
            sharded_per_shard_rerank(
                input.configured_rerank.unwrap_or(128),
                input.target_len,
                input.top_k,
            )
            .unwrap_or(unfiltered_gather)
            .max(input.top_k.saturating_mul(2).min(global_rerank_budget))
        } else {
            unfiltered_gather
        };
        let chunk_width = rerank_wave_width(input.op_fanout, input.cpu_fanout, input.filtered);
        let create_shared_cutoff =
            !input.has_caller_cutoff && input.global_approx_cutoff_enabled && input.target_len > 1;
        let suppress_local_pruning =
            !should_use_global_rerank(input.target_len) && !input.caller_cutoff_seeded;
        Self {
            global_rerank_budget,
            per_shard_gather,
            chunk_width,
            create_shared_cutoff,
            suppress_local_pruning,
        }
    }

    #[inline]
    pub(super) fn should_coordinate(
        target_len: usize,
        filtered: bool,
        has_shared_cutoff: bool,
    ) -> bool {
        should_use_global_rerank(target_len) || (filtered && has_shared_cutoff)
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn per_shard_rerank_override(&self, target_len: usize) -> Option<usize> {
        should_use_global_rerank(target_len).then_some(self.per_shard_gather)
    }

    #[inline]
    pub(super) fn uncoordinated_per_shard_rerank(
        configured_rerank: Option<usize>,
        target_len: usize,
        top_k: usize,
    ) -> Option<usize> {
        sharded_per_shard_rerank(configured_rerank.unwrap_or(128), target_len, top_k)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn should_expand_filtered_wave(
    merged_len: usize,
    top_k: usize,
    has_remaining: bool,
    round_probed: usize,
    round_raw_hits: usize,
    high_sat_expansions: usize,
    prev_kth_dist: Option<f64>,
    curr_kth_dist: Option<f64>,
    next_shard_dist: Option<f64>,
) -> bool {
    if top_k == 0 || !has_remaining {
        return false;
    }
    if merged_len < top_k {
        return true;
    }
    let Some(kth_dist) = curr_kth_dist.filter(|d| d.is_finite()) else {
        return false;
    };
    let Some(next_dist) = next_shard_dist.filter(|d| d.is_finite()) else {
        return false;
    };
    let capacity = round_probed.saturating_mul(top_k);
    let saturation = if capacity == 0 {
        1.0
    } else {
        (round_raw_hits as f64) / (capacity as f64)
    };
    let scale = kth_dist.abs().max(1.0);
    let eps = 1e-6 * scale;
    let kth_improved = match prev_kth_dist {
        None => true,
        Some(prev) if prev.is_finite() => kth_dist < prev - eps,
        Some(_) => true,
    };
    let relative_gap = (next_dist - kth_dist) / scale;
    if saturation >= FILTERED_HIGH_SATURATION_THRESHOLD {
        return high_sat_expansions < FILTERED_HIGH_SATURATION_MAX_EXTRA_WAVES
            && kth_improved
            && next_dist < kth_dist * FILTERED_HIGH_SATURATION_IMPROVE_RATIO - eps;
    }
    let expansion_improved = prev_kth_dist.is_some() && kth_improved && round_raw_hits > 0;
    relative_gap <= FILTERED_SPARSE_SEPARATION_RATIO || expansion_improved
}

/// Pure batch-width policy controlling how progressive filtered expansion scales.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ExpansionBatchPolicy {
    pub(super) initial_probe_width: usize,
    pub(super) max_probe_width: usize,
    pub(super) metadata_verify_width: usize,
}

impl ExpansionBatchPolicy {
    pub(super) fn for_flat(initial_probed: usize, metadata_verify_width: usize) -> Self {
        Self {
            initial_probe_width: initial_probed.clamp(8, SHARD_FANOUT_CONCURRENCY),
            max_probe_width: SHARD_FANOUT_CONCURRENCY,
            metadata_verify_width,
        }
    }
}

/// Pure stateful scheduler for progressive filtered shard expansion.
///
/// Preserves pre-pruning `round_probed` saturation accounting and widens to
/// `metadata_verify_width` after an all-pruned round without advancing
/// `next_probe_width`.
pub(super) struct FlatExpansionPlan {
    pub(super) remaining: Vec<(usize, f64)>,
    pub(super) offset: usize,
    pub(super) next_probe_width: usize,
    pub(super) max_probe_width: usize,
    pub(super) metadata_verify_width: usize,
    pub(super) last_round_all_pruned: bool,
    pub(super) prev_kth_dist: Option<f64>,
    pub(super) curr_kth_dist: Option<f64>,
    pub(super) round_probed: usize,
    pub(super) round_raw_hits: usize,
    pub(super) high_sat_expansions: usize,
}

impl FlatExpansionPlan {
    pub(super) fn new(
        remaining: Vec<(usize, f64)>,
        policy: ExpansionBatchPolicy,
        initial_probed: usize,
        initial_raw_hits: usize,
    ) -> Self {
        Self {
            remaining,
            offset: 0,
            next_probe_width: policy.initial_probe_width,
            max_probe_width: policy.max_probe_width,
            metadata_verify_width: policy.metadata_verify_width,
            last_round_all_pruned: false,
            prev_kth_dist: None,
            curr_kth_dist: None,
            round_probed: initial_probed,
            round_raw_hits: initial_raw_hits,
            high_sat_expansions: 0,
        }
    }

    pub(super) fn next_batch(
        &mut self,
        merged_len: usize,
        curr_kth_dist: Option<f64>,
        top_k: usize,
    ) -> Option<Vec<usize>> {
        let next_shard_dist = self.remaining.get(self.offset).map(|&(_, d)| d);
        let has_remaining = self.offset < self.remaining.len();
        if !should_expand_filtered_wave(
            merged_len,
            top_k,
            has_remaining,
            self.round_probed,
            self.round_raw_hits,
            self.high_sat_expansions,
            self.prev_kth_dist,
            curr_kth_dist,
            next_shard_dist,
        ) {
            return None;
        }
        let capacity = self.round_probed.saturating_mul(top_k);
        if capacity == 0
            || (self.round_raw_hits as f64) / (capacity as f64)
                >= FILTERED_HIGH_SATURATION_THRESHOLD
        {
            self.high_sat_expansions += 1;
        }
        let remaining_left = self.remaining.len().saturating_sub(self.offset);
        if remaining_left == 0 {
            return None;
        }
        let batch_len = if self.last_round_all_pruned {
            self.metadata_verify_width.min(remaining_left)
        } else {
            let take = self.next_probe_width.min(remaining_left);
            self.next_probe_width = (self.next_probe_width * 2).min(self.max_probe_width);
            take
        };
        let end = self.offset + batch_len;
        let indices: Vec<usize> = self.remaining[self.offset..end]
            .iter()
            .map(|&(idx, _)| idx)
            .collect();
        self.offset = end;
        self.curr_kth_dist = curr_kth_dist;
        Some(indices)
    }

    pub(super) fn record_round(
        &mut self,
        round_probed: usize,
        round_raw_hits: usize,
        round_actually_probed: usize,
    ) {
        self.prev_kth_dist = self.curr_kth_dist;
        self.round_probed = round_probed;
        self.round_raw_hits = round_raw_hits;
        self.last_round_all_pruned = round_probed > 0 && round_actually_probed == 0;
    }
}

/// Reason why grouped execution bypassed or fell back to flat execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GroupExecutionFallback {
    /// `group_size <= 1` offers no local reduction benefit.
    TrivialGroupSize,
    /// `target_count <= group_size` fits inside one group.
    FitsSingleGroup,
    /// `top_k == 0` yields no hits.
    ZeroTopK,
    /// Facet computation cannot safely rely on grouped local truncation.
    FacetsUnsupported,
    /// Hybrid pre-fusion combines vector and lexical signals outside vector top-K.
    HybridPreFusion,
    /// Candidate scores across groups are not proven globally comparable.
    ScoresNotComparable,
    /// Tie-break and deduplication safety cannot be proven across local reductions.
    TieDedupUnsafe,
    /// Coordinated global reranking requires a single wave budget and cutoff boundary.
    CoordinatedGlobalRerank,
}

/// Pure eligibility inputs determining whether grouped local reduction is exact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct GroupedEligibilityInput {
    pub(super) target_count: usize,
    pub(super) group_size: usize,
    pub(super) top_k: usize,
    pub(super) has_facets: bool,
    pub(super) is_hybrid_pre_fusion: bool,
    pub(super) scores_globally_comparable: bool,
    pub(super) tie_dedup_safe: bool,
    pub(super) uses_coordinated_rerank: bool,
}

/// Returns `Ok(())` when grouped execution with local top-K reduction is guaranteed
/// to preserve exact global top-K results; otherwise returns the bypass/fallback reason.
pub(super) fn resolve_grouped_execution(
    input: GroupedEligibilityInput,
) -> Result<(), GroupExecutionFallback> {
    if input.top_k == 0 {
        return Err(GroupExecutionFallback::ZeroTopK);
    }
    if input.has_facets {
        return Err(GroupExecutionFallback::FacetsUnsupported);
    }
    if input.is_hybrid_pre_fusion {
        return Err(GroupExecutionFallback::HybridPreFusion);
    }
    if !input.scores_globally_comparable {
        return Err(GroupExecutionFallback::ScoresNotComparable);
    }
    if !input.tie_dedup_safe {
        return Err(GroupExecutionFallback::TieDedupUnsafe);
    }
    if input.uses_coordinated_rerank {
        return Err(GroupExecutionFallback::CoordinatedGlobalRerank);
    }
    if input.group_size <= 1 {
        return Err(GroupExecutionFallback::TrivialGroupSize);
    }
    if input.target_count <= input.group_size {
        return Err(GroupExecutionFallback::FitsSingleGroup);
    }
    Ok(())
}

/// Plain per-target routing and eligibility hint consumed by `ShardGroupPlan`.
///
/// `route_distance` controls only group execution **order** (approximate proximity
/// is safe for ordering). `exact_lower_bound` may only be `Some(lb)` when `lb` is a
/// mathematically proven lower bound on every matching hit distance in that target.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct GroupTargetHint {
    pub(super) position: usize,
    pub(super) route_distance: f64,
    pub(super) exact_lower_bound: Option<f64>,
    pub(super) eligible: bool,
}

impl GroupTargetHint {
    #[inline]
    pub(super) fn opaque(position: usize) -> Self {
        Self {
            position,
            route_distance: 0.0,
            exact_lower_bound: None,
            eligible: true,
        }
    }
}

/// One locality group of target positions ordered for progressive execution.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct PlannedShardGroup {
    pub(super) group_id: usize,
    pub(super) member_positions: Vec<usize>,
    pub(super) min_route_distance: f64,
    /// `Some(lb)` only when every member in the group carries a finite proven lower bound.
    pub(super) exact_lower_bound: Option<f64>,
}

/// Deterministic progressive group plan built from plain target hints.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct ShardGroupPlan {
    groups: Vec<PlannedShardGroup>,
    eligible_count: usize,
}

impl ShardGroupPlan {
    /// Filters to eligible targets, orders deterministically by `(route_distance, position)`,
    /// and partitions into disjoint groups of at most `group_size`.
    pub(super) fn build(hints: &[GroupTargetHint], group_size: usize) -> Self {
        let mut eligible: Vec<GroupTargetHint> =
            hints.iter().copied().filter(|h| h.eligible).collect();
        eligible.sort_unstable_by(|a, b| {
            a.route_distance
                .total_cmp(&b.route_distance)
                .then_with(|| a.position.cmp(&b.position))
        });
        let eligible_count = eligible.len();
        let width = group_size.max(1);
        let mut groups = Vec::with_capacity(eligible_count.div_ceil(width));
        for (group_id, chunk) in eligible.chunks(width).enumerate() {
            let member_positions = chunk.iter().map(|h| h.position).collect();
            let min_route_distance = chunk
                .iter()
                .map(|h| h.route_distance)
                .min_by(f64::total_cmp)
                .unwrap_or(f64::INFINITY);
            // A group bound is sound only if every member carries a finite proven bound.
            let exact_lower_bound = chunk.iter().try_fold(f64::INFINITY, |acc, h| {
                let lb = h.exact_lower_bound?;
                if lb.is_finite() {
                    Some(acc.min(lb))
                } else {
                    None
                }
            });
            groups.push(PlannedShardGroup {
                group_id,
                member_positions,
                min_route_distance,
                exact_lower_bound,
            });
        }
        Self {
            groups,
            eligible_count,
        }
    }

    #[inline]
    pub(super) fn groups(&self) -> &[PlannedShardGroup] {
        &self.groups
    }

    #[inline]
    pub(super) fn eligible_count(&self) -> usize {
        self.eligible_count
    }
}

/// Returns `true` only when a group's proven finite `exact_lower_bound` strictly exceeds
/// the current finite `k`-th best distance across `top_k` distinct keys.
///
/// Ties (`lb == kth`) and unknown/non-finite bounds are never pruned so exact lexicographic
/// key tie-breaking and slow final groups holding the best hit are always preserved.
#[inline]
pub(super) fn can_prune_group_exact(
    merged_len: usize,
    top_k: usize,
    kth_dist: Option<f64>,
    exact_lower_bound: Option<f64>,
) -> bool {
    if top_k == 0 || merged_len < top_k {
        return false;
    }
    let (Some(kth), Some(lb)) = (kth_dist, exact_lower_bound) else {
        return false;
    };
    if !kth.is_finite() || !lb.is_finite() {
        return false;
    }
    lb > kth
}
