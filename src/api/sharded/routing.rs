use super::{
    SHARD_FANOUT_CONCURRENCY, probing::ShardHitPayload, shard_cpu_fanout, shard_engine_op_fanout,
    shard_snapshot_fanout, shard_target_indices, should_use_global_rerank,
};
use crate::api::Api;
use crate::{
    Result,
    catalog::IndexRecord,
    engine::{Engine, ReadConsistency},
    model::{IndexId, Snapshot},
    query::Filter,
};
use std::sync::Arc;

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

const FILTERED_HIGH_SATURATION_THRESHOLD: f64 = 0.75;
const FILTERED_HIGH_SATURATION_MAX_EXTRA_WAVES: usize = 1;
const FILTERED_HIGH_SATURATION_IMPROVE_RATIO: f64 = 0.90;
const FILTERED_SPARSE_SEPARATION_RATIO: f64 = 0.45;

#[inline]
pub(super) fn normalize_l0_centroid_distance(metric: crate::model::Metric, l0_dist: f64) -> f64 {
    match metric {
        crate::model::Metric::Cosine if l0_dist.is_finite() => 0.5 * l0_dist,
        _ => l0_dist,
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

fn remaining_shards_with_tree_distances(
    tree: Option<&crate::checkpoint::LoadedGlobalReadTree>,
    shards: &[IndexId],
    metric: crate::model::Metric,
    vector: &[f32],
    routed: &[usize],
) -> Vec<(usize, f64)> {
    if let Some(tree) = tree
        && tree.manifest.shard_count == shards.len()
        && tree.manifest.shard_ids.iter().eq(shards.iter())
    {
        return tree
            .route_remaining_shards_with_distances(metric, vector, routed)
            .into_iter()
            .map(|(idx, dist)| (idx, normalize_l0_centroid_distance(metric, dist)))
            .collect();
    }
    remaining_shard_indices(shards.len(), routed)
        .into_iter()
        .map(|idx| (idx, f64::INFINITY))
        .collect()
}

#[allow(clippy::too_many_arguments)]
async fn resolve_progressive_remaining_shards_with_distances(
    api: &Api,
    record: &IndexRecord,
    cached_tree: Option<&crate::checkpoint::LoadedGlobalReadTree>,
    vector: &[f32],
    routed: &[usize],
    filter: Option<&Filter>,
    eligibility: Option<&ShardFilterEligibility>,
    consistency: ReadConsistency,
    snapshot_age_ms: &mut u64,
) -> Result<Vec<(usize, f64)>> {
    let shards = record.effective_shards();
    let owned_tree;
    let tree = match cached_tree {
        Some(tree) => Some(tree),
        None => {
            owned_tree = api
                .load_cached_global_tree(&record.id.tenant, &record.id.index)
                .await?;
            owned_tree.as_deref()
        }
    };
    let mut remaining =
        remaining_shards_with_tree_distances(tree, shards, record.schema.metric, vector, routed);
    if let Some(eligibility_mask) = eligibility {
        remaining.retain(|&(idx, _)| eligibility_mask.allows(idx));
    } else if let (Some(active_filter), ReadConsistency::Eventual { max_staleness_ms }) =
        (filter, consistency)
    {
        let compiled = s3v_format::checkpoint::CompiledPageFilter::compile(active_filter);
        remaining.retain(|&(idx, _)| {
            match api
                .engine
                .shard_filter_definitely_empty_cached_eventual_compiled(
                    &shards[idx],
                    max_staleness_ms,
                    &compiled,
                    active_filter,
                ) {
                Some(skipped_age) => {
                    *snapshot_age_ms = (*snapshot_age_ms).max(skipped_age);
                    false
                }
                None => true,
            }
        });
    }
    Ok(remaining)
}

pub(super) struct FilteredExpansionPlanner {
    pub(super) remaining: Vec<(usize, f64)>,
    pub(super) offset: usize,
    pub(super) next_probe_width: usize,
    pub(super) metadata_verify_width: usize,
    pub(super) last_round_all_pruned: bool,
    pub(super) prev_kth_dist: Option<f64>,
    pub(super) curr_kth_dist: Option<f64>,
    pub(super) round_probed: usize,
    pub(super) round_raw_hits: usize,
    pub(super) high_sat_expansions: usize,
}

impl FilteredExpansionPlanner {
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn new(
        api: &Api,
        record: &IndexRecord,
        cached_tree: Option<&crate::checkpoint::LoadedGlobalReadTree>,
        vector: &[f32],
        routed: &[usize],
        filter: Option<&Filter>,
        eligibility: Option<&ShardFilterEligibility>,
        consistency: ReadConsistency,
        snapshot_age_ms: &mut u64,
        initial_probed: usize,
        initial_raw_hits: usize,
    ) -> Result<Self> {
        let remaining = resolve_progressive_remaining_shards_with_distances(
            api,
            record,
            cached_tree,
            vector,
            routed,
            filter,
            eligibility,
            consistency,
            snapshot_age_ms,
        )
        .await?;
        let next_probe_width = initial_probed.clamp(8, SHARD_FANOUT_CONCURRENCY);
        let metadata_verify_width = shard_snapshot_fanout(&api.engine);
        Ok(Self {
            remaining,
            offset: 0,
            next_probe_width,
            metadata_verify_width,
            last_round_all_pruned: false,
            prev_kth_dist: None,
            curr_kth_dist: None,
            round_probed: initial_probed,
            round_raw_hits: initial_raw_hits,
            high_sat_expansions: 0,
        })
    }

    pub(super) fn next_batch(
        &mut self,
        merged_payloads: &[ShardHitPayload],
        top_k: usize,
    ) -> Option<Vec<usize>> {
        let curr_kth_dist = merged_payloads.last().map(|p| p.search_hit().distance);
        let next_shard_dist = self.remaining.get(self.offset).map(|&(_, d)| d);
        let has_remaining = self.offset < self.remaining.len();
        if !should_expand_filtered_wave(
            merged_payloads.len(),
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
            self.next_probe_width = (self.next_probe_width * 2).min(SHARD_FANOUT_CONCURRENCY);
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

/// Precomputed per-query shard eligibility after summary-based negative pruning.
/// Distinguishes a proven-empty shard set (`eligible_count == 0`) from an absent
/// `GlobalReadTree` so proven-empty queries short-circuit without falling back to
/// exhaustive probing.
pub(in crate::api) struct ShardFilterEligibility {
    pub(super) bits: s3v_format::ShardBitSet,
    shard_count: usize,
    eligible_count: usize,
    skipped_max_age_ms: u64,
}

impl ShardFilterEligibility {
    pub(super) fn from_predicate(
        shard_count: usize,
        mut check_skip: impl FnMut(usize) -> Option<u64>,
    ) -> Self {
        let mut bits = s3v_format::ShardBitSet::new(shard_count);
        let mut eligible_count = 0usize;
        let mut skipped_max_age_ms = 0u64;
        for idx in 0..shard_count {
            if let Some(skipped_age) = check_skip(idx) {
                skipped_max_age_ms = skipped_max_age_ms.max(skipped_age);
            } else {
                bits.insert(idx);
                eligible_count += 1;
            }
        }
        Self {
            bits,
            shard_count,
            eligible_count,
            skipped_max_age_ms,
        }
    }

    pub(in crate::api) fn from_eventual_cache(
        engine: &Engine,
        shards: &[IndexId],
        max_staleness_ms: u64,
        filter: Option<&Filter>,
    ) -> Option<Self> {
        let active_filter = filter?;
        let compiled = s3v_format::checkpoint::CompiledPageFilter::compile(active_filter);
        Some(Self::from_predicate(shards.len(), |idx| {
            engine.shard_filter_definitely_empty_cached_eventual_compiled(
                &shards[idx],
                max_staleness_ms,
                &compiled,
                active_filter,
            )
        }))
    }

    pub(in crate::api) fn from_snapshots(
        engine: &Engine,
        shards: &[IndexId],
        snapshots: &[Snapshot],
        filter: Option<&Filter>,
    ) -> Option<Self> {
        let active_filter = filter?;
        let compiled = s3v_format::checkpoint::CompiledPageFilter::compile(active_filter);
        Some(Self::from_predicate(shards.len(), |idx| {
            engine
                .shard_filter_definitely_empty_on_snapshot_compiled(
                    &shards[idx],
                    &snapshots[idx],
                    &compiled,
                    active_filter,
                )
                .then_some(0)
        }))
    }

    #[inline]
    pub(in crate::api) fn is_empty(&self) -> bool {
        self.eligible_count == 0
    }

    #[inline]
    pub(in crate::api) fn pruned_any(&self) -> bool {
        self.eligible_count < self.shard_count
    }

    #[inline]
    pub(in crate::api) fn eligible_count(&self) -> usize {
        self.eligible_count
    }

    #[inline]
    pub(in crate::api) fn skipped_count(&self) -> usize {
        self.shard_count.saturating_sub(self.eligible_count)
    }

    #[inline]
    pub(in crate::api) fn skipped_max_age_ms(&self) -> u64 {
        self.skipped_max_age_ms
    }

    #[inline]
    pub(in crate::api) fn allows(&self, idx: usize) -> bool {
        self.bits.contains(idx)
    }

    pub(in crate::api) fn eligible_indices(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.eligible_count);
        out.extend(self.bits.iter_ones());
        out
    }
}

fn route_shards_for_tree_with_filter(
    tree: &crate::checkpoint::LoadedGlobalReadTree,
    metric: crate::model::Metric,
    vector: &[f32],
    max_probes: usize,
    filtered: bool,
    eligible: Option<&ShardFilterEligibility>,
) -> Vec<usize> {
    if filtered {
        tree.route_shards_with_filter(metric, vector, max_probes, f64::INFINITY, |idx| {
            eligible.is_none_or(|e| e.allows(idx))
        })
    } else {
        tree.route_shards(metric, vector, max_probes)
    }
}

#[cfg(test)]
pub(super) fn route_shards_for_tree(
    tree: &crate::checkpoint::LoadedGlobalReadTree,
    metric: crate::model::Metric,
    vector: &[f32],
    max_probes: usize,
    filtered: bool,
) -> Vec<usize> {
    route_shards_for_tree_with_filter(tree, metric, vector, max_probes, filtered, None)
}

fn global_tree_matches_record(
    tree: &crate::checkpoint::LoadedGlobalReadTree,
    record: &IndexRecord,
) -> bool {
    let shards = record.effective_shards();
    if tree.manifest.shard_count != shards.len()
        || !tree.manifest.shard_ids.iter().eq(shards.iter())
    {
        return false;
    }
    match &record.virtual_partition_map {
        None => {
            tree.manifest.partition_map_version.is_none()
                && tree.manifest.partition_map_digest.is_none()
        }
        Some(vp_map) => match (
            tree.manifest.partition_map_version,
            tree.manifest.partition_map_digest.as_deref(),
        ) {
            (Some(version), Some(digest)) => {
                version == vp_map.map_version()
                    && digest == crate::checkpoint::virtual_partition_map_digest(vp_map)
            }
            (None, None) => vp_map.map_version() == 1 && record.last_committed_rebalance.is_none(),
            _ => false,
        },
    }
}

pub(in crate::api) async fn resolve_global_tree_routes_with_eligibility(
    api: &Api,
    record: &IndexRecord,
    vector: &[f32],
    filtered: bool,
    eligible: Option<&ShardFilterEligibility>,
) -> Result<(
    Option<Vec<usize>>,
    Option<Arc<crate::checkpoint::LoadedGlobalReadTree>>,
)> {
    let shards = record.effective_shards();
    if eligible.is_some_and(ShardFilterEligibility::is_empty) {
        return Ok((Some(Vec::new()), None));
    }
    let max_probes = api.global_tree_shard_probes;
    if filtered && let Some(eligibility) = eligible.filter(|e| e.pruned_any()) {
        if eligibility.eligible_count() <= max_probes {
            return Ok((Some(eligibility.eligible_indices()), None));
        }
    } else if shards.len() <= max_probes {
        return Ok((None, None));
    }
    let Some(tree) = api
        .load_cached_global_tree(&record.id.tenant, &record.id.index)
        .await?
    else {
        return Ok((
            filtered
                .then(|| {
                    eligible
                        .filter(|e| e.pruned_any())
                        .map(ShardFilterEligibility::eligible_indices)
                })
                .flatten(),
            None,
        ));
    };
    if !global_tree_matches_record(&tree, record) {
        return Ok((
            filtered
                .then(|| {
                    eligible
                        .filter(|e| e.pruned_any())
                        .map(ShardFilterEligibility::eligible_indices)
                })
                .flatten(),
            None,
        ));
    }
    let routed = shard_target_indices(
        shards.len(),
        Some(&route_shards_for_tree_with_filter(
            &tree,
            record.schema.metric,
            vector,
            max_probes,
            filtered,
            eligible,
        )),
    );
    if routed.is_empty() {
        return Ok((
            filtered
                .then(|| {
                    eligible
                        .filter(|e| e.pruned_any())
                        .map(ShardFilterEligibility::eligible_indices)
                })
                .flatten(),
            None,
        ));
    }
    if !filtered && routed.len() >= shards.len() {
        return Ok((None, None));
    }
    Ok((Some(routed), Some(tree)))
}

pub(super) async fn resolve_global_tree_routes_with_tree(
    api: &Api,
    record: &IndexRecord,
    vector: &[f32],
    filtered: bool,
) -> Result<(
    Option<Vec<usize>>,
    Option<Arc<crate::checkpoint::LoadedGlobalReadTree>>,
)> {
    resolve_global_tree_routes_with_eligibility(api, record, vector, filtered, None).await
}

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
pub(super) fn global_rerank_wave_width(engine: &Engine, filtered: bool) -> usize {
    let op_fanout = shard_engine_op_fanout(engine);
    if filtered {
        op_fanout.min(shard_cpu_fanout(engine)).max(1)
    } else {
        op_fanout.max(1)
    }
}

pub(super) struct GlobalRerankPlan {
    pub(super) global_rerank_budget: usize,
    pub(super) per_shard_gather: usize,
    pub(super) chunk_width: usize,
    shared_cutoff: Option<Arc<s3v_query::snapshot::GlobalApproxCutoff>>,
    isolate_wave_cutoff: bool,
    pub(super) suppress_local_pruning: bool,
}

pub(super) fn new_query_shared_cutoff(
    engine: &Engine,
    top_k: usize,
) -> Option<Arc<s3v_query::snapshot::GlobalApproxCutoff>> {
    engine.global_approx_cutoff_enabled().then(|| {
        let (global_rerank_budget, _) = global_rerank_limits(engine.compact_rerank(), top_k);
        Arc::new(s3v_query::snapshot::GlobalApproxCutoff::new(
            global_rerank_budget,
        ))
    })
}

impl GlobalRerankPlan {
    #[cfg(test)]
    pub(super) fn new(engine: &Engine, target_len: usize, top_k: usize, filtered: bool) -> Self {
        Self::new_with_shared_cutoff(engine, target_len, top_k, filtered, None)
    }

    pub(super) fn new_with_shared_cutoff(
        engine: &Engine,
        target_len: usize,
        top_k: usize,
        filtered: bool,
        shared_cutoff: Option<Arc<s3v_query::snapshot::GlobalApproxCutoff>>,
    ) -> Self {
        let (global_rerank_budget, unfiltered_gather) =
            global_rerank_limits(engine.compact_rerank(), top_k);
        let per_shard_gather = if filtered {
            sharded_per_shard_rerank(engine.compact_rerank().unwrap_or(128), target_len, top_k)
                .unwrap_or(unfiltered_gather)
                .max(top_k.saturating_mul(2).min(global_rerank_budget))
        } else {
            unfiltered_gather
        };
        let chunk_width = global_rerank_wave_width(engine, filtered);
        let shared_cutoff = shared_cutoff.or_else(|| {
            (engine.global_approx_cutoff_enabled() && target_len > 1).then(|| {
                Arc::new(s3v_query::snapshot::GlobalApproxCutoff::new(
                    global_rerank_budget,
                ))
            })
        });
        let suppress_local_pruning = !should_use_global_rerank(target_len)
            && !shared_cutoff
                .as_ref()
                .is_some_and(|cutoff| cutoff.is_seeded());
        Self {
            global_rerank_budget,
            per_shard_gather,
            chunk_width,
            shared_cutoff,
            isolate_wave_cutoff: false,
            suppress_local_pruning,
        }
    }

    pub(super) fn per_shard_rerank_override(&self, target_len: usize) -> Option<usize> {
        should_use_global_rerank(target_len).then_some(self.per_shard_gather)
    }

    pub(super) fn with_isolated_wave_cutoff(mut self, isolate: bool) -> Self {
        self.isolate_wave_cutoff = isolate;
        self
    }

    pub(super) fn shared_cutoff(&self) -> Option<&Arc<s3v_query::snapshot::GlobalApproxCutoff>> {
        self.shared_cutoff.as_ref()
    }

    pub(super) fn coordinator(
        &self,
        chunk_len: usize,
        filtered: bool,
    ) -> Arc<s3v_query::snapshot::GlobalRerankCoordinator> {
        let cutoff = if self.isolate_wave_cutoff {
            self.shared_cutoff
                .as_ref()
                .map(|shared| shared.snapshot_isolated())
        } else {
            self.shared_cutoff.clone()
        };
        self.coordinator_with_cutoff(chunk_len, filtered, cutoff)
    }

    pub(super) fn coordinator_with_cutoff(
        &self,
        chunk_len: usize,
        filtered: bool,
        cutoff: Option<Arc<s3v_query::snapshot::GlobalApproxCutoff>>,
    ) -> Arc<s3v_query::snapshot::GlobalRerankCoordinator> {
        let coord = if filtered {
            s3v_query::snapshot::GlobalRerankCoordinator::new_filtered_with_cutoff(
                chunk_len,
                self.global_rerank_budget,
                cutoff,
            )
        } else {
            s3v_query::snapshot::GlobalRerankCoordinator::new_with_cutoff(
                chunk_len,
                self.global_rerank_budget,
                cutoff,
            )
        };
        Arc::new(if self.suppress_local_pruning {
            coord.with_suppress_local_pruning(true)
        } else {
            coord
        })
    }
}
