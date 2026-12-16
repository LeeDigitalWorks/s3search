//! Bounded `K`-shard fan-out and deterministic merge helpers for logical indexes.
//!
//! Single-shard indexes (`!record.is_sharded()`) never enter this module.
use super::{
    Api, ApiResult,
    native::{
        NativeQueryHit, NativeQueryMode, NativeQueryRequest, NativeQueryResponse, QueryMeterStats,
        compute_facets,
    },
    s3vectors::{chunk_request_id, key_in_segment, plan_mutation_chunks},
};
use crate::{
    Error, Result,
    catalog::IndexRecord,
    engine::{Engine, Principal, ReadConsistency, VectorReadStage},
    model::{IndexId, MAX_MUTATIONS, Mutation, Snapshot, VersionedDocument},
    query::{Filter, SearchHit},
};
use futures::{FutureExt, StreamExt, TryStreamExt};
use std::{collections::BTreeMap, sync::Arc};

fn lookup_shard_doc<'a>(
    maps: &'a [Arc<BTreeMap<String, VersionedDocument>>],
    key: &str,
) -> Option<&'a VersionedDocument> {
    if maps.len() == 1 {
        return maps[0].get(key);
    }
    maps.iter()
        .filter_map(|map| map.get(key))
        .max_by_key(|doc| doc.sequence)
}

#[inline]
fn should_use_global_rerank(target_len: usize) -> bool {
    target_len > 2
}

pub(super) const SHARD_FANOUT_CONCURRENCY: usize = 64;

fn shard_cpu_fanout(engine: &Engine) -> usize {
    engine.cpu_tasks().clamp(1, SHARD_FANOUT_CONCURRENCY)
}

fn shard_engine_op_fanout(engine: &Engine) -> usize {
    engine.max_operations().clamp(1, SHARD_FANOUT_CONCURRENCY)
}

fn shard_target_indices(shard_count: usize, allowed_shards: Option<&[usize]>) -> Vec<usize> {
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

fn mutation_key(mutation: &Mutation) -> &str {
    match mutation {
        Mutation::Upsert { document } => &document.key,
        Mutation::Delete { key } => key,
    }
}

/// Partition validated `mutations` by `shard_for_key_with_routing`, plan chunk boundaries upfront
/// before committing any shard, and submit non-empty shards with bounded concurrency.
pub(super) async fn write_mutations_sharded(
    api: &Api,
    principal: &Principal,
    record: &IndexRecord,
    write_id: &str,
    mutations: Vec<Mutation>,
    fresh_server_id: bool,
    upsert: bool,
) -> ApiResult<(u64, u64)> {
    let shards = record.effective_shards();
    let shard_count = shards.len();
    let mut per_shard: BTreeMap<usize, Vec<Mutation>> = BTreeMap::new();
    for mutation in mutations {
        let idx = s3v_format::shard_for_key_with_routing(
            mutation_key(&mutation),
            shard_count,
            record.shard_routing,
        );
        per_shard.entry(idx).or_default().push(mutation);
    }

    let mut plans = Vec::with_capacity(per_shard.len());
    let mut total_bytes = 0u64;
    let mut total_vectors = 0u64;
    for (shard_idx, shard_mutations) in per_shard {
        let shard_write_id = s3v_format::shard_idempotency_token(write_id, shard_idx);
        let shard_id = shards[shard_idx].clone();
        if upsert {
            let chunks = plan_mutation_chunks(&record.schema, &shard_mutations)?;
            let mut planned_chunks = Vec::with_capacity(chunks.len());
            for (chunk_idx, (range, bytes)) in chunks.into_iter().enumerate() {
                total_bytes = total_bytes.saturating_add(bytes as u64);
                total_vectors = total_vectors.saturating_add(range.len() as u64);
                planned_chunks.push((
                    chunk_request_id(&shard_write_id, chunk_idx),
                    shard_mutations[range].to_vec(),
                    Some(bytes),
                ));
            }
            plans.push((shard_id, planned_chunks));
        } else {
            let mut planned_chunks =
                Vec::with_capacity(shard_mutations.len().div_ceil(MAX_MUTATIONS));
            for (chunk_idx, chunk) in shard_mutations.chunks(MAX_MUTATIONS).enumerate() {
                total_vectors = total_vectors.saturating_add(chunk.len() as u64);
                planned_chunks.push((
                    chunk_request_id(&shard_write_id, chunk_idx),
                    chunk.to_vec(),
                    None,
                ));
            }
            plans.push((shard_id, planned_chunks));
        }
    }

    let mut stream =
        futures::stream::iter(plans.into_iter().map(|(shard_id, chunks)| async move {
            for (chunk_write_id, chunk, bytes) in chunks {
                api.write(
                    principal,
                    &shard_id,
                    &chunk_write_id,
                    chunk,
                    bytes,
                    fresh_server_id,
                )
                .await?;
            }
            Ok::<(), super::Failure>(())
        }))
        .buffer_unordered(shard_engine_op_fanout(&api.engine));
    while stream.try_next().await?.is_some() {}
    Ok((total_bytes, total_vectors))
}

/// Partition point-lookup `keys` via `shard_for_key_with_routing`, fetch only matching shards in
/// parallel (`<= 64`, bounded by `engine.max_operations()`), and merge the resulting records.
pub(super) async fn get_vectors_sharded(
    engine: &Engine,
    principal: &Principal,
    record: &IndexRecord,
    keys: &[String],
    stage: &mut VectorReadStage,
) -> Result<BTreeMap<String, VersionedDocument>> {
    let shards = record.effective_shards();
    let shard_count = shards.len();
    let mut per_shard: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    for key in keys {
        let idx = s3v_format::shard_for_key_with_routing(key, shard_count, record.shard_routing);
        per_shard.entry(idx).or_default().push(key.clone());
    }

    let targets: Vec<(IndexId, Vec<String>)> = per_shard
        .into_iter()
        .map(|(idx, shard_keys)| (shards[idx].clone(), shard_keys))
        .collect();
    let mut stream = futures::stream::iter(targets.into_iter().map(
        |(shard_id, shard_keys)| async move {
            let mut local_stage = VectorReadStage::default();
            let snapshot = engine
                .read_vector_keys(principal, &shard_id, &shard_keys, &mut local_stage)
                .await?;
            Ok::<_, Error>((snapshot.records, local_stage))
        },
    ))
    .buffer_unordered(shard_engine_op_fanout(engine));

    let mut merged = BTreeMap::new();
    while let Some((records, local_stage)) = stream.try_next().await? {
        *stage = local_stage;
        merged.extend(records);
    }
    Ok(merged)
}

fn remaining_shard_indices(shard_count: usize, probed: &[usize]) -> Vec<usize> {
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

fn progressive_expansion_wave_sizes(total_remaining: usize, initial_probed: usize) -> Vec<usize> {
    if total_remaining == 0 {
        return Vec::new();
    }
    let mut waves = Vec::new();
    let mut width = initial_probed.clamp(8, SHARD_FANOUT_CONCURRENCY);
    let mut left = total_remaining;
    while left > 0 {
        let take = width.min(left);
        waves.push(take);
        left -= take;
        width = (width * 2).min(SHARD_FANOUT_CONCURRENCY);
    }
    waves
}

const FILTERED_HIGH_SATURATION_THRESHOLD: f64 = 0.75;
const FILTERED_HIGH_SATURATION_MAX_EXTRA_WAVES: usize = 1;
const FILTERED_HIGH_SATURATION_IMPROVE_RATIO: f64 = 0.90;
const FILTERED_SPARSE_SEPARATION_RATIO: f64 = 0.45;

#[inline]
fn normalize_l0_centroid_distance(metric: crate::model::Metric, l0_dist: f64) -> f64 {
    match metric {
        crate::model::Metric::Cosine if l0_dist.is_finite() => 0.5 * l0_dist,
        _ => l0_dist,
    }
}

#[allow(clippy::too_many_arguments)]
fn should_expand_filtered_wave(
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
        if !compiled.is_always_true() {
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
    }
    Ok(remaining)
}

struct FilteredExpansionPlanner {
    remaining: Vec<(usize, f64)>,
    offset: usize,
    batch_sizes: Vec<usize>,
    batch_cursor: usize,
    prev_kth_dist: Option<f64>,
    curr_kth_dist: Option<f64>,
    round_probed: usize,
    round_raw_hits: usize,
    high_sat_expansions: usize,
}

impl FilteredExpansionPlanner {
    #[allow(clippy::too_many_arguments)]
    async fn new(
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
        let batch_sizes = progressive_expansion_wave_sizes(remaining.len(), initial_probed);
        Ok(Self {
            remaining,
            offset: 0,
            batch_sizes,
            batch_cursor: 0,
            prev_kth_dist: None,
            curr_kth_dist: None,
            round_probed: initial_probed,
            round_raw_hits: initial_raw_hits,
            high_sat_expansions: 0,
        })
    }

    fn next_batch(&mut self, merged_hits: &[SearchHit], top_k: usize) -> Option<Vec<usize>> {
        let curr_kth_dist = merged_hits.last().map(|h| h.distance);
        let next_shard_dist = self.remaining.get(self.offset).map(|&(_, d)| d);
        let has_remaining = self.offset < self.remaining.len();
        if !should_expand_filtered_wave(
            merged_hits.len(),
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
        let batch_len = *self.batch_sizes.get(self.batch_cursor)?;
        self.batch_cursor += 1;
        let end = (self.offset + batch_len).min(self.remaining.len());
        let indices: Vec<usize> = self.remaining[self.offset..end]
            .iter()
            .map(|&(idx, _)| idx)
            .collect();
        self.offset = end;
        self.curr_kth_dist = curr_kth_dist;
        Some(indices)
    }

    fn record_round(&mut self, round_probed: usize, round_raw_hits: usize) {
        self.prev_kth_dist = self.curr_kth_dist;
        self.round_probed = round_probed;
        self.round_raw_hits = round_raw_hits;
    }
}

/// Precomputed per-query shard eligibility after summary-based negative pruning.
/// Distinguishes a proven-empty shard set (`eligible_count == 0`) from an absent
/// `GlobalReadTree` so proven-empty queries short-circuit without falling back to
/// exhaustive probing.
pub(super) struct ShardFilterEligibility {
    bits: s3v_format::ShardBitSet,
    shard_count: usize,
    eligible_count: usize,
    skipped_max_age_ms: u64,
}

impl ShardFilterEligibility {
    fn from_predicate(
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

    pub(super) fn from_eventual_cache(
        engine: &Engine,
        shards: &[IndexId],
        max_staleness_ms: u64,
        filter: Option<&Filter>,
    ) -> Option<Self> {
        let active_filter = filter?;
        let compiled = s3v_format::checkpoint::CompiledPageFilter::compile(active_filter);
        if compiled.is_always_true() {
            return None;
        }
        Some(Self::from_predicate(shards.len(), |idx| {
            engine.shard_filter_definitely_empty_cached_eventual_compiled(
                &shards[idx],
                max_staleness_ms,
                &compiled,
                active_filter,
            )
        }))
    }

    pub(super) fn from_snapshots(
        engine: &Engine,
        shards: &[IndexId],
        snapshots: &[Snapshot],
        filter: Option<&Filter>,
    ) -> Option<Self> {
        let active_filter = filter?;
        let compiled = s3v_format::checkpoint::CompiledPageFilter::compile(active_filter);
        if compiled.is_always_true() {
            return None;
        }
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
    pub(super) fn is_empty(&self) -> bool {
        self.eligible_count == 0
    }

    #[inline]
    pub(super) fn pruned_any(&self) -> bool {
        self.eligible_count < self.shard_count
    }

    #[inline]
    pub(super) fn eligible_count(&self) -> usize {
        self.eligible_count
    }

    #[inline]
    pub(super) fn skipped_max_age_ms(&self) -> u64 {
        self.skipped_max_age_ms
    }

    #[inline]
    pub(super) fn allows(&self, idx: usize) -> bool {
        self.bits.contains(idx)
    }

    pub(super) fn eligible_indices(&self) -> Vec<usize> {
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
fn route_shards_for_tree(
    tree: &crate::checkpoint::LoadedGlobalReadTree,
    metric: crate::model::Metric,
    vector: &[f32],
    max_probes: usize,
    filtered: bool,
) -> Vec<usize> {
    route_shards_for_tree_with_filter(tree, metric, vector, max_probes, filtered, None)
}

pub(super) async fn resolve_global_tree_routes_with_eligibility(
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
    if tree.manifest.shard_count != shards.len()
        || !tree.manifest.shard_ids.iter().eq(shards.iter())
    {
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

async fn resolve_global_tree_routes_with_tree(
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

pub(super) fn global_rerank_limits(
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

pub(super) fn sharded_per_shard_rerank(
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
fn global_rerank_wave_width(engine: &Engine, filtered: bool) -> usize {
    let op_fanout = shard_engine_op_fanout(engine);
    if filtered {
        op_fanout.min(shard_cpu_fanout(engine)).max(1)
    } else {
        op_fanout.max(1)
    }
}

struct GlobalRerankPlan {
    global_rerank_budget: usize,
    per_shard_gather: usize,
    chunk_width: usize,
    shared_cutoff: Option<Arc<s3v_query::snapshot::GlobalApproxCutoff>>,
}

impl GlobalRerankPlan {
    fn new(engine: &Engine, target_len: usize, top_k: usize, filtered: bool) -> Self {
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
        let shared_cutoff = (engine.global_approx_cutoff_enabled() && target_len > chunk_width)
            .then(|| {
                Arc::new(s3v_query::snapshot::GlobalApproxCutoff::new(
                    global_rerank_budget,
                ))
            });
        Self {
            global_rerank_budget,
            per_shard_gather,
            chunk_width,
            shared_cutoff,
        }
    }

    fn coordinator(
        &self,
        chunk_len: usize,
        filtered: bool,
    ) -> Arc<s3v_query::snapshot::GlobalRerankCoordinator> {
        Arc::new(if filtered {
            s3v_query::snapshot::GlobalRerankCoordinator::new_filtered_with_cutoff(
                chunk_len,
                self.global_rerank_budget,
                self.shared_cutoff.clone(),
            )
        } else {
            s3v_query::snapshot::GlobalRerankCoordinator::new_with_cutoff(
                chunk_len,
                self.global_rerank_budget,
                self.shared_cutoff.clone(),
            )
        })
    }
}

#[derive(Default)]
struct VectorProbeOutcome {
    hits: Vec<SearchHit>,
    shard_maps: Vec<Arc<BTreeMap<String, VersionedDocument>>>,
    scanned: u64,
    effective_raw_hits: usize,
}

#[allow(clippy::too_many_arguments)]
async fn probe_vector_shards(
    engine: &Engine,
    principal: &Principal,
    shards: &[IndexId],
    indices: &[usize],
    vector: &[f32],
    top_k: usize,
    filter: Option<&Filter>,
    stage: &mut VectorReadStage,
) -> Result<VectorProbeOutcome> {
    let targets: Vec<IndexId> = indices.iter().map(|&idx| shards[idx].clone()).collect();
    let op_fanout = shard_engine_op_fanout(engine);
    let fanout = op_fanout.min(shard_cpu_fanout(engine));
    let results = if should_use_global_rerank(targets.len()) {
        let target_len = targets.len();
        let filtered = filter.is_some();
        let plan = GlobalRerankPlan::new(engine, target_len, top_k, filtered);
        let per_shard_gather = plan.per_shard_gather;
        let mut iter = targets.into_iter();
        let mut combined = Vec::with_capacity(target_len);
        while iter.len() > 0 {
            let chunk: Vec<IndexId> = iter.by_ref().take(plan.chunk_width).collect();
            let coordinator = plan.coordinator(chunk.len(), filtered);
            let chunk_res = futures::future::try_join_all(chunk.into_iter().enumerate().map(
                |(slot, shard_id)| {
                    let coordinator = Arc::clone(&coordinator);
                    async move {
                        let mut local_stage = VectorReadStage::default();
                        let query_fut = engine
                            .query_vector_documents(
                                principal,
                                &shard_id,
                                vector,
                                top_k,
                                filter,
                                &mut local_stage,
                            )
                            .boxed();
                        let (result, records) = s3v_query::snapshot::with_compact_rerank_override(
                            per_shard_gather,
                            s3v_query::snapshot::with_global_rerank_shard(
                                Arc::clone(&coordinator),
                                slot,
                                query_fut,
                            ),
                        )
                        .await?;
                        let effective_hits = result
                            .hits
                            .len()
                            .max(coordinator.slot_proven_count(slot).min(top_k));
                        Ok::<_, Error>((result.hits, records, local_stage, effective_hits))
                    }
                    .boxed()
                },
            ))
            .boxed()
            .await?;
            combined.extend(chunk_res);
        }
        combined
    } else {
        let per_shard_rerank =
            sharded_per_shard_rerank(engine.compact_rerank().unwrap_or(128), targets.len(), top_k);
        futures::stream::iter(targets.into_iter().map(|shard_id| {
            async move {
                let mut local_stage = VectorReadStage::default();
                let query_fut = engine
                    .query_vector_documents(
                        principal,
                        &shard_id,
                        vector,
                        top_k,
                        filter,
                        &mut local_stage,
                    )
                    .boxed();
                let (result, records) = match per_shard_rerank {
                    Some(rerank) => {
                        s3v_query::snapshot::with_compact_rerank_override(rerank, query_fut).await?
                    }
                    None => query_fut.await?,
                };
                let effective_hits = result.hits.len();
                Ok::<_, Error>((result.hits, records, local_stage, effective_hits))
            }
            .boxed()
        }))
        .buffer_unordered(fanout)
        .try_collect::<Vec<_>>()
        .boxed()
        .await?
    };

    let mut all_hits = Vec::new();
    let mut shard_maps = Vec::with_capacity(indices.len());
    let mut scanned = 0u64;
    let mut effective_raw_hits = 0usize;
    for (hits, records, local_stage, effective_hits) in results {
        *stage = local_stage;
        scanned = scanned.saturating_add(records.len().max(hits.len()) as u64);
        effective_raw_hits = effective_raw_hits.saturating_add(effective_hits);
        all_hits.extend(hits);
        if !records.is_empty() {
            shard_maps.push(records);
        }
    }
    Ok(VectorProbeOutcome {
        hits: all_hits,
        shard_maps,
        scanned,
        effective_raw_hits,
    })
}

/// Scatter a vector `QueryVectors` / `search` request across `allowed_shards` (or Global Read
/// Tree routed shards when `allowed_shards` is `None`), expanding to remaining shards if a
/// metadata-filtered query returns fewer than `top_k` matches.
#[allow(clippy::too_many_arguments)]
pub(super) async fn query_vectors_sharded(
    api: &Api,
    principal: &Principal,
    record: &IndexRecord,
    vector: &[f32],
    top_k: usize,
    filter: Option<&Filter>,
    allowed_shards: Option<&[usize]>,
    stage: &mut VectorReadStage,
) -> Result<(Vec<SearchHit>, BTreeMap<String, VersionedDocument>, u64)> {
    let engine = &api.engine;
    let shards = record.effective_shards();
    if shards.is_empty() || top_k == 0 {
        return Ok((Vec::new(), BTreeMap::new(), 0));
    }

    let (routed_indices, routed_tree) = if allowed_shards.is_none() {
        resolve_global_tree_routes_with_tree(api, record, vector, filter.is_some()).await?
    } else {
        (None, None)
    };
    let initial_indices = match routed_indices.as_deref() {
        Some(routed) => routed.to_vec(),
        None => shard_target_indices(shards.len(), allowed_shards),
    };
    if initial_indices.is_empty() {
        return Ok((Vec::new(), BTreeMap::new(), 0));
    }

    let prepared = Arc::new(s3v_query::snapshot::PreparedVectorQuery::new(
        record.schema.metric,
        record.schema.dimension,
        vector,
    ));
    let (merged_hits, shard_maps, scanned) = s3v_query::snapshot::with_prepared_vector_query(
        Arc::clone(&prepared),
        async {
            let prepared_vector = prepared.vector();
            let initial = probe_vector_shards(
                engine,
                principal,
                shards,
                &initial_indices,
                prepared_vector,
                top_k,
                filter,
                stage,
            )
            .boxed()
            .await?;
            let mut shard_maps = initial.shard_maps;
            let mut scanned = initial.scanned;
            let initial_raw_hits = initial.effective_raw_hits;
            let mut merged_hits = merge_vector_hits(initial.hits, top_k);

            if filter.is_some()
                && let Some(routed) = routed_indices.as_deref()
            {
                let mut ignored_age = 0u64;
                let mut planner = FilteredExpansionPlanner::new(
                    api,
                    record,
                    routed_tree.as_deref(),
                    prepared_vector,
                    routed,
                    filter,
                    None,
                    ReadConsistency::Strong,
                    &mut ignored_age,
                    initial_indices.len(),
                    initial_raw_hits,
                )
                .await?;
                while let Some(batch_indices) = planner.next_batch(&merged_hits, top_k) {
                    let batch_len = batch_indices.len();
                    let extra = probe_vector_shards(
                        engine,
                        principal,
                        shards,
                        &batch_indices,
                        prepared_vector,
                        top_k,
                        filter,
                        stage,
                    )
                    .boxed()
                    .await?;
                    let batch_raw_hits = extra.effective_raw_hits;
                    scanned = scanned.saturating_add(extra.scanned);
                    shard_maps.extend(extra.shard_maps);
                    merged_hits.extend(extra.hits);
                    merged_hits = merge_vector_hits(merged_hits, top_k);
                    planner.record_round(batch_len, batch_raw_hits);
                }
            }
            Ok::<_, Error>((merged_hits, shard_maps, scanned))
        }
        .boxed(),
    )
    .await?;

    let mut winning_records = BTreeMap::new();
    for hit in &merged_hits {
        if let Some(doc) = lookup_shard_doc(&shard_maps, &hit.key) {
            winning_records.insert(hit.key.clone(), doc.clone());
        }
    }
    Ok((merged_hits, winning_records, scanned))
}

fn merge_vector_hits(hits: Vec<SearchHit>, top_k: usize) -> Vec<SearchHit> {
    if top_k == 0 || hits.is_empty() {
        return Vec::new();
    }
    let tagged = hits
        .into_iter()
        .enumerate()
        .map(|(idx, hit)| (hit, idx))
        .collect();
    s3v_query::dedup_and_select_top_hits(
        tagged,
        top_k,
        s3v_query::SearchHitDedupOrder::ByDistanceThenRank,
    )
}

/// Stateless merged lexicographical pagination across all `K` shards using `after_key`,
/// bounding retained memory per request to at most `max_results + 1` records.
fn merge_shard_list_page(
    merged: &mut Vec<VersionedDocument>,
    page: Vec<VersionedDocument>,
    max_results: usize,
) {
    let limit = max_results.saturating_add(1);
    merged.extend(page);
    merged.sort_by(|a, b| a.document.key.cmp(&b.document.key));
    merged.dedup_by(|a, b| a.document.key == b.document.key);
    merged.truncate(limit);
}

pub(super) async fn list_vectors_sharded(
    engine: &Engine,
    principal: &Principal,
    record: &IndexRecord,
    after_key: &str,
    max_results: usize,
    segment_count: Option<u32>,
    segment_index: Option<u32>,
) -> ApiResult<(Vec<VersionedDocument>, bool)> {
    let shards = record.effective_shards().to_vec();
    let mut stream = futures::stream::iter(shards.into_iter().map(|shard_id| async move {
        let mut cut = engine.select_list_snapshot(principal, &shard_id).await?;
        cut.slot_cut = None;
        read_shard_list_page(
            engine,
            principal,
            &shard_id,
            &cut,
            after_key,
            max_results,
            segment_count,
            segment_index,
        )
        .await
    }))
    .buffer_unordered(shard_engine_op_fanout(engine));

    let mut merged = Vec::with_capacity(max_results.saturating_add(1));
    while let Some(page) = stream.try_next().await? {
        merge_shard_list_page(&mut merged, page, max_results);
    }
    let has_more = merged.len() > max_results;
    merged.truncate(max_results);
    Ok((merged, has_more))
}

#[allow(clippy::too_many_arguments)]
async fn read_shard_list_page(
    engine: &Engine,
    principal: &Principal,
    id: &IndexId,
    cut: &Snapshot,
    cursor: &str,
    max_results: usize,
    segment_count: Option<u32>,
    segment_index: Option<u32>,
) -> ApiResult<Vec<VersionedDocument>> {
    match (segment_count, segment_index) {
        (None, None) => Ok(engine
            .read_vector_page(principal, id, cut, cursor, max_results + 1)
            .await?),
        (Some(count), Some(index)) => {
            let batch_limit = (max_results + 1)
                .saturating_mul(count as usize)
                .clamp(max_results + 1, 512);
            let mut scan_cursor = cursor.to_owned();
            let mut collected = Vec::with_capacity(max_results + 1);
            loop {
                let batch = engine
                    .read_vector_page(principal, id, cut, &scan_cursor, batch_limit)
                    .await?;
                let batch_len = batch.len();
                let next_cursor = batch.last().map(|r| r.document.key.clone());
                for record in batch {
                    if key_in_segment(&record.document.key, count, index) {
                        collected.push(record);
                        if collected.len() > max_results {
                            break;
                        }
                    }
                }
                if collected.len() > max_results || batch_len < batch_limit {
                    break;
                }
                let Some(next) = next_cursor else {
                    break;
                };
                scan_cursor = next;
            }
            Ok(collected)
        }
        _ => Err(super::invalid(
            "segmentCount and segmentIndex must both be specified together",
        )),
    }
}

pub(super) async fn select_sharded_query_snapshots_for(
    engine: &Engine,
    principal: &Principal,
    record: &IndexRecord,
    consistency: ReadConsistency,
    allowed_shards: Option<&[usize]>,
) -> Result<(BTreeMap<usize, Snapshot>, u64)> {
    let shards = record.effective_shards();
    let targets: Vec<(usize, IndexId)> = shard_target_indices(shards.len(), allowed_shards)
        .into_iter()
        .map(|idx| (idx, shards[idx].clone()))
        .collect();
    if targets.is_empty() {
        return Ok((BTreeMap::new(), 0));
    }
    let _engine_permit = engine.admit_operation()?;
    let mut stream = futures::stream::iter(targets.into_iter().map(|(idx, shard_id)| async move {
        let (snapshot, age_ms) = engine
            .select_query_snapshot_admitted(principal, &shard_id, consistency)
            .await?;
        Ok::<_, Error>((idx, snapshot, age_ms))
    }))
    .buffer_unordered(SHARD_FANOUT_CONCURRENCY);

    let mut selected = BTreeMap::new();
    let mut max_age_ms = 0u64;
    while let Some((idx, snapshot, age_ms)) = stream.try_next().await? {
        selected.insert(idx, snapshot);
        max_age_ms = max_age_ms.max(age_ms);
    }
    Ok((selected, max_age_ms))
}

pub(super) async fn select_sharded_query_snapshots(
    engine: &Engine,
    principal: &Principal,
    record: &IndexRecord,
    consistency: ReadConsistency,
) -> Result<(Vec<Snapshot>, u64)> {
    let shard_len = record.effective_shards().len();
    let (selected, max_age_ms) =
        select_sharded_query_snapshots_for(engine, principal, record, consistency, None).await?;
    let snapshots = (0..shard_len)
        .map(|idx| {
            selected
                .get(&idx)
                .cloned()
                .expect("every shard snapshot selected")
        })
        .collect();
    Ok((snapshots, max_age_ms))
}

#[allow(clippy::too_many_arguments)]
async fn probe_vector_snapshots(
    engine: &Engine,
    targets: Vec<(IndexId, Snapshot)>,
    vector: &[f32],
    top_k: usize,
    filter: Option<&Filter>,
) -> Result<VectorProbeOutcome> {
    let targets: Vec<(IndexId, Snapshot)> = if let Some(active_filter) = filter {
        let compiled = s3v_format::checkpoint::CompiledPageFilter::compile(active_filter);
        if compiled.is_always_true() {
            targets
        } else {
            targets
                .into_iter()
                .filter(|(shard_id, cut)| {
                    !engine.shard_filter_definitely_empty_on_snapshot_compiled(
                        shard_id,
                        cut,
                        &compiled,
                        active_filter,
                    )
                })
                .collect()
        }
    } else {
        targets
    };
    let target_len = targets.len();
    if target_len == 0 {
        return Ok(VectorProbeOutcome::default());
    }
    let fanout = shard_cpu_fanout(engine);
    let results = if should_use_global_rerank(target_len) {
        let filtered = filter.is_some();
        let plan = GlobalRerankPlan::new(engine, target_len, top_k, filtered);
        let per_shard_gather = plan.per_shard_gather;
        let mut iter = targets.into_iter();
        let mut combined = Vec::with_capacity(target_len);
        while iter.len() > 0 {
            let chunk: Vec<(IndexId, Snapshot)> = iter.by_ref().take(plan.chunk_width).collect();
            let coordinator = plan.coordinator(chunk.len(), filtered);
            let chunk_res = futures::future::try_join_all(chunk.into_iter().enumerate().map(
                |(slot, (shard_id, cut))| {
                    let coordinator = Arc::clone(&coordinator);
                    async move {
                        let mut stage = VectorReadStage::default();
                        let query_fut = engine
                            .query_vector_documents_on_snapshot(
                                &shard_id, cut, vector, top_k, filter, &mut stage,
                            )
                            .boxed();
                        let (result, records) = s3v_query::snapshot::with_compact_rerank_override(
                            per_shard_gather,
                            s3v_query::snapshot::with_global_rerank_shard(
                                Arc::clone(&coordinator),
                                slot,
                                query_fut,
                            ),
                        )
                        .await?;
                        let effective_hits = result
                            .hits
                            .len()
                            .max(coordinator.slot_proven_count(slot).min(top_k));
                        Ok::<_, Error>((result.hits, records, effective_hits))
                    }
                    .boxed()
                },
            ))
            .boxed()
            .await?;
            combined.extend(chunk_res);
        }
        combined
    } else {
        let per_shard_rerank =
            sharded_per_shard_rerank(engine.compact_rerank().unwrap_or(128), target_len, top_k);
        futures::stream::iter(targets.into_iter().map(|(shard_id, cut)| {
            async move {
                let mut stage = VectorReadStage::default();
                let query_fut = engine
                    .query_vector_documents_on_snapshot(
                        &shard_id, cut, vector, top_k, filter, &mut stage,
                    )
                    .boxed();
                let (result, records) = match per_shard_rerank {
                    Some(rerank) => {
                        s3v_query::snapshot::with_compact_rerank_override(rerank, query_fut).await?
                    }
                    None => query_fut.await?,
                };
                let effective_hits = result.hits.len();
                Ok::<_, Error>((result.hits, records, effective_hits))
            }
            .boxed()
        }))
        .buffer_unordered(fanout)
        .try_collect::<Vec<_>>()
        .boxed()
        .await?
    };

    let mut all_hits = Vec::new();
    let mut shard_maps = Vec::with_capacity(target_len);
    let mut scanned_vectors = 0u64;
    let mut effective_raw_hits = 0usize;
    for (shard_hits, records, effective_hits) in results {
        scanned_vectors =
            scanned_vectors.saturating_add(records.len().max(shard_hits.len()) as u64);
        effective_raw_hits = effective_raw_hits.saturating_add(effective_hits);
        all_hits.extend(shard_hits);
        if !records.is_empty() {
            shard_maps.push(records);
        }
    }
    Ok(VectorProbeOutcome {
        hits: all_hits,
        shard_maps,
        scanned: scanned_vectors,
        effective_raw_hits,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_native_vector_outcome(
    merged_hits: Vec<SearchHit>,
    shard_maps: &[Arc<BTreeMap<String, VersionedDocument>>],
    scanned_vectors: u64,
    vector_len: usize,
    request: &NativeQueryRequest,
    need_docs: bool,
) -> Result<(Vec<NativeQueryHit>, QueryMeterStats)> {
    let mut returned_bytes = 0u64;
    let mut hits = Vec::with_capacity(merged_hits.len());
    for (idx, hit) in merged_hits.into_iter().enumerate() {
        if !hit.distance.is_finite() {
            return Err(Error::Invalid("computed distance is non-finite".into()));
        }
        let doc = if need_docs || !shard_maps.is_empty() {
            let found = lookup_shard_doc(shard_maps, &hit.key);
            if let Some(entry) = found {
                returned_bytes = returned_bytes
                    .saturating_add(crate::quota::document_bytes(&entry.document).unwrap_or(0));
            }
            if need_docs {
                Some(found.ok_or_else(|| Error::Corrupt("query member missing".into()))?)
            } else {
                None
            }
        } else {
            None
        };
        hits.push(NativeQueryHit {
            key: hit.key,
            score: hit.distance,
            distance: Some(hit.distance),
            lexical_rank: None,
            vector_rank: Some(idx + 1),
            vector_score: Some(1.0 / (1.0 + hit.distance.max(0.0))),
            lexical_score: None,
            vector: doc
                .filter(|_| request.include_vector)
                .map(|d| d.document.vector.clone()),
            metadata: doc
                .filter(|_| request.include_metadata)
                .map(|d| d.document.metadata.clone()),
            text: doc
                .filter(|_| request.include_text)
                .and_then(|d| d.document.text.clone()),
        });
    }
    Ok((
        hits,
        QueryMeterStats {
            scanned_vectors,
            lexical_docs_scored: 0,
            queried_bytes: (vector_len as u64)
                .saturating_mul(4)
                .saturating_add(returned_bytes),
        },
    ))
}

/// Execute a single `NativeQueryMode::Vector` request over only the routed shard subset,
/// expanding snapshot selection and probes to remaining shards only when filtered underfill
/// occurs.
#[allow(clippy::too_many_arguments)]
pub(super) async fn execute_native_vector_query_sharded_with_eligibility(
    api: &Api,
    principal: &Principal,
    record: &IndexRecord,
    routed_indices: Option<Vec<usize>>,
    initial_snapshots: BTreeMap<usize, Snapshot>,
    consistency: ReadConsistency,
    snapshot_age_ms: u64,
    eligibility: Option<ShardFilterEligibility>,
    request: NativeQueryRequest,
    facet_fields: Vec<String>,
    max_facet_buckets_per_field: usize,
) -> Result<(NativeQueryResponse, QueryMeterStats, Vec<usize>)> {
    let engine = &api.engine;
    let need_facets = !facet_fields.is_empty();
    let need_docs =
        request.include_vector || request.include_metadata || request.include_text || need_facets;
    let vector = request
        .vector
        .as_deref()
        .expect("validated vector query input");
    let mut snapshot_age_ms = snapshot_age_ms.max(
        eligibility
            .as_ref()
            .map_or(0, ShardFilterEligibility::skipped_max_age_ms),
    );
    if eligibility
        .as_ref()
        .is_some_and(ShardFilterEligibility::is_empty)
        || initial_snapshots.is_empty()
    {
        return Ok((
            NativeQueryResponse {
                mode: request.mode,
                metric: record.schema.metric,
                consistency,
                snapshot_age_ms,
                hits: Vec::new(),
                facets: BTreeMap::new(),
            },
            QueryMeterStats {
                scanned_vectors: 0,
                lexical_docs_scored: 0,
                queried_bytes: (vector.len() as u64).saturating_mul(4),
            },
            Vec::new(),
        ));
    }
    let shards = record.effective_shards();
    let mut probed_indices: Vec<usize> = initial_snapshots.keys().copied().collect();
    let targets: Vec<(IndexId, Snapshot)> = initial_snapshots
        .into_iter()
        .map(|(idx, cut)| (shards[idx].clone(), cut))
        .collect();
    let prepared = Arc::new(s3v_query::snapshot::PreparedVectorQuery::new(
        record.schema.metric,
        record.schema.dimension,
        vector,
    ));
    let (merged_hits, shard_maps, scanned_vectors, snapshot_age_ms) =
        s3v_query::snapshot::with_skip_matched_records(
            !need_docs,
            s3v_query::snapshot::with_prepared_vector_query(
                Arc::clone(&prepared),
                async {
                    let prepared_vector = prepared.vector();
                    let initial_probed = targets.len();
                    let initial = {
                        let _engine_permit = engine.admit_operation()?;
                        probe_vector_snapshots(
                            engine,
                            targets,
                            prepared_vector,
                            request.top_k,
                            request.filter.as_ref(),
                        )
                        .boxed()
                        .await?
                    };
                    let mut shard_maps = initial.shard_maps;
                    let mut scanned_vectors = initial.scanned;
                    let initial_raw_hits = initial.effective_raw_hits;
                    let mut merged_hits = merge_vector_hits(initial.hits, request.top_k);

                    if request.filter.is_some()
                        && let Some(routed) = routed_indices.as_deref()
                    {
                        let mut planner = FilteredExpansionPlanner::new(
                            api,
                            record,
                            None,
                            prepared_vector,
                            routed,
                            request.filter.as_ref(),
                            eligibility.as_ref(),
                            consistency,
                            &mut snapshot_age_ms,
                            initial_probed,
                            initial_raw_hits,
                        )
                        .await?;
                        while let Some(batch_indices) =
                            planner.next_batch(&merged_hits, request.top_k)
                        {
                            let (extra_snapshots, extra_age) = select_sharded_query_snapshots_for(
                                engine,
                                principal,
                                record,
                                consistency,
                                Some(&batch_indices),
                            )
                            .await?;
                            snapshot_age_ms = snapshot_age_ms.max(extra_age);
                            probed_indices.extend(extra_snapshots.keys().copied());
                            let batch_probed = extra_snapshots.len();
                            let extra_targets: Vec<(IndexId, Snapshot)> = extra_snapshots
                                .into_iter()
                                .map(|(idx, cut)| (shards[idx].clone(), cut))
                                .collect();
                            let extra = {
                                let _engine_permit = engine.admit_operation()?;
                                probe_vector_snapshots(
                                    engine,
                                    extra_targets,
                                    prepared_vector,
                                    request.top_k,
                                    request.filter.as_ref(),
                                )
                                .boxed()
                                .await?
                            };
                            let batch_raw_hits = extra.effective_raw_hits;
                            scanned_vectors = scanned_vectors.saturating_add(extra.scanned);
                            shard_maps.extend(extra.shard_maps);
                            merged_hits.extend(extra.hits);
                            merged_hits = merge_vector_hits(merged_hits, request.top_k);
                            planner.record_round(batch_probed, batch_raw_hits);
                        }
                    }
                    Ok::<_, Error>((merged_hits, shard_maps, scanned_vectors, snapshot_age_ms))
                }
                .boxed(),
            ),
        )
        .await?;

    let (hits, stats) = build_native_vector_outcome(
        merged_hits,
        &shard_maps,
        scanned_vectors,
        vector.len(),
        &request,
        need_docs,
    )?;
    let facets = compute_facets(&facet_fields, max_facet_buckets_per_field, &hits, |key| {
        lookup_shard_doc(&shard_maps, key)
    })?;

    Ok((
        NativeQueryResponse {
            mode: request.mode,
            metric: record.schema.metric,
            consistency,
            snapshot_age_ms,
            hits,
            facets,
        },
        stats,
        probed_indices,
    ))
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) async fn execute_native_vector_query_sharded(
    api: &Api,
    principal: &Principal,
    record: &IndexRecord,
    routed_indices: Option<Vec<usize>>,
    initial_snapshots: BTreeMap<usize, Snapshot>,
    consistency: ReadConsistency,
    snapshot_age_ms: u64,
    request: NativeQueryRequest,
    facet_fields: Vec<String>,
    max_facet_buckets_per_field: usize,
) -> Result<(NativeQueryResponse, QueryMeterStats, Vec<usize>)> {
    execute_native_vector_query_sharded_with_eligibility(
        api,
        principal,
        record,
        routed_indices,
        initial_snapshots,
        consistency,
        snapshot_age_ms,
        None,
        request,
        facet_fields,
        max_facet_buckets_per_field,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn execute_native_query_sharded(
    api: &Api,
    record: &IndexRecord,
    snapshots: &[Snapshot],
    consistency: ReadConsistency,
    snapshot_age_ms: u64,
    request: NativeQueryRequest,
    text_fields: Option<BTreeMap<String, f64>>,
    facet_fields: Vec<String>,
    max_facet_buckets_per_field: usize,
) -> Result<(NativeQueryResponse, QueryMeterStats)> {
    let engine = &api.engine;
    let need_facets = !facet_fields.is_empty();
    let need_docs =
        request.include_vector || request.include_metadata || request.include_text || need_facets;
    let shards = record.effective_shards();
    let shard_len = shards.len();
    let (hits, shard_maps, stats) = match request.mode {
        NativeQueryMode::Vector => {
            let vector = request
                .vector
                .as_deref()
                .expect("validated vector query input");
            let eligibility = ShardFilterEligibility::from_snapshots(
                engine,
                shards,
                snapshots,
                request.filter.as_ref(),
            );
            if eligibility
                .as_ref()
                .is_some_and(ShardFilterEligibility::is_empty)
            {
                let (hits, stats) = build_native_vector_outcome(
                    Vec::new(),
                    &[],
                    0,
                    vector.len(),
                    &request,
                    need_docs,
                )?;
                return Ok((
                    NativeQueryResponse {
                        mode: request.mode,
                        metric: record.schema.metric,
                        consistency,
                        snapshot_age_ms,
                        hits,
                        facets: BTreeMap::new(),
                    },
                    stats,
                ));
            }
            let prepared = Arc::new(s3v_query::snapshot::PreparedVectorQuery::new(
                record.schema.metric,
                record.schema.dimension,
                vector,
            ));
            let (routed_indices, routed_tree) = resolve_global_tree_routes_with_eligibility(
                api,
                record,
                vector,
                request.filter.is_some(),
                eligibility.as_ref(),
            )
            .await?;
            let initial_indices = shard_target_indices(shard_len, routed_indices.as_deref());
            let targets: Vec<(IndexId, Snapshot)> = initial_indices
                .into_iter()
                .map(|idx| (shards[idx].clone(), snapshots[idx].clone()))
                .collect();
            let (merged_hits, shard_maps, scanned_vectors) =
                s3v_query::snapshot::with_skip_matched_records(
                    !need_docs,
                    s3v_query::snapshot::with_prepared_vector_query(
                        Arc::clone(&prepared),
                        async {
                            let prepared_vector = prepared.vector();
                            let initial_probed = targets.len();
                            let initial = probe_vector_snapshots(
                                engine,
                                targets,
                                prepared_vector,
                                request.top_k,
                                request.filter.as_ref(),
                            )
                            .boxed()
                            .await?;
                            let mut shard_maps = initial.shard_maps;
                            let mut scanned_vectors = initial.scanned;
                            let initial_raw_hits = initial.effective_raw_hits;
                            let mut merged_hits = merge_vector_hits(initial.hits, request.top_k);

                            if request.filter.is_some()
                                && let Some(routed) = routed_indices.as_deref()
                            {
                                let mut ignored_age = 0u64;
                                let mut planner = FilteredExpansionPlanner::new(
                                    api,
                                    record,
                                    routed_tree.as_deref(),
                                    prepared_vector,
                                    routed,
                                    request.filter.as_ref(),
                                    eligibility.as_ref(),
                                    consistency,
                                    &mut ignored_age,
                                    initial_probed,
                                    initial_raw_hits,
                                )
                                .await?;
                                while let Some(batch_indices) =
                                    planner.next_batch(&merged_hits, request.top_k)
                                {
                                    let batch_probed = batch_indices.len();
                                    let extra_targets: Vec<(IndexId, Snapshot)> = batch_indices
                                        .iter()
                                        .map(|&idx| (shards[idx].clone(), snapshots[idx].clone()))
                                        .collect();
                                    let extra = probe_vector_snapshots(
                                        engine,
                                        extra_targets,
                                        prepared_vector,
                                        request.top_k,
                                        request.filter.as_ref(),
                                    )
                                    .boxed()
                                    .await?;
                                    let batch_raw_hits = extra.effective_raw_hits;
                                    scanned_vectors = scanned_vectors.saturating_add(extra.scanned);
                                    shard_maps.extend(extra.shard_maps);
                                    merged_hits.extend(extra.hits);
                                    merged_hits = merge_vector_hits(merged_hits, request.top_k);
                                    planner.record_round(batch_probed, batch_raw_hits);
                                }
                            }
                            Ok::<_, Error>((merged_hits, shard_maps, scanned_vectors))
                        }
                        .boxed(),
                    ),
                )
                .await?;

            let (hits, stats) = build_native_vector_outcome(
                merged_hits,
                &shard_maps,
                scanned_vectors,
                vector.len(),
                &request,
                need_docs,
            )?;
            (hits, shard_maps, stats)
        }
        NativeQueryMode::Lexical => {
            #[cfg(not(feature = "lexical-search"))]
            {
                let _ = (
                    shard_len,
                    shards,
                    snapshots,
                    &text_fields,
                    &facet_fields,
                    need_docs,
                );
                return Err(Error::Unsupported(
                    "lexical search is disabled in this build",
                ));
            }
            #[cfg(feature = "lexical-search")]
            {
                let text_query = request
                    .text_query
                    .as_deref()
                    .expect("validated lexical query input");
                let text_fields_ref = text_fields.as_ref();
                let mut stream =
                    futures::stream::iter(
                        shards.iter().cloned().zip(snapshots.iter().cloned()).map(
                            |(shard_id, cut)| {
                                let filter = request.filter.as_ref();
                                async move {
                                    let (result, shard_docs) = engine
                                        .lexical_snapshot_observed(
                                            &shard_id,
                                            cut,
                                            text_query,
                                            request.top_k,
                                            filter,
                                            text_fields_ref,
                                            need_docs,
                                        )
                                        .await?;
                                    Ok::<_, Error>((result.lexical_stats, result.hits, shard_docs))
                                }
                            },
                        ),
                    )
                    .buffer_unordered(shard_cpu_fanout(engine));

                let mut per_shard = Vec::with_capacity(shard_len);
                let mut shard_maps = Vec::with_capacity(shard_len);
                while let Some((stats, shard_hits, shard_docs)) = stream.try_next().await? {
                    per_shard.push((stats, shard_hits));
                    if !shard_docs.is_empty() {
                        shard_maps.push(Arc::new(shard_docs));
                    }
                }

                let merged_lexical =
                    crate::text::merge_sharded_lexical_hits(per_shard, request.top_k);
                let lexical_docs_scored = merged_lexical.len() as u64;
                let mut doc_bytes = 0u64;
                let hits = merged_lexical
                    .into_iter()
                    .enumerate()
                    .map(|(idx, hit)| {
                        let doc = if need_docs {
                            let found = lookup_shard_doc(&shard_maps, &hit.key);
                            if let Some(entry) = found {
                                doc_bytes = doc_bytes.saturating_add(
                                    crate::quota::document_bytes(&entry.document).unwrap_or(0),
                                );
                            }
                            found
                        } else {
                            None
                        };
                        NativeQueryHit {
                            key: hit.key,
                            score: hit.score,
                            distance: None,
                            lexical_rank: Some(idx + 1),
                            vector_rank: None,
                            vector_score: None,
                            lexical_score: Some(hit.score),
                            vector: doc
                                .filter(|_| request.include_vector)
                                .map(|d| d.document.vector.clone()),
                            metadata: doc
                                .filter(|_| request.include_metadata)
                                .map(|d| d.document.metadata.clone()),
                            text: doc
                                .filter(|_| request.include_text)
                                .and_then(|d| d.document.text.clone()),
                        }
                    })
                    .collect();
                (
                    hits,
                    shard_maps,
                    QueryMeterStats {
                        scanned_vectors: 0,
                        lexical_docs_scored,
                        queried_bytes: (text_query.len() as u64).saturating_add(doc_bytes),
                    },
                )
            }
        }
        NativeQueryMode::Hybrid => {
            #[cfg(not(feature = "lexical-search"))]
            {
                let _ = (
                    shard_len,
                    shards,
                    snapshots,
                    &text_fields,
                    &facet_fields,
                    need_docs,
                );
                return Err(Error::Unsupported(
                    "hybrid search is disabled in this build",
                ));
            }
            #[cfg(feature = "lexical-search")]
            {
                let vector = request
                    .vector
                    .as_deref()
                    .expect("validated hybrid vector input");
                let text_query = request
                    .text_query
                    .as_deref()
                    .expect("validated hybrid text input");
                let text_fields_ref = text_fields.as_ref();
                let prepared = Arc::new(s3v_query::snapshot::PreparedVectorQuery::new(
                    record.schema.metric,
                    record.schema.dimension,
                    vector,
                ));
                let vector_eligibility = ShardFilterEligibility::from_snapshots(
                    engine,
                    shards,
                    snapshots,
                    request.filter.as_ref(),
                );
                let (routed_indices, routed_tree) = resolve_global_tree_routes_with_eligibility(
                    api,
                    record,
                    vector,
                    request.filter.is_some(),
                    vector_eligibility.as_ref(),
                )
                .await?;
                let (merged_lexical, merged_vector, shard_maps) =
                    s3v_query::snapshot::with_skip_matched_records(
                        !need_docs,
                        s3v_query::snapshot::with_prepared_vector_query(
                            Arc::clone(&prepared),
                            async {
                                let prepared_vector = prepared.vector();
                                let mut stream = futures::stream::iter((0..shard_len).map(|idx| {
                                    let shard_id = shards[idx].clone();
                                    let cut_lex = snapshots[idx].clone();
                                    let cut_vec = cut_lex.clone();
                                    let shard_id_vec = shard_id.clone();
                                    let filter = request.filter.as_ref();
                                    let run_vec =
                                        vector_eligibility.as_ref().is_none_or(|e| e.allows(idx))
                                            && routed_indices.as_deref().is_none_or(|indices| {
                                                indices.binary_search(&idx).is_ok()
                                            });
                                    async move {
                                        let lex_fut = engine.lexical_snapshot_observed(
                                            &shard_id,
                                            cut_lex,
                                            text_query,
                                            request.top_k,
                                            filter,
                                            text_fields_ref,
                                            need_docs,
                                        );
                                        let vec_fut = async move {
                                            if !run_vec {
                                                return Ok((Vec::new(), None));
                                            }
                                            let mut stage = VectorReadStage::default();
                                            let (res, docs) = engine
                                                .query_vector_documents_on_snapshot(
                                                    &shard_id_vec,
                                                    cut_vec,
                                                    prepared_vector,
                                                    request.top_k,
                                                    filter,
                                                    &mut stage,
                                                )
                                                .await?;
                                            Ok::<_, Error>((res.hits, Some(docs)))
                                        };
                                        let ((lex_res, lex_docs), (vec_hits, vec_docs)) =
                                            tokio::try_join!(lex_fut, vec_fut)?;
                                        Ok::<_, Error>((
                                            lex_res.lexical_stats,
                                            lex_res.hits,
                                            lex_docs,
                                            vec_hits,
                                            vec_docs,
                                        ))
                                    }
                                }))
                                .buffer_unordered(
                                    (engine.cpu_tasks() / 2).clamp(1, SHARD_FANOUT_CONCURRENCY),
                                );

                                let mut shard_lexical = Vec::with_capacity(shard_len);
                                let mut all_vector_hits = Vec::new();
                                let mut initial_vec_probed = 0usize;
                                let mut shard_maps = Vec::with_capacity(shard_len * 2);
                                while let Some((stats, lex_hits, lex_docs, vec_hits, vec_docs)) =
                                    stream.try_next().await?
                                {
                                    shard_lexical.push((stats, lex_hits));
                                    all_vector_hits.extend(vec_hits);
                                    if !lex_docs.is_empty() {
                                        shard_maps.push(Arc::new(lex_docs));
                                    }
                                    if let Some(vec_docs) = vec_docs {
                                        initial_vec_probed += 1;
                                        if !vec_docs.is_empty() {
                                            shard_maps.push(vec_docs);
                                        }
                                    }
                                }

                                let merged_lexical = crate::text::merge_sharded_lexical_hits(
                                    shard_lexical,
                                    request.top_k,
                                );
                                let initial_vec_raw_hits = all_vector_hits.len();
                                let mut merged_vector =
                                    merge_vector_hits(all_vector_hits, request.top_k);
                                if request.filter.is_some()
                                    && let Some(routed) = routed_indices.as_deref()
                                {
                                    let mut ignored_age = 0u64;
                                    let mut planner = FilteredExpansionPlanner::new(
                                        api,
                                        record,
                                        routed_tree.as_deref(),
                                        prepared_vector,
                                        routed,
                                        request.filter.as_ref(),
                                        vector_eligibility.as_ref(),
                                        consistency,
                                        &mut ignored_age,
                                        initial_vec_probed,
                                        initial_vec_raw_hits,
                                    )
                                    .await?;
                                    while let Some(batch_indices) =
                                        planner.next_batch(&merged_vector, request.top_k)
                                    {
                                        let batch_probed = batch_indices.len();
                                        let extra_targets: Vec<(IndexId, Snapshot)> = batch_indices
                                            .iter()
                                            .map(|&idx| {
                                                (shards[idx].clone(), snapshots[idx].clone())
                                            })
                                            .collect();
                                        let extra = probe_vector_snapshots(
                                            engine,
                                            extra_targets,
                                            prepared_vector,
                                            request.top_k,
                                            request.filter.as_ref(),
                                        )
                                        .boxed()
                                        .await?;
                                        let batch_raw_hits = extra.effective_raw_hits;
                                        shard_maps.extend(extra.shard_maps);
                                        merged_vector.extend(extra.hits);
                                        merged_vector =
                                            merge_vector_hits(merged_vector, request.top_k);
                                        planner.record_round(batch_probed, batch_raw_hits);
                                    }
                                }
                                Ok::<_, Error>((merged_lexical, merged_vector, shard_maps))
                            }
                            .boxed(),
                        ),
                    )
                    .await?;
                let fused_hits = crate::text::fuse_with_strategy(
                    &merged_lexical,
                    &merged_vector,
                    request.top_k,
                    request.fusion,
                )?;
                let mut doc_bytes = 0u64;
                let scanned_vectors = fused_hits
                    .iter()
                    .filter(|h| h.vector_rank.is_some())
                    .count() as u64;
                let lexical_docs_scored = fused_hits
                    .iter()
                    .filter(|h| h.lexical_rank.is_some())
                    .count() as u64;
                let hits = fused_hits
                    .into_iter()
                    .map(|hit| {
                        let doc = if need_docs || !shard_maps.is_empty() {
                            let found = lookup_shard_doc(&shard_maps, &hit.key);
                            if let Some(entry) = found {
                                doc_bytes = doc_bytes.saturating_add(
                                    crate::quota::document_bytes(&entry.document).unwrap_or(0),
                                );
                            }
                            if need_docs { found } else { None }
                        } else {
                            None
                        };
                        NativeQueryHit {
                            key: hit.key,
                            score: hit.score,
                            distance: hit.vector_distance,
                            lexical_rank: hit.lexical_rank,
                            vector_rank: hit.vector_rank,
                            vector_score: hit.vector_score,
                            lexical_score: hit.lexical_score,
                            vector: doc
                                .filter(|_| request.include_vector)
                                .map(|d| d.document.vector.clone()),
                            metadata: doc
                                .filter(|_| request.include_metadata)
                                .map(|d| d.document.metadata.clone()),
                            text: doc
                                .filter(|_| request.include_text)
                                .and_then(|d| d.document.text.clone()),
                        }
                    })
                    .collect();
                (
                    hits,
                    shard_maps,
                    QueryMeterStats {
                        scanned_vectors,
                        lexical_docs_scored,
                        queried_bytes: (vector.len() as u64)
                            .saturating_mul(4)
                            .saturating_add(text_query.len() as u64)
                            .saturating_add(doc_bytes),
                    },
                )
            }
        }
    };

    let facets = compute_facets(&facet_fields, max_facet_buckets_per_field, &hits, |key| {
        lookup_shard_doc(&shard_maps, key)
    })?;

    Ok((
        NativeQueryResponse {
            mode: request.mode,
            metric: record.schema.metric,
            consistency,
            snapshot_age_ms,
            hits,
            facets,
        },
        stats,
    ))
}

#[cfg(test)]
mod tests {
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
        merge_shard_list_page(
            &mut merged,
            vec![doc("k-05", 1), doc("k-02", 2), doc("k-08", 3)],
            3,
        );
        assert_eq!(merged.len(), 3);
        // Interleaved and duplicate keys across subsequent pages must stay bounded at max_results + 1 = 4.
        merge_shard_list_page(
            &mut merged,
            vec![doc("k-02", 9), doc("k-01", 4), doc("k-04", 5)],
            3,
        );
        assert_eq!(merged.len(), 4);
        let keys: Vec<&str> = merged.iter().map(|d| d.document.key.as_str()).collect();
        assert_eq!(keys, vec!["k-01", "k-02", "k-04", "k-05"]);

        merge_shard_list_page(&mut merged, vec![doc("k-03", 6), doc("k-00", 7)], 3);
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
                            metadata: BTreeMap::from([(
                                "rare".to_string(),
                                serde_json::json!(rarity),
                            )]),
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

        assert_eq!(progressive_expansion_wave_sizes(0, 4), Vec::<usize>::new());
        assert_eq!(progressive_expansion_wave_sizes(5, 4), vec![5]);
        assert_eq!(
            progressive_expansion_wave_sizes(150, 4),
            vec![8, 16, 32, 64, 30]
        );
        assert_eq!(
            progressive_expansion_wave_sizes(200, 16),
            vec![16, 32, 64, 64, 24]
        );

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
            let plan =
                GlobalRerankPlan::new(&plan_engine, case.target_len, case.top_k, case.filtered);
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
        let empty_elig = ShardFilterEligibility::from_eventual_cache(
            &engine,
            &shards,
            10_000,
            Some(&zero_filter),
        )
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
        let strong_elig = ShardFilterEligibility::from_snapshots(
            &engine,
            &shards,
            &strong_snaps,
            Some(&zero_filter),
        )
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
            schema,
            created_at_ms: 1,
            non_filterable_metadata_keys: Vec::new(),
            tags: BTreeMap::new(),
        };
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
        let refreshed_elig = ShardFilterEligibility::from_eventual_cache(
            &engine,
            &shards,
            30_000,
            Some(&alpha_filter),
        )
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
        let post_cp_elig = ShardFilterEligibility::from_eventual_cache(
            &engine,
            &shards,
            30_000,
            Some(&alpha_filter),
        )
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
            let (strong_snaps, _) = select_sharded_query_snapshots(
                &engine,
                &principal,
                &record,
                ReadConsistency::Strong,
            )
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
                schema: schema.clone(),
                created_at_ms: 1,
                non_filterable_metadata_keys: Vec::new(),
                tags: BTreeMap::new(),
            };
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

            let (strong_snaps, _) = select_sharded_query_snapshots(
                &engine,
                &principal,
                &record,
                ReadConsistency::Strong,
            )
            .await
            .unwrap();
            let st_probe = probe_vector_snapshots(
                &engine,
                shards.into_iter().zip(strong_snaps).collect(),
                &query,
                4,
                Some(&filter),
            )
            .await
            .expect("strong filtered multi-wave search must not trigger capacity error");
            assert_eq!(st_probe.hits.len(), 4, "cpu_tasks={cpu_tasks}");
            assert_eq!(st_probe.hits[0].key, "s0-d0000");
        }
    }
}
