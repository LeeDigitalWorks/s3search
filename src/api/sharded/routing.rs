pub(super) use super::planner::normalize_l0_centroid_distance;
pub(in crate::api) use super::planner::{global_rerank_limits, sharded_per_shard_rerank};
#[cfg(test)]
pub(super) use super::planner::{remaining_shard_indices, should_expand_filtered_wave};
use super::{
    planner::{
        ExpansionBatchPolicy, FlatExpansionPlan, InitialRouteDecision, RerankBudgetInput,
        RerankBudgetPlan, decide_initial_routes, finalize_tree_routes,
    },
    probing::{
        ShardDeferredContext, ShardHitPayload, VectorProbeOutcome, merge_sharded_hit_payloads,
        prune_unreferenced_deferred_contexts,
    },
    shard_cpu_fanout, shard_engine_op_fanout, shard_snapshot_fanout, shard_target_indices,
    should_use_global_rerank,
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
    super::planner::remaining_shard_indices(shards.len(), routed)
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
    freshness_proof: Option<&crate::checkpoint::snapshot_freshness::VerifiedIndexFreshnessProof>,
    consistency: ReadConsistency,
    snapshot_age_ms: &mut u64,
) -> Result<Vec<(usize, f64)>> {
    let shards = record.effective_shards();
    if let Some(elig) = eligibility {
        if elig.eligible_count() == 0 {
            return Ok(Vec::new());
        }
        if routed.len() == elig.eligible_count()
            && routed.windows(2).all(|w| w[0] < w[1])
            && routed.iter().all(|&idx| elig.allows(idx))
        {
            return Ok(Vec::new());
        }
    }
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
        let verified_proof = freshness_proof.filter(|p| {
            p.binding == Api::freshness_binding_for_record(record)
                && p.incarnation == Api::freshness_incarnation_for_record(record)
        });
        let compiled = s3v_format::checkpoint::CompiledPageFilter::compile(active_filter);
        let max_age = std::time::Duration::from_millis(max_staleness_ms);
        let indices: Vec<usize> = remaining.iter().map(|&(idx, _)| idx).collect();
        let (_, now, verified) = api
            .engine
            .shards_filter_definitely_empty_cached_eventual_batch_with_proof(
                shards,
                &indices,
                max_staleness_ms,
                &compiled,
                active_filter,
                verified_proof,
            );
        let mut cursor = verified.into_iter();
        remaining.retain(|_| match cursor.next().flatten() {
            Some(effective_verified_at) => {
                let elapsed = now.saturating_duration_since(effective_verified_at);
                if elapsed > max_age {
                    return true;
                }
                *snapshot_age_ms = (*snapshot_age_ms).max(elapsed.as_millis() as u64);
                false
            }
            None => true,
        });
    }
    Ok(remaining)
}

pub(super) struct ExpansionFoldTarget<'a> {
    pub(super) merged_payloads: &'a mut Vec<ShardHitPayload>,
    pub(super) deferred_contexts: &'a mut Vec<Option<ShardDeferredContext>>,
    pub(super) scanned: Option<&'a mut u64>,
    pub(super) prune_metric_engine: Option<&'a Engine>,
}

pub(super) struct FilteredExpansionPlanner {
    pub(super) plan: FlatExpansionPlan,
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
        Self::new_with_freshness_proof(
            api,
            record,
            cached_tree,
            vector,
            routed,
            filter,
            eligibility,
            None,
            consistency,
            snapshot_age_ms,
            initial_probed,
            initial_raw_hits,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) async fn new_with_freshness_proof(
        api: &Api,
        record: &IndexRecord,
        cached_tree: Option<&crate::checkpoint::LoadedGlobalReadTree>,
        vector: &[f32],
        routed: &[usize],
        filter: Option<&Filter>,
        eligibility: Option<&ShardFilterEligibility>,
        freshness_proof: Option<
            &crate::checkpoint::snapshot_freshness::VerifiedIndexFreshnessProof,
        >,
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
            freshness_proof,
            consistency,
            snapshot_age_ms,
        )
        .await?;
        let policy =
            ExpansionBatchPolicy::for_flat(initial_probed, shard_snapshot_fanout(&api.engine));
        Ok(Self {
            plan: FlatExpansionPlan::new(remaining, policy, initial_probed, initial_raw_hits),
        })
    }

    pub(super) fn next_batch(
        &mut self,
        merged_payloads: &[ShardHitPayload],
        top_k: usize,
    ) -> Option<Vec<usize>> {
        let curr_kth_dist = merged_payloads.last().map(|p| p.search_hit().distance);
        self.plan
            .next_batch(merged_payloads.len(), curr_kth_dist, top_k)
    }

    pub(super) fn begin_round(
        &mut self,
        merged_payloads: &[ShardHitPayload],
        top_k: usize,
        record_explain_round: bool,
    ) -> Option<Vec<usize>> {
        let batch = self.next_batch(merged_payloads, top_k)?;
        if record_explain_round {
            s3v_query::snapshot::explain::record_expansion_round();
        }
        Some(batch)
    }

    pub(super) fn fold_round(
        &mut self,
        target: &mut ExpansionFoldTarget<'_>,
        top_k: usize,
        round_probed: usize,
        extra: VectorProbeOutcome,
    ) {
        let batch_raw_hits = extra.effective_raw_hits;
        if let Some(scanned) = target.scanned.as_deref_mut() {
            *scanned = scanned.saturating_add(extra.scanned);
        }
        target.merged_payloads.extend(extra.payloads);
        let current = std::mem::take(target.merged_payloads);
        *target.merged_payloads = merge_sharded_hit_payloads(current, top_k);
        let pruned =
            prune_unreferenced_deferred_contexts(target.deferred_contexts, target.merged_payloads);
        if let Some(engine) = target.prune_metric_engine {
            engine.metrics().observe_sharded_pruned_contexts(pruned);
        }
        self.record_round(round_probed, batch_raw_hits, extra.probed_shards);
    }

    pub(super) fn record_round(
        &mut self,
        round_probed: usize,
        round_raw_hits: usize,
        round_actually_probed: usize,
    ) {
        self.plan
            .record_round(round_probed, round_raw_hits, round_actually_probed);
    }
}

/// Precomputed per-query shard eligibility after summary-based negative pruning.
/// Distinguishes a proven-empty shard set (`eligible_count == 0`) from an absent
/// `GlobalReadTree` so proven-empty queries short-circuit without falling back to
/// exhaustive probing.
pub(in crate::api) struct ShardFilterEligibility {
    pub(super) bits: Arc<s3v_format::ShardBitSet>,
    sparse_eligible: Option<Arc<[usize]>>,
    shard_count: usize,
    eligible_count: usize,
    skipped_max_age_ms: u64,
}

impl ShardFilterEligibility {
    pub(in crate::api) fn from_cached_parts(
        bits: Arc<s3v_format::ShardBitSet>,
        sparse_eligible: Arc<[usize]>,
        shard_count: usize,
        eligible_count: usize,
        skipped_max_age_ms: u64,
    ) -> Self {
        Self {
            bits,
            sparse_eligible: Some(sparse_eligible),
            shard_count,
            eligible_count,
            skipped_max_age_ms,
        }
    }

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
            bits: Arc::new(bits),
            sparse_eligible: None,
            shard_count,
            eligible_count,
            skipped_max_age_ms,
        }
    }

    /// Evaluates negative filter pruning through a [`VerifiedGroupDirectoryView`]
    /// and bounded [`crate::api::FilterEligibilityCache`].
    ///
    /// On cache hit, returns in `O(filter + eligible)` with zero per-member peeks
    /// and dynamically checks `oldest_excluded_fetched_at` against `max_age`.
    /// On cache miss, checks groups in `O(groups)` using precomputed freshness
    /// certificates and inspects individual members ONLY for surviving or
    /// unverified groups (`O(groups + surviving)`).
    ///
    /// Returns `None` (fail closed) on binding mismatch, uncanonicalizable filter,
    /// all-unverified view, or concurrent `content_epoch` change during miss eval.
    pub(in crate::api) fn from_verified_view_and_cache_with_freshness_proof(
        engine: &Engine,
        shards: &[IndexId],
        max_staleness_ms: u64,
        filter: &Filter,
        view: &crate::checkpoint::group_directory::VerifiedGroupDirectoryView,
        cache: &crate::api::FilterEligibilityCache,
        freshness_proof: Option<
            &crate::checkpoint::snapshot_freshness::VerifiedIndexFreshnessProof,
        >,
    ) -> Option<(Self, Option<std::time::Instant>)> {
        let dir = view.directory.as_ref();
        if view.binding.shard_count != shards.len() || !dir.matches_binding(&view.binding) {
            return None;
        }
        let canonical_filter = s3v_query::snapshot::canonicalize_filter(filter)?;
        let key = crate::api::FilterEligibilityCacheKey {
            tenant: view.binding.tenant.clone(),
            logical_index: view.binding.logical_index.clone(),
            publish_seq: view.publish_seq,
            content_epoch: view.content_epoch,
            eviction_epoch: view.eviction_epoch,
            canonical_filter,
        };
        let max_age = std::time::Duration::from_millis(max_staleness_ms);
        let now = std::time::Instant::now();
        if let Some(hit) = cache.lookup(&key, max_age, now) {
            if engine.eventual_snapshot_content_epoch() != view.content_epoch {
                return None;
            }
            return Some(hit);
        }

        let group_result =
            crate::checkpoint::group_directory::evaluate_group_eligibility_with_certs(
                view, filter, max_age, now,
            );
        let group_checks = dir.groups().len() as u64;
        let all_unverified = !group_result.verdicts.is_empty()
            && group_result.verdicts.iter().all(|v| {
                matches!(
                    v,
                    crate::checkpoint::GroupEligibilityVerdict::Eligible(
                        crate::checkpoint::GroupFallbackReason::StaleOrUnverifiedMember
                            | crate::checkpoint::GroupFallbackReason::TtlExpired
                            | crate::checkpoint::GroupFallbackReason::BindingMismatch
                            | crate::checkpoint::GroupFallbackReason::CorruptOrInvalid
                    )
                )
            });
        if all_unverified {
            cache.record_miss(group_checks, 0);
            return None;
        }

        let compiled = s3v_format::checkpoint::CompiledPageFilter::compile(filter);
        let mut bits = s3v_format::ShardBitSet::new(shards.len());
        let mut sparse = Vec::new();
        let mut oldest_excluded: Option<std::time::Instant> = None;
        let mut fallback_indices = Vec::new();
        for ((group, verdict), cert) in dir
            .groups()
            .iter()
            .zip(group_result.verdicts.iter())
            .zip(view.group_certs.iter())
        {
            if *verdict == crate::checkpoint::GroupEligibilityVerdict::ProvenEmpty {
                let Some(group_oldest) = cert.oldest_fetched_at else {
                    cache.record_miss(group_checks, 0);
                    return None;
                };
                oldest_excluded = Some(match oldest_excluded {
                    Some(existing) => existing.min(group_oldest),
                    None => group_oldest,
                });
            } else {
                fallback_indices
                    .extend(group.shards.iter().map(|&shard_ord| usize::from(shard_ord)));
            }
        }
        let member_peeks = fallback_indices.len() as u64;
        let (locked_content_epoch, eval_now, fallback_verified) = if fallback_indices.is_empty() {
            (view.content_epoch, now, Vec::new())
        } else {
            engine.shards_filter_definitely_empty_cached_eventual_batch_with_proof(
                shards,
                &fallback_indices,
                max_staleness_ms,
                &compiled,
                filter,
                freshness_proof,
            )
        };
        cache.record_miss(group_checks, member_peeks);

        // Fail closed if the snapshot cache changed before or during fallback evaluation.
        if locked_content_epoch != view.content_epoch
            || engine.eventual_snapshot_content_epoch() != view.content_epoch
        {
            return None;
        }
        for (idx, maybe_fetched_at) in fallback_indices.into_iter().zip(fallback_verified) {
            if let Some(fetched_at) = maybe_fetched_at {
                oldest_excluded = Some(match oldest_excluded {
                    Some(existing) => existing.min(fetched_at),
                    None => fetched_at,
                });
            } else {
                bits.insert(idx);
                sparse.push(idx);
            }
        }
        let eligible_count = sparse.len();
        let skipped_max_age_ms = if eligible_count < shards.len() {
            let oldest = oldest_excluded?;
            let elapsed = eval_now.saturating_duration_since(oldest);
            if elapsed > max_age {
                return None;
            }
            elapsed.as_millis() as u64
        } else {
            0
        };
        let bits = Arc::new(bits);
        let sparse_eligible: Arc<[usize]> = Arc::from(sparse.into_boxed_slice());
        cache.insert(
            key,
            crate::api::CachedFilterEligibility {
                eligible_bits: Arc::clone(&bits),
                sparse_eligible: Arc::clone(&sparse_eligible),
                shard_count: shards.len(),
                eligible_count,
                oldest_excluded_fetched_at: oldest_excluded,
                charged_bytes: 0,
            },
        );
        Some((
            Self {
                bits,
                sparse_eligible: Some(sparse_eligible),
                shard_count: shards.len(),
                eligible_count,
                skipped_max_age_ms,
            },
            oldest_excluded,
        ))
    }

    #[cfg(test)]
    pub(in crate::api) fn from_eventual_cache(
        engine: &Engine,
        shards: &[IndexId],
        max_staleness_ms: u64,
        filter: Option<&Filter>,
    ) -> Option<Self> {
        Self::from_eventual_cache_with_proof(engine, shards, max_staleness_ms, filter, None)
    }

    pub(in crate::api) fn from_eventual_cache_with_proof(
        engine: &Engine,
        shards: &[IndexId],
        max_staleness_ms: u64,
        filter: Option<&Filter>,
        freshness_proof: Option<
            &crate::checkpoint::snapshot_freshness::VerifiedIndexFreshnessProof,
        >,
    ) -> Option<Self> {
        let active_filter = filter?;
        let compiled = s3v_format::checkpoint::CompiledPageFilter::compile(active_filter);
        let max_age = std::time::Duration::from_millis(max_staleness_ms);
        let indices: Vec<usize> = (0..shards.len()).collect();
        let (_, now, verified) = engine
            .shards_filter_definitely_empty_cached_eventual_batch_with_proof(
                shards,
                &indices,
                max_staleness_ms,
                &compiled,
                active_filter,
                freshness_proof,
            );
        Some(Self::from_predicate(shards.len(), |idx| {
            let effective_verified_at = verified[idx]?;
            let elapsed = now.saturating_duration_since(effective_verified_at);
            (elapsed <= max_age).then_some(elapsed.as_millis() as u64)
        }))
    }

    /// Evaluates negative filter pruning using an optional cached [`GroupDirectory`]
    /// before falling back per-group to per-shard summary checks.
    ///
    /// Groups returning `GroupEligibilityVerdict::ProvenEmpty` exclude all member
    /// shards without inspecting per-shard filter summary caches. Any group
    /// returning `Eligible(_)` falls back cleanly to
    /// `shard_filter_definitely_empty_cached_eventual_compiled` so zero false
    /// exclusions occur.
    #[cfg(test)]
    pub(in crate::api) fn from_eventual_cache_with_group_directory(
        engine: &Engine,
        shards: &[IndexId],
        max_staleness_ms: u64,
        filter: Option<&Filter>,
        group_directory: Option<(
            &crate::checkpoint::GroupDirectory,
            &crate::checkpoint::GroupDirectoryBinding,
        )>,
    ) -> Option<Self> {
        Self::from_eventual_cache_with_group_directory_inner(
            engine,
            shards,
            max_staleness_ms,
            filter,
            group_directory,
            None,
            || {},
        )
    }

    /// Proof-aware variant of [`Self::from_eventual_cache_with_group_directory`].
    ///
    /// Uses a pre-validated [`crate::checkpoint::snapshot_freshness::VerifiedIndexFreshnessProof`]
    /// to preserve negative pruning over expired clean resident cuts without
    /// mutating raw snapshot timestamps or relaxing active/changed fallbacks.
    pub(in crate::api) fn from_eventual_cache_with_group_directory_with_proof(
        engine: &Engine,
        shards: &[IndexId],
        max_staleness_ms: u64,
        filter: Option<&Filter>,
        group_directory: Option<(
            &crate::checkpoint::GroupDirectory,
            &crate::checkpoint::GroupDirectoryBinding,
        )>,
        freshness_proof: Option<
            &crate::checkpoint::snapshot_freshness::VerifiedIndexFreshnessProof,
        >,
    ) -> Option<Self> {
        Self::from_eventual_cache_with_group_directory_inner(
            engine,
            shards,
            max_staleness_ms,
            filter,
            group_directory,
            freshness_proof,
            || {},
        )
    }

    #[cfg(test)]
    pub(in crate::api) fn from_eventual_cache_with_group_directory_with_hook(
        engine: &Engine,
        shards: &[IndexId],
        max_staleness_ms: u64,
        filter: Option<&Filter>,
        group_directory: Option<(
            &crate::checkpoint::GroupDirectory,
            &crate::checkpoint::GroupDirectoryBinding,
        )>,
        during_group_eval: impl FnOnce(),
    ) -> Option<Self> {
        Self::from_eventual_cache_with_group_directory_inner(
            engine,
            shards,
            max_staleness_ms,
            filter,
            group_directory,
            None,
            during_group_eval,
        )
    }

    fn from_eventual_cache_with_group_directory_inner(
        engine: &Engine,
        shards: &[IndexId],
        max_staleness_ms: u64,
        filter: Option<&Filter>,
        group_directory: Option<(
            &crate::checkpoint::GroupDirectory,
            &crate::checkpoint::GroupDirectoryBinding,
        )>,
        freshness_proof: Option<
            &crate::checkpoint::snapshot_freshness::VerifiedIndexFreshnessProof,
        >,
        during_group_eval: impl FnOnce(),
    ) -> Option<Self> {
        let active_filter = filter?;
        let Some((dir, binding)) = group_directory else {
            return Self::from_eventual_cache_with_proof(
                engine,
                shards,
                max_staleness_ms,
                Some(active_filter),
                freshness_proof,
            );
        };
        if binding.shard_count != shards.len() || !dir.matches_binding(binding) {
            return Self::from_eventual_cache_with_proof(
                engine,
                shards,
                max_staleness_ms,
                Some(active_filter),
                freshness_proof,
            );
        }

        let max_age = std::time::Duration::from_millis(max_staleness_ms);
        let now = std::time::Instant::now();
        let mut during_group_eval = Some(during_group_eval);
        let mut shard_age_ms = vec![0u64; shards.len()];

        let group_result = if let Some(proof) = freshness_proof {
            let (content_epoch, certs, oldest_verified_at) = engine
                .verify_group_directory_member_cuts_with_freshness_proof(
                    shards,
                    dir,
                    max_staleness_ms,
                    proof,
                );
            if let Some(hook) = during_group_eval.take() {
                hook();
            }
            if oldest_verified_at.is_none() {
                return Self::from_eventual_cache_with_proof(
                    engine,
                    shards,
                    max_staleness_ms,
                    Some(active_filter),
                    Some(proof),
                );
            }
            for (group, cert) in dir.groups().iter().zip(certs.iter()) {
                if cert.verified
                    && let Some(oldest) = cert.oldest_fetched_at
                {
                    let elapsed = now.saturating_duration_since(oldest);
                    if elapsed <= max_age {
                        let age_ms = elapsed.as_millis() as u64;
                        for &shard in &group.shards {
                            shard_age_ms[usize::from(shard)] = age_ms;
                        }
                    }
                }
            }
            let dir_arc = Arc::new(dir.clone());
            let group_certs: Arc<[crate::checkpoint::group_directory::GroupFreshnessCert]> =
                Arc::from(certs.into_boxed_slice());
            let upgrade_summary =
                crate::checkpoint::group_directory::GroupDirectoryUpgradeSummary::from_view(
                    &dir_arc,
                    &group_certs,
                );
            let local_view = crate::checkpoint::group_directory::VerifiedGroupDirectoryView {
                binding: binding.clone(),
                publish_seq: 0,
                content_epoch,
                eviction_epoch: 0,
                directory: dir_arc,
                group_certs,
                oldest_verified_at,
                upgrade_summary,
            };
            crate::checkpoint::group_directory::evaluate_group_eligibility_with_certs(
                &local_view,
                active_filter,
                max_age,
                now,
            )
        } else {
            let cuts = engine.cached_eventual_snapshot_cuts(shards, max_staleness_ms);
            crate::checkpoint::evaluate_group_eligibility(
                dir,
                binding,
                active_filter,
                |shard, expected_gen, covered_wal| {
                    if let Some(hook) = during_group_eval.take() {
                        hook();
                    }
                    let idx = usize::from(shard);
                    let Some((age_ms, cut)) = cuts.get(idx).and_then(|c| *c) else {
                        return false;
                    };
                    if crate::checkpoint::check_member_cut(Some(cut), expected_gen, covered_wal) {
                        shard_age_ms[idx] = age_ms;
                        true
                    } else {
                        false
                    }
                },
            )
        };
        if let Some(hook) = during_group_eval.take() {
            hook();
        }

        if group_result.excluded_groups == 0 {
            return Self::from_eventual_cache_with_proof(
                engine,
                shards,
                max_staleness_ms,
                Some(active_filter),
                freshness_proof,
            );
        }

        if group_result.excluded_groups == dir.groups().len()
            && group_result.excluded_shards == shards.len()
        {
            let skipped_max_age_ms = shard_age_ms.into_iter().max().unwrap_or(0);
            return Some(Self {
                bits: Arc::new(s3v_format::ShardBitSet::new(shards.len())),
                sparse_eligible: Some(Arc::from([])),
                shard_count: shards.len(),
                eligible_count: 0,
                skipped_max_age_ms,
            });
        }

        let compiled = s3v_format::checkpoint::CompiledPageFilter::compile(active_filter);
        let mut bits = s3v_format::ShardBitSet::new(shards.len());
        let mut sparse = Vec::new();
        let mut skipped_max_age_ms = 0u64;
        let mut fallback_indices = Vec::new();
        for (group, verdict) in dir.groups().iter().zip(group_result.verdicts.iter()) {
            if *verdict == crate::checkpoint::GroupEligibilityVerdict::ProvenEmpty {
                for &shard in &group.shards {
                    skipped_max_age_ms = skipped_max_age_ms.max(shard_age_ms[usize::from(shard)]);
                }
            } else {
                fallback_indices.extend(group.shards.iter().map(|&shard| usize::from(shard)));
            }
        }
        let (_, fallback_now, fallback_verified) = if fallback_indices.is_empty() {
            (0, now, Vec::new())
        } else {
            engine.shards_filter_definitely_empty_cached_eventual_batch_with_proof(
                shards,
                &fallback_indices,
                max_staleness_ms,
                &compiled,
                active_filter,
                freshness_proof,
            )
        };
        for (idx, maybe_verified_at) in fallback_indices.into_iter().zip(fallback_verified) {
            let skipped_age = maybe_verified_at.and_then(|effective_verified_at| {
                let elapsed = fallback_now.saturating_duration_since(effective_verified_at);
                (elapsed <= max_age).then_some(elapsed.as_millis() as u64)
            });
            if let Some(skipped_age) = skipped_age {
                skipped_max_age_ms = skipped_max_age_ms.max(skipped_age);
            } else {
                bits.insert(idx);
                sparse.push(idx);
            }
        }
        let eligible_count = sparse.len();
        Some(Self {
            bits: Arc::new(bits),
            sparse_eligible: Some(Arc::from(sparse.into_boxed_slice())),
            shard_count: shards.len(),
            eligible_count,
            skipped_max_age_ms,
        })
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
        if let Some(sparse) = &self.sparse_eligible {
            return sparse.to_vec();
        }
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
    let max_probes = api.global_tree_shard_probes;
    match decide_initial_routes(
        shards.len(),
        max_probes,
        filtered,
        eligible.map(ShardFilterEligibility::eligible_count),
    ) {
        InitialRouteDecision::ShortCircuitEmpty => return Ok((Some(Vec::new()), None)),
        InitialRouteDecision::DirectEligible => {
            return Ok((eligible.map(ShardFilterEligibility::eligible_indices), None));
        }
        InitialRouteDecision::AllShards => return Ok((None, None)),
        InitialRouteDecision::ConsultTree => {}
    }
    let fallback = || {
        filtered
            .then(|| {
                eligible
                    .filter(|e| e.pruned_any())
                    .map(ShardFilterEligibility::eligible_indices)
            })
            .flatten()
    };
    let Some(tree) = api
        .load_cached_global_tree(&record.id.tenant, &record.id.index)
        .await?
    else {
        return Ok((fallback(), None));
    };
    if !global_tree_matches_record(&tree, record) {
        return Ok((fallback(), None));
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
        return Ok((fallback(), None));
    }
    match finalize_tree_routes(shards.len(), filtered, routed) {
        None => Ok((None, None)),
        Some(routed) => Ok((Some(routed), Some(tree))),
    }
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

#[cfg(test)]
#[inline]
pub(super) fn global_rerank_wave_width(engine: &Engine, filtered: bool) -> usize {
    super::planner::rerank_wave_width(
        shard_engine_op_fanout(engine),
        shard_cpu_fanout(engine),
        filtered,
    )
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
        let budget = RerankBudgetPlan::compute(RerankBudgetInput {
            configured_rerank: engine.compact_rerank(),
            target_len,
            top_k,
            filtered,
            op_fanout: shard_engine_op_fanout(engine),
            cpu_fanout: shard_cpu_fanout(engine),
            global_approx_cutoff_enabled: engine.global_approx_cutoff_enabled(),
            has_caller_cutoff: shared_cutoff.is_some(),
            caller_cutoff_seeded: shared_cutoff
                .as_ref()
                .is_some_and(|cutoff| cutoff.is_seeded()),
        });
        let shared_cutoff = shared_cutoff.or_else(|| {
            budget.create_shared_cutoff.then(|| {
                Arc::new(s3v_query::snapshot::GlobalApproxCutoff::new(
                    budget.global_rerank_budget,
                ))
            })
        });
        Self {
            global_rerank_budget: budget.global_rerank_budget,
            per_shard_gather: budget.per_shard_gather,
            chunk_width: budget.chunk_width,
            shared_cutoff,
            isolate_wave_cutoff: false,
            suppress_local_pruning: budget.suppress_local_pruning,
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
