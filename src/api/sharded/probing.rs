use super::{
    ShardOwnershipMap, planner::RerankBudgetPlan, routing::GlobalRerankPlan, shard_cpu_fanout,
    shard_engine_op_fanout,
};
use crate::{
    Error, Result,
    engine::{Engine, EngineVectorOutcome, Principal, ReadConsistency, VectorReadStage},
    model::{IndexId, Snapshot, VersionedDocument},
    query::{Filter, SearchHit},
};
use futures::{FutureExt, StreamExt, TryStreamExt};
use std::{collections::BTreeMap, sync::Arc, time::Duration};

const STAGE_B_CONCURRENT_SHARDS: usize = 16;
pub(super) const STAGE_B_SHARED_PAGE_BUDGET: usize = 24;

pub(super) struct ShardDeferredContext {
    shard_id: IndexId,
    snapshot: Snapshot,
    view: Option<s3v_query::snapshot::ProtectedView>,
}

pub(super) enum ShardHitPayload {
    HitsOnly(SearchHit),
    Materialized {
        hit: SearchHit,
        #[cfg_attr(not(feature = "lexical-search"), allow(dead_code))]
        shard_id: IndexId,
        doc: Option<Arc<VersionedDocument>>,
    },
    Deferred {
        rhit: s3v_query::snapshot::RerankedHit,
        shard_slot: usize,
    },
}

#[cfg(feature = "lexical-search")]
pub(super) fn payload_source<'a>(
    payload: &'a ShardHitPayload,
    deferred_contexts: &'a [Option<ShardDeferredContext>],
) -> Option<(&'a IndexId, u64)> {
    match payload {
        ShardHitPayload::Deferred { rhit, shard_slot } => deferred_contexts
            .get(*shard_slot)
            .and_then(Option::as_ref)
            .map(|ctx| (&ctx.shard_id, rhit.sequence())),
        ShardHitPayload::Materialized { shard_id, doc, .. } => {
            doc.as_deref().map(|d| (shard_id, d.sequence))
        }
        ShardHitPayload::HitsOnly(_) => None,
    }
}

impl ShardHitPayload {
    pub(super) fn search_hit(&self) -> &SearchHit {
        match self {
            Self::HitsOnly(hit) | Self::Materialized { hit, .. } => hit,
            Self::Deferred { rhit, .. } => rhit.hit(),
        }
    }

    pub(super) fn into_search_hit(self) -> SearchHit {
        match self {
            Self::HitsOnly(hit) | Self::Materialized { hit, .. } => hit,
            Self::Deferred { rhit, .. } => rhit.into_hit(),
        }
    }
}

/// Stable origin order carried through local and root merges so equal-`(key, distance)`
/// duplicate-key ties always match the original un-reordered target list.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct PayloadOrdinal {
    pub(super) orig_ordinal: usize,
    pub(super) local_ordinal: usize,
}

#[derive(Default)]
pub(super) struct VectorProbeOutcome {
    pub(super) payloads: Vec<ShardHitPayload>,
    pub(super) payload_ordinals: Vec<PayloadOrdinal>,
    pub(super) scanned: u64,
    pub(super) effective_raw_hits: usize,
    pub(super) probed_shards: usize,
}

pub(super) fn outcome_hit_len(outcome: &EngineVectorOutcome) -> usize {
    match outcome {
        EngineVectorOutcome::HitsOnly(result) => result.hits.len(),
        EngineVectorOutcome::Materialized { result, .. } => result.hits.len(),
        EngineVectorOutcome::Deferred { hits, .. } => hits.len(),
    }
}

fn push_engine_outcome_payloads_with_ordinal(
    shard_id: &IndexId,
    outcome: EngineVectorOutcome,
    owner_map: Option<&ShardOwnershipMap<'_>>,
    orig_ordinal: usize,
    payloads: &mut Vec<ShardHitPayload>,
    mut payload_ordinals: Option<&mut Vec<PayloadOrdinal>>,
    deferred_contexts: &mut Vec<Option<ShardDeferredContext>>,
) -> u64 {
    match outcome {
        EngineVectorOutcome::HitsOnly(mut result) => {
            if let Some(map) = owner_map {
                result.hits.retain(|hit| map.owns_key(shard_id, &hit.key));
            }
            let count = result.hits.len() as u64;
            for (local_ordinal, hit) in result.hits.into_iter().enumerate() {
                payloads.push(ShardHitPayload::HitsOnly(hit));
                if let Some(ords) = payload_ordinals.as_deref_mut() {
                    ords.push(PayloadOrdinal {
                        orig_ordinal,
                        local_ordinal,
                    });
                }
            }
            count
        }
        EngineVectorOutcome::Materialized {
            mut result,
            records,
        } => {
            if let Some(map) = owner_map {
                result.hits.retain(|hit| map.owns_key(shard_id, &hit.key));
            }
            let count = result.hits.len() as u64;
            for (local_ordinal, hit) in result.hits.into_iter().enumerate() {
                let doc = records.get(&hit.key).cloned().map(Arc::new);
                payloads.push(ShardHitPayload::Materialized {
                    hit,
                    shard_id: shard_id.clone(),
                    doc,
                });
                if let Some(ords) = payload_ordinals.as_deref_mut() {
                    ords.push(PayloadOrdinal {
                        orig_ordinal,
                        local_ordinal,
                    });
                }
            }
            count
        }
        EngineVectorOutcome::Deferred {
            mut hits,
            view,
            snapshot,
            shard_id,
            ..
        } => {
            if let Some(map) = owner_map {
                hits.retain(|rhit| map.owns_key(&shard_id, &rhit.hit().key));
            }
            let count = hits.len() as u64;
            if hits.is_empty() {
                return 0;
            }
            let shard_slot = deferred_contexts.len();
            deferred_contexts.push(Some(ShardDeferredContext {
                shard_id,
                snapshot,
                view,
            }));
            for (local_ordinal, rhit) in hits.into_iter().enumerate() {
                payloads.push(ShardHitPayload::Deferred { rhit, shard_slot });
                if let Some(ords) = payload_ordinals.as_deref_mut() {
                    ords.push(PayloadOrdinal {
                        orig_ordinal,
                        local_ordinal,
                    });
                }
            }
            count
        }
    }
}

pub(super) fn merge_sharded_hit_payloads_with_ordinals(
    payloads: Vec<ShardHitPayload>,
    ordinals: Vec<PayloadOrdinal>,
    top_k: usize,
) -> (Vec<ShardHitPayload>, Vec<PayloadOrdinal>) {
    if top_k == 0 || payloads.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut tagged: Vec<(ShardHitPayload, PayloadOrdinal)> = payloads
        .into_iter()
        .enumerate()
        .map(|(idx, payload)| {
            let ord = ordinals.get(idx).copied().unwrap_or(PayloadOrdinal {
                orig_ordinal: idx,
                local_ordinal: 0,
            });
            (payload, ord)
        })
        .collect();
    tagged.sort_unstable_by(|a, b| {
        let ha = a.0.search_hit();
        let hb = b.0.search_hit();
        ha.key
            .cmp(&hb.key)
            .then_with(|| ha.distance.total_cmp(&hb.distance))
            .then_with(|| a.1.cmp(&b.1))
    });
    tagged.dedup_by(|a, b| a.0.search_hit().key == b.0.search_hit().key);
    if tagged.len() > top_k {
        tagged.select_nth_unstable_by(top_k - 1, |a, b| {
            s3v_query::compare_search_hits(a.0.search_hit(), b.0.search_hit())
        });
        tagged.truncate(top_k);
    }
    tagged.sort_unstable_by(|a, b| {
        s3v_query::compare_search_hits(a.0.search_hit(), b.0.search_hit())
    });
    tagged.into_iter().unzip()
}

pub(super) fn merge_sharded_hit_payloads(
    payloads: Vec<ShardHitPayload>,
    top_k: usize,
) -> Vec<ShardHitPayload> {
    merge_sharded_hit_payloads_with_ordinals(payloads, Vec::new(), top_k).0
}

pub(super) fn prune_unreferenced_deferred_contexts_from(
    deferred_contexts: &mut [Option<ShardDeferredContext>],
    payloads: &[ShardHitPayload],
    start_slot: usize,
) -> usize {
    if start_slot >= deferred_contexts.len() {
        return 0;
    }
    let mut keep = vec![false; deferred_contexts.len() - start_slot];
    for payload in payloads {
        if let ShardHitPayload::Deferred { shard_slot, .. } = payload
            && let Some(rel_slot) = shard_slot.checked_sub(start_slot)
            && let Some(flag) = keep.get_mut(rel_slot)
        {
            *flag = true;
        }
    }
    let mut pruned = 0usize;
    for (slot, retain) in deferred_contexts[start_slot..].iter_mut().zip(keep) {
        if !retain && slot.take().is_some() {
            pruned += 1;
        }
    }
    pruned
}

/// Moves only `ShardDeferredContext` entries still referenced by `payloads` from `src`
/// into `dst` (compacting out pruned `None` slots), rebasing each surviving payload's
/// `shard_slot` in place. Returns the number of unreferenced `Some` contexts dropped.
pub(super) fn rebase_and_append_deferred_contexts(
    dst: &mut Vec<Option<ShardDeferredContext>>,
    src: &mut Vec<Option<ShardDeferredContext>>,
    payloads: &mut [ShardHitPayload],
) -> usize {
    if src.is_empty() {
        return 0;
    }
    let mut remap: Vec<Option<usize>> = vec![None; src.len()];
    for payload in payloads.iter_mut() {
        if let ShardHitPayload::Deferred { shard_slot, .. } = payload
            && let Some(entry) = remap.get_mut(*shard_slot)
        {
            let mapped = *entry.get_or_insert_with(|| {
                let next_slot = dst.len();
                dst.push(src[*shard_slot].take());
                next_slot
            });
            *shard_slot = mapped;
        }
    }
    let mut pruned = 0usize;
    for leftover in src.drain(..) {
        if leftover.is_some() {
            pruned += 1;
        }
    }
    pruned
}

pub(super) fn prune_unreferenced_deferred_contexts(
    deferred_contexts: &mut [Option<ShardDeferredContext>],
    payloads: &[ShardHitPayload],
) -> usize {
    prune_unreferenced_deferred_contexts_from(deferred_contexts, payloads, 0)
}

#[allow(clippy::too_many_arguments)]
fn fold_and_prune_wave_with_ordinals(
    wave_outcomes: impl IntoIterator<
        Item = (
            usize,
            IndexId,
            EngineVectorOutcome,
            Option<VectorReadStage>,
            usize,
        ),
    >,
    owner_map: Option<&ShardOwnershipMap<'_>>,
    merged_payloads: &mut Vec<ShardHitPayload>,
    mut payload_ordinals: Option<&mut Vec<PayloadOrdinal>>,
    deferred_contexts: &mut Vec<Option<ShardDeferredContext>>,
    scanned: &mut u64,
    effective_raw_hits: &mut usize,
    mut stage: Option<&mut VectorReadStage>,
    top_k: usize,
    base_deferred_len: usize,
) -> usize {
    for (orig_ordinal, shard_id, outcome, local_stage, effective_hits) in wave_outcomes {
        if let (Some(dst), Some(src)) = (stage.as_deref_mut(), local_stage) {
            *dst = src;
        }
        *scanned = scanned.saturating_add(push_engine_outcome_payloads_with_ordinal(
            &shard_id,
            outcome,
            owner_map,
            orig_ordinal,
            merged_payloads,
            payload_ordinals.as_deref_mut(),
            deferred_contexts,
        ));
        *effective_raw_hits = effective_raw_hits.saturating_add(effective_hits);
    }
    let current = std::mem::take(merged_payloads);
    if let Some(ords) = payload_ordinals {
        let current_ords = std::mem::take(ords);
        let (next_payloads, next_ords) =
            merge_sharded_hit_payloads_with_ordinals(current, current_ords, top_k);
        *merged_payloads = next_payloads;
        *ords = next_ords;
    } else {
        *merged_payloads = merge_sharded_hit_payloads(current, top_k);
    }
    prune_unreferenced_deferred_contexts_from(deferred_contexts, merged_payloads, base_deferred_len)
}

#[cfg(feature = "lexical-search")]
#[allow(clippy::too_many_arguments)]
pub(super) fn fold_and_prune_wave(
    wave_outcomes: impl IntoIterator<
        Item = (IndexId, EngineVectorOutcome, Option<VectorReadStage>, usize),
    >,
    owner_map: Option<&ShardOwnershipMap<'_>>,
    merged_payloads: &mut Vec<ShardHitPayload>,
    deferred_contexts: &mut Vec<Option<ShardDeferredContext>>,
    scanned: &mut u64,
    effective_raw_hits: &mut usize,
    stage: Option<&mut VectorReadStage>,
    top_k: usize,
    base_deferred_len: usize,
) -> usize {
    fold_and_prune_wave_with_ordinals(
        wave_outcomes
            .into_iter()
            .map(|(id, out, st, hits)| (0usize, id, out, st, hits)),
        owner_map,
        merged_payloads,
        None,
        deferred_contexts,
        scanned,
        effective_raw_hits,
        stage,
        top_k,
        base_deferred_len,
    )
}

type WaveShardResult = (
    IndexId,
    EngineVectorOutcome,
    Option<VectorReadStage>,
    usize,
    Duration,
);

struct WaveTracker {
    coordinator: Arc<s3v_query::snapshot::GlobalRerankCoordinator>,
    total_shards: usize,
    completed_shards: usize,
    slowest_shard: Duration,
    quorum_or_straggler_ready: bool,
    coordinator_done: bool,
    overlap_observed: bool,
}

#[inline]
pub(super) fn is_wave_overlap_healthy(pressure: crate::api::wave_policy::WavePressure) -> bool {
    let ws_healthy = pressure.workspace_limit_bytes == 0
        || pressure.workspace_headroom_bytes.saturating_mul(4) >= pressure.workspace_limit_bytes;
    ws_healthy && !crate::api::wave_policy::is_hydration_pressured(pressure)
}

type CoordinatedWaveFuture<'a> =
    futures::future::BoxFuture<'a, Result<(usize, usize, WaveShardResult)>>;

fn spawn_coordinated_wave<'a, T, F>(
    wave_id: usize,
    chunk: Vec<(usize, T)>,
    plan: &GlobalRerankPlan,
    filtered: bool,
    futs: &mut futures::stream::FuturesUnordered<CoordinatedWaveFuture<'a>>,
    run_shard: &F,
) -> WaveTracker
where
    T: Send + 'a,
    F: Fn(
            usize,
            T,
            Arc<s3v_query::snapshot::GlobalRerankCoordinator>,
        ) -> futures::future::BoxFuture<'a, Result<WaveShardResult>>
        + Sync
        + 'a,
{
    let total_shards = chunk.len();
    let coordinator = plan.coordinator(total_shards, filtered);
    for (slot, (target_idx, item)) in chunk.into_iter().enumerate() {
        let coord = Arc::clone(&coordinator);
        let shard_fut = run_shard(slot, item, coord);
        futs.push(
            async move {
                let res = shard_fut.await?;
                Ok::<_, Error>((wave_id, target_idx, res))
            }
            .boxed(),
        );
    }
    WaveTracker {
        coordinator,
        total_shards,
        completed_shards: 0,
        slowest_shard: Duration::ZERO,
        quorum_or_straggler_ready: false,
        coordinator_done: false,
        overlap_observed: false,
    }
}

pub(super) async fn run_work_stealing_fanout<'a, T, F>(
    engine: &Engine,
    targets: Vec<T>,
    fanout: usize,
    run_shard: F,
) -> Result<Vec<WaveShardResult>>
where
    T: Send + 'a,
    F: Fn(usize, T) -> futures::future::BoxFuture<'a, Result<WaveShardResult>> + Sync,
{
    let total = targets.len();
    if total == 0 {
        return Ok(Vec::new());
    }
    let worker_count = fanout.clamp(1, total);
    let mut iter = targets.into_iter().enumerate();
    let mut futs: futures::stream::FuturesUnordered<
        futures::future::BoxFuture<'a, Result<(usize, WaveShardResult)>>,
    > = futures::stream::FuturesUnordered::new();
    for (idx, item) in iter.by_ref().take(worker_count) {
        let shard_fut = run_shard(idx, item);
        futs.push(
            async move {
                let res = shard_fut.await?;
                Ok::<_, Error>((idx, res))
            }
            .boxed(),
        );
    }
    let mut results: Vec<Option<WaveShardResult>> = (0..total).map(|_| None).collect();
    while let Some(item_res) = futs.next().await {
        let (idx, res) = item_res?;
        results[idx] = Some(res);
        if let Some((next_idx, next_item)) = iter.next() {
            engine.metrics().observe_sharded_work_steal();
            let shard_fut = run_shard(next_idx, next_item);
            futs.push(
                async move {
                    let res = shard_fut.await?;
                    Ok::<_, Error>((next_idx, res))
                }
                .boxed(),
            );
        }
    }
    Ok(results.into_iter().flatten().collect())
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) async fn run_coordinated_waves<'a, T, F>(
    engine: &Engine,
    targets: Vec<T>,
    plan: &GlobalRerankPlan,
    filtered: bool,
    enforces_per_shard_ops: bool,
    payloads: &mut Vec<ShardHitPayload>,
    deferred_contexts: &mut Vec<Option<ShardDeferredContext>>,
    scanned: &mut u64,
    effective_raw_hits: &mut usize,
    stage: Option<&mut VectorReadStage>,
    top_k: usize,
    base_deferred_len: usize,
    run_shard: F,
) -> Result<()>
where
    T: Send + 'a,
    F: Fn(
            usize,
            T,
            Arc<s3v_query::snapshot::GlobalRerankCoordinator>,
        ) -> futures::future::BoxFuture<'a, Result<WaveShardResult>>
        + Sync
        + 'a,
{
    run_coordinated_waves_with_owner(
        engine,
        targets,
        plan,
        filtered,
        enforces_per_shard_ops,
        None,
        None,
        payloads,
        None,
        deferred_contexts,
        scanned,
        effective_raw_hits,
        stage,
        top_k,
        base_deferred_len,
        run_shard,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn run_coordinated_waves_with_owner<'a, T, F>(
    engine: &Engine,
    targets: Vec<T>,
    plan: &GlobalRerankPlan,
    filtered: bool,
    enforces_per_shard_ops: bool,
    owner_map: Option<&ShardOwnershipMap<'_>>,
    orig_ordinals: Option<&[usize]>,
    payloads: &mut Vec<ShardHitPayload>,
    mut payload_ordinals: Option<&mut Vec<PayloadOrdinal>>,
    deferred_contexts: &mut Vec<Option<ShardDeferredContext>>,
    scanned: &mut u64,
    effective_raw_hits: &mut usize,
    mut stage: Option<&mut VectorReadStage>,
    top_k: usize,
    base_deferred_len: usize,
    run_shard: F,
) -> Result<()>
where
    T: Send + 'a,
    F: Fn(
            usize,
            T,
            Arc<s3v_query::snapshot::GlobalRerankCoordinator>,
        ) -> futures::future::BoxFuture<'a, Result<WaveShardResult>>
        + Sync
        + 'a,
{
    let mut admission = crate::api::wave_policy::WaveAdmission::new(
        plan.chunk_width,
        filtered,
        enforces_per_shard_ops,
    );
    let overlap_enabled = engine.bounded_wave_overlap_enabled() && plan.chunk_width > 1;
    let max_stragglers = (plan.chunk_width / 4).max(1);
    let mut iter = targets.into_iter().enumerate();
    let mut active_futs: futures::stream::FuturesUnordered<CoordinatedWaveFuture<'a>> =
        futures::stream::FuturesUnordered::new();
    let mut waves: BTreeMap<usize, WaveTracker> = BTreeMap::new();
    let mut next_wave_id = 0usize;

    loop {
        let in_flight = active_futs.len();
        if in_flight == 0 {
            if iter.len() == 0 {
                break;
            }
            let width = admission.admitted_width(iter.len(), engine.wave_pressure());
            let chunk: Vec<(usize, T)> = iter.by_ref().take(width).collect();
            let wave_id = next_wave_id;
            next_wave_id += 1;
            let tracker = spawn_coordinated_wave(
                wave_id,
                chunk,
                plan,
                filtered,
                &mut active_futs,
                &run_shard,
            );
            waves.insert(wave_id, tracker);
            continue;
        }

        if overlap_enabled && iter.len() > 0 {
            let straggler_ready = waves
                .values()
                .next()
                .is_some_and(|earliest| earliest.quorum_or_straggler_ready)
                || in_flight <= max_stragglers;
            if straggler_ready {
                if let Some(earliest) = waves.values_mut().next() {
                    earliest.quorum_or_straggler_ready = true;
                }
                let pressure = engine.wave_pressure();
                if is_wave_overlap_healthy(pressure) {
                    let budget_width =
                        admission.admitted_width(iter.len().saturating_add(in_flight), pressure);
                    let avail = budget_width.saturating_sub(in_flight).min(iter.len());
                    if avail > 0 {
                        if let Some(earliest) = waves.values_mut().next()
                            && !earliest.overlap_observed
                        {
                            earliest.overlap_observed = true;
                            engine.metrics().observe_sharded_wave_overlap();
                        }
                        for _ in 0..avail {
                            engine.metrics().observe_sharded_work_steal();
                        }
                        let chunk: Vec<(usize, T)> = iter.by_ref().take(avail).collect();
                        let wave_id = next_wave_id;
                        next_wave_id += 1;
                        let tracker = spawn_coordinated_wave(
                            wave_id,
                            chunk,
                            plan,
                            filtered,
                            &mut active_futs,
                            &run_shard,
                        );
                        waves.insert(wave_id, tracker);
                        continue;
                    }
                } else {
                    admission.observe_congestion(pressure);
                }
            }
        }

        let earliest_quorum = if overlap_enabled && iter.len() > 0 {
            waves
                .values()
                .next()
                .filter(|w| !w.quorum_or_straggler_ready && !w.coordinator_done)
                .map(|w| Arc::clone(&w.coordinator))
        } else {
            None
        };

        let completed = if let Some(coord) = earliest_quorum {
            tokio::select! {
                biased;
                res = active_futs.next() => res,
                triggered = coord.wait_quorum_or_done() => {
                    if let Some(earliest) = waves.values_mut().next() {
                        if triggered {
                            earliest.quorum_or_straggler_ready = true;
                        } else {
                            earliest.coordinator_done = true;
                        }
                    }
                    continue;
                }
            }
        } else {
            active_futs.next().await
        };

        let Some(res) = completed else {
            continue;
        };
        let (wave_id, target_idx, (shard_id, outcome, local_stage, effective_hits, elapsed)) = res?;
        let orig_ordinal = orig_ordinals
            .and_then(|ords| ords.get(target_idx).copied())
            .unwrap_or(target_idx);
        let pruned = fold_and_prune_wave_with_ordinals(
            std::iter::once((orig_ordinal, shard_id, outcome, local_stage, effective_hits)),
            owner_map,
            payloads,
            payload_ordinals.as_deref_mut(),
            deferred_contexts,
            scanned,
            effective_raw_hits,
            stage.as_deref_mut(),
            top_k,
            base_deferred_len,
        );
        engine.metrics().observe_sharded_pruned_contexts(pruned);

        if let Some(tracker) = waves.get_mut(&wave_id) {
            tracker.completed_shards += 1;
            tracker.slowest_shard = tracker.slowest_shard.max(elapsed);
            if tracker.completed_shards == tracker.total_shards {
                let tracker = waves.remove(&wave_id).expect("wave present");
                let wave_finished = tokio::time::Instant::now();
                let quorum_gap = tracker
                    .coordinator
                    .quorum_ready_at()
                    .map(|ready| wave_finished.saturating_duration_since(ready));
                if let Some(gap) = quorum_gap {
                    s3v_query::snapshot::explain::record_wave_quorum_gap_us(
                        s3v_query::snapshot::explain::saturating_u64_us(gap.as_micros()),
                    );
                }
                engine.metrics().observe_sharded_wave(
                    true,
                    tracker.total_shards,
                    tracker.slowest_shard,
                    quorum_gap,
                    tracker.coordinator.quorum_deadline_triggered(),
                );
            }
        }
    }
    Ok(())
}

pub(super) async fn materialize_merged_winners(
    engine: &Engine,
    payloads: Vec<ShardHitPayload>,
    deferred_contexts: &mut Vec<Option<ShardDeferredContext>>,
    need_docs: bool,
    deadline: tokio::time::Instant,
) -> Result<(Vec<SearchHit>, BTreeMap<String, VersionedDocument>)> {
    let merge_started = std::time::Instant::now();
    if payloads.is_empty() {
        deferred_contexts.clear();
        engine
            .metrics()
            .observe_sharded_stage_b_merge(merge_started.elapsed(), 0);
        return Ok((Vec::new(), BTreeMap::new()));
    }
    if !need_docs || s3v_query::snapshot::skip_matched_records() {
        deferred_contexts.clear();
        let hits = payloads
            .into_iter()
            .map(ShardHitPayload::into_search_hit)
            .collect();
        engine
            .metrics()
            .observe_sharded_stage_b_merge(merge_started.elapsed(), 0);
        return Ok((hits, BTreeMap::new()));
    }

    let mut hits = Vec::with_capacity(payloads.len());
    let mut records = BTreeMap::new();
    let mut by_shard: BTreeMap<usize, Vec<s3v_query::snapshot::RerankedHit>> = BTreeMap::new();

    for payload in payloads {
        match payload {
            ShardHitPayload::HitsOnly(hit) => hits.push(hit),
            ShardHitPayload::Materialized { hit, doc, .. } => {
                if let Some(doc) = doc {
                    records.insert(hit.key.clone(), (*doc).clone());
                }
                hits.push(hit);
            }
            ShardHitPayload::Deferred { rhit, shard_slot } => {
                hits.push(rhit.hit().clone());
                by_shard.entry(shard_slot).or_default().push(rhit);
            }
        }
    }

    if by_shard.is_empty() {
        deferred_contexts.clear();
        engine
            .metrics()
            .observe_sharded_stage_b_merge(merge_started.elapsed(), 0);
        return Ok((hits, records));
    }

    let mut tasks = Vec::with_capacity(by_shard.len());
    for (slot, winners) in by_shard {
        let ctx = deferred_contexts
            .get_mut(slot)
            .and_then(Option::take)
            .ok_or_else(|| Error::Corrupt("deferred shard context missing".into()))?;
        tasks.push((ctx, winners));
    }
    let task_count = tasks.len();
    // Release any ProtectedViews for shards without surviving winners before Stage B reads.
    deferred_contexts.clear();

    let page_budget = Arc::new(tokio::sync::Semaphore::new(STAGE_B_SHARED_PAGE_BUDGET));
    let page_stats = Arc::new(s3v_query::snapshot::StageBPageStats::default());
    // Declared before `stream` so reverse drop order cancels in-flight shard
    // futures first, then flushes partial Stage B page/wait metrics even on
    // error or cancellation.
    let mut page_stats_guard = StageBPageStatsGuard {
        engine,
        page_stats: Arc::clone(&page_stats),
        observed: false,
    };
    let mut stream = futures::stream::iter(tasks.into_iter().map(|(ctx, winners)| {
        let page_budget = Arc::clone(&page_budget);
        let page_stats = Arc::clone(&page_stats);
        async move {
            let materialized = engine
                .materialize_deferred_shard_winners_with_page_budget(
                    &ctx.shard_id,
                    &ctx.snapshot,
                    ctx.view.as_deref(),
                    &winners,
                    deadline,
                    Some(&page_budget),
                    Some(&page_stats),
                )
                .await?;
            drop(winners);
            drop(ctx);
            Ok::<_, Error>(materialized)
        }
    }))
    .buffer_unordered(STAGE_B_CONCURRENT_SHARDS);

    while let Some(shard_docs) = stream.try_next().await? {
        match Arc::try_unwrap(shard_docs) {
            Ok(owned) => records.extend(owned),
            Err(shared) => {
                for (key, doc) in shared.iter() {
                    records.insert(key.clone(), doc.clone());
                }
            }
        }
    }

    drop(stream);
    page_stats_guard.observe_now();
    s3v_query::snapshot::explain::record_stage_b_materialized();
    let merge_elapsed = merge_started.elapsed();
    s3v_query::snapshot::explain::record_stage_b_merge_us(
        s3v_query::snapshot::explain::saturating_u64_us(merge_elapsed.as_micros()),
    );
    engine
        .metrics()
        .observe_sharded_stage_b_merge(merge_elapsed, task_count);
    Ok((hits, records))
}

pub(super) struct StageBPageStatsGuard<'a> {
    pub(super) engine: &'a Engine,
    pub(super) page_stats: Arc<s3v_query::snapshot::StageBPageStats>,
    pub(super) observed: bool,
}

impl StageBPageStatsGuard<'_> {
    fn observe_now(&mut self) {
        if self.observed {
            return;
        }
        self.observed = true;
        let pages = self
            .page_stats
            .pages
            .load(std::sync::atomic::Ordering::Relaxed);
        let waits = self
            .page_stats
            .waits
            .load(std::sync::atomic::Ordering::Relaxed);
        s3v_query::snapshot::explain::record_stage_b_pages(pages);
        self.engine.metrics().observe_sharded_stage_b_pages(pages);
        if waits > 0 {
            let wait_samples = self.page_stats.take_wait_samples();
            self.engine
                .metrics()
                .observe_sharded_stage_b_page_waits(waits, &wait_samples);
        }
    }
}

impl Drop for StageBPageStatsGuard<'_> {
    fn drop(&mut self) {
        self.observe_now();
    }
}

/// Precomputed request-wide coordination and rerank budget decision shared across
/// groups so group partitioning preserves coordinator selection, per-shard gather
/// limits, and a single `GlobalApproxCutoff` instance.
pub(super) struct SharedRerankPlan {
    plan: Option<Arc<GlobalRerankPlan>>,
    per_shard_rerank: Option<usize>,
}

impl SharedRerankPlan {
    pub(super) fn for_request(
        engine: &Engine,
        request_target_len: usize,
        top_k: usize,
        filtered: bool,
        shared_cutoff: Option<Arc<s3v_query::snapshot::GlobalApproxCutoff>>,
        isolate_wave_cutoff: bool,
    ) -> Self {
        let should_coordinate = RerankBudgetPlan::should_coordinate(
            request_target_len,
            filtered,
            shared_cutoff.is_some(),
        );
        if should_coordinate {
            let mut plan = GlobalRerankPlan::new_with_shared_cutoff(
                engine,
                request_target_len,
                top_k,
                filtered,
                shared_cutoff,
            );
            if isolate_wave_cutoff {
                plan = plan.with_isolated_wave_cutoff(true);
            }
            let per_shard_rerank = plan.per_shard_rerank_override(request_target_len);
            Self {
                plan: Some(Arc::new(plan)),
                per_shard_rerank,
            }
        } else {
            let per_shard_rerank = RerankBudgetPlan::uncoordinated_per_shard_rerank(
                engine.compact_rerank(),
                request_target_len,
                top_k,
            );
            Self {
                plan: None,
                per_shard_rerank,
            }
        }
    }

    #[cfg(test)]
    pub(super) fn is_coordinated(&self) -> bool {
        self.plan.is_some()
    }

    #[cfg(test)]
    pub(super) fn global_rerank_budget(&self) -> Option<usize> {
        self.plan.as_ref().map(|p| p.global_rerank_budget)
    }

    #[cfg(test)]
    pub(super) fn per_shard_rerank(&self) -> Option<usize> {
        self.per_shard_rerank
    }

    #[cfg(test)]
    pub(super) fn shared_cutoff(&self) -> Option<&Arc<s3v_query::snapshot::GlobalApproxCutoff>> {
        self.plan.as_ref().and_then(|p| p.shared_cutoff())
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn probe_vector_shards(
    engine: &Engine,
    principal: &Principal,
    shards: &[IndexId],
    indices: &[usize],
    vector: &[f32],
    top_k: usize,
    filter: Option<&Filter>,
    deadline: tokio::time::Instant,
    owner_map: Option<&ShardOwnershipMap<'_>>,
    deferred_contexts: &mut Vec<Option<ShardDeferredContext>>,
    stage: &mut VectorReadStage,
    shared_cutoff: Option<Arc<s3v_query::snapshot::GlobalApproxCutoff>>,
) -> Result<VectorProbeOutcome> {
    probe_vector_shards_with_plan(
        engine,
        principal,
        shards,
        indices,
        None,
        vector,
        top_k,
        filter,
        deadline,
        owner_map,
        deferred_contexts,
        stage,
        shared_cutoff,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn probe_vector_shards_with_plan(
    engine: &Engine,
    principal: &Principal,
    shards: &[IndexId],
    indices: &[usize],
    orig_ordinals: Option<&[usize]>,
    vector: &[f32],
    top_k: usize,
    filter: Option<&Filter>,
    deadline: tokio::time::Instant,
    owner_map: Option<&ShardOwnershipMap<'_>>,
    deferred_contexts: &mut Vec<Option<ShardDeferredContext>>,
    stage: &mut VectorReadStage,
    shared_cutoff: Option<Arc<s3v_query::snapshot::GlobalApproxCutoff>>,
    shared_plan: Option<&SharedRerankPlan>,
) -> Result<VectorProbeOutcome> {
    let target_ordinals: Vec<usize> = (0..indices.len())
        .map(|i| orig_ordinals.and_then(|o| o.get(i).copied()).unwrap_or(i))
        .collect();
    let targets: Vec<IndexId> = indices.iter().map(|&idx| shards[idx].clone()).collect();
    let target_len = targets.len();
    let op_fanout = shard_engine_op_fanout(engine);
    let fanout = op_fanout.min(shard_cpu_fanout(engine));
    let base_deferred_len = deferred_contexts.len();
    let mut payloads = Vec::new();
    let mut payload_ordinals = Vec::new();
    let mut scanned = 0u64;
    let mut effective_raw_hits = 0usize;
    let filtered = filter.is_some();
    let owned_plan;
    let (global_plan, per_shard_rerank) = match shared_plan {
        Some(shared) => (shared.plan.as_deref(), shared.per_shard_rerank),
        None => {
            owned_plan = SharedRerankPlan::for_request(
                engine,
                target_len,
                top_k,
                filtered,
                shared_cutoff,
                false,
            );
            (owned_plan.plan.as_deref(), owned_plan.per_shard_rerank)
        }
    };
    if let Some(plan) = global_plan {
        run_coordinated_waves_with_owner(
            engine,
            targets,
            plan,
            filtered,
            true,
            owner_map,
            Some(&target_ordinals),
            &mut payloads,
            Some(&mut payload_ordinals),
            deferred_contexts,
            &mut scanned,
            &mut effective_raw_hits,
            Some(stage),
            top_k,
            base_deferred_len,
            |slot, shard_id, coordinator| {
                let owner = owner_map.and_then(|m| m.ownership_for_shard(&shard_id));
                async move {
                    let shard_started = std::time::Instant::now();
                    let mut local_stage = VectorReadStage::default();
                    let query_fut = engine
                        .query_vector_documents_deferred(
                            principal,
                            &shard_id,
                            vector,
                            top_k,
                            filter,
                            Some(deadline),
                            &mut local_stage,
                        )
                        .boxed();
                    coordinator.set_slot_shard_id(slot, &shard_id);
                    let coord_fut = s3v_query::snapshot::with_global_rerank_shard(
                        Arc::clone(&coordinator),
                        slot,
                        query_fut,
                    );
                    let outcome = s3v_query::snapshot::with_shard_key_ownership(owner, async {
                        match per_shard_rerank {
                            Some(rerank) => {
                                s3v_query::snapshot::with_compact_rerank_override(rerank, coord_fut)
                                    .await
                            }
                            None => coord_fut.await,
                        }
                    })
                    .await?;
                    let effective_hits = outcome_hit_len(&outcome)
                        .max(coordinator.slot_proven_count(slot).min(top_k));
                    Ok::<_, Error>((
                        shard_id,
                        outcome,
                        Some(local_stage),
                        effective_hits,
                        shard_started.elapsed(),
                    ))
                }
                .boxed()
            },
        )
        .await?;
    } else {
        let results = run_work_stealing_fanout(engine, targets, fanout, |_, shard_id| {
            let owner = owner_map.and_then(|m| m.ownership_for_shard(&shard_id));
            async move {
                let shard_started = std::time::Instant::now();
                let mut local_stage = VectorReadStage::default();
                let query_fut = engine
                    .query_vector_documents_deferred(
                        principal,
                        &shard_id,
                        vector,
                        top_k,
                        filter,
                        Some(deadline),
                        &mut local_stage,
                    )
                    .boxed();
                let outcome = s3v_query::snapshot::with_shard_key_ownership(owner, async {
                    match per_shard_rerank {
                        Some(rerank) => {
                            s3v_query::snapshot::with_compact_rerank_override(rerank, query_fut)
                                .await
                        }
                        None => query_fut.await,
                    }
                })
                .await?;
                let effective_hits = outcome_hit_len(&outcome);
                Ok::<_, Error>((
                    shard_id,
                    outcome,
                    Some(local_stage),
                    effective_hits,
                    shard_started.elapsed(),
                ))
            }
            .boxed()
        })
        .await?;
        let slowest_shard = results
            .iter()
            .map(|(_, _, _, _, elapsed)| *elapsed)
            .max()
            .unwrap_or(Duration::ZERO);
        engine
            .metrics()
            .observe_sharded_wave(false, results.len(), slowest_shard, None, false);
        let pruned = fold_and_prune_wave_with_ordinals(
            results
                .into_iter()
                .enumerate()
                .map(|(i, (id, out, st, hits, _))| (target_ordinals[i], id, out, st, hits)),
            owner_map,
            &mut payloads,
            Some(&mut payload_ordinals),
            deferred_contexts,
            &mut scanned,
            &mut effective_raw_hits,
            Some(stage),
            top_k,
            base_deferred_len,
        );
        engine.metrics().observe_sharded_pruned_contexts(pruned);
    }
    Ok(VectorProbeOutcome {
        payloads,
        payload_ordinals,
        scanned,
        effective_raw_hits,
        probed_shards: target_len,
    })
}

#[cfg(test)]
pub(super) fn merge_vector_hits(hits: Vec<SearchHit>, top_k: usize) -> Vec<SearchHit> {
    merge_sharded_hit_payloads(
        hits.into_iter().map(ShardHitPayload::HitsOnly).collect(),
        top_k,
    )
    .into_iter()
    .map(ShardHitPayload::into_search_hit)
    .collect()
}

#[allow(clippy::too_many_arguments)]
async fn query_snapshot_once(
    engine: &Engine,
    shard_id: IndexId,
    cut: Snapshot,
    vector: &[f32],
    top_k: usize,
    filter: Option<&Filter>,
    deadline: tokio::time::Instant,
    per_shard_rerank: Option<usize>,
    coordinator: Option<(usize, Arc<s3v_query::snapshot::GlobalRerankCoordinator>)>,
) -> Result<(EngineVectorOutcome, usize)> {
    let mut stage = VectorReadStage::default();
    let query_fut = engine
        .query_vector_documents_deferred_on_snapshot(
            &shard_id,
            cut,
            vector,
            top_k,
            filter,
            Some(deadline),
            &mut stage,
        )
        .boxed();
    let coord_slot_ref = coordinator
        .as_ref()
        .map(|(slot, coord)| (*slot, Arc::clone(coord)));
    let outcome = match (per_shard_rerank, coordinator) {
        (Some(rerank), Some((slot, coord))) => {
            coord.set_slot_shard_id(slot, &shard_id);
            s3v_query::snapshot::with_compact_rerank_override(
                rerank,
                s3v_query::snapshot::with_global_rerank_shard(coord, slot, query_fut),
            )
            .await?
        }
        (Some(rerank), None) => {
            s3v_query::snapshot::with_compact_rerank_override(rerank, query_fut).await?
        }
        (None, Some((slot, coord))) => {
            coord.set_slot_shard_id(slot, &shard_id);
            s3v_query::snapshot::with_global_rerank_shard(coord, slot, query_fut).await?
        }
        (None, None) => query_fut.await?,
    };
    let proven = coord_slot_ref.map_or(0, |(slot, coord)| coord.slot_proven_count(slot).min(top_k));
    let effective_hits = outcome_hit_len(&outcome).max(proven);
    Ok((outcome, effective_hits))
}

fn is_retryable_hedge_error(err: &Error) -> bool {
    matches!(err, Error::Dependency(_) | Error::Capacity(_))
}

pub(super) fn has_active_hedge_policy(engine: &Engine, consistency: ReadConsistency) -> bool {
    active_hedge_policy(engine, consistency).is_some()
}

fn active_hedge_policy(
    engine: &Engine,
    consistency: ReadConsistency,
) -> Option<&Arc<crate::api::wave_policy::StragglerHedgePolicy>> {
    engine.straggler_hedge_policy().filter(|policy| {
        policy.is_enabled()
            && crate::api::wave_policy::StragglerHedgePolicy::can_hedge_read(consistency, true)
    })
}

pub(in crate::api) fn new_request_hedge_budget(
    engine: &Engine,
    consistency: ReadConsistency,
) -> Arc<std::sync::atomic::AtomicUsize> {
    Arc::new(std::sync::atomic::AtomicUsize::new(
        active_hedge_policy(engine, consistency)
            .map_or(0, |policy| policy.max_hedges_per_request()),
    ))
}

pub(super) fn publish_primary_cutoff(
    shared_cutoff: Option<&Arc<s3v_query::snapshot::GlobalApproxCutoff>>,
    primary_coord: Option<&(usize, Arc<s3v_query::snapshot::GlobalRerankCoordinator>)>,
) {
    if let (Some(shared), Some((slot, coord))) = (shared_cutoff, primary_coord) {
        coord.merge_slot_cutoff(*slot, shared);
    }
}

pub(super) fn publish_duplicate_cutoff(
    shared_cutoff: Option<&Arc<s3v_query::snapshot::GlobalApproxCutoff>>,
    dup_isolated: Option<&Arc<s3v_query::snapshot::GlobalApproxCutoff>>,
) {
    if let (Some(shared), Some(iso)) = (shared_cutoff, dup_isolated) {
        shared.merge_from(iso);
    }
}

#[cfg(test)]
tokio::task_local! {
    static IN_HEDGE_DUPLICATE: bool;
}

#[cfg(test)]
pub(super) fn is_hedge_duplicate_attempt() -> bool {
    IN_HEDGE_DUPLICATE.try_with(|v| *v).unwrap_or(false)
}

#[allow(clippy::too_many_arguments)]
async fn run_snapshot_shard_with_optional_hedge(
    engine: &Engine,
    shard_id: IndexId,
    cut: Snapshot,
    vector: &[f32],
    top_k: usize,
    filter: Option<&Filter>,
    deadline: tokio::time::Instant,
    per_shard_rerank: Option<usize>,
    coordinator: Option<(usize, Arc<s3v_query::snapshot::GlobalRerankCoordinator>)>,
    plan_for_dup: Option<(&GlobalRerankPlan, bool)>,
    hedge_policy: Option<&Arc<crate::api::wave_policy::StragglerHedgePolicy>>,
    request_hedge_budget: &std::sync::atomic::AtomicUsize,
) -> Result<WaveShardResult> {
    let shard_started = std::time::Instant::now();
    #[cfg(test)]
    let hedge_policy = hedge_policy.filter(|p| p.allows_test_shard(&shard_id.index));
    let Some(policy) = hedge_policy else {
        let (outcome, effective_hits) = query_snapshot_once(
            engine,
            shard_id.clone(),
            cut,
            vector,
            top_k,
            filter,
            deadline,
            per_shard_rerank,
            coordinator,
        )
        .await?;
        return Ok((
            shard_id,
            outcome,
            None,
            effective_hits,
            shard_started.elapsed(),
        ));
    };

    let shared_cutoff = plan_for_dup.and_then(|(plan, _)| plan.shared_cutoff());
    let primary_coord = coordinator
        .as_ref()
        .map(|(slot, coord)| (*slot, Arc::clone(coord)));

    let primary_fut = query_snapshot_once(
        engine,
        shard_id.clone(),
        cut.clone(),
        vector,
        top_k,
        filter,
        deadline,
        per_shard_rerank,
        coordinator,
    );
    tokio::pin!(primary_fut);
    let hedge_delay = policy.current_hedge_delay();

    let (outcome, effective_hits) = tokio::select! {
        biased;
        res = &mut primary_fut => {
            let val = res?;
            publish_primary_cutoff(shared_cutoff, primary_coord.as_ref());
            val
        }
        () = tokio::time::sleep(hedge_delay) => {
            let pressure = engine.wave_pressure();
            match policy.try_acquire_hedge(request_hedge_budget, pressure) {
                crate::api::wave_policy::HedgeAttemptOutcome::Acquired(hedge_guard) => {
                    engine.metrics().observe_sharded_hedge_launched();
                    crate::api::charge_active_request_work(1);
                    let dup_isolated = shared_cutoff.map(|shared| shared.snapshot_isolated());
                    let dup_coord = plan_for_dup.map(|(plan, filtered)| {
                        let cutoff = dup_isolated
                            .clone()
                            .or_else(|| plan.shared_cutoff().cloned());
                        (0usize, plan.coordinator_with_cutoff(1, filtered, cutoff))
                    });
                    let dup_query = query_snapshot_once(
                        engine,
                        shard_id.clone(),
                        cut,
                        vector,
                        top_k,
                        filter,
                        deadline,
                        per_shard_rerank,
                        dup_coord,
                    );
                    #[cfg(test)]
                    let dup_fut = IN_HEDGE_DUPLICATE.scope(true, dup_query);
                    #[cfg(not(test))]
                    let dup_fut = dup_query;
                    tokio::pin!(dup_fut);
                    tokio::select! {
                        biased;
                        res = &mut primary_fut => {
                            match res {
                                Ok(val) => {
                                    publish_primary_cutoff(shared_cutoff, primary_coord.as_ref());
                                    val
                                }
                                Err(prim_err) => {
                                    if is_retryable_hedge_error(&prim_err) {
                                        match dup_fut.await {
                                            Ok(val) => {
                                                engine.metrics().observe_sharded_hedge_won();
                                                publish_duplicate_cutoff(
                                                    shared_cutoff,
                                                    dup_isolated.as_ref(),
                                                );
                                                val
                                            }
                                            Err(_) => return Err(prim_err),
                                        }
                                    } else {
                                        return Err(prim_err);
                                    }
                                }
                            }
                        }
                        res = &mut dup_fut => {
                            match res {
                                Ok(val) => {
                                    engine.metrics().observe_sharded_hedge_won();
                                    publish_duplicate_cutoff(
                                        shared_cutoff,
                                        dup_isolated.as_ref(),
                                    );
                                    val
                                }
                                Err(_) => {
                                    drop(hedge_guard);
                                    let val = primary_fut.await?;
                                    publish_primary_cutoff(shared_cutoff, primary_coord.as_ref());
                                    val
                                }
                            }
                        }
                    }
                }
                crate::api::wave_policy::HedgeAttemptOutcome::SuppressedPressure => {
                    engine.metrics().observe_sharded_hedge_suppressed_pressure();
                    let val = primary_fut.await?;
                    publish_primary_cutoff(shared_cutoff, primary_coord.as_ref());
                    val
                }
                crate::api::wave_policy::HedgeAttemptOutcome::BudgetExhausted => {
                    engine.metrics().observe_sharded_hedge_budget_exhausted();
                    let val = primary_fut.await?;
                    publish_primary_cutoff(shared_cutoff, primary_coord.as_ref());
                    val
                }
                crate::api::wave_policy::HedgeAttemptOutcome::Disabled => {
                    let val = primary_fut.await?;
                    publish_primary_cutoff(shared_cutoff, primary_coord.as_ref());
                    val
                }
            }
        }
    };
    let elapsed = shard_started.elapsed();
    policy.record_shard_service_time(elapsed);
    Ok((shard_id, outcome, None, effective_hits, elapsed))
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) async fn probe_vector_snapshots(
    engine: &Engine,
    targets: Vec<(IndexId, Snapshot)>,
    vector: &[f32],
    top_k: usize,
    filter: Option<&Filter>,
    consistency: ReadConsistency,
    deadline: tokio::time::Instant,
    deferred_contexts: &mut Vec<Option<ShardDeferredContext>>,
    request_hedge_budget: &std::sync::atomic::AtomicUsize,
) -> Result<VectorProbeOutcome> {
    probe_vector_snapshots_with_owner(
        engine,
        targets,
        vector,
        top_k,
        filter,
        consistency,
        deadline,
        None,
        deferred_contexts,
        request_hedge_budget,
        None,
    )
    .await
}

tokio::task_local! {
    static EXPLAIN_SHARD_ORDINALS: Arc<std::collections::HashMap<IndexId, usize>>;
}

pub(super) fn with_explain_shard_ordinals<'a, F>(
    shards: &[IndexId],
    fut: F,
) -> futures::future::Either<F, std::pin::Pin<Box<dyn Future<Output = F::Output> + Send + 'a>>>
where
    F: Future + Send + 'a,
{
    if !s3v_query::snapshot::explain::is_active() {
        return futures::future::Either::Left(fut);
    }
    let map: std::collections::HashMap<IndexId, usize> = shards
        .iter()
        .enumerate()
        .map(|(idx, id)| (id.clone(), idx))
        .collect();
    futures::future::Either::Right(Box::pin(EXPLAIN_SHARD_ORDINALS.scope(Arc::new(map), fut)))
}

#[inline]
pub(super) fn explain_shard_ordinal(shard_id: &IndexId, fallback_slot: usize) -> usize {
    EXPLAIN_SHARD_ORDINALS
        .try_with(|map| map.get(shard_id).copied())
        .ok()
        .flatten()
        .unwrap_or(fallback_slot)
}

#[cfg(feature = "lexical-search")]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_hybrid_vec_shard_explained<'a>(
    idx: usize,
    round: usize,
    engine: &'a Engine,
    vec_owner: Option<s3v_query::snapshot::ShardKeyOwnership>,
    shard_id: IndexId,
    cut: Snapshot,
    prepared_vector: &'a [f32],
    top_k: usize,
    filter: Option<&'a Filter>,
    deadline: tokio::time::Instant,
) -> futures::future::BoxFuture<'a, Result<crate::engine::EngineVectorOutcome>> {
    let inner = Box::pin(async move {
        let mut stage = VectorReadStage::default();
        engine
            .query_vector_documents_deferred_on_snapshot(
                &shard_id,
                cut,
                prepared_vector,
                top_k,
                filter,
                Some(deadline),
                &mut stage,
            )
            .await
    });
    Box::pin(s3v_query::snapshot::explain::scope_shard(
        idx,
        round,
        s3v_query::snapshot::with_shard_key_ownership(vec_owner, inner),
    ))
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn probe_vector_snapshots_with_owner(
    engine: &Engine,
    targets: Vec<(IndexId, Snapshot)>,
    vector: &[f32],
    top_k: usize,
    filter: Option<&Filter>,
    consistency: ReadConsistency,
    deadline: tokio::time::Instant,
    owner_map: Option<&ShardOwnershipMap<'_>>,
    deferred_contexts: &mut Vec<Option<ShardDeferredContext>>,
    request_hedge_budget: &std::sync::atomic::AtomicUsize,
    shared_cutoff: Option<Arc<s3v_query::snapshot::GlobalApproxCutoff>>,
) -> Result<VectorProbeOutcome> {
    probe_vector_snapshots_with_owner_and_plan(
        engine,
        targets,
        None,
        vector,
        top_k,
        filter,
        consistency,
        deadline,
        owner_map,
        deferred_contexts,
        request_hedge_budget,
        shared_cutoff,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn probe_vector_snapshots_with_owner_and_plan(
    engine: &Engine,
    targets: Vec<(IndexId, Snapshot)>,
    orig_ordinals: Option<&[usize]>,
    vector: &[f32],
    top_k: usize,
    filter: Option<&Filter>,
    consistency: ReadConsistency,
    deadline: tokio::time::Instant,
    owner_map: Option<&ShardOwnershipMap<'_>>,
    deferred_contexts: &mut Vec<Option<ShardDeferredContext>>,
    request_hedge_budget: &std::sync::atomic::AtomicUsize,
    shared_cutoff: Option<Arc<s3v_query::snapshot::GlobalApproxCutoff>>,
    shared_plan: Option<&SharedRerankPlan>,
) -> Result<VectorProbeOutcome> {
    let indexed_targets: Vec<(usize, IndexId, Snapshot)> = targets
        .into_iter()
        .enumerate()
        .map(|(i, (shard_id, cut))| {
            let ord = orig_ordinals.and_then(|o| o.get(i).copied()).unwrap_or(i);
            (ord, shard_id, cut)
        })
        .collect();
    let indexed_targets: Vec<(usize, IndexId, Snapshot)> = if let Some(active_filter) = filter {
        let compiled = s3v_format::checkpoint::CompiledPageFilter::compile(active_filter);
        indexed_targets
            .into_iter()
            .filter(|(_, shard_id, cut)| {
                !engine.shard_filter_definitely_empty_on_snapshot_compiled(
                    shard_id,
                    cut,
                    &compiled,
                    active_filter,
                )
            })
            .collect()
    } else {
        indexed_targets
    };
    let mut surviving_ordinals = Vec::with_capacity(indexed_targets.len());
    let mut targets = Vec::with_capacity(indexed_targets.len());
    for (ord, shard_id, cut) in indexed_targets {
        surviving_ordinals.push(ord);
        targets.push((shard_id, cut));
    }
    let target_len = targets.len();
    if target_len == 0 {
        return Ok(VectorProbeOutcome::default());
    }
    let explain_active = s3v_query::snapshot::explain::is_active();
    let explain_probe_started = explain_active.then(std::time::Instant::now);
    let explain_round = if explain_active {
        s3v_query::snapshot::explain::current_expansion_round()
    } else {
        0
    };
    if explain_active {
        s3v_query::snapshot::explain::add_probed_shards(target_len);
    }
    let hedge_policy = active_hedge_policy(engine, consistency);
    let fanout = shard_cpu_fanout(engine);
    let base_deferred_len = deferred_contexts.len();
    let mut payloads = Vec::new();
    let mut payload_ordinals = Vec::new();
    let mut scanned_vectors = 0u64;
    let mut effective_raw_hits = 0usize;
    let filtered = filter.is_some();
    let owned_plan;
    let (global_plan, per_shard_rerank) = match shared_plan {
        Some(shared) => (shared.plan.as_deref(), shared.per_shard_rerank),
        None => {
            owned_plan = SharedRerankPlan::for_request(
                engine,
                target_len,
                top_k,
                filtered,
                shared_cutoff,
                hedge_policy.is_some(),
            );
            (owned_plan.plan.as_deref(), owned_plan.per_shard_rerank)
        }
    };
    if let Some(plan) = global_plan {
        let hedge_ref = hedge_policy;
        let budget_ref = request_hedge_budget;
        run_coordinated_waves_with_owner(
            engine,
            targets,
            plan,
            filtered,
            false,
            owner_map,
            Some(&surviving_ordinals),
            &mut payloads,
            Some(&mut payload_ordinals),
            deferred_contexts,
            &mut scanned_vectors,
            &mut effective_raw_hits,
            None,
            top_k,
            base_deferred_len,
            |slot, (shard_id, cut), coordinator| {
                let owner = owner_map.and_then(|m| m.ownership_for_shard(&shard_id));
                let shard_index = if explain_active {
                    explain_shard_ordinal(&shard_id, slot)
                } else {
                    0
                };
                let inner = s3v_query::snapshot::with_shard_key_ownership(
                    owner,
                    run_snapshot_shard_with_optional_hedge(
                        engine,
                        shard_id,
                        cut,
                        vector,
                        top_k,
                        filter,
                        deadline,
                        per_shard_rerank,
                        Some((slot, coordinator)),
                        Some((plan, filtered)),
                        hedge_ref,
                        budget_ref,
                    ),
                );
                if explain_active {
                    s3v_query::snapshot::explain::scope_shard(shard_index, explain_round, inner)
                        .boxed()
                } else {
                    inner.boxed()
                }
            },
        )
        .await?;
    } else {
        let hedge_ref = hedge_policy;
        let budget_ref = request_hedge_budget;
        let results = run_work_stealing_fanout(engine, targets, fanout, |slot, (shard_id, cut)| {
            let owner = owner_map.and_then(|m| m.ownership_for_shard(&shard_id));
            let shard_index = if explain_active {
                explain_shard_ordinal(&shard_id, slot)
            } else {
                0
            };
            let inner = s3v_query::snapshot::with_shard_key_ownership(
                owner,
                run_snapshot_shard_with_optional_hedge(
                    engine,
                    shard_id,
                    cut,
                    vector,
                    top_k,
                    filter,
                    deadline,
                    per_shard_rerank,
                    None,
                    None,
                    hedge_ref,
                    budget_ref,
                ),
            );
            if explain_active {
                s3v_query::snapshot::explain::scope_shard(shard_index, explain_round, inner).boxed()
            } else {
                inner.boxed()
            }
        })
        .await?;
        let slowest_shard = results
            .iter()
            .map(|(_, _, _, _, elapsed)| *elapsed)
            .max()
            .unwrap_or(Duration::ZERO);
        engine
            .metrics()
            .observe_sharded_wave(false, results.len(), slowest_shard, None, false);
        let pruned = fold_and_prune_wave_with_ordinals(
            results
                .into_iter()
                .enumerate()
                .map(|(i, (id, out, st, hits, _))| (surviving_ordinals[i], id, out, st, hits)),
            owner_map,
            &mut payloads,
            Some(&mut payload_ordinals),
            deferred_contexts,
            &mut scanned_vectors,
            &mut effective_raw_hits,
            None,
            top_k,
            base_deferred_len,
        );
        engine.metrics().observe_sharded_pruned_contexts(pruned);
    }
    if let Some(started) = explain_probe_started {
        s3v_query::snapshot::explain::record_shard_probe_us(
            s3v_query::snapshot::explain::saturating_u64_us(started.elapsed().as_micros()),
        );
    }
    Ok(VectorProbeOutcome {
        payloads,
        payload_ordinals,
        scanned: scanned_vectors,
        effective_raw_hits,
        probed_shards: target_len,
    })
}
