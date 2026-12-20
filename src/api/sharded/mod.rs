//! Bounded `K`-shard fan-out and deterministic merge helpers for logical indexes.
//!
//! Single-shard indexes (`!record.is_sharded()`) never enter this module.

mod executor;
mod mutations;
mod planner;
mod probing;
mod routing;
mod snapshots;
#[cfg(test)]
mod tests;

use self::executor::{
    ShardedExecutionContext, execute_vector_shard_probe, execute_vector_snapshot_probe,
    materialize_merged_winners,
};

#[cfg(test)]
pub(super) use self::mutations::{
    maybe_pause_before_freshness_apply_for_test, maybe_pause_before_freshness_publish_cas_for_test,
};
#[cfg(test)]
use self::planner::{ExpansionBatchPolicy, FlatExpansionPlan, RerankBudgetInput, RerankBudgetPlan};
use self::planner::{SHARD_FANOUT_CONCURRENCY, shard_target_indices, should_use_global_rerank};
#[allow(unused_imports)]
pub(super) use self::routing::{global_rerank_limits, sharded_per_shard_rerank};
#[cfg(test)]
use self::snapshots::select_sharded_query_snapshots_for;
pub(super) use self::{
    mutations::{
        ensure_shards_marked_active_before_write, list_vectors_sharded,
        recover_lagging_freshness_authority, recover_lagging_freshness_authority_for_binding,
        write_mutations_sharded,
    },
    probing::new_request_hedge_budget,
    routing::{ShardFilterEligibility, resolve_global_tree_routes_with_eligibility},
    snapshots::{
        select_sharded_query_snapshots, select_sharded_query_snapshots_for_with_freshness_proof,
        select_sharded_query_snapshots_for_with_freshness_proof_stats,
    },
};

#[cfg(any(test, feature = "lexical-search"))]
use self::probing::ShardHitPayload;
#[cfg(feature = "lexical-search")]
use self::probing::{
    fold_and_prune_wave, outcome_hit_len, payload_source, prune_unreferenced_deferred_contexts,
    run_hybrid_vec_shard_explained,
};
use self::{
    probing::{
        probe_vector_shards, probe_vector_snapshots_with_owner, with_explain_shard_ordinals,
    },
    routing::{
        ExpansionFoldTarget, FilteredExpansionPlanner, new_query_shared_cutoff,
        resolve_global_tree_routes_with_tree,
    },
};

#[cfg(test)]
use self::{
    mutations::{
        BoundedVecWriter, LogicalIdempotencyAttempt, LogicalIdempotencyChunk,
        LogicalIdempotencyReceipt, MAX_LOGICAL_IDEMPOTENCY_ATTEMPTS,
        MAX_LOGICAL_IDEMPOTENCY_RECEIPT_BYTES, decode_logical_receipt, encode_logical_receipt,
    },
    probing::{
        STAGE_B_SHARED_PAGE_BUDGET, explain_shard_ordinal, is_hedge_duplicate_attempt,
        is_wave_overlap_healthy, merge_vector_hits, probe_vector_snapshots,
        publish_duplicate_cutoff, publish_primary_cutoff, run_coordinated_waves,
        run_work_stealing_fanout,
    },
    routing::{
        GlobalRerankPlan, global_rerank_wave_width, normalize_l0_centroid_distance,
        remaining_shard_indices, route_shards_for_tree, should_expand_filtered_wave,
    },
};
#[cfg(test)]
use crate::{engine::EngineVectorOutcome, model::Mutation};
#[cfg(test)]
use std::time::Duration;

use super::{
    Api,
    native::{
        NativeQueryHit, NativeQueryMode, NativeQueryRequest, NativeQueryResponse, QueryMeterStats,
        compute_facets,
    },
};
use crate::{
    Error, Result,
    catalog::IndexRecord,
    engine::{Engine, Principal, ReadConsistency, VectorReadStage, vector_read_deadline},
    model::{IndexId, Snapshot, VersionedDocument},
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
fn shard_cpu_fanout(engine: &Engine) -> usize {
    engine.cpu_tasks().clamp(1, SHARD_FANOUT_CONCURRENCY)
}

fn shard_engine_op_fanout(engine: &Engine) -> usize {
    engine.max_operations().clamp(1, SHARD_FANOUT_CONCURRENCY)
}

fn shard_snapshot_fanout(engine: &Engine) -> usize {
    engine.max_operations().clamp(SHARD_FANOUT_CONCURRENCY, 128)
}

#[derive(Clone, Copy)]
struct ShardOwnership<'a> {
    record: &'a IndexRecord,
    shard_idx: usize,
}

impl<'a> ShardOwnership<'a> {
    fn new(record: &'a IndexRecord, shard_idx: usize) -> Self {
        Self { record, shard_idx }
    }

    fn owns_key(self, key: &str) -> bool {
        self.record.shard_for_key(key) == self.shard_idx
    }
}

struct ShardOwnershipMap<'a> {
    record: &'a IndexRecord,
    map: Arc<s3v_format::VirtualPartitionMap>,
    index_by_shard: std::collections::HashMap<&'a IndexId, usize>,
}

impl<'a> ShardOwnershipMap<'a> {
    fn new(record: &'a IndexRecord) -> Option<Self> {
        let map = Arc::new(record.virtual_partition_map.as_ref()?.clone());
        let index_by_shard = record
            .effective_shards()
            .iter()
            .enumerate()
            .map(|(idx, shard_id)| (shard_id, idx))
            .collect();
        Some(Self {
            record,
            map,
            index_by_shard,
        })
    }

    fn owns_key(&self, shard_id: &IndexId, key: &str) -> bool {
        match self.index_by_shard.get(shard_id) {
            Some(&shard_idx) => self.record.shard_for_key(key) == shard_idx,
            None => true,
        }
    }

    fn ownership_for_shard(
        &self,
        shard_id: &IndexId,
    ) -> Option<s3v_query::snapshot::ShardKeyOwnership> {
        self.index_by_shard
            .get(shard_id)
            .map(|&idx| s3v_query::snapshot::ShardKeyOwnership::new(Arc::clone(&self.map), idx))
    }
}

/// Partition point-lookup `keys` via `IndexRecord::shard_for_key`, fetch only matching shards in
/// parallel (`<= 64`, bounded by `engine.max_operations()`), and merge the resulting records.
pub(super) async fn get_vectors_sharded(
    api: &Api,
    principal: &Principal,
    record: &IndexRecord,
    keys: &[String],
    stage: &mut VectorReadStage,
) -> Result<BTreeMap<String, VersionedDocument>> {
    const MAX_REBALANCE_READ_RETRIES: usize = 3;
    let fence = api.rebalance_fence(&record.id.tenant, &record.bucket, &record.name);
    for retry in 0..=MAX_REBALANCE_READ_RETRIES {
        let rebalance_guard = fence.read_owned().await;
        let resolved = api.resolve_fenced_record(&fence, record).await?;
        let active = resolved.as_ref();
        let engine = &api.engine;
        let shards = active.effective_shards();
        let mut per_shard: BTreeMap<usize, Vec<String>> = BTreeMap::new();
        for key in keys {
            let idx = active.shard_for_key(key);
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
        if api.revalidate_sharded_read_routing(active).await?.is_some() {
            drop(rebalance_guard);
            if retry < MAX_REBALANCE_READ_RETRIES {
                continue;
            }
            return Err(Error::Fenced);
        }
        return Ok(merged);
    }
    Err(Error::Fenced)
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
    const MAX_REBALANCE_READ_RETRIES: usize = 3;
    let fence = api.rebalance_fence(&record.id.tenant, &record.bucket, &record.name);
    let deadline = vector_read_deadline();
    let mut total_scanned = 0u64;
    for retry in 0..=MAX_REBALANCE_READ_RETRIES {
        let rebalance_guard = fence.read_owned().await;
        let resolved = api.resolve_fenced_record(&fence, record).await?;
        let active = resolved.as_ref();
        let engine = &api.engine;
        let shards = active.effective_shards();
        if shards.is_empty() || top_k == 0 {
            return Ok((Vec::new(), BTreeMap::new(), total_scanned));
        }
        let owner_map = ShardOwnershipMap::new(active);

        let plan_started = std::time::Instant::now();
        let (routed_indices, routed_tree) = if allowed_shards.is_none() {
            resolve_global_tree_routes_with_tree(api, active, vector, filter.is_some()).await?
        } else {
            (None, None)
        };
        let initial_indices = match routed_indices.as_deref() {
            Some(routed) => routed.to_vec(),
            None => shard_target_indices(shards.len(), allowed_shards),
        };
        engine
            .metrics()
            .observe_sharded_plan(plan_started.elapsed());
        if initial_indices.is_empty() {
            if api.revalidate_sharded_read_routing(active).await?.is_some() {
                drop(rebalance_guard);
                if retry < MAX_REBALANCE_READ_RETRIES {
                    continue;
                }
                return Err(Error::Fenced);
            }
            return Ok((Vec::new(), BTreeMap::new(), total_scanned));
        }

        let skip_matched = s3v_query::snapshot::skip_matched_records();
        let prepared = Arc::new(s3v_query::snapshot::PreparedVectorQuery::new(
            active.schema.metric,
            active.schema.dimension,
            vector,
        ));
        let mut local_stage = VectorReadStage::default();
        *stage = VectorReadStage::default();
        let (merged_payloads, mut deferred_contexts, scanned) =
            match s3v_query::snapshot::with_prepared_vector_query(
                Arc::clone(&prepared),
                async {
                    let prepared_vector = prepared.vector();
                    let shared_cutoff = (filter.is_some() && shards.len() > 1)
                        .then(|| new_query_shared_cutoff(engine, top_k))
                        .flatten();
                    let mut deferred_contexts = Vec::new();
                    let initial = {
                        let hedge_budget = std::sync::atomic::AtomicUsize::new(0);
                        let exec_ctx = ShardedExecutionContext::flat(
                            top_k,
                            false,
                            deadline,
                            &hedge_budget,
                            shared_cutoff.clone(),
                        );
                        execute_vector_shard_probe(
                            engine,
                            principal,
                            shards,
                            initial_indices.clone(),
                            None,
                            prepared_vector,
                            top_k,
                            filter,
                            owner_map.as_ref(),
                            &exec_ctx,
                            &mut deferred_contexts,
                            &mut local_stage,
                        )
                        .boxed()
                        .await?
                        .probe
                    };
                    let mut scanned = initial.scanned;
                    let initial_raw_hits = initial.effective_raw_hits;
                    let mut merged_payloads = initial.payloads;

                    if filter.is_some()
                        && let Some(routed) = routed_indices.as_deref()
                    {
                        let mut ignored_age = 0u64;
                        let expand_plan_started = std::time::Instant::now();
                        let mut planner = FilteredExpansionPlanner::new(
                            api,
                            active,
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
                        engine
                            .metrics()
                            .observe_sharded_plan(expand_plan_started.elapsed());
                        while let Some(batch_indices) =
                            planner.begin_round(&merged_payloads, top_k, false)
                        {
                            let batch_len = batch_indices.len();
                            let extra = probe_vector_shards(
                                engine,
                                principal,
                                shards,
                                &batch_indices,
                                prepared_vector,
                                top_k,
                                filter,
                                deadline,
                                owner_map.as_ref(),
                                &mut deferred_contexts,
                                &mut local_stage,
                                shared_cutoff.clone(),
                            )
                            .boxed()
                            .await?;
                            let mut fold = ExpansionFoldTarget {
                                merged_payloads: &mut merged_payloads,
                                deferred_contexts: &mut deferred_contexts,
                                scanned: Some(&mut scanned),
                                prune_metric_engine: Some(engine),
                            };
                            planner.fold_round(&mut fold, top_k, batch_len, extra);
                        }
                    }
                    Ok::<_, Error>((merged_payloads, deferred_contexts, scanned))
                }
                .boxed(),
            )
            .await
            {
                Ok(v) => v,
                Err(err) => {
                    *stage = local_stage;
                    return Err(err);
                }
            };

        if !skip_matched {
            *stage = VectorReadStage::Materialize;
        } else {
            *stage = local_stage;
        }
        let (merged_hits, winning_records) = materialize_merged_winners(
            engine,
            merged_payloads,
            &mut deferred_contexts,
            !skip_matched,
            deadline,
        )
        .await?;
        total_scanned = total_scanned.saturating_add(scanned);
        if api.revalidate_sharded_read_routing(active).await?.is_some() {
            drop(rebalance_guard);
            if retry < MAX_REBALANCE_READ_RETRIES {
                continue;
            }
            return Err(Error::Fenced);
        }
        return Ok((merged_hits, winning_records, total_scanned));
    }
    Err(Error::Fenced)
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
            ..QueryMeterStats::default()
        },
    ))
}

/// Execute a single `NativeQueryMode::Vector` request over only the routed shard subset,
/// expanding snapshot selection and probes to remaining shards only when filtered underfill
/// occurs.
#[cfg(test)]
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
    let request_hedge_budget = new_request_hedge_budget(&api.engine, consistency);
    execute_native_vector_query_sharded_with_eligibility_and_budget(
        api,
        principal,
        record,
        routed_indices,
        None,
        initial_snapshots,
        consistency,
        snapshot_age_ms,
        eligibility,
        None,
        request,
        facet_fields,
        max_facet_buckets_per_field,
        &request_hedge_budget,
        vector_read_deadline(),
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn execute_native_vector_query_sharded_with_eligibility_and_budget(
    api: &Api,
    principal: &Principal,
    record: &IndexRecord,
    routed_indices: Option<Vec<usize>>,
    routed_tree: Option<Arc<crate::checkpoint::LoadedGlobalReadTree>>,
    initial_snapshots: BTreeMap<usize, Snapshot>,
    consistency: ReadConsistency,
    snapshot_age_ms: u64,
    eligibility: Option<ShardFilterEligibility>,
    freshness_proof: Option<&crate::checkpoint::snapshot_freshness::VerifiedIndexFreshnessProof>,
    request: NativeQueryRequest,
    facet_fields: Vec<String>,
    max_facet_buckets_per_field: usize,
    request_hedge_budget: &std::sync::atomic::AtomicUsize,
    deadline: tokio::time::Instant,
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
    if let Some(elig) = eligibility.as_ref() {
        s3v_query::snapshot::explain::record_eligible_shards(elig.eligible_count());
        s3v_query::snapshot::explain::record_pruned_empty_shards(elig.skipped_count());
    } else {
        s3v_query::snapshot::explain::record_eligible_shards(record.effective_shards().len());
    }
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
                explain: None,
            },
            QueryMeterStats {
                scanned_vectors: 0,
                lexical_docs_scored: 0,
                queried_bytes: (vector.len() as u64).saturating_mul(4),
                ..QueryMeterStats::default()
            },
            Vec::new(),
        ));
    }
    let shards = record.effective_shards();
    let owner_map = ShardOwnershipMap::new(record);
    let mut probed_indices: Vec<usize> = initial_snapshots.keys().copied().collect();
    s3v_query::snapshot::explain::record_initial_selected_shards(probed_indices.len());
    let targets: Vec<(IndexId, Snapshot)> = initial_snapshots
        .into_iter()
        .map(|(idx, cut)| (shards[idx].clone(), cut))
        .collect();
    let prepared = Arc::new(s3v_query::snapshot::PreparedVectorQuery::new(
        record.schema.metric,
        record.schema.dimension,
        vector,
    ));
    let (merged_payloads, mut deferred_contexts, scanned_vectors, snapshot_age_ms) =
        with_explain_shard_ordinals(
            shards,
            s3v_query::snapshot::with_skip_matched_records(
                !need_docs,
                s3v_query::snapshot::with_prepared_vector_query(
                    Arc::clone(&prepared),
                    async {
                        let prepared_vector = prepared.vector();
                        let initial_probed = targets.len();
                        let shared_cutoff = (request.filter.is_some() && shards.len() > 1)
                            .then(|| new_query_shared_cutoff(engine, request.top_k))
                            .flatten();
                        let mut deferred_contexts = Vec::new();
                        let initial = {
                            let admit_started = std::time::Instant::now();
                            let _engine_permit = engine.admit_operation()?;
                            let admit_elapsed = admit_started.elapsed();
                            s3v_query::snapshot::explain::record_admit_wait_us(
                                s3v_query::snapshot::explain::saturating_u64_us(
                                    admit_elapsed.as_micros(),
                                ),
                            );
                            engine
                                .metrics()
                                .observe_sharded_admission_wait(admit_elapsed);
                            let exec_ctx = ShardedExecutionContext::flat(
                                request.top_k,
                                need_facets,
                                deadline,
                                request_hedge_budget,
                                shared_cutoff.clone(),
                            );
                            execute_vector_snapshot_probe(
                                engine,
                                targets,
                                None,
                                prepared_vector,
                                request.top_k,
                                request.filter.as_ref(),
                                consistency,
                                owner_map.as_ref(),
                                &exec_ctx,
                                &mut deferred_contexts,
                            )
                            .boxed()
                            .await?
                            .probe
                        };
                        let mut scanned_vectors = initial.scanned;
                        let initial_raw_hits = initial.effective_raw_hits;
                        let mut merged_payloads = initial.payloads;

                        if request.filter.is_some()
                            && let Some(routed) = routed_indices.as_deref()
                        {
                            let expand_plan_started = std::time::Instant::now();
                            let mut planner = FilteredExpansionPlanner::new_with_freshness_proof(
                                api,
                                record,
                                routed_tree.as_deref(),
                                prepared_vector,
                                routed,
                                request.filter.as_ref(),
                                eligibility.as_ref(),
                                freshness_proof,
                                consistency,
                                &mut snapshot_age_ms,
                                initial_probed,
                                initial_raw_hits,
                            )
                            .await?;
                            engine
                                .metrics()
                                .observe_sharded_plan(expand_plan_started.elapsed());
                            while let Some(batch_indices) =
                                planner.begin_round(&merged_payloads, request.top_k, true)
                            {
                                let select_started = s3v_query::snapshot::explain::start_timer();
                                let (extra_snapshots, extra_age, proof_verified_expired) =
                                    select_sharded_query_snapshots_for_with_freshness_proof_stats(
                                        engine,
                                        principal,
                                        record,
                                        consistency,
                                        Some(&batch_indices),
                                        freshness_proof,
                                    )
                                    .await?;
                                s3v_query::snapshot::explain::add_expansion_selected_shards(
                                    extra_snapshots.len(),
                                );
                                if proof_verified_expired > 0 {
                                    s3v_query::snapshot::explain::add_proof_verified_expansion_shards(
                                        proof_verified_expired,
                                    );
                                }
                                if let Some(started) = select_started {
                                    s3v_query::snapshot::explain::record_snapshot_select_us(
                                        s3v_query::snapshot::explain::saturating_u64_us(
                                            started.elapsed().as_micros(),
                                        ),
                                    );
                                }
                                snapshot_age_ms = snapshot_age_ms.max(extra_age);
                                probed_indices.extend(extra_snapshots.keys().copied());
                                let batch_probed = extra_snapshots.len();
                                let extra_targets: Vec<(IndexId, Snapshot)> = extra_snapshots
                                    .into_iter()
                                    .map(|(idx, cut)| (shards[idx].clone(), cut))
                                    .collect();
                                let extra = {
                                    let admit_started = std::time::Instant::now();
                                    let _engine_permit = engine.admit_operation()?;
                                    let admit_elapsed = admit_started.elapsed();
                                    s3v_query::snapshot::explain::record_admit_wait_us(
                                        s3v_query::snapshot::explain::saturating_u64_us(
                                            admit_elapsed.as_micros(),
                                        ),
                                    );
                                    engine
                                        .metrics()
                                        .observe_sharded_admission_wait(admit_elapsed);
                                    probe_vector_snapshots_with_owner(
                                        engine,
                                        extra_targets,
                                        prepared_vector,
                                        request.top_k,
                                        request.filter.as_ref(),
                                        consistency,
                                        deadline,
                                        owner_map.as_ref(),
                                        &mut deferred_contexts,
                                        request_hedge_budget,
                                        shared_cutoff.clone(),
                                    )
                                    .boxed()
                                    .await?
                                };
                                let mut fold = ExpansionFoldTarget {
                                    merged_payloads: &mut merged_payloads,
                                    deferred_contexts: &mut deferred_contexts,
                                    scanned: Some(&mut scanned_vectors),
                                    prune_metric_engine: None,
                                };
                                planner.fold_round(&mut fold, request.top_k, batch_probed, extra);
                            }
                        }
                        Ok::<_, Error>((
                            merged_payloads,
                            deferred_contexts,
                            scanned_vectors,
                            snapshot_age_ms,
                        ))
                    }
                    .boxed(),
                ),
            ),
        )
        .await?;

    let (merged_hits, winning_records) = materialize_merged_winners(
        engine,
        merged_payloads,
        &mut deferred_contexts,
        need_docs,
        deadline,
    )
    .await?;
    let shard_maps = if winning_records.is_empty() {
        Vec::new()
    } else {
        vec![Arc::new(winning_records)]
    };

    let (hits, stats) = build_native_vector_outcome(
        merged_hits,
        &shard_maps,
        scanned_vectors,
        vector.len(),
        &request,
        need_docs,
    )?;
    let facets_started = s3v_query::snapshot::explain::start_timer();
    let facets = compute_facets(&facet_fields, max_facet_buckets_per_field, &hits, |key| {
        lookup_shard_doc(&shard_maps, key)
    })?;
    if let Some(started) = facets_started {
        s3v_query::snapshot::explain::record_facet_compute_us(
            s3v_query::snapshot::explain::saturating_u64_us(started.elapsed().as_micros()),
        );
    }

    Ok((
        NativeQueryResponse {
            mode: request.mode,
            metric: record.schema.metric,
            consistency,
            snapshot_age_ms,
            hits,
            facets,
            explain: None,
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

#[cfg(test)]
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
    let request_hedge_budget = new_request_hedge_budget(&api.engine, consistency);
    execute_native_query_sharded_with_budget(
        api,
        record,
        snapshots,
        consistency,
        snapshot_age_ms,
        request,
        text_fields,
        facet_fields,
        max_facet_buckets_per_field,
        &request_hedge_budget,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn execute_native_query_sharded_with_budget(
    api: &Api,
    record: &IndexRecord,
    snapshots: &[Snapshot],
    consistency: ReadConsistency,
    snapshot_age_ms: u64,
    request: NativeQueryRequest,
    text_fields: Option<BTreeMap<String, f64>>,
    facet_fields: Vec<String>,
    max_facet_buckets_per_field: usize,
    request_hedge_budget: &std::sync::atomic::AtomicUsize,
) -> Result<(NativeQueryResponse, QueryMeterStats)> {
    let engine = &api.engine;
    let need_facets = !facet_fields.is_empty();
    let need_docs =
        request.include_vector || request.include_metadata || request.include_text || need_facets;
    let shards = record.effective_shards();
    let shard_len = shards.len();
    let owner_map = ShardOwnershipMap::new(record);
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
            if let Some(elig) = eligibility.as_ref() {
                s3v_query::snapshot::explain::record_eligible_shards(elig.eligible_count());
                s3v_query::snapshot::explain::record_pruned_empty_shards(elig.skipped_count());
            } else {
                s3v_query::snapshot::explain::record_eligible_shards(shard_len);
            }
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
                        explain: None,
                    },
                    stats,
                ));
            }
            let deadline = vector_read_deadline();
            let prepared = Arc::new(s3v_query::snapshot::PreparedVectorQuery::new(
                record.schema.metric,
                record.schema.dimension,
                vector,
            ));
            let plan_started = std::time::Instant::now();
            let (routed_indices, routed_tree) = resolve_global_tree_routes_with_eligibility(
                api,
                record,
                vector,
                request.filter.is_some(),
                eligibility.as_ref(),
            )
            .await?;
            let initial_indices = shard_target_indices(shard_len, routed_indices.as_deref());
            let plan_elapsed = plan_started.elapsed();
            s3v_query::snapshot::explain::record_routing_plan_us(
                s3v_query::snapshot::explain::saturating_u64_us(plan_elapsed.as_micros()),
            );
            if routed_tree.is_some() {
                s3v_query::snapshot::explain::record_global_tree_used();
            }
            engine.metrics().observe_sharded_plan(plan_elapsed);
            let targets: Vec<(IndexId, Snapshot)> = initial_indices
                .into_iter()
                .map(|idx| (shards[idx].clone(), snapshots[idx].clone()))
                .collect();
            let (merged_payloads, mut deferred_contexts, scanned_vectors) =
                with_explain_shard_ordinals(
                    shards,
                    s3v_query::snapshot::with_skip_matched_records(
                        !need_docs,
                        s3v_query::snapshot::with_prepared_vector_query(
                            Arc::clone(&prepared),
                            async {
                                let prepared_vector = prepared.vector();
                                let initial_probed = targets.len();
                                let shared_cutoff = (request.filter.is_some() && shards.len() > 1)
                                    .then(|| new_query_shared_cutoff(engine, request.top_k))
                                    .flatten();
                                let mut deferred_contexts = Vec::new();
                                let exec_ctx = ShardedExecutionContext::flat(
                                    request.top_k,
                                    need_facets,
                                    deadline,
                                    request_hedge_budget,
                                    shared_cutoff.clone(),
                                );
                                let initial = execute_vector_snapshot_probe(
                                    engine,
                                    targets,
                                    None,
                                    prepared_vector,
                                    request.top_k,
                                    request.filter.as_ref(),
                                    consistency,
                                    owner_map.as_ref(),
                                    &exec_ctx,
                                    &mut deferred_contexts,
                                )
                                .boxed()
                                .await?
                                .probe;
                                let mut scanned_vectors = initial.scanned;
                                let initial_raw_hits = initial.effective_raw_hits;
                                let mut merged_payloads = initial.payloads;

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
                                        planner.begin_round(&merged_payloads, request.top_k, true)
                                    {
                                        let batch_probed = batch_indices.len();
                                        let extra_targets: Vec<(IndexId, Snapshot)> = batch_indices
                                            .iter()
                                            .map(|&idx| {
                                                (shards[idx].clone(), snapshots[idx].clone())
                                            })
                                            .collect();
                                        let extra = probe_vector_snapshots_with_owner(
                                            engine,
                                            extra_targets,
                                            prepared_vector,
                                            request.top_k,
                                            request.filter.as_ref(),
                                            consistency,
                                            deadline,
                                            owner_map.as_ref(),
                                            &mut deferred_contexts,
                                            request_hedge_budget,
                                            shared_cutoff.clone(),
                                        )
                                        .boxed()
                                        .await?;
                                        let mut fold = ExpansionFoldTarget {
                                            merged_payloads: &mut merged_payloads,
                                            deferred_contexts: &mut deferred_contexts,
                                            scanned: Some(&mut scanned_vectors),
                                            prune_metric_engine: None,
                                        };
                                        planner.fold_round(
                                            &mut fold,
                                            request.top_k,
                                            batch_probed,
                                            extra,
                                        );
                                    }
                                }
                                Ok::<_, Error>((
                                    merged_payloads,
                                    deferred_contexts,
                                    scanned_vectors,
                                ))
                            }
                            .boxed(),
                        ),
                    ),
                )
                .await?;

            let (merged_hits, winning_records) = materialize_merged_winners(
                engine,
                merged_payloads,
                &mut deferred_contexts,
                need_docs,
                deadline,
            )
            .await?;
            let shard_maps = if winning_records.is_empty() {
                Vec::new()
            } else {
                vec![Arc::new(winning_records)]
            };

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
                let owner_ref = owner_map.as_ref();
                let mut stream = futures::stream::iter(
                    shards
                        .iter()
                        .cloned()
                        .zip(snapshots.iter().cloned())
                        .map(|(shard_id, cut)| {
                            let filter = request.filter.as_ref();
                            let owner = owner_ref.and_then(|m| m.ownership_for_shard(&shard_id));
                            async move {
                                let (mut result, mut shard_docs) =
                                    s3v_query::snapshot::with_shard_key_ownership(
                                        owner,
                                        engine.lexical_snapshot_observed(
                                            &shard_id,
                                            cut,
                                            text_query,
                                            request.top_k,
                                            filter,
                                            text_fields_ref,
                                            need_docs,
                                        ),
                                    )
                                    .await?;
                                if let Some(map) = owner_ref {
                                    result.hits.retain(|hit| map.owns_key(&shard_id, &hit.key));
                                    if need_docs && !shard_docs.is_empty() {
                                        shard_docs.retain(|key, _| map.owns_key(&shard_id, key));
                                    }
                                }
                                Ok::<_, Error>((result.lexical_stats, result.hits, shard_docs))
                            }
                            .boxed()
                        }),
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
                        ..QueryMeterStats::default()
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
                let explain_active = s3v_query::snapshot::explain::is_active();
                if explain_active {
                    if let Some(elig) = vector_eligibility.as_ref() {
                        s3v_query::snapshot::explain::record_eligible_shards(elig.eligible_count());
                        s3v_query::snapshot::explain::record_pruned_empty_shards(
                            elig.skipped_count(),
                        );
                    } else {
                        s3v_query::snapshot::explain::record_eligible_shards(shard_len);
                    }
                }
                let plan_started = explain_active.then(std::time::Instant::now);
                let (routed_indices, routed_tree) = resolve_global_tree_routes_with_eligibility(
                    api,
                    record,
                    vector,
                    request.filter.is_some(),
                    vector_eligibility.as_ref(),
                )
                .await?;
                if let Some(started) = plan_started {
                    s3v_query::snapshot::explain::record_routing_plan_us(
                        s3v_query::snapshot::explain::saturating_u64_us(
                            started.elapsed().as_micros(),
                        ),
                    );
                    if routed_tree.is_some() {
                        s3v_query::snapshot::explain::record_global_tree_used();
                    }
                }
                let deadline = vector_read_deadline();
                let (
                    merged_lexical_with_source,
                    merged_vector_payloads,
                    mut deferred_contexts,
                    lex_docs_by_shard,
                ) = with_explain_shard_ordinals(
                    shards,
                    s3v_query::snapshot::with_skip_matched_records(
                        !need_docs,
                        s3v_query::snapshot::with_prepared_vector_query(
                            Arc::clone(&prepared),
                            async {
                            let prepared_vector = prepared.vector();
                            let owner_ref = owner_map.as_ref();
                            let initial_probe_started = explain_active.then(std::time::Instant::now);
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
                                    let lex_owner =
                                        owner_ref.and_then(|m| m.ownership_for_shard(&shard_id));
                                    let vec_owner = owner_ref
                                        .and_then(|m| m.ownership_for_shard(&shard_id_vec));
                                    let lex_fut = async {
                                        let (mut lex_res, mut lex_docs) =
                                            s3v_query::snapshot::with_shard_key_ownership(
                                                lex_owner,
                                                engine.lexical_snapshot_observed(
                                                    &shard_id,
                                                    cut_lex,
                                                    text_query,
                                                    request.top_k,
                                                    filter,
                                                    text_fields_ref,
                                                    need_docs,
                                                ),
                                            )
                                            .await?;
                                        if let Some(map) = owner_ref {
                                            lex_res
                                                .hits
                                                .retain(|hit| map.owns_key(&shard_id, &hit.key));
                                            if need_docs && !lex_docs.is_empty() {
                                                lex_docs
                                                    .retain(|key, _| map.owns_key(&shard_id, key));
                                            }
                                        }
                                        Ok::<_, Error>((lex_res, lex_docs))
                                    };
                                    let vec_fut = async move {
                                        if !run_vec {
                                            return Ok(None);
                                        }
                                        let outcome = if explain_active {
                                            let round =
                                                s3v_query::snapshot::explain::current_expansion_round();
                                            run_hybrid_vec_shard_explained(
                                                idx,
                                                round,
                                                engine,
                                                vec_owner,
                                                shard_id_vec,
                                                cut_vec,
                                                prepared_vector,
                                                request.top_k,
                                                filter,
                                                deadline,
                                            )
                                            .await?
                                        } else {
                                            let mut stage = VectorReadStage::default();
                                            s3v_query::snapshot::with_shard_key_ownership(
                                                vec_owner,
                                                engine.query_vector_documents_deferred_on_snapshot(
                                                    &shard_id_vec,
                                                    cut_vec,
                                                    prepared_vector,
                                                    request.top_k,
                                                    filter,
                                                    Some(deadline),
                                                    &mut stage,
                                                ),
                                            )
                                            .await?
                                        };
                                        Ok::<_, Error>(Some(outcome))
                                    };
                                    let ((lex_res, lex_docs), vec_outcome) =
                                        tokio::try_join!(lex_fut, vec_fut)?;
                                    Ok::<_, Error>((
                                        idx,
                                        lex_res.lexical_stats,
                                        lex_res.hits,
                                        lex_docs,
                                        vec_outcome,
                                    ))
                                }
                                .boxed()
                            }))
                            .buffer_unordered(
                                (engine.cpu_tasks() / 2).clamp(1, SHARD_FANOUT_CONCURRENCY),
                            );

                            let mut shard_lexical = Vec::with_capacity(shard_len);
                            let mut merged_vector_payloads = Vec::new();
                            let mut deferred_contexts = Vec::new();
                            let mut initial_vec_probed = 0usize;
                            let mut initial_vec_raw_hits = 0usize;
                            let mut ignored_scanned = 0u64;
                            let mut lex_docs_by_shard: Vec<BTreeMap<String, VersionedDocument>> =
                                vec![BTreeMap::new(); shard_len];
                            while let Some((idx, stats, lex_hits, lex_docs, vec_outcome)) =
                                stream.try_next().await?
                            {
                                shard_lexical.push((idx, stats, lex_hits));
                                lex_docs_by_shard[idx] = lex_docs;
                                if let Some(outcome) = vec_outcome {
                                    initial_vec_probed += 1;
                                    let effective_hits = outcome_hit_len(&outcome);
                                    fold_and_prune_wave(
                                        std::iter::once((
                                            shards[idx].clone(),
                                            outcome,
                                            None,
                                            effective_hits,
                                        )),
                                        owner_map.as_ref(),
                                        &mut merged_vector_payloads,
                                        &mut deferred_contexts,
                                        &mut ignored_scanned,
                                        &mut initial_vec_raw_hits,
                                        None,
                                        request.top_k,
                                        0,
                                    );
                                }
                            }
                            if let Some(started) = initial_probe_started
                                && initial_vec_probed > 0
                            {
                                s3v_query::snapshot::explain::add_probed_shards(initial_vec_probed);
                                s3v_query::snapshot::explain::record_shard_probe_us(
                                    s3v_query::snapshot::explain::saturating_u64_us(
                                        started.elapsed().as_micros(),
                                    ),
                                );
                            }

                            let merged_lexical_with_source =
                                crate::text::merge_sharded_lexical_hits_with_source(
                                    shard_lexical,
                                    request.top_k,
                                );
                            if request.filter.is_some()
                                && let Some(routed) = routed_indices.as_deref()
                            {
                                let mut ignored_age = 0u64;
                                // Hybrid's initial vector pass overlaps `lex_fut` and `vec_fut`
                                // per shard without a `GlobalRerankCoordinator`, so `shared_cutoff`
                                // shares proven candidates across filtered expansion rounds only.
                                let shared_cutoff = (request.filter.is_some() && shards.len() > 1)
                                    .then(|| new_query_shared_cutoff(engine, request.top_k))
                                    .flatten();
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
                                while let Some(batch_indices) = planner.begin_round(
                                    &merged_vector_payloads,
                                    request.top_k,
                                    true,
                                ) {
                                    let batch_probed = batch_indices.len();
                                    let extra_targets: Vec<(IndexId, Snapshot)> = batch_indices
                                        .iter()
                                        .map(|&idx| (shards[idx].clone(), snapshots[idx].clone()))
                                        .collect();
                                    let extra = probe_vector_snapshots_with_owner(
                                        engine,
                                        extra_targets,
                                        prepared_vector,
                                        request.top_k,
                                        request.filter.as_ref(),
                                        consistency,
                                        deadline,
                                        owner_map.as_ref(),
                                        &mut deferred_contexts,
                                        request_hedge_budget,
                                        shared_cutoff.clone(),
                                    )
                                    .boxed()
                                    .await?;
                                    let mut fold = ExpansionFoldTarget {
                                        merged_payloads: &mut merged_vector_payloads,
                                        deferred_contexts: &mut deferred_contexts,
                                        scanned: None,
                                        prune_metric_engine: None,
                                    };
                                    planner.fold_round(
                                        &mut fold,
                                        request.top_k,
                                        batch_probed,
                                        extra,
                                    );
                                }
                            }
                            Ok::<_, Error>((
                                merged_lexical_with_source,
                                merged_vector_payloads,
                                deferred_contexts,
                                lex_docs_by_shard,
                            ))
                        }
                        .boxed(),
                    ),
                ),
                )
                .await?;
                let merged_lexical: Vec<crate::text::TextHit> = merged_lexical_with_source
                    .iter()
                    .map(|(_, hit)| hit.clone())
                    .collect();
                let merged_vector: Vec<SearchHit> = merged_vector_payloads
                    .iter()
                    .map(|p| p.search_hit().clone())
                    .collect();
                let fused_hits = crate::text::fuse_with_strategy(
                    &merged_lexical,
                    &merged_vector,
                    request.top_k,
                    request.fusion,
                )?;
                let shard_maps = if need_docs {
                    let mut final_docs: BTreeMap<String, VersionedDocument> = BTreeMap::new();
                    let mut vector_slots: Vec<Option<ShardHitPayload>> =
                        merged_vector_payloads.into_iter().map(Some).collect();
                    let mut surviving_vector_payloads = Vec::with_capacity(fused_hits.len());
                    for fused in &fused_hits {
                        if let Some(v_rank) = fused.vector_rank {
                            if let Some(payload) =
                                vector_slots.get_mut(v_rank - 1).and_then(Option::take)
                            {
                                let reused = if let Some(l_rank) = fused.lexical_rank
                                    && let Some((lex_shard_idx, lex_hit)) =
                                        merged_lexical_with_source.get(l_rank - 1)
                                    && let Some((vec_shard_id, vec_sequence)) =
                                        payload_source(&payload, &deferred_contexts)
                                    && &shards[*lex_shard_idx] == vec_shard_id
                                    && lex_hit.sequence == vec_sequence
                                    && let Some(lex_doc) =
                                        lex_docs_by_shard[*lex_shard_idx].get(&fused.key)
                                    && lex_doc.sequence == vec_sequence
                                {
                                    final_docs.insert(fused.key.clone(), lex_doc.clone());
                                    true
                                } else {
                                    false
                                };
                                if !reused {
                                    surviving_vector_payloads.push(payload);
                                }
                            }
                        } else if let Some(l_rank) = fused.lexical_rank
                            && let Some((lex_shard_idx, _)) =
                                merged_lexical_with_source.get(l_rank - 1)
                            && let Some(doc) = lex_docs_by_shard[*lex_shard_idx].get(&fused.key)
                        {
                            final_docs.insert(fused.key.clone(), doc.clone());
                        }
                    }
                    drop(vector_slots);
                    prune_unreferenced_deferred_contexts(
                        &mut deferred_contexts,
                        &surviving_vector_payloads,
                    );
                    let (_, vec_winning_records) = materialize_merged_winners(
                        engine,
                        surviving_vector_payloads,
                        &mut deferred_contexts,
                        true,
                        deadline,
                    )
                    .await?;
                    final_docs.extend(vec_winning_records);
                    if final_docs.is_empty() {
                        Vec::new()
                    } else {
                        vec![Arc::new(final_docs)]
                    }
                } else {
                    drop(merged_vector_payloads);
                    deferred_contexts.clear();
                    Vec::new()
                };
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
                        ..QueryMeterStats::default()
                    },
                )
            }
        }
    };

    let facets_started = s3v_query::snapshot::explain::start_timer();
    let facets = compute_facets(&facet_fields, max_facet_buckets_per_field, &hits, |key| {
        lookup_shard_doc(&shard_maps, key)
    })?;
    if let Some(started) = facets_started {
        s3v_query::snapshot::explain::record_facet_compute_us(
            s3v_query::snapshot::explain::saturating_u64_us(started.elapsed().as_micros()),
        );
    }

    Ok((
        NativeQueryResponse {
            mode: request.mode,
            metric: record.schema.metric,
            consistency,
            snapshot_age_ms,
            hits,
            facets,
            explain: None,
        },
        stats,
    ))
}
