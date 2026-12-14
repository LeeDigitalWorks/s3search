//! Bounded `K`-shard fan-out and deterministic merge helpers for logical indexes.
//!
//! Single-shard indexes (`!record.is_sharded()`) never enter this module.
use super::{
    Api, ApiResult,
    native::{
        FacetBucket, NativeQueryHit, NativeQueryMode, NativeQueryRequest, NativeQueryResponse,
        QueryMeterStats, compute_facets,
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
fn should_use_global_rerank(unfiltered: bool, target_len: usize) -> bool {
    unfiltered && target_len > 2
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

fn remaining_shards_with_tree(
    tree: Option<&crate::checkpoint::LoadedGlobalReadTree>,
    shards: &[IndexId],
    metric: crate::model::Metric,
    vector: &[f32],
    routed: &[usize],
) -> Vec<usize> {
    if let Some(tree) = tree
        && tree.manifest.shard_count == shards.len()
        && tree.manifest.shard_ids.iter().eq(shards.iter())
    {
        return tree.route_remaining_shards(metric, vector, routed);
    }
    remaining_shard_indices(shards.len(), routed)
}

async fn resolve_progressive_remaining_shards(
    api: &Api,
    record: &IndexRecord,
    vector: &[f32],
    routed: &[usize],
) -> Result<Vec<usize>> {
    let shards = record.effective_shards();
    let tree = api
        .load_cached_global_tree(&record.id.tenant, &record.id.index)
        .await?;
    Ok(remaining_shards_with_tree(
        tree.as_deref(),
        shards,
        record.schema.metric,
        vector,
        routed,
    ))
}

fn route_shards_for_tree(
    tree: &crate::checkpoint::LoadedGlobalReadTree,
    metric: crate::model::Metric,
    vector: &[f32],
    max_probes: usize,
    filtered: bool,
) -> Vec<usize> {
    if filtered {
        tree.route_shards_with_ratio(metric, vector, max_probes, f64::INFINITY)
    } else {
        tree.route_shards(metric, vector, max_probes)
    }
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
    let shards = record.effective_shards();
    let max_probes = api.global_tree_shard_probes;
    if shards.len() <= max_probes {
        return Ok((None, None));
    }
    let Some(tree) = api
        .load_cached_global_tree(&record.id.tenant, &record.id.index)
        .await?
    else {
        return Ok((None, None));
    };
    if tree.manifest.shard_count != shards.len()
        || !tree.manifest.shard_ids.iter().eq(shards.iter())
    {
        return Ok((None, None));
    }
    let routed = shard_target_indices(
        shards.len(),
        Some(&route_shards_for_tree(
            &tree,
            record.schema.metric,
            vector,
            max_probes,
            filtered,
        )),
    );
    if routed.is_empty() || routed.len() >= shards.len() {
        return Ok((None, None));
    }
    Ok((Some(routed), Some(tree)))
}

pub(super) async fn resolve_global_tree_routes(
    api: &Api,
    record: &IndexRecord,
    vector: &[f32],
    filtered: bool,
) -> Result<Option<Vec<usize>>> {
    let (routed, _) = resolve_global_tree_routes_with_tree(api, record, vector, filtered).await?;
    Ok(routed)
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
) -> Result<(
    Vec<SearchHit>,
    Vec<Arc<BTreeMap<String, VersionedDocument>>>,
    u64,
)> {
    let targets: Vec<IndexId> = indices.iter().map(|&idx| shards[idx].clone()).collect();
    let op_fanout = shard_engine_op_fanout(engine);
    let fanout = op_fanout.min(shard_cpu_fanout(engine));
    let results = if should_use_global_rerank(filter.is_none(), targets.len()) {
        let (global_rerank_budget, per_shard_gather) =
            global_rerank_limits(engine.compact_rerank(), top_k);
        let wave_width = op_fanout.max(1);
        let target_len = targets.len();
        let shared_cutoff = (engine.global_approx_cutoff_enabled() && target_len > wave_width)
            .then(|| {
                Arc::new(s3v_query::snapshot::GlobalApproxCutoff::new(
                    global_rerank_budget,
                ))
            });
        let mut iter = targets.into_iter();
        let mut combined = Vec::with_capacity(target_len);
        while iter.len() > 0 {
            let chunk: Vec<IndexId> = iter.by_ref().take(wave_width).collect();
            let coordinator = Arc::new(
                s3v_query::snapshot::GlobalRerankCoordinator::new_with_cutoff(
                    chunk.len(),
                    global_rerank_budget,
                    shared_cutoff.clone(),
                ),
            );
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
                                coordinator,
                                slot,
                                query_fut,
                            ),
                        )
                        .await?;
                        Ok::<_, Error>((result.hits, records, local_stage))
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
                Ok::<_, Error>((result.hits, records, local_stage))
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
    for (hits, records, local_stage) in results {
        *stage = local_stage;
        scanned = scanned.saturating_add(records.len().max(hits.len()) as u64);
        all_hits.extend(hits);
        if !records.is_empty() {
            shard_maps.push(records);
        }
    }
    Ok((all_hits, shard_maps, scanned))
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
            let (all_hits, mut shard_maps, mut scanned) = probe_vector_shards(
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
            let mut merged_hits = merge_vector_hits(all_hits, top_k);

            if filter.is_some()
                && merged_hits.len() < top_k
                && let Some(routed) = routed_indices.as_deref()
            {
                let remaining = match routed_tree.as_deref() {
                    Some(tree) => remaining_shards_with_tree(
                        Some(tree),
                        shards,
                        record.schema.metric,
                        prepared_vector,
                        routed,
                    ),
                    None => {
                        resolve_progressive_remaining_shards(api, record, prepared_vector, routed)
                            .await?
                    }
                };
                let mut offset = 0usize;
                for wave_size in progressive_expansion_wave_sizes(remaining.len(), routed.len()) {
                    if merged_hits.len() >= top_k {
                        break;
                    }
                    let wave_indices = &remaining[offset..offset + wave_size];
                    offset += wave_size;
                    let (extra_hits, extra_maps, extra_scanned) = probe_vector_shards(
                        engine,
                        principal,
                        shards,
                        wave_indices,
                        prepared_vector,
                        top_k,
                        filter,
                        stage,
                    )
                    .boxed()
                    .await?;
                    scanned = scanned.saturating_add(extra_scanned);
                    shard_maps.extend(extra_maps);
                    merged_hits.extend(extra_hits);
                    merged_hits = merge_vector_hits(merged_hits, top_k);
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

/// Stateless merged lexicographical pagination across all `K` shards using `after_key`.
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

    let mut merged = Vec::new();
    while let Some(page) = stream.try_next().await? {
        merged.extend(page);
    }
    merged.sort_by(|a, b| a.document.key.cmp(&b.document.key));
    merged.dedup_by(|a, b| a.document.key == b.document.key);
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
) -> Result<(
    Vec<SearchHit>,
    Vec<Arc<BTreeMap<String, VersionedDocument>>>,
    u64,
)> {
    let targets: Vec<(IndexId, Snapshot)> = if let Some(active_filter) = filter {
        targets
            .into_iter()
            .filter(|(shard_id, cut)| {
                !engine.shard_filter_definitely_empty_on_snapshot(shard_id, cut, active_filter)
            })
            .collect()
    } else {
        targets
    };
    let target_len = targets.len();
    if target_len == 0 {
        return Ok((Vec::new(), Vec::new(), 0));
    }
    let fanout = shard_cpu_fanout(engine);
    let results = if should_use_global_rerank(filter.is_none(), target_len) {
        let (global_rerank_budget, per_shard_gather) =
            global_rerank_limits(engine.compact_rerank(), top_k);
        let wave_width = shard_engine_op_fanout(engine).max(1);
        let shared_cutoff = (engine.global_approx_cutoff_enabled() && target_len > wave_width)
            .then(|| {
                Arc::new(s3v_query::snapshot::GlobalApproxCutoff::new(
                    global_rerank_budget,
                ))
            });
        let mut iter = targets.into_iter();
        let mut combined = Vec::with_capacity(target_len);
        while iter.len() > 0 {
            let chunk: Vec<(IndexId, Snapshot)> = iter.by_ref().take(wave_width).collect();
            let coordinator = Arc::new(
                s3v_query::snapshot::GlobalRerankCoordinator::new_with_cutoff(
                    chunk.len(),
                    global_rerank_budget,
                    shared_cutoff.clone(),
                ),
            );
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
                                coordinator,
                                slot,
                                query_fut,
                            ),
                        )
                        .await?;
                        Ok::<_, Error>((result.hits, records))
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
                Ok::<_, Error>((result.hits, records))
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
    for (shard_hits, records) in results {
        scanned_vectors =
            scanned_vectors.saturating_add(records.len().max(shard_hits.len()) as u64);
        all_hits.extend(shard_hits);
        if !records.is_empty() {
            shard_maps.push(records);
        }
    }
    Ok((all_hits, shard_maps, scanned_vectors))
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
    let engine = &api.engine;
    let need_facets = !facet_fields.is_empty();
    let need_docs =
        request.include_vector || request.include_metadata || request.include_text || need_facets;
    let vector = request
        .vector
        .as_deref()
        .expect("validated vector query input");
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
    let mut snapshot_age_ms = snapshot_age_ms;
    let (merged_hits, shard_maps, scanned_vectors, snapshot_age_ms) =
        s3v_query::snapshot::with_skip_matched_records(
            !need_docs,
            s3v_query::snapshot::with_prepared_vector_query(
                Arc::clone(&prepared),
                async {
                    let prepared_vector = prepared.vector();
                    let (all_hits, mut shard_maps, mut scanned_vectors) = {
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
                    let mut merged_hits = merge_vector_hits(all_hits, request.top_k);

                    if let Some(active_filter) = request.filter.as_ref()
                        && merged_hits.len() < request.top_k
                        && let Some(routed) = routed_indices.as_deref()
                    {
                        let mut remaining = resolve_progressive_remaining_shards(
                            api,
                            record,
                            prepared_vector,
                            routed,
                        )
                        .await?;
                        if let ReadConsistency::Eventual { max_staleness_ms } = consistency {
                            remaining.retain(|&idx| {
                                match engine.shard_filter_definitely_empty_cached_eventual(
                                    &shards[idx],
                                    max_staleness_ms,
                                    active_filter,
                                ) {
                                    Some(skipped_age) => {
                                        snapshot_age_ms = snapshot_age_ms.max(skipped_age);
                                        false
                                    }
                                    None => true,
                                }
                            });
                        }
                        let mut offset = 0usize;
                        for wave_size in
                            progressive_expansion_wave_sizes(remaining.len(), routed.len())
                        {
                            if merged_hits.len() >= request.top_k {
                                break;
                            }
                            let wave_indices = &remaining[offset..offset + wave_size];
                            offset += wave_size;
                            let (extra_snapshots, extra_age) = select_sharded_query_snapshots_for(
                                engine,
                                principal,
                                record,
                                consistency,
                                Some(wave_indices),
                            )
                            .await?;
                            snapshot_age_ms = snapshot_age_ms.max(extra_age);
                            probed_indices.extend(extra_snapshots.keys().copied());
                            let extra_targets: Vec<(IndexId, Snapshot)> = extra_snapshots
                                .into_iter()
                                .map(|(idx, cut)| (shards[idx].clone(), cut))
                                .collect();
                            let (extra_hits, extra_maps, extra_scanned) = {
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
                            scanned_vectors = scanned_vectors.saturating_add(extra_scanned);
                            shard_maps.extend(extra_maps);
                            merged_hits.extend(extra_hits);
                            merged_hits = merge_vector_hits(merged_hits, request.top_k);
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
            let prepared = Arc::new(s3v_query::snapshot::PreparedVectorQuery::new(
                record.schema.metric,
                record.schema.dimension,
                vector,
            ));
            let (routed_indices, routed_tree) =
                resolve_global_tree_routes_with_tree(api, record, vector, request.filter.is_some())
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
                            let (all_hits, mut shard_maps, mut scanned_vectors) =
                                probe_vector_snapshots(
                                    engine,
                                    targets,
                                    prepared_vector,
                                    request.top_k,
                                    request.filter.as_ref(),
                                )
                                .boxed()
                                .await?;
                            let mut merged_hits = merge_vector_hits(all_hits, request.top_k);

                            if let Some(active_filter) = request.filter.as_ref()
                                && merged_hits.len() < request.top_k
                                && let Some(routed) = routed_indices.as_deref()
                            {
                                let mut remaining = match routed_tree.as_deref() {
                                    Some(tree) => remaining_shards_with_tree(
                                        Some(tree),
                                        shards,
                                        record.schema.metric,
                                        prepared_vector,
                                        routed,
                                    ),
                                    None => {
                                        resolve_progressive_remaining_shards(
                                            api,
                                            record,
                                            prepared_vector,
                                            routed,
                                        )
                                        .await?
                                    }
                                };
                                remaining.retain(|&idx| {
                                    !engine.shard_filter_definitely_empty_on_snapshot(
                                        &shards[idx],
                                        &snapshots[idx],
                                        active_filter,
                                    )
                                });
                                let mut offset = 0usize;
                                for wave_size in
                                    progressive_expansion_wave_sizes(remaining.len(), routed.len())
                                {
                                    if merged_hits.len() >= request.top_k {
                                        break;
                                    }
                                    let wave_indices = &remaining[offset..offset + wave_size];
                                    offset += wave_size;
                                    let extra_targets: Vec<(IndexId, Snapshot)> = wave_indices
                                        .iter()
                                        .map(|&idx| (shards[idx].clone(), snapshots[idx].clone()))
                                        .collect();
                                    let (extra_hits, extra_maps, extra_scanned) =
                                        probe_vector_snapshots(
                                            engine,
                                            extra_targets,
                                            prepared_vector,
                                            request.top_k,
                                            request.filter.as_ref(),
                                        )
                                        .boxed()
                                        .await?;
                                    scanned_vectors = scanned_vectors.saturating_add(extra_scanned);
                                    shard_maps.extend(extra_maps);
                                    merged_hits.extend(extra_hits);
                                    merged_hits = merge_vector_hits(merged_hits, request.top_k);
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
                let routed_indices =
                    resolve_global_tree_routes(api, record, vector, request.filter.is_some())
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
                                    let run_vec = routed_indices
                                        .as_deref()
                                        .is_none_or(|indices| indices.binary_search(&idx).is_ok());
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
                                let mut shard_maps = Vec::with_capacity(shard_len * 2);
                                while let Some((stats, lex_hits, lex_docs, vec_hits, vec_docs)) =
                                    stream.try_next().await?
                                {
                                    shard_lexical.push((stats, lex_hits));
                                    all_vector_hits.extend(vec_hits);
                                    if !lex_docs.is_empty() {
                                        shard_maps.push(Arc::new(lex_docs));
                                    }
                                    if let Some(vec_docs) = vec_docs
                                        && !vec_docs.is_empty()
                                    {
                                        shard_maps.push(vec_docs);
                                    }
                                }

                                let merged_lexical = crate::text::merge_sharded_lexical_hits(
                                    shard_lexical,
                                    request.top_k,
                                );
                                let mut merged_vector =
                                    merge_vector_hits(all_vector_hits, request.top_k);
                                if request.filter.is_some()
                                    && merged_vector.len() < request.top_k
                                    && let Some(routed) = routed_indices.as_deref()
                                {
                                    let remaining = remaining_shard_indices(shard_len, routed);
                                    if !remaining.is_empty() {
                                        let extra_targets: Vec<(IndexId, Snapshot)> = remaining
                                            .into_iter()
                                            .map(|idx| {
                                                (shards[idx].clone(), snapshots[idx].clone())
                                            })
                                            .collect();
                                        let (extra_hits, extra_maps, _) = probe_vector_snapshots(
                                            engine,
                                            extra_targets,
                                            prepared_vector,
                                            request.top_k,
                                            request.filter.as_ref(),
                                        )
                                        .boxed()
                                        .await?;
                                        shard_maps.extend(extra_maps);
                                        merged_vector.extend(extra_hits);
                                        merged_vector =
                                            merge_vector_hits(merged_vector, request.top_k);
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

/// Merge per-shard facet bucket maps by summing bucket counts deterministically.
#[allow(dead_code)]
pub(super) fn merge_facet_buckets(
    shard_facets: Vec<BTreeMap<String, Vec<FacetBucket>>>,
    max_buckets_per_field: usize,
) -> Result<BTreeMap<String, Vec<FacetBucket>>> {
    let mut combined: BTreeMap<String, BTreeMap<String, (serde_json::Value, u64)>> =
        BTreeMap::new();
    for map in shard_facets {
        for (field, buckets) in map {
            let field_counts = combined.entry(field).or_default();
            for bucket in buckets {
                let canonical = serde_json::to_string(&bucket.value)
                    .map_err(|_| Error::Corrupt("failed to serialize facet value".into()))?;
                field_counts
                    .entry(canonical)
                    .and_modify(|(_, total)| *total = total.saturating_add(bucket.count))
                    .or_insert((bucket.value, bucket.count));
            }
        }
    }
    let mut out = BTreeMap::new();
    for (field, counts) in combined {
        let mut buckets: Vec<(String, FacetBucket)> = counts
            .into_iter()
            .map(|(canonical, (value, count))| (canonical, FacetBucket { value, count }))
            .collect();
        buckets.sort_by(|a, b| b.1.count.cmp(&a.1.count).then_with(|| a.0.cmp(&b.0)));
        buckets.truncate(max_buckets_per_field);
        out.insert(field, buckets.into_iter().map(|(_, b)| b).collect());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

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

    #[test]
    fn merge_facet_buckets_sums_across_shards_deterministically() {
        let s0 = BTreeMap::from([(
            "tier".into(),
            vec![
                FacetBucket {
                    value: json!("pro"),
                    count: 3,
                },
                FacetBucket {
                    value: json!("free"),
                    count: 2,
                },
            ],
        )]);
        let s1 = BTreeMap::from([(
            "tier".into(),
            vec![
                FacetBucket {
                    value: json!("pro"),
                    count: 4,
                },
                FacetBucket {
                    value: json!("starter"),
                    count: 7,
                },
            ],
        )]);
        let merged = merge_facet_buckets(vec![s0, s1], 2).unwrap();
        assert_eq!(
            merged["tier"],
            vec![
                FacetBucket {
                    value: json!("pro"),
                    count: 7,
                },
                FacetBucket {
                    value: json!("starter"),
                    count: 7,
                },
            ]
        );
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
        // Unfiltered sharded probes coordinate across wave_width chunks via GlobalApproxCutoff
        // even beyond 64 shards, while filtered queries remain uncoordinated.
        assert!(!should_use_global_rerank(true, 2));
        assert!(should_use_global_rerank(true, 17));
        assert!(should_use_global_rerank(true, 64));
        assert!(should_use_global_rerank(true, 65));
        assert!(should_use_global_rerank(true, 512));
        assert!(!should_use_global_rerank(false, 16));
        assert!(!should_use_global_rerank(false, 128));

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
            Engine::new(metadata, blobs)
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
}
