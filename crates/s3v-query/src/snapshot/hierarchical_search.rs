//! Protected 2-level hierarchical IVF query execution over lazy L1 partitions.
use super::{
    CheckpointKey, DeferredCentroidSearch, HierarchicalL1Partition, ProtectedCheckpointView,
    Records, RerankedHit, SearchOutput, SnapshotCache, SnapshotReadRef, TrackedArc, compact_search,
    compact_workspace,
    condition_cache::{ConditionKeyParts, PartitionConditionCache, schema_fingerprint},
    dedup_and_select_top_reranked_hits,
    replay_cache::ReplayOverlay,
    route_plan,
};
use crate::{CentroidQuery, Result, SearchHit, snapshot::MaterializationTiming};
use futures::{FutureExt, StreamExt, TryStreamExt};
use s3v_index::centroid_blocks::Cluster;
use s3v_proto::{IndexId, Snapshot};
use std::sync::Arc;
use tokio::sync::Semaphore;

pub const DEFAULT_HIERARCHICAL_L0_PROBES: usize = 4;
const L1_PARTITION_FETCH_WIDTH: usize = 8;
const EXTRA_L1_PARTITION_FETCH_MAX_WIDTH: usize = 16;

tokio::task_local! {
    static HIERARCHICAL_L0_PROBES: usize;
}

tokio::task_local! {
    static COMPACT_RERANK_OVERRIDE: usize;
}

tokio::task_local! {
    static CONDITION_CACHE: Arc<PartitionConditionCache>;
}

/// Scope a [`PartitionConditionCache`] for hierarchical snapshot searches on the current task.
pub fn with_condition_cache<F>(
    cache: Arc<PartitionConditionCache>,
    future: F,
) -> impl std::future::Future<Output = F::Output>
where
    F: std::future::Future,
{
    CONDITION_CACHE.scope(cache, future)
}

#[inline]
pub(super) fn wal_overlay_empty_for_snapshot(
    snapshot: &Snapshot,
    key: &CheckpointKey,
    directory: &dyn ProtectedCheckpointView,
) -> bool {
    let watermark = key.manifest.indexed_through;
    snapshot.cursor <= watermark
        && snapshot
            .wal
            .iter()
            .all(|wal_ref| wal_ref.token.last_sequence <= watermark)
        && !directory.has_delta_overlay()
}

struct ActiveConditionCache {
    cache: Arc<PartitionConditionCache>,
    eviction_gen: u64,
    snapshot_gen: u64,
    schema_fp: u64,
    canonical_predicate: Arc<[u8]>,
}

impl ActiveConditionCache {
    fn from_task_local(
        snapshot: &Snapshot,
        key: &CheckpointKey,
        directory: &dyn ProtectedCheckpointView,
        filter: &s3v_filter::Filter,
        snapshot_gen: u64,
    ) -> Option<Self> {
        let cache = CONDITION_CACHE.try_with(Arc::clone).ok()?;
        let wal_overlay_empty = wal_overlay_empty_for_snapshot(snapshot, key, directory);
        if !wal_overlay_empty {
            cache.record_wal_dirty_bypass();
            return None;
        }
        let eviction_gen = cache.eviction_generation();
        let canonical_predicate = cache.canonicalize_predicate(filter)?;
        Some(Self {
            cache,
            eviction_gen,
            snapshot_gen,
            schema_fp: schema_fingerprint(&key.schema),
            canonical_predicate,
        })
    }

    fn key_parts<'a>(&'a self, key: &'a CheckpointKey, l0: usize) -> ConditionKeyParts<'a> {
        ConditionKeyParts {
            tenant: &key.index.tenant,
            index: &key.index.index,
            manifest: &key.manifest,
            partition_id: l0 as u64,
            schema_fingerprint: self.schema_fp,
            canonical_predicate: &self.canonical_predicate,
        }
    }

    fn is_proven_empty(
        &self,
        snapshot_cache: &SnapshotCache,
        key: &CheckpointKey,
        l0: usize,
    ) -> bool {
        if snapshot_cache.eviction_generation_snapshot() != self.snapshot_gen {
            return false;
        }
        self.cache
            .check_filter(self.key_parts(key, l0), true, self.eviction_gen)
    }

    fn record_proven_empty(
        &self,
        snapshot_cache: &SnapshotCache,
        key: &CheckpointKey,
        l0s: &[usize],
    ) {
        if l0s.is_empty() || snapshot_cache.eviction_generation_snapshot() != self.snapshot_gen {
            return;
        }
        for &l0 in l0s {
            self.cache
                .record_empty_filter(self.key_parts(key, l0), true, self.eviction_gen);
        }
    }
}

/// Scope an explicit hierarchical `L0` probe count for `search_centroid_snapshot*` calls.
pub fn with_hierarchical_l0_probes<F>(
    l0_probes: usize,
    future: F,
) -> impl std::future::Future<Output = F::Output>
where
    F: std::future::Future,
{
    HIERARCHICAL_L0_PROBES.scope(l0_probes, future)
}

/// Scope an explicit `compact_rerank` limit for unfiltered or filtered hierarchical snapshot searches.
pub fn with_compact_rerank_override<F>(
    rerank: usize,
    future: F,
) -> impl std::future::Future<Output = F::Output>
where
    F: std::future::Future,
{
    COMPACT_RERANK_OVERRIDE.scope(rerank, future)
}

pub(super) fn active_l0_probes(explicit: Option<usize>) -> usize {
    explicit
        .or_else(|| HIERARCHICAL_L0_PROBES.try_with(|v| *v).ok())
        .unwrap_or(DEFAULT_HIERARCHICAL_L0_PROBES)
        .max(1)
}

#[allow(clippy::too_many_arguments)]
pub async fn search_hierarchical_snapshot(
    blobs: SnapshotReadRef<'_>,
    id: &IndexId,
    snapshot: &Snapshot,
    cache: &SnapshotCache,
    budget: &super::SharedWalBatchBudget,
    cpu: Arc<Semaphore>,
    workspace: &super::SharedCompactWorkspaceBudget,
    compact_rerank: Option<usize>,
    request: CentroidQuery<'_>,
    l0_probes: usize,
    timing: Option<&mut MaterializationTiming>,
) -> Result<Option<(Vec<SearchHit>, Arc<Records>)>> {
    let Some(deferred) = search_hierarchical_snapshot_deferred(
        blobs,
        id,
        snapshot,
        cache,
        budget,
        cpu,
        workspace,
        compact_rerank,
        request,
        l0_probes,
        timing,
    )
    .await?
    else {
        return Ok(None);
    };
    deferred
        .into_materialized_or_hits(Some(blobs), workspace)
        .await
        .map(Some)
}

#[allow(clippy::too_many_arguments)]
pub async fn search_hierarchical_snapshot_deferred(
    blobs: SnapshotReadRef<'_>,
    id: &IndexId,
    snapshot: &Snapshot,
    cache: &SnapshotCache,
    budget: &super::SharedWalBatchBudget,
    cpu: Arc<Semaphore>,
    workspace: &super::SharedCompactWorkspaceBudget,
    compact_rerank: Option<usize>,
    request: CentroidQuery<'_>,
    l0_probes: usize,
    mut timing: Option<&mut MaterializationTiming>,
) -> Result<Option<DeferredCentroidSearch>> {
    let Some(manifest) = snapshot.manifest.clone() else {
        return Ok(None);
    };
    crate::validate_snapshot_membership(snapshot)?;
    let key = CheckpointKey {
        index: id.clone(),
        schema: snapshot.schema.clone(),
        manifest,
    };
    let directory = match cache.cached_centroid_directory(&key) {
        Some(directory) => directory,
        None => match request.filter {
            Some(filter) => match cache
                .open_canonical_view_for_filtered_probe(blobs, &key)
                .await?
            {
                super::cache::FilteredProbeView::Full(directory) => directory,
                super::cache::FilteredProbeView::ManifestOnly(view, gen_before, manifest_lease) => {
                    if let Some(deferred) = try_manifest_only_zero_match(
                        blobs,
                        snapshot,
                        cache,
                        budget,
                        cpu.clone(),
                        workspace,
                        &key,
                        &view,
                        request,
                        filter,
                        timing.as_deref_mut(),
                    )
                    .await?
                    {
                        return Ok(Some(deferred));
                    }
                    Box::pin(cache.upgrade_filtered_probe_to_directory(
                        blobs,
                        &key,
                        view,
                        gen_before,
                        manifest_lease,
                    ))
                    .await?
                }
            },
            None => cache.centroid_directory_tracked(blobs, &key).await?,
        },
    };
    if !directory.has_hierarchical_l0_centers() {
        return Ok(None);
    }
    let directory_arc = Arc::clone(directory.as_ref());
    let output = search_hierarchical_snapshot_observed_deferred(
        blobs,
        snapshot,
        cache,
        budget,
        cpu,
        workspace,
        compact_rerank,
        &key,
        directory_arc.as_ref(),
        request,
        Some(l0_probes),
        timing,
    )
    .await?;
    Ok(Some(DeferredCentroidSearch {
        output,
        view: Some(directory_arc),
        schema: key.schema,
        cursor: snapshot.cursor,
    }))
}

pub(super) fn is_manifest_only_zero_match(
    cache: &SnapshotCache,
    key: &CheckpointKey,
    view: &super::ProtectedView,
    filter: &s3v_filter::Filter,
) -> bool {
    (view.hierarchical_l0_count() > 0 || view.has_hierarchical_l0_centers())
        && view.packed()
        && (all_packed_pages_summarized_zero_match(view.as_ref(), filter)
            || cache.cached_shard_filter_base_hints_definitely_empty(key, filter))
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn finish_manifest_only_zero_match(
    blobs: SnapshotReadRef<'_>,
    snapshot: &Snapshot,
    cache: &SnapshotCache,
    budget: &super::SharedWalBatchBudget,
    cpu: Arc<Semaphore>,
    workspace: &super::SharedCompactWorkspaceBudget,
    key: &CheckpointKey,
    view: &super::ProtectedView,
    request: CentroidQuery<'_>,
    filter: &s3v_filter::Filter,
    timing: Option<&mut MaterializationTiming>,
) -> Result<DeferredCentroidSearch> {
    cache
        .metrics
        .observe_centroid_query_route("ann_filtered_checkpoint");
    let output = score_zero_match_overlay(
        blobs,
        snapshot,
        cache,
        budget,
        cpu,
        workspace,
        key,
        view.as_ref(),
        request,
        filter,
        timing,
    )
    .await?;
    Ok(DeferredCentroidSearch {
        output,
        view: None,
        schema: key.schema.clone(),
        cursor: snapshot.cursor,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn try_manifest_only_zero_match(
    blobs: SnapshotReadRef<'_>,
    snapshot: &Snapshot,
    cache: &SnapshotCache,
    budget: &super::SharedWalBatchBudget,
    cpu: Arc<Semaphore>,
    workspace: &super::SharedCompactWorkspaceBudget,
    key: &CheckpointKey,
    view: &super::ProtectedView,
    request: CentroidQuery<'_>,
    filter: &s3v_filter::Filter,
    timing: Option<&mut MaterializationTiming>,
) -> Result<Option<DeferredCentroidSearch>> {
    if !is_manifest_only_zero_match(cache, key, view, filter) {
        return Ok(None);
    }
    finish_manifest_only_zero_match(
        blobs, snapshot, cache, budget, cpu, workspace, key, view, request, filter, timing,
    )
    .await
    .map(Some)
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn score_zero_match_overlay(
    blobs: SnapshotReadRef<'_>,
    snapshot: &Snapshot,
    cache: &SnapshotCache,
    budget: &super::SharedWalBatchBudget,
    cpu: Arc<Semaphore>,
    workspace: &super::SharedCompactWorkspaceBudget,
    key: &CheckpointKey,
    directory: &dyn ProtectedCheckpointView,
    request: CentroidQuery<'_>,
    filter: &s3v_filter::Filter,
    mut timing: Option<&mut MaterializationTiming>,
) -> Result<SearchOutput> {
    let wal_overlay = cache
        .ann_overlay_with_cpu(
            blobs,
            key,
            snapshot,
            budget,
            Some(&cpu),
            timing.as_deref_mut(),
        )
        .await?;
    let overlay =
        compact_search::merge_delta_and_wal_overlay(blobs, cache, key, directory, wal_overlay)
            .await?;
    if overlay.records.is_empty() {
        return Ok(if super::prepared_query::skip_matched_records() {
            SearchOutput::HitsOnly(Vec::new())
        } else {
            SearchOutput::Deferred(Vec::new())
        });
    }
    let (scored_rows, hits, overlay) =
        if overlay.records.len() >= compact_search::OVERLAY_OFFLOAD_ROW_THRESHOLD {
            let permit = super::bounded_read_cpu_permit_with_observer(
                cpu,
                timing.as_deref_mut(),
                "rerank",
                cache.centroid_scoring_cpu_wait,
                None,
                Some(cache.metrics.as_ref()),
            )
            .await?;
            let _score = super::PhaseTimer::start(timing.map(|t| &mut t.scoring));
            let ownership = super::prepared_query::current_shard_key_ownership();
            let schema = key.schema.clone();
            let vector = request.vector.to_vec();
            let filter = filter.clone();
            let top_k = request.top_k;
            tokio::task::spawn_blocking(move || {
                let _permit = permit;
                super::prepared_query::with_shard_key_ownership_sync(ownership, || {
                    // Pass all overlay records directly so `rank_records` validates malformed
                    // records and query inputs before applying scoped shard ownership.
                    let (scored_rows, hits) = crate::score_records_with_count(
                        &schema,
                        &overlay.records,
                        &vector,
                        top_k,
                        Some(&filter),
                    )?;
                    Ok::<_, crate::QueryError>((scored_rows, hits, overlay))
                })
            })
            .await
            .map_err(|_| crate::QueryError::Dependency("overlay rerank scoring failed".into()))??
        } else {
            let _score = super::PhaseTimer::start(timing.map(|t| &mut t.scoring));
            // Pass all overlay records directly so `rank_records` validates malformed
            // records and query inputs before applying scoped shard ownership.
            let (scored_rows, hits) = crate::score_records_with_count(
                &key.schema,
                &overlay.records,
                request.vector,
                request.top_k,
                Some(filter),
            )?;
            (scored_rows, hits, overlay)
        };
    super::explain::record_scored_rows(scored_rows as u64);
    compact_search::wrap_ready_search_output(hits, &overlay.records, workspace)
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn search_hierarchical_snapshot_observed_deferred(
    blobs: SnapshotReadRef<'_>,
    snapshot: &Snapshot,
    cache: &SnapshotCache,
    budget: &super::SharedWalBatchBudget,
    cpu: Arc<Semaphore>,
    workspace: &super::SharedCompactWorkspaceBudget,
    compact_rerank: Option<usize>,
    key: &CheckpointKey,
    directory: &dyn ProtectedCheckpointView,
    request: CentroidQuery<'_>,
    l0_probes_override: Option<usize>,
    mut timing: Option<&mut MaterializationTiming>,
) -> Result<SearchOutput> {
    let route = match request.filter {
        Some(_) => "ann_filtered_checkpoint",
        None => "ann_checkpoint",
    };
    cache.metrics.observe_centroid_query_route(route);

    if let Some(filter) = request.filter
        && directory.packed()
        && (all_packed_pages_summarized_zero_match(directory, filter)
            || cache.cached_shard_filter_base_hints_definitely_empty(key, filter))
    {
        return score_zero_match_overlay(
            blobs, snapshot, cache, budget, cpu, workspace, key, directory, request, filter, timing,
        )
        .await;
    }

    let gen_before = cache.eviction_generation_snapshot();

    let prepared =
        super::active_prepared_query(key.schema.metric, snapshot.schema.dimension, request.vector);
    let prepared_f32 = prepared.as_deref().and_then(|p| p.coordinates_f32());
    let l0_len = directory.hierarchical_l0_centers_len();
    let initial_l0 = active_l0_probes(l0_probes_override).min(l0_len);
    let l0_rank_cap = if request.filter.is_some() {
        l0_len
    } else {
        initial_l0
    };
    let mut l0_order = if l0_len == 0 {
        Vec::new()
    } else if let Some(flat) = directory.hierarchical_l0_centers_f32() {
        prepared_f32
            .and_then(|pf32| flat.rank_prepared(pf32, l0_rank_cap))
            .or_else(|| flat.rank(key.schema.metric, request.vector, l0_rank_cap))
            .unwrap_or_else(|| {
                flat.rank_f64_fallback(key.schema.metric, request.vector, l0_rank_cap)
            })
    } else if let Some(l0_centers) = directory.hierarchical_l0_centers() {
        s3v_index::rank_centers(key.schema.metric, l0_centers, request.vector, l0_rank_cap)
    } else {
        Vec::new()
    };
    let active_condition_cache = request.filter.and_then(|filter| {
        ActiveConditionCache::from_task_local(snapshot, key, directory, filter, gen_before)
    });
    if let Some(filter) = request.filter {
        cache
            .seed_l0_filter_summaries_from_sidecar(blobs, key, directory, gen_before)
            .await?;
        let compiled = s3v_format::checkpoint::CompiledPageFilter::compile(filter);
        l0_order.retain(|&l0| {
            if cache.cached_l0_filter_definitely_empty(key, l0, &compiled, filter) {
                return false;
            }
            if let Some(cond) = &active_condition_cache
                && cond.is_proven_empty(cache, key, l0)
            {
                return false;
            }
            true
        });
        if l0_order.is_empty() {
            cache.maybe_upgrade_shard_filter_summary_from_l0(key, directory, gen_before);
            return score_zero_match_overlay(
                blobs, snapshot, cache, budget, cpu, workspace, key, directory, request, filter,
                timing,
            )
            .await;
        }
    }
    let initial_l0 = initial_l0.min(l0_order.len());
    let mut next_l0 = initial_l0;
    let overlay_fut = async {
        let wal_overlay = cache
            .ann_overlay_with_cpu(
                blobs,
                key,
                snapshot,
                budget,
                Some(&cpu),
                timing.as_deref_mut(),
            )
            .await?;
        compact_search::merge_delta_and_wal_overlay(blobs, cache, key, directory, wal_overlay).await
    };
    let (overlay, initial_partitions) = tokio::try_join!(
        overlay_fut.boxed(),
        load_l1_partitions_inner(
            blobs,
            cache,
            directory,
            key,
            &l0_order[..initial_l0],
            request.filter.map_or(
                super::cache::L1PartitionCachePolicy::Always,
                super::cache::L1PartitionCachePolicy::IfMatchesFilter,
            ),
        )
        .boxed(),
    )?;

    let encoding = directory.compact_encoding().or_else(|| {
        initial_partitions
            .iter()
            .find_map(|partition| partition.compact_encoding)
    });

    if let Some(encoding) = encoding {
        let owned_coordinates;
        let coordinates: &[f64] = match prepared.as_deref() {
            Some(prepared) => prepared.coordinates(),
            None => {
                owned_coordinates = s3v_index::coordinates(key.schema.metric, request.vector);
                &owned_coordinates
            }
        };
        let rot_dim = if matches!(
            encoding,
            s3v_index::Encoding::RaBitQ
                | s3v_index::Encoding::ExRaBitQ2
                | s3v_index::Encoding::ExRaBitQ4
        ) {
            snapshot.schema.dimension
        } else {
            0
        };
        let initial_posting_filters = load_partition_posting_filters(
            blobs,
            cache,
            directory,
            key,
            &initial_partitions,
            request.filter,
            timing.as_deref_mut(),
        )
        .await?;
        let initial_selection = collect_eligible_clusters_with_rotations(
            &initial_partitions,
            &initial_posting_filters,
            rot_dim,
            coordinates,
            prepared_f32,
            request.filter,
        )?;
        if let Some(cond) = &active_condition_cache {
            cond.record_proven_empty(cache, key, &initial_selection.proven_empty_l0s);
        }
        let skip_matched = super::prepared_query::skip_matched_records();
        let max_candidates = compact_workspace::max_selected_candidates_for_budget_with_payload(
            workspace,
            snapshot.schema.dimension,
            !skip_matched,
            !skip_matched,
        );
        let default_rerank = match encoding {
            s3v_index::Encoding::Int8 => 32,
            s3v_index::Encoding::OneBit => 512,
            s3v_index::Encoding::RaBitQ => 128,
            s3v_index::Encoding::ExRaBitQ2 => 32,
            s3v_index::Encoding::ExRaBitQ4 => 16,
        };
        let override_rerank = COMPACT_RERANK_OVERRIDE.try_with(|v| *v).ok();
        let base_rerank = resolve_base_rerank(
            override_rerank,
            compact_rerank,
            default_rerank,
            request.top_k,
            request.filter.is_some(),
        );
        let default_budget = base_rerank
            .unwrap_or(default_rerank)
            .min(max_candidates)
            .max(request.top_k);
        let rerank_limit = if let Some(filter) = request.filter {
            Some(initial_selection_rerank_limit(
                &initial_selection,
                coordinates,
                filter,
                request.probes,
                request.top_k,
                default_rerank,
                base_rerank,
                override_rerank.is_some(),
                max_candidates,
            ))
        } else {
            base_rerank
        };
        let compact_search::CompactDeferredSearchOutcome {
            output: mut best_output,
            truncated: initial_truncated,
            globally_pruned,
            proven_before_prune,
        } = compact_search::search_compact_pages_deferred_with_truncation(
            blobs,
            cache,
            cpu.clone(),
            workspace,
            key,
            directory,
            encoding,
            &initial_selection.clusters,
            &initial_selection.rotations,
            &initial_selection.centers,
            initial_selection.distances.as_deref().unwrap_or(&[]),
            &initial_selection.posting_filters,
            request,
            rerank_limit,
            overlay.clone(),
            timing.as_deref_mut(),
        )
        .await?;

        let mut any_globally_pruned = globally_pruned;
        let mut cumulative_proven = proven_before_prune;
        if request.filter.is_some() && best_output.len() < request.top_k {
            let expanded_rerank = Some(
                rerank_limit
                    .unwrap_or(default_rerank)
                    .saturating_mul(4)
                    .clamp(256, 2048)
                    .min(max_candidates)
                    .max(request.top_k),
            );
            if !globally_pruned
                && initial_truncated
                && !initial_selection.clusters.is_empty()
                && expanded_rerank != rerank_limit
            {
                let retry_outcome = compact_search::search_compact_pages_deferred_with_truncation(
                    blobs,
                    cache,
                    cpu.clone(),
                    workspace,
                    key,
                    directory,
                    encoding,
                    &initial_selection.clusters,
                    &initial_selection.rotations,
                    &initial_selection.centers,
                    initial_selection.distances.as_deref().unwrap_or(&[]),
                    &initial_selection.posting_filters,
                    request,
                    expanded_rerank,
                    overlay.clone(),
                    timing.as_deref_mut(),
                )
                .await?;
                merge_search_output(&mut best_output, retry_outcome.output, request.top_k);
                // The retry re-scores the same initial selection with a wider rerank cap, so
                // overlapping proven candidates must replace rather than sum.
                cumulative_proven = cumulative_proven.max(retry_outcome.proven_before_prune);
                any_globally_pruned |= retry_outcome.globally_pruned;
            }
            // Filter-underfill invariant: extra-L0 expansion only exists to recover `top_k`
            // metadata-eligible rows when the initial `l0_probes` partitions underfilled. Once
            // explored L0 partitions have already yielded at least `top_k` filter-proven matches
            // and the global coordinator pruned them against closer proven siblings, match
            // unfiltered `l0_probes` ANN semantics instead of scanning all remaining L0s.
            let saturated_before_global_prune =
                any_globally_pruned && cumulative_proven >= request.top_k;
            if !saturated_before_global_prune
                && best_output.len() < request.top_k
                && next_l0 < l0_order.len()
            {
                let empty_overlay = TrackedArc::untracked(ReplayOverlay {
                    changed: overlay.changed.clone(),
                    records: Records::new(),
                });
                let mut empty_batches = 0usize;
                while best_output.len() < request.top_k && next_l0 < l0_order.len() {
                    let extra_batch_width = if empty_batches >= 2 {
                        EXTRA_L1_PARTITION_FETCH_MAX_WIDTH
                    } else {
                        L1_PARTITION_FETCH_WIDTH
                    };
                    let end_l0 = (next_l0 + extra_batch_width).min(l0_order.len());
                    // Drive the widened batch to completion before scoring so speculative L1
                    // reads release all metadata permits before current-chunk posting-filter
                    // hydration, while keeping errors deferred per 8-partition scoring chunk.
                    let mut partition_results = load_l1_partition_results(
                        blobs,
                        cache,
                        directory,
                        key,
                        &l0_order[next_l0..end_l0],
                        super::cache::L1PartitionCachePolicy::SummaryOnly,
                    )
                    .await
                    .into_iter();
                    next_l0 = end_l0;
                    let mut any_eligible = false;
                    let mut stop_outer = false;
                    loop {
                        if best_output.len() >= request.top_k {
                            stop_outer = true;
                            break;
                        }
                        let (chunk, chunk_flights) = take_l1_chunk_results(
                            &mut partition_results,
                            L1_PARTITION_FETCH_WIDTH,
                        )?;
                        if chunk.is_empty() {
                            break;
                        }
                        let extra_posting_filters = load_partition_posting_filters(
                            blobs,
                            cache,
                            directory,
                            key,
                            &chunk,
                            request.filter,
                            timing.as_deref_mut(),
                        )
                        .await?;
                        let extra_selection = collect_eligible_clusters_with_rotations(
                            &chunk,
                            &extra_posting_filters,
                            rot_dim,
                            coordinates,
                            prepared_f32,
                            request.filter,
                        )?;
                        if let Some(cond) = &active_condition_cache {
                            cond.record_proven_empty(cache, key, &extra_selection.proven_empty_l0s);
                        }
                        if extra_selection.clusters.is_empty() {
                            continue;
                        }
                        any_eligible = true;
                        let extra_request = CentroidQuery {
                            probes: request.probes.max(request.top_k),
                            ..request
                        };
                        let extra_rerank = match request.filter {
                            Some(filter)
                                if selection_proven_and_exact(&extra_selection, filter).1 =>
                            {
                                Some(default_budget)
                            }
                            _ => expanded_rerank,
                        };
                        let mut extra_outcome =
                            compact_search::search_compact_pages_deferred_with_truncation(
                                blobs,
                                cache,
                                cpu.clone(),
                                workspace,
                                key,
                                directory,
                                encoding,
                                &extra_selection.clusters,
                                &extra_selection.rotations,
                                &extra_selection.centers,
                                extra_selection.distances.as_deref().unwrap_or(&[]),
                                &extra_selection.posting_filters,
                                extra_request,
                                extra_rerank,
                                empty_overlay.clone(),
                                timing.as_deref_mut(),
                            )
                            .await?;
                        let mut chunk_contributed_hits = !extra_outcome.output.is_empty();
                        merge_search_output(&mut best_output, extra_outcome.output, request.top_k);
                        let mut batch_proven = extra_outcome.proven_before_prune;
                        let mut batch_globally_pruned = extra_outcome.globally_pruned;
                        if extra_rerank == Some(default_budget)
                            && !batch_globally_pruned
                            && extra_outcome.truncated
                            && best_output.len() < request.top_k
                            && expanded_rerank != extra_rerank
                        {
                            extra_outcome =
                                compact_search::search_compact_pages_deferred_with_truncation(
                                    blobs,
                                    cache,
                                    cpu.clone(),
                                    workspace,
                                    key,
                                    directory,
                                    encoding,
                                    &extra_selection.clusters,
                                    &extra_selection.rotations,
                                    &extra_selection.centers,
                                    extra_selection.distances.as_deref().unwrap_or(&[]),
                                    &extra_selection.posting_filters,
                                    extra_request,
                                    expanded_rerank,
                                    empty_overlay.clone(),
                                    timing.as_deref_mut(),
                                )
                                .await?;
                            chunk_contributed_hits |= !extra_outcome.output.is_empty();
                            merge_search_output(
                                &mut best_output,
                                extra_outcome.output,
                                request.top_k,
                            );
                            batch_proven = batch_proven.max(extra_outcome.proven_before_prune);
                            batch_globally_pruned |= extra_outcome.globally_pruned;
                        }
                        if chunk_contributed_hits {
                            cache.remember_matching_l1_partitions_if(
                                key,
                                &chunk_flights,
                                request.filter,
                            );
                        }
                        cumulative_proven = cumulative_proven.saturating_add(batch_proven);
                        any_globally_pruned |= batch_globally_pruned;
                        if any_globally_pruned && cumulative_proven >= request.top_k {
                            stop_outer = true;
                            break;
                        }
                    }
                    if stop_outer {
                        break;
                    }
                    if any_eligible {
                        empty_batches = 0;
                    } else {
                        empty_batches = empty_batches.saturating_add(1);
                    }
                }
            }
        }
        compact_search::record_current_global_rerank_proven_count(cumulative_proven);
        cache.maybe_upgrade_shard_filter_summary_from_l0(key, directory, gen_before);
        return Ok(best_output);
    }

    let mut initial_clusters = collect_eligible_clusters(&initial_partitions, request.filter);
    if let (Some(cond), Some(filter)) = (&active_condition_cache, request.filter) {
        let empty_l0s: Vec<usize> = initial_partitions
            .iter()
            .filter(|p| p.clusters.iter().all(|c| !c.may_match(filter)))
            .map(|p| p.l0)
            .collect();
        cond.record_proven_empty(cache, key, &empty_l0s);
    }
    route_plan::rank_postings(
        key.schema.metric,
        request.vector,
        &mut initial_clusters,
        |cluster| &cluster.center,
    );
    let (initial_hits, initial_records) = compact_search::search_centroid_pages_overlay(
        blobs,
        cache,
        key,
        directory,
        cpu.clone(),
        &initial_clusters,
        request,
        overlay.clone(),
        timing.as_deref_mut(),
    )
    .await?;
    let mut best_output =
        compact_search::wrap_ready_search_output(initial_hits, &initial_records, workspace)?;

    if request.filter.is_some() && best_output.len() < request.top_k && next_l0 < l0_order.len() {
        let empty_overlay = TrackedArc::untracked(ReplayOverlay {
            changed: overlay.changed.clone(),
            records: Records::new(),
        });
        let mut empty_batches = 0usize;
        while best_output.len() < request.top_k && next_l0 < l0_order.len() {
            let extra_batch_width = if empty_batches >= 2 {
                EXTRA_L1_PARTITION_FETCH_MAX_WIDTH
            } else {
                L1_PARTITION_FETCH_WIDTH
            };
            let end_l0 = (next_l0 + extra_batch_width).min(l0_order.len());
            let mut partition_results = load_l1_partition_results(
                blobs,
                cache,
                directory,
                key,
                &l0_order[next_l0..end_l0],
                super::cache::L1PartitionCachePolicy::SummaryOnly,
            )
            .await
            .into_iter();
            next_l0 = end_l0;
            // Preserve 8-partition logical scoring boundaries and only propagate
            // errors from chunks actually needed to satisfy `top_k`.
            let mut any_eligible = false;
            while best_output.len() < request.top_k {
                let (chunk, chunk_flights) =
                    take_l1_chunk_results(&mut partition_results, L1_PARTITION_FETCH_WIDTH)?;
                if chunk.is_empty() {
                    break;
                }
                let mut wave_clusters = collect_eligible_clusters(&chunk, request.filter);
                if let (Some(cond), Some(filter)) = (&active_condition_cache, request.filter) {
                    let empty_l0s: Vec<usize> = chunk
                        .iter()
                        .filter(|p| p.clusters.iter().all(|c| !c.may_match(filter)))
                        .map(|p| p.l0)
                        .collect();
                    cond.record_proven_empty(cache, key, &empty_l0s);
                }
                if wave_clusters.is_empty() {
                    continue;
                }
                any_eligible = true;
                route_plan::rank_postings(
                    key.schema.metric,
                    request.vector,
                    &mut wave_clusters,
                    |cluster| &cluster.center,
                );
                let wave_request = CentroidQuery {
                    probes: request.probes.max(request.top_k),
                    ..request
                };
                let (wave_hits, wave_records) = compact_search::search_centroid_pages_overlay(
                    blobs,
                    cache,
                    key,
                    directory,
                    cpu.clone(),
                    &wave_clusters,
                    wave_request,
                    empty_overlay.clone(),
                    timing.as_deref_mut(),
                )
                .await?;
                if !wave_hits.is_empty() {
                    cache.remember_matching_l1_partitions_if(key, &chunk_flights, request.filter);
                }
                let wave_output =
                    compact_search::wrap_ready_search_output(wave_hits, &wave_records, workspace)?;
                merge_search_output(&mut best_output, wave_output, request.top_k);
            }
            if any_eligible {
                empty_batches = 0;
            } else {
                empty_batches = empty_batches.saturating_add(1);
            }
        }
    }

    cache.maybe_upgrade_shard_filter_summary_from_l0(key, directory, gen_before);
    Ok(best_output)
}

pub(super) fn all_packed_pages_summarized_zero_match_compiled(
    directory: &dyn ProtectedCheckpointView,
    compiled: &s3v_format::checkpoint::CompiledPageFilter,
    filter: &s3v_filter::Filter,
) -> bool {
    if compiled.is_always_true() {
        return false;
    }
    if compiled.is_never() {
        if directory.packed_totals().is_some() {
            return true;
        }
        return (0..directory.page_count()).all(|ordinal| {
            !directory.page_may_match(ordinal, filter)
                && directory.page_identity(ordinal).summary.is_some()
        });
    }
    if let Some(agg) = directory.aggregate_page_filter() {
        if !compiled.may_match(agg) {
            return true;
        }
        return (0..directory.page_count()).all(|ordinal| {
            directory
                .page_filter_bits(ordinal)
                .is_some_and(|bits| !compiled.may_match(bits))
        });
    }
    (0..directory.page_count()).all(|ordinal| {
        if let Some(bits) = directory.page_filter_bits(ordinal) {
            !compiled.may_match(bits)
        } else {
            !directory.page_may_match(ordinal, filter)
                && directory.page_identity(ordinal).summary.is_some()
        }
    })
}

pub(super) fn all_packed_pages_summarized_zero_match(
    directory: &dyn ProtectedCheckpointView,
    filter: &s3v_filter::Filter,
) -> bool {
    let compiled = s3v_format::checkpoint::CompiledPageFilter::compile(filter);
    all_packed_pages_summarized_zero_match_compiled(directory, &compiled, filter)
}

fn top_probe_cluster_indices(
    clusters: &[&Cluster],
    distances: Option<&[f64]>,
    coordinates: &[f64],
    probes: usize,
) -> Vec<usize> {
    let limit = probes.max(1).min(clusters.len());
    if clusters.len() <= limit {
        return (0..clusters.len()).collect();
    }
    let mut ranked: Vec<(usize, f64)> = clusters
        .iter()
        .enumerate()
        .map(|(idx, cluster)| {
            let dist = distances
                .and_then(|dists| dists.get(idx).copied())
                .filter(|d| d.is_finite() && *d > 1e-4)
                .unwrap_or_else(|| s3v_index::squared_distance(&cluster.center, coordinates));
            (idx, dist)
        })
        .collect();
    ranked.select_nth_unstable_by(limit - 1, |a, b| {
        a.1.to_bits()
            .cmp(&b.1.to_bits())
            .then_with(|| a.0.cmp(&b.0))
    });
    ranked[..limit].iter().map(|&(idx, _)| idx).collect()
}

#[cfg(test)]
fn top_probe_clusters<'a>(
    clusters: &[&'a Cluster],
    distances: Option<&[f64]>,
    coordinates: &[f64],
    probes: usize,
) -> Vec<&'a Cluster> {
    top_probe_cluster_indices(clusters, distances, coordinates, probes)
        .into_iter()
        .map(|idx| clusters[idx])
        .collect()
}

#[inline]
fn cluster_all_proven(
    cluster: &Cluster,
    cardinality: Option<s3v_format::FilterCardinality>,
    filter: &s3v_filter::Filter,
) -> bool {
    cluster.definitely_matches_all(filter)
        || cardinality.is_some_and(|card| card.total_rows > 0 && card.is_all_proven())
}

#[inline]
fn cluster_exact_or_proven(
    cluster: &Cluster,
    cardinality: Option<s3v_format::FilterCardinality>,
    filter: &s3v_filter::Filter,
) -> bool {
    cardinality.is_some_and(|card| card.is_exact()) || cluster.definitely_matches_all(filter)
}

/// Returns `(all_proven, proven_or_exact)` across the entire cluster selection.
fn selection_proven_and_exact(
    selection: &EligibleClusterSelection<'_>,
    filter: &s3v_filter::Filter,
) -> (bool, bool) {
    if selection.clusters.is_empty() {
        return (false, false);
    }
    let all_proven = selection.clusters.iter().enumerate().all(|(idx, cluster)| {
        cluster_all_proven(
            cluster,
            selection.cardinalities.get(idx).copied().flatten(),
            filter,
        )
    });
    if all_proven {
        return (true, true);
    }
    let has_any_selection_cardinality = selection.cardinalities.iter().any(Option::is_some);
    let all_selection_exact = has_any_selection_cardinality
        && selection.clusters.iter().enumerate().all(|(idx, cluster)| {
            cluster_exact_or_proven(
                cluster,
                selection.cardinalities.get(idx).copied().flatten(),
                filter,
            )
        });
    (false, all_selection_exact)
}

#[inline]
fn resolve_base_rerank(
    override_rerank: Option<usize>,
    compact_rerank: Option<usize>,
    default_rerank: usize,
    top_k: usize,
    filtered: bool,
) -> Option<usize> {
    match (override_rerank, compact_rerank) {
        (Some(ov), None) if filtered => Some(ov.min(default_rerank).max(top_k)),
        (Some(ov), None) => Some(ov),
        (Some(ov), Some(_)) => Some(ov),
        (None, explicit) => explicit,
    }
}

#[allow(clippy::too_many_arguments)]
fn initial_selection_rerank_limit(
    selection: &EligibleClusterSelection<'_>,
    coordinates: &[f64],
    filter: &s3v_filter::Filter,
    probes: usize,
    top_k: usize,
    default_rerank: usize,
    base_rerank: Option<usize>,
    sharded_override: bool,
    max_candidates: usize,
) -> usize {
    let probe_indices = top_probe_cluster_indices(
        &selection.clusters,
        selection.distances.as_deref(),
        coordinates,
        probes,
    );
    let probe_clusters: Vec<&Cluster> = probe_indices
        .iter()
        .map(|&idx| selection.clusters[idx])
        .collect();
    let probe_cardinalities: Vec<Option<s3v_format::FilterCardinality>> = probe_indices
        .iter()
        .map(|&idx| selection.cardinalities.get(idx).copied().flatten())
        .collect();
    let (all_proven, _) = selection_proven_and_exact(selection, filter);
    selectivity_aware_rerank_limit_with_cardinalities(
        &probe_clusters,
        &probe_cardinalities,
        filter,
        probes,
        top_k,
        default_rerank,
        base_rerank,
        sharded_override,
        max_candidates,
        all_proven,
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn selectivity_aware_rerank_limit(
    clusters: &[&Cluster],
    filter: &s3v_filter::Filter,
    probes: usize,
    top_k: usize,
    default_rerank: usize,
    explicit_rerank: Option<usize>,
    sharded_override: bool,
    max_candidates: usize,
    all_initial_clusters_proven: bool,
) -> usize {
    selectivity_aware_rerank_limit_with_cardinalities(
        clusters,
        &[],
        filter,
        probes,
        top_k,
        default_rerank,
        explicit_rerank,
        sharded_override,
        max_candidates,
        all_initial_clusters_proven,
    )
}

#[allow(clippy::too_many_arguments)]
fn selectivity_aware_rerank_limit_with_cardinalities(
    clusters: &[&Cluster],
    cardinalities: &[Option<s3v_format::FilterCardinality>],
    filter: &s3v_filter::Filter,
    probes: usize,
    top_k: usize,
    default_rerank: usize,
    explicit_rerank: Option<usize>,
    sharded_override: bool,
    max_candidates: usize,
    all_initial_clusters_proven: bool,
) -> usize {
    let probed_count = probes.max(1).min(clusters.len());
    let probed_clusters = &clusters[..probed_count];
    let default_budget = explicit_rerank
        .unwrap_or(default_rerank)
        .min(max_candidates)
        .max(top_k);
    if all_initial_clusters_proven
        && !probed_clusters.is_empty()
        && probed_clusters.iter().enumerate().all(|(idx, cluster)| {
            cluster_all_proven(cluster, cardinalities.get(idx).copied().flatten(), filter)
        })
    {
        return default_budget;
    }
    let has_any_persistent_cardinality =
        (0..probed_count).any(|idx| cardinalities.get(idx).copied().flatten().is_some());
    let all_probed_exact = has_any_persistent_cardinality
        && !probed_clusters.is_empty()
        && probed_clusters.iter().enumerate().all(|(idx, cluster)| {
            cluster_exact_or_proven(cluster, cardinalities.get(idx).copied().flatten(), filter)
        });
    if all_probed_exact {
        return default_budget;
    }
    let floor_mult = if sharded_override { 2 } else { 4 };
    let base_floor = explicit_rerank
        .unwrap_or(default_rerank)
        .max(top_k.saturating_mul(floor_mult))
        .min(max_candidates)
        .max(top_k);
    let mut total_rows = 0_u64;
    let mut eligible = 0_u64;
    for (idx, cluster) in probed_clusters.iter().enumerate() {
        if let Some(card) = cardinalities.get(idx).copied().flatten() {
            total_rows = total_rows.saturating_add(card.total_rows);
            eligible = eligible.saturating_add(card.possible_rows);
            continue;
        }
        let Some(hints) = cluster.filter_hints.as_ref() else {
            return base_floor;
        };
        total_rows = total_rows.saturating_add(hints.row_count);
        if hints.row_count > 0 {
            let Some(bound) = cluster.eligible_rows_upper_bound(filter) else {
                return base_floor;
            };
            eligible = eligible.saturating_add(bound);
        } else if let Some(bound) = cluster.eligible_rows_upper_bound(filter) {
            eligible = eligible.saturating_add(bound);
        }
    }
    if total_rows > 0 && eligible > 0 && eligible < total_rows {
        let inv_sel = total_rows.div_ceil(eligible).min(64) as usize;
        let scaled = top_k.saturating_mul(inv_sel).saturating_mul(2);
        let ceiling = max_candidates.min(2048).max(base_floor);
        scaled.clamp(base_floor, ceiling)
    } else {
        base_floor
    }
}

async fn load_partition_posting_filters(
    blobs: SnapshotReadRef<'_>,
    cache: &SnapshotCache,
    directory: &dyn ProtectedCheckpointView,
    key: &CheckpointKey,
    partitions: &[TrackedArc<HierarchicalL1Partition>],
    filter: Option<&s3v_filter::Filter>,
    timing: Option<&mut MaterializationTiming>,
) -> Result<Vec<Option<TrackedArc<Arc<s3v_format::PostingFilterIndex>>>>> {
    let Some(filter) = filter else {
        return Ok(Vec::new());
    };
    let mut needs_hydrate: Vec<bool> = Vec::with_capacity(partitions.len());
    let mut any_needed = false;
    let mut all_cached = true;
    for partition in partitions {
        let partial_match = partition
            .clusters
            .iter()
            .any(|cluster| cluster.may_match(filter) && !cluster.definitely_matches_all(filter));
        let needed = if partial_match && partition.posting_filters.is_none() {
            cache.observe_posting_filter_lookup("cache", "absent");
            false
        } else {
            partial_match
        };
        if needed {
            any_needed = true;
            if cache
                .cached_hierarchical_posting_filters(key, partition.l0)
                .is_none()
            {
                all_cached = false;
            }
        }
        needs_hydrate.push(needed);
    }
    if !any_needed {
        return Ok(Vec::new());
    }
    if all_cached {
        let mut out = Vec::with_capacity(partitions.len());
        for (partition, needed) in partitions.iter().zip(needs_hydrate) {
            if needed {
                let hit = cache.cached_hierarchical_posting_filters(key, partition.l0);
                if hit.is_some() {
                    cache.observe_posting_filter_lookup("cache", "hit");
                }
                out.push(hit);
            } else {
                out.push(None);
            }
        }
        return Ok(out);
    }
    let _timer = super::PhaseTimer::start(timing.map(|t| &mut t.checkpoint_load));
    futures::stream::iter(needs_hydrate.into_iter().enumerate())
        .map(|(idx, needed)| async move {
            if !needed {
                return Ok(None);
            }
            cache
                .hierarchical_posting_filters(blobs, key, directory, &partitions[idx], None)
                .await
        })
        .buffered(L1_PARTITION_FETCH_WIDTH)
        .try_collect()
        .await
}

fn take_l1_chunk_results(
    iter: &mut std::vec::IntoIter<Result<super::cache::L1LoadFlightResult>>,
    chunk_size: usize,
) -> Result<(
    Vec<TrackedArc<HierarchicalL1Partition>>,
    Vec<super::cache::L1LoadFlightResult>,
)> {
    let mut out = Vec::with_capacity(chunk_size);
    let mut flights = Vec::with_capacity(chunk_size);
    for item in iter.by_ref().take(chunk_size) {
        let flight = item?;
        out.push(flight.partition.clone());
        flights.push(flight);
    }
    Ok((out, flights))
}

fn l1_partition_fetch_width(cache: &SnapshotCache, count: usize) -> usize {
    count
        .min(cache.cold_hydration_pressure().metadata_limit)
        .clamp(1, EXTRA_L1_PARTITION_FETCH_MAX_WIDTH)
}

fn try_load_all_cached_l1_partitions(
    cache: &SnapshotCache,
    key: &CheckpointKey,
    ordinals: &[usize],
) -> Option<(Vec<TrackedArc<HierarchicalL1Partition>>, u64)> {
    let gen_before = cache.eviction_generation_snapshot();
    let mut cached = Vec::with_capacity(ordinals.len());
    for &l0 in ordinals {
        cached.push(cache.cached_hierarchical_l1_partition(key, l0)?);
    }
    for (&l0, partition) in ordinals.iter().zip(&cached) {
        cache.ensure_l0_filter_summary(key, l0, partition.as_ref(), gen_before);
    }
    Some((cached, gen_before))
}

async fn load_l1_partition_results(
    blobs: SnapshotReadRef<'_>,
    cache: &SnapshotCache,
    directory: &dyn ProtectedCheckpointView,
    key: &CheckpointKey,
    ordinals: &[usize],
    cache_policy: super::cache::L1PartitionCachePolicy<'_>,
) -> Vec<Result<super::cache::L1LoadFlightResult>> {
    if ordinals.is_empty() {
        return Vec::new();
    }
    if let Some((cached, gen_before)) = try_load_all_cached_l1_partitions(cache, key, ordinals) {
        return cached
            .into_iter()
            .map(|partition| {
                Ok(super::cache::L1LoadFlightResult {
                    admission: Arc::new(parking_lot::Mutex::new(Some(Some(partition.clone())))),
                    partition,
                    gen_before,
                })
            })
            .collect();
    }
    futures::stream::iter(ordinals.iter().copied())
        .map(|l0| cache.hierarchical_l1_partition_flight(blobs, directory, key, l0, cache_policy))
        .buffered(l1_partition_fetch_width(cache, ordinals.len()))
        .collect()
        .await
}

async fn load_l1_partitions_inner(
    blobs: SnapshotReadRef<'_>,
    cache: &SnapshotCache,
    directory: &dyn ProtectedCheckpointView,
    key: &CheckpointKey,
    ordinals: &[usize],
    cache_policy: super::cache::L1PartitionCachePolicy<'_>,
) -> Result<Vec<TrackedArc<HierarchicalL1Partition>>> {
    if ordinals.is_empty() {
        return Ok(Vec::new());
    }
    if let Some((cached, _)) = try_load_all_cached_l1_partitions(cache, key, ordinals) {
        return Ok(cached);
    }
    futures::stream::iter(ordinals.iter().copied())
        .map(|l0| cache.hierarchical_l1_partition_inner(blobs, directory, key, l0, cache_policy))
        .buffered(l1_partition_fetch_width(cache, ordinals.len()))
        .try_collect()
        .await
}

struct EligibleClusterSelection<'a> {
    clusters: Vec<&'a Cluster>,
    rotations: Vec<Option<&'a Arc<[f32]>>>,
    centers: Vec<&'a Arc<[f64]>>,
    distances: Option<Vec<f64>>,
    posting_filters: Vec<Option<compact_search::ClusterPostingFilter>>,
    cardinalities: Vec<Option<s3v_format::FilterCardinality>>,
    proven_empty_l0s: Vec<usize>,
}

fn collect_eligible_clusters<'a>(
    partitions: &'a [TrackedArc<HierarchicalL1Partition>],
    filter: Option<&s3v_filter::Filter>,
) -> Vec<&'a Cluster> {
    let total_clusters: usize = partitions.iter().map(|p| p.clusters.len()).sum();
    let mut clusters = Vec::with_capacity(total_clusters);
    for partition in partitions {
        for cluster in &partition.clusters {
            if filter.is_none_or(|f| cluster.may_match(f)) {
                clusters.push(cluster);
            }
        }
    }
    clusters
}

struct EligibleClusterCollector<'a> {
    clusters: Vec<&'a Cluster>,
    rotations: Vec<Option<&'a Arc<[f32]>>>,
    centers: Vec<&'a Arc<[f64]>>,
    flat_distances: Vec<f64>,
    posting_filters: Vec<Option<compact_search::ClusterPostingFilter>>,
    cardinalities: Vec<Option<s3v_format::FilterCardinality>>,
    track_posting_filters: bool,
    all_flat_ok: bool,
    rotation_dim: usize,
}

impl<'a> EligibleClusterCollector<'a> {
    fn with_capacity(
        total_clusters: usize,
        rotation_dim: usize,
        track_posting_filters: bool,
    ) -> Self {
        Self {
            clusters: Vec::with_capacity(total_clusters),
            rotations: if rotation_dim > 0 {
                Vec::with_capacity(total_clusters)
            } else {
                Vec::new()
            },
            centers: if rotation_dim == 0 {
                Vec::with_capacity(total_clusters)
            } else {
                Vec::new()
            },
            flat_distances: Vec::new(),
            posting_filters: if track_posting_filters {
                Vec::with_capacity(total_clusters)
            } else {
                Vec::new()
            },
            cardinalities: if track_posting_filters {
                Vec::with_capacity(total_clusters)
            } else {
                Vec::new()
            },
            track_posting_filters,
            all_flat_ok: true,
            rotation_dim,
        }
    }

    fn reserve_distances(&mut self, count: usize) {
        if self.flat_distances.capacity() == 0 {
            self.flat_distances.reserve(count);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push(
        &mut self,
        cluster: &'a Cluster,
        idx: usize,
        rots: Option<&'a [Arc<[f32]>]>,
        shared: Option<&'a [Arc<[f64]>]>,
        dist: Option<f64>,
        posting_filter: Option<compact_search::ClusterPostingFilter>,
        cardinality: Option<s3v_format::FilterCardinality>,
    ) {
        self.clusters.push(cluster);
        if let Some(d) = dist {
            self.flat_distances.push(d);
        }
        if self.rotation_dim > 0 {
            self.rotations.push(rots.and_then(|slice| slice.get(idx)));
        } else if let Some(shared_slice) = shared {
            self.centers.push(&shared_slice[idx]);
        }
        if self.track_posting_filters {
            self.posting_filters.push(posting_filter);
            self.cardinalities.push(cardinality);
        }
    }

    fn finish(self, proven_empty_l0s: Vec<usize>) -> EligibleClusterSelection<'a> {
        let distances = self.all_flat_ok.then_some(self.flat_distances);
        EligibleClusterSelection {
            clusters: self.clusters,
            rotations: self.rotations,
            centers: self.centers,
            distances,
            posting_filters: self.posting_filters,
            cardinalities: self.cardinalities,
            proven_empty_l0s,
        }
    }
}

fn flat_partition_distances(
    partition: &HierarchicalL1Partition,
    coordinates: &[f64],
    prepared_f32: Option<&[f32]>,
    subset: Option<&[usize]>,
    expected_len: usize,
    all_flat_ok: &mut bool,
) -> Option<Vec<f64>> {
    if !*all_flat_ok {
        return None;
    }
    let result = partition.flat_centers().and_then(|flat| match subset {
        Some(indices) => prepared_f32
            .and_then(|pf32| flat.squared_distances_for_f32_subset(pf32, indices))
            .or_else(|| flat.squared_distances_for_coordinates_subset(coordinates, indices)),
        None => prepared_f32
            .and_then(|pf32| flat.squared_distances_for_f32(pf32))
            .or_else(|| flat.squared_distances_for_coordinates(coordinates)),
    });
    match result {
        Some(dists) if dists.len() == expected_len => Some(dists),
        _ => {
            *all_flat_ok = false;
            None
        }
    }
}

fn collect_eligible_clusters_with_rotations<'a>(
    partitions: &'a [TrackedArc<HierarchicalL1Partition>],
    partition_posting_filters: &[Option<TrackedArc<Arc<s3v_format::PostingFilterIndex>>>],
    rotation_dim: usize,
    coordinates: &[f64],
    prepared_f32: Option<&[f32]>,
    filter: Option<&s3v_filter::Filter>,
) -> Result<EligibleClusterSelection<'a>> {
    let total_clusters: usize = partitions.iter().map(|p| p.clusters.len()).sum();
    let track_posting_filters =
        filter.is_some() && partition_posting_filters.iter().any(Option::is_some);
    let mut collector = EligibleClusterCollector::with_capacity(
        total_clusters,
        rotation_dim,
        track_posting_filters,
    );
    let mut eligible_indices = Vec::new();
    let mut eligible_cards: Vec<Option<s3v_format::FilterCardinality>> = Vec::new();
    let mut proven_empty_l0s: Vec<usize> = Vec::new();
    for (p_idx, partition) in partitions.iter().enumerate() {
        let cluster_count = partition.clusters.len();
        if cluster_count == 0 {
            if filter.is_some() {
                proven_empty_l0s.push(partition.l0);
            }
            continue;
        }
        if let Some(active_filter) = filter {
            let part_pf = partition_posting_filters
                .get(p_idx)
                .and_then(Option::as_ref);
            eligible_indices.clear();
            eligible_cards.clear();
            for (idx, cluster) in partition.clusters.iter().enumerate() {
                if !cluster.may_match(active_filter) {
                    continue;
                }
                if let Some(pf_index) = part_pf {
                    compact_search::validate_cluster_posting_filter(cluster, pf_index, idx)?;
                    let card = pf_index
                        .evaluate_cluster_cardinality(idx, active_filter)
                        .map_err(|err| {
                            crate::QueryError::Corrupt(format!(
                                "corrupt posting filter index: {err}"
                            ))
                        })?;
                    if card.is_all_rejected() {
                        continue;
                    }
                    eligible_indices.push(idx);
                    eligible_cards.push(Some(card));
                } else {
                    eligible_indices.push(idx);
                    eligible_cards.push(None);
                }
            }
            if eligible_indices.is_empty() {
                proven_empty_l0s.push(partition.l0);
                continue;
            }
            let rots = (rotation_dim > 0)
                .then(|| partition.rotated_centers_f32(rotation_dim))
                .flatten();
            let shared = (rotation_dim == 0).then(|| partition.shared_centers());
            if eligible_indices.len().saturating_mul(4) <= cluster_count {
                let subset_dists = flat_partition_distances(
                    partition,
                    coordinates,
                    prepared_f32,
                    Some(&eligible_indices),
                    eligible_indices.len(),
                    &mut collector.all_flat_ok,
                );
                if subset_dists.is_some() {
                    collector.reserve_distances(eligible_indices.len());
                }
                for (pos, &idx) in eligible_indices.iter().enumerate() {
                    let dist = subset_dists.as_ref().map(|dists| dists[pos]);
                    let pf = part_pf.map(|index| compact_search::ClusterPostingFilter {
                        index: index.clone(),
                        cluster_idx: idx,
                    });
                    collector.push(
                        &partition.clusters[idx],
                        idx,
                        rots,
                        shared,
                        dist,
                        pf,
                        eligible_cards[pos],
                    );
                }
                continue;
            }
            let part_dists = flat_partition_distances(
                partition,
                coordinates,
                prepared_f32,
                None,
                cluster_count,
                &mut collector.all_flat_ok,
            );
            if part_dists.is_some() {
                collector.reserve_distances(eligible_indices.len());
            }
            for (pos, &idx) in eligible_indices.iter().enumerate() {
                let dist = part_dists.as_ref().map(|dists| dists[idx]);
                let pf = part_pf.map(|index| compact_search::ClusterPostingFilter {
                    index: index.clone(),
                    cluster_idx: idx,
                });
                collector.push(
                    &partition.clusters[idx],
                    idx,
                    rots,
                    shared,
                    dist,
                    pf,
                    eligible_cards[pos],
                );
            }
            continue;
        }

        let rots = (rotation_dim > 0)
            .then(|| partition.rotated_centers_f32(rotation_dim))
            .flatten();
        let shared = (rotation_dim == 0).then(|| partition.shared_centers());
        let part_dists = flat_partition_distances(
            partition,
            coordinates,
            prepared_f32,
            None,
            cluster_count,
            &mut collector.all_flat_ok,
        );
        if part_dists.is_some() {
            collector.reserve_distances(total_clusters);
        }
        for (idx, cluster) in partition.clusters.iter().enumerate() {
            let dist = part_dists.as_ref().map(|dists| dists[idx]);
            collector.push(cluster, idx, rots, shared, dist, None, None);
        }
    }
    Ok(collector.finish(proven_empty_l0s))
}

fn merge_search_output(best: &mut SearchOutput, extra: SearchOutput, top_k: usize) {
    match (best, extra) {
        (SearchOutput::HitsOnly(best_hits), SearchOutput::HitsOnly(extra_hits)) => {
            if extra_hits.is_empty() {
                return;
            }
            let best_len = best_hits.len();
            let mut merged: Vec<(SearchHit, usize)> =
                Vec::with_capacity(best_len + extra_hits.len());
            for (idx, hit) in best_hits.drain(..).enumerate() {
                merged.push((hit, best_len - 1 - idx));
            }
            for (idx, hit) in extra_hits.into_iter().enumerate() {
                merged.push((hit, best_len + idx));
            }
            let merged_hits =
                crate::dedup_and_select_top_hits(merged, top_k, crate::SearchHitDedupOrder::ByRank);
            best_hits.extend(merged_hits);
        }
        (SearchOutput::Deferred(best_hits), SearchOutput::Deferred(extra_hits)) => {
            if extra_hits.is_empty() {
                return;
            }
            let best_len = best_hits.len();
            let mut merged: Vec<(RerankedHit, usize)> =
                Vec::with_capacity(best_len + extra_hits.len());
            for (idx, hit) in best_hits.drain(..).enumerate() {
                merged.push((hit, best_len - 1 - idx));
            }
            for (idx, hit) in extra_hits.into_iter().enumerate() {
                merged.push((hit, best_len + idx));
            }
            let merged_hits = dedup_and_select_top_reranked_hits(
                merged,
                top_k,
                crate::SearchHitDedupOrder::ByRank,
            );
            best_hits.extend(merged_hits);
        }
        _ => unreachable!("hierarchical search passes must produce matching output modes"),
    }
}

#[cfg(test)]
fn merge_search_results(
    best_hits: &mut Vec<SearchHit>,
    best_records: &mut Arc<Records>,
    extra_hits: Vec<SearchHit>,
    extra_records: &Records,
    top_k: usize,
) {
    if extra_hits.is_empty() {
        return;
    }
    let best_len = best_hits.len();
    // Preserve exact provenance parity with `BTreeMap`: `best_hits` wins over
    // `extra_hits` (last duplicate within `best_hits` wins; first within `extra_hits` wins).
    let mut merged: Vec<(SearchHit, usize)> = Vec::with_capacity(best_len + extra_hits.len());
    for (idx, hit) in best_hits.drain(..).enumerate() {
        merged.push((hit, best_len - 1 - idx));
    }
    for (idx, hit) in extra_hits.into_iter().enumerate() {
        merged.push((hit, best_len + idx));
    }
    let merged_hits =
        crate::dedup_and_select_top_hits(merged, top_k, crate::SearchHitDedupOrder::ByRank);
    best_hits.extend(merged_hits);
    if super::prepared_query::skip_matched_records() {
        if !best_records.is_empty() {
            *best_records = Arc::clone(&compact_search::EMPTY_RECORDS);
        }
        return;
    }
    if best_records.is_empty() && extra_records.is_empty() {
        return;
    }
    let mut records = Records::new();
    for hit in best_hits.iter() {
        if let Some(record) = best_records
            .get(&hit.key)
            .or_else(|| extra_records.get(&hit.key))
        {
            records.insert(hit.key.clone(), record.clone());
        }
    }
    *best_records = Arc::new(records);
}

#[cfg(test)]
mod tests {
    use super::*;
    use s3v_proto::{Document, VersionedDocument};
    use std::collections::{BTreeMap, BTreeSet};

    fn merge_search_results_reference(
        best_hits: &mut Vec<SearchHit>,
        best_records: &mut Arc<Records>,
        extra_hits: Vec<SearchHit>,
        extra_records: &Records,
        top_k: usize,
    ) {
        if extra_hits.is_empty() {
            return;
        }
        let mut by_key: BTreeMap<String, SearchHit> = BTreeMap::new();
        for hit in std::mem::take(best_hits) {
            by_key.insert(hit.key.clone(), hit);
        }
        for hit in extra_hits {
            by_key.entry(hit.key.clone()).or_insert(hit);
        }
        let mut merged: Vec<SearchHit> = by_key.into_values().collect();
        merged.sort_by(|a, b| {
            a.distance
                .total_cmp(&b.distance)
                .then_with(|| a.key.cmp(&b.key))
        });
        merged.truncate(top_k);
        *best_hits = merged;
        if super::super::prepared_query::skip_matched_records() {
            if !best_records.is_empty() {
                *best_records = Arc::clone(&compact_search::EMPTY_RECORDS);
            }
            return;
        }
        if best_records.is_empty() && extra_records.is_empty() {
            return;
        }
        let kept: BTreeSet<&str> = best_hits.iter().map(|h| h.key.as_str()).collect();
        let mut records = Records::new();
        for key in kept {
            if let Some(record) = best_records.get(key).or_else(|| extra_records.get(key)) {
                records.insert(key.to_owned(), record.clone());
            }
        }
        *best_records = Arc::new(records);
    }

    fn hit(key: &str, distance: f64, sequence: u64) -> SearchHit {
        SearchHit {
            key: key.to_owned(),
            distance,
            sequence,
        }
    }

    fn record(key: &str, sequence: u64, marker: f32) -> VersionedDocument {
        VersionedDocument {
            sequence,
            document: Document {
                key: key.to_owned(),
                vector: vec![marker, sequence as f32],
                metadata: BTreeMap::new(),
                text: None,
            },
        }
    }

    #[test]
    fn merge_search_results_matches_reference_for_ties_dedup_and_provenance() {
        let cases = [
            (
                "tie_breaking_and_shard_provenance",
                vec![
                    hit("k-b", 1.0, 10),
                    hit("k-dup-best", 2.0, 11),
                    hit("k-dup-best", 1.5, 12),
                    hit("k-shared", 3.0, 13),
                    hit("k-neg-zero", -0.0, 14),
                ],
                vec![
                    hit("k-a", 1.0, 20),
                    hit("k-shared", 0.1, 21), // worse provenance, smaller dist: must NOT overwrite
                    hit("k-dup-extra", 1.0, 22),
                    hit("k-dup-extra", 0.5, 23), // second in extra: first extra must win
                    hit("k-pos-zero", 0.0, 24),
                ],
                5,
            ),
            (
                "empty_best_hits",
                vec![],
                vec![
                    hit("z", 0.5, 1),
                    hit("a", 0.5, 2),
                    hit("m", 0.25, 3),
                    hit("a", 0.1, 4),
                ],
                3,
            ),
            (
                "empty_extra_hits_noop",
                vec![hit("only", 4.2, 7), hit("second", 1.1, 8)],
                vec![],
                1,
            ),
            (
                "top_k_zero_truncates_all",
                vec![hit("a", 0.1, 1)],
                vec![hit("b", 0.2, 2)],
                0,
            ),
            (
                "top_k_larger_than_merged",
                vec![hit("c", 2.0, 1), hit("a", 1.0, 2)],
                vec![hit("b", 1.0, 3), hit("a", 0.5, 4)],
                16,
            ),
        ];

        let mut base_records = Records::new();
        for (k, seq, marker) in [
            ("k-b", 10, 1.0),
            ("k-dup-best", 12, 2.0),
            ("k-shared", 13, 3.0),
            ("k-neg-zero", 14, 4.0),
            ("only", 7, 5.0),
            ("a", 2, 6.0),
        ] {
            base_records.insert(k.to_owned(), record(k, seq, marker));
        }
        let mut extra_records = Records::new();
        for (k, seq, marker) in [
            ("k-a", 20, 10.0),
            ("k-shared", 21, 11.0),
            ("k-dup-extra", 22, 12.0),
            ("k-pos-zero", 24, 13.0),
            ("z", 1, 14.0),
            ("m", 3, 15.0),
            ("b", 3, 16.0),
            ("a", 4, 17.0),
        ] {
            extra_records.insert(k.to_owned(), record(k, seq, marker));
        }

        for (name, best_init, extra, top_k) in cases {
            let mut actual_hits = best_init.clone();
            let mut actual_records = Arc::new(base_records.clone());
            merge_search_results(
                &mut actual_hits,
                &mut actual_records,
                extra.clone(),
                &extra_records,
                top_k,
            );

            let mut expected_hits = best_init;
            let mut expected_records = Arc::new(base_records.clone());
            merge_search_results_reference(
                &mut expected_hits,
                &mut expected_records,
                extra,
                &extra_records,
                top_k,
            );

            assert_eq!(actual_hits, expected_hits, "case {name}: hits mismatch");
            assert_eq!(
                actual_records.as_ref(),
                expected_records.as_ref(),
                "case {name}: records mismatch"
            );
        }

        // Verify specific provenance and tie-breaking outcomes on case 0.
        let mut hits = vec![hit("k-b", 1.0, 10), hit("k-shared", 3.0, 13)];
        let mut recs = Arc::new(base_records);
        merge_search_results(
            &mut hits,
            &mut recs,
            vec![hit("k-a", 1.0, 20), hit("k-shared", 0.1, 21)],
            &extra_records,
            10,
        );
        assert_eq!(
            hits,
            vec![
                hit("k-a", 1.0, 20),
                hit("k-b", 1.0, 10),
                hit("k-shared", 3.0, 13),
            ]
        );
        assert_eq!(recs.get("k-shared").unwrap().sequence, 13);
        assert_eq!(recs.get("k-shared").unwrap().document.vector[0], 3.0);
        // Verify partial selection when merged unique keys exceed top_k.
        let mut many_best: Vec<SearchHit> = (0..12)
            .map(|i| hit(&format!("b-{i:02}"), (12 - i) as f64, i as u64 + 1))
            .collect();
        let many_extra: Vec<SearchHit> = (6..18)
            .map(|i| hit(&format!("b-{i:02}"), 0.01, i as u64 + 100))
            .collect();
        let mut expected_many_best = many_best.clone();
        let mut many_recs = Arc::new(Records::new());
        let mut expected_many_recs = Arc::new(Records::new());
        let empty_recs = Records::new();
        merge_search_results(
            &mut many_best,
            &mut many_recs,
            many_extra.clone(),
            &empty_recs,
            5,
        );
        merge_search_results_reference(
            &mut expected_many_best,
            &mut expected_many_recs,
            many_extra,
            &empty_recs,
            5,
        );
        assert_eq!(many_best, expected_many_best);
    }

    #[tokio::test]
    async fn merge_search_results_respects_skip_matched_records() {
        let mut best_records_map = Records::new();
        best_records_map.insert("a".to_owned(), record("a", 1, 1.0));
        let mut extra_records = Records::new();
        extra_records.insert("b".to_owned(), record("b", 2, 2.0));

        let best_init = vec![hit("a", 1.0, 1)];
        let extra = vec![hit("b", 0.5, 2), hit("a", 0.1, 9)];

        let (actual_hits, actual_records) =
            super::super::prepared_query::with_skip_matched_records(true, async {
                let mut hits = best_init.clone();
                let mut recs = Arc::new(best_records_map.clone());
                merge_search_results(&mut hits, &mut recs, extra.clone(), &extra_records, 5);
                (hits, recs)
            })
            .await;

        let (expected_hits, expected_records) =
            super::super::prepared_query::with_skip_matched_records(true, async {
                let mut hits = best_init;
                let mut recs = Arc::new(best_records_map);
                merge_search_results_reference(&mut hits, &mut recs, extra, &extra_records, 5);
                (hits, recs)
            })
            .await;

        assert_eq!(actual_hits, expected_hits);
        assert!(actual_records.is_empty());
        assert_eq!(actual_records.as_ref(), expected_records.as_ref());
    }

    #[test]
    fn selectivity_aware_rerank_limit_table_driven() {
        use s3v_index::centroid_blocks::{ClusterFieldHint, ClusterFilterHints};

        let make_cluster = |center_x: f64, row_count: u64, eligible_rows: Option<u64>| {
            let filter_hints = eligible_rows.map(|elig| ClusterFilterHints {
                row_count,
                fields: BTreeMap::from([(
                    "tag".into(),
                    ClusterFieldHint {
                        present_count: elig,
                        numeric_count: 0,
                        min_number: None,
                        max_number: None,
                    },
                )]),
                fields_truncated: false,
            });
            Cluster {
                center: vec![center_x, 0.0],
                pages: Vec::new(),
                encoding: None,
                rerank_pages: Vec::new(),
                filter_terms: None,
                filter_hints,
                colocated_rerank: false,
                columnar_rerank_meta: Vec::new(),
                posting_row_offsets: Vec::new(),
                rerank_range_descriptors: Vec::new(),
            }
        };

        let filter = s3v_filter::Filter::Eq {
            field: "tag".into(),
            value: serde_json::Value::String("needle".into()),
        };

        let cases = [
            // (name, clusters_spec, probes, top_k, default_rerank, explicit_rerank, sharded_override, max_candidates, expected)
            (
                "100pct_selectivity_uses_base_floor",
                vec![(1000, Some(1000))],
                1,
                10,
                128,
                None,
                false,
                4096,
                128,
            ),
            (
                "50pct_selectivity_with_low_default",
                vec![(1000, Some(500))],
                1,
                10,
                16,
                None,
                false,
                4096,
                40,
            ),
            (
                "25pct_selectivity_scales_to_80",
                vec![(1000, Some(250))],
                1,
                10,
                16,
                None,
                false,
                4096,
                80,
            ),
            (
                "5pct_selectivity_scales_to_400",
                vec![(1000, Some(50))],
                1,
                10,
                128,
                None,
                false,
                4096,
                400,
            ),
            (
                "1pct_selectivity_hits_inv_sel_cap_64",
                vec![(1000, Some(10))],
                1,
                10,
                128,
                None,
                false,
                4096,
                1280,
            ),
            (
                "0_5pct_selectivity_caps_at_2048_for_top_k_20",
                vec![(1000, Some(5))],
                1,
                20,
                128,
                None,
                false,
                4096,
                2048,
            ),
            (
                "0_5pct_selectivity_with_top_k_10",
                vec![(1000, Some(5))],
                1,
                10,
                128,
                None,
                false,
                4096,
                1280,
            ),
            (
                "missing_hints_in_probe_window_falls_back_to_base_floor",
                vec![(1000, Some(10)), (1000, None)],
                2,
                10,
                128,
                None,
                false,
                4096,
                128,
            ),
            (
                "missing_hints_outside_probe_window_still_scales",
                vec![(1000, Some(10)), (1000, None)],
                1,
                10,
                128,
                None,
                false,
                4096,
                1280,
            ),
            (
                "max_candidates_ceiling_caps_scaled_limit",
                vec![(1000, Some(10))],
                1,
                10,
                128,
                None,
                false,
                500,
                500,
            ),
            (
                "max_candidates_below_default_rerank_clamps_base_floor",
                vec![(1000, Some(10))],
                1,
                10,
                128,
                None,
                false,
                20,
                20,
            ),
            (
                "explicit_rerank_override_raises_floor_on_high_selectivity",
                vec![(1000, Some(500))],
                1,
                10,
                128,
                Some(600),
                false,
                4096,
                600,
            ),
            (
                "explicit_rerank_override_still_allows_selective_scale_up",
                vec![(1000, Some(10))],
                1,
                10,
                128,
                Some(600),
                false,
                4096,
                1280,
            ),
            (
                "explicit_rerank_override_above_2048_preserved_as_floor",
                vec![(1000, Some(10))],
                1,
                10,
                128,
                Some(3000),
                false,
                4096,
                3000,
            ),
            (
                "single_shard_explicit_16_preserves_4x_top_k_floor",
                vec![(1000, Some(1000))],
                1,
                10,
                128,
                Some(16),
                false,
                4096,
                40,
            ),
            (
                "sharded_override_32_broad_filter_stays_at_32",
                vec![(1000, Some(1000))],
                1,
                10,
                128,
                Some(32),
                true,
                4096,
                32,
            ),
            (
                "sharded_override_16_honors_2x_top_k_floor",
                vec![(1000, Some(1000))],
                1,
                10,
                128,
                Some(16),
                true,
                4096,
                20,
            ),
            (
                "selective_1pct_filter_with_sharded_override_32_scales_up",
                vec![(1000, Some(10))],
                1,
                10,
                128,
                Some(32),
                true,
                4096,
                1280,
            ),
            (
                "skewed_missing_hints_with_sharded_override_falls_back_to_20",
                vec![(1000, Some(10)), (1000, None)],
                2,
                10,
                128,
                Some(16),
                true,
                4096,
                20,
            ),
        ];

        for (
            name,
            cluster_specs,
            probes,
            top_k,
            default_rerank,
            explicit_rerank,
            sharded_override,
            max_candidates,
            expected,
        ) in cases
        {
            let owned: Vec<Cluster> = cluster_specs
                .into_iter()
                .enumerate()
                .map(|(idx, (rows, elig))| make_cluster(idx as f64, rows, elig))
                .collect();
            let refs: Vec<&Cluster> = owned.iter().collect();
            let all_proven = owned
                .iter()
                .all(|cluster| cluster.definitely_matches_all(&filter));
            let actual = selectivity_aware_rerank_limit(
                &refs,
                &filter,
                probes,
                top_k,
                default_rerank,
                explicit_rerank,
                sharded_override,
                max_candidates,
                all_proven,
            );
            assert_eq!(actual, expected, "case {name}");
        }

        // Verify `top_probe_clusters` selects closest clusters regardless of slice order.
        let far = make_cluster(100.0, 1000, Some(1000));
        let near = make_cluster(0.5, 1000, Some(10));
        let all = [&far, &near];
        let picked = top_probe_clusters(&all, None, &[0.0, 0.0], 1);
        assert_eq!(picked.len(), 1);
        assert_eq!(
            selectivity_aware_rerank_limit(&picked, &filter, 1, 10, 128, None, false, 4096, false),
            1280
        );

        // Clusters whose hints prove `definitely_matches_all` skip `top_k * 4` floor inflation.
        let make_range_cluster = |min_val: i64, max_val: i64| Cluster {
            center: vec![0.0, 0.0],
            pages: Vec::new(),
            encoding: None,
            rerank_pages: Vec::new(),
            filter_terms: None,
            filter_hints: Some(ClusterFilterHints {
                row_count: 1000,
                fields: BTreeMap::from([(
                    "shard".into(),
                    ClusterFieldHint {
                        present_count: 1000,
                        numeric_count: 1000,
                        min_number: Some(serde_json::Number::from(min_val)),
                        max_number: Some(serde_json::Number::from(max_val)),
                    },
                )]),
                fields_truncated: false,
            }),
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
            rerank_range_descriptors: Vec::new(),
        };
        let broad_gte0 = s3v_filter::Filter::Gte {
            field: "shard".into(),
            value: serde_json::Number::from(0),
        };
        let all_match_cluster = make_range_cluster(0, 7);
        let partial_cluster = make_range_cluster(-1, 7);
        assert_eq!(
            selectivity_aware_rerank_limit(
                &[&all_match_cluster],
                &broad_gte0,
                1,
                10,
                16,
                None,
                false,
                4096,
                true,
            ),
            16
        );
        assert_eq!(
            selectivity_aware_rerank_limit(
                &[&all_match_cluster],
                &broad_gte0,
                1,
                10,
                16,
                Some(12),
                true,
                4096,
                true,
            ),
            12
        );
        // Partial cluster outside the initial probe window prevents reducing the rerank floor.
        assert_eq!(
            selectivity_aware_rerank_limit(
                &[&all_match_cluster],
                &broad_gte0,
                1,
                10,
                16,
                None,
                false,
                4096,
                false,
            ),
            40
        );
        assert_eq!(
            selectivity_aware_rerank_limit(
                &[&all_match_cluster, &partial_cluster],
                &broad_gte0,
                2,
                10,
                16,
                None,
                false,
                4096,
                false,
            ),
            40
        );
    }

    #[tokio::test]
    async fn zero_match_packed_summary_short_circuit_skips_l1_and_scores_wal_tail() {
        use bytes::Bytes;
        use s3v_proto::{
            CommitToken, FORMAT_VERSION, IndexSchema, ManifestRef, Metric, Mutation, ObjectRef,
            SLOT_FORMAT_VERSION, SlotData, SlotHeader, SlotKind, SlotPlan, SlotRecord, WalBatch,
            WalRef,
        };
        use std::collections::HashMap;
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct MemRead {
            objects: HashMap<String, Bytes>,
        }

        #[async_trait::async_trait]
        impl super::super::SnapshotRead for MemRead {
            async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
                self.objects
                    .get(&reference.key)
                    .cloned()
                    .ok_or_else(|| crate::QueryError::Corrupt(format!("missing {}", reference.key)))
            }
        }

        struct NoopFactory;

        #[async_trait::async_trait]
        impl super::super::ProtectedCheckpointFactory for NoopFactory {
            async fn original(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, Option<super::super::TextArchiveData>)> {
                unreachable!()
            }

            async fn records(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, u64)> {
                unreachable!()
            }

            async fn keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }

            async fn page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &str,
                _: usize,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }

            async fn open_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<super::super::ProtectedView> {
                unreachable!()
            }
        }

        struct SummaryView {
            l0_centers: Vec<Vec<f64>>,
            page_objects: Vec<ObjectRef>,
            summaries: Vec<Option<[u64; 4]>>,
            l1_loads: Arc<AtomicUsize>,
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointView for SummaryView {
            fn packed(&self) -> bool {
                true
            }

            fn page_count(&self) -> usize {
                self.page_objects.len()
            }

            fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
                false
            }

            fn page_identity(&self, ordinal: usize) -> super::super::CanonicalPageIdentity<'_> {
                super::super::CanonicalPageIdentity {
                    object: std::borrow::Cow::Borrowed(&self.page_objects[ordinal]),
                    watermark: 10,
                    first: "a",
                    last: "z",
                    bytes: 128,
                    summary: self.summaries[ordinal],
                }
            }

            fn clusters(&self) -> Option<&[Cluster]> {
                None
            }

            fn hierarchical_l0_centers(&self) -> Option<&[Vec<f64>]> {
                Some(&self.l0_centers)
            }

            async fn load_hierarchical_l1_partition(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
            ) -> Result<Arc<HierarchicalL1Partition>> {
                self.l1_loads.fetch_add(1, Ordering::SeqCst);
                Err(crate::QueryError::Corrupt(
                    "L1 partition should not be loaded when packed summaries exclude all pages"
                        .into(),
                ))
            }

            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                Some(s3v_index::Encoding::RaBitQ)
            }

            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                unreachable!("canonical packed page should not be read")
            }

            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<super::super::CentroidPageData> {
                unreachable!()
            }

            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &super::super::SharedDecodedCentroidPageBudget,
            ) -> Result<super::super::CentroidPageData> {
                unreachable!()
            }

            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!("rerank page should not be read")
            }

            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &super::super::SharedCompactWorkspaceBudget,
            ) -> Result<super::super::CompactPageRecords> {
                unreachable!()
            }

            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &super::super::SharedCompactWorkspaceBudget,
            ) -> Result<super::super::CompactPageRecords> {
                unreachable!()
            }

            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: s3v_index::Encoding,
            ) -> Result<Arc<dyn super::super::ProtectedCandidateBatch>> {
                unreachable!("candidate batch should not be read")
            }
        }

        let id = IndexId {
            tenant: "t-zero-match".into(),
            index: "idx-zero-match".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let make_doc = |key: &str, vec: Vec<f32>, tag: &str| Document {
            key: key.to_owned(),
            vector: vec,
            metadata: BTreeMap::from([(
                "tag".to_owned(),
                serde_json::Value::String(tag.to_owned()),
            )]),
            text: None,
        };
        let mutations = vec![
            Mutation::Upsert {
                document: make_doc("wal-match-near", vec![0.1, 0.0], "needle"),
            },
            Mutation::Upsert {
                document: make_doc("wal-miss-closest", vec![0.0, 0.0], "other"),
            },
            Mutation::Upsert {
                document: make_doc("wal-match-far", vec![2.0, 0.0], "needle"),
            },
        ];
        let batch = WalBatch {
            format_version: FORMAT_VERSION,
            index: id.clone(),
            schema_version: schema.version,
            request_id: "req-wal-1".into(),
            mutations,
        };
        let raw_batch = serde_json::to_vec(&batch).unwrap();
        let batch_digest = s3v_format::layout::checksum(&raw_batch);
        let token = CommitToken {
            first_sequence: 11,
            last_sequence: 13,
        };
        let slot_record = SlotRecord::Data(SlotData {
            plan: SlotPlan {
                header: SlotHeader {
                    slot_format_version: SLOT_FORMAT_VERSION,
                    index: id.clone(),
                    slot: 1,
                    kind: SlotKind::Data,
                    epoch: 1,
                    owner: "writer".into(),
                    attempt_id: "00000000-0000-4000-8000-000000000001".into(),
                },
                schema_version: schema.version,
                request_id: "req-wal-1".into(),
                batch_digest: batch_digest.clone(),
                token: token.clone(),
            },
            batch,
        });
        let payload = s3v_format::slot::encode_slot(&slot_record, &id, &schema).unwrap();
        let wal_key = s3v_format::layout::slot_key(&id, 1).unwrap();
        let wal_obj = ObjectRef {
            key: wal_key.clone(),
            sha256: s3v_format::layout::checksum(&payload),
            bytes: payload.len() as u64,
        };
        let blobs = MemRead {
            objects: HashMap::from([(wal_key, payload)]),
        };

        let manifest = ManifestRef {
            format_version: 1,
            generation: 1,
            indexed_through: 10,
            object: ObjectRef {
                key: "manifest-zero-match".into(),
                sha256: "a".repeat(64),
                bytes: 64,
            },
        };
        let key = CheckpointKey::new(id.clone(), schema.clone(), manifest.clone());
        let page_obj_0 = ObjectRef {
            key: "packed-0".into(),
            sha256: "b".repeat(64),
            bytes: 128,
        };
        let page_obj_1 = ObjectRef {
            key: "packed-1".into(),
            sha256: "c".repeat(64),
            bytes: 128,
        };
        let l1_loads = Arc::new(AtomicUsize::new(0));
        let summarized_view: super::super::ProtectedView = Arc::new(SummaryView {
            l0_centers: vec![vec![0.0, 0.0], vec![10.0, 0.0]],
            page_objects: vec![page_obj_0.clone(), page_obj_1.clone()],
            summaries: vec![Some([1, 2, 3, 4]), Some([5, 6, 7, 8])],
            l1_loads: Arc::clone(&l1_loads),
        });

        let cache = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(NoopFactory),
            Arc::new(super::super::UnitObserver),
        );
        cache
            .centroid_directories
            .remember(key.clone(), summarized_view, 1024);

        let snapshot = Snapshot {
            wal_floor: 10,
            schema: schema.clone(),
            manifest: Some(manifest.clone()),
            wal: vec![WalRef {
                slot: Some(1),
                token,
                request_id: "req-wal-1".into(),
                digest: batch_digest,
                object: wal_obj,
            }],
            cursor: 13,
            slot_cut: None,
        };
        let budget = super::super::SharedWalBatchBudget::with_capacity(
            4 * 1024 * 1024,
            Arc::new(super::super::UnitObserver),
        )
        .unwrap();
        let cpu = Arc::new(Semaphore::new(1));
        let workspace = super::super::SharedCompactWorkspaceBudget::with_capacity(
            super::super::DEFAULT_COMPACT_WORKSPACE_BYTES,
            Arc::new(super::super::UnitObserver),
        )
        .unwrap();
        let filter = s3v_filter::Filter::Eq {
            field: "tag".into(),
            value: serde_json::Value::String("needle".into()),
        };
        let query_vec = [0.0_f32, 0.0];
        let request = CentroidQuery {
            vector: &query_vec,
            top_k: 5,
            probes: 2,
            filter: Some(&filter),
        };

        let (hits, records) = search_hierarchical_snapshot(
            &blobs,
            &id,
            &snapshot,
            &cache,
            &budget,
            cpu.clone(),
            &workspace,
            None,
            request,
            1,
            None,
        )
        .await
        .unwrap()
        .expect("hierarchical search result");

        assert_eq!(l1_loads.load(Ordering::SeqCst), 0);
        assert_eq!(
            hits.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
            vec!["wal-match-near", "wal-match-far"]
        );
        assert_eq!(records.len(), 2);
        assert!(records.contains_key("wal-match-near"));
        assert!(records.contains_key("wal-match-far"));
        assert!(!records.contains_key("wal-miss-closest"));

        let (skipped_hits, skipped_records) =
            super::super::prepared_query::with_skip_matched_records(true, async {
                search_hierarchical_snapshot(
                    &blobs,
                    &id,
                    &snapshot,
                    &cache,
                    &budget,
                    cpu.clone(),
                    &workspace,
                    None,
                    request,
                    1,
                    None,
                )
                .await
            })
            .await
            .unwrap()
            .expect("skip-records result");

        assert_eq!(l1_loads.load(Ordering::SeqCst), 0);
        assert_eq!(skipped_hits, hits);
        assert!(skipped_records.is_empty());

        // If any page lacks a summary, the short-circuit must not engage.
        let missing_summary_loads = Arc::new(AtomicUsize::new(0));
        let unsummarized_view: super::super::ProtectedView = Arc::new(SummaryView {
            l0_centers: vec![vec![0.0, 0.0]],
            page_objects: vec![page_obj_0, page_obj_1],
            summaries: vec![Some([1, 2, 3, 4]), None],
            l1_loads: Arc::clone(&missing_summary_loads),
        });
        let cache2 = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(NoopFactory),
            Arc::new(super::super::UnitObserver),
        );
        cache2
            .centroid_directories
            .remember(key, unsummarized_view, 1024);
        let err = search_hierarchical_snapshot(
            &blobs, &id, &snapshot, &cache2, &budget, cpu, &workspace, None, request, 1, None,
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("L1 partition should not be loaded")
        );
        assert_eq!(missing_summary_loads.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn selective_filter_subset_centroid_distances_match_full_scan() {
        let mut clusters = Vec::with_capacity(12);
        for i in 0..12 {
            let mut hints = s3v_index::centroid_blocks::ClusterFilterHints::default();
            let mut meta = BTreeMap::new();
            meta.insert("tier".to_string(), serde_json::json!("common"));
            if i == 2 || i == 9 {
                meta.insert("rare".to_string(), serde_json::json!(true));
            }
            hints.observe_metadata(&meta);
            let mut center = vec![0.0_f64; 16];
            center[0] = (i as f64) * 0.25 + 0.1;
            center[3] = ((i * 5) % 11) as f64 * 0.1;
            clusters.push(Cluster {
                center,
                pages: Vec::new(),
                encoding: Some(s3v_index::Encoding::Int8),
                rerank_pages: Vec::new(),
                filter_terms: None,
                filter_hints: Some(hints),
                colocated_rerank: false,
                columnar_rerank_meta: Vec::new(),
                posting_row_offsets: Vec::new(),
                rerank_range_descriptors: Vec::new(),
            });
        }
        let partition = Arc::new(HierarchicalL1Partition::new(
            0,
            clusters,
            Some(s3v_index::Encoding::Int8),
            false,
        ));
        let filter = s3v_filter::Filter::Exists {
            field: "rare".into(),
            exists: true,
        };
        let coords = vec![0.3_f64; 16];
        let q_f32: Vec<f32> = coords.iter().map(|&v| v as f32).collect();
        let partitions = [TrackedArc::from(partition)];

        // 2/12 clusters match (<= 25%): exercises FlatCentersF32 subset distance kernel.
        let sel = collect_eligible_clusters_with_rotations(
            &partitions,
            &[],
            0,
            &coords,
            Some(&q_f32),
            Some(&filter),
        )
        .unwrap();
        let (sel_clusters, sel_dists) = (sel.clusters, sel.distances);
        assert_eq!(sel_clusters.len(), 2);
        let full_dists = partitions[0]
            .flat_centers()
            .unwrap()
            .squared_distances_for_f32(&q_f32)
            .unwrap();
        assert_eq!(sel_dists.unwrap(), vec![full_dists[2], full_dists[9]]);

        // Empty filter match skips distance calculation cleanly without panicking.
        let none_filter = s3v_filter::Filter::Exists {
            field: "platinum".into(),
            exists: true,
        };
        let empty = collect_eligible_clusters_with_rotations(
            &partitions,
            &[],
            0,
            &coords,
            Some(&q_f32),
            Some(&none_filter),
        )
        .unwrap();
        let (empty_clusters, empty_dists) = (empty.clusters, empty.distances);
        assert!(empty_clusters.is_empty());
        assert_eq!(empty_dists, Some(Vec::new()));
    }

    #[tokio::test]
    async fn filtered_underfill_skips_non_truncated_retry_and_keeps_truncated_retry() {
        use crate::snapshot::{ProtectedCheckpointFactory, SnapshotRead, SnapshotReadRef};
        use bytes::Bytes;
        use s3v_proto::*;
        use std::{
            collections::{BTreeSet, HashMap},
            sync::atomic::{AtomicUsize, Ordering},
        };

        struct NoopStore;
        #[async_trait::async_trait]
        impl SnapshotRead for NoopStore {
            async fn get(&self, _: &ObjectRef) -> Result<Bytes> {
                unreachable!()
            }
            async fn get_plaintext_ranges(
                &self,
                _: &ObjectRef,
                _: &[std::ops::Range<u64>],
            ) -> Result<Vec<Bytes>> {
                unreachable!()
            }
        }
        struct EmptyFactory;
        #[async_trait::async_trait]
        impl ProtectedCheckpointFactory for EmptyFactory {
            async fn original(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, Option<super::super::TextArchiveData>)> {
                unreachable!()
            }
            async fn records(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, u64)> {
                unreachable!()
            }
            async fn keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &str,
                _: usize,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn open_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<super::super::ProtectedView> {
                unreachable!()
            }
        }

        struct RetryBatch {
            page: s3v_index::compact_candidates::OwnedPage,
        }
        impl super::super::ProtectedCandidateBatch for RetryBatch {
            fn frames(&self, _: usize) -> Result<Vec<(usize, super::super::CandidateFrame<'_>)>> {
                Ok(vec![(
                    0,
                    super::super::CandidateFrame::from_decoded(&self.page),
                )])
            }
            fn frame_for_member(
                &self,
                _: usize,
            ) -> Result<Option<super::super::CandidateFrame<'_>>> {
                Ok(Some(super::super::CandidateFrame::from_decoded(&self.page)))
            }
        }

        struct PartitionTestView {
            l0_centers: Vec<Vec<f64>>,
            partitions: Vec<Arc<HierarchicalL1Partition>>,
            batches: HashMap<String, Arc<dyn super::super::ProtectedCandidateBatch>>,
            docs: Vec<VersionedDocument>,
            cand_reads: Arc<HashMap<String, AtomicUsize>>,
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointView for PartitionTestView {
            fn packed(&self) -> bool {
                true
            }
            fn page_count(&self) -> usize {
                1
            }
            fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
                true
            }
            fn page_identity(&self, _: usize) -> super::super::CanonicalPageIdentity<'_> {
                unreachable!()
            }
            fn clusters(&self) -> Option<&[Cluster]> {
                None
            }
            fn hierarchical_l0_centers(&self) -> Option<&[Vec<f64>]> {
                Some(&self.l0_centers)
            }
            async fn load_hierarchical_l1_partition(
                &self,
                _: super::super::SnapshotReadRef<'_>,
                l0: usize,
            ) -> Result<Arc<HierarchicalL1Partition>> {
                Ok(Arc::clone(&self.partitions[l0]))
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                Some(s3v_index::Encoding::Int8)
            }
            async fn read_page(
                &self,
                _: super::super::SnapshotReadRef<'_>,
                _: usize,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _: super::super::SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<super::super::CentroidPageData> {
                unreachable!()
            }
            async fn read_centroid_page_with_budget(
                &self,
                _: super::super::SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &super::super::SharedDecodedCentroidPageBudget,
            ) -> Result<super::super::CentroidPageData> {
                unreachable!()
            }
            async fn read_rerank_page(
                &self,
                _: super::super::SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                Ok(self.docs.clone())
            }
            async fn read_page_with_workspace(
                &self,
                _: super::super::SnapshotReadRef<'_>,
                _: usize,
                _: &super::super::SharedCompactWorkspaceBudget,
            ) -> Result<super::super::CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: super::super::SnapshotReadRef<'_>,
                reference: &ObjectRef,
                workspace: &super::super::SharedCompactWorkspaceBudget,
            ) -> Result<super::super::CompactPageRecords> {
                let target_prefix = if reference.key.starts_with("rerank-0") {
                    "p0-"
                } else {
                    "p1-"
                };
                let map: Records = self
                    .docs
                    .iter()
                    .filter(|d| d.document.key.starts_with(target_prefix))
                    .map(|d| (d.document.key.clone(), d.clone()))
                    .collect();
                let res = workspace.retain_page_records(
                    s3v_format::checkpoint::PackedRecordsStats {
                        record_count: map.len(),
                        header_bytes: 64,
                    },
                    map.len(),
                    super::super::CompactPageKind::Canonical,
                )?;
                Ok(super::super::CompactPageRecords::new(map, res))
            }
            async fn read_candidate_batch(
                &self,
                _: super::super::SnapshotReadRef<'_>,
                reference: &ObjectRef,
                _: s3v_index::Encoding,
            ) -> Result<Arc<dyn super::super::ProtectedCandidateBatch>> {
                self.cand_reads[&reference.key].fetch_add(1, Ordering::SeqCst);
                Ok(Arc::clone(&self.batches[&reference.key]))
            }
        }

        let make_part = |prefix: &str, l0: usize, n_miss: usize, n_hit: usize| {
            let mut docs = Vec::new();
            for i in 0..n_miss {
                docs.push(VersionedDocument {
                    sequence: (i + 1) as u64,
                    document: Document {
                        key: format!("{prefix}miss-{i}"),
                        vector: vec![0.05 + (i as f32) * 0.01, 0.0],
                        metadata: BTreeMap::from([("tag".to_string(), serde_json::json!("skip"))]),
                        text: None,
                    },
                });
            }
            for j in 0..n_hit {
                let seq = (n_miss + j + 1) as u64;
                docs.push(VersionedDocument {
                    sequence: seq,
                    document: Document {
                        key: format!("{prefix}hit-{j}"),
                        vector: vec![1.0 + (j as f32) * 0.05, 0.0],
                        metadata: BTreeMap::from([("tag".to_string(), serde_json::json!("keep"))]),
                        text: None,
                    },
                });
            }
            let payload = s3v_index::compact_candidates::encode(
                s3v_index::Encoding::Int8,
                &[0.0, 0.0],
                2,
                docs.iter().map(|d| (0u32, d)),
            )
            .unwrap();
            let page =
                s3v_index::compact_candidates::decode_owned(&payload, s3v_index::Encoding::Int8, 2)
                    .unwrap();
            let cand_key = format!("cand-{l0}");
            let rerank_key = format!("rerank-{l0}");
            let cluster = Cluster {
                center: vec![if l0 == 0 { 0.0 } else { 5.0 }, 0.0],
                pages: vec![ObjectRef {
                    key: cand_key.clone(),
                    bytes: 1,
                    sha256: String::new(),
                }],
                encoding: Some(s3v_index::Encoding::Int8),
                rerank_pages: vec![ObjectRef {
                    key: rerank_key,
                    bytes: 1,
                    sha256: String::new(),
                }],
                filter_terms: None,
                filter_hints: None,
                colocated_rerank: false,
                columnar_rerank_meta: Vec::new(),
                posting_row_offsets: Vec::new(),
                rerank_range_descriptors: Vec::new(),
            };
            let part = Arc::new(HierarchicalL1Partition::new(
                l0,
                vec![cluster],
                Some(s3v_index::Encoding::Int8),
                false,
            ));
            (cand_key, part, Arc::new(RetryBatch { page }), docs)
        };

        let store = NoopStore;
        let filter = s3v_filter::Filter::Eq {
            field: "tag".into(),
            value: serde_json::json!("keep"),
        };
        let req = crate::CentroidQuery {
            vector: &[0.0, 0.0],
            top_k: 4,
            probes: 1,
            filter: Some(&filter),
        };
        let budget = super::super::SharedWalBatchBudget::with_capacity(
            4 * 1024 * 1024,
            Arc::new(super::super::UnitObserver),
        )
        .unwrap();
        let cpu = Arc::new(Semaphore::new(2));
        let workspace = super::super::SharedCompactWorkspaceBudget::with_capacity(
            super::super::DEFAULT_COMPACT_WORKSPACE_BYTES,
            Arc::new(super::super::UnitObserver),
        )
        .unwrap();
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let manifest = ManifestRef {
            format_version: 1,
            generation: 1,
            indexed_through: 256,
            object: ObjectRef {
                key: "hier-retry-manifest".into(),
                sha256: "a".repeat(64),
                bytes: 64,
            },
        };
        let snap = Snapshot {
            wal_floor: 256,
            schema: schema.clone(),
            manifest: Some(manifest.clone()),
            wal: Vec::new(),
            cursor: 256,
            slot_cut: None,
        };

        // Case A: Non-truncated underfill (L0[0] has only 2 docs total < Int8 default rerank 32):
        // must skip redundant expanded_rerank retry on L0[0] (cand-0 read ONCE) and expand to L0[1].
        let (k0a, p0a, b0a, mut d0a) = make_part("p0-", 0, 1, 1);
        let (k1a, p1a, b1a, d1a) = make_part("p1-", 1, 0, 3);
        d0a.extend(d1a);
        let reads_a = Arc::new(HashMap::from([
            (k0a.clone(), AtomicUsize::new(0)),
            (k1a.clone(), AtomicUsize::new(0)),
        ]));
        let view_a: super::super::ProtectedView = Arc::new(PartitionTestView {
            l0_centers: vec![vec![0.0, 0.0], vec![5.0, 0.0]],
            partitions: vec![p0a, p1a],
            batches: HashMap::from([
                (
                    k0a.clone(),
                    b0a as Arc<dyn super::super::ProtectedCandidateBatch>,
                ),
                (
                    k1a.clone(),
                    b1a as Arc<dyn super::super::ProtectedCandidateBatch>,
                ),
            ]),
            docs: d0a,
            cand_reads: Arc::clone(&reads_a),
        });
        let id_a = IndexId {
            tenant: "t-a".into(),
            index: "idx-a".into(),
        };
        let key_a =
            super::super::CheckpointKey::new(id_a.clone(), schema.clone(), manifest.clone());
        // share_checkpoint_loads defaults to false so cache_packed_pages=false (cand_reads
        // counts every batch read), while centroid_directories retains view_a.
        let cache_a = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(EmptyFactory),
            Arc::new(super::super::UnitObserver),
        );
        cache_a.centroid_directories.remember(key_a, view_a, 1024);
        let (hits_a, _) = search_hierarchical_snapshot(
            &store,
            &id_a,
            &snap,
            &cache_a,
            &budget,
            cpu.clone(),
            &workspace,
            None,
            req,
            1,
            None,
        )
        .await
        .unwrap()
        .expect("hierarchical search result");
        assert_eq!(hits_a.len(), 4);
        assert_eq!(reads_a[&k0a].load(Ordering::SeqCst), 1);
        assert_eq!(reads_a[&k1a].load(Ordering::SeqCst), 1);

        // Case B: Truncated underfill (L0[0] has 36 misses closer than 4 hits, exceeding Int8 default
        // rerank=32): MUST run expanded_rerank retry (cand-0 read TWICE) and recover all 4 hits in L0[0]
        // without needing L0[1]!
        let (k0b, p0b, b0b, mut d0b) = make_part("p0-", 0, 36, 4);
        let (k1b, p1b, b1b, d1b) = make_part("p1-", 1, 0, 4);
        d0b.extend(d1b);
        let reads_b = Arc::new(HashMap::from([
            (k0b.clone(), AtomicUsize::new(0)),
            (k1b.clone(), AtomicUsize::new(0)),
        ]));
        let view_b: super::super::ProtectedView = Arc::new(PartitionTestView {
            l0_centers: vec![vec![0.0, 0.0], vec![5.0, 0.0]],
            partitions: vec![p0b, p1b],
            batches: HashMap::from([
                (
                    k0b.clone(),
                    b0b as Arc<dyn super::super::ProtectedCandidateBatch>,
                ),
                (
                    k1b.clone(),
                    b1b as Arc<dyn super::super::ProtectedCandidateBatch>,
                ),
            ]),
            docs: d0b,
            cand_reads: Arc::clone(&reads_b),
        });
        let id_b = IndexId {
            tenant: "t-b".into(),
            index: "idx-b".into(),
        };
        let key_b = super::super::CheckpointKey::new(id_b.clone(), schema, manifest);
        let cache_b = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(EmptyFactory),
            Arc::new(super::super::UnitObserver),
        );
        cache_b.centroid_directories.remember(key_b, view_b, 1024);
        let (hits_b, _) = search_hierarchical_snapshot(
            &store, &id_b, &snap, &cache_b, &budget, cpu, &workspace, None, req, 1, None,
        )
        .await
        .unwrap()
        .expect("hierarchical search result");
        assert_eq!(hits_b.len(), 4);
        assert!(
            hits_b.iter().all(|h| h.key.starts_with("p0-hit-")),
            "hits_b={hits_b:?} k0_reads={} k1_reads={}",
            reads_b[&k0b].load(Ordering::SeqCst),
            reads_b[&k1b].load(Ordering::SeqCst),
        );
        assert_eq!(reads_b[&k0b].load(Ordering::SeqCst), 2);
        assert_eq!(reads_b[&k1b].load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn hierarchical_filtered_global_pruning_preserves_l0_partition_expansion() {
        use crate::snapshot::{ProtectedCheckpointFactory, SnapshotRead, SnapshotReadRef};
        use bytes::Bytes;
        use s3v_proto::*;
        use std::{
            collections::{BTreeSet, HashMap},
            sync::atomic::{AtomicUsize, Ordering},
        };

        struct NoopStore;
        #[async_trait::async_trait]
        impl SnapshotRead for NoopStore {
            async fn get(&self, _: &ObjectRef) -> Result<Bytes> {
                unreachable!()
            }
            async fn get_plaintext_ranges(
                &self,
                _: &ObjectRef,
                _: &[std::ops::Range<u64>],
            ) -> Result<Vec<Bytes>> {
                unreachable!()
            }
        }
        struct EmptyFactory;
        #[async_trait::async_trait]
        impl ProtectedCheckpointFactory for EmptyFactory {
            async fn original(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, Option<super::super::TextArchiveData>)> {
                unreachable!()
            }
            async fn records(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, u64)> {
                unreachable!()
            }
            async fn keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &str,
                _: usize,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn open_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<super::super::ProtectedView> {
                unreachable!()
            }
        }

        struct TestBatch {
            member: usize,
            page: s3v_index::compact_candidates::OwnedPage,
        }
        #[async_trait::async_trait]
        impl super::super::ProtectedCandidateBatch for TestBatch {
            fn frame_for_member(
                &self,
                member: usize,
            ) -> Result<Option<super::super::CandidateFrame<'_>>> {
                Ok((member == self.member)
                    .then(|| super::super::CandidateFrame::from_decoded(&self.page)))
            }
            fn frames(&self, _: usize) -> Result<Vec<(usize, super::super::CandidateFrame<'_>)>> {
                Ok(vec![(
                    self.member,
                    super::super::CandidateFrame::from_decoded(&self.page),
                )])
            }
            fn resident_bytes_estimate(&self) -> usize {
                1024
            }
        }

        struct L0ExpandView {
            l0_centers: Vec<Vec<f64>>,
            partitions: Vec<Arc<HierarchicalL1Partition>>,
            batches: HashMap<String, Arc<dyn super::super::ProtectedCandidateBatch>>,
            docs: Vec<VersionedDocument>,
            cand_reads: Arc<HashMap<String, AtomicUsize>>,
            rerank_reads: Arc<HashMap<String, AtomicUsize>>,
        }
        #[async_trait::async_trait]
        impl ProtectedCheckpointView for L0ExpandView {
            fn packed(&self) -> bool {
                true
            }
            fn page_count(&self) -> usize {
                self.partitions.len()
            }
            fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
                true
            }
            fn page_identity(&self, _: usize) -> super::super::CanonicalPageIdentity<'_> {
                unreachable!()
            }
            fn clusters(&self) -> Option<&[Cluster]> {
                None
            }
            fn hierarchical_l0_centers(&self) -> Option<&[Vec<f64>]> {
                Some(&self.l0_centers)
            }
            async fn load_hierarchical_l1_partition(
                &self,
                _: super::super::SnapshotReadRef<'_>,
                l0_idx: usize,
            ) -> Result<Arc<HierarchicalL1Partition>> {
                Ok(Arc::clone(&self.partitions[l0_idx]))
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                Some(s3v_index::Encoding::Int8)
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<super::super::CentroidPageData> {
                unreachable!()
            }
            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &super::super::SharedDecodedCentroidPageBudget,
            ) -> Result<super::super::CentroidPageData> {
                unreachable!()
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &super::super::SharedCompactWorkspaceBudget,
            ) -> Result<super::super::CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                reference: &ObjectRef,
                workspace: &super::super::SharedCompactWorkspaceBudget,
            ) -> Result<super::super::CompactPageRecords> {
                self.rerank_reads[&reference.key].fetch_add(1, Ordering::SeqCst);
                let target_prefix = if reference.key.starts_with("rerank-0") {
                    "p0-"
                } else {
                    "p1-"
                };
                let map: Records = self
                    .docs
                    .iter()
                    .filter(|d| d.document.key.starts_with(target_prefix))
                    .map(|d| (d.document.key.clone(), d.clone()))
                    .collect();
                let res = workspace.retain_page_records(
                    s3v_format::checkpoint::PackedRecordsStats {
                        record_count: map.len(),
                        header_bytes: 64,
                    },
                    map.len(),
                    super::super::CompactPageKind::Canonical,
                )?;
                Ok(super::super::CompactPageRecords::new(map, res))
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                reference: &ObjectRef,
                _: s3v_index::Encoding,
            ) -> Result<Arc<dyn super::super::ProtectedCandidateBatch>> {
                self.cand_reads[&reference.key].fetch_add(1, Ordering::SeqCst);
                Ok(Arc::clone(&self.batches[&reference.key]))
            }
        }

        let make_custom_part = |case: &str, l0: usize, docs: Vec<VersionedDocument>| {
            let center = vec![if l0 == 0 { 0.0 } else { 5.0 }, 0.0];
            let payload = s3v_index::compact_candidates::encode(
                s3v_index::Encoding::Int8,
                &center,
                2,
                docs.iter().map(|d| (0u32, d)),
            )
            .unwrap();
            let page =
                s3v_index::compact_candidates::decode_owned(&payload, s3v_index::Encoding::Int8, 2)
                    .unwrap();
            let cand_key = format!("cand-{l0}-{case}");
            let rerank_key = format!("rerank-{l0}-{case}");
            let cluster = Cluster {
                center,
                pages: vec![ObjectRef {
                    key: cand_key.clone(),
                    bytes: 1,
                    sha256: String::new(),
                }],
                encoding: Some(s3v_index::Encoding::Int8),
                rerank_pages: vec![ObjectRef {
                    key: rerank_key.clone(),
                    bytes: 1,
                    sha256: String::new(),
                }],
                filter_terms: None,
                filter_hints: None,
                colocated_rerank: false,
                columnar_rerank_meta: Vec::new(),
                posting_row_offsets: Vec::new(),
                rerank_range_descriptors: Vec::new(),
            };
            let part = Arc::new(HierarchicalL1Partition::new(
                l0,
                vec![cluster],
                Some(s3v_index::Encoding::Int8),
                false,
            ));
            (
                cand_key,
                rerank_key,
                part,
                Arc::new(TestBatch { member: 0, page }),
                docs,
            )
        };

        let store = NoopStore;
        let filter = s3v_filter::Filter::Eq {
            field: "tag".into(),
            value: serde_json::json!("keep"),
        };
        let req = crate::CentroidQuery {
            vector: &[0.0, 0.0],
            top_k: 4,
            probes: 1,
            filter: Some(&filter),
        };
        let budget = super::super::SharedWalBatchBudget::with_capacity(
            4 * 1024 * 1024,
            Arc::new(super::super::UnitObserver),
        )
        .unwrap();
        let cpu = Arc::new(Semaphore::new(2));
        let workspace = super::super::SharedCompactWorkspaceBudget::with_capacity(
            super::super::DEFAULT_COMPACT_WORKSPACE_BYTES,
            Arc::new(super::super::UnitObserver),
        )
        .unwrap();
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let manifest = ManifestRef {
            format_version: 1,
            generation: 1,
            indexed_through: 256,
            object: ObjectRef {
                key: "hier-global-prune-manifest".into(),
                sha256: "b".repeat(64),
                bytes: 64,
            },
        };
        let snap = Snapshot {
            wal_floor: 256,
            schema: schema.clone(),
            manifest: Some(manifest.clone()),
            wal: Vec::new(),
            cursor: 256,
            slot_cut: None,
        };

        let p0_partial = vec![
            VersionedDocument {
                sequence: 1,
                document: Document {
                    key: "p0-miss-near".into(),
                    vector: vec![0.316, 0.0], // dist ~ 0.10 <= 0.40 cutoff, fails metadata filter
                    metadata: BTreeMap::from([("tag".into(), serde_json::json!("skip"))]),
                    text: None,
                },
            },
            VersionedDocument {
                sequence: 2,
                document: Document {
                    key: "p0-miss-far".into(),
                    vector: vec![0.894, 0.0], // dist ~ 0.80 > 0.40 cutoff -> pruned by cutoff!
                    metadata: BTreeMap::from([("tag".into(), serde_json::json!("skip"))]),
                    text: None,
                },
            },
        ];
        let p0_complete = vec![VersionedDocument {
            sequence: 3,
            document: Document {
                key: "p0-miss-only".into(),
                vector: vec![0.894, 0.0], // dist ~ 0.80 > 0.40 cutoff -> complete initial prune!
                metadata: BTreeMap::from([("tag".into(), serde_json::json!("skip"))]),
                text: None,
            },
        }];
        let mut p0_truncated = Vec::with_capacity(37);
        for i in 0..4usize {
            p0_truncated.push(VersionedDocument {
                sequence: 4 + i as u64,
                document: Document {
                    key: format!("p0-near-miss-{i}"),
                    vector: vec![0.316, 0.0], // dist ~ 0.10 <= 0.40 cutoff, fails metadata filter
                    metadata: BTreeMap::from([("tag".into(), serde_json::json!("skip"))]),
                    text: None,
                },
            });
        }
        for i in 0..32usize {
            p0_truncated.push(VersionedDocument {
                sequence: 8 + i as u64,
                document: Document {
                    key: format!("p0-far-miss-{i}"),
                    vector: vec![0.894 + (i as f32) * 0.01, 0.0], // dist >= 0.80 > 0.40 cutoff
                    metadata: BTreeMap::from([("tag".into(), serde_json::json!("skip"))]),
                    text: None,
                },
            });
        }
        p0_truncated.push(VersionedDocument {
            sequence: 40,
            document: Document {
                key: "p0-hit-far".into(),
                vector: vec![2.0, 0.0], // dist = 4.0, truncated past initial rerank_limit=32
                metadata: BTreeMap::from([("tag".into(), serde_json::json!("keep"))]),
                text: None,
            },
        });

        for (case, p0_docs, expected_p0_reranks) in [
            ("partial", p0_partial, 1usize),
            ("complete", p0_complete, 0usize),
            ("truncated_retry_suppressed", p0_truncated, 1usize),
        ] {
            let (k0, rk0, p0, b0, mut d0) = make_custom_part(case, 0, p0_docs);
            let p1_hit = vec![VersionedDocument {
                sequence: 10,
                document: Document {
                    key: "p1-hit-0".into(),
                    vector: vec![0.1, 0.0], // dist = 0.01 in unexplored L0[1]!
                    metadata: BTreeMap::from([("tag".into(), serde_json::json!("keep"))]),
                    text: None,
                },
            }];
            let (k1, rk1, p1, b1, d1) = make_custom_part(case, 1, p1_hit);
            d0.extend(d1);
            let reads = Arc::new(HashMap::from([
                (k0.clone(), AtomicUsize::new(0)),
                (k1.clone(), AtomicUsize::new(0)),
            ]));
            let rerank_reads = Arc::new(HashMap::from([
                (rk0.clone(), AtomicUsize::new(0)),
                (rk1.clone(), AtomicUsize::new(0)),
            ]));
            let view: super::super::ProtectedView = Arc::new(L0ExpandView {
                l0_centers: vec![vec![0.0, 0.0], vec![5.0, 0.0]],
                partitions: vec![p0, p1],
                batches: HashMap::from([
                    (
                        k0.clone(),
                        b0 as Arc<dyn super::super::ProtectedCandidateBatch>,
                    ),
                    (
                        k1.clone(),
                        b1 as Arc<dyn super::super::ProtectedCandidateBatch>,
                    ),
                ]),
                docs: d0,
                cand_reads: Arc::clone(&reads),
                rerank_reads: Arc::clone(&rerank_reads),
            });
            let id = IndexId {
                tenant: format!("t-{case}"),
                index: format!("idx-{case}"),
            };
            let key =
                super::super::CheckpointKey::new(id.clone(), schema.clone(), manifest.clone());
            let cache = SnapshotCache::new(
                8 * 1024 * 1024,
                Arc::new(EmptyFactory),
                Arc::new(super::super::UnitObserver),
            );
            cache.centroid_directories.remember(key, view, 1024);

            // Sibling establishes proven cutoff at 0.40 so L0[0] sees globally_pruned = true.
            let coord = Arc::new(
                compact_search::GlobalRerankCoordinator::new_filtered_with_cutoff(2, 1, None),
            );
            let (hier_res, _) = tokio::join!(
                compact_search::with_global_rerank_shard(coord.clone(), 0, async {
                    with_hierarchical_l0_probes(1, async {
                        search_hierarchical_snapshot(
                            &store,
                            &id,
                            &snap,
                            &cache,
                            &budget,
                            Arc::clone(&cpu),
                            &workspace,
                            None,
                            req,
                            1,
                            None,
                        )
                        .await
                        .unwrap()
                        .expect("hierarchical search result")
                    })
                    .await
                }),
                compact_search::with_global_rerank_shard(coord.clone(), 1, async {
                    coord
                        .submit_and_wait(
                            1,
                            s3v_index::Encoding::Int8,
                            vec![compact_search::GlobalRerankCandidate {
                                distance: 0.40,
                                sequence: 99,
                                local_idx: 0,
                                proven_match: true,
                            }],
                        )
                        .await
                }),
            );
            let (hits, _) = hier_res;
            assert_eq!(
                hits.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
                vec!["p1-hit-0"],
                "{case} initial global prune must still expand L0[1] and recover p1-hit-0"
            );
            assert_eq!(
                reads[&k0].load(Ordering::SeqCst),
                1,
                "{case} L0[0] should read once without retry"
            );
            assert_eq!(
                rerank_reads[&rk0].load(Ordering::SeqCst),
                expected_p0_reranks,
                "{case} L0[0] canonical rerank read count must prove global pruning"
            );
            assert_eq!(
                reads[&k1].load(Ordering::SeqCst),
                1,
                "{case} L0[1] must expand on underfill"
            );
            assert_eq!(
                rerank_reads[&rk1].load(Ordering::SeqCst),
                1,
                "{case} L0[1] must fetch its canonical rerank page"
            );
        }
    }

    #[tokio::test]
    async fn hierarchical_search_proven_saturation_and_repeat_slot_cutoff_table() {
        use crate::snapshot::{ProtectedCheckpointFactory, SnapshotRead, SnapshotReadRef};
        use bytes::Bytes;
        use s3v_proto::{
            Document, IndexId, IndexSchema, ManifestRef, Metric, ObjectRef, Snapshot,
            VersionedDocument,
        };
        use std::{
            collections::{BTreeMap, BTreeSet, HashMap},
            sync::atomic::{AtomicUsize, Ordering},
        };

        struct NoopStore;
        #[async_trait::async_trait]
        impl SnapshotRead for NoopStore {
            async fn get(&self, _: &ObjectRef) -> Result<Bytes> {
                unreachable!()
            }
            async fn get_plaintext_ranges(
                &self,
                _: &ObjectRef,
                _: &[std::ops::Range<u64>],
            ) -> Result<Vec<Bytes>> {
                unreachable!()
            }
        }
        struct EmptyFactory;
        #[async_trait::async_trait]
        impl ProtectedCheckpointFactory for EmptyFactory {
            async fn original(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, Option<super::super::TextArchiveData>)> {
                unreachable!()
            }
            async fn records(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, u64)> {
                unreachable!()
            }
            async fn keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &str,
                _: usize,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn open_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<super::super::ProtectedView> {
                unreachable!()
            }
        }
        struct TestBatch {
            member: usize,
            page: s3v_index::compact_candidates::OwnedPage,
        }
        #[async_trait::async_trait]
        impl super::super::ProtectedCandidateBatch for TestBatch {
            fn frame_for_member(
                &self,
                member: usize,
            ) -> Result<Option<super::super::CandidateFrame<'_>>> {
                Ok((member == self.member)
                    .then(|| super::super::CandidateFrame::from_decoded(&self.page)))
            }
            fn frames(&self, _: usize) -> Result<Vec<(usize, super::super::CandidateFrame<'_>)>> {
                Ok(vec![(
                    self.member,
                    super::super::CandidateFrame::from_decoded(&self.page),
                )])
            }
            fn resident_bytes_estimate(&self) -> usize {
                1024
            }
        }
        struct ExpandView {
            l0_centers: Vec<Vec<f64>>,
            partitions: Vec<Arc<HierarchicalL1Partition>>,
            batches: HashMap<String, Arc<dyn super::super::ProtectedCandidateBatch>>,
            docs: Vec<VersionedDocument>,
            cand_reads: Arc<HashMap<String, AtomicUsize>>,
            rerank_reads: Arc<HashMap<String, AtomicUsize>>,
            partition_loads: Arc<Vec<AtomicUsize>>,
        }
        #[async_trait::async_trait]
        impl ProtectedCheckpointView for ExpandView {
            fn packed(&self) -> bool {
                true
            }
            fn page_count(&self) -> usize {
                self.partitions.len()
            }
            fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
                true
            }
            fn page_identity(&self, _: usize) -> super::super::CanonicalPageIdentity<'_> {
                unreachable!()
            }
            fn clusters(&self) -> Option<&[Cluster]> {
                None
            }
            fn hierarchical_l0_centers(&self) -> Option<&[Vec<f64>]> {
                Some(&self.l0_centers)
            }
            async fn load_hierarchical_l1_partition(
                &self,
                _: SnapshotReadRef<'_>,
                l0_idx: usize,
            ) -> Result<Arc<HierarchicalL1Partition>> {
                self.partition_loads[l0_idx].fetch_add(1, Ordering::SeqCst);
                Ok(Arc::clone(&self.partitions[l0_idx]))
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                Some(s3v_index::Encoding::Int8)
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<super::super::CentroidPageData> {
                unreachable!()
            }
            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &super::super::SharedDecodedCentroidPageBudget,
            ) -> Result<super::super::CentroidPageData> {
                unreachable!()
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &super::super::SharedCompactWorkspaceBudget,
            ) -> Result<super::super::CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                reference: &ObjectRef,
                workspace: &super::super::SharedCompactWorkspaceBudget,
            ) -> Result<super::super::CompactPageRecords> {
                self.rerank_reads[&reference.key].fetch_add(1, Ordering::SeqCst);
                let map: Records = self
                    .docs
                    .iter()
                    .filter(|d| d.document.key.starts_with(reference.key.as_str()))
                    .map(|d| (d.document.key.clone(), d.clone()))
                    .collect();
                let res = workspace.retain_page_records(
                    s3v_format::checkpoint::PackedRecordsStats {
                        record_count: map.len(),
                        header_bytes: 64,
                    },
                    map.len(),
                    super::super::CompactPageKind::Canonical,
                )?;
                Ok(super::super::CompactPageRecords::new(map, res))
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                reference: &ObjectRef,
                _: s3v_index::Encoding,
            ) -> Result<Arc<dyn super::super::ProtectedCandidateBatch>> {
                self.cand_reads[&reference.key].fetch_add(1, Ordering::SeqCst);
                Ok(Arc::clone(&self.batches[&reference.key]))
            }
        }

        let build_cluster = |cand_key: &str,
                             rerank_key: &str,
                             member: usize,
                             center: Vec<f64>,
                             docs: &[VersionedDocument]| {
            let payload = s3v_index::compact_candidates::encode(
                s3v_index::Encoding::Int8,
                &center,
                2,
                docs.iter().map(|d| (0u32, d)),
            )
            .unwrap();
            let page =
                s3v_index::compact_candidates::decode_owned(&payload, s3v_index::Encoding::Int8, 2)
                    .unwrap();
            let hints = s3v_index::centroid_blocks::summarize_hints(docs);
            let cluster = Cluster {
                center,
                pages: vec![ObjectRef {
                    key: cand_key.to_owned(),
                    bytes: 1,
                    sha256: String::new(),
                }],
                encoding: Some(s3v_index::Encoding::Int8),
                rerank_pages: vec![ObjectRef {
                    key: rerank_key.to_owned(),
                    bytes: 1,
                    sha256: String::new(),
                }],
                filter_terms: s3v_index::centroid_blocks::summarize(docs),
                filter_hints: Some(hints),
                colocated_rerank: false,
                columnar_rerank_meta: Vec::new(),
                posting_row_offsets: Vec::new(),
                rerank_range_descriptors: Vec::new(),
            };
            (
                cluster,
                Arc::new(TestBatch { member, page })
                    as Arc<dyn super::super::ProtectedCandidateBatch>,
            )
        };
        let mk_doc = |key: &str, seq: u64, x: f32| VersionedDocument {
            sequence: seq,
            document: Document {
                key: key.into(),
                vector: vec![x, 0.0],
                metadata: BTreeMap::from([("tag".into(), serde_json::json!(1))]),
                text: None,
            },
        };

        struct Case {
            name: &'static str,
            p0_docs: Vec<VersionedDocument>,
            p1_near_x: f32,
            p1_near_count: usize,
            include_p1_far: bool,
            include_ten_l0: bool,
            expected_hits: Vec<&'static str>,
            expected_c1_near_reads: usize,
            expected_c1_near_reranks: usize,
            expected_c1_far_reranks: usize,
            expected_p1_loads: usize,
            expected_p9_loads: usize,
            expected_c9_reads: usize,
        }

        let mk_doc_with_tag = |key: &str, seq: u64, x: f32, tag: i64| VersionedDocument {
            sequence: seq,
            document: Document {
                key: key.into(),
                vector: vec![x, 0.0],
                metadata: BTreeMap::from([("tag".into(), serde_json::json!(tag))]),
                text: None,
            },
        };

        let cases = [
            Case {
                name: "proven_saturated_global_prune_skips_extra_l0",
                p0_docs: vec![
                    mk_doc("rk0", 1, 0.80), // dist 0.64 > 0.25 cutoff
                    mk_doc("rk0", 2, 0.90), // dist 0.81 > 0.25 cutoff
                ],
                p1_near_x: 4.90, // realistic L0[1] point near [5.0, 0.0] (dist 24.01)
                p1_near_count: 1,
                include_p1_far: true,
                include_ten_l0: false,
                expected_hits: vec![],
                expected_c1_near_reads: 0,
                expected_c1_near_reranks: 0,
                expected_c1_far_reranks: 0,
                expected_p1_loads: 0,
                expected_p9_loads: 0,
                expected_c9_reads: 0,
            },
            Case {
                name: "proven_underfilled_expands_extra_l0_and_prunes_distant_l1",
                p0_docs: vec![
                    mk_doc("rk0", 1, 0.80), // only 1 proven < top_k=2 -> must expand L0[1]
                ],
                p1_near_x: 0.10, // dist 0.01 <= 0.25 cutoff
                p1_near_count: 1,
                include_p1_far: true,
                include_ten_l0: false,
                expected_hits: vec!["rk1-near-0"],
                expected_c1_near_reads: 1,
                expected_c1_near_reranks: 1,
                expected_c1_far_reranks: 0,
                expected_p1_loads: 1,
                expected_p9_loads: 0,
                expected_c9_reads: 0,
            },
            Case {
                name: "underfilled_l0_stops_after_l1_saturates_proven_above_cutoff",
                p0_docs: vec![
                    mk_doc_with_tag("rk0", 1, 0.10, 99), // non-matching tag -> 0 proven
                ],
                p1_near_x: 1.90, // dist 3.61 > 0.25 cutoff; L0[1] supplies 2 proven matches
                p1_near_count: 2,
                include_p1_far: true,
                include_ten_l0: true,
                expected_hits: vec![],
                expected_c1_near_reads: 1,
                expected_c1_near_reranks: 0,
                expected_c1_far_reranks: 0,
                expected_p1_loads: 1,
                expected_p9_loads: 0,
                expected_c9_reads: 0,
            },
            Case {
                name: "mixed_pruning_cross_batch_saturation_stops_before_second_extra_batch",
                p0_docs: vec![
                    mk_doc("rk0", 1, 0.80), // 1 proven > 0.25 cutoff -> initial globally_pruned
                ],
                p1_near_x: 0.10, // 1 proven <= 0.25 cutoff -> survives, extra globally_pruned=false
                p1_near_count: 1,
                include_p1_far: false,
                include_ten_l0: true,
                expected_hits: vec!["rk1-near-0"],
                expected_c1_near_reads: 1,
                expected_c1_near_reranks: 1,
                expected_c1_far_reranks: 0,
                expected_p1_loads: 1,
                expected_p9_loads: 0,
                expected_c9_reads: 0,
            },
        ];

        let store = NoopStore;
        let filter = s3v_filter::Filter::NumericEq {
            field: "tag".into(),
            value: serde_json::Number::from(1),
        };
        let req = crate::CentroidQuery {
            vector: &[0.0, 0.0],
            top_k: 2,
            probes: 1,
            filter: Some(&filter),
        };
        let budget = super::super::SharedWalBatchBudget::with_capacity(
            4 * 1024 * 1024,
            Arc::new(super::super::UnitObserver),
        )
        .unwrap();
        let cpu = Arc::new(Semaphore::new(2));
        let workspace = super::super::SharedCompactWorkspaceBudget::with_capacity(
            super::super::DEFAULT_COMPACT_WORKSPACE_BYTES,
            Arc::new(super::super::UnitObserver),
        )
        .unwrap();
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let manifest = ManifestRef {
            format_version: 1,
            generation: 1,
            indexed_through: 256,
            object: ObjectRef {
                key: "hier-sat-manifest".into(),
                sha256: "c".repeat(64),
                bytes: 64,
            },
        };
        let snap = Snapshot {
            wal_floor: 256,
            schema: schema.clone(),
            manifest: Some(manifest.clone()),
            wal: Vec::new(),
            cursor: 256,
            slot_cut: None,
        };

        for case in cases {
            let p1_near: Vec<VersionedDocument> = (0..case.p1_near_count)
                .map(|i| mk_doc("rk1-near", 10 + i as u64, case.p1_near_x + 0.10 * i as f32))
                .collect();
            let p1_far = vec![mk_doc("rk1-far", 15, 2.00)]; // dist 4.00 > 0.25 cutoff
            // Ensure unique document keys inside each rerank page prefix.
            let mut p0_unique = case.p0_docs;
            for (i, d) in p0_unique.iter_mut().enumerate() {
                d.document.key = format!("rk0-{i}");
            }
            let mut p1_near_unique = p1_near;
            for (i, d) in p1_near_unique.iter_mut().enumerate() {
                d.document.key = format!("rk1-near-{i}");
            }
            let mut p1_far_unique = p1_far;
            p1_far_unique[0].document.key = "rk1-far-0".into();

            let l1_center = if case.include_ten_l0 {
                vec![2.0, 0.0]
            } else {
                vec![5.0, 0.0]
            };
            let (c0, b0) = build_cluster("c0", "rk0", 0, vec![0.0, 0.0], &p0_unique);
            let (c1n, b1n) =
                build_cluster("c1-near", "rk1-near", 0, l1_center.clone(), &p1_near_unique);
            let (c1f, b1f) = build_cluster(
                "c1-far",
                "rk1-far",
                1,
                vec![l1_center[0] + 0.1, 0.0],
                &p1_far_unique,
            );

            let p0 = Arc::new(HierarchicalL1Partition::new(
                0,
                vec![c0],
                Some(s3v_index::Encoding::Int8),
                false,
            ));
            let p1_clusters = if case.include_p1_far {
                vec![c1n, c1f]
            } else {
                vec![c1n]
            };
            let p1 = Arc::new(HierarchicalL1Partition::new(
                1,
                p1_clusters,
                Some(s3v_index::Encoding::Int8),
                false,
            ));
            let mut l0_centers = vec![vec![0.0, 0.0], l1_center];
            let mut partitions = vec![p0, p1];
            let mut docs = p0_unique;
            docs.extend(p1_near_unique);
            let mut batches = HashMap::from([("c0".into(), b0), ("c1-near".into(), b1n)]);
            let mut cand_map = HashMap::from([
                ("c0".into(), AtomicUsize::new(0)),
                ("c1-near".into(), AtomicUsize::new(0)),
            ]);
            let mut rerank_map = HashMap::from([
                ("rk0".into(), AtomicUsize::new(0)),
                ("rk1-near".into(), AtomicUsize::new(0)),
                ("rk1-far".into(), AtomicUsize::new(0)),
            ]);
            if case.include_p1_far {
                docs.extend(p1_far_unique);
                batches.insert("c1-far".into(), b1f);
                cand_map.insert("c1-far".into(), AtomicUsize::new(0));
            }
            if case.include_ten_l0 {
                // First extra batch loads L0[1..9] (L1_PARTITION_FETCH_WIDTH == 8), leaving L0[9]
                // as the first partition of the second extra batch.
                for idx in 2..9 {
                    let x = 3.0 + (idx - 2) as f64 * 0.1;
                    partitions.push(Arc::new(HierarchicalL1Partition::new(
                        idx,
                        Vec::new(),
                        Some(s3v_index::Encoding::Int8),
                        false,
                    )));
                    l0_centers.push(vec![x, 0.0]);
                }
                let mut p9_docs = vec![mk_doc("rk9", 20, 9.90)];
                p9_docs[0].document.key = "rk9-0".into();
                let (c9, b9) = build_cluster("c9", "rk9", 0, vec![10.0, 0.0], &p9_docs);
                partitions.push(Arc::new(HierarchicalL1Partition::new(
                    9,
                    vec![c9],
                    Some(s3v_index::Encoding::Int8),
                    false,
                )));
                l0_centers.push(vec![10.0, 0.0]);
                docs.extend(p9_docs);
                batches.insert("c9".into(), b9);
                cand_map.insert("c9".into(), AtomicUsize::new(0));
                rerank_map.insert("rk9".into(), AtomicUsize::new(0));
            }
            let partition_loads = Arc::new(
                (0..partitions.len())
                    .map(|_| AtomicUsize::new(0))
                    .collect::<Vec<_>>(),
            );
            let cand_reads = Arc::new(cand_map);
            let rerank_reads = Arc::new(rerank_map);
            let view: super::super::ProtectedView = Arc::new(ExpandView {
                l0_centers,
                partitions,
                batches,
                docs,
                cand_reads: Arc::clone(&cand_reads),
                rerank_reads: Arc::clone(&rerank_reads),
                partition_loads: Arc::clone(&partition_loads),
            });
            let id = IndexId {
                tenant: "t".into(),
                index: format!("idx-{}", case.name),
            };
            let key =
                super::super::CheckpointKey::new(id.clone(), schema.clone(), manifest.clone());
            let cache = SnapshotCache::new(
                8 * 1024 * 1024,
                Arc::new(EmptyFactory),
                Arc::new(super::super::UnitObserver),
            );
            cache.centroid_directories.remember(key, view, 1024);

            // Sibling establishes proven cutoff at 0.25 (budget=1).
            let coord = Arc::new(
                compact_search::GlobalRerankCoordinator::new_filtered_with_cutoff(2, 1, None),
            );
            let ((hits, _), _) = tokio::join!(
                compact_search::with_global_rerank_shard(coord.clone(), 0, async {
                    with_hierarchical_l0_probes(1, async {
                        search_hierarchical_snapshot(
                            &store,
                            &id,
                            &snap,
                            &cache,
                            &budget,
                            Arc::clone(&cpu),
                            &workspace,
                            None,
                            req,
                            1,
                            None,
                        )
                        .await
                        .unwrap()
                        .expect("hierarchical search result")
                    })
                    .await
                }),
                compact_search::with_global_rerank_shard(coord.clone(), 1, async {
                    coord
                        .submit_and_wait(
                            1,
                            s3v_index::Encoding::Int8,
                            vec![compact_search::GlobalRerankCandidate {
                                distance: 0.25,
                                sequence: 99,
                                local_idx: 0,
                                proven_match: true,
                            }],
                        )
                        .await
                }),
            );
            assert_eq!(
                hits.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
                case.expected_hits,
                "case '{}'",
                case.name
            );
            assert_eq!(
                cand_reads["c1-near"].load(Ordering::SeqCst),
                case.expected_c1_near_reads,
                "case '{}'",
                case.name
            );
            assert_eq!(
                rerank_reads["rk1-near"].load(Ordering::SeqCst),
                case.expected_c1_near_reranks,
                "case '{}'",
                case.name
            );
            assert_eq!(
                rerank_reads["rk1-far"].load(Ordering::SeqCst),
                case.expected_c1_far_reranks,
                "case '{}'",
                case.name
            );
            assert_eq!(
                partition_loads[1].load(Ordering::SeqCst),
                case.expected_p1_loads,
                "case '{}' p1 loads",
                case.name
            );
            if case.include_ten_l0 {
                assert_eq!(
                    partition_loads[9].load(Ordering::SeqCst),
                    case.expected_p9_loads,
                    "case '{}' p9 loads",
                    case.name
                );
                assert_eq!(
                    cand_reads["c9"].load(Ordering::SeqCst),
                    case.expected_c9_reads,
                    "case '{}' c9 reads",
                    case.name
                );
            }
        }
    }
}

#[cfg(test)]
mod persistent_posting_filter_hierarchical_tests {
    use super::*;
    use crate::snapshot::{
        CanonicalPageIdentity, CentroidPageData, CompactPageRecords, ProtectedCandidateBatch,
        ProtectedCheckpointFactory, ProtectedView, SharedCompactWorkspaceBudget,
        SharedDecodedCentroidPageBudget, SharedWalBatchBudget, SnapshotRead, SnapshotReadRef,
        TextArchiveData, UnitObserver,
    };
    use bytes::Bytes;
    use s3v_format::{
        FilterCardinality, PostingFilterClusterInput, PostingFilterEncodeOptions,
        PostingFilterIndex, PostingFilterRef, decode_posting_filter_index,
        encode_posting_filter_index,
    };
    use s3v_index::{
        Encoding,
        centroid_blocks::{Cluster, ClusterFieldHint, ClusterFilterHints},
        compact_candidates,
    };
    use s3v_proto::{
        Document, FORMAT_VERSION, IndexId, IndexSchema, ManifestRef, Metric, ObjectRef, Snapshot,
        VersionedDocument,
    };
    use std::{
        collections::{BTreeMap, BTreeSet},
        sync::atomic::{AtomicUsize, Ordering},
    };

    struct HierNoopStore;

    #[async_trait::async_trait]
    impl SnapshotRead for HierNoopStore {
        async fn get(&self, _: &ObjectRef) -> Result<Bytes> {
            unreachable!()
        }
    }

    struct HierEmptyFactory;

    #[async_trait::async_trait]
    impl ProtectedCheckpointFactory for HierEmptyFactory {
        async fn original(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<(Records, Option<TextArchiveData>)> {
            unreachable!()
        }
        async fn records(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<(Records, u64)> {
            unreachable!()
        }
        async fn keys(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
            _: &BTreeSet<&str>,
        ) -> Result<Records> {
            unreachable!()
        }
        async fn page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
            _: &str,
            _: usize,
            _: &BTreeSet<&str>,
        ) -> Result<Records> {
            unreachable!()
        }
        async fn open_view(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<ProtectedView> {
            unreachable!()
        }
    }

    struct HierOwnedBatch {
        page: compact_candidates::OwnedPage,
    }

    impl ProtectedCandidateBatch for HierOwnedBatch {
        fn frames(
            &self,
            single_member: usize,
        ) -> Result<Vec<(usize, super::super::CandidateFrame<'_>)>> {
            Ok(vec![(
                single_member,
                super::super::CandidateFrame::from_decoded(&self.page),
            )])
        }
    }

    struct HierPostingFilterView {
        l0_centers: Vec<Vec<f64>>,
        partitions: BTreeMap<usize, Arc<HierarchicalL1Partition>>,
        posting_filters: BTreeMap<usize, Arc<PostingFilterIndex>>,
        batches: BTreeMap<String, Arc<dyn ProtectedCandidateBatch>>,
        rerank_pages: BTreeMap<String, Vec<VersionedDocument>>,
        posting_filter_loads: Arc<AtomicUsize>,
        candidate_reads: Arc<AtomicUsize>,
        has_delta_overlay: bool,
    }

    #[async_trait::async_trait]
    impl ProtectedCheckpointView for HierPostingFilterView {
        fn packed(&self) -> bool {
            false
        }
        fn page_count(&self) -> usize {
            1
        }
        fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
            true
        }
        fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
            unreachable!()
        }
        fn clusters(&self) -> Option<&[Cluster]> {
            None
        }
        fn hierarchical_l0_centers(&self) -> Option<&[Vec<f64>]> {
            Some(&self.l0_centers)
        }
        fn hierarchical_l0_count(&self) -> usize {
            self.l0_centers.len()
        }
        fn has_delta_overlay(&self) -> bool {
            self.has_delta_overlay
        }
        async fn load_hierarchical_l1_partition(
            &self,
            _: SnapshotReadRef<'_>,
            l0: usize,
        ) -> Result<Arc<HierarchicalL1Partition>> {
            Ok(Arc::clone(&self.partitions[&l0]))
        }
        async fn load_posting_filters(
            &self,
            _: SnapshotReadRef<'_>,
            partition: &HierarchicalL1Partition,
        ) -> Result<Option<Arc<PostingFilterIndex>>> {
            self.posting_filter_loads.fetch_add(1, Ordering::SeqCst);
            Ok(self.posting_filters.get(&partition.l0).cloned())
        }
        fn compact_encoding(&self) -> Option<Encoding> {
            Some(Encoding::Int8)
        }
        async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
            unreachable!()
        }
        async fn read_centroid_page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
        ) -> Result<CentroidPageData> {
            unreachable!()
        }
        async fn read_centroid_page_with_budget(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: &SharedDecodedCentroidPageBudget,
        ) -> Result<CentroidPageData> {
            unreachable!()
        }
        async fn read_rerank_page(
            &self,
            _: SnapshotReadRef<'_>,
            reference: &ObjectRef,
        ) -> Result<Vec<VersionedDocument>> {
            Ok(self
                .rerank_pages
                .get(&reference.key)
                .cloned()
                .unwrap_or_default())
        }
        async fn read_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _: usize,
            _: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            unreachable!()
        }
        async fn read_rerank_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            reference: &ObjectRef,
            workspace: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            let docs = self
                .rerank_pages
                .get(&reference.key)
                .cloned()
                .unwrap_or_default();
            let records: Records = docs
                .into_iter()
                .map(|doc| (doc.document.key.clone(), doc))
                .collect();
            let reservation = workspace.retain_page_records(
                s3v_format::checkpoint::PackedRecordsStats {
                    record_count: records.len(),
                    header_bytes: 64,
                },
                2,
                compact_workspace::CompactPageKind::LocalRerank,
            )?;
            Ok(CompactPageRecords::new(records, reservation))
        }
        async fn read_candidate_batch(
            &self,
            _: SnapshotReadRef<'_>,
            reference: &ObjectRef,
            _: Encoding,
        ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
            self.candidate_reads.fetch_add(1, Ordering::SeqCst);
            Ok(Arc::clone(&self.batches[&reference.key]))
        }
    }

    fn make_hinted_test_cluster(
        row_count: u64,
        present_count: u64,
        all_match_gte0: bool,
    ) -> Cluster {
        let filter_hints = Some(ClusterFilterHints {
            row_count,
            fields: BTreeMap::from([(
                "tag".into(),
                ClusterFieldHint {
                    present_count,
                    numeric_count: if all_match_gte0 { present_count } else { 0 },
                    min_number: all_match_gte0.then(|| serde_json::Number::from(0)),
                    max_number: all_match_gte0.then(|| serde_json::Number::from(10)),
                },
            )]),
            fields_truncated: false,
        });
        Cluster {
            center: vec![0.0, 0.0],
            pages: Vec::new(),
            encoding: Some(Encoding::Int8),
            rerank_pages: Vec::new(),
            filter_terms: None,
            filter_hints,
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
            rerank_range_descriptors: Vec::new(),
        }
    }

    #[test]
    fn selectivity_aware_rerank_limit_cardinality_table() {
        let eq_filter = s3v_filter::Filter::Eq {
            field: "tag".into(),
            value: serde_json::json!("needle"),
        };
        let gte_filter = s3v_filter::Filter::Gte {
            field: "tag".into(),
            value: serde_json::Number::from(0),
        };
        let cluster_coarse = make_hinted_test_cluster(1000, 1000, false);
        let cluster_no_hints = Cluster {
            filter_hints: None,
            ..cluster_coarse.clone()
        };

        struct Case<'a> {
            name: &'a str,
            clusters: Vec<&'a Cluster>,
            cards: Vec<Option<FilterCardinality>>,
            filter: &'a s3v_filter::Filter,
            probes: usize,
            top_k: usize,
            default_rerank: usize,
            explicit_rerank: Option<usize>,
            max_candidates: usize,
            all_initial_proven: bool,
            expected: usize,
        }

        let cases = [
            Case {
                name: "exact_1pct_mask_avoids_inverse_selectivity_inflation",
                clusters: vec![&cluster_coarse],
                cards: vec![Some(FilterCardinality {
                    total_rows: 1000,
                    proven_rows: 10,
                    possible_rows: 10,
                })],
                filter: &eq_filter,
                probes: 1,
                top_k: 10,
                default_rerank: 128,
                explicit_rerank: None,
                max_candidates: 4096,
                all_initial_proven: false,
                expected: 128,
            },
            Case {
                name: "exact_mask_preserves_explicit_override_and_top_k_floor",
                clusters: vec![&cluster_coarse],
                cards: vec![Some(FilterCardinality {
                    total_rows: 1000,
                    proven_rows: 5,
                    possible_rows: 5,
                })],
                filter: &eq_filter,
                probes: 1,
                top_k: 20,
                default_rerank: 128,
                explicit_rerank: Some(12),
                max_candidates: 4096,
                all_initial_proven: false,
                expected: 20,
            },
            Case {
                name: "all_proven_persistent_without_hints_avoids_floor_inflation",
                clusters: vec![&cluster_no_hints],
                cards: vec![Some(FilterCardinality {
                    total_rows: 1000,
                    proven_rows: 1000,
                    possible_rows: 1000,
                })],
                filter: &gte_filter,
                probes: 1,
                top_k: 10,
                default_rerank: 16,
                explicit_rerank: None,
                max_candidates: 4096,
                all_initial_proven: true,
                expected: 16,
            },
            Case {
                name: "partial_cardinality_uses_tighter_possible_rows_than_coarse_hints",
                clusters: vec![&cluster_coarse],
                cards: vec![Some(FilterCardinality {
                    total_rows: 1000,
                    proven_rows: 20,
                    possible_rows: 100,
                })],
                filter: &eq_filter,
                probes: 1,
                top_k: 10,
                default_rerank: 16,
                explicit_rerank: None,
                max_candidates: 4096,
                all_initial_proven: false,
                // inv_sel = ceil(1000 / 100) = 10 -> top_k * 10 * 2 = 200 (vs 40 with coarse hints).
                expected: 200,
            },
            Case {
                name: "unresolved_without_persistent_keeps_conservative_expansion",
                clusters: vec![&cluster_coarse],
                cards: vec![None],
                filter: &eq_filter,
                probes: 1,
                top_k: 10,
                default_rerank: 16,
                explicit_rerank: None,
                max_candidates: 4096,
                all_initial_proven: false,
                expected: 40,
            },
        ];

        for case in cases {
            let actual = selectivity_aware_rerank_limit_with_cardinalities(
                &case.clusters,
                &case.cards,
                case.filter,
                case.probes,
                case.top_k,
                case.default_rerank,
                case.explicit_rerank,
                false,
                case.max_candidates,
                case.all_initial_proven,
            );
            assert_eq!(actual, case.expected, "case {}", case.name);
        }
    }

    #[tokio::test]
    async fn hierarchical_search_persistent_posting_filters_hydration_policy_and_cold_parity() {
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let id = IndexId {
            tenant: "t-hier-pf".into(),
            index: "idx-hier-pf".into(),
        };
        let manifest = ManifestRef {
            generation: 1,
            format_version: FORMAT_VERSION,
            object: ObjectRef {
                key: "checkpoints/hier-pf/manifest".into(),
                bytes: 256,
                sha256: "d".repeat(64),
            },
            indexed_through: 100,
        };
        let snap = Snapshot {
            schema: schema.clone(),
            cursor: 100,
            wal_floor: 100,
            manifest: Some(manifest.clone()),
            slot_cut: None,
            wal: Vec::new(),
        };
        let key = CheckpointKey {
            index: id.clone(),
            schema: schema.clone(),
            manifest,
        };

        // Partition 0 has two clusters:
        // - cluster 0 (closer to query): ALL rows have tag="miss", shard=1
        // - cluster 1: 4 rows with tag="hit" and 4 rows with tag="miss", shard=2
        let mut c0_docs = Vec::new();
        let mut c1_docs = Vec::new();
        for i in 0..8usize {
            let mut m0 = BTreeMap::new();
            m0.insert("tag".into(), serde_json::json!("miss"));
            m0.insert("shard".into(), serde_json::json!(1_i64));
            c0_docs.push(VersionedDocument {
                sequence: (i + 1) as u64,
                document: Document {
                    key: format!("c0-{i:02}"),
                    vector: vec![0.01 * (i as f32 + 1.0), 0.0],
                    metadata: m0,
                    text: None,
                },
            });

            let tag1 = if i % 2 == 0 { "hit" } else { "miss" };
            let mut m1 = BTreeMap::new();
            m1.insert("tag".into(), serde_json::json!(tag1));
            m1.insert("shard".into(), serde_json::json!(2_i64));
            c1_docs.push(VersionedDocument {
                sequence: (i + 20) as u64,
                document: Document {
                    key: format!("c1-{i:02}"),
                    vector: vec![1.0 + 0.05 * (i as f32), 0.0],
                    metadata: m1,
                    text: None,
                },
            });
        }

        let digest = [0x77u8; 32];
        let encoded_pf = encode_posting_filter_index(
            0,
            100,
            digest,
            &[
                PostingFilterClusterInput {
                    rows: &c0_docs,
                    posting_row_offsets: &[0],
                },
                PostingFilterClusterInput {
                    rows: &c1_docs,
                    posting_row_offsets: &[0],
                },
            ],
            PostingFilterEncodeOptions::default(),
        )
        .unwrap()
        .unwrap();
        let pf_index =
            Arc::new(decode_posting_filter_index(encoded_pf.clone(), 0, 100, digest).unwrap());
        let pf_ref = PostingFilterRef {
            object: ObjectRef {
                key: "checkpoints/hier-pf/l1-filters/0".into(),
                bytes: encoded_pf.len() as u64,
                sha256: "e".repeat(64),
            },
            plaintext_bytes: encoded_pf.len() as u32,
            row_count: 16,
            layout_sha256: digest,
        };

        let mut batches: BTreeMap<String, Arc<dyn ProtectedCandidateBatch>> = BTreeMap::new();
        let mut rerank_pages: BTreeMap<String, Vec<VersionedDocument>> = BTreeMap::new();
        let mut clusters = Vec::new();
        for (c_idx, (center, docs)) in [(vec![0.0, 0.0], &c0_docs), (vec![1.0, 0.0], &c1_docs)]
            .into_iter()
            .enumerate()
        {
            let payload = compact_candidates::encode(
                Encoding::Int8,
                &center,
                2,
                docs.iter().map(|d| (0u32, d)),
            )
            .unwrap();
            let owned = compact_candidates::decode_owned(&payload, Encoding::Int8, 2).unwrap();
            let cand_key = format!("cand-c{c_idx}");
            let rerank_key = format!("rerank-c{c_idx}");
            batches.insert(cand_key.clone(), Arc::new(HierOwnedBatch { page: owned }));
            rerank_pages.insert(rerank_key.clone(), docs.clone());
            // Attach hints for shard >= 0 so broad shard filter is resolved by ClusterFilterHints
            // while tag == "hit" requires PostingFilterIndex.
            let hints = ClusterFilterHints {
                row_count: docs.len() as u64,
                fields: BTreeMap::from([
                    (
                        "shard".into(),
                        ClusterFieldHint {
                            present_count: docs.len() as u64,
                            numeric_count: docs.len() as u64,
                            min_number: Some(serde_json::Number::from(1)),
                            max_number: Some(serde_json::Number::from(2)),
                        },
                    ),
                    (
                        "tag".into(),
                        ClusterFieldHint {
                            present_count: docs.len() as u64,
                            numeric_count: 0,
                            min_number: None,
                            max_number: None,
                        },
                    ),
                ]),
                fields_truncated: false,
            };
            clusters.push(Cluster {
                center,
                pages: vec![ObjectRef {
                    key: cand_key,
                    bytes: payload.len() as u64,
                    sha256: String::new(),
                }],
                encoding: Some(Encoding::Int8),
                rerank_pages: vec![ObjectRef {
                    key: rerank_key,
                    bytes: 256,
                    sha256: String::new(),
                }],
                filter_terms: None,
                filter_hints: Some(hints),
                colocated_rerank: false,
                columnar_rerank_meta: Vec::new(),
                posting_row_offsets: vec![0],
                rerank_range_descriptors: Vec::new(),
            });
        }

        let partition = Arc::new(
            HierarchicalL1Partition::new(0, clusters, Some(Encoding::Int8), true)
                .with_posting_filters(Some(pf_ref)),
        );
        let pf_loads = Arc::new(AtomicUsize::new(0));
        let candidate_reads = Arc::new(AtomicUsize::new(0));
        let view: ProtectedView = Arc::new(HierPostingFilterView {
            l0_centers: vec![vec![0.0, 0.0]],
            partitions: BTreeMap::from([(0, partition)]),
            posting_filters: BTreeMap::from([(0, pf_index)]),
            batches,
            rerank_pages,
            posting_filter_loads: Arc::clone(&pf_loads),
            candidate_reads: Arc::clone(&candidate_reads),
            has_delta_overlay: false,
        });

        let cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(HierEmptyFactory),
            Arc::new(UnitObserver),
        );
        cache.centroid_directories.remember(key, view, 1024);

        let budget = SharedWalBatchBudget::new(Arc::new(UnitObserver));
        let workspace =
            SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let cpu = Arc::new(Semaphore::new(2));
        let qvec = [0.0_f32, 0.0];

        // 1. Unfiltered query MUST NOT hydrate PostingFilterIndex.
        let (unfiltered_hits, _) = search_hierarchical_snapshot(
            &HierNoopStore,
            &id,
            &snap,
            &cache,
            &budget,
            Arc::clone(&cpu),
            &workspace,
            None,
            CentroidQuery {
                vector: &qvec,
                top_k: 2,
                probes: 1,
                filter: None,
            },
            1,
            None,
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(unfiltered_hits.len(), 2);
        assert_eq!(pf_loads.load(Ordering::SeqCst), 0);

        // 2. Broad filter already proven by ClusterFilterHints MUST NOT hydrate PostingFilterIndex.
        let broad_filter = s3v_filter::Filter::Gte {
            field: "shard".into(),
            value: serde_json::Number::from(0),
        };
        let (broad_hits, _) = search_hierarchical_snapshot(
            &HierNoopStore,
            &id,
            &snap,
            &cache,
            &budget,
            Arc::clone(&cpu),
            &workspace,
            None,
            CentroidQuery {
                vector: &qvec,
                top_k: 2,
                probes: 1,
                filter: Some(&broad_filter),
            },
            1,
            None,
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(broad_hits.len(), 2);
        assert_eq!(pf_loads.load(Ordering::SeqCst), 0);

        // 3. Selective filter hydrates PostingFilterIndex once, skips all-rejected cluster 0
        //    (so only 1 candidate batch is read even with probes=1!), and matches exhaustive search.
        candidate_reads.store(0, Ordering::SeqCst);
        let selective_filter = s3v_filter::Filter::Eq {
            field: "tag".into(),
            value: serde_json::json!("hit"),
        };
        let (sel_hits, _) = search_hierarchical_snapshot(
            &HierNoopStore,
            &id,
            &snap,
            &cache,
            &budget,
            Arc::clone(&cpu),
            &workspace,
            None,
            CentroidQuery {
                vector: &qvec,
                top_k: 3,
                probes: 1,
                filter: Some(&selective_filter),
            },
            1,
            None,
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(pf_loads.load(Ordering::SeqCst), 1);
        assert_eq!(
            candidate_reads.load(Ordering::SeqCst),
            1,
            "all-rejected cluster 0 must be skipped without fetching its candidate batch"
        );
        let all_records: Records = c0_docs
            .iter()
            .chain(c1_docs.iter())
            .map(|d| (d.document.key.clone(), d.clone()))
            .collect();
        let expected =
            crate::exact_search(&schema, &all_records, &qvec, 3, Some(&selective_filter)).unwrap();
        assert_eq!(
            sel_hits.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
            expected.iter().map(|h| h.key.as_str()).collect::<Vec<_>>()
        );

        // 4. Repeat selective query hits cached PostingFilterIndex (still 1 load total).
        let (sel_hits_2, _) = search_hierarchical_snapshot(
            &HierNoopStore,
            &id,
            &snap,
            &cache,
            &budget,
            cpu,
            &workspace,
            None,
            CentroidQuery {
                vector: &qvec,
                top_k: 3,
                probes: 1,
                filter: Some(&selective_filter),
            },
            1,
            None,
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(pf_loads.load(Ordering::SeqCst), 1);
        assert_eq!(
            sel_hits_2
                .iter()
                .map(|h| h.key.as_str())
                .collect::<Vec<_>>(),
            expected.iter().map(|h| h.key.as_str()).collect::<Vec<_>>()
        );
    }

    #[tokio::test]
    async fn extra_l0_rerank_sizing_table() {
        struct Case {
            name: &'static str,
            proven_numeric: bool,
            attach_exact_pf: bool,
            bury_hits_beyond_default: bool,
            expected_hits: Vec<&'static str>,
            expected_max_reranked: usize,
            expected_min_reranked: usize,
        }

        let cases = [
            Case {
                name: "proven_extra_l0_uses_default_budget",
                proven_numeric: true,
                attach_exact_pf: false,
                bury_hits_beyond_default: false,
                expected_hits: vec!["c1-00", "c1-01"],
                expected_max_reranked: 16,
                expected_min_reranked: 2,
            },
            Case {
                name: "exact_posting_filter_extra_l0_uses_default_budget",
                proven_numeric: false,
                attach_exact_pf: true,
                bury_hits_beyond_default: false,
                expected_hits: vec!["c1-00", "c1-01"],
                expected_max_reranked: 16,
                expected_min_reranked: 2,
            },
            Case {
                name: "unproven_partial_extra_l0_uses_expanded_rerank",
                proven_numeric: false,
                attach_exact_pf: false,
                bury_hits_beyond_default: true,
                expected_hits: vec!["c1-62", "c1-63"],
                expected_max_reranked: 64,
                expected_min_reranked: 64,
            },
        ];

        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let manifest = ManifestRef {
            format_version: 1,
            generation: 1,
            indexed_through: 256,
            object: ObjectRef {
                key: "hier-extra-rerank-manifest".into(),
                sha256: "f".repeat(64),
                bytes: 64,
            },
        };
        let snapshot = Snapshot {
            wal_floor: 256,
            schema: schema.clone(),
            manifest: Some(manifest.clone()),
            wal: Vec::new(),
            cursor: 256,
            slot_cut: None,
        };
        let wal_budget =
            SharedWalBatchBudget::with_capacity(4 * 1024 * 1024, Arc::new(UnitObserver)).unwrap();
        let ws = SharedCompactWorkspaceBudget::with_capacity(
            super::super::DEFAULT_COMPACT_WORKSPACE_BYTES,
            Arc::new(UnitObserver),
        )
        .unwrap();
        let cpu = Arc::new(Semaphore::new(2));
        let store = HierNoopStore;
        let qvec = [0.0_f32, 0.0];

        for case in cases {
            let filter = if case.proven_numeric {
                s3v_filter::Filter::NumericEq {
                    field: "tag".into(),
                    value: serde_json::Number::from(1),
                }
            } else {
                s3v_filter::Filter::Eq {
                    field: "tag".into(),
                    value: serde_json::json!("hit"),
                }
            };
            let p0_docs = vec![VersionedDocument {
                sequence: 1,
                document: Document {
                    key: "c0-00".into(),
                    vector: vec![0.01, 0.0],
                    metadata: BTreeMap::from([(
                        "tag".into(),
                        if case.proven_numeric {
                            serde_json::json!(999)
                        } else {
                            serde_json::json!("other")
                        },
                    )]),
                    text: None,
                },
            }];
            let p1_docs: Vec<VersionedDocument> = (0..64)
                .map(|i| {
                    let tag = if case.proven_numeric {
                        serde_json::json!(1)
                    } else if case.bury_hits_beyond_default {
                        serde_json::json!(if i >= 62 { "hit" } else { "miss" })
                    } else {
                        serde_json::json!(if i < 48 { "hit" } else { "miss" })
                    };
                    VersionedDocument {
                        sequence: 10 + i as u64,
                        document: Document {
                            key: format!("c1-{i:02}"),
                            vector: vec![0.01 * (i + 1) as f32, 0.0],
                            metadata: BTreeMap::from([("tag".into(), tag)]),
                            text: None,
                        },
                    }
                })
                .collect();

            let build_entry = |cand_key: &str,
                               rerank_key: &str,
                               center: Vec<f64>,
                               docs: &[VersionedDocument]| {
                let payload = compact_candidates::encode(
                    Encoding::Int8,
                    &center,
                    2,
                    docs.iter().map(|d| (0u32, d)),
                )
                .unwrap();
                let owned = compact_candidates::decode_owned(&payload, Encoding::Int8, 2).unwrap();
                let cluster = Cluster {
                    center,
                    pages: vec![ObjectRef {
                        key: cand_key.to_owned(),
                        bytes: payload.len() as u64,
                        sha256: "a".repeat(64),
                    }],
                    encoding: Some(Encoding::Int8),
                    rerank_pages: vec![ObjectRef {
                        key: rerank_key.to_owned(),
                        bytes: 64,
                        sha256: "b".repeat(64),
                    }],
                    filter_terms: s3v_index::centroid_blocks::summarize(docs),
                    filter_hints: Some(s3v_index::centroid_blocks::summarize_hints(docs)),
                    colocated_rerank: false,
                    columnar_rerank_meta: Vec::new(),
                    posting_row_offsets: Vec::new(),
                    rerank_range_descriptors: Vec::new(),
                };
                (
                    cluster,
                    Arc::new(HierOwnedBatch { page: owned }) as Arc<dyn ProtectedCandidateBatch>,
                )
            };

            let (c0, b0) = build_entry("cand-c0", "rerank-c0", vec![0.0, 0.0], &p0_docs);
            let (c1, b1) = build_entry("cand-c1", "rerank-c1", vec![1.0, 0.0], &p1_docs);

            let mut posting_filters = BTreeMap::new();
            let pf_ref = if case.attach_exact_pf {
                let digest = [0x88u8; 32];
                let encoded_pf = encode_posting_filter_index(
                    1,
                    100,
                    digest,
                    &[PostingFilterClusterInput {
                        rows: &p1_docs,
                        posting_row_offsets: &[0],
                    }],
                    PostingFilterEncodeOptions::default(),
                )
                .unwrap()
                .unwrap();
                let pf_index = Arc::new(
                    decode_posting_filter_index(encoded_pf.clone(), 1, 100, digest).unwrap(),
                );
                posting_filters.insert(1usize, pf_index);
                Some(PostingFilterRef {
                    object: ObjectRef {
                        key: "checkpoints/hier-extra/l1-filters/1".into(),
                        bytes: encoded_pf.len() as u64,
                        sha256: "d".repeat(64),
                    },
                    plaintext_bytes: encoded_pf.len() as u32,
                    row_count: p1_docs.len() as u32,
                    layout_sha256: digest,
                })
            } else {
                None
            };

            let p0 = Arc::new(HierarchicalL1Partition::new(
                0,
                vec![c0],
                Some(Encoding::Int8),
                false,
            ));
            let p1 = Arc::new(
                HierarchicalL1Partition::new(1, vec![c1], Some(Encoding::Int8), false)
                    .with_posting_filters(pf_ref),
            );
            let view: ProtectedView = Arc::new(HierPostingFilterView {
                l0_centers: vec![vec![0.0, 0.0], vec![1.0, 0.0]],
                partitions: BTreeMap::from([(0, p0), (1, p1)]),
                posting_filters,
                batches: BTreeMap::from([("cand-c0".into(), b0), ("cand-c1".into(), b1)]),
                rerank_pages: BTreeMap::from([
                    ("rerank-c0".into(), p0_docs),
                    ("rerank-c1".into(), p1_docs),
                ]),
                posting_filter_loads: Arc::new(AtomicUsize::new(0)),
                candidate_reads: Arc::new(AtomicUsize::new(0)),
                has_delta_overlay: false,
            });
            let id = IndexId {
                tenant: "t".into(),
                index: format!("idx-{}", case.name),
            };
            let key = CheckpointKey::new(id.clone(), schema.clone(), manifest.clone());
            let cache = SnapshotCache::new(
                8 * 1024 * 1024,
                Arc::new(HierEmptyFactory),
                Arc::new(UnitObserver),
            );
            cache.centroid_directories.remember(key, view, 1024);

            let collector = Arc::new(crate::snapshot::QueryExplainCollector::new());
            let (hits, _) = crate::snapshot::explain::scope(
                Arc::clone(&collector),
                with_hierarchical_l0_probes(1, async {
                    search_hierarchical_snapshot(
                        &store,
                        &id,
                        &snapshot,
                        &cache,
                        &wal_budget,
                        Arc::clone(&cpu),
                        &ws,
                        Some(16),
                        CentroidQuery {
                            vector: &qvec,
                            top_k: 2,
                            probes: 1,
                            filter: Some(&filter),
                        },
                        1,
                        None,
                    )
                    .await
                    .unwrap()
                    .expect("hierarchical search result")
                }),
            )
            .await;
            let reranked = collector.finish().observed.reranked_rows as usize;
            assert_eq!(
                hits.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
                case.expected_hits,
                "case '{}'",
                case.name
            );
            assert!(
                reranked >= case.expected_min_reranked && reranked <= case.expected_max_reranked,
                "case '{}': expected reranked in {}..={}, got {}",
                case.name,
                case.expected_min_reranked,
                case.expected_max_reranked,
                reranked
            );
        }
    }

    #[tokio::test]
    async fn unfiltered_preserves_configured_and_override_rerank_limit() {
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let manifest = ManifestRef {
            format_version: 1,
            generation: 1,
            indexed_through: 256,
            object: ObjectRef {
                key: "hier-unfilt-rerank-manifest".into(),
                sha256: "1".repeat(64),
                bytes: 64,
            },
        };
        let snapshot = Snapshot {
            wal_floor: 256,
            schema: schema.clone(),
            manifest: Some(manifest.clone()),
            wal: Vec::new(),
            cursor: 256,
            slot_cut: None,
        };
        let docs: Vec<VersionedDocument> = (0..64)
            .map(|i| VersionedDocument {
                sequence: 10 + i as u64,
                document: Document {
                    key: format!("c0-{i:02}"),
                    vector: vec![0.01 * (i + 1) as f32, 0.0],
                    metadata: BTreeMap::new(),
                    text: None,
                },
            })
            .collect();
        let center = vec![0.0, 0.0];
        let payload =
            compact_candidates::encode(Encoding::Int8, &center, 2, docs.iter().map(|d| (0u32, d)))
                .unwrap();
        let owned = compact_candidates::decode_owned(&payload, Encoding::Int8, 2).unwrap();
        let cluster = Cluster {
            center: center.clone(),
            pages: vec![ObjectRef {
                key: "cand-c0".into(),
                bytes: payload.len() as u64,
                sha256: "2".repeat(64),
            }],
            encoding: Some(Encoding::Int8),
            rerank_pages: vec![ObjectRef {
                key: "rerank-c0".into(),
                bytes: 64,
                sha256: "3".repeat(64),
            }],
            filter_terms: None,
            filter_hints: None,
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
            rerank_range_descriptors: Vec::new(),
        };
        let p0 = Arc::new(HierarchicalL1Partition::new(
            0,
            vec![cluster],
            Some(Encoding::Int8),
            false,
        ));
        let view: ProtectedView = Arc::new(HierPostingFilterView {
            l0_centers: vec![center],
            partitions: BTreeMap::from([(0, p0)]),
            posting_filters: BTreeMap::new(),
            batches: BTreeMap::from([(
                "cand-c0".into(),
                Arc::new(HierOwnedBatch { page: owned }) as Arc<dyn ProtectedCandidateBatch>,
            )]),
            rerank_pages: BTreeMap::from([("rerank-c0".into(), docs)]),
            posting_filter_loads: Arc::new(AtomicUsize::new(0)),
            candidate_reads: Arc::new(AtomicUsize::new(0)),
            has_delta_overlay: false,
        });
        let id = IndexId {
            tenant: "t".into(),
            index: "idx-unfilt-rerank".into(),
        };
        let key = CheckpointKey::new(id.clone(), schema, manifest);
        let cache = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(HierEmptyFactory),
            Arc::new(UnitObserver),
        );
        cache.centroid_directories.remember(key, view, 1024);
        let wal_budget =
            SharedWalBatchBudget::with_capacity(4 * 1024 * 1024, Arc::new(UnitObserver)).unwrap();
        let ws = SharedCompactWorkspaceBudget::with_capacity(
            super::super::DEFAULT_COMPACT_WORKSPACE_BYTES,
            Arc::new(UnitObserver),
        )
        .unwrap();
        let cpu = Arc::new(Semaphore::new(2));
        let store = HierNoopStore;
        let qvec = [0.0_f32, 0.0];

        // Configured compact_rerank = Some(24) must be honored without a filter.
        let c1 = Arc::new(crate::snapshot::QueryExplainCollector::new());
        let (hits1, _) = crate::snapshot::explain::scope(
            Arc::clone(&c1),
            search_hierarchical_snapshot(
                &store,
                &id,
                &snapshot,
                &cache,
                &wal_budget,
                Arc::clone(&cpu),
                &ws,
                Some(24),
                CentroidQuery {
                    vector: &qvec,
                    top_k: 2,
                    probes: 1,
                    filter: None,
                },
                1,
                None,
            ),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(
            hits1.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
            vec!["c0-00", "c0-01"]
        );
        assert_eq!(c1.finish().observed.reranked_rows, 24);

        // Task-local COMPACT_RERANK_OVERRIDE must supersede configured compact_rerank.
        let c2 = Arc::new(crate::snapshot::QueryExplainCollector::new());
        let (hits2, _) = crate::snapshot::explain::scope(
            Arc::clone(&c2),
            with_compact_rerank_override(
                40,
                search_hierarchical_snapshot(
                    &store,
                    &id,
                    &snapshot,
                    &cache,
                    &wal_budget,
                    Arc::clone(&cpu),
                    &ws,
                    Some(24),
                    CentroidQuery {
                        vector: &qvec,
                        top_k: 2,
                        probes: 1,
                        filter: None,
                    },
                    1,
                    None,
                ),
            ),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(
            hits2.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
            vec!["c0-00", "c0-01"]
        );
        assert_eq!(c2.finish().observed.reranked_rows, 40);
    }

    #[tokio::test]
    async fn mixed_exact_prefix_wal_deleted_and_unproven_tail_recovers_buried_match() {
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let manifest = ManifestRef {
            format_version: 1,
            generation: 1,
            indexed_through: 256,
            object: ObjectRef {
                key: "hier-mixed-wal-manifest".into(),
                sha256: "4".repeat(64),
                bytes: 64,
            },
        };
        let snapshot = Snapshot {
            wal_floor: 256,
            schema: schema.clone(),
            manifest: Some(manifest.clone()),
            wal: Vec::new(),
            cursor: 256,
            slot_cut: None,
        };
        let p0_docs = vec![VersionedDocument {
            sequence: 1,
            document: Document {
                key: "c0-00".into(),
                vector: vec![0.01, 0.0],
                metadata: BTreeMap::from([("tag".into(), serde_json::json!(999))]),
                text: None,
            },
        }];
        let c1_proven_docs = vec![VersionedDocument {
            sequence: 10,
            document: Document {
                key: "c1-proven-0".into(),
                vector: vec![0.05, 0.0],
                metadata: BTreeMap::from([("tag".into(), serde_json::json!(1))]),
                text: None,
            },
        }];
        let c1_unproven_docs: Vec<VersionedDocument> = (0..33)
            .map(|i| VersionedDocument {
                sequence: 20 + i as u64,
                document: Document {
                    key: format!("c1-unproven-{i:02}"),
                    vector: vec![0.01 * (i + 1) as f32, 0.0],
                    metadata: BTreeMap::from([(
                        "tag".into(),
                        serde_json::json!(if i == 32 { 1 } else { 0 }),
                    )]),
                    text: None,
                },
            })
            .collect();

        let build_entry =
            |cand_key: &str, rerank_key: &str, center: Vec<f64>, docs: &[VersionedDocument]| {
                let payload = compact_candidates::encode(
                    Encoding::Int8,
                    &center,
                    2,
                    docs.iter().map(|d| (0u32, d)),
                )
                .unwrap();
                let owned = compact_candidates::decode_owned(&payload, Encoding::Int8, 2).unwrap();
                let cluster = Cluster {
                    center,
                    pages: vec![ObjectRef {
                        key: cand_key.to_owned(),
                        bytes: payload.len() as u64,
                        sha256: "5".repeat(64),
                    }],
                    encoding: Some(Encoding::Int8),
                    rerank_pages: vec![ObjectRef {
                        key: rerank_key.to_owned(),
                        bytes: 64,
                        sha256: "6".repeat(64),
                    }],
                    filter_terms: s3v_index::centroid_blocks::summarize(docs),
                    filter_hints: Some(s3v_index::centroid_blocks::summarize_hints(docs)),
                    colocated_rerank: false,
                    columnar_rerank_meta: Vec::new(),
                    posting_row_offsets: Vec::new(),
                    rerank_range_descriptors: Vec::new(),
                };
                (
                    cluster,
                    Arc::new(HierOwnedBatch { page: owned }) as Arc<dyn ProtectedCandidateBatch>,
                )
            };

        let (c0, b0) = build_entry("cand-c0", "rerank-c0", vec![0.0, 0.0], &p0_docs);
        let (c1p, b1p) = build_entry("cand-c1p", "rerank-c1p", vec![1.0, 0.0], &c1_proven_docs);
        let (c1u, b1u) = build_entry("cand-c1u", "rerank-c1u", vec![1.2, 0.0], &c1_unproven_docs);
        let p0 = Arc::new(HierarchicalL1Partition::new(
            0,
            vec![c0],
            Some(Encoding::Int8),
            false,
        ));
        let p1 = Arc::new(HierarchicalL1Partition::new(
            1,
            vec![c1p, c1u],
            Some(Encoding::Int8),
            false,
        ));
        let view: ProtectedView = Arc::new(HierPostingFilterView {
            l0_centers: vec![vec![0.0, 0.0], vec![1.0, 0.0]],
            partitions: BTreeMap::from([(0, p0), (1, p1)]),
            posting_filters: BTreeMap::new(),
            batches: BTreeMap::from([
                ("cand-c0".into(), b0),
                ("cand-c1p".into(), b1p),
                ("cand-c1u".into(), b1u),
            ]),
            rerank_pages: BTreeMap::from([
                ("rerank-c0".into(), p0_docs),
                ("rerank-c1p".into(), c1_proven_docs),
                ("rerank-c1u".into(), c1_unproven_docs),
            ]),
            posting_filter_loads: Arc::new(AtomicUsize::new(0)),
            candidate_reads: Arc::new(AtomicUsize::new(0)),
            has_delta_overlay: true,
        });
        let id = IndexId {
            tenant: "t".into(),
            index: "idx-mixed-wal-tail".into(),
        };
        let key = CheckpointKey::new(id.clone(), schema, manifest);
        let cache = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(HierEmptyFactory),
            Arc::new(UnitObserver),
        );
        cache.centroid_directories.remember(key.clone(), view, 1024);
        cache.delta_overlays.remember(
            key,
            crate::snapshot::replay_cache::ReplayOverlay {
                changed: BTreeSet::from(["c1-proven-0".to_owned()]),
                records: Records::new(),
            },
            128,
        );
        let wal_budget =
            SharedWalBatchBudget::with_capacity(4 * 1024 * 1024, Arc::new(UnitObserver)).unwrap();
        let ws = SharedCompactWorkspaceBudget::with_capacity(
            super::super::DEFAULT_COMPACT_WORKSPACE_BYTES,
            Arc::new(UnitObserver),
        )
        .unwrap();
        let cpu = Arc::new(Semaphore::new(2));
        let store = HierNoopStore;
        let qvec = [0.0_f32, 0.0];
        let filter = s3v_filter::Filter::NumericEq {
            field: "tag".into(),
            value: serde_json::Number::from(1),
        };
        let collector = Arc::new(crate::snapshot::QueryExplainCollector::new());
        let (hits, _) = crate::snapshot::explain::scope(
            Arc::clone(&collector),
            with_hierarchical_l0_probes(1, async {
                search_hierarchical_snapshot(
                    &store,
                    &id,
                    &snapshot,
                    &cache,
                    &wal_budget,
                    cpu,
                    &ws,
                    Some(16),
                    CentroidQuery {
                        vector: &qvec,
                        top_k: 1,
                        probes: 1,
                        filter: Some(&filter),
                    },
                    1,
                    None,
                )
                .await
                .unwrap()
                .expect("hierarchical search result")
            }),
        )
        .await;
        let reranked = collector.finish().observed.reranked_rows as usize;
        assert_eq!(
            hits.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
            vec!["c1-unproven-32"]
        );
        assert!(
            reranked > 16,
            "mixed exact-prefix + unproven-tail extra-L0 must use expanded rerank, got {reranked}"
        );
    }

    #[tokio::test]
    async fn condition_cache_isolates_distinct_manifests_sharing_generation() {
        use s3v_format::{
            PostingFilterClusterBinding, PostingFilterLayoutBinding,
            compute_posting_filter_layout_sha256,
        };

        let id = IndexId {
            tenant: "t-manifest".into(),
            index: "idx-manifest".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let make_manifest = |suffix: &str, sha_char: &str| ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 7,
            indexed_through: 100,
            object: ObjectRef {
                key: format!("checkpoints/manifest-iso/{suffix}"),
                sha256: sha_char.repeat(64),
                bytes: 64,
            },
        };
        let manifest_empty = make_manifest("m1", "a");
        let manifest_match = make_manifest("m2", "b");

        let build_fixture = |label: &str, tag_value: &str, doc_key: &str| {
            let doc = VersionedDocument {
                sequence: 1,
                document: Document {
                    key: doc_key.into(),
                    vector: vec![0.0, 0.0],
                    metadata: BTreeMap::from([("tag".into(), serde_json::json!(tag_value))]),
                    text: None,
                },
            };
            let docs = vec![doc];
            let center = vec![0.0, 0.0];
            let payload = compact_candidates::encode(
                Encoding::Int8,
                &center,
                2,
                docs.iter().map(|d| (0u32, d)),
            )
            .unwrap();
            let owned = compact_candidates::decode_owned(&payload, Encoding::Int8, 2).unwrap();
            let cand_ref = ObjectRef {
                key: format!("cand-{label}"),
                bytes: payload.len() as u64,
                sha256: "c".repeat(64),
            };
            let rerank_ref = ObjectRef {
                key: format!("rerank-{label}"),
                bytes: 128,
                sha256: "d".repeat(64),
            };
            let layout_sha = compute_posting_filter_layout_sha256(&PostingFilterLayoutBinding {
                index: &id,
                schema: &schema,
                l0: 0,
                watermark: 100,
                clusters: &[PostingFilterClusterBinding {
                    row_count: docs.len() as u32,
                    posting_pages: std::slice::from_ref(&cand_ref),
                    posting_row_offsets: &[0],
                }],
            });
            let encoded_pf = encode_posting_filter_index(
                0,
                100,
                layout_sha,
                &[PostingFilterClusterInput {
                    rows: &docs,
                    posting_row_offsets: &[0],
                }],
                PostingFilterEncodeOptions::default(),
            )
            .unwrap()
            .unwrap();
            let pf_ref = PostingFilterRef {
                object: ObjectRef {
                    key: format!("pf-{label}"),
                    sha256: "e".repeat(64),
                    bytes: encoded_pf.len() as u64,
                },
                plaintext_bytes: encoded_pf.len() as u32,
                row_count: docs.len() as u32,
                layout_sha256: layout_sha,
            };
            let pf_index =
                Arc::new(decode_posting_filter_index(encoded_pf, 0, 100, layout_sha).unwrap());
            let cluster = Cluster {
                center: center.clone(),
                pages: vec![cand_ref.clone()],
                encoding: Some(Encoding::Int8),
                rerank_pages: vec![rerank_ref.clone()],
                filter_terms: None,
                filter_hints: None,
                colocated_rerank: false,
                columnar_rerank_meta: Vec::new(),
                posting_row_offsets: vec![0],
                rerank_range_descriptors: Vec::new(),
            };
            let partition = Arc::new(
                HierarchicalL1Partition::new(0, vec![cluster], Some(Encoding::Int8), true)
                    .with_posting_filters(Some(pf_ref)),
            );
            let pf_loads = Arc::new(AtomicUsize::new(0));
            let candidate_reads = Arc::new(AtomicUsize::new(0));
            let view: ProtectedView = Arc::new(HierPostingFilterView {
                l0_centers: vec![center],
                partitions: BTreeMap::from([(0, partition)]),
                posting_filters: BTreeMap::from([(0, pf_index)]),
                batches: BTreeMap::from([(
                    cand_ref.key,
                    Arc::new(HierOwnedBatch { page: owned }) as Arc<dyn ProtectedCandidateBatch>,
                )]),
                rerank_pages: BTreeMap::from([(rerank_ref.key, docs)]),
                posting_filter_loads: Arc::clone(&pf_loads),
                candidate_reads: Arc::clone(&candidate_reads),
                has_delta_overlay: false,
            });
            (view, pf_loads, candidate_reads)
        };

        let (view_empty, pf_loads_empty, _) = build_fixture("m1", "other", "doc-other");
        let (view_match, pf_loads_match, cand_reads_match) =
            build_fixture("m2", "target", "doc-match");

        let cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(HierEmptyFactory),
            Arc::new(UnitObserver),
        );
        cache.centroid_directories.remember(
            CheckpointKey::new(id.clone(), schema.clone(), manifest_empty.clone()),
            view_empty,
            1024,
        );
        cache.centroid_directories.remember(
            CheckpointKey::new(id.clone(), schema.clone(), manifest_match.clone()),
            view_match,
            1024,
        );

        let cond_cache = Arc::new(PartitionConditionCache::default());
        let wal_budget = SharedWalBatchBudget::new(Arc::new(UnitObserver));
        let cpu = Arc::new(Semaphore::new(2));
        let ws =
            SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let filter = s3v_filter::Filter::Eq {
            field: "tag".into(),
            value: serde_json::json!("target"),
        };
        let query_vec = [0.0_f32, 0.0];
        let req = CentroidQuery {
            vector: &query_vec,
            top_k: 4,
            probes: 1,
            filter: Some(&filter),
        };
        let make_snapshot = |manifest: &ManifestRef| Snapshot {
            cursor: 100,
            schema: schema.clone(),
            wal_floor: 100,
            slot_cut: None,
            manifest: Some(manifest.clone()),
            wal: Vec::new(),
        };

        // Manifest 1 proves partition 0 empty for tag == "target" and inserts into condition cache.
        let (hits_empty, _) = with_condition_cache(
            Arc::clone(&cond_cache),
            search_hierarchical_snapshot(
                &HierNoopStore,
                &id,
                &make_snapshot(&manifest_empty),
                &cache,
                &wal_budget,
                Arc::clone(&cpu),
                &ws,
                None,
                req,
                1,
                None,
            ),
        )
        .await
        .unwrap()
        .unwrap();
        assert!(hits_empty.is_empty());
        assert_eq!(pf_loads_empty.load(Ordering::SeqCst), 1);
        assert_eq!(cond_cache.stats().inserts, 1);

        // Manifest 2 shares (tenant, index, generation, dimension, metric, partition_id)
        // with Manifest 1 but has a matching row: must NOT hit Manifest 1's proven-empty entry.
        let (hits_match, _) = with_condition_cache(
            Arc::clone(&cond_cache),
            search_hierarchical_snapshot(
                &HierNoopStore,
                &id,
                &make_snapshot(&manifest_match),
                &cache,
                &wal_budget,
                cpu,
                &ws,
                None,
                req,
                1,
                None,
            ),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(hits_match.len(), 1);
        assert_eq!(hits_match[0].key, "doc-match");
        assert_eq!(pf_loads_match.load(Ordering::SeqCst), 1);
        assert_eq!(cand_reads_match.load(Ordering::SeqCst), 1);
        let stats = cond_cache.stats();
        assert_eq!(stats.hits, 0);
        assert_eq!(stats.misses, 2);
        assert_eq!(stats.inserts, 1);
    }
}

#[cfg(test)]
mod deferred_hierarchical_tests {
    use super::*;
    use crate::snapshot::{
        CanonicalPageIdentity, CentroidPageData, CompactPageRecords, ProtectedCandidateBatch,
        SharedCompactWorkspaceBudget, SharedDecodedCentroidPageBudget, SharedWalBatchBudget,
        SnapshotObserver, UnitObserver, WinnerMetadataRequest, with_skip_matched_records,
    };
    use s3v_filter::Filter;
    use s3v_format::{ColumnarRerankPageMeta, ColumnarRowMetadata, VectorStoragePrecision};
    use s3v_index::{Encoding, compact_candidates};
    use s3v_proto::{
        Document, FORMAT_VERSION, IndexSchema, ManifestRef, Metric, ObjectRef, VersionedDocument,
    };
    use std::{
        collections::{BTreeMap, BTreeSet, HashMap},
        sync::atomic::{AtomicUsize, Ordering},
    };

    struct DeferredHierNoopFactory;

    #[async_trait::async_trait]
    impl crate::snapshot::ProtectedCheckpointFactory for DeferredHierNoopFactory {
        async fn original(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<(Records, Option<crate::snapshot::TextArchiveData>)> {
            unreachable!()
        }
        async fn records(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<(Records, u64)> {
            unreachable!()
        }
        async fn keys(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
            _: &BTreeSet<&str>,
        ) -> Result<Records> {
            unreachable!()
        }
        async fn page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
            _: &str,
            _: usize,
            _: &BTreeSet<&str>,
        ) -> Result<Records> {
            unreachable!()
        }
        async fn open_view(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<crate::snapshot::ProtectedView> {
            unreachable!()
        }
    }

    struct DeferredHierNoopStore;

    #[async_trait::async_trait]
    impl crate::snapshot::SnapshotRead for DeferredHierNoopStore {
        async fn get(&self, _: &ObjectRef) -> Result<bytes::Bytes> {
            Err(crate::QueryError::Dependency(
                "unexpected raw store GET".into(),
            ))
        }
    }

    struct DeferredHierBatch {
        page: compact_candidates::OwnedPage,
    }

    impl ProtectedCandidateBatch for DeferredHierBatch {
        fn frames(
            &self,
            member: usize,
        ) -> Result<Vec<(usize, crate::snapshot::CandidateFrame<'_>)>> {
            Ok(vec![(
                member,
                crate::snapshot::CandidateFrame::from_decoded(&self.page),
            )])
        }
    }

    type RecordedStageBRows = (String, Vec<(String, u64, u32)>);

    struct DeferredHierView {
        l0_centers: Vec<Vec<f64>>,
        partitions: Vec<Arc<HierarchicalL1Partition>>,
        batches: HashMap<String, Arc<dyn ProtectedCandidateBatch>>,
        docs_by_rerank: HashMap<String, Vec<VersionedDocument>>,
        stage_b_calls: AtomicUsize,
        stage_b_rows: std::sync::Mutex<Vec<RecordedStageBRows>>,
    }

    #[async_trait::async_trait]
    impl ProtectedCheckpointView for DeferredHierView {
        fn packed(&self) -> bool {
            true
        }
        fn page_count(&self) -> usize {
            1
        }
        fn page_may_match(&self, _: usize, _: &Filter) -> bool {
            true
        }
        fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
            unreachable!()
        }
        fn clusters(&self) -> Option<&[Cluster]> {
            None
        }
        fn hierarchical_l0_centers(&self) -> Option<&[Vec<f64>]> {
            Some(&self.l0_centers)
        }
        fn hierarchical_l0_count(&self) -> usize {
            self.l0_centers.len()
        }
        async fn load_hierarchical_l1_partition(
            &self,
            _: SnapshotReadRef<'_>,
            l0: usize,
        ) -> Result<Arc<HierarchicalL1Partition>> {
            Ok(Arc::clone(&self.partitions[l0]))
        }
        fn compact_encoding(&self) -> Option<Encoding> {
            Some(Encoding::Int8)
        }
        fn rerank_page_prefers_selective(&self, _: &ObjectRef) -> bool {
            true
        }
        async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
            unreachable!()
        }
        async fn read_centroid_page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
        ) -> Result<CentroidPageData> {
            unreachable!()
        }
        async fn read_centroid_page_with_budget(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: &SharedDecodedCentroidPageBudget,
        ) -> Result<CentroidPageData> {
            unreachable!()
        }
        async fn read_rerank_page(
            &self,
            _: SnapshotReadRef<'_>,
            reference: &ObjectRef,
        ) -> Result<Vec<VersionedDocument>> {
            Ok(self.docs_by_rerank[&reference.key].clone())
        }
        async fn read_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _: usize,
            _: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            unreachable!()
        }
        async fn read_rerank_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            unreachable!()
        }
        async fn read_selected_rerank_page_mixed_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            reference: &ObjectRef,
            request: crate::snapshot::SelectedRerankRequest<'_>,
            workspace: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            let docs = &self.docs_by_rerank[&reference.key];
            let mut map = Records::new();
            let mut verified_rows = BTreeMap::new();
            for (idx, sel) in request.selected.iter().enumerate() {
                let (pos, doc_ref) = docs
                    .iter()
                    .enumerate()
                    .find(|(_, d)| d.document.key == sel.key && d.sequence == sel.sequence)
                    .expect("selected candidate exists");
                let mut doc = doc_ref.clone();
                let need_meta = request
                    .per_row_metadata
                    .map_or(request.include_metadata, |flags| flags[idx]);
                if !need_meta {
                    doc.document.metadata.clear();
                    doc.document.text = None;
                }
                if let Some(meta) = request.columnar_meta {
                    verified_rows.insert(
                        doc.document.key.clone(),
                        meta.first_cluster_row + pos as u32,
                    );
                }
                map.insert(doc.document.key.clone(), doc);
            }
            let res = workspace.retain_page_records(
                s3v_format::checkpoint::PackedRecordsStats {
                    record_count: map.len(),
                    header_bytes: 64,
                },
                2,
                compact_workspace::CompactPageKind::LocalRerank,
            )?;
            Ok(CompactPageRecords::new(map, res).with_verified_rows(verified_rows))
        }
        async fn read_winner_metadata_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            request: WinnerMetadataRequest<'_>,
            _: &SharedCompactWorkspaceBudget,
        ) -> Result<Vec<ColumnarRowMetadata>> {
            self.stage_b_calls.fetch_add(1, Ordering::SeqCst);
            let rows: Vec<(String, u64, u32)> = request
                .rows
                .iter()
                .map(|r| (r.key.to_owned(), r.expected_sequence, r.row_in_page))
                .collect();
            self.stage_b_rows
                .lock()
                .unwrap()
                .push((request.reference.key.clone(), rows));
            let docs = &self.docs_by_rerank[&request.reference.key];
            Ok(request
                .rows
                .iter()
                .map(|r| {
                    let doc = docs
                        .iter()
                        .find(|d| d.document.key == r.key && d.sequence == r.expected_sequence)
                        .expect("winner doc exists");
                    ColumnarRowMetadata {
                        text: doc.document.text.clone(),
                        metadata: doc.document.metadata.clone(),
                    }
                })
                .collect())
        }
        async fn read_candidate_batch(
            &self,
            _: SnapshotReadRef<'_>,
            reference: &ObjectRef,
            _: Encoding,
        ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
            Ok(Arc::clone(&self.batches[&reference.key]))
        }
    }

    fn make_hier_doc(key: &str, x: f32, score: i64, seq: u64) -> VersionedDocument {
        VersionedDocument {
            sequence: seq,
            document: Document {
                key: key.to_owned(),
                vector: vec![x, 0.0],
                metadata: BTreeMap::from([("score".into(), serde_json::json!(score))]),
                text: Some(format!("hier-{key}")),
            },
        }
    }

    fn make_hier_meta(row_count: u32) -> ColumnarRerankPageMeta {
        ColumnarRerankPageMeta {
            row_count,
            first_cluster_row: 0,
            precision: VectorStoragePrecision::F32,
            sequences_offset: 64,
            vectors_offset: 64 + u64::from(row_count) * 8,
            metadata_offsets_offset: 64 + u64::from(row_count) * 16,
            metadata_blob_offset: 64 + u64::from(row_count) * 16 + (u64::from(row_count) + 1) * 4,
            metadata_blob_len: 256,
            total_plaintext_bytes: 64
                + u64::from(row_count) * 16
                + (u64::from(row_count) + 1) * 4
                + 256,
        }
    }

    #[tokio::test]
    async fn multi_pass_hierarchical_deferred_merges_without_intermediate_stage_b_and_respects_fast_path()
     {
        // Partition 0 (closest L0): has only 1 proven match (`p0-hit`, x=0.3) and 2 non-matches
        // (`p0-miss-0`, `p0-miss-1` closer to query so initial compact_rerank=2 gets truncated and
        // retries, still finding only 1 match -> triggers L0 partition expansion into Partition 1!).
        // Partition 1 (2nd L0): has 2 proven matches (`p1-hit-0` x=0.15, `p1-hit-1` x=0.5).
        // Final top_k=2 winners across both passes: `p1-hit-0` (0.15) and `p0-hit` (0.3)!
        let p0_docs = vec![
            make_hier_doc("p0-miss-0", 0.05, 0, 1),
            make_hier_doc("p0-miss-1", 0.1, 0, 2),
            make_hier_doc("p0-hit", 0.3, 15, 3),
        ];
        let p1_docs = vec![
            make_hier_doc("p1-hit-0", 0.15, 12, 4),
            make_hier_doc("p1-hit-1", 0.5, 18, 5),
        ];

        let build_part = |l0: usize, center: Vec<f64>, docs: &[VersionedDocument], prefix: &str| {
            let payload = compact_candidates::encode(
                Encoding::Int8,
                &center,
                2,
                docs.iter().map(|d| (0u32, d)),
            )
            .unwrap();
            let owned = compact_candidates::decode_owned(&payload, Encoding::Int8, 2).unwrap();
            let cand_ref = ObjectRef {
                key: format!("{prefix}-cand"),
                sha256: "a".repeat(64),
                bytes: 256,
            };
            let rerank_ref = ObjectRef {
                key: format!("{prefix}-rerank"),
                sha256: "b".repeat(64),
                bytes: 128 * 1024,
            };
            let cluster = Cluster {
                center,
                pages: vec![cand_ref.clone()],
                encoding: Some(Encoding::Int8),
                rerank_pages: vec![rerank_ref.clone()],
                filter_terms: None,
                filter_hints: (l0 == 1).then(|| s3v_index::centroid_blocks::ClusterFilterHints {
                    row_count: docs.len() as u64,
                    fields: BTreeMap::from([(
                        "score".into(),
                        s3v_index::centroid_blocks::ClusterFieldHint {
                            present_count: docs.len() as u64,
                            numeric_count: docs.len() as u64,
                            min_number: Some(serde_json::Number::from(10)),
                            max_number: Some(serde_json::Number::from(20)),
                        },
                    )]),
                    fields_truncated: false,
                }),
                colocated_rerank: false,
                columnar_rerank_meta: vec![make_hier_meta(docs.len() as u32)],
                posting_row_offsets: vec![0],
                rerank_range_descriptors: Vec::new(),
            };
            let partition = Arc::new(HierarchicalL1Partition::new(
                l0,
                vec![cluster],
                Some(Encoding::Int8),
                true,
            ));
            let batch: Arc<dyn ProtectedCandidateBatch> =
                Arc::new(DeferredHierBatch { page: owned });
            (partition, cand_ref.key, batch, rerank_ref.key)
        };

        let (part0, c0_key, b0, r0_key) = build_part(0, vec![0.0, 0.0], &p0_docs, "p0");
        let (part1, c1_key, b1, r1_key) = build_part(1, vec![5.0, 0.0], &p1_docs, "p1");
        let view = Arc::new(DeferredHierView {
            l0_centers: vec![vec![0.0, 0.0], vec![5.0, 0.0]],
            partitions: vec![part0, part1],
            batches: HashMap::from([(c0_key, b0), (c1_key, b1)]),
            docs_by_rerank: HashMap::from([
                (r0_key.clone(), p0_docs.clone()),
                (r1_key.clone(), p1_docs.clone()),
            ]),
            stage_b_calls: AtomicUsize::new(0),
            stage_b_rows: std::sync::Mutex::new(Vec::new()),
        });

        let id = IndexId {
            tenant: "t-hier".into(),
            index: "i-hier".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let manifest = ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 1,
            indexed_through: 10,
            object: ObjectRef {
                key: "manifest-hier".into(),
                sha256: "c".repeat(64),
                bytes: 128,
            },
        };
        let key = CheckpointKey::new(id.clone(), schema.clone(), manifest.clone());
        let snapshot = Snapshot {
            schema: schema.clone(),
            manifest: Some(manifest),
            wal_floor: 10,
            cursor: 10,
            slot_cut: None,
            wal: Vec::new(),
        };
        let observer: Arc<dyn SnapshotObserver> = Arc::new(UnitObserver);
        let cache =
            SnapshotCache::new(4 * 1024 * 1024, Arc::new(DeferredHierNoopFactory), observer);
        cache.centroid_directories.remember(
            key,
            Arc::clone(&view) as Arc<dyn ProtectedCheckpointView>,
            1024,
        );
        let wal_budget = SharedWalBatchBudget::new(Arc::new(UnitObserver));
        let ws =
            SharedCompactWorkspaceBudget::with_capacity(4 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let cpu = Arc::new(Semaphore::new(2));
        let filter = Filter::Gte {
            field: "score".into(),
            value: serde_json::Number::from(10),
        };
        let qvec = [0.0_f32, 0.0];
        let request = CentroidQuery {
            vector: &qvec,
            top_k: 2,
            probes: 1,
            filter: Some(&filter),
        };

        // 1. Deferred Stage A executes initial + retry + L0 expansion passes with ZERO Stage B calls!
        let deferred = search_hierarchical_snapshot_deferred(
            &DeferredHierNoopStore,
            &id,
            &snapshot,
            &cache,
            &wal_budget,
            cpu.clone(),
            &ws,
            Some(2),
            request,
            1,
            None,
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(view.stage_b_calls.load(Ordering::SeqCst), 0);
        // Partition 1's winning `p1-hit-0` is retained as Columnar (2 * 4 = 8 bytes) and
        // Partition 0's winning `p0-hit` is retained as Ready (`retained_document_charge`), while
        // losing `p1-hit-1` was dropped during `dedup_and_select_top_reranked_hits`!
        let expected_ready_charge =
            compact_workspace::retained_document_charge(&p0_docs[2]).unwrap();
        assert_eq!(ws.reserved_bytes(), 8 + expected_ready_charge);

        let (hits, records) = deferred
            .into_materialized_or_hits(Some(&DeferredHierNoopStore), &ws)
            .await
            .unwrap();
        assert_eq!(ws.reserved_bytes(), 0);
        assert_eq!(
            hits.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
            vec!["p1-hit-0", "p0-hit"]
        );
        // `p0-hit` was unresolved in Stage A (already Ready), while `p1-hit-0` came from Stage B.
        // `p1-hit-1` lost top_k=2 and was NEVER materialized in Stage B!
        assert_eq!(view.stage_b_calls.load(Ordering::SeqCst), 1);
        {
            let b_rows = view.stage_b_rows.lock().unwrap();
            assert_eq!(b_rows[0].0, r1_key);
            assert_eq!(b_rows[0].1, vec![("p1-hit-0".to_owned(), 4, 0)]);
        }
        assert_eq!(records.len(), 2);
        assert_eq!(records["p1-hit-0"], p1_docs[0]);
        assert_eq!(records["p0-hit"], p0_docs[2]);

        // 2. Unified `search_centroid_snapshot_deferred` routes to hierarchical deferred cleanly.
        view.stage_b_calls.store(0, Ordering::SeqCst);
        view.stage_b_rows.lock().unwrap().clear();
        let unified = with_hierarchical_l0_probes(
            1,
            compact_search::search_centroid_snapshot_deferred(
                &DeferredHierNoopStore,
                &id,
                snapshot.clone(),
                &cache,
                &wal_budget,
                cpu.clone(),
                &ws,
                Some(2),
                request,
            ),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(view.stage_b_calls.load(Ordering::SeqCst), 0);
        let (unified_hits, unified_records) = unified
            .into_materialized_or_hits(Some(&DeferredHierNoopStore), &ws)
            .await
            .unwrap();
        assert_eq!(unified_hits, hits);
        assert_eq!(unified_records, records);
        assert_eq!(ws.reserved_bytes(), 0);

        // 3. `skip_matched_records = true` fast path: ZERO Stage B calls, empty records, exact hits.
        view.stage_b_calls.store(0, Ordering::SeqCst);
        let (fast_hits, fast_records) = with_skip_matched_records(true, async {
            search_hierarchical_snapshot(
                &DeferredHierNoopStore,
                &id,
                &snapshot,
                &cache,
                &wal_budget,
                cpu,
                &ws,
                Some(2),
                request,
                1,
                None,
            )
            .await
            .unwrap()
            .unwrap()
        })
        .await;
        assert_eq!(fast_hits, hits);
        assert!(fast_records.is_empty());
        assert_eq!(view.stage_b_calls.load(Ordering::SeqCst), 0);
        assert_eq!(ws.reserved_bytes(), 0);
    }

    #[tokio::test]
    async fn hierarchical_overlay_zero_match_records_scored_rows_before_top_k() {
        struct ZeroMatchHierView {
            l0_centers: Vec<Vec<f64>>,
            page_ref: ObjectRef,
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointView for ZeroMatchHierView {
            fn packed(&self) -> bool {
                true
            }
            fn page_count(&self) -> usize {
                1
            }
            fn page_may_match(&self, _: usize, _: &Filter) -> bool {
                false
            }
            fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
                CanonicalPageIdentity {
                    object: std::borrow::Cow::Borrowed(&self.page_ref),
                    watermark: 10,
                    first: "a",
                    last: "z",
                    bytes: 128,
                    summary: Some([0; 4]),
                }
            }
            fn clusters(&self) -> Option<&[Cluster]> {
                None
            }
            fn compact_encoding(&self) -> Option<Encoding> {
                Some(Encoding::Int8)
            }
            fn hierarchical_l0_centers(&self) -> Option<&[Vec<f64>]> {
                Some(&self.l0_centers)
            }
            fn hierarchical_l0_count(&self) -> usize {
                self.l0_centers.len()
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedDecodedCentroidPageBudget,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
        }

        let id = IndexId {
            tenant: "tenant-overlay".into(),
            index: "idx-overlay".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let manifest = ManifestRef {
            format_version: FORMAT_VERSION,
            generation: 1,
            indexed_through: 10,
            object: ObjectRef {
                key: "manifest-zero-match".into(),
                sha256: "d".repeat(64),
                bytes: 128,
            },
        };
        let key = CheckpointKey::new(id.clone(), schema.clone(), manifest.clone());
        let snapshot = Snapshot {
            schema: schema.clone(),
            manifest: Some(manifest),
            wal_floor: 10,
            cursor: 10,
            slot_cut: None,
            wal: Vec::new(),
        };
        let observer: Arc<dyn SnapshotObserver> = Arc::new(UnitObserver);
        let cache =
            SnapshotCache::new(4 * 1024 * 1024, Arc::new(DeferredHierNoopFactory), observer);
        let view = Arc::new(ZeroMatchHierView {
            l0_centers: vec![vec![0.0, 0.0]],
            page_ref: ObjectRef {
                key: "packed-page-0".into(),
                sha256: "e".repeat(64),
                bytes: 128,
            },
        });
        cache.centroid_directories.remember(
            key.clone(),
            view as Arc<dyn ProtectedCheckpointView>,
            256,
        );

        let mut records = Records::new();
        let mut changed = BTreeSet::new();
        for (doc_key, x, seq) in [("ov-0", 0.1_f32, 11), ("ov-1", 0.2, 12), ("ov-2", 0.3, 13)] {
            changed.insert(doc_key.to_owned());
            let mut doc = make_hier_doc(doc_key, x, 100, seq);
            doc.document
                .metadata
                .insert("tag".into(), serde_json::Value::String("needle".into()));
            records.insert(doc_key.to_owned(), doc);
        }
        cache.delta_overlays.remember(
            key.clone(),
            crate::snapshot::replay_cache::ReplayOverlay { changed, records },
            1024,
        );
        let wal_budget = SharedWalBatchBudget::new(Arc::new(UnitObserver));
        let ws =
            SharedCompactWorkspaceBudget::with_capacity(4 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let cpu = Arc::new(Semaphore::new(2));
        let filter = Filter::Eq {
            field: "tag".into(),
            value: serde_json::Value::String("needle".into()),
        };
        let qvec = [0.0_f32, 0.0];
        let request = CentroidQuery {
            vector: &qvec,
            top_k: 1,
            probes: 1,
            filter: Some(&filter),
        };
        let collector = Arc::new(crate::snapshot::QueryExplainCollector::new());
        let output = crate::snapshot::explain::scope(
            Arc::clone(&collector),
            search_hierarchical_snapshot(
                &DeferredHierNoopStore,
                &id,
                &snapshot,
                &cache,
                &wal_budget,
                cpu,
                &ws,
                Some(2),
                request,
                1,
                None,
            ),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(output.0.len(), 1, "top_k=1 must truncate returned hits");
        assert_eq!(
            collector.finish().observed.scored_rows,
            3,
            "overlay-only exit must record all 3 eligible scored rows before top_k truncation"
        );
    }

    #[tokio::test]
    async fn l0_filter_summaries_prune_far_empty_l0s_and_avoid_l1_pollution() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct MultiL0View {
            l0_centers: Vec<Vec<f64>>,
            partitions: Vec<Arc<HierarchicalL1Partition>>,
            l1_loads: Arc<std::sync::Mutex<Vec<usize>>>,
            total_loads: AtomicUsize,
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointView for MultiL0View {
            fn packed(&self) -> bool {
                false
            }
            fn page_count(&self) -> usize {
                0
            }
            fn page_may_match(&self, _ordinal: usize, _filter: &Filter) -> bool {
                false
            }
            fn page_identity(&self, _ordinal: usize) -> crate::snapshot::CanonicalPageIdentity<'_> {
                unreachable!()
            }
            fn page_key_bounds(&self, _ordinal: usize) -> (&str, &str) {
                unreachable!()
            }
            fn clusters(&self) -> Option<&[Cluster]> {
                None
            }
            fn hierarchical_l0_centers(&self) -> Option<&[Vec<f64>]> {
                Some(&self.l0_centers)
            }
            fn hierarchical_l0_count(&self) -> usize {
                self.l0_centers.len()
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                None
            }
            async fn load_hierarchical_l1_partition(
                &self,
                _store: SnapshotReadRef<'_>,
                l0: usize,
            ) -> Result<Arc<HierarchicalL1Partition>> {
                self.total_loads.fetch_add(1, Ordering::SeqCst);
                self.l1_loads.lock().unwrap().push(l0);
                Ok(Arc::clone(&self.partitions[l0]))
            }
            async fn read_page(
                &self,
                _store: SnapshotReadRef<'_>,
                _ordinal: usize,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _store: SnapshotReadRef<'_>,
                reference: &s3v_proto::ObjectRef,
            ) -> Result<crate::snapshot::CentroidPageData> {
                let cluster_val: i64 = reference
                    .key
                    .strip_prefix("page-")
                    .unwrap()
                    .parse()
                    .unwrap();
                let mut doc = make_hier_doc(
                    &format!("doc-{cluster_val}"),
                    0.0,
                    cluster_val,
                    (cluster_val + 1) as u64,
                );
                doc.document
                    .metadata
                    .insert("cluster".into(), serde_json::json!(cluster_val));
                Ok(crate::snapshot::CentroidPageData::from_records(
                    vec![doc],
                    64,
                ))
            }
            async fn read_centroid_page_with_budget(
                &self,
                store: SnapshotReadRef<'_>,
                reference: &s3v_proto::ObjectRef,
                _: &crate::snapshot::SharedDecodedCentroidPageBudget,
            ) -> Result<crate::snapshot::CentroidPageData> {
                self.read_centroid_page(store, reference).await
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &s3v_proto::ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &s3v_proto::ObjectRef,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &s3v_proto::ObjectRef,
                _: Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
        }

        let mut l0_centers = Vec::new();
        let mut partitions = Vec::new();
        for l0 in 0..16usize {
            // Place l0=15 farthest from query [0.0, 0.0].
            l0_centers.push(vec![(l0 as f64) * 10.0, 0.0]);
            let cluster_val = if l0 == 15 { 0i64 } else { (l0 + 1) as i64 };
            let mut hints = s3v_index::centroid_blocks::ClusterFilterHints::default();
            hints.observe_metadata(&BTreeMap::from([(
                "cluster".into(),
                serde_json::json!(cluster_val),
            )]));
            let term = s3v_format::checkpoint::term("cluster", &serde_json::json!(cluster_val));
            let obj = s3v_proto::ObjectRef {
                key: format!("page-{cluster_val}"),
                sha256: "e".repeat(64),
                bytes: 64,
            };
            partitions.push(Arc::new(HierarchicalL1Partition::new(
                l0,
                vec![Cluster {
                    center: vec![(l0 as f64) * 10.0, 0.0],
                    pages: vec![obj],
                    encoding: None,
                    rerank_pages: Vec::new(),
                    filter_terms: Some(vec![term]),
                    filter_hints: Some(hints),
                    colocated_rerank: false,
                    columnar_rerank_meta: Vec::new(),
                    posting_row_offsets: Vec::new(),
                    rerank_range_descriptors: Vec::new(),
                }],
                None,
                false,
            )));
        }
        let l1_loads = Arc::new(std::sync::Mutex::new(Vec::new()));
        let view = Arc::new(MultiL0View {
            l0_centers,
            partitions,
            l1_loads: Arc::clone(&l1_loads),
            total_loads: AtomicUsize::new(0),
        });
        let id = IndexId {
            tenant: "t-l0-prune".into(),
            index: "idx-l0-prune".into(),
        };
        let schema = s3v_proto::IndexSchema {
            version: 1,
            dimension: 2,
            metric: s3v_proto::Metric::Euclidean,
        };
        let manifest = s3v_proto::ManifestRef {
            format_version: s3v_proto::FORMAT_VERSION,
            generation: 1,
            indexed_through: 10,
            object: s3v_proto::ObjectRef {
                key: "manifest-l0-prune".into(),
                sha256: "f".repeat(64),
                bytes: 128,
            },
        };
        let key = CheckpointKey::new(id.clone(), schema.clone(), manifest.clone());
        let snapshot = Snapshot {
            schema,
            manifest: Some(manifest),
            wal_floor: 10,
            cursor: 10,
            slot_cut: None,
            wal: Vec::new(),
        };
        let cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(DeferredHierNoopFactory),
            Arc::new(UnitObserver),
        );
        cache.centroid_directories.remember(
            key.clone(),
            Arc::clone(&view) as Arc<dyn ProtectedCheckpointView>,
            1024,
        );
        let wal_budget = SharedWalBatchBudget::new(Arc::new(UnitObserver));
        let ws =
            SharedCompactWorkspaceBudget::with_capacity(4 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let cpu = Arc::new(Semaphore::new(2));
        let filter_c0 = Filter::NumericEq {
            field: "cluster".into(),
            value: serde_json::Number::from(0),
        };
        let qvec = [0.0_f32, 0.0];
        let req_c0 = CentroidQuery {
            vector: &qvec,
            top_k: 1,
            probes: 1,
            filter: Some(&filter_c0),
        };

        // Query 1 (cold): finds doc-0 in far l0=15, does NOT cache empty extra-L0s.
        let (hits1, _) = search_hierarchical_snapshot(
            &DeferredHierNoopStore,
            &id,
            &snapshot,
            &cache,
            &wal_budget,
            cpu.clone(),
            &ws,
            None,
            req_c0,
            2,
            None,
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(hits1.len(), 1);
        assert_eq!(hits1[0].key, "doc-0");
        assert_eq!(view.total_loads.load(Ordering::SeqCst), 16);
        assert!(cache.cached_hierarchical_l1_partition(&key, 15).is_some());
        for l0 in 2..15 {
            assert!(
                cache.cached_hierarchical_l1_partition(&key, l0).is_none(),
                "empty extra-L0 {l0} must not pollute hierarchical_l1_partitions"
            );
        }

        // Evict hierarchical_l1_partitions; Query 2 must prune 15/16 via l0_filter_summaries!
        cache.hierarchical_l1_partitions.evict_index(&id);
        l1_loads.lock().unwrap().clear();
        view.total_loads.store(0, Ordering::SeqCst);
        let (hits2, _) = search_hierarchical_snapshot(
            &DeferredHierNoopStore,
            &id,
            &snapshot,
            &cache,
            &wal_budget,
            cpu.clone(),
            &ws,
            None,
            req_c0,
            2,
            None,
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(hits2.len(), 1);
        assert_eq!(hits2[0].key, "doc-0");
        assert_eq!(*l1_loads.lock().unwrap(), vec![15]);

        // Query 3: all L0s proven empty for cluster==999, WAL/delta overlay match still returned with 0 L1 loads.
        let mut records = Records::new();
        let mut changed = BTreeSet::new();
        changed.insert("wal-999".to_owned());
        let mut wdoc = make_hier_doc("wal-999", 0.0, 999, 11);
        wdoc.document
            .metadata
            .insert("cluster".into(), serde_json::json!(999));
        records.insert("wal-999".to_owned(), wdoc);
        cache.delta_overlays.invalidate_key(&key);
        cache.delta_overlays.remember(
            key.clone(),
            crate::snapshot::replay_cache::ReplayOverlay { changed, records },
            1024,
        );
        l1_loads.lock().unwrap().clear();
        let filter_999 = Filter::Eq {
            field: "cluster".into(),
            value: serde_json::json!(999),
        };
        let (hits3, _) = search_hierarchical_snapshot(
            &DeferredHierNoopStore,
            &id,
            &snapshot,
            &cache,
            &wal_budget,
            cpu.clone(),
            &ws,
            None,
            CentroidQuery {
                vector: &qvec,
                top_k: 1,
                probes: 1,
                filter: Some(&filter_999),
            },
            2,
            None,
        )
        .await
        .unwrap()
        .unwrap();
        assert!(
            l1_loads.lock().unwrap().is_empty(),
            "0 L1 loads when all L0s pruned"
        );
        assert_eq!(hits3.len(), 1);
        assert_eq!(hits3[0].key, "wal-999");

        // Query 4: range filter cluster >= 14 pruned via merged_hints.
        cache.delta_overlays.invalidate_key(&key);
        l1_loads.lock().unwrap().clear();
        let filter_range = Filter::Gte {
            field: "cluster".into(),
            value: serde_json::Number::from(14),
        };
        let (hits4, _) = search_hierarchical_snapshot(
            &DeferredHierNoopStore,
            &id,
            &snapshot,
            &cache,
            &wal_budget,
            cpu,
            &ws,
            None,
            CentroidQuery {
                vector: &qvec,
                top_k: 2,
                probes: 1,
                filter: Some(&filter_range),
            },
            2,
            None,
        )
        .await
        .unwrap()
        .unwrap();
        let loaded = l1_loads.lock().unwrap().clone();
        assert_eq!(loaded, vec![13, 14], "only L0s with cluster >= 14 loaded");
        assert_eq!(hits4.len(), 2);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn filtered_initial_l0_skips_non_matching_cache_and_extra_batches_double_then_reset() {
        use s3v_filter::Filter;
        use s3v_index::centroid_blocks::{Cluster, ClusterFilterHints};
        use s3v_proto::{IndexId, Metric, Snapshot};
        use std::collections::BTreeMap;
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct BatchTrackView {
            l0_centers: Vec<Vec<f64>>,
            partitions: Vec<Arc<HierarchicalL1Partition>>,
            page_obj: s3v_proto::ObjectRef,
            expected_waves: Vec<usize>,
            wave_idx: Arc<AtomicUsize>,
            wave_barriers: Vec<Arc<tokio::sync::Barrier>>,
            recorded_waves: Arc<std::sync::Mutex<Vec<usize>>>,
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointView for BatchTrackView {
            fn packed(&self) -> bool {
                true
            }
            fn has_delta_overlay(&self) -> bool {
                false
            }
            fn page_count(&self) -> usize {
                1
            }
            fn page_may_match(&self, _: usize, _: &Filter) -> bool {
                true
            }
            fn page_identity(&self, _: usize) -> crate::snapshot::CanonicalPageIdentity<'_> {
                crate::snapshot::CanonicalPageIdentity {
                    object: std::borrow::Cow::Borrowed(&self.page_obj),
                    watermark: 10,
                    first: "",
                    last: "",
                    bytes: 64,
                    summary: Some([!0; 4]),
                }
            }
            fn page_key_bounds(&self, _: usize) -> (&str, &str) {
                unreachable!()
            }
            fn clusters(&self) -> Option<&[Cluster]> {
                None
            }
            fn hierarchical_l0_centers(&self) -> Option<&[Vec<f64>]> {
                Some(&self.l0_centers)
            }
            fn hierarchical_l0_count(&self) -> usize {
                self.l0_centers.len()
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                None
            }
            async fn load_hierarchical_l1_partition(
                &self,
                _store: SnapshotReadRef<'_>,
                l0: usize,
            ) -> Result<Arc<HierarchicalL1Partition>> {
                let idx = self.wave_idx.load(Ordering::SeqCst);
                if let Some(&expected) = self.expected_waves.get(idx) {
                    let barrier = Arc::clone(&self.wave_barriers[idx]);
                    let wait_res =
                        tokio::time::timeout(std::time::Duration::from_secs(2), barrier.wait())
                            .await
                            .expect(
                                "wave barrier must complete without scheduler timing assumptions",
                            );
                    if wait_res.is_leader() {
                        self.recorded_waves.lock().unwrap().push(expected);
                        self.wave_idx.fetch_add(1, Ordering::SeqCst);
                    }
                }
                Ok(Arc::clone(&self.partitions[l0]))
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                reference: &s3v_proto::ObjectRef,
            ) -> Result<crate::snapshot::CentroidPageData> {
                let cluster_val: i64 = reference.key.strip_prefix("p-").unwrap().parse().unwrap();
                let mut doc = make_hier_doc(
                    &format!("doc-{cluster_val}-{}", reference.bytes),
                    0.0,
                    cluster_val,
                    cluster_val as u64 + 1,
                );
                doc.document
                    .metadata
                    .insert("cluster".into(), serde_json::json!(cluster_val));
                Ok(crate::snapshot::CentroidPageData::from_records(
                    vec![doc],
                    64,
                ))
            }
            async fn read_centroid_page_with_budget(
                &self,
                store: SnapshotReadRef<'_>,
                reference: &s3v_proto::ObjectRef,
                _: &crate::snapshot::SharedDecodedCentroidPageBudget,
            ) -> Result<crate::snapshot::CentroidPageData> {
                self.read_centroid_page(store, reference).await
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &s3v_proto::ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &s3v_proto::ObjectRef,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &s3v_proto::ObjectRef,
                _: Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
        }

        // 72 L0 partitions:
        // - initial (2): 0, 1 (miss)
        // - extra batch 1 (8): 2..10 (miss) -> empty_batches=1
        // - extra batch 2 (8): 10..18 (miss) -> empty_batches=2
        // - extra batch 3 (16): 18..34 (hit at 30, yields 1 of top_k=2) -> resets empty_batches=0
        // - extra batch 4 (8): 34..42 (miss) -> empty_batches=1
        // - extra batch 5 (8): 42..50 (miss) -> empty_batches=2
        // - extra batch 6 (16): 50..66 (miss) -> empty_batches=3
        // - extra batch 7 (6): 66..72 (hit at 70, yields 2nd of top_k=2)
        let mut l0_centers = Vec::new();
        let mut partitions = Vec::new();
        for l0 in 0..72usize {
            l0_centers.push(vec![(l0 as f64) * 10.0, 0.0]);
            let matches = l0 == 30 || l0 == 70;
            let cluster_val = if matches { 0i64 } else { (l0 + 1) as i64 };
            let mut hints = ClusterFilterHints::default();
            hints.observe_metadata(&BTreeMap::from([(
                "cluster".into(),
                serde_json::json!(cluster_val),
            )]));
            let obj = s3v_proto::ObjectRef {
                key: format!("p-{cluster_val}"),
                sha256: "e".repeat(64),
                bytes: l0 as u64,
            };
            partitions.push(Arc::new(HierarchicalL1Partition::new(
                l0,
                vec![Cluster {
                    center: vec![(l0 as f64) * 10.0, 0.0],
                    pages: vec![obj],
                    encoding: None,
                    rerank_pages: Vec::new(),
                    filter_terms: None,
                    filter_hints: Some(hints),
                    colocated_rerank: false,
                    columnar_rerank_meta: Vec::new(),
                    posting_row_offsets: Vec::new(),
                    rerank_range_descriptors: Vec::new(),
                }],
                None,
                false,
            )));
        }

        let expected_waves = vec![2, 8, 8, 16, 8, 8, 16, 6];
        let wave_barriers = expected_waves
            .iter()
            .map(|&n| Arc::new(tokio::sync::Barrier::new(n)))
            .collect();
        let recorded_waves = Arc::new(std::sync::Mutex::new(Vec::new()));
        let view = Arc::new(BatchTrackView {
            l0_centers,
            partitions,
            page_obj: s3v_proto::ObjectRef {
                key: "packed-page".into(),
                sha256: "d".repeat(64),
                bytes: 64,
            },
            expected_waves: expected_waves.clone(),
            wave_idx: Arc::new(AtomicUsize::new(0)),
            wave_barriers,
            recorded_waves: Arc::clone(&recorded_waves),
        });
        let id = IndexId {
            tenant: "t-prog".into(),
            index: "idx-prog".into(),
        };
        let schema = s3v_proto::IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let manifest = s3v_proto::ManifestRef {
            format_version: s3v_proto::FORMAT_VERSION,
            generation: 1,
            indexed_through: 10,
            object: s3v_proto::ObjectRef {
                key: "manifest-prog".into(),
                sha256: "f".repeat(64),
                bytes: 128,
            },
        };
        let key = CheckpointKey::new(id.clone(), schema.clone(), manifest.clone());
        let snapshot = Snapshot {
            schema,
            manifest: Some(manifest),
            wal_floor: 10,
            cursor: 10,
            slot_cut: None,
            wal: Vec::new(),
        };
        let mut cache = SnapshotCache::new(
            16 * 1024 * 1024,
            Arc::new(DeferredHierNoopFactory),
            Arc::new(UnitObserver),
        )
        .with_protected_ann_reads(32);
        cache.set_cold_hydration_for_test(
            super::super::cache::ColdHydrationBudget::with_test_limits(
                32,
                32,
                64 * 1024 * 1024,
                std::time::Duration::from_secs(5),
            ),
        );
        cache.centroid_directories.remember(
            key.clone(),
            Arc::clone(&view) as Arc<dyn ProtectedCheckpointView>,
            1024,
        );
        let wal_budget = SharedWalBatchBudget::new(Arc::new(UnitObserver));
        let ws =
            SharedCompactWorkspaceBudget::with_capacity(4 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let cpu = Arc::new(Semaphore::new(2));
        let filter_c0 = Filter::NumericEq {
            field: "cluster".into(),
            value: serde_json::Number::from(0),
        };
        let qvec = [0.0_f32, 0.0];
        let (hits, _) = search_hierarchical_snapshot(
            &DeferredHierNoopStore,
            &id,
            &snapshot,
            &cache,
            &wal_budget,
            cpu.clone(),
            &ws,
            None,
            CentroidQuery {
                vector: &qvec,
                top_k: 2,
                probes: 1,
                filter: Some(&filter_c0),
            },
            2,
            None,
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(*recorded_waves.lock().unwrap(), expected_waves);
        // Non-matching initial L0 partitions must NOT pollute hierarchical_l1_partitions.
        assert!(cache.cached_hierarchical_l1_partition(&key, 0).is_none());
        assert!(cache.cached_hierarchical_l1_partition(&key, 1).is_none());
        // Matching partitions ARE cached.
        assert!(cache.cached_hierarchical_l1_partition(&key, 30).is_some());
        assert!(cache.cached_hierarchical_l1_partition(&key, 70).is_some());
        // All 72 L0 summaries are present, so shard summary must have upgraded with merged hints!
        let impossible = Filter::Gt {
            field: "cluster".into(),
            value: serde_json::Number::from(100),
        };
        assert!(cache.cached_shard_filter_definitely_empty(&id, &snapshot, &impossible));

        // All-hit L1 batch must backfill an independently evicted L0 summary.
        let interned = cache.intern_checkpoint_key(&key);
        let p30_key = crate::snapshot::HierarchicalPartitionKey {
            checkpoint: interned,
            l0: 30,
        };
        assert!(
            cache
                .l0_filter_summaries
                .invalidate_key_if(&p30_key, || true)
        );
        assert!(cache.l0_filter_summaries.peek_ref(&p30_key).is_none());
        let _ = load_l1_partitions_inner(
            &DeferredHierNoopStore,
            &cache,
            view.as_ref(),
            &key,
            &[30],
            crate::snapshot::cache::L1PartitionCachePolicy::Always,
        )
        .await
        .unwrap();
        assert!(
            cache.l0_filter_summaries.peek_ref(&p30_key).is_some(),
            "all-hit L1 batch must backfill missing L0 summary"
        );

        // Unfiltered query still caches initial L0 partitions (0 and 1).
        let _ = search_hierarchical_snapshot(
            &DeferredHierNoopStore,
            &id,
            &snapshot,
            &cache,
            &wal_budget,
            cpu,
            &ws,
            None,
            CentroidQuery {
                vector: &qvec,
                top_k: 1,
                probes: 1,
                filter: None,
            },
            2,
            None,
        )
        .await
        .unwrap()
        .unwrap();
        assert!(cache.cached_hierarchical_l1_partition(&key, 0).is_some());
        assert!(cache.cached_hierarchical_l1_partition(&key, 1).is_some());
    }

    #[tokio::test]
    async fn extra_l0_records_proven_count_on_prune_and_skips_overshoot_l1_cache() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct OwnedBatch {
            page: s3v_index::compact_candidates::OwnedPage,
        }

        #[async_trait::async_trait]
        impl ProtectedCandidateBatch for OwnedBatch {
            fn frame_for_member(
                &self,
                member: usize,
            ) -> Result<Option<crate::snapshot::CandidateFrame<'_>>> {
                Ok(
                    (member == 0)
                        .then(|| crate::snapshot::CandidateFrame::from_decoded(&self.page)),
                )
            }
            fn frames(
                &self,
                _: usize,
            ) -> Result<Vec<(usize, crate::snapshot::CandidateFrame<'_>)>> {
                Ok(vec![(
                    0,
                    crate::snapshot::CandidateFrame::from_decoded(&self.page),
                )])
            }
            fn resident_bytes_estimate(&self) -> usize {
                1024
            }
        }

        struct OvershootView {
            l0_centers: Vec<Vec<f64>>,
            partitions: Vec<Arc<HierarchicalL1Partition>>,
            batches: BTreeMap<usize, Arc<dyn ProtectedCandidateBatch>>,
            docs_by_l0: BTreeMap<usize, Vec<VersionedDocument>>,
            loads: AtomicUsize,
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointView for OvershootView {
            fn packed(&self) -> bool {
                false
            }
            fn page_count(&self) -> usize {
                0
            }
            fn page_may_match(&self, _: usize, _: &Filter) -> bool {
                false
            }
            fn page_identity(&self, _: usize) -> crate::snapshot::CanonicalPageIdentity<'_> {
                unreachable!()
            }
            fn clusters(&self) -> Option<&[Cluster]> {
                None
            }
            fn hierarchical_l0_centers(&self) -> Option<&[Vec<f64>]> {
                Some(&self.l0_centers)
            }
            fn hierarchical_l0_count(&self) -> usize {
                self.l0_centers.len()
            }
            fn compact_encoding(&self) -> Option<Encoding> {
                Some(Encoding::Int8)
            }
            async fn load_hierarchical_l1_partition(
                &self,
                _: SnapshotReadRef<'_>,
                l0: usize,
            ) -> Result<Arc<HierarchicalL1Partition>> {
                self.loads.fetch_add(1, Ordering::SeqCst);
                Ok(Arc::clone(&self.partitions[l0]))
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &s3v_proto::ObjectRef,
            ) -> Result<crate::snapshot::CentroidPageData> {
                unreachable!()
            }
            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &s3v_proto::ObjectRef,
                _: &crate::snapshot::SharedDecodedCentroidPageBudget,
            ) -> Result<crate::snapshot::CentroidPageData> {
                unreachable!()
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                reference: &s3v_proto::ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                let l0: usize = reference.key.strip_prefix("rk-").unwrap().parse().unwrap();
                Ok(self.docs_by_l0[&l0].clone())
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                reference: &s3v_proto::ObjectRef,
                workspace: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                let l0: usize = reference.key.strip_prefix("rk-").unwrap().parse().unwrap();
                let map: Records = self.docs_by_l0[&l0]
                    .iter()
                    .map(|d| (d.document.key.clone(), d.clone()))
                    .collect();
                let res = workspace.retain_page_records(
                    s3v_format::checkpoint::PackedRecordsStats {
                        record_count: map.len(),
                        header_bytes: 64,
                    },
                    map.len(),
                    crate::snapshot::CompactPageKind::Canonical,
                )?;
                Ok(CompactPageRecords::new(map, res))
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                reference: &s3v_proto::ObjectRef,
                _: Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                let l0: usize = reference
                    .key
                    .strip_prefix("cand-")
                    .unwrap()
                    .parse()
                    .unwrap();
                Ok(Arc::clone(&self.batches[&l0]))
            }
        }

        let make_doc = |key: &str, seq: u64, x: f32, cluster_val: i64| VersionedDocument {
            sequence: seq,
            document: Document {
                key: key.into(),
                vector: vec![x, 0.0],
                metadata: BTreeMap::from([("cluster".into(), serde_json::json!(cluster_val))]),
                text: None,
            },
        };
        // 34 L0s:
        // - initial [0..2]: no match
        // - extra batch 1 [2..10]: no match
        // - extra batch 2 [10..18]: no match
        // - extra batch 3 [18..34] (width=16):
        //     chunk [18..26] has matching l0=22 (2 proven docs at dist 0.64/0.81)
        //     chunk [26..34] has matching l0=30 (overshoot — never scored when top_k=2 survives)
        let mut l0_centers = Vec::new();
        let mut partitions = Vec::new();
        let mut batches: BTreeMap<usize, Arc<dyn ProtectedCandidateBatch>> = BTreeMap::new();
        let mut docs_by_l0 = BTreeMap::new();
        for l0 in 0..34usize {
            let center = vec![(l0 as f64) * 10.0, 0.0];
            l0_centers.push(center.clone());
            let docs = match l0 {
                22 => vec![make_doc("d22-a", 1, 0.80, 0), make_doc("d22-b", 2, 0.90, 0)],
                30 => vec![make_doc("d30-a", 3, 1.00, 0)],
                _ => vec![make_doc(
                    &format!("miss-{l0}"),
                    10 + l0 as u64,
                    5.0,
                    (l0 + 1) as i64,
                )],
            };
            let payload = s3v_index::compact_candidates::encode(
                Encoding::Int8,
                &center,
                2,
                docs.iter().map(|d| (0u32, d)),
            )
            .unwrap();
            let page =
                s3v_index::compact_candidates::decode_owned(&payload, Encoding::Int8, 2).unwrap();
            let hints = s3v_index::centroid_blocks::summarize_hints(&docs);
            let terms = s3v_index::centroid_blocks::summarize(&docs);
            let cand_obj = s3v_proto::ObjectRef {
                key: format!("cand-{l0}"),
                sha256: "e".repeat(64),
                bytes: 64,
            };
            let rk_obj = s3v_proto::ObjectRef {
                key: format!("rk-{l0}"),
                sha256: "c".repeat(64),
                bytes: 64,
            };
            batches.insert(l0, Arc::new(OwnedBatch { page }));
            docs_by_l0.insert(l0, docs);
            partitions.push(Arc::new(HierarchicalL1Partition::new(
                l0,
                vec![Cluster {
                    center,
                    pages: vec![cand_obj],
                    encoding: Some(Encoding::Int8),
                    rerank_pages: vec![rk_obj],
                    filter_terms: terms,
                    filter_hints: Some(hints),
                    colocated_rerank: false,
                    columnar_rerank_meta: Vec::new(),
                    posting_row_offsets: Vec::new(),
                    rerank_range_descriptors: Vec::new(),
                }],
                Some(Encoding::Int8),
                false,
            )));
        }

        let schema = s3v_proto::IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let manifest = s3v_proto::ManifestRef {
            format_version: s3v_proto::FORMAT_VERSION,
            generation: 1,
            indexed_through: 100,
            object: s3v_proto::ObjectRef {
                key: "manifest-over".into(),
                sha256: "f".repeat(64),
                bytes: 128,
            },
        };
        let snapshot = Snapshot {
            schema: schema.clone(),
            manifest: Some(manifest.clone()),
            wal_floor: 100,
            cursor: 100,
            slot_cut: None,
            wal: Vec::new(),
        };
        let filter_c0 = Filter::NumericEq {
            field: "cluster".into(),
            value: serde_json::Number::from(0),
        };
        let qvec = [0.0_f32, 0.0];
        let req = CentroidQuery {
            vector: &qvec,
            top_k: 2,
            probes: 1,
            filter: Some(&filter_c0),
        };
        let wal_budget = SharedWalBatchBudget::new(Arc::new(UnitObserver));
        let ws =
            SharedCompactWorkspaceBudget::with_capacity(4 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let cpu = Arc::new(Semaphore::new(2));

        // Case A: sibling establishes tight cutoff (0.10) so shard 1's extra-L0 matches at l0=22
        // are globally pruned (output empty), yet slot_proven_count(1) >= 2 and l0=22 is NOT cached
        // in hierarchical_l1_partitions (while l0_filter_summaries IS populated).
        let id_a = IndexId {
            tenant: "t-pruned".into(),
            index: "idx-a".into(),
        };
        let key_a = CheckpointKey::new(id_a.clone(), schema.clone(), manifest.clone());
        let cache_a = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(DeferredHierNoopFactory),
            Arc::new(UnitObserver),
        );
        let view_a = Arc::new(OvershootView {
            l0_centers: l0_centers.clone(),
            partitions: partitions.clone(),
            batches: batches.clone(),
            docs_by_l0: docs_by_l0.clone(),
            loads: AtomicUsize::new(0),
        });
        cache_a
            .centroid_directories
            .remember(key_a.clone(), view_a, 1024);
        let coord_a =
            Arc::new(compact_search::GlobalRerankCoordinator::new_filtered_with_cutoff(2, 2, None));
        let ((hits_a, _), _) = tokio::join!(
            compact_search::with_global_rerank_shard(coord_a.clone(), 1, async {
                search_hierarchical_snapshot(
                    &DeferredHierNoopStore,
                    &id_a,
                    &snapshot,
                    &cache_a,
                    &wal_budget,
                    Arc::clone(&cpu),
                    &ws,
                    None,
                    req,
                    2,
                    None,
                )
                .await
                .unwrap()
                .unwrap()
            }),
            compact_search::with_global_rerank_shard(coord_a.clone(), 0, async {
                coord_a
                    .submit_and_wait(
                        0,
                        Encoding::Int8,
                        vec![
                            compact_search::GlobalRerankCandidate {
                                distance: 0.05,
                                sequence: 500,
                                local_idx: 0,
                                proven_match: true,
                            },
                            compact_search::GlobalRerankCandidate {
                                distance: 0.10,
                                sequence: 501,
                                local_idx: 1,
                                proven_match: true,
                            },
                        ],
                    )
                    .await
            }),
        );
        assert!(
            hits_a.is_empty(),
            "tight sibling cutoff must prune extra-L0 matches"
        );
        assert!(
            coord_a.slot_proven_count(1) >= 2,
            "pruned extra-L0 proven count must be recorded on coordinator slot"
        );
        assert!(
            cache_a
                .cached_hierarchical_l1_partition(&key_a, 22)
                .is_none(),
            "globally pruned extra-L0 partition must not pollute hierarchical_l1_partitions"
        );
        let interned_a = cache_a.intern_checkpoint_key(&key_a);
        assert!(
            cache_a
                .l0_filter_summaries
                .peek_ref(&crate::snapshot::HierarchicalPartitionKey {
                    checkpoint: interned_a,
                    l0: 22,
                })
                .is_some(),
            "l0_filter_summaries must still be populated for pruned extra-L0 partition"
        );

        // Case B: unpruned search satisfies top_k=2 from l0=22 in chunk [18..26];
        // l0=22 IS promoted to hierarchical_l1_partitions, while matching overshoot l0=30 in
        // the same 16-wide batch is NOT promoted (only its l0_filter_summaries entry is kept).
        let id_b = IndexId {
            tenant: "t-over".into(),
            index: "idx-b".into(),
        };
        let key_b = CheckpointKey::new(id_b.clone(), schema, manifest);
        let cache_b = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(DeferredHierNoopFactory),
            Arc::new(UnitObserver),
        );
        let view_b = Arc::new(OvershootView {
            l0_centers,
            partitions,
            batches,
            docs_by_l0,
            loads: AtomicUsize::new(0),
        });
        cache_b
            .centroid_directories
            .remember(key_b.clone(), view_b, 1024);
        let (hits_b, _) = search_hierarchical_snapshot(
            &DeferredHierNoopStore,
            &id_b,
            &snapshot,
            &cache_b,
            &wal_budget,
            cpu,
            &ws,
            None,
            req,
            2,
            None,
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(hits_b.len(), 2);
        assert!(
            cache_b
                .cached_hierarchical_l1_partition(&key_b, 22)
                .is_some(),
            "contributing extra-L0 partition must be promoted to hierarchical_l1_partitions"
        );
        assert!(
            cache_b
                .cached_hierarchical_l1_partition(&key_b, 30)
                .is_none(),
            "matching overshoot L0 in same 16-wide batch must not pollute hierarchical_l1_partitions"
        );
        let interned_b = cache_b.intern_checkpoint_key(&key_b);
        assert!(
            cache_b
                .l0_filter_summaries
                .peek_ref(&crate::snapshot::HierarchicalPartitionKey {
                    checkpoint: interned_b,
                    l0: 30,
                })
                .is_some(),
            "l0_filter_summaries must be populated for overshoot L0 partition"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn widened_l1_fetch_caps_concurrency_to_metadata_limit_without_timeout() {
        use s3v_filter::Filter;
        use s3v_index::centroid_blocks::{Cluster, ClusterFilterHints};
        use s3v_proto::{IndexId, Metric, ObjectRef, Snapshot};
        use std::collections::HashMap;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::Duration;

        struct DelayedBatch {
            page: s3v_index::compact_candidates::OwnedPage,
        }
        impl super::super::ProtectedCandidateBatch for DelayedBatch {
            fn frames(&self, _: usize) -> Result<Vec<(usize, super::super::CandidateFrame<'_>)>> {
                Ok(vec![(
                    0,
                    super::super::CandidateFrame::from_decoded(&self.page),
                )])
            }
            fn frame_for_member(
                &self,
                _: usize,
            ) -> Result<Option<super::super::CandidateFrame<'_>>> {
                Ok(Some(super::super::CandidateFrame::from_decoded(&self.page)))
            }
        }

        struct DelayedL1View {
            l0_centers: Vec<Vec<f64>>,
            partitions: Vec<Arc<HierarchicalL1Partition>>,
            posting_filters: HashMap<usize, Arc<s3v_format::PostingFilterIndex>>,
            posting_filter_loads: Arc<AtomicUsize>,
            batches: HashMap<String, Arc<dyn ProtectedCandidateBatch>>,
            docs: HashMap<String, Vec<VersionedDocument>>,
            inflight: Arc<AtomicUsize>,
            max_inflight: Arc<AtomicUsize>,
            page_obj: ObjectRef,
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointView for DelayedL1View {
            fn packed(&self) -> bool {
                true
            }
            fn has_delta_overlay(&self) -> bool {
                false
            }
            fn page_count(&self) -> usize {
                1
            }
            fn page_may_match(&self, _: usize, _: &Filter) -> bool {
                true
            }
            fn page_identity(&self, _: usize) -> crate::snapshot::CanonicalPageIdentity<'_> {
                crate::snapshot::CanonicalPageIdentity {
                    object: std::borrow::Cow::Borrowed(&self.page_obj),
                    watermark: 10,
                    first: "",
                    last: "",
                    bytes: 64,
                    summary: Some([!0; 4]),
                }
            }
            fn page_key_bounds(&self, _: usize) -> (&str, &str) {
                ("", "")
            }
            fn clusters(&self) -> Option<&[Cluster]> {
                None
            }
            fn hierarchical_l0_centers(&self) -> Option<&[Vec<f64>]> {
                Some(&self.l0_centers)
            }
            fn hierarchical_l0_count(&self) -> usize {
                self.l0_centers.len()
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                Some(s3v_index::Encoding::Int8)
            }
            async fn load_hierarchical_l1_partition(
                &self,
                _store: SnapshotReadRef<'_>,
                l0: usize,
            ) -> Result<Arc<HierarchicalL1Partition>> {
                let cur = self.inflight.fetch_add(1, Ordering::SeqCst) + 1;
                self.max_inflight.fetch_max(cur, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(300)).await;
                self.inflight.fetch_sub(1, Ordering::SeqCst);
                Ok(Arc::clone(&self.partitions[l0]))
            }
            async fn load_posting_filters(
                &self,
                _: SnapshotReadRef<'_>,
                partition: &HierarchicalL1Partition,
            ) -> Result<Option<Arc<s3v_format::PostingFilterIndex>>> {
                self.posting_filter_loads.fetch_add(1, Ordering::SeqCst);
                Ok(self.posting_filters.get(&partition.l0).cloned())
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<crate::snapshot::CentroidPageData> {
                unreachable!()
            }
            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &crate::snapshot::SharedDecodedCentroidPageBudget,
            ) -> Result<crate::snapshot::CentroidPageData> {
                unreachable!()
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                reference: &ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                Ok(self.docs[&reference.key].clone())
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                reference: &ObjectRef,
                workspace: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                let mut records = Records::new();
                for doc in &self.docs[&reference.key] {
                    records.insert(doc.document.key.clone(), doc.clone());
                }
                let res = workspace.try_reserve(64)?;
                Ok(CompactPageRecords::new(records, res))
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                reference: &ObjectRef,
                _: Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                Ok(Arc::clone(&self.batches[&reference.key]))
            }
        }

        // 58 L0 partitions: initial(2) + extra(8) + extra(8) + widened(16: 18..34) + tail.
        // With 4 metadata permits and 300ms per delayed cold read, unthrottled buffering of
        // 16 would queue waiters past the 500ms metadata admission timeout.
        // Capping buffered concurrency to metadata_limit keeps inflight <= 4 and completes
        // cleanly, including uncached posting-filter hydration on the matching chunk-1 L0 (l0=28).
        let mut l0_centers = Vec::new();
        let mut partitions = Vec::new();
        let mut posting_filters = HashMap::new();
        let mut batches: HashMap<String, Arc<dyn ProtectedCandidateBatch>> = HashMap::new();
        let mut docs: HashMap<String, Vec<VersionedDocument>> = HashMap::new();
        for l0 in 0..58usize {
            let center = vec![(l0 as f64) * 10.0, 0.0];
            l0_centers.push(center.clone());
            let matches = l0 == 28;
            let cluster_val = if matches { 0i64 } else { (l0 + 1) as i64 };
            let mut doc = make_hier_doc(
                if matches { "doc-delayed" } else { "doc-miss" },
                center[0] as f32,
                cluster_val,
                10,
            );
            doc.document
                .metadata
                .insert("cluster".into(), serde_json::json!(cluster_val));
            let mut cluster_docs = vec![doc];
            let mut hints = ClusterFilterHints::default();
            hints.observe_metadata(&cluster_docs[0].document.metadata);
            let mut pf_ref = None;
            let mut row_offsets = Vec::new();
            if matches {
                let mut miss_doc = make_hier_doc("doc-delayed-miss", center[0] as f32, 99, 10);
                miss_doc
                    .document
                    .metadata
                    .insert("cluster".into(), serde_json::json!(99));
                hints.observe_metadata(&miss_doc.document.metadata);
                cluster_docs.push(miss_doc);
                let digest = [0x51u8; 32];
                let encoded_pf = s3v_format::encode_posting_filter_index(
                    0,
                    10,
                    digest,
                    &[s3v_format::PostingFilterClusterInput {
                        rows: &cluster_docs,
                        posting_row_offsets: &[0],
                    }],
                    s3v_format::PostingFilterEncodeOptions::default(),
                )
                .unwrap()
                .unwrap();
                let pf_index = Arc::new(
                    s3v_format::decode_posting_filter_index(encoded_pf.clone(), 0, 10, digest)
                        .unwrap(),
                );
                posting_filters.insert(l0, pf_index);
                pf_ref = Some(s3v_format::PostingFilterRef {
                    object: ObjectRef {
                        key: "checkpoints/delayed/l1-filters/28".into(),
                        bytes: encoded_pf.len() as u64,
                        sha256: "a".repeat(64),
                    },
                    plaintext_bytes: encoded_pf.len() as u32,
                    row_count: cluster_docs.len() as u32,
                    layout_sha256: digest,
                });
                row_offsets.push(0);
            }
            let cand_key = format!("dcand-{l0}");
            let rk_key = format!("drk-{l0}");
            let payload = s3v_index::compact_candidates::encode(
                s3v_index::Encoding::Int8,
                &center,
                2,
                cluster_docs.iter().map(|d| (0u32, d)),
            )
            .unwrap();
            let page =
                s3v_index::compact_candidates::decode_owned(&payload, s3v_index::Encoding::Int8, 2)
                    .unwrap();
            batches.insert(cand_key.clone(), Arc::new(DelayedBatch { page }));
            docs.insert(rk_key.clone(), cluster_docs);
            partitions.push(Arc::new(
                HierarchicalL1Partition::new(
                    l0,
                    vec![Cluster {
                        center,
                        pages: vec![ObjectRef {
                            key: cand_key,
                            sha256: "b".repeat(64),
                            bytes: 64,
                        }],
                        encoding: Some(s3v_index::Encoding::Int8),
                        rerank_pages: vec![ObjectRef {
                            key: rk_key,
                            sha256: "c".repeat(64),
                            bytes: 64,
                        }],
                        filter_terms: None,
                        filter_hints: Some(hints),
                        colocated_rerank: false,
                        columnar_rerank_meta: Vec::new(),
                        posting_row_offsets: row_offsets,
                        rerank_range_descriptors: Vec::new(),
                    }],
                    Some(s3v_index::Encoding::Int8),
                    false,
                )
                .with_posting_filters(pf_ref),
            ));
        }

        let inflight = Arc::new(AtomicUsize::new(0));
        let max_inflight = Arc::new(AtomicUsize::new(0));
        let posting_filter_loads = Arc::new(AtomicUsize::new(0));
        let view = Arc::new(DelayedL1View {
            l0_centers,
            partitions,
            posting_filters,
            posting_filter_loads: Arc::clone(&posting_filter_loads),
            batches,
            docs,
            inflight,
            max_inflight: Arc::clone(&max_inflight),
            page_obj: ObjectRef {
                key: "dpacked".into(),
                sha256: "d".repeat(64),
                bytes: 64,
            },
        });
        let id = IndexId {
            tenant: "t-delay".into(),
            index: "idx-delay".into(),
        };
        let schema = s3v_proto::IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let manifest = s3v_proto::ManifestRef {
            format_version: s3v_proto::FORMAT_VERSION,
            generation: 1,
            indexed_through: 10,
            object: ObjectRef {
                key: "manifest-delay".into(),
                sha256: "e".repeat(64),
                bytes: 128,
            },
        };
        let key = CheckpointKey::new(id.clone(), schema.clone(), manifest.clone());
        let snapshot = Snapshot {
            schema,
            manifest: Some(manifest),
            wal_floor: 10,
            cursor: 10,
            slot_cut: None,
            wal: Vec::new(),
        };
        let mut cache = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(DeferredHierNoopFactory),
            Arc::new(UnitObserver),
        );
        cache.set_cold_hydration_for_test(
            super::super::cache::ColdHydrationBudget::with_test_limits(
                4,
                4,
                64 * 1024 * 1024,
                Duration::from_millis(500),
            ),
        );
        cache.centroid_directories.remember(
            key,
            Arc::clone(&view) as Arc<dyn ProtectedCheckpointView>,
            1024,
        );
        let wal_budget = SharedWalBatchBudget::new(Arc::new(UnitObserver));
        let ws =
            SharedCompactWorkspaceBudget::with_capacity(4 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let cpu = Arc::new(Semaphore::new(2));
        let filter_c0 = Filter::NumericEq {
            field: "cluster".into(),
            value: serde_json::Number::from(0),
        };
        let qvec = [0.0_f32, 0.0];
        let (hits, _) = search_hierarchical_snapshot(
            &DeferredHierNoopStore,
            &id,
            &snapshot,
            &cache,
            &wal_budget,
            cpu,
            &ws,
            None,
            CentroidQuery {
                vector: &qvec,
                top_k: 1,
                probes: 1,
                filter: Some(&filter_c0),
            },
            2,
            None,
        )
        .await
        .expect("16-partition widened batch must not time out under 4 metadata permits")
        .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].key, "doc-delayed");
        assert!(
            max_inflight.load(Ordering::SeqCst) <= 4,
            "buffered concurrency must stay <= metadata_limit (4), got {}",
            max_inflight.load(Ordering::SeqCst)
        );
        assert_eq!(posting_filter_loads.load(Ordering::SeqCst), 1);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn widened_fetch_preserves_chunk_boundaries_and_ignores_speculative_errors() {
        use s3v_filter::Filter;
        use s3v_index::centroid_blocks::{Cluster, ClusterFilterHints};
        use s3v_proto::{IndexId, Metric, ObjectRef, Snapshot};
        use std::collections::HashMap;
        use std::sync::atomic::AtomicUsize;

        struct SpecBatch {
            page: s3v_index::compact_candidates::OwnedPage,
        }
        impl super::super::ProtectedCandidateBatch for SpecBatch {
            fn frames(&self, _: usize) -> Result<Vec<(usize, super::super::CandidateFrame<'_>)>> {
                Ok(vec![(
                    0,
                    super::super::CandidateFrame::from_decoded(&self.page),
                )])
            }
            fn frame_for_member(
                &self,
                _: usize,
            ) -> Result<Option<super::super::CandidateFrame<'_>>> {
                Ok(Some(super::super::CandidateFrame::from_decoded(&self.page)))
            }
        }

        struct SpeculativeView {
            compact: bool,
            fail_l0_26: bool,
            l0_26_errors: Arc<AtomicUsize>,
            l0_centers: Vec<Vec<f64>>,
            partitions: Vec<Arc<HierarchicalL1Partition>>,
            posting_filters: HashMap<usize, Arc<s3v_format::PostingFilterIndex>>,
            posting_filter_loads: Arc<AtomicUsize>,
            batches: HashMap<String, Arc<dyn ProtectedCandidateBatch>>,
            docs: HashMap<String, Vec<VersionedDocument>>,
            page_obj: ObjectRef,
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointView for SpeculativeView {
            fn packed(&self) -> bool {
                true
            }
            fn has_delta_overlay(&self) -> bool {
                false
            }
            fn page_count(&self) -> usize {
                1
            }
            fn page_may_match(&self, _: usize, _: &Filter) -> bool {
                true
            }
            fn page_identity(&self, _: usize) -> crate::snapshot::CanonicalPageIdentity<'_> {
                crate::snapshot::CanonicalPageIdentity {
                    object: std::borrow::Cow::Borrowed(&self.page_obj),
                    watermark: 10,
                    first: "",
                    last: "",
                    bytes: 64,
                    summary: Some([!0; 4]),
                }
            }
            fn page_key_bounds(&self, _: usize) -> (&str, &str) {
                ("", "")
            }
            fn clusters(&self) -> Option<&[Cluster]> {
                None
            }
            fn hierarchical_l0_centers(&self) -> Option<&[Vec<f64>]> {
                Some(&self.l0_centers)
            }
            fn hierarchical_l0_count(&self) -> usize {
                self.l0_centers.len()
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                self.compact.then_some(s3v_index::Encoding::Int8)
            }
            async fn load_hierarchical_l1_partition(
                &self,
                _store: SnapshotReadRef<'_>,
                l0: usize,
            ) -> Result<Arc<HierarchicalL1Partition>> {
                if self.fail_l0_26 && l0 == 26 {
                    self.l0_26_errors
                        .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    return Err(crate::QueryError::backend(std::io::Error::other(
                        "speculative partition failure",
                    )));
                }
                Ok(Arc::clone(&self.partitions[l0]))
            }
            async fn load_posting_filters(
                &self,
                _: SnapshotReadRef<'_>,
                partition: &HierarchicalL1Partition,
            ) -> Result<Option<Arc<s3v_format::PostingFilterIndex>>> {
                self.posting_filter_loads
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok(self.posting_filters.get(&partition.l0).cloned())
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                reference: &ObjectRef,
            ) -> Result<crate::snapshot::CentroidPageData> {
                Ok(crate::snapshot::CentroidPageData::from_records(
                    self.docs[&reference.key].clone(),
                    64,
                ))
            }
            async fn read_centroid_page_with_budget(
                &self,
                store: SnapshotReadRef<'_>,
                reference: &ObjectRef,
                _: &crate::snapshot::SharedDecodedCentroidPageBudget,
            ) -> Result<crate::snapshot::CentroidPageData> {
                self.read_centroid_page(store, reference).await
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                reference: &ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                Ok(self.docs[&reference.key].clone())
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                reference: &ObjectRef,
                workspace: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                let mut records = Records::new();
                for doc in &self.docs[&reference.key] {
                    records.insert(doc.document.key.clone(), doc.clone());
                }
                let res = workspace.try_reserve(64)?;
                Ok(CompactPageRecords::new(records, res))
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                reference: &ObjectRef,
                _: Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                Ok(Arc::clone(&self.batches[&reference.key]))
            }
        }

        // 34 L0 partitions:
        // - initial (2): 0, 1 (miss)
        // - extra batch 1 (8): 2..10 (miss)
        // - extra batch 2 (8): 10..18 (miss) -> widens fetch to 16 (18..34)
        // - chunk 0 of widened fetch (18..26): l0=20 matches with farther center [20.0, 0.0]
        // - chunk 1 of widened fetch (26..34): l0=26 errors (when enabled), l0=27 matches with
        //   closer center [0.1, 0.0]. With probes=1, top_k=1, chunk 0 must win in all cases.
        for compact in [false, true] {
            for fail_l0_26 in [false, true] {
                let mut l0_centers = Vec::new();
                let mut partitions = Vec::new();
                let mut posting_filters: HashMap<usize, Arc<s3v_format::PostingFilterIndex>> =
                    HashMap::new();
                let mut batches: HashMap<String, Arc<dyn ProtectedCandidateBatch>> = HashMap::new();
                let mut docs: HashMap<String, Vec<VersionedDocument>> = HashMap::new();
                for l0 in 0..34usize {
                    let l0_center = vec![(l0 as f64) * 10.0, 0.0];
                    l0_centers.push(l0_center.clone());
                    let (matches, cluster_center, doc_key) = if l0 == 20 {
                        (true, vec![20.0, 0.0], "doc-chunk0")
                    } else if l0 == 27 {
                        (true, vec![0.1, 0.0], "doc-chunk1")
                    } else {
                        (false, l0_center, "doc-miss")
                    };
                    let cluster_val = if matches { 0i64 } else { (l0 + 1) as i64 };
                    let mut doc = make_hier_doc(doc_key, cluster_center[0] as f32, cluster_val, 10);
                    doc.document
                        .metadata
                        .insert("cluster".into(), serde_json::json!(cluster_val));
                    let mut cluster_docs = vec![doc];
                    let mut hints = ClusterFilterHints::default();
                    hints.observe_metadata(&cluster_docs[0].document.metadata);
                    let mut pf_ref = None;
                    let mut row_offsets = Vec::new();
                    if compact && l0 == 20 {
                        let mut miss_doc = make_hier_doc("doc-chunk0-miss", 20.5, 99, 10);
                        miss_doc
                            .document
                            .metadata
                            .insert("cluster".into(), serde_json::json!(99));
                        hints.observe_metadata(&miss_doc.document.metadata);
                        cluster_docs.push(miss_doc);
                        let digest = [0x42u8; 32];
                        let encoded_pf = s3v_format::encode_posting_filter_index(
                            0,
                            10,
                            digest,
                            &[s3v_format::PostingFilterClusterInput {
                                rows: &cluster_docs,
                                posting_row_offsets: &[0],
                            }],
                            s3v_format::PostingFilterEncodeOptions::default(),
                        )
                        .unwrap()
                        .unwrap();
                        let pf_index = Arc::new(
                            s3v_format::decode_posting_filter_index(
                                encoded_pf.clone(),
                                0,
                                10,
                                digest,
                            )
                            .unwrap(),
                        );
                        posting_filters.insert(l0, pf_index);
                        pf_ref = Some(s3v_format::PostingFilterRef {
                            object: ObjectRef {
                                key: "checkpoints/spec/l1-filters/20".into(),
                                bytes: encoded_pf.len() as u64,
                                sha256: "b".repeat(64),
                            },
                            plaintext_bytes: encoded_pf.len() as u32,
                            row_count: cluster_docs.len() as u32,
                            layout_sha256: digest,
                        });
                        row_offsets.push(0);
                    }
                    let cand_key = format!("cand-{l0}");
                    let rk_key = format!("rk-{l0}");
                    let obj = ObjectRef {
                        key: cand_key.clone(),
                        sha256: "c".repeat(64),
                        bytes: 64,
                    };
                    let rk_obj = ObjectRef {
                        key: rk_key.clone(),
                        sha256: "d".repeat(64),
                        bytes: 64,
                    };
                    if compact {
                        let payload = s3v_index::compact_candidates::encode(
                            s3v_index::Encoding::Int8,
                            &cluster_center,
                            2,
                            cluster_docs.iter().map(|d| (0u32, d)),
                        )
                        .unwrap();
                        let page = s3v_index::compact_candidates::decode_owned(
                            &payload,
                            s3v_index::Encoding::Int8,
                            2,
                        )
                        .unwrap();
                        batches.insert(cand_key, Arc::new(SpecBatch { page }));
                        docs.insert(rk_key, cluster_docs);
                    } else {
                        docs.insert(cand_key, cluster_docs);
                    }
                    partitions.push(Arc::new(
                        HierarchicalL1Partition::new(
                            l0,
                            vec![Cluster {
                                center: cluster_center,
                                pages: vec![obj],
                                encoding: compact.then_some(s3v_index::Encoding::Int8),
                                rerank_pages: if compact { vec![rk_obj] } else { Vec::new() },
                                filter_terms: None,
                                filter_hints: Some(hints),
                                colocated_rerank: false,
                                columnar_rerank_meta: Vec::new(),
                                posting_row_offsets: row_offsets,
                                rerank_range_descriptors: Vec::new(),
                            }],
                            compact.then_some(s3v_index::Encoding::Int8),
                            false,
                        )
                        .with_posting_filters(pf_ref),
                    ));
                }
                let l0_26_errors = Arc::new(AtomicUsize::new(0));
                let posting_filter_loads = Arc::new(AtomicUsize::new(0));
                let view = Arc::new(SpeculativeView {
                    compact,
                    fail_l0_26,
                    l0_26_errors: Arc::clone(&l0_26_errors),
                    l0_centers,
                    partitions,
                    posting_filters,
                    posting_filter_loads: Arc::clone(&posting_filter_loads),
                    batches,
                    docs,
                    page_obj: ObjectRef {
                        key: "packed-page".into(),
                        sha256: "e".repeat(64),
                        bytes: 64,
                    },
                });
                let id = IndexId {
                    tenant: "t-spec".into(),
                    index: format!("idx-spec-{compact}-{fail_l0_26}"),
                };
                let schema = s3v_proto::IndexSchema {
                    version: 1,
                    dimension: 2,
                    metric: Metric::Euclidean,
                };
                let manifest = s3v_proto::ManifestRef {
                    format_version: s3v_proto::FORMAT_VERSION,
                    generation: 1,
                    indexed_through: 10,
                    object: ObjectRef {
                        key: format!("manifest-spec-{compact}-{fail_l0_26}"),
                        sha256: "f".repeat(64),
                        bytes: 128,
                    },
                };
                let key = CheckpointKey::new(id.clone(), schema.clone(), manifest.clone());
                let snapshot = Snapshot {
                    schema,
                    manifest: Some(manifest),
                    wal_floor: 10,
                    cursor: 10,
                    slot_cut: None,
                    wal: Vec::new(),
                };
                let mut cache = SnapshotCache::new(
                    8 * 1024 * 1024,
                    Arc::new(DeferredHierNoopFactory),
                    Arc::new(UnitObserver),
                );
                cache.set_cold_hydration_for_test(
                    super::super::cache::ColdHydrationBudget::with_test_limits(
                        4,
                        4,
                        64 * 1024 * 1024,
                        std::time::Duration::from_millis(500),
                    ),
                );
                cache.centroid_directories.remember(
                    key.clone(),
                    Arc::clone(&view) as Arc<dyn ProtectedCheckpointView>,
                    1024,
                );
                let wal_budget = SharedWalBatchBudget::new(Arc::new(UnitObserver));
                let ws = SharedCompactWorkspaceBudget::with_capacity(
                    4 * 1024 * 1024,
                    Arc::new(UnitObserver),
                )
                .unwrap();
                let cpu = Arc::new(Semaphore::new(2));
                let filter_c0 = Filter::Eq {
                    field: "cluster".into(),
                    value: serde_json::json!(0),
                };
                let qvec = [0.0_f32, 0.0];
                let (hits, _) = search_hierarchical_snapshot(
                    &DeferredHierNoopStore,
                    &id,
                    &snapshot,
                    &cache,
                    &wal_budget,
                    cpu.clone(),
                    &ws,
                    None,
                    CentroidQuery {
                        vector: &qvec,
                        top_k: 1,
                        probes: 1,
                        filter: Some(&filter_c0),
                    },
                    2,
                    None,
                )
                .await
                .unwrap_or_else(|e| panic!("compact={compact} fail_l0_26={fail_l0_26}: {e}"))
                .unwrap();
                assert_eq!(hits.len(), 1, "compact={compact} fail_l0_26={fail_l0_26}");
                assert_eq!(
                    hits[0].key, "doc-chunk0",
                    "compact={compact} fail_l0_26={fail_l0_26}: chunk 0 must win over closer chunk 1"
                );
                if compact {
                    assert_eq!(
                        posting_filter_loads.load(std::sync::atomic::Ordering::SeqCst),
                        1,
                        "compact uncached posting filter must hydrate without starving under 4 metadata permits"
                    );
                }
                if fail_l0_26 {
                    assert_eq!(
                        l0_26_errors.load(std::sync::atomic::Ordering::SeqCst),
                        1,
                        "compact={compact}: speculative failing partition must have executed and been ignored"
                    );
                    // Complementary case: when chunk 0 only yields 1 hit and top_k=2 requires
                    // chunk 1, the error from l0=26 MUST propagate.
                    let mut req_cache = SnapshotCache::new(
                        8 * 1024 * 1024,
                        Arc::new(DeferredHierNoopFactory),
                        Arc::new(UnitObserver),
                    );
                    req_cache.set_cold_hydration_for_test(
                        super::super::cache::ColdHydrationBudget::with_test_limits(
                            4,
                            4,
                            64 * 1024 * 1024,
                            std::time::Duration::from_millis(500),
                        ),
                    );
                    req_cache.centroid_directories.remember(
                        key,
                        Arc::clone(&view) as Arc<dyn ProtectedCheckpointView>,
                        1024,
                    );
                    let err_res = search_hierarchical_snapshot(
                        &DeferredHierNoopStore,
                        &id,
                        &snapshot,
                        &req_cache,
                        &wal_budget,
                        cpu,
                        &ws,
                        None,
                        CentroidQuery {
                            vector: &qvec,
                            top_k: 2,
                            probes: 1,
                            filter: Some(&filter_c0),
                        },
                        2,
                        None,
                    )
                    .await;
                    assert!(
                        err_res.is_err(),
                        "compact={compact}: error from required chunk 1 must propagate"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn observed_deferred_manifest_only_zero_match_returns_overlay_without_dir_bloat() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct ManifestZeroView {
            agg: s3v_format::checkpoint::PageFilter,
            coord_calls: AtomicUsize,
        }
        #[async_trait::async_trait]
        impl ProtectedCheckpointView for ManifestZeroView {
            fn packed(&self) -> bool {
                true
            }
            fn has_delta_overlay(&self) -> bool {
                true
            }
            fn page_count(&self) -> usize {
                1
            }
            fn page_may_match(&self, _ordinal: usize, filter: &Filter) -> bool {
                self.agg.may_match(filter)
            }
            fn aggregate_page_filter(&self) -> Option<&s3v_format::checkpoint::PageFilter> {
                Some(&self.agg)
            }
            fn page_filter_bits(
                &self,
                _ordinal: usize,
            ) -> Option<&s3v_format::checkpoint::PageFilter> {
                Some(&self.agg)
            }
            fn page_identity(&self, _ordinal: usize) -> crate::snapshot::CanonicalPageIdentity<'_> {
                unreachable!()
            }
            fn page_key_bounds(&self, _ordinal: usize) -> (&str, &str) {
                unreachable!()
            }
            fn clusters(&self) -> Option<&[Cluster]> {
                None
            }
            fn hierarchical_l0_count(&self) -> usize {
                4
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                None
            }
            async fn with_centroid_coordinates(
                &self,
                _store: SnapshotReadRef<'_>,
            ) -> Result<Option<Arc<dyn ProtectedCheckpointView>>> {
                self.coord_calls.fetch_add(1, Ordering::SeqCst);
                Ok(None)
            }
            async fn read_page(
                &self,
                _store: SnapshotReadRef<'_>,
                _ordinal: usize,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _store: SnapshotReadRef<'_>,
                _reference: &s3v_proto::ObjectRef,
            ) -> Result<crate::snapshot::CentroidPageData> {
                unreachable!()
            }
            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &s3v_proto::ObjectRef,
                _: &crate::snapshot::SharedDecodedCentroidPageBudget,
            ) -> Result<crate::snapshot::CentroidPageData> {
                unreachable!()
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &s3v_proto::ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &s3v_proto::ObjectRef,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &s3v_proto::ObjectRef,
                _: Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
        }

        struct ManifestZeroFactory {
            view: Arc<ManifestZeroView>,
        }
        #[async_trait::async_trait]
        impl crate::snapshot::ProtectedCheckpointFactory for ManifestZeroFactory {
            async fn original(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &s3v_proto::IndexSchema,
                _: &s3v_proto::ManifestRef,
            ) -> Result<(Records, Option<crate::snapshot::TextArchiveData>)> {
                unreachable!()
            }
            async fn records(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &s3v_proto::IndexSchema,
                _: &s3v_proto::ManifestRef,
            ) -> Result<(Records, u64)> {
                unreachable!()
            }
            async fn keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &s3v_proto::IndexSchema,
                _: &s3v_proto::ManifestRef,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &s3v_proto::IndexSchema,
                _: &s3v_proto::ManifestRef,
                _: &str,
                _: usize,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn open_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &s3v_proto::IndexSchema,
                _: &s3v_proto::ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                Ok(Arc::clone(&self.view) as Arc<dyn ProtectedCheckpointView>)
            }
            async fn open_canonical_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &s3v_proto::IndexSchema,
                _: &s3v_proto::ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                Ok(Arc::clone(&self.view) as Arc<dyn ProtectedCheckpointView>)
            }
        }

        let id = IndexId {
            tenant: "t-mz".into(),
            index: "idx-mz".into(),
        };
        let schema = s3v_proto::IndexSchema {
            version: 1,
            dimension: 2,
            metric: s3v_proto::Metric::Euclidean,
        };
        let manifest = s3v_proto::ManifestRef {
            format_version: s3v_proto::FORMAT_VERSION,
            generation: 1,
            indexed_through: 10,
            object: s3v_proto::ObjectRef {
                key: "manifest-mz".into(),
                sha256: "d".repeat(64),
                bytes: 128,
            },
        };
        let key = CheckpointKey::new(id.clone(), schema.clone(), manifest.clone());
        let snapshot = Snapshot {
            schema,
            manifest: Some(manifest),
            wal_floor: 10,
            cursor: 10,
            slot_cut: None,
            wal: Vec::new(),
        };
        let view = Arc::new(ManifestZeroView {
            agg: s3v_format::checkpoint::PageFilter::default(),
            coord_calls: AtomicUsize::new(0),
        });
        let cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(ManifestZeroFactory {
                view: Arc::clone(&view),
            }),
            Arc::new(UnitObserver),
        );
        let mut records = Records::new();
        let mut changed = BTreeSet::new();
        changed.insert("overlay-hit".to_owned());
        let mut doc = make_hier_doc("overlay-hit", 0.0, 0, 11);
        doc.document
            .metadata
            .insert("shard".into(), serde_json::json!(99));
        records.insert("overlay-hit".to_owned(), doc);
        cache.delta_overlays.remember(
            key.clone(),
            crate::snapshot::replay_cache::ReplayOverlay { changed, records },
            1024,
        );
        let wal_budget = SharedWalBatchBudget::new(Arc::new(UnitObserver));
        let ws =
            SharedCompactWorkspaceBudget::with_capacity(4 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let cpu = Arc::new(Semaphore::new(2));
        let filter = Filter::Eq {
            field: "shard".into(),
            value: serde_json::json!(99),
        };
        let qvec = [0.0_f32, 0.0];
        let deferred = compact_search::search_centroid_snapshot_observed_deferred(
            &DeferredHierNoopStore,
            &id,
            snapshot,
            &cache,
            &wal_budget,
            cpu,
            &ws,
            None,
            CentroidQuery {
                vector: &qvec,
                top_k: 1,
                probes: 1,
                filter: Some(&filter),
            },
            None,
            None,
        )
        .await
        .unwrap()
        .expect("zero-match probe returns deferred search");
        let (hits, _) = deferred
            .into_materialized_or_hits(Some(&DeferredHierNoopStore), &ws)
            .await
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].key, "overlay-hit");
        assert_eq!(
            view.coord_calls.load(Ordering::SeqCst),
            0,
            "manifest-only zero-match must never hydrate centroid coordinates"
        );
        assert_eq!(cache.centroid_directories.bytes(), 0);
        assert_eq!(cache.packed_manifests.bytes(), 0);
        assert!(cache.shard_filter_summaries.peek_ref(&key).is_some());

        // Scoped ownership: valid mixed ownership returns only owned hit, malformed unowned
        // record fails closed with Corrupt, and entirely unowned overlay still rejects invalid query.
        let vpm = Arc::new(
            s3v_format::VirtualPartitionMap::uniform(2, 2, s3v_format::ShardRouting::KeyHash)
                .expect("uniform vpm"),
        );
        let owner0 = crate::snapshot::ShardKeyOwnership::new(Arc::clone(&vpm), 0);
        let (owned_key, unowned_key) =
            (0..1000)
                .map(|i| format!("k-{i}"))
                .fold((None, None), |(o, u), k| {
                    if owner0.owns_key(&k) {
                        (o.or(Some(k)), u)
                    } else {
                        (o, u.or(Some(k)))
                    }
                });
        let owned_key = owned_key.expect("owned key");
        let unowned_key = unowned_key.expect("unowned key");

        let mut mixed = Records::new();
        let mut owned_doc = make_hier_doc(&owned_key, 0.0, 0, 21);
        owned_doc
            .document
            .metadata
            .insert("shard".into(), serde_json::json!(99));
        let mut unowned_doc = make_hier_doc(&unowned_key, 0.0, 0, 22);
        unowned_doc
            .document
            .metadata
            .insert("shard".into(), serde_json::json!(99));
        mixed.insert(owned_key.clone(), owned_doc);
        mixed.insert(unowned_key.clone(), unowned_doc.clone());
        let mixed_snap = Snapshot {
            schema: s3v_proto::IndexSchema {
                version: 1,
                dimension: 2,
                metric: s3v_proto::Metric::Euclidean,
            },
            manifest: Some(key.manifest.clone()),
            wal_floor: 10,
            cursor: 10,
            slot_cut: None,
            wal: Vec::new(),
        };
        cache.delta_overlays.invalidate_key(&key);
        cache.delta_overlays.remember(
            key.clone(),
            crate::snapshot::replay_cache::ReplayOverlay {
                changed: BTreeSet::from([owned_key.clone(), unowned_key.clone()]),
                records: mixed,
            },
            1024,
        );
        let out_mixed = crate::snapshot::with_shard_key_ownership(
            Some(owner0.clone()),
            score_zero_match_overlay(
                &DeferredHierNoopStore,
                &mixed_snap,
                &cache,
                &wal_budget,
                Arc::new(Semaphore::new(4)),
                &ws,
                &key,
                view.as_ref(),
                CentroidQuery {
                    vector: &qvec,
                    top_k: 2,
                    probes: 1,
                    filter: Some(&filter),
                },
                &filter,
                None,
            ),
        )
        .await
        .unwrap();
        let mixed_hits = match out_mixed {
            SearchOutput::Deferred(h) => h,
            _ => panic!("expected deferred output"),
        };
        assert_eq!(mixed_hits.len(), 1);
        assert_eq!(mixed_hits[0].key(), owned_key);

        // Malformed unowned record must still fail closed with Corrupt.
        let mut corrupt_unowned = unowned_doc.clone();
        corrupt_unowned.document.vector = vec![0.0]; // wrong dimension
        cache.delta_overlays.invalidate_key(&key);
        cache.delta_overlays.remember(
            key.clone(),
            crate::snapshot::replay_cache::ReplayOverlay {
                changed: BTreeSet::from([unowned_key.clone()]),
                records: Records::from([(unowned_key.clone(), corrupt_unowned)]),
            },
            1024,
        );
        let corrupt_err = crate::snapshot::with_shard_key_ownership(
            Some(owner0.clone()),
            score_zero_match_overlay(
                &DeferredHierNoopStore,
                &mixed_snap,
                &cache,
                &wal_budget,
                Arc::new(Semaphore::new(4)),
                &ws,
                &key,
                view.as_ref(),
                CentroidQuery {
                    vector: &qvec,
                    top_k: 1,
                    probes: 1,
                    filter: Some(&filter),
                },
                &filter,
                None,
            ),
        )
        .await;
        assert!(
            matches!(corrupt_err, Err(crate::QueryError::Corrupt(_))),
            "malformed unowned record must fail closed with Corrupt, got {:?}",
            corrupt_err.err()
        );

        // Entirely unowned overlay returns empty on valid query and rejects invalid query vector.
        cache.delta_overlays.invalidate_key(&key);
        cache.delta_overlays.remember(
            key.clone(),
            crate::snapshot::replay_cache::ReplayOverlay {
                changed: BTreeSet::from([unowned_key.clone()]),
                records: Records::from([(unowned_key, unowned_doc)]),
            },
            1024,
        );
        let empty_owned = crate::snapshot::with_shard_key_ownership(
            Some(owner0.clone()),
            score_zero_match_overlay(
                &DeferredHierNoopStore,
                &mixed_snap,
                &cache,
                &wal_budget,
                Arc::new(Semaphore::new(4)),
                &ws,
                &key,
                view.as_ref(),
                CentroidQuery {
                    vector: &qvec,
                    top_k: 1,
                    probes: 1,
                    filter: Some(&filter),
                },
                &filter,
                None,
            ),
        )
        .await
        .unwrap();
        assert_eq!(empty_owned.len(), 0);
        let bad_q = [0.0_f32]; // wrong dimension
        let bad_err = crate::snapshot::with_shard_key_ownership(
            Some(owner0),
            score_zero_match_overlay(
                &DeferredHierNoopStore,
                &mixed_snap,
                &cache,
                &wal_budget,
                Arc::new(Semaphore::new(4)),
                &ws,
                &key,
                view.as_ref(),
                CentroidQuery {
                    vector: &bad_q,
                    top_k: 1,
                    probes: 1,
                    filter: Some(&filter),
                },
                &filter,
                None,
            ),
        )
        .await;
        assert!(
            matches!(bad_err, Err(crate::QueryError::Invalid(_))),
            "invalid query on entirely unowned overlay must still fail, got {:?}",
            bad_err.err()
        );

        // Warm cached packed_manifests zero-match deferred result retains no manifest Arc across
        // eviction and materializes its overlay winner cleanly.
        cache.evict_index(&id);
        let manifest_charge = 1024 + 4 * key.manifest.object.bytes as usize;
        cache.packed_manifests.remember(
            key.clone(),
            Some(Arc::clone(&view) as Arc<dyn ProtectedCheckpointView>),
            manifest_charge,
        );
        let overlay_doc = make_hier_doc(&owned_key, 0.0, 0, 33);
        let mut overlay_records = Records::new();
        let mut overlay_doc = overlay_doc;
        overlay_doc
            .document
            .metadata
            .insert("shard".into(), serde_json::json!(99));
        overlay_records.insert(owned_key.clone(), overlay_doc);
        cache.delta_overlays.remember(
            key.clone(),
            crate::snapshot::replay_cache::ReplayOverlay {
                changed: BTreeSet::from([owned_key.clone()]),
                records: overlay_records,
            },
            1024,
        );
        let probe = cache
            .open_canonical_view_for_filtered_probe(&DeferredHierNoopStore, &key)
            .await
            .unwrap();
        let crate::snapshot::cache::FilteredProbeView::ManifestOnly(probe_view, _, probe_guard) =
            probe
        else {
            panic!("expected ManifestOnly probe view");
        };
        let deferred = finish_manifest_only_zero_match(
            &DeferredHierNoopStore,
            &mixed_snap,
            &cache,
            &wal_budget,
            Arc::new(Semaphore::new(4)),
            &ws,
            &key,
            &probe_view,
            CentroidQuery {
                vector: &qvec,
                top_k: 1,
                probes: 1,
                filter: Some(&filter),
            },
            &filter,
            None,
        )
        .await
        .unwrap();
        drop(probe_guard);
        drop(probe_view);
        assert!(deferred.view.is_none());
        cache.evict_index(&id);
        let evicted_stats = cache.stats();
        assert_eq!(evicted_stats.live_bytes, 0);
        assert_eq!(evicted_stats.pinned_bytes, 0);
        let (hits, records) = deferred.into_materialized_or_hits(None, &ws).await.unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].key, owned_key);
        assert!(records.contains_key(&owned_key));
    }

    #[tokio::test]
    async fn l0_filter_hints_sidecar_prunes_cold_cluster_query_with_exact_parity_and_upgrades_shard_summary()
     {
        use s3v_index::centroid_blocks::{ClusterFieldHint, ClusterFilterHints};
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct SidecarL0View {
            l0_centers: Vec<Vec<f64>>,
            partitions: Vec<Arc<HierarchicalL1Partition>>,
            sidecar:
                Option<std::result::Result<Vec<Option<ClusterFilterHints>>, crate::QueryError>>,
            sidecar_loads: AtomicUsize,
            l1_loads: Arc<std::sync::Mutex<Vec<usize>>>,
            packed: bool,
        }

        struct SidecarFactory {
            view: Arc<dyn ProtectedCheckpointView>,
        }

        #[async_trait::async_trait]
        impl crate::snapshot::ProtectedCheckpointFactory for SidecarFactory {
            async fn original(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &s3v_proto::ManifestRef,
            ) -> Result<(Records, Option<crate::snapshot::TextArchiveData>)> {
                unreachable!()
            }
            async fn records(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &s3v_proto::ManifestRef,
            ) -> Result<(Records, u64)> {
                unreachable!()
            }
            async fn keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &s3v_proto::ManifestRef,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &s3v_proto::ManifestRef,
                _: &str,
                _: usize,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn open_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &s3v_proto::ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                Ok(Arc::clone(&self.view))
            }
            async fn open_canonical_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &s3v_proto::ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                Ok(Arc::clone(&self.view))
            }
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointView for SidecarL0View {
            fn packed(&self) -> bool {
                self.packed
            }
            fn page_count(&self) -> usize {
                1
            }
            fn page_may_match(&self, _ordinal: usize, _filter: &Filter) -> bool {
                true
            }
            fn page_identity(&self, _ordinal: usize) -> crate::snapshot::CanonicalPageIdentity<'_> {
                crate::snapshot::CanonicalPageIdentity {
                    object: std::borrow::Cow::Owned(s3v_proto::ObjectRef {
                        key: "packed-page-0".into(),
                        sha256: "c".repeat(64),
                        bytes: 64,
                    }),
                    watermark: 2000,
                    first: "doc-c0-00",
                    last: "doc-c16-09",
                    bytes: 64,
                    summary: None,
                }
            }
            fn page_key_bounds(&self, _ordinal: usize) -> (&str, &str) {
                unreachable!()
            }
            fn clusters(&self) -> Option<&[Cluster]> {
                None
            }
            fn hierarchical_l0_centers(&self) -> Option<&[Vec<f64>]> {
                Some(&self.l0_centers)
            }
            fn hierarchical_l0_count(&self) -> usize {
                self.l0_centers.len()
            }
            fn has_delta_overlay(&self) -> bool {
                false
            }
            fn has_l0_filter_hints(&self) -> bool {
                self.sidecar.is_some()
            }
            async fn load_l0_filter_hints(
                &self,
                _store: SnapshotReadRef<'_>,
            ) -> Result<Option<Vec<Option<ClusterFilterHints>>>> {
                self.sidecar_loads.fetch_add(1, Ordering::SeqCst);
                match &self.sidecar {
                    Some(Ok(hints)) => Ok(Some(hints.clone())),
                    Some(Err(err)) => Err(crate::QueryError::Corrupt(err.to_string())),
                    None => Ok(None),
                }
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                None
            }
            async fn load_hierarchical_l1_partition(
                &self,
                _store: SnapshotReadRef<'_>,
                l0: usize,
            ) -> Result<Arc<HierarchicalL1Partition>> {
                self.l1_loads.lock().unwrap().push(l0);
                Ok(Arc::clone(&self.partitions[l0]))
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                reference: &s3v_proto::ObjectRef,
            ) -> Result<crate::snapshot::CentroidPageData> {
                let cluster_val: i64 = reference
                    .key
                    .strip_prefix("page-")
                    .unwrap()
                    .parse()
                    .unwrap();
                let docs: Vec<VersionedDocument> = (0..10)
                    .map(|idx| {
                        let mut doc = make_hier_doc(
                            &format!("doc-c{cluster_val}-{idx:02}"),
                            (idx as f32) * 0.01,
                            cluster_val,
                            (cluster_val * 100 + idx + 1) as u64,
                        );
                        doc.document
                            .metadata
                            .insert("cluster".into(), serde_json::json!(cluster_val));
                        doc
                    })
                    .collect();
                Ok(crate::snapshot::CentroidPageData::from_records(docs, 512))
            }
            async fn read_centroid_page_with_budget(
                &self,
                store: SnapshotReadRef<'_>,
                reference: &s3v_proto::ObjectRef,
                _: &crate::snapshot::SharedDecodedCentroidPageBudget,
            ) -> Result<crate::snapshot::CentroidPageData> {
                self.read_centroid_page(store, reference).await
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &s3v_proto::ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &s3v_proto::ObjectRef,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &s3v_proto::ObjectRef,
                _: Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
        }

        let make_hint = |cluster_val: i64, truncated: bool| ClusterFilterHints {
            row_count: 10,
            fields: if truncated {
                BTreeMap::new()
            } else {
                BTreeMap::from([(
                    "cluster".to_owned(),
                    ClusterFieldHint {
                        present_count: 10,
                        numeric_count: 10,
                        min_number: Some(serde_json::Number::from(cluster_val)),
                        max_number: Some(serde_json::Number::from(cluster_val)),
                    },
                )])
            },
            fields_truncated: truncated,
        };

        let l0_count = 16usize;
        let l0_centers: Vec<Vec<f64>> = (0..l0_count).map(|i| vec![i as f64, 0.0]).collect();
        let make_partitions = || {
            (0..l0_count)
                .map(|l0| {
                    // Place cluster==0 in the farthest L0 (15) to verify cold pruning skips 15/16 L1-dirs.
                    let cval = if l0 == 15 { 0i64 } else { (l0 + 1) as i64 };
                    Arc::new(HierarchicalL1Partition::new(
                        l0,
                        vec![Cluster {
                            center: vec![l0 as f64, 0.0],
                            pages: vec![s3v_proto::ObjectRef {
                                key: format!("page-{cval}"),
                                sha256: "a".repeat(64),
                                bytes: 64,
                            }],
                            encoding: None,
                            rerank_pages: Vec::new(),
                            filter_terms: None,
                            filter_hints: Some(make_hint(cval, false)),
                            colocated_rerank: false,
                            columnar_rerank_meta: Vec::new(),
                            posting_row_offsets: Vec::new(),
                            rerank_range_descriptors: Vec::new(),
                        }],
                        None,
                        false,
                    ))
                })
                .collect::<Vec<_>>()
        };
        let all_hints: Vec<Option<ClusterFilterHints>> = (0..l0_count)
            .map(|l0| Some(make_hint(if l0 == 15 { 0 } else { (l0 + 1) as i64 }, false)))
            .collect();

        let id = IndexId {
            tenant: "t-lh-query".into(),
            index: "idx-lh-query".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let manifest = s3v_proto::ManifestRef {
            format_version: s3v_proto::FORMAT_VERSION,
            generation: 1,
            indexed_through: 2000,
            object: s3v_proto::ObjectRef {
                key: "checkpoints/lh/manifest".into(),
                sha256: "b".repeat(64),
                bytes: 64,
            },
        };
        let snapshot = Snapshot {
            cursor: 2000,
            schema: schema.clone(),
            wal_floor: 2000,
            slot_cut: None,
            manifest: Some(manifest.clone()),
            wal: Vec::new(),
        };
        let key = CheckpointKey::new(id.clone(), schema.clone(), manifest);
        let filter_c0 = Filter::Eq {
            field: "cluster".into(),
            value: serde_json::json!(0),
        };
        let query_vec = [0.0_f32, 0.0];
        let req_c0 = CentroidQuery {
            vector: &query_vec,
            top_k: 10,
            probes: 2,
            filter: Some(&filter_c0),
        };
        let wal_budget = crate::snapshot::SharedWalBatchBudget::new(Arc::new(UnitObserver));
        let cpu = Arc::new(Semaphore::new(2));
        let ws =
            SharedCompactWorkspaceBudget::with_capacity(4 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();

        // 1. Legacy baseline (no sidecar): loads all 16 L1-dirs and 0 sidecar GETs.
        let baseline_loads = Arc::new(std::sync::Mutex::new(Vec::new()));
        let baseline_view = Arc::new(SidecarL0View {
            l0_centers: l0_centers.clone(),
            partitions: make_partitions(),
            sidecar: None,
            sidecar_loads: AtomicUsize::new(0),
            l1_loads: Arc::clone(&baseline_loads),
            packed: true,
        });
        let mut baseline_cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(SidecarFactory {
                view: Arc::clone(&baseline_view) as Arc<dyn ProtectedCheckpointView>,
            }),
            Arc::new(UnitObserver),
        );
        baseline_cache.share_checkpoint_loads(true);
        let (baseline_hits, _) = search_hierarchical_snapshot(
            &DeferredHierNoopStore,
            &id,
            &snapshot,
            &baseline_cache,
            &wal_budget,
            cpu.clone(),
            &ws,
            None,
            req_c0,
            2,
            None,
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(baseline_hits.len(), 10);
        assert_eq!(baseline_view.sidecar_loads.load(Ordering::SeqCst), 0);
        assert_eq!(baseline_loads.lock().unwrap().len(), 16);

        // 2. Sidecar enabled on cold open: only L0=15 is fetched (15/16 L1-dir GETs saved),
        // exact hit@10 == 1.0 parity, and shard_filter_summaries upgraded immediately!
        let sidecar_loads = Arc::new(std::sync::Mutex::new(Vec::new()));
        let sidecar_view = Arc::new(SidecarL0View {
            l0_centers: l0_centers.clone(),
            partitions: make_partitions(),
            sidecar: Some(Ok(all_hints.clone())),
            sidecar_loads: AtomicUsize::new(0),
            l1_loads: Arc::clone(&sidecar_loads),
            packed: true,
        });
        let mut sidecar_cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(SidecarFactory {
                view: Arc::clone(&sidecar_view) as Arc<dyn ProtectedCheckpointView>,
            }),
            Arc::new(UnitObserver),
        );
        sidecar_cache.share_checkpoint_loads(true);
        let (sidecar_hits, _) = search_hierarchical_snapshot(
            &DeferredHierNoopStore,
            &id,
            &snapshot,
            &sidecar_cache,
            &wal_budget,
            cpu.clone(),
            &ws,
            None,
            req_c0,
            2,
            None,
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(sidecar_view.sidecar_loads.load(Ordering::SeqCst), 1);
        assert_eq!(
            *sidecar_loads.lock().unwrap(),
            vec![15],
            "cold filtered open with l0_filter_hints must fetch only matching L0=15"
        );
        let expected_keys: BTreeSet<_> = baseline_hits.iter().map(|h| h.key.as_str()).collect();
        let actual_keys: BTreeSet<_> = sidecar_hits.iter().map(|h| h.key.as_str()).collect();
        assert_eq!(actual_keys, expected_keys, "hit@10 parity must be 1.0");

        let filter_999 = Filter::Eq {
            field: "cluster".into(),
            value: serde_json::json!(999),
        };
        assert!(
            sidecar_cache.cached_shard_filter_base_hints_definitely_empty(&key, &filter_999),
            "shard_filter_summaries must be immediately upgraded when all L0 slots are Some and non-truncated"
        );

        // 3. Partial/truncated sidecar must NOT upgrade shard_filter_summaries.
        for label in ["missing_slot", "truncated_slot"] {
            let mut partial = all_hints.clone();
            if label == "missing_slot" {
                partial[0] = None;
            } else {
                partial[0] = Some(make_hint(1, true));
            }
            let partial_view = Arc::new(SidecarL0View {
                l0_centers: l0_centers.clone(),
                partitions: make_partitions(),
                sidecar: Some(Ok(partial)),
                sidecar_loads: AtomicUsize::new(0),
                l1_loads: Arc::new(std::sync::Mutex::new(Vec::new())),
                packed: true,
            });
            let mut partial_cache = SnapshotCache::new(
                4 * 1024 * 1024,
                Arc::new(SidecarFactory {
                    view: Arc::clone(&partial_view) as Arc<dyn ProtectedCheckpointView>,
                }),
                Arc::new(UnitObserver),
            );
            partial_cache.share_checkpoint_loads(true);
            partial_cache
                .seed_l0_filter_summaries_from_sidecar(
                    &DeferredHierNoopStore,
                    &key,
                    partial_view.as_ref(),
                    partial_cache.eviction_generation_snapshot(),
                )
                .await
                .unwrap();
            assert!(
                !partial_cache.cached_shard_filter_base_hints_definitely_empty(&key, &filter_999),
                "{label} must not upgrade shard_filter_summaries"
            );
        }

        // 4. Corrupt / wrong-length / invalid sidecar fails closed.
        let mut wrong_len = all_hints.clone();
        wrong_len.pop();
        let invalid_hint = ClusterFilterHints {
            row_count: 1,
            fields: BTreeMap::from([(
                "cluster".to_owned(),
                ClusterFieldHint {
                    present_count: 5,
                    numeric_count: 0,
                    min_number: None,
                    max_number: None,
                },
            )]),
            fields_truncated: false,
        };
        for (name, payload) in [
            (
                "corrupt",
                Err(crate::QueryError::Corrupt("bad magic".into())),
            ),
            ("wrong_len", Ok(wrong_len)),
            ("invalid_hint", Ok(vec![Some(invalid_hint); l0_count])),
        ] {
            let bad_view = Arc::new(SidecarL0View {
                l0_centers: l0_centers.clone(),
                partitions: make_partitions(),
                sidecar: Some(payload),
                sidecar_loads: AtomicUsize::new(0),
                l1_loads: Arc::new(std::sync::Mutex::new(Vec::new())),
                packed: true,
            });
            let mut bad_cache = SnapshotCache::new(
                4 * 1024 * 1024,
                Arc::new(SidecarFactory {
                    view: Arc::clone(&bad_view) as Arc<dyn ProtectedCheckpointView>,
                }),
                Arc::new(UnitObserver),
            );
            bad_cache.share_checkpoint_loads(true);
            assert!(
                search_hierarchical_snapshot(
                    &DeferredHierNoopStore,
                    &id,
                    &snapshot,
                    &bad_cache,
                    &wal_budget,
                    cpu.clone(),
                    &ws,
                    None,
                    req_c0,
                    2,
                    None,
                )
                .await
                .is_err(),
                "sidecar case '{name}' must fail closed"
            );
        }
    }

    #[tokio::test]
    async fn l0_filter_hints_zero_row_entry_does_not_prune_populated_partition() {
        use s3v_index::centroid_blocks::{ClusterFieldHint, ClusterFilterHints};
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct ZeroHintView {
            l0_centers: Vec<Vec<f64>>,
            partitions: Vec<Arc<HierarchicalL1Partition>>,
            sidecar: Vec<Option<ClusterFilterHints>>,
            sidecar_loads: AtomicUsize,
            l1_loads: Arc<std::sync::Mutex<Vec<usize>>>,
        }

        struct ZeroHintFactory {
            view: Arc<dyn ProtectedCheckpointView>,
        }

        #[async_trait::async_trait]
        impl crate::snapshot::ProtectedCheckpointFactory for ZeroHintFactory {
            async fn original(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &s3v_proto::ManifestRef,
            ) -> Result<(Records, Option<crate::snapshot::TextArchiveData>)> {
                unreachable!()
            }
            async fn records(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &s3v_proto::ManifestRef,
            ) -> Result<(Records, u64)> {
                unreachable!()
            }
            async fn keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &s3v_proto::ManifestRef,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &s3v_proto::ManifestRef,
                _: &str,
                _: usize,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn open_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &s3v_proto::ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                Ok(Arc::clone(&self.view))
            }
            async fn open_canonical_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &s3v_proto::ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                Ok(Arc::clone(&self.view))
            }
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointView for ZeroHintView {
            fn packed(&self) -> bool {
                true
            }
            fn page_count(&self) -> usize {
                1
            }
            fn page_may_match(&self, _ordinal: usize, _filter: &Filter) -> bool {
                true
            }
            fn page_identity(&self, _ordinal: usize) -> crate::snapshot::CanonicalPageIdentity<'_> {
                crate::snapshot::CanonicalPageIdentity {
                    object: std::borrow::Cow::Owned(s3v_proto::ObjectRef {
                        key: "packed-page-0".into(),
                        sha256: "c".repeat(64),
                        bytes: 64,
                    }),
                    watermark: 2000,
                    first: "doc-c0-00",
                    last: "doc-c1-09",
                    bytes: 64,
                    summary: None,
                }
            }
            fn page_key_bounds(&self, _ordinal: usize) -> (&str, &str) {
                unreachable!()
            }
            fn clusters(&self) -> Option<&[Cluster]> {
                None
            }
            fn hierarchical_l0_centers(&self) -> Option<&[Vec<f64>]> {
                Some(&self.l0_centers)
            }
            fn hierarchical_l0_count(&self) -> usize {
                self.l0_centers.len()
            }
            fn has_delta_overlay(&self) -> bool {
                false
            }
            fn has_l0_filter_hints(&self) -> bool {
                true
            }
            async fn load_l0_filter_hints(
                &self,
                _store: SnapshotReadRef<'_>,
            ) -> Result<Option<Vec<Option<ClusterFilterHints>>>> {
                self.sidecar_loads.fetch_add(1, Ordering::SeqCst);
                Ok(Some(self.sidecar.clone()))
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                None
            }
            async fn load_hierarchical_l1_partition(
                &self,
                _store: SnapshotReadRef<'_>,
                l0: usize,
            ) -> Result<Arc<HierarchicalL1Partition>> {
                self.l1_loads.lock().unwrap().push(l0);
                Ok(Arc::clone(&self.partitions[l0]))
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                reference: &s3v_proto::ObjectRef,
            ) -> Result<crate::snapshot::CentroidPageData> {
                let cluster_val: i64 = reference
                    .key
                    .strip_prefix("page-")
                    .unwrap()
                    .parse()
                    .unwrap();
                let docs: Vec<VersionedDocument> = (0..10)
                    .map(|idx| {
                        let mut doc = make_hier_doc(
                            &format!("doc-c{cluster_val}-{idx:02}"),
                            (idx as f32) * 0.01,
                            cluster_val,
                            (cluster_val * 100 + idx + 1) as u64,
                        );
                        doc.document
                            .metadata
                            .insert("cluster".into(), serde_json::json!(cluster_val));
                        doc
                    })
                    .collect();
                Ok(crate::snapshot::CentroidPageData::from_records(docs, 512))
            }
            async fn read_centroid_page_with_budget(
                &self,
                store: SnapshotReadRef<'_>,
                reference: &s3v_proto::ObjectRef,
                _: &crate::snapshot::SharedDecodedCentroidPageBudget,
            ) -> Result<crate::snapshot::CentroidPageData> {
                self.read_centroid_page(store, reference).await
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &s3v_proto::ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &s3v_proto::ObjectRef,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &s3v_proto::ObjectRef,
                _: Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
        }

        let zero_row_hint = ClusterFilterHints {
            row_count: 0,
            fields: BTreeMap::new(),
            fields_truncated: false,
        };
        let invalid_hint = ClusterFilterHints {
            row_count: 1,
            fields: BTreeMap::from([(
                "cluster".to_owned(),
                ClusterFieldHint {
                    present_count: 5,
                    numeric_count: 0,
                    min_number: None,
                    max_number: None,
                },
            )]),
            fields_truncated: false,
        };
        assert!(
            crate::snapshot::cache::CachedL0FilterSummary::from_hints(zero_row_hint.clone())
                .is_none(),
            "zero-row sidecar hint must be rejected"
        );
        assert!(
            crate::snapshot::cache::CachedL0FilterSummary::from_hints(invalid_hint).is_none(),
            "structurally invalid sidecar hint must be rejected"
        );

        let valid_hint_c1 = ClusterFilterHints {
            row_count: 10,
            fields: BTreeMap::from([(
                "cluster".to_owned(),
                ClusterFieldHint {
                    present_count: 10,
                    numeric_count: 10,
                    min_number: Some(serde_json::Number::from(1)),
                    max_number: Some(serde_json::Number::from(1)),
                },
            )]),
            fields_truncated: false,
        };
        let valid_hint_c0 = ClusterFilterHints {
            row_count: 10,
            fields: BTreeMap::from([(
                "cluster".to_owned(),
                ClusterFieldHint {
                    present_count: 10,
                    numeric_count: 10,
                    min_number: Some(serde_json::Number::from(0)),
                    max_number: Some(serde_json::Number::from(0)),
                },
            )]),
            fields_truncated: false,
        };

        let partitions = vec![
            Arc::new(HierarchicalL1Partition::new(
                0,
                vec![Cluster {
                    center: vec![0.0, 0.0],
                    pages: vec![s3v_proto::ObjectRef {
                        key: "page-0".into(),
                        sha256: "a".repeat(64),
                        bytes: 64,
                    }],
                    encoding: None,
                    rerank_pages: Vec::new(),
                    filter_terms: None,
                    filter_hints: Some(valid_hint_c0),
                    colocated_rerank: false,
                    columnar_rerank_meta: Vec::new(),
                    posting_row_offsets: Vec::new(),
                    rerank_range_descriptors: Vec::new(),
                }],
                None,
                false,
            )),
            Arc::new(HierarchicalL1Partition::new(
                1,
                vec![Cluster {
                    center: vec![1.0, 0.0],
                    pages: vec![s3v_proto::ObjectRef {
                        key: "page-1".into(),
                        sha256: "a".repeat(64),
                        bytes: 64,
                    }],
                    encoding: None,
                    rerank_pages: Vec::new(),
                    filter_terms: None,
                    filter_hints: Some(valid_hint_c1.clone()),
                    colocated_rerank: false,
                    columnar_rerank_meta: Vec::new(),
                    posting_row_offsets: Vec::new(),
                    rerank_range_descriptors: Vec::new(),
                }],
                None,
                false,
            )),
        ];

        let l1_loads = Arc::new(std::sync::Mutex::new(Vec::new()));
        let view = Arc::new(ZeroHintView {
            l0_centers: vec![vec![0.0, 0.0], vec![1.0, 0.0]],
            partitions,
            sidecar: vec![Some(zero_row_hint), Some(valid_hint_c1)],
            sidecar_loads: AtomicUsize::new(0),
            l1_loads: Arc::clone(&l1_loads),
        });
        let mut cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(ZeroHintFactory {
                view: Arc::clone(&view) as Arc<dyn ProtectedCheckpointView>,
            }),
            Arc::new(UnitObserver),
        );
        cache.share_checkpoint_loads(true);

        let id = IndexId {
            tenant: "t-zero-hint".into(),
            index: "idx-zero-hint".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let manifest = s3v_proto::ManifestRef {
            format_version: s3v_proto::FORMAT_VERSION,
            generation: 1,
            indexed_through: 2000,
            object: s3v_proto::ObjectRef {
                key: "checkpoints/zero/manifest".into(),
                sha256: "b".repeat(64),
                bytes: 64,
            },
        };
        let snapshot = Snapshot {
            cursor: 2000,
            schema: schema.clone(),
            wal_floor: 2000,
            slot_cut: None,
            manifest: Some(manifest.clone()),
            wal: Vec::new(),
        };
        let key = CheckpointKey::new(id.clone(), schema, manifest);
        let filter_c0 = Filter::Eq {
            field: "cluster".into(),
            value: serde_json::json!(0),
        };
        let query_vec = [0.0_f32, 0.0];
        let req = CentroidQuery {
            vector: &query_vec,
            top_k: 10,
            probes: 2,
            filter: Some(&filter_c0),
        };
        let wal_budget = crate::snapshot::SharedWalBatchBudget::new(Arc::new(UnitObserver));
        let cpu = Arc::new(Semaphore::new(2));
        let ws =
            SharedCompactWorkspaceBudget::with_capacity(4 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();

        let filter_999 = Filter::Eq {
            field: "cluster".into(),
            value: serde_json::json!(999),
        };
        cache
            .seed_l0_filter_summaries_from_sidecar(
                &DeferredHierNoopStore,
                &key,
                view.as_ref(),
                cache.eviction_generation_snapshot(),
            )
            .await
            .unwrap();
        assert!(
            !cache.cached_shard_filter_base_hints_definitely_empty(&key, &filter_999),
            "sidecar with zero-row entry must not upgrade shard_filter_summaries before authoritative L1 load"
        );
        assert_eq!(view.sidecar_loads.load(Ordering::SeqCst), 1);

        let (hits, _) = search_hierarchical_snapshot(
            &DeferredHierNoopStore,
            &id,
            &snapshot,
            &cache,
            &wal_budget,
            cpu.clone(),
            &ws,
            None,
            req,
            2,
            None,
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(
            hits.len(),
            10,
            "populated L0=0 with zero-row sidecar entry must not be pruned"
        );
        assert!(hits.iter().all(|h| h.key.starts_with("doc-c0-")));
        assert_eq!(
            *l1_loads.lock().unwrap(),
            vec![0],
            "L0=0 must be loaded while valid L0=1 is still pruned"
        );
        assert!(
            !cache.cached_shard_filter_base_hints_definitely_empty(&key, &filter_c0),
            "shard summary after authoritative L0=0 load must not prune matching cluster 0"
        );
        assert!(
            cache.cached_shard_filter_base_hints_definitely_empty(&key, &filter_999),
            "shard summary may upgrade once authoritative L0=0 combines with valid L0=1"
        );

        let (hits_repeat, _) = search_hierarchical_snapshot(
            &DeferredHierNoopStore,
            &id,
            &snapshot,
            &cache,
            &wal_budget,
            cpu,
            &ws,
            None,
            req,
            2,
            None,
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(hits_repeat.len(), 10);
        assert_eq!(
            view.sidecar_loads.load(Ordering::SeqCst),
            1,
            "repeated filtered query must not re-fetch sidecar containing zero-row entry"
        );
    }

    #[tokio::test]
    async fn condition_cache_skips_proven_empty_l1_refetch_and_bypasses_dirty_wal() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CondCacheTestView {
            l0_centers: Vec<Vec<f64>>,
            partitions: Vec<Arc<HierarchicalL1Partition>>,
            posting_filters: Vec<Arc<s3v_format::PostingFilterIndex>>,
            has_delta_overlay: std::sync::atomic::AtomicBool,
            l1_loads: AtomicUsize,
            pf_loads: AtomicUsize,
        }

        struct CondCacheTestFactory {
            view: Arc<dyn ProtectedCheckpointView>,
        }

        #[async_trait::async_trait]
        impl crate::snapshot::ProtectedCheckpointFactory for CondCacheTestFactory {
            async fn original(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &s3v_proto::ManifestRef,
            ) -> Result<(Records, Option<crate::snapshot::TextArchiveData>)> {
                unreachable!()
            }
            async fn records(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &s3v_proto::ManifestRef,
            ) -> Result<(Records, u64)> {
                unreachable!()
            }
            async fn keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &s3v_proto::ManifestRef,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &s3v_proto::ManifestRef,
                _: &str,
                _: usize,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn open_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &s3v_proto::ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                Ok(Arc::clone(&self.view))
            }
            async fn open_canonical_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &s3v_proto::ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                Ok(Arc::clone(&self.view))
            }
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointView for CondCacheTestView {
            fn packed(&self) -> bool {
                false
            }
            fn page_count(&self) -> usize {
                0
            }
            fn page_identity(&self, _ordinal: usize) -> crate::snapshot::CanonicalPageIdentity<'_> {
                unreachable!()
            }
            fn page_may_match(&self, _ordinal: usize, _filter: &Filter) -> bool {
                false
            }
            fn page_key_bounds(&self, _ordinal: usize) -> (&str, &str) {
                unreachable!()
            }
            fn clusters(&self) -> Option<&[Cluster]> {
                None
            }
            fn hierarchical_l0_centers(&self) -> Option<&[Vec<f64>]> {
                Some(&self.l0_centers)
            }
            fn hierarchical_l0_count(&self) -> usize {
                self.l0_centers.len()
            }
            fn has_delta_overlay(&self) -> bool {
                self.has_delta_overlay.load(Ordering::SeqCst)
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                Some(s3v_index::Encoding::Int8)
            }
            async fn load_hierarchical_l1_partition(
                &self,
                _store: SnapshotReadRef<'_>,
                l0: usize,
            ) -> Result<Arc<HierarchicalL1Partition>> {
                self.l1_loads.fetch_add(1, Ordering::SeqCst);
                Ok(Arc::clone(&self.partitions[l0]))
            }
            async fn load_posting_filters(
                &self,
                _store: SnapshotReadRef<'_>,
                partition: &HierarchicalL1Partition,
            ) -> Result<Option<Arc<s3v_format::PostingFilterIndex>>> {
                self.pf_loads.fetch_add(1, Ordering::SeqCst);
                Ok(Some(Arc::clone(&self.posting_filters[partition.l0])))
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &s3v_proto::ObjectRef,
            ) -> Result<crate::snapshot::CentroidPageData> {
                unreachable!()
            }
            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &s3v_proto::ObjectRef,
                _: &crate::snapshot::SharedDecodedCentroidPageBudget,
            ) -> Result<crate::snapshot::CentroidPageData> {
                unreachable!()
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &s3v_proto::ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &s3v_proto::ObjectRef,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &s3v_proto::ObjectRef,
                _: Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
        }

        let id = IndexId {
            tenant: "t-cond".into(),
            index: "idx-cond".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let manifest = s3v_proto::ManifestRef {
            format_version: s3v_proto::FORMAT_VERSION,
            generation: 1,
            indexed_through: 100,
            object: s3v_proto::ObjectRef {
                key: "checkpoints/cond/manifest".into(),
                sha256: "c".repeat(64),
                bytes: 64,
            },
        };
        let page_ref = s3v_proto::ObjectRef {
            key: "page-0".into(),
            sha256: "d".repeat(64),
            bytes: 64,
        };
        let rows: Vec<VersionedDocument> = (0..4)
            .map(|i| {
                let mut doc = make_hier_doc(&format!("doc-{i}"), i as f32 * 0.1, 0, i + 1);
                doc.document
                    .metadata
                    .insert("tag".into(), serde_json::json!("alpha"));
                doc
            })
            .collect();
        let binding = s3v_format::PostingFilterLayoutBinding {
            index: &id,
            schema: &schema,
            l0: 0,
            watermark: 100,
            clusters: &[s3v_format::PostingFilterClusterBinding {
                row_count: rows.len() as u32,
                posting_pages: std::slice::from_ref(&page_ref),
                posting_row_offsets: &[0],
            }],
        };
        let layout_sha = s3v_format::compute_posting_filter_layout_sha256(&binding);
        let encoded_pf = s3v_format::encode_posting_filter_index(
            0,
            100,
            layout_sha,
            &[s3v_format::PostingFilterClusterInput {
                rows: &rows,
                posting_row_offsets: &[0],
            }],
            s3v_format::PostingFilterEncodeOptions::default(),
        )
        .unwrap()
        .unwrap();
        let pf_ref = s3v_format::PostingFilterRef {
            object: s3v_proto::ObjectRef {
                key: "pf-0".into(),
                sha256: "e".repeat(64),
                bytes: encoded_pf.len() as u64,
            },
            plaintext_bytes: encoded_pf.len() as u32,
            row_count: rows.len() as u32,
            layout_sha256: layout_sha,
        };
        let pf_index = Arc::new(
            s3v_format::decode_posting_filter_index(encoded_pf, 0, 100, layout_sha).unwrap(),
        );
        let partition = Arc::new(
            HierarchicalL1Partition::new(
                0,
                vec![Cluster {
                    center: vec![0.0, 0.0],
                    pages: vec![page_ref],
                    encoding: Some(s3v_index::Encoding::Int8),
                    rerank_pages: Vec::new(),
                    filter_terms: None,
                    filter_hints: None,
                    colocated_rerank: false,
                    columnar_rerank_meta: Vec::new(),
                    posting_row_offsets: vec![0],
                    rerank_range_descriptors: Vec::new(),
                }],
                Some(s3v_index::Encoding::Int8),
                false,
            )
            .with_posting_filters(Some(pf_ref)),
        );
        let view = Arc::new(CondCacheTestView {
            l0_centers: vec![vec![0.0, 0.0]],
            partitions: vec![partition],
            posting_filters: vec![pf_index],
            has_delta_overlay: std::sync::atomic::AtomicBool::new(false),
            l1_loads: AtomicUsize::new(0),
            pf_loads: AtomicUsize::new(0),
        });
        let make_cache = || {
            let mut c = SnapshotCache::new(
                4 * 1024 * 1024,
                Arc::new(CondCacheTestFactory {
                    view: Arc::clone(&view) as Arc<dyn ProtectedCheckpointView>,
                }),
                Arc::new(UnitObserver),
            );
            c.share_checkpoint_loads(true);
            c
        };
        let cond_cache = Arc::new(PartitionConditionCache::default());
        let wal_budget = crate::snapshot::SharedWalBatchBudget::new(Arc::new(UnitObserver));
        let cpu = Arc::new(Semaphore::new(2));
        let ws =
            SharedCompactWorkspaceBudget::with_capacity(4 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let filter = Filter::Eq {
            field: "tag".into(),
            value: serde_json::json!("absent"),
        };
        let query_vec = [0.0_f32, 0.0];
        let req = CentroidQuery {
            vector: &query_vec,
            top_k: 4,
            probes: 1,
            filter: Some(&filter),
        };
        let clean_snapshot = Snapshot {
            cursor: 100,
            schema: schema.clone(),
            wal_floor: 100,
            slot_cut: None,
            manifest: Some(manifest.clone()),
            wal: Vec::new(),
        };

        // Query 1 (cold SnapshotCache, cold PartitionConditionCache): loads L1 + S3PF,
        // proves partition 0 empty, and caches the proof.
        let cache1 = make_cache();
        let (hits1, _) = with_condition_cache(
            Arc::clone(&cond_cache),
            search_hierarchical_snapshot(
                &DeferredHierNoopStore,
                &id,
                &clean_snapshot,
                &cache1,
                &wal_budget,
                cpu.clone(),
                &ws,
                None,
                req,
                1,
                None,
            ),
        )
        .await
        .unwrap()
        .unwrap();
        assert!(hits1.is_empty());
        assert_eq!(view.l1_loads.load(Ordering::SeqCst), 1);
        assert_eq!(view.pf_loads.load(Ordering::SeqCst), 1);
        assert_eq!(cond_cache.stats().inserts, 1);
        assert_eq!(cond_cache.stats().misses, 1);

        // Query 2 (fresh cold SnapshotCache, warm PartitionConditionCache): skips L1 & S3PF
        // completely (0 GETs on hit).
        let cache2 = make_cache();
        let (hits2, _) = with_condition_cache(
            Arc::clone(&cond_cache),
            search_hierarchical_snapshot(
                &DeferredHierNoopStore,
                &id,
                &clean_snapshot,
                &cache2,
                &wal_budget,
                cpu.clone(),
                &ws,
                None,
                req,
                1,
                None,
            ),
        )
        .await
        .unwrap()
        .unwrap();
        assert!(hits2.is_empty());
        assert_eq!(
            view.l1_loads.load(Ordering::SeqCst),
            1,
            "condition cache hit must skip L1 partition fetch"
        );
        assert_eq!(
            view.pf_loads.load(Ordering::SeqCst),
            1,
            "condition cache hit must skip S3PF posting filter fetch"
        );
        assert_eq!(cond_cache.stats().hits, 1);

        // Query 3 (dirty overlay): bypasses condition cache cleanly.
        assert!(wal_overlay_empty_for_snapshot(
            &clean_snapshot,
            &CheckpointKey::new(id.clone(), schema.clone(), manifest.clone()),
            view.as_ref()
        ));
        let mut wal_dirty_snapshot = clean_snapshot.clone();
        wal_dirty_snapshot.cursor = 101;
        assert!(!wal_overlay_empty_for_snapshot(
            &wal_dirty_snapshot,
            &CheckpointKey::new(id.clone(), schema.clone(), manifest.clone()),
            view.as_ref()
        ));
        wal_dirty_snapshot.cursor = 100;
        wal_dirty_snapshot.wal.push(s3v_proto::WalRef {
            slot: Some(1),
            token: s3v_proto::CommitToken {
                first_sequence: 101,
                last_sequence: 101,
            },
            request_id: "req-101".into(),
            digest: "f".repeat(64),
            object: s3v_proto::ObjectRef {
                key: "wal/101".into(),
                sha256: "f".repeat(64),
                bytes: 16,
            },
        });
        assert!(!wal_overlay_empty_for_snapshot(
            &wal_dirty_snapshot,
            &CheckpointKey::new(id.clone(), schema.clone(), manifest.clone()),
            view.as_ref()
        ));

        view.has_delta_overlay.store(true, Ordering::SeqCst);
        let cache3 = make_cache();
        let _ = with_condition_cache(
            Arc::clone(&cond_cache),
            search_hierarchical_snapshot(
                &DeferredHierNoopStore,
                &id,
                &clean_snapshot,
                &cache3,
                &wal_budget,
                cpu,
                &ws,
                None,
                req,
                1,
                None,
            ),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(view.l1_loads.load(Ordering::SeqCst), 2);
        assert_eq!(cond_cache.stats().hits, 1);
        assert_eq!(cond_cache.stats().bypasses_wal_dirty, 1);
    }

    #[test]
    fn resolve_base_rerank_caps_implicit_override_at_encoding_default() {
        let cases = [
            (
                "filtered_exrabitq4_capped",
                Some(85),
                None,
                16,
                10,
                true,
                Some(16),
            ),
            (
                "filtered_exrabitq4_respects_topk",
                Some(85),
                None,
                16,
                24,
                true,
                Some(24),
            ),
            (
                "unfiltered_exrabitq4_unchanged",
                Some(48),
                None,
                16,
                10,
                false,
                Some(48),
            ),
            (
                "filtered_rabitq_keeps_lower_override",
                Some(85),
                None,
                128,
                10,
                true,
                Some(85),
            ),
            (
                "explicit_compact_uses_override",
                Some(40),
                Some(24),
                16,
                10,
                true,
                Some(40),
            ),
            (
                "no_override_preserves_explicit",
                None,
                Some(24),
                16,
                10,
                true,
                Some(24),
            ),
            ("no_override_no_explicit", None, None, 16, 10, true, None),
        ];
        for (name, ov, compact, default_r, top_k, filtered, expected) in cases {
            assert_eq!(
                resolve_base_rerank(ov, compact, default_r, top_k, filtered),
                expected,
                "case={name}"
            );
        }
    }

    #[tokio::test]
    async fn score_zero_match_overlay_offloads_only_at_or_above_overlay_threshold() {
        struct RerankObserver {
            events: std::sync::Mutex<Vec<(&'static str, &'static str)>>,
        }
        impl crate::snapshot::SnapshotObserver for RerankObserver {
            fn observe_checkpoint_load(&self, _: &'static str) {}
            fn observe_centroid_page_lookup(&self, _: bool) {}
            fn observe_centroid_page_read(&self, _: usize) {}
            fn observe_compact_page_read(&self, _: &'static str) {}
            fn observe_filtered_page_lookup(&self, _: bool) {}
            fn observe_centroid_query_route(&self, _: &'static str) {}
            fn observe_cpu_permit_event(&self, stage: &'static str, outcome: &'static str) {
                self.events.lock().unwrap().push((stage, outcome));
            }
        }
        let id = IndexId {
            tenant: "t-rerank".into(),
            index: "idx-rerank".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let key = CheckpointKey::new(
            id.clone(),
            schema.clone(),
            ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 0,
                object: ObjectRef {
                    key: "v1/tenants/t-rerank/indexes/idx-rerank/checkpoints/1/manifest".into(),
                    sha256: "1".repeat(64),
                    bytes: 64,
                },
            },
        );
        let snap = Snapshot {
            schema,
            cursor: 0,
            wal_floor: 0,
            manifest: Some(key.manifest.clone()),
            slot_cut: None,
            wal: Vec::new(),
        };
        let filter = Filter::Eq {
            field: "shard".into(),
            value: serde_json::json!(99),
        };
        let qvec = [1.0_f32, 0.0_f32];
        struct RerankZeroView;
        #[async_trait::async_trait]
        impl ProtectedCheckpointView for RerankZeroView {
            fn packed(&self) -> bool {
                true
            }
            fn has_delta_overlay(&self) -> bool {
                true
            }
            fn page_count(&self) -> usize {
                1
            }
            fn page_may_match(&self, _: usize, _: &Filter) -> bool {
                false
            }
            fn page_identity(&self, _: usize) -> crate::snapshot::CanonicalPageIdentity<'_> {
                unreachable!()
            }
            fn page_key_bounds(&self, _: usize) -> (&str, &str) {
                unreachable!()
            }
            fn clusters(&self) -> Option<&[Cluster]> {
                None
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                None
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &s3v_proto::ObjectRef,
            ) -> Result<crate::snapshot::CentroidPageData> {
                unreachable!()
            }
            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &s3v_proto::ObjectRef,
                _: &crate::snapshot::SharedDecodedCentroidPageBudget,
            ) -> Result<crate::snapshot::CentroidPageData> {
                unreachable!()
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &s3v_proto::ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &s3v_proto::ObjectRef,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &s3v_proto::ObjectRef,
                _: Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
        }
        struct RerankZeroFactory;
        #[async_trait::async_trait]
        impl crate::snapshot::ProtectedCheckpointFactory for RerankZeroFactory {
            async fn original(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &s3v_proto::IndexSchema,
                _: &s3v_proto::ManifestRef,
            ) -> Result<(Records, Option<crate::snapshot::TextArchiveData>)> {
                unreachable!()
            }
            async fn records(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &s3v_proto::IndexSchema,
                _: &s3v_proto::ManifestRef,
            ) -> Result<(Records, u64)> {
                unreachable!()
            }
            async fn keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &s3v_proto::IndexSchema,
                _: &s3v_proto::ManifestRef,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &s3v_proto::IndexSchema,
                _: &s3v_proto::ManifestRef,
                _: &str,
                _: usize,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn open_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &s3v_proto::IndexSchema,
                _: &s3v_proto::ManifestRef,
            ) -> Result<Arc<dyn ProtectedCheckpointView>> {
                Ok(Arc::new(RerankZeroView))
            }
        }
        let view = Arc::new(RerankZeroView);
        for (name, count, expected_rerank_events) in [
            ("inline_at_31", 31usize, 0usize),
            ("offload_at_32", 32usize, 1usize),
        ] {
            let obs = Arc::new(RerankObserver {
                events: std::sync::Mutex::new(Vec::new()),
            });
            let cache =
                SnapshotCache::new(4 * 1024 * 1024, Arc::new(RerankZeroFactory), obs.clone());
            let wal_budget = SharedWalBatchBudget::new(obs.clone());
            let ws = SharedCompactWorkspaceBudget::new(obs.clone());
            let mut records = Records::new();
            let mut changed = BTreeSet::new();
            for i in 0..count {
                let k = format!("s0__doc-{i:03}");
                let mut doc = make_hier_doc(&k, i as f32, 0, 99);
                doc.document
                    .metadata
                    .insert("shard".into(), serde_json::json!(99));
                records.insert(k.clone(), doc);
                changed.insert(k);
            }
            cache.delta_overlays.remember(
                key.clone(),
                crate::snapshot::replay_cache::ReplayOverlay { changed, records },
                1024 * count,
            );
            let out = score_zero_match_overlay(
                &DeferredHierNoopStore,
                &snap,
                &cache,
                &wal_budget,
                Arc::new(Semaphore::new(4)),
                &ws,
                &key,
                view.as_ref(),
                CentroidQuery {
                    vector: &qvec,
                    top_k: 5,
                    probes: 1,
                    filter: Some(&filter),
                },
                &filter,
                None,
            )
            .await
            .unwrap();
            assert_eq!(out.len(), 5, "case={name}");
            let events = obs.events.lock().unwrap().clone();
            let rerank_events = events.iter().filter(|(s, _)| *s == "rerank").count();
            assert_eq!(
                rerank_events, expected_rerank_events,
                "case={name} events={events:?}"
            );
        }
    }
}
