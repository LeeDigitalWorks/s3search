use super::{
    CheckpointKey, CheckpointPageKeyRef, ProtectedCheckpointView, ProtectedView, SnapshotCache,
    SnapshotReadRef, TrackedArc,
};
use crate::{CentroidQuery, Result};
use s3v_filter::Filter;
use s3v_index::{centroid_blocks::Cluster, coordinates, squared_distance};
use s3v_proto::{IndexId, MAX_BATCH_BYTES, Snapshot};
use serde::{Deserialize, Serialize};

const PACKED_SMALL_ELIGIBLE_ROWS_THRESHOLD: u64 = 256;
const PACKED_SMALL_SCORE_WORK_LIMIT: u64 = 1_048_576;
const PACKED_RESIDENT_SCORE_WORK_LIMIT: u64 = 4_194_304;
const HIERARCHICAL_RESIDENT_PACKED_PAGE_LIMIT: usize = 4;
const HIERARCHICAL_RESIDENT_PACKED_ROWS_LIMIT: u64 = 1024;

const COST_COLD_GET_US: u64 = 25_000;
const COST_COLD_BYTE_DIVISOR: u64 = 32;
const COST_RESIDENT_PAGE_US: u64 = 80;
const COST_RANGE_READ_US: u64 = 12_000;
const COST_SCORE_WORK_DIVISOR: u64 = 4_000;

/// Test/replay override forcing filtered query route selection while keeping shadow planning active.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilteredPlanOverride {
    ForceExact,
    ForceAnn,
}

tokio::task_local! {
    static FILTERED_PLAN_OVERRIDE: FilteredPlanOverride;
}

/// Scope a [`FilteredPlanOverride`] to `future` for replay/comparison tests.
#[doc(hidden)]
pub fn with_filtered_plan_override<F: std::future::Future>(
    mode: FilteredPlanOverride,
    future: F,
) -> impl std::future::Future<Output = F::Output> {
    FILTERED_PLAN_OVERRIDE.scope(mode, future)
}

#[doc(hidden)]
pub fn active_filtered_plan_override() -> Option<FilteredPlanOverride> {
    FILTERED_PLAN_OVERRIDE.try_with(|mode| *mode).ok()
}

/// Deterministic shadow cost comparison between packed exact scan and ANN execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CostModelEstimate {
    pub packed_cost_us: u64,
    pub ann_cost_us: u64,
    pub packed_range_read_cost_us: u64,
    pub ann_range_read_cost_us: u64,
    pub proposed: QueryRouteDecision,
}

impl CostModelEstimate {
    fn estimate_route_cost_us(est: QueryRouteEstimate, range_read_cost_us: u64) -> u64 {
        let cold_data_pages = est.cold_gets.min(est.pages);
        let cold_bytes = if est.pages > 0 {
            ((est.bytes as u128).saturating_mul(cold_data_pages as u128) / (est.pages as u128))
                .saturating_add(est.object_bytes.saturating_sub(est.bytes) as u128)
        } else {
            est.object_bytes as u128
        };
        let cold_get_us = (est.cold_gets as u64).saturating_mul(COST_COLD_GET_US);
        let cold_xfer_us = (cold_bytes as u64) / COST_COLD_BYTE_DIVISOR;
        let resident_us = (est.resident_pages as u64).saturating_mul(COST_RESIDENT_PAGE_US);
        let score_us = est.estimated_score_work / COST_SCORE_WORK_DIVISOR;
        cold_get_us
            .saturating_add(cold_xfer_us)
            .saturating_add(resident_us)
            .saturating_add(range_read_cost_us)
            .saturating_add(score_us)
    }

    pub fn from_estimates(
        packed: QueryRouteEstimate,
        ann: QueryRouteEstimate,
        ann_range_reads: usize,
    ) -> Self {
        let packed_range_read_cost_us = 0;
        let ann_range_read_cost_us = (ann_range_reads as u64).saturating_mul(COST_RANGE_READ_US);
        let packed_cost_us = Self::estimate_route_cost_us(packed, packed_range_read_cost_us);
        let ann_cost_us = Self::estimate_route_cost_us(ann, ann_range_read_cost_us);
        let proposed = if packed.pages == 0 || packed_cost_us <= ann_cost_us {
            QueryRouteDecision::PackedExact
        } else {
            QueryRouteDecision::FilteredAnn
        };
        Self {
            packed_cost_us,
            ann_cost_us,
            packed_range_read_cost_us,
            ann_range_read_cost_us,
            proposed,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QueryRouteDecision {
    PackedExact,
    FilteredAnn,
    UnfilteredAnn,
    FallbackSafe,
}

impl QueryRouteDecision {
    pub const LABELS: [&'static str; 4] = [
        "packed_exact",
        "filtered_ann",
        "unfiltered_ann",
        "fallback_safe",
    ];

    pub const fn as_str(self) -> &'static str {
        Self::LABELS[self as usize]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QueryRouteChoiceReason {
    Unfiltered,
    PackedZeroPages,
    PackedResidentExact,
    PackedCheaperThanAnn,
    AnnResidentOrCheaper,
    MissingStatsFallback,
}

impl QueryRouteChoiceReason {
    pub const LABELS: [&'static str; 6] = [
        "unfiltered",
        "packed_zero_pages",
        "packed_resident_exact",
        "packed_cheaper_than_ann",
        "ann_resident_or_cheaper",
        "missing_stats_fallback",
    ];

    pub const fn as_str(self) -> &'static str {
        Self::LABELS[self as usize]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryRouteEstimate {
    /// Upper bound on eligible rows in the estimated pages and the live WAL tail.
    /// Page summaries cannot give the actual number of rows matching a filter.
    pub eligible_rows_upper_bound: u64,
    pub pages: usize,
    pub bytes: u64,
    /// Cold reads for the estimated data pages and WAL, after opening the directory.
    pub object_gets: usize,
    pub object_bytes: u64,
    /// How many of `pages` are currently resident in the snapshot cache.
    pub resident_pages: usize,
    /// Estimated un-cached object GETs (`pages - resident_pages + wal_gets`).
    pub cold_gets: usize,
    /// Estimated scoring work (`eligible_rows_upper_bound * dimension`).
    pub estimated_score_work: u64,
}

#[derive(Serialize)]
pub struct FilteredQueryPlan<'query> {
    pub packed: Option<QueryRouteEstimate>,
    /// Initial ANN probe window. Empty-group replacement and underfill can add work.
    pub ann: Option<QueryRouteEstimate>,
    pub decision: QueryRouteDecision,
    pub reason: QueryRouteChoiceReason,
    pub shadow_cost: Option<CostModelEstimate>,
    #[serde(skip)]
    view: Option<(CheckpointKey, TrackedArc<ProtectedView>)>,
    #[serde(skip)]
    chosen_without_ranking: bool,
    #[serde(skip)]
    ranking: Option<(CentroidQuery<'query>, Vec<usize>)>,
}

impl FilteredQueryPlan<'_> {
    pub fn decision(&self) -> QueryRouteDecision {
        self.decision
    }

    pub fn reason(&self) -> QueryRouteChoiceReason {
        self.reason
    }

    pub fn shadow_decision(&self) -> Option<QueryRouteDecision> {
        self.shadow_cost.map(|cost| cost.proposed)
    }

    /// Return the wire-safe planner decision, reason, and estimates without internal view/ranking state.
    pub fn to_explain_snapshot(
        &self,
    ) -> (
        QueryRouteDecision,
        QueryRouteChoiceReason,
        super::explain::ExplainEstimates,
    ) {
        (
            self.decision,
            self.reason,
            super::explain::ExplainEstimates {
                packed: self.packed,
                ann: self.ann,
                shadow_cost: self.shadow_cost,
            },
        )
    }

    /// Prefer packed when the planner selected `PackedExact`, proved packed
    /// cheaper without ranking, or on fallback when `cheaper_packed` holds.
    pub fn prefer_packed(&self) -> bool {
        if let Some(override_mode) = active_filtered_plan_override() {
            return matches!(override_mode, FilteredPlanOverride::ForceExact);
        }
        matches!(self.decision, QueryRouteDecision::PackedExact)
            || self.chosen_without_ranking
            || (matches!(self.decision, QueryRouteDecision::FallbackSafe)
                && self
                    .packed
                    .zip(self.ann)
                    .is_some_and(|(packed, ann)| cheaper_packed(packed, ann.pages, ann.bytes)))
    }

    pub(super) fn view(&self, key: &CheckpointKey) -> Option<&ProtectedView> {
        self.view
            .as_ref()
            .filter(|(planned, _)| planned == key)
            .map(|(_, view)| view.as_ref())
    }

    pub(super) fn centroid_view(&self, key: &CheckpointKey) -> Option<&ProtectedView> {
        if self.chosen_without_ranking {
            return None;
        }
        self.view(key)
    }

    pub(super) fn ranked_ordinals(
        &self,
        key: &CheckpointKey,
        request: CentroidQuery<'_>,
    ) -> Option<&[usize]> {
        self.view(key)?;
        let (planned, ordinals) = self.ranking.as_ref()?;
        let (Some(planned_filter), Some(filter)) = (planned.filter, request.filter) else {
            return None;
        };
        // Ordinals index the retained directory, and their order was computed
        // from these immutable query inputs. Require their original borrows.
        (std::ptr::eq(planned.vector, request.vector)
            && std::ptr::eq(planned_filter, filter)
            && planned.probes == request.probes
            && planned.top_k == request.top_k)
            .then_some(ordinals.as_slice())
    }
}

fn cheaper_packed(packed: QueryRouteEstimate, ann_pages: usize, ann_bytes: u64) -> bool {
    packed.pages <= ann_pages
        && packed.bytes <= ann_bytes
        && (packed.pages < ann_pages || packed.bytes < ann_bytes)
}

fn initial_postings_lower_bound(
    clusters: &[Cluster],
    filter: &Filter,
    probes: usize,
) -> (usize, usize, u64) {
    // The first window reads every page in min(probes, eligible groups).
    // Independently summing the cheapest groups in each dimension bounds
    // every possible ranking. Ignore coordinates and equal WAL costs.
    let mut groups: Vec<_> = clusters
        .iter()
        .filter(|cluster| cluster.may_match(filter))
        .map(|cluster| {
            (
                cluster.pages.len(),
                cluster.pages.iter().map(|page| page.bytes).sum::<u64>(),
            )
        })
        .collect();
    groups.sort_unstable_by_key(|&(pages, _)| pages);
    let pages = groups.iter().take(probes).map(|&(pages, _)| pages).sum();
    groups.sort_unstable_by_key(|&(_, bytes)| bytes);
    let bytes = groups.iter().take(probes).map(|&(_, bytes)| bytes).sum();
    (groups.len(), pages, bytes)
}

fn clusters_eligible_rows_upper_bound<'a>(
    clusters: impl IntoIterator<Item = &'a Cluster>,
    filter: &Filter,
) -> Option<u64> {
    clusters.into_iter().try_fold(0_u64, |acc, cluster| {
        Some(acc.saturating_add(cluster.eligible_rows_upper_bound(filter)?))
    })
}

pub(super) fn rank_postings<T>(
    metric: s3v_proto::Metric,
    vector: &[f32],
    clusters: &mut [T],
    center: impl Fn(&T) -> &[f64],
) {
    let vector = coordinates(metric, vector);
    clusters.sort_by_cached_key(|cluster| squared_distance(center(cluster), &vector).to_bits());
}

pub(super) fn clamp_probes(directory: &dyn ProtectedCheckpointView, probes: usize) -> usize {
    probes.min(if directory.scaled_flat() {
        s3v_format::layout::MAX_SCALED_FLAT_CLUSTERS
    } else {
        s3v_index::MAX_CLUSTERS
    })
}

fn count_resident_all_packed_pages(
    cache: &SnapshotCache,
    key: &CheckpointKey,
    directory: &dyn ProtectedCheckpointView,
) -> usize {
    if cache.packed_pages.len() == 0 {
        return 0;
    }
    (0..directory.page_count())
        .filter(|&ordinal| {
            let page = directory.page_identity(ordinal);
            cache.packed_pages.peek_exists_ref(&CheckpointPageKeyRef {
                checkpoint: key,
                object: page.object.as_ref(),
            })
        })
        .count()
}

fn count_resident_ann_pages<'a>(
    cache: &SnapshotCache,
    key: &CheckpointKey,
    compact: bool,
    clusters: impl IntoIterator<Item = &'a Cluster>,
) -> usize {
    let target = if compact {
        &cache.compact_candidates
    } else {
        // Non-compact postings are cached in `centroid_pages`.
        return if cache.centroid_pages.len() == 0 {
            0
        } else {
            clusters
                .into_iter()
                .flat_map(|cluster| &cluster.pages)
                .filter(|&object| {
                    cache.centroid_pages.peek_exists_ref(&CheckpointPageKeyRef {
                        checkpoint: key,
                        object,
                    })
                })
                .count()
        };
    };
    if target.len() == 0 {
        return 0;
    }
    clusters
        .into_iter()
        .flat_map(|cluster| &cluster.pages)
        .filter(|&object| {
            target.peek_exists_ref(&CheckpointPageKeyRef {
                checkpoint: key,
                object,
            })
        })
        .count()
}

fn decide_packed_vs_ann(
    packed: QueryRouteEstimate,
    ann: QueryRouteEstimate,
) -> (QueryRouteDecision, QueryRouteChoiceReason) {
    if packed.pages == 0 {
        return (
            QueryRouteDecision::PackedExact,
            QueryRouteChoiceReason::PackedZeroPages,
        );
    }
    let packed_pages_resident = packed.resident_pages == packed.pages;
    if packed.cold_gets == 0 {
        if (ann.cold_gets > 0 && packed.estimated_score_work <= PACKED_RESIDENT_SCORE_WORK_LIMIT)
            || cheaper_packed(packed, ann.pages, ann.bytes)
            || (packed.eligible_rows_upper_bound <= PACKED_SMALL_ELIGIBLE_ROWS_THRESHOLD
                && packed.estimated_score_work <= PACKED_SMALL_SCORE_WORK_LIMIT
                && packed.pages <= ann.pages)
        {
            return (
                QueryRouteDecision::PackedExact,
                QueryRouteChoiceReason::PackedResidentExact,
            );
        }
        return (
            QueryRouteDecision::FilteredAnn,
            QueryRouteChoiceReason::AnnResidentOrCheaper,
        );
    }
    if packed.cold_gets <= ann.cold_gets {
        if packed_pages_resident
            && packed.cold_gets < ann.cold_gets
            && packed.estimated_score_work <= PACKED_RESIDENT_SCORE_WORK_LIMIT
        {
            return (
                QueryRouteDecision::PackedExact,
                QueryRouteChoiceReason::PackedResidentExact,
            );
        }
        if cheaper_packed(packed, ann.pages, ann.bytes)
            || (packed.cold_gets < ann.cold_gets
                && packed.pages <= ann.pages
                && packed.estimated_score_work <= PACKED_RESIDENT_SCORE_WORK_LIMIT)
            || (packed.eligible_rows_upper_bound <= PACKED_SMALL_ELIGIBLE_ROWS_THRESHOLD
                && packed.estimated_score_work <= PACKED_SMALL_SCORE_WORK_LIMIT)
        {
            return (
                QueryRouteDecision::PackedExact,
                QueryRouteChoiceReason::PackedCheaperThanAnn,
            );
        }
    }
    (
        QueryRouteDecision::FilteredAnn,
        QueryRouteChoiceReason::AnnResidentOrCheaper,
    )
}

#[allow(clippy::too_many_arguments)]
fn cached_hierarchical_ann_estimate(
    directory: &dyn ProtectedCheckpointView,
    cache: &SnapshotCache,
    key: &CheckpointKey,
    metric: s3v_proto::Metric,
    request: CentroidQuery<'_>,
    filter: &Filter,
    estimate_ann: impl Fn(
        &dyn ProtectedCheckpointView,
        usize,
        u64,
        Option<u64>,
        usize,
    ) -> QueryRouteEstimate,
) -> Option<QueryRouteEstimate> {
    let l0_len = directory.hierarchical_l0_centers_len();
    if l0_len == 0 || request.probes == 0 {
        return None;
    }
    let initial_l0 = super::hierarchical_search::active_l0_probes(None).min(l0_len);
    let l0_order = if let Some(flat) = directory.hierarchical_l0_centers_f32() {
        flat.rank(metric, request.vector, l0_len)
            .unwrap_or_else(|| flat.rank_f64_fallback(metric, request.vector, l0_len))
    } else {
        let l0_centers = directory.hierarchical_l0_centers()?;
        s3v_index::rank_centers(metric, l0_centers, request.vector, l0_len)
    };
    let initial_l0 = initial_l0.min(l0_order.len());
    if initial_l0 == 0 {
        return None;
    }
    let mut partitions = Vec::with_capacity(initial_l0);
    for &l0 in &l0_order[..initial_l0] {
        partitions.push(cache.cached_hierarchical_l1_partition(key, l0)?);
    }
    let is_compact = directory.compact_encoding().is_some()
        || partitions
            .iter()
            .any(|partition| partition.compact_encoding.is_some());
    let mut eligible: Vec<&Cluster> = partitions
        .iter()
        .flat_map(|partition| &partition.clusters)
        .filter(|cluster| cluster.may_match(filter))
        .collect();
    rank_postings(metric, request.vector, &mut eligible, |cluster| {
        &cluster.center
    });
    let probe_limit = request
        .probes
        .min(s3v_format::layout::MAX_TREE_PACKED_RECORD_PAGES);
    let selected = &eligible[..eligible.len().min(probe_limit)];
    let hinted_rows = clusters_eligible_rows_upper_bound(selected.iter().copied(), filter);
    let (pages, bytes) = selected
        .iter()
        .flat_map(|cluster| &cluster.pages)
        .fold((0_usize, 0_u64), |(pages, bytes), page| {
            (pages + 1, bytes.saturating_add(page.bytes))
        });
    let resident_pages = count_resident_ann_pages(cache, key, is_compact, selected.iter().copied());
    Some(estimate_ann(
        directory,
        pages,
        bytes,
        hinted_rows,
        resident_pages,
    ))
}

fn compute_shadow_cost(
    plan: &FilteredQueryPlan<'_>,
    directory: &dyn ProtectedCheckpointView,
    top_k: usize,
) -> Option<CostModelEstimate> {
    if let (Some(packed), Some(ann)) = (plan.packed, plan.ann) {
        let range_reads = if (directory.compact_encoding().is_some()
            || directory.has_hierarchical_l0_centers())
            && ann.pages > 0
            && ann.cold_gets > 0
        {
            top_k
                .min(usize::try_from(ann.eligible_rows_upper_bound).unwrap_or(usize::MAX))
                .clamp(1, ann.pages.clamp(1, 16))
        } else {
            0
        };
        return Some(CostModelEstimate::from_estimates(packed, ann, range_reads));
    }
    if let Some(packed) = plan.packed
        && packed.pages == 0
    {
        return Some(CostModelEstimate {
            packed_cost_us: CostModelEstimate::estimate_route_cost_us(packed, 0),
            ann_cost_us: CostModelEstimate::estimate_route_cost_us(packed, 0),
            packed_range_read_cost_us: 0,
            ann_range_read_cost_us: 0,
            proposed: QueryRouteDecision::PackedExact,
        });
    }
    None
}

/// Inspect only the already bounded, authenticated metadata associated with
/// the caller's pinned cut. Keep the open directory for the selected reader.
#[inline]
fn record_plan_if_active(plan: &FilteredQueryPlan<'_>) {
    if super::explain::is_active() {
        let (decision, reason, estimates) = plan.to_explain_snapshot();
        super::explain::record_plan_and_estimates(decision, reason, estimates);
    }
}

/// Inspect only the already bounded, authenticated metadata associated with
/// the caller's pinned cut. Keep the open directory for the selected reader.
pub async fn plan_filtered_query<'query>(
    blobs: SnapshotReadRef<'_>,
    id: &IndexId,
    snapshot: &Snapshot,
    cache: &SnapshotCache,
    request: CentroidQuery<'query>,
) -> Result<FilteredQueryPlan<'query>> {
    crate::validate_snapshot_membership(snapshot)?;
    let Some(filter) = request.filter else {
        let plan = FilteredQueryPlan {
            packed: None,
            ann: None,
            decision: QueryRouteDecision::UnfilteredAnn,
            reason: QueryRouteChoiceReason::Unfiltered,
            shadow_cost: None,
            view: None,
            chosen_without_ranking: false,
            ranking: None,
        };
        record_plan_if_active(&plan);
        return Ok(plan);
    };
    let mut plan = FilteredQueryPlan {
        packed: None,
        ann: None,
        decision: QueryRouteDecision::FallbackSafe,
        reason: QueryRouteChoiceReason::MissingStatsFallback,
        shadow_cost: None,
        view: None,
        chosen_without_ranking: false,
        ranking: None,
    };
    let Some(manifest) = &snapshot.manifest else {
        record_plan_if_active(&plan);
        return Ok(plan);
    };
    let key = CheckpointKey::new(id.clone(), snapshot.schema.clone(), manifest.clone());
    let (planning_view, dir_gen_before) = cache
        .canonical_view_for_planning_at_gen(blobs, &key)
        .await?;
    let directory = planning_view.as_ref();
    let mut wal_gets = 0;
    let mut wal_bytes = 0_u64;
    for wal in snapshot
        .wal
        .iter()
        .filter(|wal| wal.token.last_sequence > manifest.indexed_through)
    {
        wal_gets += 1;
        wal_bytes = wal_bytes.saturating_add(wal.object.bytes);
    }
    let wal_rows = snapshot.cursor.saturating_sub(manifest.indexed_through);
    let dim = snapshot.schema.dimension as u64;
    // A frame must contain all its float32 values, even if its header is
    // ignored. The resulting row count deliberately overestimates eligibility.
    let minimum_row_bytes = dim.saturating_mul(size_of::<f32>() as u64).max(1);
    let estimate = |pages: usize, bytes: u64, row_bytes: u64, resident_pages: usize| {
        let resident_pages = resident_pages.min(pages);
        let eligible_rows_upper_bound = (row_bytes / minimum_row_bytes)
            .saturating_add(wal_rows)
            .min(snapshot.cursor);
        QueryRouteEstimate {
            eligible_rows_upper_bound,
            pages,
            bytes,
            object_gets: pages + wal_gets,
            object_bytes: bytes.saturating_add(wal_bytes),
            resident_pages,
            cold_gets: pages
                .saturating_sub(resident_pages)
                .saturating_add(wal_gets),
            estimated_score_work: eligible_rows_upper_bound.saturating_mul(dim),
        }
    };
    let estimate_ann = |directory: &dyn ProtectedCheckpointView,
                        pages: usize,
                        bytes: u64,
                        hinted_rows: Option<u64>,
                        resident_pages: usize| {
        // Stored posting bytes may be compressed. Bound plaintext using the
        // decoder's per-page limit and the reader's aggregate byte limit.
        let plaintext = (pages as u64)
            .saturating_mul(MAX_BATCH_BYTES as u64)
            .min(directory.full_precision_posting_byte_limit());
        let mut route = estimate(pages, bytes, plaintext, resident_pages);
        if let Some(rows) = hinted_rows {
            route.eligible_rows_upper_bound = route
                .eligible_rows_upper_bound
                .min(rows.saturating_add(wal_rows))
                .min(snapshot.cursor);
            route.estimated_score_work = route.eligible_rows_upper_bound.saturating_mul(dim);
        }
        route
    };
    if directory.packed() {
        let compiled = s3v_format::checkpoint::CompiledPageFilter::compile(filter);
        let check_packed_cache = cache.packed_pages.len() > 0;
        let packed = if compiled.is_always_true() {
            directory
                .packed_totals()
                .map(|(pages, bytes, plaintext)| {
                    (
                        pages,
                        bytes,
                        plaintext,
                        count_resident_all_packed_pages(cache, &key, directory.as_ref()),
                    )
                })
                .or_else(|| {
                    (0..directory.page_count()).try_fold(
                        (0_usize, 0_u64, 0_u64, 0_usize),
                        |(pages, bytes, plaintext, resident), ordinal| {
                            let page = directory.page_identity(ordinal);
                            page.summary?;
                            let hit = check_packed_cache
                                && cache.packed_pages.peek_exists_ref(&CheckpointPageKeyRef {
                                    checkpoint: &key,
                                    object: page.object.as_ref(),
                                });
                            Some((
                                pages + 1,
                                bytes.saturating_add(page.object.bytes),
                                plaintext.saturating_add(page.bytes),
                                resident + usize::from(hit),
                            ))
                        },
                    )
                })
        } else if directory
            .aggregate_page_filter()
            .is_some_and(|agg| !compiled.may_match(agg))
        {
            Some((0, 0_u64, 0_u64, 0_usize))
        } else {
            let has_ann_index =
                directory.clusters().is_some() || directory.has_hierarchical_l0_centers();
            let max_exact_scan_pages = request
                .probes
                .max(HIERARCHICAL_RESIDENT_PACKED_PAGE_LIMIT)
                .saturating_mul(4)
                .max(64);
            let mut acc = Some((0_usize, 0_u64, 0_u64, 0_usize));
            for ordinal in 0..directory.page_count() {
                let may_match = if let Some(bits) = directory.page_filter_bits(ordinal) {
                    compiled.may_match(bits)
                } else {
                    let page = directory.page_identity(ordinal);
                    if page.summary.is_some() {
                        directory.page_may_match(ordinal, filter)
                    } else {
                        acc = None;
                        break;
                    }
                };
                if may_match {
                    let page = directory.page_identity(ordinal);
                    let hit = check_packed_cache
                        && cache.packed_pages.peek_exists_ref(&CheckpointPageKeyRef {
                            checkpoint: &key,
                            object: page.object.as_ref(),
                        });
                    if let Some((pages, bytes, plaintext, resident)) = acc.as_mut() {
                        *pages += 1;
                        *bytes = bytes.saturating_add(page.object.bytes);
                        *plaintext = plaintext.saturating_add(page.bytes);
                        *resident += usize::from(hit);
                        if request.probes > 0 && has_ann_index && *pages > max_exact_scan_pages {
                            acc = None;
                            break;
                        }
                    }
                }
            }
            acc
        };
        plan.packed = packed
            .map(|(pages, bytes, plaintext, resident)| estimate(pages, bytes, plaintext, resident));
    }
    if plan.packed.is_some_and(|packed| packed.pages == 0) {
        plan.decision = QueryRouteDecision::PackedExact;
        plan.reason = QueryRouteChoiceReason::PackedZeroPages;
        plan.chosen_without_ranking = true;
        plan.shadow_cost = compute_shadow_cost(&plan, directory.as_ref(), request.top_k);
        plan.view = Some((key, planning_view));
        record_plan_if_active(&plan);
        return Ok(plan);
    }
    if request.probes > 0
        && directory.scaled_flat()
        && directory.clusters().is_none()
        && let (Some(packed), Some(clusters)) = (plan.packed, directory.posting_metadata())
    {
        let probes = clamp_probes(directory.as_ref(), request.probes);
        let (groups, pages, bytes) = initial_postings_lower_bound(clusters, filter, probes);
        if groups <= probes {
            // When the window contains every eligible group, the bound is its
            // exact footprint even though no distance ranking was needed.
            let hinted_rows = clusters_eligible_rows_upper_bound(
                clusters.iter().filter(|cluster| cluster.may_match(filter)),
                filter,
            );
            let resident = count_resident_ann_pages(
                cache,
                &key,
                directory.compact_encoding().is_some(),
                clusters.iter().filter(|cluster| cluster.may_match(filter)),
            );
            let ann = estimate_ann(directory.as_ref(), pages, bytes, hinted_rows, resident);
            let (decision, reason) = decide_packed_vs_ann(packed, ann);
            if decision == QueryRouteDecision::PackedExact {
                plan.ann = Some(ann);
                plan.decision = decision;
                plan.reason = reason;
                plan.chosen_without_ranking = true;
                plan.shadow_cost = compute_shadow_cost(&plan, directory.as_ref(), request.top_k);
                plan.view = Some((key, planning_view));
                record_plan_if_active(&plan);
                return Ok(plan);
            }
        } else if cheaper_packed(packed, pages, bytes)
            && (packed.cold_gets <= wal_gets || cache.centroid_pages.budget == 0)
        {
            plan.decision = QueryRouteDecision::PackedExact;
            plan.reason = if packed.cold_gets == 0 {
                QueryRouteChoiceReason::PackedResidentExact
            } else {
                QueryRouteChoiceReason::PackedCheaperThanAnn
            };
            plan.chosen_without_ranking = true;
            plan.shadow_cost = compute_shadow_cost(&plan, directory.as_ref(), request.top_k);
            plan.view = Some((key, planning_view));
            record_plan_if_active(&plan);
            return Ok(plan);
        }
    }
    if request.probes > 0
        && let Some(packed) = plan.packed
    {
        let has_l0 = directory.has_hierarchical_l0_centers();
        let l0_count = if has_l0 {
            directory.hierarchical_l0_centers_len()
        } else {
            directory.hierarchical_l0_count()
        };
        let small_vs_l0 = packed.pages <= 2 && l0_count > packed.pages;
        let resident_small_packed = packed.cold_gets == 0
            && packed.pages <= HIERARCHICAL_RESIDENT_PACKED_PAGE_LIMIT
            && packed.eligible_rows_upper_bound <= HIERARCHICAL_RESIDENT_PACKED_ROWS_LIMIT;
        if (has_l0 || l0_count > 0) && (small_vs_l0 || resident_small_packed) {
            plan.decision = QueryRouteDecision::PackedExact;
            plan.reason = if packed.cold_gets == 0 {
                QueryRouteChoiceReason::PackedResidentExact
            } else {
                QueryRouteChoiceReason::PackedCheaperThanAnn
            };
            plan.chosen_without_ranking = true;
            plan.shadow_cost = compute_shadow_cost(&plan, directory.as_ref(), request.top_k);
            plan.view = Some((key, planning_view));
            record_plan_if_active(&plan);
            return Ok(plan);
        }
    }
    let directory = cache
        .centroid_directory_from_view_at_gen(
            blobs,
            &key,
            Some((planning_view.as_ref().clone(), dir_gen_before)),
        )
        .await?;
    let directory_guard = directory;
    let directory = directory_guard.as_ref();
    if request.probes > 0
        && directory.compact_encoding().is_none()
        && let Some(clusters) = directory.clusters()
    {
        let mut ranked: Vec<_> = clusters
            .iter()
            .enumerate()
            .filter(|(_, cluster)| cluster.may_match(filter))
            .collect();
        rank_postings(
            snapshot.schema.metric,
            request.vector,
            &mut ranked,
            |(_, cluster)| &cluster.center,
        );
        let probe_limit = clamp_probes(directory.as_ref(), request.probes);
        let hinted_rows = clusters_eligible_rows_upper_bound(
            ranked.iter().take(probe_limit).map(|&(_, cluster)| cluster),
            filter,
        );
        let (pages, bytes) = ranked
            .iter()
            .take(probe_limit)
            .flat_map(|(_, cluster)| &cluster.pages)
            .fold((0, 0_u64), |(pages, bytes), page| {
                (pages + 1, bytes.saturating_add(page.bytes))
            });
        let resident = count_resident_ann_pages(
            cache,
            &key,
            false,
            ranked.iter().take(probe_limit).map(|&(_, cluster)| cluster),
        );
        plan.ann = Some(estimate_ann(
            directory.as_ref(),
            pages,
            bytes,
            hinted_rows,
            resident,
        ));
        plan.ranking = Some((
            request,
            ranked.into_iter().map(|(ordinal, _)| ordinal).collect(),
        ));
    } else if request.probes > 0 && directory.has_hierarchical_l0_centers() {
        plan.ann = cached_hierarchical_ann_estimate(
            directory.as_ref(),
            cache,
            &key,
            snapshot.schema.metric,
            request,
            filter,
            estimate_ann,
        );
    }
    if let (Some(packed), Some(ann)) = (plan.packed, plan.ann) {
        let (decision, reason) = decide_packed_vs_ann(packed, ann);
        plan.decision = decision;
        plan.reason = reason;
    } else {
        plan.decision = QueryRouteDecision::FallbackSafe;
        plan.reason = QueryRouteChoiceReason::MissingStatsFallback;
    }
    plan.shadow_cost = compute_shadow_cost(&plan, directory.as_ref(), request.top_k);
    plan.view = Some((key, directory_guard));
    record_plan_if_active(&plan);
    Ok(plan)
}

#[cfg(test)]
mod tests {
    use super::super::{CheckpointPageKey, SnapshotRead};
    use super::*;
    use s3v_proto::ObjectRef;
    use std::sync::Arc;

    #[test]
    fn posting_distance_ties_keep_directory_order() {
        let mut postings = [(4, [-2.0]), (2, [2.0]), (5, [0.0]), (1, [-2.0])];
        rank_postings(
            s3v_proto::Metric::Euclidean,
            &[0.0],
            &mut postings,
            |(_, center)| center,
        );
        assert_eq!(postings.map(|(ordinal, _)| ordinal), [5, 4, 2, 1]);
    }

    #[test]
    fn initial_ann_bounds_never_exceed_any_small_initial_window() {
        let shapes = [(0_usize, 0_u64), (1, 9), (3, 24)];
        let filter = Filter::Eq {
            field: "absent".into(),
            value: true.into(),
        };
        for encoded in 0..shapes.len().pow(4) {
            let mut selector = encoded;
            let footprints: Vec<_> = (0..4)
                .map(|_| {
                    let footprint = shapes[selector % shapes.len()];
                    selector /= shapes.len();
                    footprint
                })
                .collect();
            let clusters: Vec<_> = footprints
                .iter()
                .map(|&(page_count, bytes)| Cluster {
                    center: Vec::new(),
                    encoding: None,
                    rerank_pages: Vec::new(),
                    pages: (0..page_count)
                        .map(|page| ObjectRef {
                            key: format!("page-{page}"),
                            sha256: "0".repeat(64),
                            bytes: bytes / page_count.max(1) as u64,
                        })
                        .collect(),
                    filter_terms: None,
                    filter_hints: None,
                    colocated_rerank: false,
                    columnar_rerank_meta: Vec::new(),
                    posting_row_offsets: Vec::new(),
                    rerank_range_descriptors: Vec::new(),
                })
                .collect();
            for probes in 0..=clusters.len() + 1 {
                let (groups, pages, bytes) =
                    initial_postings_lower_bound(&clusters, &filter, probes);
                assert_eq!(groups, clusters.len());
                let selected = probes.min(clusters.len());
                for mask in 0_u32..1 << clusters.len() {
                    if mask.count_ones() as usize != selected {
                        continue;
                    }
                    let (actual_pages, actual_bytes) = clusters.iter().enumerate().fold(
                        (0_usize, 0_u64),
                        |(pages, bytes), (ordinal, cluster)| {
                            if mask & (1 << ordinal) == 0 {
                                (pages, bytes)
                            } else {
                                (
                                    pages + cluster.pages.len(),
                                    bytes
                                        + cluster
                                            .pages
                                            .iter()
                                            .map(|object| object.bytes)
                                            .sum::<u64>(),
                                )
                            }
                        },
                    );
                    assert!(
                        pages <= actual_pages,
                        "page bound {pages} exceeded {actual_pages}: {footprints:?}, probes={probes}, mask={mask}"
                    );
                    assert!(
                        bytes <= actual_bytes,
                        "byte bound {bytes} exceeded {actual_bytes}: {footprints:?}, probes={probes}, mask={mask}"
                    );
                }
            }
        }
    }

    #[test]
    fn cheaper_packed_plan_requires_a_known_improvement_without_a_regression() {
        let estimate = |pages, bytes| QueryRouteEstimate {
            eligible_rows_upper_bound: 10,
            pages,
            bytes,
            object_gets: pages + 1,
            object_bytes: bytes + 100,
            resident_pages: 0,
            cold_gets: pages + 1,
            estimated_score_work: 20,
        };
        let ann = Some(estimate(4, 1200));
        for (packed, ann, prefer_packed) in [
            (Some(estimate(2, 600)), ann, true),
            (Some(estimate(4, 600)), ann, true),
            (Some(estimate(2, 1200)), ann, true),
            (Some(estimate(4, 1200)), ann, false),
            (Some(estimate(1, 2400)), ann, false),
            (Some(estimate(8, 100)), ann, false),
            (None, ann, false),
            (Some(estimate(1, 100)), None, false),
        ] {
            assert_eq!(
                FilteredQueryPlan {
                    packed,
                    ann,
                    decision: QueryRouteDecision::FallbackSafe,
                    reason: QueryRouteChoiceReason::MissingStatsFallback,
                    shadow_cost: None,
                    view: None,
                    chosen_without_ranking: false,
                    ranking: None,
                }
                .prefer_packed(),
                prefer_packed
            );
        }
    }

    #[test]
    fn filter_hints_prune_lower_bounds_and_tighten_cardinality_estimates() {
        use s3v_index::centroid_blocks::{ClusterFieldHint, ClusterFilterHints};
        use std::collections::BTreeMap;

        let make_cluster =
            |pages_count: usize, bytes_per_page: u64, min: i64, max: i64, rows: u64| {
                let hints = ClusterFilterHints {
                    row_count: rows,
                    fields: BTreeMap::from([(
                        "score".into(),
                        ClusterFieldHint {
                            present_count: rows,
                            numeric_count: rows,
                            min_number: Some(serde_json::Number::from(min)),
                            max_number: Some(serde_json::Number::from(max)),
                        },
                    )]),
                    fields_truncated: false,
                };
                Cluster {
                    center: vec![0.0],
                    pages: (0..pages_count)
                        .map(|page| ObjectRef {
                            key: format!("p-{page}"),
                            sha256: "0".repeat(64),
                            bytes: bytes_per_page,
                        })
                        .collect(),
                    encoding: None,
                    rerank_pages: Vec::new(),
                    filter_terms: None,
                    filter_hints: Some(hints),
                    colocated_rerank: false,
                    columnar_rerank_meta: Vec::new(),
                    posting_row_offsets: Vec::new(),
                    rerank_range_descriptors: Vec::new(),
                }
            };

        let clusters = vec![
            make_cluster(2, 100, 0, 50, 20),
            make_cluster(3, 150, 51, 200, 35),
            make_cluster(1, 80, 300, 400, 12),
        ];
        let gt_filter = Filter::Gt {
            field: "score".into(),
            value: serde_json::Number::from(250),
        };
        let (groups, pages, bytes) = initial_postings_lower_bound(&clusters, &gt_filter, 2);
        assert_eq!((groups, pages, bytes), (1, 1, 80));

        let hinted = clusters_eligible_rows_upper_bound(
            clusters.iter().filter(|c| c.may_match(&gt_filter)),
            &gt_filter,
        );
        assert_eq!(hinted, Some(12));

        let legacy = [Cluster {
            filter_hints: None,
            ..clusters[0].clone()
        }];
        assert_eq!(
            clusters_eligible_rows_upper_bound(legacy.iter(), &gt_filter),
            None
        );
    }

    #[tokio::test]
    async fn hierarchical_packed_preference_skips_l1_for_small_packed_and_keeps_ann_for_large_packed()
     {
        use super::super::{
            CanonicalPageIdentity, CentroidPageData, CompactPageRecords, HierarchicalL1Partition,
            ProtectedCandidateBatch, ProtectedCheckpointFactory, ProtectedView,
            SharedCompactWorkspaceBudget, SharedDecodedCentroidPageBudget, SnapshotRead,
            TextArchiveData, UnitObserver,
        };
        use bytes::Bytes;
        use s3v_index::Encoding;
        use s3v_proto::{IndexSchema, ManifestRef, Metric, VersionedDocument};
        use std::collections::{BTreeMap, BTreeSet};
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct NoopRead;

        #[async_trait::async_trait]
        impl SnapshotRead for NoopRead {
            async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
                Err(crate::QueryError::Dependency(format!(
                    "unexpected read for {}",
                    reference.key
                )))
            }
        }

        struct HierarchicalTestView {
            pages: Vec<ObjectRef>,
            matching_pages: usize,
            l0_centers: Option<Vec<Vec<f64>>>,
            l0_count: usize,
            hydrated_l0: Vec<Vec<f64>>,
            coordinate_loads: Arc<AtomicUsize>,
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointView for HierarchicalTestView {
            fn packed(&self) -> bool {
                true
            }

            fn page_count(&self) -> usize {
                self.pages.len()
            }

            fn page_may_match(&self, ordinal: usize, _: &Filter) -> bool {
                ordinal < self.matching_pages
            }

            fn page_identity(&self, ordinal: usize) -> CanonicalPageIdentity<'_> {
                CanonicalPageIdentity {
                    object: std::borrow::Cow::Borrowed(&self.pages[ordinal]),
                    watermark: 100,
                    first: "a",
                    last: "z",
                    bytes: 4096,
                    summary: Some([1, 2, 3, 4]),
                }
            }

            fn clusters(&self) -> Option<&[Cluster]> {
                None
            }

            async fn with_centroid_coordinates(
                &self,
                _: SnapshotReadRef<'_>,
            ) -> Result<Option<ProtectedView>> {
                self.coordinate_loads.fetch_add(1, Ordering::SeqCst);
                if self.l0_centers.is_some() {
                    return Ok(None);
                }
                Ok(Some(Arc::new(Self {
                    pages: self.pages.clone(),
                    matching_pages: self.matching_pages,
                    l0_centers: Some(self.hydrated_l0.clone()),
                    l0_count: self.l0_count,
                    hydrated_l0: self.hydrated_l0.clone(),
                    coordinate_loads: Arc::clone(&self.coordinate_loads),
                })))
            }

            fn hierarchical_l0_centers(&self) -> Option<&[Vec<f64>]> {
                self.l0_centers.as_deref()
            }

            fn hierarchical_l0_count(&self) -> usize {
                self.l0_count
            }

            async fn load_hierarchical_l1_partition(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
            ) -> Result<Arc<HierarchicalL1Partition>> {
                unreachable!("route planner must not open L1 partitions")
            }

            fn compact_encoding(&self) -> Option<Encoding> {
                Some(Encoding::RaBitQ)
            }

            async fn read_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
            ) -> Result<super::super::Records> {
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

        struct TestFactory {
            view: ProtectedView,
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointFactory for TestFactory {
            async fn original(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(BTreeMap<String, VersionedDocument>, Option<TextArchiveData>)>
            {
                unreachable!()
            }

            async fn records(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(BTreeMap<String, VersionedDocument>, u64)> {
                unreachable!()
            }

            async fn keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &BTreeSet<&str>,
            ) -> Result<BTreeMap<String, VersionedDocument>> {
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
            ) -> Result<BTreeMap<String, VersionedDocument>> {
                unreachable!()
            }

            async fn open_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<ProtectedView> {
                Ok(Arc::clone(&self.view))
            }
        }

        let pages: Vec<ObjectRef> = (0..10)
            .map(|i| ObjectRef {
                key: format!("packed-page-{i}"),
                sha256: "a".repeat(64),
                bytes: 2048,
            })
            .collect();
        let l0_centers = vec![
            vec![0.0, 0.0],
            vec![1.0, 0.0],
            vec![2.0, 0.0],
            vec![3.0, 0.0],
        ];
        let id = IndexId {
            tenant: "t-route".into(),
            index: "idx-route".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let filter = Filter::Eq {
            field: "tag".into(),
            value: serde_json::Value::String("x".into()),
        };
        let query_vec = [0.0_f32, 0.0];

        let cases = [
            // (name, matching_pages, warm_l0_centers, probes, expect_prefer_packed, expect_coord_loads)
            ("warm_zero_pages", 0, true, 2, true, 0),
            ("warm_one_page_lt_l0", 1, true, 2, true, 0),
            ("warm_two_pages_lt_l0", 2, true, 2, true, 0),
            ("warm_ten_pages_prefers_ann", 10, true, 2, false, 1),
            ("cold_one_page_skips_coord_hydration", 1, false, 2, true, 0),
            (
                "cold_ten_pages_hydrates_and_prefers_ann",
                10,
                false,
                2,
                false,
                1,
            ),
            (
                "zero_probes_keeps_prefer_packed_false",
                1,
                true,
                0,
                false,
                1,
            ),
        ];

        for (name, matching_pages, warm_l0, probes, expect_prefer_packed, expect_coord_loads) in
            cases
        {
            let coordinate_loads = Arc::new(AtomicUsize::new(0));
            let view: ProtectedView = Arc::new(HierarchicalTestView {
                pages: pages.clone(),
                matching_pages,
                l0_centers: warm_l0.then(|| l0_centers.clone()),
                l0_count: l0_centers.len(),
                hydrated_l0: l0_centers.clone(),
                coordinate_loads: Arc::clone(&coordinate_loads),
            });
            let cache = SnapshotCache::new(
                8 * 1024 * 1024,
                Arc::new(TestFactory { view }),
                Arc::new(UnitObserver),
            );
            let snapshot = Snapshot {
                wal_floor: 100,
                schema: schema.clone(),
                manifest: Some(ManifestRef {
                    format_version: 1,
                    generation: 1,
                    indexed_through: 100,
                    object: ObjectRef {
                        key: format!("manifest-{name}"),
                        sha256: "b".repeat(64),
                        bytes: 64,
                    },
                }),
                wal: Vec::new(),
                cursor: 100,
                slot_cut: None,
            };
            let request = CentroidQuery {
                vector: &query_vec,
                top_k: 5,
                probes,
                filter: Some(&filter),
            };
            let plan = plan_filtered_query(&NoopRead, &id, &snapshot, &cache, request)
                .await
                .unwrap();
            assert_eq!(plan.prefer_packed(), expect_prefer_packed, "case {name}");
            assert_eq!(
                plan.chosen_without_ranking, expect_prefer_packed,
                "case {name}"
            );
            assert_eq!(
                plan.packed.expect("packed estimate").pages,
                matching_pages,
                "case {name}"
            );
            assert!(plan.ann.is_none(), "case {name}");
            assert_eq!(
                coordinate_loads.load(Ordering::SeqCst),
                expect_coord_loads,
                "case {name}"
            );
        }
    }

    struct PlannerNoopRead;

    #[async_trait::async_trait]
    impl SnapshotRead for PlannerNoopRead {
        async fn get(&self, reference: &ObjectRef) -> Result<bytes::Bytes> {
            Err(crate::QueryError::Dependency(format!(
                "unexpected read for {}",
                reference.key
            )))
        }
    }

    struct PlannerMockCandidateBatch;

    impl super::super::ProtectedCandidateBatch for PlannerMockCandidateBatch {
        fn frames(&self, _: usize) -> Result<Vec<(usize, super::super::CandidateFrame<'_>)>> {
            Ok(Vec::new())
        }
    }

    struct PlannerMockView {
        packed: bool,
        packed_pages: Vec<(ObjectRef, u64)>,
        matching_pages: usize,
        clusters: Option<Vec<Cluster>>,
        l0_centers: Option<Vec<Vec<f64>>>,
        compact_encoding: Option<s3v_index::Encoding>,
        scaled_flat: bool,
        coord_loads: Arc<std::sync::atomic::AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl ProtectedCheckpointView for PlannerMockView {
        fn packed(&self) -> bool {
            self.packed
        }

        fn page_count(&self) -> usize {
            self.packed_pages.len()
        }

        fn page_may_match(&self, ordinal: usize, _: &Filter) -> bool {
            ordinal < self.matching_pages
        }

        fn page_identity(&self, ordinal: usize) -> super::super::CanonicalPageIdentity<'_> {
            let (object, plaintext_bytes) = &self.packed_pages[ordinal];
            super::super::CanonicalPageIdentity {
                object: std::borrow::Cow::Borrowed(object),
                watermark: 100,
                first: "a",
                last: "z",
                bytes: *plaintext_bytes,
                summary: Some([1, 2, 3, 4]),
            }
        }

        fn clusters(&self) -> Option<&[Cluster]> {
            self.clusters.as_deref()
        }

        fn scaled_flat(&self) -> bool {
            self.scaled_flat
        }

        fn hierarchical_l0_centers(&self) -> Option<&[Vec<f64>]> {
            self.l0_centers.as_deref()
        }

        fn hierarchical_l0_count(&self) -> usize {
            self.l0_centers.as_ref().map_or(0, Vec::len)
        }

        async fn with_centroid_coordinates(
            &self,
            _: SnapshotReadRef<'_>,
        ) -> Result<Option<ProtectedView>> {
            self.coord_loads
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(None)
        }

        fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
            self.compact_encoding
        }

        async fn read_page(
            &self,
            _: SnapshotReadRef<'_>,
            _: usize,
        ) -> Result<super::super::Records> {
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
        ) -> Result<Vec<s3v_proto::VersionedDocument>> {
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
            unreachable!()
        }
    }

    struct PlannerMockFactory {
        view: ProtectedView,
    }

    #[async_trait::async_trait]
    impl super::super::ProtectedCheckpointFactory for PlannerMockFactory {
        async fn original(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &s3v_proto::IndexSchema,
            _: &s3v_proto::ManifestRef,
        ) -> Result<(
            std::collections::BTreeMap<String, s3v_proto::VersionedDocument>,
            Option<super::super::TextArchiveData>,
        )> {
            unreachable!()
        }

        async fn records(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &s3v_proto::IndexSchema,
            _: &s3v_proto::ManifestRef,
        ) -> Result<(
            std::collections::BTreeMap<String, s3v_proto::VersionedDocument>,
            u64,
        )> {
            unreachable!()
        }

        async fn keys(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &s3v_proto::IndexSchema,
            _: &s3v_proto::ManifestRef,
            _: &std::collections::BTreeSet<&str>,
        ) -> Result<std::collections::BTreeMap<String, s3v_proto::VersionedDocument>> {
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
            _: &std::collections::BTreeSet<&str>,
        ) -> Result<std::collections::BTreeMap<String, s3v_proto::VersionedDocument>> {
            unreachable!()
        }

        async fn open_view(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &s3v_proto::IndexSchema,
            _: &s3v_proto::ManifestRef,
        ) -> Result<ProtectedView> {
            Ok(Arc::clone(&self.view))
        }
    }

    fn make_test_obj(key: &str, bytes: u64) -> ObjectRef {
        ObjectRef {
            key: key.to_string(),
            sha256: "c".repeat(64),
            bytes,
        }
    }

    fn make_hinted_cluster(pages: Vec<ObjectRef>, rows: u64) -> Cluster {
        use s3v_index::centroid_blocks::{ClusterFieldHint, ClusterFilterHints};
        Cluster {
            center: vec![0.0, 0.0],
            encoding: None,
            rerank_pages: Vec::new(),
            pages,
            filter_terms: None,
            filter_hints: Some(ClusterFilterHints {
                row_count: rows,
                fields: std::collections::BTreeMap::from([(
                    "score".into(),
                    ClusterFieldHint {
                        present_count: rows,
                        numeric_count: rows,
                        min_number: Some(serde_json::Number::from(100)),
                        max_number: Some(serde_json::Number::from(200)),
                    },
                )]),
                fields_truncated: false,
            }),
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
            rerank_range_descriptors: Vec::new(),
        }
    }

    #[test]
    fn decide_packed_vs_ann_covers_residency_cold_gets_and_score_work_crossover() {
        let make = |pages, bytes, resident_pages, wal_gets, rows, dim: u64| QueryRouteEstimate {
            eligible_rows_upper_bound: rows,
            pages,
            bytes,
            object_gets: pages + wal_gets,
            object_bytes: bytes,
            resident_pages,
            cold_gets: pages.saturating_sub(resident_pages) + wal_gets,
            estimated_score_work: rows.saturating_mul(dim),
        };

        assert_eq!(
            decide_packed_vs_ann(make(0, 0, 0, 0, 0, 64), make(2, 2000, 2, 0, 100, 64)),
            (
                QueryRouteDecision::PackedExact,
                QueryRouteChoiceReason::PackedZeroPages,
            )
        );
        // Packed fully resident beats cold ANN even when packed has more bytes/pages.
        assert_eq!(
            decide_packed_vs_ann(make(4, 8000, 4, 0, 500, 64), make(2, 2000, 0, 0, 500, 64)),
            (
                QueryRouteDecision::PackedExact,
                QueryRouteChoiceReason::PackedResidentExact,
            )
        );
        // ANN fully resident beats cold packed even when packed has fewer pages/bytes.
        assert_eq!(
            decide_packed_vs_ann(make(2, 2000, 0, 0, 500, 64), make(4, 8000, 4, 0, 500, 64)),
            (
                QueryRouteDecision::FilteredAnn,
                QueryRouteChoiceReason::AnnResidentOrCheaper,
            )
        );
        // Equal cold GETs with small eligible rows and bounded score work favors packed exact.
        assert_eq!(
            decide_packed_vs_ann(make(2, 4000, 0, 1, 200, 128), make(2, 3000, 0, 1, 400, 128)),
            (
                QueryRouteDecision::PackedExact,
                QueryRouteChoiceReason::PackedCheaperThanAnn,
            )
        );
        // High-dimensional scoring work above threshold keeps ANN when packed is not cheaper.
        assert_eq!(
            decide_packed_vs_ann(
                make(2, 4000, 0, 1, 256, 8192),
                make(2, 3000, 0, 1, 400, 8192),
            ),
            (
                QueryRouteDecision::FilteredAnn,
                QueryRouteChoiceReason::AnnResidentOrCheaper,
            )
        );
    }

    #[tokio::test]
    async fn planner_tracks_cache_residency_across_packed_centroid_and_compact_candidates() {
        use super::super::{
            CachedCandidateBatch, CentroidPageData, HierarchicalL1Partition,
            HierarchicalPartitionKey, Records, UnitObserver,
        };
        use s3v_proto::{CommitToken, IndexSchema, ManifestRef, Metric, WalRef};
        use std::sync::Arc;
        use std::sync::atomic::AtomicUsize;

        let id = IndexId {
            tenant: "t-cache".into(),
            index: "idx-cache".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 16,
            metric: Metric::Euclidean,
        };
        let manifest = ManifestRef {
            format_version: 1,
            generation: 1,
            indexed_through: 500,
            object: make_test_obj("manifest-cache", 64),
        };
        let key = CheckpointKey::new(id.clone(), schema.clone(), manifest.clone());
        let filter = Filter::Gt {
            field: "score".into(),
            value: serde_json::Number::from(150),
        };
        let query_vec = [0.0_f32; 16];

        // 1) Non-compact checkpoint: 3 packed pages (4096 plaintext bytes each => 64 rows/page => 192 rows total),
        //    2 ANN clusters with 2 pages each (4 ANN pages).
        let packed_objs = vec![
            (make_test_obj("pk-0", 2048), 4096_u64),
            (make_test_obj("pk-1", 2048), 4096_u64),
            (make_test_obj("pk-2", 2048), 4096_u64),
        ];
        let ann_objs = vec![
            make_test_obj("ann-0", 1024),
            make_test_obj("ann-1", 1024),
            make_test_obj("ann-2", 1024),
            make_test_obj("ann-3", 1024),
        ];
        let view: ProtectedView = Arc::new(PlannerMockView {
            packed: true,
            packed_pages: packed_objs.clone(),
            matching_pages: 3,
            clusters: Some(vec![
                make_hinted_cluster(ann_objs[0..2].to_vec(), 400),
                make_hinted_cluster(ann_objs[2..4].to_vec(), 400),
            ]),
            l0_centers: None,
            compact_encoding: None,
            scaled_flat: false,
            coord_loads: Arc::new(AtomicUsize::new(0)),
        });
        let snapshot = Snapshot {
            wal_floor: 500,
            schema: schema.clone(),
            manifest: Some(manifest.clone()),
            wal: Vec::new(),
            cursor: 500,
            slot_cut: None,
        };
        let request = CentroidQuery {
            vector: &query_vec,
            top_k: 5,
            probes: 2,
            filter: Some(&filter),
        };

        // Warm all 4 ANN centroid pages -> ANN has cold_gets=0 while packed has cold_gets=3.
        let cache_ann_warm = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(PlannerMockFactory {
                view: Arc::clone(&view),
            }),
            Arc::new(UnitObserver),
        );
        for obj in &ann_objs {
            cache_ann_warm.centroid_pages.remember(
                CheckpointPageKey {
                    checkpoint: Arc::new(key.clone()),
                    object: obj.clone(),
                },
                CentroidPageData::from_records(Vec::new(), 64),
                64,
            );
        }
        let ann_warm_plan =
            plan_filtered_query(&PlannerNoopRead, &id, &snapshot, &cache_ann_warm, request)
                .await
                .unwrap();
        assert_eq!(ann_warm_plan.decision(), QueryRouteDecision::FilteredAnn);
        assert_eq!(
            ann_warm_plan.reason(),
            QueryRouteChoiceReason::AnnResidentOrCheaper
        );
        assert!(!ann_warm_plan.prefer_packed());
        let ann_est = ann_warm_plan.ann.unwrap();
        assert_eq!(ann_est.resident_pages, 4);
        assert_eq!(ann_est.cold_gets, 0);
        assert_eq!(ann_est.estimated_score_work, 500 * 16);

        // Warm all 3 packed pages instead (with cold ANN) -> PackedResidentExact.
        let cache_packed_warm = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(PlannerMockFactory { view }),
            Arc::new(UnitObserver),
        );
        for (obj, _) in &packed_objs {
            cache_packed_warm.packed_pages.remember(
                CheckpointPageKey {
                    checkpoint: Arc::new(key.clone()),
                    object: obj.clone(),
                },
                Records::new(),
                64,
            );
        }
        let packed_warm_plan = plan_filtered_query(
            &PlannerNoopRead,
            &id,
            &snapshot,
            &cache_packed_warm,
            request,
        )
        .await
        .unwrap();
        assert_eq!(packed_warm_plan.decision(), QueryRouteDecision::PackedExact);
        assert_eq!(
            packed_warm_plan.reason(),
            QueryRouteChoiceReason::PackedResidentExact
        );
        assert!(packed_warm_plan.prefer_packed());
        let packed_est = packed_warm_plan.packed.unwrap();
        assert_eq!(packed_est.resident_pages, 3);
        assert_eq!(packed_est.cold_gets, 0);
        assert_eq!(packed_est.estimated_score_work, 192 * 16);

        // 2) Hierarchical compact checkpoint with cached L1 partition + compact_candidates hits.
        let compact_objs = [make_test_obj("cc-0", 1024), make_test_obj("cc-1", 1024)];
        let hier_packed: Vec<_> = (0..6)
            .map(|i| (make_test_obj(&format!("hpk-{i}"), 2048), 4096_u64))
            .collect();
        let hier_view: ProtectedView = Arc::new(PlannerMockView {
            packed: true,
            packed_pages: hier_packed,
            matching_pages: 6,
            clusters: None,
            l0_centers: Some(vec![vec![0.0; 16], vec![10.0; 16]]),
            compact_encoding: Some(s3v_index::Encoding::RaBitQ),
            scaled_flat: false,
            coord_loads: Arc::new(AtomicUsize::new(0)),
        });
        let cache_hier = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(PlannerMockFactory { view: hier_view }),
            Arc::new(UnitObserver),
        );
        for (l0, compact_obj) in compact_objs.iter().enumerate() {
            cache_hier.hierarchical_l1_partitions.remember(
                HierarchicalPartitionKey {
                    checkpoint: Arc::new(key.clone()),
                    l0,
                },
                HierarchicalL1Partition::new(
                    l0,
                    vec![make_hinted_cluster(vec![compact_obj.clone()], 200)],
                    Some(s3v_index::Encoding::RaBitQ),
                    true,
                ),
                64,
            );
        }
        cache_hier.compact_candidates.remember(
            CheckpointPageKey {
                checkpoint: Arc::new(key),
                object: compact_objs[0].clone(),
            },
            CachedCandidateBatch(Arc::new(PlannerMockCandidateBatch)),
            64,
        );
        let wal_snapshot = Snapshot {
            wal: vec![WalRef {
                object: make_test_obj("wal-1", 512),
                token: CommitToken {
                    first_sequence: 501,
                    last_sequence: 505,
                },
                request_id: "r1".into(),
                digest: "d".repeat(64),
                slot: None,
            }],
            cursor: 505,
            ..snapshot
        };
        let hier_plan =
            plan_filtered_query(&PlannerNoopRead, &id, &wal_snapshot, &cache_hier, request)
                .await
                .unwrap();
        assert_eq!(hier_plan.decision(), QueryRouteDecision::FilteredAnn);
        assert_eq!(
            hier_plan.reason(),
            QueryRouteChoiceReason::AnnResidentOrCheaper
        );
        let hier_ann = hier_plan.ann.unwrap();
        assert_eq!(hier_ann.pages, 2);
        assert_eq!(hier_ann.resident_pages, 1);
        assert_eq!(hier_ann.cold_gets, 2); // 1 un-cached compact candidate page + 1 WAL batch
        assert_eq!(hier_ann.estimated_score_work, 405 * 16);
    }

    #[tokio::test]
    async fn missing_stats_falls_back_safely_and_zero_packed_short_circuits() {
        use super::super::UnitObserver;
        use s3v_proto::{CommitToken, IndexSchema, ManifestRef, Metric, WalRef};
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let id = IndexId {
            tenant: "t-fallback".into(),
            index: "idx-fallback".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 8,
            metric: Metric::Euclidean,
        };
        let filter = Filter::Eq {
            field: "k".into(),
            value: serde_json::Value::Bool(true),
        };
        let query_vec = [0.0_f32; 8];
        let coord_loads = Arc::new(AtomicUsize::new(0));

        // 1) Missing manifest -> FallbackSafe + MissingStatsFallback.
        let empty_view: ProtectedView = Arc::new(PlannerMockView {
            packed: false,
            packed_pages: Vec::new(),
            matching_pages: 0,
            clusters: None,
            l0_centers: None,
            compact_encoding: None,
            scaled_flat: false,
            coord_loads: Arc::clone(&coord_loads),
        });
        let cache = SnapshotCache::new(
            1024 * 1024,
            Arc::new(PlannerMockFactory { view: empty_view }),
            Arc::new(UnitObserver),
        );
        let no_manifest = Snapshot {
            wal_floor: 0,
            schema: schema.clone(),
            manifest: None,
            wal: Vec::new(),
            cursor: 0,
            slot_cut: None,
        };
        let missing_plan = plan_filtered_query(
            &PlannerNoopRead,
            &id,
            &no_manifest,
            &cache,
            CentroidQuery {
                vector: &query_vec,
                top_k: 5,
                probes: 4,
                filter: Some(&filter),
            },
        )
        .await
        .unwrap();
        assert_eq!(missing_plan.decision(), QueryRouteDecision::FallbackSafe);
        assert_eq!(
            missing_plan.reason(),
            QueryRouteChoiceReason::MissingStatsFallback
        );
        assert!(!missing_plan.prefer_packed());

        // 2) Unfiltered -> UnfilteredAnn + Unfiltered.
        let unfiltered_plan = plan_filtered_query(
            &PlannerNoopRead,
            &id,
            &no_manifest,
            &cache,
            CentroidQuery {
                vector: &query_vec,
                top_k: 5,
                probes: 4,
                filter: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(
            unfiltered_plan.decision(),
            QueryRouteDecision::UnfilteredAnn
        );
        assert_eq!(unfiltered_plan.reason(), QueryRouteChoiceReason::Unfiltered);
        assert!(!unfiltered_plan.prefer_packed());

        // 3) Zero-match packed short-circuits without centroid hydration even with scaled_flat.
        let zero_view: ProtectedView = Arc::new(PlannerMockView {
            packed: true,
            packed_pages: vec![(make_test_obj("pk-0", 2048), 4096)],
            matching_pages: 0,
            clusters: None,
            l0_centers: None,
            compact_encoding: None,
            scaled_flat: true,
            coord_loads: Arc::clone(&coord_loads),
        });
        let zero_cache = SnapshotCache::new(
            1024 * 1024,
            Arc::new(PlannerMockFactory { view: zero_view }),
            Arc::new(UnitObserver),
        );
        let zero_snapshot = Snapshot {
            wal_floor: 10,
            schema,
            manifest: Some(ManifestRef {
                format_version: 1,
                generation: 1,
                indexed_through: 10,
                object: make_test_obj("manifest-zero", 64),
            }),
            wal: vec![WalRef {
                object: make_test_obj("wal-tail", 128),
                token: CommitToken {
                    first_sequence: 11,
                    last_sequence: 12,
                },
                request_id: "r-zero".into(),
                digest: "e".repeat(64),
                slot: None,
            }],
            cursor: 12,
            slot_cut: None,
        };
        let zero_plan = plan_filtered_query(
            &PlannerNoopRead,
            &id,
            &zero_snapshot,
            &zero_cache,
            CentroidQuery {
                vector: &query_vec,
                top_k: 5,
                probes: 4,
                filter: Some(&filter),
            },
        )
        .await
        .unwrap();
        assert_eq!(zero_plan.decision(), QueryRouteDecision::PackedExact);
        assert_eq!(zero_plan.reason(), QueryRouteChoiceReason::PackedZeroPages);
        assert!(zero_plan.prefer_packed());
        assert_eq!(coord_loads.load(Ordering::SeqCst), 0);
        let zero_packed = zero_plan.packed.unwrap();
        assert_eq!(zero_packed.pages, 0);
        assert_eq!(zero_packed.cold_gets, 1); // 1 WAL batch
        assert_eq!(zero_packed.estimated_score_work, 2 * 8);
    }

    struct CountingManifestFactory {
        view: ProtectedView,
        manifest_opens: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl super::super::ProtectedCheckpointFactory for CountingManifestFactory {
        async fn original(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &s3v_proto::IndexSchema,
            _: &s3v_proto::ManifestRef,
        ) -> Result<(
            std::collections::BTreeMap<String, s3v_proto::VersionedDocument>,
            Option<super::super::TextArchiveData>,
        )> {
            unreachable!()
        }
        async fn records(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &s3v_proto::IndexSchema,
            _: &s3v_proto::ManifestRef,
        ) -> Result<(
            std::collections::BTreeMap<String, s3v_proto::VersionedDocument>,
            u64,
        )> {
            unreachable!()
        }
        async fn keys(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &s3v_proto::IndexSchema,
            _: &s3v_proto::ManifestRef,
            _: &std::collections::BTreeSet<&str>,
        ) -> Result<std::collections::BTreeMap<String, s3v_proto::VersionedDocument>> {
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
            _: &std::collections::BTreeSet<&str>,
        ) -> Result<std::collections::BTreeMap<String, s3v_proto::VersionedDocument>> {
            unreachable!()
        }
        async fn open_view(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &s3v_proto::IndexSchema,
            _: &s3v_proto::ManifestRef,
        ) -> Result<ProtectedView> {
            self.manifest_opens
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(std::sync::Arc::clone(&self.view))
        }
    }

    #[tokio::test]
    async fn planner_caches_canonical_manifest_for_repeated_zero_match_and_filtered_calls() {
        use super::super::UnitObserver;
        use s3v_proto::{IndexSchema, ManifestRef, Metric};
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let opens = Arc::new(AtomicUsize::new(0));
        let coord_loads = Arc::new(AtomicUsize::new(0));
        let view: ProtectedView = Arc::new(PlannerMockView {
            packed: true,
            packed_pages: (0..8)
                .map(|i| (make_test_obj(&format!("pk-{i}"), 2048), 4096_u64))
                .collect(),
            matching_pages: 0,
            clusters: None,
            l0_centers: None,
            compact_encoding: None,
            scaled_flat: true,
            coord_loads,
        });
        let mut cache = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(CountingManifestFactory {
                view,
                manifest_opens: Arc::clone(&opens),
            }),
            Arc::new(UnitObserver),
        );
        cache.share_checkpoint_loads(false);

        let id = IndexId {
            tenant: "t-zero".into(),
            index: "idx-zero".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 8,
            metric: Metric::Euclidean,
        };
        let snapshot = Snapshot {
            wal_floor: 100,
            schema,
            manifest: Some(ManifestRef {
                format_version: 1,
                generation: 1,
                indexed_through: 100,
                object: make_test_obj("manifest-zero-cached", 64),
            }),
            wal: Vec::new(),
            cursor: 100,
            slot_cut: None,
        };
        let filter = Filter::Eq {
            field: "shard".into(),
            value: serde_json::json!(-1),
        };
        let qv = [0.0_f32; 8];
        for _ in 0..10 {
            let plan = plan_filtered_query(
                &PlannerNoopRead,
                &id,
                &snapshot,
                &cache,
                CentroidQuery {
                    vector: &qv,
                    top_k: 10,
                    probes: 8,
                    filter: Some(&filter),
                },
            )
            .await
            .unwrap();
            assert_eq!(plan.decision(), QueryRouteDecision::PackedExact);
            assert_eq!(plan.reason(), QueryRouteChoiceReason::PackedZeroPages);
        }
        assert_eq!(
            opens.load(Ordering::SeqCst),
            1,
            "10 repeated planner calls must open the manifest only once and hit packed_manifests thereafter"
        );
    }

    #[tokio::test]
    async fn packed_search_skips_cpu_permit_for_empty_zero_match_and_preserves_query_validation() {
        use super::super::UnitObserver;
        use s3v_proto::{IndexSchema, ManifestRef, Metric};
        use std::sync::Arc;
        use std::sync::atomic::AtomicUsize;

        let opens = Arc::new(AtomicUsize::new(0));
        let coord_loads = Arc::new(AtomicUsize::new(0));
        let view: ProtectedView = Arc::new(PlannerMockView {
            packed: true,
            packed_pages: (0..4)
                .map(|i| (make_test_obj(&format!("pk-empty-{i}"), 2048), 4096_u64))
                .collect(),
            matching_pages: 0,
            clusters: None,
            l0_centers: None,
            compact_encoding: None,
            scaled_flat: true,
            coord_loads,
        });
        let factory = Arc::new(CountingManifestFactory {
            view,
            manifest_opens: Arc::clone(&opens),
        });
        let mut cache =
            SnapshotCache::new(8 * 1024 * 1024, factory.clone(), Arc::new(UnitObserver));
        cache.share_checkpoint_loads(false);
        let budget = super::super::SharedWalBatchBudget::new(Arc::new(UnitObserver));

        let id = IndexId {
            tenant: "t-empty".into(),
            index: "idx-empty".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 8,
            metric: Metric::Euclidean,
        };
        let snapshot = Snapshot {
            wal_floor: 100,
            schema,
            manifest: Some(ManifestRef {
                format_version: 1,
                generation: 1,
                indexed_through: 100,
                object: make_test_obj("manifest-empty-packed", 64),
            }),
            wal: Vec::new(),
            cursor: 100,
            slot_cut: None,
        };
        let filter = Filter::Eq {
            field: "shard".into(),
            value: serde_json::json!(-1),
        };
        let valid_q = [0.0_f32; 8];
        let plan = plan_filtered_query(
            &PlannerNoopRead,
            &id,
            &snapshot,
            &cache,
            CentroidQuery {
                vector: &valid_q,
                top_k: 10,
                probes: 8,
                filter: Some(&filter),
            },
        )
        .await
        .unwrap();
        assert_eq!(plan.decision(), QueryRouteDecision::PackedExact);

        let zero_cpu = Arc::new(tokio::sync::Semaphore::new(0));
        let (hits, matches) = super::super::search_packed_snapshot_planned(
            &PlannerNoopRead,
            factory.as_ref(),
            &id,
            snapshot.clone(),
            Some(&cache),
            &budget,
            zero_cpu.clone(),
            crate::VectorQuery {
                vector: &valid_q,
                top_k: 10,
                filter: Some(&filter),
            },
            None,
            Some(&plan),
        )
        .await
        .expect("empty zero-match packed search must succeed with 0 CPU permits")
        .expect("packed view present");
        assert!(hits.is_empty());
        assert!(matches.is_empty());

        let bad_dim = [0.0_f32; 7];
        let bad_dim_err = super::super::search_packed_snapshot_planned(
            &PlannerNoopRead,
            factory.as_ref(),
            &id,
            snapshot.clone(),
            Some(&cache),
            &budget,
            zero_cpu.clone(),
            crate::VectorQuery {
                vector: &bad_dim,
                top_k: 10,
                filter: Some(&filter),
            },
            None,
            Some(&plan),
        )
        .await
        .unwrap_err();
        assert!(matches!(bad_dim_err, super::super::Error::Invalid(_)));

        let nan_q = [f32::NAN; 8];
        let nan_err = super::super::search_packed_snapshot_planned(
            &PlannerNoopRead,
            factory.as_ref(),
            &id,
            snapshot,
            Some(&cache),
            &budget,
            zero_cpu,
            crate::VectorQuery {
                vector: &nan_q,
                top_k: 10,
                filter: Some(&filter),
            },
            None,
            Some(&plan),
        )
        .await
        .unwrap_err();
        assert!(matches!(nan_err, super::super::Error::Invalid(_)));
    }

    #[tokio::test]
    async fn equal_eligible_rows_clustered_prefers_packed_and_scattered_prefers_ann() {
        use super::super::UnitObserver;
        use s3v_proto::{IndexSchema, ManifestRef, Metric};
        use std::sync::Arc;
        use std::sync::atomic::AtomicUsize;

        let id = IndexId {
            tenant: "t-cluster-scatter".into(),
            index: "idx-cluster-scatter".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 64,
            metric: Metric::Euclidean,
        };
        let filter = Filter::NumericEq {
            field: "score".into(),
            value: serde_json::Number::from(150),
        };
        let query_vec = [0.0_f32; 64];
        // 4 hinted ANN clusters (1 page of 2048 bytes, 100 rows each) -> ann.pages = 4, ann.bytes = 8192.
        let ann_objs = [
            make_test_obj("ann-cs-0", 2048),
            make_test_obj("ann-cs-1", 2048),
            make_test_obj("ann-cs-2", 2048),
            make_test_obj("ann-cs-3", 2048),
        ];
        let clusters: Vec<_> = ann_objs
            .iter()
            .map(|obj| {
                let mut cluster = make_hinted_cluster(vec![obj.clone()], 100);
                cluster.center = vec![0.0; 64];
                cluster
            })
            .collect();
        let request = CentroidQuery {
            vector: &query_vec,
            top_k: 10,
            probes: 4,
            filter: Some(&filter),
        };

        // Case A (Clustered on 1 page): 1 matching packed page with 32,768 plaintext bytes
        // (128 rows at dim=64, 256B/row) and 15 non-matching pages.
        let clustered_manifest = ManifestRef {
            format_version: 1,
            generation: 1,
            indexed_through: 1024,
            object: make_test_obj("manifest-clustered", 64),
        };
        let clustered_key =
            CheckpointKey::new(id.clone(), schema.clone(), clustered_manifest.clone());
        let clustered_pages: Vec<_> = std::iter::once((make_test_obj("pk-cl-0", 2048), 32_768_u64))
            .chain((1..16).map(|i| (make_test_obj(&format!("pk-cl-{i}"), 2048), 2_048_u64)))
            .collect();
        let clustered_view: ProtectedView = Arc::new(PlannerMockView {
            packed: true,
            packed_pages: clustered_pages.clone(),
            matching_pages: 1,
            clusters: Some(clusters.clone()),
            l0_centers: None,
            compact_encoding: None,
            scaled_flat: false,
            coord_loads: Arc::new(AtomicUsize::new(0)),
        });
        let clustered_snap = Snapshot {
            wal_floor: 1024,
            schema: schema.clone(),
            manifest: Some(clustered_manifest),
            wal: Vec::new(),
            cursor: 1024,
            slot_cut: None,
        };
        let cold_clustered_cache = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(PlannerMockFactory {
                view: Arc::clone(&clustered_view),
            }),
            Arc::new(UnitObserver),
        );
        let clustered_cold_plan = plan_filtered_query(
            &PlannerNoopRead,
            &id,
            &clustered_snap,
            &cold_clustered_cache,
            request,
        )
        .await
        .unwrap();
        assert_eq!(
            clustered_cold_plan.decision(),
            QueryRouteDecision::PackedExact
        );
        assert_eq!(
            clustered_cold_plan.reason(),
            QueryRouteChoiceReason::PackedCheaperThanAnn
        );
        assert!(clustered_cold_plan.prefer_packed());
        assert_eq!(
            clustered_cold_plan
                .packed
                .unwrap()
                .eligible_rows_upper_bound,
            128
        );
        assert_eq!(clustered_cold_plan.packed.unwrap().pages, 1);

        let warm_clustered_cache = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(PlannerMockFactory {
                view: clustered_view,
            }),
            Arc::new(UnitObserver),
        );
        warm_clustered_cache.packed_pages.remember(
            CheckpointPageKey {
                checkpoint: Arc::new(clustered_key),
                object: clustered_pages[0].0.clone(),
            },
            super::super::Records::new(),
            64,
        );
        let clustered_warm_plan = plan_filtered_query(
            &PlannerNoopRead,
            &id,
            &clustered_snap,
            &warm_clustered_cache,
            request,
        )
        .await
        .unwrap();
        assert_eq!(
            clustered_warm_plan.decision(),
            QueryRouteDecision::PackedExact
        );
        assert_eq!(
            clustered_warm_plan.reason(),
            QueryRouteChoiceReason::PackedResidentExact
        );

        // Case B (Scattered across 16 pages): same 128 eligible rows (16 * 2,048 plaintext bytes)
        // spread across 16 packed pages (`pages = 16 > ann.pages = 4`).
        let scattered_manifest = ManifestRef {
            format_version: 1,
            generation: 2,
            indexed_through: 1024,
            object: make_test_obj("manifest-scattered", 64),
        };
        let scattered_key =
            CheckpointKey::new(id.clone(), schema.clone(), scattered_manifest.clone());
        let scattered_pages: Vec<_> = (0..16)
            .map(|i| (make_test_obj(&format!("pk-sc-{i}"), 1024), 2_048_u64))
            .collect();
        let scattered_view: ProtectedView = Arc::new(PlannerMockView {
            packed: true,
            packed_pages: scattered_pages.clone(),
            matching_pages: 16,
            clusters: Some(clusters),
            l0_centers: None,
            compact_encoding: None,
            scaled_flat: false,
            coord_loads: Arc::new(AtomicUsize::new(0)),
        });
        let scattered_snap = Snapshot {
            wal_floor: 1024,
            schema,
            manifest: Some(scattered_manifest),
            wal: Vec::new(),
            cursor: 1024,
            slot_cut: None,
        };
        let cold_scattered_cache = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(PlannerMockFactory {
                view: Arc::clone(&scattered_view),
            }),
            Arc::new(UnitObserver),
        );
        let scattered_cold_plan = plan_filtered_query(
            &PlannerNoopRead,
            &id,
            &scattered_snap,
            &cold_scattered_cache,
            request,
        )
        .await
        .unwrap();
        assert_eq!(
            scattered_cold_plan.decision(),
            QueryRouteDecision::FilteredAnn
        );
        assert_eq!(
            scattered_cold_plan.reason(),
            QueryRouteChoiceReason::AnnResidentOrCheaper
        );
        assert!(!scattered_cold_plan.prefer_packed());
        assert_eq!(
            scattered_cold_plan
                .packed
                .unwrap()
                .eligible_rows_upper_bound,
            128
        );
        assert_eq!(scattered_cold_plan.packed.unwrap().pages, 16);

        // Even when both packed and ANN pages are resident, scattered 16-page packed yields to 4-page ANN.
        let both_warm_cache = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(PlannerMockFactory {
                view: scattered_view,
            }),
            Arc::new(UnitObserver),
        );
        for (obj, _) in &scattered_pages {
            both_warm_cache.packed_pages.remember(
                CheckpointPageKey {
                    checkpoint: Arc::new(scattered_key.clone()),
                    object: obj.clone(),
                },
                super::super::Records::new(),
                64,
            );
        }
        for obj in &ann_objs {
            both_warm_cache.centroid_pages.remember(
                CheckpointPageKey {
                    checkpoint: Arc::new(scattered_key.clone()),
                    object: obj.clone(),
                },
                super::super::CentroidPageData::from_records(Vec::new(), 64),
                64,
            );
        }
        let scattered_both_warm_plan = plan_filtered_query(
            &PlannerNoopRead,
            &id,
            &scattered_snap,
            &both_warm_cache,
            request,
        )
        .await
        .unwrap();
        assert_eq!(
            scattered_both_warm_plan.decision(),
            QueryRouteDecision::FilteredAnn
        );
        assert_eq!(
            scattered_both_warm_plan.reason(),
            QueryRouteChoiceReason::AnnResidentOrCheaper
        );
        assert!(!scattered_both_warm_plan.prefer_packed());
    }

    #[tokio::test]
    async fn missing_page_summaries_forces_safe_fallback_even_with_clusters() {
        use super::super::{
            CanonicalPageIdentity, CentroidPageData, CompactPageRecords, HierarchicalL1Partition,
            ProtectedCandidateBatch, SharedCompactWorkspaceBudget, SharedDecodedCentroidPageBudget,
            TextArchiveData, UnitObserver,
        };
        use s3v_proto::{IndexSchema, ManifestRef, Metric};
        use std::collections::{BTreeMap, BTreeSet};
        use std::sync::Arc;

        struct NoSummaryView {
            pages: Vec<(ObjectRef, u64)>,
            clusters: Option<Vec<Cluster>>,
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointView for NoSummaryView {
            fn packed(&self) -> bool {
                true
            }
            fn page_count(&self) -> usize {
                self.pages.len()
            }
            fn page_may_match(&self, _: usize, _: &Filter) -> bool {
                true
            }
            fn page_identity(&self, ordinal: usize) -> CanonicalPageIdentity<'_> {
                CanonicalPageIdentity {
                    object: std::borrow::Cow::Borrowed(&self.pages[ordinal].0),
                    watermark: 100,
                    first: "a",
                    last: "z",
                    bytes: self.pages[ordinal].1,
                    summary: None,
                }
            }
            fn clusters(&self) -> Option<&[Cluster]> {
                self.clusters.as_deref()
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                None
            }
            async fn read_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
            ) -> Result<super::super::Records> {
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
            ) -> Result<Vec<s3v_proto::VersionedDocument>> {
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
                _: s3v_index::Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
            async fn load_hierarchical_l1_partition(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
            ) -> Result<Arc<HierarchicalL1Partition>> {
                unreachable!()
            }
        }

        struct NoSummaryFactory(ProtectedView);

        #[async_trait::async_trait]
        impl super::super::ProtectedCheckpointFactory for NoSummaryFactory {
            async fn original(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(
                BTreeMap<String, s3v_proto::VersionedDocument>,
                Option<TextArchiveData>,
            )> {
                unreachable!()
            }
            async fn records(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(BTreeMap<String, s3v_proto::VersionedDocument>, u64)> {
                unreachable!()
            }
            async fn keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &BTreeSet<&str>,
            ) -> Result<BTreeMap<String, s3v_proto::VersionedDocument>> {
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
            ) -> Result<BTreeMap<String, s3v_proto::VersionedDocument>> {
                unreachable!()
            }
            async fn open_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<ProtectedView> {
                Ok(Arc::clone(&self.0))
            }
        }

        let id = IndexId {
            tenant: "t-nosum".into(),
            index: "idx-nosum".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 8,
            metric: Metric::Euclidean,
        };
        let filter = Filter::Eq {
            field: "tag".into(),
            value: serde_json::json!("v"),
        };
        let query_vec = [0.0_f32; 8];
        let pages: Vec<_> = (0..4)
            .map(|i| (make_test_obj(&format!("nosum-{i}"), 2048), 4096_u64))
            .collect();
        let mut cluster = make_hinted_cluster(vec![make_test_obj("ann-ns-0", 1024)], 50);
        cluster.center = vec![0.0; 8];

        for (label, clusters) in [
            ("no_clusters", None),
            ("with_clusters", Some(vec![cluster])),
        ] {
            let view: ProtectedView = Arc::new(NoSummaryView {
                pages: pages.clone(),
                clusters,
            });
            let cache = SnapshotCache::new(
                1024 * 1024,
                Arc::new(NoSummaryFactory(view)),
                Arc::new(UnitObserver),
            );
            let snapshot = Snapshot {
                wal_floor: 100,
                schema: schema.clone(),
                manifest: Some(ManifestRef {
                    format_version: 1,
                    generation: 1,
                    indexed_through: 100,
                    object: make_test_obj(&format!("manifest-nosum-{label}"), 64),
                }),
                wal: Vec::new(),
                cursor: 100,
                slot_cut: None,
            };
            let plan = plan_filtered_query(
                &PlannerNoopRead,
                &id,
                &snapshot,
                &cache,
                CentroidQuery {
                    vector: &query_vec,
                    top_k: 5,
                    probes: 2,
                    filter: Some(&filter),
                },
            )
            .await
            .unwrap();
            assert!(
                plan.packed.is_none(),
                "{label}: packed estimate must be None"
            );
            assert_eq!(
                plan.decision(),
                QueryRouteDecision::FallbackSafe,
                "{label}: missing summaries must trigger FallbackSafe"
            );
            assert_eq!(
                plan.reason(),
                QueryRouteChoiceReason::MissingStatsFallback,
                "{label}: missing summaries must report MissingStatsFallback"
            );
            assert!(!plan.prefer_packed(), "{label}: must not prefer packed");
        }
    }

    #[tokio::test]
    async fn zero_match_packed_checkpoint_with_live_wal_tail_accounts_for_wal_work_and_gets() {
        use super::super::UnitObserver;
        use s3v_proto::{CommitToken, IndexSchema, ManifestRef, Metric, WalRef};
        use std::sync::Arc;
        use std::sync::atomic::AtomicUsize;

        let id = IndexId {
            tenant: "t-wal-tail".into(),
            index: "idx-wal-tail".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 16,
            metric: Metric::Euclidean,
        };
        let filter = Filter::Eq {
            field: "tag".into(),
            value: serde_json::json!("live-only"),
        };
        let query_vec = [0.0_f32; 16];
        let view: ProtectedView = Arc::new(PlannerMockView {
            packed: true,
            packed_pages: (0..4)
                .map(|i| (make_test_obj(&format!("pk-wal-{i}"), 2048), 4096_u64))
                .collect(),
            matching_pages: 0,
            clusters: None,
            l0_centers: None,
            compact_encoding: None,
            scaled_flat: true,
            coord_loads: Arc::new(AtomicUsize::new(0)),
        });
        let cache = SnapshotCache::new(
            1024 * 1024,
            Arc::new(PlannerMockFactory { view }),
            Arc::new(UnitObserver),
        );
        let wal_entries = vec![
            WalRef {
                object: make_test_obj("wal-tail-1", 256),
                token: CommitToken {
                    first_sequence: 101,
                    last_sequence: 105,
                },
                request_id: "r-wal-1".into(),
                digest: "a".repeat(64),
                slot: None,
            },
            WalRef {
                object: make_test_obj("wal-tail-2", 384),
                token: CommitToken {
                    first_sequence: 106,
                    last_sequence: 112,
                },
                request_id: "r-wal-2".into(),
                digest: "b".repeat(64),
                slot: None,
            },
        ];
        let snapshot = Snapshot {
            wal_floor: 100,
            schema,
            manifest: Some(ManifestRef {
                format_version: 1,
                generation: 1,
                indexed_through: 100,
                object: make_test_obj("manifest-wal-tail", 64),
            }),
            wal: wal_entries.clone(),
            cursor: 112,
            slot_cut: None,
        };
        let plan = plan_filtered_query(
            &PlannerNoopRead,
            &id,
            &snapshot,
            &cache,
            CentroidQuery {
                vector: &query_vec,
                top_k: 10,
                probes: 4,
                filter: Some(&filter),
            },
        )
        .await
        .unwrap();
        let packed = plan.packed.expect("packed estimate present");
        assert_eq!(packed.pages, 0);
        assert_eq!(packed.eligible_rows_upper_bound, 12);
        assert!(packed.eligible_rows_upper_bound > 0);
        assert_eq!(packed.object_gets, wal_entries.len());
        assert!(packed.object_gets >= wal_entries.len());
        assert_eq!(packed.cold_gets, wal_entries.len());
        assert_eq!(packed.estimated_score_work, 12 * 16);
        assert_eq!(plan.decision(), QueryRouteDecision::PackedExact);
        assert!(plan.prefer_packed());
    }

    #[test]
    fn cost_model_estimate_weighs_cold_gets_resident_pages_range_reads_and_score_work() {
        let mk = |pages: usize, resident: usize, cold_gets: usize, bytes: u64, score_work: u64| {
            QueryRouteEstimate {
                eligible_rows_upper_bound: score_work / 16,
                pages,
                bytes,
                object_gets: pages,
                object_bytes: bytes,
                resident_pages: resident,
                cold_gets,
                estimated_score_work: score_work,
            }
        };

        // 1. Resident small packed beats cold ANN.
        let est_resident_packed = CostModelEstimate::from_estimates(
            mk(4, 4, 0, 64_000, 160_000),
            mk(4, 0, 4, 64_000, 160_000),
            2,
        );
        assert_eq!(
            est_resident_packed.proposed,
            QueryRouteDecision::PackedExact
        );
        assert!(est_resident_packed.packed_cost_us < est_resident_packed.ann_cost_us);
        assert_eq!(est_resident_packed.packed_range_read_cost_us, 0);
        assert_eq!(
            est_resident_packed.ann_range_read_cost_us,
            2 * COST_RANGE_READ_US
        );

        // 2. Cold 32-page packed loses to cold 2-page ANN despite ANN range reads.
        let est_cold_ann = CostModelEstimate::from_estimates(
            mk(32, 0, 32, 512_000, 1_600_000),
            mk(2, 0, 2, 32_000, 160_000),
            2,
        );
        assert_eq!(est_cold_ann.proposed, QueryRouteDecision::FilteredAnn);
        assert!(est_cold_ann.ann_cost_us < est_cold_ann.packed_cost_us);

        // 3. Large resident packed with heavy score work loses to resident ANN.
        let est_work_ann = CostModelEstimate::from_estimates(
            mk(64, 64, 0, 1_024_000, 40_000_000),
            mk(2, 2, 0, 32_000, 160_000),
            0,
        );
        assert_eq!(est_work_ann.proposed, QueryRouteDecision::FilteredAnn);
        assert!(est_work_ann.ann_cost_us < est_work_ann.packed_cost_us);
    }

    #[tokio::test]
    async fn filtered_plan_override_forces_exact_or_ann_without_mutating_plan_decision() {
        let est = QueryRouteEstimate {
            eligible_rows_upper_bound: 100,
            pages: 8,
            bytes: 32_000,
            object_gets: 8,
            object_bytes: 32_000,
            resident_pages: 0,
            cold_gets: 8,
            estimated_score_work: 1_600,
        };
        let plan = FilteredQueryPlan {
            packed: Some(est),
            ann: Some(est),
            decision: QueryRouteDecision::FilteredAnn,
            reason: QueryRouteChoiceReason::AnnResidentOrCheaper,
            shadow_cost: None,
            view: None,
            chosen_without_ranking: false,
            ranking: None,
        };
        assert!(!plan.prefer_packed());
        with_filtered_plan_override(FilteredPlanOverride::ForceExact, async {
            assert!(plan.prefer_packed());
            assert_eq!(plan.decision(), QueryRouteDecision::FilteredAnn);
        })
        .await;
        with_filtered_plan_override(FilteredPlanOverride::ForceAnn, async {
            assert!(!plan.prefer_packed());
        })
        .await;
    }

    #[tokio::test]
    async fn explain_records_all_early_packed_exits_and_unfiltered_route() {
        use super::super::UnitObserver;
        use s3v_proto::{IndexSchema, ManifestRef, Metric};
        use std::sync::Arc;
        use std::sync::atomic::AtomicUsize;

        let id = IndexId {
            tenant: "t-explain-early".into(),
            index: "idx-explain-early".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 16,
            metric: Metric::Euclidean,
        };
        let filter = Filter::Eq {
            field: "tag".into(),
            value: serde_json::json!("a"),
        };
        let query_vec = [0.0_f32; 16];
        let base_snapshot = Snapshot {
            wal_floor: 100,
            schema: schema.clone(),
            manifest: Some(ManifestRef {
                format_version: 1,
                generation: 1,
                indexed_through: 100,
                object: make_test_obj("manifest-early", 64),
            }),
            wal: Vec::new(),
            cursor: 100,
            slot_cut: None,
        };

        // 1. Unfiltered exit.
        let c1 = Arc::new(super::super::QueryExplainCollector::new());
        let cache1 = SnapshotCache::new(
            1024 * 1024,
            Arc::new(PlannerMockFactory {
                view: Arc::new(PlannerMockView {
                    packed: true,
                    packed_pages: vec![(make_test_obj("ep-0", 1024), 2048)],
                    matching_pages: 1,
                    clusters: None,
                    l0_centers: None,
                    compact_encoding: None,
                    scaled_flat: false,
                    coord_loads: Arc::new(AtomicUsize::new(0)),
                }),
            }),
            Arc::new(UnitObserver),
        );
        let exp1 = super::super::explain::scope(Arc::clone(&c1), async {
            let _ = plan_filtered_query(
                &PlannerNoopRead,
                &id,
                &base_snapshot,
                &cache1,
                CentroidQuery {
                    vector: &query_vec,
                    top_k: 5,
                    probes: 4,
                    filter: None,
                },
            )
            .await
            .unwrap();
            c1.finish()
        })
        .await;
        assert_eq!(exp1.plan.decision, "unfiltered_ann");
        assert_eq!(exp1.plan.reason, "unfiltered");

        // 2. Zero-page packed early exit.
        let c2 = Arc::new(super::super::QueryExplainCollector::new());
        let cache2 = SnapshotCache::new(
            1024 * 1024,
            Arc::new(PlannerMockFactory {
                view: Arc::new(PlannerMockView {
                    packed: true,
                    packed_pages: vec![(make_test_obj("ep-z0", 1024), 2048)],
                    matching_pages: 0,
                    clusters: None,
                    l0_centers: None,
                    compact_encoding: None,
                    scaled_flat: true,
                    coord_loads: Arc::new(AtomicUsize::new(0)),
                }),
            }),
            Arc::new(UnitObserver),
        );
        let exp2 = super::super::explain::scope(Arc::clone(&c2), async {
            let _ = plan_filtered_query(
                &PlannerNoopRead,
                &id,
                &base_snapshot,
                &cache2,
                CentroidQuery {
                    vector: &query_vec,
                    top_k: 5,
                    probes: 4,
                    filter: Some(&filter),
                },
            )
            .await
            .unwrap();
            c2.finish()
        })
        .await;
        assert_eq!(exp2.plan.decision, "packed_exact");
        assert_eq!(exp2.plan.reason, "packed_zero_pages");
        assert_eq!(exp2.estimates.packed.unwrap().pages, 0);

        // 3. Hierarchical fast path (resident small packed <= 2 pages with L0 centers).
        let c3 = Arc::new(super::super::QueryExplainCollector::new());
        let pk_obj = make_test_obj("ep-h0", 1024);
        let cache3 = SnapshotCache::new(
            1024 * 1024,
            Arc::new(PlannerMockFactory {
                view: Arc::new(PlannerMockView {
                    packed: true,
                    packed_pages: vec![(pk_obj.clone(), 2048)],
                    matching_pages: 1,
                    clusters: None,
                    l0_centers: Some(vec![vec![0.0; 16], vec![1.0; 16]]),
                    compact_encoding: Some(s3v_index::Encoding::RaBitQ),
                    scaled_flat: false,
                    coord_loads: Arc::new(AtomicUsize::new(0)),
                }),
            }),
            Arc::new(UnitObserver),
        );
        let key = CheckpointKey::new(
            id.clone(),
            schema.clone(),
            base_snapshot.manifest.clone().unwrap(),
        );
        cache3.packed_pages.remember(
            CheckpointPageKey {
                checkpoint: Arc::new(key),
                object: pk_obj,
            },
            crate::snapshot::Records::new(),
            64,
        );
        let exp3 = super::super::explain::scope(Arc::clone(&c3), async {
            let _ = plan_filtered_query(
                &PlannerNoopRead,
                &id,
                &base_snapshot,
                &cache3,
                CentroidQuery {
                    vector: &query_vec,
                    top_k: 5,
                    probes: 4,
                    filter: Some(&filter),
                },
            )
            .await
            .unwrap();
            c3.finish()
        })
        .await;
        assert_eq!(exp3.plan.decision, "packed_exact");
        assert_eq!(exp3.plan.reason, "packed_resident_exact");
        assert_eq!(exp3.estimates.packed.unwrap().cold_gets, 0);

        // 4. Hierarchical fast path (cold small packed <= 2 pages with L0 centers > packed.pages).
        let c4 = Arc::new(super::super::QueryExplainCollector::new());
        let cache4 = SnapshotCache::new(
            1024 * 1024,
            Arc::new(PlannerMockFactory {
                view: Arc::new(PlannerMockView {
                    packed: true,
                    packed_pages: vec![(make_test_obj("ep-hc0", 1024), 2048)],
                    matching_pages: 1,
                    clusters: None,
                    l0_centers: Some(vec![vec![0.0; 16], vec![1.0; 16]]),
                    compact_encoding: Some(s3v_index::Encoding::RaBitQ),
                    scaled_flat: false,
                    coord_loads: Arc::new(AtomicUsize::new(0)),
                }),
            }),
            Arc::new(UnitObserver),
        );
        let exp4 = super::super::explain::scope(Arc::clone(&c4), async {
            let _ = plan_filtered_query(
                &PlannerNoopRead,
                &id,
                &base_snapshot,
                &cache4,
                CentroidQuery {
                    vector: &query_vec,
                    top_k: 5,
                    probes: 4,
                    filter: Some(&filter),
                },
            )
            .await
            .unwrap();
            c4.finish()
        })
        .await;
        assert_eq!(exp4.plan.decision, "packed_exact");
        assert_eq!(exp4.plan.reason, "packed_cheaper_than_ann");
        assert_eq!(exp4.estimates.packed.unwrap().cold_gets, 1);
    }
}
