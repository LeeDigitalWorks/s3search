use super::{
    Metrics,
    process_memory::{ProcessMemorySample, ProcessMemorySampler},
};

pub(super) const READER_PIN_LOCK_WAIT: &str = "publication_lock_wait";
pub(super) const READER_PIN_ROOT_UPDATE: &str = "root_update";
use prometheus::{
    Histogram, HistogramOpts, HistogramVec, IntCounter, IntCounterVec, IntGauge, IntGaugeVec, Opts,
    Registry,
    core::{Collector, Desc},
    proto::MetricFamily,
};
use s3v_commit::{ReaderPinObserver, ReaderPinOperation};
use s3v_objstore::{
    ConditionalAdmissionRejection, ConditionalOperation, ConditionalOperationBudget,
    ImmutableIoBudget, ImmutableIoWaitOutcome,
};
use s3v_query::snapshot::{
    QueryRouteDecision, SharedAnnQueryWorkspaceBudget, SharedDecodedValueBudget, SnapshotCacheStats,
};
use std::{
    sync::{Arc, RwLock},
    time::Duration,
};
#[cfg(test)]
use tokio::sync::Semaphore;

#[cfg(test)]
#[derive(Clone, Copy)]
pub(super) enum CollectionPoint {
    BeforeSample,
    AfterSample,
}

#[cfg(test)]
pub(super) type CollectionHook = Arc<dyn Fn(CollectionPoint) + Send + Sync>;

pub(super) type SnapshotCacheStatsReporter = Arc<dyn Fn() -> SnapshotCacheStats + Send + Sync>;

fn fixed_label_gauge_samples_by(
    state: &IntGaugeVec,
    label_name: &str,
    lookup: impl Fn(&str) -> u64,
) -> Vec<MetricFamily> {
    let mut families = state.collect();
    assert_eq!(families.len(), 1, "one initialized gauge family");
    // The shared state supplies descriptors and initialized prototypes only.
    // Each gather owns the values returned here; older scrapes cannot overwrite
    // newer ones between sampling and materializing the metric family.
    for metric in families[0].mut_metric() {
        let key = metric
            .get_label()
            .iter()
            .find(|label| label.name() == label_name)
            .map(|label| label.value())
            .expect("fixed gauge samples require target label");
        let value = lookup(key);
        metric.set_gauge(prometheus::proto::Gauge {
            value: Some(i64::try_from(value).unwrap_or(i64::MAX) as f64),
            ..Default::default()
        });
    }
    families
}

fn fixed_label_gauge_samples(
    state: &IntGaugeVec,
    label_name: &str,
    values: &[(&str, usize)],
) -> Vec<MetricFamily> {
    fixed_label_gauge_samples_by(state, label_name, |key| {
        values
            .iter()
            .find(|(candidate, _)| *candidate == key)
            .map(|(_, value)| *value as u64)
            .expect("fixed gauge sample label must have a supplied value")
    })
}

fn fixed_label_gauge_u64_samples(
    state: &IntGaugeVec,
    label_name: &str,
    values: &[(&str, u64)],
) -> Vec<MetricFamily> {
    fixed_label_gauge_samples_by(state, label_name, |key| {
        values
            .iter()
            .find(|(candidate, _)| *candidate == key)
            .map(|(_, value)| *value)
            .expect("fixed gauge sample label must have a supplied value")
    })
}

fn fixed_gauge_samples(state: &IntGaugeVec, values: &[(&str, usize)]) -> Vec<MetricFamily> {
    fixed_label_gauge_samples(state, "kind", values)
}

fn fixed_gauge_u64_samples(state: &IntGaugeVec, values: &[(&str, u64)]) -> Vec<MetricFamily> {
    fixed_label_gauge_u64_samples(state, "kind", values)
}

pub(super) struct ProcessMemoryCollector {
    sampler: Arc<RwLock<Option<ProcessMemorySampler>>>,
    cache_reporter: Arc<RwLock<Option<SnapshotCacheStatsReporter>>>,
    state: IntGaugeVec,
}

impl ProcessMemoryCollector {
    pub(super) fn new(
        sampler: Arc<RwLock<Option<ProcessMemorySampler>>>,
        cache_reporter: Arc<RwLock<Option<SnapshotCacheStatsReporter>>>,
    ) -> Self {
        let state = IntGaugeVec::new(
            Opts::new(
                "s3search_process_memory_bytes",
                "Process OS RSS and cgroup memory usage contrasted with logical SnapshotCache pool charges.",
            ),
            &["kind"],
        )
        .expect("static process memory metric descriptor");
        for kind in [
            "rss",
            "rss_anon",
            "rss_file",
            "cgroup_current",
            "cgroup_limit",
            "cgroup_anon",
            "cgroup_file",
            "cgroup_inactive_file",
            "pool_charged",
            "unaccounted_rss",
            "cgroup_headroom",
        ] {
            state.with_label_values(&[kind]);
        }
        Self {
            sampler,
            cache_reporter,
            state,
        }
    }
}

impl Collector for ProcessMemoryCollector {
    fn desc(&self) -> Vec<&Desc> {
        self.state.desc()
    }

    fn collect(&self) -> Vec<MetricFamily> {
        let sampler = self
            .sampler
            .read()
            .ok()
            .and_then(|guard| guard.as_ref().cloned());
        let (sample, pool_charged, unaccounted_rss, cgroup_headroom) = match sampler {
            None => (ProcessMemorySample::default(), 0, 0, 0),
            Some(sample_fn) => {
                let sample = sample_fn();
                let cache_reporter = self
                    .cache_reporter
                    .read()
                    .ok()
                    .and_then(|guard| guard.as_ref().cloned());
                let pool_charged = cache_reporter.map_or(0, |report| report().total_bytes as u64);
                let unaccounted_rss = sample.unaccounted_rss_bytes(pool_charged);
                let cgroup_headroom = sample.cgroup_headroom_bytes();
                (sample, pool_charged, unaccounted_rss, cgroup_headroom)
            }
        };
        fixed_gauge_u64_samples(
            &self.state,
            &[
                ("rss", sample.rss_bytes),
                ("rss_anon", sample.rss_anon_bytes),
                ("rss_file", sample.rss_file_bytes),
                ("cgroup_current", sample.cgroup_current_bytes),
                ("cgroup_limit", sample.cgroup_limit_bytes),
                ("cgroup_anon", sample.cgroup_anon_bytes),
                ("cgroup_file", sample.cgroup_file_bytes),
                ("cgroup_inactive_file", sample.cgroup_inactive_file_bytes),
                ("pool_charged", pool_charged),
                ("unaccounted_rss", unaccounted_rss),
                ("cgroup_headroom", cgroup_headroom),
            ],
        )
    }
}

fn fixed_label_counter_u64_samples(
    state: &IntCounterVec,
    label_name: &str,
    values: &[(&str, u64)],
) -> Vec<MetricFamily> {
    let mut families = state.collect();
    assert_eq!(families.len(), 1, "one initialized counter family");
    for metric in families[0].mut_metric() {
        let key = metric
            .get_label()
            .iter()
            .find(|label| label.name() == label_name)
            .map(|label| label.value())
            .expect("fixed counter samples require target label");
        let value = values
            .iter()
            .find(|(candidate, _)| *candidate == key)
            .map(|(_, value)| *value)
            .expect("fixed counter sample label must have a supplied value");
        metric.set_counter(prometheus::proto::Counter {
            value: Some(value as f64),
            ..Default::default()
        });
    }
    families
}

fn fixed_pair_counter_u64_samples(
    state: &IntCounterVec,
    values: &[(&str, &str, u64)],
) -> Vec<MetricFamily> {
    let mut families = state.collect();
    assert_eq!(families.len(), 1, "one initialized counter family");
    for metric in families[0].mut_metric() {
        let stage = metric
            .get_label()
            .iter()
            .find(|label| label.name() == "stage")
            .map(|label| label.value())
            .expect("fixed counter samples require stage label");
        let reason = metric
            .get_label()
            .iter()
            .find(|label| label.name() == "reason")
            .map(|label| label.value())
            .expect("fixed counter samples require reason label");
        let value = values
            .iter()
            .find(|(s, r, _)| *s == stage && *r == reason)
            .map(|(_, _, value)| *value)
            .expect("fixed counter sample label pair must have a supplied value");
        metric.set_counter(prometheus::proto::Counter {
            value: Some(value as f64),
            ..Default::default()
        });
    }
    families
}

pub(super) struct SnapshotCacheOverheadCollector {
    reporter: Arc<RwLock<Option<SnapshotCacheStatsReporter>>>,
    overhead: IntGaugeVec,
    hydration_failures: IntCounterVec,
}

impl SnapshotCacheOverheadCollector {
    pub(super) fn new(reporter: Arc<RwLock<Option<SnapshotCacheStatsReporter>>>) -> Self {
        let overhead = IntGaugeVec::new(
            Opts::new(
                "s3search_snapshot_cache_overhead_bytes",
                "Logical live, pinned, key, hash-table and scratch byte ownership across SnapshotCache instances.",
            ),
            &["kind"],
        )
        .expect("static snapshot cache overhead metric descriptor");
        for kind in ["live", "pinned", "key", "table", "scratch"] {
            overhead.with_label_values(&[kind]);
        }
        let hydration_failures = IntCounterVec::new(
            Opts::new(
                "s3search_hydration_failures_total",
                "Cold snapshot hydration failures grouped by hydration stage and reason.",
            ),
            &["stage", "reason"],
        )
        .expect("static hydration failures metric descriptor");
        for stage in s3v_query::snapshot::HydrationStage::ALL {
            for reason in s3v_query::snapshot::HydrationFailureReason::ALL {
                hydration_failures.with_label_values(&[stage.as_str(), reason.as_str()]);
            }
        }
        hydration_failures.with_label_values(&["flight", "flight_timeout"]);
        Self {
            reporter,
            overhead,
            hydration_failures,
        }
    }
}

impl Collector for SnapshotCacheOverheadCollector {
    fn desc(&self) -> Vec<&Desc> {
        let mut descs = self.overhead.desc();
        descs.extend(self.hydration_failures.desc());
        descs
    }

    fn collect(&self) -> Vec<MetricFamily> {
        let reporter = self
            .reporter
            .read()
            .ok()
            .and_then(|guard| guard.as_ref().cloned());
        let stats = reporter.map_or_else(SnapshotCacheStats::default, |report| report());
        let mut families = fixed_gauge_samples(
            &self.overhead,
            &[
                ("live", stats.live_bytes),
                ("pinned", stats.pinned_bytes),
                ("key", stats.key_bytes),
                ("table", stats.table_bytes),
                ("scratch", stats.scratch_retained_bytes),
            ],
        );
        let mut hydration_samples = Vec::with_capacity(
            s3v_query::snapshot::HydrationStage::COUNT
                * s3v_query::snapshot::HydrationFailureReason::COUNT
                + 1,
        );
        for stage in s3v_query::snapshot::HydrationStage::ALL {
            for reason in s3v_query::snapshot::HydrationFailureReason::ALL {
                hydration_samples.push((
                    stage.as_str(),
                    reason.as_str(),
                    stats.hydration_failures_by_stage.get(stage, reason),
                ));
            }
        }
        hydration_samples.push(("flight", "flight_timeout", stats.hydration_flight_timeouts));
        families.extend(fixed_pair_counter_u64_samples(
            &self.hydration_failures,
            &hydration_samples,
        ));
        families
    }
}

pub(super) struct ProcessMemoryExtraCollector {
    sampler: Arc<RwLock<Option<ProcessMemorySampler>>>,
    cache_reporter: Arc<RwLock<Option<SnapshotCacheStatsReporter>>>,
    extra: IntGaugeVec,
    refaults: IntCounterVec,
}

impl ProcessMemoryExtraCollector {
    pub(super) fn new(
        sampler: Arc<RwLock<Option<ProcessMemorySampler>>>,
        cache_reporter: Arc<RwLock<Option<SnapshotCacheStatsReporter>>>,
    ) -> Self {
        let extra = IntGaugeVec::new(
            Opts::new(
                "s3search_process_memory_extra_bytes",
                "Additional cgroup v2 page-cache/slab details and anonymous memory minus live pooled allocations.",
            ),
            &["kind"],
        )
        .expect("static process memory extra metric descriptor");
        for kind in [
            "cgroup_file_dirty",
            "cgroup_file_writeback",
            "cgroup_slab_reclaimable",
            "cgroup_slab_unreclaimable",
            "rss_anon_minus_live_pool",
            "cgroup_anon_deferred_thp_gap",
        ] {
            extra.with_label_values(&[kind]);
        }
        let refaults = IntCounterVec::new(
            Opts::new(
                "s3search_process_memory_refaults_total",
                "Cgroup v2 workingset refault counts.",
            ),
            &["kind"],
        )
        .expect("static process memory refaults metric descriptor");
        refaults.with_label_values(&["file"]);
        Self {
            sampler,
            cache_reporter,
            extra,
            refaults,
        }
    }
}

impl Collector for ProcessMemoryExtraCollector {
    fn desc(&self) -> Vec<&Desc> {
        let mut descs = self.extra.desc();
        descs.extend(self.refaults.desc());
        descs
    }

    fn collect(&self) -> Vec<MetricFamily> {
        let sampler = self
            .sampler
            .read()
            .ok()
            .and_then(|guard| guard.as_ref().cloned());
        let (sample, anon_minus_live) = match sampler {
            None => (ProcessMemorySample::default(), 0),
            Some(sample_fn) => {
                let sample = sample_fn();
                let cache_reporter = self
                    .cache_reporter
                    .read()
                    .ok()
                    .and_then(|guard| guard.as_ref().cloned());
                let accounted_live = cache_reporter.map_or(0_u64, |report| {
                    let s = report();
                    (s.live_bytes as u64)
                        .saturating_add(s.key_bytes as u64)
                        .saturating_add(s.table_bytes as u64)
                        .saturating_add(s.scratch_retained_bytes as u64)
                });
                let anon_minus_live = sample.rss_anon_bytes.saturating_sub(accounted_live);
                (sample, anon_minus_live)
            }
        };
        let mut families = fixed_gauge_u64_samples(
            &self.extra,
            &[
                ("cgroup_file_dirty", sample.cgroup_file_dirty_bytes),
                ("cgroup_file_writeback", sample.cgroup_file_writeback_bytes),
                (
                    "cgroup_slab_reclaimable",
                    sample.cgroup_slab_reclaimable_bytes,
                ),
                (
                    "cgroup_slab_unreclaimable",
                    sample.cgroup_slab_unreclaimable_bytes,
                ),
                ("rss_anon_minus_live_pool", anon_minus_live),
                (
                    "cgroup_anon_deferred_thp_gap",
                    sample.cgroup_anon_deferred_thp_gap_bytes(),
                ),
            ],
        );
        families.extend(fixed_label_counter_u64_samples(
            &self.refaults,
            "kind",
            &[("file", sample.cgroup_workingset_refault_file)],
        ));
        families
    }
}

pub(crate) type LexicalDeltaOverlayStatsReporter =
    Arc<dyn Fn() -> (usize, usize, usize) + Send + Sync>;

pub(super) struct LexicalDeltaOverlayCollector {
    reporter: Arc<RwLock<Option<LexicalDeltaOverlayStatsReporter>>>,
    state: IntGaugeVec,
}

impl LexicalDeltaOverlayCollector {
    pub(super) fn new(reporter: Arc<RwLock<Option<LexicalDeltaOverlayStatsReporter>>>) -> Self {
        let state = IntGaugeVec::new(
            Opts::new(
                "s3search_lexical_delta_overlay_bytes",
                "Resident, pinned-evicted, and configured capacity bytes for the lexical delta overlay cache.",
            ),
            &["kind"],
        )
        .expect("static lexical delta overlay bytes descriptor");
        for label in ["resident", "pinned_evicted", "capacity"] {
            state.with_label_values(&[label]);
        }
        Self { reporter, state }
    }
}

impl Collector for LexicalDeltaOverlayCollector {
    fn desc(&self) -> Vec<&Desc> {
        self.state.desc()
    }

    fn collect(&self) -> Vec<prometheus::proto::MetricFamily> {
        let (resident, pinned_evicted, capacity) = self
            .reporter
            .read()
            .ok()
            .and_then(|guard| guard.as_ref().cloned())
            .map_or((0, 0, 0), |report| report());
        fixed_label_gauge_samples(
            &self.state,
            "kind",
            &[
                ("resident", resident),
                ("pinned_evicted", pinned_evicted),
                ("capacity", capacity),
            ],
        )
    }
}

pub(super) struct SnapshotCacheCollector {
    reporter: Arc<RwLock<Option<SnapshotCacheStatsReporter>>>,
    state: IntGaugeVec,
    policy_bytes: IntGaugeVec,
    policy_state: IntGaugeVec,
}

impl SnapshotCacheCollector {
    pub(super) fn new(reporter: Arc<RwLock<Option<SnapshotCacheStatsReporter>>>) -> Self {
        let state = IntGaugeVec::new(
            Opts::new(
                "s3search_snapshot_cache_bytes",
                "Logical pool-accounted resident bytes across SnapshotCache sub-caches.",
            ),
            &["cache"],
        )
        .expect("static snapshot cache byte metric descriptor");
        for label in [
            "budget",
            "total",
            "compact_candidates",
            "compact_rerank",
            "centroid_directories",
            "packed_manifests",
            "hierarchical_l1",
            "posting_filters",
            "filtered_pages",
            "columnar_rerank",
            "delta_overlays",
            "other",
        ] {
            state.with_label_values(&[label]);
        }
        let policy_bytes = IntGaugeVec::new(
            Opts::new(
                "s3search_snapshot_cache_policy_bytes",
                "Published adaptive pool policy byte floors, ceilings and targets across SnapshotCache.",
            ),
            &["kind"],
        )
        .expect("static snapshot cache policy byte metric descriptor");
        for kind in [
            "rerank_floor",
            "candidates_ceiling",
            "metadata_ceiling",
            "rerank_target",
            "candidates_target",
        ] {
            policy_bytes.with_label_values(&[kind]);
        }
        let policy_state = IntGaugeVec::new(
            Opts::new(
                "s3search_snapshot_cache_policy_state",
                "Adaptive pool policy epoch and cooldown state across SnapshotCache.",
            ),
            &["kind"],
        )
        .expect("static snapshot cache policy state metric descriptor");
        for kind in ["epoch", "cand_relief_hold_epochs"] {
            policy_state.with_label_values(&[kind]);
        }
        Self {
            reporter,
            state,
            policy_bytes,
            policy_state,
        }
    }
}

impl Collector for SnapshotCacheCollector {
    fn desc(&self) -> Vec<&Desc> {
        let mut descs = self.state.desc();
        descs.extend(self.policy_bytes.desc());
        descs.extend(self.policy_state.desc());
        descs
    }

    fn collect(&self) -> Vec<MetricFamily> {
        let reporter = self
            .reporter
            .read()
            .ok()
            .and_then(|guard| guard.as_ref().cloned());
        let stats = reporter.map_or_else(SnapshotCacheStats::default, |report| report());
        let mut families = fixed_label_gauge_samples(
            &self.state,
            "cache",
            &[
                ("budget", stats.budget_bytes),
                ("total", stats.total_bytes),
                ("compact_candidates", stats.compact_candidates_bytes),
                ("compact_rerank", stats.compact_rerank_bytes),
                ("centroid_directories", stats.centroid_directories_bytes),
                ("packed_manifests", stats.packed_manifests_bytes),
                ("hierarchical_l1", stats.hierarchical_l1_bytes),
                ("posting_filters", stats.posting_filters_bytes),
                ("filtered_pages", stats.filtered_pages_bytes),
                ("columnar_rerank", stats.columnar_rerank_bytes),
                ("delta_overlays", stats.delta_overlays_bytes),
                ("other", stats.other_bytes),
            ],
        );
        families.extend(fixed_gauge_samples(
            &self.policy_bytes,
            &[
                ("rerank_floor", stats.policy_rerank_floor_bytes),
                ("candidates_ceiling", stats.policy_candidates_ceiling_bytes),
                ("metadata_ceiling", stats.policy_metadata_ceiling_bytes),
                ("rerank_target", stats.policy_rerank_target_bytes),
                ("candidates_target", stats.policy_candidates_target_bytes),
            ],
        ));
        families.extend(fixed_gauge_u64_samples(
            &self.policy_state,
            &[
                ("epoch", stats.policy_epoch),
                (
                    "cand_relief_hold_epochs",
                    stats.policy_cand_relief_hold_epochs,
                ),
            ],
        ));
        families
    }
}

pub(super) struct AnnQueryWorkspaceCollector {
    budget: Arc<RwLock<Option<Arc<SharedAnnQueryWorkspaceBudget>>>>,
    state: IntGaugeVec,
    #[cfg(test)]
    pub(super) collect_hook: Option<CollectionHook>,
}

impl AnnQueryWorkspaceCollector {
    pub(super) fn new(budget: Arc<RwLock<Option<Arc<SharedAnnQueryWorkspaceBudget>>>>) -> Self {
        let state = IntGaugeVec::new(
            Opts::new(
                "s3search_ann_query_workspace_bytes",
                "Combined logical permit-byte capacity and live charge for compact ANN workspace and centroid-page scoring scratch sharing a configured Engine owner; excludes decoded values, cache ownership, transient allocations and physical RAM.",
            ),
            &["kind"],
        )
        .expect("static shared ANN query-workspace metric descriptor");
        for kind in ["capacity_bytes", "reserved_bytes"] {
            state.with_label_values(&[kind]);
        }
        Self {
            budget,
            state,
            #[cfg(test)]
            collect_hook: None,
        }
    }
}

impl Collector for AnnQueryWorkspaceCollector {
    fn desc(&self) -> Vec<&Desc> {
        self.state.desc()
    }

    fn collect(&self) -> Vec<MetricFamily> {
        #[cfg(test)]
        if let Some(hook) = &self.collect_hook {
            hook(CollectionPoint::BeforeSample);
        }
        let budget = self.budget.read().ok().and_then(|budget| budget.clone());
        let (capacity, reserved) = budget.map_or((0, 0), |budget| {
            (budget.capacity_bytes(), budget.reserved_bytes())
        });
        #[cfg(test)]
        if let Some(hook) = &self.collect_hook {
            hook(CollectionPoint::AfterSample);
        }
        fixed_gauge_samples(
            &self.state,
            &[("capacity_bytes", capacity), ("reserved_bytes", reserved)],
        )
    }
}

pub(super) struct DecodedValueCollector {
    budget: Arc<RwLock<Option<Arc<SharedDecodedValueBudget>>>>,
    state: IntGaugeVec,
    #[cfg(test)]
    pub(super) collect_hook: Option<CollectionHook>,
}

impl DecodedValueCollector {
    pub(super) fn new(budget: Arc<RwLock<Option<Arc<SharedDecodedValueBudget>>>>) -> Self {
        let state = IntGaugeVec::new(
            Opts::new(
                "s3search_decoded_value_bytes",
                "Combined logical permit-byte capacity and live charge for fresh centroid-page and decoded-WAL values sharing a configured Engine owner; excludes decoder transients, other buffers and physical RAM.",
            ),
            &["kind"],
        )
        .expect("static shared decoded-value metric descriptor");
        for kind in ["capacity_bytes", "reserved_bytes"] {
            state.with_label_values(&[kind]);
        }
        Self {
            budget,
            state,
            #[cfg(test)]
            collect_hook: None,
        }
    }
}

impl Collector for DecodedValueCollector {
    fn desc(&self) -> Vec<&Desc> {
        self.state.desc()
    }

    fn collect(&self) -> Vec<MetricFamily> {
        #[cfg(test)]
        if let Some(hook) = &self.collect_hook {
            hook(CollectionPoint::BeforeSample);
        }
        let budget = self.budget.read().ok().and_then(|budget| budget.clone());
        let (capacity, reserved) = budget.map_or((0, 0), |budget| {
            (budget.capacity_bytes(), budget.reserved_bytes())
        });
        #[cfg(test)]
        if let Some(hook) = &self.collect_hook {
            hook(CollectionPoint::AfterSample);
        }
        fixed_gauge_samples(
            &self.state,
            &[("capacity_bytes", capacity), ("reserved_bytes", reserved)],
        )
    }
}

pub(super) struct ConditionalOperationCollector {
    budget: ConditionalOperationBudget,
    capacity: usize,
    state: IntGaugeVec,
    rejections: Option<IntCounterVec>,
    #[cfg(test)]
    pub(super) collect_hook: Option<CollectionHook>,
}

impl ConditionalOperationCollector {
    #[cfg(test)]
    pub(super) fn new(operations: &Arc<Semaphore>, capacity: usize) -> Self {
        Self::from_budget(
            &ConditionalOperationBudget::from_shared_operations(operations.clone()),
            capacity,
            None,
        )
    }

    pub(super) fn from_budget(
        budget: &ConditionalOperationBudget,
        capacity: usize,
        rejections: Option<IntCounterVec>,
    ) -> Self {
        let state = IntGaugeVec::new(
            Opts::new(
                "s3search_conditional_operation_permits",
                "Logical permits in the configured conditional GET/CAS owner, including body processing and encryption/decryption; capacity and in-use samples, not a queue, wait duration or immutable-I/O ownership.",
            ),
            &["kind"],
        )
        .expect("static conditional-operation metric descriptor");
        for kind in ["capacity", "in_use"] {
            state.with_label_values(&[kind]);
        }
        Self {
            budget: budget.clone(),
            capacity,
            state,
            rejections,
            #[cfg(test)]
            collect_hook: None,
        }
    }
}

impl Collector for ConditionalOperationCollector {
    fn desc(&self) -> Vec<&Desc> {
        let mut descriptors = self.state.desc();
        if let Some(rejections) = &self.rejections {
            descriptors.extend(rejections.desc());
        }
        descriptors
    }

    fn collect(&self) -> Vec<MetricFamily> {
        #[cfg(test)]
        if let Some(hook) = &self.collect_hook {
            hook(CollectionPoint::BeforeSample);
        }
        let in_use = self
            .capacity
            .saturating_sub(self.budget.operations().available_permits());
        #[cfg(test)]
        if let Some(hook) = &self.collect_hook {
            hook(CollectionPoint::AfterSample);
        }
        let mut families = fixed_gauge_samples(
            &self.state,
            &[("capacity", self.capacity), ("in_use", in_use)],
        );
        if let Some(rejections) = &self.rejections {
            families.extend(rejections.collect());
        }
        families
    }
}

pub(super) struct ImmutableIoCollector {
    budget: ImmutableIoBudget,
    state: IntGaugeVec,
    active_waits: HistogramVec,
    raw_read_sharing: IntGauge,
    #[cfg(test)]
    pub(super) collect_hook: Option<CollectionHook>,
}

impl ImmutableIoCollector {
    pub(super) fn new(budget: &ImmutableIoBudget) -> Self {
        let state = IntGaugeVec::new(
            Opts::new(
                "s3search_immutable_io_permits",
                "Logical immutable-I/O active capacity/in-use and pending capacity/in-use; optional raw native-inventory LIST/readiness HEADs share this owner, conditional work is excluded; not queue duration.",
            ),
            &["kind"],
        )
        .expect("static immutable-I/O metric descriptor");
        for kind in [
            "active_capacity",
            "active_in_use",
            "pending_capacity",
            "pending_in_use",
        ] {
            state.with_label_values(&[kind]);
        }
        let active_waits = HistogramVec::new(
            HistogramOpts::new(
                "s3search_immutable_io_active_wait_duration_seconds",
                "Local active-semaphore acquisition seconds for the configured immutable-I/O owner; includes explicitly shared raw inventory LIST/readiness HEADs; excludes provider execution, caller-held prepared values and conditional work.",
            )
            .buckets(vec![
                0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1., 2.5, 5., 10., 30.,
                60.,
            ]),
            &["outcome"],
        )
        .expect("static immutable-I/O wait descriptor");
        for outcome in [
            ImmutableIoWaitOutcome::Acquired,
            ImmutableIoWaitOutcome::Deadline,
            ImmutableIoWaitOutcome::Cancelled,
            ImmutableIoWaitOutcome::Closed,
        ] {
            active_waits.with_label_values(&[outcome.label()]);
        }
        let raw_read_sharing = IntGauge::new(
            "s3search_immutable_io_raw_read_sharing",
            "Whether raw native-inventory LIST and readiness HEADs explicitly share this immutable-I/O owner (1/0); conditional work and startup cleanup are controlled separately, not by this flag.",
        )
        .expect("static raw-read sharing metric descriptor");
        raw_read_sharing.set(i64::from(budget.includes_raw_reads()));
        Self {
            budget: budget.clone(),
            state,
            active_waits,
            raw_read_sharing,
            #[cfg(test)]
            collect_hook: None,
        }
    }
}

impl Collector for ImmutableIoCollector {
    fn desc(&self) -> Vec<&Desc> {
        self.state
            .desc()
            .into_iter()
            .chain(self.active_waits.desc())
            .chain(self.raw_read_sharing.desc())
            .collect()
    }

    fn collect(&self) -> Vec<MetricFamily> {
        #[cfg(test)]
        if let Some(hook) = &self.collect_hook {
            hook(CollectionPoint::BeforeSample);
        }
        let (active_capacity, pending_capacity) = self.budget.capacity();
        let active_in_use =
            active_capacity.saturating_sub(self.budget.active_owner().available_permits());
        let pending_in_use = pending_capacity.saturating_sub(self.budget.available_pending());
        #[cfg(test)]
        if let Some(hook) = &self.collect_hook {
            hook(CollectionPoint::AfterSample);
        }
        let mut families = fixed_gauge_samples(
            &self.state,
            &[
                ("active_capacity", active_capacity),
                ("active_in_use", active_in_use),
                ("pending_capacity", pending_capacity),
                ("pending_in_use", pending_in_use),
            ],
        );
        families.extend(self.active_waits.collect());
        self.raw_read_sharing
            .set(i64::from(self.budget.includes_raw_reads()));
        families.extend(self.raw_read_sharing.collect());
        families
    }
}

// Keep the collector Arc concrete while the registry owns its proxy. Acquisition
// observation targets this inner Arc weakly, keeping registry/owner lifetimes acyclic.
pub(super) struct RegisteredImmutableIoCollector(pub(super) Arc<ImmutableIoCollector>);

impl Collector for RegisteredImmutableIoCollector {
    fn desc(&self) -> Vec<&Desc> {
        self.0.desc()
    }

    fn collect(&self) -> Vec<MetricFamily> {
        self.0.collect()
    }
}

// Only acquisition events belong to the shared owner. Existing checkpoint/cache
// observers stay on their adapters and inventory deliberately clears read observers.
impl s3v_objstore::StorageObserver for ImmutableIoCollector {
    fn observe_checkpoint_upload(&self, _bytes: u64) {}

    fn observe_checkpoint_storage_read(&self, _source: &'static str, _bytes: u64) {}

    fn observe_immutable_io_active_wait(&self, outcome: ImmutableIoWaitOutcome, elapsed: Duration) {
        self.active_waits
            .with_label_values(&[outcome.label()])
            .observe(elapsed.as_secs_f64());
    }
}

impl s3v_objstore::ConditionalOperationObserver for Metrics {
    fn observe_conditional_admission_rejection(
        &self,
        operation: ConditionalOperation,
        reason: ConditionalAdmissionRejection,
    ) {
        self.conditional_operation_rejections
            .with_label_values(&[operation.label(), reason.label()])
            .inc();
    }
}

pub(super) fn reader_pin_operation_label(operation: ReaderPinOperation) -> &'static str {
    match operation {
        ReaderPinOperation::Acquire => "acquire",
        ReaderPinOperation::Renew => "renew",
        ReaderPinOperation::Release => "release",
    }
}

impl ReaderPinObserver for Metrics {
    fn observe_reader_pin(
        &self,
        operation: ReaderPinOperation,
        publication_lock_wait: Duration,
        root_update: Duration,
    ) {
        let label = reader_pin_operation_label(operation);
        crate::read_trace::observe("pin_publication_lock_wait", publication_lock_wait);
        crate::read_trace::observe("pin_root_update", root_update);
        for (phase, elapsed) in [
            (READER_PIN_LOCK_WAIT, publication_lock_wait),
            (READER_PIN_ROOT_UPDATE, root_update),
        ] {
            self.reader_pin_phase_duration
                .with_label_values(&[label, phase])
                .observe(elapsed.as_secs_f64());
        }
    }
}

pub(super) struct ShardedQueryTelemetry {
    admission_wait: Histogram,
    plan: Histogram,
    wave_quorum_gap: Histogram,
    slowest_shard: Histogram,
    stage_b_merge: Histogram,
    stage_b_page_wait: Histogram,
    coordinated_wave: IntCounter,
    uncoordinated_scatter: IntCounter,
    quorum_watermark: IntCounter,
    wave_overlap: IntCounter,
    work_steal: IntCounter,
    hedge_launched: IntCounter,
    hedge_won: IntCounter,
    hedge_suppressed_pressure: IntCounter,
    hedge_budget_exhausted: IntCounter,
    stage_b_page_waits: IntCounter,
    stage_b_batches: IntCounter,
    probed_shards: IntCounter,
    stage_b_tasks: IntCounter,
    stage_b_pages: IntCounter,
    pruned_contexts: IntCounter,
    wave_fanout: Histogram,
    route_shadow:
        [[IntCounter; QueryRouteDecision::LABELS.len()]; QueryRouteDecision::LABELS.len()],
    wfq_borrow: IntCounter,
    wfq_reclaim: IntCounter,
    reconcile_exact: IntCounter,
    reconcile_refund: IntCounter,
    reconcile_overrun: IntCounter,
    reconcile_cancelled_unreconciled: IntCounter,
    reconcile_estimated_units: IntCounter,
    reconcile_actual_units: IntCounter,
    reconcile_refunded_units: IntCounter,
    reconcile_overrun_units: IntCounter,
    reconcile_uncompensated_units: IntCounter,
    admission_estimate_drift: IntCounterVec,
    admission_cost_ratio: HistogramVec,
    admission_request_duration: HistogramVec,
    admission_request_cpu_wait: HistogramVec,
    admission_request_lexical_delta_loads: IntCounterVec,
    admission_empty_result_duration: HistogramVec,
}

impl ShardedQueryTelemetry {
    pub(super) fn new(registry: &Registry) -> Self {
        let stage_duration = HistogramVec::new(
            HistogramOpts::new(
                "s3search_sharded_stage_duration_seconds",
                "Latency breakdown across sharded query coordination and Stage B merge phases.",
            )
            .buckets(vec![
                0.0001, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5,
                5.0, 10.0,
            ]),
            &["stage"],
        )
        .expect("static sharded stage duration descriptor");
        registry
            .register(Box::new(stage_duration.clone()))
            .expect("unique metric");
        let admission_wait = stage_duration.with_label_values(&["admission_wait"]);
        let plan = stage_duration.with_label_values(&["plan"]);
        let wave_quorum_gap = stage_duration.with_label_values(&["wave_quorum_gap"]);
        let slowest_shard = stage_duration.with_label_values(&["slowest_shard"]);
        let stage_b_merge = stage_duration.with_label_values(&["stage_b_merge"]);
        let stage_b_page_wait = stage_duration.with_label_values(&["stage_b_page_wait"]);

        let stage_events = IntCounterVec::new(
            Opts::new(
                "s3search_sharded_stage_events_total",
                "Sharded query coordination and Stage B scheduling event counters.",
            ),
            &["stage"],
        )
        .expect("static sharded stage events descriptor");
        registry
            .register(Box::new(stage_events.clone()))
            .expect("unique metric");
        let coordinated_wave = stage_events.with_label_values(&["coordinated_wave"]);
        let uncoordinated_scatter = stage_events.with_label_values(&["uncoordinated_scatter"]);
        let quorum_watermark = stage_events.with_label_values(&["quorum_watermark"]);
        let wave_overlap = stage_events.with_label_values(&["wave_overlap"]);
        let work_steal = stage_events.with_label_values(&["work_steal"]);
        let hedge_launched = stage_events.with_label_values(&["hedge_launched"]);
        let hedge_won = stage_events.with_label_values(&["hedge_won"]);
        let hedge_suppressed_pressure =
            stage_events.with_label_values(&["hedge_suppressed_pressure"]);
        let hedge_budget_exhausted = stage_events.with_label_values(&["hedge_budget_exhausted"]);
        let stage_b_page_waits = stage_events.with_label_values(&["stage_b_page_wait"]);
        let stage_b_batches = stage_events.with_label_values(&["stage_b_batch"]);

        let fanout_shards = IntCounterVec::new(
            Opts::new(
                "s3search_sharded_fanout_shards_total",
                "Shard and Stage B page work items processed or pruned across sharded queries.",
            ),
            &["kind"],
        )
        .expect("static sharded fanout shards descriptor");
        registry
            .register(Box::new(fanout_shards.clone()))
            .expect("unique metric");
        let probed_shards = fanout_shards.with_label_values(&["probed"]);
        let stage_b_tasks = fanout_shards.with_label_values(&["stage_b_tasks"]);
        let stage_b_pages = fanout_shards.with_label_values(&["stage_b_pages"]);
        let pruned_contexts = fanout_shards.with_label_values(&["pruned_contexts"]);

        let wave_fanout = Histogram::with_opts(
            HistogramOpts::new(
                "s3search_sharded_wave_fanout",
                "Admitted shard wave widths dispatched per sharded probe step.",
            )
            .buckets(vec![1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]),
        )
        .expect("static sharded wave fanout descriptor");
        registry
            .register(Box::new(wave_fanout.clone()))
            .expect("unique metric");

        let route_shadow_vec = IntCounterVec::new(
            Opts::new(
                "s3search_query_route_shadow_total",
                "Shadow cost-model route proposals compared against actual planner route decisions.",
            ),
            &["actual", "proposed"],
        )
        .expect("static shadow query route descriptor");
        registry
            .register(Box::new(route_shadow_vec.clone()))
            .expect("unique metric");
        let route_shadow = std::array::from_fn(|actual_idx| {
            std::array::from_fn(|proposed_idx| {
                route_shadow_vec.with_label_values(&[
                    QueryRouteDecision::LABELS[actual_idx],
                    QueryRouteDecision::LABELS[proposed_idx],
                ])
            })
        });

        let wfq_events = IntCounterVec::new(
            Opts::new(
                "s3search_admission_wfq_events_total",
                "Lock-free Weighted Fair Queuing borrow and quiet-tenant reclaim counters.",
            ),
            &["event"],
        )
        .expect("static WFQ events descriptor");
        registry
            .register(Box::new(wfq_events.clone()))
            .expect("unique metric");
        let wfq_borrow = wfq_events.with_label_values(&["borrow"]);
        let wfq_reclaim = wfq_events.with_label_values(&["reclaim"]);

        let reconcile_events = IntCounterVec::new(
            Opts::new(
                "s3search_admission_reconcile_total",
                "Two-phase admission work reconciliation outcomes.",
            ),
            &["outcome"],
        )
        .expect("static admission reconcile events descriptor");
        registry
            .register(Box::new(reconcile_events.clone()))
            .expect("unique metric");
        let reconcile_exact = reconcile_events.with_label_values(&["exact"]);
        let reconcile_refund = reconcile_events.with_label_values(&["refund"]);
        let reconcile_overrun = reconcile_events.with_label_values(&["overrun"]);
        let reconcile_cancelled_unreconciled =
            reconcile_events.with_label_values(&["cancelled_unreconciled"]);

        let reconcile_units = IntCounterVec::new(
            Opts::new(
                "s3search_admission_reconcile_units_total",
                "Estimated, actual, refunded, overrun, and uncompensated admission work units.",
            ),
            &["kind"],
        )
        .expect("static admission reconcile units descriptor");
        registry
            .register(Box::new(reconcile_units.clone()))
            .expect("unique metric");
        let reconcile_estimated_units = reconcile_units.with_label_values(&["estimated"]);
        let reconcile_actual_units = reconcile_units.with_label_values(&["actual"]);
        let reconcile_refunded_units = reconcile_units.with_label_values(&["refunded"]);
        let reconcile_overrun_units = reconcile_units.with_label_values(&["overrun"]);
        let reconcile_uncompensated_units = reconcile_units.with_label_values(&["uncompensated"]);

        let admission_estimate_drift = IntCounterVec::new(
            Opts::new(
                "s3search_admission_estimate_drift_total",
                "Observation-only count of measured vs estimated admission work unit drift by workload and direction.",
            ),
            &["workload", "direction"],
        )
        .expect("static admission estimate drift descriptor");
        registry
            .register(Box::new(admission_estimate_drift.clone()))
            .expect("unique metric");

        let admission_cost_ratio = HistogramVec::new(
            HistogramOpts::new(
                "s3search_admission_cost_ratio",
                "Observation-only ratio of measured actual to estimated admission work units by workload.",
            )
            .buckets(vec![0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 4.0, 8.0]),
            &["workload"],
        )
        .expect("static admission cost ratio descriptor");
        registry
            .register(Box::new(admission_cost_ratio.clone()))
            .expect("unique metric");

        let admission_request_duration = HistogramVec::new(
            HistogramOpts::new(
                "s3search_admission_request_duration_seconds",
                "Observation-only duration of admitted requests from guard creation to reconciliation by workload.",
            )
            .buckets(vec![
                0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0,
            ]),
            &["workload"],
        )
        .expect("static admission request duration descriptor");
        registry
            .register(Box::new(admission_request_duration.clone()))
            .expect("unique metric");

        let admission_request_cpu_wait = HistogramVec::new(
            HistogramOpts::new(
                "s3search_admission_request_cpu_wait_seconds",
                "Observation-only accumulated CPU permit wait seconds per admitted request by workload.",
            )
            .buckets(vec![
                0.0005, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5,
            ]),
            &["workload"],
        )
        .expect("static admission request cpu wait descriptor");
        registry
            .register(Box::new(admission_request_cpu_wait.clone()))
            .expect("unique metric");

        let admission_request_lexical_delta_loads = IntCounterVec::new(
            Opts::new(
                "s3search_admission_request_lexical_delta_loads_total",
                "Observation-only count of cold or bypassed lexical delta overlay loads during admitted requests by workload.",
            ),
            &["workload"],
        )
        .expect("static admission request lexical delta loads descriptor");
        registry
            .register(Box::new(admission_request_lexical_delta_loads.clone()))
            .expect("unique metric");

        let admission_empty_result_duration = HistogramVec::new(
            HistogramOpts::new(
                "s3search_admission_empty_result_duration_seconds",
                "Observation-only elapsed duration of admitted requests that returned empty results by workload.",
            )
            .buckets(vec![
                0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0,
            ]),
            &["workload"],
        )
        .expect("static admission empty result duration descriptor");
        registry
            .register(Box::new(admission_empty_result_duration.clone()))
            .expect("unique metric");

        Self {
            admission_wait,
            plan,
            wave_quorum_gap,
            slowest_shard,
            stage_b_merge,
            stage_b_page_wait,
            coordinated_wave,
            uncoordinated_scatter,
            quorum_watermark,
            wave_overlap,
            work_steal,
            hedge_launched,
            hedge_won,
            hedge_suppressed_pressure,
            hedge_budget_exhausted,
            stage_b_page_waits,
            stage_b_batches,
            probed_shards,
            stage_b_tasks,
            stage_b_pages,
            pruned_contexts,
            wave_fanout,
            route_shadow,
            wfq_borrow,
            wfq_reclaim,
            reconcile_exact,
            reconcile_refund,
            reconcile_overrun,
            reconcile_cancelled_unreconciled,
            reconcile_estimated_units,
            reconcile_actual_units,
            reconcile_refunded_units,
            reconcile_overrun_units,
            reconcile_uncompensated_units,
            admission_estimate_drift,
            admission_cost_ratio,
            admission_request_duration,
            admission_request_cpu_wait,
            admission_request_lexical_delta_loads,
            admission_empty_result_duration,
        }
    }

    pub(super) fn observe_admission_wait(&self, wait: Duration) {
        self.admission_wait.observe(wait.as_secs_f64());
    }

    pub(super) fn observe_plan(&self, elapsed: Duration) {
        self.plan.observe(elapsed.as_secs_f64());
    }

    pub(super) fn observe_wave(
        &self,
        coordinated: bool,
        width: usize,
        slowest_shard: Duration,
        quorum_gap: Option<Duration>,
        quorum_triggered: bool,
    ) {
        if coordinated {
            self.coordinated_wave.inc();
        } else {
            self.uncoordinated_scatter.inc();
        }
        self.wave_fanout.observe(width as f64);
        self.probed_shards.inc_by(width as u64);
        self.slowest_shard.observe(slowest_shard.as_secs_f64());
        if let Some(gap) = quorum_gap {
            self.wave_quorum_gap.observe(gap.as_secs_f64());
        }
        if quorum_triggered {
            self.quorum_watermark.inc();
        }
    }

    pub(super) fn observe_wave_overlap(&self) {
        self.wave_overlap.inc();
    }

    pub(super) fn observe_stage_b_merge(&self, elapsed: Duration, shard_tasks: usize) {
        self.stage_b_batches.inc();
        self.stage_b_merge.observe(elapsed.as_secs_f64());
        self.stage_b_tasks.inc_by(shard_tasks as u64);
    }

    pub(super) fn observe_stage_b_page_wait(&self, waits: u64, wait_samples: &[Duration]) {
        if waits == 0 {
            return;
        }
        self.stage_b_page_waits.inc_by(waits);
        for &wait in wait_samples {
            self.stage_b_page_wait.observe(wait.as_secs_f64());
        }
    }

    pub(super) fn observe_stage_b_pages(&self, pages: u64) {
        if pages > 0 {
            self.stage_b_pages.inc_by(pages);
        }
    }

    pub(super) fn observe_pruned_contexts(&self, count: usize) {
        if count > 0 {
            self.pruned_contexts.inc_by(count as u64);
        }
    }

    pub(super) fn observe_query_route_shadow(
        &self,
        actual: QueryRouteDecision,
        proposed: QueryRouteDecision,
    ) {
        self.route_shadow[actual as usize][proposed as usize].inc();
    }
}

impl Metrics {
    pub(crate) fn observe_sharded_work_steal(&self) {
        self.inner.sharded_telemetry.work_steal.inc();
    }

    pub(crate) fn observe_sharded_hedge_launched(&self) {
        self.inner.sharded_telemetry.hedge_launched.inc();
    }

    pub(crate) fn observe_sharded_hedge_won(&self) {
        self.inner.sharded_telemetry.hedge_won.inc();
    }

    pub(crate) fn observe_sharded_hedge_suppressed_pressure(&self) {
        self.inner.sharded_telemetry.hedge_suppressed_pressure.inc();
    }

    pub(crate) fn observe_sharded_hedge_budget_exhausted(&self) {
        self.inner.sharded_telemetry.hedge_budget_exhausted.inc();
    }

    pub(crate) fn observe_admission_wfq(&self, borrowed: bool, reclaimed: bool) {
        if borrowed {
            self.inner.sharded_telemetry.wfq_borrow.inc();
        }
        if reclaimed {
            self.inner.sharded_telemetry.wfq_reclaim.inc();
        }
    }

    pub(crate) fn observe_admission_reconcile(&self, summary: &crate::admission::ReconcileSummary) {
        if summary.already_reconciled {
            return;
        }
        let tel = &self.inner.sharded_telemetry;
        tel.reconcile_estimated_units
            .inc_by(summary.estimated_units);
        tel.reconcile_actual_units
            .inc_by(summary.effective_actual_units);
        if summary.skipped_stale_policy {
            return;
        }
        if summary.refunded_units > 0 {
            tel.reconcile_refund.inc();
            tel.reconcile_refunded_units.inc_by(summary.refunded_units);
        } else if summary.effective_actual_units > summary.estimated_units {
            tel.reconcile_overrun.inc();
            if summary.overrun_debited_units > 0 {
                tel.reconcile_overrun_units
                    .inc_by(summary.overrun_debited_units);
            }
            if summary.uncompensated_units > 0 {
                tel.reconcile_uncompensated_units
                    .inc_by(summary.uncompensated_units);
            }
        } else {
            tel.reconcile_exact.inc();
        }
    }

    pub(crate) fn observe_admission_cancelled_unreconciled(
        &self,
        estimated_units: u64,
        uncompensated_units: u64,
    ) {
        let tel = &self.inner.sharded_telemetry;
        tel.reconcile_cancelled_unreconciled.inc();
        tel.reconcile_estimated_units.inc_by(estimated_units);
        if uncompensated_units > 0 {
            tel.reconcile_uncompensated_units
                .inc_by(uncompensated_units);
        }
    }

    pub(crate) fn observe_admission_measured(
        &self,
        workload: &'static str,
        estimated_units: u64,
        actual_units: u64,
        duration: Duration,
    ) {
        let workload = sanitize_admission_workload_label(workload);
        let direction = if actual_units > estimated_units {
            "underestimated"
        } else if actual_units < estimated_units {
            "overestimated"
        } else {
            "exact"
        };
        let tel = &self.inner.sharded_telemetry;
        tel.admission_estimate_drift
            .with_label_values(&[workload, direction])
            .inc();
        if estimated_units > 0 {
            tel.admission_cost_ratio
                .with_label_values(&[workload])
                .observe(actual_units as f64 / estimated_units as f64);
        }
        tel.admission_request_duration
            .with_label_values(&[workload])
            .observe(duration.as_secs_f64());
    }

    pub(crate) fn observe_request_resources(
        &self,
        workload: &'static str,
        resources: &crate::api::RequestResourceSnapshot,
        duration: Duration,
    ) {
        let workload = sanitize_admission_workload_label(workload);
        let tel = &self.inner.sharded_telemetry;
        tel.admission_request_cpu_wait
            .with_label_values(&[workload])
            .observe(resources.cpu_permit_wait_us as f64 / 1_000_000.0);
        if resources.lexical_delta_overlay_loads > 0 {
            tel.admission_request_lexical_delta_loads
                .with_label_values(&[workload])
                .inc_by(resources.lexical_delta_overlay_loads);
        }
        if resources.result_empty {
            tel.admission_empty_result_duration
                .with_label_values(&[workload])
                .observe(duration.as_secs_f64());
        }
    }
}

fn sanitize_admission_workload_label(workload: &'static str) -> &'static str {
    match workload {
        "point_read"
        | "vector_query"
        | "filtered_or_hybrid_query"
        | "batch_query"
        | "mutation"
        | "admin"
        | "unknown" => workload,
        _ => "unknown",
    }
}
