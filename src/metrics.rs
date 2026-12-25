//! Process-local fixed-cardinality metrics; scraping performs no storage I/O.
use crate::{Error, Result};
use prometheus::{
    CounterVec, Encoder, Histogram, HistogramOpts, HistogramVec, IntCounter, IntCounterVec,
    IntGauge, IntGaugeVec, Opts, Registry, TextEncoder,
};
use s3v_commit::ReaderPinOperation;
use s3v_objstore::{ConditionalOperationBudget, ImmutableIoBudget};
use s3v_query::snapshot::{SharedAnnQueryWorkspaceBudget, SharedDecodedValueBudget};
use std::{
    sync::{
        Arc, RwLock,
        atomic::{AtomicI64, Ordering},
    },
    time::Duration,
};
#[cfg(test)]
use tokio::sync::Semaphore;

mod collectors;
mod filtered_queries;
mod guards;
mod process_memory;
mod server;
#[cfg(test)]
mod tests;

use collectors::{
    AnnQueryWorkspaceCollector, ConditionalOperationCollector, DecodedValueCollector,
    ImmutableIoCollector, LexicalDeltaOverlayCollector, LexicalDeltaOverlayStatsReporter,
    ProcessMemoryCollector, ProcessMemoryExtraCollector, READER_PIN_LOCK_WAIT,
    READER_PIN_ROOT_UPDATE, RegisteredImmutableIoCollector, ShardedQueryTelemetry,
    SnapshotCacheCollector, SnapshotCacheOverheadCollector, SnapshotCacheStatsReporter,
    reader_pin_operation_label,
};
use filtered_queries::{FilteredQueryMetrics, FilteredQueryObservation};
pub use filtered_queries::{
    FilteredQueryObserver, FilteredQueryOutcome, FilteredQueryReport, FilteredQueryRoute,
};
pub(crate) use guards::capacity_resource;
pub use guards::{
    ApiGuard, Operation, OperationGuard, PolicyRpcGuard, PolicyRpcOperation, PolicyRpcOutcome,
};
use guards::{ApiOutcome, OperationOutcome};
pub use process_memory::{ProcessMemorySample, ProcessMemorySampler};
pub use server::MetricsServer;
pub(crate) use server::Readiness;
#[cfg(test)]
pub(crate) use tests::parser_tests;

const READER_PIN_OPERATIONS: [ReaderPinOperation; 3] = [
    ReaderPinOperation::Acquire,
    ReaderPinOperation::Renew,
    ReaderPinOperation::Release,
];

const DISK_CACHE_FADVISE_OPS: [&str; 8] = [
    "write",
    "read",
    "range_read",
    "wal_write",
    "manifest_write",
    "manifest_read",
    "wal_read",
    "legacy_verify",
];

const DISK_CACHE_BYPASS_REASONS: [&str; 6] = [
    "dirty_budget",
    "busy",
    "oversized",
    "over_capacity",
    "reserve",
    "rejected",
];

const CPU_PERMIT_STAGES: [&str; 7] = [
    "candidate_decode",
    "rerank",
    "centroid_scoring",
    "posting_scoring",
    "overlay_scoring",
    "wal_replay",
    "other",
];

const CPU_PERMIT_OUTCOMES: [&str; 8] = [
    "immediate",
    "waited",
    "zero_wait_rejected",
    "tenant_capacity",
    "timeout",
    "closed",
    "cancelled",
    "other",
];

const CPU_SCORING_PATHS: [&str; 3] = ["posting_scoring", "bundle_scoring", "other"];

#[derive(Clone)]
pub struct Metrics {
    inner: Arc<MetricsInner>,
}

impl std::ops::Deref for Metrics {
    type Target = MetricsInner;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

#[doc(hidden)]
pub struct MetricsInner {
    registry: Registry,
    filtered_queries: FilteredQueryMetrics,
    sharded_telemetry: ShardedQueryTelemetry,
    completed: IntCounterVec,
    completed_handles: [[IntCounter; OperationOutcome::COUNT]; Operation::COUNT],
    duration_handles: [Histogram; Operation::COUNT],
    inflight_handles: [IntGauge; Operation::COUNT],
    indexing_lag: Histogram,
    job_backlog: HistogramVec,
    pins: Histogram,
    gc_candidates: Histogram,
    deleted_objects: IntCounter,
    checkpoint_uploaded_objects: IntCounter,
    checkpoint_uploaded_bytes: IntCounter,
    checkpoint_builds: IntCounterVec,
    checkpoint_delta_skips: IntCounterVec,
    lexical_delta_overlay_events: IntCounterVec,
    #[cfg_attr(not(feature = "lexical-search"), allow(dead_code))]
    lexical_delta_overlay_reporter: Arc<RwLock<Option<LexicalDeltaOverlayStatsReporter>>>,
    lexical_delta_overlay_load_duration: Histogram,
    checkpoint_logical_wal_bytes: IntCounterVec,
    checkpoint_physical_upload_bytes: IntCounterVec,
    checkpoint_physical_upload_objects: IntCounterVec,
    maintenance_io_ops: IntCounterVec,
    maintenance_io_bytes: IntCounterVec,
    maintenance_io_throttled: IntCounterVec,
    maintenance_io_throttle_wait_seconds: CounterVec,
    checkpoint_storage_reads: IntCounterVec,
    checkpoint_storage_read_object: IntCounter,
    checkpoint_storage_read_disk: IntCounter,
    checkpoint_storage_read_bytes: IntCounterVec,
    checkpoint_storage_read_bytes_object: IntCounter,
    checkpoint_storage_read_bytes_disk: IntCounter,
    checkpoint_disk_cache_events: IntCounterVec,
    pub(super) checkpoint_disk_cache_state: IntGaugeVec,
    disk_cache_write_bytes: IntCounterVec,
    disk_cache_dirty_bytes: IntGauge,
    disk_cache_writeback_seconds: HistogramVec,
    disk_cache_fadvise_bytes: IntCounterVec,
    disk_cache_fadvise_errors: IntCounterVec,
    disk_cache_insert_bypass: IntCounterVec,
    immutable_hedge_handles: [IntCounter; 5],
    build_page_reservations: IntCounterVec,
    build_page_state: IntGaugeVec,
    build_training_reservations: IntCounterVec,
    build_training_state: IntGaugeVec,
    pub(super) wal_commit_rejection_batches: IntCounter,
    pub(super) wal_commit_rejection_bytes: IntCounter,
    api_write_unavailable: IntCounterVec,
    index_write_rejections: IntCounterVec,
    commit_wait: Histogram,
    queue_publication: Histogram,
    put_groups: IntCounterVec,
    write_conditional_puts: IntCounter,
    peak_retained_wal: Arc<AtomicI64>,
    peak_retained_wal_metric: IntGauge,
    pending_tickets: IntGauge,
    compaction_watermarks: IntGaugeVec,
    compaction_polls: IntCounter,
    pub(super) reader_pin_phase_duration: HistogramVec,
    compaction_blockers: IntGaugeVec,
    compaction_blocker_lease_ms: IntGaugeVec,
    centroid_page_lookup_cache: IntCounter,
    centroid_page_lookup_storage: IntCounter,
    decoded_centroid_page_events: IntCounterVec,
    decoded_centroid_page_state: IntGaugeVec,
    centroid_page_scratch_events: IntCounterVec,
    centroid_page_scratch_state: IntGaugeVec,
    decoded_wal_batch_reservations: IntCounterVec,
    decoded_wal_batch_state: IntGaugeVec,
    ann_query_workspace_budget: Arc<RwLock<Option<Arc<SharedAnnQueryWorkspaceBudget>>>>,
    decoded_value_budget: Arc<RwLock<Option<Arc<SharedDecodedValueBudget>>>>,
    snapshot_cache_reporter: Arc<RwLock<Option<SnapshotCacheStatsReporter>>>,
    process_memory_sampler: Arc<RwLock<Option<ProcessMemorySampler>>>,
    compact_workspace_reservations: IntCounterVec,
    compact_workspace_state: IntGaugeVec,
    centroid_query_routes: IntCounterVec,
    pub(super) conditional_operation_rejections: IntCounterVec,
    pub(super) search_capacity_rejections: IntCounterVec,
    pub(super) write_capacity_rejections: IntCounterVec,
    search_phase_selection: Histogram,
    search_phase_execution: Histogram,
    search_phase_finalization: Histogram,
    checkpoint_loads: IntCounterVec,
    centroid_page_read_bytes: IntCounter,
    compact_page_reads: IntCounterVec,
    compact_page_read_candidate: IntCounter,
    compact_page_read_rerank: IntCounter,
    filtered_page_lookup_cache: IntCounter,
    filtered_page_lookup_storage: IntCounter,
    posting_filter_lookup_handles: [[IntCounter; 4]; 2],
    api_completed_handles: [IntCounter; ApiOutcome::ALL.len()],
    api_duration: Histogram,
    api_inflight: IntGauge,
    admission_decisions: IntCounterVec,
    admission_workload: IntCounterVec,
    admission_enforced: IntGauge,
    admission_duration: Histogram,
    policy_refresh: IntCounterVec,
    pub(super) policy_rpc_handles:
        [[IntCounter; PolicyRpcOutcome::COUNT]; PolicyRpcOperation::COUNT],
    admission_cache: IntGaugeVec,
    maintenance_passes: IntCounterVec,
    maintenance_pages: IntCounterVec,
    maintenance_items: IntCounterVec,
    maintenance_duration: HistogramVec,
    maintenance_last_progress_ms: IntGaugeVec,
    metering_emitted_events: IntCounter,
    metering_dropped_events: IntCounter,
    metering_flush_errors: IntCounter,
    observability_emitted_events: IntCounter,
    observability_dropped_events: IntCounter,
    observability_flush_errors: IntCounter,
    eventual_bg_refresh_attempt: IntCounter,
    eventual_bg_refresh_ok: IntCounter,
    eventual_bg_refresh_error: IntCounter,
    eventual_bg_refresh_fenced: IntCounter,
    eventual_bg_refresh_superseded: IntCounter,
    eventual_bg_refresh_gets: IntCounter,
    eventual_bg_refresh_get_errors: IntCounter,
    cpu_permit_events: IntCounterVec,
    cpu_scoring_permit_events: IntCounterVec,
    index_freshness_refresh_attempt: IntCounter,
    index_freshness_refresh_ok: IntCounter,
    index_freshness_refresh_reused_bitmap: IntCounter,
    index_freshness_refresh_fetched_bitmap: IntCounter,
    index_freshness_refresh_fallback: IntCounter,
    index_freshness_refresh_error: IntCounter,
    index_freshness_refresh_singleflight_join: IntCounter,
    index_freshness_gets: IntCounter,
    index_freshness_shards_verified: IntCounter,
    index_freshness_shards_changed: IntCounter,
    index_freshness_shards_active_writer: IntCounter,
    index_freshness_shards_unverified: IntCounter,
    group_dir_member_collect: [IntCounter; GroupDirectoryMemberCollectOutcome::ALL.len()],
    group_dir_group_verify: [IntCounter; GroupDirectoryGroupVerifyOutcome::ALL.len()],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum GroupDirectoryMemberCollectOutcome {
    MissingSnapshot = 0,
    StaleWithoutProof = 1,
    MissingManifest = 2,
    NewerWal = 3,
    MissingResidentSummary = 4,
    MissingPageFilter = 5,
    MissingMergedHints = 6,
    MissingBothSummaries = 7,
    InvalidOrTruncatedHints = 8,
    DeltaOverlay = 9,
    CompleteMember = 10,
    PageFilterOnly = 11,
}

impl GroupDirectoryMemberCollectOutcome {
    pub(crate) const ALL: [Self; 12] = [
        Self::MissingSnapshot,
        Self::StaleWithoutProof,
        Self::MissingManifest,
        Self::NewerWal,
        Self::MissingResidentSummary,
        Self::MissingPageFilter,
        Self::MissingMergedHints,
        Self::MissingBothSummaries,
        Self::InvalidOrTruncatedHints,
        Self::DeltaOverlay,
        Self::CompleteMember,
        Self::PageFilterOnly,
    ];

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::MissingSnapshot => "missing_snapshot",
            Self::StaleWithoutProof => "stale_without_proof",
            Self::MissingManifest => "missing_manifest",
            Self::NewerWal => "newer_wal",
            Self::MissingResidentSummary => "missing_resident_summary",
            Self::MissingPageFilter => "missing_page_filter",
            Self::MissingMergedHints => "missing_merged_hints",
            Self::MissingBothSummaries => "missing_both_summaries",
            Self::InvalidOrTruncatedHints => "invalid_or_truncated_hints",
            Self::DeltaOverlay => "delta_overlay",
            Self::CompleteMember => "complete_member",
            Self::PageFilterOnly => "page_filter_only",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum GroupDirectoryGroupVerifyOutcome {
    IncompleteGroup = 0,
    MissingMemberSnapshot = 1,
    FreshnessVerdictFailed = 2,
    MemberCutMismatch = 3,
    VerifiedGroup = 4,
}

impl GroupDirectoryGroupVerifyOutcome {
    pub(crate) const ALL: [Self; 5] = [
        Self::IncompleteGroup,
        Self::MissingMemberSnapshot,
        Self::FreshnessVerdictFailed,
        Self::MemberCutMismatch,
        Self::VerifiedGroup,
    ];

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::IncompleteGroup => "incomplete_group",
            Self::MissingMemberSnapshot => "missing_member_snapshot",
            Self::FreshnessVerdictFailed => "freshness_verdict_failed",
            Self::MemberCutMismatch => "member_cut_mismatch",
            Self::VerifiedGroup => "verified_group",
        }
    }
}

impl Default for Metrics {
    fn default() -> Self {
        Self {
            inner: Arc::new(MetricsInner::default()),
        }
    }
}

impl Default for MetricsInner {
    fn default() -> Self {
        let registry = Registry::new();
        let filtered_queries = FilteredQueryMetrics::new(&registry);
        let sharded_telemetry = ShardedQueryTelemetry::new(&registry);
        let checkpoint_loads = IntCounterVec::new(
            Opts::new(
                "s3search_checkpoint_loads_total",
                "Canonical checkpoint loads and overlapping cache misses.",
            ),
            &["event"],
        )
        .expect("static metric descriptor");
        for event in [
            "fetch",
            "overlap",
            "packed_manifest_fetch",
            "packed_manifest_overlap",
            "packed_page_fetch",
            "packed_page_overlap",
        ] {
            checkpoint_loads.with_label_values(&[event]);
        }
        registry
            .register(Box::new(checkpoint_loads.clone()))
            .expect("unique metric");
        let reader_pin_phase_duration = HistogramVec::new(
            HistogramOpts::new(
                "s3search_reader_pin_phase_duration_seconds",
                "Publication lock wait and Root update durations for completed native reader-pin operations. Root updates include storage access and contention retries.",
            )
            .buckets(vec![
                0.001, 0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5,
                0.75, 1., 1.5, 2., 5., 10.,
            ]),
            &["operation", "phase"],
        )
        .expect("static metric descriptor");
        for operation in READER_PIN_OPERATIONS {
            for phase in [READER_PIN_LOCK_WAIT, READER_PIN_ROOT_UPDATE] {
                reader_pin_phase_duration
                    .with_label_values(&[reader_pin_operation_label(operation), phase]);
            }
        }
        registry
            .register(Box::new(reader_pin_phase_duration.clone()))
            .expect("unique metric");
        let checkpoint_uploaded_objects = IntCounter::new(
            "s3search_checkpoint_uploaded_objects_total",
            "Successful new checkpoint object PUT calls at the storage adapter.",
        )
        .expect("static metric descriptor");
        let checkpoint_uploaded_bytes = IntCounter::new(
            "s3search_checkpoint_uploaded_bytes_total",
            "Encoded bytes in successful new checkpoint object PUT calls, excluding transport retries.",
        )
        .expect("static metric descriptor");
        registry
            .register(Box::new(checkpoint_uploaded_objects.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(checkpoint_uploaded_bytes.clone()))
            .expect("unique metric");
        let checkpoint_builds = IntCounterVec::new(
            Opts::new(
                "s3search_checkpoint_builds_total",
                "Completed checkpoint builds by mode and incremental fallback reason.",
            ),
            &["mode", "fallback_reason"],
        )
        .expect("static metric descriptor");
        let checkpoint_delta_skips = IntCounterVec::new(
            Opts::new(
                "s3search_checkpoint_delta_skips_total",
                "Checkpoint builds that skipped the L1 delta-segment path, by skip reason.",
            ),
            &["reason"],
        )
        .expect("static metric descriptor");
        let lexical_delta_overlay_events = IntCounterVec::new(
            Opts::new(
                "s3search_lexical_delta_overlay_events_total",
                "Lexical delta overlay resolution outcomes.",
            ),
            &["outcome"],
        )
        .expect("static metric descriptor");
        let lexical_delta_overlay_reporter = Arc::new(RwLock::new(None));
        let lexical_delta_overlay_load_duration = Histogram::with_opts(
            HistogramOpts::new(
                "s3search_lexical_delta_overlay_load_duration_seconds",
                "Latency of cold or bypassed lexical delta overlay loads.",
            )
            .buckets(vec![
                0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0,
            ]),
        )
        .expect("static metric descriptor");
        let checkpoint_logical_wal_bytes = IntCounterVec::new(
            Opts::new(
                "s3search_checkpoint_logical_wal_bytes_total",
                "Unindexed WAL batch bytes covered by completed checkpoint builds, by mode.",
            ),
            &["mode"],
        )
        .expect("static metric descriptor");
        let checkpoint_physical_upload_bytes = IntCounterVec::new(
            Opts::new(
                "s3search_checkpoint_physical_upload_bytes_total",
                "Encoded physical bytes uploaded during completed checkpoint builds, by mode.",
            ),
            &["mode"],
        )
        .expect("static metric descriptor");
        let checkpoint_physical_upload_objects = IntCounterVec::new(
            Opts::new(
                "s3search_checkpoint_physical_upload_objects_total",
                "Physical objects uploaded during completed checkpoint builds, by mode.",
            ),
            &["mode"],
        )
        .expect("static metric descriptor");
        let maintenance_io_ops = IntCounterVec::new(
            Opts::new(
                "s3search_maintenance_io_ops_total",
                "Background maintenance storage operations admitted by the rate limiter.",
            ),
            &["kind"],
        )
        .expect("static metric descriptor");
        let maintenance_io_bytes = IntCounterVec::new(
            Opts::new(
                "s3search_maintenance_io_bytes_total",
                "Background maintenance storage bytes admitted by the rate limiter.",
            ),
            &["kind"],
        )
        .expect("static metric descriptor");
        let maintenance_io_throttled = IntCounterVec::new(
            Opts::new(
                "s3search_maintenance_io_throttled_total",
                "Background maintenance storage requests delayed by the rate limiter.",
            ),
            &["kind"],
        )
        .expect("static metric descriptor");
        let maintenance_io_throttle_wait_seconds = CounterVec::new(
            Opts::new(
                "s3search_maintenance_io_throttle_wait_seconds_total",
                "Total sleep duration imposed by the background maintenance I/O rate limiter.",
            ),
            &["kind"],
        )
        .expect("static metric descriptor");
        registry
            .register(Box::new(checkpoint_builds.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(checkpoint_delta_skips.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(lexical_delta_overlay_events.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(LexicalDeltaOverlayCollector::new(
                lexical_delta_overlay_reporter.clone(),
            )))
            .expect("unique metric");
        registry
            .register(Box::new(lexical_delta_overlay_load_duration.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(checkpoint_logical_wal_bytes.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(checkpoint_physical_upload_bytes.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(checkpoint_physical_upload_objects.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(maintenance_io_ops.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(maintenance_io_bytes.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(maintenance_io_throttled.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(maintenance_io_throttle_wait_seconds.clone()))
            .expect("unique metric");
        let checkpoint_storage_reads = IntCounterVec::new(
            Opts::new(
                "s3search_checkpoint_storage_reads_total",
                "Checksum-verified protected checkpoint reads by storage tier.",
            ),
            &["source"],
        )
        .expect("static metric descriptor");
        let checkpoint_storage_read_bytes = IntCounterVec::new(
            Opts::new(
                "s3search_checkpoint_storage_read_bytes_total",
                "Encoded bytes in checksum-verified protected checkpoint reads by storage tier.",
            ),
            &["source"],
        )
        .expect("static metric descriptor");
        let checkpoint_storage_read_object =
            checkpoint_storage_reads.with_label_values(&["object"]);
        let checkpoint_storage_read_disk = checkpoint_storage_reads.with_label_values(&["disk"]);
        let checkpoint_storage_read_bytes_object =
            checkpoint_storage_read_bytes.with_label_values(&["object"]);
        let checkpoint_storage_read_bytes_disk =
            checkpoint_storage_read_bytes.with_label_values(&["disk"]);
        registry
            .register(Box::new(checkpoint_storage_reads.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(checkpoint_storage_read_bytes.clone()))
            .expect("unique metric");
        let checkpoint_disk_cache_events = IntCounterVec::new(
            Opts::new(
                "s3search_checkpoint_disk_cache_events_total",
                "Ciphertext disk-cache read, write and eviction outcomes; fallback remains authoritative.",
            ),
            &["operation", "outcome"],
        )
        .expect("static metric descriptor");
        for (operation, outcomes) in [
            (
                "read",
                vec![
                    "hit", "miss", "missing", "busy", "corrupt", "timeout", "error",
                ],
            ),
            (
                "write",
                vec![
                    "stored",
                    "rejected",
                    "oversized",
                    "over_capacity",
                    "busy",
                    "reserve",
                    "space_error",
                    "error",
                ],
            ),
            ("eviction", vec!["capacity", "replacement", "corrupt"]),
        ] {
            for outcome in outcomes {
                checkpoint_disk_cache_events.with_label_values(&[operation, outcome]);
            }
        }
        registry
            .register(Box::new(checkpoint_disk_cache_events.clone()))
            .expect("unique metric");
        let checkpoint_disk_cache_state = IntGaugeVec::new(
            Opts::new(
                "s3search_checkpoint_disk_cache",
                "Configured or logical ciphertext disk-cache state; not actual filesystem allocation.",
            ),
            &["kind"],
        )
        .expect("static metric descriptor");
        for kind in [
            "entries",
            "charged_bytes",
            "capacity_bytes",
            "reserve_bytes",
            "metadata_bytes",
            "ghost_entries",
        ] {
            checkpoint_disk_cache_state.with_label_values(&[kind]);
        }
        registry
            .register(Box::new(checkpoint_disk_cache_state.clone()))
            .expect("unique metric");
        let disk_cache_write_bytes = IntCounterVec::new(
            Opts::new(
                "s3search_disk_cache_write_bytes_total",
                "Encoded ciphertext bytes written to disk cache by persistence mode.",
            ),
            &["mode"],
        )
        .expect("static metric descriptor");
        let disk_cache_writeback_seconds = HistogramVec::new(
            HistogramOpts::new(
                "s3search_disk_cache_writeback_seconds",
                "Duration of sync_data writeback and eviction advice per disk cache blob write.",
            )
            .buckets(vec![
                0.0001, 0.0005, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0,
            ]),
            &["mode"],
        )
        .expect("static metric descriptor");
        for mode in ["ephemeral", "persistent"] {
            disk_cache_write_bytes.with_label_values(&[mode]);
            disk_cache_writeback_seconds.with_label_values(&[mode]);
        }
        let disk_cache_dirty_bytes = IntGauge::new(
            "s3search_disk_cache_dirty_bytes",
            "In-flight encoded bytes reserved for asynchronous disk cache writes.",
        )
        .expect("static metric descriptor");
        let disk_cache_fadvise_bytes = IntCounterVec::new(
            Opts::new(
                "s3search_disk_cache_fadvise_bytes_total",
                "Bytes covered by successful POSIX_FADV_DONTNEED page-cache eviction advice.",
            ),
            &["operation"],
        )
        .expect("static metric descriptor");
        let disk_cache_fadvise_errors = IntCounterVec::new(
            Opts::new(
                "s3search_disk_cache_fadvise_errors_total",
                "Errors returned by POSIX_FADV_DONTNEED calls by disk cache operation.",
            ),
            &["operation"],
        )
        .expect("static metric descriptor");
        for op in DISK_CACHE_FADVISE_OPS {
            disk_cache_fadvise_bytes.with_label_values(&[op]);
            disk_cache_fadvise_errors.with_label_values(&[op]);
        }
        let disk_cache_insert_bypass = IntCounterVec::new(
            Opts::new(
                "s3search_disk_cache_insert_bypass_total",
                "Optional ciphertext disk-cache insertions bypassed by bounded admission reason.",
            ),
            &["reason"],
        )
        .expect("static metric descriptor");
        for reason in DISK_CACHE_BYPASS_REASONS {
            disk_cache_insert_bypass.with_label_values(&[reason]);
        }
        registry
            .register(Box::new(disk_cache_write_bytes.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(disk_cache_dirty_bytes.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(disk_cache_writeback_seconds.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(disk_cache_fadvise_bytes.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(disk_cache_fadvise_errors.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(disk_cache_insert_bypass.clone()))
            .expect("unique metric");
        let build_page_reservations = IntCounterVec::new(
            Opts::new(
                "s3search_build_page_reservations_total",
                "Logical canonical-page reservation decisions during checkpoint builds.",
            ),
            &["outcome"],
        )
        .expect("static metric descriptor");
        for outcome in ["admitted", "rejected"] {
            build_page_reservations.with_label_values(&[outcome]);
        }
        registry
            .register(Box::new(build_page_reservations.clone()))
            .expect("unique metric");
        let build_page_state = IntGaugeVec::new(
            Opts::new(
                "s3search_build_page_bytes",
                "Configured capacity and completed canonical pages retained across checkpoint uploads.",
            ),
            &["kind"],
        )
        .expect("static metric descriptor");
        for kind in ["capacity_bytes", "reserved_bytes"] {
            build_page_state.with_label_values(&[kind]);
        }
        registry
            .register(Box::new(build_page_state.clone()))
            .expect("unique metric");
        let build_training_reservations = IntCounterVec::new(
            Opts::new(
                "s3search_build_centroid_training_reservations_total",
                "Logical checkpoint centroid-training array reservation decisions.",
            ),
            &["outcome"],
        )
        .expect("static metric descriptor");
        for outcome in ["admitted", "rejected"] {
            build_training_reservations.with_label_values(&[outcome]);
        }
        registry
            .register(Box::new(build_training_reservations.clone()))
            .expect("unique metric");
        let build_training_state = IntGaugeVec::new(
            Opts::new(
                "s3search_build_centroid_training_bytes",
                "Logical checkpoint centroid-training array allowance during planning workers.",
            ),
            &["kind"],
        )
        .expect("static metric descriptor");
        for kind in ["capacity_bytes", "reserved_bytes"] {
            build_training_state.with_label_values(&[kind]);
        }
        registry
            .register(Box::new(build_training_state.clone()))
            .expect("unique metric");
        let wal_commit_rejections = IntCounterVec::new(
            Opts::new(
                "s3search_wal_commit_rejections_total",
                "Mutation requests rejected by the retained WAL limit.",
            ),
            &["limit"],
        )
        .expect("static metric descriptor");
        let wal_commit_rejection_batches = wal_commit_rejections.with_label_values(&["batches"]);
        let wal_commit_rejection_bytes = wal_commit_rejections.with_label_values(&["bytes"]);
        registry
            .register(Box::new(wal_commit_rejections.clone()))
            .expect("unique metric");
        let commit_wait = Histogram::with_opts(
            HistogramOpts::new(
                "s3search_put_commit_wait_seconds",
                "Time from write admission entry to physical put submission.",
            )
            .buckets(vec![
                0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0,
            ]),
        )
        .expect("static metric");
        let queue_publication = Histogram::with_opts(
            HistogramOpts::new(
                "s3search_queue_publication_seconds",
                "Elapsed writer claim and apply time for a submitted FIFO group or singleton, including failed attempts.",
            ).buckets(vec![0.0064, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 15.0]),
        ).expect("static metric");
        registry
            .register(Box::new(queue_publication.clone()))
            .expect("unique metric");
        let put_groups = IntCounterVec::new(
            Opts::new(
                "s3search_put_groups_total",
                "Physical put submissions by logical member count.",
            ),
            &["members"],
        )
        .expect("static metric");
        let write_conditional_puts = IntCounter::new("s3search_write_conditional_puts_total", "Create or update put_opts calls through tenant storage during foreground writer claim and apply.").expect("static metric");
        registry
            .register(Box::new(commit_wait.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(put_groups.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(write_conditional_puts.clone()))
            .expect("unique metric");
        let index_write_rejections = IntCounterVec::new(
            Opts::new(
                "s3search_api_index_write_rejections_total",
                "Foreground mutations throttled before acquiring an engine operation permit.",
            ),
            &["reason"],
        )
        .expect("static metric descriptor");
        for reason in [
            "queue_full",
            "wait_timeout",
            "pod_queue_full",
            "handoff_wait_full",
            "engine_capacity",
        ] {
            index_write_rejections.with_label_values(&[reason]);
        }
        registry
            .register(Box::new(index_write_rejections.clone()))
            .expect("unique metric");
        let api_write_unavailable = IntCounterVec::new(
            Opts::new(
                "s3search_api_write_unavailable_total",
                "Vector mutation API 503 responses during catalog lookup, writer claim or apply.",
            ),
            &["stage", "cause"],
        )
        .expect("static metric descriptor");
        registry
            .register(Box::new(api_write_unavailable.clone()))
            .expect("unique metric");
        let peak_retained_wal_metric = IntGauge::new(
            "s3search_query_peak_retained_wal_batches",
            "Largest retained WAL batch count observed by a query since process start.",
        )
        .expect("static metric descriptor");
        registry
            .register(Box::new(peak_retained_wal_metric.clone()))
            .expect("unique metric");
        let pending_tickets = IntGauge::new(
            "s3search_worker_pending_tickets",
            "Pending physical deletion tickets in the latest worker poll.",
        )
        .expect("static metric descriptor");
        registry
            .register(Box::new(pending_tickets.clone()))
            .expect("unique metric");
        let compaction_watermarks = IntGaugeVec::new(
            Opts::new(
                "s3search_compaction_watermark",
                "Sequence watermarks from the latest compaction planning view.",
            ),
            &["kind"],
        )
        .expect("static metric descriptor");
        let compaction_polls = IntCounter::new(
            "s3search_compaction_polls_total",
            "Completed compaction planning observations since process start.",
        )
        .expect("static metric descriptor");
        registry
            .register(Box::new(compaction_polls.clone()))
            .expect("unique metric");
        let compaction_blockers = IntGaugeVec::new(
            Opts::new(
                "s3search_compaction_blockers",
                "Live roots at the observed compaction floor, below the published checkpoint.",
            ),
            &["kind"],
        )
        .expect("static metric descriptor");
        let compaction_blocker_lease_ms = IntGaugeVec::new(
            Opts::new(
                "s3search_compaction_blocker_lease_remaining_ms",
                "Shortest remaining lease at the compaction floor. Minus one means no lease.",
            ),
            &["kind"],
        )
        .expect("static metric descriptor");
        for kind in ["retained_floor", "eligible_floor", "checkpoint", "cursor"] {
            compaction_watermarks.with_label_values(&[kind]);
        }
        for kind in ["reader", "checkpoint_pin", "queued_job", "running_job"] {
            compaction_blockers.with_label_values(&[kind]);
            compaction_blocker_lease_ms
                .with_label_values(&[kind])
                .set(-1);
        }
        registry
            .register(Box::new(compaction_watermarks.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(compaction_blockers.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(compaction_blocker_lease_ms.clone()))
            .expect("unique metric");
        let completed = IntCounterVec::new(
            Opts::new(
                "s3search_operations_total",
                "Completed engine operations by fixed operation and outcome.",
            ),
            &["operation", "outcome"],
        )
        .expect("static metric descriptor");
        let duration = HistogramVec::new(
            HistogramOpts::new(
                "s3search_operation_duration_seconds",
                "Engine operation elapsed seconds including failures and cancellation.",
            )
            .buckets(vec![
                0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1., 2.5, 5., 10., 30., 60.,
            ]),
            &["operation"],
        )
        .expect("static metric descriptor");
        let inflight = IntGaugeVec::new(
            Opts::new(
                "s3search_operations_inflight",
                "Engine operation futures currently being observed.",
            ),
            &["operation"],
        )
        .expect("static metric descriptor");
        // Histograms record validated per-index observations, not current fleet
        // totals. No resource identity is retained or emitted as a label.
        let indexing_lag = Histogram::with_opts(
            HistogramOpts::new(
                "s3search_indexing_lag_mutations",
                "Observed per-index committed cursor minus indexed watermark; sampled, not a current fleet gauge.",
            )
            .buckets(vec![0., 1., 4., 16., 64., 256., 1024., 4096., 16384., 65536.]),
        )
        .expect("static metric descriptor");
        let count_buckets = vec![0., 1., 2., 4., 8., 16., 32., 64., 128., 256.];
        let job_backlog = HistogramVec::new(
            HistogramOpts::new(
                "s3search_job_backlog",
                "Observed per-index job counts by state; sampled, not current fleet totals.",
            )
            .buckets(count_buckets.clone()),
            &["state"],
        )
        .expect("static metric descriptor");
        let pins = Histogram::with_opts(
            HistogramOpts::new(
                "s3search_snapshot_pins",
                "Observed per-index occupied protective snapshot pin count; sampled, not a current fleet gauge.",
            )
            .buckets(count_buckets.clone()),
        )
        .expect("static metric descriptor");
        let gc_candidates = Histogram::with_opts(
            HistogramOpts::new(
                "s3search_gc_plan_candidates",
                "Observed per-index report-only GC candidate count; never a deletion count.",
            )
            .buckets(count_buckets),
        )
        .expect("static metric descriptor");
        registry
            .register(Box::new(indexing_lag.clone()))
            .expect("unique static metric name");
        registry
            .register(Box::new(job_backlog.clone()))
            .expect("unique static metric name");
        registry
            .register(Box::new(pins.clone()))
            .expect("unique static metric name");
        registry
            .register(Box::new(gc_candidates.clone()))
            .expect("unique static metric name");
        let deleted_objects = IntCounter::new(
            "s3search_object_deletions_total",
            "Confirmed successful object cleanup adapter calls; absent-object retries may count again.",
        ).expect("static metric descriptor");
        registry
            .register(Box::new(deleted_objects.clone()))
            .expect("unique static metric name");
        let centroid_page_lookups = IntCounterVec::new(
            Opts::new(
                "s3search_centroid_page_lookups_total",
                "Centroid page requests by whether a storage adapter read was needed.",
            ),
            &["source"],
        )
        .expect("static metric descriptor");
        let centroid_page_lookup_cache = centroid_page_lookups.with_label_values(&["cache"]);
        let centroid_page_lookup_storage = centroid_page_lookups.with_label_values(&["storage"]);
        registry
            .register(Box::new(centroid_page_lookups.clone()))
            .expect("unique static metric name");
        let centroid_query_routes = IntCounterVec::new(
            Opts::new(
                "s3search_centroid_query_routes_total",
                "Centroid query routing decisions, before the final snapshot check.",
            ),
            &["route"],
        )
        .expect("static metric descriptor");
        registry
            .register(Box::new(centroid_query_routes.clone()))
            .expect("unique static metric name");
        let decoded_centroid_page_events = IntCounterVec::new(
            Opts::new(
                "s3search_decoded_centroid_page_reservations_total",
                "Logical decoded centroid-page reservation decisions.",
            ),
            &["outcome"],
        )
        .expect("static metric descriptor");
        for outcome in ["admitted", "rejected"] {
            decoded_centroid_page_events.with_label_values(&[outcome]);
        }
        registry
            .register(Box::new(decoded_centroid_page_events.clone()))
            .expect("unique static metric name");
        let decoded_centroid_page_state = IntGaugeVec::new(
            Opts::new(
                "s3search_decoded_centroid_page_bytes",
                "Logical charge of live decoded centroid-page values; excludes allocator overhead and RSS.",
            ),
            &["kind"],
        )
        .expect("static metric descriptor");
        for kind in ["capacity_bytes", "reserved_bytes"] {
            decoded_centroid_page_state.with_label_values(&[kind]);
        }
        registry
            .register(Box::new(decoded_centroid_page_state.clone()))
            .expect("unique static metric name");
        let centroid_page_scratch_events = IntCounterVec::new(
            Opts::new(
                "s3search_centroid_page_scratch_reservations_total",
                "Estimated reservations for centroid-page scoring and posting identity checks.",
            ),
            &["outcome"],
        )
        .expect("static metric descriptor");
        for outcome in ["admitted", "rejected"] {
            centroid_page_scratch_events.with_label_values(&[outcome]);
        }
        registry
            .register(Box::new(centroid_page_scratch_events.clone()))
            .expect("unique static metric name");
        let centroid_page_scratch_state = IntGaugeVec::new(
            Opts::new(
                "s3search_centroid_page_scratch_bytes",
                "Estimated scratch for centroid-page scoring and posting identity checks.",
            ),
            &["kind"],
        )
        .expect("static metric descriptor");
        for kind in ["capacity_bytes", "reserved_bytes"] {
            centroid_page_scratch_state.with_label_values(&[kind]);
        }
        registry
            .register(Box::new(centroid_page_scratch_state.clone()))
            .expect("unique static metric name");
        let decoded_wal_batch_reservations = IntCounterVec::new(
            Opts::new(
                "s3search_decoded_wal_batch_reservations_total",
                "Logical live decoded WAL-batch reservation decisions.",
            ),
            &["outcome"],
        )
        .expect("static metric descriptor");
        for outcome in ["admitted", "rejected"] {
            decoded_wal_batch_reservations.with_label_values(&[outcome]);
        }
        registry
            .register(Box::new(decoded_wal_batch_reservations.clone()))
            .expect("unique static metric name");
        let decoded_wal_batch_state = IntGaugeVec::new(
            Opts::new(
                "s3search_decoded_wal_batch_bytes",
                "Logical bytes of live decoded WAL-batch values, across cache and query clones.",
            ),
            &["kind"],
        )
        .expect("static metric descriptor");
        for kind in ["capacity_bytes", "reserved_bytes"] {
            decoded_wal_batch_state.with_label_values(&[kind]);
        }
        registry
            .register(Box::new(decoded_wal_batch_state.clone()))
            .expect("unique static metric name");
        let compact_workspace_reservations = IntCounterVec::new(
            Opts::new(
                "s3search_compact_workspace_reservations_total",
                "Logical compact ANN candidate and selected-rerank workspace decisions.",
            ),
            &["outcome"],
        )
        .expect("static metric descriptor");
        for outcome in ["admitted", "rejected"] {
            compact_workspace_reservations.with_label_values(&[outcome]);
        }
        registry
            .register(Box::new(compact_workspace_reservations.clone()))
            .expect("unique static metric name");
        let compact_workspace_state = IntGaugeVec::new(
            Opts::new(
                "s3search_compact_workspace_bytes",
                "Logical compact ANN candidate and selected-rerank workspace bytes.",
            ),
            &["kind"],
        )
        .expect("static metric descriptor");
        for kind in ["capacity_bytes", "reserved_bytes"] {
            compact_workspace_state.with_label_values(&[kind]);
        }
        registry
            .register(Box::new(compact_workspace_state.clone()))
            .expect("unique static metric name");
        let search_capacity_rejections = IntCounterVec::new(
            Opts::new(
                "s3search_search_capacity_rejections_total",
                "Search capacity errors by bounded resource label.",
            ),
            &["resource"],
        )
        .expect("static metric descriptor");
        registry
            .register(Box::new(search_capacity_rejections.clone()))
            .expect("unique static metric name");
        let write_capacity_rejections = IntCounterVec::new(
            Opts::new(
                "s3search_api_write_capacity_rejections_total",
                "Write API capacity errors by bounded resource label.",
            ),
            &["resource"],
        )
        .expect("static metric descriptor");
        registry
            .register(Box::new(write_capacity_rejections.clone()))
            .expect("unique static metric name");
        let search_phase_duration = HistogramVec::new(
            HistogramOpts::new(
                "s3search_search_phase_duration_seconds",
                "Successful engine vector query phase durations.",
            )
            .buckets(vec![
                0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 1., 1.5,
                2., 5., 10., 30.,
            ]),
            &["phase"],
        )
        .expect("static metric descriptor");
        let search_phase_selection = search_phase_duration.with_label_values(&["selection"]);
        let search_phase_execution = search_phase_duration.with_label_values(&["execution"]);
        let search_phase_finalization = search_phase_duration.with_label_values(&["finalization"]);
        registry
            .register(Box::new(search_phase_duration.clone()))
            .expect("unique static metric name");
        let centroid_page_read_bytes = IntCounter::new(
            "s3search_centroid_page_read_bytes_total",
            "Encoded plaintext bytes from successful verified centroid page reads.",
        )
        .expect("static metric descriptor");
        registry
            .register(Box::new(centroid_page_read_bytes.clone()))
            .expect("unique static metric name");
        let compact_page_reads = IntCounterVec::new(
            Opts::new(
                "s3search_compact_page_reads_total",
                "Successful compact ANN page reads by kind.",
            ),
            &["kind"],
        )
        .expect("static metric descriptor");
        let compact_page_read_candidate = compact_page_reads.with_label_values(&["candidate"]);
        let compact_page_read_rerank = compact_page_reads.with_label_values(&["rerank"]);
        registry
            .register(Box::new(compact_page_reads.clone()))
            .expect("unique static metric name");
        let filtered_page_lookups = IntCounterVec::new(
            Opts::new(
                "s3search_filtered_page_lookups_total",
                "Filtered canonical page lookups by whether a storage read was needed.",
            ),
            &["source"],
        )
        .expect("static metric descriptor");
        let filtered_page_lookup_cache = filtered_page_lookups.with_label_values(&["cache"]);
        let filtered_page_lookup_storage = filtered_page_lookups.with_label_values(&["storage"]);
        registry
            .register(Box::new(filtered_page_lookups.clone()))
            .expect("unique static metric name");
        let posting_filter_lookups = IntCounterVec::new(
            Opts::new(
                "s3search_posting_filter_lookups_total",
                "Posting filter index lookups grouped by cache/storage source and outcome.",
            ),
            &["source", "outcome"],
        )
        .expect("static metric descriptor");
        let posting_filter_lookup_handles: [[IntCounter; 4]; 2] =
            ["cache", "storage"].map(|source| {
                ["hit", "miss", "absent", "error"]
                    .map(|outcome| posting_filter_lookups.with_label_values(&[source, outcome]))
            });
        registry
            .register(Box::new(posting_filter_lookups.clone()))
            .expect("unique static metric name");
        for state in ["queued", "running"] {
            job_backlog.with_label_values(&[state]);
        }
        registry
            .register(Box::new(completed.clone()))
            .expect("unique static metric name");
        registry
            .register(Box::new(duration.clone()))
            .expect("unique static metric name");
        registry
            .register(Box::new(inflight.clone()))
            .expect("unique static metric name");
        let inflight_handles = Operation::ALL.map(|op| {
            let gauge = inflight.with_label_values(&[op.label()]);
            gauge.set(0);
            gauge
        });
        let duration_handles = Operation::ALL.map(|op| duration.with_label_values(&[op.label()]));
        let completed_handles = Operation::ALL.map(|op| {
            let label = op.label();
            OperationOutcome::ALL
                .map(|outcome| completed.with_label_values(&[label, outcome.label()]))
        });
        let api_completed = IntCounterVec::new(Opts::new("s3search_api_requests_total", "HTTP API requests by fixed response category; excludes requests rejected by the HTTP parser."), &["outcome"]).expect("static metric descriptor");
        let api_duration = Histogram::with_opts(HistogramOpts::new(
            "s3search_api_request_duration_seconds",
            "HTTP API handling elapsed time including authentication and body buffering.",
        ))
        .expect("static metric descriptor");
        let api_inflight = IntGauge::new(
            "s3search_api_requests_inflight",
            "HTTP API handling futures currently active.",
        )
        .expect("static metric descriptor");
        registry
            .register(Box::new(api_completed.clone()))
            .expect("unique static metric name");
        registry
            .register(Box::new(api_duration.clone()))
            .expect("unique static metric name");
        registry
            .register(Box::new(api_inflight.clone()))
            .expect("unique static metric name");
        let api_completed_handles =
            ApiOutcome::ALL.map(|outcome| api_completed.with_label_values(&[outcome.label()]));
        let admission_decisions = IntCounterVec::new(
            Opts::new(
                "s3search_admission_decisions_total",
                "Local admission decisions by fixed outcome.",
            ),
            &["outcome"],
        )
        .expect("static metric");
        let admission_workload = IntCounterVec::new(
            Opts::new(
                "s3search_admission_workload_total",
                "Weighted admission decisions by workload class and fixed outcome.",
            ),
            &["workload", "outcome"],
        )
        .expect("static metric");
        let admission_enforced = IntGauge::new(
            "s3search_admission_enforced",
            "Whether weighted admission control is active on this API instance (1=enabled, 0=disabled).",
        )
        .expect("static metric");
        let admission_duration = Histogram::with_opts(
            HistogramOpts::new(
                "s3search_admission_duration_seconds",
                "Local admission decision time; excludes background refresh.",
            )
            .buckets(vec![
                0.000001, 0.000005, 0.00001, 0.00005, 0.0001, 0.001, 0.01,
            ]),
        )
        .expect("static metric");
        let policy_refresh = IntCounterVec::new(
            Opts::new(
                "s3search_policy_refresh_total",
                "Background allocation refresh results, including policy lookup failures.",
            ),
            &["outcome"],
        )
        .expect("static metric");
        registry
            .register(Box::new(admission_decisions.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(admission_workload.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(admission_enforced.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(admission_duration.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(policy_refresh.clone()))
            .expect("unique metric");
        for outcome in [
            "allow",
            "unknown_tenant",
            "unavailable",
            "expired",
            "budget_exhausted",
            "rate_limited",
            "blocked",
            "revoked",
            "concurrency",
            "caller_concurrency",
            "invalid",
        ] {
            admission_decisions.with_label_values(&[outcome]);
        }
        for outcome in ["ok", "failed"] {
            policy_refresh.with_label_values(&[outcome]);
        }
        let policy_rpc = IntCounterVec::new(Opts::new("s3search_policy_rpc_attempts_total", "Policy RPC connection attempts after local capacity/input validation; not packets or server executions."), &["operation", "outcome"]).expect("static metric");
        let admission_cache = IntGaugeVec::new(Opts::new("s3search_admission_cache_observed", "Latest complete local cache observation; unexpired allocations can be stale or blocked; not fleet authority."), &["kind"]).expect("static metric");
        registry
            .register(Box::new(policy_rpc.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(admission_cache.clone()))
            .expect("unique metric");
        let policy_rpc_handles = PolicyRpcOperation::ALL.map(|operation| {
            PolicyRpcOutcome::ALL
                .map(|outcome| policy_rpc.with_label_values(&[operation.label(), outcome.label()]))
        });
        for kind in [
            "known_tenants",
            "unexpired_allocations",
            "active_requests",
            "refreshes",
        ] {
            admission_cache.with_label_values(&[kind]);
        }
        let maintenance_passes = IntCounterVec::new(
            Opts::new(
                "s3search_maintenance_passes_total",
                "Finished maintenance slices by fixed catalog work kind and scheduler outcome.",
            ),
            &["kind", "outcome"],
        )
        .expect("static metric descriptor");
        let maintenance_pages = IntCounterVec::new(
            Opts::new(
                "s3search_maintenance_catalog_pages_total",
                "Catalog pages actually read during bounded maintenance slices, including failed pages.",
            ),
            &["kind"],
        )
        .expect("static metric descriptor");
        let maintenance_items = IntCounterVec::new(
            Opts::new(
                "s3search_maintenance_item_observations_total",
                "Per-item maintenance outcomes. An empty-bucket advance is not an engine operation receipt.",
            ),
            &["kind", "outcome"],
        )
        .expect("static metric descriptor");
        let maintenance_duration = HistogramVec::new(
            HistogramOpts::new(
                "s3search_maintenance_pass_duration_seconds",
                "Wall-clock time inside a catalog-maintenance slice, including blocked and failed items.",
            )
            .buckets(vec![0.001, 0.01, 0.1, 1., 5., 15., 30., 60., 90.]),
            &["kind"],
        )
        .expect("static metric descriptor");
        let maintenance_last_progress_ms = IntGaugeVec::new(
            Opts::new(
                "s3search_maintenance_last_successful_item_unix_ms",
                "Latest scheduler-observed successful item-operation completion. Zero means none observed since process start; a timeout is not progress.",
            ),
            &["kind"],
        )
        .expect("static metric descriptor");
        maintenance_passes.with_label_values(&[
            "indexing",
            crate::maintenance::MaintenanceOutcome::StorageBackoff.label(),
        ]);
        for kind in [
            crate::maintenance::MaintenanceKind::Indexing,
            crate::maintenance::MaintenanceKind::Cleanup,
            crate::maintenance::MaintenanceKind::Retirement,
        ] {
            maintenance_pages.with_label_values(&[kind.label()]);
            maintenance_last_progress_ms.with_label_values(&[kind.label()]);
            for outcome in [
                crate::maintenance::MaintenanceOutcome::EndOfCatalog,
                crate::maintenance::MaintenanceOutcome::WorkLimit,
                crate::maintenance::MaintenanceOutcome::TimeLimit,
                crate::maintenance::MaintenanceOutcome::Stopped,
                crate::maintenance::MaintenanceOutcome::CatalogError,
            ] {
                maintenance_passes.with_label_values(&[kind.label(), outcome.label()]);
            }
            for outcome in ["succeeded", "failed", "timeout", "empty_bucket"] {
                maintenance_items.with_label_values(&[kind.label(), outcome]);
            }
        }
        registry
            .register(Box::new(maintenance_passes.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(maintenance_pages.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(maintenance_items.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(maintenance_duration.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(maintenance_last_progress_ms.clone()))
            .expect("unique metric");
        let ann_query_workspace_budget = Arc::new(RwLock::new(None));
        registry
            .register(Box::new(AnnQueryWorkspaceCollector::new(
                ann_query_workspace_budget.clone(),
            )))
            .expect("unique metric");
        let decoded_value_budget = Arc::new(RwLock::new(None));
        registry
            .register(Box::new(DecodedValueCollector::new(
                decoded_value_budget.clone(),
            )))
            .expect("unique metric");
        let snapshot_cache_reporter = Arc::new(RwLock::new(None));
        registry
            .register(Box::new(SnapshotCacheCollector::new(
                snapshot_cache_reporter.clone(),
            )))
            .expect("unique metric");
        registry
            .register(Box::new(SnapshotCacheOverheadCollector::new(
                snapshot_cache_reporter.clone(),
            )))
            .expect("unique metric");
        let process_memory_sampler = Arc::new(RwLock::new(None));
        registry
            .register(Box::new(ProcessMemoryCollector::new(
                process_memory_sampler.clone(),
                snapshot_cache_reporter.clone(),
            )))
            .expect("unique metric");
        registry
            .register(Box::new(ProcessMemoryExtraCollector::new(
                process_memory_sampler.clone(),
                snapshot_cache_reporter.clone(),
            )))
            .expect("unique metric");
        // This vector is published only through explicit observable-budget
        // registration. Raw Arc registration stays gauge-only.
        let conditional_operation_rejections = IntCounterVec::new(
            Opts::new(
                "s3search_conditional_operation_admission_rejections_total",
                "Nonblocking conditional-operation admission failures from the exact observed owner, by operation and capacity or closed-semaphore reason; excludes provider throttling and wait time.",
            ),
            &["operation", "reason"],
        )
        .expect("static conditional-operation rejection descriptor");
        for operation in ["read", "write"] {
            for reason in ["capacity", "closed"] {
                conditional_operation_rejections.with_label_values(&[operation, reason]);
            }
        }
        let immutable_hedges = IntCounterVec::new(
            Opts::new(
                "s3search_immutable_hedges_total",
                "Bounded immutable foreground GET hedge outcomes (won, lost, suppressed).",
            ),
            &["outcome"],
        )
        .expect("static metric descriptor");
        let immutable_hedge_handles = [
            s3v_objstore::HedgeOutcome::Won,
            s3v_objstore::HedgeOutcome::Lost,
            s3v_objstore::HedgeOutcome::SuppressedBudget,
            s3v_objstore::HedgeOutcome::SuppressedSlowdown,
            s3v_objstore::HedgeOutcome::SuppressedPermit,
        ]
        .map(|outcome| immutable_hedges.with_label_values(&[outcome.label()]));
        registry
            .register(Box::new(immutable_hedges.clone()))
            .expect("unique metric");
        let metering_emitted_events = IntCounter::new(
            "s3search_metering_emitted_events_total",
            "Usage events successfully delivered to the configured metering sink.",
        )
        .expect("static metric descriptor");
        let metering_dropped_events = IntCounter::new(
            "s3search_metering_dropped_events_total",
            "Usage events dropped due to bounded metering queue backpressure or shutdown.",
        )
        .expect("static metric descriptor");
        let metering_flush_errors = IntCounter::new(
            "s3search_metering_flush_errors_total",
            "Background metering batch flush failures after sink retries.",
        )
        .expect("static metric descriptor");
        let observability_emitted_events = IntCounter::new(
            "s3search_observability_emitted_events_total",
            "Structured observability events successfully exported to configured sinks.",
        )
        .expect("static metric descriptor");
        let observability_dropped_events = IntCounter::new(
            "s3search_observability_dropped_events_total",
            "Structured observability events dropped due to bounded queue saturation.",
        )
        .expect("static metric descriptor");
        let observability_flush_errors = IntCounter::new(
            "s3search_observability_flush_errors_total",
            "Background observability batch export failures after sink retries.",
        )
        .expect("static metric descriptor");
        registry
            .register(Box::new(metering_emitted_events.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(metering_dropped_events.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(metering_flush_errors.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(observability_emitted_events.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(observability_dropped_events.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(observability_flush_errors.clone()))
            .expect("unique metric");
        let eventual_bg_refresh = IntCounterVec::new(
            Opts::new(
                "s3search_eventual_bg_refresh_total",
                "Eventual snapshot background refresh attempts and outcomes.",
            ),
            &["outcome"],
        )
        .expect("static metric descriptor");
        let eventual_bg_refresh_attempt = eventual_bg_refresh.with_label_values(&["attempt"]);
        let eventual_bg_refresh_ok = eventual_bg_refresh.with_label_values(&["ok"]);
        let eventual_bg_refresh_error = eventual_bg_refresh.with_label_values(&["error"]);
        let eventual_bg_refresh_fenced = eventual_bg_refresh.with_label_values(&["fenced"]);
        let eventual_bg_refresh_superseded = eventual_bg_refresh.with_label_values(&["superseded"]);
        let eventual_bg_refresh_gets = IntCounter::new(
            "s3search_eventual_bg_refresh_gets_total",
            "Backend object-store GET attempts issued by eventual snapshot background refreshes.",
        )
        .expect("static metric descriptor");
        let eventual_bg_refresh_get_errors = IntCounter::new(
            "s3search_eventual_bg_refresh_get_errors_total",
            "Failed or cancelled backend object-store GET attempts issued by eventual snapshot background refreshes.",
        )
        .expect("static metric descriptor");
        registry
            .register(Box::new(eventual_bg_refresh))
            .expect("unique metric");
        registry
            .register(Box::new(eventual_bg_refresh_gets.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(eventual_bg_refresh_get_errors.clone()))
            .expect("unique metric");
        let cpu_permit_events = IntCounterVec::new(
            Opts::new(
                "s3search_cpu_permit_events_total",
                "CPU permit acquisition outcomes by bounded query stage.",
            ),
            &["stage", "outcome"],
        )
        .expect("static metric descriptor");
        for stage in CPU_PERMIT_STAGES {
            for outcome in CPU_PERMIT_OUTCOMES {
                cpu_permit_events.with_label_values(&[stage, outcome]);
            }
        }
        registry
            .register(Box::new(cpu_permit_events.clone()))
            .expect("unique metric");
        let cpu_scoring_permit_events = IntCounterVec::new(
            Opts::new(
                "s3search_cpu_scoring_permit_events_total",
                "CPU permit acquisition outcomes split by posting_scoring vs bundle_scoring.",
            ),
            &["path", "outcome"],
        )
        .expect("static metric descriptor");
        for path in CPU_SCORING_PATHS {
            for outcome in CPU_PERMIT_OUTCOMES {
                cpu_scoring_permit_events.with_label_values(&[path, outcome]);
            }
        }
        registry
            .register(Box::new(cpu_scoring_permit_events.clone()))
            .expect("unique metric");
        let index_freshness_refresh = IntCounterVec::new(
            Opts::new(
                "s3search_index_freshness_refresh_total",
                "Index freshness refresh attempts and outcomes.",
            ),
            &["outcome"],
        )
        .expect("static metric descriptor");
        let index_freshness_refresh_attempt =
            index_freshness_refresh.with_label_values(&["attempt"]);
        let index_freshness_refresh_ok = index_freshness_refresh.with_label_values(&["ok"]);
        let index_freshness_refresh_reused_bitmap =
            index_freshness_refresh.with_label_values(&["reused_bitmap"]);
        let index_freshness_refresh_fetched_bitmap =
            index_freshness_refresh.with_label_values(&["fetched_bitmap"]);
        let index_freshness_refresh_fallback =
            index_freshness_refresh.with_label_values(&["fallback"]);
        let index_freshness_refresh_error = index_freshness_refresh.with_label_values(&["error"]);
        let index_freshness_refresh_singleflight_join =
            index_freshness_refresh.with_label_values(&["singleflight_join"]);
        let index_freshness_gets = IntCounter::new(
            "s3search_index_freshness_gets_total",
            "Backend object-store GET attempts issued by index freshness checks.",
        )
        .expect("static metric descriptor");
        let index_freshness_shards = IntCounterVec::new(
            Opts::new(
                "s3search_index_freshness_shards_total",
                "Per-shard index freshness verification outcomes.",
            ),
            &["outcome"],
        )
        .expect("static metric descriptor");
        let index_freshness_shards_verified =
            index_freshness_shards.with_label_values(&["verified"]);
        let index_freshness_shards_changed = index_freshness_shards.with_label_values(&["changed"]);
        let index_freshness_shards_active_writer =
            index_freshness_shards.with_label_values(&["active_writer"]);
        let index_freshness_shards_unverified =
            index_freshness_shards.with_label_values(&["unverified"]);
        registry
            .register(Box::new(index_freshness_refresh))
            .expect("unique metric");
        registry
            .register(Box::new(index_freshness_gets.clone()))
            .expect("unique metric");
        registry
            .register(Box::new(index_freshness_shards))
            .expect("unique metric");
        let group_dir_member_collect_vec = IntCounterVec::new(
            Opts::new(
                "s3search_group_directory_member_collect_total",
                "Per-shard outcomes when collecting resident summaries for group directory construction.",
            ),
            &["outcome"],
        )
        .expect("static metric descriptor");
        let group_dir_member_collect = GroupDirectoryMemberCollectOutcome::ALL
            .map(|outcome| group_dir_member_collect_vec.with_label_values(&[outcome.as_str()]));
        let group_dir_group_verify_vec = IntCounterVec::new(
            Opts::new(
                "s3search_group_directory_group_verify_total",
                "Per-group outcomes when verifying cached group directory entries against resident cuts and proofs.",
            ),
            &["outcome"],
        )
        .expect("static metric descriptor");
        let group_dir_group_verify = GroupDirectoryGroupVerifyOutcome::ALL
            .map(|outcome| group_dir_group_verify_vec.with_label_values(&[outcome.as_str()]));
        registry
            .register(Box::new(group_dir_member_collect_vec))
            .expect("unique metric");
        registry
            .register(Box::new(group_dir_group_verify_vec))
            .expect("unique metric");
        Self {
            registry,
            filtered_queries,
            sharded_telemetry,
            completed,
            completed_handles,
            duration_handles,
            inflight_handles,
            indexing_lag,
            job_backlog,
            pins,
            gc_candidates,
            deleted_objects,
            checkpoint_uploaded_objects,
            checkpoint_uploaded_bytes,
            checkpoint_builds,
            checkpoint_delta_skips,
            lexical_delta_overlay_events,
            lexical_delta_overlay_reporter,
            lexical_delta_overlay_load_duration,
            checkpoint_logical_wal_bytes,
            checkpoint_physical_upload_bytes,
            checkpoint_physical_upload_objects,
            maintenance_io_ops,
            maintenance_io_bytes,
            maintenance_io_throttled,
            maintenance_io_throttle_wait_seconds,
            checkpoint_storage_reads,
            checkpoint_storage_read_object,
            checkpoint_storage_read_disk,
            checkpoint_storage_read_bytes,
            checkpoint_storage_read_bytes_object,
            checkpoint_storage_read_bytes_disk,
            checkpoint_disk_cache_events,
            checkpoint_disk_cache_state,
            disk_cache_write_bytes,
            disk_cache_dirty_bytes,
            disk_cache_writeback_seconds,
            disk_cache_fadvise_bytes,
            disk_cache_fadvise_errors,
            disk_cache_insert_bypass,
            immutable_hedge_handles,
            build_page_reservations,
            build_page_state,
            build_training_reservations,
            build_training_state,
            wal_commit_rejection_batches,
            wal_commit_rejection_bytes,
            api_write_unavailable,
            index_write_rejections,
            commit_wait,
            queue_publication,
            put_groups,
            write_conditional_puts,
            peak_retained_wal: Arc::new(AtomicI64::new(0)),
            peak_retained_wal_metric,
            pending_tickets,
            compaction_watermarks,
            compaction_polls,
            reader_pin_phase_duration,
            compaction_blockers,
            compaction_blocker_lease_ms,
            centroid_page_lookup_cache,
            centroid_page_lookup_storage,
            decoded_centroid_page_events,
            decoded_centroid_page_state,
            centroid_page_scratch_events,
            centroid_page_scratch_state,
            decoded_wal_batch_reservations,
            decoded_wal_batch_state,
            ann_query_workspace_budget,
            decoded_value_budget,
            snapshot_cache_reporter,
            process_memory_sampler,
            compact_workspace_reservations,
            compact_workspace_state,
            centroid_query_routes,
            conditional_operation_rejections,
            search_capacity_rejections,
            write_capacity_rejections,
            search_phase_selection,
            search_phase_execution,
            search_phase_finalization,
            checkpoint_loads,
            centroid_page_read_bytes,
            compact_page_reads,
            compact_page_read_candidate,
            compact_page_read_rerank,
            filtered_page_lookup_cache,
            filtered_page_lookup_storage,
            posting_filter_lookup_handles,
            api_completed_handles,
            api_duration,
            api_inflight,
            admission_decisions,
            admission_workload,
            admission_enforced,
            admission_duration,
            policy_refresh,
            policy_rpc_handles,
            admission_cache,
            maintenance_passes,
            maintenance_pages,
            maintenance_items,
            maintenance_duration,
            maintenance_last_progress_ms,
            metering_emitted_events,
            metering_dropped_events,
            metering_flush_errors,
            observability_emitted_events,
            observability_dropped_events,
            observability_flush_errors,
            eventual_bg_refresh_attempt,
            eventual_bg_refresh_ok,
            eventual_bg_refresh_error,
            eventual_bg_refresh_fenced,
            eventual_bg_refresh_superseded,
            eventual_bg_refresh_gets,
            eventual_bg_refresh_get_errors,
            cpu_permit_events,
            cpu_scoring_permit_events,
            index_freshness_refresh_attempt,
            index_freshness_refresh_ok,
            index_freshness_refresh_reused_bitmap,
            index_freshness_refresh_fetched_bitmap,
            index_freshness_refresh_fallback,
            index_freshness_refresh_error,
            index_freshness_refresh_singleflight_join,
            index_freshness_gets,
            index_freshness_shards_verified,
            index_freshness_shards_changed,
            index_freshness_shards_active_writer,
            index_freshness_shards_unverified,
            group_dir_member_collect,
            group_dir_group_verify,
        }
    }
}

impl Metrics {
    pub(crate) fn filtered_query(&self, filtered: bool) -> Option<FilteredQueryObservation<'_>> {
        self.filtered_queries
            .start(filtered, &self.inner.sharded_telemetry)
    }

    /// Capture per-query route details in a controlled benchmark.
    #[doc(hidden)]
    pub fn set_filtered_query_observer(&self, observer: Option<FilteredQueryObserver>) {
        self.filtered_queries.set_observer(observer);
    }

    #[cfg(test)]
    pub(crate) fn register_conditional_operation_budget(
        &self,
        operations: &Arc<Semaphore>,
        capacity: usize,
    ) -> Result<()> {
        if capacity == 0 {
            return Err(Error::Invalid(
                "conditional operation capacity must be positive".into(),
            ));
        }
        self.registry
            .register(Box::new(ConditionalOperationCollector::new(
                operations, capacity,
            )))
            .map_err(|_| Error::Invalid("conditional operation metrics registration failed".into()))
    }

    /// Register one complete conditional owner and its weak observation. Raw
    /// semaphore registration above remains gauge-only. Attach only after the
    /// registry accepts the full collector so a failed duplicate cannot replace
    /// a working observer or reset the already-owned monotonic counters.
    pub(crate) fn register_observed_conditional_operation_budget(
        self: &Arc<Self>,
        budget: &ConditionalOperationBudget,
        capacity: usize,
    ) -> Result<()> {
        if capacity == 0 {
            return Err(Error::Invalid(
                "conditional operation capacity must be positive".into(),
            ));
        }
        let collector = ConditionalOperationCollector::from_budget(
            budget,
            capacity,
            Some(self.conditional_operation_rejections.clone()),
        );
        self.registry.register(Box::new(collector)).map_err(|_| {
            Error::Invalid("conditional operation metrics registration failed".into())
        })?;
        budget.attach_observer(self);
        Ok(())
    }

    pub(crate) fn set_ann_query_workspace_budget(
        &self,
        budget: Arc<SharedAnnQueryWorkspaceBudget>,
    ) {
        if let Ok(mut attached) = self.ann_query_workspace_budget.write() {
            *attached = Some(budget);
        }
    }

    pub(crate) fn set_decoded_value_budget(&self, budget: Arc<SharedDecodedValueBudget>) {
        if let Ok(mut attached) = self.decoded_value_budget.write() {
            *attached = Some(budget);
        }
    }

    pub(crate) fn set_snapshot_cache_reporter(&self, reporter: Option<SnapshotCacheStatsReporter>) {
        if let Ok(mut attached) = self.snapshot_cache_reporter.write() {
            *attached = reporter;
        }
    }

    pub fn enable_process_memory_metrics(&self) {
        self.set_process_memory_sampler(Some(Arc::new(process_memory::sample_os_process_memory)));
    }

    pub fn set_process_memory_sampler(&self, sampler: Option<ProcessMemorySampler>) {
        if let Ok(mut attached) = self.process_memory_sampler.write() {
            *attached = sampler;
        }
    }

    pub(crate) fn register_immutable_io_budget(&self, budget: &ImmutableIoBudget) -> Result<()> {
        let collector = Arc::new(ImmutableIoCollector::new(budget));
        self.registry
            .register(Box::new(RegisteredImmutableIoCollector(collector.clone())))
            .map_err(|_| {
                Error::Invalid("immutable object-I/O metrics registration failed".into())
            })?;
        budget.attach_io_wait_observer(&collector);
        Ok(())
    }

    /// Replace one complete local cache observation; this is not fleet authority.
    pub fn observe_admission_snapshot(&self, snapshot: &crate::admission::AdmissionSnapshot) {
        for (kind, value) in [
            ("known_tenants", snapshot.known_tenants as u64),
            ("unexpired_allocations", snapshot.active_leases as u64),
            ("active_requests", snapshot.active_requests),
            ("refreshes", snapshot.refreshes as u64),
        ] {
            self.admission_cache
                .with_label_values(&[kind])
                .set(i64::try_from(value).unwrap_or(i64::MAX));
        }
    }
    pub fn start_policy_rpc(&self, operation: PolicyRpcOperation) -> PolicyRpcGuard {
        PolicyRpcGuard::new(self.clone(), operation)
    }
    pub fn observe_policy_refresh(&self, success: bool) {
        self.policy_refresh
            .with_label_values(&[if success { "ok" } else { "failed" }])
            .inc();
    }
    pub fn set_admission_enforced(&self, enforced: bool) {
        self.admission_enforced.set(i64::from(enforced));
    }

    pub fn observe_admission_workload<T>(
        &self,
        workload: &'static str,
        result: &crate::admission::AdmissionResult<T>,
        elapsed: Duration,
    ) {
        let outcome = admission_outcome_label(result);
        self.admission_decisions.with_label_values(&[outcome]).inc();
        self.admission_workload
            .with_label_values(&[workload, outcome])
            .inc();
        self.admission_duration.observe(elapsed.as_secs_f64());
    }
    pub(crate) fn observe_maintenance_item_success(
        &self,
        kind: crate::maintenance::MaintenanceKind,
    ) {
        let timestamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| i64::try_from(duration.as_millis()).unwrap_or(i64::MAX))
            .unwrap_or(0);
        self.record_maintenance_item_success_at(kind, timestamp);
    }

    fn record_maintenance_item_success_at(
        &self,
        kind: crate::maintenance::MaintenanceKind,
        timestamp: i64,
    ) {
        self.maintenance_last_progress_ms
            .with_label_values(&[kind.label()])
            .set(timestamp);
    }

    pub(crate) fn observe_maintenance_pass(
        &self,
        kind: crate::maintenance::MaintenanceKind,
        outcome: crate::maintenance::MaintenanceOutcome,
        report: &crate::maintenance::MaintenanceReport,
    ) {
        let kind = kind.label();
        self.maintenance_passes
            .with_label_values(&[kind, outcome.label()])
            .inc();
        self.maintenance_pages
            .with_label_values(&[kind])
            .inc_by(report.list_pages as u64);
        for (outcome, count) in [
            ("succeeded", report.succeeded),
            ("failed", report.failed),
            ("timeout", report.timed_out),
            ("empty_bucket", report.empty_buckets),
        ] {
            self.maintenance_items
                .with_label_values(&[kind, outcome])
                .inc_by(count as u64);
        }
        self.maintenance_duration
            .with_label_values(&[kind])
            .observe(report.elapsed.as_secs_f64());
    }

    /// Count confirmed successful delete adapter calls, never planned objects.
    /// This is not a count of unique objects or reclaimed bytes.
    pub fn observe_deleted_objects(&self, count: u64) {
        self.deleted_objects.inc_by(count);
    }

    pub(crate) fn observe_checkpoint_upload(&self, bytes: u64) {
        self.checkpoint_uploaded_objects.inc();
        self.checkpoint_uploaded_bytes.inc_by(bytes);
    }

    pub(crate) fn observe_checkpoint_build_attribution(
        &self,
        mode: &'static str,
        fallback_reason: &'static str,
        logical_wal_bytes: u64,
        physical_upload_bytes: u64,
        physical_upload_objects: u64,
    ) {
        self.checkpoint_builds
            .with_label_values(&[mode, fallback_reason])
            .inc();
        self.checkpoint_logical_wal_bytes
            .with_label_values(&[mode])
            .inc_by(logical_wal_bytes);
        self.checkpoint_physical_upload_bytes
            .with_label_values(&[mode])
            .inc_by(physical_upload_bytes);
        self.checkpoint_physical_upload_objects
            .with_label_values(&[mode])
            .inc_by(physical_upload_objects);
    }

    pub(crate) fn observe_checkpoint_delta_skip(&self, reason: &'static str) {
        self.checkpoint_delta_skips
            .with_label_values(&[reason])
            .inc();
    }

    #[cfg_attr(not(feature = "lexical-search"), allow(dead_code))]
    pub(crate) fn observe_lexical_delta_overlay_event(
        &self,
        outcome: &'static str,
        load_duration: Option<Duration>,
    ) {
        self.lexical_delta_overlay_events
            .with_label_values(&[outcome])
            .inc();
        if let Some(duration) = load_duration {
            self.lexical_delta_overlay_load_duration
                .observe(duration.as_secs_f64());
        }
    }

    #[cfg_attr(not(feature = "lexical-search"), allow(dead_code))]
    pub(crate) fn set_lexical_delta_overlay_reporter(
        &self,
        reporter: Option<LexicalDeltaOverlayStatsReporter>,
    ) {
        if let Ok(mut attached) = self.lexical_delta_overlay_reporter.write() {
            *attached = reporter;
        }
    }

    pub(crate) fn observe_maintenance_io(
        &self,
        kind: &'static str,
        ops: u64,
        bytes: u64,
        throttle_wait: Duration,
    ) {
        self.maintenance_io_ops
            .with_label_values(&[kind])
            .inc_by(ops);
        self.maintenance_io_bytes
            .with_label_values(&[kind])
            .inc_by(bytes);
        if !throttle_wait.is_zero() {
            self.maintenance_io_throttled
                .with_label_values(&[kind])
                .inc();
            self.maintenance_io_throttle_wait_seconds
                .with_label_values(&[kind])
                .inc_by(throttle_wait.as_secs_f64());
        }
    }

    pub(crate) fn observe_checkpoint_storage_read(&self, source: &'static str, bytes: u64) {
        match source {
            "object" => {
                self.inner.checkpoint_storage_read_object.inc();
                self.inner
                    .checkpoint_storage_read_bytes_object
                    .inc_by(bytes);
            }
            "disk" => {
                self.inner.checkpoint_storage_read_disk.inc();
                self.inner.checkpoint_storage_read_bytes_disk.inc_by(bytes);
            }
            _ => {
                self.inner
                    .checkpoint_storage_reads
                    .with_label_values(&[source])
                    .inc();
                self.inner
                    .checkpoint_storage_read_bytes
                    .with_label_values(&[source])
                    .inc_by(bytes);
            }
        }
    }

    pub(crate) fn observe_immutable_hedge(&self, outcome: s3v_objstore::HedgeOutcome) {
        let index = match outcome {
            s3v_objstore::HedgeOutcome::Won => 0,
            s3v_objstore::HedgeOutcome::Lost => 1,
            s3v_objstore::HedgeOutcome::SuppressedBudget => 2,
            s3v_objstore::HedgeOutcome::SuppressedSlowdown => 3,
            s3v_objstore::HedgeOutcome::SuppressedPermit => 4,
        };
        self.inner.immutable_hedge_handles[index].inc();
    }

    pub(crate) fn observe_checkpoint_disk_cache(
        &self,
        operation: &'static str,
        outcome: &'static str,
    ) {
        if matches!(
            (operation, outcome),
            (
                "read",
                "hit" | "miss" | "missing" | "busy" | "corrupt" | "timeout" | "error"
            ) | (
                "write",
                "stored"
                    | "rejected"
                    | "oversized"
                    | "over_capacity"
                    | "busy"
                    | "reserve"
                    | "space_error"
                    | "error"
            ) | ("eviction", "capacity" | "replacement" | "corrupt")
        ) {
            self.checkpoint_disk_cache_events
                .with_label_values(&[operation, outcome])
                .inc();
        }
    }

    pub(crate) fn set_checkpoint_disk_cache_gauge(&self, kind: &'static str, value: u64) {
        if matches!(
            kind,
            "entries"
                | "charged_bytes"
                | "capacity_bytes"
                | "reserve_bytes"
                | "metadata_bytes"
                | "ghost_entries"
        ) {
            self.checkpoint_disk_cache_state
                .with_label_values(&[kind])
                .set(i64::try_from(value).unwrap_or(i64::MAX));
        }
    }

    pub(crate) fn observe_disk_cache_write(
        &self,
        mode: &'static str,
        bytes: u64,
        writeback: Duration,
    ) {
        if matches!(mode, "ephemeral" | "persistent") {
            self.disk_cache_write_bytes
                .with_label_values(&[mode])
                .inc_by(bytes);
            self.disk_cache_writeback_seconds
                .with_label_values(&[mode])
                .observe(writeback.as_secs_f64());
        }
    }

    pub(crate) fn set_disk_cache_dirty_bytes(&self, bytes: u64) {
        self.disk_cache_dirty_bytes
            .set(i64::try_from(bytes).unwrap_or(i64::MAX));
    }

    pub(crate) fn observe_disk_cache_fadvise(&self, operation: &'static str, bytes: u64, ok: bool) {
        if DISK_CACHE_FADVISE_OPS.contains(&operation) {
            if ok {
                self.disk_cache_fadvise_bytes
                    .with_label_values(&[operation])
                    .inc_by(bytes);
            } else {
                self.disk_cache_fadvise_errors
                    .with_label_values(&[operation])
                    .inc();
            }
        }
    }

    pub(crate) fn observe_disk_cache_insert_bypass(&self, reason: &'static str) {
        if DISK_CACHE_BYPASS_REASONS.contains(&reason) {
            self.disk_cache_insert_bypass
                .with_label_values(&[reason])
                .inc();
        }
    }

    pub(crate) fn build_page_gauge(&self, kind: &'static str) -> Option<IntGauge> {
        matches!(kind, "capacity_bytes" | "reserved_bytes")
            .then(|| self.build_page_state.with_label_values(&[kind]))
    }

    pub(crate) fn observe_build_page_reservation(&self, outcome: &'static str) {
        if matches!(outcome, "admitted" | "rejected") {
            self.build_page_reservations
                .with_label_values(&[outcome])
                .inc();
        }
    }

    pub(crate) fn set_build_page_budget_gauge(&self, kind: &'static str, value: u64) {
        if let Some(gauge) = self.build_page_gauge(kind) {
            gauge.set(i64::try_from(value).unwrap_or(i64::MAX));
        }
    }

    pub(crate) fn set_build_training_gauge(&self, kind: &'static str, value: u64) {
        if matches!(kind, "capacity_bytes" | "reserved_bytes") {
            self.build_training_state
                .with_label_values(&[kind])
                .set(i64::try_from(value).unwrap_or(i64::MAX));
        }
    }

    pub(crate) fn adjust_build_training_reserved(&self, delta: i64) {
        self.build_training_state
            .with_label_values(&["reserved_bytes"])
            .add(delta);
    }

    pub(crate) fn observe_build_training_reservation(&self, outcome: &'static str) {
        if matches!(outcome, "admitted" | "rejected") {
            self.build_training_reservations
                .with_label_values(&[outcome])
                .inc();
        }
    }

    pub(crate) fn observe_query_wal_batches(&self, batches: usize) {
        let batches = batches as i64;
        if batches > self.peak_retained_wal.load(Ordering::Relaxed) {
            let previous = self.peak_retained_wal.fetch_max(batches, Ordering::Relaxed);
            if batches > previous {
                self.peak_retained_wal_metric.add(batches - previous);
            }
        }
    }

    pub(crate) fn observe_pending_tickets(&self, count: usize) {
        self.pending_tickets.set(count as i64);
    }

    pub(crate) fn observe_compaction(
        &self,
        view: &crate::model::LifecycleView,
        checkpoint: u64,
        floor: u64,
    ) {
        use crate::metadata::{Clock, SystemClock};
        use crate::model::{JobPhase, PinKind};
        for (kind, sequence) in [
            ("retained_floor", view.current.wal_floor),
            ("eligible_floor", floor),
            ("checkpoint", checkpoint),
            ("cursor", view.current.cursor),
        ] {
            self.compaction_watermarks
                .with_label_values(&[kind])
                .set(sequence as i64);
        }
        let now = SystemClock.now_ms().ok();
        let pins = view.pins.iter().filter_map(|pin| {
            let base = pin
                .snapshot
                .manifest
                .as_ref()
                .map_or(0, |m| m.indexed_through);
            (floor < checkpoint && base == floor).then_some((
                match pin.token.kind {
                    PinKind::Reader => "reader",
                    PinKind::Checkpoint => "checkpoint_pin",
                },
                Some(pin.token.expires_at_ms),
            ))
        });
        let jobs = view.jobs.iter().filter_map(|job| {
            let base = job
                .record
                .base
                .manifest
                .as_ref()
                .map_or(0, |m| m.indexed_through);
            if floor >= checkpoint || base != floor {
                return None;
            }
            let kind = match job.record.phase {
                JobPhase::Queued => "queued_job",
                JobPhase::Running => "running_job",
                JobPhase::Completed | JobPhase::Failed => return None,
            };
            Some((
                kind,
                job.record.claim.as_ref().map(|claim| claim.expires_at_ms),
            ))
        });
        let roots: Vec<_> = pins.chain(jobs).collect();
        for kind in ["reader", "checkpoint_pin", "queued_job", "running_job"] {
            let matching = || roots.iter().filter(|(label, _)| *label == kind);
            self.compaction_blockers
                .with_label_values(&[kind])
                .set(matching().count() as i64);
            let remaining = now.and_then(|now| {
                matching()
                    .filter_map(|(_, expires)| *expires)
                    .min()
                    .map(|expires| expires.saturating_sub(now))
            });
            self.compaction_blocker_lease_ms
                .with_label_values(&[kind])
                .set(remaining.map_or(-1, |ms| i64::try_from(ms).unwrap_or(i64::MAX)));
        }
        self.compaction_polls.inc();
    }

    pub(crate) fn observe_centroid_page_lookup(&self, from_cache: bool) {
        if from_cache {
            &self.inner.centroid_page_lookup_cache
        } else {
            &self.inner.centroid_page_lookup_storage
        }
        .inc();
    }

    pub(crate) fn observe_decoded_centroid_page(&self, outcome: &'static str) {
        if matches!(outcome, "admitted" | "rejected") {
            self.decoded_centroid_page_events
                .with_label_values(&[outcome])
                .inc();
        }
    }

    pub(crate) fn set_decoded_centroid_page_gauge(&self, kind: &'static str, value: usize) {
        if matches!(kind, "capacity_bytes" | "reserved_bytes") {
            self.decoded_centroid_page_state
                .with_label_values(&[kind])
                .set(i64::try_from(value).unwrap_or(i64::MAX));
        }
    }

    pub(crate) fn adjust_decoded_centroid_page_reserved(&self, delta: i64) {
        self.decoded_centroid_page_state
            .with_label_values(&["reserved_bytes"])
            .add(delta);
    }

    pub(crate) fn observe_centroid_page_scratch(&self, outcome: &'static str) {
        if matches!(outcome, "admitted" | "rejected") {
            self.centroid_page_scratch_events
                .with_label_values(&[outcome])
                .inc();
        }
    }

    pub(crate) fn set_centroid_page_scratch_gauge(&self, kind: &'static str, value: usize) {
        if matches!(kind, "capacity_bytes" | "reserved_bytes") {
            self.centroid_page_scratch_state
                .with_label_values(&[kind])
                .set(i64::try_from(value).unwrap_or(i64::MAX));
        }
    }

    pub(crate) fn adjust_centroid_page_scratch_reserved(&self, delta: i64) {
        self.centroid_page_scratch_state
            .with_label_values(&["reserved_bytes"])
            .add(delta);
    }

    pub(crate) fn set_decoded_wal_batch_gauge(&self, kind: &'static str, value: usize) {
        if matches!(kind, "capacity_bytes" | "reserved_bytes") {
            self.decoded_wal_batch_state
                .with_label_values(&[kind])
                .set(i64::try_from(value).unwrap_or(i64::MAX));
        }
    }

    pub(crate) fn adjust_decoded_wal_batch_reserved(&self, delta: i64) {
        self.decoded_wal_batch_state
            .with_label_values(&["reserved_bytes"])
            .add(delta);
    }

    pub(crate) fn observe_decoded_wal_batch(&self, outcome: &'static str) {
        if matches!(outcome, "admitted" | "rejected") {
            self.decoded_wal_batch_reservations
                .with_label_values(&[outcome])
                .inc();
        }
    }

    pub(crate) fn set_compact_workspace_gauge(&self, kind: &'static str, value: usize) {
        if matches!(kind, "capacity_bytes" | "reserved_bytes") {
            self.compact_workspace_state
                .with_label_values(&[kind])
                .set(i64::try_from(value).unwrap_or(i64::MAX));
        }
    }

    pub(crate) fn adjust_compact_workspace_reserved(&self, delta: i64) {
        self.compact_workspace_state
            .with_label_values(&["reserved_bytes"])
            .add(delta);
    }

    pub(crate) fn observe_compact_workspace(&self, outcome: &'static str) {
        if matches!(outcome, "admitted" | "rejected") {
            self.compact_workspace_reservations
                .with_label_values(&[outcome])
                .inc();
        }
    }

    pub(crate) fn observe_centroid_query_route(&self, route: &'static str) {
        self.centroid_query_routes.with_label_values(&[route]).inc();
    }

    pub(crate) fn observe_checkpoint_load(&self, event: &'static str) {
        self.checkpoint_loads.with_label_values(&[event]).inc();
    }

    pub(crate) fn observe_compact_page_read(&self, kind: &'static str) {
        match kind {
            "candidate" => self.inner.compact_page_read_candidate.inc(),
            "rerank" => self.inner.compact_page_read_rerank.inc(),
            _ => self
                .inner
                .compact_page_reads
                .with_label_values(&[kind])
                .inc(),
        }
    }

    pub(crate) fn observe_centroid_page_read(&self, bytes: usize) {
        self.centroid_page_read_bytes.inc_by(bytes as u64);
    }

    pub(crate) fn observe_filtered_page_lookup(&self, from_cache: bool) {
        if from_cache {
            &self.inner.filtered_page_lookup_cache
        } else {
            &self.inner.filtered_page_lookup_storage
        }
        .inc();
    }

    pub(crate) fn observe_posting_filter_lookup(
        &self,
        source: &'static str,
        outcome: &'static str,
    ) {
        let s = match source {
            "cache" => 0,
            "storage" => 1,
            _ => return,
        };
        let o = match outcome {
            "hit" => 0,
            "miss" => 1,
            "absent" => 2,
            "error" => 3,
            _ => return,
        };
        self.inner.posting_filter_lookup_handles[s][o].inc();
    }
    /// Record counts from one validated lifecycle inspection. Repeated views
    /// contribute repeated samples, including a complete empty view as zero.
    /// The caller must derive lag with checked cursor/watermark subtraction.
    pub fn observe_lifecycle(
        &self,
        lag: u64,
        queued: usize,
        running: usize,
        pins: usize,
        gc_candidates: usize,
    ) {
        self.observe_worker_state(lag, queued, running, pins);
        self.gc_candidates.observe(gc_candidates as f64);
    }

    /// Observe validated worker coordination state without inventing a GC sample.
    pub fn observe_worker_state(&self, lag: u64, queued: usize, running: usize, pins: usize) {
        self.indexing_lag.observe(lag as f64);
        self.job_backlog
            .with_label_values(&["queued"])
            .observe(queued as f64);
        self.job_backlog
            .with_label_values(&["running"])
            .observe(running as f64);
        self.pins.observe(pins as f64);
    }

    pub(crate) fn observe_commit_wait(&self, wait: std::time::Duration) {
        self.commit_wait.observe(wait.as_secs_f64());
    }
    pub(crate) fn observe_queue_publication(&self, elapsed: std::time::Duration) {
        self.queue_publication.observe(elapsed.as_secs_f64());
    }
    pub(crate) fn observe_put_group(&self, members: usize) {
        let bucket = match members {
            1 => "1",
            2 => "2",
            3 => "3",
            4 => "4",
            5 => "5",
            6 => "6",
            7 => "7",
            8 => "8",
            9..=16 => "9-16",
            17..=32 => "17-32",
            33..=64 => "33-64",
            65..=128 => "65-128",
            129..=256 => "129-256",
            _ => "other",
        };
        self.put_groups.with_label_values(&[bucket]).inc();
    }
    pub(crate) fn observe_write_conditional_put(&self) {
        self.write_conditional_puts.inc();
    }
    pub(crate) fn observe_index_write_rejection(&self, reason: &'static str) {
        self.index_write_rejections
            .with_label_values(&[reason])
            .inc();
    }
    pub(crate) fn observe_write_capacity_rejection(&self, resource: &'static str) {
        self.write_capacity_rejections
            .with_label_values(&[resource])
            .inc();
    }

    pub(crate) fn observe_api_write_unavailable(&self, stage: &'static str, error: Option<&Error>) {
        let cause = match error {
            Some(Error::Capacity(reason)) => match reason.as_str() {
                "concurrent operations" => "engine_operations",
                "CPU operations" => "engine_cpu",
                "object coordination operations" => "conditional_operations",
                "object coordination size" => "conditional_size",
                "storage pending operation limit" => "storage_pending",
                "encryption operations" => "encrypt_operations",
                "decryption operations" => "decrypt_operations",
                "decryption range buffer" => "decrypt_buffer",
                "encryption CPU tasks" => "encrypt_cpu",
                "decryption CPU tasks" => "decrypt_cpu",
                "slot request contention" => "slot_request_contention",
                s3v_commit::CUT_MEMBER_CAPACITY => "cut_members",
                s3v_commit::SLOT_CONTROL_CONTENTION => "slot_control_contention",
                s3v_commit::PENDING_RETIREMENT_CAPACITY => "pending_retirement_tickets",
                crate::metadata::WAL_BATCH_CAPACITY => "wal_batches",
                crate::metadata::WAL_BYTE_CAPACITY => "wal_bytes",
                _ => "other_capacity",
            },
            Some(Error::LeaseExpired) => "lease_expired",
            _ => "dependency",
        };
        self.api_write_unavailable
            .with_label_values(&[stage, cause])
            .inc();
    }

    pub fn start_api(&self) -> ApiGuard {
        self.inner.api_inflight.inc();
        ApiGuard::new(self.clone())
    }
    fn observe_api(&self, outcome: ApiOutcome, elapsed: f64) {
        self.inner.api_completed_handles[outcome.index()].inc();
        self.inner.api_duration.observe(elapsed);
        self.inner.api_inflight.dec();
    }
    pub fn start(&self, operation: Operation) -> OperationGuard {
        self.inner.inflight_handles[operation.index()].inc();
        OperationGuard::new(self.clone(), operation)
    }
    pub(crate) fn observe_search_phases(
        &self,
        selection: Duration,
        execution: Duration,
        finalization: Duration,
    ) {
        self.inner
            .search_phase_selection
            .observe(selection.as_secs_f64());
        self.inner
            .search_phase_execution
            .observe(execution.as_secs_f64());
        self.inner
            .search_phase_finalization
            .observe(finalization.as_secs_f64());
    }

    pub(crate) fn observe_sharded_admission_wait(&self, wait: Duration) {
        self.inner.sharded_telemetry.observe_admission_wait(wait);
    }

    pub(crate) fn observe_sharded_plan(&self, elapsed: Duration) {
        self.inner.sharded_telemetry.observe_plan(elapsed);
    }

    pub(crate) fn observe_sharded_wave(
        &self,
        coordinated: bool,
        width: usize,
        slowest_shard: Duration,
        quorum_gap: Option<Duration>,
        quorum_triggered: bool,
    ) {
        self.inner.sharded_telemetry.observe_wave(
            coordinated,
            width,
            slowest_shard,
            quorum_gap,
            quorum_triggered,
        );
    }

    pub(crate) fn observe_sharded_wave_overlap(&self) {
        self.inner.sharded_telemetry.observe_wave_overlap();
    }

    pub(crate) fn observe_sharded_stage_b_merge(&self, elapsed: Duration, shard_tasks: usize) {
        self.inner
            .sharded_telemetry
            .observe_stage_b_merge(elapsed, shard_tasks);
    }

    pub(crate) fn observe_sharded_stage_b_page_waits(&self, waits: u64, wait_samples: &[Duration]) {
        self.inner
            .sharded_telemetry
            .observe_stage_b_page_wait(waits, wait_samples);
    }

    pub(crate) fn observe_sharded_stage_b_pages(&self, pages: u64) {
        self.inner.sharded_telemetry.observe_stage_b_pages(pages);
    }

    pub(crate) fn observe_sharded_pruned_contexts(&self, count: usize) {
        self.inner.sharded_telemetry.observe_pruned_contexts(count);
    }

    fn observe(&self, operation: Operation, outcome: OperationOutcome, elapsed: f64) {
        let op = operation.index();
        self.inner.completed_handles[op][outcome.index()].inc();
        self.inner.duration_handles[op].observe(elapsed);
        self.inner.inflight_handles[op].dec();
    }

    fn observe_unsupported(&self, operation: Operation, elapsed: f64) {
        self.inner
            .completed
            .with_label_values(&[operation.label(), "unsupported"])
            .inc();
        let op = operation.index();
        self.inner.duration_handles[op].observe(elapsed);
        self.inner.inflight_handles[op].dec();
    }
    fn encode(&self) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        TextEncoder::new()
            .encode(&self.registry.gather(), &mut bytes)
            .map_err(|_| Error::Dependency("metrics encoding failed".into()))?;
        Ok(bytes)
    }

    pub fn observe_metering_emitted(&self, count: u64) {
        self.metering_emitted_events.inc_by(count);
    }

    pub fn observe_metering_dropped(&self) {
        self.metering_dropped_events.inc();
    }

    pub fn observe_metering_flush_error(&self) {
        self.metering_flush_errors.inc();
    }

    pub fn record_observability_emitted(&self, count: u64) {
        self.observability_emitted_events.inc_by(count);
    }

    pub fn record_observability_dropped(&self, count: u64) {
        self.observability_dropped_events.inc_by(count);
    }

    pub fn record_observability_flush_error(&self) {
        self.observability_flush_errors.inc();
    }

    pub fn observability_emitted_events(&self) -> u64 {
        self.observability_emitted_events.get()
    }

    pub fn observability_dropped_events(&self) -> u64 {
        self.observability_dropped_events.get()
    }

    pub fn observability_flush_errors(&self) -> u64 {
        self.observability_flush_errors.get()
    }

    pub fn metering_emitted_events(&self) -> u64 {
        self.metering_emitted_events.get()
    }

    pub fn metering_dropped_events(&self) -> u64 {
        self.metering_dropped_events.get()
    }

    pub fn metering_flush_errors(&self) -> u64 {
        self.metering_flush_errors.get()
    }

    pub(crate) fn observe_eventual_bg_refresh_attempt(&self) {
        self.inner.eventual_bg_refresh_attempt.inc();
    }

    pub(crate) fn observe_eventual_bg_refresh_ok(&self) {
        self.inner.eventual_bg_refresh_ok.inc();
    }

    pub(crate) fn observe_eventual_bg_refresh_error(&self) {
        self.inner.eventual_bg_refresh_error.inc();
    }

    pub(crate) fn observe_eventual_bg_refresh_fenced(&self) {
        self.inner.eventual_bg_refresh_fenced.inc();
    }

    pub(crate) fn observe_eventual_bg_refresh_superseded(&self) {
        self.inner.eventual_bg_refresh_superseded.inc();
    }

    pub(crate) fn observe_eventual_bg_refresh_gets(&self, gets: u64, errors: u64) {
        if gets > 0 {
            self.inner.eventual_bg_refresh_gets.inc_by(gets);
        }
        if errors > 0 {
            self.inner.eventual_bg_refresh_get_errors.inc_by(errors);
        }
    }

    pub(crate) fn observe_cpu_permit_event(&self, stage: &str, outcome: &str) {
        let stage = if CPU_PERMIT_STAGES.contains(&stage) {
            stage
        } else {
            "other"
        };
        let outcome = if CPU_PERMIT_OUTCOMES.contains(&outcome) {
            outcome
        } else {
            "other"
        };
        self.inner
            .cpu_permit_events
            .with_label_values(&[stage, outcome])
            .inc();
    }

    pub(crate) fn observe_cpu_scoring_permit_event(&self, path: &str, outcome: &str) {
        let path = if CPU_SCORING_PATHS.contains(&path) {
            path
        } else {
            "other"
        };
        let outcome = if CPU_PERMIT_OUTCOMES.contains(&outcome) {
            outcome
        } else {
            "other"
        };
        self.inner
            .cpu_scoring_permit_events
            .with_label_values(&[path, outcome])
            .inc();
    }

    pub(crate) fn observe_index_freshness_refresh_attempt(&self) {
        self.inner.index_freshness_refresh_attempt.inc();
    }

    pub(crate) fn observe_index_freshness_refresh_ok(&self) {
        self.inner.index_freshness_refresh_ok.inc();
    }

    pub(crate) fn observe_index_freshness_refresh_reused_bitmap(&self) {
        self.inner.index_freshness_refresh_reused_bitmap.inc();
    }

    pub(crate) fn observe_index_freshness_refresh_fetched_bitmap(&self) {
        self.inner.index_freshness_refresh_fetched_bitmap.inc();
    }

    pub(crate) fn observe_index_freshness_refresh_fallback(&self) {
        self.inner.index_freshness_refresh_fallback.inc();
    }

    pub(crate) fn observe_index_freshness_refresh_error(&self) {
        self.inner.index_freshness_refresh_error.inc();
    }

    pub(crate) fn observe_index_freshness_refresh_singleflight_join(&self) {
        self.inner.index_freshness_refresh_singleflight_join.inc();
    }

    pub(crate) fn observe_index_freshness_gets(&self, count: u64) {
        if count > 0 {
            self.inner.index_freshness_gets.inc_by(count);
        }
    }

    pub(crate) fn observe_index_freshness_shards_verified(&self, count: u64) {
        if count > 0 {
            self.inner.index_freshness_shards_verified.inc_by(count);
        }
    }

    pub(crate) fn observe_index_freshness_shards_changed(&self, count: u64) {
        if count > 0 {
            self.inner.index_freshness_shards_changed.inc_by(count);
        }
    }

    pub(crate) fn observe_index_freshness_shards_active_writer(&self, count: u64) {
        if count > 0 {
            self.inner
                .index_freshness_shards_active_writer
                .inc_by(count);
        }
    }

    pub(crate) fn observe_index_freshness_shards_unverified(&self, count: u64) {
        if count > 0 {
            self.inner.index_freshness_shards_unverified.inc_by(count);
        }
    }

    pub(crate) fn observe_group_directory_member_collect(
        &self,
        outcome: GroupDirectoryMemberCollectOutcome,
        count: u64,
    ) {
        if count > 0 {
            self.inner.group_dir_member_collect[outcome as usize].inc_by(count);
        }
    }

    pub(crate) fn observe_group_directory_group_verify(
        &self,
        outcome: GroupDirectoryGroupVerifyOutcome,
        count: u64,
    ) {
        if count > 0 {
            self.inner.group_dir_group_verify[outcome as usize].inc_by(count);
        }
    }

    #[cfg(test)]
    pub(crate) fn encode_for_test(&self) -> Result<Vec<u8>> {
        self.encode()
    }

    #[doc(hidden)]
    pub fn render_prometheus_text(&self) -> Result<String> {
        let bytes = self.encode()?;
        String::from_utf8(bytes).map_err(|_| Error::Dependency("metrics utf8 error".into()))
    }
}

fn admission_outcome_label<T>(result: &crate::admission::AdmissionResult<T>) -> &'static str {
    use crate::admission::AdmissionError as A;
    match result {
        Ok(_) => "allow",
        Err(A::UnknownTenant) => "unknown_tenant",
        Err(A::PolicyUnavailable) => "unavailable",
        Err(A::LeaseExpired) => "expired",
        Err(A::BudgetExhausted) => "budget_exhausted",
        Err(A::RateLimited { .. }) => "rate_limited",
        Err(A::Blocked) => "blocked",
        Err(A::CredentialRevoked) => "revoked",
        Err(A::TenantConcurrency) => "concurrency",
        Err(A::CredentialConcurrency) => "caller_concurrency",
        Err(A::WeightExceedsLimit) => "weight_exceeds_limit",
        Err(_) => "invalid",
    }
}

#[cfg(test)]
mod inner_unit_tests {
    use super::*;

    #[test]
    fn metrics_clone_shares_single_inner_arc_and_preresolved_handles_match() {
        let metrics = Metrics::default();
        let cloned = metrics.clone();
        assert!(Arc::ptr_eq(&metrics.inner, &cloned.inner));

        for (index, op) in Operation::ALL.iter().enumerate() {
            assert_eq!(op.index(), index);
        }
        for (index, outcome) in OperationOutcome::ALL.iter().enumerate() {
            assert_eq!(outcome.index(), index);
        }
        for (index, outcome) in ApiOutcome::ALL.iter().enumerate() {
            assert_eq!(outcome.index(), index);
        }
        for (index, op) in PolicyRpcOperation::ALL.iter().enumerate() {
            assert_eq!(op.index(), index);
        }
        for (index, outcome) in PolicyRpcOutcome::ALL.iter().enumerate() {
            assert_eq!(outcome.index(), index);
        }

        metrics.observe_centroid_page_lookup(true);
        metrics.observe_centroid_page_lookup(false);
        metrics.observe_search_phases(
            Duration::from_millis(10),
            Duration::from_millis(20),
            Duration::from_millis(30),
        );
        metrics
            .start(Operation::Search)
            .finish(&Ok::<(), Error>(()));
        metrics
            .start(Operation::Read)
            .finish(&Err::<(), Error>(Error::Unsupported("not supported")));
        metrics.start_api().finish(200);

        let text = String::from_utf8(cloned.encode_for_test().unwrap()).unwrap();
        assert!(text.contains("s3search_centroid_page_lookups_total{source=\"cache\"} 1\n"));
        assert!(text.contains("s3search_centroid_page_lookups_total{source=\"storage\"} 1\n"));
        assert!(
            text.contains("s3search_search_phase_duration_seconds_count{phase=\"selection\"} 1\n")
        );
        assert!(
            text.contains("s3search_search_phase_duration_seconds_count{phase=\"execution\"} 1\n")
        );
        assert!(
            text.contains(
                "s3search_search_phase_duration_seconds_count{phase=\"finalization\"} 1\n"
            )
        );
        assert!(
            text.contains("s3search_operations_total{operation=\"search\",outcome=\"ok\"} 1\n")
        );
        assert!(
            text.contains(
                "s3search_operations_total{operation=\"read\",outcome=\"unsupported\"} 1\n"
            )
        );
        assert!(text.contains("s3search_api_requests_total{outcome=\"ok\"} 1\n"));
    }

    #[test]
    fn process_memory_collector_defaults_to_zero_and_computes_headroom_and_unaccounted_rss() {
        let all_kinds = [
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
        ];
        let metrics = Metrics::default();

        // Even with a cache reporter installed, default (sampler = None) emits deterministic zeros.
        metrics.set_snapshot_cache_reporter(Some(Arc::new(|| {
            s3v_query::snapshot::SnapshotCacheStats {
                total_bytes: 500,
                ..Default::default()
            }
        })));
        let initial = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
        for kind in all_kinds {
            assert!(
                initial.contains(&format!(
                    "s3search_process_memory_bytes{{kind=\"{kind}\"}} 0\n"
                )),
                "expected zeroed {kind} when sampler is None: {initial}"
            );
        }

        // Bounded cgroup limit and RSS exceeding pool_charged.
        metrics.set_process_memory_sampler(Some(Arc::new(|| ProcessMemorySample {
            rss_bytes: 1_200,
            rss_anon_bytes: 900,
            rss_file_bytes: 300,
            cgroup_current_bytes: 1_500,
            cgroup_current_known: true,
            cgroup_limit_bytes: 2_000,
            cgroup_anon_bytes: 1_100,
            cgroup_file_bytes: 400,
            cgroup_inactive_file_bytes: 150,
            ..Default::default()
        })));
        let bounded = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
        for (kind, expected) in [
            ("rss", 1_200_u64),
            ("rss_anon", 900),
            ("rss_file", 300),
            ("cgroup_current", 1_500),
            ("cgroup_limit", 2_000),
            ("cgroup_anon", 1_100),
            ("cgroup_file", 400),
            ("cgroup_inactive_file", 150),
            ("pool_charged", 500),
            ("unaccounted_rss", 700),
            ("cgroup_headroom", 500),
        ] {
            assert!(
                bounded.contains(&format!(
                    "s3search_process_memory_bytes{{kind=\"{kind}\"}} {expected}\n"
                )),
                "missing/mismatched bounded {kind}={expected}: {bounded}"
            );
        }

        // Unlimited cgroup (limit == 0) -> cgroup_headroom == 0.
        metrics.set_process_memory_sampler(Some(Arc::new(|| ProcessMemorySample {
            rss_bytes: 800,
            cgroup_current_bytes: 1_500,
            cgroup_current_known: true,
            cgroup_limit_bytes: 0,
            ..Default::default()
        })));
        let unlimited = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
        assert!(unlimited.contains("s3search_process_memory_bytes{kind=\"cgroup_headroom\"} 0\n"));
        assert!(
            unlimited.contains("s3search_process_memory_bytes{kind=\"unaccounted_rss\"} 300\n")
        );

        // Unknown cgroup current usage with valid limit -> cgroup_headroom == 0.
        metrics.set_process_memory_sampler(Some(Arc::new(|| ProcessMemorySample {
            rss_bytes: 800,
            cgroup_current_bytes: 0,
            cgroup_current_known: false,
            cgroup_limit_bytes: 2_000,
            ..Default::default()
        })));
        let unknown_current = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
        assert!(
            unknown_current.contains("s3search_process_memory_bytes{kind=\"cgroup_headroom\"} 0\n")
        );

        // Over-limit cgroup (current > limit) and pool_charged > rss clamp to 0.
        metrics.set_process_memory_sampler(Some(Arc::new(|| ProcessMemorySample {
            rss_bytes: 400,
            cgroup_current_bytes: 2_500,
            cgroup_current_known: true,
            cgroup_limit_bytes: 2_000,
            ..Default::default()
        })));
        let over_limit = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
        assert!(over_limit.contains("s3search_process_memory_bytes{kind=\"cgroup_headroom\"} 0\n"));
        assert!(over_limit.contains("s3search_process_memory_bytes{kind=\"unaccounted_rss\"} 0\n"));

        // Clearing sampler returns all gauges to 0.
        metrics.set_process_memory_sampler(None);
        let cleared = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
        for kind in all_kinds {
            assert!(
                cleared.contains(&format!(
                    "s3search_process_memory_bytes{{kind=\"{kind}\"}} 0\n"
                )),
                "expected zeroed {kind} after clearing sampler"
            );
        }
    }

    #[test]
    fn checkpoint_disk_cache_corrupt_eviction_metric_is_registered_and_encoded() {
        let metrics = Metrics::default();
        metrics.observe_checkpoint_disk_cache("eviction", "corrupt");
        let text = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
        assert!(text.contains(
            "s3search_checkpoint_disk_cache_events_total{operation=\"eviction\",outcome=\"corrupt\"} 1\n"
        ));
    }

    #[test]
    fn eventual_bg_refresh_metrics_are_registered_and_encoded() {
        let metrics = Metrics::default();
        metrics.observe_eventual_bg_refresh_attempt();
        metrics.observe_eventual_bg_refresh_attempt();
        metrics.observe_eventual_bg_refresh_ok();
        metrics.observe_eventual_bg_refresh_error();
        metrics.observe_eventual_bg_refresh_fenced();
        metrics.observe_eventual_bg_refresh_superseded();
        metrics.observe_eventual_bg_refresh_gets(5, 1);
        let text = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
        assert!(text.contains("s3search_eventual_bg_refresh_total{outcome=\"attempt\"} 2\n"));
        assert!(text.contains("s3search_eventual_bg_refresh_total{outcome=\"ok\"} 1\n"));
        assert!(text.contains("s3search_eventual_bg_refresh_total{outcome=\"error\"} 1\n"));
        assert!(text.contains("s3search_eventual_bg_refresh_total{outcome=\"fenced\"} 1\n"));
        assert!(text.contains("s3search_eventual_bg_refresh_total{outcome=\"superseded\"} 1\n"));
        assert!(text.contains("s3search_eventual_bg_refresh_gets_total 5\n"));
        assert!(text.contains("s3search_eventual_bg_refresh_get_errors_total 1\n"));
    }

    #[test]
    fn cpu_permit_and_index_freshness_metrics_are_registered_and_bounded() {
        let metrics = Metrics::default();

        // Pre-declared zeros exist before any observation.
        let initial = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
        for stage in CPU_PERMIT_STAGES {
            for outcome in CPU_PERMIT_OUTCOMES {
                assert!(initial.contains(&format!(
                    "s3search_cpu_permit_events_total{{outcome=\"{outcome}\",stage=\"{stage}\"}} 0\n"
                )));
            }
        }
        for outcome in [
            "attempt",
            "ok",
            "reused_bitmap",
            "fetched_bitmap",
            "fallback",
            "error",
            "singleflight_join",
        ] {
            assert!(initial.contains(&format!(
                "s3search_index_freshness_refresh_total{{outcome=\"{outcome}\"}} 0\n"
            )));
        }
        assert!(initial.contains("s3search_index_freshness_gets_total 0\n"));
        for outcome in ["verified", "changed", "active_writer", "unverified"] {
            assert!(initial.contains(&format!(
                "s3search_index_freshness_shards_total{{outcome=\"{outcome}\"}} 0\n"
            )));
        }
        for outcome in GroupDirectoryMemberCollectOutcome::ALL {
            assert!(initial.contains(&format!(
                "s3search_group_directory_member_collect_total{{outcome=\"{}\"}} 0\n",
                outcome.as_str()
            )));
        }
        for outcome in GroupDirectoryGroupVerifyOutcome::ALL {
            assert!(initial.contains(&format!(
                "s3search_group_directory_group_verify_total{{outcome=\"{}\"}} 0\n",
                outcome.as_str()
            )));
        }

        metrics.observe_cpu_permit_event("candidate_decode", "immediate");
        metrics.observe_cpu_permit_event("centroid_scoring", "waited");
        metrics.observe_cpu_permit_event("posting_scoring", "zero_wait_rejected");
        metrics.observe_cpu_permit_event("rerank", "timeout");
        metrics.observe_cpu_permit_event("wal_replay", "closed");
        // Unknown labels collapse to "other" to preserve bounded cardinality.
        metrics.observe_cpu_permit_event("tenant_secret_stage", "custom_outcome");

        metrics.observe_index_freshness_refresh_attempt();
        metrics.observe_index_freshness_refresh_attempt();
        metrics.observe_index_freshness_refresh_ok();
        metrics.observe_index_freshness_refresh_reused_bitmap();
        metrics.observe_index_freshness_refresh_fetched_bitmap();
        metrics.observe_index_freshness_refresh_fallback();
        metrics.observe_index_freshness_refresh_error();
        metrics.observe_index_freshness_refresh_singleflight_join();
        metrics.observe_index_freshness_gets(0);
        metrics.observe_index_freshness_gets(7);
        metrics.observe_index_freshness_shards_verified(4);
        metrics.observe_index_freshness_shards_changed(2);
        metrics.observe_index_freshness_shards_active_writer(1);
        metrics.observe_index_freshness_shards_unverified(3);
        metrics.observe_index_freshness_shards_unverified(0);
        metrics.observe_group_directory_member_collect(
            GroupDirectoryMemberCollectOutcome::CompleteMember,
            5,
        );
        metrics.observe_group_directory_member_collect(
            GroupDirectoryMemberCollectOutcome::PageFilterOnly,
            4,
        );
        metrics.observe_group_directory_member_collect(
            GroupDirectoryMemberCollectOutcome::MissingMergedHints,
            2,
        );
        metrics.observe_group_directory_member_collect(
            GroupDirectoryMemberCollectOutcome::MissingBothSummaries,
            0,
        );
        metrics.observe_group_directory_group_verify(
            GroupDirectoryGroupVerifyOutcome::VerifiedGroup,
            3,
        );
        metrics.observe_group_directory_group_verify(
            GroupDirectoryGroupVerifyOutcome::IncompleteGroup,
            1,
        );

        let text = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
        assert!(text.contains(
            "s3search_cpu_permit_events_total{outcome=\"immediate\",stage=\"candidate_decode\"} 1\n"
        ));
        assert!(text.contains(
            "s3search_cpu_permit_events_total{outcome=\"waited\",stage=\"centroid_scoring\"} 1\n"
        ));
        assert!(text.contains(
            "s3search_cpu_permit_events_total{outcome=\"zero_wait_rejected\",stage=\"posting_scoring\"} 1\n"
        ));
        assert!(text.contains(
            "s3search_cpu_permit_events_total{outcome=\"timeout\",stage=\"rerank\"} 1\n"
        ));
        assert!(text.contains(
            "s3search_cpu_permit_events_total{outcome=\"closed\",stage=\"wal_replay\"} 1\n"
        ));
        assert!(
            text.contains(
                "s3search_cpu_permit_events_total{outcome=\"other\",stage=\"other\"} 1\n"
            )
        );
        assert!(!text.contains("tenant_secret_stage"));
        assert!(!text.contains("custom_outcome"));

        assert!(text.contains("s3search_index_freshness_refresh_total{outcome=\"attempt\"} 2\n"));
        assert!(text.contains("s3search_index_freshness_refresh_total{outcome=\"ok\"} 1\n"));
        assert!(
            text.contains("s3search_index_freshness_refresh_total{outcome=\"reused_bitmap\"} 1\n")
        );
        assert!(
            text.contains("s3search_index_freshness_refresh_total{outcome=\"fetched_bitmap\"} 1\n")
        );
        assert!(text.contains("s3search_index_freshness_refresh_total{outcome=\"fallback\"} 1\n"));
        assert!(text.contains("s3search_index_freshness_refresh_total{outcome=\"error\"} 1\n"));
        assert!(
            text.contains(
                "s3search_index_freshness_refresh_total{outcome=\"singleflight_join\"} 1\n"
            )
        );
        assert!(text.contains("s3search_index_freshness_gets_total 7\n"));
        assert!(text.contains("s3search_index_freshness_shards_total{outcome=\"verified\"} 4\n"));
        assert!(text.contains("s3search_index_freshness_shards_total{outcome=\"changed\"} 2\n"));
        assert!(
            text.contains("s3search_index_freshness_shards_total{outcome=\"active_writer\"} 1\n")
        );
        assert!(text.contains("s3search_index_freshness_shards_total{outcome=\"unverified\"} 3\n"));
        assert!(text.contains(
            "s3search_group_directory_member_collect_total{outcome=\"complete_member\"} 5\n"
        ));
        assert!(text.contains(
            "s3search_group_directory_member_collect_total{outcome=\"page_filter_only\"} 4\n"
        ));
        assert!(text.contains(
            "s3search_group_directory_member_collect_total{outcome=\"missing_merged_hints\"} 2\n"
        ));
        assert!(text.contains(
            "s3search_group_directory_member_collect_total{outcome=\"missing_both_summaries\"} 0\n"
        ));
        assert!(text.contains(
            "s3search_group_directory_group_verify_total{outcome=\"verified_group\"} 3\n"
        ));
        assert!(text.contains(
            "s3search_group_directory_group_verify_total{outcome=\"incomplete_group\"} 1\n"
        ));
    }
}
