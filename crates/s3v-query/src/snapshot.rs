//! Original checkpoint/WAL materialization shared by live Engine and quarantined reads.
//! A Snapshot is input data, not retention authority. The caller must keep every
//! dependency protected across this entire operation and enforce an I/O deadline.
use crate::QueryError as Error;
use s3v_proto::*;
use std::{
    collections::{BTreeMap, BTreeSet},
    hash::{Hash, Hasher},
    sync::{Arc, Mutex, atomic::Ordering::Relaxed},
    time::Duration,
};
#[cfg(test)]
use std::{
    collections::{HashMap, VecDeque},
    sync::atomic::AtomicU64,
};
use tokio::sync::{OnceCell, Semaphore};

mod ann_query_workspace_budget;
mod ann_wal_blocks;
mod ann_wal_trace;
pub use ann_wal_blocks::DEFAULT_ANN_WAL_GROUP_SLOTS;
pub use ann_wal_trace::{AnnWalGroupTrace, with_ann_wal_group_trace};
mod cache;
mod cache_policy;
mod centroid_page_budget;
pub mod checkpoint_cpu_trace;
mod compact_search;
mod compact_workspace;
mod condition_cache;
pub mod cpu_fairness;
mod decoded_centroid_page;
mod decoded_value_budget;
pub mod explain;
mod flights;
mod hierarchical_search;
mod packed_search;
mod ports;
mod prepared_query;
mod read_cache;
mod read_cpu_trace;
pub use cpu_fairness::{
    CpuFairAcquireError, CpuFairnessPolicy, CpuFairnessRegistration, FairCpuPermit,
    TenantCpuFairness, TenantCpuSlot, acquire_fair_cpu, current_cpu_contention_tracker,
    current_cpu_tenant, lookup_cpu_fairness, register_cpu_fairness,
    register_cpu_fairness_with_policy, try_acquire_fair_cpu, with_cpu_contention_tracker,
    with_cpu_tenant, with_optional_cpu_contention_tracker, with_optional_cpu_tenant,
};
pub use read_cpu_trace::{ReadCpuEvent, ReadCpuPermit, with_read_cpu_trace};
mod replay_cache;
mod route_plan;
mod route_work;
mod same_cut_replay;
mod wal_batch_budget;
mod wal_key_summary;
mod wal_replay;
mod winner_materialization;

pub use ann_query_workspace_budget::{
    MAX_ANN_QUERY_WORKSPACE_BYTES, SharedAnnQueryWorkspaceBudget,
};
pub use cache::{
    CachedColumnarRerankIndex, CentroidPrewarmOutcome, ColdHydrationPressure,
    ColumnarRerankIndexCache, FleetTierDuplication, HydrationFailureReason, HydrationStage,
    HydrationStageFailures, ResidentCacheEntry, ShardHintUpgradeToken, SnapshotCacheStats,
    SnapshotPrewarmer, compute_fleet_duplicate_aggregate, compute_fleet_duplicate_stats,
};
pub(in crate::snapshot) use cache::{
    centroid_page_scratch_charge, json_value_charge, record_charge,
};
pub use centroid_page_budget::{
    DEFAULT_CENTROID_PAGE_SCRATCH_BYTES, MAX_CENTROID_PAGE_SCRATCH_BYTES,
    SharedCentroidPageScratchBudget,
};
pub(in crate::snapshot) use compact_search::CompactCandidate;
#[cfg(test)]
pub(in crate::snapshot) use compact_search::{
    CentroidScoringGate, centroid_identity_charge, search_centroid_pages,
};
pub use compact_search::{
    GlobalApproxCutoff, GlobalRerankCoordinator, search_centroid_snapshot,
    search_centroid_snapshot_deferred, search_centroid_snapshot_observed,
    search_centroid_snapshot_observed_deferred, search_centroid_snapshot_planned,
    search_centroid_snapshot_planned_deferred, search_compact_pages, with_global_rerank_shard,
};
pub use compact_workspace::{
    CompactPageKind, CompactWorkspaceReservation, DEFAULT_COMPACT_WORKSPACE_BYTES,
    MAX_COMPACT_WORKSPACE_BYTES, SharedCompactWorkspaceBudget,
};
pub use condition_cache::{
    ConditionCacheKey, ConditionKeyParts, DEFAULT_CONDITION_CACHE_GLOBAL_BYTES,
    DEFAULT_CONDITION_CACHE_TENANT_BYTES, MAX_CANONICAL_PREDICATE_BYTES, PartitionConditionCache,
    PartitionConditionCacheStats, canonicalize_filter, schema_fingerprint,
};
pub use decoded_centroid_page::{
    DEFAULT_DECODED_CENTROID_PAGE_BYTES, DecodedCentroidPageReservation,
    MAX_DECODED_CENTROID_PAGE_BYTES, SharedDecodedCentroidPageBudget,
};
pub use decoded_value_budget::{MAX_DECODED_VALUE_BYTES, SharedDecodedValueBudget};
pub use explain::{
    EXPLAIN_SCHEMA_VERSION, ExplainCacheHits, ExplainEstimates, ExplainIoCounters,
    ExplainIoFamilyBreakdown, ExplainObserved, ExplainPlan, ExplainShardPlan, ExplainTimingsUs,
    IoFamily, IoFamilyCounters, QueryExplain, QueryExplainCollector,
};
pub(in crate::snapshot) use flights::{
    CoalescedLoads, LiveWalEntry, VerifiedWalFlight, WalFlightParticipant, WalLoads,
};
pub use hierarchical_search::{
    DEFAULT_HIERARCHICAL_L0_PROBES, search_hierarchical_snapshot,
    search_hierarchical_snapshot_deferred, with_compact_rerank_override, with_condition_cache,
    with_hierarchical_l0_probes,
};
pub use packed_search::{search_packed_snapshot, search_packed_snapshot_planned};
#[cfg(test)]
pub(crate) use ports::UnitObserver;
pub use ports::*;
pub(crate) use prepared_query::active_prepared_query;
pub use prepared_query::{
    PreparedVectorQuery, ShardKeyOwnership, current_shard_key_ownership, shard_owns_key,
    skip_matched_records, with_prepared_vector_query, with_shard_key_ownership,
    with_shard_key_ownership_sync, with_skip_matched_records,
};
pub(crate) use read_cache::CheckpointPageKey;
pub(in crate::snapshot) use read_cache::{
    CacheKeyCharge, CachedCandidateBatch, CachedRerankPage, CheckpointKeyInterner,
    CheckpointPageKeyRef, CheckpointPointKey, CheckpointPointKeyRef, FilteredPage, FilteredPageKey,
    LiveWalBatches, ReadCache, ResetEvictingFlag, WalKey, WeakTrackedArc,
};
pub use read_cache::{CacheScope, CheckpointKey, TrackedArc};
#[cfg(test)]
pub(in crate::snapshot) use read_cache::{READ_CACHE_STRIPES, cache_stripe_index};
pub use route_plan::{
    CostModelEstimate, FilteredPlanOverride, FilteredQueryPlan, QueryRouteChoiceReason,
    QueryRouteDecision, QueryRouteEstimate, active_filtered_plan_override, plan_filtered_query,
    with_filtered_plan_override,
};
pub use route_work::{QueryRouteActual, QueryRouteWork};
pub use wal_batch_budget::{
    DEFAULT_WAL_BATCH_BUDGET_BYTES, MAX_WAL_BATCH_BUDGET_BYTES, SharedWalBatchBudget,
    WalBatchReservation,
};
use wal_key_summary::WalKeySummary;
pub(in crate::snapshot) use wal_replay::{
    MATERIALIZED_READ_CPU_WAIT, PhaseTimer, bounded_read_cpu_permit,
    bounded_read_cpu_permit_with_observer, load_wal, load_wal_refs, read_cpu_permit,
};
pub use wal_replay::{
    MaterializationTiming, MaterializedVectorPage, QueueDelayEwma, ReplayWorkerTiming,
    WalRetentionTiming, checkpoint_tail, materialize_checkpoint_input,
    materialize_original_snapshot, materialize_vector_keys, materialize_vector_page,
    materialize_vector_snapshot, materialized_read_cpu_permit, record_active_cpu_queue_wait,
    with_cpu_queue_delay_ewma, with_materialized_read_cpu_wait,
};
pub use winner_materialization::{
    AuthenticatedRerankPage, DeferredCentroidSearch, RerankedHit, SearchOutput, StageBPageStats,
    VerifiedRerankRow, dedup_and_select_top_reranked_hits, materialize_reranked_hits,
    materialize_reranked_hits_with_page_budget,
};

pub struct SnapshotRecords {
    pub cursor: u64,
    pub records: BTreeMap<String, VersionedDocument>,
}

type L0FilterHintPayload = Option<Arc<Vec<Option<s3v_index::centroid_blocks::ClusterFilterHints>>>>;

// This cache is scoped to one engine and its storage configuration. A caller
// must select and protect a snapshot before looking up any of its objects.
pub struct SnapshotCache {
    factory: Arc<dyn ProtectedCheckpointFactory>,
    metrics: Arc<dyn SnapshotObserver>,
    configured_budget: usize,
    byte_pool: Arc<read_cache::SharedSnapshotBytePool>,
    checkpoint_key_interner: CheckpointKeyInterner,
    eviction_generation: Arc<std::sync::atomic::AtomicU64>,
    shard_hint_upgrades: Arc<cache::ShardHintUpgradeTracker>,
    per_tenant_budget: Option<usize>,
    checkpoints: ReadCache<CheckpointKey, Records>,
    checkpoint_loads: CoalescedLoads<CheckpointKey, TrackedArc<Records>>,
    share_checkpoint_loads: bool,
    cache_packed_pages: bool,
    packed_manifests: ReadCache<CheckpointKey, Option<ProtectedView>>,
    packed_record_manifests: ReadCache<CheckpointKey, Option<ProtectedView>>,
    packed_manifest_publish_lock: Arc<parking_lot::Mutex<()>>,
    packed_manifest_loads: CoalescedLoads<CheckpointKey, TrackedArc<Option<ProtectedView>>>,
    packed_pages: ReadCache<CheckpointPageKey, Records>,
    packed_page_loads: CoalescedLoads<CheckpointPageKey, TrackedArc<Records>>,
    packed_point_records: ReadCache<CheckpointPointKey, Option<Arc<VersionedDocument>>>,
    wal_loads: Option<WalLoads>,
    live_wal: Option<LiveWalBatches>,
    wal_decode_flights: Option<(SharedWalBatchBudget, Arc<Semaphore>)>,
    same_cut_replays: Option<same_cut_replay::SameCutReplays>,
    ann_wal_blocks: Option<ann_wal_blocks::AnnWalBlocks>,
    protected_replay_key_limit: usize,
    newest_first_keys: bool,
    wal_key_summaries: Option<ReadCache<WalKey, WalKeySummary>>,
    wal: ReadCache<WalKey, wal_batch_budget::BudgetedWalBatch>,
    append_replay: bool,
    replayed: Option<ReadCache<replay_cache::ReplayKey, replay_cache::ReplayOverlay>>,
    ann_overlay_flights: replay_cache::AnnOverlayFlightMap,
    centroids: ReadCache<CheckpointKey, s3v_index::Centroids>,
    centroid_directories: ReadCache<CheckpointKey, ProtectedView>,
    shard_filter_summaries: ReadCache<CheckpointKey, cache::CachedShardFilterSummary>,
    l0_filter_summaries: ReadCache<HierarchicalPartitionKey, cache::CachedL0FilterSummary>,
    l0_filter_hint_loads: CoalescedLoads<(CheckpointKey, u64), L0FilterHintPayload>,
    centroid_directory_loads: CoalescedLoads<CheckpointKey, (TrackedArc<ProtectedView>, u64)>,
    canonical_manifest_loads: CoalescedLoads<CheckpointKey, cache::CanonicalManifestFlightResult>,
    centroid_pages: ReadCache<CheckpointPageKey, CentroidPageData>,
    centroid_page_loads: CoalescedLoads<CheckpointPageKey, TrackedArc<CentroidPageData>>,
    compact_candidates: ReadCache<CheckpointPageKey, CachedCandidateBatch>,
    compact_candidate_loads: CoalescedLoads<CheckpointPageKey, TrackedArc<CachedCandidateBatch>>,
    compact_rerank_pages: ReadCache<CheckpointPageKey, CachedRerankPage>,
    derived_filter_bytes: Arc<std::sync::atomic::AtomicUsize>,
    compact_rerank_loads: CoalescedLoads<CheckpointPageKey, TrackedArc<CachedRerankPage>>,
    rerank_promotion_history: cache::RerankPromotionHistory,
    compact_wave_scratch: parking_lot::Mutex<Vec<compact_search::CompactWaveScratch>>,
    compact_wave_scratch_bytes: Arc<std::sync::atomic::AtomicUsize>,
    pub(crate) columnar_rerank_indexes: ColumnarRerankIndexCache,
    hierarchical_l1_partitions: ReadCache<HierarchicalPartitionKey, HierarchicalL1Partition>,
    hierarchical_l1_partition_loads:
        CoalescedLoads<HierarchicalPartitionKey, cache::L1LoadFlightResult>,
    posting_filters: ReadCache<HierarchicalPartitionKey, Arc<s3v_format::PostingFilterIndex>>,
    posting_filter_loads: CoalescedLoads<
        HierarchicalPartitionKey,
        Option<TrackedArc<Arc<s3v_format::PostingFilterIndex>>>,
    >,
    delta_overlays: ReadCache<CheckpointKey, replay_cache::ReplayOverlay>,
    delta_overlay_loads: CoalescedLoads<CheckpointKey, TrackedArc<replay_cache::ReplayOverlay>>,
    centroid_page_scratch: SharedCentroidPageScratchBudget,
    decoded_centroid_pages: SharedDecodedCentroidPageBudget,
    centroid_reads: Semaphore,
    sparse_rerank_reads: Semaphore,
    centroid_read_window: usize,
    cold_hydration: cache::ColdHydrationBudget,
    backend_capacity_classifier:
        Option<fn(&(dyn std::error::Error + Send + Sync + 'static)) -> bool>,
    backend_failure_classifier: Option<
        fn(&(dyn std::error::Error + Send + Sync + 'static)) -> cache::HydrationFailureReason,
    >,
    hydration_failures: Arc<cache::HydrationFailureCounters>,
    candidate_decode: Arc<Semaphore>,
    candidate_decode_fairness: Option<cpu_fairness::CpuFairnessRegistration>,
    candidate_decode_limit: usize,
    centroid_scoring_cpu_wait: Duration,
    posting_cpu_wait_budget: Option<Duration>,
    #[cfg(test)]
    centroid_scoring_gate: Option<CentroidScoringGate>,
    #[cfg(test)]
    after_source_evict_hook: Option<Arc<dyn Fn() + Send + Sync>>,
    #[cfg(test)]
    after_l0_summary_evict_hook: Option<Arc<dyn Fn() + Send + Sync>>,
    #[cfg(test)]
    on_shard_upgrade_before_publish_hook: Option<Arc<dyn Fn() + Send + Sync>>,
    #[cfg(test)]
    after_record_canonical_check_hook: Option<Arc<dyn Fn() + Send + Sync>>,
    #[cfg(test)]
    on_canonical_publish_locked_hook: Option<Arc<dyn Fn() + Send + Sync>>,
    #[cfg(test)]
    l0_summary_rebuilds: std::sync::atomic::AtomicUsize,
    filtered_pages: ReadCache<FilteredPageKey, FilteredPage>,
    filtered_reads: Semaphore,
}

#[cfg(test)]
mod cache_tests;
#[cfg(test)]
mod centroid_page_scratch_tests;
#[cfg(test)]
mod compact_workspace_tests;
#[cfg(test)]
mod decoded_centroid_page_tests;
#[cfg(test)]
mod prepared_query_tests;
#[cfg(test)]
mod replay_cache_tests;
#[cfg(test)]
mod tenant_scope_tests;

#[derive(Clone, PartialEq, Eq, Hash)]
pub(super) struct HierarchicalPartitionKey {
    pub(super) checkpoint: Arc<CheckpointKey>,
    pub(super) l0: usize,
}

impl CacheScope for HierarchicalPartitionKey {
    fn tenant(&self) -> &str {
        &self.checkpoint.index.tenant
    }

    fn index_id(&self) -> &IndexId {
        &self.checkpoint.index
    }
}

impl CacheKeyCharge for HierarchicalPartitionKey {
    fn heap_bytes(&self) -> usize {
        0
    }
}

#[derive(Clone, Copy)]
pub(super) struct HierarchicalPartitionKeyRef<'a> {
    pub(super) checkpoint: &'a CheckpointKey,
    pub(super) l0: usize,
}

impl Hash for HierarchicalPartitionKeyRef<'_> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.checkpoint.hash(state);
        self.l0.hash(state);
    }
}

impl read_cache::KeyEquivalent<HierarchicalPartitionKey> for HierarchicalPartitionKeyRef<'_> {
    #[inline]
    fn equivalent(&self, key: &HierarchicalPartitionKey) -> bool {
        self.checkpoint == key.checkpoint.as_ref() && self.l0 == key.l0
    }

    #[inline]
    fn tenant(&self) -> &str {
        CacheScope::tenant(self.checkpoint)
    }
}
