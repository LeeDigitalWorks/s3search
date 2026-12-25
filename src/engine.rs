//! Core storage-backed vector engine and snapshot orchestration.
#[cfg(feature = "lexical-search")]
use crate::text::{HybridHit, TextHit};
use crate::{
    Error, Result, checkpoint,
    metadata::Metadata,
    metrics::{Metrics, Operation},
    model::*,
    query::{self, Filter, SearchHit},
    storage::BlobStore,
};
use serde::Serialize;
use sha2::{Digest, Sha256};
use snapshots::{EventualSnapshotCache, EventualSnapshotFlights, LinearizableCoalescer};
use std::{
    collections::{BTreeMap, HashMap, HashSet, VecDeque},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};
pub(crate) use text_cache::PinnedIndexEpochGuard;
use text_cache::TenantEvictionEpochs;
#[cfg(feature = "lexical-search")]
use text_cache::{
    BaseTextIndexCacheKey, LexicalDeltaOverlayCache, TextIndexCache, TextIndexCacheKey,
};
use tokio::sync::{Notify, Semaphore};

const MAX_DIRTY_COMPACTION_SHARDS: usize = 4_096;
const DEFAULT_DIRTY_COMPACTION_MIN_BATCHES: usize = 16;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ReadyDirtyShard {
    pub(crate) id: IndexId,
    pub(crate) force_flush: bool,
    pub(crate) retries: u8,
}

struct DirtyCompactionEntry {
    batches: usize,
    writes: usize,
    deletes: usize,
    urgent: bool,
    ready_on_retry: bool,
    retries: u8,
    first_dirty_at: tokio::time::Instant,
    not_before: Option<tokio::time::Instant>,
}

#[derive(Default)]
struct DirtyCompactionState {
    order: VecDeque<IndexId>,
    entries: HashMap<IndexId, DirtyCompactionEntry>,
}

struct DirtyCompactionQueue {
    state: parking_lot::Mutex<DirtyCompactionState>,
    min_batches: AtomicUsize,
    notify: Notify,
}

impl Default for DirtyCompactionQueue {
    fn default() -> Self {
        Self {
            state: parking_lot::Mutex::new(DirtyCompactionState::default()),
            min_batches: AtomicUsize::new(DEFAULT_DIRTY_COMPACTION_MIN_BATCHES),
            notify: Notify::new(),
        }
    }
}

mod flat_training;
mod maintenance;
mod prewarm;
pub use flat_training::{FlatCutTrainingOptions, FlatPosting, FlatTrainingReport};
use prewarm::PrewarmLifecycle;

mod read;
pub(crate) use read::{EngineVectorOutcome, VectorReadStage, vector_read_deadline};
mod snapshots;
pub(crate) use snapshots::LinearizableKeyCoalescer;
mod text_cache;

pub const DEFAULT_EVENTUAL_MAX_STALENESS_MS: u64 = 2_000;
pub const MIN_EVENTUAL_MAX_STALENESS_MS: u64 = 100;
pub const MAX_EVENTUAL_MAX_STALENESS_MS: u64 = 30_000;
const WAL_DEBT_FIRST_SEEN_ENTRIES: usize = 2048;
const EVENTUAL_SNAPSHOT_CACHE_ENTRIES: usize = 8_192;
const MIN_EVENTUAL_SNAPSHOT_CACHE_ENTRIES: usize = 1;
const MAX_EVENTUAL_SNAPSHOT_CACHE_ENTRIES: usize = 32_768;
// Size background SWR refreshes for 512-shard indexes across striped buckets so
// half-TTL refreshes can progress without over-subscribing foreground metadata I/O.
const EVENTUAL_SNAPSHOT_BG_CONCURRENCY: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReadConsistency {
    #[default]
    Strong,
    Eventual {
        max_staleness_ms: u64,
    },
}

pub fn validate_read_consistency(consistency: ReadConsistency) -> Result<()> {
    if let ReadConsistency::Eventual { max_staleness_ms } = consistency
        && !(MIN_EVENTUAL_MAX_STALENESS_MS..=MAX_EVENTUAL_MAX_STALENESS_MS)
            .contains(&max_staleness_ms)
    {
        return Err(Error::Invalid(
            "max_staleness_ms must be between 100 and 30000".into(),
        ));
    }
    Ok(())
}

/// Server-side controls for qualifying vector query routes on the same cut.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FilteredQueryRoute {
    /// Keep the existing ANN-first dispatch and exact fallbacks.
    #[default]
    AnnFirst,
    /// Require the packed exact reader.
    Exact,
    /// Require ANN with the configured probe setting.
    Ann,
    /// Compare packed and ANN work estimates for filtered requests.
    Planner,
}

pub use crate::api::wave_policy::StragglerHedgeConfig;
#[doc(hidden)]
pub use s3v_query::snapshot::{
    CostModelEstimate, FilteredPlanOverride, with_filtered_plan_override,
};

#[cfg(test)]
mod ann_query_workspace_tests;
#[cfg(test)]
mod decoded_value_tests;

#[cfg(feature = "lexical-search")]
mod text_search;
mod write;

/// Trusted application boundary. A network gateway must authenticate before constructing this.
#[derive(Clone)]
pub struct Principal {
    tenant: String,
}
impl Principal {
    pub fn local(tenant: String) -> Result<Self> {
        query::validate_id(&IndexId {
            tenant: tenant.clone(),
            index: "validation".into(),
        })?;
        Ok(Self { tenant })
    }
    /// Authenticated tenant used by gateway catalog resolution.
    pub fn tenant(&self) -> &str {
        &self.tenant
    }
    fn authorize(&self, id: &IndexId) -> Result<()> {
        if self.tenant != id.tenant {
            return Err(Error::Unauthorized);
        }
        query::validate_id(id)
    }
}

#[derive(Serialize)]
pub struct ReadResult {
    pub cursor: u64,
    pub records: BTreeMap<String, VersionedDocument>,
}
#[derive(Serialize)]
pub struct SearchResult {
    pub cursor: u64,
    pub hits: Vec<SearchHit>,
}

#[cfg(feature = "lexical-search")]
#[derive(Serialize)]
pub struct TextSearchResult {
    pub cursor: u64,
    pub hits: Vec<TextHit>,
    #[serde(skip_serializing)]
    pub lexical_stats: crate::text::ShardLexicalStats,
}
#[cfg(feature = "lexical-search")]
#[derive(Serialize)]
pub struct HybridSearchResult {
    pub cursor: u64,
    pub hits: Vec<HybridHit>,
}

#[derive(Default, Serialize)]
pub struct WorkerTick {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retirement: Option<ResourceCleanup>,
    pub job_id: Option<String>,
    pub manifest: Option<ManifestRef>,
    pub busy: bool,
}

#[derive(Debug, Serialize)]
pub struct ResourceCleanup {
    pub completed: bool,
    pub remaining_wal_batches: usize,
    pub remaining_generations: usize,
    pub pending_tickets: usize,
    pub protected_pins: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct EngineLimits {
    pub operations: usize,
    pub cpu_tasks: usize,
    pub background_operations: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct CheckpointCadence {
    pub min_batches: usize,
    pub flush: bool,
}
impl EngineLimits {
    pub(crate) const MAX_OPERATIONS: usize = 1_024;
}

impl Default for EngineLimits {
    fn default() -> Self {
        Self {
            operations: 16,
            cpu_tasks: 16,
            background_operations: 2,
        }
    }
}

type DeferredFailures = parking_lot::Mutex<lru::LruCache<IndexId, (JobToken, JobFailure)>>;

pub struct Engine {
    deferred_failures: Option<DeferredFailures>,
    reconcile_unconfirmed_jobs: bool,
    pub(crate) reuse_publication_base: bool,
    reuse_writer_schema: bool,
    metadata: Arc<dyn Metadata>,
    blobs: Arc<dyn BlobStore>,
    operations: Arc<Semaphore>,
    max_operations: usize,
    maintenance_io_limiter: Arc<crate::maintenance_io::MaintenanceIoLimiter>,
    background: Arc<Semaphore>,
    cpu: Arc<Semaphore>,
    _cpu_fairness: s3v_query::snapshot::CpuFairnessRegistration,
    cpu_soft_parallelism: Option<usize>,
    background_cpu: Arc<Semaphore>,
    cpu_tasks: usize,
    resource_policy: crate::resource_policy::ResourcePolicy,
    page_budget: checkpoint::BuildPageBudget,
    centroid_training_budget: checkpoint::BuildCentroidTrainingBudget,
    decoded_wal_batch_budget: query::snapshot::SharedWalBatchBudget,
    #[cfg(test)]
    query_wal_batch_budget: Option<query::snapshot::SharedWalBatchBudget>,
    decoded_value_budget: Option<Arc<query::snapshot::SharedDecodedValueBudget>>,
    ann_query_workspace_budget: Option<Arc<query::snapshot::SharedAnnQueryWorkspaceBudget>>,
    compact_workspace_budget: query::snapshot::SharedCompactWorkspaceBudget,
    centroid_page_scratch_budget: Option<query::snapshot::SharedCentroidPageScratchBudget>,
    metrics: Arc<Metrics>,
    compaction_worker_claims: bool,
    wal_ticket_priority: bool,
    bounded_wal_retirement: bool,
    delegated_maintenance: std::collections::BTreeSet<IndexId>,
    dirty_compaction: DirtyCompactionQueue,
    checkpoint_cache: Option<query::snapshot::SnapshotCache>,
    eventual_snapshot_cache: Arc<parking_lot::RwLock<EventualSnapshotCache>>,
    eventual_snapshot_flights: EventualSnapshotFlights,
    eventual_snapshot_bg_inflight: Arc<parking_lot::Mutex<HashSet<IndexId>>>,
    eventual_snapshot_bg_sem: Arc<Semaphore>,
    strong_snapshot_coalescer: LinearizableCoalescer<Snapshot>,
    strong_open_coalescer: LinearizableCoalescer<bool>,
    wal_debt_first_seen: parking_lot::Mutex<lru::LruCache<IndexId, (u64, tokio::time::Instant)>>,
    ram_cache_enabled: bool,
    prewarm_on_publish: bool,
    prewarm_tracker: PrewarmLifecycle,
    eviction_epochs: TenantEvictionEpochs,
    #[cfg(feature = "lexical-search")]
    text_index_cache: TextIndexCache<TextIndexCacheKey>,
    #[cfg(feature = "lexical-search")]
    base_text_index_cache: TextIndexCache<BaseTextIndexCacheKey>,
    #[cfg(feature = "lexical-search")]
    lexical_delta_overlay_cache: LexicalDeltaOverlayCache,
    #[cfg_attr(not(feature = "lexical-search"), allow(dead_code))]
    lexical_cache_dir: Option<std::path::PathBuf>,
    per_tenant_cache_budget: Option<usize>,
    centroid_probes: usize,
    filtered_query_route: FilteredQueryRoute,
    filtered_plan_override: Option<s3v_query::snapshot::FilteredPlanOverride>,
    scaled_centroid_probe_cap: usize,
    build_centroid_blocks: bool,
    scaled_flat_centroids: Option<FlatCutTrainingOptions>,
    scaled_posting_reuse: bool,
    hierarchical_ivf: Option<s3v_index::HierarchicalTrainingOptions>,
    hierarchical_l0_probes: usize,
    max_l1_delta_segments: usize,
    allow_text_delta_segments: bool,
    checkpoint_spill_dir: Option<std::path::PathBuf>,
    compact_encoding: Option<checkpoint::CompactEncoding>,
    centroid_local_rerank: bool,
    columnar_rerank: Option<s3v_format::VectorStoragePrecision>,
    candidate_bundle_profile: Option<checkpoint::BundleProfile>,
    compact_rerank: Option<usize>,
    reuse_checkpoint_pages: bool,
    vector_only_checkpoints: bool,
    tree_manifest: bool,
    #[cfg(test)]
    pub(crate) posting_pending_wait: Duration,
    snapshot_pending_wait: Duration,
    checkpoint_build_pending_wait: Duration,
    materialized_read_cpu_wait: Duration,
    retirement_delete_batch: usize,
    retirement_delete_concurrency: usize,
    global_approx_cutoff_enabled: bool,
    bounded_wave_overlap: bool,
    straggler_hedge_policy: Option<Arc<crate::api::wave_policy::StragglerHedgePolicy>>,
    queue_delay_ewma: Arc<s3v_query::snapshot::QueueDelayEwma>,
    pub(crate) cell_placement: Option<Arc<crate::cell_placement::CellPlacementFence>>,
}
fn evict_oldest_non_urgent(state: &mut DirtyCompactionState) -> bool {
    let Some(pos) = state
        .order
        .iter()
        .position(|id| state.entries.get(id).is_some_and(|e| !e.urgent))
    else {
        return false;
    };
    if let Some(evicted) = state.order.remove(pos) {
        state.entries.remove(&evicted);
        true
    } else {
        false
    }
}

impl Engine {
    pub fn new(metadata: Arc<dyn Metadata>, blobs: Arc<dyn BlobStore>) -> Self {
        Self::with_metrics(metadata, blobs, Arc::new(Metrics::default()))
    }
    pub fn with_metrics(
        metadata: Arc<dyn Metadata>,
        blobs: Arc<dyn BlobStore>,
        metrics: Arc<Metrics>,
    ) -> Self {
        Self::with_limits_and_metrics(metadata, blobs, EngineLimits::default(), metrics)
            .expect("default engine limits are valid")
    }
    pub fn with_limits(
        metadata: Arc<dyn Metadata>,
        blobs: Arc<dyn BlobStore>,
        limits: EngineLimits,
    ) -> Result<Self> {
        Self::with_limits_and_metrics(metadata, blobs, limits, Arc::new(Metrics::default()))
    }
    pub fn with_limits_and_metrics(
        metadata: Arc<dyn Metadata>,
        blobs: Arc<dyn BlobStore>,
        limits: EngineLimits,
        metrics: Arc<Metrics>,
    ) -> Result<Self> {
        if !(1..=EngineLimits::MAX_OPERATIONS).contains(&limits.operations)
            || !(1..=256).contains(&limits.cpu_tasks)
            || !(1..=256).contains(&limits.background_operations)
            || limits.background_operations > limits.operations
            || limits.background_operations > limits.cpu_tasks
        {
            return Err(Error::Invalid(
                "engine limits out of bounds; background limit cannot exceed operation or CPU limits"
                    .into(),
            ));
        }
        let blobs = crate::storage::deletion_guard::with_guard(&metadata, blobs);
        let cpu = Arc::new(Semaphore::new(limits.cpu_tasks));
        let soft_parallelism = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(limits.cpu_tasks)
            .min(limits.cpu_tasks);
        #[cfg(feature = "lexical-search")]
        let lexical_delta_overlay_metrics = Arc::clone(&metrics);
        let resource_policy = crate::resource_policy::ResourcePolicy::from_hardware(
            crate::resource_policy::HardwareProfile {
                cpu_cores: soft_parallelism,
                background_ops_limit: limits.background_operations,
                ..crate::resource_policy::HardwareProfile::default()
            },
        );
        let cpu_fairness = s3v_query::snapshot::register_cpu_fairness_with_policy(
            &cpu,
            limits.cpu_tasks,
            soft_parallelism,
            resource_policy.cpu_fairness,
        );
        let operations = Arc::new(Semaphore::new(limits.operations));
        let maintenance_io_limiter = Arc::new(crate::maintenance_io::MaintenanceIoLimiter::new(
            resource_policy.maintenance_io,
            metrics.clone(),
            Some((operations.clone(), limits.operations)),
        ));
        let eviction_epochs = TenantEvictionEpochs::new();
        Ok(Self {
            metadata,
            blobs,
            operations,
            max_operations: limits.operations,
            maintenance_io_limiter,
            deferred_failures: None,
            reconcile_unconfirmed_jobs: false,
            reuse_publication_base: false,
            reuse_writer_schema: false,
            background: Arc::new(Semaphore::new(limits.background_operations)),
            background_cpu: cpu.clone(),
            cpu,
            _cpu_fairness: cpu_fairness,
            cpu_soft_parallelism: None,
            cpu_tasks: limits.cpu_tasks,
            resource_policy,
            page_budget: checkpoint::BuildPageBudget::new(
                checkpoint::DEFAULT_PAGE_BUDGET_BYTES,
                metrics.clone(),
            )
            .expect("default canonical page budget is valid"),
            centroid_training_budget: checkpoint::BuildCentroidTrainingBudget::new(
                checkpoint::DEFAULT_TRAINING_BUDGET_BYTES,
                metrics.clone(),
            )
            .expect("default centroid training budget is valid"),
            decoded_wal_batch_budget: query::snapshot::decoded_wal_batch_budget(
                query::snapshot::DEFAULT_WAL_BATCH_BUDGET_BYTES as u64,
                metrics.clone(),
            )
            .expect("default decoded WAL batch budget is valid"),
            #[cfg(test)]
            query_wal_batch_budget: None,
            decoded_value_budget: None,
            ann_query_workspace_budget: None,
            compact_workspace_budget: query::snapshot::compact_workspace_budget(
                query::snapshot::DEFAULT_COMPACT_WORKSPACE_BYTES as u64,
                metrics.clone(),
            )
            .expect("default compact ANN workspace budget is valid"),
            centroid_page_scratch_budget: None,
            metrics,
            compaction_worker_claims: false,
            wal_ticket_priority: false,
            bounded_wal_retirement: false,
            delegated_maintenance: Default::default(),
            dirty_compaction: DirtyCompactionQueue::default(),
            checkpoint_cache: None,
            eventual_snapshot_cache: Arc::new(parking_lot::RwLock::new(
                EventualSnapshotCache::new(),
            )),
            eventual_snapshot_flights: parking_lot::Mutex::new(HashMap::new()),
            eventual_snapshot_bg_inflight: Arc::new(parking_lot::Mutex::new(HashSet::new())),
            eventual_snapshot_bg_sem: Arc::new(Semaphore::new(EVENTUAL_SNAPSHOT_BG_CONCURRENCY)),
            strong_snapshot_coalescer: LinearizableCoalescer::default(),
            strong_open_coalescer: LinearizableCoalescer::default(),
            wal_debt_first_seen: parking_lot::Mutex::new(lru::LruCache::new(
                std::num::NonZeroUsize::new(WAL_DEBT_FIRST_SEEN_ENTRIES)
                    .expect("wal debt cache entry cap must be non-zero"),
            )),
            ram_cache_enabled: false,
            prewarm_on_publish: true,
            prewarm_tracker: PrewarmLifecycle::default(),
            #[cfg(feature = "lexical-search")]
            text_index_cache: TextIndexCache::with_epochs(eviction_epochs.clone()),
            #[cfg(feature = "lexical-search")]
            base_text_index_cache: TextIndexCache::with_epochs(eviction_epochs.clone()),
            #[cfg(feature = "lexical-search")]
            lexical_delta_overlay_cache: {
                let cache = LexicalDeltaOverlayCache::with_epochs(eviction_epochs.clone());
                let report_cache = cache.clone();
                lexical_delta_overlay_metrics.set_lexical_delta_overlay_reporter(Some(Arc::new(
                    move || {
                        let s = report_cache.stats();
                        (s.resident_bytes, s.pinned_evicted_bytes, s.max_bytes)
                    },
                )));
                cache
            },
            eviction_epochs,
            lexical_cache_dir: None,
            per_tenant_cache_budget: None,
            centroid_probes: 0,
            filtered_query_route: FilteredQueryRoute::default(),
            filtered_plan_override: None,
            scaled_centroid_probe_cap: s3v_index::MAX_CLUSTERS,
            build_centroid_blocks: false,
            scaled_flat_centroids: None,
            scaled_posting_reuse: false,
            hierarchical_ivf: None,
            hierarchical_l0_probes: s3v_query::snapshot::DEFAULT_HIERARCHICAL_L0_PROBES,
            max_l1_delta_segments: 8,
            allow_text_delta_segments: false,
            checkpoint_spill_dir: None,
            compact_encoding: None,
            centroid_local_rerank: false,
            columnar_rerank: None,
            candidate_bundle_profile: None,
            compact_rerank: None,
            reuse_checkpoint_pages: false,
            vector_only_checkpoints: false,
            tree_manifest: false,
            #[cfg(test)]
            posting_pending_wait: Duration::ZERO,
            snapshot_pending_wait: Duration::ZERO,
            checkpoint_build_pending_wait: Duration::ZERO,
            materialized_read_cpu_wait: Duration::ZERO,
            retirement_delete_batch: 16,
            retirement_delete_concurrency: 1,
            global_approx_cutoff_enabled: true,
            bounded_wave_overlap: true,
            straggler_hedge_policy: None,
            queue_delay_ewma: Arc::new(s3v_query::snapshot::QueueDelayEwma::new()),
            cell_placement: None,
        })
    }

    /// Configure the bounded LRU entry cap for cached eventual-read snapshots
    /// (clamped to `1..=32_768`).
    pub fn with_eventual_snapshot_cache_entries(self, cap: usize) -> Self {
        let clamped = cap.clamp(
            MIN_EVENTUAL_SNAPSHOT_CACHE_ENTRIES,
            MAX_EVENTUAL_SNAPSHOT_CACHE_ENTRIES,
        );
        self.eventual_snapshot_cache.write().resize(clamped);
        self
    }

    /// Attach a cell placement + writer-epoch fence enforced before durable writes and claims.
    pub fn with_cell_placement_fence(
        mut self,
        fence: Arc<crate::cell_placement::CellPlacementFence>,
    ) -> Self {
        self.cell_placement = Some(fence);
        self
    }

    pub(crate) fn verify_cell_write_token(
        &self,
        tenant: &str,
        writer: Option<&WriterToken>,
    ) -> Result<()> {
        if let Some(fence) = &self.cell_placement {
            fence.verify_write_token(tenant, writer)?;
        }
        Ok(())
    }

    pub fn with_resource_policy(mut self, policy: crate::resource_policy::ResourcePolicy) -> Self {
        self.maintenance_io_limiter = Arc::new(crate::maintenance_io::MaintenanceIoLimiter::new(
            policy.maintenance_io,
            self.metrics.clone(),
            Some((self.operations.clone(), self.max_operations)),
        ));
        self.resource_policy = policy;
        self
    }

    #[cfg(test)]
    pub(crate) fn maintenance_io_limiter(
        &self,
    ) -> &Arc<crate::maintenance_io::MaintenanceIoLimiter> {
        &self.maintenance_io_limiter
    }

    pub fn resource_policy(&self) -> &crate::resource_policy::ResourcePolicy {
        &self.resource_policy
    }

    pub(crate) fn set_dirty_compaction_min_batches(&self, min_batches: usize) {
        self.dirty_compaction
            .min_batches
            .store(min_batches.max(1), Ordering::Relaxed);
    }

    pub(crate) fn record_dirty_compaction_shard(&self, id: &IndexId, urgent: bool) -> bool {
        self.record_dirty_compaction_shard_work(id, urgent, 1, 0)
    }

    pub(crate) fn record_dirty_compaction_shard_work(
        &self,
        id: &IndexId,
        urgent: bool,
        writes: usize,
        deletes: usize,
    ) -> bool {
        if self.delegated_maintenance.contains(id) {
            return false;
        }
        let min_batches = self.dirty_compaction.min_batches.load(Ordering::Relaxed);
        let should_notify = {
            let mut state = self.dirty_compaction.state.lock();
            if let Some(entry) = state.entries.get_mut(id) {
                entry.batches = entry.batches.saturating_add(1);
                entry.writes = entry.writes.saturating_add(writes);
                entry.deletes = entry.deletes.saturating_add(deletes);
                entry.urgent |= urgent;
                entry.not_before = None;
                entry.retries = 0;
                entry.urgent || entry.batches >= min_batches
            } else if state.entries.len() < MAX_DIRTY_COMPACTION_SHARDS
                || (urgent && evict_oldest_non_urgent(&mut state))
            {
                state.order.push_back(id.clone());
                state.entries.insert(
                    id.clone(),
                    DirtyCompactionEntry {
                        batches: 1,
                        writes,
                        deletes,
                        urgent,
                        ready_on_retry: false,
                        retries: 0,
                        first_dirty_at: tokio::time::Instant::now(),
                        not_before: None,
                    },
                );
                urgent || 1 >= min_batches
            } else {
                false
            }
        };
        if should_notify {
            self.dirty_compaction.notify.notify_one();
        }
        should_notify
    }

    pub(crate) fn requeue_dirty_compaction_shard(
        &self,
        id: &IndexId,
        force_flush: bool,
        delay: Duration,
        next_retries: u8,
    ) {
        if self.delegated_maintenance.contains(id) {
            return;
        }
        let not_before = (!delay.is_zero()).then(|| tokio::time::Instant::now() + delay);
        let mut state = self.dirty_compaction.state.lock();
        if let Some(entry) = state.entries.get_mut(id) {
            // A concurrent foreground write already re-inserted this shard; keep it
            // immediately eligible rather than pushing it behind a retry delay.
            entry.urgent |= force_flush;
            entry.ready_on_retry = true;
            entry.not_before = None;
        } else if state.entries.len() < MAX_DIRTY_COMPACTION_SHARDS
            || (force_flush && evict_oldest_non_urgent(&mut state))
        {
            state.order.push_back(id.clone());
            state.entries.insert(
                id.clone(),
                DirtyCompactionEntry {
                    batches: 0,
                    writes: 0,
                    deletes: 0,
                    urgent: force_flush,
                    ready_on_retry: true,
                    retries: next_retries,
                    first_dirty_at: tokio::time::Instant::now(),
                    not_before,
                },
            );
        }
    }

    pub(crate) fn dirty_compaction_notified(&self) -> tokio::sync::futures::Notified<'_> {
        self.dirty_compaction.notify.notified()
    }

    pub(crate) fn take_ready_dirty_compaction_shards(
        &self,
        max_items: usize,
        min_batches: usize,
        flush_age: Duration,
        allowed_tenant: impl Fn(&str) -> bool,
    ) -> Vec<ReadyDirtyShard> {
        if max_items == 0 {
            return Vec::new();
        }
        let now = tokio::time::Instant::now();
        let threshold = min_batches.max(1);
        struct ReadyNormalCandidate {
            score: u64,
            fifo_idx: usize,
            first_dirty_at: tokio::time::Instant,
            id: IndexId,
            force_flush: bool,
            retries: u8,
        }
        let mut ready_urgent = Vec::new();
        let mut ready_normal = Vec::new();
        let mut remaining_order = std::collections::VecDeque::new();
        let mut state = self.dirty_compaction.state.lock();
        let scan_len = state.order.len();
        for _ in 0..scan_len {
            let Some(id) = state.order.pop_front() else {
                break;
            };
            let ready_class = state.entries.get(&id).and_then(|entry| {
                let not_delayed = entry.not_before.is_none_or(|t| t <= now);
                if allowed_tenant(&id.tenant) && not_delayed {
                    let age = now.saturating_duration_since(entry.first_dirty_at);
                    let aged = age >= flush_age;
                    if entry.urgent {
                        return Some((true, true, age));
                    }
                    if entry.ready_on_retry || entry.batches >= threshold || aged {
                        return Some((false, aged, age));
                    }
                }
                None
            });
            match ready_class {
                Some((true, force_flush, _)) if ready_urgent.len() < max_items => {
                    if let Some(entry) = state.entries.remove(&id) {
                        ready_urgent.push(ReadyDirtyShard {
                            id,
                            force_flush,
                            retries: entry.retries,
                        });
                    }
                }
                Some((false, force_flush, age)) => {
                    // Defer popping until we know whether urgent shards fill max_items.
                    if let Some(entry) = state.entries.get(&id) {
                        let score = self.resource_policy.compaction.dirty_shard_score(
                            crate::resource_policy::DirtyShardDebt {
                                writes: entry.writes,
                                deletes: entry.deletes,
                                age,
                                urgent: false,
                                retries: u32::from(entry.retries),
                            },
                        );
                        let fifo_idx = ready_normal.len();
                        ready_normal.push(ReadyNormalCandidate {
                            score,
                            fifo_idx,
                            first_dirty_at: entry.first_dirty_at,
                            id: id.clone(),
                            force_flush,
                            retries: entry.retries,
                        });
                    }
                    remaining_order.push_back(id);
                }
                _ => {
                    if state.entries.contains_key(&id) {
                        remaining_order.push_back(id);
                    }
                }
            }
        }
        let mut ready = ready_urgent;
        let normal_budget = max_items.saturating_sub(ready.len());
        let mut selected_normal = std::collections::HashSet::with_capacity(normal_budget);
        if normal_budget > 0 {
            // Reserve one slot for the oldest overdue normal shard so high-score
            // fresh floods cannot starve aged shards past flush_age.
            let reserved_idx = ready_normal
                .iter()
                .enumerate()
                .filter(|(_, c)| c.force_flush)
                .min_by_key(|(_, c)| (c.first_dirty_at, c.fifo_idx))
                .map(|(idx, _)| idx);
            let mut remaining_budget = normal_budget;
            if let Some(idx) = reserved_idx {
                let overdue = ready_normal.swap_remove(idx);
                state.entries.remove(&overdue.id);
                selected_normal.insert(overdue.id.clone());
                ready.push(ReadyDirtyShard {
                    id: overdue.id,
                    force_flush: overdue.force_flush,
                    retries: overdue.retries,
                });
                remaining_budget -= 1;
            }
            if remaining_budget > 0 {
                ready_normal.sort_unstable_by(|a, b| {
                    b.score
                        .cmp(&a.score)
                        .then_with(|| a.fifo_idx.cmp(&b.fifo_idx))
                });
                for candidate in ready_normal.into_iter().take(remaining_budget) {
                    state.entries.remove(&candidate.id);
                    selected_normal.insert(candidate.id.clone());
                    ready.push(ReadyDirtyShard {
                        id: candidate.id,
                        force_flush: candidate.force_flush,
                        retries: candidate.retries,
                    });
                }
            }
        }
        for id in remaining_order {
            if !selected_normal.contains(&id) && state.entries.contains_key(&id) {
                state.order.push_back(id);
            }
        }
        ready
    }

    pub(crate) fn freshness_write_fence(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
    ) -> Option<Arc<tokio::sync::RwLock<()>>> {
        self.metadata.freshness_write_fence(tenant, bucket, name)
    }

    pub(crate) fn resolve_cell_write_fence(&self, tenant: &str) -> Result<Option<u64>> {
        match &self.cell_placement {
            Some(fence) => fence.resolve_write_fence(tenant),
            None => Ok(None),
        }
    }
    /// Use the process CPU owner supplied by composition rather than a
    /// component-local pool. `EngineLimits::cpu_tasks` must describe that owner.
    pub fn with_shared_cpu(mut self, cpu: Arc<Semaphore>) -> Self {
        if Arc::ptr_eq(&self.background_cpu, &self.cpu) {
            self.background_cpu = cpu.clone();
        }
        let soft_parallelism = self
            .cpu_soft_parallelism
            .or_else(|| std::thread::available_parallelism().ok().map(usize::from))
            .unwrap_or(self.cpu_tasks)
            .clamp(1, self.cpu_tasks.max(1));
        self._cpu_fairness = s3v_query::snapshot::register_cpu_fairness_with_policy(
            &cpu,
            self.cpu_tasks,
            soft_parallelism,
            self.resource_policy.cpu_fairness,
        );
        if let Some(explicit) = self.cpu_soft_parallelism
            && let Some(fairness) = s3v_query::snapshot::lookup_cpu_fairness(&cpu)
        {
            fairness.set_soft_parallelism(explicit);
        }
        self.cpu = cpu;
        self
    }

    /// Cap the CPU-fairness `soft_parallelism` hint (for example to `S3SEARCH_WORKER_THREADS`
    /// when a pod runs fewer worker threads than host vCPUs).
    pub fn with_cpu_soft_parallelism(mut self, soft_parallelism: usize) -> Self {
        let clamped = soft_parallelism.clamp(1, self.cpu_tasks.max(1));
        self.cpu_soft_parallelism = Some(clamped);
        if let Some(fairness) = s3v_query::snapshot::lookup_cpu_fairness(&self.cpu) {
            fairness.set_soft_parallelism(clamped);
        } else {
            self._cpu_fairness = s3v_query::snapshot::register_cpu_fairness_with_policy(
                &self.cpu,
                self.cpu_tasks,
                clamped,
                self.resource_policy.cpu_fairness,
            );
        }
        self
    }

    /// Isolate background checkpoint CPU work (centroid training and lexical archive
    /// builds) onto its own bounded semaphore so compaction never exhausts foreground permits.
    pub fn with_background_cpu_budget(mut self, cpu: Arc<Semaphore>) -> Self {
        self.background_cpu = cpu;
        self
    }

    /// Stage and reuse unpacked content-addressed lexical packs on local disk via
    /// read-only OS-page-cache `DiskDirectory`, falling back to `RamDirectory` when unset.
    pub fn with_lexical_cache_dir(mut self, dir: impl Into<std::path::PathBuf>) -> Self {
        self.lexical_cache_dir = Some(dir.into());
        self
    }

    #[cfg(test)]
    pub(crate) fn cpu_owner(&self) -> &Arc<Semaphore> {
        &self.cpu
    }

    pub fn with_publication_base_reuse(mut self) -> Self {
        self.reuse_publication_base = true;
        self.reuse_writer_schema = true;
        self
    }

    pub fn with_publication_writer_schema(mut self, enabled: bool) -> Self {
        self.reuse_writer_schema = enabled;
        self
    }

    pub fn with_tree_manifest(mut self, enabled: bool) -> Self {
        self.tree_manifest = enabled;
        self
    }

    pub fn with_hierarchical_ivf(
        mut self,
        options: s3v_index::HierarchicalTrainingOptions,
    ) -> Result<Self> {
        options.validate()?;
        if self.scaled_flat_centroids.is_some() {
            return Err(Error::Invalid(
                "hierarchical IVF cannot be combined with scaled flat centroids".into(),
            ));
        }
        self.vector_only_checkpoints = true;
        self.build_centroid_blocks = true;
        self.tree_manifest = true;
        self.hierarchical_ivf = Some(options);
        Ok(self)
    }

    pub fn with_hierarchical_l0_probes(mut self, l0_probes: usize) -> Result<Self> {
        if !(1..=64).contains(&l0_probes) {
            return Err(Error::Invalid(
                "hierarchical L0 probes must be between 1 and 64".into(),
            ));
        }
        self.hierarchical_l0_probes = l0_probes;
        Ok(self)
    }

    pub fn with_checkpoint_spill_dir(mut self, dir: impl Into<std::path::PathBuf>) -> Self {
        self.checkpoint_spill_dir = Some(dir.into());
        self
    }

    pub fn with_max_l1_delta_segments(mut self, max_segments: usize) -> Result<Self> {
        if max_segments > s3v_format::layout::MAX_L1_DELTA_SEGMENTS {
            return Err(Error::Invalid(format!(
                "max_l1_delta_segments must be 0..={}",
                s3v_format::layout::MAX_L1_DELTA_SEGMENTS
            )));
        }
        self.max_l1_delta_segments = max_segments;
        Ok(self)
    }

    pub fn with_text_delta_segments(mut self, allow: bool) -> Self {
        self.allow_text_delta_segments = allow;
        self
    }

    pub fn with_rabitq_compact_candidates(self, rerank: Option<usize>, local_rerank: bool) -> Self {
        self.with_compact_candidates(
            Some(checkpoint::CompactEncoding::RaBitQ),
            rerank,
            local_rerank,
            None,
        )
    }

    pub fn with_exrabitq2_compact_candidates(
        self,
        rerank: Option<usize>,
        local_rerank: bool,
    ) -> Self {
        self.with_compact_candidates(
            Some(checkpoint::CompactEncoding::ExRaBitQ2),
            rerank,
            local_rerank,
            None,
        )
    }

    pub fn with_exrabitq4_compact_candidates(
        self,
        rerank: Option<usize>,
        local_rerank: bool,
    ) -> Self {
        self.with_compact_candidates(
            Some(checkpoint::CompactEncoding::ExRaBitQ4),
            rerank,
            local_rerank,
            None,
        )
    }

    #[cfg(test)]
    pub(crate) fn columnar_rerank(&self) -> Option<s3v_format::VectorStoragePrecision> {
        self.columnar_rerank
    }

    pub fn with_columnar_rerank(
        mut self,
        precision: Option<s3v_format::VectorStoragePrecision>,
    ) -> Self {
        self.columnar_rerank = precision;
        self
    }

    pub fn parse_columnar_rerank(raw: &str) -> Result<Option<s3v_format::VectorStoragePrecision>> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(None),
            "f32" => Ok(Some(s3v_format::VectorStoragePrecision::F32)),
            "f16" => Ok(Some(s3v_format::VectorStoragePrecision::F16)),
            _ => Err(Error::Invalid(
                "columnar_rerank must be none, f32 or f16".into(),
            )),
        }
    }

    pub(crate) fn parse_compact_encoding(raw: &str) -> Result<Option<checkpoint::CompactEncoding>> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(None),
            "int8" => Ok(Some(checkpoint::CompactEncoding::Int8)),
            "one-bit" | "one_bit" => Ok(Some(checkpoint::CompactEncoding::OneBit)),
            "rabitq" => Ok(Some(checkpoint::CompactEncoding::RaBitQ)),
            "exrabitq2" => Ok(Some(checkpoint::CompactEncoding::ExRaBitQ2)),
            "exrabitq4" => Ok(Some(checkpoint::CompactEncoding::ExRaBitQ4)),
            _ => Err(Error::Invalid(
                "compact_candidates must be none, int8, one-bit, one_bit, rabitq, exrabitq2 or exrabitq4"
                    .into(),
            )),
        }
    }

    pub(crate) fn with_checkpoint_page_budget(mut self, bytes: u64) -> Result<Self> {
        if self.page_budget.available_bytes() as u64 != self.page_budget.capacity_bytes() {
            return Err(Error::Invalid(
                "canonical page budget replacement has live reservations".into(),
            ));
        }
        self.page_budget = checkpoint::BuildPageBudget::new(bytes, self.metrics.clone())?;
        Ok(self)
    }

    pub fn with_centroid_training_budget(mut self, bytes: u64) -> Result<Self> {
        if self.centroid_training_budget.available_bytes() as u64
            != self.centroid_training_budget.capacity_bytes()
        {
            return Err(Error::Invalid(
                "centroid training budget replacement has live reservations".into(),
            ));
        }
        self.centroid_training_budget =
            checkpoint::BuildCentroidTrainingBudget::new(bytes, self.metrics.clone())?;
        Ok(self)
    }

    #[cfg(test)]
    pub(crate) fn centroid_training_budget(&self) -> &checkpoint::BuildCentroidTrainingBudget {
        &self.centroid_training_budget
    }

    #[cfg(test)]
    pub(crate) fn checkpoint_page_budget(&self) -> &checkpoint::BuildPageBudget {
        &self.page_budget
    }

    pub(crate) fn with_compact_workspace_budget(mut self, bytes: u64) -> Result<Self> {
        if self.ann_query_workspace_is_shared() {
            return Err(Error::Invalid(
                "shared ANN query workspace budgets must replace compact workspace and centroid-page scratch owners together".into(),
            ));
        }
        if self.compact_workspace_budget.reserved_bytes() != 0 {
            return Err(Error::Invalid(
                "compact ANN workspace budget replacement has live reservations".into(),
            ));
        }
        self.compact_workspace_budget =
            query::snapshot::compact_workspace_budget(bytes, self.metrics.clone())?;
        Ok(self)
    }

    /// Select one logical owner for compact ANN workspace and retained
    /// centroid-page scratch. Both facades must be reattached only after all
    /// actual reservations have drained. No outer operation permit is added.
    pub(crate) fn blobs(&self) -> &dyn BlobStore {
        self.blobs.as_ref()
    }

    pub(crate) fn max_operations(&self) -> usize {
        self.max_operations
    }

    #[doc(hidden)]
    pub fn with_global_approx_cutoff_enabled(mut self, enabled: bool) -> Self {
        self.global_approx_cutoff_enabled = enabled;
        self
    }

    pub(crate) fn global_approx_cutoff_enabled(&self) -> bool {
        self.global_approx_cutoff_enabled
    }

    #[doc(hidden)]
    pub fn with_bounded_wave_overlap(mut self, enabled: bool) -> Self {
        self.bounded_wave_overlap = enabled;
        self
    }

    pub(crate) fn bounded_wave_overlap_enabled(&self) -> bool {
        self.bounded_wave_overlap
    }

    /// Configures opt-in delayed duplicate hedging for immutable snapshot-pinned eventual reads.
    pub fn with_straggler_hedge_config(self, config: StragglerHedgeConfig) -> Self {
        self.with_straggler_hedge_policy(Arc::new(
            crate::api::wave_policy::StragglerHedgePolicy::new(config),
        ))
    }

    pub(crate) fn with_straggler_hedge_policy(
        mut self,
        policy: Arc<crate::api::wave_policy::StragglerHedgePolicy>,
    ) -> Self {
        self.straggler_hedge_policy = Some(policy);
        self
    }

    pub(crate) fn straggler_hedge_policy(
        &self,
    ) -> Option<&Arc<crate::api::wave_policy::StragglerHedgePolicy>> {
        self.straggler_hedge_policy.as_ref()
    }

    pub(crate) fn with_shared_ann_query_workspace_budget(mut self, bytes: usize) -> Result<Self> {
        if self.ann_query_workspace_bytes_are_live() {
            return Err(Error::Invalid(
                "ANN query workspace budget replacement has live reservations".into(),
            ));
        }
        let (owner, compact) =
            query::snapshot::shared_ann_query_workspace_budget(bytes, self.metrics.clone())?;
        let scratch = if let Some(cache) = &mut self.checkpoint_cache {
            cache.set_shared_ann_query_workspace_budget(owner.clone(), self.metrics.clone())?;
            cache.centroid_page_scratch_budget().clone()
        } else {
            query::snapshot::shared_ann_query_workspace_scratch_budget(
                owner.clone(),
                self.metrics.clone(),
            )
        };
        self.compact_workspace_budget = compact;
        // Retain the shared scratch facade even without a cache. A subsequent
        // cache must not silently construct a new independent owner.
        self.centroid_page_scratch_budget = Some(scratch);
        self.ann_query_workspace_budget = Some(owner.clone());
        self.metrics.set_ann_query_workspace_budget(owner);
        Ok(self)
    }

    fn ann_query_workspace_is_shared(&self) -> bool {
        self.ann_query_workspace_budget.is_some()
            || self.compact_workspace_budget.has_shared_budget()
            || self
                .centroid_page_scratch_budget
                .as_ref()
                .is_some_and(query::snapshot::SharedCentroidPageScratchBudget::has_shared_budget)
            || self
                .checkpoint_cache
                .as_ref()
                .is_some_and(|cache| cache.centroid_page_scratch_budget().has_shared_budget())
    }

    fn ann_query_workspace_bytes_are_live(&self) -> bool {
        if self
            .ann_query_workspace_budget
            .as_ref()
            .is_some_and(|owner| owner.reserved_bytes() != 0)
        {
            return true;
        }
        self.compact_workspace_budget.reserved_bytes() != 0
            || self
                .centroid_page_scratch_budget
                .as_ref()
                .is_some_and(|budget| budget.reserved_bytes() != 0)
            || self
                .checkpoint_cache
                .as_ref()
                .is_some_and(|cache| cache.centroid_page_scratch_budget().reserved_bytes() != 0)
    }

    pub(crate) fn with_materialized_read_cpu_wait(mut self, wait: Duration) -> Self {
        self.materialized_read_cpu_wait = wait;
        self
    }

    pub(crate) fn with_snapshot_pending_wait(mut self, wait: Duration) -> Self {
        self.snapshot_pending_wait = wait;
        self
    }

    #[cfg(test)]
    pub(crate) fn with_checkpoint_build_pending_wait(mut self, wait: Duration) -> Self {
        self.checkpoint_build_pending_wait = wait;
        self
    }

    pub(crate) fn with_wal_fetch_width(mut self, width: usize) -> Result<Self> {
        self.decoded_wal_batch_budget = self.decoded_wal_batch_budget.with_fetch_width(width)?;
        Ok(self)
    }

    pub(crate) fn with_decoded_wal_batch_budget(mut self, bytes: u64) -> Result<Self> {
        if self.decoded_wal_batch_budget.has_shared_budget() {
            return Err(Error::Invalid(
                "shared decoded budgets must replace WAL and centroid-page owners together".into(),
            ));
        }
        if self.decoded_wal_batch_budget.reserved_bytes() != 0 {
            return Err(Error::Invalid(
                "decoded WAL batch budget replacement has live values".into(),
            ));
        }
        self.decoded_wal_batch_budget =
            query::snapshot::decoded_wal_batch_budget(bytes, self.metrics.clone())?;
        Ok(self)
    }

    /// Select one logical owner for both fresh decoded value classes. Existing
    /// values of either type must first drain, and both facades are replaced
    /// during this consumed-Engine composition. No operation-level outer permit
    /// is introduced, and no authority or cache identity is changed.
    pub(crate) fn with_shared_decoded_value_budget(mut self, bytes: usize) -> Result<Self> {
        if self.decoded_value_bytes_are_live() {
            return Err(Error::Invalid(
                "decoded value budget replacement has live values".into(),
            ));
        }
        let (owner, wal) =
            query::snapshot::shared_decoded_value_budget(bytes, self.metrics.clone())?;
        if let Some(cache) = &mut self.checkpoint_cache {
            cache.set_shared_decoded_value_budget(owner.clone(), self.metrics.clone())?;
        }
        self.decoded_wal_batch_budget = wal;
        self.decoded_value_budget = Some(owner.clone());
        self.metrics.set_decoded_value_budget(owner);
        Ok(self)
    }

    fn decoded_value_bytes_are_live(&self) -> bool {
        if let Some(owner) = &self.decoded_value_budget {
            return owner.reserved_bytes() != 0;
        }
        self.decoded_wal_batch_budget.reserved_bytes() != 0
            || self
                .checkpoint_cache
                .as_ref()
                .is_some_and(|cache| cache.decoded_centroid_page_budget().reserved_bytes() != 0)
    }

    fn propagate_shared_decoded_value_budget(&self, cache: &mut query::snapshot::SnapshotCache) {
        if let Some(owner) = &self.decoded_value_budget {
            cache
                .set_shared_decoded_value_budget(owner.clone(), self.metrics.clone())
                .expect("fresh checkpoint cache must accept the shared decoded-value owner");
        }
    }

    #[cfg(test)]
    pub(crate) fn shared_decoded_value_budget(
        &self,
    ) -> Option<&Arc<query::snapshot::SharedDecodedValueBudget>> {
        self.decoded_value_budget.as_ref()
    }

    #[cfg(test)]
    pub(crate) fn decoded_wal_batch_budget(&self) -> &query::snapshot::SharedWalBatchBudget {
        &self.decoded_wal_batch_budget
    }

    #[cfg(test)]
    pub(crate) fn compact_workspace_budget(
        &self,
    ) -> &query::snapshot::SharedCompactWorkspaceBudget {
        &self.compact_workspace_budget
    }

    #[cfg(test)]
    pub(crate) fn ann_query_workspace_budget(
        &self,
    ) -> Option<&Arc<query::snapshot::SharedAnnQueryWorkspaceBudget>> {
        self.ann_query_workspace_budget.as_ref()
    }
}

impl Engine {
    pub(super) async fn create_index_observed_inner(
        &self,
        principal: &Principal,
        id: &IndexId,
        schema: &IndexSchema,
    ) -> Result<()> {
        principal.authorize(id)?;
        query::validate_schema(schema)?;
        let _permit = self.admit()?;
        tokio::time::timeout(
            Duration::from_secs(30),
            self.metadata.create_index(id, schema),
        )
        .await
        .map_err(|_| Error::UnknownOutcome)?
    }
    pub(super) async fn claim_writer_observed_inner(
        &self,
        principal: &Principal,
        id: &IndexId,
        owner: &str,
    ) -> Result<WriterToken> {
        principal.authorize(id)?;
        let fence_epoch = self.resolve_cell_write_fence(&id.tenant)?;
        query::validate_request_id(owner)?;
        let _permit = self.admit()?;
        tokio::time::timeout(Duration::from_secs(30), async {
            if let Some(fence_epoch) = fence_epoch {
                let scoped = crate::cell_placement::fenced_writer_owner(owner, fence_epoch)?;
                self.metadata
                    .claim_writer_for_fence_epoch(id, &scoped, fence_epoch)
                    .await
            } else {
                self.metadata.claim_writer(id, owner).await
            }
        })
        .await
        .map_err(|_| Error::UnknownOutcome)?
    }
}

impl Engine {
    pub async fn quota_usage(&self, principal: &Principal) -> Result<crate::quota::QuotaUsage> {
        let _permit = self.admit()?;
        tokio::time::timeout(
            Duration::from_secs(30),
            self.metadata.quota_usage(principal.tenant()),
        )
        .await
        .map_err(|_| Error::Dependency("quota inspection deadline exceeded".into()))?
    }

    pub async fn create_index(
        &self,
        principal: &Principal,
        id: &IndexId,
        schema: &IndexSchema,
    ) -> Result<()> {
        let observation = self.metrics.start(Operation::CreateIndex);
        let result = self
            .create_index_observed_inner(principal, id, schema)
            .await;
        observation.finish(&result);
        result
    }
    pub async fn claim_writer(
        &self,
        principal: &Principal,
        id: &IndexId,
        owner: &str,
    ) -> Result<WriterToken> {
        let observation = self.metrics.start(Operation::ClaimWriter);
        let result = self.claim_writer_observed_inner(principal, id, owner).await;
        observation.finish(&result);
        result
    }
    pub async fn assigned_api_writer(
        &self,
        principal: &Principal,
        id: &IndexId,
        predecessor: &WriterToken,
        owner: &str,
    ) -> Result<WriterToken> {
        principal.authorize(id)?;
        let fence_epoch = self.resolve_cell_write_fence(&id.tenant)?;
        let observation = self.metrics.start(Operation::ClaimWriter);
        let result = async {
            let _permit = self.admit()?;
            if let Some(fence_epoch) = fence_epoch {
                let prior_fence =
                    crate::cell_placement::parse_cell_fence_epoch(&predecessor.owner).unwrap_or(0);
                if prior_fence > fence_epoch {
                    return Err(Error::Fenced);
                }
                let scoped = crate::cell_placement::fenced_writer_owner(owner, fence_epoch)?;
                self.metadata
                    .assigned_api_writer(id, predecessor, &scoped)
                    .await
            } else {
                self.metadata
                    .assigned_api_writer(id, predecessor, owner)
                    .await
            }
        }
        .await;
        observation.finish(&result);
        result
    }

    /// Gateway replicas share an explicit owner without repeatedly taking over ingestion.
    pub async fn ensure_api_writer(
        &self,
        principal: &Principal,
        id: &IndexId,
        owner: &str,
    ) -> Result<WriterToken> {
        principal.authorize(id)?;
        let fence_epoch = self.resolve_cell_write_fence(&id.tenant)?;
        query::validate_request_id(owner)?;
        let observation = self.metrics.start(Operation::ClaimWriter);
        let result = async {
            let _permit = self.admit()?;
            tokio::time::timeout(Duration::from_secs(30), async {
                if let Some(fence_epoch) = fence_epoch {
                    let scoped = crate::cell_placement::fenced_writer_owner(owner, fence_epoch)?;
                    self.metadata
                        .claim_writer_for_fence_epoch(id, &scoped, fence_epoch)
                        .await
                } else {
                    self.metadata.ensure_api_writer(id, owner).await
                }
            })
            .await
            .map_err(|_| Error::UnknownOutcome)?
        }
        .await;
        observation.finish(&result);
        result
    }

    pub async fn apply(
        &self,
        principal: &Principal,
        id: &IndexId,
        writer: &WriterToken,
        request_id: &str,
        mutations: Vec<Mutation>,
    ) -> Result<CommitToken> {
        self.apply_with_writer_schema(principal, id, writer, request_id, mutations, None)
            .await
    }

    async fn apply_with_writer_schema(
        &self,
        principal: &Principal,
        id: &IndexId,
        writer: &WriterToken,
        request_id: &str,
        mutations: Vec<Mutation>,
        schema: Option<&IndexSchema>,
    ) -> Result<CommitToken> {
        let observation = self.metrics.start(Operation::Apply);
        let result = self
            .apply_observed_inner(principal, id, writer, request_id, mutations, schema)
            .await;
        observation.finish(&result);
        result
    }
    pub async fn read(&self, principal: &Principal, id: &IndexId) -> Result<ReadResult> {
        let observation = self.metrics.start(Operation::Read);
        let result = self.read_observed_inner(principal, id).await;
        observation.finish(&result);
        result
    }
    pub async fn search(
        &self,
        principal: &Principal,
        id: &IndexId,
        vector: &[f32],
        top_k: usize,
        filter: Option<&Filter>,
    ) -> Result<SearchResult> {
        let observation = self.metrics.start(Operation::Search);
        let result = self
            .search_observed_inner(principal, id, vector, top_k, filter)
            .await;
        observation.finish(&result);
        result
    }
    /// Metadata projection and distances come from the same pinned committed snapshot.
    pub async fn search_documents(
        &self,
        principal: &Principal,
        id: &IndexId,
        vector: &[f32],
        top_k: usize,
        filter: Option<&Filter>,
    ) -> Result<(SearchResult, BTreeMap<String, VersionedDocument>)> {
        let (result, documents) = self
            .search_ranked_documents(principal, id, vector, top_k, filter, None)
            .await?;
        Ok((result, Arc::unwrap_or_clone(documents)))
    }

    pub(crate) async fn query_vector_documents(
        &self,
        principal: &Principal,
        id: &IndexId,
        vector: &[f32],
        top_k: usize,
        filter: Option<&Filter>,
        stage: &mut VectorReadStage,
    ) -> Result<(SearchResult, Arc<BTreeMap<String, VersionedDocument>>)> {
        self.search_ranked_documents(
            principal,
            id,
            vector,
            top_k,
            filter,
            Some((
                self.centroid_probes.min(self.scaled_centroid_probe_cap),
                stage,
            )),
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn query_vector_documents_deferred(
        &self,
        principal: &Principal,
        id: &IndexId,
        vector: &[f32],
        top_k: usize,
        filter: Option<&Filter>,
        deadline: Option<tokio::time::Instant>,
        stage: &mut VectorReadStage,
    ) -> Result<EngineVectorOutcome> {
        let observation = self.metrics.start(Operation::Search);
        let result = self
            .search_documents_deferred_inner(
                principal,
                id,
                vector,
                top_k,
                filter,
                (
                    self.centroid_probes.min(self.scaled_centroid_probe_cap),
                    stage,
                ),
                deadline,
            )
            .await;
        observation.finish(&result);
        result
    }

    async fn search_ranked_documents(
        &self,
        principal: &Principal,
        id: &IndexId,
        vector: &[f32],
        top_k: usize,
        filter: Option<&Filter>,
        api: Option<(usize, &mut VectorReadStage)>,
    ) -> Result<(SearchResult, Arc<BTreeMap<String, VersionedDocument>>)> {
        let observation = self.metrics.start(Operation::Search);
        let result = self
            .search_documents_inner(principal, id, vector, top_k, filter, api)
            .await;
        observation.finish(&result);
        result
    }

    pub async fn checkpoint(
        &self,
        principal: &Principal,
        id: &IndexId,
        writer: &WriterToken,
        expected_generation: u64,
    ) -> Result<ManifestRef> {
        let observation = self.metrics.start(Operation::Checkpoint);
        let result = self
            .checkpoint_observed_inner(principal, id, writer, expected_generation)
            .await;
        observation.finish(&result);
        result
    }
    pub(super) fn admit(&self) -> Result<tokio::sync::SemaphorePermit<'_>> {
        let permit = self
            .operations
            .try_acquire()
            .map_err(|_| Error::Capacity("concurrent operations".into()))?;
        self.queue_delay_ewma.record_wait(Duration::ZERO);
        Ok(permit)
    }

    pub(crate) fn blob_store(&self) -> &dyn crate::storage::BlobStore {
        self.blobs.as_ref()
    }

    pub(crate) async fn lookup_request_committed(
        &self,
        id: &IndexId,
        request_id: &str,
        digest: &str,
    ) -> Result<bool> {
        Ok(self
            .metadata
            .lookup_request(id, request_id, digest)
            .await?
            .is_some())
    }

    pub(crate) async fn lookup_request_before_append(
        &self,
        id: &IndexId,
        request_id: &str,
        digest: &str,
    ) -> Result<bool> {
        Ok(self
            .metadata
            .lookup_before_append(id, request_id, digest)
            .await?
            .is_some())
    }

    pub(crate) fn record_permit_wait(&self, wait: Duration) {
        self.queue_delay_ewma.record_wait(wait);
        if !wait.is_zero() {
            self.metrics.observe_sharded_admission_wait(wait);
            let wait_us = u64::try_from(wait.as_micros()).unwrap_or(u64::MAX);
            crate::api::record_active_request_cpu_wait_us(wait_us);
        }
    }

    pub(crate) fn shard_hint_upgrade_token(
        &self,
        tenant: &str,
        shards: &[IndexId],
    ) -> s3v_query::snapshot::ShardHintUpgradeToken {
        self.checkpoint_cache
            .as_ref()
            .map_or_else(Default::default, |cache| {
                cache.shard_hint_upgrade_token(tenant, shards)
            })
    }

    pub(crate) fn shard_hint_upgraded_since(
        &self,
        tenant: &str,
        shards: &[IndexId],
        last: s3v_query::snapshot::ShardHintUpgradeToken,
    ) -> bool {
        self.checkpoint_cache
            .as_ref()
            .is_some_and(|cache| cache.shard_hint_upgraded_since(tenant, shards, last))
    }

    #[cfg(test)]
    pub(crate) fn evict_centroid_directories_for_test(&self, id: &IndexId) -> usize {
        self.checkpoint_cache
            .as_ref()
            .map_or(0, |cache| cache.evict_centroid_directories_for_test(id))
    }

    #[cfg(test)]
    pub(crate) fn override_shard_filter_summary_for_test(
        &self,
        index: &IndexId,
        snapshot: &crate::model::Snapshot,
        page_filter: Option<s3v_format::checkpoint::PageFilter>,
        merged_hints: Option<s3v_index::centroid_blocks::ClusterFilterHints>,
        bump_upgrade_revision: bool,
    ) {
        if let Some(cache) = self.checkpoint_cache.as_ref() {
            cache.override_shard_filter_summary_for_test(
                index,
                snapshot,
                page_filter,
                merged_hints,
                bump_upgrade_revision,
            );
        }
    }

    /// Lock-free snapshot of current semaphore, queue-delay EWMA, non-evictable memory,
    /// and cold-hydration headroom.
    pub(crate) fn wave_pressure(&self) -> crate::api::wave_policy::WavePressure {
        let (pool_used_bytes, pool_limit_bytes) = self.snapshot_cache_non_evictable_pool_usage();
        let workspace_limit_bytes = self.compact_workspace_budget.capacity_bytes();
        let workspace_headroom_bytes =
            workspace_limit_bytes.saturating_sub(self.compact_workspace_budget.reserved_bytes());
        let hydration = self.snapshot_cache_cold_hydration_pressure();
        crate::api::wave_policy::WavePressure {
            operation_headroom: self.operations.available_permits(),
            max_operations: self.max_operations,
            cpu_headroom: self.cpu.available_permits(),
            cpu_tasks: self.cpu_tasks,
            pool_used_bytes,
            pool_limit_bytes,
            workspace_headroom_bytes,
            workspace_limit_bytes,
            hydration,
            queue_delay: self.queue_delay_ewma.current(),
        }
    }
}

pub fn hex_digest(bytes: &[u8]) -> String {
    s3v_format::encode_hex_lower(&Sha256::digest(bytes))
}

#[cfg(test)]
mod wal_fetch_width_tests;

#[cfg(test)]
mod checkpoint_worker_tests;

#[cfg(test)]
mod isolation_and_prewarm_tests;

#[cfg(test)]
mod columnar_rerank_tests {
    use super::*;
    use crate::metadata::memory::MemoryMetadata;
    use crate::storage::ObjectStoreBlob;
    use object_store::memory::InMemory;

    #[test]
    fn parse_and_centroid_build_propagate_columnar_rerank() {
        for (raw, expected) in [
            ("none", None),
            ("f32", Some(s3v_format::VectorStoragePrecision::F32)),
            ("F16", Some(s3v_format::VectorStoragePrecision::F16)),
        ] {
            assert_eq!(Engine::parse_columnar_rerank(raw).unwrap(), expected);
        }
        for invalid in ["", "f64", "bf16"] {
            assert!(matches!(
                Engine::parse_columnar_rerank(invalid),
                Err(Error::Invalid(_))
            ));
        }

        let engine = Engine::new(
            Arc::new(MemoryMetadata::default()),
            Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new()))),
        )
        .with_hierarchical_ivf(Default::default())
        .unwrap()
        .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16));

        let build = engine.centroid_build();
        assert_eq!(
            build.hierarchical_ivf.unwrap().columnar_rerank,
            Some(s3v_format::VectorStoragePrecision::F16)
        );
    }
}

#[cfg(test)]
mod dirty_compaction_tests {
    use super::*;
    use crate::metadata::memory::MemoryMetadata;
    use crate::storage::ObjectStoreBlob;
    use object_store::memory::InMemory;

    fn test_engine() -> Engine {
        Engine::new(
            Arc::new(MemoryMetadata::default()),
            Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new()))),
        )
    }

    fn shard_id(tenant: &str, index: &str) -> IndexId {
        IndexId {
            tenant: tenant.into(),
            index: index.into(),
        }
    }

    #[tokio::test]
    async fn dirty_compaction_queue_thresholds_urgency_age_and_bounds() {
        tokio::time::pause();
        let delegated = shard_id("t1", "delegated");
        let engine = test_engine().with_delegated_maintenance([delegated.clone()].into());
        engine.set_dirty_compaction_min_batches(4);

        // Delegated shards are ignored.
        engine.record_dirty_compaction_shard(&delegated, true);
        assert!(
            engine
                .take_ready_dirty_compaction_shards(16, 4, Duration::from_secs(30), |_| true)
                .is_empty()
        );

        // Below threshold before flush_age: not ready.
        let low = shard_id("t1", "low");
        for _ in 0..3 {
            engine.record_dirty_compaction_shard(&low, false);
        }
        assert!(
            engine
                .take_ready_dirty_compaction_shards(16, 4, Duration::from_secs(30), |_| true)
                .is_empty()
        );

        // Reaching min_batches makes shard immediately ready (non-urgent).
        let hot = shard_id("t1", "hot");
        for _ in 0..4 {
            engine.record_dirty_compaction_shard(&hot, false);
        }
        // Urgent makes shard ready even with 1 write.
        let urgent = shard_id("t2", "urgent");
        engine.record_dirty_compaction_shard(&urgent, true);

        // Tenant filter skips t2 while preserving it in queue.
        let t1_only =
            engine
                .take_ready_dirty_compaction_shards(16, 4, Duration::from_secs(30), |t| t == "t1");
        assert_eq!(
            t1_only,
            vec![ReadyDirtyShard {
                id: hot.clone(),
                force_flush: false,
                retries: 0,
            }]
        );

        // t2 urgent is still queued and popped next.
        let t2_ready =
            engine.take_ready_dirty_compaction_shards(16, 4, Duration::from_secs(30), |_| true);
        assert_eq!(
            t2_ready,
            vec![ReadyDirtyShard {
                id: urgent.clone(),
                force_flush: true,
                retries: 0,
            }]
        );

        // Concurrent write recorded after pop creates a fresh entry (no lost wakeup).
        engine.record_dirty_compaction_shard(&hot, true);
        let re_queued =
            engine.take_ready_dirty_compaction_shards(16, 4, Duration::from_secs(30), |_| true);
        assert_eq!(
            re_queued,
            vec![ReadyDirtyShard {
                id: hot.clone(),
                force_flush: true,
                retries: 0,
            }]
        );

        // Delayed requeue respects not_before, preserves retries, and stays ready on retry
        // even when min_batches > 1 and force_flush is false.
        engine.requeue_dirty_compaction_shard(&hot, false, Duration::from_secs(4), 2);
        assert!(
            engine
                .take_ready_dirty_compaction_shards(16, 4, Duration::from_secs(30), |_| true)
                .is_empty()
        );
        tokio::time::advance(Duration::from_secs(5)).await;
        let retried =
            engine.take_ready_dirty_compaction_shards(16, 4, Duration::from_secs(30), |_| true);
        assert_eq!(
            retried,
            vec![ReadyDirtyShard {
                id: hot,
                force_flush: false,
                retries: 2,
            }]
        );

        // Advancing time past flush_age makes low-rate dirty shard ready with force_flush=true.
        tokio::time::advance(Duration::from_secs(26)).await;
        let aged =
            engine.take_ready_dirty_compaction_shards(16, 4, Duration::from_secs(30), |_| true);
        assert_eq!(
            aged,
            vec![ReadyDirtyShard {
                id: low,
                force_flush: true,
                retries: 0,
            }]
        );

        // Bounded cap MAX_DIRTY_COMPACTION_SHARDS enforced.
        for i in 0..(MAX_DIRTY_COMPACTION_SHARDS + 64) {
            engine.record_dirty_compaction_shard(&shard_id("t1", &format!("cap-{i:05}")), true);
        }
        let queued = engine.dirty_compaction.state.lock().entries.len();
        assert_eq!(queued, MAX_DIRTY_COMPACTION_SHARDS);
    }

    #[tokio::test]
    async fn dirty_compaction_urgent_evicts_oldest_non_urgent_when_full() {
        tokio::time::pause();
        let engine = test_engine();
        engine.set_dirty_compaction_min_batches(4);

        for i in 0..MAX_DIRTY_COMPACTION_SHARDS {
            engine.record_dirty_compaction_shard(&shard_id("t1", &format!("nu-{i:05}")), false);
        }
        assert_eq!(
            engine.dirty_compaction.state.lock().entries.len(),
            MAX_DIRTY_COMPACTION_SHARDS
        );

        let dropped = shard_id("t1", "non-urgent-overflow");
        assert!(!engine.record_dirty_compaction_shard(&dropped, false));
        {
            let state = engine.dirty_compaction.state.lock();
            assert_eq!(state.entries.len(), MAX_DIRTY_COMPACTION_SHARDS);
            assert!(!state.entries.contains_key(&dropped));
            assert!(state.entries.contains_key(&shard_id("t1", "nu-00000")));
        }

        let urgent = shard_id("t1", "urgent-overflow");
        assert!(engine.record_dirty_compaction_shard(&urgent, true));
        {
            let state = engine.dirty_compaction.state.lock();
            assert_eq!(state.entries.len(), MAX_DIRTY_COMPACTION_SHARDS);
            assert!(!state.entries.contains_key(&shard_id("t1", "nu-00000")));
            assert!(state.entries.contains_key(&shard_id("t1", "nu-00001")));
            assert!(state.entries.get(&urgent).is_some_and(|e| e.urgent));
        }

        let urgent_requeue = shard_id("t1", "urgent-requeue");
        engine.requeue_dirty_compaction_shard(&urgent_requeue, true, Duration::ZERO, 1);
        {
            let state = engine.dirty_compaction.state.lock();
            assert_eq!(state.entries.len(), MAX_DIRTY_COMPACTION_SHARDS);
            assert!(!state.entries.contains_key(&shard_id("t1", "nu-00001")));
            assert!(state.entries.get(&urgent_requeue).is_some_and(|e| e.urgent));
        }
    }

    #[tokio::test]
    async fn dirty_compaction_queue_prioritizes_urgent_shards_before_non_urgent_fifo() {
        tokio::time::pause();
        let engine = test_engine();
        engine.set_dirty_compaction_min_batches(1);

        let n1 = shard_id("t1", "normal-1");
        let n2 = shard_id("t1", "normal-2");
        let u1 = shard_id("t1", "urgent-1");
        let u2 = shard_id("t1", "urgent-2");
        engine.record_dirty_compaction_shard(&n1, false);
        engine.record_dirty_compaction_shard(&n2, false);
        engine.record_dirty_compaction_shard(&u1, true);
        engine.record_dirty_compaction_shard(&u2, true);

        let first =
            engine.take_ready_dirty_compaction_shards(2, 1, Duration::from_secs(30), |_| true);
        assert_eq!(
            first,
            vec![
                ReadyDirtyShard {
                    id: u1,
                    force_flush: true,
                    retries: 0,
                },
                ReadyDirtyShard {
                    id: u2,
                    force_flush: true,
                    retries: 0,
                },
            ]
        );
        let second =
            engine.take_ready_dirty_compaction_shards(2, 1, Duration::from_secs(30), |_| true);
        assert_eq!(
            second,
            vec![
                ReadyDirtyShard {
                    id: n1,
                    force_flush: false,
                    retries: 0,
                },
                ReadyDirtyShard {
                    id: n2,
                    force_flush: false,
                    retries: 0,
                },
            ]
        );
    }

    #[tokio::test]
    async fn dirty_compaction_cost_score_prefers_delete_heavy_and_preserves_fifo_ties() {
        tokio::time::pause();
        let engine = test_engine();
        engine.set_dirty_compaction_min_batches(4);

        let trickle = shard_id("t1", "trickle-older");
        let tie_a = shard_id("t1", "tie-a");
        let tie_b = shard_id("t1", "tie-b");
        let delete_heavy = shard_id("t1", "delete-heavy");

        // Trickle shard arrives earlier (4 write batches) and ages 10s (score = 4*10 + 10 = 50).
        for batch in 0..4 {
            assert_eq!(
                engine.record_dirty_compaction_shard_work(&trickle, false, 1, 0),
                batch == 3
            );
        }
        tokio::time::advance(Duration::from_secs(10)).await;

        // Equal-debt fresh shards (score = 4*10 = 40 each) must preserve FIFO tie-break.
        for batch in 0..4 {
            assert_eq!(
                engine.record_dirty_compaction_shard_work(&tie_a, false, 1, 0),
                batch == 3
            );
        }
        for batch in 0..4 {
            assert_eq!(
                engine.record_dirty_compaction_shard_work(&tie_b, false, 1, 0),
                batch == 3
            );
        }

        // Delete-only shard reaches readiness after 4 batches and scores higher (4*20 = 80).
        for batch in 0..4 {
            assert_eq!(
                engine.record_dirty_compaction_shard_work(&delete_heavy, false, 0, 1),
                batch == 3
            );
        }

        let first =
            engine.take_ready_dirty_compaction_shards(1, 4, Duration::from_secs(300), |_| true);
        assert_eq!(
            first,
            vec![ReadyDirtyShard {
                id: delete_heavy,
                force_flush: false,
                retries: 0,
            }]
        );

        let second =
            engine.take_ready_dirty_compaction_shards(1, 4, Duration::from_secs(300), |_| true);
        assert_eq!(
            second,
            vec![ReadyDirtyShard {
                id: trickle,
                force_flush: false,
                retries: 0,
            }]
        );

        let ties =
            engine.take_ready_dirty_compaction_shards(2, 4, Duration::from_secs(300), |_| true);
        assert_eq!(
            ties,
            vec![
                ReadyDirtyShard {
                    id: tie_a,
                    force_flush: false,
                    retries: 0,
                },
                ReadyDirtyShard {
                    id: tie_b,
                    force_flush: false,
                    retries: 0,
                },
            ]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn dirty_compaction_readiness_counts_batches_not_mutations() {
        let engine = test_engine();
        engine.set_dirty_compaction_min_batches(4);

        let bulk = shard_id("t1", "single-bulk-batch");
        let bulk_aged = shard_id("t1", "single-bulk-batch-aged");

        // A single 100-mutation batch counts as 1 batch (< min_batches=4), so it neither
        // notifies nor becomes selectable before flush_age.
        assert!(!engine.record_dirty_compaction_shard_work(&bulk, false, 100, 0));
        assert!(!engine.record_dirty_compaction_shard_work(&bulk_aged, false, 100, 0));
        assert!(
            engine
                .take_ready_dirty_compaction_shards(16, 4, Duration::from_secs(30), |_| true)
                .is_empty()
        );

        // Two more batches on `bulk` still remain below min_batches=4.
        assert!(!engine.record_dirty_compaction_shard_work(&bulk, false, 1, 0));
        assert!(!engine.record_dirty_compaction_shard_work(&bulk, false, 0, 1));
        assert!(
            engine
                .take_ready_dirty_compaction_shards(16, 4, Duration::from_secs(30), |_| true)
                .is_empty()
        );

        // Reaching the 4th batch notifies and selects `bulk` without force_flush.
        assert!(engine.record_dirty_compaction_shard_work(&bulk, false, 1, 0));
        let ready =
            engine.take_ready_dirty_compaction_shards(16, 4, Duration::from_secs(30), |_| true);
        assert_eq!(
            ready,
            vec![ReadyDirtyShard {
                id: bulk,
                force_flush: false,
                retries: 0,
            }]
        );

        // `bulk_aged` still has only 1 batch, so it becomes ready only once flush_age passes.
        tokio::time::advance(Duration::from_secs(30)).await;
        let aged =
            engine.take_ready_dirty_compaction_shards(16, 4, Duration::from_secs(30), |_| true);
        assert_eq!(
            aged,
            vec![ReadyDirtyShard {
                id: bulk_aged,
                force_flush: true,
                retries: 0,
            }]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn dirty_compaction_reserves_slot_for_oldest_overdue_shard_under_delete_flood() {
        let engine = test_engine();
        engine.set_dirty_compaction_min_batches(1);

        let overdue_oldest = shard_id("t1", "overdue-oldest");
        let overdue_second = shard_id("t1", "overdue-second");
        let flood_1 = shard_id("t1", "delete-flood-1");
        let flood_2 = shard_id("t1", "delete-flood-2");

        // Record two low-write shards separated by 10s, then age both past flush_age (300s)
        // and past the 3,600s score age cap (score = 1*10 + 3,600 = 3,610 each).
        assert!(engine.record_dirty_compaction_shard_work(&overdue_oldest, false, 1, 0));
        tokio::time::advance(Duration::from_secs(10)).await;
        assert!(engine.record_dirty_compaction_shard_work(&overdue_second, false, 1, 0));
        tokio::time::advance(Duration::from_secs(7_190)).await;

        // Fresh 200-delete shards score 200*20 = 4,000, exceeding the capped age score (3,610).
        assert!(engine.record_dirty_compaction_shard_work(&flood_1, false, 0, 200));
        assert!(engine.record_dirty_compaction_shard_work(&flood_2, false, 0, 200));

        // With 2 normal slots, the oldest overdue shard claims the reserved slot and the
        // remaining slot goes to the highest-scoring fresh delete flood (FIFO tie-break).
        let first =
            engine.take_ready_dirty_compaction_shards(2, 1, Duration::from_secs(300), |_| true);
        assert_eq!(
            first,
            vec![
                ReadyDirtyShard {
                    id: overdue_oldest,
                    force_flush: true,
                    retries: 0,
                },
                ReadyDirtyShard {
                    id: flood_1,
                    force_flush: false,
                    retries: 0,
                },
            ]
        );

        // Even with only 1 normal slot, the remaining overdue shard still wins over flood_2.
        let second =
            engine.take_ready_dirty_compaction_shards(1, 1, Duration::from_secs(300), |_| true);
        assert_eq!(
            second,
            vec![ReadyDirtyShard {
                id: overdue_second,
                force_flush: true,
                retries: 0,
            }]
        );

        let third =
            engine.take_ready_dirty_compaction_shards(1, 1, Duration::from_secs(300), |_| true);
        assert_eq!(
            third,
            vec![ReadyDirtyShard {
                id: flood_2,
                force_flush: false,
                retries: 0,
            }]
        );
    }

    #[test]
    fn engine_cpu_soft_parallelism_clamps_and_persists_across_shared_cpu() {
        let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
        let blobs = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let engine = Engine::with_limits_and_metrics(
            metadata,
            blobs,
            EngineLimits {
                operations: 16,
                cpu_tasks: 16,
                background_operations: 2,
            },
            Arc::new(Metrics::default()),
        )
        .unwrap()
        .with_cpu_soft_parallelism(8);
        assert_eq!(
            s3v_query::snapshot::lookup_cpu_fairness(engine.cpu_owner())
                .unwrap()
                .soft_parallelism(),
            8
        );
        // Clamp below 1 and above cpu_tasks.
        let engine = engine.with_cpu_soft_parallelism(0);
        assert_eq!(
            s3v_query::snapshot::lookup_cpu_fairness(engine.cpu_owner())
                .unwrap()
                .soft_parallelism(),
            1
        );
        let engine = engine.with_cpu_soft_parallelism(64);
        assert_eq!(
            s3v_query::snapshot::lookup_cpu_fairness(engine.cpu_owner())
                .unwrap()
                .soft_parallelism(),
            16
        );
        // Explicit cap persists when attaching a fresh shared CPU semaphore.
        let shared = Arc::new(Semaphore::new(16));
        let engine = engine
            .with_cpu_soft_parallelism(6)
            .with_shared_cpu(shared.clone());
        assert_eq!(
            s3v_query::snapshot::lookup_cpu_fairness(&shared)
                .unwrap()
                .soft_parallelism(),
            6
        );
        // Explicit cap also overrides an already-registered shared CPU semaphore in both orders.
        let pre_registered = Arc::new(Semaphore::new(16));
        let _existing_reg = s3v_query::snapshot::register_cpu_fairness(&pre_registered, 16, 16);
        let engine_override_before = Engine::with_limits_and_metrics(
            Arc::new(crate::metadata::memory::MemoryMetadata::default()),
            Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
                object_store::memory::InMemory::new(),
            ))),
            EngineLimits {
                operations: 16,
                cpu_tasks: 16,
                background_operations: 2,
            },
            Arc::new(Metrics::default()),
        )
        .unwrap()
        .with_cpu_soft_parallelism(7)
        .with_shared_cpu(pre_registered.clone());
        assert_eq!(
            s3v_query::snapshot::lookup_cpu_fairness(&pre_registered)
                .unwrap()
                .soft_parallelism(),
            7
        );
        let engine_override_after = engine_override_before
            .with_shared_cpu(pre_registered.clone())
            .with_cpu_soft_parallelism(5);
        assert_eq!(
            s3v_query::snapshot::lookup_cpu_fairness(&pre_registered)
                .unwrap()
                .soft_parallelism(),
            5
        );
        drop(engine_override_after);
        drop(engine);
    }
}
