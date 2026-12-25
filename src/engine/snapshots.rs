#[cfg(feature = "lexical-search")]
use super::TextSearchResult;
#[cfg(feature = "lexical-search")]
use super::text_cache::{BaseTextIndexCacheKey, TextIndexCache};
#[cfg(feature = "lexical-search")]
use super::text_search;
use super::{
    Engine, FilteredQueryRoute, FlatCutTrainingOptions, Principal, ReadConsistency, ReadResult,
    checkpoint, prewarm::PrewarmTracker, validate_read_consistency,
};
#[cfg(feature = "lexical-search")]
use crate::query::Filter;
#[cfg(feature = "lexical-search")]
use crate::text;
use crate::{
    Error, Result,
    model::{IndexId, IndexSchema, ManifestRef, Snapshot},
    query,
    storage::BlobStore,
};
use std::{
    collections::{HashMap, HashSet},
    sync::{
        Arc, Weak,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};
#[cfg(feature = "lexical-search")]
use tokio::sync::Semaphore;
use tokio::sync::{OnceCell, watch};

#[derive(Clone, Debug)]
pub(crate) struct CachedSnapshot(pub(crate) Arc<Snapshot>);

impl CachedSnapshot {
    pub(crate) fn new(snapshot: Snapshot) -> Self {
        Self(Arc::new(snapshot))
    }

    pub(crate) fn into_snapshot(self) -> Snapshot {
        Arc::unwrap_or_clone(self.0)
    }
}

impl std::ops::Deref for CachedSnapshot {
    type Target = Snapshot;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for CachedSnapshot {
    fn deref_mut(&mut self) -> &mut Self::Target {
        Arc::make_mut(&mut self.0)
    }
}

#[inline]
fn eventual_snapshot_cut_identity(snapshot: &Snapshot) -> (Option<u64>, u64, bool) {
    match snapshot.manifest.as_ref() {
        Some(manifest) => {
            let watermark = manifest.indexed_through;
            let has_newer_wal = snapshot.cursor > watermark
                || snapshot
                    .wal
                    .iter()
                    .any(|entry| entry.token.last_sequence > watermark);
            (Some(manifest.generation), snapshot.cursor, has_newer_wal)
        }
        None => (None, snapshot.cursor, true),
    }
}

pub(crate) struct EventualSnapshotCache {
    entries: lru::LruCache<IndexId, (std::time::Instant, CachedSnapshot)>,
    content_epoch: AtomicU64,
}

impl EventualSnapshotCache {
    pub(crate) fn with_capacity(cap: usize) -> Self {
        let clamped = cap.clamp(
            super::MIN_EVENTUAL_SNAPSHOT_CACHE_ENTRIES,
            super::MAX_EVENTUAL_SNAPSHOT_CACHE_ENTRIES,
        );
        Self {
            entries: lru::LruCache::new(
                std::num::NonZeroUsize::new(clamped)
                    .expect("eventual snapshot cache cap is clamped to >= 1"),
            ),
            content_epoch: AtomicU64::new(0),
        }
    }

    pub(crate) fn new() -> Self {
        Self::with_capacity(super::EVENTUAL_SNAPSHOT_CACHE_ENTRIES)
    }

    #[inline]
    pub(crate) fn content_epoch(&self) -> u64 {
        self.content_epoch.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn bump_content_epoch(&self) {
        self.content_epoch.fetch_add(1, Ordering::Release);
    }

    fn push_and_maybe_bump(&mut self, id: IndexId, value: (std::time::Instant, CachedSnapshot)) {
        let new_cut = eventual_snapshot_cut_identity(&value.1.0);
        match self.entries.push(id.clone(), value) {
            Some((evicted_id, (_, old_snap))) => {
                // Bump on LRU eviction or whenever the cached cut identity changed;
                // confirming an identical unchanged cut leaves the epoch stable.
                if evicted_id != id || eventual_snapshot_cut_identity(&old_snap.0) != new_cut {
                    self.bump_content_epoch();
                }
            }
            None => {
                self.bump_content_epoch();
            }
        }
    }

    pub(crate) fn resize(&mut self, cap: usize) {
        let clamped = cap.clamp(
            super::MIN_EVENTUAL_SNAPSHOT_CACHE_ENTRIES,
            super::MAX_EVENTUAL_SNAPSHOT_CACHE_ENTRIES,
        );
        let evicted = self.entries.len() > clamped;
        self.entries.resize(
            std::num::NonZeroUsize::new(clamped)
                .expect("eventual snapshot cache cap is clamped to >= 1"),
        );
        if evicted {
            self.bump_content_epoch();
        }
    }

    pub(crate) fn cap(&self) -> usize {
        self.entries.cap().get()
    }

    pub(crate) fn get(&mut self, id: &IndexId) -> Option<&(std::time::Instant, CachedSnapshot)> {
        self.entries.get(id)
    }

    pub(crate) fn peek(&self, id: &IndexId) -> Option<&(std::time::Instant, CachedSnapshot)> {
        self.entries.peek(id)
    }

    #[cfg(test)]
    pub(crate) fn put(&mut self, id: IndexId, value: (std::time::Instant, CachedSnapshot)) {
        self.push_and_maybe_bump(id, value);
    }

    pub(crate) fn put_if_not_older(
        &mut self,
        id: IndexId,
        value: (std::time::Instant, CachedSnapshot),
    ) -> bool {
        if self
            .entries
            .peek(&id)
            .is_some_and(|(_, existing)| value.1.cursor < existing.cursor)
        {
            return false;
        }
        self.push_and_maybe_bump(id, value);
        true
    }

    pub(crate) fn pop(&mut self, id: &IndexId) -> Option<(std::time::Instant, CachedSnapshot)> {
        let removed = self.entries.pop(id);
        if removed.is_some() {
            self.bump_content_epoch();
        }
        removed
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.bump_content_epoch();
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn backdate_timestamps(&mut self, age: Duration) {
        for (_, (ts, _)) in self.entries.iter_mut() {
            *ts = ts.checked_sub(age).unwrap_or(*ts);
        }
        if !self.entries.is_empty() {
            self.bump_content_epoch();
        }
    }

    pub(crate) fn retain_evict_tenant(&mut self, tenant: &str) -> usize {
        let victims: Vec<IndexId> = self
            .entries
            .iter()
            .filter(|(id, _)| id.tenant == tenant)
            .map(|(id, _)| id.clone())
            .collect();
        let mut removed = 0;
        for id in victims {
            removed += usize::from(self.entries.pop(&id).is_some());
        }
        if removed > 0 {
            self.bump_content_epoch();
        }
        removed
    }
}

struct EventualBgRefreshGuard {
    inflight: Arc<parking_lot::Mutex<HashSet<IndexId>>>,
    id: IndexId,
}

impl Drop for EventualBgRefreshGuard {
    fn drop(&mut self) {
        let mut inflight = self.inflight.lock();
        inflight.remove(&self.id);
    }
}

#[derive(Default)]
struct EventualBgRefreshIoCounts {
    gets: AtomicU64,
    failed_gets: AtomicU64,
}

impl s3v_objstore::PhysicalIoObserver for EventualBgRefreshIoCounts {
    fn begin_get(&self, _key: &str) -> u8 {
        self.gets.fetch_add(1, Ordering::Relaxed);
        0
    }

    fn add_get_bytes(&self, _tag: u8, _bytes: u64) {}

    fn finish_get(&self, _tag: u8, succeeded: bool) {
        if !succeeded {
            self.failed_gets.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn record_disk_cache_hit(&self, _key: &str) {}
}

struct EventualBgRefreshIoFlush {
    counts: Arc<EventualBgRefreshIoCounts>,
    metrics: Arc<crate::metrics::Metrics>,
}

impl Drop for EventualBgRefreshIoFlush {
    fn drop(&mut self) {
        let gets = self.counts.gets.load(Ordering::Relaxed);
        let errors = self.counts.failed_gets.load(Ordering::Relaxed);
        self.metrics.observe_eventual_bg_refresh_gets(gets, errors);
    }
}

/// Computes a deterministic per-shard background refresh threshold in
/// `[max_age * 40 / 100, max_age * 80 / 100]` using FNV-1a 64-bit over
/// `(tenant, 0xff, index)` so shards stagger their refreshes instead of
/// expiring in lockstep.
fn eventual_bg_refresh_threshold(id: &IndexId, max_age: Duration) -> Duration {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in id.tenant.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash ^= 0xff;
    hash = hash.wrapping_mul(0x0100_0000_01b3);
    for byte in id.index.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    let bps = 4_000u128 + u128::from(hash % 4_001);
    let nanos = max_age.as_nanos().saturating_mul(bps) / 10_000;
    let secs = (nanos / 1_000_000_000) as u64;
    let subsec_nanos = (nanos % 1_000_000_000) as u32;
    Duration::new(secs, subsec_nanos)
}

pub(super) type EventualSnapshotFlights =
    parking_lot::Mutex<HashMap<IndexId, Weak<OnceCell<(std::time::Instant, CachedSnapshot)>>>>;

struct PendingWave<T> {
    start_tx: watch::Sender<bool>,
    start_rx: watch::Receiver<bool>,
    waiters: AtomicUsize,
    released: AtomicBool,
    cell: OnceCell<std::result::Result<Arc<T>, Arc<Error>>>,
}

fn clone_coalesced_error(error: &Error) -> Error {
    match error {
        Error::Invalid(message) => Error::Invalid(message.clone()),
        Error::NotFound => Error::NotFound,
        Error::AlreadyExists => Error::AlreadyExists,
        Error::Unauthorized => Error::Unauthorized,
        Error::Unsupported(message) => Error::Unsupported(message),
        Error::Fenced => Error::Fenced,
        Error::IdempotencyConflict => Error::IdempotencyConflict,
        Error::GenerationConflict => Error::GenerationConflict,
        Error::LeaseExpired => Error::LeaseExpired,
        Error::QuotaExceeded(message) => Error::QuotaExceeded(message),
        Error::PolicyDenied => Error::PolicyDenied,
        Error::RecoveryProtected => Error::RecoveryProtected,
        Error::Capacity(message) => Error::Capacity(message.clone()),
        Error::Corrupt(message) => Error::Corrupt(message.clone()),
        Error::Dependency(message) => Error::Dependency(message.clone()),
        #[cfg(feature = "lexical-search")]
        Error::TextIndex { source } => {
            Error::Dependency(format!("text index dependency failed: {source}"))
        }
        Error::ObjectStorage { category, source } => {
            Error::Dependency(format!("object storage {category}: {source}"))
        }
        Error::UnknownOutcome => Error::UnknownOutcome,
        Error::Json(error) => Error::Corrupt(error.to_string()),
    }
}

impl<T> PendingWave<T> {
    fn new() -> Self {
        let (start_tx, start_rx) = watch::channel(false);
        Self {
            start_tx,
            start_rx,
            waiters: AtomicUsize::new(0),
            released: AtomicBool::new(false),
            cell: OnceCell::new(),
        }
    }
}

struct CoalesceState<T> {
    active: bool,
    active_wave: Option<Arc<PendingWave<T>>>,
    pending: Option<Arc<PendingWave<T>>>,
}

impl<T> Default for CoalesceState<T> {
    fn default() -> Self {
        Self {
            active: false,
            active_wave: None,
            pending: None,
        }
    }
}

/// Strictly linearizable, cancellation-safe per-key flight coalescer.
///
/// A request arriving at `t_call` never joins an upstream `fetch()` that started
/// before `t_call`: if a flight is currently active, the caller waits in the
/// next pending wave and runs (or shares) a fresh `fetch()` started only after
/// the active wave completes or is cancelled.
pub(crate) struct LinearizableKeyCoalescer<K, T> {
    flights: Arc<parking_lot::Mutex<HashMap<K, CoalesceState<T>>>>,
}

pub(super) type LinearizableCoalescer<T> = LinearizableKeyCoalescer<IndexId, T>;

impl<K, T> Default for LinearizableKeyCoalescer<K, T> {
    fn default() -> Self {
        Self {
            flights: Arc::new(parking_lot::Mutex::new(HashMap::new())),
        }
    }
}

struct ActiveGuard<K: Eq + std::hash::Hash + Clone, T> {
    id: K,
    flights: Arc<parking_lot::Mutex<HashMap<K, CoalesceState<T>>>>,
}

impl<K: Eq + std::hash::Hash + Clone, T> Drop for ActiveGuard<K, T> {
    fn drop(&mut self) {
        let mut flights = self.flights.lock();
        advance_or_clear_locked(&mut flights, &self.id);
    }
}

struct WaiterGuard<K: Eq + std::hash::Hash + Clone, T> {
    id: K,
    wave: Arc<PendingWave<T>>,
    flights: Arc<parking_lot::Mutex<HashMap<K, CoalesceState<T>>>>,
}

impl<K: Eq + std::hash::Hash + Clone, T> Drop for WaiterGuard<K, T> {
    fn drop(&mut self) {
        if self.wave.released.load(Ordering::Acquire) {
            return;
        }
        let mut flights = self.flights.lock();
        let remaining = self.wave.waiters.fetch_sub(1, Ordering::AcqRel) - 1;
        let is_active_wave = flights
            .get(&self.id)
            .and_then(|s| s.active_wave.as_ref())
            .is_some_and(|w| Arc::ptr_eq(w, &self.wave));
        if is_active_wave {
            if self.wave.cell.get().is_some() || remaining == 0 {
                self.wave.released.store(true, Ordering::Release);
                advance_or_clear_locked(&mut flights, &self.id);
            }
        } else if remaining == 0
            && let Some(state) = flights.get_mut(&self.id)
            && state
                .pending
                .as_ref()
                .is_some_and(|w| Arc::ptr_eq(w, &self.wave))
        {
            state.pending = None;
        }
    }
}

enum FlightEntry<K: Eq + std::hash::Hash + Clone, T> {
    Leader(ActiveGuard<K, T>),
    Waiter {
        wave: Arc<PendingWave<T>>,
        rx: watch::Receiver<bool>,
        _guard: WaiterGuard<K, T>,
    },
}

fn advance_or_clear_locked<K: Eq + std::hash::Hash, T>(
    flights: &mut HashMap<K, CoalesceState<T>>,
    id: &K,
) {
    let Some(state) = flights.get_mut(id) else {
        return;
    };
    if let Some(next) = state.pending.take()
        && next.waiters.load(Ordering::Acquire) > 0
    {
        state.active = true;
        state.active_wave = Some(Arc::clone(&next));
        let _ = next.start_tx.send(true);
    } else {
        flights.remove(id);
    }
}

impl<K: Eq + std::hash::Hash + Clone, T: Clone + Send + Sync + 'static>
    LinearizableKeyCoalescer<K, T>
{
    pub(crate) async fn coalesce<F, Fut>(&self, id: &K, mut fetch: F) -> Result<T>
    where
        F: FnMut() -> Fut,
        Fut: std::future::Future<Output = Result<T>>,
    {
        let entry = {
            let mut flights = self.flights.lock();
            let state = flights.entry(id.clone()).or_default();
            if !state.active {
                state.active = true;
                state.active_wave = None;
                FlightEntry::Leader(ActiveGuard {
                    id: id.clone(),
                    flights: Arc::clone(&self.flights),
                })
            } else {
                let wave = state
                    .pending
                    .get_or_insert_with(|| Arc::new(PendingWave::new()))
                    .clone();
                wave.waiters.fetch_add(1, Ordering::AcqRel);
                let rx = wave.start_rx.clone();
                FlightEntry::Waiter {
                    _guard: WaiterGuard {
                        id: id.clone(),
                        wave: Arc::clone(&wave),
                        flights: Arc::clone(&self.flights),
                    },
                    wave,
                    rx,
                }
            }
        };

        match entry {
            FlightEntry::Leader(_guard) => fetch().await,
            FlightEntry::Waiter {
                wave,
                mut rx,
                _guard,
            } => {
                let _ = rx.wait_for(|&started| started).await;
                let outcome = wave
                    .cell
                    .get_or_init(|| async { fetch().await.map(Arc::new).map_err(Arc::new) })
                    .await;
                match outcome {
                    Ok(value) => Ok(T::clone(value)),
                    Err(err) => Err(clone_coalesced_error(err)),
                }
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn pending_waiters(&self, id: &K) -> usize {
        self.flights
            .lock()
            .get(id)
            .and_then(|s| s.pending.as_ref())
            .map_or(0, |w| w.waiters.load(Ordering::Acquire))
    }

    #[cfg(test)]
    pub(super) fn is_active(&self, id: &K) -> bool {
        self.flights.lock().contains_key(id)
    }
}

impl Engine {
    /// Reuse verified checkpoint records across vector reads for this engine.
    /// Use only with storage configurations that allow reads of cached plaintext.
    pub fn with_checkpoint_cache(self, bytes: usize) -> Self {
        self.with_checkpoint_cache_policy(bytes, false)
    }

    pub(crate) fn candidate_decode_limit_for_cpu(cpu_tasks: usize) -> usize {
        (cpu_tasks / 2).clamp(1, 16)
    }

    pub fn with_checkpoint_cache_policy(mut self, bytes: usize, reuse_replay: bool) -> Self {
        if bytes != 0 {
            let mut cache = query::snapshot::SnapshotCache::new_with_replay_cache(
                bytes,
                self.metrics.clone(),
                reuse_replay,
            )
            .with_candidate_decode_limit(Self::candidate_decode_limit_for_cpu(self.cpu_tasks));
            self.propagate_shared_decoded_value_budget(&mut cache);
            self.propagate_centroid_page_scratch_budget(&mut cache);
            if let Some(per_tenant) = self.per_tenant_cache_budget {
                cache.set_per_tenant_budget(per_tenant);
            }
            self.metrics
                .set_snapshot_cache_reporter(Some(cache.stats_reporter()));
            self.checkpoint_cache = Some(cache);
            self.ram_cache_enabled = true;
            #[cfg(feature = "lexical-search")]
            {
                let text_budget = (bytes / 4).clamp(32 * 1024 * 1024, 1024 * 1024 * 1024);
                self.text_index_cache.set_max_bytes(text_budget);
                self.base_text_index_cache.set_max_bytes(text_budget);
                self.lexical_delta_overlay_cache
                    .set_max_bytes((text_budget / 2).min(64 * 1024 * 1024));
            }
        } else {
            self.prewarm_tracker.invalidate_all();
            self.metrics.set_snapshot_cache_reporter(None);
            self.checkpoint_cache = None;
            self.eventual_snapshot_cache.write().clear();
            self.ram_cache_enabled = false;
            #[cfg(feature = "lexical-search")]
            {
                self.text_index_cache.clear();
                self.base_text_index_cache.clear();
                self.lexical_delta_overlay_cache.clear();
            }
        }
        self
    }

    /// Enable or disable bounded background prewarming of centroid directories
    /// and lexical checkpoint packs after `checkpoint` commits a manifest.
    pub fn with_prewarm_on_publish(mut self, enabled: bool) -> Self {
        if !enabled {
            self.prewarm_tracker.invalidate_all();
        }
        self.prewarm_on_publish = enabled;
        self
    }

    pub fn with_per_tenant_cache_budget(mut self, bytes: usize) -> Self {
        self.per_tenant_cache_budget = Some(bytes);
        if let Some(cache) = &mut self.checkpoint_cache {
            cache.set_per_tenant_budget(bytes);
        }
        self
    }

    pub fn evict_tenant_cache(&self, tenant: &str) -> usize {
        // Lock order: eventual_snapshot_cache -> eventual_snapshot_flights -> eviction_epochs.
        let mut evicted = {
            let mut cache = self.eventual_snapshot_cache.write();
            let mut flights = self.eventual_snapshot_flights.lock();
            let removed = cache.retain_evict_tenant(tenant);
            cache.bump_content_epoch();
            self.eviction_epochs.bump_tenant(tenant);
            flights.retain(|id, _| id.tenant != tenant);
            removed
        };
        self.prewarm_tracker.invalidate_tenant(tenant);
        self.blobs.evict_tenant_cipher_cache(tenant);
        evicted += self
            .checkpoint_cache
            .as_ref()
            .map_or(0, |cache| cache.evict_tenant(tenant));
        if let Some(dir) = &self.lexical_cache_dir {
            crate::text::purge_tenant_lexical_cache(dir, tenant);
        }
        #[cfg(feature = "lexical-search")]
        {
            evicted
                + self.text_index_cache.evict_tenant(tenant)
                + self.base_text_index_cache.evict_tenant(tenant)
                + self.lexical_delta_overlay_cache.evict_tenant(tenant)
        }
        #[cfg(not(feature = "lexical-search"))]
        {
            evicted
        }
    }

    #[cfg(test)]
    pub(crate) fn tenant_eviction_epoch(&self, tenant: &str) -> u64 {
        self.eviction_epochs.epoch_of(tenant)
    }

    #[cfg(test)]
    pub(crate) fn has_cached_eventual_snapshot(&self, id: &IndexId) -> bool {
        self.eventual_snapshot_cache.read().peek(id).is_some()
    }

    #[cfg(test)]
    pub(crate) fn eventual_snapshot_flight_strong_count(&self, id: &IndexId) -> usize {
        self.eventual_snapshot_flights
            .lock()
            .get(id)
            .map_or(0, std::sync::Weak::strong_count)
    }

    #[cfg(test)]
    pub(crate) fn with_locked_eventual_snapshot_flights_for_test<R>(
        &self,
        f: impl FnOnce() -> R,
    ) -> R {
        let _guard = self.eventual_snapshot_flights.lock();
        f()
    }

    #[cfg(test)]
    pub(crate) fn is_eventual_snapshot_cache_write_locked_for_test(&self) -> bool {
        self.eventual_snapshot_cache.try_read().is_none()
    }

    #[cfg(test)]
    pub(crate) fn schedule_eventual_bg_refresh_with_epoch_for_test(
        &self,
        id: &IndexId,
        fill_epoch: (u64, u64),
    ) {
        self.maybe_schedule_eventual_bg_refresh(
            id,
            Duration::from_secs(25),
            Duration::from_secs(30),
            fill_epoch,
        );
    }

    pub fn evict_index_cache(&self, id: &IndexId) -> usize {
        self.eviction_epochs.bump_tenant(&id.tenant);
        self.evict_retired_physical_index_cache(id)
    }

    pub(crate) fn evict_retired_physical_index_cache(&self, id: &IndexId) -> usize {
        self.evict_retired_physical_index_caches_preserving(&[id], &[])
    }

    pub(crate) fn evict_retired_physical_index_caches_preserving(
        &self,
        retired: &[&IndexId],
        preserved: &[&IndexId],
    ) -> usize {
        if retired.is_empty() {
            return 0;
        }
        let retired_set: HashSet<&IndexId> = retired.iter().copied().collect();
        // Lock order: eventual_snapshot_cache -> eventual_snapshot_flights -> eviction_epochs.
        let mut evicted = {
            let mut cache = self.eventual_snapshot_cache.write();
            let mut flights = self.eventual_snapshot_flights.lock();
            let mut removed = 0;
            for &id in &retired_set {
                removed += usize::from(cache.pop(id).is_some());
                flights.remove(id);
            }
            cache.bump_content_epoch();
            self.eviction_epochs
                .bump_indexes_preserving(retired, preserved);
            removed
        };
        self.prewarm_tracker.invalidate_indexes(retired);
        evicted += self
            .checkpoint_cache
            .as_ref()
            .map_or(0, |cache| cache.evict_indexes(&retired_set));
        #[cfg(feature = "lexical-search")]
        {
            evicted += self.text_index_cache.evict_indexes(&retired_set)
                + self.base_text_index_cache.evict_indexes(&retired_set)
                + self.lexical_delta_overlay_cache.evict_indexes(&retired_set);
        }
        if self.lexical_cache_dir.is_some() {
            crate::text::schedule_lexical_cache_fence();
        }
        evicted
    }

    /// Replace the full-precision query scratch budget after enabling centroid reads.
    pub fn with_centroid_page_scratch_budget(mut self, bytes: usize) -> Result<Self> {
        if self.ann_query_workspace_is_shared() {
            return Err(Error::Invalid(
                "shared ANN query workspace budgets must replace compact workspace and centroid-page scratch owners together".into(),
            ));
        }
        let Some(cache) = self.checkpoint_cache.as_mut() else {
            return Ok(self);
        };
        cache.set_centroid_page_scratch_budget(bytes, self.metrics.clone())?;
        self.centroid_page_scratch_budget = Some(cache.centroid_page_scratch_budget().clone());
        Ok(self)
    }

    pub(super) fn propagate_centroid_page_scratch_budget(
        &self,
        cache: &mut query::snapshot::SnapshotCache,
    ) {
        if let Some(owner) = &self.centroid_page_scratch_budget {
            cache
                .set_centroid_page_scratch_owner(owner.clone())
                .expect("fresh checkpoint cache must accept the retained scratch owner");
        }
    }

    pub(crate) fn with_decoded_centroid_page_budget(mut self, bytes: usize) -> Result<Self> {
        if self.decoded_value_budget.is_some() {
            return Err(Error::Invalid(
                "shared decoded budgets must replace WAL and centroid-page owners together".into(),
            ));
        }
        if let Some(cache) = &mut self.checkpoint_cache {
            cache.set_decoded_centroid_page_budget(bytes, self.metrics.clone())?;
        }
        Ok(self)
    }

    #[cfg(test)]
    pub(crate) fn decoded_centroid_page_budget(
        &self,
    ) -> Option<&query::snapshot::SharedDecodedCentroidPageBudget> {
        self.checkpoint_cache
            .as_ref()
            .map(|cache| cache.decoded_centroid_page_budget())
    }

    #[cfg(test)]
    pub(crate) fn centroid_page_scratch_budget(
        &self,
    ) -> Option<&query::snapshot::SharedCentroidPageScratchBudget> {
        self.checkpoint_cache
            .as_ref()
            .map(|cache| cache.centroid_page_scratch_budget())
    }

    pub fn with_shared_checkpoint_loads(mut self, cache_pages: bool) -> Self {
        if let Some(cache) = &mut self.checkpoint_cache {
            cache.share_checkpoint_loads(cache_pages);
        }
        self
    }
    pub fn with_centroid_blocks(mut self, enabled: bool) -> Self {
        self.build_centroid_blocks = enabled;
        self
    }

    /// Enable the scaled full-precision recipe for vector-only checkpoint builds.
    pub fn with_scaled_flat_centroids(mut self, options: FlatCutTrainingOptions) -> Result<Self> {
        options.validate()?;
        self.vector_only_checkpoints = true;
        self.build_centroid_blocks = true;
        self.scaled_flat_centroids = Some(options);
        Ok(self)
    }

    /// Experimentally preserve scaled centroid assignments across small WAL tails.
    pub fn with_scaled_posting_reuse(mut self, enabled: bool) -> Self {
        self.scaled_posting_reuse = enabled;
        self
    }

    pub(crate) fn with_compact_candidates(
        mut self,
        encoding: Option<checkpoint::CompactEncoding>,
        rerank: Option<usize>,
        local_rerank: bool,
        candidate_bundle_profile: Option<checkpoint::BundleProfile>,
    ) -> Self {
        self.compact_encoding = encoding;
        self.centroid_local_rerank = local_rerank;
        self.candidate_bundle_profile = candidate_bundle_profile;
        self.compact_rerank = rerank;
        self
    }

    pub fn with_reusable_checkpoint_pages(mut self, enabled: bool) -> Self {
        self.reuse_checkpoint_pages = enabled;
        self
    }

    pub(crate) fn with_delegated_maintenance(
        mut self,
        ids: std::collections::BTreeSet<IndexId>,
    ) -> Self {
        self.delegated_maintenance = ids;
        self
    }

    pub fn with_compaction_worker_claims(mut self, enabled: bool) -> Self {
        self.compaction_worker_claims = enabled;
        self
    }

    /// Group background checkpoint retirements and preserve the last ticket for covered WAL.
    pub fn with_wal_ticket_priority(mut self, enabled: bool) -> Self {
        self.wal_ticket_priority = enabled;
        self
    }

    /// Share bounded admission for scheduled retirement and preserve an unchanged compacted base.
    pub fn with_bounded_wal_retirement(mut self, enabled: bool) -> Self {
        self.bounded_wal_retirement = enabled;
        self
    }

    pub fn with_vector_only_checkpoints(mut self, enabled: bool) -> Self {
        self.vector_only_checkpoints = enabled;
        self
    }

    pub(crate) fn observe_maintenance_item_success(
        &self,
        kind: crate::maintenance::MaintenanceKind,
    ) {
        self.metrics.observe_maintenance_item_success(kind);
    }

    pub(crate) fn observe_maintenance_pass(
        &self,
        kind: crate::maintenance::MaintenanceKind,
        outcome: crate::maintenance::MaintenanceOutcome,
        report: &crate::maintenance::MaintenanceReport,
    ) {
        self.metrics.observe_maintenance_pass(kind, outcome, report);
    }

    pub fn with_centroid_probes(mut self, probes: usize) -> Self {
        self.centroid_probes = probes;
        self
    }

    pub fn with_filtered_query_route(mut self, route: FilteredQueryRoute) -> Self {
        self.filtered_query_route = route;
        self
    }

    #[doc(hidden)]
    pub fn with_filtered_plan_override(
        mut self,
        mode: Option<s3v_query::snapshot::FilteredPlanOverride>,
    ) -> Self {
        self.filtered_plan_override = mode;
        self
    }

    /// Set the reader's ceiling when it opens a scaled flat manifest.
    pub fn with_scaled_centroid_probe_cap(mut self, cap: usize) -> Result<Self> {
        if !(s3v_index::MAX_CLUSTERS..=s3v_format::layout::MAX_SCALED_FLAT_CLUSTERS).contains(&cap)
        {
            return Err(Error::Invalid(
                "scaled centroid probe cap must be 64..=2048".into(),
            ));
        }
        self.scaled_centroid_probe_cap = cap;
        Ok(self)
    }

    pub fn with_protected_posting_cpu_wait(mut self, wait: Duration) -> Result<Self> {
        self.checkpoint_cache
            .as_mut()
            .ok_or_else(|| {
                Error::Invalid("posting scoring requires a configured snapshot cache".into())
            })?
            .set_posting_cpu_wait_budget(wait);
        Ok(self)
    }

    pub fn with_centroid_scoring_cpu_wait(mut self, wait: Duration) -> Result<Self> {
        let cache = self.checkpoint_cache.as_mut().ok_or_else(|| {
            Error::Invalid("centroid CPU admission requires a configured snapshot cache".into())
        })?;
        cache.set_centroid_scoring_cpu_wait(wait);
        Ok(self)
    }

    /// Reuse fully verified, still-live WAL batches within the existing reader cache budget.
    pub fn with_verified_wal_decode_reuse(mut self) -> Result<Self> {
        let cache = self.checkpoint_cache.as_mut().ok_or_else(|| {
            Error::Invalid("verified WAL reuse requires a configured snapshot cache".into())
        })?;
        cache.enable_verified_wal_decode_reuse();
        Ok(self)
    }

    /// Share exact, verified WAL groups among overlapping protected ANN reads.
    pub fn with_protected_ann_wal_sharing(self) -> Result<Self> {
        self.with_protected_ann_wal_group_slots(s3v_query::snapshot::DEFAULT_ANN_WAL_GROUP_SLOTS)
    }

    /// Set how many consecutive slot ordinals a protected ANN group can span.
    pub fn with_protected_ann_wal_group_slots(mut self, slots: u64) -> Result<Self> {
        self.checkpoint_cache
            .as_mut()
            .ok_or_else(|| {
                Error::Invalid("ANN WAL sharing requires a protected snapshot cache".into())
            })?
            .enable_protected_ann_wal_group_slots(self.decoded_wal_batch_budget.clone(), slots)?;
        Ok(self)
    }

    /// Limit concurrent immutable GETs issued by an elected protected ANN group loader.
    pub fn with_ann_wal_loader_width(mut self, width: usize) -> Result<Self> {
        self.checkpoint_cache
            .as_mut()
            .ok_or_else(|| {
                Error::Invalid("ANN loader width requires a protected snapshot cache".into())
            })?
            .set_ann_wal_loader_width(width)?;
        Ok(self)
    }

    /// Coalesce concurrent misses for the exact same WAL reference on this reader.
    pub fn with_wal_read_sharing(mut self) -> Result<Self> {
        let cache = self.checkpoint_cache.as_mut().ok_or_else(|| {
            Error::Invalid(
                "WAL sharing requires a snapshot cache, which may have zero capacity".into(),
            )
        })?;
        cache.enable_wal_read_sharing();
        Ok(self)
    }

    pub fn enable_append_replay(&mut self) {
        self.checkpoint_cache
            .as_mut()
            .expect("snapshot cache required")
            .enable_append_replay();
    }

    pub(crate) fn enable_wal_key_summaries(&mut self) {
        self.checkpoint_cache
            .as_mut()
            .expect("snapshot cache required")
            .enable_wal_key_summaries();
    }

    #[cfg(test)]
    pub(crate) fn protected_same_cut_replay_usage(&self) -> (usize, usize, usize, usize) {
        self.checkpoint_cache
            .as_ref()
            .map_or((0, 0, 0, 0), |cache| {
                cache.protected_same_cut_replay_usage()
            })
    }

    #[cfg(test)]
    pub(crate) fn enable_protected_same_cut_replay(&mut self) -> Result<()> {
        self.checkpoint_cache
            .as_mut()
            .expect("snapshot cache required")
            .enable_protected_same_cut_replay(self.decoded_wal_batch_budget.clone())
    }

    #[cfg(test)]
    pub(crate) fn enable_verified_wal_decode_flights(&mut self) -> Result<()> {
        self.checkpoint_cache
            .as_mut()
            .expect("snapshot cache required")
            .enable_verified_wal_decode_flights(self.decoded_wal_batch_budget.clone())
    }

    /// Coalesce concurrent verified WAL decode misses with a caller-specified participant bound.
    pub fn with_verified_wal_decode_flights_with_participants(
        mut self,
        participants: usize,
    ) -> Result<Self> {
        let cache = self.checkpoint_cache.as_mut().ok_or_else(|| {
            Error::Invalid("verified WAL decode flights require a configured snapshot cache".into())
        })?;
        cache.enable_verified_wal_decode_flights_with_participants(
            self.decoded_wal_batch_budget.clone(),
            participants,
        )?;
        Ok(self)
    }

    #[cfg(test)]
    pub(crate) fn verified_wal_decode_directory_usage(&self) -> (usize, usize, usize) {
        self.checkpoint_cache.as_ref().map_or((0, 0, 0), |cache| {
            cache.verified_wal_decode_directory_usage()
        })
    }

    #[cfg(test)]
    pub(crate) fn wal_key_summary_usage(&self) -> (usize, usize) {
        self.checkpoint_cache
            .as_ref()
            .map_or((0, 0), |cache| cache.wal_key_summary_usage())
    }

    pub fn enable_newest_first_keys(&mut self) {
        self.checkpoint_cache
            .as_mut()
            .expect("snapshot cache required")
            .enable_newest_first_keys();
    }

    #[cfg(test)]
    pub(crate) fn bound_shared_wal_fetches(&mut self, slots: std::num::NonZeroUsize) -> Result<()> {
        self.checkpoint_cache
            .as_mut()
            .ok_or_else(|| Error::Invalid("snapshot cache required".into()))?
            .bound_shared_wal_fetches(slots)?;
        Ok(())
    }

    pub fn with_protected_ann_reads(mut self, permits: usize) -> Self {
        if let Some(cache) = self.checkpoint_cache.take() {
            let updated = cache.with_protected_ann_reads(permits);
            self.metrics
                .set_snapshot_cache_reporter(Some(updated.stats_reporter()));
            self.checkpoint_cache = Some(updated);
        }
        self
    }

    pub fn with_compact_rerank(mut self, rerank: Option<usize>) -> Self {
        self.compact_rerank = rerank;
        self
    }

    pub(crate) fn compact_rerank(&self) -> Option<usize> {
        self.compact_rerank
    }

    #[cfg(test)]
    pub(crate) fn protected_ann_read_permits(&self) -> Option<(usize, usize)> {
        self.checkpoint_cache
            .as_ref()
            .map(|cache| cache.protected_ann_read_permits())
    }

    #[cfg(test)]
    pub(crate) fn candidate_decode_limit(&self) -> Option<usize> {
        self.checkpoint_cache
            .as_ref()
            .map(|cache| cache.candidate_decode_limit())
    }

    pub fn snapshot_cache_resident_inventory(
        &self,
    ) -> Vec<s3v_query::snapshot::ResidentCacheEntry> {
        self.checkpoint_cache
            .as_ref()
            .map_or_else(Vec::new, |cache| cache.resident_inventory())
    }

    pub fn snapshot_cache_stats(&self) -> Option<s3v_query::snapshot::SnapshotCacheStats> {
        self.checkpoint_cache
            .as_ref()
            .map(|cache| (cache.stats_reporter())())
    }

    pub(crate) fn snapshot_cache_non_evictable_pool_usage(&self) -> (usize, usize) {
        self.checkpoint_cache
            .as_ref()
            .map_or((0, 0), |cache| cache.non_evictable_pool_usage())
    }

    pub(crate) fn snapshot_cache_cold_hydration_pressure(
        &self,
    ) -> s3v_query::snapshot::ColdHydrationPressure {
        self.checkpoint_cache
            .as_ref()
            .map_or_else(Default::default, |cache| cache.cold_hydration_pressure())
    }

    /// Enable centroid reads with a bounded read window and no retained checkpoint cache.
    pub fn with_uncached_centroid_reads(self, probes: usize, read_window: usize) -> Self {
        self.with_uncached_reader(probes, read_window, 0)
    }

    pub fn with_retirement_delete_batch(mut self, batch: usize) -> Self {
        self.retirement_delete_batch = batch.max(1);
        self
    }

    pub fn with_retirement_delete_concurrency(mut self, concurrency: usize) -> Self {
        self.retirement_delete_concurrency = concurrency.max(1);
        self
    }

    pub(crate) fn with_uncached_reader(
        mut self,
        probes: usize,
        read_window: usize,
        live_wal_budget: usize,
    ) -> Self {
        let mut cache = query::snapshot::SnapshotCache::new_uncached_with_verified_wal_reuse(
            live_wal_budget,
            self.metrics.clone(),
        )
        .with_centroid_read_window(read_window)
        .with_candidate_decode_limit(Self::candidate_decode_limit_for_cpu(self.cpu_tasks));
        self.propagate_shared_decoded_value_budget(&mut cache);
        self.propagate_centroid_page_scratch_budget(&mut cache);
        if let Some(per_tenant) = self.per_tenant_cache_budget {
            cache.set_per_tenant_budget(per_tenant);
        }
        self.eviction_epochs.bump_all();
        self.eventual_snapshot_flights.lock().clear();
        self.metrics
            .set_snapshot_cache_reporter(Some(cache.stats_reporter()));
        self.checkpoint_cache = Some(cache);
        self.eventual_snapshot_cache.write().clear();
        self.ram_cache_enabled = false;
        #[cfg(feature = "lexical-search")]
        {
            self.text_index_cache.clear();
            self.base_text_index_cache.clear();
            self.lexical_delta_overlay_cache.clear();
        }
        self.with_centroid_probes(probes)
    }

    pub(crate) fn background_prewarm_read_context(&self) -> crate::storage::query::ReadContext {
        crate::storage::query::ReadContext {
            deadline: None,
            io: s3v_objstore::IoContext {
                owner: Some(s3v_objstore::IoOwner::IndexingVisit),
                ..Default::default()
            },
            cpu_tenant: None,
            cpu_contention: None,
            io_contention: None,
            explain: None,
        }
    }

    pub(super) fn maybe_prewarm_published(
        &self,
        id: &IndexId,
        schema: &IndexSchema,
        manifest: &ManifestRef,
    ) {
        self.maybe_prewarm_published_inner(id, schema, manifest, || {}, || {});
    }

    #[cfg(test)]
    pub(crate) fn maybe_prewarm_published_with_hooks_for_test(
        &self,
        id: &IndexId,
        schema: &IndexSchema,
        manifest: &ManifestRef,
        after_admission: impl FnOnce(),
        after_tracker_begin: impl FnOnce(),
    ) {
        self.maybe_prewarm_published_inner(
            id,
            schema,
            manifest,
            after_admission,
            after_tracker_begin,
        );
    }

    fn maybe_prewarm_published_inner(
        &self,
        id: &IndexId,
        schema: &IndexSchema,
        manifest: &ManifestRef,
        after_admission: impl FnOnce(),
        after_tracker_begin: impl FnOnce(),
    ) {
        if !self.prewarm_on_publish || !self.ram_cache_enabled {
            return;
        }
        let Some(prewarmer) = self
            .checkpoint_cache
            .as_ref()
            .and_then(|cache| cache.prewarmer())
        else {
            return;
        };
        if tokio::runtime::Handle::try_current().is_err() {
            return;
        }
        let (epoch_pin, start_index_epoch) = self.eviction_epochs.pin_index_epoch(id);
        let Ok(permit) = self.background.clone().try_acquire_owned() else {
            return;
        };
        after_admission();
        if self.eviction_epochs.epoch_of_index(id) != start_index_epoch {
            return;
        }
        let Some((epoch, guard)) = self.prewarm_tracker.begin(id, manifest.generation) else {
            return;
        };
        after_tracker_begin();
        if self.eviction_epochs.epoch_of_index(id) != start_index_epoch {
            return;
        }
        let blobs = Arc::clone(&self.blobs);
        let tracker = Arc::clone(&self.prewarm_tracker);
        let eviction_epochs = self.eviction_epochs.clone();
        let index = id.clone();
        let schema = schema.clone();
        let manifest = manifest.clone();
        let bg_ctx = self.background_prewarm_read_context();
        #[cfg(feature = "lexical-search")]
        let cpu = Arc::clone(&self.background_cpu);
        #[cfg(feature = "lexical-search")]
        let base_text_index_cache = self.base_text_index_cache.clone();
        #[cfg(feature = "lexical-search")]
        let lexical_cache_dir = self
            .active_lexical_cache_dir()
            .map(std::path::Path::to_path_buf);
        let handle = tokio::spawn(async move {
            let _permit = permit;
            let _guard = guard;
            let _epoch_pin = epoch_pin;
            let _ = bg_ctx
                .scope(run_prewarm_for_manifest(
                    &prewarmer,
                    blobs.as_ref(),
                    tracker,
                    PrewarmTarget {
                        index: &index,
                        epoch,
                        schema: &schema,
                        manifest: &manifest,
                        expected_eviction: (eviction_epochs, start_index_epoch),
                    },
                    #[cfg(feature = "lexical-search")]
                    (&cpu, &base_text_index_cache, lexical_cache_dir.as_deref()),
                ))
                .await;
        });
        self.prewarm_tracker
            .attach_abort(id, epoch, handle.abort_handle());
    }

    /// Best-effort startup warm path loading an index's published centroid directory
    /// and base lexical pack into local caches from object storage.
    pub async fn prewarm_index_from_storage(&self, id: &IndexId) -> bool {
        let (_epoch_pin, expected_index_epoch) = self.eviction_epochs.pin_index_epoch(id);
        self.prewarm_index_from_storage_inner(id, expected_index_epoch)
            .await
            .warmed
    }

    async fn prewarm_index_from_storage_inner(
        &self,
        id: &IndexId,
        expected_index_epoch: (u64, u64),
    ) -> PrewarmOutcome {
        let eviction_current = || self.eviction_epochs.epoch_of_index(id) == expected_index_epoch;
        if !self.ram_cache_enabled || !eviction_current() {
            return PrewarmOutcome::failed();
        }
        let Some(prewarmer) = self
            .checkpoint_cache
            .as_ref()
            .and_then(|cache| cache.prewarmer())
        else {
            return PrewarmOutcome::failed();
        };
        let bg_ctx = self.background_prewarm_read_context();
        let Ok(Ok(snapshot)) = tokio::time::timeout(
            Duration::from_secs(5),
            bg_ctx.clone().scope(self.metadata.snapshot(id)),
        )
        .await
        else {
            return PrewarmOutcome::failed();
        };
        if !eviction_current() {
            return PrewarmOutcome::failed();
        }
        let Some(manifest) = snapshot.manifest else {
            return PrewarmOutcome::completed(false);
        };
        let Some((epoch, guard)) = self.prewarm_tracker.begin(id, manifest.generation) else {
            return PrewarmOutcome::failed();
        };
        let _guard = guard;
        if !eviction_current() {
            return PrewarmOutcome::failed();
        }
        match tokio::time::timeout(
            Duration::from_secs(5),
            bg_ctx.scope(run_prewarm_for_manifest(
                &prewarmer,
                self.blobs.as_ref(),
                Arc::clone(&self.prewarm_tracker),
                PrewarmTarget {
                    index: id,
                    epoch,
                    schema: &snapshot.schema,
                    manifest: &manifest,
                    expected_eviction: (self.eviction_epochs.clone(), expected_index_epoch),
                },
                #[cfg(feature = "lexical-search")]
                (
                    &self.background_cpu,
                    &self.base_text_index_cache,
                    self.active_lexical_cache_dir(),
                ),
            )),
        )
        .await
        {
            Ok(outcome) => outcome,
            Err(_) => PrewarmOutcome::failed(),
        }
    }

    /// Returns whether RAM checkpoint prewarming is enabled and configured.
    pub(crate) fn cache_prewarm_available(&self) -> bool {
        self.ram_cache_enabled
            && self
                .checkpoint_cache
                .as_ref()
                .and_then(|cache| cache.prewarmer())
                .is_some()
    }

    /// Returns the monotonic eviction epoch for `tenant`.
    pub(crate) fn current_tenant_eviction_epoch(&self, tenant: &str) -> u64 {
        self.eviction_epochs.epoch_of(tenant)
    }

    /// Returns the monotonic `(tenant, physical_index)` eviction epoch pair for `id`.
    #[cfg(test)]
    pub(crate) fn current_index_eviction_epoch(&self, id: &IndexId) -> (u64, u64) {
        self.eviction_epochs.epoch_of_index(id)
    }

    /// Pins `(tenant, physical_index)` eviction epochs against LRU floor rollover while an
    /// active operation is in flight.
    pub(crate) fn pin_index_epoch(
        &self,
        id: &IndexId,
    ) -> (super::text_cache::PinnedIndexEpochGuard, (u64, u64)) {
        self.eviction_epochs.pin_index_epoch(id)
    }

    /// Bounded background-admitted prewarm of one shard/index from object storage.
    pub(crate) async fn prewarm_index_from_storage_bounded(
        &self,
        id: &IndexId,
        expected_index_epoch: Option<(u64, u64)>,
    ) -> bool {
        let (_epoch_pin, pinned_index_epoch) = self.eviction_epochs.pin_index_epoch(id);
        let expected_index_epoch = expected_index_epoch.unwrap_or(pinned_index_epoch);
        if !self.cache_prewarm_available()
            || self.eviction_epochs.epoch_of_index(id) != expected_index_epoch
        {
            return false;
        }
        let Ok(Ok(_permit)) = tokio::time::timeout(
            Duration::from_secs(2),
            self.background.clone().acquire_owned(),
        )
        .await
        else {
            return false;
        };
        self.prewarm_index_from_storage_inner(id, expected_index_epoch)
            .await
            .ok
    }

    #[cfg(test)]
    pub(crate) async fn wait_for_prewarm_for_test(&self, id: &IndexId) {
        while let Some(mut rx) = self.prewarm_tracker.flight_done(id) {
            let _ = rx.wait_for(|done| *done).await;
        }
    }

    #[cfg(test)]
    pub(crate) async fn acquire_all_background_permits_for_test(
        &self,
    ) -> tokio::sync::OwnedSemaphorePermit {
        let count = u32::try_from(self.background.available_permits()).expect("permits fit in u32");
        self.background
            .clone()
            .acquire_many_owned(count)
            .await
            .expect("background semaphore open")
    }

    #[cfg(all(test, feature = "lexical-search"))]
    pub(crate) fn set_base_text_index_cache_max_bytes_for_test(&self, max_bytes: usize) {
        self.base_text_index_cache.set_max_bytes(max_bytes);
    }

    pub(super) async fn validate_recovery_capture(
        &self,
        principal: &Principal,
        capture: &crate::recovery::RecoveryCapture,
    ) -> Result<()> {
        let id = &capture.hold.index;
        principal.authorize(id)?;
        capture.validate(id, &capture.hold.point_id)?;
        if capture.hold.released || capture.hold.resource_retired {
            return Err(Error::NotFound);
        }
        // The permanent hold, rather than a newly acquired reader pin, owns
        // every captured root. Final validation rejects concurrent hold release.
        if self
            .metadata
            .validate_recovery_hold(id, &capture.hold.point_id)
            .await?
            != capture.hold
        {
            return Err(Error::GenerationConflict);
        }
        if self.metadata.resource_retirement(id).await?.is_some() {
            return Err(Error::NotFound);
        }
        if serde_json::to_vec(
            &self
                .metadata
                .read_recovery_capture(id, &capture.hold.point_id)
                .await?,
        )? != serde_json::to_vec(capture)?
        {
            return Err(Error::GenerationConflict);
        }
        Ok(())
    }
    /// Read a durable recovery capture without changing pins, revision or receipts.
    pub async fn read_recovery_capture(
        &self,
        principal: &Principal,
        capture: &crate::recovery::RecoveryCapture,
    ) -> Result<ReadResult> {
        principal.authorize(&capture.hold.index)?;
        let _permit = self.admit()?;
        tokio::time::timeout(Duration::from_secs(30), async {
            self.validate_recovery_capture(principal, capture).await?;
            let read = self
                .load_snapshot(&capture.hold.index, capture.snapshot.current.clone())
                .await?;
            self.validate_recovery_capture(principal, capture).await?;
            Ok(read)
        })
        .await
        .map_err(|_| Error::Dependency("recovery read deadline exceeded".into()))?
    }
    /// Rank the same hold-owned snapshot using ordinary lexical materialization.
    #[cfg(feature = "lexical-search")]
    pub async fn lexical_recovery_capture(
        &self,
        principal: &Principal,
        capture: &crate::recovery::RecoveryCapture,
        text_query: &str,
        top_k: usize,
        filter: Option<&Filter>,
    ) -> Result<TextSearchResult> {
        principal.authorize(&capture.hold.index)?;
        text::validate_query(text_query, top_k, filter)?;
        let _permit = self.admit()?;
        tokio::time::timeout(Duration::from_secs(30), async {
            self.validate_recovery_capture(principal, capture).await?;
            let read = self
                .lexical_snapshot(
                    &capture.hold.index,
                    capture.snapshot.current.clone(),
                    text_query,
                    top_k,
                    filter,
                )
                .await?;
            self.validate_recovery_capture(principal, capture).await?;
            Ok(read)
        })
        .await
        .map_err(|_| Error::Dependency("recovery lexical deadline exceeded".into()))?
    }
    pub(super) async fn with_snapshot<T, F, Fut>(&self, id: &IndexId, operation: F) -> Result<T>
    where
        F: FnOnce(Snapshot) -> Fut,
        Fut: std::future::Future<Output = Result<T>>,
    {
        self.with_snapshot_wait(id, Duration::ZERO, Duration::ZERO, operation)
            .await
    }

    pub(super) async fn with_snapshot_wait<T, F, Fut>(
        &self,
        id: &IndexId,
        wait: Duration,
        cpu_wait: Duration,
        operation: F,
    ) -> Result<T>
    where
        F: FnOnce(Snapshot) -> Fut,
        Fut: std::future::Future<Output = Result<T>>,
    {
        let selection = crate::read_trace::phase("bounded_snapshot_select");
        let snapshot =
            s3v_objstore::with_snapshot_pending_wait(wait, self.metadata.snapshot(id)).await?;
        drop(selection);
        s3v_query::snapshot::with_materialized_read_cpu_wait(cpu_wait, operation(snapshot)).await
    }

    pub(crate) async fn select_query_snapshot(
        &self,
        principal: &Principal,
        id: &IndexId,
        consistency: ReadConsistency,
    ) -> Result<(Snapshot, u64)> {
        principal.authorize(id)?;
        validate_read_consistency(consistency)?;
        let _permit = self.admit()?;
        self.select_query_snapshot_admitted(principal, id, consistency)
            .await
    }

    #[cfg(test)]
    pub(crate) async fn select_query_snapshot_admitted_with_freshness_proof(
        &self,
        principal: &Principal,
        id: &IndexId,
        shard_ordinal: usize,
        consistency: ReadConsistency,
        freshness_proof: Option<
            &crate::checkpoint::snapshot_freshness::VerifiedIndexFreshnessProof,
        >,
    ) -> Result<(Snapshot, u64)> {
        let (snapshot, age_ms, _) = self
            .select_query_snapshot_admitted_with_freshness_proof_detailed(
                principal,
                id,
                shard_ordinal,
                consistency,
                freshness_proof,
            )
            .await?;
        Ok((snapshot, age_ms))
    }

    pub(crate) async fn select_query_snapshot_admitted_with_freshness_proof_detailed(
        &self,
        principal: &Principal,
        id: &IndexId,
        shard_ordinal: usize,
        consistency: ReadConsistency,
        freshness_proof: Option<
            &crate::checkpoint::snapshot_freshness::VerifiedIndexFreshnessProof,
        >,
    ) -> Result<(Snapshot, u64, bool)> {
        principal.authorize(id)?;
        validate_read_consistency(consistency)?;
        if let (ReadConsistency::Eventual { max_staleness_ms }, Some(proof)) =
            (consistency, freshness_proof)
            && self.ram_cache_enabled
            && proof.binding.tenant == id.tenant
            && shard_ordinal < proof.binding.shard_count
        {
            let max_age = Duration::from_millis(max_staleness_ms);
            let proof_elapsed = proof.verified_at.elapsed();
            if proof_elapsed <= max_age {
                let mut fresh_hit: Option<(Duration, CachedSnapshot, (u64, u64), bool)> = None;
                let mut observed_verdict: Option<
                    crate::checkpoint::snapshot_freshness::FreshnessVerdict,
                > = None;
                let mut verified_expired = false;
                let verified_snapshot = {
                    let cache = self.eventual_snapshot_cache.read();
                    cache.peek(id).and_then(|(fetched_at, snapshot)| {
                        let elapsed = fetched_at.elapsed();
                        if elapsed <= max_age {
                            let needs_promote =
                                cache.len().saturating_mul(4) > cache.cap().saturating_mul(3);
                            fresh_hit = Some((
                                elapsed,
                                snapshot.clone(),
                                self.eviction_epochs.epoch_of_index(id),
                                needs_promote,
                            ));
                            return None;
                        }
                        let cut = snapshot_member_cut(&snapshot.0)?;
                        let verdict = proof.bitmap.verify_member_unchanged(
                            &proof.binding,
                            proof.epoch,
                            shard_ordinal,
                            Some(cut),
                        );
                        observed_verdict = Some(verdict);
                        if verdict
                            == crate::checkpoint::snapshot_freshness::FreshnessVerdict::VerifiedUnchanged
                        {
                            verified_expired = true;
                            Some(snapshot.clone())
                        } else {
                            None
                        }
                    })
                };
                if let Some((elapsed, snapshot, hit_epoch, needs_promote)) = fresh_hit {
                    if needs_promote
                        && let Some(mut cache) = self.eventual_snapshot_cache.try_write()
                    {
                        let _ = cache.get(id);
                    }
                    self.maybe_schedule_eventual_bg_refresh(id, elapsed, max_age, hit_epoch);
                    return Ok((snapshot.into_snapshot(), elapsed.as_millis() as u64, false));
                }
                if let Some(verdict) = observed_verdict {
                    observe_freshness_verdict(&self.metrics, verdict);
                }
                if let Some(snapshot) = verified_snapshot {
                    return Ok((
                        snapshot.into_snapshot(),
                        proof_elapsed.as_millis() as u64,
                        verified_expired,
                    ));
                }
            }
        }
        let (snapshot, age_ms) = self
            .select_query_snapshot_admitted(principal, id, consistency)
            .await?;
        Ok((snapshot, age_ms, false))
    }

    pub(crate) async fn select_query_snapshot_admitted(
        &self,
        principal: &Principal,
        id: &IndexId,
        consistency: ReadConsistency,
    ) -> Result<(Snapshot, u64)> {
        principal.authorize(id)?;
        validate_read_consistency(consistency)?;
        match consistency {
            ReadConsistency::Strong => {
                let selection = crate::read_trace::phase("bounded_snapshot_select");
                let snapshot = self
                    .strong_snapshot_coalescer
                    .coalesce(id, || {
                        s3v_objstore::with_snapshot_pending_wait(
                            self.snapshot_pending_wait,
                            self.metadata.snapshot(id),
                        )
                    })
                    .await?;
                drop(selection);
                Ok((snapshot, 0))
            }
            ReadConsistency::Eventual { max_staleness_ms } => {
                if self.ram_cache_enabled {
                    let max_age = Duration::from_millis(max_staleness_ms);
                    let hit = {
                        let cache = self.eventual_snapshot_cache.read();
                        cache.peek(id).and_then(|(fetched_at, snapshot)| {
                            let elapsed = fetched_at.elapsed();
                            (elapsed <= max_age).then(|| {
                                let needs_promote =
                                    cache.len().saturating_mul(4) > cache.cap().saturating_mul(3);
                                (
                                    elapsed,
                                    snapshot.clone(),
                                    self.eviction_epochs.epoch_of_index(id),
                                    needs_promote,
                                )
                            })
                        })
                    };
                    if let Some((elapsed, snapshot, hit_epoch, needs_promote)) = hit {
                        if needs_promote
                            && let Some(mut cache) = self.eventual_snapshot_cache.try_write()
                        {
                            let _ = cache.get(id);
                        }
                        self.maybe_schedule_eventual_bg_refresh(id, elapsed, max_age, hit_epoch);
                        return Ok((snapshot.into_snapshot(), elapsed.as_millis() as u64));
                    }
                }
                let (_epoch_pin, fill_epoch, flight) = {
                    let mut flights = self.eventual_snapshot_flights.lock();
                    let (epoch_pin, fill_epoch) = self.eviction_epochs.pin_index_epoch(id);
                    flights.retain(|_, weak| weak.strong_count() != 0);
                    let entry = flights.entry(id.clone()).or_default();
                    let flight = if let Some(flight) = entry.upgrade() {
                        flight
                    } else {
                        let flight = Arc::new(OnceCell::new());
                        *entry = Arc::downgrade(&flight);
                        flight
                    };
                    (epoch_pin, fill_epoch, flight)
                };
                let (fetched_at, snapshot) = flight
                    .get_or_try_init(|| async {
                        let selection = crate::read_trace::phase("bounded_snapshot_select");
                        let snapshot = s3v_objstore::with_snapshot_pending_wait(
                            self.snapshot_pending_wait,
                            self.metadata.snapshot(id),
                        )
                        .await?;
                        drop(selection);
                        let fetched_at = std::time::Instant::now();
                        let snapshot = CachedSnapshot::new(snapshot);
                        if self.ram_cache_enabled {
                            let mut cache = self.eventual_snapshot_cache.write();
                            if self.eviction_epochs.epoch_of_index(id) == fill_epoch {
                                cache.put_if_not_older(id.clone(), (fetched_at, snapshot.clone()));
                            }
                        }
                        Ok::<_, Error>((fetched_at, snapshot))
                    })
                    .await?;
                let age_ms = fetched_at.elapsed().as_millis() as u64;
                Ok((snapshot.clone().into_snapshot(), age_ms))
            }
        }
    }

    pub(super) fn observe_wal_debt_age(&self, id: &IndexId, indexed: u64, lag: u64) -> Duration {
        let mut debt = self.wal_debt_first_seen.lock();
        if lag == 0 {
            debt.pop(id);
            return Duration::ZERO;
        }
        let now = tokio::time::Instant::now();
        if let Some((recorded_indexed, since)) = debt.get_mut(id) {
            if *recorded_indexed == indexed {
                return now.saturating_duration_since(*since);
            }
            *recorded_indexed = indexed;
            *since = now;
            return Duration::ZERO;
        }
        debt.put(id.clone(), (indexed, now));
        Duration::ZERO
    }

    pub(crate) fn admit_operation(&self) -> Result<tokio::sync::SemaphorePermit<'_>> {
        self.admit()
    }

    pub(crate) fn cpu_tasks(&self) -> usize {
        self.cpu_tasks
    }

    #[cfg_attr(not(feature = "lexical-search"), allow(dead_code))]
    pub(crate) async fn acquire_cpu_permit(&self) -> Result<s3v_query::snapshot::FairCpuPermit> {
        let wait = self.materialized_read_cpu_wait;
        let fair = s3v_query::snapshot::current_cpu_tenant()
            .zip(s3v_query::snapshot::lookup_cpu_fairness(&self.cpu));
        if wait.is_zero() {
            let (permit, slot) =
                s3v_query::snapshot::try_acquire_fair_cpu(&self.cpu).map_err(|err| match err {
                    s3v_query::snapshot::CpuFairAcquireError::TenantCapacity => {
                        Error::Capacity("tenant CPU operations".into())
                    }
                    _ => Error::Capacity("CPU operations".into()),
                })?;
            self.record_permit_wait(Duration::ZERO);
            Ok(s3v_query::snapshot::FairCpuPermit::from_parts(permit, slot))
        } else if let Some((ref tenant, ref fairness)) = fair {
            if let Ok(slot) = fairness.try_acquire(tenant)
                && let Ok(permit) = self.cpu.clone().try_acquire_owned()
            {
                self.record_permit_wait(Duration::ZERO);
                return Ok(s3v_query::snapshot::FairCpuPermit::from_parts(permit, slot));
            }
            let started = tokio::time::Instant::now();
            let res = s3v_query::snapshot::acquire_fair_cpu(
                &self.cpu,
                wait,
                self.cpu.clone().acquire_owned(),
            )
            .await;
            self.record_permit_wait(started.elapsed());
            let (permit, slot) = res.map_err(|err| match err {
                s3v_query::snapshot::CpuFairAcquireError::TenantCapacity => {
                    Error::Capacity("tenant CPU operations".into())
                }
                _ => Error::Capacity("CPU operations".into()),
            })?;
            Ok(s3v_query::snapshot::FairCpuPermit::from_parts(permit, slot))
        } else if let Ok(permit) = self.cpu.clone().try_acquire_owned() {
            self.record_permit_wait(Duration::ZERO);
            Ok(s3v_query::snapshot::FairCpuPermit::from_parts(permit, None))
        } else {
            let started = tokio::time::Instant::now();
            let res = tokio::time::timeout(wait, self.cpu.clone().acquire_owned()).await;
            self.record_permit_wait(started.elapsed());
            let permit = res
                .map_err(|_| Error::Capacity("CPU operations".into()))?
                .map_err(|_| Error::Capacity("CPU operations".into()))?;
            Ok(s3v_query::snapshot::FairCpuPermit::from_parts(permit, None))
        }
    }

    pub(crate) async fn check_index_open(&self, id: &IndexId) -> Result<()> {
        let open = self
            .strong_open_coalescer
            .coalesce(id, || async {
                Ok(self.metadata.resource_retirement(id).await?.is_none())
            })
            .await?;
        if !open {
            return Err(Error::NotFound);
        }
        Ok(())
    }

    fn maybe_schedule_eventual_bg_refresh(
        &self,
        id: &IndexId,
        elapsed: Duration,
        max_age: Duration,
        fill_epoch: (u64, u64),
    ) {
        self.maybe_schedule_eventual_bg_refresh_with_hook(id, elapsed, max_age, fill_epoch, || {});
    }

    fn maybe_schedule_eventual_bg_refresh_with_hook(
        &self,
        id: &IndexId,
        elapsed: Duration,
        max_age: Duration,
        fill_epoch: (u64, u64),
        after_initial_check: impl FnOnce(),
    ) {
        if max_age < Duration::from_millis(200)
            || elapsed < eventual_bg_refresh_threshold(id, max_age)
            || self.eviction_epochs.epoch_of_index(id) != fill_epoch
        {
            return;
        }
        after_initial_check();
        let (epoch_pin, _) = self.eviction_epochs.pin_index_epoch(id);
        if self.eviction_epochs.epoch_of_index(id) != fill_epoch {
            return;
        }
        let Ok(permit) = self.eventual_snapshot_bg_sem.clone().try_acquire_owned() else {
            return;
        };
        let inserted = {
            let mut inflight = self.eventual_snapshot_bg_inflight.lock();
            inflight.insert(id.clone())
        };
        if !inserted {
            return;
        }
        let guard = EventualBgRefreshGuard {
            inflight: self.eventual_snapshot_bg_inflight.clone(),
            id: id.clone(),
        };
        let metadata = self.metadata.clone();
        let cache = self.eventual_snapshot_cache.clone();
        let eviction_epochs = self.eviction_epochs.clone();
        let snapshot_pending_wait = self.snapshot_pending_wait;
        let metrics = self.metrics.clone();
        metrics.observe_eventual_bg_refresh_attempt();
        let id = id.clone();
        tokio::spawn(async move {
            let _permit = permit;
            let _guard = guard;
            let _epoch_pin = epoch_pin;
            if eviction_epochs.epoch_of_index(&id) != fill_epoch {
                metrics.observe_eventual_bg_refresh_fenced();
                return;
            }
            let io_counts = Arc::new(EventualBgRefreshIoCounts::default());
            let _io_flush = EventualBgRefreshIoFlush {
                counts: Arc::clone(&io_counts),
                metrics: metrics.clone(),
            };
            let bg_tenant: Arc<str> = Arc::from(id.tenant.as_str());
            let result = s3v_objstore::with_io_tenant(
                Arc::clone(&bg_tenant),
                s3v_query::snapshot::with_cpu_tenant(
                    bg_tenant,
                    s3v_objstore::with_physical_io_observer(
                        io_counts,
                        s3v_objstore::with_snapshot_pending_wait(
                            snapshot_pending_wait,
                            metadata.snapshot(&id),
                        ),
                    ),
                ),
            )
            .await;
            match result {
                Ok(fresh) => {
                    let fresh = CachedSnapshot::new(fresh);
                    let mut cache = cache.write();
                    if eviction_epochs.epoch_of_index(&id) != fill_epoch {
                        metrics.observe_eventual_bg_refresh_fenced();
                    } else if cache.put_if_not_older(id.clone(), (std::time::Instant::now(), fresh))
                    {
                        metrics.observe_eventual_bg_refresh_ok();
                    } else {
                        metrics.observe_eventual_bg_refresh_superseded();
                    }
                }
                Err(_) => {
                    metrics.observe_eventual_bg_refresh_error();
                }
            }
        });
    }

    pub fn shard_filter_definitely_empty_on_snapshot_compiled(
        &self,
        id: &IndexId,
        cut: &Snapshot,
        compiled: &s3v_format::checkpoint::CompiledPageFilter,
        filter: &crate::query::Filter,
    ) -> bool {
        self.checkpoint_cache.as_ref().is_some_and(|cache| {
            cache.cached_shard_filter_definitely_empty_compiled(id, cut, compiled, filter)
        })
    }

    pub fn shard_filter_definitely_empty_on_snapshot(
        &self,
        id: &IndexId,
        cut: &Snapshot,
        filter: &crate::query::Filter,
    ) -> bool {
        self.checkpoint_cache
            .as_ref()
            .is_some_and(|cache| cache.cached_shard_filter_definitely_empty(id, cut, filter))
    }

    pub fn shard_filter_definitely_empty_cached_eventual_compiled(
        &self,
        id: &IndexId,
        max_staleness_ms: u64,
        compiled: &s3v_format::checkpoint::CompiledPageFilter,
        filter: &crate::query::Filter,
    ) -> Option<u64> {
        if !self.ram_cache_enabled {
            return None;
        }
        let max_age = Duration::from_millis(max_staleness_ms);
        let hit = {
            let cache = self.eventual_snapshot_cache.read();
            cache.peek(id).and_then(|(fetched_at, snapshot)| {
                let elapsed = fetched_at.elapsed();
                (elapsed <= max_age).then(|| {
                    (
                        elapsed,
                        Arc::clone(&snapshot.0),
                        self.eviction_epochs.epoch_of_index(id),
                    )
                })
            })
        };
        if let Some((elapsed, snapshot, hit_epoch)) = hit {
            self.maybe_schedule_eventual_bg_refresh(id, elapsed, max_age, hit_epoch);
            if self.shard_filter_definitely_empty_on_snapshot_compiled(
                id,
                snapshot.as_ref(),
                compiled,
                filter,
            ) {
                return Some(elapsed.as_millis() as u64);
            }
        }
        None
    }

    pub fn shard_filter_definitely_empty_cached_eventual(
        &self,
        id: &IndexId,
        max_staleness_ms: u64,
        filter: &crate::query::Filter,
    ) -> Option<u64> {
        let compiled = s3v_format::checkpoint::CompiledPageFilter::compile(filter);
        self.shard_filter_definitely_empty_cached_eventual_compiled(
            id,
            max_staleness_ms,
            &compiled,
            filter,
        )
    }

    /// Returns the monotonic content epoch advanced on every eventual snapshot
    /// cut change, LRU eviction, clear, or cache invalidation (NOT on unchanged
    /// cut confirmation refreshes).
    pub(crate) fn eventual_snapshot_content_epoch(&self) -> u64 {
        self.eventual_snapshot_cache.read().content_epoch()
    }

    /// Checks whether each shard in `shard_indices` has a cached eventual snapshot
    /// proving `filter` empty within `max_staleness_ms`, acquiring
    /// `eventual_snapshot_cache.read()` once and evaluating filter summaries after
    /// releasing the lock.
    ///
    /// Returns `(content_epoch, now, results)` in `shard_indices` order, with
    /// `Some(effective_verified_at)` for each fresh proven-empty shard.
    pub(crate) fn shards_filter_definitely_empty_cached_eventual_batch_with_proof(
        &self,
        shards: &[IndexId],
        shard_indices: &[usize],
        max_staleness_ms: u64,
        compiled: &s3v_format::checkpoint::CompiledPageFilter,
        filter: &crate::query::Filter,
        freshness_proof: Option<
            &crate::checkpoint::snapshot_freshness::VerifiedIndexFreshnessProof,
        >,
    ) -> (u64, std::time::Instant, Vec<Option<std::time::Instant>>) {
        if !self.ram_cache_enabled || shard_indices.is_empty() {
            return (
                self.eventual_snapshot_content_epoch(),
                std::time::Instant::now(),
                vec![None; shard_indices.len()],
            );
        }
        let max_age = Duration::from_millis(max_staleness_ms);
        let (content_epoch, now, hits) = {
            let cache = self.eventual_snapshot_cache.read();
            let content_epoch = cache.content_epoch();
            let now = std::time::Instant::now();
            let proof_fresh =
                freshness_proof.filter(|p| now.saturating_duration_since(p.verified_at) <= max_age);
            let mut hits = Vec::with_capacity(shard_indices.len());
            for &shard_ordinal in shard_indices {
                let id = &shards[shard_ordinal];
                let hit = cache.peek(id).and_then(|(fetched_at, snapshot)| {
                    let (effective_verified_at, used_proof) =
                        if now.saturating_duration_since(*fetched_at) <= max_age {
                            (*fetched_at, false)
                        } else if let Some(proof) = proof_fresh
                            && proof.binding.tenant == id.tenant
                            && shard_ordinal < proof.binding.shard_count
                        {
                            let cut = snapshot_member_cut(&snapshot.0)?;
                            let verdict = proof.bitmap.verify_member_unchanged(
                                &proof.binding,
                                proof.epoch,
                                shard_ordinal,
                                Some(cut),
                            );
                            if verdict
                                != crate::checkpoint::snapshot_freshness::FreshnessVerdict::VerifiedUnchanged
                            {
                                return None;
                            }
                            (proof.verified_at, true)
                        } else {
                            return None;
                        };
                    Some((effective_verified_at, used_proof, Arc::clone(&snapshot.0)))
                });
                hits.push(hit);
            }
            (content_epoch, now, hits)
        };
        let mut verified_proof_count = 0u64;
        let mut results = Vec::with_capacity(shard_indices.len());
        for (&shard_ordinal, hit) in shard_indices.iter().zip(hits) {
            if let Some((effective_verified_at, used_proof, snapshot)) = hit
                && self.shard_filter_definitely_empty_on_snapshot_compiled(
                    &shards[shard_ordinal],
                    snapshot.as_ref(),
                    compiled,
                    filter,
                )
            {
                if used_proof {
                    verified_proof_count = verified_proof_count.saturating_add(1);
                }
                results.push(Some(effective_verified_at));
            } else {
                results.push(None);
            }
        }
        if verified_proof_count > 0 {
            self.metrics
                .observe_index_freshness_shards_verified(verified_proof_count);
        }
        (content_epoch, now, results)
    }

    /// Verifies per-group member cut freshness for `dir` under one short read
    /// lock on `eventual_snapshot_cache` without scheduling per-shard background
    /// refreshes inside the lock.
    #[cfg(test)]
    pub(crate) fn verify_group_directory_member_cuts(
        &self,
        shards: &[IndexId],
        dir: &crate::checkpoint::GroupDirectory,
        max_staleness_ms: u64,
    ) -> (
        Vec<crate::checkpoint::group_directory::GroupFreshnessCert>,
        Option<std::time::Instant>,
    ) {
        let (_, certs, oldest) =
            self.verify_group_directory_member_cuts_with_epoch(shards, dir, max_staleness_ms);
        (certs, oldest)
    }

    /// Atomic variant of [`Self::verify_group_directory_member_cuts`] returning
    /// the cache's `content_epoch` captured under the same read lock.
    pub(crate) fn verify_group_directory_member_cuts_with_epoch(
        &self,
        shards: &[IndexId],
        dir: &crate::checkpoint::GroupDirectory,
        max_staleness_ms: u64,
    ) -> (
        u64,
        Vec<crate::checkpoint::group_directory::GroupFreshnessCert>,
        Option<std::time::Instant>,
    ) {
        self.verify_group_directory_member_cuts_inner(shards, dir, max_staleness_ms, None)
    }

    /// Verifies per-group member cuts using an authoritative [`VerifiedIndexFreshnessProof`]
    /// to revalidate expired resident cuts without issuing per-shard metadata GETs.
    pub(crate) fn verify_group_directory_member_cuts_with_freshness_proof(
        &self,
        shards: &[IndexId],
        dir: &crate::checkpoint::GroupDirectory,
        max_staleness_ms: u64,
        proof: &crate::checkpoint::snapshot_freshness::VerifiedIndexFreshnessProof,
    ) -> (
        u64,
        Vec<crate::checkpoint::group_directory::GroupFreshnessCert>,
        Option<std::time::Instant>,
    ) {
        self.verify_group_directory_member_cuts_inner(shards, dir, max_staleness_ms, Some(proof))
    }

    fn verify_group_directory_member_cuts_inner(
        &self,
        shards: &[IndexId],
        dir: &crate::checkpoint::GroupDirectory,
        max_staleness_ms: u64,
        freshness_proof: Option<
            &crate::checkpoint::snapshot_freshness::VerifiedIndexFreshnessProof,
        >,
    ) -> (
        u64,
        Vec<crate::checkpoint::group_directory::GroupFreshnessCert>,
        Option<std::time::Instant>,
    ) {
        use crate::checkpoint::group_directory::GroupFreshnessCert;
        use crate::metrics::GroupDirectoryGroupVerifyOutcome as VerifyOutcome;
        let groups = dir.groups();
        let mut certs = Vec::with_capacity(groups.len());
        if !self.ram_cache_enabled || shards.is_empty() {
            certs.resize(groups.len(), GroupFreshnessCert::UNVERIFIED);
            return (self.eventual_snapshot_content_epoch(), certs, None);
        }
        let max_age = Duration::from_millis(max_staleness_ms);
        let cache = self.eventual_snapshot_cache.read();
        let content_epoch = cache.content_epoch();
        let now = std::time::Instant::now();
        let proof_fresh = freshness_proof.filter(|p| {
            now.saturating_duration_since(p.verified_at) <= max_age
                && p.binding.tenant == dir.binding().tenant
                && p.binding.logical_index == dir.binding().logical_index
                && p.binding.shard_count == shards.len()
        });
        let mut overall_oldest: Option<std::time::Instant> = None;
        let mut verify_counts = [0u64; VerifyOutcome::ALL.len()];

        for group in groups {
            if !group.complete
                || group.has_delta_overlay
                || group.shards.is_empty()
                || group.shard_generations.len() != group.shards.len()
                || group.covered_wal_positions.len() != group.shards.len()
            {
                verify_counts[VerifyOutcome::IncompleteGroup as usize] += 1;
                certs.push(GroupFreshnessCert::UNVERIFIED);
                continue;
            }
            let mut fail_reason: Option<VerifyOutcome> = None;
            let mut group_oldest: Option<std::time::Instant> = None;
            for (pos, &shard_ord) in group.shards.iter().enumerate() {
                let ord = usize::from(shard_ord);
                let Some(id) = shards.get(ord) else {
                    fail_reason = Some(VerifyOutcome::MissingMemberSnapshot);
                    break;
                };
                let Some((fetched_at, snapshot)) = cache.peek(id) else {
                    fail_reason = Some(VerifyOutcome::MissingMemberSnapshot);
                    break;
                };
                let Some(cut) = snapshot_member_cut(&snapshot.0) else {
                    fail_reason = Some(VerifyOutcome::MissingMemberSnapshot);
                    break;
                };
                let effective_verified_at = if now.saturating_duration_since(*fetched_at) <= max_age
                {
                    *fetched_at
                } else if let Some(proof) = proof_fresh {
                    let verdict = proof.bitmap.verify_member_unchanged(
                        &proof.binding,
                        proof.epoch,
                        ord,
                        Some(cut),
                    );
                    if verdict
                        == crate::checkpoint::snapshot_freshness::FreshnessVerdict::VerifiedUnchanged
                    {
                        self.metrics.observe_index_freshness_shards_verified(1);
                        proof.verified_at
                    } else {
                        observe_freshness_verdict(&self.metrics, verdict);
                        fail_reason = Some(VerifyOutcome::FreshnessVerdictFailed);
                        break;
                    }
                } else {
                    fail_reason = Some(VerifyOutcome::FreshnessVerdictFailed);
                    break;
                };
                if !crate::checkpoint::check_member_cut(
                    Some(cut),
                    group.shard_generations[pos],
                    group.covered_wal_positions[pos],
                ) {
                    fail_reason = Some(VerifyOutcome::MemberCutMismatch);
                    break;
                }
                group_oldest = Some(match group_oldest {
                    Some(existing) => existing.min(effective_verified_at),
                    None => effective_verified_at,
                });
            }
            if fail_reason.is_none()
                && let Some(oldest) = group_oldest
            {
                overall_oldest = Some(match overall_oldest {
                    Some(existing) => existing.min(oldest),
                    None => oldest,
                });
                verify_counts[VerifyOutcome::VerifiedGroup as usize] += 1;
                certs.push(GroupFreshnessCert {
                    verified: true,
                    oldest_fetched_at: Some(oldest),
                });
            } else {
                let reason = fail_reason.unwrap_or(VerifyOutcome::MissingMemberSnapshot);
                verify_counts[reason as usize] += 1;
                certs.push(GroupFreshnessCert::UNVERIFIED);
            }
        }
        for outcome in VerifyOutcome::ALL {
            self.metrics
                .observe_group_directory_group_verify(outcome, verify_counts[outcome as usize]);
        }
        (content_epoch, certs, overall_oldest)
    }

    /// Scans cached eventual snapshot ages under one short read lock and
    /// schedules staggered background refreshes off-lock for shards whose age
    /// crossed their deterministic refresh threshold.
    pub(crate) fn schedule_due_eventual_bg_refreshes(
        &self,
        shards: &[IndexId],
        max_staleness_ms: u64,
    ) {
        if !self.ram_cache_enabled || shards.is_empty() {
            return;
        }
        let max_age = Duration::from_millis(max_staleness_ms);
        if max_age < Duration::from_millis(200) {
            return;
        }
        let mut bg_refresh = Vec::new();
        {
            let cache = self.eventual_snapshot_cache.read();
            let now = std::time::Instant::now();
            for id in shards {
                if let Some((fetched_at, _)) = cache.peek(id) {
                    let elapsed = now.saturating_duration_since(*fetched_at);
                    if elapsed <= max_age && elapsed >= eventual_bg_refresh_threshold(id, max_age) {
                        bg_refresh.push((
                            id.clone(),
                            elapsed,
                            self.eviction_epochs.epoch_of_index(id),
                        ));
                    }
                }
            }
        }
        for (id, elapsed, fill_epoch) in bg_refresh {
            self.maybe_schedule_eventual_bg_refresh(&id, elapsed, max_age, fill_epoch);
        }
    }

    /// Collects cached eventual snapshot `(age_ms, MemberCutState)` metadata for
    /// `shards` under a short read lock and releases the lock before returning.
    pub(crate) fn cached_eventual_snapshot_cuts(
        &self,
        shards: &[IndexId],
        max_staleness_ms: u64,
    ) -> Vec<Option<(u64, crate::checkpoint::MemberCutState)>> {
        self.cached_eventual_snapshot_cuts_with_hook(shards, max_staleness_ms, || {})
    }

    fn cached_eventual_snapshot_cuts_with_hook(
        &self,
        shards: &[IndexId],
        max_staleness_ms: u64,
        before_schedule: impl FnOnce(),
    ) -> Vec<Option<(u64, crate::checkpoint::MemberCutState)>> {
        let mut cuts = vec![None; shards.len()];
        if !self.ram_cache_enabled || shards.is_empty() {
            return cuts;
        }
        let max_age = Duration::from_millis(max_staleness_ms);
        let mut bg_refresh = Vec::new();
        {
            let cache = self.eventual_snapshot_cache.read();
            let now = std::time::Instant::now();
            for (slot, id) in cuts.iter_mut().zip(shards.iter()) {
                *slot = cache.peek(id).and_then(|(fetched_at, snapshot)| {
                    let elapsed = now.saturating_duration_since(*fetched_at);
                    if elapsed > max_age {
                        return None;
                    }
                    if max_age >= Duration::from_millis(200)
                        && elapsed >= eventual_bg_refresh_threshold(id, max_age)
                    {
                        bg_refresh.push((
                            id.clone(),
                            elapsed,
                            self.eviction_epochs.epoch_of_index(id),
                        ));
                    }
                    let manifest = snapshot.manifest.as_ref()?;
                    let watermark = manifest.indexed_through;
                    let has_newer_wal = snapshot.cursor > watermark
                        || snapshot
                            .wal
                            .iter()
                            .any(|entry| entry.token.last_sequence > watermark);
                    Some((
                        elapsed.as_millis() as u64,
                        crate::checkpoint::MemberCutState {
                            generation: manifest.generation,
                            cursor: snapshot.cursor,
                            has_newer_wal,
                        },
                    ))
                });
            }
        }
        // Release eventual_snapshot_cache.read() before acquiring bg_inflight or spawning.
        before_schedule();
        for (id, elapsed, fill_epoch) in bg_refresh {
            self.maybe_schedule_eventual_bg_refresh(&id, elapsed, max_age, fill_epoch);
        }
        cuts
    }

    #[doc(hidden)]
    pub fn backdate_eventual_snapshot_timestamps(&self, age: Duration) {
        self.eventual_snapshot_cache
            .write()
            .backdate_timestamps(age);
    }

    #[cfg(test)]
    pub(crate) fn seed_cached_eventual_snapshot_for_test(&self, id: &IndexId, snapshot: Snapshot) {
        self.eventual_snapshot_cache.write().put(
            id.clone(),
            (std::time::Instant::now(), CachedSnapshot::new(snapshot)),
        );
    }

    #[cfg(test)]
    pub(crate) fn has_cached_eventual_snapshot_for_test(&self, id: &IndexId) -> bool {
        self.eventual_snapshot_cache.read().peek(id).is_some()
    }

    #[cfg(all(test, feature = "lexical-search"))]
    pub(crate) fn seed_text_cache_for_test(
        &self,
        id: &IndexId,
        snapshot: &Snapshot,
        text_index: Arc<crate::text::TextIndex>,
    ) {
        let epoch = self.eviction_epochs.epoch_of_index(id);
        let key = super::text_cache::TextIndexCacheKey::for_snapshot(id, snapshot);
        self.text_index_cache
            .insert_if_epoch(key, text_index, epoch);
    }

    #[cfg(all(test, feature = "lexical-search"))]
    pub(crate) fn has_cached_text_index_for_test(&self, id: &IndexId, snapshot: &Snapshot) -> bool {
        let key = super::text_cache::TextIndexCacheKey::for_snapshot(id, snapshot);
        self.text_index_cache.get(&key).is_some()
    }
}

pub(super) struct PrewarmTarget<'a> {
    pub(super) index: &'a IndexId,
    pub(super) epoch: u64,
    pub(super) schema: &'a IndexSchema,
    pub(super) manifest: &'a ManifestRef,
    pub(super) expected_eviction: (crate::engine::TenantEvictionEpochs, (u64, u64)),
}

pub(super) struct PrewarmOutcome {
    pub(super) warmed: bool,
    pub(super) ok: bool,
}

impl PrewarmOutcome {
    fn completed(warmed: bool) -> Self {
        Self { warmed, ok: true }
    }

    fn failed() -> Self {
        Self {
            warmed: false,
            ok: false,
        }
    }
}

pub(super) async fn run_prewarm_for_manifest(
    prewarmer: &query::snapshot::SnapshotPrewarmer,
    blobs: &dyn BlobStore,
    tracker: Arc<PrewarmTracker>,
    target: PrewarmTarget<'_>,
    #[cfg(feature = "lexical-search")] lexical: (
        &Arc<Semaphore>,
        &TextIndexCache<BaseTextIndexCacheKey>,
        Option<&std::path::Path>,
    ),
) -> PrewarmOutcome {
    let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
    struct CancelOnDrop(Arc<std::sync::atomic::AtomicBool>);
    impl Drop for CancelOnDrop {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }
    let _cancel_guard = CancelOnDrop(Arc::clone(&cancelled));
    let still_valid_fn: Arc<dyn Fn() -> bool + Send + Sync> = {
        let tracker = Arc::clone(&tracker);
        let index = target.index.clone();
        let epoch = target.epoch;
        let expected_eviction = target.expected_eviction.clone();
        let cancelled = Arc::clone(&cancelled);
        Arc::new(move || {
            !cancelled.load(Ordering::Acquire)
                && tracker.is_flight_active(&index, epoch)
                && expected_eviction.0.epoch_of_index(&index) == expected_eviction.1
        })
    };
    if !still_valid_fn() {
        return PrewarmOutcome::failed();
    }
    let key = query::snapshot::CheckpointKey::new(
        target.index.clone(),
        target.schema.clone(),
        target.manifest.clone(),
    );
    let store = crate::storage::query::RootQueryStore::new(blobs);
    let (centroid_warmed, centroid_ok) = match prewarmer
        .prewarm_centroid_directory_if(&store, &key, || still_valid_fn())
        .await
    {
        Ok(query::snapshot::CentroidPrewarmOutcome::Warmed) => (true, still_valid_fn()),
        Ok(query::snapshot::CentroidPrewarmOutcome::AlreadyResident) => (false, still_valid_fn()),
        Ok(query::snapshot::CentroidPrewarmOutcome::NotRetained) | Err(_) => (false, false),
    };
    #[cfg(feature = "lexical-search")]
    let (lexical_warmed, lexical_ok) = if still_valid_fn() {
        match text_search::prewarm_base_text_index_pack(
            blobs,
            lexical.0,
            lexical.1,
            lexical.2,
            text_search::BaseTextPackPrewarmTarget {
                index: target.index,
                schema: target.schema,
                manifest: target.manifest,
            },
            Arc::clone(&still_valid_fn),
        )
        .await
        {
            Ok(text_search::BaseTextPackPrewarm::Warmed) => (true, still_valid_fn()),
            Ok(text_search::BaseTextPackPrewarm::NotPresent) => (false, still_valid_fn()),
            Ok(text_search::BaseTextPackPrewarm::SkippedTransient) | Err(_) => (false, false),
        }
    } else {
        (false, false)
    };
    #[cfg(not(feature = "lexical-search"))]
    let (lexical_warmed, lexical_ok) = (false, true);
    PrewarmOutcome {
        warmed: centroid_warmed || lexical_warmed,
        ok: centroid_ok && lexical_ok,
    }
}

pub(super) fn snapshot_member_cut(
    snapshot: &Snapshot,
) -> Option<crate::checkpoint::MemberCutState> {
    let manifest = snapshot.manifest.as_ref()?;
    let watermark = manifest.indexed_through;
    let has_newer_wal = snapshot.cursor > watermark
        || snapshot
            .wal
            .iter()
            .any(|entry| entry.token.last_sequence > watermark);
    Some(crate::checkpoint::MemberCutState {
        generation: manifest.generation,
        cursor: snapshot.cursor,
        has_newer_wal,
    })
}

fn observe_freshness_verdict(
    metrics: &crate::metrics::Metrics,
    verdict: crate::checkpoint::snapshot_freshness::FreshnessVerdict,
) {
    use crate::checkpoint::snapshot_freshness::{FreshnessFallbackReason, FreshnessVerdict};
    match verdict {
        FreshnessVerdict::VerifiedUnchanged => {
            metrics.observe_index_freshness_shards_verified(1);
        }
        FreshnessVerdict::MustFetchAuthoritative(reason) => match reason {
            FreshnessFallbackReason::ActiveWriter => {
                metrics.observe_index_freshness_shards_active_writer(1);
            }
            FreshnessFallbackReason::GenerationMismatch
            | FreshnessFallbackReason::WalPositionMismatch
            | FreshnessFallbackReason::PendingWalOverlay => {
                metrics.observe_index_freshness_shards_changed(1);
            }
            FreshnessFallbackReason::BindingMismatch
            | FreshnessFallbackReason::UnsupportedVersion
            | FreshnessFallbackReason::EpochMismatch
            | FreshnessFallbackReason::GroupMismatch
            | FreshnessFallbackReason::Corrupt
            | FreshnessFallbackReason::MissingShard
            | FreshnessFallbackReason::MissingCachedCut => {
                metrics.observe_index_freshness_shards_unverified(1);
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        engine::EngineLimits,
        metadata::memory::MemoryMetadata,
        model::{FORMAT_VERSION, Metric},
        storage::ObjectStoreBlob,
    };
    use object_store::memory::InMemory;

    #[tokio::test]
    async fn select_query_snapshot_admitted_completes_16_shards_under_single_operation_permit() {
        let metadata = Arc::new(MemoryMetadata::default());
        let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        let engine = Engine::with_limits(
            metadata,
            blobs,
            EngineLimits {
                operations: 1,
                cpu_tasks: 1,
                background_operations: 1,
            },
        )
        .unwrap();
        let principal = Principal::local("tenant-snap".into()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        let ids: Vec<IndexId> = (0..16)
            .map(|i| IndexId {
                tenant: "tenant-snap".into(),
                index: format!("shard-{i:02}"),
            })
            .collect();
        for id in &ids {
            engine.create_index(&principal, id, &schema).await.unwrap();
        }

        // Hold the lone `operations = 1` permit and verify `select_query_snapshot` rejects
        // while `select_query_snapshot_admitted` completes across all 16 concurrent shards.
        let _permit = engine.admit_operation().unwrap();
        assert!(matches!(
            engine
                .select_query_snapshot(&principal, &ids[0], ReadConsistency::Strong)
                .await,
            Err(Error::Capacity(_))
        ));

        let strong = futures::future::try_join_all(ids.iter().map(|id| {
            engine.select_query_snapshot_admitted(&principal, id, ReadConsistency::Strong)
        }))
        .await
        .unwrap();
        assert_eq!(strong.len(), 16);

        let eventual = futures::future::try_join_all(ids.iter().map(|id| {
            engine.select_query_snapshot_admitted(
                &principal,
                id,
                ReadConsistency::Eventual {
                    max_staleness_ms: 5_000,
                },
            )
        }))
        .await
        .unwrap();
        assert_eq!(eventual.len(), 16);
    }

    #[cfg(feature = "lexical-search")]
    #[test]
    fn with_checkpoint_cache_policy_scales_text_caches_proportionally() {
        let metadata = Arc::new(MemoryMetadata::default());
        let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        let engine = Engine::new(metadata, blobs).with_checkpoint_cache(2 * 1024 * 1024 * 1024);
        assert_eq!(engine.text_index_cache.max_bytes(), 512 * 1024 * 1024);
        assert_eq!(engine.base_text_index_cache.max_bytes(), 512 * 1024 * 1024);

        let clamped_low = engine.with_checkpoint_cache(8 * 1024 * 1024);
        assert_eq!(clamped_low.text_index_cache.max_bytes(), 32 * 1024 * 1024);

        let clamped_high = clamped_low.with_checkpoint_cache(8 * 1024 * 1024 * 1024);
        assert_eq!(
            clamped_high.text_index_cache.max_bytes(),
            1024 * 1024 * 1024
        );
    }

    struct BarrierMetadata {
        inner: Arc<MemoryMetadata>,
        snapshot_calls: AtomicUsize,
        snapshot_gate_call: usize,
        snapshot_entered: tokio::sync::Notify,
        snapshot_release: tokio::sync::Notify,
        retirement_calls: AtomicUsize,
        retirement_gate_call: usize,
        retirement_entered: tokio::sync::Notify,
        retirement_release: tokio::sync::Notify,
    }

    impl BarrierMetadata {
        fn new(snapshot_gate_call: usize, retirement_gate_call: usize) -> Self {
            Self {
                inner: Arc::new(MemoryMetadata::default()),
                snapshot_calls: AtomicUsize::new(0),
                snapshot_gate_call,
                snapshot_entered: tokio::sync::Notify::new(),
                snapshot_release: tokio::sync::Notify::new(),
                retirement_calls: AtomicUsize::new(0),
                retirement_gate_call,
                retirement_entered: tokio::sync::Notify::new(),
                retirement_release: tokio::sync::Notify::new(),
            }
        }
    }

    #[async_trait::async_trait]
    impl crate::metadata::Metadata for BarrierMetadata {
        async fn create_index(&self, id: &IndexId, schema: &IndexSchema) -> Result<()> {
            self.inner.create_index(id, schema).await
        }
        async fn schema(&self, id: &IndexId) -> Result<IndexSchema> {
            self.inner.schema(id).await
        }
        async fn claim_writer(
            &self,
            id: &IndexId,
            owner: &str,
        ) -> Result<crate::model::WriterToken> {
            self.inner.claim_writer(id, owner).await
        }
        async fn lookup_request(
            &self,
            id: &IndexId,
            request_id: &str,
            digest: &str,
        ) -> Result<Option<crate::model::CommitToken>> {
            self.inner.lookup_request(id, request_id, digest).await
        }
        async fn commit(
            &self,
            request: crate::metadata::CommitRequest<'_>,
        ) -> Result<crate::model::CommitToken> {
            self.inner.commit(request).await
        }
        async fn retire_resource(&self, id: &IndexId) -> Result<crate::model::ResourceRetirement> {
            self.inner.retire_resource(id).await
        }
        async fn resource_retirement(
            &self,
            id: &IndexId,
        ) -> Result<Option<crate::model::ResourceRetirement>> {
            let call = self.retirement_calls.fetch_add(1, Ordering::SeqCst) + 1;
            let res = self.inner.resource_retirement(id).await;
            if call == self.retirement_gate_call {
                let released = self.retirement_release.notified();
                tokio::pin!(released);
                released.as_mut().enable();
                self.retirement_entered.notify_one();
                released.await;
            }
            res
        }
        async fn snapshot(&self, id: &IndexId) -> Result<Snapshot> {
            let call = self.snapshot_calls.fetch_add(1, Ordering::SeqCst) + 1;
            let snap = self.inner.snapshot(id).await;
            if call == self.snapshot_gate_call {
                let released = self.snapshot_release.notified();
                tokio::pin!(released);
                released.as_mut().enable();
                self.snapshot_entered.notify_one();
                released.await;
            }
            snap
        }
    }

    async fn wait_for_pending_waiters<T: Clone + Send + Sync + 'static>(
        coalescer: &LinearizableCoalescer<T>,
        id: &IndexId,
        expected: usize,
    ) {
        for _ in 0..1_000 {
            if coalescer.pending_waiters(id) == expected {
                return;
            }
            tokio::task::yield_now().await;
        }
        panic!(
            "timed out waiting for pending_waiters == {expected} (got {})",
            coalescer.pending_waiters(id)
        );
    }

    async fn append_one_doc(
        engine: &Engine,
        principal: &Principal,
        id: &IndexId,
        writer: &crate::model::WriterToken,
        doc_id: &str,
    ) {
        engine
            .apply(
                principal,
                id,
                writer,
                &format!("req-{doc_id}"),
                vec![crate::model::Mutation::Upsert {
                    document: crate::model::Document {
                        key: doc_id.to_string(),
                        vector: vec![1.0, 0.0, 0.0, 0.0],
                        metadata: std::collections::BTreeMap::new(),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn strong_snapshot_coalescer_is_linearizable_across_waves() {
        let metadata = Arc::new(BarrierMetadata::new(1, 0));
        let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        let engine = Arc::new(Engine::new(metadata.clone(), blobs));
        let principal = Principal::local("tenant-lin".into()).unwrap();
        let id = IndexId {
            tenant: "tenant-lin".into(),
            index: "idx".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        engine.create_index(&principal, &id, &schema).await.unwrap();
        let writer = engine
            .claim_writer(&principal, &id, "lin-writer")
            .await
            .unwrap();
        append_one_doc(&engine, &principal, &id, &writer, "doc-1").await;

        let enter_wait = metadata.snapshot_entered.notified();
        tokio::pin!(enter_wait);
        enter_wait.as_mut().enable();

        // Request 1 enters wave-1 fetch() and reads cursor 1 before the barrier.
        let req1 = tokio::spawn({
            let engine = Arc::clone(&engine);
            let principal = principal.clone();
            let id = id.clone();
            async move {
                engine
                    .select_query_snapshot_admitted(&principal, &id, ReadConsistency::Strong)
                    .await
            }
        });
        enter_wait.await;

        // Commit doc-2 while wave 1 is blocked -> cursor becomes 2.
        append_one_doc(&engine, &principal, &id, &writer, "doc-2").await;

        // Requests 2 & 3 arrive while Request 1 is still active -> queue in wave 2.
        let req2 = tokio::spawn({
            let engine = Arc::clone(&engine);
            let principal = principal.clone();
            let id = id.clone();
            async move {
                engine
                    .select_query_snapshot_admitted(&principal, &id, ReadConsistency::Strong)
                    .await
            }
        });
        let req3 = tokio::spawn({
            let engine = Arc::clone(&engine);
            let principal = principal.clone();
            let id = id.clone();
            async move {
                engine
                    .select_query_snapshot_admitted(&principal, &id, ReadConsistency::Strong)
                    .await
            }
        });
        wait_for_pending_waiters(&engine.strong_snapshot_coalescer, &id, 2).await;

        // Release wave 1: Request 1 sees cursor 1; Requests 2 & 3 coalesce into 1 wave-2 fetch
        // and BOTH observe cursor 2 (total snapshot() calls == 2, never 1 or 3).
        metadata.snapshot_release.notify_one();
        let (snap1, age1) = req1.await.unwrap().unwrap();
        let (snap2, age2) = req2.await.unwrap().unwrap();
        let (snap3, age3) = req3.await.unwrap().unwrap();
        assert_eq!(snap1.cursor, 1);
        assert_eq!(snap2.cursor, 2);
        assert_eq!(snap3.cursor, 2);
        assert_eq!((age1, age2, age3), (0, 0, 0));
        assert_eq!(metadata.snapshot_calls.load(Ordering::SeqCst), 2);
        assert!(!engine.strong_snapshot_coalescer.is_active(&id));
    }

    #[tokio::test]
    async fn strong_snapshot_coalescer_cancellation_never_wedges() {
        // (a) Cancel all wave-2 waiters BEFORE wave-1 promotes them.
        let metadata = Arc::new(BarrierMetadata::new(1, 0));
        let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        let engine = Arc::new(Engine::new(metadata.clone(), blobs));
        let principal = Principal::local("tenant-cancel".into()).unwrap();
        let id = IndexId {
            tenant: "tenant-cancel".into(),
            index: "idx".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        engine.create_index(&principal, &id, &schema).await.unwrap();

        let enter_wait = metadata.snapshot_entered.notified();
        tokio::pin!(enter_wait);
        enter_wait.as_mut().enable();

        let req1 = tokio::spawn({
            let engine = Arc::clone(&engine);
            let principal = principal.clone();
            let id = id.clone();
            async move {
                engine
                    .select_query_snapshot_admitted(&principal, &id, ReadConsistency::Strong)
                    .await
            }
        });
        enter_wait.await;

        let w2_a = tokio::spawn({
            let engine = Arc::clone(&engine);
            let principal = principal.clone();
            let id = id.clone();
            async move {
                engine
                    .select_query_snapshot_admitted(&principal, &id, ReadConsistency::Strong)
                    .await
            }
        });
        let w2_b = tokio::spawn({
            let engine = Arc::clone(&engine);
            let principal = principal.clone();
            let id = id.clone();
            async move {
                engine
                    .select_query_snapshot_admitted(&principal, &id, ReadConsistency::Strong)
                    .await
            }
        });
        wait_for_pending_waiters(&engine.strong_snapshot_coalescer, &id, 2).await;

        w2_a.abort();
        w2_b.abort();
        assert!(w2_a.await.unwrap_err().is_cancelled());
        assert!(w2_b.await.unwrap_err().is_cancelled());
        wait_for_pending_waiters(&engine.strong_snapshot_coalescer, &id, 0).await;

        metadata.snapshot_release.notify_one();
        req1.await.unwrap().unwrap();
        assert!(!engine.strong_snapshot_coalescer.is_active(&id));
        assert_eq!(metadata.snapshot_calls.load(Ordering::SeqCst), 1);

        // Next wave proceeds cleanly without wedging.
        let (snap_after, _) = engine
            .select_query_snapshot_admitted(&principal, &id, ReadConsistency::Strong)
            .await
            .unwrap();
        assert_eq!(snap_after.cursor, 0);
        assert_eq!(metadata.snapshot_calls.load(Ordering::SeqCst), 2);

        // (b) Cancel ALL wave-2 waiters AFTER wave-1 finishes and promotes wave-2.
        let coalescer = Arc::new(LinearizableCoalescer::<u64>::default());
        let b1_enter = Arc::new(tokio::sync::Notify::new());
        let b1_release = Arc::new(tokio::sync::Notify::new());
        let b2_enter = Arc::new(tokio::sync::Notify::new());
        let b2_release = Arc::new(tokio::sync::Notify::new());

        let spawn_barrier_waiter = |coalescer: &Arc<LinearizableCoalescer<u64>>,
                                    id: &IndexId,
                                    enter: &Arc<tokio::sync::Notify>,
                                    release: &Arc<tokio::sync::Notify>,
                                    val: u64| {
            let coalescer = Arc::clone(coalescer);
            let id = id.clone();
            let enter = Arc::clone(enter);
            let release = Arc::clone(release);
            tokio::spawn(async move {
                coalescer
                    .coalesce(&id, || {
                        let enter = Arc::clone(&enter);
                        let release = Arc::clone(&release);
                        async move {
                            let released = release.notified();
                            tokio::pin!(released);
                            released.as_mut().enable();
                            enter.notify_one();
                            released.await;
                            Ok(val)
                        }
                    })
                    .await
            })
        };

        let b1_enter_wait = b1_enter.notified();
        tokio::pin!(b1_enter_wait);
        b1_enter_wait.as_mut().enable();

        let h1 = spawn_barrier_waiter(&coalescer, &id, &b1_enter, &b1_release, 1);
        b1_enter_wait.await;

        let b2_enter_wait = b2_enter.notified();
        tokio::pin!(b2_enter_wait);
        b2_enter_wait.as_mut().enable();

        let h2_a = spawn_barrier_waiter(&coalescer, &id, &b2_enter, &b2_release, 2);
        let h2_b = spawn_barrier_waiter(&coalescer, &id, &b2_enter, &b2_release, 2);
        wait_for_pending_waiters(&coalescer, &id, 2).await;

        // Release wave 1 -> wave 2 is promoted and its OnceCell leader enters fetch(),
        // blocking on b2_release while its peer waits inside OnceCell.
        b1_release.notify_one();
        assert_eq!(h1.await.unwrap().unwrap(), 1);
        b2_enter_wait.await;

        // Abort both promoted wave-2 tasks and verify wave 3 runs immediately.
        h2_a.abort();
        h2_b.abort();
        assert!(h2_a.await.unwrap_err().is_cancelled());
        assert!(h2_b.await.unwrap_err().is_cancelled());
        assert!(!coalescer.is_active(&id));

        let v3 = coalescer.coalesce(&id, || async { Ok(3) }).await.unwrap();
        assert_eq!(v3, 3);
        assert!(!coalescer.is_active(&id));
    }

    #[tokio::test]
    async fn strong_open_coalescer_coalesces_and_observes_retirement() {
        let metadata = Arc::new(BarrierMetadata::new(0, 1));
        let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        let engine = Arc::new(Engine::new(metadata.clone(), blobs));
        let principal = Principal::local("tenant-open".into()).unwrap();
        let id = IndexId {
            tenant: "tenant-open".into(),
            index: "idx".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        engine.create_index(&principal, &id, &schema).await.unwrap();

        let enter_wait = metadata.retirement_entered.notified();
        tokio::pin!(enter_wait);
        enter_wait.as_mut().enable();

        let check1 = tokio::spawn({
            let engine = Arc::clone(&engine);
            let id = id.clone();
            async move { engine.check_index_open(&id).await }
        });
        enter_wait.await;

        let check2 = tokio::spawn({
            let engine = Arc::clone(&engine);
            let id = id.clone();
            async move { engine.check_index_open(&id).await }
        });
        let check3 = tokio::spawn({
            let engine = Arc::clone(&engine);
            let id = id.clone();
            async move { engine.check_index_open(&id).await }
        });
        wait_for_pending_waiters(&engine.strong_open_coalescer, &id, 2).await;

        metadata.retirement_release.notify_one();
        check1.await.unwrap().unwrap();
        check2.await.unwrap().unwrap();
        check3.await.unwrap().unwrap();
        assert_eq!(metadata.retirement_calls.load(Ordering::SeqCst), 2);
        assert!(!engine.strong_open_coalescer.is_active(&id));

        // Retire index -> subsequent concurrent wave observes Err(Error::NotFound).
        use crate::metadata::Metadata as _;
        metadata.retire_resource(&id).await.unwrap();
        let (r1, r2) = tokio::join!(engine.check_index_open(&id), engine.check_index_open(&id));
        assert!(matches!(r1, Err(Error::NotFound)));
        assert!(matches!(r2, Err(Error::NotFound)));
        assert!(!engine.strong_open_coalescer.is_active(&id));
    }

    #[tokio::test]
    async fn linearizable_coalescer_shares_errors_across_waiters_once_per_wave() {
        let coalescer = Arc::new(LinearizableCoalescer::<u64>::default());
        let id = IndexId {
            tenant: "tenant-err".into(),
            index: "idx".into(),
        };
        let leader_entered = Arc::new(tokio::sync::Notify::new());
        let leader_release = Arc::new(tokio::sync::Notify::new());
        let wave2_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));

        let entered_wait = leader_entered.notified();
        tokio::pin!(entered_wait);
        entered_wait.as_mut().enable();

        let leader = tokio::spawn({
            let coalescer = Arc::clone(&coalescer);
            let id = id.clone();
            let leader_entered = Arc::clone(&leader_entered);
            let leader_release = Arc::clone(&leader_release);
            async move {
                coalescer
                    .coalesce(&id, || {
                        let leader_entered = Arc::clone(&leader_entered);
                        let leader_release = Arc::clone(&leader_release);
                        async move {
                            let released = leader_release.notified();
                            tokio::pin!(released);
                            released.as_mut().enable();
                            leader_entered.notify_one();
                            released.await;
                            Ok(1)
                        }
                    })
                    .await
            }
        });
        entered_wait.await;

        let mut waiters = Vec::new();
        for _ in 0..8 {
            let coalescer = Arc::clone(&coalescer);
            let id = id.clone();
            let wave2_calls = Arc::clone(&wave2_calls);
            waiters.push(tokio::spawn(async move {
                coalescer
                    .coalesce(&id, || {
                        let wave2_calls = Arc::clone(&wave2_calls);
                        async move {
                            wave2_calls.fetch_add(1, Ordering::SeqCst);
                            Err(Error::Capacity("object coordination operations".into()))
                        }
                    })
                    .await
            }));
        }
        wait_for_pending_waiters(&coalescer, &id, 8).await;

        leader_release.notify_one();
        assert_eq!(leader.await.unwrap().unwrap(), 1);

        for waiter in waiters {
            let err = waiter.await.unwrap().unwrap_err();
            assert!(
                matches!(err, Error::Capacity(ref msg) if msg == "object coordination operations"),
                "unexpected waiter error: {err:?}"
            );
        }
        assert_eq!(wave2_calls.load(Ordering::SeqCst), 1);
        assert!(!coalescer.is_active(&id));
    }

    #[test]
    fn eventual_snapshot_cache_shares_arc_and_guards_survive_poisoned_lock() {
        let mut cache = EventualSnapshotCache::new();
        let id = IndexId {
            tenant: "t".into(),
            index: "i".into(),
        };
        let snap = Snapshot {
            wal_floor: 0,
            cursor: 7,
            manifest: None,
            slot_cut: None,
            wal: Vec::new(),
            schema: IndexSchema {
                version: FORMAT_VERSION,
                dimension: 4,
                metric: Metric::Cosine,
            },
        };
        let stored = CachedSnapshot::new(snap);
        let stored_arc = Arc::clone(&stored.0);
        cache.put(id.clone(), (std::time::Instant::now(), stored));
        let (_, hit) = cache.get(&id).unwrap().clone();
        assert!(Arc::ptr_eq(&hit.0, &stored_arc));
        let mut mutated = hit;
        mutated.cursor = 9;
        assert_eq!(cache.peek(&id).unwrap().1.cursor, 7);
        assert_eq!(mutated.cursor, 9);

        let coalescer = LinearizableKeyCoalescer::<IndexId, u64>::default();
        let flights = Arc::clone(&coalescer.flights);
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = flights.lock();
            panic!("poison coalescer lock");
        }));
        let active = ActiveGuard {
            id: id.clone(),
            flights: Arc::clone(&coalescer.flights),
        };
        drop(active);

        let wave = Arc::new(PendingWave::new());
        wave.waiters.store(1, Ordering::Release);
        let waiter = WaiterGuard {
            id: id.clone(),
            wave,
            flights: Arc::clone(&coalescer.flights),
        };
        drop(waiter);
        assert!(!coalescer.flights.lock().contains_key(&id));
    }

    #[tokio::test]
    async fn eventual_bg_refresh_epoch_mismatch_does_not_leak_inflight_registration() {
        use crate::metadata::Metadata as _;
        let metadata = Arc::new(MemoryMetadata::default());
        let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        let engine = Engine::new(metadata.clone(), blobs);
        let id = IndexId {
            tenant: "t-bg-leak".into(),
            index: "i-bg-leak".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        metadata.create_index(&id, &schema).await.unwrap();

        let initial_epoch = engine.current_index_eviction_epoch(&id);
        engine.maybe_schedule_eventual_bg_refresh_with_hook(
            &id,
            Duration::from_secs(2),
            Duration::from_secs(2),
            initial_epoch,
            || {
                engine.evict_retired_physical_index_cache(&id);
            },
        );
        assert!(
            engine.eventual_snapshot_bg_inflight.lock().is_empty(),
            "race eviction after initial validation must never leak eventual_snapshot_bg_inflight registration"
        );
        for _ in 0..32 {
            tokio::task::yield_now().await;
        }
        assert!(
            !engine.has_cached_eventual_snapshot_for_test(&id),
            "fenced background refresh must not populate eventual_snapshot_cache"
        );

        let current_epoch = engine.current_index_eviction_epoch(&id);
        assert_ne!(initial_epoch, current_epoch);
        engine.maybe_schedule_eventual_bg_refresh(
            &id,
            Duration::from_secs(2),
            Duration::from_secs(2),
            current_epoch,
        );
        for _ in 0..256 {
            if engine.has_cached_eventual_snapshot_for_test(&id)
                && engine.eventual_snapshot_bg_inflight.lock().is_empty()
            {
                break;
            }
            tokio::task::yield_now().await;
        }
        assert!(
            engine.has_cached_eventual_snapshot_for_test(&id),
            "subsequent valid-epoch background refresh must execute snapshot() and populate cache"
        );
        assert!(
            engine.eventual_snapshot_bg_inflight.lock().is_empty(),
            "subsequent valid-epoch background refresh must unregister cleanly"
        );
    }

    fn test_snapshot(cursor: u64) -> CachedSnapshot {
        CachedSnapshot::new(Snapshot {
            wal_floor: 0,
            cursor,
            manifest: None,
            slot_cut: None,
            wal: Vec::new(),
            schema: IndexSchema {
                version: FORMAT_VERSION,
                dimension: 4,
                metric: Metric::Cosine,
            },
        })
    }

    fn shard_id(i: usize) -> IndexId {
        IndexId {
            tenant: "t".into(),
            index: format!("shard-{i:04}"),
        }
    }

    #[test]
    fn eventual_snapshot_cache_retains_4096_shards_under_default_cap() {
        let mut cache = EventualSnapshotCache::new();
        assert_eq!(cache.cap(), 8_192);
        let now = std::time::Instant::now();
        for i in 0..4_096 {
            cache.put(shard_id(i), (now, test_snapshot(i as u64)));
        }
        assert_eq!(cache.len(), 4_096);
        for i in 0..4_096 {
            let entry = cache
                .peek(&shard_id(i))
                .expect("shard must remain cached under 8192 cap");
            assert_eq!(entry.1.cursor, i as u64);
        }
    }

    #[test]
    fn eventual_snapshot_cache_lru_eviction_promotes_on_get_not_peek() {
        let mut cache = EventualSnapshotCache::with_capacity(3);
        let now = std::time::Instant::now();
        let id0 = shard_id(0);
        let id1 = shard_id(1);
        let id2 = shard_id(2);
        let id3 = shard_id(3);
        let id4 = shard_id(4);

        cache.put(id0.clone(), (now, test_snapshot(0)));
        cache.put(id1.clone(), (now, test_snapshot(1)));
        cache.put(id2.clone(), (now, test_snapshot(2)));

        // peek must NOT promote id0; inserting id3 evicts LRU id0.
        assert_eq!(cache.peek(&id0).unwrap().1.cursor, 0);
        cache.put(id3.clone(), (now, test_snapshot(3)));
        assert!(cache.peek(&id0).is_none(), "peek must not promote id0");
        assert_eq!(cache.len(), 3);

        // get MUST promote id1; inserting id4 evicts LRU id2 instead of id1.
        assert_eq!(cache.get(&id1).unwrap().1.cursor, 1);
        cache.put(id4.clone(), (now, test_snapshot(4)));
        assert!(cache.peek(&id2).is_none(), "LRU id2 must be evicted");
        assert!(cache.peek(&id1).is_some(), "promoted id1 must remain");
        assert!(cache.peek(&id3).is_some());
        assert!(cache.peek(&id4).is_some());
    }

    #[test]
    fn eventual_snapshot_cache_builder_clamps_and_decouples_wal_debt() {
        let metadata = Arc::new(MemoryMetadata::default());
        let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        let engine = Engine::new(metadata, blobs);
        assert_eq!(engine.eventual_snapshot_cache.read().cap(), 8_192);
        assert_eq!(engine.wal_debt_first_seen.lock().cap().get(), 2_048);

        let engine = engine.with_eventual_snapshot_cache_entries(0);
        assert_eq!(engine.eventual_snapshot_cache.read().cap(), 1);
        let engine = engine.with_eventual_snapshot_cache_entries(16_384);
        assert_eq!(engine.eventual_snapshot_cache.read().cap(), 16_384);
        let engine = engine.with_eventual_snapshot_cache_entries(usize::MAX);
        assert_eq!(engine.eventual_snapshot_cache.read().cap(), 32_768);
        assert_eq!(engine.wal_debt_first_seen.lock().cap().get(), 2_048);
    }

    #[test]
    fn eventual_snapshot_cache_cursor_monotonicity_rejects_older_cursor() {
        let mut cache = EventualSnapshotCache::with_capacity(2);
        let id = shard_id(0);
        let t0 = std::time::Instant::now();
        let t1 = t0 + Duration::from_secs(1);

        assert!(cache.put_if_not_older(id.clone(), (t0, test_snapshot(10))));
        assert!(!cache.put_if_not_older(id.clone(), (t1, test_snapshot(9))));
        let (ts, snap) = cache.peek(&id).unwrap();
        assert_eq!(
            *ts, t0,
            "rejected older cursor must not overwrite timestamp"
        );
        assert_eq!(snap.cursor, 10);

        assert!(cache.put_if_not_older(id.clone(), (t1, test_snapshot(10))));
        assert_eq!(cache.peek(&id).unwrap().0, t1);
        assert!(cache.put_if_not_older(id.clone(), (t1, test_snapshot(12))));
        assert_eq!(cache.peek(&id).unwrap().1.cursor, 12);
    }

    #[test]
    fn backdate_eventual_snapshot_timestamps_ages_entries_without_changing_order() {
        let metadata = Arc::new(MemoryMetadata::default());
        let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        let engine = Engine::new(metadata, blobs).with_eventual_snapshot_cache_entries(2);
        let id0 = shard_id(0);
        let id1 = shard_id(1);
        let id2 = shard_id(2);

        engine.seed_cached_eventual_snapshot_for_test(&id0, test_snapshot(1).into_snapshot());
        engine.seed_cached_eventual_snapshot_for_test(&id1, test_snapshot(2).into_snapshot());
        let before0 = engine.eventual_snapshot_cache.read().peek(&id0).unwrap().0;
        let before1 = engine.eventual_snapshot_cache.read().peek(&id1).unwrap().0;

        let delta = Duration::from_secs(5);
        engine.backdate_eventual_snapshot_timestamps(delta);

        let after0 = engine.eventual_snapshot_cache.read().peek(&id0).unwrap().0;
        let after1 = engine.eventual_snapshot_cache.read().peek(&id1).unwrap().0;
        assert_eq!(before0.duration_since(after0), delta);
        assert_eq!(before1.duration_since(after1), delta);

        // LRU order is preserved: id0 is still evicted before id1.
        engine.seed_cached_eventual_snapshot_for_test(&id2, test_snapshot(3).into_snapshot());
        assert!(!engine.has_cached_eventual_snapshot_for_test(&id0));
        assert!(engine.has_cached_eventual_snapshot_for_test(&id1));
        assert!(engine.has_cached_eventual_snapshot_for_test(&id2));
    }

    async fn hit_while_read_locked(
        engine: &Arc<Engine>,
        principal: &Principal,
        id: &IndexId,
        consistency: ReadConsistency,
        message: &str,
    ) -> Snapshot {
        let (locked_tx, locked_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let cache = engine.eventual_snapshot_cache.clone();
        let holder = std::thread::spawn(move || {
            let _read_guard = cache.read();
            locked_tx.send(()).unwrap();
            let _ = release_rx.recv();
        });
        locked_rx.recv().unwrap();
        let engine_c = Arc::clone(engine);
        let principal_c = principal.clone();
        let id_c = id.clone();
        let result = tokio::time::timeout(
            Duration::from_secs(2),
            tokio::spawn(async move {
                engine_c
                    .select_query_snapshot_admitted(&principal_c, &id_c, consistency)
                    .await
            }),
        )
        .await;
        let _ = release_tx.send(());
        holder.join().unwrap();
        result.expect(message).unwrap().unwrap().0
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn eventual_snapshot_hit_skips_write_lock_up_to_75_percent_and_promotes_above() {
        let metadata = Arc::new(MemoryMetadata::default());
        let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        let engine = Arc::new(
            Engine::new(metadata, blobs)
                .with_checkpoint_cache(1024 * 1024)
                .with_eventual_snapshot_cache_entries(4),
        );
        let principal = Principal::local("t".into()).unwrap();
        let id0 = shard_id(0);
        let id1 = shard_id(1);
        let id2 = shard_id(2);
        let id3 = shard_id(3);
        let id4 = shard_id(4);
        let eventual = ReadConsistency::Eventual {
            max_staleness_ms: 30_000,
        };

        // At 75% capacity (3 of 4), a hot hit must succeed while another guard
        // holds a read lock on eventual_snapshot_cache and must not promote id0.
        for (i, id) in [&id0, &id1, &id2].into_iter().enumerate() {
            engine.seed_cached_eventual_snapshot_for_test(
                id,
                test_snapshot(i as u64).into_snapshot(),
            );
        }
        assert_eq!(engine.eventual_snapshot_cache.read().len(), 3);
        assert_eq!(engine.eventual_snapshot_cache.read().cap(), 4);
        let snap = hit_while_read_locked(
            &engine,
            &principal,
            &id0,
            eventual,
            "eventual hit at 75% capacity must not block on a write lock",
        )
        .await;
        assert_eq!(snap.cursor, 0);
        // Adding id3 fills to 4; adding id4 evicts unpromoted LRU id0.
        engine.seed_cached_eventual_snapshot_for_test(&id3, test_snapshot(3).into_snapshot());
        engine.seed_cached_eventual_snapshot_for_test(&id4, test_snapshot(4).into_snapshot());
        assert!(!engine.has_cached_eventual_snapshot_for_test(&id0));
        assert!(engine.has_cached_eventual_snapshot_for_test(&id1));
        assert!(engine.has_cached_eventual_snapshot_for_test(&id2));
        assert!(engine.has_cached_eventual_snapshot_for_test(&id3));
        assert!(engine.has_cached_eventual_snapshot_for_test(&id4));

        // Above 75% capacity (4 of 4), a contended hit still returns without
        // blocking via try_write(), and an uncontended hit promotes id0 above id1.
        let metadata = Arc::new(MemoryMetadata::default());
        let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        let engine = Arc::new(
            Engine::new(metadata, blobs)
                .with_checkpoint_cache(1024 * 1024)
                .with_eventual_snapshot_cache_entries(4),
        );
        for (i, id) in [&id0, &id1, &id2, &id3].into_iter().enumerate() {
            engine.seed_cached_eventual_snapshot_for_test(
                id,
                test_snapshot(i as u64).into_snapshot(),
            );
        }
        assert_eq!(engine.eventual_snapshot_cache.read().len(), 4);
        let snap = hit_while_read_locked(
            &engine,
            &principal,
            &id0,
            eventual,
            "eventual hit above 75% capacity must use try_write and never block",
        )
        .await;
        assert_eq!(snap.cursor, 0);
        let (snap, _age_ms) = engine
            .select_query_snapshot_admitted(&principal, &id0, eventual)
            .await
            .unwrap();
        assert_eq!(snap.cursor, 0);
        engine.seed_cached_eventual_snapshot_for_test(&id4, test_snapshot(4).into_snapshot());
        assert!(
            engine.has_cached_eventual_snapshot_for_test(&id0),
            "hot id0 must be promoted and retained above 75% capacity"
        );
        assert!(
            !engine.has_cached_eventual_snapshot_for_test(&id1),
            "cold LRU id1 must be evicted after id0 is promoted"
        );
        assert!(engine.has_cached_eventual_snapshot_for_test(&id2));
        assert!(engine.has_cached_eventual_snapshot_for_test(&id3));
        assert!(engine.has_cached_eventual_snapshot_for_test(&id4));
    }

    #[test]
    fn eventual_bg_refresh_threshold_is_deterministic_bounded_and_staggered() {
        let max_age = Duration::from_secs(30);
        let low = max_age * 40 / 100;
        let high = max_age * 80 / 100;

        let mut distinct = std::collections::BTreeSet::new();
        let mut saw_below_half = false;
        let mut saw_above_half = false;
        for i in 0..256 {
            let id = shard_id(i);
            let t1 = eventual_bg_refresh_threshold(&id, max_age);
            let t2 = eventual_bg_refresh_threshold(&id, max_age);
            assert_eq!(t1, t2, "threshold must be deterministic for {id:?}");
            assert!(
                t1 >= low && t1 <= high && t1 < max_age,
                "threshold {t1:?} out of bounds [{low:?}, {high:?}] for {id:?}"
            );
            saw_below_half |= t1 < max_age / 2;
            saw_above_half |= t1 > max_age / 2;
            distinct.insert(t1);
        }
        assert!(
            distinct.len() >= 100,
            "expected broad stagger spread across 256 shards, got {} distinct thresholds",
            distinct.len()
        );
        assert!(saw_below_half && saw_above_half);

        // Tenant/index delimiter prevents boundary collisions.
        let a = IndexId {
            tenant: "ab".into(),
            index: "c".into(),
        };
        let b = IndexId {
            tenant: "a".into(),
            index: "bc".into(),
        };
        assert_ne!(
            eventual_bg_refresh_threshold(&a, max_age),
            eventual_bg_refresh_threshold(&b, max_age)
        );
    }

    #[tokio::test]
    async fn eventual_bg_refresh_respects_min_max_age_guard_and_records_metrics() {
        use crate::metadata::Metadata as _;
        let metadata = Arc::new(MemoryMetadata::default());
        let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        let engine = Engine::new(metadata.clone(), blobs);
        let id = shard_id(7);
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        metadata.create_index(&id, &schema).await.unwrap();

        let epoch = engine.current_index_eviction_epoch(&id);
        // max_age < 200ms must never schedule background refresh even when elapsed == max_age.
        engine.maybe_schedule_eventual_bg_refresh(
            &id,
            Duration::from_millis(199),
            Duration::from_millis(199),
            epoch,
        );
        // elapsed strictly below this shard's stagger threshold must not schedule.
        let max_age = Duration::from_secs(10);
        let threshold = eventual_bg_refresh_threshold(&id, max_age);
        engine.maybe_schedule_eventual_bg_refresh(
            &id,
            threshold.saturating_sub(Duration::from_millis(1)),
            max_age,
            epoch,
        );
        for _ in 0..16 {
            tokio::task::yield_now().await;
        }
        let encoded = String::from_utf8(engine.metrics.encode_for_test().unwrap()).unwrap();
        assert!(encoded.contains("s3search_eventual_bg_refresh_total{outcome=\"attempt\"} 0\n"));

        // At threshold with valid epoch, refresh runs and records attempt + ok.
        engine.maybe_schedule_eventual_bg_refresh(&id, threshold, max_age, epoch);
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if engine.has_cached_eventual_snapshot_for_test(&id)
                    && engine.eventual_snapshot_bg_inflight.lock().is_empty()
                {
                    let encoded =
                        String::from_utf8(engine.metrics.encode_for_test().unwrap()).unwrap();
                    if encoded.contains("s3search_eventual_bg_refresh_total{outcome=\"ok\"} 1\n") {
                        break;
                    }
                }
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("background refresh should complete and record ok");
        assert!(engine.has_cached_eventual_snapshot_for_test(&id));
        let encoded = String::from_utf8(engine.metrics.encode_for_test().unwrap()).unwrap();
        assert!(encoded.contains("s3search_eventual_bg_refresh_total{outcome=\"attempt\"} 1\n"));
        assert!(encoded.contains("s3search_eventual_bg_refresh_total{outcome=\"ok\"} 1\n"));
        assert!(encoded.contains("s3search_eventual_bg_refresh_total{outcome=\"error\"} 0\n"));
        assert!(encoded.contains("s3search_eventual_bg_refresh_total{outcome=\"fenced\"} 0\n"));
        assert!(encoded.contains("s3search_eventual_bg_refresh_total{outcome=\"superseded\"} 0\n"));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn eventual_bg_refresh_outcomes_distinguish_post_io_fenced_and_superseded() {
        use crate::metadata::Metadata as _;
        let metadata = Arc::new(BarrierMetadata::new(1, 0));
        let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        let engine = Engine::new(metadata.clone(), blobs);
        let id = shard_id(42);
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        metadata.create_index(&id, &schema).await.unwrap();

        let max_age = Duration::from_secs(10);
        let threshold = eventual_bg_refresh_threshold(&id, max_age);
        let initial_epoch = engine.current_index_eviction_epoch(&id);

        // Post-I/O eviction mismatch must record `fenced`, not `ok`.
        engine.maybe_schedule_eventual_bg_refresh(&id, threshold, max_age, initial_epoch);
        tokio::time::timeout(Duration::from_secs(5), metadata.snapshot_entered.notified())
            .await
            .expect("background refresh should enter snapshot()");
        engine.evict_retired_physical_index_cache(&id);
        metadata.snapshot_release.notify_one();
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if engine.eventual_snapshot_bg_inflight.lock().is_empty() {
                    let encoded =
                        String::from_utf8(engine.metrics.encode_for_test().unwrap()).unwrap();
                    if encoded
                        .contains("s3search_eventual_bg_refresh_total{outcome=\"fenced\"} 1\n")
                    {
                        break;
                    }
                }
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("post-I/O evicted background refresh should finish and record fenced");
        assert!(
            !engine.has_cached_eventual_snapshot_for_test(&id),
            "post-eviction background refresh must not populate eventual_snapshot_cache"
        );
        let encoded = String::from_utf8(engine.metrics.encode_for_test().unwrap()).unwrap();
        assert!(
            encoded.contains("s3search_eventual_bg_refresh_total{outcome=\"attempt\"} 1\n"),
            "{encoded}"
        );
        assert!(
            encoded.contains("s3search_eventual_bg_refresh_total{outcome=\"fenced\"} 1\n"),
            "post-I/O eviction mismatch must count as fenced: {encoded}"
        );
        assert!(
            encoded.contains("s3search_eventual_bg_refresh_total{outcome=\"ok\"} 0\n"),
            "post-I/O eviction mismatch must not count as ok: {encoded}"
        );
        assert!(
            encoded.contains("s3search_eventual_bg_refresh_total{outcome=\"superseded\"} 0\n"),
            "{encoded}"
        );
        assert!(
            encoded.contains("s3search_eventual_bg_refresh_total{outcome=\"error\"} 0\n"),
            "{encoded}"
        );

        // Older-cursor rejection from `put_if_not_older` must record `superseded`, not `ok`.
        let post_evict_epoch = engine.current_index_eviction_epoch(&id);
        assert_ne!(initial_epoch, post_evict_epoch);
        engine
            .eventual_snapshot_cache
            .write()
            .put(id.clone(), (std::time::Instant::now(), test_snapshot(5)));
        engine.maybe_schedule_eventual_bg_refresh(&id, threshold, max_age, post_evict_epoch);
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if engine.eventual_snapshot_bg_inflight.lock().is_empty() {
                    let encoded =
                        String::from_utf8(engine.metrics.encode_for_test().unwrap()).unwrap();
                    if encoded
                        .contains("s3search_eventual_bg_refresh_total{outcome=\"superseded\"} 1\n")
                    {
                        break;
                    }
                }
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("older-cursor background refresh should finish and record superseded");
        assert_eq!(
            engine
                .eventual_snapshot_cache
                .read()
                .peek(&id)
                .unwrap()
                .1
                .cursor,
            5,
            "older metadata snapshot must not overwrite newer cached cursor"
        );
        let encoded = String::from_utf8(engine.metrics.encode_for_test().unwrap()).unwrap();
        assert!(
            encoded.contains("s3search_eventual_bg_refresh_total{outcome=\"attempt\"} 2\n"),
            "{encoded}"
        );
        assert!(
            encoded.contains("s3search_eventual_bg_refresh_total{outcome=\"fenced\"} 1\n"),
            "{encoded}"
        );
        assert!(
            encoded.contains("s3search_eventual_bg_refresh_total{outcome=\"superseded\"} 1\n"),
            "older-cursor rejection must count as superseded: {encoded}"
        );
        assert!(
            encoded.contains("s3search_eventual_bg_refresh_total{outcome=\"ok\"} 0\n"),
            "older-cursor rejection must not count as ok: {encoded}"
        );
        assert!(
            encoded.contains("s3search_eventual_bg_refresh_total{outcome=\"error\"} 0\n"),
            "{encoded}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cached_eventual_snapshot_cuts_schedules_bg_refresh_after_releasing_read_lock() {
        use crate::metadata::Metadata as _;
        let metadata = Arc::new(MemoryMetadata::default());
        let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        let engine = Arc::new(
            Engine::new(metadata.clone(), blobs)
                .with_checkpoint_cache(1024 * 1024)
                .with_eventual_snapshot_cache_entries(16),
        );
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        let fresh_id = shard_id(10);
        let due_id = shard_id(11);
        let stale_id = shard_id(12);
        for id in [&fresh_id, &due_id, &stale_id] {
            metadata.create_index(id, &schema).await.unwrap();
        }

        let max_staleness_ms = 10_000u64;
        let max_age = Duration::from_millis(max_staleness_ms);
        let now = std::time::Instant::now();
        let due_age = eventual_bg_refresh_threshold(&due_id, max_age) + Duration::from_millis(50);
        {
            let mut cache = engine.eventual_snapshot_cache.write();
            cache.put(fresh_id.clone(), (now, test_snapshot(1)));
            cache.put(due_id.clone(), (now - due_age, test_snapshot(2)));
            cache.put(
                stale_id.clone(),
                (now - (max_age + Duration::from_secs(1)), test_snapshot(3)),
            );
        }

        // Prove eventual_snapshot_cache.read() is already released before scheduling starts.
        let mut write_unlocked_before_schedule = false;
        let cuts = engine.cached_eventual_snapshot_cuts_with_hook(
            &[fresh_id.clone(), due_id.clone(), stale_id.clone()],
            max_staleness_ms,
            || {
                write_unlocked_before_schedule =
                    engine.eventual_snapshot_cache.try_write().is_some();
            },
        );
        assert_eq!(cuts.len(), 3);
        assert!(
            write_unlocked_before_schedule,
            "eventual_snapshot_cache read lock must be dropped before scheduling background refresh"
        );

        for _ in 0..256 {
            let encoded = String::from_utf8(engine.metrics.encode_for_test().unwrap()).unwrap();
            if encoded.contains("s3search_eventual_bg_refresh_total{outcome=\"superseded\"} 1\n")
                && engine.eventual_snapshot_bg_inflight.lock().is_empty()
            {
                break;
            }
            tokio::task::yield_now().await;
        }
        let encoded = String::from_utf8(engine.metrics.encode_for_test().unwrap()).unwrap();
        assert!(
            encoded.contains("s3search_eventual_bg_refresh_total{outcome=\"attempt\"} 1\n"),
            "only the fresh shard past its stagger threshold should schedule bg refresh: {encoded}"
        );
        assert!(
            encoded.contains("s3search_eventual_bg_refresh_total{outcome=\"superseded\"} 1\n"),
            "older metadata cursor rejected by put_if_not_older should count as superseded: {encoded}"
        );
        assert!(
            encoded.contains("s3search_eventual_bg_refresh_total{outcome=\"ok\"} 0\n"),
            "superseded bg refresh must not count as ok: {encoded}"
        );
        // Stale shard must remain absent from cache after cut inspection.
        assert_eq!(
            engine
                .eventual_snapshot_cache
                .read()
                .peek(&stale_id)
                .unwrap()
                .1
                .cursor,
            3
        );
        // Fresh shard below threshold must not have been refreshed either.
        assert_eq!(
            engine
                .eventual_snapshot_cache
                .read()
                .peek(&fresh_id)
                .unwrap()
                .1
                .cursor,
            1
        );
        // Due shard was refreshed from metadata (cursor 0).
        assert_eq!(
            engine
                .eventual_snapshot_cache
                .read()
                .peek(&due_id)
                .unwrap()
                .1
                .cursor,
            2,
            "put_if_not_older must preserve newer cached cursor 2 over empty metadata cursor 0"
        );
    }

    #[test]
    fn eventual_snapshot_content_epoch_tracks_cut_changes_and_evictions() {
        let mut cache = EventualSnapshotCache::with_capacity(2);
        let base_epoch = cache.content_epoch();
        let make_snap = |generation: u64, cursor: u64, wal_seq: Option<u64>| {
            let wal = wal_seq
                .map(|seq| {
                    vec![crate::model::WalRef {
                        object: crate::model::ObjectRef {
                            key: format!("wal/{seq}"),
                            sha256: "0".repeat(64),
                            bytes: 1,
                        },
                        token: crate::model::CommitToken {
                            first_sequence: seq,
                            last_sequence: seq,
                        },
                        request_id: format!("req-{seq}"),
                        digest: "0".repeat(64),
                        slot: None,
                    }]
                })
                .unwrap_or_default();
            CachedSnapshot::new(Snapshot {
                wal_floor: 0,
                schema: IndexSchema {
                    version: FORMAT_VERSION,
                    dimension: 4,
                    metric: Metric::Cosine,
                },
                cursor,
                wal,
                manifest: Some(crate::model::ManifestRef {
                    format_version: FORMAT_VERSION,
                    generation,
                    indexed_through: cursor.saturating_sub(u64::from(wal_seq.is_some())),
                    object: crate::model::ObjectRef {
                        key: format!("m/{generation}"),
                        sha256: "0".repeat(64),
                        bytes: 1,
                    },
                }),
                slot_cut: None,
            })
        };
        let id_a = IndexId {
            tenant: "t".into(),
            index: "a".into(),
        };
        let id_b = IndexId {
            tenant: "t".into(),
            index: "b".into(),
        };
        let id_c = IndexId {
            tenant: "t".into(),
            index: "c".into(),
        };
        let t0 = std::time::Instant::now();

        // New insert bumps epoch.
        assert!(cache.put_if_not_older(id_a.clone(), (t0, make_snap(1, 5, None))));
        let e1 = cache.content_epoch();
        assert!(e1 > base_epoch);

        // Confirming identical unchanged cut refreshes timestamp without bumping epoch.
        assert!(cache.put_if_not_older(
            id_a.clone(),
            (t0 + Duration::from_secs(1), make_snap(1, 5, None))
        ));
        assert_eq!(cache.content_epoch(), e1);

        // Changing cursor / WAL dirtiness / generation bumps epoch.
        assert!(cache.put_if_not_older(id_a.clone(), (t0, make_snap(1, 6, None))));
        let e2 = cache.content_epoch();
        assert!(e2 > e1);
        assert!(cache.put_if_not_older(id_a.clone(), (t0, make_snap(1, 6, Some(7)))));
        let e3 = cache.content_epoch();
        assert!(e3 > e2);
        assert!(cache.put_if_not_older(id_a.clone(), (t0, make_snap(2, 6, None))));
        let e4 = cache.content_epoch();
        assert!(e4 > e3);

        // Filling to cap then evicting LRU bumps epoch.
        assert!(cache.put_if_not_older(id_b, (t0, make_snap(1, 1, None))));
        let e5 = cache.content_epoch();
        assert!(e5 > e4);
        assert!(cache.put_if_not_older(id_c, (t0, make_snap(1, 1, None))));
        let e6 = cache.content_epoch();
        assert!(e6 > e5);

        // Backdate and clear bump epoch.
        cache.backdate_timestamps(Duration::from_secs(5));
        let e7 = cache.content_epoch();
        assert!(e7 > e6);
        cache.clear();
        assert!(cache.content_epoch() > e7);
    }

    #[test]
    fn verify_group_directory_member_cuts_single_lock_no_bg_refresh() {
        let metadata = Arc::new(MemoryMetadata::default());
        let store = Arc::new(InMemory::new());
        let blobs = Arc::new(ObjectStoreBlob::new(store));
        let engine = Engine::new(metadata, blobs)
            .with_checkpoint_cache(4 * 1024 * 1024)
            .with_eventual_snapshot_cache_entries(16);
        let shards: Vec<IndexId> = (0..4)
            .map(|i| IndexId {
                tenant: "tenant-cert".into(),
                index: format!("shard-{i}"),
            })
            .collect();
        let make_snap = |generation: u64, cursor: u64, indexed_through: u64| Snapshot {
            wal_floor: 0,
            schema: IndexSchema {
                version: FORMAT_VERSION,
                dimension: 4,
                metric: Metric::Cosine,
            },
            cursor,
            wal: Vec::new(),
            manifest: Some(crate::model::ManifestRef {
                format_version: FORMAT_VERSION,
                generation,
                indexed_through,
                object: crate::model::ObjectRef {
                    key: format!("m/{generation}"),
                    sha256: "0".repeat(64),
                    bytes: 1,
                },
            }),
            slot_cut: None,
        };
        let t_old = std::time::Instant::now() - Duration::from_secs(15);
        let t_new = std::time::Instant::now();
        {
            let mut cache = engine.eventual_snapshot_cache.write();
            cache.put(
                shards[0].clone(),
                (t_old, CachedSnapshot::new(make_snap(1, 2, 2))),
            );
            cache.put(
                shards[1].clone(),
                (t_new, CachedSnapshot::new(make_snap(1, 2, 2))),
            );
            cache.put(
                shards[2].clone(),
                (t_new, CachedSnapshot::new(make_snap(1, 3, 2))),
            );
            cache.put(
                shards[3].clone(),
                (t_new, CachedSnapshot::new(make_snap(1, 2, 2))),
            );
        }
        let members: Vec<crate::checkpoint::MemberShardSummaryInput> = (0..4)
            .map(|i| crate::checkpoint::MemberShardSummaryInput {
                shard: i as u16,
                generation: 1,
                covered_wal_position: 2,
                has_delta_overlay: false,
                page_filter: Some(s3v_format::checkpoint::PageFilter::default()),
                filter_hints: Some(s3v_index::centroid_blocks::ClusterFilterHints::default()),
            })
            .collect();
        let binding =
            crate::checkpoint::GroupDirectoryBinding::new("tenant-cert", "logical", 4, None, None);
        let dir = crate::checkpoint::build_group_directory(binding, 2, &members, 1_000).unwrap();

        let (certs, oldest) = engine.verify_group_directory_member_cuts(&shards, &dir, 30_000);
        assert_eq!(certs.len(), 2);
        assert!(certs[0].verified);
        assert_eq!(certs[0].oldest_fetched_at, Some(t_old));
        // Shard 2 has cursor=3 > indexed_through=2 (WAL-dirty), so group 1 must be unverified.
        assert!(!certs[1].verified);
        assert_eq!(certs[1].oldest_fetched_at, None);
        assert_eq!(oldest, Some(t_old));
        // Must not schedule any background refresh during read-lock verification.
        assert!(engine.eventual_snapshot_bg_inflight.lock().is_empty());
    }

    #[tokio::test]
    async fn freshness_proof_selection_counts_only_expired_members_as_verified() {
        use crate::checkpoint::snapshot_freshness::{
            ChangedShardBitmap, FreshnessBinding, VerifiedIndexFreshnessProof,
        };
        use crate::metadata::Metadata;
        use s3v_format::ShardBitSet;

        let metadata = Arc::new(MemoryMetadata::default());
        let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        let metrics = Arc::new(crate::metrics::Metrics::default());
        let engine = Engine::with_limits_and_metrics(
            metadata.clone(),
            blobs,
            EngineLimits::default(),
            metrics.clone(),
        )
        .unwrap()
        .with_checkpoint_cache(4 * 1024 * 1024);
        let principal = Principal::local("tenant-l2".into()).unwrap();
        let schema = crate::model::IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Cosine,
        };
        let shards = [
            IndexId {
                tenant: "tenant-l2".into(),
                index: "s0".into(),
            },
            IndexId {
                tenant: "tenant-l2".into(),
                index: "s1".into(),
            },
        ];
        for s in &shards {
            metadata.create_index(s, &schema).await.unwrap();
        }
        let make_snap = |gen_num: u64, cursor: u64, indexed_through: u64| Snapshot {
            wal_floor: 0,
            schema: schema.clone(),
            manifest: Some(ManifestRef {
                format_version: FORMAT_VERSION,
                generation: gen_num,
                indexed_through,
                object: crate::model::ObjectRef {
                    key: format!("v1/m/{gen_num}"),
                    bytes: 16,
                    sha256: "0".repeat(64),
                },
            }),
            cursor,
            wal: Vec::new(),
            slot_cut: None,
        };
        let now = std::time::Instant::now();
        {
            let mut cache = engine.eventual_snapshot_cache.write();
            // Shard 0 is expired (10s old); shard 1 is fresh (0s old).
            cache.put(
                shards[0].clone(),
                (
                    now - Duration::from_secs(10),
                    CachedSnapshot::new(make_snap(1, 2, 2)),
                ),
            );
            cache.put(
                shards[1].clone(),
                (now, CachedSnapshot::new(make_snap(1, 2, 2))),
            );
        }
        let binding = FreshnessBinding::new("tenant-l2", "logical", 2, None, None);
        let bitmap = Arc::new(
            ChangedShardBitmap::new(
                binding.clone(),
                1,
                ShardBitSet::new(2),
                vec![1, 1],
                vec![2, 2],
            )
            .unwrap(),
        );
        let proof = VerifiedIndexFreshnessProof {
            verified_at: now,
            binding,
            incarnation: "logical:1".into(),
            epoch: 1,
            bitmap_ref: crate::model::ObjectRef {
                key: format!(
                    "v1/tenants/tenant-l2/indexes/logical/snapshot-freshness/bitmaps/{:020}/{}",
                    1u64,
                    uuid::Uuid::new_v4()
                ),
                bytes: 64,
                sha256: "a".repeat(64),
            },
            bitmap,
        };
        let consistency = ReadConsistency::Eventual {
            max_staleness_ms: 1_000,
        };
        let _ = engine
            .select_query_snapshot_admitted_with_freshness_proof(
                &principal,
                &shards[0],
                0,
                consistency,
                Some(&proof),
            )
            .await
            .unwrap();
        let _ = engine
            .select_query_snapshot_admitted_with_freshness_proof(
                &principal,
                &shards[1],
                1,
                consistency,
                Some(&proof),
            )
            .await
            .unwrap();
        let rendered = metrics.render_prometheus_text().unwrap();
        assert!(
            rendered.contains("s3search_index_freshness_shards_total{outcome=\"verified\"} 1\n"),
            "only the expired member should be counted as proof-verified, got:\n{rendered}"
        );
    }

    #[tokio::test]
    async fn fresh_cached_snapshot_skips_mismatched_proof_without_observing_verdict() {
        use crate::checkpoint::snapshot_freshness::{
            ChangedShardBitmap, FreshnessBinding, VerifiedIndexFreshnessProof,
        };
        use crate::metadata::Metadata;
        use crate::model::{ManifestRef, Metric};
        use s3v_format::ShardBitSet;

        let metadata = Arc::new(MemoryMetadata::default());
        let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        let metrics = Arc::new(crate::metrics::Metrics::default());
        let engine = Engine::with_limits_and_metrics(
            metadata.clone(),
            blobs,
            EngineLimits::default(),
            metrics.clone(),
        )
        .unwrap()
        .with_checkpoint_cache(4 * 1024 * 1024);
        let principal = Principal::local("tenant-fresh".into()).unwrap();
        let schema = crate::model::IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Cosine,
        };
        let shard = IndexId {
            tenant: "tenant-fresh".into(),
            index: "s0".into(),
        };
        metadata.create_index(&shard, &schema).await.unwrap();
        let snap = Snapshot {
            wal_floor: 0,
            schema,
            manifest: Some(ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 1,
                object: crate::model::ObjectRef {
                    key: "v1/m/1".into(),
                    bytes: 16,
                    sha256: "0".repeat(64),
                },
            }),
            cursor: 2,
            wal: Vec::new(),
            slot_cut: None,
        };
        let now = std::time::Instant::now();
        engine
            .eventual_snapshot_cache
            .write()
            .put(shard.clone(), (now, CachedSnapshot(Arc::new(snap))));
        let binding = FreshnessBinding::new("tenant-fresh", "logical", 1, None, None);
        // Mark shard 0 active in the proof (mismatched / dirty proof) while cache entry is fresh.
        let mut active = ShardBitSet::new(1);
        active.insert(0);
        let bitmap = Arc::new(
            ChangedShardBitmap::new(binding.clone(), 1, active, vec![9], vec![9]).unwrap(),
        );
        let proof = VerifiedIndexFreshnessProof {
            verified_at: now,
            binding,
            incarnation: "logical:1".into(),
            epoch: 1,
            bitmap_ref: crate::model::ObjectRef {
                key: format!(
                    "v1/tenants/tenant-fresh/indexes/logical/snapshot-freshness/bitmaps/{:020}/{}",
                    1u64,
                    uuid::Uuid::new_v4()
                ),
                bytes: 64,
                sha256: "a".repeat(64),
            },
            bitmap,
        };
        let (selected, _age_ms, verified_expired) = engine
            .select_query_snapshot_admitted_with_freshness_proof_detailed(
                &principal,
                &shard,
                0,
                ReadConsistency::Eventual {
                    max_staleness_ms: 1_000,
                },
                Some(&proof),
            )
            .await
            .unwrap();
        assert_eq!(selected.cursor, 2);
        assert!(
            !verified_expired,
            "fresh cache hit must not report verified_expired"
        );
        let rendered = metrics.render_prometheus_text().unwrap();
        let nonzero: Vec<&str> = rendered
            .lines()
            .filter(|l| {
                l.starts_with("s3search_index_freshness_shards_total{") && !l.ends_with(" 0")
            })
            .collect();
        assert!(
            nonzero.is_empty(),
            "fresh cache hit must skip proof verification and emit 0 freshness shard observations, got: {nonzero:?}"
        );
    }

    #[tokio::test]
    async fn shards_filter_definitely_empty_cached_eventual_batch_covers_fresh_proof_dirty_and_nonempty()
     {
        use crate::checkpoint::snapshot_freshness::{
            ChangedShardBitmap, FreshnessBinding, VerifiedIndexFreshnessProof,
        };
        use crate::model::{Document, Metric, Mutation};
        use crate::query::Filter;
        use s3v_format::ShardBitSet;
        use std::collections::BTreeMap;

        let metadata = Arc::new(MemoryMetadata::default());
        let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new())));
        let metrics = Arc::new(crate::metrics::Metrics::default());
        let hier_opts = s3v_index::HierarchicalTrainingOptions {
            target_posting_bytes: 4_096,
            l0_clusters: 1,
            l1_per_l0: 1,
            samples_per_centroid: 16,
            seed: 42,
            ..Default::default()
        };
        let engine = Engine::with_limits_and_metrics(
            metadata,
            blobs,
            EngineLimits::default(),
            metrics.clone(),
        )
        .unwrap()
        .with_checkpoint_cache(16 * 1024 * 1024)
        .with_shared_checkpoint_loads(true)
        .with_hierarchical_ivf(hier_opts)
        .unwrap()
        .with_centroid_probes(64)
        .with_exrabitq4_compact_candidates(Some(64), true);

        let principal = Principal::local("tenant-batch-filter".into()).unwrap();
        let schema = crate::model::IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        let shards: Vec<IndexId> = (0..4)
            .map(|i| IndexId {
                tenant: principal.tenant().to_owned(),
                index: format!("bf-s{i}"),
            })
            .collect();
        let mut snaps = Vec::with_capacity(4);
        let mut cuts = Vec::with_capacity(4);
        for (idx, shard_id) in shards.iter().enumerate() {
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
                let tag = if idx == 0 && i < 8 { "alpha" } else { "beta" };
                let vector = if idx == 0 && i < 8 {
                    vec![1.0, (i as f32) * 0.001, 0.0, 0.0]
                } else {
                    vec![0.0, 1.0, (i % 7) as f32 * 0.01, (i % 5) as f32 * 0.01]
                };
                mutations.push(Mutation::Upsert {
                    document: Document {
                        key: format!("s{idx}-doc-{i:04}"),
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
                        &format!("seed-{idx}-{chunk_idx}"),
                        chunk.to_vec(),
                    )
                    .await
                    .unwrap();
            }
            engine
                .checkpoint(&principal, shard_id, &writer, 0)
                .await
                .unwrap();
            // Warm centroid/directory cache via an initial search.
            let snap = engine.metadata.snapshot(shard_id).await.unwrap();
            let mut stage = crate::engine::VectorReadStage::default();
            let _ = engine
                .query_vector_documents_on_snapshot(
                    shard_id,
                    snap.clone(),
                    &[1.0, 0.0, 0.0, 0.0],
                    4,
                    None,
                    &mut stage,
                )
                .await
                .unwrap();
            cuts.push(snapshot_member_cut(&snap).expect("checkpointed shard has cut"));
            snaps.push(snap);
        }

        let now = std::time::Instant::now();
        let stale_at = now - Duration::from_secs(5);
        {
            let mut cache = engine.eventual_snapshot_cache.write();
            for (idx, (shard_id, snap)) in shards.iter().zip(snaps).enumerate() {
                let ts = if idx >= 2 { stale_at } else { now };
                cache.put(shard_id.clone(), (ts, CachedSnapshot(Arc::new(snap))));
            }
        }
        let expected_epoch = engine.eventual_snapshot_content_epoch();
        let binding = FreshnessBinding::new("tenant-batch-filter", "logical", 4, None, None);
        // Mark shard 3 active (dirty) in the proof; shards 0..=2 are unchanged.
        let mut active = ShardBitSet::new(4);
        active.insert(3);
        let gens: Vec<u64> = cuts.iter().map(|c| c.generation).collect();
        let wals: Vec<u64> = cuts.iter().map(|c| c.cursor).collect();
        let bitmap =
            Arc::new(ChangedShardBitmap::new(binding.clone(), 1, active, gens, wals).unwrap());
        let proof = VerifiedIndexFreshnessProof {
            verified_at: now,
            binding,
            incarnation: "logical:1".into(),
            epoch: 1,
            bitmap_ref: crate::model::ObjectRef {
                key: format!(
                    "v1/tenants/tenant-batch-filter/indexes/logical/snapshot-freshness/bitmaps/{:020}/{}",
                    1u64,
                    uuid::Uuid::new_v4()
                ),
                bytes: 64,
                sha256: "b".repeat(64),
            },
            bitmap,
        };
        let alpha_filter = Filter::Eq {
            field: "tag".into(),
            value: serde_json::json!("alpha"),
        };
        let compiled = s3v_format::checkpoint::CompiledPageFilter::compile(&alpha_filter);

        // Empty shard_indices returns empty results and current epoch.
        let (empty_epoch, _, empty_res) = engine
            .shards_filter_definitely_empty_cached_eventual_batch_with_proof(
                &shards,
                &[],
                1_000,
                &compiled,
                &alpha_filter,
                Some(&proof),
            );
        assert_eq!(empty_epoch, expected_epoch);
        assert!(empty_res.is_empty());

        // Batch check over [0, 1, 2, 3]:
        //  0: fresh non-empty -> None
        //  1: fresh proven-empty -> Some(now)
        //  2: stale proven-empty, unchanged in proof -> Some(proof.verified_at)
        //  3: stale proven-empty, active in proof -> None
        let (batch_epoch, _, res) = engine
            .shards_filter_definitely_empty_cached_eventual_batch_with_proof(
                &shards,
                &[0, 1, 2, 3],
                1_000,
                &compiled,
                &alpha_filter,
                Some(&proof),
            );
        assert_eq!(batch_epoch, expected_epoch);
        assert_eq!(res[0], None, "non-empty shard must not be excluded");
        assert_eq!(res[1], Some(now), "fresh proven-empty shard must hit");
        assert_eq!(
            res[2],
            Some(proof.verified_at),
            "stale unchanged shard must revalidate via proof"
        );
        assert_eq!(
            res[3], None,
            "stale shard marked active in proof must fail closed"
        );

        let rendered = metrics.render_prometheus_text().unwrap();
        assert!(
            rendered.contains("s3search_index_freshness_shards_total{outcome=\"verified\"} 1"),
            "expected exactly 1 proof-verified shard observation, got:\n{}",
            rendered
                .lines()
                .filter(|l| l.starts_with("s3search_index_freshness_shards_total"))
                .collect::<Vec<_>>()
                .join("\n")
        );

        // With ram_cache_enabled = false, returns all None.
        let mut disabled = engine;
        disabled.ram_cache_enabled = false;
        let (_, _, disabled_res) = disabled
            .shards_filter_definitely_empty_cached_eventual_batch_with_proof(
                &shards,
                &[0, 1, 2, 3],
                1_000,
                &compiled,
                &alpha_filter,
                Some(&proof),
            );
        assert_eq!(disabled_res, vec![None, None, None, None]);
    }
}
