use lru::LruCache;
use parking_lot::Mutex as ParkingMutex;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{
    AtomicU64, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};

pub(crate) const CLASS_COUNT: usize = 13;

const POLICY_SHARDS: usize = 16;
const SHARD_FLUSH_STRIDE: u64 = 64;
const DEFAULT_EPOCH_OBSERVATIONS: u64 = 4_096;
const DEFAULT_MAX_GHOST_ENTRIES_PER_CLASS: usize = 512;
const GHOST_STALE_EPOCHS: u32 = 8;
const EWMA_DENOM: u128 = 8;
const MIN_MARGINAL_ADVANTAGE_PCT: u128 = 120;
const REQUIRED_CONSECUTIVE_WINS: u8 = 2;
const REVERSAL_COOLDOWN_EPOCHS: u64 = 2;
const MAX_SHIFT_DIVISOR: usize = 50; // 2% of aggregate budget per epoch.
const CAND_PRESSURE_HOLD_EPOCHS: u8 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub(crate) enum CacheClass {
    Directory = 0,
    PackedPages = 1,
    PointRecords = 2,
    CentroidPages = 3,
    CompactCandidates = 4,
    CompactRerank = 5,
    HierarchicalL1 = 6,
    PostingFilters = 7,
    ColumnarIndexes = 8,
    Wal = 9,
    Replay = 10,
    DeltaOverlay = 11,
    FilteredPages = 12,
}

impl CacheClass {
    pub(crate) const ALL: [Self; CLASS_COUNT] = [
        Self::Directory,
        Self::PackedPages,
        Self::PointRecords,
        Self::CentroidPages,
        Self::CompactCandidates,
        Self::CompactRerank,
        Self::HierarchicalL1,
        Self::PostingFilters,
        Self::ColumnarIndexes,
        Self::Wal,
        Self::Replay,
        Self::DeltaOverlay,
        Self::FilteredPages,
    ];

    #[inline]
    pub(crate) const fn index(self) -> usize {
        self as usize
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(crate) const fn from_index(idx: usize) -> Option<Self> {
        if idx < CLASS_COUNT {
            Some(Self::ALL[idx])
        } else {
            None
        }
    }

    #[inline]
    pub(crate) const fn is_probationary(self) -> bool {
        matches!(self, Self::HierarchicalL1 | Self::PostingFilters)
    }

    #[inline]
    pub(crate) const fn is_metadata_tier(self) -> bool {
        matches!(
            self,
            Self::Directory | Self::HierarchicalL1 | Self::PostingFilters | Self::ColumnarIndexes
        )
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AdaptivePoolPolicyStats {
    pub epoch: u64,
    pub rerank_floor_bytes: usize,
    pub candidates_ceiling_bytes: usize,
    pub metadata_ceiling_bytes: usize,
    pub rerank_target_bytes: usize,
    pub candidates_target_bytes: usize,
    pub cand_pressure_hold_epochs: u64,
}

#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CachePolicySnapshot {
    pub epoch: u64,
    pub targets: [usize; CLASS_COUNT],
    pub rerank_floor: usize,
    pub metadata_ceiling: usize,
    pub candidates_ceiling: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GhostEntry {
    pub fingerprint: u64,
    pub tenant_fingerprint: u64,
    pub charge: u32,
    pub estimated_work: u32,
    pub epoch: u32,
    pub from_rejection: bool,
}

pub(crate) struct BoundedGhostHistory {
    max_entries: usize,
    max_charge_bytes: usize,
    total_charge_bytes: usize,
    entries: LruCache<u64, GhostEntry>,
}

impl BoundedGhostHistory {
    pub(crate) fn new(max_entries: usize, max_charge_bytes: usize) -> Self {
        let cap = NonZeroUsize::new(max_entries.max(1)).expect("non-zero ghost capacity");
        Self {
            max_entries,
            max_charge_bytes,
            total_charge_bytes: 0,
            entries: LruCache::new(cap),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn total_charge_bytes(&self) -> usize {
        self.total_charge_bytes
    }

    pub(crate) fn record(&mut self, mut entry: GhostEntry) {
        if self.max_entries == 0 || self.max_charge_bytes == 0 || entry.charge == 0 {
            return;
        }
        let entry_charge = entry.charge as usize;
        if entry_charge > self.max_charge_bytes {
            return;
        }
        if let Some(old) = self.entries.pop(&entry.fingerprint) {
            self.total_charge_bytes = self.total_charge_bytes.saturating_sub(old.charge as usize);
            // Preserve a still-valid genuine eviction ghost (including its original epoch and
            // charge) instead of downgrading or refreshing it with a soft rejection ghost. Allow
            // an expired eviction ghost to be replaced by the new rejection ghost.
            if old.tenant_fingerprint == entry.tenant_fingerprint
                && !old.from_rejection
                && entry.from_rejection
                && entry.epoch.saturating_sub(old.epoch) <= GHOST_STALE_EPOCHS
            {
                entry = old;
            }
        }
        let entry_charge = entry.charge as usize;
        while self.entries.len() >= self.max_entries
            || self.total_charge_bytes.saturating_add(entry_charge) > self.max_charge_bytes
        {
            let Some((_, evicted)) = self.entries.pop_lru() else {
                break;
            };
            self.total_charge_bytes = self
                .total_charge_bytes
                .saturating_sub(evicted.charge as usize);
        }
        if self.entries.len() < self.max_entries
            && self.total_charge_bytes.saturating_add(entry_charge) <= self.max_charge_bytes
        {
            self.total_charge_bytes = self.total_charge_bytes.saturating_add(entry_charge);
            self.entries.put(entry.fingerprint, entry);
        }
    }

    pub(crate) fn pop_if_match(
        &mut self,
        fingerprint: u64,
        tenant_fingerprint: u64,
        current_epoch: u32,
    ) -> Option<GhostEntry> {
        let existing = self.entries.peek(&fingerprint).copied()?;
        if existing.tenant_fingerprint != tenant_fingerprint {
            return None;
        }
        let removed = self.entries.pop(&fingerprint)?;
        self.total_charge_bytes = self
            .total_charge_bytes
            .saturating_sub(removed.charge as usize);
        if current_epoch.saturating_sub(removed.epoch) <= GHOST_STALE_EPOCHS {
            Some(removed)
        } else {
            None
        }
    }
}

struct ClassGhostSlot {
    len_hint: AtomicUsize,
    inner: ParkingMutex<BoundedGhostHistory>,
}

impl ClassGhostSlot {
    fn new(max_entries: usize, max_charge_bytes: usize) -> Self {
        Self {
            len_hint: AtomicUsize::new(0),
            inner: ParkingMutex::new(BoundedGhostHistory::new(max_entries, max_charge_bytes)),
        }
    }

    #[inline]
    fn len_hint(&self) -> usize {
        self.len_hint.load(Relaxed)
    }

    fn record(&self, entry: GhostEntry) {
        let Some(mut guard) = self.inner.try_lock() else {
            return;
        };
        guard.record(entry);
        self.len_hint.store(guard.len(), Release);
    }

    fn try_pop_if_match(
        &self,
        fingerprint: u64,
        tenant_fingerprint: u64,
        current_epoch: u32,
    ) -> Option<GhostEntry> {
        if self.len_hint.load(Relaxed) == 0 {
            return None;
        }
        let mut guard = self.inner.try_lock()?;
        let popped = guard.pop_if_match(fingerprint, tenant_fingerprint, current_epoch);
        self.len_hint.store(guard.len(), Release);
        popped
    }
}

#[derive(Default)]
struct ShardClassCounters {
    hits: AtomicU64,
    hit_work_us: AtomicU64,
    hit_bytes: AtomicU64,
    misses: AtomicU64,
    ghost_hits: AtomicU64,
    ghost_hit_work_us: AtomicU64,
    ghost_hit_bytes: AtomicU64,
    rejection_ghost_hit_work_us: AtomicU64,
    rejection_ghost_hit_bytes: AtomicU64,
    rejections: AtomicU64,
}

#[inline]
fn record_ghost_hit(c: &ShardClassCounters, entry: GhostEntry) {
    if entry.from_rejection {
        c.rejection_ghost_hit_work_us
            .fetch_add(u64::from(entry.estimated_work), Relaxed);
        c.rejection_ghost_hit_bytes
            .fetch_add(u64::from(entry.charge), Relaxed);
    } else {
        c.ghost_hits.fetch_add(1, Relaxed);
        c.ghost_hit_work_us
            .fetch_add(u64::from(entry.estimated_work), Relaxed);
        c.ghost_hit_bytes
            .fetch_add(u64::from(entry.charge), Relaxed);
    }
}

#[repr(align(64))]
struct PolicyShard {
    obs: AtomicU64,
    classes: [ShardClassCounters; CLASS_COUNT],
}

impl Default for PolicyShard {
    fn default() -> Self {
        Self {
            obs: AtomicU64::new(0),
            classes: std::array::from_fn(|_| ShardClassCounters::default()),
        }
    }
}

#[derive(Clone, Copy, Default)]
struct ClassTotals {
    hits: u64,
    hit_work_us: u64,
    misses: u64,
    ghost_hits: u64,
    ghost_hit_work_us: u64,
    ghost_hit_bytes: u64,
    rejection_ghost_hit_work_us: u64,
    rejection_ghost_hit_bytes: u64,
    rejections: u64,
}

struct PolicyEngineState {
    epoch: u64,
    targets: [usize; CLASS_COUNT],
    min_floors: [usize; CLASS_COUNT],
    rerank_floor: usize,
    metadata_ceiling: usize,
    candidates_ceiling: usize,
    prev_totals: [ClassTotals; CLASS_COUNT],
    prev_hydration_pressure: [u64; CLASS_COUNT],
    cand_pressure_hold_epochs: u8,
    prev_rerank_active: bool,
    ewma_benefit: [u128; CLASS_COUNT],
    probation_streak: [u8; CLASS_COUNT],
    pending_winner: Option<CacheClass>,
    consecutive_wins: u8,
    last_gain_epoch: [Option<u64>; CLASS_COUNT],
    last_loss_epoch: [Option<u64>; CLASS_COUNT],
}

pub(crate) struct AdaptivePoolPolicy {
    limit: usize,
    epoch_observations: u64,
    epoch: AtomicU64,
    pending_obs: AtomicU64,
    published_rerank_floor: AtomicUsize,
    published_metadata_ceiling: AtomicUsize,
    published_candidates_ceiling: AtomicUsize,
    dir_bytes: Arc<AtomicUsize>,
    class_resident_bytes: [AtomicUsize; CLASS_COUNT],
    hydration_pressure: [AtomicU64; CLASS_COUNT],
    shards: [PolicyShard; POLICY_SHARDS],
    ghosts: [ClassGhostSlot; CLASS_COUNT],
    recompute_lock: ParkingMutex<()>,
    state: ParkingMutex<PolicyEngineState>,
}

#[inline]
pub(crate) fn metadata_ceiling_default(limit: usize) -> usize {
    (limit / 8)
        .saturating_mul(3)
        .saturating_add(((limit % 8) * 3) / 8)
}

#[inline]
pub(crate) fn rerank_floor_default(limit: usize) -> usize {
    limit / 4
}

#[inline]
pub(crate) fn tenant_fingerprint(tenant: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &b in tenant.as_bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

#[inline]
pub(crate) fn estimate_work_us(class: CacheClass, bytes: usize) -> u32 {
    let (rtt_us, decode_divisor): (u64, u64) = match class {
        CacheClass::Directory => (2_000, 256),
        CacheClass::PackedPages => (4_000, 64),
        CacheClass::PointRecords => (1_200, 128),
        CacheClass::CentroidPages => (4_000, 96),
        CacheClass::CompactCandidates => (4_000, 96),
        CacheClass::CompactRerank => (4_000, 48),
        CacheClass::HierarchicalL1 => (2_000, 192),
        CacheClass::PostingFilters => (2_000, 256),
        CacheClass::ColumnarIndexes => (2_500, 128),
        CacheClass::Wal => (3_000, 96),
        CacheClass::Replay => (3_500, 64),
        CacheClass::DeltaOverlay => (3_000, 96),
        CacheClass::FilteredPages => (3_000, 96),
    };
    let transfer_decode_us = (bytes as u64) / decode_divisor.max(1);
    let total = rtt_us.saturating_add(transfer_decode_us).max(1);
    total.min(u64::from(u32::MAX)) as u32
}

fn initial_targets_and_floors(limit: usize) -> ([usize; CLASS_COUNT], [usize; CLASS_COUNT]) {
    let mut targets = [0usize; CLASS_COUNT];
    let mut floors = [0usize; CLASS_COUNT];
    if limit == 0 {
        return (targets, floors);
    }
    let meta_cap = metadata_ceiling_default(limit);
    let dir_target = meta_cap / 2;
    let l1_target = meta_cap / 3;
    let filter_target = meta_cap / 12;
    let col_target = meta_cap
        .saturating_sub(dir_target)
        .saturating_sub(l1_target)
        .saturating_sub(filter_target);

    let rerank_target = rerank_floor_default(limit);
    let bulk_budget = limit.saturating_sub(meta_cap).saturating_sub(rerank_target);
    let cand_target = (bulk_budget / 8).saturating_mul(3);
    let packed_target = bulk_budget / 6;
    let wal_target = bulk_budget / 8;
    let point_target = bulk_budget / 16;
    let centroid_target = bulk_budget / 16;
    let overlay_target = bulk_budget / 16;
    let filtered_target = bulk_budget / 16;
    let replay_target = 0;

    targets[CacheClass::Directory.index()] = dir_target;
    targets[CacheClass::HierarchicalL1.index()] = l1_target;
    targets[CacheClass::PostingFilters.index()] = filter_target;
    targets[CacheClass::ColumnarIndexes.index()] = col_target;
    targets[CacheClass::CompactRerank.index()] = rerank_target;
    targets[CacheClass::CompactCandidates.index()] = cand_target;
    targets[CacheClass::PackedPages.index()] = packed_target;
    targets[CacheClass::Wal.index()] = wal_target;
    targets[CacheClass::PointRecords.index()] = point_target;
    targets[CacheClass::CentroidPages.index()] = centroid_target;
    targets[CacheClass::DeltaOverlay.index()] = overlay_target;
    targets[CacheClass::FilteredPages.index()] = filtered_target;
    targets[CacheClass::Replay.index()] = replay_target;

    let assigned: usize = targets.iter().sum();
    let remainder = limit.saturating_sub(assigned);
    targets[CacheClass::CompactCandidates.index()] =
        targets[CacheClass::CompactCandidates.index()].saturating_add(remainder);

    floors[CacheClass::Directory.index()] = dir_target;
    floors[CacheClass::CompactRerank.index()] = limit / 8;
    floors[CacheClass::CompactCandidates.index()] = limit / 16;
    (targets, floors)
}

impl AdaptivePoolPolicy {
    pub(crate) fn new(limit: usize, dir_bytes: Arc<AtomicUsize>) -> Arc<Self> {
        Self::with_epoch_observations(limit, dir_bytes, DEFAULT_EPOCH_OBSERVATIONS)
    }

    pub(crate) fn with_epoch_observations(
        limit: usize,
        dir_bytes: Arc<AtomicUsize>,
        epoch_observations: u64,
    ) -> Arc<Self> {
        let rerank_floor = rerank_floor_default(limit);
        let metadata_ceiling = metadata_ceiling_default(limit);
        let candidates_ceiling = limit;
        let (targets, min_floors) = initial_targets_and_floors(limit);
        let ghost_byte_cap = if limit == 0 { 0 } else { limit };
        let ghost_entry_cap = if limit == 0 {
            0
        } else {
            DEFAULT_MAX_GHOST_ENTRIES_PER_CLASS
        };
        Arc::new(Self {
            limit,
            epoch_observations: epoch_observations.max(1),
            epoch: AtomicU64::new(0),
            pending_obs: AtomicU64::new(0),
            published_rerank_floor: AtomicUsize::new(rerank_floor),
            published_metadata_ceiling: AtomicUsize::new(metadata_ceiling),
            published_candidates_ceiling: AtomicUsize::new(candidates_ceiling),
            dir_bytes,
            class_resident_bytes: std::array::from_fn(|_| AtomicUsize::new(0)),
            hydration_pressure: std::array::from_fn(|_| AtomicU64::new(0)),
            shards: std::array::from_fn(|_| PolicyShard::default()),
            ghosts: std::array::from_fn(|_| ClassGhostSlot::new(ghost_entry_cap, ghost_byte_cap)),
            recompute_lock: ParkingMutex::new(()),
            state: ParkingMutex::new(PolicyEngineState {
                epoch: 0,
                targets,
                min_floors,
                rerank_floor,
                metadata_ceiling,
                candidates_ceiling,
                prev_totals: [ClassTotals::default(); CLASS_COUNT],
                prev_hydration_pressure: [0; CLASS_COUNT],
                cand_pressure_hold_epochs: 0,
                prev_rerank_active: false,
                ewma_benefit: [0; CLASS_COUNT],
                probation_streak: [0; CLASS_COUNT],
                pending_winner: None,
                consecutive_wins: 0,
                last_gain_epoch: [None; CLASS_COUNT],
                last_loss_epoch: [None; CLASS_COUNT],
            }),
        })
    }

    #[inline]
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch.load(Acquire)
    }

    #[inline]
    pub(crate) fn rerank_floor(&self) -> usize {
        self.published_rerank_floor.load(Acquire)
    }

    #[inline]
    pub(crate) fn metadata_ceiling(&self) -> usize {
        self.published_metadata_ceiling.load(Acquire)
    }

    #[inline]
    pub(crate) fn candidates_ceiling(&self) -> usize {
        self.published_candidates_ceiling.load(Acquire)
    }

    #[inline]
    pub(crate) fn add_resident_bytes(&self, class: CacheClass, bytes: usize) {
        if bytes > 0 {
            self.class_resident_bytes[class.index()].fetch_add(bytes, Release);
        }
    }

    #[inline]
    pub(crate) fn sub_resident_bytes(&self, class: CacheClass, bytes: usize) {
        if bytes > 0 {
            self.class_resident_bytes[class.index()].fetch_sub(bytes, Release);
        }
    }

    #[inline]
    pub(crate) fn class_resident_bytes(&self, class: CacheClass) -> usize {
        self.class_resident_bytes[class.index()].load(Acquire)
    }

    #[cfg(test)]
    pub(crate) fn ghost_entry_count(&self) -> usize {
        self.ghosts.iter().map(|slot| slot.inner.lock().len()).sum()
    }

    #[cfg(test)]
    pub(crate) fn class_hit_stats(&self, class: CacheClass) -> (u64, u64, u64) {
        let idx = class.index();
        self.shards.iter().fold((0u64, 0u64, 0u64), |acc, shard| {
            let c = &shard.classes[idx];
            (
                acc.0.saturating_add(c.hits.load(Relaxed)),
                acc.1.saturating_add(c.hit_work_us.load(Relaxed)),
                acc.2.saturating_add(c.hit_bytes.load(Relaxed)),
            )
        })
    }

    pub(crate) fn policy_stats(&self) -> AdaptivePoolPolicyStats {
        let guard = self.state.lock();
        AdaptivePoolPolicyStats {
            epoch: guard.epoch,
            rerank_floor_bytes: guard.rerank_floor,
            candidates_ceiling_bytes: guard.candidates_ceiling,
            metadata_ceiling_bytes: guard.metadata_ceiling,
            rerank_target_bytes: guard.targets[CacheClass::CompactRerank.index()],
            candidates_target_bytes: guard.targets[CacheClass::CompactCandidates.index()],
            cand_pressure_hold_epochs: u64::from(guard.cand_pressure_hold_epochs),
        }
    }

    #[cfg(test)]
    pub(crate) fn snapshot(&self) -> CachePolicySnapshot {
        let guard = self.state.lock();
        CachePolicySnapshot {
            epoch: guard.epoch,
            targets: guard.targets,
            rerank_floor: guard.rerank_floor,
            metadata_ceiling: guard.metadata_ceiling,
            candidates_ceiling: guard.candidates_ceiling,
        }
    }

    /// Hot-path cache hit observation: zero mutex locks, zero allocations, per-shard atomics only.
    #[inline]
    pub(crate) fn record_hit(&self, class: CacheClass, shard_hint: usize, charge: usize) {
        let shard = &self.shards[shard_hint & (POLICY_SHARDS - 1)];
        let c = &shard.classes[class.index()];
        let work = u64::from(estimate_work_us(class, charge));
        c.hits.fetch_add(1, Relaxed);
        c.hit_work_us.fetch_add(work, Relaxed);
        c.hit_bytes.fetch_add(charge as u64, Relaxed);
        let prev = shard.obs.fetch_add(1, Relaxed);
        if (prev & (SHARD_FLUSH_STRIDE - 1)) == (SHARD_FLUSH_STRIDE - 1) {
            self.pending_obs.fetch_add(SHARD_FLUSH_STRIDE, Relaxed);
        }
    }

    /// Cache miss observation (with optional lock-free hint check into per-class ghost history).
    #[inline]
    pub(crate) fn record_miss(
        &self,
        class: CacheClass,
        shard_hint: usize,
        fingerprint: u64,
        tenant_fp: u64,
    ) {
        let shard = &self.shards[shard_hint & (POLICY_SHARDS - 1)];
        let c = &shard.classes[class.index()];
        c.misses.fetch_add(1, Relaxed);
        let current_epoch = self.epoch.load(Acquire) as u32;
        if let Some(entry) =
            self.ghosts[class.index()].try_pop_if_match(fingerprint, tenant_fp, current_epoch)
        {
            record_ghost_hit(c, entry);
        }
        let prev = shard.obs.fetch_add(1, Relaxed);
        if (prev & (SHARD_FLUSH_STRIDE - 1)) == (SHARD_FLUSH_STRIDE - 1) {
            self.flush_shard_obs(SHARD_FLUSH_STRIDE);
        }
    }

    /// Check ghost history on direct insert paths (outside hot `get_charged_ref`).
    #[inline]
    pub(crate) fn record_insert_ghost_check(
        &self,
        class: CacheClass,
        shard_hint: usize,
        fingerprint: u64,
        tenant_fp: u64,
    ) {
        if self.ghosts[class.index()].len_hint() != 0 {
            let current_epoch = self.epoch.load(Acquire) as u32;
            if let Some(entry) =
                self.ghosts[class.index()].try_pop_if_match(fingerprint, tenant_fp, current_epoch)
            {
                let shard = &self.shards[shard_hint & (POLICY_SHARDS - 1)];
                let c = &shard.classes[class.index()];
                record_ghost_hit(c, entry);
            }
        }
        if self.pending_obs.load(Relaxed) >= self.epoch_observations {
            self.try_recompute_epoch();
        }
    }

    fn record_ghost_entry(
        &self,
        class: CacheClass,
        fingerprint: u64,
        tenant_fp: u64,
        charge: usize,
        from_rejection: bool,
    ) {
        if self.limit == 0 || charge == 0 || charge > self.limit {
            return;
        }
        let entry = GhostEntry {
            fingerprint,
            tenant_fingerprint: tenant_fp,
            charge: charge.min(u32::MAX as usize) as u32,
            estimated_work: estimate_work_us(class, charge),
            epoch: self.epoch.load(Acquire) as u32,
            from_rejection,
        };
        self.ghosts[class.index()].record(entry);
    }

    pub(crate) fn record_eviction(
        &self,
        class: CacheClass,
        fingerprint: u64,
        tenant_fp: u64,
        charge: usize,
    ) {
        self.record_ghost_entry(class, fingerprint, tenant_fp, charge, false);
    }

    pub(crate) fn record_rejection(
        &self,
        class: CacheClass,
        shard_hint: usize,
        fingerprint: u64,
        tenant_fp: u64,
        charge: usize,
    ) {
        let shard = &self.shards[shard_hint & (POLICY_SHARDS - 1)];
        let c = &shard.classes[class.index()];
        c.rejections.fetch_add(1, Relaxed);
        self.record_ghost_entry(class, fingerprint, tenant_fp, charge, true);
        let prev = shard.obs.fetch_add(1, Relaxed);
        if (prev & (SHARD_FLUSH_STRIDE - 1)) == (SHARD_FLUSH_STRIDE - 1) {
            self.flush_shard_obs(SHARD_FLUSH_STRIDE);
        }
    }

    #[cfg(test)]
    pub(crate) fn hydration_pressure_count(&self, class: CacheClass) -> u64 {
        self.hydration_pressure[class.index()].load(Relaxed)
    }

    /// Record an external cold-hydration capacity rejection for a cache class so the
    /// adaptive pool can temporarily relax candidate caps and surplus rerank floors
    /// during multi-MiB candidate hydration saturation.
    ///
    /// Decoupled from epoch scheduling (`pending_obs`): cache misses and inserts drive
    /// epoch recomputation so bursts of coalesced failure observations cannot accelerate
    /// consecutive relief epochs.
    #[inline]
    pub(crate) fn record_hydration_pressure(&self, class: CacheClass) {
        self.hydration_pressure[class.index()].fetch_add(1, Relaxed);
    }

    #[inline]
    fn flush_shard_obs(&self, count: u64) {
        let total = self.pending_obs.fetch_add(count, Relaxed) + count;
        if total >= self.epoch_observations {
            self.try_recompute_epoch();
        }
    }

    pub(crate) fn try_recompute_epoch(&self) {
        let Some(_recompute) = self.recompute_lock.try_lock() else {
            return;
        };
        if self.pending_obs.load(Relaxed) < self.epoch_observations {
            return;
        }
        self.pending_obs.store(0, Relaxed);
        self.recompute_epoch_locked();
    }

    /// Force an epoch recomputation (useful in trace simulations and deterministic tests).
    #[cfg(test)]
    pub(crate) fn force_recompute_epoch(&self) {
        let _recompute = self.recompute_lock.lock();
        self.pending_obs.store(0, Relaxed);
        self.recompute_epoch_locked();
    }

    fn collect_totals(&self) -> [ClassTotals; CLASS_COUNT] {
        let mut out = [ClassTotals::default(); CLASS_COUNT];
        for shard in &self.shards {
            for (idx, c) in shard.classes.iter().enumerate() {
                out[idx].hits = out[idx].hits.saturating_add(c.hits.load(Relaxed));
                out[idx].hit_work_us = out[idx]
                    .hit_work_us
                    .saturating_add(c.hit_work_us.load(Relaxed));
                out[idx].misses = out[idx].misses.saturating_add(c.misses.load(Relaxed));
                out[idx].ghost_hits = out[idx]
                    .ghost_hits
                    .saturating_add(c.ghost_hits.load(Relaxed));
                out[idx].ghost_hit_work_us = out[idx]
                    .ghost_hit_work_us
                    .saturating_add(c.ghost_hit_work_us.load(Relaxed));
                out[idx].ghost_hit_bytes = out[idx]
                    .ghost_hit_bytes
                    .saturating_add(c.ghost_hit_bytes.load(Relaxed));
                out[idx].rejection_ghost_hit_work_us = out[idx]
                    .rejection_ghost_hit_work_us
                    .saturating_add(c.rejection_ghost_hit_work_us.load(Relaxed));
                out[idx].rejection_ghost_hit_bytes = out[idx]
                    .rejection_ghost_hit_bytes
                    .saturating_add(c.rejection_ghost_hit_bytes.load(Relaxed));
                out[idx].rejections = out[idx]
                    .rejections
                    .saturating_add(c.rejections.load(Relaxed));
            }
        }
        out
    }

    fn recompute_epoch_locked(&self) {
        let totals = self.collect_totals();
        let hydration_pressure: [u64; CLASS_COUNT] =
            std::array::from_fn(|idx| self.hydration_pressure[idx].load(Relaxed));
        let dir_used = self.dir_bytes.load(Acquire).min(self.limit);
        let mut state = self.state.lock();
        state.epoch = state.epoch.saturating_add(1);
        let next_epoch = state.epoch;
        self.epoch.store(next_epoch, Release);

        if self.limit == 0 {
            state.rerank_floor = 0;
            state.metadata_ceiling = 0;
            state.candidates_ceiling = 0;
            state.prev_totals = totals;
            state.prev_hydration_pressure = hydration_pressure;
            state.cand_pressure_hold_epochs = 0;
            state.prev_rerank_active = false;
            self.published_rerank_floor.store(0, Release);
            self.published_metadata_ceiling.store(0, Release);
            self.published_candidates_ceiling.store(0, Release);
            return;
        }

        let mut delta_ghost_work = [0u64; CLASS_COUNT];
        let mut delta_reject_ghost_work = [0u64; CLASS_COUNT];
        let mut delta_hit_work = [0u64; CLASS_COUNT];
        let mut delta_misses = [0u64; CLASS_COUNT];
        let mut delta_rejections = [0u64; CLASS_COUNT];
        let mut delta_hydration_pressure = [0u64; CLASS_COUNT];
        let mut sample_benefit = [0u128; CLASS_COUNT];

        for (idx, class) in CacheClass::ALL.iter().enumerate() {
            let cur = totals[idx];
            let prev = state.prev_totals[idx];
            let d_hit_work = cur.hit_work_us.saturating_sub(prev.hit_work_us);
            let d_misses = cur.misses.saturating_sub(prev.misses);
            let d_evict_ghost_work = cur.ghost_hit_work_us.saturating_sub(prev.ghost_hit_work_us);
            let d_evict_ghost_bytes = cur.ghost_hit_bytes.saturating_sub(prev.ghost_hit_bytes);
            let d_reject_ghost_work = cur
                .rejection_ghost_hit_work_us
                .saturating_sub(prev.rejection_ghost_hit_work_us);
            let d_reject_ghost_bytes = cur
                .rejection_ghost_hit_bytes
                .saturating_sub(prev.rejection_ghost_hit_bytes);
            let d_total_ghost_work = d_evict_ghost_work.saturating_add(d_reject_ghost_work);
            let d_total_ghost_bytes = d_evict_ghost_bytes.saturating_add(d_reject_ghost_bytes);
            let d_rejects = cur.rejections.saturating_sub(prev.rejections);
            let d_pressure =
                hydration_pressure[idx].saturating_sub(state.prev_hydration_pressure[idx]);

            delta_hit_work[idx] = d_hit_work;
            delta_misses[idx] = d_misses;
            delta_ghost_work[idx] = d_evict_ghost_work;
            delta_reject_ghost_work[idx] = d_reject_ghost_work;
            delta_rejections[idx] = d_rejects;
            delta_hydration_pressure[idx] = d_pressure;

            let resident = self.class_resident_bytes[idx].load(Acquire);
            let ghost_rate = if d_total_ghost_work > 0 && d_total_ghost_bytes > 0 {
                u128::from(d_total_ghost_work).saturating_mul(1024)
                    / u128::from(d_total_ghost_bytes).max(1)
            } else {
                0
            };
            let hit_rate = if d_hit_work > 0 {
                let denom = resident.max(state.targets[idx] / 4).max(1024);
                u128::from(d_hit_work).saturating_mul(1024) / (denom as u128)
            } else {
                0
            };

            let mut raw = ghost_rate.saturating_add(hit_rate);
            if d_pressure > 0 {
                // Normalize synthetic pressure benefit to the same per-KiB scale as ghost hits.
                let pressure_benefit = u128::from(estimate_work_us(*class, 64 * 1024)) / 64;
                raw = raw.max(pressure_benefit);
            }
            if class.is_probationary() {
                if d_total_ghost_work > 0 || d_hit_work > 0 || d_pressure > 0 {
                    state.probation_streak[idx] = state.probation_streak[idx].saturating_add(1);
                } else {
                    state.probation_streak[idx] = 0;
                }
                if state.probation_streak[idx] < REQUIRED_CONSECUTIVE_WINS {
                    raw /= 4;
                } else {
                    raw /= 2;
                }
            }
            sample_benefit[idx] = raw;
            state.ewma_benefit[idx] = (state.ewma_benefit[idx]
                .saturating_mul(EWMA_DENOM - 1)
                .saturating_add(raw))
                / EWMA_DENOM;
        }
        state.prev_totals = totals;
        state.prev_hydration_pressure = hydration_pressure;

        let max_meta_cap = self.limit / 2;
        let meta_resident = CacheClass::ALL
            .iter()
            .filter(|c| c.is_metadata_tier())
            .fold(0usize, |acc, c| {
                acc.saturating_add(self.class_resident_bytes[c.index()].load(Acquire))
            })
            .max(dir_used)
            .min(self.limit);
        let data_budget = self.limit.saturating_sub(meta_resident);
        let rerank_idx = CacheClass::CompactRerank.index();
        let cand_idx = CacheClass::CompactCandidates.index();
        let rerank_resident = self.class_resident_bytes[rerank_idx].load(Acquire);
        let active_min_rerank_floor = (data_budget / 4).max(self.limit / 8).min(data_budget);
        let active_max_rerank_floor_cap = (data_budget / 2)
            .min(rerank_floor_default(self.limit))
            .max(active_min_rerank_floor)
            .min(data_budget);
        // Explicit precedence: half-data-budget cap takes precedence over static limit/8
        // min_floors when metadata exceeds 75% of the pool. Reconcile any oversized target
        // immediately while conserving sum(targets) == limit.
        let max_rerank_target_cap = (data_budget / 2).min(self.limit / 2);
        if state.targets[rerank_idx] > max_rerank_target_cap {
            let excess = state.targets[rerank_idx] - max_rerank_target_cap;
            state.targets[rerank_idx] = max_rerank_target_cap;
            state.targets[cand_idx] = state.targets[cand_idx].saturating_add(excess);
        }
        let rerank_pressure = delta_hydration_pressure[rerank_idx];
        let cand_pressure = delta_hydration_pressure[cand_idx];
        let cand_has_hydration_pressure = cand_pressure > 0;
        let cand_has_unmet_demand = delta_ghost_work[cand_idx] > 0
            || delta_reject_ghost_work[cand_idx] > 0
            || delta_rejections[cand_idx] > 0
            || cand_has_hydration_pressure;
        let rerank_hard_unmet_demand =
            delta_ghost_work[rerank_idx] > 0 || delta_hydration_pressure[rerank_idx] > 0;
        let rerank_has_soft_demand =
            delta_rejections[rerank_idx] > 0 || delta_reject_ghost_work[rerank_idx] > 0;
        // Soft full-page promotion deferrals and re-misses on deferred-only ghost entries still
        // feed rerank demand when CompactCandidates is satisfied, but must not inflate
        // rerank_floor or outrank candidate ghost/capacity demand while CompactCandidates is thrashing.
        let rerank_has_unmet_demand =
            rerank_hard_unmet_demand || (!cand_has_unmet_demand && rerank_has_soft_demand);
        let rerank_active = delta_hit_work[rerank_idx] > 0
            || delta_misses[rerank_idx] > 0
            || rerank_hard_unmet_demand
            || rerank_has_soft_demand;
        // Candidate hydration relief is governed strictly by hard cold-hydration capacity
        // failures (HTTP 429s), not by soft rerank full-page promotion deferrals
        // (`delta_rejections`, which `admit_compact_rerank_full_load_cost` can emit under
        // pool pressure when rerank residency meets its floor and displacement cost prevents
        // promotion as it falls back to sparse range reads). Gate relief cancellation solely
        // on hard rerank hydration capacity failures (`rerank_pressure`).
        let cand_dominates_hydration_pressure = cand_pressure > rerank_pressure.saturating_mul(2);
        let rerank_cancels_relief = if cand_has_hydration_pressure {
            !cand_dominates_hydration_pressure
        } else {
            rerank_pressure > 0
        };
        if rerank_cancels_relief {
            state.cand_pressure_hold_epochs = 0;
        } else if cand_dominates_hydration_pressure {
            state.cand_pressure_hold_epochs = CAND_PRESSURE_HOLD_EPOCHS;
        } else {
            state.cand_pressure_hold_epochs = state.cand_pressure_hold_epochs.saturating_sub(1);
        }
        let cand_hydration_relief = state.cand_pressure_hold_epochs > 0;
        let total_resident: usize = self
            .class_resident_bytes
            .iter()
            .fold(0usize, |acc, c| acc.saturating_add(c.load(Acquire)));
        let pool_pressured = total_resident.saturating_mul(8) >= self.limit.saturating_mul(7);
        let rerank_under_pressure = rerank_active
            && !cand_hydration_relief
            && (pool_pressured || rerank_has_unmet_demand || cand_has_unmet_demand);
        let active_rerank_reserve = if cand_hydration_relief {
            state.rerank_floor.min(active_max_rerank_floor_cap)
        } else {
            state
                .rerank_floor
                .max(active_min_rerank_floor)
                .min(active_max_rerank_floor_cap)
        };
        let max_cand_cap = data_budget.saturating_sub(active_rerank_reserve);
        let current_meta_target: usize = CacheClass::ALL
            .iter()
            .filter(|c| c.is_metadata_tier())
            .map(|c| state.targets[c.index()])
            .sum();

        let mut best_winner: Option<(CacheClass, bool, u128)> = None;
        for class in CacheClass::ALL {
            if class == CacheClass::Directory {
                continue;
            }
            let idx = class.index();
            let resident = self.class_resident_bytes[idx].load(Acquire);
            let soft_rejection_counts =
                class != CacheClass::CompactRerank || !cand_has_unmet_demand;
            let has_unmet_demand = delta_ghost_work[idx] > 0
                || (soft_rejection_counts
                    && (delta_rejections[idx] > 0 || delta_reject_ghost_work[idx] > 0))
                || delta_hydration_pressure[idx] > 0;
            let has_demand = has_unmet_demand
                || (delta_hit_work[idx] > 0
                    && resident >= state.targets[idx].saturating_mul(7) / 8);
            if !has_demand {
                continue;
            }
            if class.is_metadata_tier() && current_meta_target >= max_meta_cap {
                continue;
            }
            if class == CacheClass::CompactCandidates
                && rerank_under_pressure
                && state.targets[idx] >= max_cand_cap
            {
                continue;
            }
            if class == CacheClass::CompactRerank && state.targets[idx] >= max_rerank_target_cap {
                continue;
            }
            let score = state.ewma_benefit[idx];
            if score > 0
                && best_winner.is_none_or(|(_, best_unmet, best_score)| {
                    (has_unmet_demand, score) > (best_unmet, best_score)
                })
            {
                best_winner = Some((class, has_unmet_demand, score));
            }
        }

        if let Some((winner, winner_has_unmet_demand, winner_score)) = best_winner {
            let winner_idx = winner.index();
            let winner_in_cooldown = state.last_loss_epoch[winner_idx]
                .is_some_and(|e| next_epoch.saturating_sub(e) <= REVERSAL_COOLDOWN_EPOCHS);

            let mut best_donor: Option<(CacheClass, u128)> = None;
            for class in CacheClass::ALL {
                if class == CacheClass::Directory || class == winner {
                    continue;
                }
                let idx = class.index();
                if state.targets[idx] <= state.min_floors[idx] {
                    continue;
                }
                if state.last_gain_epoch[idx]
                    .is_some_and(|e| next_epoch.saturating_sub(e) <= REVERSAL_COOLDOWN_EPOCHS)
                {
                    continue;
                }
                // A resident-hit-only winner with zero unmet demand may reclaim slack from idle
                // classes, but must not starve an actively accessed peer class.
                let donor_has_ghost = delta_ghost_work[idx] > 0 || delta_reject_ghost_work[idx] > 0;
                let donor_active = delta_hit_work[idx] > 0
                    || donor_has_ghost
                    || delta_misses[idx] > 0
                    || delta_rejections[idx] > 0
                    || delta_hydration_pressure[idx] > 0;
                if !winner_has_unmet_demand && donor_active {
                    continue;
                }
                // Do not let soft rerank promotion deferrals or rerank eviction ghosts without
                // hard rerank hydration capacity failures (HTTP 429s) drain an active
                // CompactCandidates target.
                if winner == CacheClass::CompactRerank
                    && class == CacheClass::CompactCandidates
                    && donor_active
                    && rerank_pressure == 0
                {
                    continue;
                }
                // Probationary filter/L1 classes must not steal from active rerank/candidate caches
                // while those caches are still delivering work or experiencing capacity pressure.
                if winner.is_probationary()
                    && matches!(
                        class,
                        CacheClass::CompactRerank | CacheClass::CompactCandidates
                    )
                    && (delta_hit_work[idx] > 0
                        || donor_has_ghost
                        || delta_hydration_pressure[idx] > 0)
                {
                    continue;
                }
                let donor_score = state.ewma_benefit[idx];
                let qualifies = winner_score.saturating_mul(100)
                    >= donor_score.saturating_mul(MIN_MARGINAL_ADVANTAGE_PCT);
                if qualifies
                    && best_donor.is_none_or(|(cur_donor, cur_score)| {
                        let cur_has_ghost = delta_ghost_work[cur_donor.index()] > 0
                            || delta_reject_ghost_work[cur_donor.index()] > 0;
                        (donor_has_ghost, donor_score, idx)
                            < (cur_has_ghost, cur_score, cur_donor.index())
                    })
                {
                    best_donor = Some((class, donor_score));
                }
            }

            if let Some((donor, _)) = best_donor {
                if state.pending_winner == Some(winner) {
                    state.consecutive_wins = state.consecutive_wins.saturating_add(1);
                } else {
                    state.pending_winner = Some(winner);
                    state.consecutive_wins = 1;
                }

                if !winner_in_cooldown && state.consecutive_wins >= REQUIRED_CONSECUTIVE_WINS {
                    let max_shift = (self.limit / MAX_SHIFT_DIVISOR).max(1);
                    let donor_idx = donor.index();
                    let donor_slack =
                        state.targets[donor_idx].saturating_sub(state.min_floors[donor_idx]);
                    let mut shift = max_shift.min(donor_slack);
                    if winner.is_metadata_tier() && !donor.is_metadata_tier() {
                        shift = shift.min(max_meta_cap.saturating_sub(current_meta_target));
                    }
                    if winner == CacheClass::CompactCandidates && rerank_under_pressure {
                        shift = shift.min(max_cand_cap.saturating_sub(state.targets[winner_idx]));
                    }
                    if winner == CacheClass::CompactRerank {
                        shift = shift
                            .min(max_rerank_target_cap.saturating_sub(state.targets[winner_idx]));
                    }
                    if shift > 0 {
                        state.targets[donor_idx] -= shift;
                        state.targets[winner_idx] += shift;
                        state.last_gain_epoch[winner_idx] = Some(next_epoch);
                        state.last_loss_epoch[donor_idx] = Some(next_epoch);
                    }
                }
            } else {
                state.pending_winner = None;
                state.consecutive_wins = 0;
            }
        } else {
            state.pending_winner = None;
            state.consecutive_wins = 0;
        }

        let max_shift = (self.limit / MAX_SHIFT_DIVISOR).max(1);
        let relief_shift = max_shift.saturating_mul(2);
        let raw_rerank_floor = if cand_hydration_relief {
            let floor_min = (self.limit / 8).min(data_budget);
            let floor_max = active_max_rerank_floor_cap.max(floor_min);
            if cand_dominates_hydration_pressure {
                // Proportional relief: step down by 4%/epoch only while CompactCandidates
                // pressure strictly dominates collateral rerank pressure, never below limit/8.
                move_bounded(state.rerank_floor, floor_min, relief_shift)
                    .clamp(floor_min, floor_max)
            } else {
                // Hold steady during cooldown epochs so the working set stabilizes without
                // needlessly draining CompactRerank or prematurely oscillating.
                state.rerank_floor.clamp(floor_min, floor_max)
            }
        } else if rerank_active {
            let min_rerank_floor = active_min_rerank_floor;
            // Do not let resident-hit-only, soft-deferred, or ghost-churning CompactRerank without
            // hard rerank hydration capacity failures hold a floor above active_min_rerank_floor
            // while CompactCandidates has unmet demand.
            let max_rerank_floor = if cand_has_unmet_demand && rerank_pressure == 0 {
                min_rerank_floor
            } else {
                active_max_rerank_floor_cap
            };
            let desired_rerank =
                state.targets[rerank_idx].clamp(min_rerank_floor, max_rerank_floor);
            let bounded = move_bounded(state.rerank_floor, desired_rerank, max_shift);
            // Enforce active_min_rerank_floor immediately on idle->active transitions or hard
            // CompactRerank hydration capacity failures, and clamp to active_max_rerank_floor_cap
            // so sudden metadata growth reduces the published floor consistently. After a
            // candidate hydration-pressure relief window where CompactRerank remained active, probe
            // smoothly upward by max_shift (2%/epoch) so a newly stabilized candidate working set
            // (now having zero ghost misses) is not cliff-evicted back below its working-set knee.
            if !state.prev_rerank_active || rerank_pressure > 0 {
                bounded
                    .max(min_rerank_floor)
                    .min(active_max_rerank_floor_cap)
            } else {
                bounded.min(active_max_rerank_floor_cap)
            }
        } else {
            let min_rerank_floor = (self.limit / 8).min(data_budget);
            let max_rerank_floor = active_max_rerank_floor_cap.max(min_rerank_floor);
            let desired_rerank =
                state.targets[rerank_idx].clamp(min_rerank_floor, max_rerank_floor);
            move_bounded(state.rerank_floor, desired_rerank, max_shift).min(max_rerank_floor)
        };
        // Explicit precedence: live Directory residency cannot be displaced by rerank floor.
        let new_rerank_floor = raw_rerank_floor.min(self.limit.saturating_sub(dir_used));
        state.prev_rerank_active = rerank_active;

        // Protect only populated rerank residency up to new_rerank_floor so unpopulated floor
        // headroom cannot strand unused RAM behind candidates_ceiling. SharedSnapshotBytePool::
        // make_room already trims Bulk first whenever CompactRerank grows below rerank_floor.
        let protected_rerank = new_rerank_floor.min(rerank_resident);
        let headroom_cand_cap = data_budget.saturating_sub(protected_rerank);
        let desired_candidates_ceiling = if cand_hydration_relief && !rerank_active {
            // Inactive rerank must not restrict candidate headroom during relief.
            self.limit
        } else if rerank_under_pressure || cand_hydration_relief {
            headroom_cand_cap
        } else {
            self.limit
        };
        let new_candidates_ceiling = if cand_hydration_relief || rerank_under_pressure {
            // Immediately expose headroom freed by relief or falling protected rerank residency
            // (and tighten immediately on growth) so rapid residency drops never strand RAM.
            desired_candidates_ceiling
        } else if desired_candidates_ceiling < state.candidates_ceiling {
            // Tighten immediately so sudden candidate bursts cannot crowd out active rerank/meta.
            desired_candidates_ceiling
        } else {
            move_bounded(
                state.candidates_ceiling,
                desired_candidates_ceiling,
                max_shift,
            )
        };

        let default_meta = metadata_ceiling_default(self.limit);
        let min_meta = (self.limit / 4).max(dir_used).min(self.limit);
        let max_meta = (self.limit / 2)
            .min(self.limit.saturating_sub(new_rerank_floor))
            .max(dir_used)
            .min(self.limit);
        let meta_target_sum: usize = CacheClass::ALL
            .iter()
            .filter(|c| c.is_metadata_tier())
            .map(|c| state.targets[c.index()])
            .sum();
        let desired_meta = meta_target_sum
            .max(default_meta.min(max_meta))
            .clamp(min_meta, max_meta.max(min_meta));
        let new_meta_ceiling = move_bounded(state.metadata_ceiling, desired_meta, max_shift)
            .max(dir_used)
            .min(self.limit.saturating_sub(new_rerank_floor));

        state.rerank_floor = new_rerank_floor;
        state.metadata_ceiling = new_meta_ceiling;
        state.candidates_ceiling = new_candidates_ceiling;
        self.published_rerank_floor.store(new_rerank_floor, Release);
        self.published_metadata_ceiling
            .store(new_meta_ceiling, Release);
        self.published_candidates_ceiling
            .store(new_candidates_ceiling, Release);
    }
}

#[inline]
fn move_bounded(current: usize, desired: usize, max_step: usize) -> usize {
    if desired > current {
        current.saturating_add((desired - current).min(max_step))
    } else {
        current.saturating_sub((current - desired).min(max_step))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policy_defaults_and_tiny_or_zero_budgets_are_safe() {
        for &limit in &[0usize, 1, 7, 49, 64, 64 * 1024] {
            let dir_bytes = Arc::new(AtomicUsize::new(0));
            let policy = AdaptivePoolPolicy::with_epoch_observations(limit, dir_bytes, 64);
            assert_eq!(policy.rerank_floor(), limit / 4);
            assert_eq!(policy.metadata_ceiling(), metadata_ceiling_default(limit));
            let snap = policy.snapshot();
            assert_eq!(snap.rerank_floor, limit / 4);
            assert_eq!(snap.metadata_ceiling, metadata_ceiling_default(limit));
            assert_eq!(snap.candidates_ceiling, limit);
            let sum: usize = snap.targets.iter().sum();
            assert_eq!(sum, limit, "targets sum must match limit={limit}");

            // Record oversized rejections, evictions, hits, and misses without panic/underflow.
            policy.record_rejection(CacheClass::CompactRerank, 0, 11, 1, usize::MAX);
            policy.record_eviction(CacheClass::Directory, 22, 2, limit.saturating_add(1024));
            policy.record_hit(CacheClass::CompactCandidates, 3, usize::MAX);
            policy.record_miss(CacheClass::HierarchicalL1, 3, 11, 1);
            policy.force_recompute_epoch();
            assert!(policy.rerank_floor() <= limit);
            assert!(policy.metadata_ceiling() <= limit);
        }
    }

    #[test]
    fn ghost_history_bounds_entries_and_bytes_and_expires_stale_entries() {
        let mut ghost = BoundedGhostHistory::new(4, 1024);
        ghost.record(GhostEntry {
            fingerprint: 1,
            tenant_fingerprint: 10,
            charge: 400,
            estimated_work: 5000,
            epoch: 0,
            from_rejection: false,
        });
        ghost.record(GhostEntry {
            fingerprint: 2,
            tenant_fingerprint: 10,
            charge: 400,
            estimated_work: 5000,
            epoch: 0,
            from_rejection: false,
        });
        assert_eq!(ghost.len(), 2);
        assert_eq!(ghost.total_charge_bytes(), 800);

        // Recording 3rd entry exceeding 1024B evicts oldest (fingerprint 1).
        ghost.record(GhostEntry {
            fingerprint: 3,
            tenant_fingerprint: 10,
            charge: 400,
            estimated_work: 5000,
            epoch: 1,
            from_rejection: false,
        });
        assert_eq!(ghost.len(), 2);
        assert_eq!(ghost.total_charge_bytes(), 800);
        assert!(ghost.pop_if_match(1, 10, 1).is_none());

        // Tenant mismatch must not hit.
        assert!(ghost.pop_if_match(2, 99, 1).is_none());
        // Stale entry beyond GHOST_STALE_EPOCHS is pruned without returning hit.
        assert!(ghost.pop_if_match(2, 10, 20).is_none());
        assert_eq!(ghost.len(), 1);
        assert_eq!(ghost.total_charge_bytes(), 400);

        // Oversized entry > max_charge_bytes is ignored safely.
        ghost.record(GhostEntry {
            fingerprint: 4,
            tenant_fingerprint: 10,
            charge: 2048,
            estimated_work: 9000,
            epoch: 1,
            from_rejection: false,
        });
        assert_eq!(ghost.len(), 1);
        let popped = ghost.pop_if_match(3, 10, 2).unwrap();
        assert!(!popped.from_rejection);
        assert_eq!(ghost.total_charge_bytes(), 0);

        // A soft rejection must preserve a still-valid genuine eviction ghost (including its
        // original epoch and charge), without downgrading or reviving it.
        ghost.record(GhostEntry {
            fingerprint: 5,
            tenant_fingerprint: 10,
            charge: 200,
            estimated_work: 4000,
            epoch: 2,
            from_rejection: false,
        });
        ghost.record(GhostEntry {
            fingerprint: 5,
            tenant_fingerprint: 10,
            charge: 300,
            estimated_work: 6000,
            epoch: 4,
            from_rejection: true,
        });
        assert_eq!(ghost.total_charge_bytes(), 200);
        let kept = ghost.pop_if_match(5, 10, 4).unwrap();
        assert!(!kept.from_rejection);
        assert_eq!(kept.epoch, 2);
        assert_eq!(kept.charge, 200);

        // An expired genuine eviction ghost may be replaced by a new soft rejection ghost rather
        // than being revived as genuine eviction demand.
        ghost.record(GhostEntry {
            fingerprint: 6,
            tenant_fingerprint: 10,
            charge: 200,
            estimated_work: 4000,
            epoch: 0,
            from_rejection: false,
        });
        ghost.record(GhostEntry {
            fingerprint: 6,
            tenant_fingerprint: 10,
            charge: 250,
            estimated_work: 5000,
            epoch: GHOST_STALE_EPOCHS + 1,
            from_rejection: true,
        });
        assert_eq!(ghost.total_charge_bytes(), 250);
        let replaced = ghost.pop_if_match(6, 10, GHOST_STALE_EPOCHS + 1).unwrap();
        assert!(replaced.from_rejection);
        assert_eq!(replaced.epoch, GHOST_STALE_EPOCHS + 1);
        assert_eq!(replaced.charge, 250);
        assert_eq!(ghost.total_charge_bytes(), 0);
    }

    #[test]
    fn warm_working_set_survives_single_filtered_scan_burst() {
        let limit = 100 * 1024 * 1024usize;
        let dir_bytes = Arc::new(AtomicUsize::new(8 * 1024 * 1024));
        let policy = AdaptivePoolPolicy::with_epoch_observations(limit, dir_bytes, 4_096);
        let initial_snap = policy.snapshot();
        let initial_rerank = initial_snap.targets[CacheClass::CompactRerank.index()];
        let initial_cand = initial_snap.targets[CacheClass::CompactCandidates.index()];

        policy.add_resident_bytes(CacheClass::CompactRerank, initial_rerank);
        policy.add_resident_bytes(CacheClass::CompactCandidates, initial_cand);
        assert_eq!(
            policy.class_resident_bytes(CacheClass::CompactRerank),
            initial_rerank
        );
        assert_eq!(
            CacheClass::from_index(CacheClass::CompactRerank.index()),
            Some(CacheClass::CompactRerank)
        );
        assert_eq!(CacheClass::from_index(CLASS_COUNT), None);

        // 3 warm epochs for CompactRerank and CompactCandidates.
        for _ in 0..3 {
            for shard in 0..256 {
                policy.record_hit(CacheClass::CompactRerank, shard, 64 * 1024);
                policy.record_hit(CacheClass::CompactCandidates, shard, 32 * 1024);
            }
            policy.force_recompute_epoch();
        }

        let before_burst = policy.snapshot();

        // Single filtered scan burst in HierarchicalL1 and PostingFilters.
        for i in 0..256usize {
            let fp = (i + 1) as u64;
            policy.record_eviction(CacheClass::HierarchicalL1, fp, 7, 16 * 1024);
            policy.record_miss(CacheClass::HierarchicalL1, i, fp, 7);
            policy.record_eviction(CacheClass::PostingFilters, fp + 1000, 7, 8 * 1024);
            policy.record_miss(CacheClass::PostingFilters, i, fp + 1000, 7);
        }
        policy.force_recompute_epoch();

        let after_burst = policy.snapshot();
        assert!(
            after_burst.targets[CacheClass::CompactRerank.index()]
                >= before_burst.targets[CacheClass::CompactRerank.index()],
            "single filtered burst must not steal CompactRerank budget"
        );
        assert!(
            after_burst.targets[CacheClass::CompactCandidates.index()]
                >= before_burst.targets[CacheClass::CompactCandidates.index()],
            "single filtered burst must not steal CompactCandidates budget"
        );
        assert!(after_burst.rerank_floor >= before_burst.rerank_floor);

        // Warm working set continues and retains dominance.
        for _ in 0..2 {
            for shard in 0..256 {
                policy.record_hit(CacheClass::CompactRerank, shard, 64 * 1024);
                policy.record_hit(CacheClass::CompactCandidates, shard, 32 * 1024);
            }
            policy.force_recompute_epoch();
        }
        let recovered = policy.snapshot();
        assert!(recovered.rerank_floor >= initial_rerank);
        assert_eq!(recovered.targets.iter().sum::<usize>(), limit);
    }

    #[test]
    fn alternating_filter_classes_do_not_oscillate_or_evict_directory() {
        let limit = 64 * 1024 * 1024usize;
        let dir_used = 12 * 1024 * 1024usize;
        let dir_bytes = Arc::new(AtomicUsize::new(dir_used));
        let policy = AdaptivePoolPolicy::with_epoch_observations(limit, dir_bytes, 4_096);
        let initial = policy.snapshot();
        let initial_dir = initial.targets[CacheClass::Directory.index()];

        for cycle in 0..8usize {
            let active = if cycle % 2 == 0 {
                CacheClass::HierarchicalL1
            } else {
                CacheClass::PostingFilters
            };
            for i in 0..128usize {
                let fp = (cycle * 1000 + i + 1) as u64;
                policy.record_eviction(active, fp, 1, 16 * 1024);
                policy.record_miss(active, i, fp, 1);
            }
            policy.force_recompute_epoch();
            let snap = policy.snapshot();
            assert_eq!(
                snap.targets[CacheClass::Directory.index()],
                initial_dir,
                "Directory target must remain protected on cycle {cycle}"
            );
            assert!(
                snap.metadata_ceiling >= dir_used,
                "metadata_ceiling must stay >= dir_used"
            );
        }

        let final_snap = policy.snapshot();
        assert_eq!(
            final_snap.targets[CacheClass::HierarchicalL1.index()],
            initial.targets[CacheClass::HierarchicalL1.index()],
            "alternating filter classes must not ping-pong budgets"
        );
        assert_eq!(
            final_snap.targets[CacheClass::PostingFilters.index()],
            initial.targets[CacheClass::PostingFilters.index()],
            "alternating filter classes must not ping-pong budgets"
        );
    }

    #[test]
    fn ghost_rehit_shifts_budget_bounded_by_two_percent_with_hysteresis_and_cooldown() {
        let limit = 100_000_000usize;
        let dir_bytes = Arc::new(AtomicUsize::new(0));
        let policy = AdaptivePoolPolicy::with_epoch_observations(limit, dir_bytes, 4_096);
        let initial = policy.snapshot();
        let initial_rerank = initial.targets[CacheClass::CompactRerank.index()];

        // Epoch 1: strong ghost re-hits on CompactRerank, zero activity elsewhere.
        // Hysteresis requires 2 consecutive epochs, so Epoch 1 must NOT shift yet.
        for i in 0..64usize {
            let fp = (i + 1) as u64;
            policy.record_eviction(CacheClass::CompactRerank, fp, 5, 4_096);
            policy.record_miss(CacheClass::CompactRerank, i, fp, 5);
        }
        policy.force_recompute_epoch();
        let after_e1 = policy.snapshot();
        assert_eq!(
            after_e1.targets[CacheClass::CompactRerank.index()],
            initial_rerank,
            "epoch 1 alone must not shift before 2 consecutive winning epochs"
        );

        // Epoch 2: sustained ghost re-hits on CompactRerank -> shifts by at most 2% of limit.
        for i in 0..64usize {
            let fp = (1000 + i) as u64;
            policy.record_eviction(CacheClass::CompactRerank, fp, 5, 4_096);
            policy.record_miss(CacheClass::CompactRerank, i, fp, 5);
        }
        policy.force_recompute_epoch();
        let after_e2 = policy.snapshot();
        let gain_e2 = after_e2.targets[CacheClass::CompactRerank.index()] - initial_rerank;
        assert!(gain_e2 > 0, "expected CompactRerank to gain after 2 epochs");
        assert!(
            gain_e2 <= limit / 50,
            "shift {gain_e2} exceeded 2% per-epoch cap {}",
            limit / 50
        );
        assert_eq!(after_e2.targets.iter().sum::<usize>(), limit);

        // Now reverse: give PackedPages huge ghost re-hits while CompactRerank goes quiet,
        // testing the 2-epoch reversal cooldown on the donor (CompactRerank just gained on epoch 2).
        for epoch_step in 3..=6u64 {
            for i in 0..256usize {
                let fp = (epoch_step * 10_000 + i as u64) + 1;
                policy.record_eviction(CacheClass::PackedPages, fp, 5, 4_096);
                policy.record_miss(CacheClass::PackedPages, i, fp, 5);
            }
            policy.force_recompute_epoch();
            let snap = policy.snapshot();
            if epoch_step <= 4 {
                // During epochs 3 and 4 (cooldown = 2 epochs after epoch 2 gain), CompactRerank
                // must NOT be reversed as donor.
                assert!(
                    snap.targets[CacheClass::CompactRerank.index()]
                        >= after_e2.targets[CacheClass::CompactRerank.index()],
                    "reversal cooldown violated at epoch {epoch_step}"
                );
            }
        }
    }

    #[test]
    fn marginal_advantage_below_twenty_percent_does_not_shift() {
        let limit = 64 * 1024 * 1024usize;
        let dir_bytes = Arc::new(AtomicUsize::new(0));
        let policy = AdaptivePoolPolicy::with_epoch_observations(limit, dir_bytes, 4_096);
        let initial = policy.snapshot();

        // Give every non-Directory, non-probationary class equal high hit benefit so
        // no donor has >= 20% lower benefit than the winner (even with a 10% difference).
        for _ in 0..4 {
            for class in CacheClass::ALL {
                if class == CacheClass::Directory || class.is_probationary() {
                    continue;
                }
                let hits = if class == CacheClass::CompactRerank {
                    110
                } else {
                    100
                };
                for i in 0..hits {
                    policy.record_hit(class, i, 4_096);
                }
            }
            policy.force_recompute_epoch();
            let snap = policy.snapshot();
            assert_eq!(
                snap.targets[CacheClass::CompactRerank.index()],
                initial.targets[CacheClass::CompactRerank.index()],
                "sub-20% marginal advantage must not trigger a target shift"
            );
        }
    }

    #[test]
    fn record_hit_is_lock_free_and_defers_recompute_to_miss_or_insert() {
        let dir_bytes = Arc::new(AtomicUsize::new(0));
        let epoch_obs = 128u64;
        let policy = AdaptivePoolPolicy::with_epoch_observations(64 * 1024, dir_bytes, epoch_obs);
        assert_eq!(policy.epoch(), 0);

        {
            let _state_guard = policy.state.lock();
            let _recompute_guard = policy.recompute_lock.lock();
            let hit_count =
                (2 * epoch_obs as usize).max(SHARD_FLUSH_STRIDE as usize * POLICY_SHARDS);
            for i in 0..hit_count {
                policy.record_hit(CacheClass::CompactRerank, i, 4_096);
            }
            assert_eq!(policy.epoch(), 0);
        }

        policy.record_insert_ghost_check(CacheClass::CompactRerank, 0, 999, 1);
        assert_eq!(policy.epoch(), 1);

        {
            let _state_guard = policy.state.lock();
            let _recompute_guard = policy.recompute_lock.lock();
            let hit_count =
                (2 * epoch_obs as usize).max(SHARD_FLUSH_STRIDE as usize * POLICY_SHARDS);
            for i in 0..hit_count {
                policy.record_hit(CacheClass::CompactRerank, i, 4_096);
            }
            assert_eq!(policy.epoch(), 1);
        }

        for i in 0..(SHARD_FLUSH_STRIDE as usize) {
            policy.record_miss(CacheClass::CompactRerank, 0, 10_000 + i as u64, 1);
        }
        assert_eq!(policy.epoch(), 2);
    }

    #[test]
    fn resident_hit_only_class_reclaims_idle_slack_without_stealing_from_active_rerank() {
        let limit = 100 * 1024 * 1024usize;
        let dir_bytes = Arc::new(AtomicUsize::new(8 * 1024 * 1024));
        let policy = AdaptivePoolPolicy::with_epoch_observations(limit, dir_bytes, 4_096);
        let initial = policy.snapshot();
        let initial_cand = initial.targets[CacheClass::CompactCandidates.index()];
        let initial_rerank = initial.targets[CacheClass::CompactRerank.index()];

        policy.add_resident_bytes(CacheClass::CompactCandidates, initial_cand);
        policy.add_resident_bytes(CacheClass::CompactRerank, initial_rerank);

        // Phase A: CompactCandidates has heavy resident hits with zero misses/ghosts/rejections,
        // while CompactRerank stays active at a lower per-byte hit rate. CompactCandidates may
        // reclaim idle classes' slack, but must not steal from active CompactRerank.
        for _ in 0..12 {
            for shard in 0..256 {
                policy.record_hit(CacheClass::CompactCandidates, shard, 64 * 1024);
            }
            for shard in 0..16 {
                policy.record_hit(CacheClass::CompactRerank, shard, 256 * 1024);
            }
            policy.force_recompute_epoch();

            let snap = policy.snapshot();
            assert!(
                snap.targets[CacheClass::CompactRerank.index()] >= initial_rerank,
                "resident-hit-only CompactCandidates must not drain active CompactRerank below {initial_rerank} (got {})",
                snap.targets[CacheClass::CompactRerank.index()]
            );
            assert!(
                snap.rerank_floor >= initial_rerank,
                "rerank_floor must remain >= {initial_rerank} while CompactRerank is active (got {})",
                snap.rerank_floor
            );
            assert_eq!(snap.targets.iter().sum::<usize>(), limit);
        }
        let after_phase_a = policy.snapshot();
        assert!(
            after_phase_a.targets[CacheClass::CompactCandidates.index()] > initial_cand,
            "CompactCandidates should still reclaim idle-class slack (> {initial_cand}, got {})",
            after_phase_a.targets[CacheClass::CompactCandidates.index()]
        );

        // Phase B: Once CompactCandidates experiences genuine unmet demand (ghost re-hits), it may
        // rebalance from a lightly-hit CompactRerank down toward min_floor (limit / 8).
        for epoch in 0..8usize {
            for i in 0..64usize {
                let fp = (epoch * 1_000 + i + 1) as u64;
                policy.record_eviction(CacheClass::CompactCandidates, fp, 7, 16 * 1024);
                policy.record_miss(CacheClass::CompactCandidates, i, fp, 7);
            }
            policy.record_hit(CacheClass::CompactRerank, 0, 64 * 1024);
            policy.force_recompute_epoch();
        }
        let after_phase_b = policy.snapshot();
        assert!(
            after_phase_b.targets[CacheClass::CompactRerank.index()] < initial_rerank,
            "genuine ghost demand should still be allowed to shrink lightly-used CompactRerank (< {initial_rerank}, got {})",
            after_phase_b.targets[CacheClass::CompactRerank.index()]
        );
        assert!(
            after_phase_b.targets[CacheClass::CompactRerank.index()] >= limit / 8,
            "CompactRerank target must remain bounded >= limit / 8"
        );
        assert_eq!(after_phase_b.targets.iter().sum::<usize>(), limit);
    }

    fn expected_active_min_floor(limit: usize, meta: usize) -> usize {
        let data = limit.saturating_sub(meta);
        (data / 4).max(limit / 8).min(data)
    }

    #[test]
    fn ghost_hit_candidate_churn_protects_active_rerank_floor_and_caps_candidates() {
        let limit = 64 * 1024 * 1024usize;
        let meta = limit / 8;
        let active_min = expected_active_min_floor(limit, meta);
        let dir_bytes = Arc::new(AtomicUsize::new(meta));
        let policy = AdaptivePoolPolicy::with_epoch_observations(limit, dir_bytes, 4_096);
        assert_eq!(policy.candidates_ceiling(), limit);
        assert_eq!(policy.rerank_floor(), limit / 4);

        // Simulate 512-shard ghost-hitting candidate scan churn under high pool occupancy
        // while CompactRerank stays actively queried.
        let initial_rerank = limit / 4;
        policy.add_resident_bytes(CacheClass::CompactRerank, initial_rerank);
        policy.add_resident_bytes(CacheClass::CompactCandidates, limit / 2);
        policy.add_resident_bytes(CacheClass::Directory, meta);

        for epoch in 0..24usize {
            for shard in 0..512usize {
                let fp = (epoch * 1_000 + shard + 1) as u64;
                policy.record_eviction(CacheClass::CompactCandidates, fp, 1, 64 * 1024);
                policy.record_miss(CacheClass::CompactCandidates, shard, fp, 1);
            }
            policy.record_hit(CacheClass::CompactRerank, epoch, 64 * 1024);
            policy.force_recompute_epoch();

            let snap = policy.snapshot();
            assert!(
                snap.rerank_floor >= active_min,
                "epoch {epoch}: active CompactRerank floor must stay >= active_min ({active_min}), got {}",
                snap.rerank_floor
            );
            let max_cand_headroom = limit - snap.rerank_floor - meta;
            assert!(
                snap.candidates_ceiling <= max_cand_headroom,
                "epoch {epoch}: CompactCandidates ceiling must tighten <= headroom ({max_cand_headroom}), got {}",
                snap.candidates_ceiling
            );
            assert!(
                snap.candidates_ceiling + snap.rerank_floor + meta <= limit,
                "epoch {epoch}: candidates_ceiling + rerank_floor + meta must stay <= limit"
            );
            assert!(
                snap.targets[CacheClass::CompactCandidates.index()] <= max_cand_headroom,
                "epoch {epoch}: CompactCandidates target must stay <= headroom ({max_cand_headroom}), got {}",
                snap.targets[CacheClass::CompactCandidates.index()]
            );
            assert_eq!(snap.targets.iter().sum::<usize>(), limit);
        }

        // Once CompactRerank goes idle, ceiling relaxes gradually and rerank floor may shrink.
        let before_idle_floor = policy.rerank_floor();
        let before_idle_cap = policy.candidates_ceiling();
        for epoch in 0..6usize {
            policy.record_hit(CacheClass::CompactCandidates, epoch, 64 * 1024);
            policy.force_recompute_epoch();
        }
        let after_idle = policy.snapshot();
        assert!(
            after_idle.candidates_ceiling > before_idle_cap,
            "idle CompactRerank must relax CompactCandidates ceiling (> {before_idle_cap}, got {})",
            after_idle.candidates_ceiling
        );
        assert!(
            after_idle.rerank_floor <= before_idle_floor,
            "idle CompactRerank may step rerank floor down toward limit/8"
        );
    }

    #[test]
    fn idle_to_active_rerank_restores_quarter_floor_immediately_under_churn() {
        let limit = 64 * 1024 * 1024usize;
        let meta = limit / 8;
        let active_min = expected_active_min_floor(limit, meta);
        let dir_bytes = Arc::new(AtomicUsize::new(meta));
        let policy = AdaptivePoolPolicy::with_epoch_observations(limit, dir_bytes, 4_096);
        let idle_min = limit / 8;

        policy.add_resident_bytes(CacheClass::CompactRerank, active_min);
        policy.add_resident_bytes(CacheClass::CompactCandidates, limit / 2);
        policy.add_resident_bytes(CacheClass::Directory, meta);

        // Drive idle CompactRerank down toward limit/8 under candidate churn.
        for epoch in 0..40usize {
            for shard in 0..64usize {
                let fp = (epoch * 100 + shard + 1) as u64;
                policy.record_eviction(CacheClass::CompactCandidates, fp, 1, 64 * 1024);
                policy.record_miss(CacheClass::CompactCandidates, shard, fp, 1);
            }
            policy.force_recompute_epoch();
        }
        let idle_floor = policy.rerank_floor();
        assert!(
            idle_floor < active_min,
            "setup must reduce rerank floor below active_min ({active_min}), got {idle_floor}"
        );
        assert!(
            idle_floor >= idle_min,
            "idle rerank floor must stay >= limit/8 ({idle_min}), got {idle_floor}"
        );

        // First active rerank epoch under continuing candidate churn must immediately
        // restore the published floor to >= active_min without stepping by 2% per epoch.
        for shard in 0..256usize {
            let fp = (10_000 + shard) as u64;
            policy.record_eviction(CacheClass::CompactCandidates, fp, 1, 64 * 1024);
            policy.record_miss(CacheClass::CompactCandidates, shard, fp, 1);
        }
        policy.record_hit(CacheClass::CompactRerank, 1, 64 * 1024);
        policy.force_recompute_epoch();

        let reactivated = policy.snapshot();
        assert!(
            reactivated.rerank_floor >= active_min,
            "first active epoch must publish rerank_floor >= active_min ({active_min}), got {}",
            reactivated.rerank_floor
        );
        assert_eq!(
            policy.rerank_floor(),
            reactivated.rerank_floor,
            "published atomic rerank floor must match snapshot"
        );
        let max_cand_headroom = limit - reactivated.rerank_floor - meta;
        assert!(
            reactivated.candidates_ceiling <= max_cand_headroom,
            "reactivated rerank under churn must tighten candidate ceiling <= headroom ({max_cand_headroom}), got {}",
            reactivated.candidates_ceiling
        );
        assert_eq!(reactivated.targets.iter().sum::<usize>(), limit);
        assert!(reactivated.rerank_floor + reactivated.metadata_ceiling <= limit);
    }

    #[test]
    fn headroom_ceiling_and_candidate_hydration_relief_cases() {
        enum Scenario {
            LowMetaActiveRerankUsesFullHeadroom,
            CandidateHydrationPressureStepsHoldAndRecovers,
            SoftRerankDeferralsAndGhostsDoNotCancelReliefOrHold,
            RerankHydrationPressureCancelsHold,
            DominantCandidatePressureRelievesDespiteCollateralRerankPressure,
            NonDominantCandidatePressureCancelsRelief,
            HighMetaActiveRerankProtectsThenRelieves,
            PostReliefOngoingChurnWithRerankGhostRecoversSmoothly,
        }
        struct Case {
            name: &'static str,
            meta_bytes: usize,
            scenario: Scenario,
        }

        let limit = 64 * 1024 * 1024usize;
        let max_shift = limit / MAX_SHIFT_DIVISOR;
        let relief_shift = max_shift.saturating_mul(2).max(1);
        let cases = [
            Case {
                name: "low_meta_active_rerank_uses_full_headroom_without_bloat",
                meta_bytes: limit / 8,
                scenario: Scenario::LowMetaActiveRerankUsesFullHeadroom,
            },
            Case {
                name: "candidate_hydration_pressure_steps_down_proportionally_holds_and_recovers",
                meta_bytes: limit / 8,
                scenario: Scenario::CandidateHydrationPressureStepsHoldAndRecovers,
            },
            Case {
                name: "soft_rerank_deferrals_and_ghosts_do_not_cancel_relief_or_hold",
                meta_bytes: limit / 8,
                scenario: Scenario::SoftRerankDeferralsAndGhostsDoNotCancelReliefOrHold,
            },
            Case {
                name: "rerank_hydration_pressure_cancels_cooldown_hold",
                meta_bytes: limit / 8,
                scenario: Scenario::RerankHydrationPressureCancelsHold,
            },
            Case {
                name: "dominant_candidate_pressure_relieves_despite_collateral_rerank_pressure",
                meta_bytes: limit / 8,
                scenario:
                    Scenario::DominantCandidatePressureRelievesDespiteCollateralRerankPressure,
            },
            Case {
                name: "non_dominant_candidate_pressure_cancels_relief",
                meta_bytes: limit / 8,
                scenario: Scenario::NonDominantCandidatePressureCancelsRelief,
            },
            Case {
                name: "high_meta_active_rerank_protects_meta_and_rerank_then_relieves_on_429",
                meta_bytes: (limit / 8) * 3,
                scenario: Scenario::HighMetaActiveRerankProtectsThenRelieves,
            },
            Case {
                name: "post_relief_ongoing_candidate_churn_with_rerank_ghost_recovers_smoothly",
                meta_bytes: limit / 8,
                scenario: Scenario::PostReliefOngoingChurnWithRerankGhostRecoversSmoothly,
            },
        ];

        for case in cases {
            let dir_bytes = Arc::new(AtomicUsize::new(case.meta_bytes));
            let policy = AdaptivePoolPolicy::with_epoch_observations(limit, dir_bytes, 4_096);
            policy.add_resident_bytes(CacheClass::Directory, case.meta_bytes);
            policy.add_resident_bytes(CacheClass::CompactRerank, limit / 4);
            policy.add_resident_bytes(
                CacheClass::CompactCandidates,
                limit - case.meta_bytes - (limit / 4),
            );

            let active_min = expected_active_min_floor(limit, case.meta_bytes);
            match case.scenario {
                Scenario::LowMetaActiveRerankUsesFullHeadroom => {
                    for epoch in 0..8usize {
                        for shard in 0..128usize {
                            let fp = (epoch * 1_000 + shard + 1) as u64;
                            policy.record_eviction(CacheClass::CompactCandidates, fp, 1, 64 * 1024);
                            policy.record_miss(CacheClass::CompactCandidates, shard, fp, 1);
                        }
                        policy.record_hit(CacheClass::CompactRerank, epoch, 64 * 1024);
                        policy.force_recompute_epoch();
                        let snap = policy.snapshot();
                        assert!(
                            snap.rerank_floor >= active_min && snap.rerank_floor <= limit / 4,
                            "{}: epoch {epoch}: resident-hit-only rerank must stay in [{active_min}, {}], got {}",
                            case.name,
                            limit / 4,
                            snap.rerank_floor
                        );
                        let expected_cap = limit - snap.rerank_floor - case.meta_bytes;
                        assert_eq!(
                            snap.candidates_ceiling, expected_cap,
                            "{}: epoch {epoch}: ceiling must expose full headroom ({expected_cap})",
                            case.name
                        );
                        assert!(
                            snap.candidates_ceiling > limit / 2,
                            "{}: expected ceiling > limit/2",
                            case.name
                        );
                        assert_eq!(snap.targets.iter().sum::<usize>(), limit);
                    }
                    assert_eq!(
                        policy.rerank_floor(),
                        active_min,
                        "{}: floor must settle to data-budget-proportional active_min ({active_min})",
                        case.name
                    );
                }
                Scenario::CandidateHydrationPressureStepsHoldAndRecovers => {
                    policy.record_hit(CacheClass::CompactRerank, 0, 64 * 1024);
                    policy.record_hydration_pressure(CacheClass::CompactCandidates);
                    policy.force_recompute_epoch();
                    let after_one = policy.snapshot();
                    let expected_relieved_floor = (limit / 4) - relief_shift;
                    assert_eq!(
                        after_one.rerank_floor, expected_relieved_floor,
                        "{}: single pressure epoch must step floor down by relief_shift",
                        case.name
                    );
                    assert_eq!(
                        after_one.candidates_ceiling,
                        limit - expected_relieved_floor - case.meta_bytes,
                        "{}: relief must expose freed headroom immediately",
                        case.name
                    );
                    let expected_floor = expected_relieved_floor;

                    let hold_clean_epochs = usize::from(CAND_PRESSURE_HOLD_EPOCHS - 1);
                    for i in 0..hold_clean_epochs {
                        policy.record_hit(CacheClass::CompactRerank, i, 64 * 1024);
                        policy.force_recompute_epoch();
                        let held = policy.snapshot();
                        assert_eq!(
                            held.rerank_floor, expected_floor,
                            "{}: cooldown epoch {i} must hold floor steady",
                            case.name
                        );
                    }

                    // Once cooldown expires with no candidate churn, floor probes smoothly upward
                    // by <= max_shift per epoch and reaches >= limit/4 within 3 epochs.
                    let mut prev_floor = expected_floor;
                    for i in 0..3usize {
                        policy.record_hit(CacheClass::CompactRerank, 99 + i, 64 * 1024);
                        policy.force_recompute_epoch();
                        let next_floor = policy.rerank_floor();
                        assert!(
                            next_floor > prev_floor || next_floor >= active_min,
                            "{}: post-cooldown epoch {i} failed to advance ({next_floor} vs {prev_floor})",
                            case.name
                        );
                        assert!(
                            next_floor - prev_floor <= max_shift,
                            "{}: post-cooldown epoch {i} jumped {} > max_shift {max_shift}",
                            case.name,
                            next_floor - prev_floor
                        );
                        prev_floor = next_floor;
                    }
                    assert!(
                        prev_floor >= active_min,
                        "{}: post-cooldown clean epochs must restore rerank_floor >= active_min ({active_min}) within 3 epochs (got {prev_floor})",
                        case.name
                    );

                    // Sustained hydration pressure never drops rerank_floor below limit/8.
                    for i in 0..10usize {
                        policy.record_hit(CacheClass::CompactRerank, i, 64 * 1024);
                        policy.record_hydration_pressure(CacheClass::CompactCandidates);
                        policy.force_recompute_epoch();
                        let snap = policy.snapshot();
                        assert!(
                            snap.rerank_floor >= limit / 8,
                            "{}: sustained pressure epoch {i} breached limit/8 floor (got {})",
                            case.name,
                            snap.rerank_floor
                        );
                    }
                    assert_eq!(policy.rerank_floor(), limit / 8, "{}", case.name);
                }
                Scenario::SoftRerankDeferralsAndGhostsDoNotCancelReliefOrHold => {
                    policy.record_hit(CacheClass::CompactRerank, 0, 64 * 1024);
                    policy.record_hydration_pressure(CacheClass::CompactCandidates);
                    policy.force_recompute_epoch();
                    let held_floor = policy.rerank_floor();
                    assert!(held_floor < limit / 4, "{}", case.name);

                    // Routine CompactRerank ghost hits and soft promotion deferrals
                    // (record_rejection from RejectedByPoolPressure) must NOT cancel cooldown hold.
                    policy.record_eviction(CacheClass::CompactRerank, 777, 1, 64 * 1024);
                    policy.record_miss(CacheClass::CompactRerank, 0, 777, 1);
                    policy.record_rejection(CacheClass::CompactRerank, 0, 888, 1, 64 * 1024);
                    policy.force_recompute_epoch();
                    assert_eq!(
                        policy.rerank_floor(),
                        held_floor,
                        "{}: routine rerank ghost and soft deferral must preserve cooldown hold",
                        case.name
                    );

                    // Even under ongoing 10:1 dominant candidate hydration pressure, soft rerank
                    // promotion deferrals must NOT veto further candidate relief steps.
                    for _ in 0..10 {
                        policy.record_hydration_pressure(CacheClass::CompactCandidates);
                    }
                    policy.record_hydration_pressure(CacheClass::CompactRerank);
                    policy.record_rejection(CacheClass::CompactRerank, 0, 999, 1, 64 * 1024);
                    policy.force_recompute_epoch();
                    assert!(
                        policy.rerank_floor() < held_floor,
                        "{}: soft rerank deferral must not veto 10:1 dominant candidate relief ({} vs {held_floor})",
                        case.name,
                        policy.rerank_floor()
                    );
                }
                Scenario::RerankHydrationPressureCancelsHold => {
                    policy.record_hit(CacheClass::CompactRerank, 0, 64 * 1024);
                    policy.record_hydration_pressure(CacheClass::CompactCandidates);
                    policy.force_recompute_epoch();
                    assert!(policy.rerank_floor() < limit / 4, "{}", case.name);

                    policy.record_hydration_pressure(CacheClass::CompactRerank);
                    policy.force_recompute_epoch();
                    let restored = policy.snapshot();
                    assert!(
                        restored.rerank_floor >= active_min,
                        "{}: rerank hydration pressure must cancel cooldown hold (got {}, expected >= {active_min})",
                        case.name,
                        restored.rerank_floor
                    );
                }
                Scenario::DominantCandidatePressureRelievesDespiteCollateralRerankPressure => {
                    policy.record_hit(CacheClass::CompactRerank, 0, 64 * 1024);
                    for _ in 0..10 {
                        policy.record_hydration_pressure(CacheClass::CompactCandidates);
                    }
                    policy.record_hydration_pressure(CacheClass::CompactRerank);
                    policy.force_recompute_epoch();
                    let snap = policy.snapshot();
                    let expected_floor = (limit / 4) - relief_shift;
                    assert_eq!(
                        snap.rerank_floor, expected_floor,
                        "{}: 10:1 candidate pressure must still step floor down",
                        case.name
                    );
                    assert_eq!(
                        snap.candidates_ceiling,
                        limit - expected_floor - case.meta_bytes,
                        "{}: dominant candidate relief must open candidates_ceiling",
                        case.name
                    );
                }
                Scenario::NonDominantCandidatePressureCancelsRelief => {
                    policy.record_hit(CacheClass::CompactRerank, 0, 64 * 1024);
                    policy.record_hydration_pressure(CacheClass::CompactCandidates);
                    policy.force_recompute_epoch();
                    assert!(policy.rerank_floor() < limit / 4, "{}", case.name);

                    // 2:1 (not strictly > 2x) candidate vs rerank pressure must cancel relief.
                    policy.record_hydration_pressure(CacheClass::CompactCandidates);
                    policy.record_hydration_pressure(CacheClass::CompactCandidates);
                    policy.record_hydration_pressure(CacheClass::CompactRerank);
                    policy.force_recompute_epoch();
                    let restored = policy.snapshot();
                    assert!(
                        restored.rerank_floor >= active_min,
                        "{}: non-dominant 2:1 pressure must restore rerank_floor >= active_min ({active_min}) (got {})",
                        case.name,
                        restored.rerank_floor
                    );
                }
                Scenario::HighMetaActiveRerankProtectsThenRelieves => {
                    for shard in 0..64usize {
                        let fp = (shard + 1) as u64;
                        policy.record_eviction(CacheClass::CompactCandidates, fp, 1, 64 * 1024);
                        policy.record_miss(CacheClass::CompactCandidates, shard, fp, 1);
                    }
                    policy.record_hit(CacheClass::CompactRerank, 0, 64 * 1024);
                    policy.force_recompute_epoch();
                    let protected = policy.snapshot();
                    assert!(protected.rerank_floor >= active_min, "{}", case.name);
                    assert_eq!(
                        protected.candidates_ceiling,
                        limit - protected.rerank_floor - case.meta_bytes,
                        "{}",
                        case.name
                    );
                    assert_eq!(
                        protected.candidates_ceiling,
                        limit - protected.rerank_floor - case.meta_bytes,
                        "{}",
                        case.name
                    );

                    for i in 0..10usize {
                        policy.record_hit(CacheClass::CompactRerank, i, 64 * 1024);
                        policy.record_hydration_pressure(CacheClass::CompactCandidates);
                        policy.force_recompute_epoch();
                    }
                    let relieved = policy.snapshot();
                    assert_eq!(relieved.rerank_floor, limit / 8, "{}", case.name);
                    assert_eq!(relieved.candidates_ceiling, limit / 2, "{}", case.name);
                }
                Scenario::PostReliefOngoingChurnWithRerankGhostRecoversSmoothly => {
                    for i in 0..10usize {
                        policy.record_hit(CacheClass::CompactRerank, i, 64 * 1024);
                        policy.record_hydration_pressure(CacheClass::CompactCandidates);
                        policy.force_recompute_epoch();
                    }
                    assert_eq!(policy.rerank_floor(), limit / 8, "{}", case.name);

                    // Drain the cooldown hold epochs with ongoing candidate ghost hits (no pressure).
                    let hold_clean_epochs = usize::from(CAND_PRESSURE_HOLD_EPOCHS - 1);
                    for epoch in 0..hold_clean_epochs {
                        for shard in 0..32usize {
                            let fp = (10_000 + epoch * 100 + shard) as u64;
                            policy.record_eviction(CacheClass::CompactCandidates, fp, 1, 64 * 1024);
                            policy.record_miss(CacheClass::CompactCandidates, shard, fp, 1);
                        }
                        policy.record_hit(CacheClass::CompactRerank, epoch, 64 * 1024);
                        policy.force_recompute_epoch();
                    }
                    let before_recovery = policy.rerank_floor();
                    assert_eq!(before_recovery, limit / 8, "{}", case.name);

                    // First epoch after cooldown with ongoing candidate churn, routine rerank
                    // ghost hit, AND soft rerank deferral probes upward by <= max_shift.
                    for shard in 0..32usize {
                        let fp = (20_000 + shard) as u64;
                        policy.record_eviction(CacheClass::CompactCandidates, fp, 1, 64 * 1024);
                        policy.record_miss(CacheClass::CompactCandidates, shard, fp, 1);
                    }
                    policy.record_eviction(CacheClass::CompactRerank, 30_000, 1, 64 * 1024);
                    policy.record_miss(CacheClass::CompactRerank, 0, 30_000, 1);
                    policy.record_rejection(CacheClass::CompactRerank, 0, 30_001, 1, 64 * 1024);
                    policy.force_recompute_epoch();
                    let after_step = policy.rerank_floor();
                    assert!(
                        after_step > before_recovery,
                        "{}: floor should probe upward after cooldown ({after_step} vs {before_recovery})",
                        case.name
                    );
                    assert!(
                        after_step - before_recovery <= max_shift,
                        "{}: floor jumped by {} > max_shift {max_shift}",
                        case.name,
                        after_step - before_recovery
                    );
                    assert!(
                        after_step < limit / 4,
                        "{}: floor must not cliff-jump straight to limit/4 under ongoing churn + routine rerank ghost",
                        case.name
                    );
                }
            }
        }
    }

    #[test]
    fn elevated_rerank_floor_holds_steady_during_clean_cooldown_epochs() {
        let limit = 64 * 1024 * 1024usize;
        let max_shift = (limit / MAX_SHIFT_DIVISOR).max(1);
        let relief_shift = max_shift.saturating_mul(2);
        let dir_bytes = Arc::new(AtomicUsize::new(limit / 8));
        let policy = AdaptivePoolPolicy::with_epoch_observations(limit, dir_bytes, 4_096);
        policy.add_resident_bytes(CacheClass::Directory, limit / 8);
        policy.add_resident_bytes(CacheClass::CompactRerank, limit / 4);
        policy.add_resident_bytes(CacheClass::CompactCandidates, limit / 2);
        {
            let mut state = policy.state.lock();
            state.rerank_floor = limit / 4;
            state.targets[CacheClass::CompactRerank.index()] = limit / 4;
            state.targets[CacheClass::CompactCandidates.index()] =
                limit - (limit / 8) - (limit / 4);
        }

        policy.record_hit(CacheClass::CompactRerank, 0, 64 * 1024);
        policy.record_hydration_pressure(CacheClass::CompactCandidates);
        policy.force_recompute_epoch();
        let after_pressure = policy.rerank_floor();
        let expected = (limit / 4) - relief_shift;
        assert_eq!(after_pressure, expected);
        assert!(after_pressure > limit / 8);

        let hold_clean_epochs = usize::from(CAND_PRESSURE_HOLD_EPOCHS - 2);
        for i in 0..hold_clean_epochs {
            policy.record_hit(CacheClass::CompactRerank, i, 64 * 1024);
            policy.force_recompute_epoch();
            assert_eq!(
                policy.rerank_floor(),
                after_pressure,
                "clean cooldown epoch {i} must preserve rerank floor exactly"
            );
        }
        // An elevated legacy floor above limit/4 clamps down to limit/4 while still in cooldown.
        {
            let mut state = policy.state.lock();
            state.rerank_floor = (limit * 2) / 5;
        }
        policy.record_hit(CacheClass::CompactRerank, 0, 64 * 1024);
        policy.force_recompute_epoch();
        let clamped_stats = policy.policy_stats();
        assert!(
            clamped_stats.cand_pressure_hold_epochs > 0,
            "legacy floor clamp assertion must run before cooldown expires"
        );
        assert_eq!(clamped_stats.rerank_floor_bytes, limit / 4);
    }

    #[test]
    fn inactive_rerank_does_not_tighten_candidates_ceiling_during_relief() {
        let limit = 64 * 1024 * 1024usize;
        let meta = (limit / 8) * 3;
        let dir_bytes = Arc::new(AtomicUsize::new(meta));
        let policy = AdaptivePoolPolicy::with_epoch_observations(limit, dir_bytes, 4_096);
        policy.add_resident_bytes(CacheClass::Directory, meta);
        policy.add_resident_bytes(CacheClass::CompactCandidates, limit - meta);
        assert_eq!(policy.candidates_ceiling(), limit);

        policy.record_hydration_pressure(CacheClass::CompactCandidates);
        policy.force_recompute_epoch();
        let snap = policy.snapshot();
        assert_eq!(
            snap.candidates_ceiling, limit,
            "inactive rerank must not tighten candidates_ceiling during relief"
        );
        assert!(snap.rerank_floor < limit / 4);
        assert!(snap.rerank_floor >= limit / 8);
    }

    #[test]
    fn unmet_candidates_grow_against_higher_scoring_resident_only_rerank() {
        let limit = 64 * 1024 * 1024usize;
        let dir_bytes = Arc::new(AtomicUsize::new(limit / 8));
        let policy = AdaptivePoolPolicy::with_epoch_observations(limit, dir_bytes, 4_096);
        let initial = policy.snapshot();
        let cand_idx = CacheClass::CompactCandidates.index();
        let rerank_idx = CacheClass::CompactRerank.index();
        let initial_cand = initial.targets[cand_idx];
        let initial_rerank = initial.targets[rerank_idx];

        policy.add_resident_bytes(CacheClass::Directory, limit / 8);
        policy.add_resident_bytes(CacheClass::CompactRerank, initial_rerank);
        policy.add_resident_bytes(CacheClass::CompactCandidates, initial_cand);

        // Make resident-only CompactRerank benefit far higher than CompactCandidates ghost hits.
        for epoch in 0..6usize {
            for shard in 0..512usize {
                policy.record_hit(CacheClass::CompactRerank, shard, 256 * 1024);
            }
            for shard in 0..8usize {
                let fp = (epoch * 100 + shard + 1) as u64;
                policy.record_eviction(CacheClass::CompactCandidates, fp, 1, 64 * 1024);
                policy.record_miss(CacheClass::CompactCandidates, shard, fp, 1);
            }
            policy.force_recompute_epoch();
        }
        let after = policy.snapshot();
        assert!(
            after.targets[cand_idx] > initial_cand,
            "unmet candidates ({}) must grow past initial {initial_cand} despite higher resident-only rerank benefit",
            after.targets[cand_idx]
        );
        assert_eq!(after.targets.iter().sum::<usize>(), limit);
    }

    #[test]
    fn pressure_benefit_scale_and_probationary_donor_protection() {
        let limit = 64 * 1024 * 1024usize;
        let dir_bytes = Arc::new(AtomicUsize::new(limit / 8));
        let policy = AdaptivePoolPolicy::with_epoch_observations(limit, dir_bytes, 4_096);
        let cand_idx = CacheClass::CompactCandidates.index();
        let rerank_idx = CacheClass::CompactRerank.index();
        let l1_idx = CacheClass::HierarchicalL1.index();
        let expected_cand_benefit =
            u128::from(estimate_work_us(CacheClass::CompactCandidates, 64 * 1024)) / 64;

        // Pressure-only candidate epoch must use per-KiB scale (~73), not raw 64 KiB work (~4682).
        policy.record_hydration_pressure(CacheClass::CompactCandidates);
        policy.force_recompute_epoch();
        {
            let state = policy.state.lock();
            assert_eq!(
                state.ewma_benefit[cand_idx],
                expected_cand_benefit / EWMA_DENOM,
                "pressure benefit must match per-KiB ghost scale"
            );
        }

        // Constrain all non-compact donors to their floor so HierarchicalL1 (winning via
        // huge ghost-hit benefit) can only take from CompactCandidates / CompactRerank.
        {
            let mut state = policy.state.lock();
            let reserved = state.targets[CacheClass::Directory.index()]
                + state.targets[l1_idx]
                + state.min_floors[CacheClass::PostingFilters.index()];
            for class in CacheClass::ALL {
                let idx = class.index();
                if matches!(
                    class,
                    CacheClass::Directory
                        | CacheClass::HierarchicalL1
                        | CacheClass::CompactCandidates
                        | CacheClass::CompactRerank
                ) {
                    continue;
                }
                state.targets[idx] = state.min_floors[idx];
            }
            let remaining = limit - reserved - state.targets[cand_idx];
            let max_rr_target = (limit - limit / 8) / 2;
            state.targets[rerank_idx] = remaining
                .min(max_rr_target)
                .max(state.min_floors[rerank_idx] + 1024);
            let sum: usize = state.targets.iter().sum();
            if sum > limit {
                state.targets[cand_idx] -= sum - limit;
            } else if sum < limit {
                state.targets[cand_idx] += limit - sum;
            }
            // Reset EWMA so HierarchicalL1 ghost demand clearly beats pressure-only peers.
            state.ewma_benefit = [0; CLASS_COUNT];
            state.pending_winner = None;
            state.consecutive_wins = 0;
        }
        let before_cand = policy.snapshot().targets[cand_idx];
        let before_rerank = policy.snapshot().targets[rerank_idx];
        for epoch in 0..4usize {
            for shard in 0..128usize {
                let fp = (epoch * 1_000 + shard + 1) as u64;
                policy.record_eviction(CacheClass::HierarchicalL1, fp, 1, 256);
                policy.record_miss(CacheClass::HierarchicalL1, shard, fp, 1);
            }
            policy.record_hydration_pressure(CacheClass::CompactCandidates);
            policy.record_hydration_pressure(CacheClass::CompactRerank);
            policy.force_recompute_epoch();
        }
        let protected = policy.snapshot();
        assert_eq!(
            protected.targets[cand_idx], before_cand,
            "probationary winner must not steal from pressure-only CompactCandidates"
        );
        assert_eq!(
            protected.targets[rerank_idx], before_rerank,
            "probationary winner must not steal from pressure-only CompactRerank"
        );

        // Control: once CompactCandidates and CompactRerank have zero pressure/hits/ghosts,
        // the same winning HierarchicalL1 demand is allowed to donate from them.
        for epoch in 0..4usize {
            for shard in 0..128usize {
                let fp = (10_000 + epoch * 1_000 + shard + 1) as u64;
                policy.record_eviction(CacheClass::HierarchicalL1, fp, 1, 256);
                policy.record_miss(CacheClass::HierarchicalL1, shard, fp, 1);
            }
            policy.force_recompute_epoch();
        }
        let after_control = policy.snapshot();
        assert!(
            after_control.targets[cand_idx] < before_cand
                || after_control.targets[rerank_idx] < before_rerank,
            "control without pressure must permit donation from idle compact classes"
        );
        assert_eq!(after_control.targets.iter().sum::<usize>(), limit);
    }

    #[test]
    fn tiny_budgets_zero_to_hundred_recover_without_getting_stuck() {
        for limit in 0..=100usize {
            let dir_bytes = Arc::new(AtomicUsize::new(limit / 8));
            let policy = AdaptivePoolPolicy::with_epoch_observations(limit, dir_bytes, 4_096);
            let initial_floor = policy.rerank_floor();
            policy.add_resident_bytes(CacheClass::Directory, limit / 8);
            policy.add_resident_bytes(CacheClass::CompactRerank, initial_floor);

            // Apply candidate hydration pressure and hold expiration with ongoing churn.
            for epoch in 0..10usize {
                policy.record_hit(CacheClass::CompactRerank, epoch, 64 * 1024);
                policy.record_hydration_pressure(CacheClass::CompactCandidates);
                policy.force_recompute_epoch();
                let snap = policy.snapshot();
                assert_eq!(snap.targets.iter().sum::<usize>(), limit, "limit={limit}");
                assert!(
                    snap.rerank_floor + snap.metadata_ceiling <= limit,
                    "limit={limit}: floor {} + meta {} > limit",
                    snap.rerank_floor,
                    snap.metadata_ceiling
                );
                assert!(snap.candidates_ceiling <= limit, "limit={limit}");
            }

            // Expire cooldown and recover with ongoing candidate churn + active rerank.
            for epoch in 0..48usize {
                let fp = (epoch + 1) as u64;
                if limit > 0 {
                    policy.record_eviction(CacheClass::CompactCandidates, fp, 1, 1);
                    policy.record_miss(CacheClass::CompactCandidates, epoch, fp, 1);
                }
                policy.record_hit(CacheClass::CompactRerank, epoch, 64);
                policy.force_recompute_epoch();
            }
            let recovered = policy.snapshot();
            let expected_recovered = expected_active_min_floor(limit, limit / 8);
            assert_eq!(
                recovered.rerank_floor, expected_recovered,
                "limit={limit}: rerank floor stuck at {} instead of recovering to {expected_recovered}",
                recovered.rerank_floor
            );
            assert_eq!(
                recovered.targets.iter().sum::<usize>(),
                limit,
                "limit={limit}"
            );
        }
    }

    #[test]
    fn extreme_metadata_residency_enforces_precedence_invariants() {
        let limit = 64 * 1024 * 1024usize;
        let dir_used = (limit * 7) / 8;
        let dir_bytes = Arc::new(AtomicUsize::new(dir_used));
        let policy = AdaptivePoolPolicy::with_epoch_observations(limit, dir_bytes, 4_096);
        policy.add_resident_bytes(CacheClass::Directory, dir_used);
        policy.record_hit(CacheClass::CompactRerank, 0, 64 * 1024);
        policy.record_eviction(CacheClass::CompactCandidates, 1, 1, 64 * 1024);
        policy.record_miss(CacheClass::CompactCandidates, 0, 1, 1);
        policy.force_recompute_epoch();
        let snap_unpopulated = policy.snapshot();
        assert_eq!(snap_unpopulated.rerank_floor, limit - dir_used);
        assert!(snap_unpopulated.metadata_ceiling >= dir_used);
        assert!(snap_unpopulated.rerank_floor + snap_unpopulated.metadata_ceiling <= limit);
        // Unpopulated rerank floor must not strand remaining data budget behind candidates_ceiling.
        assert_eq!(snap_unpopulated.candidates_ceiling, limit - dir_used);
        assert_eq!(snap_unpopulated.targets.iter().sum::<usize>(), limit);

        // Once CompactRerank populates its floor, candidates_ceiling tightens to 0.
        policy.add_resident_bytes(CacheClass::CompactRerank, limit - dir_used);
        policy.record_hit(CacheClass::CompactRerank, 1, 64 * 1024);
        policy.force_recompute_epoch();
        let snap = policy.snapshot();
        assert_eq!(snap.rerank_floor, limit - dir_used);
        assert_eq!(snap.candidates_ceiling, 0);
        assert_eq!(snap.targets.iter().sum::<usize>(), limit);
    }

    #[test]
    fn unpopulated_rerank_floor_does_not_strand_candidate_ceiling() {
        let limit = 64 * 1024 * 1024usize;
        let meta = (limit * 13) / 100;
        let data_budget = limit - meta;
        let active_min = expected_active_min_floor(limit, meta);
        let dir_bytes = Arc::new(AtomicUsize::new(meta));
        let policy = AdaptivePoolPolicy::with_epoch_observations(limit, dir_bytes, 4_096);
        policy.add_resident_bytes(CacheClass::Directory, meta);

        // Step 1: CompactRerank active with 0 resident bytes -> zero stranding.
        policy.record_hit(CacheClass::CompactRerank, 0, 64 * 1024);
        policy.record_eviction(CacheClass::CompactCandidates, 1, 1, 64 * 1024);
        policy.record_miss(CacheClass::CompactCandidates, 0, 1, 1);
        policy.force_recompute_epoch();
        let zero_rr = policy.snapshot();
        assert_eq!(zero_rr.candidates_ceiling, data_budget);

        // Step 2: Half of active_min populated under ongoing candidate churn -> only populated bytes protected.
        let half_rr = active_min / 2;
        policy.add_resident_bytes(CacheClass::CompactRerank, half_rr);
        policy.record_hit(CacheClass::CompactRerank, 1, 64 * 1024);
        policy.record_eviction(CacheClass::CompactCandidates, 2, 1, 64 * 1024);
        policy.record_miss(CacheClass::CompactCandidates, 0, 2, 1);
        policy.force_recompute_epoch();
        let half_snap = policy.snapshot();
        assert_eq!(half_snap.candidates_ceiling, data_budget - half_rr);

        // Step 3: Full active_min populated -> tightens to data_budget - active_min.
        policy.add_resident_bytes(CacheClass::CompactRerank, active_min - half_rr);
        policy.record_hit(CacheClass::CompactRerank, 2, 64 * 1024);
        for _ in 0..8 {
            policy.record_eviction(CacheClass::CompactCandidates, 2, 1, 64 * 1024);
            policy.record_miss(CacheClass::CompactCandidates, 0, 2, 1);
            policy.record_hit(CacheClass::CompactRerank, 2, 64 * 1024);
            policy.force_recompute_epoch();
        }
        let full_snap = policy.snapshot();
        assert_eq!(full_snap.rerank_floor, active_min);
        assert_eq!(full_snap.candidates_ceiling, data_budget - active_min);
    }

    #[test]
    fn data_budget_proportional_rerank_floor_across_metadata_residency() {
        let limit = 64 * 1024 * 1024usize;
        for (name, meta_pct) in [
            ("zero_meta", 0usize),
            ("mp_13_pct", 13),
            ("post_filtered_38_pct", 38),
            ("heavy_75_pct", 75),
            ("extreme_875_promille", 875),
        ] {
            let meta = if meta_pct > 100 {
                (limit * meta_pct) / 1_000
            } else {
                (limit * meta_pct) / 100
            };
            let data_budget = limit - meta;
            let expected_min = expected_active_min_floor(limit, meta);
            let expected_max = (data_budget / 2)
                .min(rerank_floor_default(limit))
                .max(expected_min)
                .min(data_budget);
            let dir_bytes = Arc::new(AtomicUsize::new(meta));
            let policy = AdaptivePoolPolicy::with_epoch_observations(limit, dir_bytes, 4_096);
            policy.add_resident_bytes(CacheClass::Directory, meta);
            policy.add_resident_bytes(CacheClass::CompactRerank, expected_min);
            policy.add_resident_bytes(
                CacheClass::CompactCandidates,
                data_budget.saturating_sub(expected_min),
            );

            for epoch in 0..16usize {
                policy.record_eviction(
                    CacheClass::CompactCandidates,
                    (epoch + 1) as u64,
                    1,
                    64 * 1024,
                );
                policy.record_miss(CacheClass::CompactCandidates, epoch, (epoch + 1) as u64, 1);
                policy.record_hit(CacheClass::CompactRerank, epoch, 64 * 1024);
                policy.force_recompute_epoch();
                let snap = policy.snapshot();
                assert!(
                    snap.rerank_floor >= expected_min && snap.rerank_floor <= expected_max,
                    "case={name} epoch={epoch}: rerank_floor={} out of [{expected_min}, {expected_max}]",
                    snap.rerank_floor
                );
                assert!(
                    snap.rerank_floor + snap.metadata_ceiling <= limit,
                    "case={name} epoch={epoch}: floor + meta > limit"
                );
                assert_eq!(snap.targets.iter().sum::<usize>(), limit, "case={name}");
            }
            let settled = policy.snapshot();
            assert_eq!(
                settled.rerank_floor, expected_min,
                "case={name}: expected settled rerank_floor={expected_min}, got {}",
                settled.rerank_floor
            );
            assert_eq!(
                settled.candidates_ceiling,
                data_budget.saturating_sub(expected_min),
                "case={name}: expected settled candidates_ceiling"
            );
        }
    }

    #[test]
    fn soft_rerank_deferrals_do_not_inflate_floor_under_candidate_churn() {
        let limit = 64 * 1024 * 1024usize;
        let meta = (limit * 13) / 100;
        let expected_min = expected_active_min_floor(limit, meta);
        let dir_bytes = Arc::new(AtomicUsize::new(meta));
        let policy = AdaptivePoolPolicy::with_epoch_observations(limit, dir_bytes, 4_096);
        policy.add_resident_bytes(CacheClass::Directory, meta);
        policy.add_resident_bytes(CacheClass::CompactRerank, expected_min);
        policy.add_resident_bytes(CacheClass::CompactCandidates, limit - meta - expected_min);

        let initial_cand_target = policy.snapshot().targets[CacheClass::CompactCandidates.index()];
        for epoch in 0..24usize {
            let cand_fp = (1_000 + epoch) as u64;
            policy.record_eviction(CacheClass::CompactCandidates, cand_fp, 1, 64 * 1024);
            policy.record_miss(CacheClass::CompactCandidates, epoch, cand_fp, 1);
            // Repeatedly defer AND re-miss the same rerank page while candidate churn persists:
            // deferral-created ghosts must NOT convert into hard eviction ghost demand.
            let rr_fp = 2_000u64;
            policy.record_rejection(CacheClass::CompactRerank, epoch, rr_fp, 1, 64 * 1024);
            policy.record_miss(CacheClass::CompactRerank, epoch, rr_fp, 1);
            policy.force_recompute_epoch();
        }
        let snap = policy.snapshot();
        assert_eq!(
            snap.rerank_floor, expected_min,
            "soft rerank deferrals and re-misses under candidate churn must not inflate rerank_floor above {expected_min}"
        );
        assert!(
            snap.targets[CacheClass::CompactCandidates.index()] >= initial_cand_target,
            "soft rerank deferrals must not steal CompactCandidates target under candidate churn"
        );

        // Positive control: once CompactCandidates has no unmet demand, soft deferral + re-miss
        // still feeds CompactRerank demand and grows rerank_floor above expected_min.
        let before_positive = policy.rerank_floor();
        for epoch in 0..16usize {
            let rr_fp = 3_000 + epoch as u64;
            policy.record_rejection(CacheClass::CompactRerank, epoch, rr_fp, 1, 64 * 1024);
            policy.record_miss(CacheClass::CompactRerank, epoch, rr_fp, 1);
            policy.force_recompute_epoch();
        }
        assert!(
            policy.rerank_floor() > before_positive,
            "soft deferral + re-miss must still grow rerank_floor when candidates are satisfied ({} vs {before_positive})",
            policy.rerank_floor()
        );
    }

    #[test]
    fn soft_rerank_deferrals_never_drain_active_candidates_target_or_exceed_half_data_budget() {
        let limit = 64 * 1024 * 1024usize;
        let meta = 8 * 1024 * 1024usize;
        let data_budget = limit - meta;
        let max_rerank_target_cap = (data_budget / 2).min(limit / 2);
        let dir_bytes = Arc::new(AtomicUsize::new(meta));
        let policy = AdaptivePoolPolicy::with_epoch_observations(limit, dir_bytes, 4_096);
        policy.add_resident_bytes(CacheClass::Directory, meta);
        policy.add_resident_bytes(CacheClass::CompactRerank, 8 * 1024 * 1024);
        policy.add_resident_bytes(CacheClass::CompactCandidates, 40 * 1024 * 1024);

        // Drain all alternative donors to their min_floors (transferring slack to
        // CompactCandidates) so CompactCandidates is the only eligible donor.
        {
            let mut state = policy.state.lock();
            let mut moved = 0usize;
            for class in CacheClass::ALL {
                if matches!(
                    class,
                    CacheClass::Directory
                        | CacheClass::CompactRerank
                        | CacheClass::CompactCandidates
                ) {
                    continue;
                }
                let idx = class.index();
                let slack = state.targets[idx].saturating_sub(state.min_floors[idx]);
                state.targets[idx] -= slack;
                moved = moved.saturating_add(slack);
            }
            state.targets[CacheClass::CompactCandidates.index()] =
                state.targets[CacheClass::CompactCandidates.index()].saturating_add(moved);
            assert_eq!(state.targets.iter().sum::<usize>(), limit);
        }

        let initial_cand_target = policy.snapshot().targets[CacheClass::CompactCandidates.index()];
        let initial_rr_target = policy.snapshot().targets[CacheClass::CompactRerank.index()];
        // Active candidates with hits only (no unmet demand) + repeated soft rerank deferrals
        // must never drain CompactCandidates target even when candidates is the only donor.
        for epoch in 0..48usize {
            policy.record_hit(CacheClass::CompactCandidates, epoch, 64 * 1024);
            let rr_fp = 10_000 + epoch as u64;
            policy.record_rejection(CacheClass::CompactRerank, epoch, rr_fp, 1, 256 * 1024);
            policy.record_miss(CacheClass::CompactRerank, epoch, rr_fp, 1);
            policy.force_recompute_epoch();
        }
        let after_soft = policy.snapshot();
        assert_eq!(
            after_soft.targets[CacheClass::CompactCandidates.index()],
            initial_cand_target,
            "soft rerank deferrals must not drain active CompactCandidates target"
        );
        assert_eq!(after_soft.targets.iter().sum::<usize>(), limit);

        // Rerank eviction ghosts with ZERO hard rerank hydration 429s must also not drain
        // active CompactCandidates target.
        for epoch in 0..48usize {
            policy.record_hit(CacheClass::CompactCandidates, epoch, 64 * 1024);
            let rr_fp = 20_000 + epoch as u64;
            policy.record_eviction(CacheClass::CompactRerank, rr_fp, 1, 256 * 1024);
            policy.record_miss(CacheClass::CompactRerank, epoch, rr_fp, 1);
            policy.force_recompute_epoch();
        }
        let after_ghost = policy.snapshot();
        assert_eq!(
            after_ghost.targets[CacheClass::CompactCandidates.index()],
            initial_cand_target,
            "rerank eviction ghosts without hard rerank 429s must not drain active CompactCandidates target"
        );
        assert_eq!(after_ghost.targets.iter().sum::<usize>(), limit);

        // Hard rerank hydration pressure (>0) MAY transfer target from active candidates up to
        // min(data_budget / 2, limit / 2), conserving sum(targets) == limit.
        for epoch in 0..96usize {
            policy.record_hit(CacheClass::CompactCandidates, epoch, 64 * 1024);
            policy.record_hydration_pressure(CacheClass::CompactRerank);
            policy.force_recompute_epoch();
        }
        let after_hard = policy.snapshot();
        assert!(
            after_hard.targets[CacheClass::CompactRerank.index()] > initial_rr_target,
            "hard rerank hydration pressure must be able to grow CompactRerank target ({} <= {initial_rr_target})",
            after_hard.targets[CacheClass::CompactRerank.index()]
        );
        assert!(
            after_hard.targets[CacheClass::CompactRerank.index()] <= max_rerank_target_cap,
            "CompactRerank target must not exceed min(data_budget / 2, limit / 2) ({} > {max_rerank_target_cap})",
            after_hard.targets[CacheClass::CompactRerank.index()]
        );
        assert!(
            after_hard.targets[CacheClass::CompactCandidates.index()] < initial_cand_target,
            "hard rerank hydration pressure must draw from CompactCandidates when it is the only donor"
        );
        assert_eq!(after_hard.targets.iter().sum::<usize>(), limit);
    }

    #[test]
    fn dynamic_metadata_growth_reconciles_rerank_target_and_conserves_sum() {
        let limit = 64 * 1024 * 1024usize;
        let meta_initial = 8 * 1024 * 1024usize;
        let dir_bytes = Arc::new(AtomicUsize::new(meta_initial));
        let policy =
            AdaptivePoolPolicy::with_epoch_observations(limit, Arc::clone(&dir_bytes), 4_096);
        policy.add_resident_bytes(CacheClass::Directory, meta_initial);
        policy.add_resident_bytes(CacheClass::CompactRerank, 8 * 1024 * 1024);
        policy.add_resident_bytes(CacheClass::CompactCandidates, 40 * 1024 * 1024);

        // Drive CompactRerank target to the initial cap: (64 - 8) / 2 = 28 MiB.
        for _epoch in 0..96usize {
            policy.record_hydration_pressure(CacheClass::CompactRerank);
            policy.force_recompute_epoch();
        }
        let initial_cap = (limit - meta_initial) / 2;
        assert_eq!(
            policy.snapshot().targets[CacheClass::CompactRerank.index()],
            initial_cap
        );
        assert_eq!(policy.snapshot().targets.iter().sum::<usize>(), limit);

        // Metadata grows to 32 MiB -> data_budget = 32 MiB -> cap = 16 MiB.
        let meta_mid = 32 * 1024 * 1024usize;
        dir_bytes.store(meta_mid, std::sync::atomic::Ordering::Release);
        policy.add_resident_bytes(CacheClass::Directory, meta_mid - meta_initial);
        policy.force_recompute_epoch();
        let after_mid = policy.snapshot();
        assert_eq!(
            after_mid.targets[CacheClass::CompactRerank.index()],
            (limit - meta_mid) / 2
        );
        assert_eq!(after_mid.targets.iter().sum::<usize>(), limit);

        // Metadata exceeds 75% (56 MiB) -> data_budget = 8 MiB -> cap = 4 MiB < limit/8 (8 MiB).
        let meta_high = 56 * 1024 * 1024usize;
        dir_bytes.store(meta_high, std::sync::atomic::Ordering::Release);
        policy.add_resident_bytes(CacheClass::Directory, meta_high - meta_mid);
        policy.force_recompute_epoch();
        let after_high = policy.snapshot();
        assert_eq!(
            after_high.targets[CacheClass::CompactRerank.index()],
            (limit - meta_high) / 2
        );
        assert!(after_high.targets[CacheClass::CompactRerank.index()] < limit / 8);
        assert_eq!(after_high.targets.iter().sum::<usize>(), limit);
    }

    #[test]
    fn mutual_ghost_churn_eases_rerank_floor_to_active_min_without_rerank_hydration_429() {
        let limit = 64 * 1024 * 1024usize;
        let meta = 8 * 1024 * 1024usize;
        let expected_min = expected_active_min_floor(limit, meta);
        let max_cap = rerank_floor_default(limit);
        let dir_bytes = Arc::new(AtomicUsize::new(meta));
        let policy = AdaptivePoolPolicy::with_epoch_observations(limit, dir_bytes, 4_096);
        policy.add_resident_bytes(CacheClass::Directory, meta);
        policy.add_resident_bytes(CacheClass::CompactRerank, max_cap);
        policy.add_resident_bytes(CacheClass::CompactCandidates, limit - meta - max_cap);

        // First push rerank_floor up to its cap while candidates are idle.
        for epoch in 0..24usize {
            let rr_fp = 30_000 + epoch as u64;
            policy.record_eviction(CacheClass::CompactRerank, rr_fp, 1, 256 * 1024);
            policy.record_miss(CacheClass::CompactRerank, epoch, rr_fp, 1);
            policy.force_recompute_epoch();
        }
        assert_eq!(policy.rerank_floor(), max_cap);
        assert!(max_cap > expected_min);

        // Mutual ghost churn with ZERO hard rerank hydration 429s must ease rerank_floor
        // down to active_min_rerank_floor.
        for epoch in 0..24usize {
            let cand_fp = 40_000 + epoch as u64;
            let rr_fp = 50_000 + epoch as u64;
            policy.record_eviction(CacheClass::CompactCandidates, cand_fp, 1, 256 * 1024);
            policy.record_miss(CacheClass::CompactCandidates, epoch, cand_fp, 1);
            policy.record_eviction(CacheClass::CompactRerank, rr_fp, 1, 256 * 1024);
            policy.record_miss(CacheClass::CompactRerank, epoch, rr_fp, 1);
            policy.force_recompute_epoch();
        }
        assert_eq!(
            policy.rerank_floor(),
            expected_min,
            "mutual ghost churn without hard rerank 429s must ease rerank_floor to active_min_rerank_floor"
        );

        // Positive control: once hard rerank hydration pressure arrives, floor may rise again.
        for epoch in 0..24usize {
            let cand_fp = 60_000 + epoch as u64;
            policy.record_eviction(CacheClass::CompactCandidates, cand_fp, 1, 256 * 1024);
            policy.record_miss(CacheClass::CompactCandidates, epoch, cand_fp, 1);
            policy.record_hydration_pressure(CacheClass::CompactRerank);
            policy.force_recompute_epoch();
        }
        assert!(
            policy.rerank_floor() > expected_min,
            "hard rerank hydration pressure must allow rerank_floor to rise above active_min_rerank_floor ({} vs {expected_min})",
            policy.rerank_floor()
        );
    }

    #[test]
    fn rapid_rerank_shrink_releases_candidate_headroom_immediately() {
        let limit = 100 * 1024usize;
        let meta = 40 * 1024usize;
        let data_budget = limit - meta;
        let expected_min = expected_active_min_floor(limit, meta);
        let dir_bytes = Arc::new(AtomicUsize::new(meta));
        let policy = AdaptivePoolPolicy::with_epoch_observations(limit, dir_bytes, 4_096);
        policy.add_resident_bytes(CacheClass::Directory, meta);
        policy.add_resident_bytes(CacheClass::CompactRerank, expected_min);
        policy.add_resident_bytes(CacheClass::CompactCandidates, data_budget - expected_min);

        for epoch in 0..8usize {
            policy.record_eviction(CacheClass::CompactCandidates, epoch as u64 + 1, 1, 1024);
            policy.record_miss(CacheClass::CompactCandidates, epoch, epoch as u64 + 1, 1);
            policy.record_hit(CacheClass::CompactRerank, epoch, 1024);
            policy.force_recompute_epoch();
        }
        assert_eq!(policy.rerank_floor(), expected_min);
        assert_eq!(policy.candidates_ceiling(), data_budget - expected_min);

        // Drop rerank residency to half, then to zero: published ceiling must expand immediately.
        let half = expected_min / 2;
        policy.sub_resident_bytes(CacheClass::CompactRerank, expected_min - half);
        policy.record_eviction(CacheClass::CompactCandidates, 900, 1, 1024);
        policy.record_miss(CacheClass::CompactCandidates, 0, 900, 1);
        policy.record_hit(CacheClass::CompactRerank, 0, 1024);
        policy.force_recompute_epoch();
        assert_eq!(policy.candidates_ceiling(), data_budget - half);

        policy.sub_resident_bytes(CacheClass::CompactRerank, half);
        policy.record_eviction(CacheClass::CompactCandidates, 901, 1, 1024);
        policy.record_miss(CacheClass::CompactCandidates, 0, 901, 1);
        policy.record_hit(CacheClass::CompactRerank, 0, 1024);
        policy.force_recompute_epoch();
        assert_eq!(policy.candidates_ceiling(), data_budget);
    }

    #[test]
    fn sudden_non_directory_metadata_growth_clamps_rerank_floor_immediately() {
        let limit = 100 * 1024usize;
        let dir_used = 20 * 1024usize;
        let dir_bytes = Arc::new(AtomicUsize::new(dir_used));
        let policy = AdaptivePoolPolicy::with_epoch_observations(limit, dir_bytes, 4_096);
        policy.add_resident_bytes(CacheClass::Directory, dir_used);
        policy.add_resident_bytes(CacheClass::CompactRerank, limit / 4);
        assert_eq!(policy.rerank_floor(), limit / 4);

        // Sudden non-directory L1 metadata jump pushes total meta_resident to 60 KiB ->
        // data_budget = 40 KiB, active_max_rerank_floor_cap = 20 KiB even though dir_used is 20 KiB.
        policy.add_resident_bytes(CacheClass::HierarchicalL1, 40 * 1024);
        policy.record_hit(CacheClass::CompactRerank, 0, 1024);
        policy.force_recompute_epoch();
        let active_snap = policy.snapshot();
        assert_eq!(active_snap.rerank_floor, 20 * 1024);
        assert!(active_snap.rerank_floor + active_snap.metadata_ceiling <= limit);
    }

    #[test]
    fn automatic_recompute_boundary_and_pressure_burst_does_not_advance_epoch() {
        let limit = 64 * 1024 * 1024usize;
        let dir_bytes = Arc::new(AtomicUsize::new(0));
        let policy = AdaptivePoolPolicy::with_epoch_observations(limit, dir_bytes, 4_096);

        // Even a large burst of pressure notifications alone must NOT advance pending_obs or epoch.
        for _ in 0..5_000 {
            policy.record_hydration_pressure(CacheClass::CompactCandidates);
        }
        assert_eq!(policy.pending_obs.load(Relaxed), 0);
        assert_eq!(policy.epoch(), 0);

        // Drive real record_miss observations on shard 0 (flush stride = 64):
        // 63 * 64 = 4,032 flushed credits stay at epoch 0; the 64th stride hits 4,096 and fires epoch 1.
        for i in 0..4_095u64 {
            policy.record_miss(CacheClass::CompactCandidates, 0, i, 1);
        }
        assert_eq!(policy.pending_obs.load(Relaxed), 4_032);
        assert_eq!(policy.epoch(), 0);

        policy.record_miss(CacheClass::CompactCandidates, 0, 4_095, 1);
        assert_eq!(policy.epoch(), 1);
        assert_eq!(policy.pending_obs.load(Relaxed), 0);

        // Subsequent 4,096 misses cross threshold again and fire epoch 2.
        for i in 0..4_096u64 {
            policy.record_miss(CacheClass::CompactCandidates, 0, 10_000 + i, 1);
        }
        assert_eq!(policy.epoch(), 2);
    }

    #[test]
    fn pinned_phase_then_unhinted_candidate_pressure_bounds_rerank_floor() {
        let limit = 64 * 1024 * 1024usize;
        let meta = (limit * 175) / 1_000;
        let data_budget = limit - meta;
        let floor_cap = rerank_floor_default(limit);
        let dir_bytes = Arc::new(AtomicUsize::new(meta));
        let policy = AdaptivePoolPolicy::with_epoch_observations(limit, dir_bytes, 4_096);
        policy.add_resident_bytes(CacheClass::Directory, meta);
        policy.add_resident_bytes(CacheClass::CompactRerank, floor_cap);
        policy.add_resident_bytes(
            CacheClass::CompactCandidates,
            data_budget.saturating_sub(floor_cap),
        );

        // Phase 1: pinned traffic keeps CompactCandidates satisfied while CompactRerank
        // sees sustained hits, soft rejections, and eviction ghosts across 20 epochs.
        for epoch in 0..20usize {
            let rr_fp = (10_000 + epoch) as u64;
            policy.record_hit(CacheClass::CompactRerank, epoch, 64 * 1024);
            policy.record_eviction(CacheClass::CompactRerank, rr_fp, 1, 64 * 1024);
            policy.record_miss(CacheClass::CompactRerank, epoch, rr_fp, 1);
            policy.record_rejection(
                CacheClass::CompactRerank,
                epoch,
                rr_fp + 1_000,
                1,
                64 * 1024,
            );
            policy.force_recompute_epoch();
            let stats = policy.policy_stats();
            assert!(
                stats.rerank_floor_bytes <= floor_cap,
                "pinned epoch {epoch}: rerank_floor={} exceeded limit/4={floor_cap}",
                stats.rerank_floor_bytes
            );
            assert!(
                stats.candidates_ceiling_bytes >= data_budget.saturating_sub(floor_cap),
                "pinned epoch {epoch}: candidates_ceiling={} fell below {}",
                stats.candidates_ceiling_bytes,
                data_budget.saturating_sub(floor_cap)
            );
        }

        // Phase 2: unhinted candidate misses + hydration pressure step rerank_floor down
        // toward limit/8 and expand candidates_ceiling accordingly.
        let floor_before_pressure = policy.policy_stats().rerank_floor_bytes;
        let cand_ceil_before_pressure = policy.policy_stats().candidates_ceiling_bytes;
        for epoch in 0..8usize {
            let cand_fp = (20_000 + epoch) as u64;
            policy.record_eviction(CacheClass::CompactCandidates, cand_fp, 1, 64 * 1024);
            policy.record_miss(CacheClass::CompactCandidates, epoch, cand_fp, 1);
            policy.record_hydration_pressure(CacheClass::CompactCandidates);
            policy.record_hit(CacheClass::CompactRerank, epoch, 64 * 1024);
            policy.force_recompute_epoch();
        }
        let relieved = policy.policy_stats();
        assert_eq!(relieved.rerank_floor_bytes, limit / 8);
        assert!(relieved.rerank_floor_bytes < floor_before_pressure);
        assert!(relieved.candidates_ceiling_bytes > cand_ceil_before_pressure);
        assert_eq!(
            relieved.cand_pressure_hold_epochs,
            u64::from(CAND_PRESSURE_HOLD_EPOCHS)
        );
    }
}
