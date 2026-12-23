use super::cache_policy::{
    AdaptivePoolPolicy, CacheClass, metadata_ceiling_default, tenant_fingerprint,
};
use super::{
    IndexId, IndexSchema, LiveWalEntry, ManifestRef, ObjectRef, ProtectedCandidateBatch, Records,
    SharedWalBatchBudget, VerifiedWalFlight, WalFlightParticipant, WalRef, WalRetentionTiming,
    wal_batch_budget,
};
use parking_lot::{
    Mutex as ParkingMutex, MutexGuard as ParkingMutexGuard, RwLock, RwLockReadGuard,
    RwLockWriteGuard,
};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, VecDeque},
    hash::{Hash, Hasher},
    num::NonZeroUsize,
    ops::{Deref, DerefMut},
    sync::{
        Arc,
        atomic::{
            AtomicBool, AtomicU8, AtomicU64, AtomicUsize,
            Ordering::{Acquire, Relaxed, Release, SeqCst},
        },
    },
};
use tokio::sync::Semaphore;

const MAX_CACHE_ENTRIES: usize = 128;

pub trait CacheScope {
    fn tenant(&self) -> &str;
    fn index_id(&self) -> &IndexId;
}

pub(super) trait KeyEquivalent<K: ?Sized>: Hash {
    fn equivalent(&self, key: &K) -> bool;
    fn tenant(&self) -> &str;
}

impl<K: Eq + Hash + CacheScope> KeyEquivalent<K> for K {
    #[inline]
    fn equivalent(&self, key: &K) -> bool {
        self == key
    }

    #[inline]
    fn tenant(&self) -> &str {
        CacheScope::tenant(self)
    }
}

pub(super) trait CacheKeyCharge {
    fn heap_bytes(&self) -> usize;
}

struct LiveGuardOwner {
    live_bytes: Arc<AtomicUsize>,
    charge: usize,
}

pub(super) struct LiveAllocationGuard {
    owner: ParkingMutex<LiveGuardOwner>,
}

impl LiveAllocationGuard {
    fn new(live_bytes: &Arc<AtomicUsize>, charge: usize) -> Arc<Self> {
        if charge > 0 {
            live_bytes.fetch_add(charge, Release);
        }
        Arc::new(Self {
            owner: ParkingMutex::new(LiveGuardOwner {
                live_bytes: Arc::clone(live_bytes),
                charge,
            }),
        })
    }

    fn transfer_to(&self, new_live_bytes: &Arc<AtomicUsize>, new_charge: usize) {
        let mut owner = self.owner.lock();
        if Arc::ptr_eq(&owner.live_bytes, new_live_bytes) && owner.charge == new_charge {
            return;
        }
        if new_charge > 0 {
            new_live_bytes.fetch_add(new_charge, Release);
        }
        if owner.charge > 0 {
            owner.live_bytes.fetch_sub(owner.charge, Release);
        }
        owner.live_bytes = Arc::clone(new_live_bytes);
        owner.charge = new_charge;
    }
}

impl Drop for LiveAllocationGuard {
    fn drop(&mut self) {
        let owner = self.owner.get_mut();
        if owner.charge > 0 {
            owner.live_bytes.fetch_sub(owner.charge, Release);
        }
    }
}

/// Reference-counted cached value handle that keeps `ReadCache::live_bytes`
/// charged until every caller reference is dropped after eviction.
pub struct TrackedArc<V> {
    value: Arc<V>,
    guard: Option<Arc<LiveAllocationGuard>>,
}

impl<V> Clone for TrackedArc<V> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            value: Arc::clone(&self.value),
            guard: self.guard.clone(),
        }
    }
}

impl<V> Deref for TrackedArc<V> {
    type Target = V;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.value
    }
}

impl<V> AsRef<V> for TrackedArc<V> {
    #[inline]
    fn as_ref(&self) -> &V {
        &self.value
    }
}

impl<V: std::fmt::Debug> std::fmt::Debug for TrackedArc<V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.value.fmt(f)
    }
}

impl<V> From<Arc<V>> for TrackedArc<V> {
    #[inline]
    fn from(value: Arc<V>) -> Self {
        Self { value, guard: None }
    }
}

impl<V> TrackedArc<V> {
    #[inline]
    pub(super) fn untracked(value: V) -> Self {
        Self {
            value: Arc::new(value),
            guard: None,
        }
    }

    #[doc(hidden)]
    #[inline]
    pub fn as_arc(&self) -> &Arc<V> {
        &self.value
    }

    #[inline]
    pub fn unwrap_or_clone(self) -> V
    where
        V: Clone,
    {
        Arc::unwrap_or_clone(self.value)
    }

    #[inline]
    pub(super) fn downgrade(&self) -> WeakTrackedArc<V> {
        WeakTrackedArc {
            value: Arc::downgrade(&self.value),
            guard: self.guard.as_ref().map(Arc::downgrade),
        }
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn ptr_eq(a: &Self, b: &Self) -> bool {
        Arc::ptr_eq(&a.value, &b.value)
    }

    #[inline]
    pub(super) fn map_sharing_guard<U>(&self, f: impl FnOnce(&V) -> U) -> TrackedArc<U> {
        TrackedArc {
            value: Arc::new(f(&self.value)),
            guard: self.guard.clone(),
        }
    }

    #[inline]
    pub(super) fn guard(&self) -> Option<Arc<LiveAllocationGuard>> {
        self.guard.clone()
    }

    #[inline]
    pub(super) fn shares_guard(&self, other: &Arc<LiveAllocationGuard>) -> bool {
        self.guard.as_ref().is_some_and(|g| Arc::ptr_eq(g, other))
    }
}

pub(super) struct WeakTrackedArc<V> {
    value: std::sync::Weak<V>,
    guard: Option<std::sync::Weak<LiveAllocationGuard>>,
}

impl<V> Default for WeakTrackedArc<V> {
    #[inline]
    fn default() -> Self {
        Self {
            value: std::sync::Weak::new(),
            guard: None,
        }
    }
}

impl<V> WeakTrackedArc<V> {
    #[inline]
    pub(super) fn strong_count(&self) -> usize {
        self.value.strong_count()
    }

    #[inline]
    pub(super) fn upgrade(&self) -> Option<TrackedArc<V>> {
        let value = self.value.upgrade()?;
        let guard = match self.guard.as_ref() {
            Some(weak_guard) => Some(weak_guard.upgrade()?),
            None => None,
        };
        Some(TrackedArc { value, guard })
    }
}

fn interned_checkpoint_key_bytes(key: &CheckpointKey) -> usize {
    2usize
        .saturating_mul(size_of::<CheckpointKey>().saturating_add(key.heap_bytes()))
        .saturating_add(2 * size_of::<usize>())
        .saturating_add(size_of::<std::sync::Weak<CheckpointKey>>())
}

#[derive(Default)]
pub(super) struct CheckpointKeyInterner {
    entries: ParkingMutex<HashMap<CheckpointKey, std::sync::Weak<CheckpointKey>, FastBuildHasher>>,
    key_bytes: Arc<AtomicUsize>,
}

impl CheckpointKeyInterner {
    fn prune_locked(
        entries: &mut HashMap<CheckpointKey, std::sync::Weak<CheckpointKey>, FastBuildHasher>,
        key_bytes: &AtomicUsize,
    ) {
        let mut live_bytes = 0usize;
        entries.retain(|key, weak| {
            if weak.strong_count() > 0 {
                live_bytes = live_bytes.saturating_add(interned_checkpoint_key_bytes(key));
                true
            } else {
                false
            }
        });
        key_bytes.store(live_bytes, Release);
    }

    pub(super) fn intern(&self, key: &CheckpointKey) -> Arc<CheckpointKey> {
        let mut guard = self.entries.lock();
        if let Some(existing) = guard.get(key).and_then(std::sync::Weak::upgrade) {
            return existing;
        }
        if guard.len() >= 64 {
            Self::prune_locked(&mut guard, &self.key_bytes);
        }
        let arc = Arc::new(key.clone());
        if guard.insert(key.clone(), Arc::downgrade(&arc)).is_none() {
            self.key_bytes
                .fetch_add(interned_checkpoint_key_bytes(key), Release);
        }
        arc
    }

    pub(super) fn prune(&self) {
        let mut guard = self.entries.lock();
        Self::prune_locked(&mut guard, &self.key_bytes);
    }

    #[cfg(test)]
    pub(super) fn key_bytes(&self) -> usize {
        self.key_bytes.load(Acquire)
    }

    pub(super) fn key_bytes_handle(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.key_bytes)
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.entries.lock().len()
    }
}

pub(super) const READ_CACHE_STRIPES: usize = 128;

#[derive(Clone, Copy, Default)]
pub(super) struct FastBuildHasher;

#[derive(Default)]
pub(super) struct FastHasher(u64);

impl FastHasher {
    #[inline(always)]
    fn mix_u64(&mut self, v: u64) {
        self.0 = (self.0 ^ v)
            .wrapping_mul(0x517c_c1b7_2722_0a95)
            .rotate_left(5);
    }
}

impl Hasher for FastHasher {
    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        let mut rest = bytes;
        while rest.len() >= 8 {
            let chunk = u64::from_le_bytes(rest[..8].try_into().expect("8 bytes"));
            self.mix_u64(chunk);
            rest = &rest[8..];
        }
        if rest.len() >= 4 {
            let chunk = u64::from(u32::from_le_bytes(rest[..4].try_into().expect("4 bytes")));
            self.mix_u64(chunk);
            rest = &rest[4..];
        }
        if !rest.is_empty() {
            let mut tail = 0_u64;
            for (i, &b) in rest.iter().enumerate() {
                tail |= u64::from(b) << (i * 8);
            }
            self.mix_u64(tail);
        }
        self.mix_u64(bytes.len() as u64);
    }

    #[inline(always)]
    fn write_u8(&mut self, i: u8) {
        self.mix_u64(u64::from(i));
    }

    #[inline(always)]
    fn write_u16(&mut self, i: u16) {
        self.mix_u64(u64::from(i));
    }

    #[inline(always)]
    fn write_u32(&mut self, i: u32) {
        self.mix_u64(u64::from(i));
    }

    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        self.mix_u64(i);
    }

    #[inline(always)]
    fn write_usize(&mut self, i: usize) {
        self.mix_u64(i as u64);
    }

    #[inline(always)]
    fn finish(&self) -> u64 {
        let mut z = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

impl std::hash::BuildHasher for FastBuildHasher {
    type Hasher = FastHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastHasher(0x9e37_79b9_7f4a_7c15)
    }
}

#[inline(always)]
pub(super) fn cache_key_hash<K: Hash + ?Sized>(key: &K) -> u64 {
    let mut hasher = FastHasher(0x9e37_79b9_7f4a_7c15);
    key.hash(&mut hasher);
    hasher.finish()
}

/// Fast `Hash` helper for `ObjectRef` that avoids iterating the full path `key` and 64-byte `sha256`.
/// Consistent with `ObjectRef`'s `(key, sha256, bytes)` equality for both owned keys and `*KeyRef` lookups.
#[inline(always)]
pub(super) fn hash_object_ref_fast<H: Hasher>(object: &ObjectRef, state: &mut H) {
    object.bytes.hash(state);
    object.key.len().hash(state);
    let sha_bytes = object.sha256.as_bytes();
    let prefix_len = sha_bytes.len().min(16);
    state.write(&sha_bytes[..prefix_len]);
    sha_bytes.len().hash(state);
}

#[cfg(test)]
#[inline]
pub(super) fn cache_stripe_index<K: Hash>(key: &K) -> usize {
    (cache_key_hash(key) as usize) & (READ_CACHE_STRIPES - 1)
}

pub(super) struct ResetEvictingFlag<'a>(pub(super) &'a AtomicBool);

impl Drop for ResetEvictingFlag<'_> {
    fn drop(&mut self) {
        self.0.store(false, Release);
    }
}

pub(super) struct EvictLock(ParkingMutex<()>);

impl EvictLock {
    #[inline]
    pub(super) fn new() -> Self {
        Self(ParkingMutex::new(()))
    }

    /// Acquires the underlying `parking_lot::Mutex` without poisoning.
    #[inline]
    pub(super) fn acquire(&self) -> ParkingMutexGuard<'_, ()> {
        self.0.lock()
    }

    /// Compatibility shim for callers outside `read_cache.rs` that invoke `.lock().expect(...)`.
    #[inline]
    pub(super) fn lock(&self) -> Result<ParkingMutexGuard<'_, ()>, std::convert::Infallible> {
        Ok(self.0.lock())
    }

    #[inline]
    pub(super) fn try_acquire(&self) -> Option<ParkingMutexGuard<'_, ()>> {
        self.0.try_lock()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TrimOutcome {
    Freed(usize),
    Busy,
    Empty,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PoolRoomOutcome {
    Ready,
    NoRoom,
    BlockedByTierCeiling,
}

pub(super) type DeferredDrops = Vec<Box<dyn std::any::Any>>;

pub(super) type PoolTrimmer =
    Box<dyn Fn(usize, Option<usize>, &mut DeferredDrops) -> TrimOutcome + Send + Sync>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PoolEvictionTier {
    Rerank,
    Bulk,
    Metadata,
    Directory,
}

/// Process-local aggregate byte cap shared across all resident sub-caches of one `SnapshotCache`.
pub(super) struct SharedSnapshotBytePool {
    limit: usize,
    used_bytes: AtomicUsize,
    rerank_bytes: AtomicUsize,
    bulk_bytes: AtomicUsize,
    meta_bytes: AtomicUsize,
    dir_bytes: Arc<AtomicUsize>,
    policy: Arc<AdaptivePoolPolicy>,
    rerank_cursor: AtomicUsize,
    bulk_cursor: AtomicUsize,
    meta_cursor: AtomicUsize,
    dir_cursor: AtomicUsize,
    rerank_trim_lock: ParkingMutex<()>,
    bulk_trim_lock: ParkingMutex<()>,
    meta_trim_lock: ParkingMutex<()>,
    dir_trim_lock: ParkingMutex<()>,
    rerank_trimmers: RwLock<Vec<PoolTrimmer>>,
    bulk_trimmers: RwLock<Vec<PoolTrimmer>>,
    meta_trimmers: RwLock<Vec<PoolTrimmer>>,
    dir_trimmers: RwLock<Vec<PoolTrimmer>>,
}

impl SharedSnapshotBytePool {
    pub(super) fn new(limit: usize) -> Arc<Self> {
        let dir_bytes = Arc::new(AtomicUsize::new(0));
        let policy = AdaptivePoolPolicy::new(limit, Arc::clone(&dir_bytes));
        Arc::new(Self {
            limit,
            used_bytes: AtomicUsize::new(0),
            rerank_bytes: AtomicUsize::new(0),
            bulk_bytes: AtomicUsize::new(0),
            meta_bytes: AtomicUsize::new(0),
            dir_bytes,
            policy,
            rerank_cursor: AtomicUsize::new(0),
            bulk_cursor: AtomicUsize::new(0),
            meta_cursor: AtomicUsize::new(0),
            dir_cursor: AtomicUsize::new(0),
            rerank_trim_lock: ParkingMutex::new(()),
            bulk_trim_lock: ParkingMutex::new(()),
            meta_trim_lock: ParkingMutex::new(()),
            dir_trim_lock: ParkingMutex::new(()),
            rerank_trimmers: RwLock::new(Vec::new()),
            bulk_trimmers: RwLock::new(Vec::new()),
            meta_trimmers: RwLock::new(Vec::new()),
            dir_trimmers: RwLock::new(Vec::new()),
        })
    }

    pub(super) fn meta_ceiling(limit: usize) -> usize {
        metadata_ceiling_default(limit)
    }

    #[inline]
    pub(super) fn policy(&self) -> &Arc<AdaptivePoolPolicy> {
        &self.policy
    }

    #[inline]
    pub(super) fn rerank_floor(&self) -> usize {
        self.policy.rerank_floor()
    }

    #[inline]
    pub(super) fn metadata_ceiling(&self) -> usize {
        self.policy.metadata_ceiling()
    }

    #[inline]
    pub(super) fn candidates_ceiling(&self) -> usize {
        self.policy.candidates_ceiling()
    }

    pub(super) fn limit(&self) -> usize {
        self.limit
    }

    pub(super) fn used_bytes(&self) -> usize {
        self.used_bytes.load(Acquire)
    }

    fn tier_counter(&self, tier: PoolEvictionTier) -> &AtomicUsize {
        match tier {
            PoolEvictionTier::Rerank => &self.rerank_bytes,
            PoolEvictionTier::Bulk => &self.bulk_bytes,
            PoolEvictionTier::Metadata => &self.meta_bytes,
            PoolEvictionTier::Directory => &self.dir_bytes,
        }
    }

    fn tier_ring_parts(
        &self,
        tier: PoolEvictionTier,
    ) -> (&RwLock<Vec<PoolTrimmer>>, &ParkingMutex<()>, &AtomicUsize) {
        match tier {
            PoolEvictionTier::Rerank => (
                &self.rerank_trimmers,
                &self.rerank_trim_lock,
                &self.rerank_cursor,
            ),
            PoolEvictionTier::Bulk => {
                (&self.bulk_trimmers, &self.bulk_trim_lock, &self.bulk_cursor)
            }
            PoolEvictionTier::Metadata => {
                (&self.meta_trimmers, &self.meta_trim_lock, &self.meta_cursor)
            }
            PoolEvictionTier::Directory => {
                (&self.dir_trimmers, &self.dir_trim_lock, &self.dir_cursor)
            }
        }
    }

    pub(super) fn has_room(&self, charge: usize) -> bool {
        self.used_bytes.load(Acquire).saturating_add(charge) <= self.limit
    }

    pub(super) fn try_reserve(&self, tier: PoolEvictionTier, charge: usize) -> bool {
        loop {
            let cur = self.used_bytes.load(Acquire);
            let Some(next) = cur.checked_add(charge) else {
                return false;
            };
            if next > self.limit {
                return false;
            }
            if self
                .used_bytes
                .compare_exchange_weak(cur, next, SeqCst, Relaxed)
                .is_ok()
            {
                self.tier_counter(tier).fetch_add(charge, Release);
                return true;
            }
        }
    }

    pub(super) fn release(&self, tier: PoolEvictionTier, freed: usize) {
        if freed > 0 {
            self.tier_counter(tier).fetch_sub(freed, Release);
            self.used_bytes.fetch_sub(freed, Release);
        }
    }

    pub(super) fn register_trimmer(&self, tier: PoolEvictionTier, trimmer: PoolTrimmer) {
        self.tier_ring_parts(tier).0.write().push(trimmer);
    }

    fn trim_tier(
        &self,
        tier: PoolEvictionTier,
        charge: usize,
        surplus_floor: Option<(&AtomicUsize, usize, bool)>,
    ) -> bool {
        let (ring, trim_lock, cursor) = self.tier_ring_parts(tier);
        self.trim_ring(ring, trim_lock, cursor, charge, surplus_floor)
    }

    fn trim_ring(
        &self,
        ring: &RwLock<Vec<PoolTrimmer>>,
        trim_lock: &ParkingMutex<()>,
        cursor: &AtomicUsize,
        charge: usize,
        surplus_floor: Option<(&AtomicUsize, usize, bool)>,
    ) -> bool {
        const MAX_BUSY_RETRIES: usize = 4;
        const MAX_STALLED_PASSES: usize = 4;
        const MAX_TRIM_PASSES: usize = 64;
        let mut busy_retries = 0usize;
        let mut stalled_passes = 0usize;
        let mut best_used = usize::MAX;
        for _pass in 0..MAX_TRIM_PASSES {
            // Defer dropping evicted entries until `trimmers` and `_trim_guard` are released so
            // reentrant victim destructors never deadlock on `trim_lock`, and drain after every
            // bounded pass so concurrent pool refills cannot accumulate deferred victims unboundedly.
            let mut deferred_drops = DeferredDrops::new();
            let (should_stop, saw_freed, saw_busy) = {
                // Serialize trims per tier ring so concurrent callers share freed headroom and
                // surplus-floor trims never double-spend surplus or falsely spill on try_acquire() races.
                let _trim_guard = trim_lock.lock();
                if self.has_room(charge)
                    || surplus_floor
                        .is_some_and(|(tier_counter, floor, _)| tier_counter.load(Acquire) <= floor)
                {
                    (true, 0, false)
                } else {
                    let trimmers = ring.read();
                    let len = trimmers.len();
                    if len == 0 {
                        (true, 0, false)
                    } else {
                        let used_before = self.used_bytes.load(Acquire);
                        if best_used == usize::MAX {
                            best_used = used_before;
                        }
                        let pass_deficit = used_before
                            .saturating_add(charge)
                            .saturating_sub(self.limit)
                            .max(1);
                        let start = cursor.fetch_add(1, Relaxed) % len;
                        let mut saw_freed = 0usize;
                        let mut saw_busy = false;
                        let mut hit_stop = false;
                        for offset in 0..len {
                            let idx = (start + offset) % len;
                            let mut deficit = self
                                .used_bytes
                                .load(Acquire)
                                .saturating_add(charge)
                                .saturating_sub(self.limit)
                                .max(1);
                            let mut hard_cap = None;
                            if let Some((tier_counter, floor, enforce_hard_cap)) = surplus_floor {
                                let surplus = tier_counter.load(Acquire).saturating_sub(floor);
                                if surplus == 0 {
                                    hit_stop = true;
                                    break;
                                }
                                deficit = deficit.min(surplus);
                                if enforce_hard_cap {
                                    hard_cap = Some(surplus);
                                }
                            }
                            match trimmers[idx](deficit, hard_cap, &mut deferred_drops) {
                                TrimOutcome::Freed(freed) => {
                                    saw_freed = saw_freed.saturating_add(freed);
                                }
                                TrimOutcome::Busy => {
                                    saw_busy = true;
                                }
                                TrimOutcome::Empty => {}
                            }
                            if self.has_room(charge) {
                                hit_stop = true;
                                break;
                            }
                            if surplus_floor.is_some_and(|(tier_counter, floor, _)| {
                                tier_counter.load(Acquire) <= floor
                            }) {
                                hit_stop = true;
                                break;
                            }
                            if saw_freed >= pass_deficit {
                                break;
                            }
                        }
                        (hit_stop, saw_freed, saw_busy)
                    }
                }
            };
            drop(deferred_drops);
            if self.has_room(charge) {
                return true;
            }
            if should_stop {
                return false;
            }
            if saw_freed > 0 {
                busy_retries = 0;
                let after_used = self.used_bytes.load(Acquire);
                if after_used < best_used {
                    best_used = after_used;
                    stalled_passes = 0;
                } else {
                    stalled_passes += 1;
                    if stalled_passes >= MAX_STALLED_PASSES {
                        break;
                    }
                }
            } else if saw_busy && busy_retries < MAX_BUSY_RETRIES {
                busy_retries += 1;
                std::thread::yield_now();
            } else {
                break;
            }
        }
        self.has_room(charge)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn evict_to_make_room(&self, charge: usize, caller_tier: PoolEvictionTier) -> bool {
        matches!(
            self.evict_to_make_room_status(charge, caller_tier),
            PoolRoomOutcome::Ready
        )
    }

    pub(super) fn evict_to_make_room_status(
        &self,
        charge: usize,
        caller_tier: PoolEvictionTier,
    ) -> PoolRoomOutcome {
        let to_outcome = |ready: bool| {
            if ready {
                PoolRoomOutcome::Ready
            } else {
                PoolRoomOutcome::NoRoom
            }
        };
        if charge > self.limit {
            return PoolRoomOutcome::BlockedByTierCeiling;
        }
        // Protect a minimum Rerank working set (adaptive floor initialized at `limit / 4`) across
        // filtered bursts so hot rerank pages recover from Bulk (`packed_pages` /
        // `compact_candidates`) rather than self-evicting; cap aggregate directory + L1 metadata
        // (`Directory` + `Metadata`) at `metadata_ceiling` (initialized at `limit * 3 / 8`) and
        // always trim `Metadata` (`hierarchical_l1_partitions`) before `Directory`
        // (`centroid_directories`, `packed_manifests`, `centroids`) so L1 churn never starves
        // snapshot directories/manifests.
        let rerank_floor = self.rerank_floor();
        let meta_ceiling = self.metadata_ceiling();
        let rerank_used = self.rerank_bytes.load(Acquire);
        let meta_used = self.meta_bytes.load(Acquire);
        let dir_used = self.dir_bytes.load(Acquire);
        let combined_meta = meta_used.saturating_add(dir_used);

        match caller_tier {
            PoolEvictionTier::Metadata => {
                if combined_meta.saturating_add(charge) > meta_ceiling {
                    // If `dir_used + charge > meta_ceiling`, check whether trimming only
                    // `Metadata` can create enough pool room without touching `Directory`,
                    // `Bulk`, or `Rerank`. Return `BlockedByTierCeiling` so callers do not
                    // evict existing `Metadata` entries only to reject the incoming burst anyway.
                    if dir_used.saturating_add(charge) > meta_ceiling
                        && self
                            .used_bytes
                            .load(Acquire)
                            .saturating_sub(meta_used)
                            .saturating_add(charge)
                            > self.limit
                    {
                        return if self.has_room(charge) {
                            PoolRoomOutcome::Ready
                        } else {
                            PoolRoomOutcome::BlockedByTierCeiling
                        };
                    }
                    let meta_floor = meta_ceiling.saturating_sub(dir_used).saturating_sub(charge);
                    if meta_used > meta_floor
                        && self.trim_tier(
                            PoolEvictionTier::Metadata,
                            charge,
                            Some((&self.meta_bytes, meta_floor, false)),
                        )
                    {
                        return PoolRoomOutcome::Ready;
                    }
                    let remaining_combined = self
                        .meta_bytes
                        .load(Acquire)
                        .saturating_add(self.dir_bytes.load(Acquire));
                    if remaining_combined.saturating_add(charge) > meta_ceiling {
                        return if self.has_room(charge) {
                            PoolRoomOutcome::Ready
                        } else {
                            PoolRoomOutcome::BlockedByTierCeiling
                        };
                    }
                }
            }
            PoolEvictionTier::Directory => {
                if combined_meta.saturating_add(charge) > meta_ceiling {
                    if charge > meta_ceiling
                        && self
                            .used_bytes
                            .load(Acquire)
                            .saturating_sub(combined_meta)
                            .saturating_add(charge)
                            > self.limit
                    {
                        return if self.has_room(charge) {
                            PoolRoomOutcome::Ready
                        } else {
                            PoolRoomOutcome::BlockedByTierCeiling
                        };
                    }
                    let meta_floor = meta_ceiling.saturating_sub(dir_used).saturating_sub(charge);
                    if meta_used > meta_floor
                        && self.trim_tier(
                            PoolEvictionTier::Metadata,
                            charge,
                            Some((&self.meta_bytes, meta_floor, false)),
                        )
                    {
                        return PoolRoomOutcome::Ready;
                    }
                    let dir_floor = meta_ceiling.saturating_sub(charge);
                    if dir_used > dir_floor
                        && self.trim_tier(
                            PoolEvictionTier::Directory,
                            charge,
                            Some((&self.dir_bytes, dir_floor, false)),
                        )
                    {
                        return PoolRoomOutcome::Ready;
                    }
                    let remaining_combined = self
                        .meta_bytes
                        .load(Acquire)
                        .saturating_add(self.dir_bytes.load(Acquire));
                    if remaining_combined.saturating_add(charge) > meta_ceiling {
                        return if self.has_room(charge) {
                            PoolRoomOutcome::Ready
                        } else {
                            PoolRoomOutcome::BlockedByTierCeiling
                        };
                    }
                }
            }
            PoolEvictionTier::Rerank | PoolEvictionTier::Bulk => {
                if combined_meta > meta_ceiling {
                    let meta_floor = meta_ceiling.saturating_sub(dir_used);
                    if meta_used > meta_floor
                        && self.trim_tier(
                            PoolEvictionTier::Metadata,
                            charge,
                            Some((&self.meta_bytes, meta_floor, false)),
                        )
                    {
                        return PoolRoomOutcome::Ready;
                    }
                    if dir_used > meta_ceiling
                        && self.trim_tier(
                            PoolEvictionTier::Directory,
                            charge,
                            Some((&self.dir_bytes, meta_ceiling, false)),
                        )
                    {
                        return PoolRoomOutcome::Ready;
                    }
                }
            }
        }

        if caller_tier == PoolEvictionTier::Rerank && rerank_used < rerank_floor {
            if self.trim_tier(PoolEvictionTier::Bulk, charge, None) {
                return PoolRoomOutcome::Ready;
            }
            if self.trim_tier(PoolEvictionTier::Rerank, charge, None) {
                return PoolRoomOutcome::Ready;
            }
            if self.trim_tier(PoolEvictionTier::Metadata, charge, None) {
                return PoolRoomOutcome::Ready;
            }
            return to_outcome(self.trim_tier(PoolEvictionTier::Directory, charge, None));
        }
        if rerank_used > rerank_floor
            && self.trim_tier(
                PoolEvictionTier::Rerank,
                charge,
                Some((&self.rerank_bytes, rerank_floor, true)),
            )
        {
            return PoolRoomOutcome::Ready;
        }
        if self.trim_tier(PoolEvictionTier::Bulk, charge, None) {
            return PoolRoomOutcome::Ready;
        }
        if self.trim_tier(PoolEvictionTier::Rerank, charge, None) {
            return PoolRoomOutcome::Ready;
        }
        if self.trim_tier(PoolEvictionTier::Metadata, charge, None) {
            return PoolRoomOutcome::Ready;
        }
        to_outcome(self.trim_tier(PoolEvictionTier::Directory, charge, None))
    }
}

#[cfg(test)]
type InsertUnlockHook = Arc<ParkingMutex<Option<Box<dyn FnOnce() + Send>>>>;

pub(super) struct ReadCache<K, V> {
    pub(super) budget: usize,
    max_entries: usize,
    pub(super) per_tenant_budget: Option<usize>,
    fair_tenant_entries: bool,
    track_tenant: Arc<AtomicBool>,
    total_bytes: Arc<AtomicUsize>,
    live_bytes: Arc<AtomicUsize>,
    key_bytes: Arc<AtomicUsize>,
    table_bytes: Arc<AtomicUsize>,
    total_entries: Arc<AtomicUsize>,
    access_clock: Arc<AtomicU64>,
    pub(super) evicting: Arc<AtomicBool>,
    pub(super) evict_lock: Arc<EvictLock>,
    pub(super) stripes: Arc<[StripeSlot<K, V>; READ_CACHE_STRIPES]>,
    byte_pool: Option<Arc<SharedSnapshotBytePool>>,
    pool_tier: PoolEvictionTier,
    policy_class: Option<CacheClass>,
    #[cfg(test)]
    after_insert_unlock_hook: InsertUnlockHook,
    #[cfg(test)]
    before_evict_lock_hook: InsertUnlockHook,
}

impl<K, V> Clone for ReadCache<K, V> {
    fn clone(&self) -> Self {
        Self {
            budget: self.budget,
            max_entries: self.max_entries,
            per_tenant_budget: self.per_tenant_budget,
            fair_tenant_entries: self.fair_tenant_entries,
            track_tenant: Arc::clone(&self.track_tenant),
            total_bytes: Arc::clone(&self.total_bytes),
            live_bytes: Arc::clone(&self.live_bytes),
            key_bytes: Arc::clone(&self.key_bytes),
            table_bytes: Arc::clone(&self.table_bytes),
            total_entries: Arc::clone(&self.total_entries),
            access_clock: Arc::clone(&self.access_clock),
            evicting: Arc::clone(&self.evicting),
            evict_lock: Arc::clone(&self.evict_lock),
            stripes: Arc::clone(&self.stripes),
            byte_pool: self.byte_pool.clone(),
            pool_tier: self.pool_tier,
            policy_class: self.policy_class,
            #[cfg(test)]
            after_insert_unlock_hook: Arc::clone(&self.after_insert_unlock_hook),
            #[cfg(test)]
            before_evict_lock_hook: Arc::clone(&self.before_evict_lock_hook),
        }
    }
}

const LRU_NONE: u32 = u32::MAX;

pub(super) struct LruSlot<K, V> {
    hash: u64,
    prev: u32,
    next: u32,
    freq: AtomicU8,
    entry: CacheEntry<K, V>,
}

/// Safe open-addressed intrusive-LRU map keyed by precomputed 64-bit `cache_key_hash`,
/// avoiding redundant key hashing and per-node heap allocations inside each cache stripe.
pub(super) struct PrehashedLru<K, V> {
    slots: Vec<Option<LruSlot<K, V>>>,
    free: Vec<u32>,
    buckets: Vec<u32>, // 0 = empty; otherwise slot_idx + 1
    head: u32,
    tail: u32,
    cold_head: u32,
    len: usize,
    cold_len: usize,
}

impl<K, V> Default for PrehashedLru<K, V> {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
            buckets: Vec::new(),
            head: LRU_NONE,
            tail: LRU_NONE,
            cold_head: LRU_NONE,
            len: 0,
            cold_len: 0,
        }
    }
}

impl<K, V> PrehashedLru<K, V> {
    #[inline]
    pub(super) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(super) fn allocated_bytes(&self) -> usize {
        self.slots
            .capacity()
            .saturating_mul(size_of::<Option<LruSlot<K, V>>>())
            .saturating_add(self.free.capacity().saturating_mul(size_of::<u32>()))
            .saturating_add(self.buckets.capacity().saturating_mul(size_of::<u32>()))
    }
}

impl<K: Eq, V> PrehashedLru<K, V> {
    #[inline]
    pub(super) fn has_cold(&self) -> bool {
        self.cold_len > 0
    }

    #[inline]
    pub(super) fn cold_len(&self) -> usize {
        self.cold_len
    }

    #[inline]
    pub(super) fn has_warm(&self) -> bool {
        self.len > self.cold_len
    }

    #[inline]
    fn warm_tail_idx(&self) -> Option<usize> {
        if self.len <= self.cold_len {
            return None;
        }
        let idx = if self.cold_head != LRU_NONE {
            self.slots[self.cold_head as usize]
                .as_ref()
                .expect("live cold_head")
                .prev
        } else {
            self.tail
        };
        (idx != LRU_NONE).then_some(idx as usize)
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    fn bucket_start(hash: u64, mask: usize) -> usize {
        // Skip the low bits already consumed by stripe selection.
        ((hash >> READ_CACHE_STRIPES.trailing_zeros()) as usize) & mask
    }

    fn find_slot_pos<Q: KeyEquivalent<K> + ?Sized>(
        &self,
        hash: u64,
        key: &Q,
    ) -> Option<(usize, usize)> {
        if self.buckets.is_empty() || self.len == 0 {
            return None;
        }
        let mask = self.buckets.len() - 1;
        let mut pos = Self::bucket_start(hash, mask);
        loop {
            let encoded = self.buckets[pos];
            if encoded == 0 {
                return None;
            }
            let slot_idx = (encoded - 1) as usize;
            let slot = self.slots[slot_idx].as_ref().expect("live bucket slot");
            if slot.hash == hash && key.equivalent(slot.entry.key.as_ref()) {
                return Some((pos, slot_idx));
            }
            pos = (pos + 1) & mask;
        }
    }

    fn ensure_capacity(&mut self) {
        if self.buckets.is_empty() {
            self.buckets = vec![0; 16];
            return;
        }
        if (self.len + 1) * 4 <= self.buckets.len() * 3 {
            return;
        }
        let new_cap = self.buckets.len() * 2;
        self.buckets = vec![0; new_cap];
        let mask = new_cap - 1;
        for (slot_idx, maybe_slot) in self.slots.iter().enumerate() {
            let Some(slot) = maybe_slot else {
                continue;
            };
            let mut pos = Self::bucket_start(slot.hash, mask);
            while self.buckets[pos] != 0 {
                pos = (pos + 1) & mask;
            }
            self.buckets[pos] = (slot_idx + 1) as u32;
        }
    }

    #[inline]
    fn link_front(&mut self, slot_idx: u32) {
        let old_head = self.head;
        let slot = self.slots[slot_idx as usize].as_mut().expect("live slot");
        slot.prev = LRU_NONE;
        slot.next = old_head;
        if old_head != LRU_NONE {
            self.slots[old_head as usize]
                .as_mut()
                .expect("old head")
                .prev = slot_idx;
        } else {
            self.tail = slot_idx;
        }
        self.head = slot_idx;
    }

    #[inline]
    fn unlink(&mut self, slot_idx: u32) {
        let (prev, next) = {
            let slot = self.slots[slot_idx as usize].as_ref().expect("live slot");
            (slot.prev, slot.next)
        };
        if self.cold_head == slot_idx {
            self.cold_head = next;
        }
        if prev != LRU_NONE {
            self.slots[prev as usize].as_mut().expect("prev slot").next = next;
        } else {
            self.head = next;
        }
        if next != LRU_NONE {
            self.slots[next as usize].as_mut().expect("next slot").prev = prev;
        } else {
            self.tail = prev;
        }
        let slot = self.slots[slot_idx as usize].as_mut().expect("live slot");
        slot.prev = LRU_NONE;
        slot.next = LRU_NONE;
    }

    #[inline]
    fn link_cold_front(&mut self, slot_idx: u32) {
        let ch = self.cold_head;
        if ch == LRU_NONE {
            let old_tail = self.tail;
            {
                let slot = self.slots[slot_idx as usize].as_mut().expect("live slot");
                slot.prev = old_tail;
                slot.next = LRU_NONE;
            }
            if old_tail != LRU_NONE {
                self.slots[old_tail as usize]
                    .as_mut()
                    .expect("old tail")
                    .next = slot_idx;
            } else {
                self.head = slot_idx;
            }
            self.tail = slot_idx;
        } else {
            let prev = self.slots[ch as usize].as_ref().expect("cold head").prev;
            {
                let slot = self.slots[slot_idx as usize].as_mut().expect("live slot");
                slot.prev = prev;
                slot.next = ch;
            }
            self.slots[ch as usize].as_mut().expect("cold head").prev = slot_idx;
            if prev != LRU_NONE {
                self.slots[prev as usize].as_mut().expect("prev slot").next = slot_idx;
            } else {
                self.head = slot_idx;
            }
        }
        self.cold_head = slot_idx;
    }

    fn remove_at(&mut self, mut pos: usize, slot_idx: usize) -> CacheEntry<K, V> {
        self.unlink(slot_idx as u32);
        let mut slot = self.slots[slot_idx].take().expect("removing live slot");
        if *slot.freq.get_mut() == 0 {
            self.cold_len -= 1;
        }
        let mask = self.buckets.len() - 1;
        let mut scan = (pos + 1) & mask;
        loop {
            let encoded = self.buckets[scan];
            if encoded == 0 {
                self.buckets[pos] = 0;
                break;
            }
            let scan_slot = (encoded - 1) as usize;
            let home = Self::bucket_start(
                self.slots[scan_slot].as_ref().expect("live scan slot").hash,
                mask,
            );
            if (pos.wrapping_sub(home) & mask) < (scan.wrapping_sub(home) & mask) {
                self.buckets[pos] = encoded;
                pos = scan;
            }
            scan = (scan + 1) & mask;
        }
        self.free.push(slot_idx as u32);
        self.len -= 1;
        slot.entry
    }

    #[inline]
    pub(super) fn peek_hashed<Q: KeyEquivalent<K> + ?Sized>(
        &self,
        hash: u64,
        key: &Q,
    ) -> Option<&CacheEntry<K, V>> {
        let (_, slot_idx) = self.find_slot_pos(hash, key)?;
        self.slots[slot_idx].as_ref().map(|slot| &slot.entry)
    }

    #[inline]
    pub(super) fn peek_slot_hashed<Q: KeyEquivalent<K> + ?Sized>(
        &self,
        hash: u64,
        key: &Q,
    ) -> Option<&LruSlot<K, V>> {
        let (_, slot_idx) = self.find_slot_pos(hash, key)?;
        self.slots[slot_idx].as_ref()
    }

    #[inline]
    pub(super) fn peek_slot_mut_hashed<Q: KeyEquivalent<K> + ?Sized>(
        &mut self,
        hash: u64,
        key: &Q,
    ) -> Option<&mut LruSlot<K, V>> {
        let (_, slot_idx) = self.find_slot_pos(hash, key)?;
        self.slots[slot_idx].as_mut()
    }

    #[inline]
    pub(super) fn peek_hashed_with_freq<Q: KeyEquivalent<K> + ?Sized>(
        &self,
        hash: u64,
        key: &Q,
    ) -> Option<(u8, &CacheEntry<K, V>)> {
        let (_, slot_idx) = self.find_slot_pos(hash, key)?;
        self.slots[slot_idx]
            .as_ref()
            .map(|slot| (slot.freq.load(Relaxed), &slot.entry))
    }

    #[inline]
    pub(super) fn get_mut_hashed<Q: KeyEquivalent<K> + ?Sized>(
        &mut self,
        hash: u64,
        key: &Q,
    ) -> Option<&mut CacheEntry<K, V>> {
        let (_, slot_idx) = self.find_slot_pos(hash, key)?;
        let slot = self.slots[slot_idx].as_mut().expect("live slot");
        let freq = slot.freq.get_mut();
        let was_cold = *freq == 0;
        *freq = (*freq).saturating_add(1).min(3);
        if was_cold {
            self.cold_len -= 1;
            self.unlink(slot_idx as u32);
            self.link_front(slot_idx as u32);
        }
        self.slots[slot_idx].as_mut().map(|slot| &mut slot.entry)
    }

    pub(super) fn second_chance_hashed(&mut self, hash: u64, key: &K, new_seq: u64)
    where
        K: KeyEquivalent<K>,
    {
        let Some((_, slot_idx)) = self.find_slot_pos(hash, key) else {
            return;
        };
        let new_freq = {
            let slot = self.slots[slot_idx].as_mut().expect("live slot");
            let freq = slot.freq.get_mut();
            if *freq > 0 {
                *freq -= 1;
            }
            slot.entry.access_seq = new_seq;
            *freq
        };
        self.unlink(slot_idx as u32);
        if new_freq == 0 {
            self.cold_len += 1;
            self.link_cold_front(slot_idx as u32);
        } else {
            self.link_front(slot_idx as u32);
        }
    }

    #[inline]
    pub(super) fn peek_lru_with_freq(&self) -> Option<(u8, &CacheEntry<K, V>)> {
        if self.tail == LRU_NONE {
            return None;
        }
        self.slots[self.tail as usize]
            .as_ref()
            .map(|slot| (slot.freq.load(Relaxed), &slot.entry))
    }

    #[inline]
    pub(super) fn peek_warm_lru_with_freq(&self) -> Option<(u8, &CacheEntry<K, V>)> {
        let tail_idx = self.warm_tail_idx()?;
        self.slots[tail_idx]
            .as_ref()
            .map(|slot| (slot.freq.load(Relaxed), &slot.entry))
    }

    fn remove_tail_idx_if_within(
        &mut self,
        tail_idx: usize,
        max_charge: Option<usize>,
    ) -> Option<(Arc<K>, CacheEntry<K, V>)> {
        let (hash, mask, victim_charge) = {
            let slot = self.slots[tail_idx].as_ref().expect("live tail");
            (slot.hash, self.buckets.len() - 1, slot.entry.charge)
        };
        if max_charge.is_some_and(|cap| victim_charge > cap) {
            return None;
        }
        let mut pos = Self::bucket_start(hash, mask);
        while self.buckets[pos] != (tail_idx + 1) as u32 {
            pos = (pos + 1) & mask;
        }
        let entry = self.remove_at(pos, tail_idx);
        let key = Arc::clone(&entry.key);
        Some((key, entry))
    }

    #[cfg(test)]
    pub(super) fn pop_lru_with_clock(
        &mut self,
        on_second_chance: impl FnMut(&Arc<K>) -> u64,
    ) -> Option<(Arc<K>, CacheEntry<K, V>)> {
        self.pop_lru_with_clock_bounded(None, on_second_chance)
    }

    pub(super) fn pop_lru_with_clock_bounded(
        &mut self,
        max_charge: Option<usize>,
        mut on_second_chance: impl FnMut(&Arc<K>) -> u64,
    ) -> Option<(Arc<K>, CacheEntry<K, V>)> {
        if self.tail == LRU_NONE {
            return None;
        }
        let mut fallback_fitting_idx = None;
        loop {
            let tail_idx = self.tail as usize;
            let (freq, charge) = {
                let slot = self.slots[tail_idx].as_ref().expect("live tail");
                (slot.freq.load(Relaxed), slot.entry.charge)
            };
            if freq == 0 {
                break;
            }
            if max_charge.is_some_and(|cap| charge > cap) {
                break;
            }
            if fallback_fitting_idx.is_none() && max_charge.is_some() {
                fallback_fitting_idx = Some(tail_idx);
            }
            let new_seq = {
                let slot = self.slots[tail_idx].as_ref().expect("live tail");
                on_second_chance(&slot.entry.key)
            };
            let new_freq = freq - 1;
            {
                let slot = self.slots[tail_idx].as_mut().expect("live tail");
                *slot.freq.get_mut() = new_freq;
                slot.entry.access_seq = new_seq;
            }
            self.unlink(tail_idx as u32);
            if new_freq == 0 {
                self.cold_len += 1;
                self.link_cold_front(tail_idx as u32);
                break;
            }
            self.link_front(tail_idx as u32);
        }
        if let Some(popped) = self.remove_tail_idx_if_within(self.tail as usize, max_charge) {
            return Some(popped);
        }
        let fallback_idx = fallback_fitting_idx?;
        self.remove_tail_idx_if_within(fallback_idx, max_charge)
    }

    pub(super) fn pop_warm_lru_with_clock_bounded(
        &mut self,
        max_charge: Option<usize>,
        mut on_second_chance: impl FnMut(&Arc<K>) -> u64,
    ) -> Option<(Arc<K>, CacheEntry<K, V>)> {
        let mut victim_idx = None;
        let mut fallback_fitting_idx = None;
        while let Some(tail_idx) = self.warm_tail_idx() {
            let (freq, charge) = {
                let slot = self.slots[tail_idx].as_ref().expect("live warm tail");
                (slot.freq.load(Relaxed), slot.entry.charge)
            };
            if freq <= 1 {
                victim_idx = Some(tail_idx);
                break;
            }
            if max_charge.is_some_and(|cap| charge > cap) {
                break;
            }
            if fallback_fitting_idx.is_none() && max_charge.is_some() {
                fallback_fitting_idx = Some(tail_idx);
            }
            let new_seq = {
                let slot = self.slots[tail_idx].as_ref().expect("live warm tail");
                on_second_chance(&slot.entry.key)
            };
            {
                let slot = self.slots[tail_idx].as_mut().expect("live warm tail");
                *slot.freq.get_mut() = freq - 1;
                slot.entry.access_seq = new_seq;
            }
            self.unlink(tail_idx as u32);
            self.link_front(tail_idx as u32);
        }
        if let Some(tail_idx) = victim_idx.or_else(|| self.warm_tail_idx())
            && let Some(popped) = self.remove_tail_idx_if_within(tail_idx, max_charge)
        {
            return Some(popped);
        }
        let fallback_idx = fallback_fitting_idx?;
        self.remove_tail_idx_if_within(fallback_idx, max_charge)
    }

    pub(super) fn pop_hashed(&mut self, hash: u64, key: &K) -> Option<CacheEntry<K, V>>
    where
        K: KeyEquivalent<K>,
    {
        let (pos, slot_idx) = self.find_slot_pos(hash, key)?;
        Some(self.remove_at(pos, slot_idx))
    }

    pub(super) fn put_hashed(
        &mut self,
        hash: u64,
        entry: CacheEntry<K, V>,
    ) -> Option<CacheEntry<K, V>> {
        self.ensure_capacity();
        let mask = self.buckets.len() - 1;
        let mut pos = Self::bucket_start(hash, mask);
        while self.buckets[pos] != 0 {
            let slot_idx = (self.buckets[pos] - 1) as usize;
            let slot = self.slots[slot_idx].as_mut().expect("live bucket slot");
            if slot.hash == hash && slot.entry.key == entry.key {
                let replaced = std::mem::replace(&mut slot.entry, entry);
                let freq = slot.freq.get_mut();
                let was_cold = *freq == 0;
                *freq = (*freq).saturating_add(1).min(3);
                if was_cold {
                    self.cold_len -= 1;
                    self.unlink(slot_idx as u32);
                    self.link_front(slot_idx as u32);
                }
                return Some(replaced);
            }
            pos = (pos + 1) & mask;
        }
        let new_idx = if let Some(free_idx) = self.free.pop() {
            let idx = free_idx as usize;
            self.slots[idx] = Some(LruSlot {
                hash,
                prev: LRU_NONE,
                next: LRU_NONE,
                freq: AtomicU8::new(0),
                entry,
            });
            idx
        } else {
            let idx = self.slots.len();
            self.slots.push(Some(LruSlot {
                hash,
                prev: LRU_NONE,
                next: LRU_NONE,
                freq: AtomicU8::new(0),
                entry,
            }));
            idx
        };
        self.buckets[pos] = (new_idx + 1) as u32;
        self.len += 1;
        self.cold_len += 1;
        self.link_cold_front(new_idx as u32);
        None
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = (&Arc<K>, &CacheEntry<K, V>)> {
        self.slots
            .iter()
            .flatten()
            .map(|slot| (&slot.entry.key, &slot.entry))
    }
}

pub(super) struct CacheStripe<K, V> {
    pub(super) bytes: usize,
    key_bytes: usize,
    published_key_bytes: usize,
    table_bytes: usize,
    tenant_bytes: HashMap<String, usize, FastBuildHasher>,
    tenant_counts: HashMap<String, usize, FastBuildHasher>,
    pub(super) tenant_order: HashMap<String, VecDeque<(u64, Arc<K>)>, FastBuildHasher>,
    pub(super) entries: PrehashedLru<K, V>,
}

pub(super) struct StripeSlot<K, V> {
    lock: RwLock<CacheStripe<K, V>>,
    len: AtomicUsize,
    total_key_bytes: Arc<AtomicUsize>,
    total_table_bytes: Arc<AtomicUsize>,
}

pub(super) struct StripeWriteGuard<'a, K, V> {
    guard: RwLockWriteGuard<'a, CacheStripe<K, V>>,
    len: &'a AtomicUsize,
    total_key_bytes: &'a AtomicUsize,
    total_table_bytes: &'a AtomicUsize,
}

impl<K, V> StripeSlot<K, V> {
    #[inline]
    pub(super) fn new(
        stripe: CacheStripe<K, V>,
        total_key_bytes: Arc<AtomicUsize>,
        total_table_bytes: Arc<AtomicUsize>,
    ) -> Self {
        let len = stripe.entries.len();
        Self {
            lock: RwLock::new(stripe),
            len: AtomicUsize::new(len),
            total_key_bytes,
            total_table_bytes,
        }
    }

    #[inline]
    pub(super) fn read(&self) -> RwLockReadGuard<'_, CacheStripe<K, V>> {
        self.lock.read()
    }

    #[inline]
    pub(super) fn write(&self) -> StripeWriteGuard<'_, K, V> {
        StripeWriteGuard {
            guard: self.lock.write(),
            len: &self.len,
            total_key_bytes: &self.total_key_bytes,
            total_table_bytes: &self.total_table_bytes,
        }
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn try_write(&self) -> Option<StripeWriteGuard<'_, K, V>> {
        self.lock.try_write().map(|guard| StripeWriteGuard {
            guard,
            len: &self.len,
            total_key_bytes: &self.total_key_bytes,
            total_table_bytes: &self.total_table_bytes,
        })
    }

    #[inline]
    pub(super) fn is_empty_hint(&self) -> bool {
        self.len.load(Acquire) == 0
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn len_hint(&self) -> usize {
        self.len.load(Acquire)
    }
}

impl<K, V> Deref for StripeWriteGuard<'_, K, V> {
    type Target = CacheStripe<K, V>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.guard
    }
}

impl<K, V> DerefMut for StripeWriteGuard<'_, K, V> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.guard
    }
}

impl<K, V> Drop for StripeWriteGuard<'_, K, V> {
    #[inline]
    fn drop(&mut self) {
        // Publish committed stripe entry/key/table counters with Release before `self.guard` drops
        // so lock-free Acquire readers never observe partially updated totals.
        let key_bytes = self.guard.key_bytes;
        let published_key_bytes = self.guard.published_key_bytes;
        if key_bytes != published_key_bytes {
            if key_bytes > published_key_bytes {
                self.total_key_bytes
                    .fetch_add(key_bytes - published_key_bytes, Release);
            } else {
                self.total_key_bytes
                    .fetch_sub(published_key_bytes - key_bytes, Release);
            }
            self.guard.published_key_bytes = key_bytes;
        }
        let new_table = self.guard.entries.allocated_bytes();
        let old_table = self.guard.table_bytes;
        if new_table != old_table {
            if new_table > old_table {
                self.total_table_bytes
                    .fetch_add(new_table - old_table, Release);
            } else {
                self.total_table_bytes
                    .fetch_sub(old_table - new_table, Release);
            }
            self.guard.table_bytes = new_table;
        }
        self.len.store(self.guard.entries.len(), Release);
    }
}

impl<K, V> Drop for StripeSlot<K, V> {
    #[inline]
    fn drop(&mut self) {
        let stripe = self.lock.get_mut();
        if stripe.published_key_bytes > 0 {
            self.total_key_bytes
                .fetch_sub(stripe.published_key_bytes, Release);
            stripe.published_key_bytes = 0;
        }
        if stripe.table_bytes > 0 {
            self.total_table_bytes
                .fetch_sub(stripe.table_bytes, Release);
            stripe.table_bytes = 0;
        }
    }
}

pub(super) struct CacheEntry<K, V> {
    key: Arc<K>,
    value: TrackedArc<V>,
    charge: usize,
    key_charge: usize,
    access_seq: u64,
}

#[cfg(test)]
impl<K, V> CacheEntry<K, V> {
    pub(super) fn new(key: Arc<K>, value: Arc<V>, charge: usize, access_seq: u64) -> Self {
        Self {
            key,
            value: TrackedArc::from(value),
            charge,
            key_charge: 0,
            access_seq,
        }
    }

    pub(super) fn set_access_seq(&mut self, access_seq: u64) {
        self.access_seq = access_seq;
    }

    pub(super) fn key(&self) -> &K {
        self.key.as_ref()
    }
}

#[derive(Clone, PartialEq, Eq)]
pub struct CheckpointKey {
    pub(super) index: IndexId,
    pub(super) schema: IndexSchema,
    pub(super) manifest: ManifestRef,
}

impl Hash for CheckpointKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.index.hash(state);
        self.schema.hash(state);
        self.manifest.format_version.hash(state);
        self.manifest.generation.hash(state);
        self.manifest.indexed_through.hash(state);
        hash_object_ref_fast(&self.manifest.object, state);
    }
}

impl CacheScope for CheckpointKey {
    fn tenant(&self) -> &str {
        &self.index.tenant
    }

    fn index_id(&self) -> &IndexId {
        &self.index
    }
}

impl CheckpointKey {
    pub fn new(index: IndexId, schema: IndexSchema, manifest: ManifestRef) -> Self {
        Self {
            index,
            schema,
            manifest,
        }
    }

    pub fn manifest(&self) -> &ManifestRef {
        &self.manifest
    }
}

impl CacheKeyCharge for CheckpointKey {
    fn heap_bytes(&self) -> usize {
        self.index
            .tenant
            .capacity()
            .saturating_add(self.index.index.capacity())
            .saturating_add(self.manifest.object.key.capacity())
            .saturating_add(self.manifest.object.sha256.capacity())
    }
}

#[derive(Clone, Copy)]
pub(super) struct CheckpointKeyRef<'a> {
    pub(super) index: &'a IndexId,
    pub(super) schema: &'a IndexSchema,
    pub(super) manifest: &'a ManifestRef,
}

impl Hash for CheckpointKeyRef<'_> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.index.hash(state);
        self.schema.hash(state);
        self.manifest.format_version.hash(state);
        self.manifest.generation.hash(state);
        self.manifest.indexed_through.hash(state);
        hash_object_ref_fast(&self.manifest.object, state);
    }
}

impl KeyEquivalent<CheckpointKey> for CheckpointKeyRef<'_> {
    #[inline]
    fn equivalent(&self, key: &CheckpointKey) -> bool {
        self.index == &key.index && self.schema == &key.schema && self.manifest == &key.manifest
    }

    #[inline]
    fn tenant(&self) -> &str {
        &self.index.tenant
    }
}

#[derive(Clone, PartialEq, Eq)]
pub(crate) struct CheckpointPageKey {
    pub(super) checkpoint: Arc<CheckpointKey>,
    pub(super) object: ObjectRef,
}

impl Hash for CheckpointPageKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.checkpoint.hash(state);
        hash_object_ref_fast(&self.object, state);
    }
}

impl CacheScope for CheckpointPageKey {
    fn tenant(&self) -> &str {
        &self.checkpoint.index.tenant
    }

    fn index_id(&self) -> &IndexId {
        &self.checkpoint.index
    }
}

impl CacheKeyCharge for CheckpointPageKey {
    fn heap_bytes(&self) -> usize {
        self.object
            .key
            .capacity()
            .saturating_add(self.object.sha256.capacity())
    }
}

#[derive(Clone, Copy)]
pub(super) struct CheckpointPageKeyRef<'a> {
    pub(super) checkpoint: &'a CheckpointKey,
    pub(super) object: &'a ObjectRef,
}

impl Hash for CheckpointPageKeyRef<'_> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.checkpoint.hash(state);
        hash_object_ref_fast(self.object, state);
    }
}

impl KeyEquivalent<CheckpointPageKey> for CheckpointPageKeyRef<'_> {
    #[inline]
    fn equivalent(&self, key: &CheckpointPageKey) -> bool {
        self.checkpoint == key.checkpoint.as_ref() && self.object == &key.object
    }

    #[inline]
    fn tenant(&self) -> &str {
        CacheScope::tenant(self.checkpoint)
    }
}

#[derive(Clone, Copy)]
pub(super) struct CheckpointPagePartsRef<'a> {
    pub(super) checkpoint: CheckpointKeyRef<'a>,
    pub(super) object: &'a ObjectRef,
}

impl Hash for CheckpointPagePartsRef<'_> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.checkpoint.hash(state);
        hash_object_ref_fast(self.object, state);
    }
}

impl KeyEquivalent<CheckpointPageKey> for CheckpointPagePartsRef<'_> {
    #[inline]
    fn equivalent(&self, key: &CheckpointPageKey) -> bool {
        self.checkpoint.equivalent(key.checkpoint.as_ref()) && self.object == &key.object
    }

    #[inline]
    fn tenant(&self) -> &str {
        KeyEquivalent::tenant(&self.checkpoint)
    }
}

#[derive(Clone, PartialEq, Eq)]
pub(super) struct CheckpointPointKey {
    pub(super) checkpoint: CheckpointKey,
    pub(super) object: ObjectRef,
    pub(super) key: Arc<str>,
}

impl Hash for CheckpointPointKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.checkpoint.hash(state);
        hash_object_ref_fast(&self.object, state);
        self.key.hash(state);
    }
}

impl CacheScope for CheckpointPointKey {
    fn tenant(&self) -> &str {
        &self.checkpoint.index.tenant
    }

    fn index_id(&self) -> &IndexId {
        &self.checkpoint.index
    }
}

impl CacheKeyCharge for CheckpointPointKey {
    fn heap_bytes(&self) -> usize {
        self.checkpoint
            .heap_bytes()
            .saturating_add(self.object.key.capacity())
            .saturating_add(self.object.sha256.capacity())
            .saturating_add(self.key.len())
    }
}

#[derive(Clone, Copy)]
pub(super) struct CheckpointPointKeyRef<'a> {
    pub(super) checkpoint: &'a CheckpointKey,
    pub(super) object: &'a ObjectRef,
    pub(super) key: &'a str,
}

impl Hash for CheckpointPointKeyRef<'_> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.checkpoint.hash(state);
        hash_object_ref_fast(self.object, state);
        self.key.hash(state);
    }
}

impl KeyEquivalent<CheckpointPointKey> for CheckpointPointKeyRef<'_> {
    #[inline]
    fn equivalent(&self, key: &CheckpointPointKey) -> bool {
        self.checkpoint == &key.checkpoint
            && self.object == &key.object
            && self.key == key.key.as_ref()
    }

    #[inline]
    fn tenant(&self) -> &str {
        CacheScope::tenant(self.checkpoint)
    }
}

#[derive(Clone, PartialEq, Eq)]
pub(super) struct WalKey {
    pub(super) index: IndexId,
    pub(super) schema: IndexSchema,
    pub(super) reference: WalRef,
}

impl Hash for WalKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.index.hash(state);
        self.schema.hash(state);
        hash_object_ref_fast(&self.reference.object, state);
        self.reference.token.hash(state);
        self.reference.request_id.hash(state);
        self.reference.digest.hash(state);
        self.reference.slot.hash(state);
    }
}

impl CacheScope for WalKey {
    fn tenant(&self) -> &str {
        &self.index.tenant
    }

    fn index_id(&self) -> &IndexId {
        &self.index
    }
}

impl CacheKeyCharge for WalKey {
    fn heap_bytes(&self) -> usize {
        self.index
            .tenant
            .capacity()
            .saturating_add(self.index.index.capacity())
            .saturating_add(self.reference.object.key.capacity())
            .saturating_add(self.reference.object.sha256.capacity())
            .saturating_add(self.reference.request_id.capacity())
            .saturating_add(self.reference.digest.capacity())
    }
}

impl WalKey {
    pub(super) fn owned_key_bytes(&self) -> usize {
        self.index.tenant.len()
            + self.index.index.len()
            + self.reference.object.key.len()
            + self.reference.object.sha256.len()
            + self.reference.request_id.len()
            + self.reference.digest.len()
    }
}

#[derive(Clone, Copy)]
pub(super) struct WalKeyRef<'a> {
    pub(super) index: &'a IndexId,
    pub(super) schema: &'a IndexSchema,
    pub(super) reference: &'a WalRef,
}

impl Hash for WalKeyRef<'_> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.index.hash(state);
        self.schema.hash(state);
        hash_object_ref_fast(&self.reference.object, state);
        self.reference.token.hash(state);
        self.reference.request_id.hash(state);
        self.reference.digest.hash(state);
        self.reference.slot.hash(state);
    }
}

impl KeyEquivalent<WalKey> for WalKeyRef<'_> {
    #[inline]
    fn equivalent(&self, key: &WalKey) -> bool {
        self.index == &key.index && self.schema == &key.schema && self.reference == &key.reference
    }

    #[inline]
    fn tenant(&self) -> &str {
        &self.index.tenant
    }
}

// Weak entries can help overlapping readers even for batches that bypass the
// resident cache. Dropping the last reader still frees the decoded payload and
// releases its original reservation. No index/epoch-wide trust is implied.
pub(super) type LiveWalBatches = ReadCache<WalKey, std::sync::Mutex<LiveWalEntry>>;

impl LiveWalBatches {
    pub(super) fn verified(
        &self,
        key: &WalKey,
        owner: &SharedWalBatchBudget,
    ) -> Option<TrackedArc<wal_batch_budget::BudgetedWalBatch>> {
        let entry = self.get(key)?;
        let batch = entry.lock().expect("live WAL batch").batch.upgrade()?;
        batch.reserved_by(owner).then_some(batch)
    }

    fn entry(&self, key: &WalKey) -> Option<TrackedArc<std::sync::Mutex<LiveWalEntry>>> {
        if let Some(entry) = self.get(key) {
            return Some(entry);
        }
        // Includes the LRU node, owned key, weak handles, lock and allocator overhead.
        let charge = 1024 + key.owned_key_bytes();
        (charge <= self.budget)
            .then(|| self.remember(key.clone(), std::sync::Mutex::default(), charge))
    }

    pub(super) fn participate(
        &self,
        key: &WalKey,
        slots: &Arc<Semaphore>,
    ) -> Option<WalFlightParticipant> {
        let permit = slots.clone().try_acquire_owned().ok()?;
        let entry = self.entry(key)?;
        let mut state = entry.lock().expect("live WAL batch");
        let flight = state.flight.upgrade().unwrap_or_else(|| {
            let flight = Arc::new(VerifiedWalFlight::default());
            state.flight = Arc::downgrade(&flight);
            flight
        });
        Some(WalFlightParticipant {
            flight,
            _permit: permit,
        })
    }

    pub(super) fn observe(
        &self,
        key: &WalKey,
        batch: &TrackedArc<wal_batch_budget::BudgetedWalBatch>,
    ) {
        if let Some(entry) = self.entry(key) {
            entry.lock().expect("live WAL batch").batch = batch.downgrade();
        }
    }
}

#[derive(Clone, PartialEq, Eq)]
pub(super) struct FilteredPageKey {
    pub(super) index: IndexId,
    pub(super) object: ObjectRef,
    pub(super) schema: IndexSchema,
    pub(super) watermark: u64,
    pub(super) first: String,
    pub(super) last: String,
    pub(super) bytes: u64,
    pub(super) summary: Option<[u64; 4]>,
    pub(super) filter: Arc<str>,
}

impl Hash for FilteredPageKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.index.hash(state);
        hash_object_ref_fast(&self.object, state);
        self.schema.hash(state);
        self.watermark.hash(state);
        self.first.hash(state);
        self.last.hash(state);
        self.bytes.hash(state);
        self.summary.hash(state);
        self.filter.hash(state);
    }
}

impl CacheScope for FilteredPageKey {
    fn tenant(&self) -> &str {
        &self.index.tenant
    }

    fn index_id(&self) -> &IndexId {
        &self.index
    }
}

impl CacheKeyCharge for FilteredPageKey {
    fn heap_bytes(&self) -> usize {
        self.index
            .tenant
            .capacity()
            .saturating_add(self.index.index.capacity())
            .saturating_add(self.object.key.capacity())
            .saturating_add(self.object.sha256.capacity())
            .saturating_add(self.first.capacity())
            .saturating_add(self.last.capacity())
            .saturating_add(self.filter.len())
    }
}

#[cfg(test)]
static TEST_SCOPE_INDEX: std::sync::LazyLock<IndexId> = std::sync::LazyLock::new(|| IndexId {
    tenant: "test-tenant".into(),
    index: "test-index".into(),
});

#[cfg(test)]
impl CacheScope for &str {
    fn tenant(&self) -> &str {
        TEST_SCOPE_INDEX.tenant.as_str()
    }

    fn index_id(&self) -> &IndexId {
        &TEST_SCOPE_INDEX
    }
}

#[cfg(test)]
impl CacheKeyCharge for &str {
    fn heap_bytes(&self) -> usize {
        0
    }
}

#[cfg(test)]
impl CacheScope for usize {
    fn tenant(&self) -> &str {
        TEST_SCOPE_INDEX.tenant.as_str()
    }

    fn index_id(&self) -> &IndexId {
        &TEST_SCOPE_INDEX
    }
}

#[cfg(test)]
impl CacheKeyCharge for usize {
    fn heap_bytes(&self) -> usize {
        0
    }
}

pub(super) struct FilteredPage {
    pub(super) records: Arc<Records>,
    pub(super) sequences: Vec<u64>,
}

pub(super) struct CachedCandidateBatch(pub(super) Arc<dyn ProtectedCandidateBatch>);

const RERANK_KEY_INDEX_MIN_DOCS: usize = 16;
const MAX_DERIVED_FILTER_COLUMNS_PER_PAGE: usize = 16;
const HIGH_CARDINALITY_MIN_ROWS: usize = 16;
const MAX_DERIVED_DICT_STRINGS: usize = 1024;

static EMPTY_METADATA: std::sync::LazyLock<BTreeMap<String, serde_json::Value>> =
    std::sync::LazyLock::new(BTreeMap::new);

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DerivedCellTag {
    Missing = 0,
    Null = 1,
    BoolFalse = 2,
    BoolTrue = 3,
    String = 4,
    Int64 = 5,
    UInt64 = 6,
    Float64 = 7,
}

#[derive(Clone, Copy, Debug)]
enum DerivedNumber {
    Int64(i64),
    UInt64(u64),
    Float64(f64),
}

impl DerivedNumber {
    #[inline]
    fn to_json_number(self) -> serde_json::Number {
        match self {
            Self::Int64(v) => serde_json::Number::from(v),
            Self::UInt64(v) => serde_json::Number::from(v),
            Self::Float64(v) => serde_json::Number::from_f64(v).expect("validated finite f64"),
        }
    }

    #[inline]
    fn cmp_derived(self, other: Self) -> std::cmp::Ordering {
        match (self, other) {
            (Self::Int64(a), Self::Int64(b)) => a.cmp(&b),
            (Self::UInt64(a), Self::UInt64(b)) => a.cmp(&b),
            (Self::Int64(a), Self::UInt64(b)) => i128::from(a).cmp(&i128::from(b)),
            (Self::UInt64(a), Self::Int64(b)) => i128::from(a).cmp(&i128::from(b)),
            (Self::Float64(a), Self::Float64(b)) => a.partial_cmp(&b).expect("finite f64"),
            _ => s3v_filter::compare_numbers(&self.to_json_number(), &other.to_json_number())
                .expect("finite derived numbers"),
        }
    }

    #[inline]
    fn cmp_json_number(self, expected: &serde_json::Number) -> Option<std::cmp::Ordering> {
        match self {
            Self::Int64(a) if !expected.is_f64() => {
                if let Some(b) = expected.as_i64() {
                    Some(a.cmp(&b))
                } else {
                    expected.as_u64().map(|b| i128::from(a).cmp(&i128::from(b)))
                }
            }
            Self::UInt64(a) if !expected.is_f64() => {
                if let Some(b) = expected.as_u64() {
                    Some(a.cmp(&b))
                } else {
                    expected.as_i64().map(|b| i128::from(a).cmp(&i128::from(b)))
                }
            }
            Self::Float64(a) if expected.is_f64() => expected
                .as_f64()
                .filter(|b| b.is_finite())
                .and_then(|b| a.partial_cmp(&b)),
            _ => s3v_filter::compare_numbers(&self.to_json_number(), expected),
        }
    }

    #[inline]
    fn eq_exact_json_number(self, expected: &serde_json::Number) -> bool {
        match self {
            Self::Int64(a) => !expected.is_f64() && expected.as_i64() == Some(a),
            Self::UInt64(a) => !expected.is_f64() && expected.as_u64() == Some(a),
            Self::Float64(a) => expected.is_f64() && expected.as_f64() == Some(a),
        }
    }
}

enum ParsedTargetValue<'de> {
    Null,
    Bool(bool),
    BorrowedStr(&'de str),
    OwnedStr(String),
    Int64(i64),
    UInt64(u64),
    Float64(f64),
    Unsupported,
}

struct KeyMatchSeed<'a> {
    target: &'a str,
}

impl<'de> serde::de::DeserializeSeed<'de> for KeyMatchSeed<'_> {
    type Value = bool;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_str(self)
    }
}

impl<'de> serde::de::Visitor<'de> for KeyMatchSeed<'_> {
    type Value = bool;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON object field key")
    }

    #[inline]
    fn visit_borrowed_str<E>(self, v: &'de str) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(v == self.target)
    }

    #[inline]
    fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(v == self.target)
    }

    #[inline]
    fn visit_string<E>(self, v: String) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(v == self.target)
    }
}

struct TargetValueSeed;

impl<'de> serde::de::DeserializeSeed<'de> for TargetValueSeed {
    type Value = ParsedTargetValue<'de>;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }
}

impl<'de> serde::de::Visitor<'de> for TargetValueSeed {
    type Value = ParsedTargetValue<'de>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON metadata value")
    }

    #[inline]
    fn visit_unit<E>(self) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(ParsedTargetValue::Null)
    }

    #[inline]
    fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(ParsedTargetValue::Bool(v))
    }

    #[inline]
    fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(ParsedTargetValue::Int64(v))
    }

    #[inline]
    fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        if let Ok(i) = i64::try_from(v) {
            Ok(ParsedTargetValue::Int64(i))
        } else {
            Ok(ParsedTargetValue::UInt64(v))
        }
    }

    #[inline]
    fn visit_f64<E>(self, v: f64) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        if v.is_finite() {
            Ok(ParsedTargetValue::Float64(v))
        } else {
            Err(serde::de::Error::custom("non-finite float metadata value"))
        }
    }

    #[inline]
    fn visit_borrowed_str<E>(self, v: &'de str) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(ParsedTargetValue::BorrowedStr(v))
    }

    #[inline]
    fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(ParsedTargetValue::OwnedStr(v.to_owned()))
    }

    #[inline]
    fn visit_string<E>(self, v: String) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(ParsedTargetValue::OwnedStr(v))
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: serde::de::SeqAccess<'de>,
    {
        while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
        Ok(ParsedTargetValue::Unsupported)
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: serde::de::MapAccess<'de>,
    {
        while map
            .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
            .is_some()
        {}
        Ok(ParsedTargetValue::Unsupported)
    }
}

struct SingleFieldMapVisitor<'a> {
    target: &'a str,
}

impl<'de> serde::de::Visitor<'de> for SingleFieldMapVisitor<'_> {
    type Value = Option<ParsedTargetValue<'de>>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON metadata object")
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: serde::de::MapAccess<'de>,
    {
        let mut found = None;
        while let Some(is_target) = map.next_key_seed(KeyMatchSeed {
            target: self.target,
        })? {
            if is_target {
                found = Some(map.next_value_seed(TargetValueSeed)?);
            } else {
                let _ = map.next_value::<serde::de::IgnoredAny>()?;
            }
        }
        Ok(found)
    }
}

fn parse_single_field_from_json<'de>(
    span: &'de [u8],
    field: &str,
) -> crate::Result<Option<ParsedTargetValue<'de>>> {
    if span.is_empty() {
        return Ok(None);
    }
    let mut de = serde_json::Deserializer::from_slice(span);
    let found =
        serde::Deserializer::deserialize_map(&mut de, SingleFieldMapVisitor { target: field })
            .map_err(|_| crate::QueryError::Corrupt("corrupt cached rerank metadata".into()))?;
    de.end()
        .map_err(|_| crate::QueryError::Corrupt("corrupt cached rerank metadata".into()))?;
    Ok(found)
}

struct DerivedColumn {
    tags: Box<[DerivedCellTag]>,
    all_missing: bool,
    has_null: bool,
    has_bool_false: bool,
    has_bool_true: bool,
    has_string: bool,
    has_missing: bool,
    has_present: bool,
    dict_values: Box<[Box<str>]>,
    string_ids: Box<[u16]>,
    num_bits: Box<[u64]>,
    num_min: Option<DerivedNumber>,
    num_max: Option<DerivedNumber>,
    all_numeric: bool,
    reserved_bytes: usize,
}

#[inline]
fn set_bit_range(dst: &mut [u64], bit_start: usize, bit_end: usize) {
    if bit_start >= bit_end {
        return;
    }
    let first_word = bit_start >> 6;
    let last_word = (bit_end - 1) >> 6;
    let start_mask = !0_u64 << (bit_start & 63);
    let end_bits = bit_end & 63;
    let end_mask = if end_bits == 0 {
        !0_u64
    } else {
        (1_u64 << end_bits) - 1
    };
    if first_word == last_word {
        dst[first_word] |= start_mask & end_mask;
    } else {
        dst[first_word] |= start_mask;
        for w in &mut dst[first_word + 1..last_word] {
            *w = !0_u64;
        }
        dst[last_word] |= end_mask;
    }
}

impl DerivedColumn {
    #[inline]
    fn number_at(&self, row: usize) -> Option<DerivedNumber> {
        if self.all_missing || self.num_bits.is_empty() {
            return None;
        }
        match self.tags[row] {
            DerivedCellTag::Int64 => Some(DerivedNumber::Int64(self.num_bits[row] as i64)),
            DerivedCellTag::UInt64 => Some(DerivedNumber::UInt64(self.num_bits[row])),
            DerivedCellTag::Float64 => {
                Some(DerivedNumber::Float64(f64::from_bits(self.num_bits[row])))
            }
            _ => None,
        }
    }

    #[inline]
    fn all_only_null(&self) -> bool {
        self.has_null
            && !self.has_missing
            && !self.has_bool_false
            && !self.has_bool_true
            && !self.has_string
            && self.num_min.is_none()
    }

    #[inline]
    fn all_only_bool(&self, expected: bool) -> bool {
        let (want, other) = if expected {
            (self.has_bool_true, self.has_bool_false)
        } else {
            (self.has_bool_false, self.has_bool_true)
        };
        want && !other
            && !self.has_missing
            && !self.has_null
            && !self.has_string
            && self.num_min.is_none()
    }

    #[inline]
    fn all_only_string(&self) -> bool {
        self.has_string
            && !self.has_missing
            && !self.has_null
            && !self.has_bool_false
            && !self.has_bool_true
            && self.num_min.is_none()
    }

    #[inline]
    fn page_summary_eval_eq(&self, value: &serde_json::Value) -> Option<bool> {
        match value {
            serde_json::Value::Null => {
                if !self.has_null {
                    Some(false)
                } else if self.all_only_null() {
                    Some(true)
                } else {
                    None
                }
            }
            serde_json::Value::Bool(b) => {
                let has = if *b {
                    self.has_bool_true
                } else {
                    self.has_bool_false
                };
                if !has {
                    Some(false)
                } else if self.all_only_bool(*b) {
                    Some(true)
                } else {
                    None
                }
            }
            serde_json::Value::String(s) => {
                if !self.has_string {
                    Some(false)
                } else if self.dict_values.len() == 1 {
                    if self.dict_values[0].as_ref() != s.as_str() {
                        Some(false)
                    } else if self.all_only_string() {
                        Some(true)
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            serde_json::Value::Number(n) => {
                let (Some(min), Some(max)) = (self.num_min, self.num_max) else {
                    return Some(false);
                };
                if min.cmp_json_number(n) == Some(std::cmp::Ordering::Greater)
                    || max.cmp_json_number(n) == Some(std::cmp::Ordering::Less)
                {
                    Some(false)
                } else {
                    None
                }
            }
            serde_json::Value::Array(_) | serde_json::Value::Object(_) => Some(false),
        }
    }

    #[inline]
    fn page_summary_eval_numeric_eq(&self, value: &serde_json::Number) -> Option<bool> {
        let (Some(min), Some(max)) = (self.num_min, self.num_max) else {
            return Some(false);
        };
        if min.cmp_json_number(value) == Some(std::cmp::Ordering::Greater)
            || max.cmp_json_number(value) == Some(std::cmp::Ordering::Less)
        {
            Some(false)
        } else if self.all_numeric
            && min.cmp_json_number(value) == Some(std::cmp::Ordering::Equal)
            && max.cmp_json_number(value) == Some(std::cmp::Ordering::Equal)
        {
            Some(true)
        } else {
            None
        }
    }

    #[inline]
    fn page_summary_eval(&self, filter: &s3v_filter::Filter) -> Option<bool> {
        match filter {
            s3v_filter::Filter::Eq { value, .. } => self.page_summary_eval_eq(value),
            s3v_filter::Filter::Ne { value, .. } => self.page_summary_eval_eq(value).map(|m| !m),
            s3v_filter::Filter::NumericEq { value, .. } => self.page_summary_eval_numeric_eq(value),
            s3v_filter::Filter::NumericNe { value, .. } => {
                self.page_summary_eval_numeric_eq(value).map(|m| !m)
            }
            s3v_filter::Filter::Gt { value, .. } => {
                let (Some(min), Some(max)) = (self.num_min, self.num_max) else {
                    return Some(false);
                };
                match max.cmp_json_number(value) {
                    None | Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal) => {
                        Some(false)
                    }
                    Some(std::cmp::Ordering::Greater) => {
                        if self.all_numeric
                            && min.cmp_json_number(value) == Some(std::cmp::Ordering::Greater)
                        {
                            Some(true)
                        } else {
                            None
                        }
                    }
                }
            }
            s3v_filter::Filter::Gte { value, .. } => {
                let (Some(min), Some(max)) = (self.num_min, self.num_max) else {
                    return Some(false);
                };
                match max.cmp_json_number(value) {
                    None | Some(std::cmp::Ordering::Less) => Some(false),
                    Some(std::cmp::Ordering::Greater | std::cmp::Ordering::Equal) => {
                        if self.all_numeric
                            && matches!(
                                min.cmp_json_number(value),
                                Some(std::cmp::Ordering::Greater | std::cmp::Ordering::Equal)
                            )
                        {
                            Some(true)
                        } else {
                            None
                        }
                    }
                }
            }
            s3v_filter::Filter::Lt { value, .. } => {
                let (Some(min), Some(max)) = (self.num_min, self.num_max) else {
                    return Some(false);
                };
                match min.cmp_json_number(value) {
                    None | Some(std::cmp::Ordering::Greater | std::cmp::Ordering::Equal) => {
                        Some(false)
                    }
                    Some(std::cmp::Ordering::Less) => {
                        if self.all_numeric
                            && max.cmp_json_number(value) == Some(std::cmp::Ordering::Less)
                        {
                            Some(true)
                        } else {
                            None
                        }
                    }
                }
            }
            s3v_filter::Filter::Lte { value, .. } => {
                let (Some(min), Some(max)) = (self.num_min, self.num_max) else {
                    return Some(false);
                };
                match min.cmp_json_number(value) {
                    None | Some(std::cmp::Ordering::Greater) => Some(false),
                    Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal) => {
                        if self.all_numeric
                            && matches!(
                                max.cmp_json_number(value),
                                Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
                            )
                        {
                            Some(true)
                        } else {
                            None
                        }
                    }
                }
            }
            s3v_filter::Filter::In { .. } => {
                if !self.has_present {
                    Some(false)
                } else {
                    None
                }
            }
            s3v_filter::Filter::Nin { .. } => {
                if !self.has_present {
                    Some(true)
                } else {
                    None
                }
            }
            s3v_filter::Filter::Exists { exists, .. } => {
                if *exists {
                    if !self.has_present {
                        Some(false)
                    } else if !self.has_missing {
                        Some(true)
                    } else {
                        None
                    }
                } else if !self.has_missing {
                    Some(false)
                } else if !self.has_present {
                    Some(true)
                } else {
                    None
                }
            }
            s3v_filter::Filter::And { .. } | s3v_filter::Filter::Or { .. } => None,
        }
    }

    #[inline]
    fn eval_eq_row(&self, row: usize, value: &serde_json::Value) -> bool {
        if self.all_missing {
            return false;
        }
        match self.tags[row] {
            DerivedCellTag::Missing => false,
            DerivedCellTag::Null => value.is_null(),
            DerivedCellTag::BoolFalse => value.as_bool() == Some(false),
            DerivedCellTag::BoolTrue => value.as_bool() == Some(true),
            DerivedCellTag::String => value
                .as_str()
                .is_some_and(|s| self.dict_values[self.string_ids[row] as usize].as_ref() == s),
            DerivedCellTag::Int64 => {
                DerivedNumber::Int64(self.num_bits[row] as i64).eq_exact_value(value)
            }
            DerivedCellTag::UInt64 => {
                DerivedNumber::UInt64(self.num_bits[row]).eq_exact_value(value)
            }
            DerivedCellTag::Float64 => {
                DerivedNumber::Float64(f64::from_bits(self.num_bits[row])).eq_exact_value(value)
            }
        }
    }

    #[inline]
    fn eval_in_row(&self, row: usize, values: &[serde_json::Value]) -> bool {
        if self.all_missing {
            return false;
        }
        match self.tags[row] {
            DerivedCellTag::Missing => false,
            DerivedCellTag::Null => values.iter().any(serde_json::Value::is_null),
            DerivedCellTag::BoolFalse => values.iter().any(|v| v.as_bool() == Some(false)),
            DerivedCellTag::BoolTrue => values.iter().any(|v| v.as_bool() == Some(true)),
            DerivedCellTag::String => {
                let actual = self.dict_values[self.string_ids[row] as usize].as_ref();
                values.iter().any(|v| v.as_str() == Some(actual))
            }
            DerivedCellTag::Int64 => {
                let actual = DerivedNumber::Int64(self.num_bits[row] as i64);
                values.iter().any(|v| {
                    v.as_number().is_some_and(|n| {
                        actual.cmp_json_number(n) == Some(std::cmp::Ordering::Equal)
                    })
                })
            }
            DerivedCellTag::UInt64 => {
                let actual = DerivedNumber::UInt64(self.num_bits[row]);
                values.iter().any(|v| {
                    v.as_number().is_some_and(|n| {
                        actual.cmp_json_number(n) == Some(std::cmp::Ordering::Equal)
                    })
                })
            }
            DerivedCellTag::Float64 => {
                let actual = DerivedNumber::Float64(f64::from_bits(self.num_bits[row]));
                values.iter().any(|v| {
                    v.as_number().is_some_and(|n| {
                        actual.cmp_json_number(n) == Some(std::cmp::Ordering::Equal)
                    })
                })
            }
        }
    }

    #[inline]
    fn eval_at(&self, row: usize, filter: &s3v_filter::Filter) -> bool {
        if let Some(summary) = self.page_summary_eval(filter) {
            return summary;
        }
        match filter {
            s3v_filter::Filter::Eq { value, .. } => self.eval_eq_row(row, value),
            s3v_filter::Filter::Ne { value, .. } => !self.eval_eq_row(row, value),
            s3v_filter::Filter::NumericEq { value, .. } => self
                .number_at(row)
                .is_some_and(|num| num.cmp_json_number(value) == Some(std::cmp::Ordering::Equal)),
            s3v_filter::Filter::NumericNe { value, .. } => !self
                .number_at(row)
                .is_some_and(|num| num.cmp_json_number(value) == Some(std::cmp::Ordering::Equal)),
            s3v_filter::Filter::Gt { value, .. } => {
                self.number_at(row)
                    .and_then(|num| num.cmp_json_number(value))
                    == Some(std::cmp::Ordering::Greater)
            }
            s3v_filter::Filter::Gte { value, .. } => matches!(
                self.number_at(row)
                    .and_then(|num| num.cmp_json_number(value)),
                Some(std::cmp::Ordering::Greater | std::cmp::Ordering::Equal)
            ),
            s3v_filter::Filter::Lt { value, .. } => {
                self.number_at(row)
                    .and_then(|num| num.cmp_json_number(value))
                    == Some(std::cmp::Ordering::Less)
            }
            s3v_filter::Filter::Lte { value, .. } => matches!(
                self.number_at(row)
                    .and_then(|num| num.cmp_json_number(value)),
                Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
            ),
            s3v_filter::Filter::In { values, .. } => self.eval_in_row(row, values),
            s3v_filter::Filter::Nin { values, .. } => !self.eval_in_row(row, values),
            s3v_filter::Filter::Exists { exists, .. } => {
                let is_present = !self.all_missing && self.tags[row] != DerivedCellTag::Missing;
                is_present == *exists
            }
            s3v_filter::Filter::And { .. } | s3v_filter::Filter::Or { .. } => {
                unreachable!("compound filter handled at outer level")
            }
        }
    }

    fn fill_mask_range(
        &self,
        filter: &s3v_filter::Filter,
        row_range: std::ops::Range<usize>,
        dst: &mut [u64],
    ) {
        let row_len = row_range.len();
        if row_len == 0 {
            return;
        }
        if let Some(summary) = self.page_summary_eval(filter) {
            if summary {
                set_bit_range(dst, 0, row_len);
            }
            return;
        }
        let start = row_range.start;
        match filter {
            s3v_filter::Filter::Eq { value, .. } => {
                if self.all_missing {
                    return;
                }
                match value {
                    serde_json::Value::Null => {
                        for (bit_idx, &tag) in self.tags[row_range].iter().enumerate() {
                            if tag == DerivedCellTag::Null {
                                dst[bit_idx >> 6] |= 1_u64 << (bit_idx & 63);
                            }
                        }
                    }
                    serde_json::Value::Bool(b) => {
                        let expected = if *b {
                            DerivedCellTag::BoolTrue
                        } else {
                            DerivedCellTag::BoolFalse
                        };
                        for (bit_idx, &tag) in self.tags[row_range].iter().enumerate() {
                            if tag == expected {
                                dst[bit_idx >> 6] |= 1_u64 << (bit_idx & 63);
                            }
                        }
                    }
                    serde_json::Value::String(s) => {
                        let Ok(target_id) = self
                            .dict_values
                            .binary_search_by(|d| d.as_ref().cmp(s.as_str()))
                        else {
                            return;
                        };
                        let target_id = target_id as u16;
                        for (bit_idx, row) in row_range.enumerate() {
                            if self.tags[row] == DerivedCellTag::String
                                && self.string_ids[row] == target_id
                            {
                                dst[bit_idx >> 6] |= 1_u64 << (bit_idx & 63);
                            }
                        }
                    }
                    serde_json::Value::Number(_) => {
                        for (bit_idx, row) in row_range.enumerate() {
                            if self.eval_eq_row(row, value) {
                                dst[bit_idx >> 6] |= 1_u64 << (bit_idx & 63);
                            }
                        }
                    }
                    serde_json::Value::Array(_) | serde_json::Value::Object(_) => {}
                }
            }
            s3v_filter::Filter::Ne { value, .. } => {
                if self.all_missing {
                    set_bit_range(dst, 0, row_len);
                    return;
                }
                if let serde_json::Value::String(s) = value {
                    let Ok(target_id) = self
                        .dict_values
                        .binary_search_by(|d| d.as_ref().cmp(s.as_str()))
                    else {
                        set_bit_range(dst, 0, row_len);
                        return;
                    };
                    let target_id = target_id as u16;
                    for (bit_idx, row) in row_range.enumerate() {
                        if self.tags[row] != DerivedCellTag::String
                            || self.string_ids[row] != target_id
                        {
                            dst[bit_idx >> 6] |= 1_u64 << (bit_idx & 63);
                        }
                    }
                } else {
                    for (bit_idx, row) in row_range.enumerate() {
                        if !self.eval_eq_row(row, value) {
                            dst[bit_idx >> 6] |= 1_u64 << (bit_idx & 63);
                        }
                    }
                }
            }
            s3v_filter::Filter::Exists { exists, .. } => {
                if self.all_missing {
                    if !*exists {
                        set_bit_range(dst, 0, row_len);
                    }
                    return;
                }
                for (bit_idx, &tag) in self.tags[row_range].iter().enumerate() {
                    if (tag != DerivedCellTag::Missing) == *exists {
                        dst[bit_idx >> 6] |= 1_u64 << (bit_idx & 63);
                    }
                }
            }
            _ => {
                for row in row_range {
                    if self.eval_at(row, filter) {
                        let bit_idx = row - start;
                        dst[bit_idx >> 6] |= 1_u64 << (bit_idx & 63);
                    }
                }
            }
        }
    }

    fn resident_bytes(&self, field_name: &str) -> usize {
        let dict_bytes: usize = self
            .dict_values
            .iter()
            .map(|s| std::mem::size_of::<Box<str>>().saturating_add(s.len()))
            .sum();
        std::mem::size_of::<DerivedColumnEntry>()
            .saturating_add(std::mem::size_of::<Box<str>>())
            .saturating_add(field_name.len())
            .saturating_add(
                self.tags
                    .len()
                    .saturating_mul(std::mem::size_of::<DerivedCellTag>()),
            )
            .saturating_add(
                self.string_ids
                    .len()
                    .saturating_mul(std::mem::size_of::<u16>()),
            )
            .saturating_add(
                self.num_bits
                    .len()
                    .saturating_mul(std::mem::size_of::<u64>()),
            )
            .saturating_add(dict_bytes)
    }
}

impl DerivedNumber {
    #[inline]
    fn eq_exact_value(self, value: &serde_json::Value) -> bool {
        value
            .as_number()
            .is_some_and(|n| self.eq_exact_json_number(n))
    }
}

enum DerivedColumnEntry {
    Column(DerivedColumn),
    FallbackJson,
    PoolDenied { needed_bytes: usize },
}

struct DerivedFilterCache {
    byte_pool: Option<Arc<SharedSnapshotBytePool>>,
    bytes_counter: Option<Arc<AtomicUsize>>,
    build_lock: ParkingMutex<()>,
    slots: RwLock<Vec<(Box<str>, DerivedColumnEntry)>>,
    total_reserved_bytes: AtomicUsize,
}

impl DerivedFilterCache {
    fn new(
        byte_pool: Option<Arc<SharedSnapshotBytePool>>,
        bytes_counter: Option<Arc<AtomicUsize>>,
    ) -> Self {
        Self {
            byte_pool,
            bytes_counter,
            build_lock: ParkingMutex::new(()),
            slots: RwLock::new(Vec::new()),
            total_reserved_bytes: AtomicUsize::new(0),
        }
    }

    fn release_all_reserved(&self) {
        let freed = self.total_reserved_bytes.swap(0, SeqCst);
        if freed > 0 {
            if let Some(counter) = &self.bytes_counter {
                counter.fetch_sub(freed, Release);
            }
            if let Some(pool) = &self.byte_pool {
                pool.release(PoolEvictionTier::Rerank, freed);
            }
        }
    }
}

impl Drop for DerivedFilterCache {
    fn drop(&mut self) {
        self.release_all_reserved();
    }
}

enum BuiltDerivedColumn {
    Column(DerivedColumn),
    FallbackJson,
}

fn filter_leaf_field(filter: &s3v_filter::Filter) -> Option<&str> {
    match filter {
        s3v_filter::Filter::Eq { field, .. }
        | s3v_filter::Filter::NumericEq { field, .. }
        | s3v_filter::Filter::Ne { field, .. }
        | s3v_filter::Filter::NumericNe { field, .. }
        | s3v_filter::Filter::Gt { field, .. }
        | s3v_filter::Filter::Gte { field, .. }
        | s3v_filter::Filter::Lt { field, .. }
        | s3v_filter::Filter::Lte { field, .. }
        | s3v_filter::Filter::In { field, .. }
        | s3v_filter::Filter::Nin { field, .. }
        | s3v_filter::Filter::Exists { field, .. } => Some(field.as_str()),
        s3v_filter::Filter::And { .. } | s3v_filter::Filter::Or { .. } => None,
    }
}

fn filter_leaf_requires_json_fallback(filter: &s3v_filter::Filter) -> bool {
    match filter {
        s3v_filter::Filter::Eq { value, .. } | s3v_filter::Filter::Ne { value, .. } => {
            matches!(
                value,
                serde_json::Value::Array(_) | serde_json::Value::Object(_)
            )
        }
        s3v_filter::Filter::In { values, .. } | s3v_filter::Filter::Nin { values, .. } => {
            values.iter().any(|v| {
                matches!(
                    v,
                    serde_json::Value::Array(_) | serde_json::Value::Object(_)
                )
            })
        }
        _ => false,
    }
}

#[inline]
fn slab_range(ends: &[u32], row: usize) -> std::ops::Range<usize> {
    let start = if row == 0 { 0 } else { ends[row - 1] as usize };
    let end = ends[row] as usize;
    start..end
}

/// Open-addressed `u32` hash index mapping document keys to row indices in [`CachedRerankPage`].
/// Capacity is a power of two at <= 50% load factor; `0` means empty and `1 + idx` encodes `idx`.
pub(super) struct RerankKeyIndex {
    buckets: Box<[u32]>,
}

impl RerankKeyIndex {
    fn build(len: usize, keys: &[u8], key_ends: &[u32]) -> Option<Self> {
        if len < RERANK_KEY_INDEX_MIN_DOCS || len >= u32::MAX as usize {
            return None;
        }
        let cap = len
            .checked_mul(2)
            .and_then(usize::checked_next_power_of_two)?;
        let mut buckets = vec![0_u32; cap];
        let mask = cap - 1;
        for idx in 0..len {
            let key_bytes = &keys[slab_range(key_ends, idx)];
            let key_str = std::str::from_utf8(key_bytes).expect("valid UTF-8 rerank key");
            let mut pos = (cache_key_hash(key_str) as usize) & mask;
            while buckets[pos] != 0 {
                pos = (pos + 1) & mask;
            }
            buckets[pos] = (idx + 1) as u32;
        }
        Some(Self {
            buckets: buckets.into_boxed_slice(),
        })
    }

    #[inline]
    fn lookup(&self, keys: &[u8], key_ends: &[u32], key: &str) -> Option<usize> {
        let mask = self.buckets.len() - 1;
        let mut pos = (cache_key_hash(key) as usize) & mask;
        let key_bytes = key.as_bytes();
        loop {
            let encoded = self.buckets[pos];
            if encoded == 0 {
                return None;
            }
            let idx = (encoded - 1) as usize;
            if &keys[slab_range(key_ends, idx)] == key_bytes {
                return Some(idx);
            }
            pos = (pos + 1) & mask;
        }
    }

    #[inline]
    fn bytes(&self) -> usize {
        self.buckets
            .len()
            .saturating_mul(std::mem::size_of::<u32>())
    }
}

enum CachedRerankVectors {
    F32(Box<[f32]>),
    F16(Box<[u16]>),
}

/// Slab-packed canonical rerank documents loaded into `compact_rerank_pages`.
/// Uses an open-addressed `u32` hash index for pages with `>= 16` docs and binary search for smaller pages.
pub(super) struct CachedRerankPage {
    len: usize,
    dim: usize,
    keys: Box<[u8]>,
    key_ends: Box<[u32]>,
    sequences: Box<[u64]>,
    vectors: CachedRerankVectors,
    vector_ends: Option<Box<[u32]>>,
    metadata_json: Box<[u8]>,
    metadata_ends: Box<[u32]>,
    texts: Box<[u8]>,
    text_ends: Box<[u32]>,
    has_text: Option<Box<[u8]>>,
    inv_norms: Option<Box<[f64]>>,
    prevalidated: bool,
    pub(super) key_index: Option<RerankKeyIndex>,
    derived_columns: std::sync::OnceLock<Box<DerivedFilterCache>>,
}

impl CachedRerankPage {
    fn from_docs(
        docs: impl ExactSizeIterator<Item = s3v_proto::VersionedDocument>,
        metric: Option<s3v_proto::Metric>,
        prevalidated: bool,
    ) -> Self {
        let len = docs.len();
        if len == 0 {
            let inv_norms = (metric == Some(s3v_proto::Metric::Cosine)).then(Box::default);
            return Self {
                len: 0,
                dim: 0,
                keys: Box::default(),
                key_ends: Box::default(),
                sequences: Box::default(),
                vectors: CachedRerankVectors::F32(Box::default()),
                vector_ends: None,
                metadata_json: Box::default(),
                metadata_ends: Box::default(),
                texts: Box::default(),
                text_ends: Box::default(),
                has_text: None,
                inv_norms,
                prevalidated,
                key_index: None,
                derived_columns: std::sync::OnceLock::new(),
            };
        }

        let mut keys = Vec::new();
        let mut key_ends = Vec::with_capacity(len);
        let mut sequences = Vec::with_capacity(len);
        let mut vectors_f16: Vec<u16> = Vec::new();
        let mut vectors_f32: Vec<f32> = Vec::new();
        let mut using_f16 = true;
        let mut first_dim: Option<usize> = None;
        let mut vector_ends: Option<Vec<u32>> = None;
        let mut metadata_json = Vec::new();
        let mut metadata_ends = Vec::new();
        let mut any_metadata = false;
        let mut texts = Vec::new();
        let mut text_ends = Vec::new();
        let mut has_text: Option<Vec<u8>> = None;
        let compute_inv_norms = metric == Some(s3v_proto::Metric::Cosine);
        let mut inv_norms = if compute_inv_norms {
            Vec::with_capacity(len)
        } else {
            Vec::new()
        };

        for (row, doc) in docs.enumerate() {
            keys.extend_from_slice(doc.document.key.as_bytes());
            key_ends.push(u32::try_from(keys.len()).expect("rerank key slab fits u32"));
            sequences.push(doc.sequence);

            let doc_dim = doc.document.vector.len();
            match first_dim {
                None => {
                    first_dim = Some(doc_dim);
                    vectors_f16.reserve(len.saturating_mul(doc_dim));
                }
                Some(expected_dim) if doc_dim != expected_dim && vector_ends.is_none() => {
                    let mut ends = Vec::with_capacity(len);
                    for prev in 1..=row {
                        ends.push(
                            u32::try_from(prev.saturating_mul(expected_dim))
                                .expect("rerank vector slab fits u32"),
                        );
                    }
                    vector_ends = Some(ends);
                }
                _ => {}
            }
            if compute_inv_norms {
                inv_norms.push(1.0 / crate::vector_l2_norm(&doc.document.vector));
            }
            if using_f16 {
                let rollback_len = vectors_f16.len();
                for &v in &doc.document.vector {
                    let h = s3v_format::f32_to_f16(v);
                    if s3v_format::f16_to_f32(h).to_bits() == v.to_bits() {
                        vectors_f16.push(h);
                    } else {
                        using_f16 = false;
                        vectors_f16.truncate(rollback_len);
                        let total_expected = first_dim
                            .map_or(0, |d| len.saturating_mul(d))
                            .max(rollback_len.saturating_add(doc_dim));
                        vectors_f32.reserve(total_expected);
                        vectors_f32.extend(vectors_f16.drain(..).map(s3v_format::f16_to_f32));
                        vectors_f16 = Vec::new();
                        vectors_f32.extend_from_slice(&doc.document.vector);
                        break;
                    }
                }
            } else {
                vectors_f32.extend_from_slice(&doc.document.vector);
            }
            let slab_len = if using_f16 {
                vectors_f16.len()
            } else {
                vectors_f32.len()
            };
            if let Some(ends) = vector_ends.as_mut() {
                ends.push(u32::try_from(slab_len).expect("rerank vector slab fits u32"));
            }

            if !doc.document.metadata.is_empty() {
                if !any_metadata {
                    any_metadata = true;
                    metadata_ends.reserve(len);
                    metadata_ends.resize(row, 0);
                }
                serde_json::to_writer(&mut metadata_json, &doc.document.metadata)
                    .expect("rerank metadata JSON serialization");
            }
            if any_metadata {
                metadata_ends.push(
                    u32::try_from(metadata_json.len()).expect("rerank metadata slab fits u32"),
                );
            }

            if let Some(text) = doc.document.text.as_deref() {
                if has_text.is_none() {
                    text_ends.reserve(len);
                    text_ends.resize(row, 0);
                    has_text = Some(vec![0_u8; len.div_ceil(8)]);
                }
                if let Some(bitset) = has_text.as_mut() {
                    bitset[row >> 3] |= 1_u8 << (row & 7);
                }
                texts.extend_from_slice(text.as_bytes());
            }
            if has_text.is_some() {
                text_ends.push(u32::try_from(texts.len()).expect("rerank text slab fits u32"));
            }
        }

        let dim = if vector_ends.is_some() {
            0
        } else {
            first_dim.unwrap_or(0)
        };
        let vectors = if using_f16 {
            CachedRerankVectors::F16(vectors_f16.into_boxed_slice())
        } else {
            CachedRerankVectors::F32(vectors_f32.into_boxed_slice())
        };
        let keys = keys.into_boxed_slice();
        let key_ends = key_ends.into_boxed_slice();
        let key_index = RerankKeyIndex::build(len, &keys, &key_ends);
        Self {
            len,
            dim,
            keys,
            key_ends,
            sequences: sequences.into_boxed_slice(),
            vectors,
            vector_ends: vector_ends.map(Vec::into_boxed_slice),
            metadata_json: metadata_json.into_boxed_slice(),
            metadata_ends: metadata_ends.into_boxed_slice(),
            texts: texts.into_boxed_slice(),
            text_ends: text_ends.into_boxed_slice(),
            has_text: has_text.map(Vec::into_boxed_slice),
            inv_norms: compute_inv_norms.then(|| inv_norms.into_boxed_slice()),
            prevalidated,
            key_index,
            derived_columns: std::sync::OnceLock::new(),
        }
    }

    #[cfg(test)]
    pub(super) fn from_sorted_vec(records: Vec<s3v_proto::VersionedDocument>) -> Self {
        Self::from_docs(records.into_iter(), None, false)
    }

    #[cfg(test)]
    pub(super) fn from_records(records: Records) -> Self {
        Self::from_docs(records.into_values(), None, false)
    }

    pub(super) fn from_validated_sorted_vec(
        records: Vec<s3v_proto::VersionedDocument>,
        metric: s3v_proto::Metric,
    ) -> Self {
        Self::from_docs(records.into_iter(), Some(metric), true)
    }

    pub(super) fn from_validated_records(records: Records, metric: s3v_proto::Metric) -> Self {
        Self::from_docs(records.into_values(), Some(metric), true)
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(super) fn prevalidated(&self) -> bool {
        self.prevalidated
    }

    #[inline]
    fn key_bytes_at(&self, row: usize) -> &[u8] {
        &self.keys[slab_range(&self.key_ends, row)]
    }

    #[inline]
    fn metadata_bytes_at(&self, row: usize) -> &[u8] {
        if self.metadata_ends.is_empty() {
            &[]
        } else {
            &self.metadata_json[slab_range(&self.metadata_ends, row)]
        }
    }

    #[inline]
    fn text_at(&self, row: usize) -> crate::Result<Option<&str>> {
        let Some(has_text) = self.has_text.as_deref() else {
            return Ok(None);
        };
        if (has_text[row >> 3] & (1_u8 << (row & 7))) == 0 {
            return Ok(None);
        }
        let slice = &self.texts[slab_range(&self.text_ends, row)];
        std::str::from_utf8(slice)
            .map(Some)
            .map_err(|_| crate::QueryError::Corrupt("corrupt cached rerank text".into()))
    }

    pub(super) fn lookup_row_by_key(&self, key: &str) -> Option<usize> {
        if let Some(key_index) = self.key_index.as_ref() {
            return key_index.lookup(&self.keys, &self.key_ends, key);
        }
        let key_bytes = key.as_bytes();
        let mut lo = 0usize;
        let mut hi = self.len;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match self.key_bytes_at(mid).cmp(key_bytes) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return Some(mid),
            }
        }
        None
    }

    #[inline]
    pub(super) fn lookup_row(
        &self,
        key: &str,
        sequence: u64,
        row_hint: Option<u32>,
    ) -> Option<usize> {
        if let Some(row) = row_hint
            && let Ok(idx) = usize::try_from(row)
            && idx < self.len
            && self.sequences[idx] == sequence
            && self.key_bytes_at(idx) == key.as_bytes()
        {
            return Some(idx);
        }
        let idx = self.lookup_row_by_key(key)?;
        (self.sequences[idx] == sequence).then_some(idx)
    }

    #[inline]
    pub(super) fn key_at(&self, row: usize) -> &str {
        std::str::from_utf8(self.key_bytes_at(row)).expect("valid UTF-8 rerank key")
    }

    #[inline]
    pub(super) fn sequence_at(&self, row: usize) -> u64 {
        self.sequences[row]
    }

    #[inline]
    fn vector_range(&self, row: usize) -> std::ops::Range<usize> {
        debug_assert!(row < self.len);
        if let Some(ends) = self.vector_ends.as_deref() {
            slab_range(ends, row)
        } else {
            let start = row * self.dim;
            start..start + self.dim
        }
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn is_f16(&self) -> bool {
        matches!(self.vectors, CachedRerankVectors::F16(_))
    }

    #[inline]
    pub(super) fn vector_f32_slice(&self, row: usize) -> Option<&[f32]> {
        let range = self.vector_range(row);
        match &self.vectors {
            CachedRerankVectors::F32(v) => Some(&v[range]),
            CachedRerankVectors::F16(_) => None,
        }
    }

    #[inline]
    pub(super) fn vector_len(&self, row: usize) -> usize {
        self.vector_range(row).len()
    }

    #[inline]
    pub(super) fn append_vector_into(&self, row: usize, out: &mut Vec<f32>) {
        let range = self.vector_range(row);
        match &self.vectors {
            CachedRerankVectors::F32(v) => out.extend_from_slice(&v[range]),
            CachedRerankVectors::F16(v) => {
                out.reserve(range.len());
                out.extend(v[range].iter().copied().map(s3v_format::f16_to_f32));
            }
        }
    }

    #[inline]
    pub(super) fn vector_cow_at(&self, row: usize) -> std::borrow::Cow<'_, [f32]> {
        let range = self.vector_range(row);
        match &self.vectors {
            CachedRerankVectors::F32(v) => std::borrow::Cow::Borrowed(&v[range]),
            CachedRerankVectors::F16(v) => std::borrow::Cow::Owned(
                v[range]
                    .iter()
                    .copied()
                    .map(s3v_format::f16_to_f32)
                    .collect(),
            ),
        }
    }

    #[inline]
    pub(super) fn inv_norm_at(&self, row: usize) -> Option<f64> {
        self.inv_norms.as_deref().map(|norms| norms[row])
    }

    pub(super) fn attach_derived_pool(
        &mut self,
        pool: Arc<SharedSnapshotBytePool>,
        bytes_counter: Option<Arc<AtomicUsize>>,
    ) {
        let _ = self
            .derived_columns
            .set(Box::new(DerivedFilterCache::new(Some(pool), bytes_counter)));
    }

    #[inline]
    fn derived_cache(&self) -> &DerivedFilterCache {
        self.derived_columns
            .get_or_init(|| Box::new(DerivedFilterCache::new(None, None)))
    }

    pub(super) fn derived_reserved_bytes(&self) -> usize {
        self.derived_columns
            .get()
            .map_or(0, |cache| cache.total_reserved_bytes.load(Acquire))
    }

    pub(super) fn is_derived_column_fallback(&self, field: &str) -> Option<bool> {
        let cache = self.derived_columns.get()?;
        let guard = cache.slots.read();
        guard
            .iter()
            .find(|(name, _)| name.as_ref() == field)
            .map(|(_, entry)| matches!(entry, DerivedColumnEntry::FallbackJson))
    }

    pub(super) fn for_each_derived_column<F: FnMut(&str, usize)>(&self, mut f: F) {
        let Some(cache) = self.derived_columns.get() else {
            return;
        };
        let guard = cache.slots.read();
        for (field, entry) in guard.iter() {
            if let DerivedColumnEntry::Column(col) = entry
                && col.reserved_bytes > 0
            {
                f(field.as_ref(), col.reserved_bytes);
            }
        }
    }

    fn build_derived_column(&self, field: &str) -> crate::Result<BuiltDerivedColumn> {
        let len = self.len;
        let mut tags = vec![DerivedCellTag::Missing; len];
        let mut dict_values: Vec<Box<str>> = Vec::new();
        let mut dict_map: HashMap<String, u16, FastBuildHasher> =
            HashMap::with_hasher(FastBuildHasher);
        let mut string_ids: Vec<u16> = Vec::new();
        let mut num_bits: Vec<u64> = Vec::new();
        let mut num_min: Option<DerivedNumber> = None;
        let mut num_max: Option<DerivedNumber> = None;
        let mut has_null = false;
        let mut has_bool_false = false;
        let mut has_bool_true = false;
        let mut has_string = false;
        let mut has_missing = false;
        let mut has_present = false;
        let mut numeric_count = 0usize;

        for row in 0..len {
            let span = self.metadata_bytes_at(row);
            let parsed = parse_single_field_from_json(span, field)?;
            match parsed {
                None => {
                    has_missing = true;
                }
                Some(ParsedTargetValue::Null) => {
                    has_present = true;
                    has_null = true;
                    tags[row] = DerivedCellTag::Null;
                }
                Some(ParsedTargetValue::Bool(false)) => {
                    has_present = true;
                    has_bool_false = true;
                    tags[row] = DerivedCellTag::BoolFalse;
                }
                Some(ParsedTargetValue::Bool(true)) => {
                    has_present = true;
                    has_bool_true = true;
                    tags[row] = DerivedCellTag::BoolTrue;
                }
                Some(ParsedTargetValue::BorrowedStr(s)) => {
                    has_present = true;
                    has_string = true;
                    let id = if let Some(&existing) = dict_map.get(s) {
                        existing
                    } else {
                        let next_count = dict_values.len() + 1;
                        if next_count > MAX_DERIVED_DICT_STRINGS
                            || (len >= HIGH_CARDINALITY_MIN_ROWS && next_count > len / 2)
                        {
                            return Ok(BuiltDerivedColumn::FallbackJson);
                        }
                        let id = dict_values.len() as u16;
                        dict_values.push(s.into());
                        dict_map.insert(s.to_owned(), id);
                        id
                    };
                    if string_ids.is_empty() {
                        string_ids.resize(len, 0);
                    }
                    tags[row] = DerivedCellTag::String;
                    string_ids[row] = id;
                }
                Some(ParsedTargetValue::OwnedStr(s)) => {
                    has_present = true;
                    has_string = true;
                    let id = if let Some(&existing) = dict_map.get(s.as_str()) {
                        existing
                    } else {
                        let next_count = dict_values.len() + 1;
                        if next_count > MAX_DERIVED_DICT_STRINGS
                            || (len >= HIGH_CARDINALITY_MIN_ROWS && next_count > len / 2)
                        {
                            return Ok(BuiltDerivedColumn::FallbackJson);
                        }
                        let id = dict_values.len() as u16;
                        dict_values.push(s.as_str().into());
                        dict_map.insert(s, id);
                        id
                    };
                    if string_ids.is_empty() {
                        string_ids.resize(len, 0);
                    }
                    tags[row] = DerivedCellTag::String;
                    string_ids[row] = id;
                }
                Some(ParsedTargetValue::Int64(v)) => {
                    has_present = true;
                    numeric_count += 1;
                    if num_bits.is_empty() {
                        num_bits.resize(len, 0);
                    }
                    tags[row] = DerivedCellTag::Int64;
                    num_bits[row] = v as u64;
                    let num = DerivedNumber::Int64(v);
                    num_min = Some(match num_min {
                        None => num,
                        Some(cur) if num.cmp_derived(cur) == std::cmp::Ordering::Less => num,
                        Some(cur) => cur,
                    });
                    num_max = Some(match num_max {
                        None => num,
                        Some(cur) if num.cmp_derived(cur) == std::cmp::Ordering::Greater => num,
                        Some(cur) => cur,
                    });
                }
                Some(ParsedTargetValue::UInt64(v)) => {
                    has_present = true;
                    numeric_count += 1;
                    if num_bits.is_empty() {
                        num_bits.resize(len, 0);
                    }
                    tags[row] = DerivedCellTag::UInt64;
                    num_bits[row] = v;
                    let num = DerivedNumber::UInt64(v);
                    num_min = Some(match num_min {
                        None => num,
                        Some(cur) if num.cmp_derived(cur) == std::cmp::Ordering::Less => num,
                        Some(cur) => cur,
                    });
                    num_max = Some(match num_max {
                        None => num,
                        Some(cur) if num.cmp_derived(cur) == std::cmp::Ordering::Greater => num,
                        Some(cur) => cur,
                    });
                }
                Some(ParsedTargetValue::Float64(v)) => {
                    has_present = true;
                    numeric_count += 1;
                    if num_bits.is_empty() {
                        num_bits.resize(len, 0);
                    }
                    tags[row] = DerivedCellTag::Float64;
                    num_bits[row] = v.to_bits();
                    let num = DerivedNumber::Float64(v);
                    num_min = Some(match num_min {
                        None => num,
                        Some(cur) if num.cmp_derived(cur) == std::cmp::Ordering::Less => num,
                        Some(cur) => cur,
                    });
                    num_max = Some(match num_max {
                        None => num,
                        Some(cur) if num.cmp_derived(cur) == std::cmp::Ordering::Greater => num,
                        Some(cur) => cur,
                    });
                }
                Some(ParsedTargetValue::Unsupported) => {
                    return Ok(BuiltDerivedColumn::FallbackJson);
                }
            }
        }

        if dict_values.len() > 1 {
            let mut order: Vec<usize> = (0..dict_values.len()).collect();
            order.sort_unstable_by(|&a, &b| dict_values[a].cmp(&dict_values[b]));
            let mut remap = vec![0_u16; dict_values.len()];
            let mut sorted_dict = Vec::with_capacity(dict_values.len());
            for (new_id, &old_idx) in order.iter().enumerate() {
                remap[old_idx] = new_id as u16;
                sorted_dict.push(std::mem::take(&mut dict_values[old_idx]));
            }
            dict_values = sorted_dict;
            for (row, id) in string_ids.iter_mut().enumerate() {
                if tags[row] == DerivedCellTag::String {
                    *id = remap[*id as usize];
                }
            }
        }

        let all_missing = !has_present;
        let stored_tags = if all_missing {
            Box::default()
        } else {
            tags.into_boxed_slice()
        };

        Ok(BuiltDerivedColumn::Column(DerivedColumn {
            tags: stored_tags,
            all_missing,
            has_null,
            has_bool_false,
            has_bool_true,
            has_string,
            has_missing,
            has_present,
            dict_values: dict_values.into_boxed_slice(),
            string_ids: string_ids.into_boxed_slice(),
            num_bits: num_bits.into_boxed_slice(),
            num_min,
            num_max,
            all_numeric: len > 0 && numeric_count == len,
            reserved_bytes: 0,
        }))
    }

    fn matches_filter_json_at(
        &self,
        row: usize,
        filter: &s3v_filter::Filter,
    ) -> crate::Result<bool> {
        let span = self.metadata_bytes_at(row);
        if span.is_empty() {
            return Ok(crate::matches(filter, &EMPTY_METADATA));
        }
        let metadata: BTreeMap<String, serde_json::Value> = serde_json::from_slice(span)
            .map_err(|_| crate::QueryError::Corrupt("corrupt cached rerank metadata".into()))?;
        Ok(crate::matches(filter, &metadata))
    }

    fn eval_with_derived_column<T>(
        &self,
        field: &str,
        eval: impl FnOnce(&DerivedColumn) -> T,
    ) -> crate::Result<Option<T>> {
        let cache = self.derived_cache();
        let mut retry_needed_bytes = None;
        {
            let slots = cache.slots.read();
            if let Some((_, entry)) = slots.iter().find(|(name, _)| name.as_ref() == field) {
                match entry {
                    DerivedColumnEntry::Column(col) => return Ok(Some(eval(col))),
                    DerivedColumnEntry::FallbackJson => return Ok(None),
                    DerivedColumnEntry::PoolDenied { needed_bytes } => {
                        let has_room = cache
                            .byte_pool
                            .as_ref()
                            .is_none_or(|pool| pool.has_room(*needed_bytes));
                        if !has_room {
                            return Ok(None);
                        }
                        retry_needed_bytes = Some(*needed_bytes);
                    }
                }
            }
            if retry_needed_bytes.is_none() && slots.len() >= MAX_DERIVED_FILTER_COLUMNS_PER_PAGE {
                return Ok(None);
            }
        }

        let _build_guard = cache.build_lock.lock();
        {
            let slots = cache.slots.read();
            if let Some((_, entry)) = slots.iter().find(|(name, _)| name.as_ref() == field) {
                match entry {
                    DerivedColumnEntry::Column(col) => return Ok(Some(eval(col))),
                    DerivedColumnEntry::FallbackJson => return Ok(None),
                    DerivedColumnEntry::PoolDenied { needed_bytes } => {
                        let has_room = cache
                            .byte_pool
                            .as_ref()
                            .is_none_or(|pool| pool.has_room(*needed_bytes));
                        if !has_room {
                            return Ok(None);
                        }
                    }
                }
            } else if slots.len() >= MAX_DERIVED_FILTER_COLUMNS_PER_PAGE {
                return Ok(None);
            }
        }

        let min_reserve = self.len().max(64);
        if cache
            .byte_pool
            .as_ref()
            .is_some_and(|pool| !pool.has_room(min_reserve))
        {
            return Ok(None);
        }

        let built = self.build_derived_column(field)?;
        let entry = match built {
            BuiltDerivedColumn::FallbackJson => DerivedColumnEntry::FallbackJson,
            BuiltDerivedColumn::Column(mut col) => {
                let charge = col.resident_bytes(field);
                if let Some(pool) = &cache.byte_pool {
                    if !pool.try_reserve(PoolEvictionTier::Rerank, charge) {
                        let mut slots = cache.slots.write();
                        if let Some((_, slot)) =
                            slots.iter_mut().find(|(name, _)| name.as_ref() == field)
                        {
                            *slot = DerivedColumnEntry::PoolDenied {
                                needed_bytes: charge,
                            };
                        } else if slots.len() < MAX_DERIVED_FILTER_COLUMNS_PER_PAGE {
                            slots.push((
                                field.into(),
                                DerivedColumnEntry::PoolDenied {
                                    needed_bytes: charge,
                                },
                            ));
                        }
                        return Ok(None);
                    }
                    col.reserved_bytes = charge;
                    cache.total_reserved_bytes.fetch_add(charge, Release);
                    if let Some(counter) = &cache.bytes_counter {
                        counter.fetch_add(charge, Release);
                    }
                }
                DerivedColumnEntry::Column(col)
            }
        };

        let result = match &entry {
            DerivedColumnEntry::Column(col) => Some(eval(col)),
            DerivedColumnEntry::FallbackJson | DerivedColumnEntry::PoolDenied { .. } => None,
        };
        {
            let mut slots = cache.slots.write();
            if let Some((_, existing)) = slots.iter_mut().find(|(name, _)| name.as_ref() == field) {
                *existing = entry;
            } else {
                slots.push((field.into(), entry));
            }
        }
        drop(_build_guard);
        Ok(result)
    }

    fn eval_derived_leaf_at(
        &self,
        row: usize,
        field: &str,
        filter: &s3v_filter::Filter,
    ) -> crate::Result<bool> {
        if filter_leaf_requires_json_fallback(filter) {
            return self.matches_filter_json_at(row, filter);
        }
        match self.eval_with_derived_column(field, |col| col.eval_at(row, filter))? {
            Some(matched) => Ok(matched),
            None => self.matches_filter_json_at(row, filter),
        }
    }

    fn fill_filter_mask_into_buf(
        &self,
        filter: &s3v_filter::Filter,
        row_range: std::ops::Range<usize>,
        buf: &mut Vec<u64>,
        out_offset: usize,
        words: usize,
    ) -> crate::Result<bool> {
        let row_len = row_range.len();
        if row_len == 0 {
            return Ok(true);
        }
        if self.metadata_ends.is_empty() {
            if crate::matches(filter, &EMPTY_METADATA) {
                set_bit_range(&mut buf[out_offset..out_offset + words], 0, row_len);
            }
            return Ok(true);
        }
        match filter {
            s3v_filter::Filter::And { filters } => {
                if filters.is_empty() {
                    return Ok(false);
                }
                if !self.fill_filter_mask_into_buf(
                    &filters[0],
                    row_range.clone(),
                    buf,
                    out_offset,
                    words,
                )? {
                    return Ok(false);
                }
                let child_offset = out_offset + words;
                for sub in &filters[1..] {
                    if buf.len() < child_offset + words {
                        buf.resize(child_offset + words, 0);
                    } else {
                        buf[child_offset..child_offset + words].fill(0);
                    }
                    if !self.fill_filter_mask_into_buf(
                        sub,
                        row_range.clone(),
                        buf,
                        child_offset,
                        words,
                    )? {
                        return Ok(false);
                    }
                    let (dst_part, src_part) = buf.split_at_mut(child_offset);
                    for (dst, &src) in dst_part[out_offset..].iter_mut().zip(&src_part[..words]) {
                        *dst &= src;
                    }
                }
                Ok(true)
            }
            s3v_filter::Filter::Or { filters } => {
                if filters.is_empty() {
                    return Ok(false);
                }
                if !self.fill_filter_mask_into_buf(
                    &filters[0],
                    row_range.clone(),
                    buf,
                    out_offset,
                    words,
                )? {
                    return Ok(false);
                }
                let child_offset = out_offset + words;
                for sub in &filters[1..] {
                    if buf.len() < child_offset + words {
                        buf.resize(child_offset + words, 0);
                    } else {
                        buf[child_offset..child_offset + words].fill(0);
                    }
                    if !self.fill_filter_mask_into_buf(
                        sub,
                        row_range.clone(),
                        buf,
                        child_offset,
                        words,
                    )? {
                        return Ok(false);
                    }
                    let (dst_part, src_part) = buf.split_at_mut(child_offset);
                    for (dst, &src) in dst_part[out_offset..].iter_mut().zip(&src_part[..words]) {
                        *dst |= src;
                    }
                }
                Ok(true)
            }
            _ => {
                if filter_leaf_requires_json_fallback(filter) {
                    return Ok(false);
                }
                let field = filter_leaf_field(filter).expect("non-compound filter has field");
                let Some(()) = self.eval_with_derived_column(field, |col| {
                    col.fill_mask_range(
                        filter,
                        row_range,
                        &mut buf[out_offset..out_offset + words],
                    );
                })?
                else {
                    return Ok(false);
                };
                Ok(true)
            }
        }
    }

    /// Computes an exact bitmask over all `0..self.len` rows using `DerivedFilterCache`
    /// and a reusable `out_mask` buffer. Returns `Ok(true)` if the entire predicate was
    /// evaluated via derived columns, `Ok(false)` to fall back to Path A/B, or `Err` on
    /// corrupt metadata.
    pub(super) fn fill_filter_mask_with_derived(
        &self,
        filter: &s3v_filter::Filter,
        out_mask: &mut Vec<u64>,
    ) -> crate::Result<bool> {
        let words = self.len.div_ceil(64);
        out_mask.clear();
        out_mask.resize(words, 0);
        if self.len == 0 {
            return Ok(true);
        }
        let supported = self.fill_filter_mask_into_buf(filter, 0..self.len, out_mask, 0, words)?;
        if supported {
            out_mask.truncate(words);
        } else {
            out_mask.clear();
        }
        Ok(supported)
    }

    /// Evaluates `filter` over `row_range` into `out_mask` starting at `dest_bit_offset`.
    /// Caller must ensure `out_mask` is pre-zeroed for `[dest_bit_offset .. dest_bit_offset + row_range.len())`.
    pub(super) fn fill_filter_mask_range_with_derived(
        &self,
        filter: &s3v_filter::Filter,
        row_range: std::ops::Range<usize>,
        dest_bit_offset: usize,
        out_mask: &mut [u64],
        scratch: &mut Vec<u64>,
    ) -> crate::Result<bool> {
        if row_range.start > row_range.end || row_range.end > self.len {
            return Ok(false);
        }
        let row_len = row_range.len();
        if row_len == 0 {
            return Ok(true);
        }
        let end_bit = dest_bit_offset.checked_add(row_len).ok_or_else(|| {
            crate::QueryError::Invalid("filter mask destination bit offset overflow".into())
        })?;
        let required_dest_words = end_bit.div_ceil(64);
        if out_mask.len() < required_dest_words {
            return Err(crate::QueryError::Invalid(format!(
                "filter mask destination buffer too small: need {required_dest_words} words, got {}",
                out_mask.len()
            )));
        }
        let words = row_len.div_ceil(64);
        scratch.clear();
        scratch.resize(words, 0);
        if !self.fill_filter_mask_into_buf(filter, row_range, scratch, 0, words)? {
            return Ok(false);
        }
        let tail_bits = row_len & 63;
        let last_word_mask = if tail_bits == 0 {
            !0_u64
        } else {
            (1_u64 << tail_bits) - 1
        };
        let word_off = dest_bit_offset >> 6;
        let shift = dest_bit_offset & 63;
        if shift == 0 {
            for (i, &raw_w) in scratch[..words].iter().enumerate() {
                let w = if i + 1 == words {
                    raw_w & last_word_mask
                } else {
                    raw_w
                };
                out_mask[word_off + i] |= w;
            }
        } else {
            let rshift = 64 - shift;
            for (i, &raw_w) in scratch[..words].iter().enumerate() {
                let w = if i + 1 == words {
                    raw_w & last_word_mask
                } else {
                    raw_w
                };
                out_mask[word_off + i] |= w << shift;
                let hi = w >> rshift;
                if hi != 0 {
                    out_mask[word_off + i + 1] |= hi;
                }
            }
        }
        Ok(true)
    }

    fn matches_filter_derived_at(
        &self,
        row: usize,
        filter: &s3v_filter::Filter,
    ) -> crate::Result<bool> {
        if self.metadata_ends.is_empty() {
            return Ok(crate::matches(filter, &EMPTY_METADATA));
        }
        match filter {
            s3v_filter::Filter::And { filters } => {
                if filters.is_empty() {
                    return self.matches_filter_json_at(row, filter);
                }
                for sub in filters {
                    if !self.matches_filter_derived_at(row, sub)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            s3v_filter::Filter::Or { filters } => {
                if filters.is_empty() {
                    return self.matches_filter_json_at(row, filter);
                }
                for sub in filters {
                    if self.matches_filter_derived_at(row, sub)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            _ => {
                let field = filter_leaf_field(filter).expect("non-compound filter has field");
                self.eval_derived_leaf_at(row, field, filter)
            }
        }
    }

    pub(super) fn matches_filter_at_with_derived(
        &self,
        row: usize,
        filter: &s3v_filter::Filter,
        use_derived: bool,
    ) -> crate::Result<bool> {
        if use_derived {
            self.matches_filter_derived_at(row, filter)
        } else {
            self.matches_filter_json_at(row, filter)
        }
    }

    #[cfg(test)]
    pub(super) fn matches_filter_at(
        &self,
        row: usize,
        filter: &s3v_filter::Filter,
    ) -> crate::Result<bool> {
        self.matches_filter_json_at(row, filter)
    }

    pub(super) fn materialize_document_at(
        &self,
        row: usize,
    ) -> crate::Result<s3v_proto::VersionedDocument> {
        let span = self.metadata_bytes_at(row);
        let metadata: BTreeMap<String, serde_json::Value> = if span.is_empty() {
            BTreeMap::new()
        } else {
            serde_json::from_slice(span)
                .map_err(|_| crate::QueryError::Corrupt("corrupt cached rerank metadata".into()))?
        };
        let text = self.text_at(row)?.map(str::to_owned);
        Ok(s3v_proto::VersionedDocument {
            sequence: self.sequences[row],
            document: s3v_proto::Document {
                key: self.key_at(row).to_owned(),
                vector: self.vector_cow_at(row).into_owned(),
                metadata,
                text,
            },
        })
    }

    pub(super) fn inv_norms_bytes(&self) -> usize {
        self.inv_norms.as_ref().map_or(0, |norms| {
            norms.len().saturating_mul(std::mem::size_of::<f64>())
        })
    }

    pub(super) fn meta_bytes(&self) -> usize {
        self.inv_norms_bytes()
            .saturating_add(self.key_index.as_ref().map_or(0, RerankKeyIndex::bytes))
    }

    pub(super) fn resident_bytes_estimate(&self) -> usize {
        let total = std::mem::size_of::<Self>()
            .saturating_add(self.keys.len())
            .saturating_add(
                self.key_ends
                    .len()
                    .saturating_mul(std::mem::size_of::<u32>()),
            )
            .saturating_add(
                self.sequences
                    .len()
                    .saturating_mul(std::mem::size_of::<u64>()),
            )
            .saturating_add(match &self.vectors {
                CachedRerankVectors::F32(v) => v.len().saturating_mul(std::mem::size_of::<f32>()),
                CachedRerankVectors::F16(v) => v.len().saturating_mul(std::mem::size_of::<u16>()),
            })
            .saturating_add(self.vector_ends.as_ref().map_or(0, |ends| {
                ends.len().saturating_mul(std::mem::size_of::<u32>())
            }))
            .saturating_add(self.metadata_json.len())
            .saturating_add(
                self.metadata_ends
                    .len()
                    .saturating_mul(std::mem::size_of::<u32>()),
            )
            .saturating_add(self.texts.len())
            .saturating_add(
                self.text_ends
                    .len()
                    .saturating_mul(std::mem::size_of::<u32>()),
            )
            .saturating_add(self.has_text.as_ref().map_or(0, |bits| bits.len()))
            .saturating_add(self.meta_bytes());
        total.max(1024)
    }

    #[cfg(test)]
    pub(super) fn corrupt_metadata_json_for_test(&mut self, bytes: &[u8]) {
        if let Some(cache) = self.derived_columns.get() {
            cache.slots.write().clear();
            cache.release_all_reserved();
        }
        self.metadata_json = bytes.to_vec().into_boxed_slice();
        let end = u32::try_from(bytes.len()).expect("corrupt test bytes fit u32");
        self.metadata_ends = vec![end; self.len].into_boxed_slice();
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReserveOutcome {
    Reserved,
    LocalFull,
    PoolFull,
}

enum UpsertStep<K, V> {
    Done(bool),
    Rejected,
    RetryReplace(K, Arc<V>, usize),
    RetryInsert(K, Arc<V>),
}

impl<K: Eq + Hash + Clone + CacheScope + CacheKeyCharge, V> ReadCache<K, V> {
    pub(super) fn new(budget: usize) -> Self {
        Self::with_capacity(budget, MAX_CACHE_ENTRIES)
    }

    pub(super) fn with_capacity(budget: usize, max_entries: usize) -> Self {
        let max_entries = NonZeroUsize::new(max_entries)
            .expect("cache entry limit")
            .get();
        let key_bytes = Arc::new(AtomicUsize::new(0));
        let table_bytes = Arc::new(AtomicUsize::new(0));
        let mut stripes = Vec::with_capacity(READ_CACHE_STRIPES);
        for _ in 0..READ_CACHE_STRIPES {
            stripes.push(StripeSlot::new(
                CacheStripe {
                    bytes: 0,
                    key_bytes: 0,
                    published_key_bytes: 0,
                    table_bytes: 0,
                    tenant_bytes: HashMap::with_hasher(FastBuildHasher),
                    tenant_counts: HashMap::with_hasher(FastBuildHasher),
                    tenant_order: HashMap::with_hasher(FastBuildHasher),
                    entries: PrehashedLru::default(),
                },
                Arc::clone(&key_bytes),
                Arc::clone(&table_bytes),
            ));
        }
        let stripes: Arc<[StripeSlot<K, V>]> = stripes.into();
        let stripes: Arc<[StripeSlot<K, V>; READ_CACHE_STRIPES]> =
            stripes.try_into().ok().expect("exact stripe count");
        Self {
            budget,
            max_entries,
            per_tenant_budget: None,
            fair_tenant_entries: false,
            track_tenant: Arc::new(AtomicBool::new(false)),
            total_bytes: Arc::new(AtomicUsize::new(0)),
            live_bytes: Arc::new(AtomicUsize::new(0)),
            key_bytes,
            table_bytes,
            total_entries: Arc::new(AtomicUsize::new(0)),
            access_clock: Arc::new(AtomicU64::new(1)),
            evicting: Arc::new(AtomicBool::new(false)),
            evict_lock: Arc::new(EvictLock::new()),
            stripes,
            byte_pool: None,
            pool_tier: PoolEvictionTier::Bulk,
            policy_class: None,
            #[cfg(test)]
            after_insert_unlock_hook: Arc::new(ParkingMutex::new(None)),
            #[cfg(test)]
            before_evict_lock_hook: Arc::new(ParkingMutex::new(None)),
        }
    }

    #[cfg(test)]
    pub(super) fn set_after_insert_unlock_hook(&self, hook: impl FnOnce() + Send + 'static) {
        *self.after_insert_unlock_hook.lock() = Some(Box::new(hook));
    }

    #[cfg(test)]
    fn fire_after_insert_unlock_hook(&self) {
        let hook = self.after_insert_unlock_hook.lock().take();
        if let Some(hook) = hook {
            hook();
        }
    }

    #[cfg(test)]
    pub(super) fn set_before_evict_lock_hook(&self, hook: impl FnOnce() + Send + 'static) {
        *self.before_evict_lock_hook.lock() = Some(Box::new(hook));
    }

    #[cfg(test)]
    fn fire_before_evict_lock_hook(&self) {
        let hook = self.before_evict_lock_hook.lock().take();
        if let Some(hook) = hook {
            hook();
        }
    }

    #[cfg(test)]
    pub(super) fn entry_freq_and_seq(&self, key: &K) -> Option<(u8, u64)> {
        let hash = cache_key_hash(key);
        let idx = (hash as usize) & (READ_CACHE_STRIPES - 1);
        let stripe_slot = &self.stripes[idx];
        if stripe_slot.is_empty_hint() {
            return None;
        }
        stripe_slot
            .read()
            .entries
            .peek_slot_hashed(hash, key)
            .map(|slot| (slot.freq.load(Relaxed), slot.entry.access_seq))
    }

    #[cfg(test)]
    pub(super) fn attach_byte_pool(
        &mut self,
        pool: Arc<SharedSnapshotBytePool>,
        tier: PoolEvictionTier,
    ) where
        K: Send + Sync + 'static,
        V: Send + Sync + 'static,
    {
        self.attach_byte_pool_inner(pool, tier, None);
    }

    pub(super) fn attach_byte_pool_with_class(
        &mut self,
        pool: Arc<SharedSnapshotBytePool>,
        tier: PoolEvictionTier,
        class: CacheClass,
    ) where
        K: Send + Sync + 'static,
        V: Send + Sync + 'static,
    {
        self.attach_byte_pool_inner(pool, tier, Some(class));
    }

    fn attach_byte_pool_inner(
        &mut self,
        pool: Arc<SharedSnapshotBytePool>,
        tier: PoolEvictionTier,
        policy_class: Option<CacheClass>,
    ) where
        K: Send + Sync + 'static,
        V: Send + Sync + 'static,
    {
        debug_assert_eq!(self.total_bytes.load(Acquire), 0);
        let stripes_w = Arc::downgrade(&self.stripes);
        let entries_w = Arc::downgrade(&self.total_entries);
        let bytes_w = Arc::downgrade(&self.total_bytes);
        let clock_w = Arc::downgrade(&self.access_clock);
        let lock_w = Arc::downgrade(&self.evict_lock);
        let tenant_w = Arc::downgrade(&self.track_tenant);
        let pool_w = Arc::downgrade(&pool);
        pool.register_trimmer(
            tier,
            Box::new(move |target_bytes, hard_cap, deferred| {
                let (
                    Some(stripes),
                    Some(total_entries),
                    Some(total_bytes),
                    Some(access_clock),
                    Some(evict_lock),
                    Some(track_tenant),
                    Some(pool),
                ) = (
                    stripes_w.upgrade(),
                    entries_w.upgrade(),
                    bytes_w.upgrade(),
                    clock_w.upgrade(),
                    lock_w.upgrade(),
                    tenant_w.upgrade(),
                    pool_w.upgrade(),
                )
                else {
                    return TrimOutcome::Empty;
                };
                if total_entries.load(Acquire) == 0 {
                    return TrimOutcome::Empty;
                }
                let Some(_evict) = evict_lock.try_acquire() else {
                    return TrimOutcome::Busy;
                };
                let mut evicted = Vec::new();
                let policy_arg = policy_class.map(|class| (pool.policy().as_ref(), class));
                let freed = evict_up_to_target_across_stripes_from_parts(
                    &stripes,
                    &total_entries,
                    &total_bytes,
                    &access_clock,
                    track_tenant.load(Acquire),
                    Some(&pool),
                    tier,
                    policy_arg,
                    target_bytes,
                    hard_cap,
                    &mut evicted,
                );
                drop(_evict);
                if !evicted.is_empty() {
                    if let Some(class) = policy_class {
                        for entry in &evicted {
                            pool.policy().record_eviction(
                                class,
                                cache_key_hash(entry.key.as_ref()),
                                tenant_fingerprint(entry.key.tenant()),
                                entry.charge,
                            );
                        }
                    }
                    deferred.push(Box::new(evicted));
                }
                if freed > 0 {
                    TrimOutcome::Freed(freed)
                } else {
                    TrimOutcome::Empty
                }
            }),
        );
        self.byte_pool = Some(pool);
        self.pool_tier = tier;
        self.policy_class = policy_class;
    }

    fn next_seq(&self) -> u64 {
        self.access_clock.fetch_add(1, Relaxed)
    }

    pub(super) fn bytes(&self) -> usize {
        self.total_bytes.load(Acquire)
    }

    pub(super) fn resident_bytes(&self) -> usize {
        self.total_bytes.load(Acquire)
    }

    pub(super) fn live_bytes(&self) -> usize {
        self.live_bytes.load(Acquire)
    }

    pub(super) fn pinned_bytes(&self) -> usize {
        self.live_bytes().saturating_sub(self.resident_bytes())
    }

    #[cfg(test)]
    pub(super) fn key_bytes(&self) -> usize {
        self.key_bytes.load(Acquire)
    }

    #[cfg(test)]
    pub(super) fn table_bytes(&self) -> usize {
        self.table_bytes.load(Acquire)
    }

    pub(super) fn total_bytes_handle(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.total_bytes)
    }

    pub(super) fn live_bytes_handle(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.live_bytes)
    }

    pub(super) fn key_bytes_handle(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.key_bytes)
    }

    pub(super) fn table_bytes_handle(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.table_bytes)
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.total_entries.load(Acquire)
    }

    #[cfg(not(test))]
    pub(super) fn len(&self) -> usize {
        self.total_entries.load(Acquire)
    }

    pub(super) fn tenant_bytes(&self, tenant: &str) -> usize {
        self.stripes
            .iter()
            .filter(|stripe| !stripe.is_empty_hint())
            .map(|stripe| stripe.read().tenant_bytes.get(tenant).copied().unwrap_or(0))
            .sum()
    }

    pub(super) fn for_each_resident<F: FnMut(&K, usize)>(&self, mut f: F) {
        for stripe_slot in self.stripes.iter() {
            if stripe_slot.is_empty_hint() {
                continue;
            }
            let stripe = stripe_slot.read();
            for slot in stripe.entries.slots.iter().flatten() {
                f(slot.entry.key.as_ref(), slot.entry.charge);
            }
        }
    }

    pub(super) fn for_each_resident_entry<F: FnMut(&K, &V, usize)>(&self, mut f: F) {
        for stripe_slot in self.stripes.iter() {
            if stripe_slot.is_empty_hint() {
                continue;
            }
            let entries: Vec<(Arc<K>, TrackedArc<V>, usize)> = {
                let stripe = stripe_slot.read();
                stripe
                    .entries
                    .slots
                    .iter()
                    .flatten()
                    .map(|slot| {
                        (
                            Arc::clone(&slot.entry.key),
                            slot.entry.value.clone(),
                            slot.entry.charge,
                        )
                    })
                    .collect()
            };
            for (key, value, charge) in entries {
                f(key.as_ref(), value.as_ref(), charge);
            }
        }
    }

    #[cfg(test)]
    pub(super) fn peek(&self, key: &K) -> bool {
        self.peek_exists_ref(key)
    }

    /// Read-only cache residency check without modifying LRU frequency or access order.
    pub(super) fn peek_exists_ref<Q: KeyEquivalent<K> + ?Sized>(&self, key: &Q) -> bool {
        self.peek_with_ref(key, |_| ()).is_some()
    }

    #[cfg(test)]
    pub(super) fn peek_with<R>(&self, key: &K, f: impl FnOnce(&V) -> R) -> Option<R> {
        self.peek_with_ref(key, f)
    }

    /// Read-only cache inspection without modifying LRU frequency or access order.
    pub(super) fn peek_with_ref<Q: KeyEquivalent<K> + ?Sized, R>(
        &self,
        key: &Q,
        f: impl FnOnce(&V) -> R,
    ) -> Option<R> {
        let hash = cache_key_hash(key);
        let idx = (hash as usize) & (READ_CACHE_STRIPES - 1);
        let stripe_slot = &self.stripes[idx];
        if stripe_slot.is_empty_hint() {
            return None;
        }
        stripe_slot
            .read()
            .entries
            .peek_hashed(hash, key)
            .map(|entry| f(entry.value.as_ref()))
    }

    pub(super) fn peek_guard_if(
        &self,
        key: &K,
        predicate: impl FnOnce(&V) -> bool,
    ) -> Option<Arc<LiveAllocationGuard>> {
        let hash = cache_key_hash(key);
        let idx = (hash as usize) & (READ_CACHE_STRIPES - 1);
        let stripe_slot = &self.stripes[idx];
        if stripe_slot.is_empty_hint() {
            return None;
        }
        let stripe = stripe_slot.read();
        let entry = stripe.entries.peek_hashed(hash, key)?;
        predicate(entry.value.as_ref()).then(|| entry.value.guard())?
    }

    #[cfg(test)]
    pub(super) fn peek_clone(&self, key: &K) -> Option<TrackedArc<V>> {
        self.peek_ref(key)
    }

    pub(super) fn find_max_by<T, B: Ord>(
        &self,
        mut predicate: impl FnMut(&K, &V) -> bool,
        mut score: impl FnMut(&K) -> B,
        mut map: impl FnMut(&K, &TrackedArc<V>) -> T,
    ) -> Option<T> {
        let mut best: Option<(B, T)> = None;
        for stripe_slot in self.stripes.iter() {
            if stripe_slot.is_empty_hint() {
                continue;
            }
            let stripe = stripe_slot.read();
            for (k, entry) in stripe.entries.iter() {
                if predicate(k, entry.value.as_ref()) {
                    let s = score(k);
                    if best.as_ref().is_none_or(|(cur, _)| s > *cur) {
                        best = Some((s, map(k, &entry.value)));
                    }
                }
            }
        }
        best.map(|(_, val)| val)
    }

    #[inline]
    fn tracks_tenant_order(&self) -> bool {
        self.per_tenant_budget.is_some() || self.fair_tenant_entries
    }

    /// Enable multi-tenant fair entry eviction so one tenant cannot evict quiet tenants'
    /// entries when `max_entries` is reached, even when `per_tenant_budget` is `None`.
    pub(super) fn enable_fair_tenant_entries(&mut self) {
        let was_tracking = self.tracks_tenant_order();
        self.fair_tenant_entries = true;
        self.track_tenant.store(true, Release);
        if !was_tracking {
            let _evict = self.evict_lock.acquire();
            self.evicting.store(true, SeqCst);
            let _reset = ResetEvictingFlag(&self.evicting);
            for stripe_slot in self.stripes.iter() {
                if stripe_slot.is_empty_hint() {
                    continue;
                }
                let needs_rebuild = !stripe_slot.read().entries.is_empty();
                if needs_rebuild {
                    let mut stripe = stripe_slot.write();
                    if !stripe.entries.is_empty() {
                        stripe.rebuild_tenant_order();
                    }
                }
            }
        }
    }

    fn tenant_entry_share(&self, tenant: &str) -> (usize, bool) {
        let mut tenant_entries = 0usize;
        let mut has_other_tenant = false;
        for stripe_slot in self.stripes.iter() {
            if stripe_slot.is_empty_hint() {
                continue;
            }
            let stripe = stripe_slot.read();
            tenant_entries += stripe.tenant_counts.get(tenant).copied().unwrap_or(0);
            if !has_other_tenant
                && stripe
                    .tenant_counts
                    .iter()
                    .any(|(t, &c)| c > 0 && t.as_str() != tenant)
            {
                has_other_tenant = true;
            }
        }
        (tenant_entries, has_other_tenant)
    }

    /// Evict up to `max_count` entries to reclaim `SharedWalBatchBudget` permits, dropping
    /// evicted values off-lock so their permit reservations are released back to the budget.
    pub(super) fn evict_for_wal_budget(&self, tenant: &str, max_count: usize) -> usize {
        if max_count == 0 {
            return 0;
        }
        let mut evicted_entries = Vec::with_capacity(max_count);
        {
            let _evict = self.evict_lock.acquire();
            self.evicting.store(true, SeqCst);
            let _reset = ResetEvictingFlag(&self.evicting);
            for _ in 0..max_count {
                let evicted = if self.fair_tenant_entries {
                    let (tenant_entries, has_other_tenant) = self.tenant_entry_share(tenant);
                    let half = (self.total_entries.load(Acquire) / 2).max(1);
                    if has_other_tenant && tenant_entries > 0 && tenant_entries >= half {
                        self.evict_oldest_for_tenant_across_stripes_collecting(
                            tenant,
                            &mut evicted_entries,
                        ) || self.evict_oldest_across_stripes_collecting(&mut evicted_entries)
                    } else {
                        self.evict_oldest_across_stripes_collecting(&mut evicted_entries)
                    }
                } else {
                    self.evict_oldest_across_stripes_collecting(&mut evicted_entries)
                };
                if !evicted {
                    break;
                }
            }
            self.record_policy_evictions(&evicted_entries);
        }
        let count = evicted_entries.len();
        drop(evicted_entries);
        count
    }

    pub(super) fn set_per_tenant_budget(&mut self, bytes: Option<usize>) {
        let was_tracking = self.tracks_tenant_order();
        self.per_tenant_budget = bytes;
        let now_tracking = self.tracks_tenant_order();
        self.track_tenant.store(now_tracking, Release);
        if let Some(cap) = bytes {
            let mut evicted_entries = Vec::new();
            {
                let _evict = self.evict_lock.acquire();
                self.evicting.store(true, SeqCst);
                let _reset = ResetEvictingFlag(&self.evicting);
                let mut over: BTreeSet<String> = BTreeSet::new();
                let mut totals: HashMap<String, usize, FastBuildHasher> =
                    HashMap::with_hasher(FastBuildHasher);
                for stripe_slot in self.stripes.iter() {
                    if stripe_slot.is_empty_hint() {
                        continue;
                    }
                    if !was_tracking {
                        let needs_rebuild = !stripe_slot.read().entries.is_empty();
                        if needs_rebuild {
                            let mut stripe = stripe_slot.write();
                            if !stripe.entries.is_empty() {
                                stripe.rebuild_tenant_order();
                            }
                            for (tenant, used) in &stripe.tenant_bytes {
                                *totals.entry(tenant.clone()).or_default() += *used;
                            }
                            continue;
                        }
                    }
                    let stripe = stripe_slot.read();
                    for (tenant, used) in &stripe.tenant_bytes {
                        *totals.entry(tenant.clone()).or_default() += *used;
                    }
                }
                for (tenant, used) in totals {
                    if used > cap {
                        over.insert(tenant);
                    }
                }
                for tenant in over {
                    self.trim_tenant_to_collecting(&tenant, cap, &mut evicted_entries);
                }
            }
            drop(evicted_entries);
        } else if !now_tracking {
            let _evict = self.evict_lock.acquire();
            for stripe_slot in self.stripes.iter() {
                if stripe_slot.is_empty_hint() {
                    continue;
                }
                let mut stripe = stripe_slot.write();
                stripe.tenant_order.clear();
            }
        }
    }

    #[cfg(test)]
    pub(super) fn invalidate_key(&self, key: &K) -> bool {
        self.invalidate_key_if(key, || true)
    }

    pub(super) fn invalidate_key_if(&self, key: &K, predicate: impl FnOnce() -> bool) -> bool {
        self.invalidate_key_if_entry(key, |_| predicate())
    }

    pub(super) fn invalidate_key_if_entry(
        &self,
        key: &K,
        predicate: impl FnOnce(&TrackedArc<V>) -> bool,
    ) -> bool {
        let mut evicted_entries = Vec::new();
        let removed = {
            let _evict = self.evict_lock.acquire();
            let hash = cache_key_hash(key);
            let idx = (hash as usize) & (READ_CACHE_STRIPES - 1);
            let entry = {
                let mut stripe = self.stripes[idx].write();
                let Some(existing) = stripe.entries.peek_hashed(hash, key) else {
                    return false;
                };
                if !predicate(&existing.value) {
                    return false;
                }
                let entry = stripe.remove_key(key);
                if let Some(entry) = &entry {
                    self.record_policy_sub(entry.charge);
                }
                entry
            };
            if let Some(entry) = entry {
                self.total_entries.fetch_sub(1, Release);
                self.total_bytes.fetch_sub(entry.charge, Release);
                if let Some(pool) = &self.byte_pool {
                    pool.release(self.pool_tier, entry.charge);
                }
                evicted_entries.push(entry);
                true
            } else {
                false
            }
        };
        drop(evicted_entries);
        removed
    }

    pub(super) fn evict_tenant(&self, tenant: &str) -> usize {
        let mut evicted_entries = Vec::new();
        let removed = {
            let _evict = self.evict_lock.acquire();
            self.remove_matching_locked(|k| k.tenant() == tenant, &mut evicted_entries)
        };
        drop(evicted_entries);
        removed
    }

    pub(super) fn evict_index(&self, id: &IndexId) -> usize {
        let mut evicted_entries = Vec::new();
        let removed = {
            let _evict = self.evict_lock.acquire();
            self.remove_matching_locked(|k| k.index_id() == id, &mut evicted_entries)
        };
        drop(evicted_entries);
        removed
    }

    pub(super) fn evict_indexes(&self, ids: &std::collections::HashSet<&IndexId>) -> usize {
        if ids.is_empty() {
            return 0;
        }
        let mut evicted_entries = Vec::new();
        let removed = {
            let _evict = self.evict_lock.acquire();
            self.remove_matching_locked(|k| ids.contains(&k.index_id()), &mut evicted_entries)
        };
        drop(evicted_entries);
        removed
    }

    fn remove_matching_locked(
        &self,
        mut predicate: impl FnMut(&K) -> bool,
        evicted: &mut Vec<CacheEntry<K, V>>,
    ) -> usize {
        let mut total_removed = 0usize;
        let mut total_freed = 0usize;
        for stripe_slot in self.stripes.iter() {
            if stripe_slot.is_empty_hint() {
                continue;
            }
            let (keys, removed_from_stripe) = {
                let mut stripe = stripe_slot.write();
                if stripe.entries.is_empty() {
                    continue;
                }
                let keys: Vec<Arc<K>> = stripe
                    .entries
                    .iter()
                    .filter(|(k, _)| predicate(k.as_ref()))
                    .map(|(k, _)| Arc::clone(k))
                    .collect();
                if keys.is_empty() {
                    continue;
                }
                let mut removed_from_stripe = Vec::with_capacity(keys.len());
                for key in &keys {
                    if let Some(entry) = stripe.remove_key(key.as_ref()) {
                        total_removed += 1;
                        total_freed += entry.charge;
                        self.record_policy_sub(entry.charge);
                        removed_from_stripe.push(entry);
                    }
                }
                (keys, removed_from_stripe)
            };
            drop(keys);
            evicted.extend(removed_from_stripe);
        }
        if total_removed > 0 {
            self.total_entries.fetch_sub(total_removed, Release);
            self.total_bytes.fetch_sub(total_freed, Release);
            if let Some(pool) = &self.byte_pool {
                pool.release(self.pool_tier, total_freed);
            }
        }
        total_removed
    }

    pub(super) fn get(&self, key: &K) -> Option<TrackedArc<V>> {
        self.get_ref(key)
    }

    pub(super) fn get_ref<Q: KeyEquivalent<K> + ?Sized>(&self, key: &Q) -> Option<TrackedArc<V>> {
        self.get_charged_ref(key).map(|(value, _)| value)
    }

    /// Read-only cache residency check without modifying LRU frequency or access order.
    pub(super) fn peek_ref<Q: KeyEquivalent<K> + ?Sized>(&self, key: &Q) -> Option<TrackedArc<V>> {
        let hash = cache_key_hash(key);
        let idx = (hash as usize) & (READ_CACHE_STRIPES - 1);
        let stripe_slot = &self.stripes[idx];
        if stripe_slot.is_empty_hint() {
            return None;
        }
        let stripe = stripe_slot.read();
        let slot = stripe.entries.peek_slot_hashed(hash, key)?;
        Some(slot.entry.value.clone())
    }

    /// Read-only cache residency check returning the cached charge without modifying LRU order or miss counters.
    pub(super) fn peek_charged<Q: KeyEquivalent<K> + ?Sized>(
        &self,
        key: &Q,
    ) -> Option<(TrackedArc<V>, usize)> {
        let hash = cache_key_hash(key);
        let idx = (hash as usize) & (READ_CACHE_STRIPES - 1);
        let stripe_slot = &self.stripes[idx];
        if stripe_slot.is_empty_hint() {
            return None;
        }
        let stripe = stripe_slot.read();
        let slot = stripe.entries.peek_slot_hashed(hash, key)?;
        Some((slot.entry.value.clone(), slot.entry.charge))
    }

    pub(super) fn get_charged(&self, key: &K) -> Option<(TrackedArc<V>, usize)> {
        self.get_charged_ref(key)
    }

    #[inline]
    fn policy_handle(&self) -> Option<(&AdaptivePoolPolicy, CacheClass)> {
        self.policy_class.and_then(|class| {
            self.byte_pool
                .as_deref()
                .map(|pool| (pool.policy().as_ref(), class))
        })
    }

    #[inline]
    fn record_policy_hit(&self, shard_idx: usize, charge: usize) {
        if let (Some(pool), Some(class)) = (&self.byte_pool, self.policy_class) {
            pool.policy().record_hit(class, shard_idx, charge);
        }
    }

    #[inline]
    fn record_policy_miss(&self, shard_idx: usize, hash: u64, tenant: &str) {
        if let (Some(pool), Some(class)) = (&self.byte_pool, self.policy_class) {
            pool.policy()
                .record_miss(class, shard_idx, hash, tenant_fingerprint(tenant));
        }
    }

    #[inline]
    fn record_policy_insert(&self, charge: usize) {
        if let Some((policy, class)) = self.policy_handle() {
            policy.add_resident_bytes(class, charge);
        }
    }

    #[inline]
    fn record_policy_sub(&self, charge: usize) {
        if let Some((policy, class)) = self.policy_handle() {
            policy.sub_resident_bytes(class, charge);
        }
    }

    #[inline]
    fn record_policy_insert_ghost_check(&self, shard_idx: usize, hash: u64, tenant: &str) {
        if let (Some(pool), Some(class)) = (&self.byte_pool, self.policy_class) {
            pool.policy().record_insert_ghost_check(
                class,
                shard_idx,
                hash,
                tenant_fingerprint(tenant),
            );
        }
    }

    fn record_policy_evictions(&self, evicted: &[CacheEntry<K, V>]) {
        if evicted.is_empty() {
            return;
        }
        if let (Some(pool), Some(class)) = (&self.byte_pool, self.policy_class) {
            let policy = pool.policy();
            for entry in evicted {
                policy.record_eviction(
                    class,
                    cache_key_hash(entry.key.as_ref()),
                    tenant_fingerprint(entry.key.tenant()),
                    entry.charge,
                );
            }
        }
    }

    fn record_policy_rejection(&self, shard_idx: usize, hash: u64, tenant: &str, charge: usize) {
        if let (Some(pool), Some(class)) = (&self.byte_pool, self.policy_class) {
            pool.policy().record_rejection(
                class,
                shard_idx,
                hash,
                tenant_fingerprint(tenant),
                charge,
            );
        }
    }

    pub(super) fn record_external_policy_rejection(&self, key: &K, charge: usize) {
        if charge == 0 {
            return;
        }
        let hash = cache_key_hash(key);
        let idx = (hash as usize) & (READ_CACHE_STRIPES - 1);
        self.record_policy_rejection(idx, hash, key.tenant(), charge);
    }

    pub(super) fn get_charged_ref<Q: KeyEquivalent<K> + ?Sized>(
        &self,
        key: &Q,
    ) -> Option<(TrackedArc<V>, usize)> {
        let hash = cache_key_hash(key);
        let idx = (hash as usize) & (READ_CACHE_STRIPES - 1);
        let stripe_slot = &self.stripes[idx];
        if stripe_slot.is_empty_hint() {
            self.record_policy_miss(idx, hash, key.tenant());
            return None;
        }
        let track_tenant = self.tracks_tenant_order();
        {
            let stripe = stripe_slot.read();
            let Some(slot) = stripe.entries.peek_slot_hashed(hash, key) else {
                drop(stripe);
                self.record_policy_miss(idx, hash, key.tenant());
                return None;
            };
            let f = slot.freq.load(Relaxed);
            if f > 0 {
                if f < 3 {
                    let _ = slot.freq.compare_exchange(f, f + 1, Relaxed, Relaxed);
                }
                let out = (slot.entry.value.clone(), slot.entry.charge);
                drop(stripe);
                self.record_policy_hit(idx, out.1);
                return Some(out);
            }
        }
        let mut stripe = self.stripes[idx].write();
        let seq = if track_tenant {
            self.next_seq()
        } else {
            self.access_clock.load(Relaxed)
        };
        let (value, charge, key_arc) = {
            let Some(entry) = stripe.entries.get_mut_hashed(hash, key) else {
                drop(stripe);
                self.record_policy_miss(idx, hash, key.tenant());
                return None;
            };
            entry.access_seq = seq;
            (
                entry.value.clone(),
                entry.charge,
                track_tenant.then(|| Arc::clone(&entry.key)),
            )
        };
        if let Some(key_arc) = key_arc {
            stripe.record_tenant_access(key.tenant(), &key_arc, seq);
        }
        drop(stripe);
        self.record_policy_hit(idx, charge);
        Some((value, charge))
    }

    #[inline]
    fn effective_budget(&self) -> usize {
        if self.policy_class == Some(CacheClass::CompactCandidates)
            && let Some(pool) = &self.byte_pool
        {
            return self.budget.min(pool.candidates_ceiling());
        }
        self.budget
    }

    pub(super) fn remember(&self, key: K, value: V, charge: usize) -> TrackedArc<V> {
        self.remember_with_budget(key, value, charge, self.effective_budget(), None)
    }

    fn try_reserve_under_stripe_lock(&self, charge: usize, budget: usize) -> ReserveOutcome {
        loop {
            let cur_entries = self.total_entries.load(Acquire);
            if cur_entries >= self.max_entries {
                return ReserveOutcome::LocalFull;
            }
            if self
                .total_entries
                .compare_exchange_weak(cur_entries, cur_entries + 1, SeqCst, Relaxed)
                .is_err()
            {
                continue;
            }
            let reserved_local = loop {
                let cur_bytes = self.total_bytes.load(Acquire);
                if cur_bytes.saturating_add(charge) > budget {
                    self.total_entries.fetch_sub(1, Release);
                    return ReserveOutcome::LocalFull;
                }
                if self
                    .total_bytes
                    .compare_exchange_weak(cur_bytes, cur_bytes + charge, SeqCst, Relaxed)
                    .is_ok()
                {
                    break true;
                }
            };
            if reserved_local
                && let Some(pool) = &self.byte_pool
                && !pool.try_reserve(self.pool_tier, charge)
            {
                self.total_bytes.fetch_sub(charge, Release);
                self.total_entries.fetch_sub(1, Release);
                return ReserveOutcome::PoolFull;
            }
            return ReserveOutcome::Reserved;
        }
    }

    fn try_reserve_delta_bytes(&self, delta: usize, budget: usize) -> bool {
        if delta == 0 {
            return true;
        }
        loop {
            let cur_bytes = self.total_bytes.load(Acquire);
            if cur_bytes.saturating_add(delta) > budget {
                return false;
            }
            if self
                .total_bytes
                .compare_exchange_weak(cur_bytes, cur_bytes + delta, SeqCst, Relaxed)
                .is_ok()
            {
                break;
            }
        }
        if let Some(pool) = &self.byte_pool
            && !pool.try_reserve(self.pool_tier, delta)
        {
            self.total_bytes.fetch_sub(delta, Release);
            return false;
        }
        true
    }

    #[cfg(test)]
    pub(super) fn cold_len(&self) -> usize {
        self.stripes
            .iter()
            .filter(|stripe| !stripe.is_empty_hint())
            .map(|stripe| stripe.read().entries.cold_len())
            .sum()
    }

    #[cfg(test)]
    pub(super) fn evict_across_stripes_for_test(
        &self,
        target_bytes: usize,
        hard_cap: Option<usize>,
        max_victims: usize,
        evicted: &mut Vec<CacheEntry<K, V>>,
    ) -> usize {
        evict_across_stripes_from_parts(
            &self.stripes,
            &self.total_entries,
            &self.total_bytes,
            &self.access_clock,
            self.tracks_tenant_order(),
            self.byte_pool.as_deref(),
            self.pool_tier,
            self.policy_handle(),
            target_bytes,
            hard_cap,
            max_victims,
            evicted,
        )
    }

    #[cfg(test)]
    pub(super) fn evict_across_stripes_with_before_pass_hook_for_test(
        &self,
        target_bytes: usize,
        hard_cap: Option<usize>,
        max_victims: usize,
        evicted: &mut Vec<CacheEntry<K, V>>,
        before_pass: &dyn Fn(),
    ) -> usize {
        evict_across_stripes_from_parts_inner(
            &self.stripes,
            &self.total_entries,
            &self.total_bytes,
            &self.access_clock,
            self.tracks_tenant_order(),
            self.byte_pool.as_deref(),
            self.pool_tier,
            self.policy_handle(),
            target_bytes,
            hard_cap,
            max_victims,
            evicted,
            Some(before_pass),
        )
    }

    fn evict_oldest_across_stripes_collecting(&self, evicted: &mut Vec<CacheEntry<K, V>>) -> bool {
        let before = evicted.len();
        evict_across_stripes_from_parts(
            &self.stripes,
            &self.total_entries,
            &self.total_bytes,
            &self.access_clock,
            self.tracks_tenant_order(),
            self.byte_pool.as_deref(),
            self.pool_tier,
            self.policy_handle(),
            usize::MAX,
            None,
            1,
            evicted,
        );
        evicted.len() > before
    }

    fn evict_up_to_target_across_stripes_collecting(
        &self,
        target_bytes: usize,
        evicted: &mut Vec<CacheEntry<K, V>>,
    ) -> usize {
        let before = evicted.len();
        evict_up_to_target_across_stripes_from_parts(
            &self.stripes,
            &self.total_entries,
            &self.total_bytes,
            &self.access_clock,
            self.tracks_tenant_order(),
            self.byte_pool.as_deref(),
            self.pool_tier,
            self.policy_handle(),
            target_bytes,
            None,
            evicted,
        );
        evicted.len() - before
    }

    fn evict_oldest_for_tenant_across_stripes_collecting(
        &self,
        tenant: &str,
        evicted: &mut Vec<CacheEntry<K, V>>,
    ) -> bool {
        let mut oldest: Option<((u8, u64), usize)> = None;
        for (idx, stripe_slot) in self.stripes.iter().enumerate() {
            if stripe_slot.is_empty_hint() {
                continue;
            }
            let candidate = {
                let stripe = stripe_slot.read();
                stripe.peek_oldest_for_tenant_read(tenant)
            };
            let found = match candidate {
                None => None,
                Some(Ok(pair)) => Some(pair),
                Some(Err(())) => {
                    let mut stripe = stripe_slot.write();
                    stripe.peek_oldest_for_tenant(tenant)
                }
            };
            if let Some((freq, seq)) = found
                && oldest.is_none_or(|(best_key, _)| (freq, seq) < best_key)
            {
                oldest = Some(((freq, seq), idx));
            }
        }
        let Some((_, idx)) = oldest else {
            return false;
        };
        let entry = {
            let mut stripe = self.stripes[idx].write();
            let entry = stripe.evict_oldest_for_tenant(tenant, &self.access_clock);
            if let Some(entry) = &entry {
                self.record_policy_sub(entry.charge);
            }
            entry
        };
        let Some(entry) = entry else {
            return false;
        };
        let charge = entry.charge;
        evicted.push(entry);
        self.total_entries.fetch_sub(1, Release);
        self.total_bytes.fetch_sub(charge, Release);
        if let Some(pool) = &self.byte_pool {
            pool.release(self.pool_tier, charge);
        }
        true
    }

    fn trim_to_collecting(
        &self,
        bytes: usize,
        evicted_entries: &mut Vec<CacheEntry<K, V>>,
    ) -> usize {
        let mut evicted = 0usize;
        while self.total_bytes.load(Acquire) > bytes {
            let target_bytes = self.total_bytes.load(Acquire).saturating_sub(bytes).max(1);
            let removed =
                self.evict_up_to_target_across_stripes_collecting(target_bytes, evicted_entries);
            if removed == 0 {
                break;
            }
            evicted += removed;
        }
        evicted
    }

    fn trim_to_collecting_for_tenant(
        &self,
        tenant: &str,
        bytes: usize,
        full_budget: usize,
        charge: usize,
        fair_cap: usize,
        evicted_entries: &mut Vec<CacheEntry<K, V>>,
    ) -> usize {
        if !self.fair_tenant_entries {
            return self.trim_to_collecting(bytes, evicted_entries);
        }
        let tenant_byte_cap = (full_budget * 3 / 4).max(1);
        let mut evicted = 0usize;
        while self.total_bytes.load(Acquire) > bytes {
            let (tenant_entries, has_other_tenant) = self.tenant_entry_share(tenant);
            let prefer_self = has_other_tenant
                && (self.tenant_bytes(tenant).saturating_add(charge) > tenant_byte_cap
                    || tenant_entries.saturating_add(1) > fair_cap);
            if prefer_self
                && self.evict_oldest_for_tenant_across_stripes_collecting(tenant, evicted_entries)
            {
                evicted += 1;
                continue;
            }
            let target_bytes = self.total_bytes.load(Acquire).saturating_sub(bytes).max(1);
            let removed =
                self.evict_up_to_target_across_stripes_collecting(target_bytes, evicted_entries);
            if removed == 0 {
                break;
            }
            evicted += removed;
        }
        evicted
    }

    pub(super) fn trim_to_locked(&self, bytes: usize) -> usize {
        let mut evicted_entries = Vec::new();
        let evicted = self.trim_to_collecting(bytes, &mut evicted_entries);
        self.record_policy_evictions(&evicted_entries);
        drop(evicted_entries);
        evicted
    }

    fn trim_tenant_to_collecting(
        &self,
        tenant: &str,
        bytes: usize,
        evicted_entries: &mut Vec<CacheEntry<K, V>>,
    ) -> usize {
        let mut evicted = 0usize;
        while self.tenant_bytes(tenant) > bytes {
            assert!(
                self.evict_oldest_for_tenant_across_stripes_collecting(tenant, evicted_entries),
                "charged tenant entry missing from LRU"
            );
            evicted += 1;
        }
        evicted
    }

    pub(super) fn remember_with_budget(
        &self,
        key: K,
        value: V,
        charge: usize,
        budget: usize,
        mut trace: Option<&mut WalRetentionTiming>,
    ) -> TrackedArc<V> {
        if let Some(t) = trace.as_deref_mut() {
            t.maximum_charge = t.maximum_charge.max(charge);
            t.minimum_budget = Some(t.minimum_budget.map_or(budget, |old| old.min(budget)));
        }
        let hash = cache_key_hash(&key);
        let idx = (hash as usize) & (READ_CACHE_STRIPES - 1);
        if charge > budget
            || budget == 0
            || self
                .byte_pool
                .as_ref()
                .is_some_and(|pool| charge > pool.limit())
            || self
                .per_tenant_budget
                .is_some_and(|cap| charge > cap || cap == 0)
        {
            self.record_policy_rejection(idx, hash, key.tenant(), charge);
            if let Some(t) = trace {
                t.bypassed += 1;
            }
            return TrackedArc::untracked(value);
        }
        let track_tenant = self.tracks_tenant_order();
        {
            let stripe = self.stripes[idx].read();
            if let Some(slot) = stripe.entries.peek_slot_hashed(hash, &key) {
                let f = slot.freq.load(Relaxed);
                if f > 0 {
                    if f < 3 {
                        let _ = slot.freq.compare_exchange(f, f + 1, Relaxed, Relaxed);
                    }
                    if let Some(t) = trace {
                        t.already_present += 1;
                    }
                    let existing_val = slot.entry.value.clone();
                    let existing_charge = slot.entry.charge;
                    drop(stripe);
                    drop(value);
                    self.record_policy_hit(idx, existing_charge);
                    return existing_val;
                }
            }
        }
        let value = Arc::new(value);
        {
            let mut stripe = self.stripes[idx].write();
            if let Some(existing) = stripe.entries.get_mut_hashed(hash, &key) {
                let seq = if track_tenant {
                    self.next_seq()
                } else {
                    self.access_clock.load(Relaxed)
                };
                existing.access_seq = seq;
                let existing_val = existing.value.clone();
                let existing_charge = existing.charge;
                let key_arc = track_tenant.then(|| Arc::clone(&existing.key));
                if let Some(key_arc) = key_arc {
                    stripe.record_tenant_access(key.tenant(), &key_arc, seq);
                }
                if let Some(t) = trace {
                    t.already_present += 1;
                }
                drop(stripe);
                drop(value);
                self.record_policy_hit(idx, existing_charge);
                return existing_val;
            }
            if !self.evicting.load(Acquire)
                && !track_tenant
                && self.try_reserve_under_stripe_lock(charge, budget) == ReserveOutcome::Reserved
            {
                let seq = self.next_seq();
                let tenant_owned = key.tenant().to_owned();
                let (tracked, replaced) = stripe.insert_prepared(
                    hash,
                    key,
                    value,
                    charge,
                    seq,
                    false,
                    &self.live_bytes,
                    None,
                );
                self.record_policy_insert(charge);
                if let Some(old) = &replaced {
                    self.record_policy_sub(old.charge);
                }
                if let Some(t) = trace {
                    t.inserted += 1;
                }
                drop(stripe);
                drop(replaced);
                #[cfg(test)]
                self.fire_after_insert_unlock_hook();
                self.record_policy_insert_ghost_check(idx, hash, &tenant_owned);
                return tracked;
            }
        }

        if let Some(pool) = &self.byte_pool
            && !pool.has_room(charge)
            && pool.evict_to_make_room_status(charge, self.pool_tier)
                == PoolRoomOutcome::BlockedByTierCeiling
        {
            self.record_policy_rejection(idx, hash, key.tenant(), charge);
            if let Some(t) = trace {
                t.bypassed += 1;
            }
            return TrackedArc::from(value);
        }
        let tenant_owned = key.tenant().to_owned();
        let mut pending_key = key;
        let mut pending_value = value;
        for attempt in 0..8 {
            if attempt == 0 {
                #[cfg(test)]
                self.fire_before_evict_lock_hook();
            }
            let mut evicted_entries = Vec::new();
            let mut tenant_evicted = Vec::new();
            let outcome = {
                let _evict = self.evict_lock.acquire();
                self.evicting.store(true, SeqCst);
                let _reset = ResetEvictingFlag(&self.evicting);
                self.remember_with_budget_collecting(
                    pending_key,
                    pending_value,
                    charge,
                    budget,
                    trace.as_deref_mut(),
                    &mut evicted_entries,
                    &mut tenant_evicted,
                    None,
                    true,
                )
            };
            self.record_policy_evictions(&evicted_entries);
            drop(evicted_entries);
            drop(tenant_evicted);
            match outcome {
                Ok((cached, inserted)) => {
                    if inserted {
                        #[cfg(test)]
                        self.fire_after_insert_unlock_hook();
                        self.record_policy_insert_ghost_check(idx, hash, &tenant_owned);
                    }
                    return cached;
                }
                Err((ret_key, ret_val)) => {
                    pending_key = ret_key;
                    pending_value = ret_val;
                    let room = self
                        .byte_pool
                        .as_ref()
                        .map(|pool| pool.evict_to_make_room_status(charge, self.pool_tier));
                    if room == Some(PoolRoomOutcome::BlockedByTierCeiling)
                        || (room != Some(PoolRoomOutcome::Ready) && attempt >= 1)
                    {
                        break;
                    }
                }
            }
        }
        self.record_policy_rejection(idx, hash, &tenant_owned, charge);
        if let Some(t) = trace {
            t.bypassed += 1;
        }
        TrackedArc::from(pending_value)
    }

    pub(super) fn try_remember_if(
        &self,
        key: K,
        value: V,
        charge: usize,
        should_commit: impl Fn() -> bool,
    ) -> bool {
        self.try_remember_if_inner(key, value, charge, should_commit, None)
            .is_ok()
    }

    /// Like [`Self::try_remember_if`], but returns the cached [`TrackedArc`] captured
    /// atomically under the stripe lock so concurrent eviction after unlock cannot
    /// turn a successful admission into a spurious miss.
    pub(super) fn try_remember_if_tracked(
        &self,
        key: K,
        value: V,
        charge: usize,
        should_commit: impl Fn() -> bool,
    ) -> Option<TrackedArc<V>> {
        self.try_remember_if_inner(key, value, charge, should_commit, None)
            .ok()
    }

    /// Atomically insert `key` when absent or replace it in place when `should_replace` holds,
    /// without promoting frequency, LRU position, policy hit counters, or ghost eviction history.
    pub(super) fn upsert_if(
        &self,
        key: K,
        value: V,
        charge: usize,
        should_replace: impl Fn(&V) -> bool,
        should_commit: impl Fn() -> bool,
    ) -> bool {
        let hash = cache_key_hash(&key);
        let idx = (hash as usize) & (READ_CACHE_STRIPES - 1);
        if charge > self.budget
            || self.budget == 0
            || self
                .byte_pool
                .as_ref()
                .is_some_and(|pool| charge > pool.limit())
            || self
                .per_tenant_budget
                .is_some_and(|cap| charge > cap || cap == 0)
            || !should_commit()
        {
            return false;
        }
        let mut is_absent = true;
        {
            let stripe_slot = &self.stripes[idx];
            if !stripe_slot.is_empty_hint() {
                let stripe = stripe_slot.read();
                if !should_commit() {
                    return false;
                }
                if let Some(slot) = stripe.entries.peek_slot_hashed(hash, &key) {
                    is_absent = false;
                    if !should_replace(slot.entry.value.as_ref()) {
                        return false;
                    }
                }
            }
        }
        // Perform shared-pool preflight outside `evict_lock` for fresh inserts so
        // peer tiers (e.g. Bulk) are evicted before local entries.
        if is_absent
            && let Some(pool) = &self.byte_pool
            && !pool.has_room(charge)
            && (!should_commit()
                || pool.evict_to_make_room_status(charge, self.pool_tier)
                    == PoolRoomOutcome::BlockedByTierCeiling)
        {
            self.record_policy_rejection(idx, hash, key.tenant(), charge);
            return false;
        }
        let tenant_owned = key.tenant().to_owned();
        let mut pending_key = key;
        let mut pending_value = Arc::new(value);
        for attempt in 0..8 {
            if attempt == 0 {
                #[cfg(test)]
                self.fire_before_evict_lock_hook();
            }
            let mut evicted_entries = Vec::new();
            let mut tenant_evicted = Vec::new();
            let mut replaced_value: Option<TrackedArc<V>> = None;
            let step = {
                let _evict = self.evict_lock.acquire();
                if !should_commit() {
                    return false;
                }
                self.evicting.store(true, SeqCst);
                let _reset = ResetEvictingFlag(&self.evicting);
                let existing_state = self.stripes[idx]
                    .read()
                    .entries
                    .peek_slot_hashed(hash, &pending_key)
                    .map(|slot| (should_replace(slot.entry.value.as_ref()), slot.entry.charge));
                match existing_state {
                    Some((false, _)) => UpsertStep::Done(false),
                    Some((true, old_charge)) => {
                        let delta = charge.saturating_sub(old_charge);
                        if delta > 0
                            && matches!(
                                self.pool_tier,
                                PoolEvictionTier::Directory | PoolEvictionTier::Metadata
                            )
                            && self.byte_pool.as_ref().is_some_and(|pool| {
                                !pool.has_room(delta) && charge > pool.metadata_ceiling()
                            })
                        {
                            UpsertStep::Rejected
                        } else {
                            if delta > 0 {
                                if let Some(cap) = self.per_tenant_budget {
                                    let _ = self.trim_tenant_to_collecting(
                                        &tenant_owned,
                                        cap - delta,
                                        &mut tenant_evicted,
                                    );
                                }
                                let _ = self
                                    .trim_to_collecting(self.budget - delta, &mut evicted_entries);
                            }
                            let mut stripe = self.stripes[idx].write();
                            if let Some(slot) =
                                stripe.entries.peek_slot_mut_hashed(hash, &pending_key)
                            {
                                if !should_replace(slot.entry.value.as_ref()) {
                                    UpsertStep::Done(false)
                                } else {
                                    let current_old = slot.entry.charge;
                                    if charge <= current_old {
                                        let tracked = TrackedArc {
                                            value: Arc::clone(&pending_value),
                                            guard: (charge > 0).then(|| {
                                                LiveAllocationGuard::new(&self.live_bytes, charge)
                                            }),
                                        };
                                        replaced_value =
                                            Some(std::mem::replace(&mut slot.entry.value, tracked));
                                        slot.entry.charge = charge;
                                        stripe.adjust_charge(&tenant_owned, current_old, charge);
                                        let shrink = current_old - charge;
                                        if shrink > 0 {
                                            self.total_bytes.fetch_sub(shrink, Release);
                                            if let Some(pool) = &self.byte_pool {
                                                pool.release(self.pool_tier, shrink);
                                            }
                                            self.record_policy_sub(shrink);
                                        }
                                        UpsertStep::Done(true)
                                    } else {
                                        let need_delta = charge - current_old;
                                        if self.try_reserve_delta_bytes(need_delta, self.budget) {
                                            let tracked = TrackedArc {
                                                value: Arc::clone(&pending_value),
                                                guard: (charge > 0).then(|| {
                                                    LiveAllocationGuard::new(
                                                        &self.live_bytes,
                                                        charge,
                                                    )
                                                }),
                                            };
                                            replaced_value = Some(std::mem::replace(
                                                &mut slot.entry.value,
                                                tracked,
                                            ));
                                            slot.entry.charge = charge;
                                            stripe.adjust_charge(
                                                &tenant_owned,
                                                current_old,
                                                charge,
                                            );
                                            self.record_policy_insert(need_delta);
                                            UpsertStep::Done(true)
                                        } else {
                                            drop(stripe);
                                            UpsertStep::RetryReplace(
                                                pending_key,
                                                pending_value,
                                                need_delta,
                                            )
                                        }
                                    }
                                }
                            } else {
                                drop(stripe);
                                if self
                                    .byte_pool
                                    .as_ref()
                                    .is_some_and(|pool| !pool.has_room(charge))
                                {
                                    UpsertStep::RetryInsert(pending_key, pending_value)
                                } else {
                                    match self.remember_with_budget_collecting(
                                        pending_key,
                                        pending_value,
                                        charge,
                                        self.budget,
                                        None,
                                        &mut evicted_entries,
                                        &mut tenant_evicted,
                                        None,
                                        false,
                                    ) {
                                        Ok((_, inserted)) => UpsertStep::Done(inserted),
                                        Err((ret_key, ret_val)) => {
                                            UpsertStep::RetryInsert(ret_key, ret_val)
                                        }
                                    }
                                }
                            }
                        }
                    }
                    None => {
                        if self
                            .byte_pool
                            .as_ref()
                            .is_some_and(|pool| !pool.has_room(charge))
                        {
                            UpsertStep::RetryInsert(pending_key, pending_value)
                        } else {
                            match self.remember_with_budget_collecting(
                                pending_key,
                                pending_value,
                                charge,
                                self.budget,
                                None,
                                &mut evicted_entries,
                                &mut tenant_evicted,
                                None,
                                false,
                            ) {
                                Ok((_, inserted)) => UpsertStep::Done(inserted),
                                Err((ret_key, ret_val)) => {
                                    UpsertStep::RetryInsert(ret_key, ret_val)
                                }
                            }
                        }
                    }
                }
            };
            self.record_policy_evictions(&evicted_entries);
            drop(replaced_value);
            drop(evicted_entries);
            drop(tenant_evicted);
            let need_pool_room = match step {
                UpsertStep::Done(updated) => return updated,
                UpsertStep::Rejected => break,
                UpsertStep::RetryReplace(ret_key, ret_val, need_delta) => {
                    pending_key = ret_key;
                    pending_value = ret_val;
                    if matches!(
                        self.pool_tier,
                        PoolEvictionTier::Directory | PoolEvictionTier::Metadata
                    ) && self
                        .byte_pool
                        .as_ref()
                        .is_some_and(|pool| charge > pool.metadata_ceiling())
                    {
                        break;
                    }
                    need_delta
                }
                UpsertStep::RetryInsert(ret_key, ret_val) => {
                    pending_key = ret_key;
                    pending_value = ret_val;
                    charge
                }
            };
            if !should_commit() {
                return false;
            }
            let room = self
                .byte_pool
                .as_ref()
                .map(|pool| pool.evict_to_make_room_status(need_pool_room, self.pool_tier));
            if room == Some(PoolRoomOutcome::BlockedByTierCeiling)
                || (room != Some(PoolRoomOutcome::Ready) && attempt >= 1)
            {
                break;
            }
        }
        self.record_policy_rejection(idx, hash, &tenant_owned, charge);
        false
    }

    pub(super) fn remember_if(
        &self,
        key: K,
        value: V,
        charge: usize,
        should_commit: impl Fn() -> bool,
    ) -> TrackedArc<V> {
        self.remember_if_reusing_guard(key, value, charge, should_commit, None)
    }

    pub(super) fn remember_if_reusing_guard(
        &self,
        key: K,
        value: V,
        charge: usize,
        should_commit: impl Fn() -> bool,
        existing_guard: Option<&Arc<LiveAllocationGuard>>,
    ) -> TrackedArc<V> {
        match self.try_remember_if_inner(key, value, charge, should_commit, existing_guard) {
            Ok(tracked) => tracked,
            Err(value) => TrackedArc::from(value),
        }
    }

    fn try_remember_if_inner(
        &self,
        key: K,
        value: V,
        charge: usize,
        should_commit: impl Fn() -> bool,
        existing_guard: Option<&Arc<LiveAllocationGuard>>,
    ) -> Result<TrackedArc<V>, Arc<V>> {
        let hash = cache_key_hash(&key);
        let idx = (hash as usize) & (READ_CACHE_STRIPES - 1);
        if charge > self.budget
            || self.budget == 0
            || self
                .byte_pool
                .as_ref()
                .is_some_and(|pool| charge > pool.limit())
            || self
                .per_tenant_budget
                .is_some_and(|cap| charge > cap || cap == 0)
            || !should_commit()
        {
            return Err(Arc::new(value));
        }
        {
            let stripe_slot = &self.stripes[idx];
            if !stripe_slot.is_empty_hint() {
                let stripe = stripe_slot.read();
                if !should_commit() {
                    return Err(Arc::new(value));
                }
                if let Some(slot) = stripe.entries.peek_slot_hashed(hash, &key) {
                    return Ok(slot.entry.value.clone());
                }
            }
        }
        if let Some(pool) = &self.byte_pool
            && !pool.has_room(charge)
            && (!should_commit()
                || pool.evict_to_make_room_status(charge, self.pool_tier)
                    == PoolRoomOutcome::BlockedByTierCeiling)
        {
            self.record_policy_rejection(idx, hash, key.tenant(), charge);
            return Err(Arc::new(value));
        }
        let tenant_owned = key.tenant().to_owned();
        let mut pending_key = key;
        let mut pending_value = Arc::new(value);
        for attempt in 0..8 {
            if attempt == 0 {
                #[cfg(test)]
                self.fire_before_evict_lock_hook();
            }
            let mut evicted_entries = Vec::new();
            let mut tenant_evicted = Vec::new();
            let outcome = {
                let _evict = self.evict_lock.acquire();
                if !should_commit() {
                    return Err(pending_value);
                }
                self.evicting.store(true, SeqCst);
                let _reset = ResetEvictingFlag(&self.evicting);
                self.remember_with_budget_collecting(
                    pending_key,
                    pending_value,
                    charge,
                    self.budget,
                    None,
                    &mut evicted_entries,
                    &mut tenant_evicted,
                    existing_guard,
                    false,
                )
            };
            self.record_policy_evictions(&evicted_entries);
            drop(evicted_entries);
            drop(tenant_evicted);
            match outcome {
                Ok((tracked, inserted)) => {
                    if inserted {
                        #[cfg(test)]
                        self.fire_after_insert_unlock_hook();
                    }
                    return Ok(tracked);
                }
                Err((ret_key, ret_val)) => {
                    pending_key = ret_key;
                    pending_value = ret_val;
                    if !should_commit() {
                        return Err(pending_value);
                    }
                    let room = self
                        .byte_pool
                        .as_ref()
                        .map(|pool| pool.evict_to_make_room_status(charge, self.pool_tier));
                    if room == Some(PoolRoomOutcome::BlockedByTierCeiling)
                        || (room != Some(PoolRoomOutcome::Ready) && attempt >= 1)
                    {
                        break;
                    }
                }
            }
        }
        self.record_policy_rejection(idx, hash, &tenant_owned, charge);
        Err(pending_value)
    }

    pub(super) fn remember_with_budget_locked(
        &self,
        key: K,
        value: impl Into<TrackedArc<V>>,
        charge: usize,
        budget: usize,
        mut trace: Option<&mut WalRetentionTiming>,
    ) -> TrackedArc<V> {
        let value = value.into().value;
        let hash = cache_key_hash(&key);
        let idx = (hash as usize) & (READ_CACHE_STRIPES - 1);
        if charge > budget
            || budget == 0
            || self
                .byte_pool
                .as_ref()
                .is_some_and(|pool| charge > pool.limit())
        {
            self.record_policy_rejection(idx, hash, key.tenant(), charge);
            if let Some(t) = trace {
                t.bypassed += 1;
            }
            return TrackedArc::from(value);
        }
        if let Some(pool) = &self.byte_pool
            && !pool.has_room(charge)
            && pool.evict_to_make_room_status(charge, self.pool_tier)
                == PoolRoomOutcome::BlockedByTierCeiling
        {
            self.record_policy_rejection(idx, hash, key.tenant(), charge);
            if let Some(t) = trace {
                t.bypassed += 1;
            }
            return TrackedArc::from(value);
        }
        let tenant_owned = key.tenant().to_owned();
        let mut evicted_entries = Vec::new();
        let mut tenant_evicted = Vec::new();
        let outcome = self.remember_with_budget_collecting(
            key,
            value,
            charge,
            budget,
            trace.as_deref_mut(),
            &mut evicted_entries,
            &mut tenant_evicted,
            None,
            true,
        );
        self.record_policy_evictions(&evicted_entries);
        drop(evicted_entries);
        drop(tenant_evicted);
        match outcome {
            Ok((cached, inserted)) => {
                if inserted {
                    self.record_policy_insert_ghost_check(idx, hash, &tenant_owned);
                }
                cached
            }
            Err((_, ret_val)) => {
                self.record_policy_rejection(idx, hash, &tenant_owned, charge);
                if let Some(t) = trace {
                    t.bypassed += 1;
                }
                TrackedArc::from(ret_val)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn remember_with_budget_collecting(
        &self,
        key: K,
        value: Arc<V>,
        charge: usize,
        budget: usize,
        trace: Option<&mut WalRetentionTiming>,
        evicted_entries: &mut Vec<CacheEntry<K, V>>,
        tenant_evicted: &mut Vec<CacheEntry<K, V>>,
        existing_guard: Option<&Arc<LiveAllocationGuard>>,
        promote_existing: bool,
    ) -> Result<(TrackedArc<V>, bool), (K, Arc<V>)> {
        let hash = cache_key_hash(&key);
        let idx = (hash as usize) & (READ_CACHE_STRIPES - 1);
        let track_tenant = self.tracks_tenant_order();
        {
            let mut stripe = self.stripes[idx].write();
            if !promote_existing {
                if let Some(slot) = stripe.entries.peek_slot_hashed(hash, &key) {
                    let existing_val = slot.entry.value.clone();
                    if let Some(t) = trace {
                        t.already_present += 1;
                    }
                    drop(stripe);
                    drop(value);
                    return Ok((existing_val, false));
                }
            } else if let Some(existing) = stripe.entries.get_mut_hashed(hash, &key) {
                let seq = if track_tenant {
                    self.next_seq()
                } else {
                    self.access_clock.load(Relaxed)
                };
                existing.access_seq = seq;
                let existing_val = existing.value.clone();
                let key_arc = track_tenant.then(|| Arc::clone(&existing.key));
                if let Some(key_arc) = key_arc {
                    stripe.record_tenant_access(key.tenant(), &key_arc, seq);
                }
                if let Some(t) = trace {
                    t.already_present += 1;
                }
                drop(stripe);
                drop(value);
                return Ok((existing_val, false));
            }
        }
        let mut evicted = 0usize;
        if let Some(cap) = self.per_tenant_budget {
            evicted += self.trim_tenant_to_collecting(key.tenant(), cap - charge, tenant_evicted);
        }
        let mut spins = 0u32;
        let fair_cap = (self.max_entries * 3 / 4).max(1);
        loop {
            while self.total_entries.load(Acquire) >= self.max_entries {
                let removed_one = if self.fair_tenant_entries {
                    let (tenant_entries, has_other_tenant) = self.tenant_entry_share(key.tenant());
                    if has_other_tenant && tenant_entries >= fair_cap {
                        self.evict_oldest_for_tenant_across_stripes_collecting(
                            key.tenant(),
                            evicted_entries,
                        ) || self.evict_oldest_across_stripes_collecting(evicted_entries)
                    } else {
                        self.evict_oldest_across_stripes_collecting(evicted_entries)
                    }
                } else {
                    self.evict_oldest_across_stripes_collecting(evicted_entries)
                };
                if !removed_one {
                    break;
                }
                evicted += 1;
            }
            evicted += self.trim_to_collecting_for_tenant(
                key.tenant(),
                budget - charge,
                budget,
                charge,
                fair_cap,
                evicted_entries,
            );
            match self.try_reserve_under_stripe_lock(charge, budget) {
                ReserveOutcome::Reserved => break,
                ReserveOutcome::PoolFull => return Err((key, value)),
                ReserveOutcome::LocalFull => {}
            }
            let cur_bytes = self.total_bytes.load(Acquire);
            let removed = if cur_bytes.saturating_add(charge) > budget {
                if self.fair_tenant_entries {
                    let (tenant_entries, has_other_tenant) = self.tenant_entry_share(key.tenant());
                    let tenant_byte_cap = (budget * 3 / 4).max(1);
                    if has_other_tenant
                        && (self.tenant_bytes(key.tenant()).saturating_add(charge)
                            > tenant_byte_cap
                            || tenant_entries.saturating_add(1) > fair_cap)
                    {
                        usize::from(
                            self.evict_oldest_for_tenant_across_stripes_collecting(
                                key.tenant(),
                                evicted_entries,
                            ) || self.evict_oldest_across_stripes_collecting(evicted_entries),
                        )
                    } else {
                        let target_bytes = cur_bytes
                            .saturating_add(charge)
                            .saturating_sub(budget)
                            .max(1);
                        self.evict_up_to_target_across_stripes_collecting(
                            target_bytes,
                            evicted_entries,
                        )
                    }
                } else {
                    let target_bytes = cur_bytes
                        .saturating_add(charge)
                        .saturating_sub(budget)
                        .max(1);
                    self.evict_up_to_target_across_stripes_collecting(target_bytes, evicted_entries)
                }
            } else if self.fair_tenant_entries {
                let (tenant_entries, has_other_tenant) = self.tenant_entry_share(key.tenant());
                if has_other_tenant && tenant_entries >= fair_cap {
                    usize::from(
                        self.evict_oldest_for_tenant_across_stripes_collecting(
                            key.tenant(),
                            evicted_entries,
                        ) || self.evict_oldest_across_stripes_collecting(evicted_entries),
                    )
                } else {
                    usize::from(self.evict_oldest_across_stripes_collecting(evicted_entries))
                }
            } else {
                usize::from(self.evict_oldest_across_stripes_collecting(evicted_entries))
            };
            if removed == 0 {
                if self.byte_pool.is_some() {
                    return Err((key, value));
                }
                if spins < 4 {
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                }
                spins = spins.saturating_add(1);
            } else {
                evicted += removed;
                spins = 0;
            }
        }
        if let Some(t) = trace {
            t.inserted += 1;
            t.evicted_on_insert += evicted;
        }
        let seq = self.next_seq();
        let (tracked, replaced) = {
            let mut stripe = self.stripes[idx].write();
            let (tracked, replaced) = stripe.insert_prepared(
                hash,
                key,
                value,
                charge,
                seq,
                track_tenant,
                &self.live_bytes,
                existing_guard,
            );
            self.record_policy_insert(charge);
            if let Some(old) = &replaced {
                self.record_policy_sub(old.charge);
            }
            (tracked, replaced)
        };
        if let Some(old) = replaced {
            evicted_entries.push(old);
        }
        Ok((tracked, true))
    }
}

const EVICT_CANDIDATE_BATCH: usize = 8;
const MAX_VICTIMS_PER_LOCK_PASS: usize = 8;

#[allow(clippy::too_many_arguments)]
fn evict_up_to_target_across_stripes_from_parts<
    K: Eq + Hash + Clone + CacheScope + CacheKeyCharge,
    V,
>(
    stripes: &[StripeSlot<K, V>; READ_CACHE_STRIPES],
    total_entries: &AtomicUsize,
    total_bytes: &AtomicUsize,
    access_clock: &AtomicU64,
    track_tenant: bool,
    byte_pool: Option<&SharedSnapshotBytePool>,
    pool_tier: PoolEvictionTier,
    policy: Option<(&AdaptivePoolPolicy, CacheClass)>,
    target_bytes: usize,
    hard_cap: Option<usize>,
    evicted: &mut Vec<CacheEntry<K, V>>,
) -> usize {
    evict_across_stripes_from_parts(
        stripes,
        total_entries,
        total_bytes,
        access_clock,
        track_tenant,
        byte_pool,
        pool_tier,
        policy,
        target_bytes,
        hard_cap,
        usize::MAX,
        evicted,
    )
}

#[derive(Clone, Copy)]
struct StripeScan {
    has_cold: bool,
    cold_freq: u8,
    cold_seq: u64,
    cold_charge: usize,
    has_warm: bool,
    warm_freq: u8,
    warm_seq: u64,
    warm_charge: usize,
    idx: usize,
}

#[inline]
fn probation_status(live: usize, cold: usize) -> (bool, usize) {
    const COLD_PROBATION_DIVISOR: usize = 8;
    let cold_scaled = cold.saturating_mul(COLD_PROBATION_DIVISOR);
    if cold_scaled <= live {
        let slack = live.saturating_sub(cold_scaled);
        // Reserve up to 1/8 of live entries for cold probation; when already on the exact boundary
        // (`slack == 0`), take at most one warm victim before re-checking the ratio.
        (true, slack.max(1))
    } else {
        let excess = cold_scaled - live;
        let to_drain = excess.div_ceil(COLD_PROBATION_DIVISOR - 1);
        (false, to_drain.max(1))
    }
}

fn scan_stripes_for_eviction<K: Eq + Hash + Clone + CacheScope, V>(
    stripes: &[StripeSlot<K, V>; READ_CACHE_STRIPES],
    scans: &mut [StripeScan; READ_CACHE_STRIPES],
) -> (usize, usize, usize) {
    let mut candidate_len = 0usize;
    let mut total_live = 0usize;
    let mut total_cold = 0usize;
    for (idx, stripe_slot) in stripes.iter().enumerate() {
        if stripe_slot.is_empty_hint() {
            continue;
        }
        let stripe = stripe_slot.read();
        total_live = total_live.saturating_add(stripe.entries.len());
        total_cold = total_cold.saturating_add(stripe.entries.cold_len());
        let has_cold = stripe.entries.has_cold();
        if let Some((cold_freq, cold_entry)) = stripe.entries.peek_lru_with_freq() {
            let warm = stripe.entries.peek_warm_lru_with_freq();
            let (has_warm, warm_freq, warm_seq, warm_charge) = match warm {
                Some((f, e)) => (true, f, e.access_seq, e.charge),
                None => (false, u8::MAX, u64::MAX, usize::MAX),
            };
            scans[candidate_len] = StripeScan {
                has_cold,
                cold_freq,
                cold_seq: cold_entry.access_seq,
                cold_charge: if has_cold {
                    cold_entry.charge
                } else {
                    usize::MAX
                },
                has_warm,
                warm_freq,
                warm_seq,
                warm_charge,
                idx,
            };
            candidate_len += 1;
        }
    }
    (candidate_len, total_live, total_cold)
}

fn select_eviction_batch(
    scans: &[StripeScan],
    protect_cold: bool,
    remaining_cap: Option<usize>,
    max_victims: usize,
    selected_idxs: &mut [usize; EVICT_CANDIDATE_BATCH],
) -> usize {
    if scans.is_empty() || max_victims == 0 {
        return 0;
    }
    let mut primary = [(false, 0u8, 0u64, 0usize); READ_CACHE_STRIPES];
    let mut secondary = [(false, 0u8, 0u64, 0usize); READ_CACHE_STRIPES];
    let mut eligible_len = 0usize;
    let mut has_secondary_candidates = false;
    for (slot, scan) in scans.iter().enumerate() {
        let warm_fits = scan.has_warm && remaining_cap.is_none_or(|cap| scan.warm_charge <= cap);
        let cold_fits = scan.has_cold && remaining_cap.is_none_or(|cap| scan.cold_charge <= cap);
        if !warm_fits && !cold_fits {
            continue;
        }
        primary[eligible_len] = if protect_cold {
            if cold_fits {
                has_secondary_candidates = true;
            }
            (!warm_fits, scan.warm_freq, scan.warm_seq, slot)
        } else {
            if warm_fits {
                has_secondary_candidates = true;
            }
            (!cold_fits, scan.cold_freq, scan.cold_seq, slot)
        };
        secondary[eligible_len] = if protect_cold {
            (!cold_fits, scan.cold_freq, scan.cold_seq, slot)
        } else {
            (!warm_fits, scan.warm_freq, scan.warm_seq, slot)
        };
        eligible_len += 1;
    }
    let batch_len = eligible_len.min(EVICT_CANDIDATE_BATCH).min(max_victims);
    if batch_len == 0 {
        return 0;
    }
    if batch_len == 1 {
        if let Some((_, _, _, scan_slot)) = primary[..eligible_len].iter().copied().min() {
            selected_idxs[0] = scans[scan_slot].idx;
        }
        return 1;
    }

    primary[..eligible_len].sort_unstable();
    let mut chosen = [false; READ_CACHE_STRIPES];
    let mut out_len = 0usize;
    let mut secondary_covered = 0usize;
    let primary_quota = if has_secondary_candidates {
        batch_len.div_ceil(2)
    } else {
        batch_len
    };
    let secondary_target = batch_len - primary_quota;
    for &(_, _, _, scan_slot) in primary[..eligible_len].iter().take(primary_quota) {
        let scan = scans[scan_slot];
        let covers_secondary = if protect_cold {
            scan.has_cold && remaining_cap.is_none_or(|cap| scan.cold_charge <= cap)
        } else {
            scan.has_warm && remaining_cap.is_none_or(|cap| scan.warm_charge <= cap)
        };
        if covers_secondary {
            secondary_covered += 1;
        }
        selected_idxs[out_len] = scan.idx;
        chosen[scan_slot] = true;
        out_len += 1;
    }
    if has_secondary_candidates && secondary_covered < secondary_target && out_len < batch_len {
        secondary[..eligible_len].sort_unstable();
        for &(missing_secondary, _, _, scan_slot) in &secondary[..eligible_len] {
            if secondary_covered >= secondary_target || out_len >= batch_len || missing_secondary {
                break;
            }
            if !chosen[scan_slot] {
                selected_idxs[out_len] = scans[scan_slot].idx;
                chosen[scan_slot] = true;
                secondary_covered += 1;
                out_len += 1;
            }
        }
    }
    if out_len < batch_len {
        for &(_, _, _, scan_slot) in &primary[..eligible_len] {
            if out_len >= batch_len {
                break;
            }
            if !chosen[scan_slot] {
                selected_idxs[out_len] = scans[scan_slot].idx;
                chosen[scan_slot] = true;
                out_len += 1;
            }
        }
    }
    out_len
}

#[allow(clippy::too_many_arguments)]
fn run_stripe_eviction_pass<K: Eq + Hash + Clone + CacheScope + CacheKeyCharge, V>(
    stripes: &[StripeSlot<K, V>; READ_CACHE_STRIPES],
    access_clock: &AtomicU64,
    track_tenant: bool,
    policy: Option<(&AdaptivePoolPolicy, CacheClass)>,
    target_bytes: usize,
    hard_cap: Option<usize>,
    victim_limit: usize,
    stripe_idxs: &[usize],
    regime_protect_cold: bool,
    preferred_only: bool,
    freed: &mut usize,
    removed: &mut usize,
    evicted: &mut Vec<CacheEntry<K, V>>,
) -> (isize, isize) {
    let mut active = [true; READ_CACHE_STRIPES];
    let mut active_count = stripe_idxs.len();
    let mut live_delta = 0isize;
    let mut cold_delta = 0isize;
    let prefer_warm_tail = regime_protect_cold && preferred_only;
    while *freed < target_bytes && *removed < victim_limit && active_count > 0 {
        let mut progressed = false;
        for (slot, &idx) in stripe_idxs.iter().enumerate() {
            if !active[slot] {
                continue;
            }
            let remaining_target = target_bytes.saturating_sub(*freed);
            let remaining_victims = victim_limit.saturating_sub(*removed);
            let per_stripe_target = remaining_target.div_ceil(active_count).max(1);
            let per_stripe_max = remaining_victims
                .div_ceil(active_count)
                .clamp(1, MAX_VICTIMS_PER_LOCK_PASS)
                .min(remaining_victims);

            let mut stop_stripe = false;
            let mut stripe_freed = 0usize;
            let mut stripe_removed = 0usize;
            let mut batch_evicted: [Option<CacheEntry<K, V>>; MAX_VICTIMS_PER_LOCK_PASS] =
                [const { None }; MAX_VICTIMS_PER_LOCK_PASS];
            let (before_len, before_cold, after_len, after_cold) = {
                let mut stripe = stripes[idx].write();
                let before_len = stripe.entries.len();
                let before_cold = stripe.entries.cold_len();
                while stripe_removed < per_stripe_max
                    && stripe_freed < per_stripe_target
                    && freed.saturating_add(stripe_freed) < target_bytes
                    && *removed + stripe_removed < victim_limit
                {
                    if stripe.entries.is_empty() {
                        stop_stripe = true;
                        break;
                    }
                    let stripe_has_preferred = if regime_protect_cold {
                        stripe.entries.has_warm()
                    } else {
                        stripe.entries.has_cold()
                    };
                    if preferred_only && !stripe_has_preferred {
                        stop_stripe = true;
                        break;
                    }
                    let remaining_cap =
                        hard_cap.map(|cap| cap.saturating_sub(freed.saturating_add(stripe_freed)));
                    if remaining_cap == Some(0) {
                        stop_stripe = true;
                        break;
                    }
                    let popped = stripe
                        .evict_oldest_bounded(
                            track_tenant,
                            access_clock,
                            remaining_cap,
                            prefer_warm_tail,
                        )
                        .or_else(|| {
                            (!preferred_only
                                && remaining_cap.is_some()
                                && stripe.entries.has_cold()
                                && stripe.entries.has_warm())
                            .then(|| {
                                stripe.evict_oldest_bounded(
                                    track_tenant,
                                    access_clock,
                                    remaining_cap,
                                    true,
                                )
                            })
                            .flatten()
                        });
                    let Some(entry) = popped else {
                        stop_stripe = true;
                        break;
                    };
                    if let Some((policy, class)) = policy {
                        policy.sub_resident_bytes(class, entry.charge);
                    }
                    stripe_freed = stripe_freed.saturating_add(entry.charge);
                    batch_evicted[stripe_removed] = Some(entry);
                    stripe_removed += 1;
                }
                (
                    before_len,
                    before_cold,
                    stripe.entries.len(),
                    stripe.entries.cold_len(),
                )
            };
            live_delta += after_len as isize - before_len as isize;
            cold_delta += after_cold as isize - before_cold as isize;
            if stripe_removed > 0 {
                progressed = true;
                *removed += stripe_removed;
                *freed = freed.saturating_add(stripe_freed);
                evicted.extend(batch_evicted.into_iter().take(stripe_removed).flatten());
            }
            if stop_stripe {
                active[slot] = false;
                active_count -= 1;
            }
            if *freed >= target_bytes || *removed >= victim_limit {
                break;
            }
        }
        if !progressed {
            break;
        }
    }
    (live_delta, cold_delta)
}

#[allow(clippy::too_many_arguments)]
fn evict_across_stripes_from_parts<K: Eq + Hash + Clone + CacheScope + CacheKeyCharge, V>(
    stripes: &[StripeSlot<K, V>; READ_CACHE_STRIPES],
    total_entries: &AtomicUsize,
    total_bytes: &AtomicUsize,
    access_clock: &AtomicU64,
    track_tenant: bool,
    byte_pool: Option<&SharedSnapshotBytePool>,
    pool_tier: PoolEvictionTier,
    policy: Option<(&AdaptivePoolPolicy, CacheClass)>,
    target_bytes: usize,
    hard_cap: Option<usize>,
    max_victims: usize,
    evicted: &mut Vec<CacheEntry<K, V>>,
) -> usize {
    evict_across_stripes_from_parts_inner(
        stripes,
        total_entries,
        total_bytes,
        access_clock,
        track_tenant,
        byte_pool,
        pool_tier,
        policy,
        target_bytes,
        hard_cap,
        max_victims,
        evicted,
        #[cfg(test)]
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn evict_across_stripes_from_parts_inner<K: Eq + Hash + Clone + CacheScope + CacheKeyCharge, V>(
    stripes: &[StripeSlot<K, V>; READ_CACHE_STRIPES],
    total_entries: &AtomicUsize,
    total_bytes: &AtomicUsize,
    access_clock: &AtomicU64,
    track_tenant: bool,
    byte_pool: Option<&SharedSnapshotBytePool>,
    pool_tier: PoolEvictionTier,
    policy: Option<(&AdaptivePoolPolicy, CacheClass)>,
    target_bytes: usize,
    hard_cap: Option<usize>,
    max_victims: usize,
    evicted: &mut Vec<CacheEntry<K, V>>,
    #[cfg(test)] before_pass: Option<&dyn Fn()>,
) -> usize {
    if target_bytes == 0 || max_victims == 0 {
        return 0;
    }
    let mut scans = [StripeScan {
        has_cold: false,
        cold_freq: 0,
        cold_seq: 0,
        cold_charge: usize::MAX,
        has_warm: false,
        warm_freq: u8::MAX,
        warm_seq: u64::MAX,
        warm_charge: usize::MAX,
        idx: 0,
    }; READ_CACHE_STRIPES];

    let (candidate_len, mut total_live, mut total_cold) =
        scan_stripes_for_eviction(stripes, &mut scans);
    if candidate_len == 0 {
        return 0;
    }

    let (initial_protect_cold, _) = probation_status(total_live, total_cold);
    let mut selected_idxs = [0usize; EVICT_CANDIDATE_BATCH];
    let batch_len = select_eviction_batch(
        &scans[..candidate_len],
        initial_protect_cold,
        hard_cap,
        max_victims,
        &mut selected_idxs,
    );
    #[cfg(test)]
    if let Some(hook) = before_pass {
        hook();
    }

    let mut freed = 0usize;
    let mut removed = 0usize;
    while freed < target_bytes && removed < max_victims {
        let (protect_cold, regime_step) = probation_status(total_live, total_cold);
        let regime_victim_limit = removed + (max_victims - removed).min(regime_step);

        let removed_before = removed;
        let (live_delta, cold_delta) = run_stripe_eviction_pass(
            stripes,
            access_clock,
            track_tenant,
            policy,
            target_bytes,
            hard_cap,
            regime_victim_limit,
            &selected_idxs[..batch_len],
            protect_cold,
            true,
            &mut freed,
            &mut removed,
            evicted,
        );
        total_live = total_live.saturating_add_signed(live_delta);
        total_cold = total_cold.saturating_add_signed(cold_delta);
        if removed > removed_before {
            continue;
        }
        if removed > 0 {
            break;
        }

        // Uncapped zero-progress (e.g. concurrent readers promoted all selected cold entries while
        // `evict_lock` was held) falls back strictly within `selected_idxs` so single-call work
        // never escapes the `EVICT_CANDIDATE_BATCH` stripe bound. Only capped calls search all
        // remaining candidate stripes for a victim within `hard_cap`.
        if hard_cap.is_none() {
            run_stripe_eviction_pass(
                stripes,
                access_clock,
                track_tenant,
                policy,
                target_bytes,
                None,
                max_victims,
                &selected_idxs[..batch_len],
                false,
                false,
                &mut freed,
                &mut removed,
                evicted,
            );
            break;
        }

        let mut all_idxs = [0usize; READ_CACHE_STRIPES];
        for (slot, scan) in scans[..candidate_len].iter().enumerate() {
            all_idxs[slot] = scan.idx;
        }
        if candidate_len > batch_len {
            run_stripe_eviction_pass(
                stripes,
                access_clock,
                track_tenant,
                policy,
                target_bytes,
                hard_cap,
                regime_victim_limit,
                &all_idxs[..candidate_len],
                protect_cold,
                true,
                &mut freed,
                &mut removed,
                evicted,
            );
            if removed > 0 {
                break;
            }
        }
        run_stripe_eviction_pass(
            stripes,
            access_clock,
            track_tenant,
            policy,
            target_bytes,
            hard_cap,
            max_victims,
            &all_idxs[..candidate_len],
            false,
            false,
            &mut freed,
            &mut removed,
            evicted,
        );
        break;
    }

    if removed > 0 {
        total_entries.fetch_sub(removed, Release);
        total_bytes.fetch_sub(freed, Release);
        if let Some(pool) = byte_pool {
            pool.release(pool_tier, freed);
        }
    }
    freed
}

impl<K: Eq + Hash + Clone + CacheScope + CacheKeyCharge, V> CacheStripe<K, V> {
    fn add_charge(&mut self, tenant: &str, charge: usize) {
        self.bytes += charge;
        *self.tenant_bytes.entry(tenant.to_owned()).or_default() += charge;
        *self.tenant_counts.entry(tenant.to_owned()).or_default() += 1;
    }

    fn adjust_charge(&mut self, tenant: &str, old_charge: usize, new_charge: usize) {
        if new_charge > old_charge {
            let delta = new_charge - old_charge;
            self.bytes += delta;
            *self.tenant_bytes.entry(tenant.to_owned()).or_default() += delta;
        } else if old_charge > new_charge {
            let shrink = old_charge - new_charge;
            self.bytes -= shrink;
            if let Some(used) = self.tenant_bytes.get_mut(tenant) {
                *used -= shrink;
                if *used == 0 {
                    self.tenant_bytes.remove(tenant);
                }
            }
        }
    }

    fn release_charge(&mut self, tenant: &str, charge: usize) {
        self.bytes -= charge;
        if let Some(used) = self.tenant_bytes.get_mut(tenant) {
            *used -= charge;
            if *used == 0 {
                self.tenant_bytes.remove(tenant);
            }
        }
        if let Some(count) = self.tenant_counts.get_mut(tenant) {
            *count -= 1;
            if *count == 0 {
                self.tenant_counts.remove(tenant);
                self.tenant_order.remove(tenant);
            }
        }
    }

    fn rebuild_tenant_order(&mut self) {
        self.tenant_order.clear();
        let mut items: Vec<(u64, Arc<K>)> = self
            .entries
            .iter()
            .map(|(k, entry)| (entry.access_seq, Arc::clone(k)))
            .collect();
        items.sort_by_key(|(seq, _)| *seq);
        for (seq, key) in items {
            self.tenant_order
                .entry(key.tenant().to_owned())
                .or_default()
                .push_back((seq, key));
        }
    }

    fn record_tenant_access(&mut self, tenant: &str, key: &Arc<K>, seq: u64) {
        let live_count = self.tenant_counts.get(tenant).copied().unwrap_or(0);
        let queue = if let Some(existing) = self.tenant_order.get_mut(tenant) {
            existing
        } else {
            self.tenant_order.entry(tenant.to_owned()).or_default()
        };
        queue.push_back((seq, Arc::clone(key)));
        if queue.len() > 2 * live_count.max(1) && queue.len() > 32 {
            let entries = &self.entries;
            queue.retain(|(entry_seq, entry_key)| {
                let hash = cache_key_hash(entry_key.as_ref());
                entries
                    .peek_hashed(hash, entry_key.as_ref())
                    .is_some_and(|entry| entry.access_seq == *entry_seq)
            });
        }
    }

    fn peek_oldest_for_tenant_read(&self, tenant: &str) -> Option<Result<(u8, u64), ()>> {
        let queue = self.tenant_order.get(tenant)?;
        let (seq, key) = queue.front()?;
        let hash = cache_key_hash(key.as_ref());
        let Some((freq, _)) = self
            .entries
            .peek_hashed_with_freq(hash, key.as_ref())
            .filter(|(_, entry)| entry.access_seq == *seq)
        else {
            return Some(Err(()));
        };
        if freq == 0 {
            return Some(Ok((freq, *seq)));
        }
        let mut best = (freq, *seq);
        for (q_seq, q_key) in queue.iter().skip(1) {
            let q_hash = cache_key_hash(q_key.as_ref());
            if let Some((q_freq, _)) = self
                .entries
                .peek_hashed_with_freq(q_hash, q_key.as_ref())
                .filter(|(_, entry)| entry.access_seq == *q_seq)
                && (q_freq, *q_seq) < best
            {
                best = (q_freq, *q_seq);
                if q_freq == 0 {
                    break;
                }
            }
        }
        Some(Ok(best))
    }

    fn peek_oldest_for_tenant(&mut self, tenant: &str) -> Option<(u8, u64)> {
        let queue = self.tenant_order.get_mut(tenant)?;
        while let Some((seq, key)) = queue.front() {
            let hash = cache_key_hash(key.as_ref());
            if let Some((freq, _)) = self
                .entries
                .peek_hashed_with_freq(hash, key.as_ref())
                .filter(|(_, entry)| entry.access_seq == *seq)
            {
                if freq == 0 {
                    return Some((freq, *seq));
                }
                let mut best = (freq, *seq);
                for (q_seq, q_key) in queue.iter().skip(1) {
                    let q_hash = cache_key_hash(q_key.as_ref());
                    if let Some((q_freq, _)) = self
                        .entries
                        .peek_hashed_with_freq(q_hash, q_key.as_ref())
                        .filter(|(_, entry)| entry.access_seq == *q_seq)
                        && (q_freq, *q_seq) < best
                    {
                        best = (q_freq, *q_seq);
                        if q_freq == 0 {
                            break;
                        }
                    }
                }
                return Some(best);
            }
            queue.pop_front();
        }
        None
    }

    fn evict_oldest_bounded(
        &mut self,
        track_tenant: bool,
        access_clock: &AtomicU64,
        max_charge: Option<usize>,
        prefer_warm_tail: bool,
    ) -> Option<CacheEntry<K, V>> {
        let mut touched_tenants: Vec<String> = Vec::new();
        let tenant_order = &mut self.tenant_order;
        let mut on_second_chance = |entry_key: &Arc<K>| {
            let seq = access_clock.fetch_add(1, Relaxed);
            if track_tenant {
                let tenant = entry_key.tenant();
                let queue = if let Some(existing) = tenant_order.get_mut(tenant) {
                    existing
                } else {
                    tenant_order.entry(tenant.to_owned()).or_default()
                };
                queue.push_back((seq, Arc::clone(entry_key)));
                if !touched_tenants.iter().any(|t| t == tenant) {
                    touched_tenants.push(tenant.to_owned());
                }
            }
            seq
        };
        let popped = if prefer_warm_tail {
            self.entries
                .pop_warm_lru_with_clock_bounded(max_charge, &mut on_second_chance)
        } else {
            self.entries
                .pop_lru_with_clock_bounded(max_charge, &mut on_second_chance)
        };
        for tenant in touched_tenants {
            let live_count = self.tenant_counts.get(&tenant).copied().unwrap_or(0);
            if let Some(queue) = self.tenant_order.get_mut(&tenant)
                && queue.len() > 2 * live_count.max(1)
                && queue.len() > 32
            {
                let entries = &self.entries;
                queue.retain(|(entry_seq, entry_key)| {
                    let hash = cache_key_hash(entry_key.as_ref());
                    entries
                        .peek_hashed(hash, entry_key.as_ref())
                        .is_some_and(|entry| entry.access_seq == *entry_seq)
                });
            }
        }
        let (key, entry) = popped?;
        self.release_charge(key.tenant(), entry.charge);
        self.key_bytes = self.key_bytes.saturating_sub(entry.key_charge);
        Some(entry)
    }

    fn evict_oldest_for_tenant(
        &mut self,
        tenant: &str,
        access_clock: &AtomicU64,
    ) -> Option<CacheEntry<K, V>> {
        loop {
            let (seq, key) = {
                let queue = self.tenant_order.get_mut(tenant)?;
                queue.pop_front()?
            };
            let hash = cache_key_hash(key.as_ref());
            let Some((freq, entry_seq)) = self
                .entries
                .peek_hashed_with_freq(hash, key.as_ref())
                .map(|(freq, entry)| (freq, entry.access_seq))
            else {
                continue;
            };
            if entry_seq != seq {
                continue;
            }
            if freq > 0 {
                let new_seq = access_clock.fetch_add(1, Relaxed);
                self.entries
                    .second_chance_hashed(hash, key.as_ref(), new_seq);
                if let Some(queue) = self.tenant_order.get_mut(tenant) {
                    queue.push_back((new_seq, key));
                }
                continue;
            }
            return self.remove_key(key.as_ref());
        }
    }

    fn remove_key(&mut self, key: &K) -> Option<CacheEntry<K, V>> {
        let hash = cache_key_hash(key);
        let entry = self.entries.pop_hashed(hash, key)?;
        self.release_charge(key.tenant(), entry.charge);
        self.key_bytes = self.key_bytes.saturating_sub(entry.key_charge);
        Some(entry)
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_prepared(
        &mut self,
        hash: u64,
        key: K,
        value: Arc<V>,
        charge: usize,
        seq: u64,
        track_tenant: bool,
        live_bytes: &Arc<AtomicUsize>,
        existing_guard: Option<&Arc<LiveAllocationGuard>>,
    ) -> (TrackedArc<V>, Option<CacheEntry<K, V>>) {
        debug_assert!(self.entries.peek_hashed(hash, &key).is_none());
        let tenant = key.tenant().to_owned();
        let key_charge = size_of::<K>().saturating_add(key.heap_bytes());
        let key_arc = Arc::new(key);
        self.add_charge(&tenant, charge);
        self.key_bytes = self.key_bytes.saturating_add(key_charge);
        let guard = match existing_guard {
            Some(guard) => {
                // Always transfer (even when `charge == 0`) so the prior charge is
                // released from the source cache rather than orphaned on it.
                guard.transfer_to(live_bytes, charge);
                Some(Arc::clone(guard))
            }
            None => (charge > 0).then(|| LiveAllocationGuard::new(live_bytes, charge)),
        };
        let tracked = TrackedArc { value, guard };
        let replaced = self.entries.put_hashed(
            hash,
            CacheEntry {
                key: Arc::clone(&key_arc),
                value: tracked.clone(),
                charge,
                key_charge,
                access_seq: seq,
            },
        );
        if let Some(old) = &replaced {
            self.key_bytes = self.key_bytes.saturating_sub(old.key_charge);
        }
        if track_tenant {
            self.record_tenant_access(&tenant, &key_arc, seq);
        }
        (tracked, replaced)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    fn keys_in_stripe(stripe: usize, count: usize, start_from: usize) -> Vec<usize> {
        (start_from..)
            .filter(|k| cache_stripe_index(k) == stripe)
            .take(count)
            .collect()
    }

    #[test]
    fn remember_if_reusing_guard_with_zero_charge_releases_source_live_bytes() {
        #[derive(Clone, Eq, PartialEq, Hash)]
        struct ScopeKey(IndexId);
        impl CacheScope for ScopeKey {
            fn tenant(&self) -> &str {
                &self.0.tenant
            }

            fn index_id(&self) -> &IndexId {
                &self.0
            }
        }
        impl CacheKeyCharge for ScopeKey {
            fn heap_bytes(&self) -> usize {
                self.0
                    .tenant
                    .capacity()
                    .saturating_add(self.0.index.capacity())
            }
        }

        let source = ReadCache::<ScopeKey, usize>::with_capacity(1024, 16);
        let dest = ReadCache::<ScopeKey, usize>::with_capacity(1024, 16);
        let src_key = ScopeKey(IndexId {
            tenant: "t-transfer".into(),
            index: "idx-src".into(),
        });
        let dst_key = ScopeKey(IndexId {
            tenant: "t-transfer".into(),
            index: "idx-dst".into(),
        });

        let src_handle = source.remember_if(src_key.clone(), 7, 128, || true);
        assert_eq!(source.bytes(), 128);
        assert_eq!(source.live_bytes(), 128);
        let existing_guard = src_handle.guard().expect("source guard must exist");

        let dst_handle =
            dest.remember_if_reusing_guard(dst_key, 9, 0, || true, Some(&existing_guard));
        assert!(dst_handle.shares_guard(&existing_guard));
        assert_eq!(
            source.live_bytes(),
            0,
            "zero-charge transfer must release prior charge from source live_bytes"
        );
        assert_eq!(dest.live_bytes(), 0);
        assert_eq!(dest.pinned_bytes(), 0);

        assert!(
            source
                .invalidate_key_if_entry(&src_key, |entry| { entry.shares_guard(&existing_guard) })
        );
        assert_eq!(source.bytes(), 0);
        drop(src_handle);
        drop(dst_handle);
        drop(existing_guard);
        assert_eq!(source.live_bytes(), 0);
        assert_eq!(dest.live_bytes(), 0);
    }

    #[test]
    fn batched_stripe_eviction_orders_coldest_and_evicts_round_robin_up_to_target() {
        let pool = SharedSnapshotBytePool::new(10_000);

        struct DropCounter(Arc<AtomicUsize>);
        impl Drop for DropCounter {
            fn drop(&mut self) {
                self.0.fetch_add(1, SeqCst);
            }
        }
        let mut cache = ReadCache::<usize, DropCounter>::with_capacity(10_000, 64);
        cache.attach_byte_pool(Arc::clone(&pool), PoolEvictionTier::Bulk);
        let dropped = Arc::new(AtomicUsize::new(0));

        // Populate 3 distinct stripes with 2 entries each (100 bytes per entry).
        let s0 = keys_in_stripe(0, 2, 0);
        let s1 = keys_in_stripe(1, 2, 0);
        let s2 = keys_in_stripe(2, 2, 0);
        cache.remember(s0[0], DropCounter(Arc::clone(&dropped)), 100);
        cache.remember(s0[1], DropCounter(Arc::clone(&dropped)), 100);
        cache.remember(s1[0], DropCounter(Arc::clone(&dropped)), 100);
        cache.remember(s1[1], DropCounter(Arc::clone(&dropped)), 100);
        cache.remember(s2[0], DropCounter(Arc::clone(&dropped)), 100);
        cache.remember(s2[1], DropCounter(Arc::clone(&dropped)), 100);

        // Warm stripe 1 completely so it has !has_cold = true (evicted last).
        assert!(cache.get(&s1[0]).is_some());
        assert!(cache.get(&s1[1]).is_some());

        // Target 250 bytes: should take 1 from stripe 0 (oldest cold), 1 from stripe 2 (next cold),
        // then wrap around to take the 2nd entry from stripe 0 (300 >= 250), leaving stripe 1 intact.
        let mut evicted = Vec::new();
        let freed = {
            let _evict = cache.evict_lock.acquire();
            evict_up_to_target_across_stripes_from_parts(
                &cache.stripes,
                &cache.total_entries,
                &cache.total_bytes,
                &cache.access_clock,
                false,
                cache.byte_pool.as_deref(),
                PoolEvictionTier::Bulk,
                None,
                250,
                None,
                &mut evicted,
            )
        };
        assert_eq!(freed, 300);
        assert_eq!(evicted.len(), 3);
        assert_eq!(
            dropped.load(SeqCst),
            0,
            "destructors must run after lock release"
        );
        drop(evicted);
        assert_eq!(dropped.load(SeqCst), 3);

        assert_eq!(cache.len(), 3);
        assert_eq!(cache.bytes(), 300);
        assert_eq!(pool.used_bytes(), 300);
        assert!(cache.peek(&s1[0]));
        assert!(cache.peek(&s1[1]));
        assert!(cache.peek(&s2[1]));
    }

    #[test]
    fn batched_stripe_eviction_caps_candidate_batch_at_eight_stripes() {
        let mut cache = ReadCache::<usize, usize>::with_capacity(10_000, 64);
        cache.set_per_tenant_budget(Some(10_000));
        for stripe in 0..10 {
            let key = keys_in_stripe(stripe, 1, 0)[0];
            cache.remember(key, stripe, 100);
        }
        let mut evicted = Vec::new();
        let freed = {
            let _evict = cache.evict_lock.acquire();
            evict_up_to_target_across_stripes_from_parts(
                &cache.stripes,
                &cache.total_entries,
                &cache.total_bytes,
                &cache.access_clock,
                true,
                None,
                PoolEvictionTier::Bulk,
                None,
                1_000,
                None,
                &mut evicted,
            )
        };
        assert_eq!(freed, 800);
        assert_eq!(evicted.len(), 8);
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.bytes(), 200);
        assert_eq!(cache.tenant_bytes(TEST_SCOPE_INDEX.tenant.as_str()), 200);
    }

    #[test]
    fn byte_pool_trim_ring_retries_transient_busy_without_spilling_to_metadata() {
        let pool = SharedSnapshotBytePool::new(100);
        assert!(pool.try_reserve(PoolEvictionTier::Bulk, 90));

        let bulk_calls = Arc::new(AtomicUsize::new(0));
        let meta_calls = Arc::new(AtomicUsize::new(0));
        let seen_targets = Arc::new(ParkingMutex::new(Vec::new()));

        let bulk_calls_c = Arc::clone(&bulk_calls);
        let seen_targets_c = Arc::clone(&seen_targets);
        let pool_c = Arc::clone(&pool);
        pool.register_trimmer(
            PoolEvictionTier::Bulk,
            Box::new(move |target_bytes, _, _| {
                seen_targets_c.lock().push(target_bytes);
                let call = bulk_calls_c.fetch_add(1, SeqCst);
                if call < 3 {
                    TrimOutcome::Busy
                } else {
                    pool_c.release(PoolEvictionTier::Bulk, 40);
                    TrimOutcome::Freed(40)
                }
            }),
        );

        let meta_calls_c = Arc::clone(&meta_calls);
        let pool_m = Arc::clone(&pool);
        pool.register_trimmer(
            PoolEvictionTier::Metadata,
            Box::new(move |_, _, _| {
                meta_calls_c.fetch_add(1, SeqCst);
                pool_m.release(PoolEvictionTier::Metadata, 50);
                TrimOutcome::Freed(50)
            }),
        );

        assert!(pool.evict_to_make_room(50, PoolEvictionTier::Bulk));
        assert_eq!(bulk_calls.load(SeqCst), 4);
        assert_eq!(meta_calls.load(SeqCst), 0);
        assert_eq!(*seen_targets.lock(), vec![40, 40, 40, 40]);

        // Persistent Busy past MAX_BUSY_RETRIES (4 retries = 5 total passes) spills to Metadata.
        let pool2 = SharedSnapshotBytePool::new(100);
        assert!(pool2.try_reserve(PoolEvictionTier::Bulk, 90));
        let bulk2 = Arc::new(AtomicUsize::new(0));
        let meta2 = Arc::new(AtomicUsize::new(0));
        let bulk2_c = Arc::clone(&bulk2);
        pool2.register_trimmer(
            PoolEvictionTier::Bulk,
            Box::new(move |_, _, _| {
                bulk2_c.fetch_add(1, SeqCst);
                TrimOutcome::Busy
            }),
        );
        let meta2_c = Arc::clone(&meta2);
        let pool2_m = Arc::clone(&pool2);
        pool2.register_trimmer(
            PoolEvictionTier::Metadata,
            Box::new(move |_, _, _| {
                meta2_c.fetch_add(1, SeqCst);
                pool2_m.release(PoolEvictionTier::Metadata, 40);
                TrimOutcome::Freed(40)
            }),
        );
        assert!(pool2.evict_to_make_room(50, PoolEvictionTier::Bulk));
        assert_eq!(bulk2.load(SeqCst), 5);
        assert_eq!(meta2.load(SeqCst), 1);
    }

    #[test]
    fn read_cache_trimmer_reports_empty_busy_and_freed_outcomes() {
        let pool = SharedSnapshotBytePool::new(200);
        let mut cache = ReadCache::<usize, usize>::with_capacity(200, 16);
        cache.attach_byte_pool(Arc::clone(&pool), PoolEvictionTier::Bulk);
        let mut deferred = DeferredDrops::new();

        // Empty cache returns TrimOutcome::Empty.
        assert_eq!(
            pool.bulk_trimmers.read()[0](100, None, &mut deferred),
            TrimOutcome::Empty
        );
        assert!(deferred.is_empty());

        let k1 = keys_in_stripe(0, 1, 0)[0];
        let k2 = keys_in_stripe(1, 1, 0)[0];
        cache.remember(k1, 1, 100);
        cache.remember(k2, 2, 100);

        // Held evict_lock returns TrimOutcome::Busy.
        let guard = cache.evict_lock.acquire();
        assert_eq!(
            pool.bulk_trimmers.read()[0](100, None, &mut deferred),
            TrimOutcome::Busy
        );
        assert!(deferred.is_empty());
        drop(guard);

        // Unlocked cache trims up to target_bytes, queues deferred drops, and returns TrimOutcome::Freed.
        assert_eq!(
            pool.bulk_trimmers.read()[0](100, None, &mut deferred),
            TrimOutcome::Freed(100)
        );
        assert_eq!(deferred.len(), 1);
        drop(deferred);
        assert_eq!(cache.bytes(), 100);
        assert_eq!(pool.used_bytes(), 100);
    }

    #[test]
    fn byte_pool_evicts_rerank_before_bulk_before_metadata() {
        let pool = SharedSnapshotBytePool::new(120);
        assert!(pool.try_reserve(PoolEvictionTier::Rerank, 50));
        assert!(pool.try_reserve(PoolEvictionTier::Bulk, 30));
        assert!(pool.try_reserve(PoolEvictionTier::Metadata, 40));

        let order = Arc::new(ParkingMutex::new(Vec::new()));
        let rerank_remaining = Arc::new(AtomicUsize::new(50));
        let bulk_remaining = Arc::new(AtomicUsize::new(30));
        let meta_remaining = Arc::new(AtomicUsize::new(40));

        for (tier, name, rem_ref) in [
            (PoolEvictionTier::Rerank, "rerank", &rerank_remaining),
            (PoolEvictionTier::Bulk, "bulk", &bulk_remaining),
            (PoolEvictionTier::Metadata, "metadata", &meta_remaining),
        ] {
            let order_c = Arc::clone(&order);
            let rem_c = Arc::clone(rem_ref);
            let pool_c = Arc::clone(&pool);
            pool.register_trimmer(
                tier,
                Box::new(move |_, hard_cap, _| {
                    let cur = rem_c.load(SeqCst);
                    if cur == 0 || hard_cap.is_some_and(|cap| cur > cap) {
                        return TrimOutcome::Empty;
                    }
                    rem_c.store(0, SeqCst);
                    order_c.lock().push(name);
                    pool_c.release(tier, cur);
                    TrimOutcome::Freed(cur)
                }),
            );
        }

        // Requesting 30 bytes from Bulk (surplus=20): 50-byte Rerank block cannot trim below 30 floor,
        // so Bulk trims first, keeping the 50-byte Rerank working set intact above the 30-byte floor.
        assert!(pool.evict_to_make_room(30, PoolEvictionTier::Bulk));
        assert_eq!(*order.lock(), vec!["bulk"]);
        assert_eq!(rerank_remaining.load(SeqCst), 50);
        assert_eq!(bulk_remaining.load(SeqCst), 0);
        assert_eq!(meta_remaining.load(SeqCst), 40);

        // Requesting 110 bytes trims Rerank and Metadata as last resort when Bulk is empty.
        assert!(pool.evict_to_make_room(110, PoolEvictionTier::Bulk));
        assert_eq!(*order.lock(), vec!["bulk", "rerank", "metadata"]);
        assert_eq!(rerank_remaining.load(SeqCst), 0);
        assert_eq!(meta_remaining.load(SeqCst), 0);
    }

    #[test]
    fn real_read_cache_surplus_guard_never_evicts_rerank_below_floor_when_bulk_available() {
        let pool = SharedSnapshotBytePool::new(120);
        let mut rerank = ReadCache::<usize, usize>::with_capacity(120, 16);
        rerank.attach_byte_pool(Arc::clone(&pool), PoolEvictionTier::Rerank);
        let mut bulk = ReadCache::<usize, usize>::with_capacity(120, 16);
        bulk.attach_byte_pool(Arc::clone(&pool), PoolEvictionTier::Bulk);

        // Insert a single 40-byte Rerank entry (`floor = 30`, `surplus = 10 < 40`) and 80 bytes Bulk.
        let r_key = keys_in_stripe(0, 1, 0)[0];
        let b_keys = keys_in_stripe(1, 2, 0);
        rerank.remember(r_key, 1, 40);
        bulk.remember(b_keys[0], 10, 40);
        bulk.remember(b_keys[1], 11, 40);
        assert_eq!(rerank.bytes(), 40);
        assert_eq!(bulk.bytes(), 80);

        // A 30-byte Bulk allocation must leave the 40-byte Rerank entry untouched and trim Bulk instead.
        let b3 = keys_in_stripe(2, 1, 0)[0];
        bulk.remember(b3, 12, 30);
        assert_eq!(rerank.bytes(), 40);
        assert!(rerank.peek(&r_key));
        assert!(pool.used_bytes() <= 120);

        // Drain Bulk completely; a 100-byte Bulk allocation still succeeds via last-resort Rerank eviction.
        bulk.trim_to_locked(0);
        assert_eq!(bulk.bytes(), 0);
        let b4 = keys_in_stripe(3, 1, 0)[0];
        bulk.remember(b4, 13, 100);
        assert_eq!(rerank.bytes(), 0);
        assert_eq!(bulk.bytes(), 100);
        assert!(bulk.peek(&b4));
    }

    #[test]
    fn clock_two_warm_entries_exact_victim_cap_preserves_large_tail_while_trimming_bulk() {
        let pool = SharedSnapshotBytePool::new(100);
        let mut rerank = ReadCache::<usize, usize>::with_capacity(100, 16);
        rerank.attach_byte_pool(Arc::clone(&pool), PoolEvictionTier::Rerank);
        let mut bulk = ReadCache::<usize, usize>::with_capacity(100, 16);
        bulk.attach_byte_pool(Arc::clone(&pool), PoolEvictionTier::Bulk);

        // Two warm entries in the same stripe: tail has charge=35, neighbor has charge=10.
        // Total rerank = 45, floor = 25 -> surplus = 20 (< tail charge 35).
        let r_keys = keys_in_stripe(0, 2, 0);
        let b_keys = keys_in_stripe(1, 2, 0);
        rerank.remember(r_keys[0], 1, 35);
        rerank.remember(r_keys[1], 2, 10);
        assert!(rerank.get(&r_keys[0]).is_some());
        assert!(rerank.get(&r_keys[1]).is_some());
        bulk.remember(b_keys[0], 10, 55);

        // Triggering a 45-byte Bulk insert must NOT evict the 35-byte tail (`surplus = 20 < 35`)
        // even though its neighbor has charge=10; Bulk trims instead.
        bulk.remember(b_keys[1], 11, 45);
        assert_eq!(rerank.bytes(), 45);
        assert!(rerank.peek(&r_keys[0]));
        assert!(rerank.peek(&r_keys[1]));
        assert!(pool.used_bytes() <= 100);
    }

    #[test]
    fn concurrent_surplus_trims_never_breach_rerank_floor_when_bulk_available() {
        let pool = SharedSnapshotBytePool::new(200);
        let mut rerank = ReadCache::<usize, usize>::with_capacity(200, 16);
        rerank.attach_byte_pool(Arc::clone(&pool), PoolEvictionTier::Rerank);
        let mut bulk = ReadCache::<usize, usize>::with_capacity(200, 16);
        bulk.attach_byte_pool(Arc::clone(&pool), PoolEvictionTier::Bulk);

        // Floor = 50; fill Rerank to 70 across multiple 20/30-byte entries (surplus = 20) and Bulk to 130.
        for (i, &k) in keys_in_stripe(0, 3, 0).iter().enumerate() {
            rerank.remember(k, i, if i == 0 { 30 } else { 20 });
        }
        for (i, &k) in keys_in_stripe(1, 5, 0).iter().enumerate() {
            bulk.remember(k, i + 10, 26);
        }
        assert_eq!(rerank.bytes(), 70);
        assert_eq!(bulk.bytes(), 130);

        let barrier = Arc::new(std::sync::Barrier::new(4));
        std::thread::scope(|s| {
            for _ in 0..4 {
                let p = Arc::clone(&pool);
                let b = Arc::clone(&barrier);
                s.spawn(move || {
                    b.wait();
                    assert!(p.evict_to_make_room(30, PoolEvictionTier::Bulk));
                });
            }
        });
        assert!(
            rerank.bytes() >= 50,
            "concurrent surplus trims must never breach 50-byte rerank floor; remaining={}",
            rerank.bytes()
        );
    }

    #[test]
    fn byte_pool_trim_ring_drains_deferred_victims_per_pass_and_bounds_concurrent_refills() {
        struct TrackedVictim {
            live_victims: Arc<AtomicUsize>,
        }
        impl TrackedVictim {
            fn new(live_victims: &Arc<AtomicUsize>, max_live_victims: &Arc<AtomicUsize>) -> Self {
                let now_live = live_victims.fetch_add(1, SeqCst) + 1;
                max_live_victims.fetch_max(now_live, SeqCst);
                Self {
                    live_victims: Arc::clone(live_victims),
                }
            }
        }
        impl Drop for TrackedVictim {
            fn drop(&mut self) {
                self.live_victims.fetch_sub(1, SeqCst);
            }
        }

        // Sub-case 1: full concurrent refill on every Bulk pass (stalled net progress) drains the
        // deferred victim between passes, caps Bulk retries at MAX_STALLED_PASSES (4), and spills
        // cleanly to Metadata.
        {
            let pool = SharedSnapshotBytePool::new(100);
            assert!(pool.try_reserve(PoolEvictionTier::Rerank, 25));
            assert!(pool.try_reserve(PoolEvictionTier::Metadata, 35));
            assert!(pool.try_reserve(PoolEvictionTier::Bulk, 40));

            let bulk_calls = Arc::new(AtomicUsize::new(0));
            let meta_calls = Arc::new(AtomicUsize::new(0));
            let live_victims = Arc::new(AtomicUsize::new(0));
            let max_live_victims = Arc::new(AtomicUsize::new(0));

            let pool_b = Arc::clone(&pool);
            let bulk_calls_c = Arc::clone(&bulk_calls);
            let live_b = Arc::clone(&live_victims);
            let max_live_b = Arc::clone(&max_live_victims);
            pool.register_trimmer(
                PoolEvictionTier::Bulk,
                Box::new(move |_, _, deferred| {
                    bulk_calls_c.fetch_add(1, SeqCst);
                    pool_b.release(PoolEvictionTier::Bulk, 10);
                    assert!(pool_b.try_reserve(PoolEvictionTier::Bulk, 10));
                    deferred.push(Box::new(TrackedVictim::new(&live_b, &max_live_b)));
                    TrimOutcome::Freed(10)
                }),
            );

            let pool_m = Arc::clone(&pool);
            let meta_calls_c = Arc::clone(&meta_calls);
            pool.register_trimmer(
                PoolEvictionTier::Metadata,
                Box::new(move |_, _, _| {
                    meta_calls_c.fetch_add(1, SeqCst);
                    pool_m.release(PoolEvictionTier::Metadata, 20);
                    TrimOutcome::Freed(20)
                }),
            );

            assert!(pool.evict_to_make_room(20, PoolEvictionTier::Bulk));
            assert_eq!(bulk_calls.load(SeqCst), 4);
            assert_eq!(max_live_victims.load(SeqCst), 1);
            assert_eq!(live_victims.load(SeqCst), 0);
            assert_eq!(meta_calls.load(SeqCst), 1);
            assert_eq!(pool.used_bytes(), 80);
        }

        // Sub-case 2: slow net trickle under concurrent partial refills (free 10B, refill 9B)
        // drains deferred victims after every pass, caps Bulk at MAX_TRIM_PASSES (64), and spills
        // cleanly to Metadata.
        {
            let pool = SharedSnapshotBytePool::new(1_000);
            assert!(pool.try_reserve(PoolEvictionTier::Rerank, 250));
            assert!(pool.try_reserve(PoolEvictionTier::Metadata, 350));
            assert!(pool.try_reserve(PoolEvictionTier::Bulk, 400));

            let bulk_calls = Arc::new(AtomicUsize::new(0));
            let meta_calls = Arc::new(AtomicUsize::new(0));
            let live_victims = Arc::new(AtomicUsize::new(0));
            let max_live_victims = Arc::new(AtomicUsize::new(0));

            let pool_b = Arc::clone(&pool);
            let bulk_calls_c = Arc::clone(&bulk_calls);
            let live_b = Arc::clone(&live_victims);
            let max_live_b = Arc::clone(&max_live_victims);
            pool.register_trimmer(
                PoolEvictionTier::Bulk,
                Box::new(move |_, _, deferred| {
                    bulk_calls_c.fetch_add(1, SeqCst);
                    pool_b.release(PoolEvictionTier::Bulk, 10);
                    assert!(pool_b.try_reserve(PoolEvictionTier::Bulk, 9));
                    deferred.push(Box::new(TrackedVictim::new(&live_b, &max_live_b)));
                    TrimOutcome::Freed(10)
                }),
            );

            let pool_m = Arc::clone(&pool);
            let meta_calls_c = Arc::clone(&meta_calls);
            pool.register_trimmer(
                PoolEvictionTier::Metadata,
                Box::new(move |_, _, _| {
                    meta_calls_c.fetch_add(1, SeqCst);
                    pool_m.release(PoolEvictionTier::Metadata, 150);
                    TrimOutcome::Freed(150)
                }),
            );

            assert!(pool.evict_to_make_room(150, PoolEvictionTier::Bulk));
            assert_eq!(bulk_calls.load(SeqCst), 64);
            assert_eq!(max_live_victims.load(SeqCst), 1);
            assert_eq!(live_victims.load(SeqCst), 0);
            assert_eq!(meta_calls.load(SeqCst), 1);
            assert!(pool.used_bytes() <= 850);
        }
    }

    #[test]
    fn try_remember_if_synchronizes_with_evict_tenant_and_reports_budget_rejection() {
        #[derive(Clone, Eq, PartialEq, Hash)]
        struct ScopeKey(IndexId);
        impl CacheScope for ScopeKey {
            fn tenant(&self) -> &str {
                &self.0.tenant
            }

            fn index_id(&self) -> &IndexId {
                &self.0
            }
        }
        impl CacheKeyCharge for ScopeKey {
            fn heap_bytes(&self) -> usize {
                self.0
                    .tenant
                    .capacity()
                    .saturating_add(self.0.index.capacity())
            }
        }

        let key = ScopeKey(IndexId {
            tenant: "tenant-sync".into(),
            index: "idx-1".into(),
        });

        // 1. Rejection when charge exceeds cache budget or per-tenant budget.
        let mut tiny = ReadCache::<ScopeKey, usize>::with_capacity(64, 16);
        tiny.set_per_tenant_budget(Some(64));
        assert!(!tiny.try_remember_if(key.clone(), 1, 128, || true));
        assert!(tiny.get(&key).is_none());

        let mut capped_tenant = ReadCache::<ScopeKey, usize>::with_capacity(1024, 16);
        capped_tenant.set_per_tenant_budget(Some(64));
        assert!(!capped_tenant.try_remember_if(key.clone(), 1, 128, || true));
        assert!(capped_tenant.get(&key).is_none());

        // 2. Eviction runs before `try_remember_if` acquires `evict_lock` -> aborted via fence.
        let cache = Arc::new(ReadCache::<ScopeKey, usize>::with_capacity(1024, 16));
        let epoch = Arc::new(AtomicU64::new(1));
        epoch.fetch_add(1, SeqCst);
        cache.evict_tenant("tenant-sync");
        assert!(!cache.try_remember_if(key.clone(), 42, 64, || epoch.load(SeqCst) == 1));
        assert!(cache.get(&key).is_none());

        // 3. `try_remember_if` holds `evict_lock` inside `should_commit` while another thread
        //    bumps the epoch and blocks in `evict_tenant` -> `evict_tenant` removes the entry
        //    immediately upon `try_remember_if` releasing `evict_lock`.
        let epoch = Arc::new(AtomicU64::new(1));
        let cache_evict = Arc::clone(&cache);
        let epoch_evict = Arc::clone(&epoch);
        let entered_commit = Arc::new(std::sync::Barrier::new(2));
        let entered_c = Arc::clone(&entered_commit);
        let evict_started = Arc::new(AtomicBool::new(false));
        let evict_started_c = Arc::clone(&evict_started);

        let handle = std::thread::spawn(move || {
            entered_c.wait();
            epoch_evict.fetch_add(1, SeqCst);
            evict_started_c.store(true, SeqCst);
            cache_evict.evict_tenant("tenant-sync");
        });

        let commit_calls = AtomicUsize::new(0);
        let inserted = cache.try_remember_if(key.clone(), 99, 64, || {
            let call_idx = commit_calls.fetch_add(1, SeqCst);
            if call_idx == 0 {
                epoch.load(SeqCst) == 1
            } else if epoch.load(SeqCst) == 1 {
                entered_commit.wait();
                // Wait briefly on a spin loop until the evictor thread has bumped epoch and is
                // about to block on `evict_lock`, proving `evict_lock` serializes the two.
                while !evict_started.load(SeqCst) {
                    std::hint::spin_loop();
                }
                std::thread::yield_now();
                true
            } else {
                false
            }
        });
        assert!(inserted);
        assert_eq!(commit_calls.load(SeqCst), 2);
        handle.join().unwrap();
        assert!(
            cache.get(&key).is_none(),
            "concurrent evict_tenant serialized behind evict_lock must remove the entry"
        );

        // 4. Full shared byte pool: an already-invalidated `try_remember_if` must NOT call
        //    `evict_to_make_room` or disturb existing resident entries.
        let pool = SharedSnapshotBytePool::new(100);
        let mut pool_cache = ReadCache::<ScopeKey, usize>::with_capacity(100, 16);
        pool_cache.attach_byte_pool(Arc::clone(&pool), PoolEvictionTier::Metadata);
        let trim_calls = Arc::new(AtomicUsize::new(0));
        let trim_calls_c = Arc::clone(&trim_calls);
        let pool_c = Arc::clone(&pool);
        pool.register_trimmer(
            PoolEvictionTier::Bulk,
            Box::new(move |_, _, _| {
                trim_calls_c.fetch_add(1, SeqCst);
                pool_c.release(PoolEvictionTier::Bulk, 50);
                TrimOutcome::Freed(50)
            }),
        );
        assert!(pool.try_reserve(PoolEvictionTier::Bulk, 50));
        assert!(pool_cache.try_remember_if(key.clone(), 7, 40, || true));
        let other_key = ScopeKey(IndexId {
            tenant: "other-tenant".into(),
            index: "idx-2".into(),
        });
        assert!(!pool_cache.try_remember_if(other_key.clone(), 9, 40, || false));
        assert_eq!(trim_calls.load(SeqCst), 0);
        assert!(pool_cache.get(&key).is_some());
        assert!(pool_cache.get(&other_key).is_none());
    }

    #[test]
    fn remove_matching_scans_each_resident_entry_exactly_once() {
        #[derive(Clone, Eq, PartialEq, Hash)]
        struct ScopeKey(IndexId);
        impl CacheScope for ScopeKey {
            fn tenant(&self) -> &str {
                &self.0.tenant
            }

            fn index_id(&self) -> &IndexId {
                &self.0
            }
        }
        impl CacheKeyCharge for ScopeKey {
            fn heap_bytes(&self) -> usize {
                self.0
                    .tenant
                    .capacity()
                    .saturating_add(self.0.index.capacity())
            }
        }

        let cache = ReadCache::<ScopeKey, usize>::with_capacity(1024 * 1024, 1024);
        let keys: Vec<ScopeKey> = (0..64usize)
            .map(|i| {
                ScopeKey(IndexId {
                    tenant: format!("t-{}", i % 4),
                    index: format!("idx-{i:02}"),
                })
            })
            .collect();
        for (i, key) in keys.iter().enumerate() {
            cache.remember(key.clone(), i, 64);
        }

        let predicate_calls = AtomicUsize::new(0);
        let mut evicted = Vec::new();
        let removed = {
            let _evict = cache.evict_lock.acquire();
            cache.remove_matching_locked(
                |k| {
                    predicate_calls.fetch_add(1, SeqCst);
                    k.index_id().tenant == "t-3"
                },
                &mut evicted,
            )
        };
        assert_eq!(removed, 16);
        assert_eq!(evicted.len(), 16);
        assert_eq!(
            predicate_calls.load(SeqCst),
            64,
            "remove_matching_locked must evaluate each resident entry at most once"
        );
        for (i, key) in keys.iter().enumerate() {
            assert_eq!(cache.get(key).is_some(), i % 4 != 3);
        }
    }

    #[test]
    fn uncapped_concurrent_promotion_stays_within_eight_stripe_batch() {
        let cache = ReadCache::<usize, usize>::with_capacity(10_000, 64);
        let stripe_keys: Vec<usize> = (0..10)
            .map(|stripe| keys_in_stripe(stripe, 1, 0)[0])
            .collect();
        for (stripe, &key) in stripe_keys.iter().enumerate() {
            cache.remember(key, stripe, 100);
        }

        let mut evicted = Vec::new();
        let (tx_ready, rx_ready) = std::sync::mpsc::channel();
        let (tx_done, rx_done) = std::sync::mpsc::channel();
        let freed = std::thread::scope(|s| {
            let cache_ref = &cache;
            let promote_keys = &stripe_keys[..8];
            s.spawn(move || {
                rx_ready.recv().expect("before-pass signal");
                for &key in promote_keys {
                    assert!(cache_ref.get(&key).is_some());
                }
                tx_done.send(()).expect("promotion done signal");
            });
            let _evict = cache.evict_lock.acquire();
            cache.evict_across_stripes_with_before_pass_hook_for_test(
                1_000,
                None,
                usize::MAX,
                &mut evicted,
                &|| {
                    tx_ready.send(()).expect("notify promoter");
                    rx_done.recv().expect("wait for concurrent promotion");
                },
            )
        });

        assert_eq!(freed, 800);
        assert_eq!(evicted.len(), 8);
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.bytes(), 200);
        assert!(cache.peek(&stripe_keys[8]));
        assert!(cache.peek(&stripe_keys[9]));
    }

    #[test]
    fn separated_warm_and_cold_stripes_drain_256_rerank_surplus_without_spilling_into_bulk() {
        let pool = SharedSnapshotBytePool::new(1_280);
        let mut rerank = ReadCache::<usize, usize>::with_capacity(1_280, 2_048);
        rerank.attach_byte_pool(Arc::clone(&pool), PoolEvictionTier::Rerank);
        let mut bulk = ReadCache::<usize, usize>::with_capacity(1_280, 64);
        bulk.attach_byte_pool(Arc::clone(&pool), PoolEvictionTier::Bulk);

        // Populate 896 warm 1B entries across 16 warm-only stripes and 128 cold 1B entries across
        // 16 disjoint cold-only stripes (1,024B total at the exact 1/8 probation boundary).
        for stripe in 0..16usize {
            for &key in &keys_in_stripe(stripe, 56, 0) {
                rerank.remember(key, key, 1);
                assert!(rerank.get(&key).is_some());
            }
        }
        for stripe in 16..32usize {
            for &key in &keys_in_stripe(stripe, 8, 10_000) {
                rerank.remember(key, key, 1);
            }
        }
        assert_eq!(rerank.bytes(), 1_024);
        assert_eq!(rerank.cold_len(), 128);

        let existing_bulk = keys_in_stripe(32, 1, 20_000)[0];
        bulk.remember(existing_bulk, 1, 256);
        assert_eq!(pool.used_bytes(), 1_280);

        // Requesting 256B in Bulk must reclaim the full 256B from Rerank surplus (floor = 320)
        // across quota transitions without exhausting MAX_TRIM_PASSES or spilling into Bulk.
        let new_bulk = keys_in_stripe(33, 1, 30_000)[0];
        bulk.remember(new_bulk, 2, 256);
        assert_eq!(rerank.bytes(), 768);
        assert_eq!(rerank.cold_len(), 96);
        assert_eq!(bulk.bytes(), 512);
        assert!(bulk.peek(&existing_bulk));
        assert!(bulk.peek(&new_bulk));
        assert_eq!(pool.used_bytes(), 1_280);
    }

    #[test]
    fn heterogeneous_oversized_warm_stripes_do_not_stall_256_rerank_surplus_reclamation() {
        let pool = SharedSnapshotBytePool::new(8_192);
        let mut rerank = ReadCache::<usize, usize>::with_capacity(8_192, 2_048);
        rerank.attach_byte_pool(Arc::clone(&pool), PoolEvictionTier::Rerank);
        let mut bulk = ReadCache::<usize, usize>::with_capacity(8_192, 64);
        bulk.attach_byte_pool(Arc::clone(&pool), PoolEvictionTier::Bulk);

        let mut oversized_warm_keys = Vec::with_capacity(4);
        for stripe in 0..4usize {
            let key = keys_in_stripe(stripe, 1, 0)[0];
            rerank.remember(key, stripe, 321);
            assert!(rerank.get(&key).is_some());
            oversized_warm_keys.push(key);
        }
        for stripe in 4..20usize {
            let per_stripe = if stripe < 16 { 56 } else { 55 };
            for &key in &keys_in_stripe(stripe, per_stripe, 10_000) {
                rerank.remember(key, key, 1);
                assert!(rerank.get(&key).is_some());
            }
        }
        for stripe in 20..36usize {
            for &key in &keys_in_stripe(stripe, 8, 50_000) {
                rerank.remember(key, key, 1);
            }
        }
        assert_eq!(rerank.bytes(), 2_304);
        assert_eq!(rerank.cold_len(), 128);

        let existing_bulk = keys_in_stripe(36, 1, 80_000)[0];
        bulk.remember(existing_bulk, 1, 5_888);
        assert_eq!(pool.used_bytes(), 8_192);

        let new_bulk = keys_in_stripe(37, 1, 90_000)[0];
        bulk.remember(new_bulk, 2, 256);

        assert_eq!(rerank.bytes(), 2_048);
        assert_eq!(rerank.cold_len(), 96);
        for key in &oversized_warm_keys {
            assert!(rerank.peek(key));
        }
        assert_eq!(bulk.bytes(), 6_144);
        assert!(bulk.peek(&existing_bulk));
        assert!(bulk.peek(&new_bulk));
        assert_eq!(pool.used_bytes(), 8_192);
    }

    #[test]
    fn mixed_stripe_oversized_cold_tail_still_reclaims_fitting_warm_victim_under_hard_cap() {
        let pool = SharedSnapshotBytePool::new(100);
        let mut rerank = ReadCache::<usize, usize>::with_capacity(100, 16);
        rerank.attach_byte_pool(Arc::clone(&pool), PoolEvictionTier::Rerank);
        let mut bulk = ReadCache::<usize, usize>::with_capacity(100, 16);
        bulk.attach_byte_pool(Arc::clone(&pool), PoolEvictionTier::Bulk);

        let s0 = keys_in_stripe(0, 2, 0);
        let cold_a = s0[0];
        let warm_b = s0[1];
        rerank.remember(cold_a, 1, 25);
        rerank.remember(warm_b, 2, 1);
        assert!(rerank.get(&warm_b).is_some());
        assert_eq!(rerank.bytes(), 26);
        assert_eq!(rerank.cold_len(), 1);

        let bulk_c = keys_in_stripe(1, 1, 1_000)[0];
        bulk.remember(bulk_c, 3, 74);
        assert_eq!(pool.used_bytes(), 100);

        let bulk_d = keys_in_stripe(2, 1, 2_000)[0];
        bulk.remember(bulk_d, 4, 1);

        assert_eq!(rerank.bytes(), 25);
        assert!(rerank.peek(&cold_a));
        assert!(!rerank.peek(&warm_b));
        assert_eq!(rerank.cold_len(), 1);
        assert_eq!(bulk.bytes(), 75);
        assert!(bulk.peek(&bulk_c));
        assert!(bulk.peek(&bulk_d));
        assert_eq!(pool.used_bytes(), 100);
    }

    #[test]
    fn clock_rotated_fitting_warm_victim_before_oversized_warm_head_reclaims_without_bulk_spill() {
        // Case 1 (mixed stripe): [Cold tail 23B (freq=0), Warm tail 1B (freq=2), Warm head 2B (freq=1)]
        // with Rerank floor=25 and cap=1 must reclaim the 1B warm entry even when rotating it
        // once exposes the oversized 2B entry.
        {
            let pool = SharedSnapshotBytePool::new(100);
            let mut rerank = ReadCache::<usize, usize>::with_capacity(100, 16);
            rerank.attach_byte_pool(Arc::clone(&pool), PoolEvictionTier::Rerank);
            let mut bulk = ReadCache::<usize, usize>::with_capacity(100, 16);
            bulk.attach_byte_pool(Arc::clone(&pool), PoolEvictionTier::Bulk);

            let s0 = keys_in_stripe(0, 3, 0);
            let cold_23b = s0[0];
            let warm_1b = s0[1];
            let warm_2b = s0[2];
            rerank.remember(cold_23b, 1, 23);
            rerank.remember(warm_1b, 2, 1);
            assert!(rerank.get(&warm_1b).is_some());
            assert!(rerank.get(&warm_1b).is_some()); // freq=2
            rerank.remember(warm_2b, 3, 2);
            assert!(rerank.get(&warm_2b).is_some()); // freq=1, newer head
            assert_eq!(rerank.bytes(), 26);
            assert_eq!(rerank.cold_len(), 1);

            let bulk_74b = keys_in_stripe(1, 1, 1_000)[0];
            bulk.remember(bulk_74b, 4, 74);
            assert_eq!(pool.used_bytes(), 100);

            let bulk_1b = keys_in_stripe(2, 1, 2_000)[0];
            bulk.remember(bulk_1b, 5, 1);

            assert_eq!(rerank.bytes(), 25);
            assert!(rerank.peek(&cold_23b));
            assert!(!rerank.peek(&warm_1b));
            assert!(rerank.peek(&warm_2b));
            assert_eq!(rerank.cold_len(), 1);
            assert_eq!(bulk.bytes(), 75);
            assert!(bulk.peek(&bulk_74b));
            assert!(bulk.peek(&bulk_1b));
            assert_eq!(pool.used_bytes(), 100);
        }

        // Case 2 (pure warm stripe): [Warm tail 1B (freq=2), Warm head 25B (freq=1)] with floor=25
        // and cap=1 exercises the `pop_warm_lru_with_clock_bounded` fallback path while keeping 25B warm.
        {
            let pool = SharedSnapshotBytePool::new(100);
            let mut rerank = ReadCache::<usize, usize>::with_capacity(100, 16);
            rerank.attach_byte_pool(Arc::clone(&pool), PoolEvictionTier::Rerank);
            let mut bulk = ReadCache::<usize, usize>::with_capacity(100, 16);
            bulk.attach_byte_pool(Arc::clone(&pool), PoolEvictionTier::Bulk);

            let s0 = keys_in_stripe(0, 2, 0);
            let warm_1b = s0[0];
            let warm_25b = s0[1];
            rerank.remember(warm_1b, 1, 1);
            assert!(rerank.get(&warm_1b).is_some());
            assert!(rerank.get(&warm_1b).is_some()); // freq=2
            rerank.remember(warm_25b, 2, 25);
            assert!(rerank.get(&warm_25b).is_some()); // freq=1, newer head
            assert_eq!(rerank.bytes(), 26);
            assert_eq!(rerank.cold_len(), 0);

            let bulk_74b = keys_in_stripe(1, 1, 3_000)[0];
            bulk.remember(bulk_74b, 3, 74);
            let bulk_1b = keys_in_stripe(2, 1, 4_000)[0];
            bulk.remember(bulk_1b, 4, 1);

            assert_eq!(rerank.bytes(), 25);
            assert!(!rerank.peek(&warm_1b));
            assert!(rerank.peek(&warm_25b));
            assert_eq!(rerank.cold_len(), 0);
            assert_eq!(bulk.bytes(), 75);
            assert!(bulk.peek(&bulk_74b));
            assert!(bulk.peek(&bulk_1b));
            assert_eq!(pool.used_bytes(), 100);
        }

        // Case 3 (direct general CLOCK pop): [Warm tail 1B (freq=2), Warm head 25B (freq=1)]
        // popped via `pop_lru_with_clock_bounded(Some(1))` also reclaims the 1B victim without
        // demoting the oversized 25B head.
        {
            let mut lru: PrehashedLru<usize, usize> = PrehashedLru::default();
            let k_1b = 1usize;
            let h_1b = cache_key_hash(&k_1b);
            let k_25b = 2usize;
            let h_25b = cache_key_hash(&k_25b);

            assert!(
                lru.put_hashed(
                    h_1b,
                    CacheEntry {
                        key: Arc::new(k_1b),
                        value: TrackedArc::untracked(1),
                        charge: 1,
                        key_charge: 0,
                        access_seq: 1,
                    },
                )
                .is_none()
            );
            assert!(lru.get_mut_hashed(h_1b, &k_1b).is_some());
            assert!(lru.get_mut_hashed(h_1b, &k_1b).is_some());
            assert_eq!(
                lru.peek_hashed_with_freq(h_1b, &k_1b).map(|(f, _)| f),
                Some(2)
            );

            assert!(
                lru.put_hashed(
                    h_25b,
                    CacheEntry {
                        key: Arc::new(k_25b),
                        value: TrackedArc::untracked(2),
                        charge: 25,
                        key_charge: 0,
                        access_seq: 2,
                    },
                )
                .is_none()
            );
            assert!(lru.get_mut_hashed(h_25b, &k_25b).is_some());
            assert_eq!(
                lru.peek_hashed_with_freq(h_25b, &k_25b).map(|(f, _)| f),
                Some(1)
            );
            assert_eq!(lru.len(), 2);
            assert_eq!(lru.cold_len(), 0);

            let mut seq = 10u64;
            let (evicted_key, evicted_entry) = lru
                .pop_lru_with_clock_bounded(Some(1), |_| {
                    seq += 1;
                    seq
                })
                .expect("expected fitting 1B warm victim");
            assert_eq!(*evicted_key, k_1b);
            assert_eq!(evicted_entry.charge, 1);
            assert_eq!(lru.len(), 1);
            assert_eq!(lru.cold_len(), 0);
            assert!(lru.peek_hashed(h_1b, &k_1b).is_none());
            let (surviving_freq, surviving_entry) = lru
                .peek_hashed_with_freq(h_25b, &k_25b)
                .expect("oversized warm head must remain resident");
            assert_eq!(surviving_freq, 1);
            assert_eq!(surviving_entry.charge, 25);
        }
    }

    #[test]
    fn select_eviction_batch_filters_oversized_candidates_and_returns_eligible_len() {
        let make_warm = |idx: usize, charge: usize, seq: u64| StripeScan {
            has_cold: false,
            cold_freq: 1,
            cold_seq: seq,
            cold_charge: usize::MAX,
            has_warm: true,
            warm_freq: 1,
            warm_seq: seq,
            warm_charge: charge,
            idx,
        };
        let make_cold = |idx: usize, charge: usize, seq: u64| StripeScan {
            has_cold: true,
            cold_freq: 0,
            cold_seq: seq,
            cold_charge: charge,
            has_warm: false,
            warm_freq: u8::MAX,
            warm_seq: u64::MAX,
            warm_charge: usize::MAX,
            idx,
        };

        // 1. 39 oversized (10B) + 1 fitting (1B) under Some(1) selects only that 1 fitting stripe.
        let mut scans_one: Vec<StripeScan> = (0..39usize)
            .map(|i| {
                if i < 35 {
                    make_warm(i, 10, i as u64)
                } else {
                    make_cold(i, 10, i as u64)
                }
            })
            .collect();
        scans_one.push(make_cold(39, 1, 39));
        let mut selected = [0usize; EVICT_CANDIDATE_BATCH];
        let len_one = select_eviction_batch(&scans_one, true, Some(1), usize::MAX, &mut selected);
        assert_eq!(len_one, 1);
        assert_eq!(selected[0], 39);

        // 2. All oversized under Some(1) yields 0.
        let len_zero =
            select_eviction_batch(&scans_one[..39], true, Some(1), usize::MAX, &mut selected);
        assert_eq!(len_zero, 0);

        // 3. Oversized + 8 fitting warm + 8 fitting cold selects 4 fitting warm + 4 fitting cold.
        let mut scans_mixed = Vec::new();
        for i in 0..4usize {
            scans_mixed.push(make_warm(i, 10, i as u64));
            scans_mixed.push(make_cold(4 + i, 10, i as u64));
        }
        for i in 8..16usize {
            scans_mixed.push(make_warm(i, 1, i as u64));
            scans_mixed.push(make_cold(8 + i, 1, i as u64));
        }
        let len_mixed =
            select_eviction_batch(&scans_mixed, true, Some(1), usize::MAX, &mut selected);
        assert_eq!(len_mixed, 8);
        let warm_selected = selected[..len_mixed]
            .iter()
            .filter(|&&idx| (8..16).contains(&idx))
            .count();
        let cold_selected = selected[..len_mixed]
            .iter()
            .filter(|&&idx| (16..24).contains(&idx))
            .count();
        assert_eq!(warm_selected, 4);
        assert_eq!(cold_selected, 4);
    }

    #[test]
    fn upsert_if_accounting_non_promoting_fenced_and_pool_handling() {
        use super::super::cache_policy::CacheClass;

        #[derive(Clone, Eq, PartialEq, Hash)]
        struct ScopeKey {
            tenant: String,
            name: String,
        }
        impl CacheScope for ScopeKey {
            fn tenant(&self) -> &str {
                &self.tenant
            }
            fn index_id(&self) -> &IndexId {
                unreachable!("index_id unused")
            }
        }
        impl CacheKeyCharge for ScopeKey {
            fn heap_bytes(&self) -> usize {
                self.tenant.capacity().saturating_add(self.name.capacity())
            }
        }
        let mk = |tenant: &str, name: &str| ScopeKey {
            tenant: tenant.into(),
            name: name.into(),
        };

        let pool = SharedSnapshotBytePool::new(500);
        let policy = Arc::clone(pool.policy());
        let mut cache = ReadCache::<ScopeKey, usize>::with_capacity(400, 16);
        cache.attach_byte_pool_with_class(
            Arc::clone(&pool),
            PoolEvictionTier::Directory,
            CacheClass::Directory,
        );
        let k1 = mk("t1", "k1");

        // 1. Fresh insert via upsert_if.
        assert!(cache.upsert_if(k1.clone(), 1, 100, |_| true, || true));
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.bytes(), 100);
        assert_eq!(cache.live_bytes(), 100);
        assert_eq!(pool.used_bytes(), 100);
        assert_eq!(policy.class_hit_stats(CacheClass::Directory), (0, 0, 0));

        // Verify entry stays cold (freq == 0).
        let freq_of = |c: &ReadCache<ScopeKey, usize>, k: &ScopeKey| {
            let h = cache_key_hash(k);
            let idx = (h as usize) & (READ_CACHE_STRIPES - 1);
            c.stripes[idx]
                .read()
                .entries
                .peek_slot_hashed(h, k)
                .map(|s| s.freq.load(Relaxed))
        };
        let tenant_bytes_of = |c: &ReadCache<ScopeKey, usize>, k: &ScopeKey| {
            let h = cache_key_hash(k);
            let idx = (h as usize) & (READ_CACHE_STRIPES - 1);
            c.stripes[idx]
                .read()
                .tenant_bytes
                .get(k.tenant.as_str())
                .copied()
                .unwrap_or(0)
        };
        assert_eq!(freq_of(&cache, &k1), Some(0));
        assert_eq!(tenant_bytes_of(&cache, &k1), 100);

        // 2. should_replace == false leaves existing value, bytes, and freq untouched.
        assert!(!cache.upsert_if(k1.clone(), 2, 150, |&v| v > 10, || true));
        assert_eq!(*cache.peek_ref(&k1).unwrap(), 1);
        assert_eq!(cache.bytes(), 100);
        assert_eq!(cache.live_bytes(), 100);
        assert_eq!(freq_of(&cache, &k1), Some(0));

        // 3. should_commit == false rejects in-place replacement without dropping existing entry.
        assert!(!cache.upsert_if(k1.clone(), 2, 150, |_| true, || false));
        assert_eq!(*cache.peek_ref(&k1).unwrap(), 1);
        assert_eq!(cache.bytes(), 100);
        assert_eq!(cache.live_bytes(), 100);

        // 4. In-place upgrade (grow, shrink, equal) keeps exact local, pool, policy, tenant,
        //    and live_bytes accounting (including while an external TrackedArc pins old value)
        //    with zero hits, zero promotion, and zero ghost-history pollution.
        let pinned_old = cache.peek_ref(&k1).unwrap();
        let policy_before = policy.class_resident_bytes(CacheClass::Directory);
        let ghost_before = policy.ghost_entry_count();
        assert!(cache.upsert_if(k1.clone(), 10, 180, |_| true, || true));
        assert_eq!(*cache.peek_ref(&k1).unwrap(), 10);
        assert_eq!(cache.bytes(), 180);
        assert_eq!(pool.used_bytes(), 180);
        assert_eq!(tenant_bytes_of(&cache, &k1), 180);
        assert_eq!(
            policy.class_resident_bytes(CacheClass::Directory),
            policy_before + 80
        );
        assert_eq!(policy.ghost_entry_count(), ghost_before);
        assert_eq!(cache.live_bytes(), 100 + 180);
        drop(pinned_old);
        assert_eq!(cache.live_bytes(), 180);

        let mut cases = [("shrink", 20, 80usize), ("equal", 30, 80usize)];
        for (name, new_val, new_charge) in &mut cases {
            assert!(
                cache.upsert_if(k1.clone(), *new_val, *new_charge, |_| true, || true),
                "case {name}"
            );
            assert_eq!(*cache.peek_ref(&k1).unwrap(), *new_val, "case {name}");
            assert_eq!(cache.len(), 1, "case {name}");
            assert_eq!(cache.bytes(), *new_charge, "case {name}");
            assert_eq!(cache.live_bytes(), *new_charge, "case {name}");
            assert_eq!(pool.used_bytes(), *new_charge, "case {name}");
            assert_eq!(tenant_bytes_of(&cache, &k1), *new_charge, "case {name}");
            assert_eq!(
                policy.class_resident_bytes(CacheClass::Directory),
                *new_charge,
                "case {name}"
            );
            assert_eq!(policy.ghost_entry_count(), ghost_before, "case {name}");
            assert_eq!(freq_of(&cache, &k1), Some(0), "case {name}");
            assert_eq!(
                policy.class_hit_stats(CacheClass::Directory),
                (0, 0, 0),
                "case {name}"
            );
        }

        // 4b. Already-promoted entry keeps its freq and LRU position on in-place upgrade.
        let k_other = keys_in_stripe(0, 1, 0)[0];
        let lru_cache = ReadCache::<ScopeKey, usize>::with_capacity(400, 16);
        let ka = mk("t1", &format!("a-{k_other}"));
        let kb_same = mk("t1", &format!("b-{k_other}"));
        assert!(lru_cache.upsert_if(ka.clone(), 1, 50, |_| true, || true));
        assert!(lru_cache.upsert_if(kb_same.clone(), 2, 50, |_| true, || true));
        assert!(lru_cache.get(&ka).is_some());
        let freq_after_get = freq_of(&lru_cache, &ka);
        assert!(freq_after_get.unwrap_or(0) >= 1);
        let seq_before = {
            let h = cache_key_hash(&ka);
            let idx = (h as usize) & (READ_CACHE_STRIPES - 1);
            lru_cache.stripes[idx]
                .read()
                .entries
                .peek_slot_hashed(h, &ka)
                .unwrap()
                .entry
                .access_seq
        };
        assert!(lru_cache.upsert_if(ka.clone(), 11, 70, |_| true, || true));
        assert_eq!(freq_of(&lru_cache, &ka), freq_after_get);
        let seq_after = {
            let h = cache_key_hash(&ka);
            let idx = (h as usize) & (READ_CACHE_STRIPES - 1);
            lru_cache.stripes[idx]
                .read()
                .entries
                .peek_slot_hashed(h, &ka)
                .unwrap()
                .entry
                .access_seq
        };
        assert_eq!(seq_after, seq_before);

        // 5. Shared byte pool full: peer sub-cache is evicted to make room for upgrade delta.
        //    Use pool limit 500 so Directory (80 -> 160) stays below metadata_ceiling (500*3/8=187).
        let pool2 = SharedSnapshotBytePool::new(500);
        let mut dir_cache = ReadCache::<ScopeKey, usize>::with_capacity(500, 16);
        dir_cache.attach_byte_pool_with_class(
            Arc::clone(&pool2),
            PoolEvictionTier::Directory,
            CacheClass::Directory,
        );
        let mut bulk_cache = ReadCache::<ScopeKey, usize>::with_capacity(500, 16);
        bulk_cache.attach_byte_pool_with_class(
            Arc::clone(&pool2),
            PoolEvictionTier::Bulk,
            CacheClass::PackedPages,
        );
        let kd = mk("t1", "dir");
        let kd2 = mk("t1", "dir-fresh");
        let kb = mk("t1", "bulk");
        assert!(dir_cache.upsert_if(kd.clone(), 1, 80, |_| true, || true));
        bulk_cache.remember(kb.clone(), 9, 420);
        assert_eq!(pool2.used_bytes(), 500);
        assert!(dir_cache.upsert_if(kd.clone(), 2, 160, |_| true, || true));
        assert_eq!(*dir_cache.peek_ref(&kd).unwrap(), 2);
        assert_eq!(dir_cache.bytes(), 160);
        assert_eq!(dir_cache.live_bytes(), 160);
        assert_eq!(bulk_cache.bytes(), 0);
        assert_eq!(pool2.used_bytes(), 160);

        // 5b. Fresh upsert_if under full pool dominated by Bulk evicts Bulk, NOT existing Directory.
        bulk_cache.remember(kb.clone(), 10, 340);
        assert_eq!(pool2.used_bytes(), 500);
        assert!(dir_cache.upsert_if(kd2.clone(), 4, 20, |_| true, || true));
        assert!(dir_cache.peek_ref(&kd).is_some());
        assert_eq!(*dir_cache.peek_ref(&kd2).unwrap(), 4);
        assert_eq!(dir_cache.bytes(), 180);
        assert_eq!(bulk_cache.bytes(), 0);

        // 6. Tier-ceiling / over-budget upgrade returns false and preserves existing entry.
        bulk_cache.remember(kb.clone(), 11, 320);
        assert_eq!(pool2.used_bytes(), 500);
        assert!(!dir_cache.upsert_if(kd.clone(), 3, 250, |_| true, || true));
        assert_eq!(*dir_cache.peek_ref(&kd).unwrap(), 2);
        assert_eq!(dir_cache.bytes(), 180);
        assert_eq!(dir_cache.live_bytes(), 180);
        assert!(!dir_cache.upsert_if(kd.clone(), 3, 550, |_| true, || true));
        assert_eq!(*dir_cache.peek_ref(&kd).unwrap(), 2);
        assert_eq!(dir_cache.bytes(), 180);
        assert_eq!(dir_cache.live_bytes(), 180);

        // 6b. Generation invalidation AFTER pool eviction and BEFORE retry aborts cleanly,
        //     leaving original Directory value and accounting intact.
        let epoch = Arc::new(AtomicUsize::new(1));
        let epoch_trim = Arc::clone(&epoch);
        let trim_hits = Arc::new(AtomicUsize::new(0));
        let trim_hits_c = Arc::clone(&trim_hits);
        let pool3 = SharedSnapshotBytePool::new(500);
        pool3.register_trimmer(
            PoolEvictionTier::Bulk,
            Box::new(move |_, _, _| {
                trim_hits_c.fetch_add(1, SeqCst);
                epoch_trim.store(2, SeqCst);
                TrimOutcome::Empty
            }),
        );
        let mut dir3 = ReadCache::<ScopeKey, usize>::with_capacity(500, 16);
        dir3.attach_byte_pool_with_class(
            Arc::clone(&pool3),
            PoolEvictionTier::Directory,
            CacheClass::Directory,
        );
        let mut bulk3 = ReadCache::<ScopeKey, usize>::with_capacity(500, 16);
        bulk3.attach_byte_pool_with_class(
            Arc::clone(&pool3),
            PoolEvictionTier::Bulk,
            CacheClass::PackedPages,
        );
        assert!(dir3.upsert_if(kd.clone(), 7, 80, |_| true, || true));
        bulk3.remember(kb.clone(), 8, 420);
        assert!(!dir3.upsert_if(kd.clone(), 9, 160, |_| true, || epoch.load(SeqCst) == 1));
        assert!(
            trim_hits.load(SeqCst) >= 1,
            "pool trim must run before retry generation check"
        );
        assert_eq!(bulk3.bytes(), 0);
        assert_eq!(*dir3.peek_ref(&kd).unwrap(), 7);
        assert_eq!(dir3.bytes(), 80);
        assert_eq!(dir3.live_bytes(), 80);

        // 6c. Pool exhaustion race between preflight `has_room` and `try_reserve_under_stripe_lock`
        //     must NOT evict local Directory entries before evicting peer Bulk.
        //     Exercise both the end-to-end hook AND `remember_with_budget_collecting` directly
        //     under an already-exhausted shared pool with ample local Directory budget.
        let pool4 = SharedSnapshotBytePool::new(500);
        let mut dir4 = ReadCache::<ScopeKey, usize>::with_capacity(500, 16);
        dir4.attach_byte_pool_with_class(
            Arc::clone(&pool4),
            PoolEvictionTier::Directory,
            CacheClass::Directory,
        );
        let bulk4 = Arc::new({
            let mut b = ReadCache::<ScopeKey, usize>::with_capacity(500, 16);
            b.attach_byte_pool_with_class(
                Arc::clone(&pool4),
                PoolEvictionTier::Bulk,
                CacheClass::PackedPages,
            );
            b
        });
        assert!(dir4.upsert_if(kd.clone(), 1, 80, |_| true, || true));
        bulk4.remember(kb.clone(), 99, 420);
        assert_eq!(pool4.used_bytes(), 500);
        let mut evicted_local = Vec::new();
        let mut tenant_evicted = Vec::new();
        let direct_res = {
            let _evict = dir4.evict_lock.acquire();
            dir4.remember_with_budget_collecting(
                kd2.clone(),
                Arc::new(2),
                40,
                dir4.budget,
                None,
                &mut evicted_local,
                &mut tenant_evicted,
                None,
                false,
            )
        };
        assert!(
            direct_res.is_err(),
            "PoolFull must return Err immediately instead of evicting local Directory entries"
        );
        assert!(evicted_local.is_empty());
        assert!(tenant_evicted.is_empty());
        assert_eq!(*dir4.peek_ref(&kd).unwrap(), 1);
        assert_eq!(dir4.bytes(), 80);
        assert_eq!(dir4.live_bytes(), 80);
        assert!(dir4.upsert_if(kd2.clone(), 2, 40, |_| true, || true));
        assert!(dir4.peek_ref(&kd).is_some());
        assert_eq!(*dir4.peek_ref(&kd2).unwrap(), 2);
        assert_eq!(dir4.bytes(), 120);
        assert_eq!(bulk4.bytes(), 0);

        // 7. Per-tenant budget trim evicting the OLDEST entry (the target key itself) falls back
        //    cleanly to fresh insert while keeping exact accounting.
        let mut tenant_cache = ReadCache::<ScopeKey, usize>::with_capacity(400, 16);
        tenant_cache.set_per_tenant_budget(Some(160));
        let kt1 = mk("t1", "oldest");
        let kt2 = mk("t1", "newer");
        assert!(tenant_cache.upsert_if(kt1.clone(), 1, 80, |_| true, || true));
        assert!(tenant_cache.upsert_if(kt2.clone(), 2, 80, |_| true, || true));
        assert!(tenant_cache.upsert_if(kt1.clone(), 3, 140, |_| true, || true));
        assert_eq!(tenant_cache.bytes(), 140);
        assert_eq!(tenant_cache.live_bytes(), 140);
        assert_eq!(tenant_cache.len(), 1);
        assert_eq!(*tenant_cache.peek_ref(&kt1).unwrap(), 3);
        assert!(tenant_cache.peek_ref(&kt2).is_none());
    }

    #[test]
    fn fair_tenant_entries_preserves_quiet_tenant_under_noisy_flood_and_allows_full_single_tenant_use()
     {
        #[derive(Clone, Eq, PartialEq, Hash)]
        struct ScopeKey {
            tenant: String,
            name: String,
        }
        impl CacheScope for ScopeKey {
            fn tenant(&self) -> &str {
                &self.tenant
            }
            fn index_id(&self) -> &IndexId {
                unreachable!("index_id unused")
            }
        }
        impl CacheKeyCharge for ScopeKey {
            fn heap_bytes(&self) -> usize {
                self.tenant.capacity().saturating_add(self.name.capacity())
            }
        }
        let mk = |tenant: &str, name: &str| ScopeKey {
            tenant: tenant.into(),
            name: name.into(),
        };
        // 1. Single tenant running alone can use 100% of max_entries (16/16).
        let mut single = ReadCache::<ScopeKey, usize>::with_capacity(10_000, 16);
        single.enable_fair_tenant_entries();
        for i in 0..16 {
            single.remember(mk("solo", &format!("k-{i}")), i, 100);
        }
        assert_eq!(single.len(), 16);
        assert_eq!(single.tenant_entry_share("solo"), (16, false));

        // 2. Multi-tenant flood: quiet holds 3 entries; noisy floods 64 entries with no per-tenant byte cap.
        let mut shared = ReadCache::<ScopeKey, usize>::with_capacity(10_000, 16);
        shared.enable_fair_tenant_entries();
        for i in 0..3 {
            shared.remember(mk("quiet", &format!("q-{i}")), i, 100);
        }
        for i in 0..64 {
            shared.remember(mk("noisy", &format!("n-{i}")), i, 100);
        }
        assert_eq!(shared.len(), 16);
        let (noisy_count, noisy_sees_other) = shared.tenant_entry_share("noisy");
        assert!(noisy_sees_other);
        assert!(
            noisy_count <= 13,
            "noisy must stay bounded near 75% fair cap, got {noisy_count}"
        );
        for i in 0..3 {
            assert_eq!(
                *shared.peek_ref(&mk("quiet", &format!("q-{i}"))).unwrap(),
                i,
                "quiet entry q-{i} must survive noisy flood"
            );
        }

        // 3. Toggling set_per_tenant_budget(Some) -> None preserves fair_tenant_entries tracking.
        shared.set_per_tenant_budget(Some(10_000));
        shared.set_per_tenant_budget(None);
        assert!(shared.tracks_tenant_order());
        assert!(shared.track_tenant.load(Acquire));
        for i in 64..128 {
            shared.remember(mk("noisy", &format!("n-{i}")), i, 100);
        }
        for i in 0..3 {
            assert!(
                shared.peek_ref(&mk("quiet", &format!("q-{i}"))).is_some(),
                "quiet entry q-{i} must survive noisy flood after set_per_tenant_budget(None)"
            );
        }

        // 4. Byte pressure at/under max_entries must also prefer evicting the flooding tenant.
        let mut byte_shared = ReadCache::<ScopeKey, usize>::with_capacity(1_600, 16);
        byte_shared.enable_fair_tenant_entries();
        for i in 0..3 {
            byte_shared.remember(mk("quiet", &format!("bq-{i}")), i, 100);
        }
        for i in 0..13 {
            byte_shared.remember(mk("noisy", &format!("bn-{i}")), i, 100);
        }
        // Incoming larger noisy entry forces byte trimming (not just 1 entry eviction).
        byte_shared.remember(mk("noisy", "bn-big"), 999, 400);
        for i in 0..3 {
            assert!(
                byte_shared
                    .peek_ref(&mk("quiet", &format!("bq-{i}")))
                    .is_some(),
                "quiet entry bq-{i} must survive noisy byte-pressure trim"
            );
        }
    }
}
