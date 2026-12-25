use super::Engine;
use crate::model::IndexId;
#[cfg(feature = "lexical-search")]
use crate::{
    model::{IndexSchema, ManifestRef, ObjectRef, Snapshot, VersionedDocument},
    text::TextIndex,
};
#[cfg(feature = "lexical-search")]
use sha2::{Digest, Sha256};
#[cfg(feature = "lexical-search")]
use std::collections::{BTreeMap, BTreeSet};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
#[cfg(feature = "lexical-search")]
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

const EVICTION_EPOCH_CACHE_ENTRIES: usize = 8_192;

struct EvictionEpochState {
    by_tenant: lru::LruCache<String, u64>,
    pinned_by_tenant: HashMap<String, (usize, u64)>,
    floor: u64,
    next: u64,
    by_index: lru::LruCache<IndexId, u64>,
    pinned_by_index: HashMap<IndexId, (usize, u64)>,
    index_floor: u64,
    next_index: u64,
}

impl EvictionEpochState {
    fn tenant_epoch_locked(&self, tenant: &str) -> u64 {
        self.pinned_by_tenant
            .get(tenant)
            .map(|(_, epoch)| *epoch)
            .or_else(|| self.by_tenant.peek(tenant).copied())
            .unwrap_or(self.floor)
    }

    fn index_epoch_locked(&self, id: &IndexId) -> u64 {
        self.pinned_by_index
            .get(id)
            .map(|(_, epoch)| *epoch)
            .or_else(|| self.by_index.peek(id).copied())
            .unwrap_or(self.index_floor)
    }
}

pub(crate) struct PinnedIndexEpochGuard {
    epochs: TenantEvictionEpochs,
    id: IndexId,
}

impl Drop for PinnedIndexEpochGuard {
    fn drop(&mut self) {
        self.epochs.unpin_index_epoch(&self.id);
    }
}

#[derive(Clone)]
pub(super) struct TenantEvictionEpochs {
    state: Arc<parking_lot::Mutex<EvictionEpochState>>,
}

impl TenantEvictionEpochs {
    pub(super) fn new() -> Self {
        let cap = std::num::NonZeroUsize::new(EVICTION_EPOCH_CACHE_ENTRIES)
            .expect("eviction epoch cache entry cap must be non-zero");
        Self {
            state: Arc::new(parking_lot::Mutex::new(EvictionEpochState {
                by_tenant: lru::LruCache::new(cap),
                pinned_by_tenant: HashMap::new(),
                floor: 0,
                next: 1,
                by_index: lru::LruCache::new(cap),
                pinned_by_index: HashMap::new(),
                index_floor: 0,
                next_index: 1,
            })),
        }
    }

    pub(super) fn epoch_of(&self, tenant: &str) -> u64 {
        let state = self.state.lock();
        state.tenant_epoch_locked(tenant)
    }

    pub(super) fn epoch_of_index(&self, id: &IndexId) -> (u64, u64) {
        let state = self.state.lock();
        (
            state.tenant_epoch_locked(&id.tenant),
            state.index_epoch_locked(id),
        )
    }

    pub(super) fn pin_index_epoch(&self, id: &IndexId) -> (PinnedIndexEpochGuard, (u64, u64)) {
        let mut state = self.state.lock();
        let tenant_ep = state.tenant_epoch_locked(&id.tenant);
        match state.pinned_by_tenant.get_mut(&id.tenant) {
            Some((count, _)) => *count += 1,
            None => {
                state
                    .pinned_by_tenant
                    .insert(id.tenant.clone(), (1, tenant_ep));
            }
        }
        let index_ep = state.index_epoch_locked(id);
        match state.pinned_by_index.get_mut(id) {
            Some((count, _)) => *count += 1,
            None => {
                state.pinned_by_index.insert(id.clone(), (1, index_ep));
            }
        }
        let pair = (
            state.tenant_epoch_locked(&id.tenant),
            state.index_epoch_locked(id),
        );
        drop(state);
        (
            PinnedIndexEpochGuard {
                epochs: self.clone(),
                id: id.clone(),
            },
            pair,
        )
    }

    fn unpin_index_epoch(&self, id: &IndexId) {
        let mut state = self.state.lock();
        if let Some((count, _)) = state.pinned_by_tenant.get_mut(&id.tenant) {
            *count -= 1;
            if *count == 0 {
                let (_, final_ep) = state
                    .pinned_by_tenant
                    .remove(&id.tenant)
                    .expect("checked pinned tenant epoch");
                if final_ep > state.floor
                    && state.by_tenant.peek(&id.tenant).is_none()
                    && let Some((evicted_tenant, evicted_epoch)) =
                        state.by_tenant.push(id.tenant.clone(), final_ep)
                    && evicted_tenant != id.tenant
                {
                    state.floor = state.floor.max(evicted_epoch);
                }
            }
        }
        if let Some((count, _)) = state.pinned_by_index.get_mut(id) {
            *count -= 1;
            if *count == 0 {
                let (_, final_ep) = state
                    .pinned_by_index
                    .remove(id)
                    .expect("checked pinned index epoch");
                if final_ep > state.index_floor
                    && state.by_index.peek(id).is_none()
                    && let Some((evicted_id, evicted_epoch)) =
                        state.by_index.push(id.clone(), final_ep)
                    && evicted_id != *id
                {
                    state.index_floor = state.index_floor.max(evicted_epoch);
                }
            }
        }
    }

    pub(super) fn bump_tenant(&self, tenant: &str) -> u64 {
        let mut state = self.state.lock();
        let epoch = state.next;
        state.next = state.next.saturating_add(1);
        if let Some((_, pinned)) = state.pinned_by_tenant.get_mut(tenant) {
            *pinned = epoch;
        }
        if let Some((evicted_tenant, evicted_epoch)) =
            state.by_tenant.push(tenant.to_owned(), epoch)
            && evicted_tenant != tenant
        {
            state.floor = state.floor.max(evicted_epoch);
        }
        epoch
    }

    pub(super) fn bump_indexes_preserving(&self, retired: &[&IndexId], preserved: &[&IndexId]) {
        if retired.is_empty() {
            return;
        }
        let retired_set: HashSet<&IndexId> = retired.iter().copied().collect();
        let mut seen_preserved: HashSet<&IndexId> = HashSet::with_capacity(preserved.len());
        let mut state = self.state.lock();
        let mut preserved_epochs: Vec<(IndexId, u64)> = Vec::with_capacity(preserved.len());
        for &p in preserved {
            if !retired_set.contains(p) && seen_preserved.insert(p) {
                let p_epoch = state.index_epoch_locked(p);
                preserved_epochs.push((p.clone(), p_epoch));
            }
        }
        for &id in &retired_set {
            let epoch = state.next_index;
            state.next_index = state.next_index.saturating_add(1);
            if let Some((_, pinned)) = state.pinned_by_index.get_mut(id) {
                *pinned = epoch;
            }
            if let Some((evicted_id, evicted_epoch)) = state.by_index.push(id.clone(), epoch)
                && evicted_id != *id
            {
                state.index_floor = state.index_floor.max(evicted_epoch);
            }
        }
        for (p_id, p_epoch) in preserved_epochs {
            if let Some((evicted_id, evicted_epoch)) = state.by_index.push(p_id.clone(), p_epoch)
                && evicted_id != p_id
            {
                state.index_floor = state.index_floor.max(evicted_epoch);
            }
        }
    }

    pub(super) fn bump_all(&self) -> u64 {
        let mut state = self.state.lock();
        let epoch = state.next;
        state.next = state.next.saturating_add(1);
        state.by_tenant.clear();
        state.floor = epoch;
        for (_, pinned) in state.pinned_by_tenant.values_mut() {
            *pinned = epoch;
        }
        let idx_epoch = state.next_index;
        state.next_index = state.next_index.saturating_add(1);
        state.by_index.clear();
        state.index_floor = idx_epoch;
        for (_, pinned) in state.pinned_by_index.values_mut() {
            *pinned = idx_epoch;
        }
        epoch
    }
}

#[cfg(feature = "lexical-search")]
const TEXT_INDEX_CACHE_MAX_BYTES: usize = 32 * 1024 * 1024;
#[cfg(feature = "lexical-search")]
const TEXT_INDEX_CACHE_MAX_ENTRIES: usize = 256;

#[cfg(feature = "lexical-search")]
pub(crate) trait TenantScopedKey {
    fn tenant(&self) -> &str;
    fn index_id(&self) -> &IndexId;
}

#[cfg(feature = "lexical-search")]
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct TextIndexCacheKey {
    pub(crate) index: IndexId,
    pub(crate) cursor: u64,
    pub(crate) schema: IndexSchema,
    pub(crate) manifest: Option<(ObjectRef, u64)>,
    pub(crate) wal_digest: [u8; 32],
}

#[cfg(feature = "lexical-search")]
impl TenantScopedKey for TextIndexCacheKey {
    fn tenant(&self) -> &str {
        &self.index.tenant
    }

    fn index_id(&self) -> &IndexId {
        &self.index
    }
}

#[cfg(feature = "lexical-search")]
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct BaseTextIndexCacheKey {
    pub(crate) index: IndexId,
    pub(crate) schema: IndexSchema,
    pub(crate) manifest: ManifestRef,
}

#[cfg(feature = "lexical-search")]
impl TenantScopedKey for BaseTextIndexCacheKey {
    fn tenant(&self) -> &str {
        &self.index.tenant
    }

    fn index_id(&self) -> &IndexId {
        &self.index
    }
}

#[cfg(feature = "lexical-search")]
impl TextIndexCacheKey {
    pub(crate) fn for_snapshot(id: &IndexId, snapshot: &Snapshot) -> Self {
        let mut hasher = Sha256::new();
        hasher.update((snapshot.wal.len() as u64).to_le_bytes());
        for wal in &snapshot.wal {
            hasher.update((wal.object.key.len() as u64).to_le_bytes());
            hasher.update(wal.object.key.as_bytes());
            hasher.update((wal.object.sha256.len() as u64).to_le_bytes());
            hasher.update(wal.object.sha256.as_bytes());
            hasher.update(wal.object.bytes.to_le_bytes());
            hasher.update(wal.token.first_sequence.to_le_bytes());
            hasher.update(wal.token.last_sequence.to_le_bytes());
            hasher.update((wal.digest.len() as u64).to_le_bytes());
            hasher.update(wal.digest.as_bytes());
        }
        Self {
            index: id.clone(),
            cursor: snapshot.cursor,
            schema: snapshot.schema.clone(),
            manifest: snapshot
                .manifest
                .as_ref()
                .map(|m| (m.object.clone(), m.indexed_through)),
            wal_digest: hasher.finalize().into(),
        }
    }
}

#[cfg(feature = "lexical-search")]
struct CachedTextIndex {
    index: Arc<TextIndex>,
}

#[cfg(feature = "lexical-search")]
#[derive(Clone)]
pub(crate) struct TextIndexCache<K> {
    state: Arc<parking_lot::Mutex<TextIndexCacheState<K>>>,
    epochs: TenantEvictionEpochs,
}

#[cfg(feature = "lexical-search")]
const INFLIGHT_TEXT_GATE_PRUNE_THRESHOLD: usize = 64;

#[cfg(feature = "lexical-search")]
struct TextIndexCacheState<K> {
    entries: lru::LruCache<K, CachedTextIndex>,
    /// Tracks unique `Arc<TextIndex>` allocations as `ptr -> (refcount, charged_bytes)`
    /// so aliased keys sharing one `Arc` are charged to `used_bytes` exactly once.
    arc_accounting: HashMap<usize, (usize, usize)>,
    used_bytes: usize,
    max_bytes: usize,
    inflight: HashMap<K, std::sync::Weak<tokio::sync::Mutex<()>>>,
}

#[cfg(feature = "lexical-search")]
impl<K: Eq + std::hash::Hash> TextIndexCacheState<K> {
    fn add_arc_charge(&mut self, ptr: usize, bytes: usize) -> bool {
        if let Some((count, _)) = self.arc_accounting.get_mut(&ptr) {
            *count += 1;
            false
        } else {
            self.arc_accounting.insert(ptr, (1, bytes));
            self.used_bytes = self.used_bytes.saturating_add(bytes);
            true
        }
    }

    fn release_arc_charge(&mut self, ptr: usize) {
        let should_remove = match self.arc_accounting.get_mut(&ptr) {
            Some((count, _)) => {
                *count -= 1;
                *count == 0
            }
            None => {
                debug_assert!(false, "arc_accounting missing entry for cached TextIndex");
                false
            }
        };
        if should_remove && let Some((_, charged_bytes)) = self.arc_accounting.remove(&ptr) {
            self.used_bytes = self.used_bytes.saturating_sub(charged_bytes);
        }
    }

    fn pop_entry(&mut self, key: &K) -> Option<CachedTextIndex> {
        let entry = self.entries.pop(key)?;
        self.release_arc_charge(Arc::as_ptr(&entry.index) as usize);
        Some(entry)
    }

    fn pop_lru_entry(&mut self) -> Option<(K, CachedTextIndex)> {
        let (key, entry) = self.entries.pop_lru()?;
        self.release_arc_charge(Arc::as_ptr(&entry.index) as usize);
        Some((key, entry))
    }
}

#[cfg(feature = "lexical-search")]
impl<K: TenantScopedKey + Clone + Eq + std::hash::Hash> TextIndexCache<K> {
    pub(super) fn with_epochs(epochs: TenantEvictionEpochs) -> Self {
        Self {
            state: Arc::new(parking_lot::Mutex::new(TextIndexCacheState {
                entries: lru::LruCache::new(
                    std::num::NonZeroUsize::new(TEXT_INDEX_CACHE_MAX_ENTRIES)
                        .expect("text index cache entry cap must be non-zero"),
                ),
                arc_accounting: HashMap::new(),
                used_bytes: 0,
                max_bytes: TEXT_INDEX_CACHE_MAX_BYTES,
                inflight: HashMap::new(),
            })),
            epochs,
        }
    }

    pub(crate) fn set_max_bytes(&self, max_bytes: usize) {
        let mut state = self.state.lock();
        state.max_bytes = max_bytes.max(1);
        while state.used_bytes > state.max_bytes {
            if state.pop_lru_entry().is_none() {
                break;
            }
        }
    }

    pub(crate) fn pin_index_epoch(&self, id: &IndexId) -> (PinnedIndexEpochGuard, (u64, u64)) {
        self.epochs.pin_index_epoch(id)
    }

    pub(crate) fn is_epoch_current(&self, id: &IndexId, expected_epoch: (u64, u64)) -> bool {
        self.epochs.epoch_of_index(id) == expected_epoch
    }

    pub(crate) fn get(&self, key: &K) -> Option<Arc<TextIndex>> {
        self.state
            .lock()
            .entries
            .get(key)
            .map(|entry| entry.index.clone())
    }

    /// Return a per-key singleflight mutex shared by concurrent cold opens of the same cut.
    pub(crate) fn inflight_gate(&self, key: &K) -> Arc<tokio::sync::Mutex<()>> {
        let mut state = self.state.lock();
        if let Some(gate) = state.inflight.get(key).and_then(std::sync::Weak::upgrade) {
            return gate;
        }
        if state.inflight.len() >= INFLIGHT_TEXT_GATE_PRUNE_THRESHOLD {
            state
                .inflight
                .retain(|_, existing| existing.strong_count() > 0);
        }
        let gate = Arc::new(tokio::sync::Mutex::new(()));
        state.inflight.insert(key.clone(), Arc::downgrade(&gate));
        gate
    }

    pub(crate) fn has_inflight(&self, key: &K) -> bool {
        self.state
            .lock()
            .inflight
            .get(key)
            .is_some_and(|weak| weak.strong_count() > 0)
    }

    pub(crate) fn insert_if_epoch(
        &self,
        key: K,
        index: Arc<TextIndex>,
        expected_epoch: (u64, u64),
    ) -> bool {
        self.insert_if_epoch_and(key, index, expected_epoch, || true)
    }

    pub(crate) fn insert_if_epoch_and(
        &self,
        key: K,
        index: Arc<TextIndex>,
        expected_epoch: (u64, u64),
        should_commit: impl FnOnce() -> bool,
    ) -> bool {
        let bytes = index.estimated_bytes();
        let ptr = Arc::as_ptr(&index) as usize;
        let mut state = self.state.lock();
        let effective_bytes = state
            .arc_accounting
            .get(&ptr)
            .map_or(bytes, |&(_, charged)| charged);
        if effective_bytes > state.max_bytes {
            return false;
        }
        if self.epochs.epoch_of_index(key.index_id()) != expected_epoch || !should_commit() {
            return false;
        }
        let _ = state.pop_entry(&key);
        let max_bytes = state.max_bytes;
        loop {
            let incremental_bytes = if state.arc_accounting.contains_key(&ptr) {
                0
            } else {
                effective_bytes
            };
            let over_bytes = state.used_bytes.saturating_add(incremental_bytes) > max_bytes;
            let over_entries = state.entries.len() >= TEXT_INDEX_CACHE_MAX_ENTRIES;
            if (!over_bytes && !over_entries) || state.pop_lru_entry().is_none() {
                break;
            }
        }
        state.add_arc_charge(ptr, effective_bytes);
        state.entries.put(key, CachedTextIndex { index });
        true
    }

    fn evict_matching(&self, predicate: impl Fn(&K) -> bool) -> usize {
        let mut state = self.state.lock();
        let keys: Vec<_> = state
            .entries
            .iter()
            .filter(|&(k, _)| predicate(k))
            .map(|(k, _)| k.clone())
            .collect();
        let mut removed = 0;
        for key in keys {
            if state.pop_entry(&key).is_some() {
                removed += 1;
            }
        }
        removed
    }

    pub(super) fn evict_tenant(&self, tenant: &str) -> usize {
        self.evict_matching(|key| key.tenant() == tenant)
    }

    pub(super) fn evict_indexes(&self, ids: &HashSet<&IndexId>) -> usize {
        if ids.is_empty() {
            return 0;
        }
        self.evict_matching(|key| ids.contains(&key.index_id()))
    }

    pub(super) fn clear(&self) {
        let mut state = self.state.lock();
        state.entries.clear();
        state.arc_accounting.clear();
        state.used_bytes = 0;
        state.inflight.retain(|_, weak| weak.strong_count() > 0);
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.state.lock().entries.len()
    }

    #[cfg(test)]
    pub(crate) fn max_bytes(&self) -> usize {
        self.state.lock().max_bytes
    }

    #[cfg(test)]
    pub(crate) fn used_bytes(&self) -> usize {
        self.state.lock().used_bytes
    }
}

#[cfg(feature = "lexical-search")]
pub(crate) const LEXICAL_DELTA_OVERLAY_CACHE_MAX_BYTES: usize = 16 * 1024 * 1024;
#[cfg(feature = "lexical-search")]
const LEXICAL_DELTA_OVERLAY_CACHE_MAX_ENTRIES: usize = 256;

/// Cache key scoped to one immutable lexical delta checkpoint manifest.
/// Never key solely by `pack_identity`, because distinct delta generations share packs.
#[cfg(feature = "lexical-search")]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct LexicalDeltaOverlayKey {
    pub(crate) index: IndexId,
    pub(crate) schema: IndexSchema,
    pub(crate) manifest: ManifestRef,
}

#[cfg(feature = "lexical-search")]
impl TenantScopedKey for LexicalDeltaOverlayKey {
    fn tenant(&self) -> &str {
        &self.index.tenant
    }

    fn index_id(&self) -> &IndexId {
        &self.index
    }
}

/// Tracks bytes for an evicted overlay entry while in-flight readers still hold its `Arc`.
#[cfg(feature = "lexical-search")]
struct ResidentOverlayLease {
    bytes: usize,
    evicted: AtomicBool,
    pinned_evicted_bytes: Arc<AtomicUsize>,
}

#[cfg(feature = "lexical-search")]
impl ResidentOverlayLease {
    fn new(bytes: usize, pinned_evicted_bytes: Arc<AtomicUsize>) -> Self {
        Self {
            bytes,
            evicted: AtomicBool::new(false),
            pinned_evicted_bytes,
        }
    }

    fn mark_evicted(&self) {
        self.pinned_evicted_bytes
            .fetch_add(self.bytes, Ordering::AcqRel);
        self.evicted.store(true, Ordering::Release);
    }
}

#[cfg(feature = "lexical-search")]
impl Drop for ResidentOverlayLease {
    fn drop(&mut self) {
        if self.evicted.load(Ordering::Acquire) {
            self.pinned_evicted_bytes
                .fetch_sub(self.bytes, Ordering::AcqRel);
        }
    }
}

/// Immutable decoded L1 delta overlay cached independently of `decoded_wal_batch_budget`.
/// Never stores a transient `WalBatchReservation`.
#[cfg(feature = "lexical-search")]
pub(crate) struct CachedLexicalDeltaOverlay {
    pub(crate) superseded: BTreeSet<String>,
    pub(crate) upserts: BTreeMap<String, VersionedDocument>,
    pub(crate) estimated_bytes: usize,
    lease: Option<ResidentOverlayLease>,
}

#[cfg(feature = "lexical-search")]
pub(crate) enum OverlayInsertResult {
    Cached(Arc<CachedLexicalDeltaOverlay>),
    Bypassed {
        superseded: BTreeSet<String>,
        upserts: BTreeMap<String, VersionedDocument>,
    },
}

#[cfg(feature = "lexical-search")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LexicalDeltaOverlayStats {
    pub(crate) entries: usize,
    pub(crate) resident_bytes: usize,
    pub(crate) pinned_evicted_bytes: usize,
    pub(crate) max_bytes: usize,
    pub(crate) hits: u64,
    pub(crate) misses: u64,
    pub(crate) inserts: u64,
    pub(crate) evictions: u64,
    pub(crate) bypassed_oversized: u64,
    pub(crate) bypassed_epoch_mismatch: u64,
}

#[cfg(feature = "lexical-search")]
struct LexicalDeltaOverlayCacheState {
    entries: lru::LruCache<LexicalDeltaOverlayKey, Arc<CachedLexicalDeltaOverlay>>,
    resident_bytes: usize,
    pinned_evicted_bytes: Arc<AtomicUsize>,
    max_bytes: usize,
    inflight: HashMap<LexicalDeltaOverlayKey, std::sync::Weak<tokio::sync::Mutex<()>>>,
    hits: u64,
    misses: u64,
    inserts: u64,
    evictions: u64,
    bypassed_oversized: u64,
    bypassed_epoch_mismatch: u64,
}

#[cfg(feature = "lexical-search")]
impl LexicalDeltaOverlayCacheState {
    fn detach_entry(
        &mut self,
        entry: Arc<CachedLexicalDeltaOverlay>,
    ) -> Arc<CachedLexicalDeltaOverlay> {
        self.resident_bytes = self.resident_bytes.saturating_sub(entry.estimated_bytes);
        self.evictions = self.evictions.saturating_add(1);
        // Only the cache can clone `entry` out of `entries`, and `state` is held here,
        // so `strong_count > 1` iff at least one external reader holds a live clone.
        if Arc::strong_count(&entry) > 1
            && let Some(lease) = &entry.lease
        {
            lease.mark_evicted();
        }
        entry
    }
}

/// Bounded LRU cache of immutable decoded lexical delta overlays with epoch fencing,
/// per-key singleflight coordination, and resident vs. pinned-evicted byte accounting.
#[cfg(feature = "lexical-search")]
#[derive(Clone)]
pub(crate) struct LexicalDeltaOverlayCache {
    state: Arc<parking_lot::Mutex<LexicalDeltaOverlayCacheState>>,
    epochs: TenantEvictionEpochs,
}

#[cfg(feature = "lexical-search")]
impl LexicalDeltaOverlayCache {
    pub(crate) fn with_epochs(epochs: TenantEvictionEpochs) -> Self {
        Self::with_max_bytes(epochs, LEXICAL_DELTA_OVERLAY_CACHE_MAX_BYTES)
    }

    pub(crate) fn with_max_bytes(epochs: TenantEvictionEpochs, max_bytes: usize) -> Self {
        Self {
            state: Arc::new(parking_lot::Mutex::new(LexicalDeltaOverlayCacheState {
                entries: lru::LruCache::new(
                    std::num::NonZeroUsize::new(LEXICAL_DELTA_OVERLAY_CACHE_MAX_ENTRIES)
                        .expect("lexical delta overlay cache entry cap must be non-zero"),
                ),
                resident_bytes: 0,
                pinned_evicted_bytes: Arc::new(AtomicUsize::new(0)),
                max_bytes,
                inflight: HashMap::new(),
                hits: 0,
                misses: 0,
                inserts: 0,
                evictions: 0,
                bypassed_oversized: 0,
                bypassed_epoch_mismatch: 0,
            })),
            epochs,
        }
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.state.lock().max_bytes > 0
    }

    pub(crate) fn set_max_bytes(&self, max_bytes: usize) {
        let mut evicted = Vec::new();
        {
            let mut state = self.state.lock();
            state.max_bytes = max_bytes;
            while state.resident_bytes > state.max_bytes {
                let Some((_, entry)) = state.entries.pop_lru() else {
                    break;
                };
                evicted.push(state.detach_entry(entry));
            }
        }
        drop(evicted);
    }

    #[cfg(test)]
    pub(crate) fn pin_index_epoch(&self, id: &IndexId) -> (PinnedIndexEpochGuard, (u64, u64)) {
        self.epochs.pin_index_epoch(id)
    }

    #[cfg(test)]
    pub(crate) fn is_epoch_current(&self, id: &IndexId, expected_epoch: (u64, u64)) -> bool {
        self.epochs.epoch_of_index(id) == expected_epoch
    }

    pub(crate) fn get(
        &self,
        key: &LexicalDeltaOverlayKey,
    ) -> Option<Arc<CachedLexicalDeltaOverlay>> {
        let mut state = self.state.lock();
        if let Some(entry) = state.entries.get(key).cloned() {
            state.hits = state.hits.saturating_add(1);
            Some(entry)
        } else {
            state.misses = state.misses.saturating_add(1);
            None
        }
    }

    /// Double-check lookup after acquiring `inflight_gate`; increments `hits` on hit
    /// without double-counting `misses` if still absent.
    pub(crate) fn get_if_present(
        &self,
        key: &LexicalDeltaOverlayKey,
    ) -> Option<Arc<CachedLexicalDeltaOverlay>> {
        let mut state = self.state.lock();
        if let Some(entry) = state.entries.get(key).cloned() {
            state.hits = state.hits.saturating_add(1);
            Some(entry)
        } else {
            None
        }
    }

    pub(crate) fn inflight_gate(
        &self,
        key: &LexicalDeltaOverlayKey,
    ) -> Arc<tokio::sync::Mutex<()>> {
        let mut state = self.state.lock();
        if let Some(gate) = state.inflight.get(key).and_then(std::sync::Weak::upgrade) {
            return gate;
        }
        if state.inflight.len() >= INFLIGHT_TEXT_GATE_PRUNE_THRESHOLD {
            state
                .inflight
                .retain(|_, existing| existing.strong_count() > 0);
        }
        let gate = Arc::new(tokio::sync::Mutex::new(()));
        state.inflight.insert(key.clone(), Arc::downgrade(&gate));
        gate
    }

    pub(crate) fn insert_if_epoch(
        &self,
        key: LexicalDeltaOverlayKey,
        superseded: BTreeSet<String>,
        upserts: BTreeMap<String, VersionedDocument>,
        estimated_bytes: usize,
        expected_epoch: (u64, u64),
    ) -> OverlayInsertResult {
        self.insert_if_epoch_and(
            key,
            superseded,
            upserts,
            estimated_bytes,
            expected_epoch,
            || true,
        )
    }

    pub(crate) fn insert_if_epoch_and(
        &self,
        key: LexicalDeltaOverlayKey,
        superseded: BTreeSet<String>,
        upserts: BTreeMap<String, VersionedDocument>,
        estimated_bytes: usize,
        expected_epoch: (u64, u64),
        should_commit: impl FnOnce() -> bool,
    ) -> OverlayInsertResult {
        let mut evicted = Vec::new();
        let outcome = {
            let mut state = self.state.lock();
            if state.max_bytes == 0 || estimated_bytes > state.max_bytes {
                state.bypassed_oversized = state.bypassed_oversized.saturating_add(1);
                OverlayInsertResult::Bypassed {
                    superseded,
                    upserts,
                }
            } else if self.epochs.epoch_of_index(key.index_id()) != expected_epoch
                || !should_commit()
            {
                state.bypassed_epoch_mismatch = state.bypassed_epoch_mismatch.saturating_add(1);
                OverlayInsertResult::Bypassed {
                    superseded,
                    upserts,
                }
            } else {
                if let Some(prev) = state.entries.pop(&key) {
                    evicted.push(state.detach_entry(prev));
                }
                let max_bytes = state.max_bytes;
                while state.resident_bytes.saturating_add(estimated_bytes) > max_bytes
                    || state.entries.len() >= LEXICAL_DELTA_OVERLAY_CACHE_MAX_ENTRIES
                {
                    let Some((_, victim)) = state.entries.pop_lru() else {
                        break;
                    };
                    evicted.push(state.detach_entry(victim));
                }
                let lease = ResidentOverlayLease::new(
                    estimated_bytes,
                    Arc::clone(&state.pinned_evicted_bytes),
                );
                let entry = Arc::new(CachedLexicalDeltaOverlay {
                    superseded,
                    upserts,
                    estimated_bytes,
                    lease: Some(lease),
                });
                state.resident_bytes = state.resident_bytes.saturating_add(estimated_bytes);
                state.inserts = state.inserts.saturating_add(1);
                state.entries.put(key, Arc::clone(&entry));
                OverlayInsertResult::Cached(entry)
            }
        };
        drop(evicted);
        outcome
    }

    fn evict_matching(&self, predicate: impl Fn(&LexicalDeltaOverlayKey) -> bool) -> usize {
        let mut evicted = Vec::new();
        {
            let mut state = self.state.lock();
            let keys: Vec<_> = state
                .entries
                .iter()
                .filter(|&(k, _)| predicate(k))
                .map(|(k, _)| k.clone())
                .collect();
            for key in keys {
                if let Some(entry) = state.entries.pop(&key) {
                    evicted.push(state.detach_entry(entry));
                }
            }
        }
        let count = evicted.len();
        drop(evicted);
        count
    }

    pub(crate) fn evict_tenant(&self, tenant: &str) -> usize {
        self.evict_matching(|key| key.tenant() == tenant)
    }

    pub(crate) fn evict_indexes(&self, ids: &HashSet<&IndexId>) -> usize {
        if ids.is_empty() {
            return 0;
        }
        self.evict_matching(|key| ids.contains(&key.index_id()))
    }

    pub(crate) fn clear(&self) {
        let mut evicted = Vec::new();
        {
            let mut state = self.state.lock();
            while let Some((_, entry)) = state.entries.pop_lru() {
                evicted.push(state.detach_entry(entry));
            }
            state.inflight.retain(|_, weak| weak.strong_count() > 0);
        }
        drop(evicted);
    }

    pub(crate) fn stats(&self) -> LexicalDeltaOverlayStats {
        let state = self.state.lock();
        LexicalDeltaOverlayStats {
            entries: state.entries.len(),
            resident_bytes: state.resident_bytes,
            pinned_evicted_bytes: state.pinned_evicted_bytes.load(Ordering::Acquire),
            max_bytes: state.max_bytes,
            hits: state.hits,
            misses: state.misses,
            inserts: state.inserts,
            evictions: state.evictions,
            bypassed_oversized: state.bypassed_oversized,
            bypassed_epoch_mismatch: state.bypassed_epoch_mismatch,
        }
    }
}

impl Engine {
    #[cfg(feature = "lexical-search")]
    pub(crate) fn active_lexical_cache_dir(&self) -> Option<&std::path::Path> {
        self.ram_cache_enabled
            .then_some(self.lexical_cache_dir.as_deref())
            .flatten()
    }
}

#[cfg(all(test, feature = "lexical-search"))]
mod tests {
    use super::*;
    use crate::model::{Document, FORMAT_VERSION, Metric, VersionedDocument};
    use std::collections::BTreeMap;

    fn tiny_text_index(tag: usize) -> Arc<TextIndex> {
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Cosine,
        };
        let records = BTreeMap::from([(
            format!("k-{tag}"),
            VersionedDocument {
                sequence: 1,
                document: Document {
                    key: format!("k-{tag}"),
                    vector: vec![1.0, 0.0],
                    metadata: BTreeMap::new(),
                    text: Some(format!("shard {tag} distributed vector search token_{tag}")),
                },
            },
        )]);
        Arc::new(TextIndex::build(&schema, &records).unwrap())
    }

    #[test]
    fn set_max_bytes_scales_above_16_entries_and_evicts_lru_when_lowered() {
        let epochs = TenantEvictionEpochs::new();
        let cache: TextIndexCache<TextIndexCacheKey> = TextIndexCache::with_epochs(epochs.clone());
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Cosine,
        };

        let sample = tiny_text_index(0);
        let entry_bytes = sample.estimated_bytes();
        assert!(entry_bytes > 0);
        cache.set_max_bytes(entry_bytes * 64);

        // Insert 40 shards (> old cap of 16) and verify all 40 stay resident.
        let mut keys = Vec::with_capacity(40);
        for shard in 0..40usize {
            let id = IndexId {
                tenant: "tenant-a".into(),
                index: format!("shard-{shard:03}"),
            };
            let snap = Snapshot {
                wal_floor: 0,
                cursor: shard as u64 + 1,
                manifest: None,
                slot_cut: None,
                wal: Vec::new(),
                schema: schema.clone(),
            };
            let epoch = epochs.epoch_of_index(&id);
            let key = TextIndexCacheKey::for_snapshot(&id, &snap);
            assert!(cache.insert_if_epoch(key.clone(), tiny_text_index(shard), epoch));
            keys.push(key);
        }
        assert_eq!(cache.len(), 40);
        assert!(cache.get(&keys[0]).is_some());
        assert!(cache.get(&keys[39]).is_some());

        // Lowering max_bytes must immediately evict LRU entries down to the new byte ceiling.
        let low_limit = entry_bytes * 8;
        cache.set_max_bytes(low_limit);
        assert!(cache.used_bytes() <= low_limit);
        assert!(cache.len() <= 8);
    }

    #[test]
    fn aliased_arc_entries_are_charged_once_and_released_on_last_removal() {
        let epochs = TenantEvictionEpochs::new();
        let cache: TextIndexCache<TextIndexCacheKey> = TextIndexCache::with_epochs(epochs.clone());
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Cosine,
        };
        let make_key = |tenant: &str, cursor: u64| {
            let id = IndexId {
                tenant: tenant.into(),
                index: "idx".into(),
            };
            let snap = Snapshot {
                wal_floor: 0,
                cursor,
                manifest: None,
                slot_cut: None,
                wal: Vec::new(),
                schema: schema.clone(),
            };
            (
                epochs.epoch_of_index(&id),
                TextIndexCacheKey::for_snapshot(&id, &snap),
            )
        };

        let shared = tiny_text_index(1);
        let shared_ptr = Arc::as_ptr(&shared) as usize;
        let entry_bytes = shared.estimated_bytes();
        let other = tiny_text_index(2);
        let other_bytes = other.estimated_bytes();
        let (ep_a, key_a) = make_key("tenant-a", 1);
        let (ep_b, key_b) = make_key("tenant-b", 2);

        // (a) Alias insertion under max_bytes == entry_bytes keeps both keys live and charges once.
        cache.set_max_bytes(entry_bytes);
        assert!(cache.insert_if_epoch(key_a.clone(), shared.clone(), ep_a));
        assert!(cache.insert_if_epoch(key_b.clone(), shared.clone(), ep_b));
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.used_bytes(), entry_bytes);
        assert!(cache.get(&key_a).is_some());
        assert!(cache.get(&key_b).is_some());
        {
            let state = cache.state.lock();
            assert_eq!(state.arc_accounting.len(), 1);
            assert_eq!(
                state.arc_accounting.get(&shared_ptr),
                Some(&(2, entry_bytes))
            );
        }

        // (b) Evicting the first alias keeps used_bytes at entry_bytes; removing the second drops to 0.
        assert_eq!(cache.evict_tenant("tenant-a"), 1);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.used_bytes(), entry_bytes);
        assert!(cache.get(&key_a).is_none());
        assert!(cache.get(&key_b).is_some());
        assert_eq!(
            cache.state.lock().arc_accounting.get(&shared_ptr),
            Some(&(1, entry_bytes))
        );

        assert_eq!(cache.evict_tenant("tenant-b"), 1);
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.used_bytes(), 0);
        assert!(cache.state.lock().arc_accounting.is_empty());

        // (c) Replacing one alias with a distinct Arc updates used_bytes accurately.
        cache.set_max_bytes(entry_bytes + other_bytes);
        assert!(cache.insert_if_epoch(key_a.clone(), shared.clone(), ep_a));
        assert!(cache.insert_if_epoch(key_b.clone(), shared.clone(), ep_b));
        assert_eq!(cache.used_bytes(), entry_bytes);

        assert!(cache.insert_if_epoch(key_a.clone(), other.clone(), ep_a));
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.used_bytes(), entry_bytes + other_bytes);
        assert!(Arc::ptr_eq(&cache.get(&key_a).unwrap(), &other));
        assert!(Arc::ptr_eq(&cache.get(&key_b).unwrap(), &shared));
        assert_eq!(cache.state.lock().arc_accounting.len(), 2);

        // Replacing the sole remaining alias of `shared` with the same `other` Arc drops shared's charge.
        assert!(cache.insert_if_epoch(key_b.clone(), other.clone(), ep_b));
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.used_bytes(), other_bytes);
        assert_eq!(cache.state.lock().arc_accounting.len(), 1);

        // (d) clear() resets arc_accounting and used_bytes to 0.
        cache.clear();
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.used_bytes(), 0);
        assert!(cache.state.lock().arc_accounting.is_empty());
    }

    #[test]
    fn set_max_bytes_continues_evicting_past_live_alias_until_unique_arc_freed() {
        let epochs = TenantEvictionEpochs::new();
        let cache: TextIndexCache<TextIndexCacheKey> = TextIndexCache::with_epochs(epochs.clone());
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Cosine,
        };
        let make_key = |cursor: u64| {
            let id = IndexId {
                tenant: "tenant-a".into(),
                index: "idx".into(),
            };
            let snap = Snapshot {
                wal_floor: 0,
                cursor,
                manifest: None,
                slot_cut: None,
                wal: Vec::new(),
                schema: schema.clone(),
            };
            (
                epochs.epoch_of_index(&id),
                TextIndexCacheKey::for_snapshot(&id, &snap),
            )
        };

        let shared = tiny_text_index(10);
        let other = tiny_text_index(11);
        let shared_bytes = shared.estimated_bytes();
        let other_bytes = other.estimated_bytes();
        let (ep1, k1) = make_key(1);
        let (ep2, k2) = make_key(2);
        let (ep3, k3) = make_key(3);

        cache.set_max_bytes(shared_bytes + other_bytes);
        // LRU order (oldest -> newest): k1 (shared), k2 (other), k3 (shared).
        assert!(cache.insert_if_epoch(k1.clone(), shared.clone(), ep1));
        assert!(cache.insert_if_epoch(k2.clone(), other.clone(), ep2));
        assert!(cache.insert_if_epoch(k3.clone(), shared.clone(), ep3));
        assert_eq!(cache.len(), 3);
        assert_eq!(cache.used_bytes(), shared_bytes + other_bytes);

        // Lowering max_bytes to shared_bytes evicts k1 (frees 0) then k2 (frees other_bytes).
        cache.set_max_bytes(shared_bytes);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.used_bytes(), shared_bytes);
        assert!(cache.get(&k1).is_none());
        assert!(cache.get(&k2).is_none());
        assert!(cache.get(&k3).is_some());
        assert_eq!(cache.state.lock().arc_accounting.len(), 1);
    }

    fn overlay_key(tenant: &str, generation: u64, sha: &str) -> LexicalDeltaOverlayKey {
        LexicalDeltaOverlayKey {
            index: IndexId {
                tenant: tenant.into(),
                index: "idx".into(),
            },
            schema: IndexSchema {
                version: FORMAT_VERSION,
                dimension: 2,
                metric: Metric::Cosine,
            },
            manifest: ManifestRef {
                format_version: 16,
                generation,
                indexed_through: generation * 10,
                object: ObjectRef {
                    key: format!("v1/tenants/{tenant}/indexes/idx/manifests/{generation}"),
                    sha256: sha.into(),
                    bytes: 128,
                },
            },
        }
    }

    fn sample_overlay(tag: &str) -> (BTreeSet<String>, BTreeMap<String, VersionedDocument>) {
        let doc_key = format!("doc-{tag}");
        let superseded = BTreeSet::from([doc_key.clone()]);
        let upserts = BTreeMap::from([(
            doc_key.clone(),
            VersionedDocument {
                sequence: 1,
                document: Document {
                    key: doc_key,
                    vector: vec![1.0, 0.0],
                    metadata: BTreeMap::new(),
                    text: Some(format!("overlay token {tag}")),
                },
            },
        )]);
        (superseded, upserts)
    }

    #[test]
    fn lexical_delta_overlay_cache_tracks_pinned_evicted_bytes_until_last_reader_drops() {
        let epochs = TenantEvictionEpochs::new();
        let cache = LexicalDeltaOverlayCache::with_max_bytes(epochs.clone(), 100);
        let k1 = overlay_key("tenant-a", 1, "sha-1");
        let k2 = overlay_key("tenant-a", 2, "sha-2");
        let (_pin, ep) = cache.pin_index_epoch(&k1.index);

        let (sup1, ups1) = sample_overlay("gen1");
        let reader_a = match cache.insert_if_epoch(k1.clone(), sup1, ups1, 80, ep) {
            OverlayInsertResult::Cached(arc) => arc,
            OverlayInsertResult::Bypassed { .. } => panic!("gen1 should fit"),
        };
        assert_eq!(cache.stats().resident_bytes, 80);
        assert_eq!(cache.stats().pinned_evicted_bytes, 0);

        // Inserting gen2 (80 bytes) evicts gen1 while Reader A still holds `Arc` to gen1.
        let (sup2, ups2) = sample_overlay("gen2");
        let reader_b = match cache.insert_if_epoch(k2.clone(), sup2, ups2, 80, ep) {
            OverlayInsertResult::Cached(arc) => arc,
            OverlayInsertResult::Bypassed { .. } => panic!("gen2 should evict gen1 and fit"),
        };
        let mid = cache.stats();
        assert_eq!(mid.entries, 1);
        assert_eq!(mid.resident_bytes, 80);
        assert_eq!(mid.pinned_evicted_bytes, 80);
        assert_eq!(mid.evictions, 1);
        assert!(cache.get(&k1).is_none());
        assert!(cache.get(&k2).is_some());

        // Reader A still sees gen1 intact; Reader B sees gen2 intact.
        assert!(reader_a.upserts.contains_key("doc-gen1"));
        assert!(reader_b.upserts.contains_key("doc-gen2"));

        // Dropping Reader A returns pinned_evicted_bytes strictly to 0.
        drop(reader_a);
        let after_a = cache.stats();
        assert_eq!(after_a.resident_bytes, 80);
        assert_eq!(after_a.pinned_evicted_bytes, 0);

        // Evicting tenant while Reader B holds gen2 pins gen2 until Reader B drops.
        assert_eq!(cache.evict_tenant("tenant-a"), 1);
        assert_eq!(cache.stats().resident_bytes, 0);
        assert_eq!(cache.stats().pinned_evicted_bytes, 80);
        drop(reader_b);
        assert_eq!(cache.stats().pinned_evicted_bytes, 0);
        assert_eq!(cache.stats().entries, 0);
    }

    #[test]
    fn lexical_delta_overlay_cache_zero_and_tiny_max_bytes_bypass_cleanly() {
        let epochs = TenantEvictionEpochs::new();
        let zero_cache = LexicalDeltaOverlayCache::with_max_bytes(epochs.clone(), 0);
        let k1 = overlay_key("tenant-a", 1, "sha-1");
        let (_pin, ep) = zero_cache.pin_index_epoch(&k1.index);
        let (sup, ups) = sample_overlay("zero");
        match zero_cache.insert_if_epoch(k1.clone(), sup, ups, 64, ep) {
            OverlayInsertResult::Bypassed {
                superseded,
                upserts,
            } => {
                assert!(superseded.contains("doc-zero"));
                assert!(upserts.contains_key("doc-zero"));
            }
            OverlayInsertResult::Cached(_) => panic!("max_bytes=0 must bypass"),
        }
        assert!(!zero_cache.is_enabled());
        assert_eq!(zero_cache.stats().entries, 0);
        assert_eq!(zero_cache.stats().resident_bytes, 0);
        assert_eq!(zero_cache.stats().bypassed_oversized, 1);

        let tiny_cache = LexicalDeltaOverlayCache::with_max_bytes(epochs, 32);
        let (sup, ups) = sample_overlay("tiny");
        match tiny_cache.insert_if_epoch(k1, sup, ups, 64, ep) {
            OverlayInsertResult::Bypassed {
                superseded,
                upserts,
            } => {
                assert!(superseded.contains("doc-tiny"));
                assert!(upserts.contains_key("doc-tiny"));
            }
            OverlayInsertResult::Cached(_) => panic!("oversized entry must bypass"),
        }
        assert_eq!(tiny_cache.stats().entries, 0);
        assert_eq!(tiny_cache.stats().bypassed_oversized, 1);
    }

    #[test]
    fn lexical_delta_overlay_cache_fences_stale_epoch_and_evicts_by_index_and_clear() {
        let epochs = TenantEvictionEpochs::new();
        let default_cache = LexicalDeltaOverlayCache::with_epochs(epochs.clone());
        assert_eq!(
            default_cache.stats().max_bytes,
            LEXICAL_DELTA_OVERLAY_CACHE_MAX_BYTES
        );
        let cache = LexicalDeltaOverlayCache::with_max_bytes(epochs.clone(), 1024);
        let k_a = overlay_key("tenant-a", 1, "sha-a");
        let k_b = overlay_key("tenant-b", 1, "sha-b");
        let (_pin, ep_a) = cache.pin_index_epoch(&k_a.index);
        let (_pin_b, ep_b) = cache.pin_index_epoch(&k_b.index);
        assert!(cache.is_epoch_current(&k_a.index, ep_a));

        // Bump tenant-a mid-fill: insert with stale ep_a must bypass cleanly.
        epochs.bump_tenant("tenant-a");
        assert!(!cache.is_epoch_current(&k_a.index, ep_a));
        let (sup_a, ups_a) = sample_overlay("stale");
        assert!(matches!(
            cache.insert_if_epoch(k_a.clone(), sup_a, ups_a, 64, ep_a),
            OverlayInsertResult::Bypassed { .. }
        ));
        assert_eq!(cache.stats().bypassed_epoch_mismatch, 1);
        assert_eq!(cache.stats().entries, 0);

        // Fresh insert succeeds; evict_indexes removes only matching index; clear removes rest.
        let ep_a_fresh = epochs.epoch_of_index(&k_a.index);
        let (sup_a, ups_a) = sample_overlay("fresh-a");
        let (sup_b, ups_b) = sample_overlay("fresh-b");
        assert!(matches!(
            cache.insert_if_epoch(k_a.clone(), sup_a, ups_a, 64, ep_a_fresh),
            OverlayInsertResult::Cached(_)
        ));
        assert!(matches!(
            cache.insert_if_epoch(k_b.clone(), sup_b, ups_b, 64, ep_b),
            OverlayInsertResult::Cached(_)
        ));
        assert_eq!(cache.stats().entries, 2);

        let retired = HashSet::from([&k_a.index]);
        assert_eq!(cache.evict_indexes(&retired), 1);
        assert!(cache.get(&k_a).is_none());
        assert!(cache.get(&k_b).is_some());

        cache.clear();
        assert_eq!(cache.stats().entries, 0);
        assert_eq!(cache.stats().resident_bytes, 0);
        assert_eq!(cache.stats().pinned_evicted_bytes, 0);
    }
}
