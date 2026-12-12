use super::Engine;
#[cfg(feature = "lexical-search")]
use crate::{
    model::{IndexId, IndexSchema, ManifestRef, ObjectRef, Snapshot},
    text::TextIndex,
};
#[cfg(feature = "lexical-search")]
use sha2::{Digest, Sha256};
#[cfg(feature = "lexical-search")]
use std::collections::HashMap;
use std::sync::Arc;

const EVICTION_EPOCH_CACHE_ENTRIES: usize = 4_096;

struct EvictionEpochState {
    by_tenant: lru::LruCache<String, u64>,
    floor: u64,
    next: u64,
}

#[derive(Clone)]
pub(super) struct TenantEvictionEpochs {
    state: Arc<std::sync::Mutex<EvictionEpochState>>,
}

impl TenantEvictionEpochs {
    pub(super) fn new() -> Self {
        Self {
            state: Arc::new(std::sync::Mutex::new(EvictionEpochState {
                by_tenant: lru::LruCache::new(
                    std::num::NonZeroUsize::new(EVICTION_EPOCH_CACHE_ENTRIES)
                        .expect("eviction epoch cache entry cap must be non-zero"),
                ),
                floor: 0,
                next: 1,
            })),
        }
    }

    pub(super) fn epoch_of(&self, tenant: &str) -> u64 {
        let state = self.state.lock().expect("eviction epoch lock");
        state.by_tenant.peek(tenant).copied().unwrap_or(state.floor)
    }

    pub(super) fn bump_tenant(&self, tenant: &str) -> u64 {
        let mut state = self.state.lock().expect("eviction epoch lock");
        let epoch = state.next;
        state.next = state.next.saturating_add(1);
        if let Some((_, evicted_epoch)) = state.by_tenant.push(tenant.to_owned(), epoch) {
            state.floor = state.floor.max(evicted_epoch);
        }
        epoch
    }

    pub(super) fn bump_all(&self) -> u64 {
        let mut state = self.state.lock().expect("eviction epoch lock");
        let epoch = state.next;
        state.next = state.next.saturating_add(1);
        state.by_tenant.clear();
        state.floor = epoch;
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
    bytes: usize,
}

#[cfg(feature = "lexical-search")]
#[derive(Clone)]
pub(crate) struct TextIndexCache<K> {
    state: Arc<std::sync::Mutex<TextIndexCacheState<K>>>,
    epochs: TenantEvictionEpochs,
}

#[cfg(feature = "lexical-search")]
const INFLIGHT_TEXT_GATE_PRUNE_THRESHOLD: usize = 64;

#[cfg(feature = "lexical-search")]
struct TextIndexCacheState<K> {
    entries: lru::LruCache<K, CachedTextIndex>,
    used_bytes: usize,
    max_bytes: usize,
    inflight: HashMap<K, std::sync::Weak<tokio::sync::Mutex<()>>>,
}

#[cfg(feature = "lexical-search")]
impl<K: TenantScopedKey + Clone + Eq + std::hash::Hash> TextIndexCache<K> {
    pub(super) fn with_epochs(epochs: TenantEvictionEpochs) -> Self {
        Self {
            state: Arc::new(std::sync::Mutex::new(TextIndexCacheState {
                entries: lru::LruCache::new(
                    std::num::NonZeroUsize::new(TEXT_INDEX_CACHE_MAX_ENTRIES)
                        .expect("text index cache entry cap must be non-zero"),
                ),
                used_bytes: 0,
                max_bytes: TEXT_INDEX_CACHE_MAX_BYTES,
                inflight: HashMap::new(),
            })),
            epochs,
        }
    }

    pub(crate) fn set_max_bytes(&self, max_bytes: usize) {
        let mut state = self.state.lock().expect("text index cache lock");
        state.max_bytes = max_bytes.max(1);
        while state.used_bytes > state.max_bytes {
            let Some((_, evicted)) = state.entries.pop_lru() else {
                break;
            };
            state.used_bytes = state.used_bytes.saturating_sub(evicted.bytes);
        }
    }

    pub(crate) fn epoch_of(&self, tenant: &str) -> u64 {
        self.epochs.epoch_of(tenant)
    }

    pub(crate) fn is_epoch_current(&self, tenant: &str, expected_epoch: u64) -> bool {
        self.epochs.epoch_of(tenant) == expected_epoch
    }

    pub(crate) fn get(&self, key: &K) -> Option<Arc<TextIndex>> {
        self.state
            .lock()
            .expect("text index cache lock")
            .entries
            .get(key)
            .map(|entry| entry.index.clone())
    }

    /// Return a per-key singleflight mutex shared by concurrent cold opens of the same cut.
    pub(crate) fn inflight_gate(&self, key: &K) -> Arc<tokio::sync::Mutex<()>> {
        let mut state = self.state.lock().expect("text index cache lock");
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
            .expect("text index cache lock")
            .inflight
            .get(key)
            .is_some_and(|weak| weak.strong_count() > 0)
    }

    pub(crate) fn insert_if_epoch(
        &self,
        key: K,
        index: Arc<TextIndex>,
        expected_epoch: u64,
    ) -> bool {
        let bytes = index.estimated_bytes();
        let mut state = self.state.lock().expect("text index cache lock");
        if bytes > state.max_bytes {
            return false;
        }
        if self.epochs.epoch_of(key.tenant()) != expected_epoch {
            return false;
        }
        if let Some(old) = state.entries.pop(&key) {
            state.used_bytes = state.used_bytes.saturating_sub(old.bytes);
        }
        let max_bytes = state.max_bytes;
        while state.used_bytes.saturating_add(bytes) > max_bytes
            || state.entries.len() >= TEXT_INDEX_CACHE_MAX_ENTRIES
        {
            let Some((_, evicted)) = state.entries.pop_lru() else {
                break;
            };
            state.used_bytes = state.used_bytes.saturating_sub(evicted.bytes);
        }
        state.used_bytes = state.used_bytes.saturating_add(bytes);
        state.entries.put(key, CachedTextIndex { index, bytes });
        true
    }

    fn evict_matching(&self, predicate: impl Fn(&K) -> bool) -> usize {
        let mut state = self.state.lock().expect("text index cache lock");
        let keys: Vec<_> = state
            .entries
            .iter()
            .filter(|&(k, _)| predicate(k))
            .map(|(k, _)| k.clone())
            .collect();
        let mut removed = 0;
        for key in keys {
            if let Some(entry) = state.entries.pop(&key) {
                state.used_bytes = state.used_bytes.saturating_sub(entry.bytes);
                removed += 1;
            }
        }
        removed
    }

    pub(super) fn evict_tenant(&self, tenant: &str) -> usize {
        self.evict_matching(|key| key.tenant() == tenant)
    }

    pub(super) fn evict_index(&self, id: &IndexId) -> usize {
        self.evict_matching(|key| key.index_id() == id)
    }

    pub(super) fn clear(&self) {
        let mut state = self.state.lock().expect("text index cache lock");
        state.entries.clear();
        state.used_bytes = 0;
        state.inflight.retain(|_, weak| weak.strong_count() > 0);
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.state
            .lock()
            .expect("text index cache lock")
            .entries
            .len()
    }

    #[cfg(test)]
    pub(crate) fn max_bytes(&self) -> usize {
        self.state.lock().expect("text index cache lock").max_bytes
    }

    #[cfg(test)]
    pub(crate) fn used_bytes(&self) -> usize {
        self.state.lock().expect("text index cache lock").used_bytes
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
        let epoch = epochs.epoch_of("tenant-a");
        let cache: TextIndexCache<TextIndexCacheKey> = TextIndexCache::with_epochs(epochs);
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
}
