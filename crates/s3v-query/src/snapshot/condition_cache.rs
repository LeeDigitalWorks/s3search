//! Bounded negative condition cache for proven-empty L1 hierarchical partitions.
//!
//! Safety invariants:
//! - Stores only **proven-empty** decisions (never matching-row masks or positive hits).
//! - Keyed by `(tenant, index, checkpoint_generation, partition_id, schema_fingerprint,
//!   canonical_predicate_bytes)`.
//! - Consults and inserts are gated on `wal_overlay_empty == true` and an exact
//!   eviction-generation match checked under lock so concurrent evictions cannot race
//!   with stale inserts or reads.
//! - Unsupported, malformed, or oversized predicates (`> MAX_CANONICAL_PREDICATE_BYTES`)
//!   fail closed and bypass both lookup and insertion.
//! - Memory is bounded by both `max_global_bytes` and `max_tenant_bytes` with exact
//!   per-tenant and global byte accounting and LRU eviction.

use lru::LruCache;
use parking_lot::Mutex;
use s3v_filter::{Filter, MAX_FILTER_DEPTH, MAX_FILTER_NODES, is_finite_scalar};
use s3v_proto::{IndexSchema, Metric};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Maximum serialized canonical predicate size admitted into the cache (4 KiB).
pub const MAX_CANONICAL_PREDICATE_BYTES: usize = 4 * 1024;

/// Default global byte budget for [`PartitionConditionCache`] (16 MiB).
pub const DEFAULT_CONDITION_CACHE_GLOBAL_BYTES: usize = 16 * 1024 * 1024;

/// Default per-tenant byte budget for [`PartitionConditionCache`] (2 MiB).
pub const DEFAULT_CONDITION_CACHE_TENANT_BYTES: usize = 2 * 1024 * 1024;

/// Conservative fixed per-entry overhead covering map/LRU nodes and key struct headers
/// across both global and per-tenant LRU indexes.
const FIXED_ENTRY_OVERHEAD_BYTES: usize = 256;

const SCHEMA_FP_DOMAIN: &[u8] = b"s3v-cond-cache-schema-v1\0";
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

// Canonical predicate op tags (stable, injective framing).
const OP_EQ: u8 = 1;
const OP_NUMERIC_EQ: u8 = 2;
const OP_NE: u8 = 3;
const OP_NUMERIC_NE: u8 = 4;
const OP_GT: u8 = 5;
const OP_GTE: u8 = 6;
const OP_LT: u8 = 7;
const OP_LTE: u8 = 8;
const OP_IN: u8 = 9;
const OP_NIN: u8 = 10;
const OP_EXISTS: u8 = 11;
const OP_AND: u8 = 12;
const OP_OR: u8 = 13;

// Canonical scalar tags.
const SCALAR_NULL: u8 = 0;
const SCALAR_BOOL_FALSE: u8 = 1;
const SCALAR_BOOL_TRUE: u8 = 2;
const SCALAR_I64: u8 = 3;
const SCALAR_U64: u8 = 4;
const SCALAR_F64: u8 = 5;
const SCALAR_STRING: u8 = 6;

/// Deterministic domain-separated schema fingerprint for condition cache keys.
pub fn schema_fingerprint(schema: &IndexSchema) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    hash = fnv1a_update(hash, SCHEMA_FP_DOMAIN);
    hash = fnv1a_update(hash, &schema.version.to_le_bytes());
    hash = fnv1a_update(hash, &(schema.dimension as u64).to_le_bytes());
    let metric_tag: [u8; 1] = [match schema.metric {
        Metric::Cosine => 0,
        Metric::Euclidean => 1,
    }];
    hash = fnv1a_update(hash, &metric_tag);
    hash
}

#[inline]
fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Borrowed inputs for constructing a [`ConditionCacheKey`].
#[derive(Clone, Copy)]
pub struct ConditionKeyParts<'a> {
    pub tenant: &'a str,
    pub index: &'a str,
    pub checkpoint_generation: u64,
    pub partition_id: u64,
    pub schema_fingerprint: u64,
    pub canonical_predicate: &'a Arc<[u8]>,
}

impl ConditionKeyParts<'_> {
    fn into_key(self) -> ConditionCacheKey {
        ConditionCacheKey {
            tenant: Arc::from(self.tenant),
            index: Arc::from(self.index),
            checkpoint_generation: self.checkpoint_generation,
            partition_id: self.partition_id,
            schema_fingerprint: self.schema_fingerprint,
            canonical_predicate: Arc::clone(self.canonical_predicate),
        }
    }
}

/// Complete cache key identifying one predicate evaluated against one immutable L1 partition.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ConditionCacheKey {
    pub tenant: Arc<str>,
    pub index: Arc<str>,
    pub checkpoint_generation: u64,
    pub partition_id: u64,
    pub schema_fingerprint: u64,
    pub canonical_predicate: Arc<[u8]>,
}

impl ConditionCacheKey {
    /// Conservative memory charge for this key in both global and per-tenant LRU maps.
    #[inline]
    fn charge_bytes(&self) -> usize {
        FIXED_ENTRY_OVERHEAD_BYTES
            .saturating_add(self.tenant.len())
            .saturating_add(self.index.len())
            .saturating_add(self.canonical_predicate.len())
    }
}

/// Snapshot of [`PartitionConditionCache`] counters and memory residency.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PartitionConditionCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub inserts: u64,
    pub evictions: u64,
    pub bypasses_wal_dirty: u64,
    pub bypasses_unsupported: u64,
    pub live_bytes: usize,
    pub entry_count: usize,
}

struct EntryMeta {
    charge: usize,
}

struct CacheState {
    /// Global LRU ordered oldest -> newest (eviction pops from LRU end).
    global: LruCache<ConditionCacheKey, EntryMeta>,
    /// Per-tenant LRU indexes so a noisy tenant evicts its own oldest entries in O(1).
    per_tenant: HashMap<Arc<str>, LruCache<ConditionCacheKey, ()>>,
    /// Exact live bytes currently charged to each tenant.
    tenant_bytes: HashMap<Arc<str>, usize>,
    /// Exact sum of `EntryMeta::charge` over `global` and `tenant_bytes`.
    live_bytes: usize,
}

impl CacheState {
    fn new() -> Self {
        Self {
            global: LruCache::unbounded(),
            per_tenant: HashMap::new(),
            tenant_bytes: HashMap::new(),
            live_bytes: 0,
        }
    }

    fn remove_key(&mut self, key: &ConditionCacheKey) -> Option<usize> {
        let meta = self.global.pop(key)?;
        if let Some(tenant_lru) = self.per_tenant.get_mut(&key.tenant) {
            tenant_lru.pop(key);
            if tenant_lru.is_empty() {
                self.per_tenant.remove(&key.tenant);
            }
        }
        if let Some(used) = self.tenant_bytes.get_mut(&key.tenant) {
            *used = used.saturating_sub(meta.charge);
            if *used == 0 {
                self.tenant_bytes.remove(&key.tenant);
            }
        }
        self.live_bytes = self.live_bytes.saturating_sub(meta.charge);
        Some(meta.charge)
    }

    fn evict_tenant_lru(&mut self, tenant: &str) -> bool {
        let key = self
            .per_tenant
            .get(tenant)
            .and_then(LruCache::peek_lru)
            .map(|(k, ())| k.clone());
        match key {
            Some(k) => self.remove_key(&k).is_some(),
            None => false,
        }
    }

    fn evict_global_lru(&mut self) -> bool {
        let key = self.global.peek_lru().map(|(k, _)| k.clone());
        match key {
            Some(k) => self.remove_key(&k).is_some(),
            None => false,
        }
    }
}

/// Bounded LRU negative cache recording only proven-empty L1 partitions.
pub struct PartitionConditionCache {
    max_global_bytes: usize,
    max_tenant_bytes: usize,
    eviction_generation: AtomicU64,
    live_bytes: AtomicUsize,
    hits: AtomicU64,
    misses: AtomicU64,
    inserts: AtomicU64,
    evictions: AtomicU64,
    bypasses_wal_dirty: AtomicU64,
    bypasses_unsupported: AtomicU64,
    state: Mutex<CacheState>,
}

impl Default for PartitionConditionCache {
    fn default() -> Self {
        Self::new(
            DEFAULT_CONDITION_CACHE_GLOBAL_BYTES,
            DEFAULT_CONDITION_CACHE_TENANT_BYTES,
        )
    }
}

impl PartitionConditionCache {
    /// Construct a new cache with explicit global and per-tenant byte caps.
    pub fn new(max_global_bytes: usize, max_tenant_bytes: usize) -> Self {
        Self {
            max_global_bytes,
            max_tenant_bytes,
            eviction_generation: AtomicU64::new(0),
            live_bytes: AtomicUsize::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            inserts: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            bypasses_wal_dirty: AtomicU64::new(0),
            bypasses_unsupported: AtomicU64::new(0),
            state: Mutex::new(CacheState::new()),
        }
    }

    /// Global byte cap configured on this cache.
    #[inline]
    pub fn max_global_bytes(&self) -> usize {
        self.max_global_bytes
    }

    /// Per-tenant byte cap configured on this cache.
    #[inline]
    pub fn max_tenant_bytes(&self) -> usize {
        self.max_tenant_bytes
    }

    /// Current eviction generation token for fencing in-flight reads and inserts.
    #[inline]
    pub fn eviction_generation(&self) -> u64 {
        self.eviction_generation.load(Ordering::Acquire)
    }

    /// Current total live bytes charged across all tenants.
    #[inline]
    pub fn live_bytes(&self) -> usize {
        self.live_bytes.load(Ordering::Acquire)
    }

    /// Current live bytes charged to one tenant.
    pub fn tenant_live_bytes(&self, tenant: &str) -> usize {
        self.state
            .lock()
            .tenant_bytes
            .get(tenant)
            .copied()
            .unwrap_or(0)
    }

    /// Point-in-time snapshot of counters and residency.
    pub fn stats(&self) -> PartitionConditionCacheStats {
        let state = self.state.lock();
        PartitionConditionCacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            inserts: self.inserts.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            bypasses_wal_dirty: self.bypasses_wal_dirty.load(Ordering::Relaxed),
            bypasses_unsupported: self.bypasses_unsupported.load(Ordering::Relaxed),
            live_bytes: state.live_bytes,
            entry_count: state.global.len(),
        }
    }

    /// Attempt to canonicalize a filter predicate for use as a cache key.
    ///
    /// Returns `None` and increments `bypasses_unsupported` when the predicate
    /// contains unsupported constructs or exceeds [`MAX_CANONICAL_PREDICATE_BYTES`].
    pub fn canonicalize_predicate(&self, filter: &Filter) -> Option<Arc<[u8]>> {
        match canonicalize_filter(filter) {
            Some(bytes) => Some(bytes),
            None => {
                self.bypasses_unsupported.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    /// Consult the cache for a previously proven-empty partition.
    ///
    /// Returns `true` only when `wal_overlay_empty == true`, the eviction generation
    /// matches `expected_eviction_gen`, and an exact entry is resident.
    pub fn is_proven_empty(
        &self,
        key: &ConditionCacheKey,
        wal_overlay_empty: bool,
        expected_eviction_gen: u64,
    ) -> bool {
        if !wal_overlay_empty {
            self.bypasses_wal_dirty.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        if self.eviction_generation.load(Ordering::Acquire) != expected_eviction_gen {
            self.misses.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let mut state = self.state.lock();
        if self.eviction_generation.load(Ordering::Acquire) != expected_eviction_gen {
            self.misses.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        if state.global.get(key).is_some() {
            if let Some(tenant_lru) = state.per_tenant.get_mut(&key.tenant) {
                tenant_lru.promote(key);
            }
            self.hits.fetch_add(1, Ordering::Relaxed);
            true
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            false
        }
    }

    /// Record a partition as proven empty for the given key.
    ///
    /// Returns `true` if inserted or already present and refreshed; returns `false`
    /// when bypassed due to dirty WAL, stale eviction generation, zero budget, or
    /// an entry larger than either byte cap.
    pub fn insert_proven_empty(
        &self,
        key: ConditionCacheKey,
        wal_overlay_empty: bool,
        expected_eviction_gen: u64,
    ) -> bool {
        if !wal_overlay_empty {
            self.bypasses_wal_dirty.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        if key.canonical_predicate.len() > MAX_CANONICAL_PREDICATE_BYTES {
            self.bypasses_unsupported.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let charge = key.charge_bytes();
        if self.max_global_bytes == 0
            || self.max_tenant_bytes == 0
            || charge > self.max_global_bytes
            || charge > self.max_tenant_bytes
        {
            return false;
        }
        if self.eviction_generation.load(Ordering::Acquire) != expected_eviction_gen {
            return false;
        }

        let mut evicted_count = 0_u64;
        let inserted = {
            let mut state = self.state.lock();
            if self.eviction_generation.load(Ordering::Acquire) != expected_eviction_gen {
                return false;
            }
            if state.global.get(&key).is_some() {
                if let Some(tenant_lru) = state.per_tenant.get_mut(&key.tenant) {
                    tenant_lru.promote(&key);
                }
                return true;
            }

            // Enforce per-tenant cap first so a noisy tenant evicts its own LRU entries
            // before displacing entries from other tenants.
            while state
                .tenant_bytes
                .get(&key.tenant)
                .copied()
                .unwrap_or(0)
                .saturating_add(charge)
                > self.max_tenant_bytes
            {
                if !state.evict_tenant_lru(&key.tenant) {
                    break;
                }
                evicted_count = evicted_count.saturating_add(1);
            }

            while state.live_bytes.saturating_add(charge) > self.max_global_bytes {
                if !state.evict_global_lru() {
                    break;
                }
                evicted_count = evicted_count.saturating_add(1);
            }

            let tenant_used = state.tenant_bytes.get(&key.tenant).copied().unwrap_or(0);
            if tenant_used.saturating_add(charge) > self.max_tenant_bytes
                || state.live_bytes.saturating_add(charge) > self.max_global_bytes
            {
                self.live_bytes.store(state.live_bytes, Ordering::Release);
                if evicted_count > 0 {
                    self.evictions.fetch_add(evicted_count, Ordering::Relaxed);
                }
                return false;
            }

            let tenant = Arc::clone(&key.tenant);
            let tenant_lru = state
                .per_tenant
                .entry(Arc::clone(&tenant))
                .or_insert_with(LruCache::unbounded);
            tenant_lru.put(key.clone(), ());
            state.global.put(key, EntryMeta { charge });
            *state.tenant_bytes.entry(tenant).or_insert(0) += charge;
            state.live_bytes = state.live_bytes.saturating_add(charge);
            self.live_bytes.store(state.live_bytes, Ordering::Release);
            true
        };

        if evicted_count > 0 {
            self.evictions.fetch_add(evicted_count, Ordering::Relaxed);
        }
        if inserted {
            self.inserts.fetch_add(1, Ordering::Relaxed);
        }
        inserted
    }

    /// Record a dirty-WAL bypass without running canonicalization or consulting storage.
    #[inline]
    pub fn record_wal_dirty_bypass(&self) {
        self.bypasses_wal_dirty.fetch_add(1, Ordering::Relaxed);
    }

    /// Convenience helper checking a filter predicate directly without manually building the key.
    pub fn check_filter(
        &self,
        key_parts: ConditionKeyParts<'_>,
        wal_overlay_empty: bool,
        expected_eviction_gen: u64,
    ) -> bool {
        let key = key_parts.into_key();
        self.is_proven_empty(&key, wal_overlay_empty, expected_eviction_gen)
    }

    /// Convenience helper inserting a proven-empty partition with an already canonicalized predicate.
    pub fn record_empty_filter(
        &self,
        key_parts: ConditionKeyParts<'_>,
        wal_overlay_empty: bool,
        expected_eviction_gen: u64,
    ) -> bool {
        let key = key_parts.into_key();
        self.insert_proven_empty(key, wal_overlay_empty, expected_eviction_gen)
    }

    /// Evict all cached entries for `tenant` and bump the eviction generation.
    ///
    /// Returns the number of evicted entries.
    pub fn evict_tenant(&self, tenant: &str) -> usize {
        self.eviction_generation.fetch_add(1, Ordering::AcqRel);
        let evicted = {
            let mut state = self.state.lock();
            let Some(tenant_lru) = state.per_tenant.remove(tenant) else {
                return 0;
            };
            let mut count = 0usize;
            for (key, ()) in tenant_lru {
                if let Some(meta) = state.global.pop(&key) {
                    state.live_bytes = state.live_bytes.saturating_sub(meta.charge);
                    count += 1;
                }
            }
            state.tenant_bytes.remove(tenant);
            self.live_bytes.store(state.live_bytes, Ordering::Release);
            count
        };
        if evicted > 0 {
            self.evictions.fetch_add(evicted as u64, Ordering::Relaxed);
        }
        evicted
    }

    /// Evict all cached entries for `(tenant, index)` and bump the eviction generation.
    ///
    /// Returns the number of evicted entries.
    pub fn evict_index(&self, tenant: &str, index: &str) -> usize {
        self.eviction_generation.fetch_add(1, Ordering::AcqRel);
        let evicted = {
            let mut state = self.state.lock();
            let to_remove: Vec<ConditionCacheKey> = match state.per_tenant.get(tenant) {
                Some(tenant_lru) => tenant_lru
                    .iter()
                    .filter(|(k, ())| k.index.as_ref() == index)
                    .map(|(k, ())| k.clone())
                    .collect(),
                None => return 0,
            };
            let mut count = 0usize;
            for key in to_remove {
                if state.remove_key(&key).is_some() {
                    count += 1;
                }
            }
            self.live_bytes.store(state.live_bytes, Ordering::Release);
            count
        };
        if evicted > 0 {
            self.evictions.fetch_add(evicted as u64, Ordering::Relaxed);
        }
        evicted
    }
}

/// Deterministically serialize a supported [`Filter`] into canonical bytes bounded by
/// [`MAX_CANONICAL_PREDICATE_BYTES`].
///
/// Returns `None` (fail closed) on unsupported/malformed nodes, empty lists/booleans,
/// non-finite floats, non-scalar values, excessive depth/node count, or oversized output.
pub fn canonicalize_filter(filter: &Filter) -> Option<Arc<[u8]>> {
    let mut nodes = 0usize;
    let bytes = encode_canonical_node(filter, 1, &mut nodes)?;
    if bytes.len() > MAX_CANONICAL_PREDICATE_BYTES {
        return None;
    }
    Some(Arc::from(bytes.into_boxed_slice()))
}

fn push_checked(out: &mut Vec<u8>, bytes: &[u8]) -> Option<()> {
    if out.len().checked_add(bytes.len())? > MAX_CANONICAL_PREDICATE_BYTES {
        return None;
    }
    out.extend_from_slice(bytes);
    Some(())
}

fn push_len_prefixed(out: &mut Vec<u8>, bytes: &[u8]) -> Option<()> {
    let len = u32::try_from(bytes.len()).ok()?;
    push_checked(out, &len.to_le_bytes())?;
    push_checked(out, bytes)
}

fn encode_number(out: &mut Vec<u8>, num: &serde_json::Number) -> Option<()> {
    if let Some(i) = num.as_i64() {
        push_checked(out, &[SCALAR_I64])?;
        push_checked(out, &i.to_le_bytes())
    } else if let Some(u) = num.as_u64() {
        push_checked(out, &[SCALAR_U64])?;
        push_checked(out, &u.to_le_bytes())
    } else {
        let f = num.as_f64()?;
        if !f.is_finite() {
            return None;
        }
        // Normalize -0.0 to +0.0 since serde_json::Number treats them as equal.
        let normalized = if f == 0.0 { 0.0_f64 } else { f };
        push_checked(out, &[SCALAR_F64])?;
        push_checked(out, &normalized.to_bits().to_le_bytes())
    }
}

fn encode_scalar(out: &mut Vec<u8>, value: &Value) -> Option<()> {
    if !is_finite_scalar(value) {
        return None;
    }
    match value {
        Value::Null => push_checked(out, &[SCALAR_NULL]),
        Value::Bool(false) => push_checked(out, &[SCALAR_BOOL_FALSE]),
        Value::Bool(true) => push_checked(out, &[SCALAR_BOOL_TRUE]),
        Value::Number(num) => encode_number(out, num),
        Value::String(s) => {
            push_checked(out, &[SCALAR_STRING])?;
            push_len_prefixed(out, s.as_bytes())
        }
        Value::Array(_) | Value::Object(_) => None,
    }
}

fn encode_canonical_node(filter: &Filter, depth: usize, nodes: &mut usize) -> Option<Vec<u8>> {
    *nodes = nodes.checked_add(1)?;
    if depth > MAX_FILTER_DEPTH || *nodes > MAX_FILTER_NODES {
        return None;
    }
    let mut out = Vec::with_capacity(64);
    match filter {
        Filter::Eq { field, value } => {
            push_checked(&mut out, &[OP_EQ])?;
            push_len_prefixed(&mut out, field.as_bytes())?;
            encode_scalar(&mut out, value)?;
        }
        Filter::NumericEq { field, value } => {
            push_checked(&mut out, &[OP_NUMERIC_EQ])?;
            push_len_prefixed(&mut out, field.as_bytes())?;
            encode_number(&mut out, value)?;
        }
        Filter::Ne { field, value } => {
            push_checked(&mut out, &[OP_NE])?;
            push_len_prefixed(&mut out, field.as_bytes())?;
            encode_scalar(&mut out, value)?;
        }
        Filter::NumericNe { field, value } => {
            push_checked(&mut out, &[OP_NUMERIC_NE])?;
            push_len_prefixed(&mut out, field.as_bytes())?;
            encode_number(&mut out, value)?;
        }
        Filter::Gt { field, value } => {
            push_checked(&mut out, &[OP_GT])?;
            push_len_prefixed(&mut out, field.as_bytes())?;
            encode_number(&mut out, value)?;
        }
        Filter::Gte { field, value } => {
            push_checked(&mut out, &[OP_GTE])?;
            push_len_prefixed(&mut out, field.as_bytes())?;
            encode_number(&mut out, value)?;
        }
        Filter::Lt { field, value } => {
            push_checked(&mut out, &[OP_LT])?;
            push_len_prefixed(&mut out, field.as_bytes())?;
            encode_number(&mut out, value)?;
        }
        Filter::Lte { field, value } => {
            push_checked(&mut out, &[OP_LTE])?;
            push_len_prefixed(&mut out, field.as_bytes())?;
            encode_number(&mut out, value)?;
        }
        Filter::In { field, values } | Filter::Nin { field, values } => {
            if values.is_empty() {
                return None;
            }
            let op = match filter {
                Filter::In { .. } => OP_IN,
                _ => OP_NIN,
            };
            let mut encoded_values: Vec<Vec<u8>> = Vec::with_capacity(values.len());
            let mut total = 0usize;
            for value in values {
                let mut buf = Vec::with_capacity(16);
                encode_scalar(&mut buf, value)?;
                total = total.checked_add(buf.len())?;
                if total > MAX_CANONICAL_PREDICATE_BYTES {
                    return None;
                }
                encoded_values.push(buf);
            }
            encoded_values.sort();
            encoded_values.dedup();
            push_checked(&mut out, &[op])?;
            push_len_prefixed(&mut out, field.as_bytes())?;
            let count = u32::try_from(encoded_values.len()).ok()?;
            push_checked(&mut out, &count.to_le_bytes())?;
            for item in &encoded_values {
                push_len_prefixed(&mut out, item)?;
            }
        }
        Filter::Exists { field, exists } => {
            push_checked(&mut out, &[OP_EXISTS])?;
            push_len_prefixed(&mut out, field.as_bytes())?;
            push_checked(&mut out, &[u8::from(*exists)])?;
        }
        Filter::And { filters } | Filter::Or { filters } => {
            if filters.is_empty() {
                return None;
            }
            let is_and = matches!(filter, Filter::And { .. });
            let op = if is_and { OP_AND } else { OP_OR };
            let mut children: Vec<Vec<u8>> = Vec::with_capacity(filters.len());
            collect_bool_children(filters, is_and, depth + 1, nodes, &mut children)?;
            if children.is_empty() {
                return None;
            }
            children.sort();
            children.dedup();
            if children.len() == 1 {
                return children.into_iter().next();
            }
            push_checked(&mut out, &[op])?;
            let count = u32::try_from(children.len()).ok()?;
            push_checked(&mut out, &count.to_le_bytes())?;
            for child in &children {
                push_len_prefixed(&mut out, child)?;
            }
        }
    }
    Some(out)
}

fn collect_bool_children(
    filters: &[Filter],
    is_and: bool,
    depth: usize,
    nodes: &mut usize,
    out: &mut Vec<Vec<u8>>,
) -> Option<()> {
    if depth > MAX_FILTER_DEPTH {
        return None;
    }
    for child in filters {
        match (is_and, child) {
            (true, Filter::And { filters: nested }) => {
                *nodes = nodes.checked_add(1)?;
                if *nodes > MAX_FILTER_NODES || nested.is_empty() {
                    return None;
                }
                collect_bool_children(nested, true, depth + 1, nodes, out)?;
            }
            (false, Filter::Or { filters: nested }) => {
                *nodes = nodes.checked_add(1)?;
                if *nodes > MAX_FILTER_NODES || nested.is_empty() {
                    return None;
                }
                collect_bool_children(nested, false, depth + 1, nodes, out)?;
            }
            _ => {
                let encoded = encode_canonical_node(child, depth, nodes)?;
                out.push(encoded);
            }
        }
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample_schema(version: u32, dimension: usize, metric: Metric) -> IndexSchema {
        IndexSchema {
            version,
            dimension,
            metric,
        }
    }

    fn make_key(
        cache: &PartitionConditionCache,
        tenant: &str,
        index: &str,
        generation: u64,
        partition_id: u64,
        schema: &IndexSchema,
        filter: &Filter,
    ) -> ConditionCacheKey {
        let canonical = cache
            .canonicalize_predicate(filter)
            .expect("filter should canonicalize");
        ConditionCacheKey {
            tenant: Arc::from(tenant),
            index: Arc::from(index),
            checkpoint_generation: generation,
            partition_id,
            schema_fingerprint: schema_fingerprint(schema),
            canonical_predicate: canonical,
        }
    }

    #[test]
    fn normal_hit_and_miss_accounting() {
        let cache = PartitionConditionCache::new(64 * 1024, 32 * 1024);
        let schema = sample_schema(1, 8, Metric::Cosine);
        let filter = Filter::Eq {
            field: "category".into(),
            value: json!("rare"),
        };
        let key = make_key(&cache, "t1", "idx1", 7, 3, &schema, &filter);
        let ev_gen = cache.eviction_generation();

        assert!(!cache.is_proven_empty(&key, true, ev_gen));
        assert!(cache.insert_proven_empty(key.clone(), true, ev_gen));
        assert!(cache.is_proven_empty(&key, true, ev_gen));

        let stats = cache.stats();
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.inserts, 1);
        assert_eq!(stats.evictions, 0);
        assert_eq!(stats.bypasses_wal_dirty, 0);
        assert_eq!(stats.bypasses_unsupported, 0);
        assert_eq!(stats.entry_count, 1);
        assert_eq!(stats.live_bytes, key.charge_bytes());
        assert_eq!(cache.live_bytes(), key.charge_bytes());
        assert_eq!(cache.tenant_live_bytes("t1"), key.charge_bytes());
    }

    #[test]
    fn wal_dirty_bypasses_consult_and_insert() {
        let cache = PartitionConditionCache::new(64 * 1024, 32 * 1024);
        let schema = sample_schema(1, 8, Metric::Cosine);
        let filter = Filter::Eq {
            field: "tenant_tag".into(),
            value: json!("missing"),
        };
        let key = make_key(&cache, "t1", "idx1", 7, 1, &schema, &filter);
        let ev_gen = cache.eviction_generation();

        // Insert while WAL is dirty must fail closed.
        assert!(!cache.insert_proven_empty(key.clone(), false, ev_gen));
        assert_eq!(cache.stats().entry_count, 0);
        assert_eq!(cache.live_bytes(), 0);

        // Even when cached under clean WAL, dirty WAL must bypass consult.
        assert!(cache.insert_proven_empty(key.clone(), true, ev_gen));
        assert!(!cache.is_proven_empty(&key, false, ev_gen));
        assert_eq!(cache.stats().hits, 0);
        assert_eq!(cache.stats().bypasses_wal_dirty, 2);
    }

    #[test]
    fn checkpoint_generation_and_schema_fingerprint_isolate_keys() {
        let cache = PartitionConditionCache::new(64 * 1024, 32 * 1024);
        let schema_a = sample_schema(1, 8, Metric::Cosine);
        let schema_b = sample_schema(2, 8, Metric::Cosine);
        let schema_c = sample_schema(1, 16, Metric::Cosine);
        let schema_d = sample_schema(1, 8, Metric::Euclidean);
        let filter = Filter::Eq {
            field: "k".into(),
            value: json!("v"),
        };
        let ev_gen = cache.eviction_generation();

        let key_base = make_key(&cache, "t1", "idx1", 10, 4, &schema_a, &filter);
        let key_next_gen = make_key(&cache, "t1", "idx1", 11, 4, &schema_a, &filter);
        let key_schema_ver = make_key(&cache, "t1", "idx1", 10, 4, &schema_b, &filter);
        let key_schema_dim = make_key(&cache, "t1", "idx1", 10, 4, &schema_c, &filter);
        let key_schema_metric = make_key(&cache, "t1", "idx1", 10, 4, &schema_d, &filter);

        assert!(cache.insert_proven_empty(key_base.clone(), true, ev_gen));
        assert!(cache.is_proven_empty(&key_base, true, ev_gen));
        assert!(!cache.is_proven_empty(&key_next_gen, true, ev_gen));
        assert!(!cache.is_proven_empty(&key_schema_ver, true, ev_gen));
        assert!(!cache.is_proven_empty(&key_schema_dim, true, ev_gen));
        assert!(!cache.is_proven_empty(&key_schema_metric, true, ev_gen));
    }

    #[test]
    fn tenant_and_index_eviction_release_exact_bytes_and_fence_stale_gen() {
        let cache = PartitionConditionCache::new(64 * 1024, 32 * 1024);
        let schema = sample_schema(1, 8, Metric::Cosine);
        let filter = Filter::Eq {
            field: "k".into(),
            value: json!("v"),
        };
        let gen0 = cache.eviction_generation();

        let t1_i1 = make_key(&cache, "t1", "idx1", 1, 0, &schema, &filter);
        let t1_i2 = make_key(&cache, "t1", "idx2", 1, 0, &schema, &filter);
        let t2_i1 = make_key(&cache, "t2", "idx1", 1, 0, &schema, &filter);

        assert!(cache.insert_proven_empty(t1_i1.clone(), true, gen0));
        assert!(cache.insert_proven_empty(t1_i2.clone(), true, gen0));
        assert!(cache.insert_proven_empty(t2_i1.clone(), true, gen0));

        // Evict one index from t1; sibling index and t2 remain.
        assert_eq!(cache.evict_index("t1", "idx1"), 1);
        let gen1 = cache.eviction_generation();
        assert_ne!(gen1, gen0);
        // Stale gen0 cannot read or insert.
        assert!(!cache.is_proven_empty(&t1_i2, true, gen0));
        assert!(!cache.insert_proven_empty(t1_i1.clone(), true, gen0));
        // Fresh gen1 sees surviving entries.
        assert!(!cache.is_proven_empty(&t1_i1, true, gen1));
        assert!(cache.is_proven_empty(&t1_i2, true, gen1));
        assert!(cache.is_proven_empty(&t2_i1, true, gen1));
        assert_eq!(cache.tenant_live_bytes("t1"), t1_i2.charge_bytes());
        assert_eq!(
            cache.live_bytes(),
            t1_i2.charge_bytes() + t2_i1.charge_bytes()
        );

        // Evict all of t1 then t2; live_bytes returns strictly to zero.
        assert_eq!(cache.evict_tenant("t1"), 1);
        assert_eq!(cache.tenant_live_bytes("t1"), 0);
        assert_eq!(cache.live_bytes(), t2_i1.charge_bytes());

        assert_eq!(cache.evict_tenant("t2"), 1);
        assert_eq!(cache.tenant_live_bytes("t2"), 0);
        assert_eq!(cache.live_bytes(), 0);
        assert_eq!(cache.stats().entry_count, 0);
        assert_eq!(cache.stats().live_bytes, 0);
        assert_eq!(cache.stats().evictions, 3);
    }

    #[test]
    fn unsupported_and_oversized_predicates_bypass_cleanly() {
        let cache = PartitionConditionCache::new(64 * 1024, 32 * 1024);

        let unsupported_cases = vec![
            (
                "array_eq_value",
                Filter::Eq {
                    field: "tags".into(),
                    value: json!(["a", "b"]),
                },
            ),
            (
                "object_eq_value",
                Filter::Eq {
                    field: "meta".into(),
                    value: json!({"nested": 1}),
                },
            ),
            (
                "empty_in",
                Filter::In {
                    field: "k".into(),
                    values: vec![],
                },
            ),
            ("empty_and", Filter::And { filters: vec![] }),
            (
                "oversized_string_gt_4kib",
                Filter::Eq {
                    field: "blob".into(),
                    value: json!("x".repeat(MAX_CANONICAL_PREDICATE_BYTES + 1)),
                },
            ),
            (
                "excess_depth",
                (0..=MAX_FILTER_DEPTH + 2).fold(
                    Filter::Eq {
                        field: "leaf".into(),
                        value: json!("v"),
                    },
                    |inner, _| Filter::And {
                        filters: vec![
                            inner,
                            Filter::Exists {
                                field: "other".into(),
                                exists: true,
                            },
                        ],
                    },
                ),
            ),
        ];

        for (name, filter) in unsupported_cases {
            assert!(
                cache.canonicalize_predicate(&filter).is_none(),
                "expected bypass for case {name}"
            );
        }
        assert_eq!(cache.stats().bypasses_unsupported, 6);
        assert_eq!(cache.live_bytes(), 0);
    }

    #[test]
    fn canonical_equivalence_and_numeric_distinction() {
        let in_a = Filter::In {
            field: "color".into(),
            values: vec![json!("red"), json!("blue"), json!("red")],
        };
        let in_b = Filter::In {
            field: "color".into(),
            values: vec![json!("blue"), json!("red")],
        };
        assert_eq!(canonicalize_filter(&in_a), canonicalize_filter(&in_b));

        let and_a = Filter::And {
            filters: vec![
                Filter::Eq {
                    field: "b".into(),
                    value: json!(2),
                },
                Filter::And {
                    filters: vec![
                        Filter::Eq {
                            field: "a".into(),
                            value: json!(1),
                        },
                        Filter::Eq {
                            field: "b".into(),
                            value: json!(2),
                        },
                    ],
                },
            ],
        };
        let and_b = Filter::And {
            filters: vec![
                Filter::Eq {
                    field: "a".into(),
                    value: json!(1),
                },
                Filter::Eq {
                    field: "b".into(),
                    value: json!(2),
                },
            ],
        };
        assert_eq!(canonicalize_filter(&and_a), canonicalize_filter(&and_b));

        let or_a = Filter::Or {
            filters: vec![
                Filter::Exists {
                    field: "x".into(),
                    exists: true,
                },
                Filter::Exists {
                    field: "y".into(),
                    exists: false,
                },
            ],
        };
        let or_b = Filter::Or {
            filters: vec![
                Filter::Exists {
                    field: "y".into(),
                    exists: false,
                },
                Filter::Exists {
                    field: "x".into(),
                    exists: true,
                },
            ],
        };
        assert_eq!(canonicalize_filter(&or_a), canonicalize_filter(&or_b));

        // Exact Eq distinguishes integer 1 from float 1.0 (matches s3v_filter::matches).
        let eq_int = Filter::Eq {
            field: "n".into(),
            value: json!(1),
        };
        let eq_float = Filter::Eq {
            field: "n".into(),
            value: json!(1.0),
        };
        assert_ne!(canonicalize_filter(&eq_int), canonicalize_filter(&eq_float));
    }

    #[test]
    fn unique_predicate_thrash_stays_within_global_and_tenant_budgets() {
        let max_global = 4096;
        let max_tenant = 1600;
        let cache = PartitionConditionCache::new(max_global, max_tenant);
        let schema = sample_schema(1, 8, Metric::Cosine);
        let ev_gen = cache.eviction_generation();

        for tenant_idx in 0..5 {
            let tenant = format!("tenant_{tenant_idx}");
            for i in 0..200 {
                let filter = Filter::Eq {
                    field: "id".into(),
                    value: json!(format!("val_{i}")),
                };
                let key = make_key(&cache, &tenant, "idx", 1, i as u64, &schema, &filter);
                assert!(cache.insert_proven_empty(key, true, ev_gen));
                assert!(
                    cache.live_bytes() <= max_global,
                    "live_bytes {} exceeded global cap {max_global}",
                    cache.live_bytes()
                );
                assert!(
                    cache.tenant_live_bytes(&tenant) <= max_tenant,
                    "tenant bytes {} exceeded tenant cap {max_tenant}",
                    cache.tenant_live_bytes(&tenant)
                );
            }
        }

        let stats = cache.stats();
        assert!(stats.live_bytes <= max_global);
        assert!(stats.evictions > 0);
        // Evicting every tenant brings live_bytes strictly back to 0.
        for tenant_idx in 0..5 {
            cache.evict_tenant(&format!("tenant_{tenant_idx}"));
        }
        assert_eq!(cache.live_bytes(), 0);
        assert_eq!(cache.stats().entry_count, 0);
    }

    #[test]
    #[ignore = "run in --release with --nocapture for A/B replay timings"]
    fn ab_replay_repeated_vs_unique_predicates_against_posting_filters() {
        use bytes::Bytes;
        use s3v_format::{
            PostingFilterClusterInput, PostingFilterEncodeOptions, decode_posting_filter_index,
            encode_posting_filter_index,
        };
        use s3v_proto::{Document, VersionedDocument};
        use std::collections::BTreeMap;
        use std::time::Instant;

        const PARTITIONS: usize = 32;
        const ROWS_PER_CLUSTER: usize = 512;
        const QUERIES: usize = 2_000;

        let schema = sample_schema(1, 8, Metric::Cosine);
        let schema_fp = schema_fingerprint(&schema);
        let layout_sha = [0x42_u8; 32];

        // Build real S3PF posting filter indexes for PARTITIONS L1 partitions.
        let mut posting_indexes = Vec::with_capacity(PARTITIONS);
        for p in 0..PARTITIONS {
            let mut rows = Vec::with_capacity(ROWS_PER_CLUSTER);
            for r in 0..ROWS_PER_CLUSTER {
                let mut metadata = BTreeMap::new();
                metadata.insert("region".into(), json!(format!("r{}", (p + r) % 8)));
                metadata.insert("bucket".into(), json!((r % 64) as i64));
                rows.push(VersionedDocument {
                    sequence: (p * ROWS_PER_CLUSTER + r) as u64 + 1,
                    document: Document {
                        key: format!("doc-{p}-{r}"),
                        vector: vec![0.1; 8],
                        metadata,
                        text: None,
                    },
                });
            }
            let input = PostingFilterClusterInput {
                rows: &rows,
                posting_row_offsets: &[0],
            };
            let encoded: Bytes = encode_posting_filter_index(
                p,
                1000,
                layout_sha,
                &[input],
                PostingFilterEncodeOptions::default(),
            )
            .expect("encode succeeds")
            .expect("non-empty index");
            let decoded =
                decode_posting_filter_index(encoded, p, 1000, layout_sha).expect("decode succeeds");
            posting_indexes.push(decoded);
        }

        // Workload A: repeated proven-empty predicate across all partitions.
        let repeated_filter = Filter::Eq {
            field: "region".into(),
            value: json!("never_present"),
        };
        let baseline_repeated_start = Instant::now();
        let mut baseline_rejected = 0usize;
        for _ in 0..QUERIES {
            for pf in &posting_indexes {
                let card = pf
                    .evaluate_cluster_cardinality(0, &repeated_filter)
                    .expect("eval ok");
                if card.is_all_rejected() {
                    baseline_rejected += 1;
                }
            }
        }
        let baseline_repeated_elapsed = baseline_repeated_start.elapsed();
        assert_eq!(baseline_rejected, QUERIES * PARTITIONS);

        let cache_repeated = PartitionConditionCache::default();
        let gen_rep = cache_repeated.eviction_generation();
        let cached_repeated_start = Instant::now();
        let mut cached_rejected = 0usize;
        for _ in 0..QUERIES {
            let Some(canon) = cache_repeated.canonicalize_predicate(&repeated_filter) else {
                panic!("repeated filter must canonicalize");
            };
            for (p, pf) in posting_indexes.iter().enumerate() {
                let parts = ConditionKeyParts {
                    tenant: "bench-tenant",
                    index: "bench-index",
                    checkpoint_generation: 1,
                    partition_id: p as u64,
                    schema_fingerprint: schema_fp,
                    canonical_predicate: &canon,
                };
                if cache_repeated.check_filter(parts, true, gen_rep) {
                    cached_rejected += 1;
                    continue;
                }
                let card = pf
                    .evaluate_cluster_cardinality(0, &repeated_filter)
                    .expect("eval ok");
                if card.is_all_rejected() {
                    cached_rejected += 1;
                    cache_repeated.record_empty_filter(parts, true, gen_rep);
                }
            }
        }
        let cached_repeated_elapsed = cached_repeated_start.elapsed();
        assert_eq!(cached_rejected, QUERIES * PARTITIONS);
        let rep_stats = cache_repeated.stats();

        // Workload B: unique proven-empty predicates under tight per-tenant cap.
        let unique_budget_global = 256 * 1024;
        let unique_budget_tenant = 64 * 1024;
        let cache_unique = PartitionConditionCache::new(unique_budget_global, unique_budget_tenant);
        let gen_uniq = cache_unique.eviction_generation();
        let cached_unique_start = Instant::now();
        let mut uniq_rejected = 0usize;
        for q in 0..QUERIES {
            let filter = Filter::Eq {
                field: "region".into(),
                value: json!(format!("unique_absent_{q}")),
            };
            let Some(canon) = cache_unique.canonicalize_predicate(&filter) else {
                panic!("unique filter must canonicalize");
            };
            for (p, pf) in posting_indexes.iter().enumerate() {
                let parts = ConditionKeyParts {
                    tenant: "bench-tenant",
                    index: "bench-index",
                    checkpoint_generation: 1,
                    partition_id: p as u64,
                    schema_fingerprint: schema_fp,
                    canonical_predicate: &canon,
                };
                if cache_unique.check_filter(parts, true, gen_uniq) {
                    uniq_rejected += 1;
                    continue;
                }
                let card = pf
                    .evaluate_cluster_cardinality(0, &filter)
                    .expect("eval ok");
                if card.is_all_rejected() {
                    uniq_rejected += 1;
                    cache_unique.record_empty_filter(parts, true, gen_uniq);
                }
            }
        }
        let cached_unique_elapsed = cached_unique_start.elapsed();
        assert_eq!(uniq_rejected, QUERIES * PARTITIONS);
        let uniq_stats = cache_unique.stats();
        assert!(uniq_stats.live_bytes <= unique_budget_tenant);

        println!(
            "S3PF baseline (repeated): elapsed={baseline_repeated_elapsed:?} evals={}",
            QUERIES * PARTITIONS
        );
        println!(
            "ConditionCache (repeated): elapsed={cached_repeated_elapsed:?} hits={} misses={} inserts={} evictions={} live_bytes={}",
            rep_stats.hits,
            rep_stats.misses,
            rep_stats.inserts,
            rep_stats.evictions,
            rep_stats.live_bytes
        );
        println!(
            "ConditionCache (unique, tenant_cap={unique_budget_tenant}): elapsed={cached_unique_elapsed:?} hits={} misses={} inserts={} evictions={} live_bytes={}",
            uniq_stats.hits,
            uniq_stats.misses,
            uniq_stats.inserts,
            uniq_stats.evictions,
            uniq_stats.live_bytes
        );
    }
}
