//! Restricted S3 Vectors REST/JSON profile; authentication belongs to the caller.
pub mod auth;
pub mod directory;
mod fifo_put_trace;
pub(crate) mod group_commit;
pub mod http;
pub mod memory;
pub mod native;
pub mod native_http;
pub mod reader_affinity;
pub mod rebalance;
pub use directory::{TenantDirectoryCursor, TenantDirectoryPage, TenantRoster};
pub use memory::MemoryApi;
pub use native::{CacheWarmHintResult, CacheWarmStatus, NativeApi};
pub use reader_affinity::{
    AffinityKey, ReaderAffinityConfig, ReaderAffinityMetrics, ReaderLease, ReaderNodeSnapshot,
    ReaderNodeSpec, ReaderPool, ReaderRoutingMode, ResidencyTier, RoutingDecision,
};
pub mod resolver;
pub use resolver::{
    CachedTenantResolver, LookupError, LookupResult, TenantContext, TenantResolver,
};
mod s3vectors;
mod sharded;
pub(crate) mod wave_policy;
mod write_admission;
pub mod writer_routes;
use crate::{
    Error,
    catalog::{Catalog, CatalogError, IndexRecord},
    engine::{Engine, Principal},
    model::{IndexId, MAX_BATCH_BYTES, Mutation, Snapshot, WriterToken},
};
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use bytes::Bytes;
use futures::stream::{self, StreamExt};
use hmac::{Hmac, KeyInit, Mac};
use lru::LruCache;
use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::{
    borrow::Borrow,
    collections::{HashMap, HashSet, VecDeque},
    fmt,
    hash::{Hash, Hasher},
    num::NonZeroUsize,
    sync::{
        Arc, RwLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
pub(crate) use write_admission::{DEFAULT_INDEX_WRITE_WAIT_MS, MAX_INDEX_WRITE_WAIT_MS};
pub use writer_routes::{
    PlacementAssignment, PlacementSnapshot, PlacementSource, PlacementUpdate, RouteAuthority,
    WriterMtlsConfig, WriterRoutes,
};
use zeroize::Zeroizing;

pub(super) const PAGE_TTL: Duration = Duration::from_secs(60);
// The token deadline starts before selecting its cut. Compaction can retire
// that cut immediately afterwards; account for the supported 30s clock skew.
const _: () = assert!(PAGE_TTL.as_millis() + 30_000 < s3v_proto::RECLAIM_GRACE_MS as u128);
pub(super) const MAX_PAGE_TOKEN_BYTES: usize = 4096;
const MAX_PAGE_TOKEN_UNCOMPRESSED_BYTES: usize = 256 * 1024;
pub const MAX_PUT_VECTORS_COUNT: usize = 500;
pub const MAX_DELETE_VECTORS_COUNT: usize = 500;
pub const MAX_PUT_VECTORS_BODY_BYTES: usize = 20 * 1024 * 1024;
const MAX_CACHED_INDEX_RECORDS: usize = 1024;
pub(super) const INDEX_RECORD_CACHE_TTL: Duration = Duration::from_secs(30);
const MAX_CACHED_GLOBAL_TREES: usize = 256;
const GLOBAL_TREE_CACHE_TTL: Duration = Duration::from_secs(60);
const BG_REFRESH_CONCURRENCY: usize = 16;
const WARM_HINT_COOLDOWN: Duration = Duration::from_secs(30);
const WARM_HINT_CACHE_CAP: usize = 4_096;
const MAX_CONCURRENT_WARM_HINTS: usize = 4;
const MAX_WARM_HINT_SHARDS: usize = 32;
const WARM_HINT_SHARD_CONCURRENCY: usize = 4;
const WARM_HINT_TASK_DEADLINE: Duration = Duration::from_secs(30);
const GROUP_DIRECTORY_REFRESH_COOLDOWN_MS: u64 = 2_000;
const GROUP_DIRECTORY_REFRESH_CACHE_CAP: usize = 256;
const GROUP_DIRECTORY_PUBLISH_ORDER_CAP: usize = 1_024;
const VERIFIED_GROUP_DIRECTORY_VIEWS_CAP: usize = 256;
const WARM_SNAPSHOT_REFRESH_COOLDOWN_MS: u64 = 2_000;
const WARM_SNAPSHOT_REFRESH_CACHE_CAP: usize = 256;
const FILTER_ELIGIBILITY_CACHE_MAX_ENTRIES: usize = 1_024;
const FILTER_ELIGIBILITY_CACHE_MAX_BYTES: usize = 4 * 1024 * 1024;
const GROUP_DIRECTORY_REFRESH_MAX_IN_FLIGHT: usize = 4;

/// Diagnostic counters covering the warm verified-view eligibility path.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct WarmEligibilityStats {
    pub(super) hits: u64,
    pub(super) misses: u64,
    pub(super) member_peeks: u64,
    pub(super) group_checks: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct FilterEligibilityCacheKey {
    pub(super) tenant: String,
    pub(super) logical_index: String,
    pub(super) publish_seq: u64,
    pub(super) content_epoch: u64,
    pub(super) eviction_epoch: u64,
    pub(super) canonical_filter: Arc<[u8]>,
}

impl FilterEligibilityCacheKey {
    fn key_heap_bytes(&self) -> usize {
        size_of::<Self>()
            .saturating_add(self.tenant.capacity())
            .saturating_add(self.logical_index.capacity())
            .saturating_add(self.canonical_filter.len())
    }
}

#[derive(Clone)]
pub(super) struct CachedFilterEligibility {
    pub(super) eligible_bits: Arc<s3v_format::ShardBitSet>,
    pub(super) sparse_eligible: Arc<[usize]>,
    pub(super) shard_count: usize,
    pub(super) eligible_count: usize,
    pub(super) oldest_excluded_fetched_at: Option<std::time::Instant>,
    pub(super) charged_bytes: usize,
}

struct FilterEligibilityCacheInner {
    max_entries: usize,
    max_bytes: usize,
    used_bytes: usize,
    entries: LruCache<FilterEligibilityCacheKey, CachedFilterEligibility>,
}

impl FilterEligibilityCacheInner {
    fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            max_bytes,
            used_bytes: 0,
            entries: LruCache::unbounded(),
        }
    }

    fn remove_key(&mut self, key: &FilterEligibilityCacheKey) {
        if let Some(removed) = self.entries.pop(key) {
            self.used_bytes = self.used_bytes.saturating_sub(removed.charged_bytes);
        }
    }

    fn insert(&mut self, key: FilterEligibilityCacheKey, mut value: CachedFilterEligibility) {
        let charged = key
            .key_heap_bytes()
            .saturating_add(size_of::<CachedFilterEligibility>())
            .saturating_add(value.shard_count.div_ceil(8))
            .saturating_add(
                value
                    .sparse_eligible
                    .len()
                    .saturating_mul(size_of::<usize>()),
            );
        if charged > self.max_bytes {
            return;
        }
        value.charged_bytes = charged;
        self.remove_key(&key);
        while self.entries.len() >= self.max_entries
            || self.used_bytes.saturating_add(charged) > self.max_bytes
        {
            let Some((_, evicted)) = self.entries.pop_lru() else {
                break;
            };
            self.used_bytes = self.used_bytes.saturating_sub(evicted.charged_bytes);
        }
        self.used_bytes = self.used_bytes.saturating_add(charged);
        self.entries.put(key, value);
    }
}

#[derive(Default)]
struct FreshnessAbsentCache {
    epoch: u64,
    entries: Option<LruCache<crate::checkpoint::GroupDirectoryCacheKey, std::time::Instant>>,
}

impl FreshnessAbsentCache {
    fn new(cap: NonZeroUsize) -> Self {
        Self {
            epoch: 0,
            entries: Some(LruCache::new(cap)),
        }
    }

    fn entries_mut(
        &mut self,
    ) -> &mut LruCache<crate::checkpoint::GroupDirectoryCacheKey, std::time::Instant> {
        self.entries
            .as_mut()
            .expect("freshness absent cache initialized")
    }

    fn invalidate_key(&mut self, key: &crate::checkpoint::GroupDirectoryCacheKey) {
        self.epoch = self.epoch.wrapping_add(1);
        self.entries_mut().pop(key);
    }

    fn invalidate_tenant(&mut self, tenant: &str) {
        self.epoch = self.epoch.wrapping_add(1);
        let doomed: Vec<_> = self
            .entries_mut()
            .iter()
            .filter(|(k, _)| k.tenant == tenant)
            .map(|(k, _)| k.clone())
            .collect();
        for key in doomed {
            self.entries_mut().pop(&key);
        }
    }

    fn insert_if_epoch(
        &mut self,
        expected_epoch: u64,
        key: crate::checkpoint::GroupDirectoryCacheKey,
        until: std::time::Instant,
    ) -> bool {
        if self.epoch != expected_epoch {
            return false;
        }
        self.entries_mut().put(key, until);
        true
    }
}

/// Bounded LRU cache mapping exact canonicalized filters + directory/content/
/// eviction fences to precomputed sparse shard eligibility sets.
///
/// Leaf lock: callers must never acquire any other cache or engine lock while
/// holding this cache's internal mutex.
pub(super) struct FilterEligibilityCache {
    inner: parking_lot::Mutex<FilterEligibilityCacheInner>,
    hits: AtomicU64,
    misses: AtomicU64,
    member_peeks: AtomicU64,
    group_checks: AtomicU64,
}

impl Default for FilterEligibilityCache {
    fn default() -> Self {
        Self::new(
            FILTER_ELIGIBILITY_CACHE_MAX_ENTRIES,
            FILTER_ELIGIBILITY_CACHE_MAX_BYTES,
        )
    }
}

impl FilterEligibilityCache {
    pub(super) fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            inner: parking_lot::Mutex::new(FilterEligibilityCacheInner::new(
                max_entries,
                max_bytes,
            )),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            member_peeks: AtomicU64::new(0),
            group_checks: AtomicU64::new(0),
        }
    }

    pub(in crate::api) fn lookup(
        &self,
        key: &FilterEligibilityCacheKey,
        max_age: Duration,
        now: std::time::Instant,
    ) -> Option<(sharded::ShardFilterEligibility, Option<std::time::Instant>)> {
        let mut inner = self.inner.lock();
        let entry = inner.entries.get(key)?;
        let skipped_max_age_ms = if entry.eligible_count < entry.shard_count {
            let oldest = entry.oldest_excluded_fetched_at?;
            let elapsed = now.saturating_duration_since(oldest);
            if elapsed > max_age {
                return None;
            }
            elapsed.as_millis() as u64
        } else {
            0
        };
        let elig = sharded::ShardFilterEligibility::from_cached_parts(
            Arc::clone(&entry.eligible_bits),
            Arc::clone(&entry.sparse_eligible),
            entry.shard_count,
            entry.eligible_count,
            skipped_max_age_ms,
        );
        let oldest_excluded = entry.oldest_excluded_fetched_at;
        drop(inner);
        self.hits.fetch_add(1, Ordering::Relaxed);
        Some((elig, oldest_excluded))
    }

    pub(super) fn insert(&self, key: FilterEligibilityCacheKey, value: CachedFilterEligibility) {
        self.inner.lock().insert(key, value);
    }

    pub(super) fn record_miss(&self, group_checks: u64, member_peeks: u64) {
        self.misses.fetch_add(1, Ordering::Relaxed);
        if group_checks > 0 {
            self.group_checks.fetch_add(group_checks, Ordering::Relaxed);
        }
        if member_peeks > 0 {
            self.member_peeks.fetch_add(member_peeks, Ordering::Relaxed);
        }
    }

    pub(super) fn invalidate_index(&self, tenant: &str, logical_index: &str) {
        let mut inner = self.inner.lock();
        let victims: Vec<FilterEligibilityCacheKey> = inner
            .entries
            .iter()
            .filter(|(k, _)| k.tenant == tenant && k.logical_index == logical_index)
            .map(|(k, _)| k.clone())
            .collect();
        for key in victims {
            inner.remove_key(&key);
        }
    }

    pub(super) fn invalidate_tenant(&self, tenant: &str) {
        let mut inner = self.inner.lock();
        let victims: Vec<FilterEligibilityCacheKey> = inner
            .entries
            .iter()
            .filter(|(k, _)| k.tenant == tenant)
            .map(|(k, _)| k.clone())
            .collect();
        for key in victims {
            inner.remove_key(&key);
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn len(&self) -> usize {
        self.inner.lock().entries.len()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn used_bytes(&self) -> usize {
        self.inner.lock().used_bytes
    }

    pub(super) fn stats(&self) -> WarmEligibilityStats {
        WarmEligibilityStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            member_peeks: self.member_peeks.load(Ordering::Relaxed),
            group_checks: self.group_checks.load(Ordering::Relaxed),
        }
    }

    pub(super) fn reset_stats(&self) {
        self.hits.store(0, Ordering::Relaxed);
        self.misses.store(0, Ordering::Relaxed);
        self.member_peeks.store(0, Ordering::Relaxed);
        self.group_checks.store(0, Ordering::Relaxed);
    }
}
const GROUP_DIRECTORY_AUTO_GROUP_SIZE: usize = 16;
pub(super) const GROUP_DIRECTORY_MIN_SHARDS: usize = 32;
// Matches INDEX_RECORD_CACHE_TTL (30s).
const GROUP_DIRECTORY_WARM_MAX_STALENESS_MS: u64 = 30_000;
type HmacSha256 = Hmac<Sha256>;

struct GroupDirectoryRefreshGuard(Arc<std::sync::atomic::AtomicUsize>);

impl Drop for GroupDirectoryRefreshGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

fn try_acquire_group_directory_refresh_slot(
    counter: &std::sync::atomic::AtomicUsize,
    limit: usize,
) -> bool {
    let mut current = counter.load(Ordering::Acquire);
    loop {
        if current >= limit {
            return false;
        }
        match counter.compare_exchange_weak(
            current,
            current + 1,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return true,
            Err(observed) => current = observed,
        }
    }
}

fn reserve_group_directory_refresh(
    last_ms: &parking_lot::Mutex<LruCache<crate::checkpoint::GroupDirectoryCacheKey, u64>>,
    in_flight: &Arc<std::sync::atomic::AtomicUsize>,
    key: &crate::checkpoint::GroupDirectoryCacheKey,
    now_ms: u64,
) -> Option<GroupDirectoryRefreshGuard> {
    let mut guard = last_ms.lock();
    if let Some(&prev_ms) = guard.peek(key)
        && now_ms.saturating_sub(prev_ms) < GROUP_DIRECTORY_REFRESH_COOLDOWN_MS
    {
        return None;
    }
    if !try_acquire_group_directory_refresh_slot(in_flight, GROUP_DIRECTORY_REFRESH_MAX_IN_FLIGHT) {
        return None;
    }
    guard.put(key.clone(), now_ms);
    Some(GroupDirectoryRefreshGuard(Arc::clone(in_flight)))
}

type UnmergeableGroupCut = (u32, Vec<u64>, Vec<u64>);

fn is_recorded_unmergeable_group_for_members(
    prev_unmergeable: &[UnmergeableGroupCut],
    group: &crate::checkpoint::GroupSummary,
    members: &[crate::checkpoint::MemberShardSummaryInput],
) -> bool {
    prev_unmergeable.iter().any(|(gid, gens, wals)| {
        if *gid != group.group_id
            || gens.len() != group.shards.len()
            || wals.len() != group.shards.len()
        {
            return false;
        }
        group.shards.iter().enumerate().all(|(pos, &shard)| {
            members
                .get(usize::from(shard))
                .is_some_and(|m| m.generation == gens[pos] && m.covered_wal_position == wals[pos])
        })
    })
}

fn is_recorded_unmergeable_group(
    prev_unmergeable: &[UnmergeableGroupCut],
    group: &crate::checkpoint::GroupSummary,
) -> bool {
    prev_unmergeable.iter().any(|(gid, gens, wals)| {
        *gid == group.group_id
            && gens.as_slice() == group.shard_generations.as_slice()
            && wals.as_slice() == group.covered_wal_positions.as_slice()
    })
}

fn compute_unmergeable_groups(
    dir: &crate::checkpoint::GroupDirectory,
    members: &[crate::checkpoint::MemberShardSummaryInput],
) -> Vec<UnmergeableGroupCut> {
    let mut out = Vec::new();
    for group in dir.groups() {
        if group.has_delta_overlay || (group.complete && group.merged_hints.is_some()) {
            continue;
        }
        let all_hints_input = group.shards.iter().all(|&shard| {
            members.get(usize::from(shard)).is_some_and(|m| {
                !m.has_delta_overlay && m.page_filter.is_some() && m.filter_hints.is_some()
            })
        });
        if all_hints_input {
            out.push((
                group.group_id,
                group.shard_generations.clone(),
                group.covered_wal_positions.clone(),
            ));
        }
    }
    out
}

fn needs_group_directory_completeness_rebuild(
    current: &crate::checkpoint::GroupDirectory,
    members: &[crate::checkpoint::MemberShardSummaryInput],
    prev_unmergeable: &[UnmergeableGroupCut],
) -> bool {
    current.groups().iter().any(|group| {
        if group.has_delta_overlay {
            return false;
        }
        let all_page_filter_input = group.shards.iter().all(|&shard| {
            members
                .get(usize::from(shard))
                .is_some_and(|m| !m.has_delta_overlay && m.page_filter.is_some())
        });
        if group.complete != all_page_filter_input {
            return true;
        }
        if group.complete && group.merged_hints.is_none() {
            let all_hints_input = group.shards.iter().all(|&shard| {
                members.get(usize::from(shard)).is_some_and(|m| {
                    !m.has_delta_overlay && m.page_filter.is_some() && m.filter_hints.is_some()
                })
            });
            if all_hints_input
                && !is_recorded_unmergeable_group_for_members(prev_unmergeable, group, members)
            {
                return true;
            }
        }
        false
    })
}

#[derive(Clone, Debug)]
struct GroupDirectorySeqEntry {
    content_seq: u64,
    accepted_seq: u64,
    hint_upgrade_token: s3v_query::snapshot::ShardHintUpgradeToken,
    unmergeable_groups: Arc<Vec<UnmergeableGroupCut>>,
}

struct GroupDirectoryPublishOrder {
    next_seq: u64,
    floor_seq: u64,
    published_seq: LruCache<crate::checkpoint::GroupDirectoryCacheKey, GroupDirectorySeqEntry>,
}

impl GroupDirectoryPublishOrder {
    fn new(cap: usize) -> Self {
        Self {
            next_seq: 1,
            floor_seq: 0,
            published_seq: LruCache::new(
                NonZeroUsize::new(cap).expect("non-zero group directory publish order cap"),
            ),
        }
    }

    fn allocate_seq(&mut self) -> u64 {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        seq
    }

    fn can_publish(&self, key: &crate::checkpoint::GroupDirectoryCacheKey, seq: u64) -> bool {
        let min_accepted = self
            .published_seq
            .peek(key)
            .map(|e| e.accepted_seq)
            .unwrap_or(self.floor_seq);
        seq > min_accepted
    }

    fn record_published(&mut self, key: crate::checkpoint::GroupDirectoryCacheKey, seq: u64) {
        self.record_published_with_unmergeable(key, seq, Arc::new(Vec::new()));
    }

    fn record_published_with_unmergeable(
        &mut self,
        key: crate::checkpoint::GroupDirectoryCacheKey,
        seq: u64,
        unmergeable_groups: Arc<Vec<UnmergeableGroupCut>>,
    ) {
        self.record_published_with_state(key, seq, unmergeable_groups, None);
    }

    fn record_published_with_state(
        &mut self,
        key: crate::checkpoint::GroupDirectoryCacheKey,
        seq: u64,
        unmergeable_groups: Arc<Vec<UnmergeableGroupCut>>,
        hint_upgrade_token: Option<s3v_query::snapshot::ShardHintUpgradeToken>,
    ) {
        let entry = GroupDirectorySeqEntry {
            content_seq: seq,
            accepted_seq: seq,
            hint_upgrade_token: hint_upgrade_token.unwrap_or_default(),
            unmergeable_groups,
        };
        if let Some((evicted_key, evicted)) = self.published_seq.push(key, entry)
            && !self.published_seq.contains(&evicted_key)
        {
            self.floor_seq = self.floor_seq.max(evicted.accepted_seq);
        }
    }

    /// Advances the accepted refresh fence for an already-tracked directory
    /// without rotating its content revision (`content_seq`). Returns `false`
    /// when the entry was evicted from the publish-order LRU and must be
    /// restored via [`Self::record_published_with_state`].
    fn record_noop(
        &mut self,
        key: &crate::checkpoint::GroupDirectoryCacheKey,
        seq: u64,
        unmergeable_groups: Option<Arc<Vec<UnmergeableGroupCut>>>,
        hint_upgrade_token: Option<s3v_query::snapshot::ShardHintUpgradeToken>,
    ) -> bool {
        if let Some(entry) = self.published_seq.get_mut(key) {
            entry.accepted_seq = entry.accepted_seq.max(seq);
            if let Some(token) = hint_upgrade_token
                && (token.overflow_rev, token.tenant_rev)
                    >= (
                        entry.hint_upgrade_token.overflow_rev,
                        entry.hint_upgrade_token.tenant_rev,
                    )
            {
                entry.hint_upgrade_token = token;
            }
            if let Some(updated) = unmergeable_groups {
                entry.unmergeable_groups = updated;
            }
            true
        } else {
            false
        }
    }

    fn hint_upgrade_token_of(
        &self,
        key: &crate::checkpoint::GroupDirectoryCacheKey,
    ) -> s3v_query::snapshot::ShardHintUpgradeToken {
        self.published_seq
            .peek(key)
            .map_or_else(Default::default, |e| e.hint_upgrade_token)
    }

    fn unmergeable_groups_of(
        &self,
        key: &crate::checkpoint::GroupDirectoryCacheKey,
    ) -> Arc<Vec<UnmergeableGroupCut>> {
        self.published_seq
            .peek(key)
            .map(|e| Arc::clone(&e.unmergeable_groups))
            .unwrap_or_default()
    }

    fn published_seq_of(&self, key: &crate::checkpoint::GroupDirectoryCacheKey) -> Option<u64> {
        self.published_seq.peek(key).map(|e| e.content_seq)
    }
}

fn group_directories_semantically_equal(
    a: &crate::checkpoint::GroupDirectory,
    b: &crate::checkpoint::GroupDirectory,
) -> bool {
    let ma = a.manifest();
    let mb = b.manifest();
    ma.format_version == mb.format_version
        && ma.tenant == mb.tenant
        && ma.logical_index == mb.logical_index
        && ma.shard_count == mb.shard_count
        && ma.partition_map_version == mb.partition_map_version
        && ma.partition_map_digest == mb.partition_map_digest
        && ma.group_size == mb.group_size
        && a.groups() == b.groups()
}

#[inline]
fn crosses_warm_bg_refresh_threshold(
    oldest_fetched_at: std::time::Instant,
    max_age: Duration,
    now: std::time::Instant,
) -> bool {
    if max_age < Duration::from_millis(200) {
        return false;
    }
    let elapsed = now.saturating_duration_since(oldest_fetched_at);
    elapsed.as_nanos().saturating_mul(10) >= max_age.as_nanos().saturating_mul(4)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn refresh_group_directory_with_epoch(
    cache_lock: &RwLock<crate::checkpoint::GroupDirectoryCache>,
    publish_order: &parking_lot::Mutex<GroupDirectoryPublishOrder>,
    binding: crate::checkpoint::GroupDirectoryBinding,
    group_size: usize,
    members: &[crate::checkpoint::MemberShardSummaryInput],
    updated_at_ms: u64,
    expected_epoch: Option<u64>,
    publish_seq: Option<u64>,
) -> crate::Result<(Arc<crate::checkpoint::GroupDirectory>, usize)> {
    let (dir, rebuilt, _, _) = refresh_group_directory_with_epoch_and_hint_rev(
        cache_lock,
        publish_order,
        binding,
        group_size,
        members,
        updated_at_ms,
        expected_epoch,
        publish_seq,
        None,
        #[cfg(test)]
        None,
    )?;
    Ok((dir, rebuilt))
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn refresh_group_directory_with_epoch_detailed(
    cache_lock: &RwLock<crate::checkpoint::GroupDirectoryCache>,
    publish_order: &parking_lot::Mutex<GroupDirectoryPublishOrder>,
    binding: crate::checkpoint::GroupDirectoryBinding,
    group_size: usize,
    members: &[crate::checkpoint::MemberShardSummaryInput],
    updated_at_ms: u64,
    expected_epoch: Option<u64>,
    publish_seq: Option<u64>,
    #[cfg(test)] after_compute: Option<&dyn Fn()>,
) -> crate::Result<(Arc<crate::checkpoint::GroupDirectory>, usize, bool, bool)> {
    refresh_group_directory_with_epoch_and_hint_rev(
        cache_lock,
        publish_order,
        binding,
        group_size,
        members,
        updated_at_ms,
        expected_epoch,
        publish_seq,
        None,
        #[cfg(test)]
        after_compute,
    )
}

#[allow(clippy::too_many_arguments)]
fn refresh_group_directory_with_epoch_and_hint_rev(
    cache_lock: &RwLock<crate::checkpoint::GroupDirectoryCache>,
    publish_order: &parking_lot::Mutex<GroupDirectoryPublishOrder>,
    binding: crate::checkpoint::GroupDirectoryBinding,
    group_size: usize,
    members: &[crate::checkpoint::MemberShardSummaryInput],
    updated_at_ms: u64,
    expected_epoch: Option<u64>,
    publish_seq: Option<u64>,
    hint_upgrade_token: Option<s3v_query::snapshot::ShardHintUpgradeToken>,
    #[cfg(test)] after_compute: Option<&dyn Fn()>,
) -> crate::Result<(Arc<crate::checkpoint::GroupDirectory>, usize, bool, bool)> {
    let key = crate::checkpoint::GroupDirectoryCacheKey::new(
        binding.tenant.clone(),
        binding.logical_index.clone(),
    );
    let seq = publish_seq.unwrap_or_else(|| publish_order.lock().allocate_seq());
    let (epoch, existing, prev_unmergeable) = {
        let mut cache = cache_lock.write().expect("group directory cache lock");
        let order = publish_order.lock();
        let current_epoch = cache.current_epoch(&key);
        if let Some(expected) = expected_epoch
            && current_epoch != expected
        {
            return Err(Error::Fenced);
        }
        if !order.can_publish(&key, seq) {
            return Err(Error::Fenced);
        }
        let existing = cache.get(&key, current_epoch);
        let prev_unmergeable = order.unmergeable_groups_of(&key);
        (current_epoch, existing, prev_unmergeable)
    };
    let prev_existing = existing.clone();
    let (directory, rebuilt_groups, is_noop, did_full_build, unmergeable_groups) = match existing {
        Some(current)
            if current.shard_count() == binding.shard_count
                && current.group_size() == group_size
                && current.manifest().tenant == binding.tenant
                && current.manifest().logical_index == binding.logical_index
                && !needs_group_directory_completeness_rebuild(
                    &current,
                    members,
                    &prev_unmergeable,
                ) =>
        {
            let refreshed = crate::checkpoint::refresh_group_directory_incremental(
                &current,
                &binding,
                members,
                updated_at_ms,
            )?;
            let is_noop = refreshed.rebuilt_groups == 0;
            let unmergeable = if is_noop {
                Arc::clone(&prev_unmergeable)
            } else {
                Arc::new(compute_unmergeable_groups(&refreshed.directory, members))
            };
            (
                refreshed.directory,
                refreshed.rebuilt_groups,
                is_noop,
                false,
                unmergeable,
            )
        }
        _ => {
            let dir = crate::checkpoint::build_group_directory(
                binding,
                group_size,
                members,
                updated_at_ms,
            )?;
            let is_noop = prev_existing
                .as_ref()
                .is_some_and(|cur| group_directories_semantically_equal(cur, &dir));
            let rebuilt = if is_noop { 0 } else { dir.groups().len() };
            let unmergeable = Arc::new(compute_unmergeable_groups(&dir, members));
            (dir, rebuilt, is_noop, true, unmergeable)
        }
    };
    #[cfg(test)]
    if let Some(hook) = after_compute {
        hook();
    }
    // Lock order: group_directory_cache -> group_directory_publish_order.
    let mut cache = cache_lock.write().expect("group directory cache lock");
    let mut order = publish_order.lock();
    if cache.current_epoch(&key) != epoch || !order.can_publish(&key, seq) {
        return Err(Error::Fenced);
    }
    if is_noop {
        let Some(prev) = prev_existing.as_ref() else {
            return Err(Error::Fenced);
        };
        if !cache
            .peek_current(&key)
            .is_some_and(|(cur, cur_epoch)| cur_epoch == epoch && Arc::ptr_eq(&cur, prev))
        {
            return Err(Error::Fenced);
        }
        let updated_unmergeable = (did_full_build
            || unmergeable_groups.as_ref() != prev_unmergeable.as_ref())
        .then(|| Arc::clone(&unmergeable_groups));
        if order.record_noop(&key, seq, updated_unmergeable, hint_upgrade_token) {
            return Ok((Arc::clone(prev), 0, false, did_full_build));
        }
        // The sequence entry was evicted independently from the directory cache;
        // restore it under fencing so warm-path verification can resume.
        if !cache.insert(key.clone(), Arc::clone(prev), epoch) {
            return Err(Error::Fenced);
        }
        order.record_published_with_state(key, seq, unmergeable_groups, hint_upgrade_token);
        return Ok((Arc::clone(prev), 0, true, did_full_build));
    }
    let inserted = cache.insert(key.clone(), Arc::clone(&directory), epoch);
    if !inserted {
        return Err(Error::Fenced);
    }
    order.record_published_with_state(key, seq, unmergeable_groups, hint_upgrade_token);
    Ok((directory, rebuilt_groups, true, did_full_build))
}

fn expand_resident_group_directory_members(
    shard_count: usize,
    present: Vec<crate::checkpoint::MemberShardSummaryInput>,
) -> Vec<crate::checkpoint::MemberShardSummaryInput> {
    let mut full: Vec<crate::checkpoint::MemberShardSummaryInput> = (0..shard_count)
        .map(|idx| crate::checkpoint::MemberShardSummaryInput {
            shard: u16::try_from(idx).expect("logical shard count fits in u16"),
            generation: 0,
            covered_wal_position: 0,
            has_delta_overlay: false,
            page_filter: None,
            filter_hints: None,
        })
        .collect();
    for member in present {
        if let Some(slot) = full.get_mut(usize::from(member.shard)) {
            *slot = member;
        }
    }
    full
}

#[allow(clippy::too_many_arguments)]
fn refresh_group_directory_from_resident_cache_inner(
    engine: &Engine,
    cache_lock: &RwLock<crate::checkpoint::GroupDirectoryCache>,
    publish_order: &parking_lot::Mutex<GroupDirectoryPublishOrder>,
    _refresh_guard: GroupDirectoryRefreshGuard,
    binding: crate::checkpoint::GroupDirectoryBinding,
    shards: &[IndexId],
    max_staleness_ms: u64,
    expected_epoch: u64,
    updated_at_ms: u64,
    freshness_proof: Option<
        Arc<crate::checkpoint::snapshot_freshness::VerifiedIndexFreshnessProof>,
    >,
) {
    // Capture the publication sequence and scoped hint-upgrade token before snapshotting
    // resident summaries so concurrent upgrades cannot be silently swallowed.
    let publish_seq = publish_order.lock().allocate_seq();
    let hint_upgrade_token = engine.shard_hint_upgrade_token(&binding.tenant, shards);
    let validated_proof = freshness_proof.as_deref().filter(|p| {
        p.binding.tenant == binding.tenant
            && p.binding.logical_index == binding.logical_index
            && p.binding.shard_count == binding.shard_count
    });
    let present = engine.collect_resident_group_directory_members_with_proof(
        shards,
        max_staleness_ms,
        validated_proof,
    );
    if present.is_empty() {
        return;
    }
    let members = expand_resident_group_directory_members(binding.shard_count, present);
    match refresh_group_directory_with_epoch_and_hint_rev(
        cache_lock,
        publish_order,
        binding,
        GROUP_DIRECTORY_AUTO_GROUP_SIZE,
        &members,
        updated_at_ms,
        Some(expected_epoch),
        Some(publish_seq),
        Some(hint_upgrade_token),
        #[cfg(test)]
        None,
    ) {
        Ok(_) | Err(Error::Fenced) => {}
        Err(_) => {}
    }
}
struct CachedGlobalTreeEntry {
    cached_at: tokio::time::Instant,
    eviction_epoch: u64,
    tree: Option<Arc<crate::checkpoint::LoadedGlobalReadTree>>,
}
type GlobalTreeInflightMap =
    Arc<std::sync::Mutex<HashMap<GlobalTreeKey, std::sync::Weak<tokio::sync::Mutex<()>>>>>;

trait IndexKeyRef {
    fn parts(&self) -> (&str, &str, &str);
}

impl PartialEq for dyn IndexKeyRef + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.parts() == other.parts()
    }
}

impl Eq for dyn IndexKeyRef + '_ {}

impl Hash for dyn IndexKeyRef + '_ {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.parts().hash(state);
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct IndexCacheKey(String, String, String);

impl Hash for IndexCacheKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.parts().hash(state);
    }
}

impl IndexKeyRef for IndexCacheKey {
    fn parts(&self) -> (&str, &str, &str) {
        (&self.0, &self.1, &self.2)
    }
}

impl IndexKeyRef for (&str, &str, &str) {
    fn parts(&self) -> (&str, &str, &str) {
        *self
    }
}

impl<'a> Borrow<dyn IndexKeyRef + 'a> for IndexCacheKey {
    fn borrow(&self) -> &(dyn IndexKeyRef + 'a) {
        self
    }
}

fn same_physical_record(a: &IndexRecord, b: &IndexRecord) -> bool {
    a.id == b.id
        && a.shard_ids == b.shard_ids
        && a.shard_buckets == b.shard_buckets
        && a.virtual_partition_map == b.virtual_partition_map
}

struct IndexRecordCache {
    records: HashMap<IndexCacheKey, (tokio::time::Instant, Arc<IndexRecord>)>,
    order: VecDeque<IndexCacheKey>,
    versions: LruCache<IndexCacheKey, u64>,
    version_floor: u64,
    next_version: u64,
    auth_versions: LruCache<IndexCacheKey, u64>,
    auth_version_floor: u64,
    next_auth_version: u64,
    pinned_auth_versions: HashMap<IndexCacheKey, (usize, u64)>,
}

struct PinnedAuthVersionGuard {
    cache: Arc<RwLock<IndexRecordCache>>,
    key: IndexCacheKey,
}

impl Drop for PinnedAuthVersionGuard {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.cache.write() {
            guard.unpin_authoritative_version(&self.key);
        }
    }
}

impl Default for IndexRecordCache {
    fn default() -> Self {
        let cap = NonZeroUsize::new(MAX_CACHED_INDEX_RECORDS * 2)
            .expect("index cache version cap must be > 0");
        Self {
            records: HashMap::new(),
            order: VecDeque::new(),
            versions: LruCache::new(cap),
            version_floor: 0,
            next_version: 1,
            auth_versions: LruCache::new(cap),
            auth_version_floor: 0,
            next_auth_version: 1,
            pinned_auth_versions: HashMap::new(),
        }
    }
}

impl IndexRecordCache {
    fn slot_version(&self, key: &dyn IndexKeyRef) -> u64 {
        self.versions
            .peek(key)
            .copied()
            .unwrap_or(self.version_floor)
    }

    fn authoritative_version(&self, key: &dyn IndexKeyRef) -> u64 {
        self.pinned_auth_versions
            .get(key)
            .map(|(_, ver)| *ver)
            .unwrap_or_else(|| {
                self.auth_versions
                    .peek(key)
                    .copied()
                    .unwrap_or(self.auth_version_floor)
            })
    }

    fn pin_authoritative_version(&mut self, key: &IndexCacheKey) -> u64 {
        if let Some((count, ver)) = self.pinned_auth_versions.get_mut(key) {
            *count += 1;
            return *ver;
        }
        let ver = self.authoritative_version(key as &dyn IndexKeyRef);
        self.pinned_auth_versions.insert(key.clone(), (1, ver));
        ver
    }

    fn unpin_authoritative_version(&mut self, key: &IndexCacheKey) {
        let Some((count, _)) = self.pinned_auth_versions.get_mut(key) else {
            return;
        };
        *count -= 1;
        if *count == 0 {
            let (_, final_ver) = self
                .pinned_auth_versions
                .remove(key)
                .expect("checked pinned authoritative version");
            if final_ver > self.auth_version_floor
                && self.auth_versions.peek(key).is_none()
                && let Some((evicted_key, evicted)) =
                    self.auth_versions.push(key.clone(), final_ver)
                && evicted_key != *key
            {
                self.auth_version_floor = self.auth_version_floor.max(evicted);
            }
        }
    }

    fn bump_prune_version(&mut self, key: &IndexCacheKey) {
        let ver = self.next_version;
        self.next_version = self.next_version.saturating_add(1);
        if let Some((evicted_key, evicted)) = self.versions.push(key.clone(), ver)
            && evicted_key != *key
        {
            self.version_floor = self.version_floor.max(evicted);
        }
    }

    fn bump_authoritative_version(&mut self, key: &IndexCacheKey) {
        let ver = self.next_auth_version;
        self.next_auth_version = self.next_auth_version.saturating_add(1);
        if let Some((_, pinned_ver)) = self.pinned_auth_versions.get_mut(key) {
            *pinned_ver = ver;
        }
        if let Some((evicted_key, evicted)) = self.auth_versions.push(key.clone(), ver)
            && evicted_key != *key
        {
            self.auth_version_floor = self.auth_version_floor.max(evicted);
        }
    }

    fn bump_version(&mut self, key: &IndexCacheKey) {
        self.bump_prune_version(key);
        self.bump_authoritative_version(key);
    }

    fn bump_floor_scoped(&mut self, tenant: &str, bucket: Option<&str>) {
        let floor = self.next_version;
        self.next_version = self.next_version.saturating_add(1);
        self.version_floor = self.version_floor.max(floor);
        self.versions.clear();

        let auth_floor = self.next_auth_version;
        self.next_auth_version = self.next_auth_version.saturating_add(1);
        self.auth_version_floor = self.auth_version_floor.max(auth_floor);
        self.auth_versions.clear();

        for (key, (_, pinned_ver)) in &mut self.pinned_auth_versions {
            if key.0 == tenant && bucket.is_none_or(|target_bucket| key.1 == target_bucket) {
                *pinned_ver = self.auth_version_floor;
            }
        }
    }

    fn get(
        &self,
        key: &(&str, &str, &str),
        now: tokio::time::Instant,
    ) -> Option<(Arc<IndexRecord>, bool)> {
        let key_ref: &dyn IndexKeyRef = key;
        self.records.get(key_ref).and_then(|(cached_at, record)| {
            let age = now.saturating_duration_since(*cached_at);
            if age < INDEX_RECORD_CACHE_TTL {
                Some((record.clone(), age >= INDEX_RECORD_CACHE_TTL / 2))
            } else {
                None
            }
        })
    }

    fn insert(&mut self, key: IndexCacheKey, record: Arc<IndexRecord>, now: tokio::time::Instant) {
        if let Some(existing) = self.records.get_mut(&key) {
            *existing = (now, record);
            self.bump_version(&key);
            return;
        }
        let expired: Vec<IndexCacheKey> = self
            .records
            .iter()
            .filter(|(_, (cached_at, _))| {
                now.saturating_duration_since(*cached_at) >= INDEX_RECORD_CACHE_TTL
            })
            .map(|(entry_key, _)| entry_key.clone())
            .collect();
        for expired_key in expired {
            if self.records.remove(&expired_key).is_some() {
                self.bump_prune_version(&expired_key);
            }
        }
        while self.records.len() >= MAX_CACHED_INDEX_RECORDS {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if self.records.remove(&oldest).is_some() {
                self.bump_prune_version(&oldest);
            }
        }
        self.order.retain(|entry| self.records.contains_key(entry));
        self.order.push_back(key.clone());
        self.records.insert(key.clone(), (now, record));
        self.bump_version(&key);
    }

    fn invalidate(&mut self, tenant: &str, bucket: &str, name: &str) -> Option<Arc<IndexRecord>> {
        let key = (tenant, bucket, name);
        let key_ref: &dyn IndexKeyRef = &key;
        let removed = self.records.remove(key_ref).map(|(_, record)| record);
        if removed.is_some() {
            self.order.retain(|entry| entry.parts() != key);
        }
        self.bump_version(&IndexCacheKey(
            tenant.to_owned(),
            bucket.to_owned(),
            name.to_owned(),
        ));
        removed
    }

    fn invalidate_bucket(&mut self, tenant: &str, bucket: &str) -> Vec<Arc<IndexRecord>> {
        let mut removed = Vec::new();
        self.records.retain(|key, (_, record)| {
            if key.0 == tenant && key.1 == bucket {
                removed.push(record.clone());
                false
            } else {
                true
            }
        });
        self.order
            .retain(|key| !(key.0 == tenant && key.1 == bucket));
        self.bump_floor_scoped(tenant, Some(bucket));
        removed
    }

    fn invalidate_tenant(&mut self, tenant: &str) {
        self.records.retain(|key, _| key.0 != tenant);
        self.order.retain(|key| key.0 != tenant);
        self.bump_floor_scoped(tenant, None);
    }
}

trait GlobalTreeKeyRef {
    fn parts(&self) -> (&str, &str);
}

impl PartialEq for dyn GlobalTreeKeyRef + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.parts() == other.parts()
    }
}

impl Eq for dyn GlobalTreeKeyRef + '_ {}

impl Hash for dyn GlobalTreeKeyRef + '_ {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.parts().hash(state);
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct GlobalTreeKey(String, String);

impl Hash for GlobalTreeKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.parts().hash(state);
    }
}

impl GlobalTreeKeyRef for GlobalTreeKey {
    fn parts(&self) -> (&str, &str) {
        (&self.0, &self.1)
    }
}

impl GlobalTreeKeyRef for (&str, &str) {
    fn parts(&self) -> (&str, &str) {
        *self
    }
}

impl<'a> Borrow<dyn GlobalTreeKeyRef + 'a> for GlobalTreeKey {
    fn borrow(&self) -> &(dyn GlobalTreeKeyRef + 'a) {
        self
    }
}

struct WarmHintFlight {
    epoch: u64,
    eviction_epoch: u64,
    physical_index_id: String,
    record: Arc<IndexRecord>,
    abort: Option<tokio::task::AbortHandle>,
    done: tokio::sync::watch::Receiver<bool>,
}

struct WarmHintStarted {
    epoch: u64,
    permit: OwnedSemaphorePermit,
    done_tx: tokio::sync::watch::Sender<bool>,
}

enum WarmHintBegin {
    InFlight,
    AlreadyWarm,
    Skipped,
    Started(WarmHintStarted),
}

struct WarmHintRecentEntry {
    cached_at: tokio::time::Instant,
    flight_epoch: u64,
    eviction_epoch: u64,
    physical_index_id: String,
    record: Arc<IndexRecord>,
}

struct WarmHintSnapshot {
    flight: Option<(u64, String, Arc<IndexRecord>)>,
    recent: Option<(tokio::time::Instant, u64, u64, String, Arc<IndexRecord>)>,
}

impl WarmHintSnapshot {
    fn has_mismatched(&self, replacement: &IndexRecord) -> bool {
        self.flight
            .as_ref()
            .is_some_and(|(_, _, rec)| !same_physical_record(rec, replacement))
            || self
                .recent
                .as_ref()
                .is_some_and(|(_, _, _, _, rec)| !same_physical_record(rec, replacement))
    }
}

struct WarmHintTracker {
    in_flight: HashMap<IndexCacheKey, WarmHintFlight>,
    recent: LruCache<IndexCacheKey, WarmHintRecentEntry>,
    next_epoch: u64,
}

impl Default for WarmHintTracker {
    fn default() -> Self {
        Self {
            in_flight: HashMap::new(),
            recent: LruCache::new(
                NonZeroUsize::new(WARM_HINT_CACHE_CAP).expect("warm hint cache cap must be > 0"),
            ),
            next_epoch: 1,
        }
    }
}

impl WarmHintTracker {
    fn begin(
        &mut self,
        key: &IndexCacheKey,
        cooldown: Duration,
        eviction_epoch: u64,
        record: &Arc<IndexRecord>,
        acquire_permit: impl FnOnce() -> Option<OwnedSemaphorePermit>,
    ) -> WarmHintBegin {
        let physical_index_id = record.id.index.as_str();
        let now = tokio::time::Instant::now();
        if let Some(existing) = self.in_flight.get(key) {
            if existing.eviction_epoch == eviction_epoch
                && same_physical_record(&existing.record, record)
            {
                return WarmHintBegin::InFlight;
            }
            if let Some(stale) = self.in_flight.remove(key)
                && let Some(abort) = stale.abort
            {
                abort.abort();
            }
        }
        if self.recent.peek(key).is_some_and(|entry| {
            entry.eviction_epoch == eviction_epoch
                && same_physical_record(&entry.record, record)
                && now.saturating_duration_since(entry.cached_at) < cooldown
        }) {
            return WarmHintBegin::AlreadyWarm;
        }
        if tokio::runtime::Handle::try_current().is_err() {
            return WarmHintBegin::Skipped;
        }
        let Some(permit) = acquire_permit() else {
            return WarmHintBegin::Skipped;
        };
        let epoch = self.next_epoch;
        self.next_epoch = self.next_epoch.saturating_add(1);
        let (done_tx, done) = tokio::sync::watch::channel(false);
        self.in_flight.insert(
            key.clone(),
            WarmHintFlight {
                epoch,
                eviction_epoch,
                physical_index_id: physical_index_id.to_owned(),
                record: Arc::clone(record),
                abort: None,
                done,
            },
        );
        WarmHintBegin::Started(WarmHintStarted {
            epoch,
            permit,
            done_tx,
        })
    }

    fn attach_abort(&mut self, key: &IndexCacheKey, epoch: u64, abort: tokio::task::AbortHandle) {
        if let Some(flight) = self.in_flight.get_mut(key)
            && flight.epoch == epoch
        {
            flight.abort = Some(abort);
        } else {
            abort.abort();
        }
    }

    fn is_flight_current(&self, key: &IndexCacheKey, epoch: u64) -> bool {
        self.in_flight
            .get(key)
            .is_some_and(|flight| flight.epoch == epoch)
    }

    fn invalidate_key(&mut self, tenant: &str, bucket: &str, name: &str) {
        let key = (tenant, bucket, name);
        let key_ref: &dyn IndexKeyRef = &key;
        self.recent.pop(key_ref);
        if let Some(flight) = self.in_flight.remove(key_ref)
            && let Some(abort) = flight.abort
        {
            abort.abort();
        }
    }

    fn invalidate_key_for_record(
        &mut self,
        tenant: &str,
        bucket: &str,
        name: &str,
        stale: &IndexRecord,
    ) {
        let key = (tenant, bucket, name);
        let key_ref: &dyn IndexKeyRef = &key;
        if self
            .recent
            .peek(key_ref)
            .is_some_and(|entry| same_physical_record(&entry.record, stale))
        {
            self.recent.pop(key_ref);
        }
        if self
            .in_flight
            .get(key_ref)
            .is_some_and(|flight| same_physical_record(&flight.record, stale))
            && let Some(flight) = self.in_flight.remove(key_ref)
            && let Some(abort) = flight.abort
        {
            abort.abort();
        }
    }

    fn invalidate_bucket(&mut self, tenant: &str, bucket: &str) {
        let recent_keys: Vec<IndexCacheKey> = self
            .recent
            .iter()
            .filter(|(k, _)| k.0 == tenant && k.1 == bucket)
            .map(|(k, _)| k.clone())
            .collect();
        for key in recent_keys {
            self.recent.pop(&key);
        }
        let flight_keys: Vec<IndexCacheKey> = self
            .in_flight
            .keys()
            .filter(|k| k.0 == tenant && k.1 == bucket)
            .cloned()
            .collect();
        for key in flight_keys {
            if let Some(flight) = self.in_flight.remove(&key)
                && let Some(abort) = flight.abort
            {
                abort.abort();
            }
        }
    }

    fn invalidate_tenant(&mut self, tenant: &str) {
        let recent_keys: Vec<IndexCacheKey> = self
            .recent
            .iter()
            .filter(|(k, _)| k.0 == tenant)
            .map(|(k, _)| k.clone())
            .collect();
        for key in recent_keys {
            self.recent.pop(&key);
        }
        let flight_keys: Vec<IndexCacheKey> = self
            .in_flight
            .keys()
            .filter(|k| k.0 == tenant)
            .cloned()
            .collect();
        for key in flight_keys {
            if let Some(flight) = self.in_flight.remove(&key)
                && let Some(abort) = flight.abort
            {
                abort.abort();
            }
        }
    }

    fn invalidate_all(&mut self) {
        self.recent.clear();
        for (_, flight) in self.in_flight.drain() {
            if let Some(abort) = flight.abort {
                abort.abort();
            }
        }
    }
}

#[derive(Default)]
struct WarmHintLifecycle(Arc<std::sync::Mutex<WarmHintTracker>>);

impl std::ops::Deref for WarmHintLifecycle {
    type Target = Arc<std::sync::Mutex<WarmHintTracker>>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Drop for WarmHintLifecycle {
    fn drop(&mut self) {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .invalidate_all();
    }
}

struct WarmHintFlightGuard {
    tracker: Arc<std::sync::Mutex<WarmHintTracker>>,
    engine: Arc<Engine>,
    key: IndexCacheKey,
    epoch: u64,
    start_eviction_epoch: u64,
    physical_index_id: String,
    permit: Option<OwnedSemaphorePermit>,
    completed_cleanly: bool,
    done_tx: tokio::sync::watch::Sender<bool>,
}

impl Drop for WarmHintFlightGuard {
    fn drop(&mut self) {
        {
            let mut state = self.tracker.lock().unwrap_or_else(|e| e.into_inner());
            if state
                .in_flight
                .get(&self.key)
                .is_some_and(|flight| flight.epoch == self.epoch)
            {
                let removed = state.in_flight.remove(&self.key);
                if self.completed_cleanly
                    && self.engine.current_tenant_eviction_epoch(&self.key.0)
                        == self.start_eviction_epoch
                    && let Some(flight) = removed
                {
                    state.recent.put(
                        self.key.clone(),
                        WarmHintRecentEntry {
                            cached_at: tokio::time::Instant::now(),
                            flight_epoch: flight.epoch,
                            eviction_epoch: self.start_eviction_epoch,
                            physical_index_id: self.physical_index_id.clone(),
                            record: flight.record,
                        },
                    );
                }
            }
            // Drop permit under the tracker mutex so any observer waiting on `in_flight` removal
            // or `wait_for_warm_hint` cannot race ahead of permit release.
            drop(self.permit.take());
        }
        let _ = self.done_tx.send(true);
    }
}

const GLOBAL_TREE_VERSION_CACHE_ENTRIES: usize = 8_192;
const MAX_ACTIVE_LOAD_RETIRED_SHARD_SETS: usize = 16;

struct ActiveGlobalTreeLoad {
    key: GlobalTreeKey,
    retired_shard_sets: Vec<Arc<[IndexId]>>,
    overflowed: bool,
}

struct GlobalTreeCache {
    entries: HashMap<GlobalTreeKey, CachedGlobalTreeEntry>,
    versions: LruCache<GlobalTreeKey, u64>,
    pinned_versions: HashMap<GlobalTreeKey, (usize, u64)>,
    active_load_retired_shards: HashMap<u64, ActiveGlobalTreeLoad>,
    next_load_id: u64,
    retired_shard_sets: LruCache<(GlobalTreeKey, Arc<[IndexId]>), u64>,
    shard_retire_seq: u64,
    version_floor: u64,
    next_version: u64,
}

impl Default for GlobalTreeCache {
    fn default() -> Self {
        let cap = MAX_CACHED_GLOBAL_TREES.max(256);
        Self {
            entries: HashMap::new(),
            versions: LruCache::new(
                NonZeroUsize::new(GLOBAL_TREE_VERSION_CACHE_ENTRIES)
                    .expect("global tree version cap must be > 0"),
            ),
            pinned_versions: HashMap::new(),
            active_load_retired_shards: HashMap::new(),
            next_load_id: 1,
            retired_shard_sets: LruCache::new(
                NonZeroUsize::new(cap * 4).expect("retired shard set cap must be > 0"),
            ),
            shard_retire_seq: 0,
            version_floor: 0,
            next_version: 1,
        }
    }
}

struct OwnedGlobalTreeLoadGuard {
    cache: Arc<RwLock<GlobalTreeCache>>,
    load_id: u64,
}

impl Drop for OwnedGlobalTreeLoadGuard {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.cache.write() {
            guard.unpin_load(self.load_id);
        }
    }
}

impl GlobalTreeCache {
    fn slot_version(&self, key: &dyn GlobalTreeKeyRef) -> u64 {
        self.pinned_versions
            .get(key)
            .map(|(_, ver)| *ver)
            .or_else(|| self.versions.peek(key).copied())
            .unwrap_or(self.version_floor)
    }

    fn current_shard_retire_seq(&self) -> u64 {
        self.shard_retire_seq
    }

    fn pin_load(&mut self, key: GlobalTreeKey) -> (u64, u64) {
        let current = self.slot_version(&key as &dyn GlobalTreeKeyRef);
        let pinned_ver = match self.pinned_versions.get_mut(&key) {
            Some((count, ver)) => {
                *count += 1;
                *ver
            }
            None => {
                self.pinned_versions.insert(key.clone(), (1, current));
                current
            }
        };
        let load_id = self.next_load_id;
        self.next_load_id = self.next_load_id.wrapping_add(1);
        self.active_load_retired_shards.insert(
            load_id,
            ActiveGlobalTreeLoad {
                key,
                retired_shard_sets: Vec::new(),
                overflowed: false,
            },
        );
        (load_id, pinned_ver)
    }

    fn unpin_load(&mut self, load_id: u64) {
        let Some(load) = self.active_load_retired_shards.remove(&load_id) else {
            return;
        };
        let key = load.key;
        let Some((count, _)) = self.pinned_versions.get_mut(&key) else {
            return;
        };
        *count -= 1;
        if *count == 0 {
            let (_, final_ver) = self
                .pinned_versions
                .remove(&key)
                .expect("checked pinned global tree version");
            if final_ver > self.version_floor
                && self.versions.peek(&key).is_none()
                && let Some((evicted_key, evicted)) = self.versions.push(key.clone(), final_ver)
                && evicted_key != key
            {
                self.version_floor = self.version_floor.max(evicted);
            }
        }
    }

    fn is_shard_set_retired_for_load(
        &self,
        load_id: u64,
        tenant: &str,
        logical_index: &str,
        shard_ids: &[IndexId],
        start_retire_seq: u64,
    ) -> bool {
        if let Some(load) = self.active_load_retired_shards.get(&load_id)
            && load.key.0 == tenant
            && load.key.1 == logical_index
            && (load.overflowed
                || load
                    .retired_shard_sets
                    .iter()
                    .any(|shards| shards.as_ref() == shard_ids))
        {
            return true;
        }
        let lookup = (
            GlobalTreeKey(tenant.to_owned(), logical_index.to_owned()),
            Arc::from(shard_ids),
        );
        self.retired_shard_sets
            .peek(&lookup)
            .is_some_and(|&seq| seq > start_retire_seq)
    }

    fn bump_version(&mut self, key: GlobalTreeKey) -> u64 {
        let ver = self.next_version;
        self.next_version = self.next_version.saturating_add(1);
        if let Some((_, pinned)) = self.pinned_versions.get_mut(&key) {
            *pinned = ver;
        }
        if let Some((evicted_key, evicted)) = self.versions.push(key.clone(), ver)
            && evicted_key != key
        {
            self.version_floor = self.version_floor.max(evicted);
        }
        ver
    }

    fn retire_batch_preserving(
        &mut self,
        retired_keys: &[(&str, &str)],
        exclusive_root: Option<(&str, &str, &[IndexId])>,
        preserved_keys: &[(&str, &str)],
    ) -> bool {
        let mut owned_exclusively = false;
        if let Some((tenant, logical_index, stale_shards)) = exclusive_root {
            self.shard_retire_seq = self.shard_retire_seq.saturating_add(1);
            let stale_arc: Arc<[IndexId]> = Arc::from(stale_shards);
            let key_owned = GlobalTreeKey(tenant.to_owned(), logical_index.to_owned());
            self.retired_shard_sets
                .push((key_owned, Arc::clone(&stale_arc)), self.shard_retire_seq);
            for load in self.active_load_retired_shards.values_mut() {
                if load.key.0 == tenant
                    && load.key.1 == logical_index
                    && !load.overflowed
                    && !load
                        .retired_shard_sets
                        .iter()
                        .any(|existing| existing.as_ref() == stale_shards)
                {
                    if load.retired_shard_sets.len() >= MAX_ACTIVE_LOAD_RETIRED_SHARD_SETS {
                        load.retired_shard_sets.clear();
                        load.overflowed = true;
                    } else {
                        load.retired_shard_sets.push(Arc::clone(&stale_arc));
                    }
                }
            }
            let root_key = (tenant, logical_index);
            let root_ref: &dyn GlobalTreeKeyRef = &root_key;
            owned_exclusively = self.entries.get(root_ref).is_some_and(|entry| {
                entry.tree.as_ref().is_some_and(|tree| {
                    tree.manifest.shard_count == stale_shards.len()
                        && tree.manifest.shard_ids.iter().eq(stale_shards.iter())
                })
            });
        }
        if retired_keys.is_empty() && !owned_exclusively {
            return false;
        }
        let mut retired_set: HashSet<(&str, &str)> =
            HashSet::with_capacity(retired_keys.len() + usize::from(owned_exclusively));
        for &k in retired_keys {
            retired_set.insert(k);
        }
        if let Some((tenant, logical_index, _)) = exclusive_root
            && owned_exclusively
        {
            retired_set.insert((tenant, logical_index));
        }
        let mut seen_preserved: HashSet<(&str, &str)> =
            HashSet::with_capacity(preserved_keys.len());
        let mut preserved_versions: Vec<(GlobalTreeKey, u64)> =
            Vec::with_capacity(preserved_keys.len());
        for &(tenant, logical_index) in preserved_keys {
            if !retired_set.contains(&(tenant, logical_index))
                && seen_preserved.insert((tenant, logical_index))
            {
                let key = GlobalTreeKey(tenant.to_owned(), logical_index.to_owned());
                let ver = self.slot_version(&key as &dyn GlobalTreeKeyRef);
                preserved_versions.push((key, ver));
            }
        }
        for &(tenant, logical_index) in &retired_set {
            self.invalidate(tenant, logical_index);
        }
        for (p_key, p_ver) in preserved_versions {
            if let Some((evicted_key, evicted)) = self.versions.push(p_key.clone(), p_ver)
                && evicted_key != p_key
            {
                self.version_floor = self.version_floor.max(evicted);
            }
        }
        owned_exclusively
    }

    fn get(
        &self,
        key: &(&str, &str),
        now: tokio::time::Instant,
        current_eviction_epoch: u64,
    ) -> Option<(Option<Arc<crate::checkpoint::LoadedGlobalReadTree>>, bool)> {
        let key_ref: &dyn GlobalTreeKeyRef = key;
        self.entries.get(key_ref).and_then(|entry| {
            let age = now.saturating_duration_since(entry.cached_at);
            if entry.eviction_epoch == current_eviction_epoch && age < GLOBAL_TREE_CACHE_TTL {
                Some((entry.tree.clone(), age >= GLOBAL_TREE_CACHE_TTL / 2))
            } else {
                None
            }
        })
    }

    fn insert(
        &mut self,
        key: GlobalTreeKey,
        tree: Option<Arc<crate::checkpoint::LoadedGlobalReadTree>>,
        now: tokio::time::Instant,
        eviction_epoch: u64,
    ) {
        let new_entry = CachedGlobalTreeEntry {
            cached_at: now,
            eviction_epoch,
            tree,
        };
        if let Some(existing) = self.entries.get_mut(&key) {
            *existing = new_entry;
            self.bump_version(key);
            return;
        }
        let expired: Vec<GlobalTreeKey> = self
            .entries
            .iter()
            .filter(|(_, entry)| {
                now.saturating_duration_since(entry.cached_at) >= GLOBAL_TREE_CACHE_TTL
            })
            .map(|(entry_key, _)| entry_key.clone())
            .collect();
        for expired_key in expired {
            if self.entries.remove(&expired_key).is_some() {
                self.bump_version(expired_key);
            }
        }
        while self.entries.len() >= MAX_CACHED_GLOBAL_TREES {
            let Some(oldest_key) = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.cached_at)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            if self.entries.remove(&oldest_key).is_some() {
                self.bump_version(oldest_key);
            }
        }
        self.entries.insert(key.clone(), new_entry);
        self.bump_version(key);
    }

    fn invalidate(&mut self, tenant: &str, logical_index: &str) {
        let key = (tenant, logical_index);
        let key_ref: &dyn GlobalTreeKeyRef = &key;
        self.entries.remove(key_ref);
        self.bump_version(GlobalTreeKey(tenant.to_owned(), logical_index.to_owned()));
    }

    fn invalidate_tenant(&mut self, tenant: &str) {
        self.entries.retain(|key, _| key.0 != tenant);
        let floor = self.next_version;
        self.next_version = self.next_version.saturating_add(1);
        let matching: Vec<GlobalTreeKey> = self
            .versions
            .iter()
            .filter(|(key, _)| key.0 == tenant)
            .map(|(key, _)| key.clone())
            .collect();
        for key in matching {
            self.versions.pop(&key);
        }
        self.version_floor = self.version_floor.max(floor);
        for (key, (_, pinned_ver)) in &mut self.pinned_versions {
            if key.0 == tenant {
                *pinned_ver = self.version_floor;
            }
        }
    }
}

struct WarmFlightFence<'a> {
    tracker: &'a std::sync::Mutex<WarmHintTracker>,
    key: &'a IndexCacheKey,
    epoch: u64,
    cancelled: &'a AtomicBool,
}

struct GlobalTreeRefreshFence<'a> {
    cache: &'a RwLock<GlobalTreeCache>,
    cache_epoch: &'a AtomicU64,
    fg_inflight:
        &'a std::sync::Mutex<HashMap<GlobalTreeKey, std::sync::Weak<tokio::sync::Mutex<()>>>>,
    expected_epochs: (u64, u64, u64),
    load_id: u64,
    start_retire_seq: u64,
    require_fresh_existing: bool,
    warm_flight: Option<WarmFlightFence<'a>>,
}

async fn refresh_global_tree_entry(
    engine: &Engine,
    fence: GlobalTreeRefreshFence<'_>,
    tenant: &str,
    logical_index: &str,
    should_commit: impl Fn() -> bool,
) -> bool {
    let (expected_epoch, expected_eviction_epoch, expected_version) = fence.expected_epochs;
    let key_ref = (tenant, logical_index);
    {
        // Always follow global lock order: warm_hint_tracker -> global_tree_cache -> global_tree_inflight.
        let _warm_guard = match &fence.warm_flight {
            Some(wf) => {
                if wf.cancelled.load(Ordering::Relaxed) {
                    return false;
                }
                let guard = wf.tracker.lock().unwrap_or_else(|e| e.into_inner());
                if !guard.is_flight_current(wf.key, wf.epoch) {
                    return false;
                }
                Some(guard)
            }
            None => None,
        };
        let now = tokio::time::Instant::now();
        let guard = fence.cache.read().expect("global tree cache lock");
        let fg_active = fence
            .fg_inflight
            .lock()
            .expect("global tree inflight lock")
            .get(&key_ref as &dyn GlobalTreeKeyRef)
            .is_some_and(|w| w.strong_count() > 0);
        let entry_ok = !fence.require_fresh_existing
            || guard.get(&key_ref, now, expected_eviction_epoch).is_some();
        if fence.cache_epoch.load(Ordering::Acquire) != expected_epoch
            || engine.current_tenant_eviction_epoch(tenant) != expected_eviction_epoch
            || guard.slot_version(&key_ref as &dyn GlobalTreeKeyRef) != expected_version
            || fg_active
            || !entry_ok
            || !should_commit()
        {
            return false;
        }
    }
    let Ok(loaded) =
        crate::checkpoint::load_global_read_tree(engine.blobs(), tenant, logical_index).await
    else {
        return false;
    };
    let loaded = loaded.map(Arc::new);
    // Keep global lock order: acquire warm_hint_tracker before global_tree_cache write lock.
    let _warm_guard = match &fence.warm_flight {
        Some(wf) => {
            if wf.cancelled.load(Ordering::Relaxed) {
                return false;
            }
            let guard = wf.tracker.lock().unwrap_or_else(|e| e.into_inner());
            if !guard.is_flight_current(wf.key, wf.epoch) {
                return false;
            }
            Some(guard)
        }
        None => None,
    };
    let now = tokio::time::Instant::now();
    let mut guard = fence.cache.write().expect("global tree cache lock");
    let fg_active = fence
        .fg_inflight
        .lock()
        .expect("global tree inflight lock")
        .get(&key_ref as &dyn GlobalTreeKeyRef)
        .is_some_and(|w| w.strong_count() > 0);
    let entry_ok = !fence.require_fresh_existing
        || guard.get(&key_ref, now, expected_eviction_epoch).is_some();
    let retired_tree = loaded.as_ref().is_some_and(|tree| {
        guard.is_shard_set_retired_for_load(
            fence.load_id,
            tenant,
            logical_index,
            &tree.manifest.shard_ids,
            fence.start_retire_seq,
        )
    });
    if !retired_tree
        && fence.cache_epoch.load(Ordering::Acquire) == expected_epoch
        && engine.current_tenant_eviction_epoch(tenant) == expected_eviction_epoch
        && guard.slot_version(&key_ref as &dyn GlobalTreeKeyRef) == expected_version
        && !fg_active
        && entry_ok
        && should_commit()
    {
        guard.insert(
            GlobalTreeKey(tenant.to_owned(), logical_index.to_owned()),
            loaded,
            now,
            expected_eviction_epoch,
        );
        true
    } else {
        false
    }
}

struct BgInflightGuard<K: Eq + Hash> {
    inflight: Arc<std::sync::Mutex<HashSet<K>>>,
    key: Option<K>,
    _permit: OwnedSemaphorePermit,
}

impl<K: Eq + Hash> Drop for BgInflightGuard<K> {
    fn drop(&mut self) {
        if let Some(key) = self.key.take()
            && let Ok(mut guard) = self.inflight.lock()
        {
            guard.remove(&key);
        }
    }
}

fn acquire_flight_gate<K, Q>(
    inflight: &std::sync::Mutex<HashMap<K, std::sync::Weak<tokio::sync::Mutex<()>>>>,
    key_ref: &Q,
    make_key: impl FnOnce() -> K,
) -> Arc<tokio::sync::Mutex<()>>
where
    K: Eq + Hash + Borrow<Q>,
    Q: Eq + Hash + ?Sized,
{
    let mut map = inflight.lock().expect("inflight lock");
    map.retain(|_, weak| weak.strong_count() > 0);
    if let Some(existing) = map.get(key_ref).and_then(std::sync::Weak::upgrade) {
        return existing;
    }
    let gate = Arc::new(tokio::sync::Mutex::new(()));
    map.insert(make_key(), Arc::downgrade(&gate));
    gate
}

pub struct ApiConfig {
    pub region: String,
    pub account_id: String,
    pub writer_owner: String,
}
pub struct ApiResponse {
    pub status: u16,
    pub body: Value,
    pub error_code: Option<&'static str>,
    pub request_id: String,
    pub resource_id: Option<String>,
    pub retry_after_ms: Option<u64>,
}
pub struct Api {
    writer_routes: Option<Arc<WriterRoutes>>,
    cell_placement: Option<Arc<crate::cell_placement::CellPlacementFence>>,
    pub(super) admission: Option<Arc<crate::admission::LocalAdmission>>,
    pub(super) engine: Arc<Engine>,
    pub(super) catalog: Arc<dyn Catalog>,
    // Lock ordering: always acquire `warm_hint_tracker` before `index_cache`, and `index_cache`
    // before `{ index_cache_inflight, global_tree_cache -> global_tree_inflight, Engine }`.
    index_cache: Arc<RwLock<IndexRecordCache>>,
    index_cache_epoch: Arc<AtomicU64>,
    rebalance_fences:
        std::sync::Mutex<HashMap<IndexCacheKey, std::sync::Weak<RebalanceFenceState>>>,
    // Lock ordering: always acquire `index_cache` before `index_cache_inflight`.
    index_cache_inflight:
        Arc<std::sync::Mutex<HashMap<IndexCacheKey, std::sync::Weak<tokio::sync::Mutex<()>>>>>,
    index_cache_bg_inflight: Arc<std::sync::Mutex<HashSet<IndexCacheKey>>>,
    index_cache_bg_sem: Arc<Semaphore>,
    pub(super) strong_index_verify_coalescer:
        crate::engine::LinearizableKeyCoalescer<(String, String, String), IndexRecord>,
    global_tree_cache: Arc<RwLock<GlobalTreeCache>>,
    global_tree_epoch: Arc<AtomicU64>,
    // Lock ordering: always acquire `global_tree_cache` before `global_tree_inflight`.
    global_tree_inflight: GlobalTreeInflightMap,
    global_tree_bg_inflight: Arc<std::sync::Mutex<HashSet<GlobalTreeKey>>>,
    global_tree_bg_sem: Arc<Semaphore>,
    // Lock order: `group_directory_cache` -> `group_directory_publish_order`
    // -> `verified_group_directory_views` -> `filter_eligibility_cache`.
    // Never acquire other cache/engine locks while holding any of these locks.
    group_directory_cache: Arc<RwLock<crate::checkpoint::GroupDirectoryCache>>,
    group_directory_publish_order: Arc<parking_lot::Mutex<GroupDirectoryPublishOrder>>,
    verified_group_directory_views: Arc<
        parking_lot::RwLock<
            LruCache<
                crate::checkpoint::GroupDirectoryCacheKey,
                Arc<crate::checkpoint::group_directory::VerifiedGroupDirectoryView>,
            >,
        >,
    >,
    filter_eligibility_cache: Arc<FilterEligibilityCache>,
    // Leaf lock: never acquire other cache/engine locks while holding `warm_snapshot_refresh_last_ms`.
    warm_snapshot_refresh_last_ms:
        Arc<parking_lot::Mutex<LruCache<crate::checkpoint::GroupDirectoryCacheKey, u64>>>,
    // Leaf lock: never acquire other cache/engine locks while holding `group_directory_refresh_last_ms`.
    group_directory_refresh_last_ms:
        Arc<parking_lot::Mutex<LruCache<crate::checkpoint::GroupDirectoryCacheKey, u64>>>,
    group_directory_refresh_in_flight: Arc<std::sync::atomic::AtomicUsize>,
    group_directory_enabled: bool,
    index_freshness_cache: Arc<crate::checkpoint::snapshot_freshness::IndexFreshnessCache>,
    // Leaf lock: never acquire other cache/engine locks while holding `freshness_absent_until`.
    freshness_absent_until: Arc<parking_lot::Mutex<FreshnessAbsentCache>>,
    freshness_authority_enabled: bool,
    warm_hint_tracker: WarmHintLifecycle,
    warm_hint_sem: Arc<Semaphore>,
    warm_hint_cooldown: Duration,
    pub(super) config: ApiConfig,
    operations: Semaphore,
    rebalance_ops: Semaphore,
    writes: write_admission::WriteAdmission,
    group_queue: Option<group_commit::GroupQueue>,
    usage_meter: Option<Arc<crate::metering::UsageMeter>>,
    pub(super) default_index_shards: usize,
    pub(super) global_tree_shard_probes: usize,
    page_token_key: Zeroizing<[u8; 32]>,
    clock_epoch_ms: u64,
    clock_start: tokio::time::Instant,
}
fn is_false(value: &bool) -> bool {
    !*value
}
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct PageTokenPayload {
    pub(super) v: u8,
    pub(super) t: String,
    pub(super) i: String,
    pub(super) d: bool,
    pub(super) m: bool,
    pub(super) r: usize,
    pub(super) e: u64,
    pub(super) k: String,
    pub(super) c: Snapshot,
    #[serde(default, skip_serializing_if = "is_false")]
    pub(super) sharded: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) segment_count: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) segment_index: Option<u32>,
}

#[derive(Debug, Clone)]
pub(super) struct Failure {
    pub(super) status: u16,
    pub(super) code: &'static str,
    pub(super) message: &'static str,
}
pub(super) type ApiResult<T> = std::result::Result<T, Failure>;
pub(super) fn invalid(message: &'static str) -> Failure {
    Failure {
        status: 400,
        code: "ValidationException",
        message,
    }
}
pub(super) fn unavailable() -> Failure {
    Failure {
        status: 503,
        code: "ServiceUnavailableException",
        message: "Service temporarily unavailable",
    }
}

fn report_read_unavailable(
    operation: &str,
    request_id: &str,
    stage: &'static str,
    reason: &'static str,
) {
    if matches!(operation, "GetVectors" | "QueryVectors") {
        crate::observability::emit_operational_log(
            "warn",
            "read_unavailable",
            "read request unavailable",
            json!({
                "operation": operation,
                "request_id": request_id,
                "stage": stage,
                "reason": reason,
            }),
        );
    }
}

pub(super) fn read_failure(
    operation: &str,
    request_id: &str,
    stage: &'static str,
    error: Error,
) -> Failure {
    let reason = match &error {
        Error::Capacity(reason) => crate::metrics::capacity_resource(reason),
        Error::LeaseExpired => "lease_expired",
        Error::ObjectStorage { .. } => "object_storage",
        _ => "dependency",
    };
    let failure = Failure::from(error);
    if failure.status == 503 {
        report_read_unavailable(operation, request_id, stage, reason);
    }
    failure
}

pub(super) fn read_catalog_failure(
    operation: &str,
    request_id: &str,
    stage: &'static str,
    failure: Failure,
) -> Failure {
    if failure.status == 503 {
        report_read_unavailable(operation, request_id, stage, "catalog_dependency");
    }
    failure
}

fn write_failure_ref(engine: &Engine, stage: &'static str, error: &Error) -> Failure {
    if matches!(error, Error::Capacity(_)) {
        return write_rejection(engine, "engine_capacity");
    }
    // Capture the first integrity failure per process without logging
    // request data or turning error strings into metric labels.
    if let Error::Corrupt(reason) = error {
        static FIRST_INTEGRITY_ERROR: std::sync::Once = std::sync::Once::new();
        FIRST_INTEGRITY_ERROR.call_once(|| {
            crate::observability::emit_operational_log(
                "error",
                "write_integrity_error",
                "integrity verification failed during write",
                serde_json::json!({
                    "stage": stage,
                    "reason_sha256": crate::engine::hex_digest(reason.as_bytes()),
                }),
            );
        });
    }
    if matches!(
        error,
        Error::LeaseExpired | Error::Dependency(_) | Error::ObjectStorage { .. }
    ) {
        engine
            .metrics()
            .observe_api_write_unavailable(stage, Some(error));
    }
    #[cfg(feature = "lexical-search")]
    if matches!(error, Error::TextIndex { .. }) {
        engine
            .metrics()
            .observe_api_write_unavailable(stage, Some(error));
    }
    failure_from_error_ref(error)
}

fn write_rejection(engine: &Engine, reason: &'static str) -> Failure {
    engine.metrics().observe_index_write_rejection(reason);
    Failure {
        status: 429,
        code: "TooManyRequestsException",
        message: "Too many concurrent writes to this index",
    }
}
fn failure_from_error_ref(error: &Error) -> Failure {
    match error {
        Error::Invalid(_) => invalid("Invalid vector request"),
        Error::Unsupported(message) => Failure {
            status: 501,
            code: "NotImplementedException",
            message,
        },
        Error::QuotaExceeded(_) => Failure {
            status: 400,
            code: "ServiceQuotaExceededException",
            message: "Durable quota exceeded",
        },
        Error::PolicyDenied => Failure {
            status: 403,
            code: "AccessDeniedException",
            message: "Tenant policy denies this mutation",
        },
        Error::RecoveryProtected => Failure {
            status: 409,
            code: "ConflictException",
            message: "Resource is retained by a recovery point",
        },
        Error::Unauthorized => Failure {
            status: 403,
            code: "AccessDeniedException",
            message: "Access denied",
        },
        Error::NotFound => Failure {
            status: 404,
            code: "NotFoundException",
            message: "Resource not found",
        },
        Error::AlreadyExists
        | Error::IdempotencyConflict
        | Error::GenerationConflict
        | Error::Fenced => Failure {
            status: 409,
            code: "ConflictException",
            message: "Resource or writer conflict",
        },
        Error::UnknownOutcome => Failure {
            status: 408,
            code: "RequestTimeoutException",
            message: "Request outcome unknown; reconcile current state before retrying",
        },
        Error::Capacity(_) => Failure {
            status: 429,
            code: "TooManyRequestsException",
            message: "Local capacity exhausted",
        },
        Error::LeaseExpired | Error::Dependency(_) | Error::ObjectStorage { .. } => unavailable(),
        #[cfg(feature = "lexical-search")]
        Error::TextIndex { .. } => unavailable(),
        Error::Corrupt(_) | Error::Json(_) => Failure {
            status: 500,
            code: "InternalServerException",
            message: "Committed state could not be verified",
        },
    }
}
impl From<Error> for Failure {
    fn from(error: Error) -> Self {
        failure_from_error_ref(&error)
    }
}
impl From<CatalogError> for Failure {
    fn from(error: CatalogError) -> Self {
        match error {
            CatalogError::Invalid(_) | CatalogError::StalePage | CatalogError::Unsupported => {
                invalid("Invalid or unsupported catalog request or pagination token")
            }
            CatalogError::NotFound => Self {
                status: 404,
                code: "NotFoundException",
                message: "Resource not found",
            },
            CatalogError::Conflict => Self {
                status: 409,
                code: "ConflictException",
                message: "Resource already exists or conflicts",
            },
            CatalogError::PolicyDenied => Self {
                status: 403,
                code: "AccessDeniedException",
                message: "Tenant policy denies catalog growth",
            },
            CatalogError::QuotaExceeded(_) => Self {
                status: 400,
                code: "ServiceQuotaExceededException",
                message: "Durable catalog quota exceeded",
            },
            CatalogError::Capacity => Self {
                status: 400,
                code: "ServiceQuotaExceededException",
                message: "Catalog capacity exceeded",
            },
            CatalogError::UnknownOutcome => Self {
                status: 408,
                code: "RequestTimeoutException",
                message: "Catalog write outcome unknown; reconcile resource incarnation",
            },
            CatalogError::Dependency(cause) => {
                if local_admission_capacity_message(cause.as_ref()).is_some() {
                    Self {
                        status: 429,
                        code: "TooManyRequestsException",
                        message: "Local capacity exhausted",
                    }
                } else {
                    unavailable()
                }
            }
            CatalogError::Corrupt => Self {
                status: 500,
                code: "InternalServerException",
                message: "Catalog state could not be verified",
            },
        }
    }
}
fn local_admission_capacity_message(err: &(dyn std::error::Error + 'static)) -> Option<String> {
    let mut current = Some(err);
    while let Some(source) = current {
        if let Some(s3v_objstore::Error::Capacity(msg)) =
            source.downcast_ref::<s3v_objstore::Error>()
        {
            return Some(msg.clone());
        }
        if let Some(
            s3v_commit::CommitError::Capacity(msg)
            | s3v_commit::CommitError::Object(s3v_objstore::Error::Capacity(msg)),
        ) = source.downcast_ref::<s3v_commit::CommitError>()
        {
            return Some(msg.clone());
        }
        if let Some(Error::Capacity(msg)) = source.downcast_ref::<Error>() {
            return Some(msg.clone());
        }
        current = source.source();
    }
    None
}

/// Converts [`CatalogError`] to internal [`Error`], preserving nested local admission
/// capacity signals as [`Error::Capacity`] (HTTP 429 `TooManyRequestsException` across both
/// native and S3 Vectors routes), genuine storage outages as 503 `ServiceUnavailableException`,
/// and durable catalog quotas as [`Error::QuotaExceeded`].
pub(super) fn catalog_error_to_engine_error(error: CatalogError) -> Error {
    match error {
        CatalogError::Invalid(message) => Error::Invalid(message),
        CatalogError::StalePage | CatalogError::Unsupported => {
            Error::Invalid("unsupported catalog operation".into())
        }
        CatalogError::NotFound => Error::NotFound,
        CatalogError::Conflict => Error::AlreadyExists,
        CatalogError::PolicyDenied => Error::PolicyDenied,
        CatalogError::QuotaExceeded(kind) => Error::QuotaExceeded(kind),
        CatalogError::Capacity => Error::QuotaExceeded("catalog capacity exceeded"),
        CatalogError::UnknownOutcome => Error::UnknownOutcome,
        CatalogError::Dependency(cause) => {
            if let Some(msg) = local_admission_capacity_message(cause.as_ref()) {
                Error::Capacity(msg)
            } else {
                Error::Dependency(cause.to_string())
            }
        }
        CatalogError::Corrupt => Error::Corrupt("catalog state corrupt".into()),
    }
}

fn retire_global_tree_entry(
    global_tree_cache: &RwLock<GlobalTreeCache>,
    global_tree_inflight: &GlobalTreeInflightMap,
    tenant: &str,
    logical_index: &str,
) {
    let mut trees = global_tree_cache.write().expect("global tree cache lock");
    let retired = trees.retire_batch_preserving(&[(tenant, logical_index)], None, &[]);
    let _ = retired;
    global_tree_inflight
        .lock()
        .expect("global tree inflight lock")
        .remove(&(tenant, logical_index) as &dyn GlobalTreeKeyRef);
}

fn retire_physical_index_caches_with(
    engine: &Engine,
    global_tree_cache: &RwLock<GlobalTreeCache>,
    global_tree_inflight: &GlobalTreeInflightMap,
    tenant: &str,
    stale: &IndexRecord,
    preserved: &[&IndexRecord],
) {
    let total_preserved_shards: usize = preserved
        .iter()
        .map(|cur| 1 + cur.effective_shards().len())
        .sum();
    let mut preserved_shard_set: HashSet<&IndexId> = HashSet::with_capacity(total_preserved_shards);
    let mut preserved_shards: Vec<&IndexId> = Vec::with_capacity(total_preserved_shards);
    let mut preserved_tree_set: HashSet<(&str, &str)> =
        HashSet::with_capacity(total_preserved_shards);
    let mut preserved_tree_keys: Vec<(&str, &str)> = Vec::with_capacity(total_preserved_shards);

    for cur in preserved {
        if preserved_shard_set.insert(&cur.id) {
            preserved_shards.push(&cur.id);
        }
        let cur_root_key = (cur.id.tenant.as_str(), cur.id.index.as_str());
        if preserved_tree_set.insert(cur_root_key) {
            preserved_tree_keys.push(cur_root_key);
        }
        for shard_id in cur.effective_shards() {
            if preserved_shard_set.insert(shard_id) {
                preserved_shards.push(shard_id);
            }
            let shard_key = (shard_id.tenant.as_str(), shard_id.index.as_str());
            if preserved_tree_set.insert(shard_key) {
                preserved_tree_keys.push(shard_key);
            }
        }
    }

    let root_shared = preserved_shard_set.contains(&stale.id);
    let same_shard_layout = preserved
        .iter()
        .any(|cur| cur.effective_shards() == stale.effective_shards());
    let stale_shards = stale.effective_shards();
    let mut retired_shard_set: HashSet<&IndexId> = HashSet::with_capacity(stale_shards.len());
    let mut retired_shards: Vec<&IndexId> = Vec::with_capacity(stale_shards.len());
    let mut retired_tree_set: HashSet<(&str, &str)> =
        HashSet::with_capacity(stale_shards.len() + 1);
    let mut retired_tree_keys: Vec<(&str, &str)> = Vec::with_capacity(stale_shards.len() + 1);

    if !root_shared {
        let root_tree = (tenant, stale.id.index.as_str());
        if retired_tree_set.insert(root_tree) {
            retired_tree_keys.push(root_tree);
        }
    }
    for shard_id in stale_shards {
        if !preserved_shard_set.contains(shard_id) && retired_shard_set.insert(shard_id) {
            retired_shards.push(shard_id);
            let shard_tree = (shard_id.tenant.as_str(), shard_id.index.as_str());
            if retired_tree_set.insert(shard_tree) {
                retired_tree_keys.push(shard_tree);
            }
        }
    }
    let exclusive_root = (root_shared && !same_shard_layout).then_some((
        tenant,
        stale.id.index.as_str(),
        stale_shards,
    ));

    if !retired_tree_keys.is_empty() || exclusive_root.is_some() {
        let mut trees = global_tree_cache.write().expect("global tree cache lock");
        let root_retired =
            trees.retire_batch_preserving(&retired_tree_keys, exclusive_root, &preserved_tree_keys);
        if !retired_tree_keys.is_empty() || root_retired {
            let mut inflight = global_tree_inflight
                .lock()
                .expect("global tree inflight lock");
            for &(t, idx) in &retired_tree_keys {
                inflight.remove(&(t, idx) as &dyn GlobalTreeKeyRef);
            }
            if root_retired {
                inflight.remove(&(tenant, stale.id.index.as_str()) as &dyn GlobalTreeKeyRef);
            }
        }
    }
    if !retired_shards.is_empty() {
        engine.evict_retired_physical_index_caches_preserving(&retired_shards, &preserved_shards);
    }
}

#[allow(clippy::too_many_arguments)]
fn retire_physical_index_caches_for_key(
    engine: &Engine,
    warm_hint_tracker: &std::sync::Mutex<WarmHintTracker>,
    index_cache: &RwLock<IndexRecordCache>,
    global_tree_cache: &RwLock<GlobalTreeCache>,
    global_tree_inflight: &GlobalTreeInflightMap,
    key: (&str, &str, &str),
    stale: &IndexRecord,
    known_preserved: &[&IndexRecord],
    invalidate_stale_warm: bool,
) {
    // Keep global lock order: warm_hint_tracker -> index_cache -> global_tree_cache / Engine.
    let mut warm_state = warm_hint_tracker.lock().unwrap_or_else(|e| e.into_inner());
    if invalidate_stale_warm {
        warm_state.invalidate_key_for_record(key.0, key.1, key.2, stale);
    }
    let index_guard = index_cache.read().expect("index cache lock");
    let key_ref: &dyn IndexKeyRef = &key;
    let mut live_records: Vec<Arc<IndexRecord>> = Vec::with_capacity(3);
    let mut push_live = |candidate: &Arc<IndexRecord>| {
        if !same_physical_record(candidate, stale)
            && !known_preserved
                .iter()
                .any(|existing| same_physical_record(existing, candidate))
            && !live_records
                .iter()
                .any(|existing| same_physical_record(existing, candidate))
        {
            live_records.push(Arc::clone(candidate));
        }
    };
    if let Some((_, current)) = index_guard.records.get(key_ref) {
        push_live(current);
    }
    if let Some(flight) = warm_state.in_flight.get(key_ref) {
        push_live(&flight.record);
    }
    if let Some(recent) = warm_state.recent.peek(key_ref) {
        push_live(&recent.record);
    }
    let mut preserved: Vec<&IndexRecord> =
        Vec::with_capacity(known_preserved.len() + live_records.len());
    preserved.extend_from_slice(known_preserved);
    for rec in &live_records {
        preserved.push(rec.as_ref());
    }
    retire_physical_index_caches_with(
        engine,
        global_tree_cache,
        global_tree_inflight,
        key.0,
        stale,
        &preserved,
    );
}

const DEFAULT_MAX_CONCURRENT_REBALANCES: usize = 2;

pub(crate) struct HeldRebalanceFenceGuard {
    _state: Arc<RebalanceFenceState>,
    _guard: tokio::sync::OwnedRwLockReadGuard<()>,
}

pub(crate) struct RebalanceFenceState {
    pub(crate) lock: Arc<tokio::sync::RwLock<()>>,
    authoritative: RwLock<Option<Arc<IndexRecord>>>,
}

impl RebalanceFenceState {
    pub(crate) async fn read_owned(self: &Arc<Self>) -> Arc<HeldRebalanceFenceGuard> {
        let guard = Arc::clone(&self.lock).read_owned().await;
        Arc::new(HeldRebalanceFenceGuard {
            _state: Arc::clone(self),
            _guard: guard,
        })
    }
}

fn record_freshness_key(record: &IndexRecord) -> (u64, usize, u64) {
    (
        record
            .virtual_partition_map
            .as_ref()
            .map_or(0, |m| m.map_version()),
        record.effective_shards().len(),
        record.write_fence_epoch,
    )
}

fn pick_freshest_index_record(
    passed: &IndexRecord,
    auth: Option<Arc<IndexRecord>>,
    cached: Option<Arc<IndexRecord>>,
) -> Option<Arc<IndexRecord>> {
    let mut best: Option<Arc<IndexRecord>> = None;
    for candidate in [auth, cached].into_iter().flatten() {
        if candidate.id != passed.id {
            continue;
        }
        let cand_key = record_freshness_key(&candidate);
        let replace = match &best {
            None => true,
            Some(prev) => cand_key > record_freshness_key(prev),
        };
        if replace {
            best = Some(candidate);
        }
    }
    let best = best?;
    if record_freshness_key(&best) >= record_freshness_key(passed) {
        Some(best)
    } else {
        Some(Arc::new(passed.clone()))
    }
}

pub(in crate::api) struct WarmFilterEligibilityResolution {
    pub(in crate::api) eligibility: sharded::ShardFilterEligibility,
    pub(in crate::api) needs_refresh: bool,
    pub(in crate::api) dir_needs_upgrade: bool,
}

fn verified_view_needs_directory_upgrade(
    engine: &Engine,
    shards: &[IndexId],
    view: &crate::checkpoint::group_directory::VerifiedGroupDirectoryView,
    unmergeable: &[UnmergeableGroupCut],
    last_hint_upgrade_token: s3v_query::snapshot::ShardHintUpgradeToken,
) -> bool {
    let summary = &view.upgrade_summary;
    if summary.groups_len_mismatch || summary.has_unverified_complete_groups {
        return true;
    }
    if summary.is_fully_upgraded_and_verified() {
        return false;
    }
    let groups = view.directory.groups();
    if !summary.hintless_complete_group_indices.is_empty() {
        let has_unrecorded_hintless = summary.hintless_complete_group_indices.iter().any(|&idx| {
            groups
                .get(idx)
                .is_some_and(|g| !is_recorded_unmergeable_group(unmergeable, g))
        });
        if has_unrecorded_hintless
            && engine.shard_hint_upgraded_since(
                &view.binding.tenant,
                shards,
                last_hint_upgrade_token,
            )
        {
            return true;
        }
    }
    if !summary.has_delta_groups && !summary.has_incomplete_groups {
        return false;
    }
    groups.iter().any(|g| {
        if g.has_delta_overlay {
            return !engine.group_member_cuts_unchanged(shards, g);
        }
        if !g.complete {
            return !(is_recorded_unmergeable_group(unmergeable, g)
                && engine.group_member_cuts_unchanged(shards, g));
        }
        false
    })
}

impl Api {
    pub fn with_admission(mut self, admission: Arc<crate::admission::LocalAdmission>) -> Self {
        self.metrics().set_admission_enforced(true);
        self.admission = Some(admission);
        self
    }
    /// Admission is local and occurs only after transport authentication. The permit spans dispatch.
    pub async fn dispatch_authenticated(
        &self,
        principal: &Principal,
        credential: &str,
        operation: &str,
        body: &[u8],
        guard: Option<&str>,
    ) -> ApiResponse {
        self.dispatch_authenticated_with_id(
            principal,
            credential,
            operation,
            body,
            guard,
            None,
            uuid::Uuid::new_v4().to_string(),
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn dispatch_authenticated_with_id(
        &self,
        principal: &Principal,
        credential: &str,
        operation: &str,
        body: &[u8],
        guard: Option<&str>,
        idempotency_key: Option<&str>,
        request_id: String,
    ) -> ApiResponse {
        let permit = match self.admit_operation(principal, credential, operation, body) {
            Ok(permit) => permit,
            Err(error) => return admission_response(error, request_id),
        };
        fifo_put_trace::mark("api_admitted");
        let io_tenant: Arc<str> = Arc::from(principal.tenant());
        let is_query = operation.trim_start_matches('/') == "QueryVectors";
        let Some(permit) = permit else {
            let run = self.dispatch_with_id(
                principal,
                operation,
                body,
                guard,
                idempotency_key,
                request_id,
            );
            return s3v_objstore::with_io_tenant(io_tenant, async {
                if is_query && s3v_objstore::current_io_owner().is_none() {
                    s3v_objstore::with_io_owner(s3v_objstore::IoOwner::HotQuery, run).await
                } else {
                    run.await
                }
            })
            .await;
        };
        let reconcile_guard = AdmissionReconcileGuard::new(permit, self.metrics());
        let io_owner = if reconcile_guard.used_borrowed_slot() {
            s3v_objstore::IoOwner::HotQuery
        } else {
            s3v_objstore::IoOwner::QuietQuery
        };
        let run = ACTIVE_WORK_ACCOUNTING.scope(
            reconcile_guard.work_handle(),
            self.dispatch_with_id(
                principal,
                operation,
                body,
                guard,
                idempotency_key,
                request_id,
            ),
        );
        let response = s3v_objstore::with_io_tenant(io_tenant, async {
            if is_query && s3v_objstore::current_io_owner().is_none() {
                s3v_objstore::with_io_owner(io_owner, run).await
            } else {
                run.await
            }
        })
        .await;
        let actual_units = actual_s3v_work_units(
            operation,
            response.status,
            Some(&response.body),
            reconcile_guard.estimated_units(),
            body,
        );
        reconcile_guard.finish(actual_units);
        response
    }

    #[allow(clippy::too_many_arguments)]
    async fn dispatch_authenticated_wire_with_id(
        &self,
        principal: &Principal,
        credential: &str,
        operation: &str,
        body: &[u8],
        guard: Option<&str>,
        idempotency_key: Option<&str>,
        request_id: String,
    ) -> http::WireResponse {
        let permit = match self.admit_operation(principal, credential, operation, body) {
            Ok(permit) => permit,
            Err(error) => return admission_response(error, request_id).into(),
        };
        fifo_put_trace::mark("api_admitted");
        let operation = operation.strip_prefix('/').unwrap_or(operation);
        let io_tenant: Arc<str> = Arc::from(principal.tenant());
        let is_query = operation == "QueryVectors";
        if let Some(permit) = permit {
            let reconcile_guard = AdmissionReconcileGuard::new(permit, self.metrics());
            let io_owner = if reconcile_guard.used_borrowed_slot() {
                s3v_objstore::IoOwner::HotQuery
            } else {
                s3v_objstore::IoOwner::QuietQuery
            };
            let run = ACTIVE_WORK_ACCOUNTING.scope(
                reconcile_guard.work_handle(),
                self.dispatch_wire_inner(
                    principal,
                    operation,
                    body,
                    guard,
                    idempotency_key,
                    request_id,
                    Some(reconcile_guard.estimated_units()),
                ),
            );
            let (wire_resp, actual_units) = s3v_objstore::with_io_tenant(io_tenant, async {
                if is_query && s3v_objstore::current_io_owner().is_none() {
                    s3v_objstore::with_io_owner(io_owner, run).await
                } else {
                    run.await
                }
            })
            .await;
            reconcile_guard.finish(actual_units.unwrap_or(1));
            return wire_resp;
        }
        let run = self.dispatch_wire_inner(
            principal,
            operation,
            body,
            guard,
            idempotency_key,
            request_id,
            None,
        );
        s3v_objstore::with_io_tenant(io_tenant, async {
            if is_query && s3v_objstore::current_io_owner().is_none() {
                s3v_objstore::with_io_owner(s3v_objstore::IoOwner::HotQuery, run).await
            } else {
                run.await
            }
        })
        .await
        .0
    }

    #[allow(clippy::too_many_arguments)]
    async fn dispatch_wire_inner(
        &self,
        principal: &Principal,
        operation: &str,
        body: &[u8],
        guard: Option<&str>,
        idempotency_key: Option<&str>,
        request_id: String,
        estimated_units: Option<u64>,
    ) -> (http::WireResponse, Option<u64>) {
        if crate::read_trace::request_enabled(operation) {
            let resp = crate::read_trace::request(
                operation,
                Box::pin(self.dispatch_inner(
                    principal,
                    operation,
                    body,
                    guard,
                    idempotency_key,
                    request_id,
                )),
            )
            .await;
            let actual = estimated_units.map(|est| {
                actual_s3v_work_units(operation, resp.status, Some(&resp.body), est, body)
            });
            return (resp.into(), actual);
        }
        let result = self
            .dispatch_inner_result(
                principal,
                operation,
                body,
                guard,
                idempotency_key,
                &request_id,
            )
            .await;
        match result {
            Ok((resp_body, resource_id)) => {
                let actual = estimated_units
                    .map(|est| actual_s3v_work_units(operation, 200, Some(&resp_body), est, body));
                let wire = match serde_json::to_vec(&resp_body) {
                    Ok(bytes) if bytes.len() <= MAX_BATCH_BYTES => http::WireResponse {
                        status: 200,
                        body: Bytes::from(bytes),
                        error_code: None,
                        request_id,
                        resource_id,
                        retry_after_ms: None,
                    },
                    _ => {
                        let failure =
                            invalid("Response exceeds 1 MiB; request fewer vectors or fields");
                        http::wire_error(failure.status, failure.code, failure.message, request_id)
                    }
                };
                (wire, actual)
            }
            Err(failure) => {
                let actual = estimated_units
                    .map(|est| actual_s3v_work_units(operation, failure.status, None, est, body));
                (
                    http::wire_error(failure.status, failure.code, failure.message, request_id),
                    actual,
                )
            }
        }
    }

    pub(super) fn admission_enabled(&self) -> bool {
        self.admission.is_some()
    }

    fn admit_operation(
        &self,
        principal: &Principal,
        credential: &str,
        operation: &str,
        body: &[u8],
    ) -> std::result::Result<
        Option<crate::admission::AdmissionPermit>,
        crate::admission::AdmissionError,
    > {
        if self.admission.is_none() {
            return Ok(None);
        }
        let (class, workload) = classify_s3v_operation(operation, body);
        let estimated_units = estimate_s3v_work_units(operation, body, workload);
        self.admit_budget_weighted_estimated(
            principal,
            credential,
            class,
            workload,
            estimated_units,
        )
    }

    pub(super) fn admit_budget_weighted_estimated(
        &self,
        principal: &Principal,
        credential: &str,
        class: crate::policy::BudgetClass,
        workload: AdmissionWorkloadClass,
        estimated_units: u64,
    ) -> std::result::Result<
        Option<crate::admission::AdmissionPermit>,
        crate::admission::AdmissionError,
    > {
        let Some(admission) = &self.admission else {
            return Ok(None);
        };
        let start = std::time::Instant::now();
        let result =
            admission.admit_estimated(principal.tenant(), Some(credential), class, estimated_units);
        self.metrics()
            .observe_admission_workload(workload.label(), &result, start.elapsed());
        if let Ok(ref permit) = result {
            self.metrics()
                .observe_admission_wfq(permit.used_borrowed_slot(), permit.used_reclaimed_slot());
        }
        result.map(Some)
    }

    /// Evicts tenant-resident index, snapshot, checkpoint, and lexical caches.
    pub fn evict_tenant_cache(&self, tenant: &str) -> usize {
        self.evict_tenant_cache_inner(tenant, || {})
    }

    #[cfg(test)]
    fn evict_tenant_cache_with_hook(
        &self,
        tenant: &str,
        after_index_invalidate: impl FnOnce(),
    ) -> usize {
        self.evict_tenant_cache_inner(tenant, after_index_invalidate)
    }

    fn evict_tenant_cache_inner(
        &self,
        tenant: &str,
        after_index_invalidate: impl FnOnce(),
    ) -> usize {
        {
            let mut guard = self.index_cache.write().expect("index cache lock");
            guard.invalidate_tenant(tenant);
            self.index_cache_epoch.fetch_add(1, Ordering::AcqRel);
            self.index_cache_inflight
                .lock()
                .expect("index cache inflight lock")
                .retain(|k, _| k.0 != tenant);
        }
        after_index_invalidate();
        let removed = self.engine.evict_tenant_cache(tenant);
        self.warm_hint_tracker
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .invalidate_tenant(tenant);
        {
            let mut trees = self
                .global_tree_cache
                .write()
                .expect("global tree cache lock");
            trees.invalidate_tenant(tenant);
            self.global_tree_epoch.fetch_add(1, Ordering::AcqRel);
            self.global_tree_inflight
                .lock()
                .expect("global tree inflight lock")
                .retain(|k, _| k.0 != tenant);
        }
        self.group_directory_cache
            .write()
            .expect("group directory cache lock")
            .invalidate_tenant(tenant);
        {
            let mut views = self.verified_group_directory_views.write();
            let doomed: Vec<_> = views
                .iter()
                .filter(|(k, _)| k.tenant == tenant)
                .map(|(k, _)| k.clone())
                .collect();
            for key in doomed {
                views.pop(&key);
            }
        }
        self.filter_eligibility_cache.invalidate_tenant(tenant);
        self.index_freshness_cache.invalidate_tenant(tenant);
        self.freshness_absent_until.lock().invalidate_tenant(tenant);
        {
            let mut last = self.warm_snapshot_refresh_last_ms.lock();
            let doomed: Vec<_> = last
                .iter()
                .filter(|(k, _)| k.tenant == tenant)
                .map(|(k, _)| k.clone())
                .collect();
            for key in doomed {
                last.pop(&key);
            }
        }
        {
            let mut last = self.group_directory_refresh_last_ms.lock();
            let doomed: Vec<_> = last
                .iter()
                .filter(|(k, _)| k.tenant == tenant)
                .map(|(k, _)| k.clone())
                .collect();
            for key in doomed {
                last.pop(&key);
            }
        }
        removed
    }
    pub fn metrics(&self) -> Arc<crate::metrics::Metrics> {
        self.engine.metrics()
    }

    /// Resolves the [`IndexId`] for a tenant's logical `(bucket, index)` pair.
    pub async fn index_id(&self, tenant: &str, bucket: &str, name: &str) -> crate::Result<IndexId> {
        self.catalog
            .get_index(tenant, bucket, name)
            .await
            .map(|record| record.id)
            .map_err(|err| match err {
                CatalogError::NotFound => Error::NotFound,
                CatalogError::Invalid(msg) => Error::Invalid(msg),
                CatalogError::PolicyDenied => Error::PolicyDenied,
                _ => Error::Dependency("catalog lookup failed".into()),
            })
    }
    pub fn new(
        engine: Arc<Engine>,
        catalog: Arc<dyn Catalog>,
        config: ApiConfig,
    ) -> crate::Result<Self> {
        if config.region.is_empty()
            || config.region.len() > 32
            || !config
                .region
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
            || config.account_id.len() != 12
            || !config.account_id.bytes().all(|b| b.is_ascii_digit())
        {
            return Err(Error::Invalid(
                "API requires a valid region and twelve-digit account ID".into(),
            ));
        }
        crate::cell_placement::validate_base_writer_owner(&config.writer_owner)?;
        let mut page_token_key = Zeroizing::new([0u8; 32]);
        getrandom::fill(&mut *page_token_key)
            .map_err(|_| Error::Dependency("cryptographic entropy unavailable".into()))?;
        let clock_epoch_ms = u64::try_from(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_err(|_| Error::Dependency("system clock unavailable".into()))?
                .as_millis(),
        )
        .map_err(|_| Error::Dependency("system clock overflow".into()))?;
        Ok(Self {
            engine,
            admission: None,
            writer_routes: None,
            cell_placement: None,
            catalog,
            index_cache: Arc::default(),
            index_cache_epoch: Arc::new(AtomicU64::new(0)),
            rebalance_fences: std::sync::Mutex::new(HashMap::new()),
            index_cache_inflight: Arc::default(),
            index_cache_bg_inflight: Arc::default(),
            index_cache_bg_sem: Arc::new(Semaphore::new(BG_REFRESH_CONCURRENCY)),
            strong_index_verify_coalescer: crate::engine::LinearizableKeyCoalescer::default(),
            global_tree_cache: Arc::default(),
            global_tree_epoch: Arc::new(AtomicU64::new(0)),
            global_tree_inflight: Arc::default(),
            global_tree_bg_inflight: Arc::default(),
            global_tree_bg_sem: Arc::new(Semaphore::new(BG_REFRESH_CONCURRENCY)),
            group_directory_cache: Arc::new(RwLock::new(
                crate::checkpoint::GroupDirectoryCache::default(),
            )),
            group_directory_publish_order: Arc::new(parking_lot::Mutex::new(
                GroupDirectoryPublishOrder::new(GROUP_DIRECTORY_PUBLISH_ORDER_CAP),
            )),
            verified_group_directory_views: Arc::new(parking_lot::RwLock::new(LruCache::new(
                NonZeroUsize::new(VERIFIED_GROUP_DIRECTORY_VIEWS_CAP)
                    .expect("non-zero verified group directory views cap"),
            ))),
            filter_eligibility_cache: Arc::new(FilterEligibilityCache::default()),
            warm_snapshot_refresh_last_ms: Arc::new(parking_lot::Mutex::new(LruCache::new(
                NonZeroUsize::new(WARM_SNAPSHOT_REFRESH_CACHE_CAP)
                    .expect("non-zero warm snapshot refresh cache cap"),
            ))),
            group_directory_refresh_last_ms: Arc::new(parking_lot::Mutex::new(LruCache::new(
                NonZeroUsize::new(GROUP_DIRECTORY_REFRESH_CACHE_CAP)
                    .expect("non-zero group directory refresh cache cap"),
            ))),
            group_directory_refresh_in_flight: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            group_directory_enabled: true,
            index_freshness_cache: Arc::new(
                crate::checkpoint::snapshot_freshness::IndexFreshnessCache::default(),
            ),
            freshness_absent_until: Arc::new(parking_lot::Mutex::new(FreshnessAbsentCache::new(
                NonZeroUsize::new(GROUP_DIRECTORY_REFRESH_CACHE_CAP)
                    .expect("non-zero freshness absent cache cap"),
            ))),
            freshness_authority_enabled: false,
            warm_hint_tracker: WarmHintLifecycle::default(),
            warm_hint_sem: Arc::new(Semaphore::new(MAX_CONCURRENT_WARM_HINTS)),
            warm_hint_cooldown: WARM_HINT_COOLDOWN,
            config,
            operations: Semaphore::new(http::DEFAULT_REQUESTS),
            rebalance_ops: Semaphore::new(DEFAULT_MAX_CONCURRENT_REBALANCES),
            writes: write_admission::WriteAdmission::default(),
            group_queue: None,
            usage_meter: None,
            default_index_shards: 1,
            global_tree_shard_probes: 8,
            page_token_key,
            clock_epoch_ms,
            clock_start: tokio::time::Instant::now(),
        })
    }

    /// Configures a shared HMAC key across API instances for stateless `ListVectors` cursors.
    pub fn with_page_token_key(mut self, key: [u8; 32]) -> Self {
        self.page_token_key = Zeroizing::new(key);
        self
    }

    /// Configures the default shard count for newly created logical indexes (`1..=4096`).
    pub fn with_default_index_shards(mut self, shards: usize) -> crate::Result<Self> {
        if !(1..=s3v_format::MAX_LOGICAL_SHARDS).contains(&shards) {
            return Err(Error::Invalid(format!(
                "default_index_shards must be 1..={}",
                s3v_format::MAX_LOGICAL_SHARDS
            )));
        }
        self.default_index_shards = shards;
        Ok(self)
    }

    /// Configures maximum concurrent online rebalance or reclamation operations (`1..=64`).
    pub fn with_max_concurrent_rebalances(mut self, max: usize) -> crate::Result<Self> {
        if !(1..=64).contains(&max) {
            return Err(Error::Invalid(
                "max concurrent rebalances must be 1..=64".into(),
            ));
        }
        self.rebalance_ops = Semaphore::new(max);
        Ok(self)
    }

    pub fn default_index_shards(&self) -> usize {
        self.default_index_shards
    }

    /// Configures how many coarse-routed shards to probe when a Global Read Tree is present (`1..=4096`).
    pub fn with_global_tree_shard_probes(mut self, probes: usize) -> Self {
        self.global_tree_shard_probes = probes.clamp(1, s3v_format::MAX_LOGICAL_SHARDS);
        self
    }

    pub fn global_tree_shard_probes(&self) -> usize {
        self.global_tree_shard_probes
    }

    /// Enables or disables versioned group-directory negative filter pruning (default `true`).
    pub fn with_group_directory_enabled(mut self, enabled: bool) -> Self {
        self.group_directory_enabled = enabled;
        self
    }

    /// Returns whether versioned group-directory negative filter pruning is enabled.
    pub fn group_directory_enabled(&self) -> bool {
        self.group_directory_enabled
    }

    pub(crate) fn group_directory_binding_for_record(
        record: &IndexRecord,
    ) -> crate::checkpoint::GroupDirectoryBinding {
        match &record.virtual_partition_map {
            Some(vp_map) => crate::checkpoint::GroupDirectoryBinding::from_partition_map(
                &record.id.tenant,
                &record.id.index,
                vp_map,
            ),
            None => crate::checkpoint::GroupDirectoryBinding::new(
                &record.id.tenant,
                &record.id.index,
                record.effective_shards().len(),
                None,
                None,
            ),
        }
    }

    pub(crate) fn cached_group_directory(
        &self,
        tenant: &str,
        logical_index: &str,
    ) -> Option<Arc<crate::checkpoint::GroupDirectory>> {
        if !self.group_directory_enabled {
            return None;
        }
        let key = crate::checkpoint::GroupDirectoryCacheKey::new(tenant, logical_index);
        self.group_directory_cache
            .write()
            .expect("group directory cache lock")
            .get_current(&key)
            .map(|(dir, _)| dir)
    }

    pub(super) fn invalidate_cached_group_directory(&self, tenant: &str, logical_index: &str) {
        let key = crate::checkpoint::GroupDirectoryCacheKey::new(tenant, logical_index);
        self.group_directory_cache
            .write()
            .expect("group directory cache lock")
            .invalidate(&key);
        self.verified_group_directory_views.write().pop(&key);
        self.filter_eligibility_cache
            .invalidate_index(tenant, logical_index);
        self.index_freshness_cache
            .invalidate_index(tenant, logical_index);
        self.freshness_absent_until.lock().invalidate_key(&key);
        self.warm_snapshot_refresh_last_ms.lock().pop(&key);
        self.group_directory_refresh_last_ms.lock().pop(&key);
    }

    /// Snapshot of diagnostic counters `(hits, misses, member_peeks, group_checks)`
    /// for the warm verified-view eligibility path.
    #[doc(hidden)]
    pub fn warm_eligibility_stats(&self) -> (u64, u64, u64, u64) {
        let s = self.filter_eligibility_cache.stats();
        (s.hits, s.misses, s.member_peeks, s.group_checks)
    }

    /// Resets diagnostic counters for the warm verified-view eligibility path.
    #[doc(hidden)]
    pub fn reset_warm_eligibility_stats(&self) {
        self.filter_eligibility_cache.reset_stats();
    }

    pub(crate) fn get_or_build_verified_group_directory_view(
        &self,
        record: &IndexRecord,
        max_staleness_ms: u64,
    ) -> Option<Arc<crate::checkpoint::group_directory::VerifiedGroupDirectoryView>> {
        if !self.group_directory_enabled {
            return None;
        }
        let shards = record.effective_shards();
        let key = crate::checkpoint::GroupDirectoryCacheKey::new(
            record.id.tenant.as_str(),
            record.id.index.as_str(),
        );
        let expected_binding = Self::group_directory_binding_for_record(record);
        if expected_binding.shard_count != shards.len() {
            return None;
        }
        let content_epoch = self.engine.eventual_snapshot_content_epoch();
        let max_age = Duration::from_millis(max_staleness_ms);
        let now = std::time::Instant::now();

        // Fast path: clone the resident view and drop the view lock BEFORE acquiring
        // `group_directory_cache` / `group_directory_publish_order` (preserves lock order),
        // then recheck `content_epoch` before returning.
        let resident_view = self
            .verified_group_directory_views
            .read()
            .peek(&key)
            .cloned();
        if let Some(view) = resident_view
            && view.content_epoch == content_epoch
            && view.binding == expected_binding
            && view
                .oldest_verified_at
                .is_some_and(|oldest| now.saturating_duration_since(oldest) <= max_age)
        {
            let (cur_epoch, cur_seq) = {
                let gd = self
                    .group_directory_cache
                    .read()
                    .expect("group directory cache lock");
                let seq = self
                    .group_directory_publish_order
                    .lock()
                    .published_seq_of(&key);
                (gd.current_epoch(&key), seq)
            };
            if view.eviction_epoch == cur_epoch
                && cur_seq == Some(view.publish_seq)
                && self.engine.eventual_snapshot_content_epoch() == view.content_epoch
            {
                return Some(view);
            }
        }

        // Slow path: snapshot current group directory metadata under read locks,
        // verify member cuts under one short Engine read lock, then re-verify
        // directory fences before caching.
        let (dir, eviction_epoch, publish_seq) = {
            let gd = self
                .group_directory_cache
                .read()
                .expect("group directory cache lock");
            let (dir, epoch) = gd.peek_current(&key)?;
            let seq = self
                .group_directory_publish_order
                .lock()
                .published_seq_of(&key)?;
            (dir, epoch, seq)
        };
        if !dir.matches_binding(&expected_binding) {
            return None;
        }
        let (verified_content_epoch, certs, oldest_verified_at) = self
            .engine
            .verify_group_directory_member_cuts_with_epoch(shards, &dir, max_staleness_ms);
        oldest_verified_at?;

        let group_certs: Arc<[crate::checkpoint::group_directory::GroupFreshnessCert]> =
            Arc::from(certs.into_boxed_slice());
        let upgrade_summary =
            crate::checkpoint::group_directory::GroupDirectoryUpgradeSummary::from_view(
                &dir,
                &group_certs,
            );
        let view = Arc::new(
            crate::checkpoint::group_directory::VerifiedGroupDirectoryView {
                binding: expected_binding,
                publish_seq,
                content_epoch: verified_content_epoch,
                eviction_epoch,
                directory: dir,
                group_certs,
                oldest_verified_at,
                upgrade_summary,
            },
        );
        // Lock order: group_directory_cache -> group_directory_publish_order
        // -> verified_group_directory_views.
        let gd = self
            .group_directory_cache
            .read()
            .expect("group directory cache lock");
        let cur_seq = self
            .group_directory_publish_order
            .lock()
            .published_seq_of(&key);
        if gd.current_epoch(&key) == eviction_epoch && cur_seq == Some(publish_seq) {
            self.verified_group_directory_views
                .write()
                .put(key, Arc::clone(&view));
            Some(view)
        } else {
            None
        }
    }

    /// Enable or disable authoritative writer-fenced `FreshnessHead` verification
    /// on eventual filtered queries and sharded mutations.
    pub fn with_freshness_authority_enabled(mut self, enabled: bool) -> Self {
        self.freshness_authority_enabled = enabled;
        self
    }

    pub fn freshness_authority_enabled(&self) -> bool {
        self.freshness_authority_enabled
    }

    pub(in crate::api) fn freshness_binding_for_record(
        record: &IndexRecord,
    ) -> crate::checkpoint::snapshot_freshness::FreshnessBinding {
        match record.virtual_partition_map.as_ref() {
            Some(map) => {
                crate::checkpoint::snapshot_freshness::FreshnessBinding::from_partition_map(
                    &record.id.tenant,
                    &record.id.index,
                    map,
                )
            }
            None => crate::checkpoint::snapshot_freshness::FreshnessBinding::new(
                &record.id.tenant,
                &record.id.index,
                record.effective_shards().len(),
                None,
                None,
            ),
        }
    }

    pub(in crate::api) fn freshness_incarnation_for_record(record: &IndexRecord) -> String {
        format!("{}:{}", record.id.index, record.created_at_ms)
    }

    pub(in crate::api) fn clear_freshness_absent(&self, tenant: &str, logical_index: &str) {
        let key = crate::checkpoint::GroupDirectoryCacheKey::new(tenant, logical_index);
        self.freshness_absent_until.lock().invalidate_key(&key);
    }

    pub(in crate::api) fn peek_fresh_index_freshness_proof(
        &self,
        record: &IndexRecord,
        max_staleness_ms: u64,
    ) -> Option<Arc<crate::checkpoint::snapshot_freshness::VerifiedIndexFreshnessProof>> {
        if !self.freshness_authority_enabled || max_staleness_ms == 0 {
            return None;
        }
        let proof = self
            .index_freshness_cache
            .peek(&record.id.tenant, &record.id.index)?;
        let max_age = Duration::from_millis(max_staleness_ms);
        if proof.verified_at.elapsed() > max_age {
            return None;
        }
        let expected_binding = Self::freshness_binding_for_record(record);
        let expected_incarnation = Self::freshness_incarnation_for_record(record);
        if proof.binding != expected_binding || proof.incarnation != expected_incarnation {
            return None;
        }
        Some(proof)
    }

    pub(in crate::api) fn freshness_write_fence(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
    ) -> crate::Result<Arc<tokio::sync::RwLock<()>>> {
        self.engine
            .freshness_write_fence(tenant, bucket, name)
            .ok_or_else(|| {
                Error::Unsupported("freshness authority requires a metadata-scoped write fence")
            })
    }

    pub(in crate::api) async fn refresh_index_freshness_proof(
        &self,
        record: &IndexRecord,
        max_staleness_ms: u64,
    ) -> Option<Arc<crate::checkpoint::snapshot_freshness::VerifiedIndexFreshnessProof>> {
        if !self.freshness_authority_enabled {
            return None;
        }
        let absent_key = crate::checkpoint::GroupDirectoryCacheKey::new(
            record.id.tenant.as_str(),
            record.id.index.as_str(),
        );
        let absent_epoch_before = if max_staleness_ms > 0 {
            let now = std::time::Instant::now();
            let mut absent = self.freshness_absent_until.lock();
            let is_absent = match absent.entries_mut().peek(&absent_key).copied() {
                Some(until) if now < until => true,
                Some(_) => {
                    absent.entries_mut().pop(&absent_key);
                    false
                }
                None => false,
            };
            if is_absent {
                return None;
            }
            absent.epoch
        } else {
            self.freshness_absent_until.lock().epoch
        };
        let metrics = self.engine.metrics();
        metrics.observe_index_freshness_refresh_attempt();
        let binding = Self::freshness_binding_for_record(record);
        let incarnation = Self::freshness_incarnation_for_record(record);
        let max_age = Duration::from_millis(max_staleness_ms);
        let (result, stats) = self
            .index_freshness_cache
            .get_or_refresh_with_stats(self.engine.blob_store(), &binding, &incarnation, max_age)
            .await;
        let total_gets = stats.head_gets.saturating_add(stats.bitmap_gets);
        if total_gets > 0 {
            metrics.observe_index_freshness_gets(total_gets);
        }
        if stats.singleflight_join {
            metrics.observe_index_freshness_refresh_singleflight_join();
        }
        match result {
            Ok(crate::checkpoint::snapshot_freshness::FreshnessCacheOutcome::Proof(proof)) => {
                self.freshness_absent_until
                    .lock()
                    .entries_mut()
                    .pop(&absent_key);
                if !stats.singleflight_join {
                    if stats.reused_bitmap {
                        metrics.observe_index_freshness_refresh_reused_bitmap();
                    } else if stats.bitmap_gets > 0 {
                        metrics.observe_index_freshness_refresh_fetched_bitmap();
                    }
                }
                metrics.observe_index_freshness_refresh_ok();
                Some(proof)
            }
            Ok(crate::checkpoint::snapshot_freshness::FreshnessCacheOutcome::Absent) => {
                if max_staleness_ms > 0 {
                    const FRESHNESS_ABSENT_NEGATIVE_CACHE_TTL: Duration = Duration::from_secs(2);
                    self.freshness_absent_until.lock().insert_if_epoch(
                        absent_epoch_before,
                        absent_key,
                        std::time::Instant::now() + FRESHNESS_ABSENT_NEGATIVE_CACHE_TTL,
                    );
                }
                metrics.observe_index_freshness_refresh_fallback();
                None
            }
            Ok(crate::checkpoint::snapshot_freshness::FreshnessCacheOutcome::Invalidated) => {
                // Concurrent invalidation race is NOT authoritative absence; do not negative-cache.
                metrics.observe_index_freshness_refresh_fallback();
                None
            }
            Err(_) => {
                metrics.observe_index_freshness_refresh_error();
                None
            }
        }
    }

    pub(in crate::api) fn resolve_warm_filter_eligibility_with_proof_detailed(
        &self,
        record: &IndexRecord,
        max_staleness_ms: u64,
        filter: &crate::query::Filter,
        proof: &crate::checkpoint::snapshot_freshness::VerifiedIndexFreshnessProof,
    ) -> (
        Option<WarmFilterEligibilityResolution>,
        Option<&'static str>,
    ) {
        if !self.group_directory_enabled {
            return (None, Some("disabled"));
        }
        let expected_freshness_binding = Self::freshness_binding_for_record(record);
        let expected_incarnation = Self::freshness_incarnation_for_record(record);
        if proof.binding != expected_freshness_binding || proof.incarnation != expected_incarnation
        {
            return (None, Some("binding_mismatch"));
        }
        let shards = record.effective_shards();
        let key = crate::checkpoint::GroupDirectoryCacheKey::new(
            record.id.tenant.as_str(),
            record.id.index.as_str(),
        );
        let expected_binding = Self::group_directory_binding_for_record(record);
        if expected_binding.shard_count != shards.len() {
            return (None, Some("dir_binding_mismatch"));
        }
        let (dir, eviction_epoch, publish_seq) = {
            let gd = self
                .group_directory_cache
                .read()
                .expect("group directory cache lock");
            let Some((dir, epoch)) = gd.peek_current(&key) else {
                return (None, Some("no_directory"));
            };
            let Some(seq) = self
                .group_directory_publish_order
                .lock()
                .published_seq_of(&key)
            else {
                return (None, Some("no_publish_seq"));
            };
            (dir, epoch, seq)
        };
        if !dir.matches_binding(&expected_binding) {
            return (None, Some("dir_binding_mismatch"));
        }
        let (verified_content_epoch, certs, oldest_verified_at) = self
            .engine
            .verify_group_directory_member_cuts_with_freshness_proof(
                shards,
                &dir,
                max_staleness_ms,
                proof,
            );
        let Some(oldest_verified_at) = oldest_verified_at else {
            return (None, Some("no_verified_groups"));
        };
        let group_certs: Arc<[crate::checkpoint::group_directory::GroupFreshnessCert]> =
            Arc::from(certs.into_boxed_slice());
        let upgrade_summary =
            crate::checkpoint::group_directory::GroupDirectoryUpgradeSummary::from_view(
                &dir,
                &group_certs,
            );
        let view = Arc::new(
            crate::checkpoint::group_directory::VerifiedGroupDirectoryView {
                binding: expected_binding,
                publish_seq,
                content_epoch: verified_content_epoch,
                eviction_epoch,
                directory: dir,
                group_certs,
                oldest_verified_at: Some(oldest_verified_at),
                upgrade_summary,
            },
        );
        {
            let gd = self
                .group_directory_cache
                .read()
                .expect("group directory cache lock");
            let cur_seq = self
                .group_directory_publish_order
                .lock()
                .published_seq_of(&key);
            if gd.current_epoch(&key) == eviction_epoch && cur_seq == Some(publish_seq) {
                self.verified_group_directory_views
                    .write()
                    .put(key, Arc::clone(&view));
            } else {
                return (None, Some("epoch_raced"));
            }
        }
        let Some((elig, oldest_excluded)) =
            sharded::ShardFilterEligibility::from_verified_view_and_cache_with_freshness_proof(
                &self.engine,
                shards,
                max_staleness_ms,
                filter,
                &view,
                &self.filter_eligibility_cache,
                Some(proof),
            )
        else {
            return (None, Some("view_eval_failed"));
        };
        let max_age = Duration::from_millis(max_staleness_ms);
        let now = std::time::Instant::now();
        let needs_refresh = oldest_excluded
            .is_some_and(|oldest| crosses_warm_bg_refresh_threshold(oldest, max_age, now));
        let gd_key = crate::checkpoint::GroupDirectoryCacheKey::new(
            record.id.tenant.as_str(),
            record.id.index.as_str(),
        );
        let (unmergeable, last_hint_token) = {
            let order = self.group_directory_publish_order.lock();
            (
                order.unmergeable_groups_of(&gd_key),
                order.hint_upgrade_token_of(&gd_key),
            )
        };
        let dir_needs_upgrade = verified_view_needs_directory_upgrade(
            &self.engine,
            shards,
            &view,
            &unmergeable,
            last_hint_token,
        );
        (
            Some(WarmFilterEligibilityResolution {
                eligibility: elig,
                needs_refresh,
                dir_needs_upgrade,
            }),
            None,
        )
    }

    pub(in crate::api) fn resolve_warm_filter_eligibility(
        &self,
        record: &IndexRecord,
        max_staleness_ms: u64,
        filter: &crate::query::Filter,
    ) -> Option<WarmFilterEligibilityResolution> {
        let view = self.get_or_build_verified_group_directory_view(record, max_staleness_ms)?;
        let proof = self.peek_fresh_index_freshness_proof(record, max_staleness_ms);
        let (elig, oldest_excluded) =
            sharded::ShardFilterEligibility::from_verified_view_and_cache_with_freshness_proof(
                &self.engine,
                record.effective_shards(),
                max_staleness_ms,
                filter,
                &view,
                &self.filter_eligibility_cache,
                proof.as_deref(),
            )?;
        let max_age = Duration::from_millis(max_staleness_ms);
        let now = std::time::Instant::now();
        let needs_refresh = oldest_excluded
            .is_some_and(|oldest| crosses_warm_bg_refresh_threshold(oldest, max_age, now));
        let gd_key = crate::checkpoint::GroupDirectoryCacheKey::new(
            record.id.tenant.as_str(),
            record.id.index.as_str(),
        );
        let (unmergeable, last_hint_token) = {
            let order = self.group_directory_publish_order.lock();
            (
                order.unmergeable_groups_of(&gd_key),
                order.hint_upgrade_token_of(&gd_key),
            )
        };
        let dir_needs_upgrade = verified_view_needs_directory_upgrade(
            &self.engine,
            record.effective_shards(),
            &view,
            &unmergeable,
            last_hint_token,
        );
        Some(WarmFilterEligibilityResolution {
            eligibility: elig,
            needs_refresh,
            dir_needs_upgrade,
        })
    }

    pub(in crate::api) fn cached_group_directory_needs_refresh(
        &self,
        record: &IndexRecord,
        cached_dir: Option<&crate::checkpoint::GroupDirectory>,
    ) -> bool {
        let Some(dir) = cached_dir else {
            return true;
        };
        let shards = record.effective_shards();
        let expected_binding = Self::group_directory_binding_for_record(record);
        if expected_binding.shard_count != shards.len() || !dir.matches_binding(&expected_binding) {
            return true;
        }
        let key = crate::checkpoint::GroupDirectoryCacheKey::new(
            record.id.tenant.as_str(),
            record.id.index.as_str(),
        );
        let (has_seq, unmergeable, last_hint_token) = {
            let order = self.group_directory_publish_order.lock();
            (
                order.published_seq_of(&key).is_some(),
                order.unmergeable_groups_of(&key),
                order.hint_upgrade_token_of(&key),
            )
        };
        if !has_seq {
            return true;
        }
        let mut hint_upgraded: Option<bool> = None;
        dir.groups().iter().any(|g| {
            let unmergeable_cut = is_recorded_unmergeable_group(&unmergeable, g);
            if !g.has_delta_overlay && !g.complete && !unmergeable_cut {
                return true;
            }
            if !g.has_delta_overlay && g.complete && g.merged_hints.is_none() && !unmergeable_cut {
                let upgraded = *hint_upgraded.get_or_insert_with(|| {
                    self.engine.shard_hint_upgraded_since(
                        record.id.tenant.as_str(),
                        shards,
                        last_hint_token,
                    )
                });
                if upgraded {
                    return true;
                }
            }
            !self.engine.group_member_cuts_unchanged(shards, g)
        })
    }

    pub(crate) fn maybe_schedule_warm_snapshot_refresh(
        &self,
        record: &IndexRecord,
        max_staleness_ms: u64,
    ) {
        let key = crate::checkpoint::GroupDirectoryCacheKey::new(
            record.id.tenant.as_str(),
            record.id.index.as_str(),
        );
        let now_ms = self.now_ms();
        {
            let mut last = self.warm_snapshot_refresh_last_ms.lock();
            if let Some(&prev_ms) = last.peek(&key)
                && now_ms.saturating_sub(prev_ms) < WARM_SNAPSHOT_REFRESH_COOLDOWN_MS
            {
                return;
            }
            last.put(key, now_ms);
        }
        let engine = Arc::clone(&self.engine);
        let shards = record.effective_shards().to_vec();
        tokio::spawn(async move {
            engine.schedule_due_eventual_bg_refreshes(&shards, max_staleness_ms);
        });
    }

    /// Builds or incrementally refreshes the cached [`GroupDirectory`] for `binding`
    /// from caller-supplied per-shard summaries without issuing remote GETs.
    ///
    /// Stores the resulting directory under eviction-epoch fencing so concurrent
    /// invalidation/eviction rejects stale builds with [`Error::Fenced`].
    pub fn refresh_group_directory_from_member_summaries(
        &self,
        binding: crate::checkpoint::GroupDirectoryBinding,
        group_size: usize,
        members: &[crate::checkpoint::MemberShardSummaryInput],
        updated_at_ms: u64,
    ) -> crate::Result<(Arc<crate::checkpoint::GroupDirectory>, usize)> {
        // Caller-supplied summaries may have been collected before a concurrent
        // same-cut hint upgrade; leave the hint-upgrade token unacknowledged
        // (None -> default) so subsequent refreshes do not swallow that upgrade.
        let (dir, rebuilt, did_publish, _) = refresh_group_directory_with_epoch_and_hint_rev(
            &self.group_directory_cache,
            &self.group_directory_publish_order,
            binding.clone(),
            group_size,
            members,
            updated_at_ms,
            None,
            None,
            None,
            #[cfg(test)]
            None,
        )?;
        if did_publish {
            let key = crate::checkpoint::GroupDirectoryCacheKey::new(
                binding.tenant.as_str(),
                binding.logical_index.as_str(),
            );
            self.verified_group_directory_views.write().pop(&key);
            self.filter_eligibility_cache
                .invalidate_index(&binding.tenant, &binding.logical_index);
        }
        Ok((dir, rebuilt))
    }

    #[cfg(test)]
    pub(super) fn refresh_group_directory_from_member_summaries_at_epoch(
        &self,
        binding: crate::checkpoint::GroupDirectoryBinding,
        group_size: usize,
        members: &[crate::checkpoint::MemberShardSummaryInput],
        updated_at_ms: u64,
        expected_epoch: u64,
    ) -> crate::Result<(Arc<crate::checkpoint::GroupDirectory>, usize)> {
        refresh_group_directory_with_epoch(
            &self.group_directory_cache,
            &self.group_directory_publish_order,
            binding,
            group_size,
            members,
            updated_at_ms,
            Some(expected_epoch),
            None,
        )
    }

    /// Schedules a bounded, throttled, non-blocking background refresh of the
    /// cached [`GroupDirectory`] from resident snapshot summaries with zero
    /// remote GETs. Ignores [`Error::Fenced`] cleanly if an eviction races.
    #[cfg(test)]
    pub(crate) fn maybe_refresh_group_directory_from_resident_cache(
        &self,
        record: &IndexRecord,
        max_staleness_ms: u64,
    ) {
        self.maybe_refresh_group_directory_from_resident_cache_with_proof(
            record,
            max_staleness_ms,
            None,
        );
    }

    pub(crate) fn maybe_refresh_group_directory_from_resident_cache_with_proof(
        &self,
        record: &IndexRecord,
        max_staleness_ms: u64,
        freshness_proof: Option<
            Arc<crate::checkpoint::snapshot_freshness::VerifiedIndexFreshnessProof>,
        >,
    ) {
        let _ = self.spawn_group_directory_refresh_from_resident_cache_with_proof(
            record,
            max_staleness_ms,
            freshness_proof,
        );
    }

    #[cfg(test)]
    pub(crate) fn maybe_refresh_group_directory_from_resident_cache_with_proof_handle(
        &self,
        record: &IndexRecord,
        max_staleness_ms: u64,
        freshness_proof: Option<
            Arc<crate::checkpoint::snapshot_freshness::VerifiedIndexFreshnessProof>,
        >,
    ) -> Option<tokio::task::JoinHandle<()>> {
        self.spawn_group_directory_refresh_from_resident_cache_with_proof(
            record,
            max_staleness_ms,
            freshness_proof,
        )
    }

    fn spawn_group_directory_refresh_from_resident_cache_with_proof(
        &self,
        record: &IndexRecord,
        max_staleness_ms: u64,
        freshness_proof: Option<
            Arc<crate::checkpoint::snapshot_freshness::VerifiedIndexFreshnessProof>,
        >,
    ) -> Option<tokio::task::JoinHandle<()>> {
        if !self.group_directory_enabled {
            return None;
        }
        let shards = record.effective_shards();
        if shards.len() < GROUP_DIRECTORY_MIN_SHARDS {
            return None;
        }
        let expected_freshness_binding = Self::freshness_binding_for_record(record);
        let expected_incarnation = Self::freshness_incarnation_for_record(record);
        let validated_proof = freshness_proof.filter(|proof| {
            proof.binding == expected_freshness_binding
                && proof.incarnation == expected_incarnation
                && proof.binding.shard_count == shards.len()
        });
        let key = crate::checkpoint::GroupDirectoryCacheKey::new(
            record.id.tenant.as_str(),
            record.id.index.as_str(),
        );
        let now_ms = self.now_ms();
        let refresh_guard = reserve_group_directory_refresh(
            &self.group_directory_refresh_last_ms,
            &self.group_directory_refresh_in_flight,
            &key,
            now_ms,
        )?;
        let expected_epoch = self
            .group_directory_cache
            .read()
            .expect("group directory cache lock")
            .current_epoch(&key);
        let engine = Arc::clone(&self.engine);
        let cache_lock = Arc::clone(&self.group_directory_cache);
        let publish_order = Arc::clone(&self.group_directory_publish_order);
        let binding = Self::group_directory_binding_for_record(record);
        let shards = shards.to_vec();
        Some(tokio::spawn(async move {
            refresh_group_directory_from_resident_cache_inner(
                &engine,
                &cache_lock,
                &publish_order,
                refresh_guard,
                binding,
                &shards,
                max_staleness_ms,
                expected_epoch,
                now_ms,
                validated_proof,
            );
        }))
    }

    /// Loads an optional persisted [`GroupDirectory`] from object storage and
    /// installs it into `group_directory_cache` under eviction-epoch fencing.
    pub async fn load_and_cache_group_directory(
        &self,
        tenant: &str,
        logical_index: &str,
    ) -> crate::Result<Option<Arc<crate::checkpoint::GroupDirectory>>> {
        if !self.group_directory_enabled {
            return Ok(None);
        }
        let key = crate::checkpoint::GroupDirectoryCacheKey::new(tenant, logical_index);
        let epoch = self
            .group_directory_cache
            .read()
            .expect("group directory cache lock")
            .current_epoch(&key);
        let publish_seq = self.group_directory_publish_order.lock().allocate_seq();
        let Some(loaded) = crate::checkpoint::group_directory::load_group_directory(
            self.engine.blobs(),
            tenant,
            logical_index,
        )
        .await?
        else {
            return Ok(None);
        };
        let inserted = {
            let mut cache = self
                .group_directory_cache
                .write()
                .expect("group directory cache lock");
            let mut order = self.group_directory_publish_order.lock();
            if !order.can_publish(&key, publish_seq) {
                return Err(Error::Fenced);
            }
            let inserted = cache.insert(key.clone(), Arc::clone(&loaded.directory), epoch);
            if inserted {
                order.record_published(key.clone(), publish_seq);
                self.verified_group_directory_views.write().pop(&key);
                self.filter_eligibility_cache
                    .invalidate_index(&key.tenant, &key.logical_index);
            }
            inserted
        };
        if !inserted {
            return Err(Error::Fenced);
        }
        Ok(Some(loaded.directory))
    }

    pub fn with_usage_meter(mut self, meter: Arc<crate::metering::UsageMeter>) -> Self {
        self.usage_meter = Some(meter);
        self
    }

    pub fn usage_meter(&self) -> Option<&Arc<crate::metering::UsageMeter>> {
        self.usage_meter.as_ref()
    }

    pub(super) fn record_usage(&self, event: crate::metering::UsageEvent) {
        if let Some(meter) = &self.usage_meter {
            meter.record(event);
        }
    }

    pub(super) fn now_ms(&self) -> u64 {
        let elapsed = u64::try_from(self.clock_start.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.clock_epoch_ms.saturating_add(elapsed)
    }

    pub fn with_operation_limit(mut self, limit: usize) -> Self {
        self.operations = Semaphore::new(limit);
        self
    }

    pub fn with_writer_routes(mut self, routes: Arc<WriterRoutes>) -> Self {
        self.writer_routes = Some(routes);
        self
    }

    pub fn with_cell_placement_fence(
        mut self,
        fence: Arc<crate::cell_placement::CellPlacementFence>,
    ) -> Self {
        self.cell_placement = Some(fence);
        self
    }

    pub(super) fn check_write_cell_placement(&self, tenant: &str) -> ApiResult<()> {
        if let Some(fence) = &self.cell_placement {
            fence
                .verify_write_owner(tenant, None)
                .map_err(Failure::from)?;
        }
        Ok(())
    }

    /// Collect validated same-index puts for one durable publication, capped at four members.
    pub fn with_group_commit_queue(self, wait: Duration, bytes: usize) -> Self {
        self.with_opportunistic_group_commit_queue(wait, bytes, Duration::ZERO)
    }

    /// Publish a lone available put immediately. With a positive fill, give compatible
    /// concurrent puts until the oldest put's deadline or a byte, mutation or member
    /// limit before publishing. A zero fill publishes the eligible backlog immediately.
    pub fn with_opportunistic_group_commit_queue(
        mut self,
        wait: Duration,
        bytes: usize,
        idle_fill: Duration,
    ) -> Self {
        self.group_queue =
            (!wait.is_zero()).then(|| group_commit::GroupQueue::new(wait, bytes, idle_fill));
        self
    }

    /// Select the maximum physical publication width for an enabled FIFO.
    pub fn with_group_commit_members(mut self, members: usize) -> crate::Result<Self> {
        if !(1..=s3v_format::queued_group::MAX_MANIFEST_MEMBERS).contains(&members) {
            return Err(Error::Invalid(
                "queued group member limit is out of range".into(),
            ));
        }
        if let Some(queue) = &mut self.group_queue {
            queue.set_max_members(members);
        }
        Ok(self)
    }

    pub(crate) const DEFAULT_GROUP_COMMIT_INDEX_WAITERS: usize =
        group_commit::GroupQueue::DEFAULT_INDEX_WAITERS;
    pub(crate) const MAX_GROUP_COMMIT_INDEX_WAITERS: usize =
        group_commit::GroupQueue::MAX_INDEX_WAITERS;
    pub(crate) const DEFAULT_GROUP_COMMIT_POD_WRITES: usize =
        group_commit::GroupQueue::DEFAULT_POD_WRITES;
    pub(crate) const MAX_GROUP_COMMIT_POD_WRITES: usize = group_commit::GroupQueue::MAX_POD_WRITES;

    pub fn with_group_commit_capacity(
        mut self,
        max_index_waiters: usize,
        max_pod_writes: usize,
    ) -> crate::Result<Self> {
        if !(1..=Self::MAX_GROUP_COMMIT_INDEX_WAITERS).contains(&max_index_waiters)
            || !(1..=Self::MAX_GROUP_COMMIT_POD_WRITES).contains(&max_pod_writes)
        {
            return Err(Error::Invalid(
                "queued group capacity limits are out of range".into(),
            ));
        }
        if let Some(queue) = &mut self.group_queue {
            queue.set_capacity(max_index_waiters, max_pod_writes);
        }
        Ok(self)
    }

    pub(crate) async fn drain_group_publishers(
        &self,
        deadline: tokio::time::Instant,
    ) -> crate::Result<()> {
        if let Some(queue) = &self.group_queue {
            queue.drain(deadline).await?;
        }
        Ok(())
    }

    pub fn with_index_write_wait(mut self, wait: Duration) -> Self {
        self.writes = write_admission::WriteAdmission::with_wait(wait);
        self
    }

    pub async fn dispatch(
        &self,
        principal: &Principal,
        operation: &str,
        body: &[u8],
    ) -> ApiResponse {
        self.dispatch_with_resource_guard(principal, operation, body, None)
            .await
    }
    /// Optional incarnation guard must arrive from an authenticated signed header.
    pub async fn dispatch_with_resource_guard(
        &self,
        principal: &Principal,
        operation: &str,
        body: &[u8],
        expected_resource_id: Option<&str>,
    ) -> ApiResponse {
        self.dispatch_with_id(
            principal,
            operation,
            body,
            expected_resource_id,
            None,
            uuid::Uuid::new_v4().to_string(),
        )
        .await
    }

    async fn dispatch_with_id(
        &self,
        principal: &Principal,
        operation: &str,
        body: &[u8],
        expected_resource_id: Option<&str>,
        idempotency_key: Option<&str>,
        request_id: String,
    ) -> ApiResponse {
        let operation = operation.strip_prefix('/').unwrap_or(operation);
        let run = self.dispatch_inner(
            principal,
            operation,
            body,
            expected_resource_id,
            idempotency_key,
            request_id,
        );
        if crate::read_trace::request_enabled(operation) {
            // The task-local wrapper owns the future while it is suspended.
            // Keep this state out of the untraced dispatch future's storage.
            crate::read_trace::request(operation, Box::pin(run)).await
        } else {
            run.await
        }
    }

    async fn dispatch_inner(
        &self,
        principal: &Principal,
        operation: &str,
        body: &[u8],
        expected_resource_id: Option<&str>,
        idempotency_key: Option<&str>,
        request_id: String,
    ) -> ApiResponse {
        let result = self
            .dispatch_inner_result(
                principal,
                operation,
                body,
                expected_resource_id,
                idempotency_key,
                &request_id,
            )
            .await;
        match result {
            Ok((body, resource_id))
                if serde_json::to_vec(&body).is_ok_and(|bytes| bytes.len() <= MAX_BATCH_BYTES) =>
            {
                ApiResponse {
                    status: 200,
                    body,
                    error_code: None,
                    request_id,
                    resource_id,
                    retry_after_ms: None,
                }
            }
            Ok(_) => Self::error_response(
                request_id,
                invalid("Response exceeds 1 MiB; request fewer vectors or fields"),
            ),
            Err(error) => Self::error_response(request_id, error),
        }
    }

    async fn dispatch_inner_result(
        &self,
        principal: &Principal,
        operation: &str,
        body: &[u8],
        expected_resource_id: Option<&str>,
        idempotency_key: Option<&str>,
        request_id: &str,
    ) -> ApiResult<(Value, Option<String>)> {
        let max_body_bytes = if operation == "PutVectors" {
            MAX_PUT_VECTORS_BODY_BYTES
        } else {
            MAX_BATCH_BYTES
        };
        if body.len() > max_body_bytes {
            return Err(invalid(if operation == "PutVectors" {
                "Request body exceeds 20 MiB"
            } else {
                "Request body exceeds 1 MiB"
            }));
        }
        let _permit = self.operations.try_acquire().map_err(|_| Failure {
            status: 429,
            code: "TooManyRequestsException",
            message: "Request concurrency exceeded",
        })?;
        let StrictValue(input) = serde_json::from_slice::<StrictValue>(body)
            .map_err(|_| invalid("Malformed JSON or duplicate object member"))?;
        fifo_put_trace::mark("json_parsed");
        if !input.is_object() {
            return Err(invalid("Request body must be an object"));
        }
        if let Some(id) = expected_resource_id
            && (!matches!(operation, "DeleteIndex" | "DeleteVectorBucket")
                || uuid::Uuid::parse_str(id).is_err()
                || id.len() != 32
                || !id
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)))
        {
            return Err(invalid("Invalid or unsupported resource incarnation guard"));
        }
        if let Some(token) = idempotency_key {
            if !matches!(operation, "PutVectors" | "DeleteVectors") {
                return Err(invalid(
                    "Idempotency key is only supported on PutVectors and DeleteVectors",
                ));
            }
            validate_idempotency_token(token)?;
        }
        tokio::time::timeout(
            Duration::from_secs(30),
            // Keep one operation future out of the enclosing deadline and trace frames.
            Box::pin(self.dispatch_s3vectors(
                principal,
                operation,
                &input,
                expected_resource_id,
                idempotency_key,
                request_id,
            )),
        )
        .await
        .map_err(|_| Failure {
            status: 408,
            code: "RequestTimeoutException",
            message: "Request deadline exceeded; write outcome may be unknown",
        })?
    }
    pub(super) fn error_response(request_id: String, error: Failure) -> ApiResponse {
        ApiResponse {
            status: error.status,
            body: json!({"message":error.message}),
            error_code: Some(error.code),
            request_id,
            resource_id: None,
            retry_after_ms: None,
        }
    }
    fn maybe_spawn_index_refresh(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        expected: &IndexRecord,
        epoch: u64,
        start_version: u64,
    ) {
        let Ok(permit) = self.index_cache_bg_sem.clone().try_acquire_owned() else {
            return;
        };
        let key_ref = (tenant, bucket, name);
        let key = {
            let mut inflight = self
                .index_cache_bg_inflight
                .lock()
                .expect("index cache bg inflight lock");
            if inflight.contains(&key_ref as &dyn IndexKeyRef) {
                return;
            }
            let key = IndexCacheKey(tenant.to_owned(), bucket.to_owned(), name.to_owned());
            inflight.insert(key.clone());
            key
        };
        let expected_id = expected.id.clone();
        let expected_shards = expected.shard_ids.clone();
        let catalog = self.catalog.clone();
        let engine = self.engine.clone();
        let cache = self.index_cache.clone();
        let cache_epoch = self.index_cache_epoch.clone();
        let fg_inflight = Arc::clone(&self.index_cache_inflight);
        let bg_inflight = self.index_cache_bg_inflight.clone();
        let global_tree_cache = self.global_tree_cache.clone();
        let global_tree_inflight = self.global_tree_inflight.clone();
        let warm_hint_tracker = Arc::clone(&self.warm_hint_tracker.0);
        tokio::spawn(async move {
            let _guard = BgInflightGuard {
                inflight: bg_inflight,
                key: Some(key.clone()),
                _permit: permit,
            };
            let version_current = cache_epoch.load(Ordering::Acquire) == epoch
                && cache
                    .read()
                    .expect("index cache lock")
                    .slot_version(&key as &dyn IndexKeyRef)
                    == start_version;
            if !version_current {
                return;
            }
            let fetch_started = tokio::time::Instant::now();
            match catalog.get_index(&key.0, &key.1, &key.2).await {
                Ok(fresh) => {
                    let fresh = Arc::new(fresh);
                    let (stale_to_evict, pending_insert_epoch) = {
                        let mut guard = cache.write().expect("index cache lock");
                        let now = tokio::time::Instant::now();
                        if cache_epoch.load(Ordering::Acquire) != epoch
                            || guard.slot_version(&key as &dyn IndexKeyRef) != start_version
                        {
                            return;
                        }
                        let Some((cached_at, current)) = guard.records.get(&key) else {
                            return;
                        };
                        let cached_at = *cached_at;
                        let current = current.clone();
                        if current.id != expected_id || current.shard_ids != expected_shards {
                            return;
                        }
                        let mut inflight = fg_inflight.lock().expect("index cache inflight lock");
                        if inflight
                            .get(&key as &dyn IndexKeyRef)
                            .is_some_and(|w| w.strong_count() > 0)
                        {
                            return;
                        }
                        let fresh_within_ttl = now.saturating_duration_since(cached_at)
                            < INDEX_RECORD_CACHE_TTL
                            && now.saturating_duration_since(fetch_started)
                                < INDEX_RECORD_CACHE_TTL;
                        if current.id != fresh.id || current.shard_ids != fresh.shard_ids {
                            let stale = current;
                            let prev = cache_epoch.fetch_add(1, Ordering::AcqRel);
                            if prev != epoch {
                                return;
                            }
                            guard.invalidate(&key.0, &key.1, &key.2);
                            inflight.remove(&key);
                            let expected_version = guard.slot_version(&key as &dyn IndexKeyRef);
                            (
                                Some(stale),
                                fresh_within_ttl.then_some((
                                    epoch.wrapping_add(1),
                                    expected_version,
                                    cached_at,
                                )),
                            )
                        } else {
                            if !fresh_within_ttl {
                                return;
                            }
                            guard.insert(key.clone(), fresh.clone(), fetch_started);
                            (None, None)
                        }
                    };
                    if let Some(stale) = stale_to_evict {
                        retire_physical_index_caches_for_key(
                            &engine,
                            &warm_hint_tracker,
                            &cache,
                            &global_tree_cache,
                            &global_tree_inflight,
                            (&stale.id.tenant, &stale.bucket, &stale.name),
                            &stale,
                            &[fresh.as_ref()],
                            true,
                        );
                        if let Some((expected_epoch, expected_version, original_cached_at)) =
                            pending_insert_epoch
                        {
                            let mut guard = cache.write().expect("index cache lock");
                            let now = tokio::time::Instant::now();
                            let fg_active = fg_inflight
                                .lock()
                                .expect("index cache inflight lock")
                                .get(&key as &dyn IndexKeyRef)
                                .is_some_and(|w| w.strong_count() > 0);
                            if !fg_active
                                && now.saturating_duration_since(original_cached_at)
                                    < INDEX_RECORD_CACHE_TTL
                                && now.saturating_duration_since(fetch_started)
                                    < INDEX_RECORD_CACHE_TTL
                                && cache_epoch.load(Ordering::Acquire) == expected_epoch
                                && guard.slot_version(&key as &dyn IndexKeyRef) == expected_version
                                && !guard.records.contains_key(&key)
                            {
                                guard.insert(key, fresh, fetch_started);
                            }
                        }
                    }
                }
                Err(CatalogError::NotFound | CatalogError::Conflict) => {
                    let stale_to_evict = {
                        let mut guard = cache.write().expect("index cache lock");
                        if cache_epoch.load(Ordering::Acquire) != epoch
                            || guard.slot_version(&key as &dyn IndexKeyRef) != start_version
                        {
                            return;
                        }
                        let Some((_, current)) = guard.records.get(&key) else {
                            return;
                        };
                        if current.id != expected_id || current.shard_ids != expected_shards {
                            return;
                        }
                        let mut inflight = fg_inflight.lock().expect("index cache inflight lock");
                        if inflight
                            .get(&key as &dyn IndexKeyRef)
                            .is_some_and(|w| w.strong_count() > 0)
                        {
                            return;
                        }
                        let prev = cache_epoch.fetch_add(1, Ordering::AcqRel);
                        if prev != epoch {
                            return;
                        }
                        inflight.remove(&key);
                        guard.invalidate(&key.0, &key.1, &key.2)
                    };
                    if let Some(stale) = stale_to_evict {
                        retire_physical_index_caches_for_key(
                            &engine,
                            &warm_hint_tracker,
                            &cache,
                            &global_tree_cache,
                            &global_tree_inflight,
                            (&stale.id.tenant, &stale.bucket, &stale.name),
                            &stale,
                            &[],
                            true,
                        );
                    }
                }
                Err(_) => {}
            }
        });
    }

    fn retire_physical_index_caches(
        &self,
        key: (&str, &str, &str),
        stale: &IndexRecord,
        preserved: &[&IndexRecord],
    ) {
        retire_physical_index_caches_for_key(
            &self.engine,
            &self.warm_hint_tracker.0,
            &self.index_cache,
            &self.global_tree_cache,
            &self.global_tree_inflight,
            key,
            stale,
            preserved,
            false,
        );
    }

    fn evict_replaced_index_preserving(
        &self,
        stale: &IndexRecord,
        preserved: &[&IndexRecord],
        tenant: &str,
        bucket: &str,
        name: &str,
    ) {
        retire_physical_index_caches_for_key(
            &self.engine,
            &self.warm_hint_tracker.0,
            &self.index_cache,
            &self.global_tree_cache,
            &self.global_tree_inflight,
            (tenant, bucket, name),
            stale,
            preserved,
            true,
        );
    }

    fn evict_replaced_index(&self, stale: &IndexRecord, tenant: &str, bucket: &str, name: &str) {
        self.evict_replaced_index_preserving(stale, &[], tenant, bucket, name);
    }

    pub(crate) fn rebalance_fence(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
    ) -> Arc<RebalanceFenceState> {
        let mut guard = self
            .rebalance_fences
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let lookup = (tenant, bucket, name);
        let key_ref: &dyn IndexKeyRef = &lookup;
        if let Some(existing) = guard.get(key_ref).and_then(std::sync::Weak::upgrade) {
            return existing;
        }
        if guard.len() > 128 {
            guard.retain(|_, weak| weak.strong_count() > 0);
        }
        let key = IndexCacheKey(tenant.to_owned(), bucket.to_owned(), name.to_owned());
        let state = Arc::new(RebalanceFenceState {
            lock: Arc::new(tokio::sync::RwLock::new(())),
            authoritative: RwLock::new(None),
        });
        guard.insert(key, Arc::downgrade(&state));
        state
    }

    pub(crate) fn cached_index_record(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
    ) -> Option<Arc<IndexRecord>> {
        let now = tokio::time::Instant::now();
        let guard = self.index_cache.read().expect("index cache lock");
        let lookup = (tenant, bucket, name);
        let key_ref: &dyn IndexKeyRef = &lookup;
        guard
            .records
            .get(key_ref)
            .filter(|(cached_at, _)| {
                now.saturating_duration_since(*cached_at) < INDEX_RECORD_CACHE_TTL
            })
            .map(|(_, rec)| Arc::clone(rec))
    }

    pub(crate) async fn resolve_fenced_record(
        &self,
        fence: &RebalanceFenceState,
        passed: &IndexRecord,
    ) -> crate::Result<Arc<IndexRecord>> {
        let auth = {
            fence
                .authoritative
                .read()
                .expect("fence authoritative lock")
                .as_ref()
                .filter(|rec| rec.id == passed.id)
                .cloned()
        };
        let cached = self.cached_index_record(&passed.id.tenant, &passed.bucket, &passed.name);
        if let Some(chosen) = pick_freshest_index_record(passed, auth, cached) {
            return Ok(chosen);
        }
        // Cache expired/evicted before acquiring the fence: reload the authoritative catalog
        // state while fenced so stale passed-in snapshots cannot survive cache misses.
        let fresh = self
            .catalog
            .get_index(&passed.id.tenant, &passed.bucket, &passed.name)
            .await
            .map_err(catalog_error_to_engine_error)?;
        if fresh.id != passed.id {
            return Err(Error::NotFound);
        }
        let fresh_arc = Arc::new(fresh);
        {
            let mut guard = self.index_cache.write().expect("index cache lock");
            let key_owned = IndexCacheKey(
                passed.id.tenant.clone(),
                passed.bucket.clone(),
                passed.name.clone(),
            );
            guard.insert(
                key_owned,
                Arc::clone(&fresh_arc),
                tokio::time::Instant::now(),
            );
        }
        *fence
            .authoritative
            .write()
            .expect("fence authoritative lock") = Some(Arc::clone(&fresh_arc));
        if !same_physical_record(passed, &fresh_arc) {
            self.evict_replaced_index_preserving(
                passed,
                &[fresh_arc.as_ref()],
                &passed.id.tenant,
                &passed.bucket,
                &passed.name,
            );
        }
        Ok(pick_freshest_index_record(passed, Some(fresh_arc), None)
            .unwrap_or_else(|| Arc::new(passed.clone())))
    }

    #[doc(hidden)]
    pub fn is_rebalance_fence_write_contended(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
    ) -> bool {
        let guard = self
            .rebalance_fences
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let lookup = (tenant, bucket, name);
        let key_ref: &dyn IndexKeyRef = &lookup;
        guard
            .get(key_ref)
            .and_then(std::sync::Weak::upgrade)
            .is_some_and(|state| state.lock.try_read().is_err())
    }

    #[doc(hidden)]
    pub fn touch_rebalance_fence_for_test(&self, tenant: &str, bucket: &str, name: &str) {
        let _ = self.rebalance_fence(tenant, bucket, name);
    }

    pub(crate) async fn revalidate_sharded_read_routing(
        &self,
        active: &IndexRecord,
    ) -> crate::Result<Option<Arc<IndexRecord>>> {
        if active.virtual_partition_map.is_none() {
            return Ok(None);
        }
        let fresh = self
            .catalog
            .get_index(&active.id.tenant, &active.bucket, &active.name)
            .await
            .map_err(catalog_error_to_engine_error)?;
        if fresh.id != active.id {
            return Err(Error::NotFound);
        }
        if fresh.virtual_partition_map != active.virtual_partition_map
            || fresh.effective_shards() != active.effective_shards()
        {
            let fresh_arc = Arc::new(fresh);
            self.refresh_index_after_rebalance(
                &active.id.tenant,
                &active.bucket,
                &active.name,
                Arc::clone(&fresh_arc),
            );
            return Ok(Some(fresh_arc));
        }
        Ok(None)
    }

    pub(crate) fn clear_rebalance_fence_key(&self, tenant: &str, bucket: &str, name: &str) {
        let mut guard = self
            .rebalance_fences
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let lookup = (tenant, bucket, name);
        let key_ref: &dyn IndexKeyRef = &lookup;
        if let Some(weak) = guard.get(key_ref) {
            if let Some(state) = weak.upgrade() {
                *state
                    .authoritative
                    .write()
                    .expect("fence authoritative lock") = None;
            } else {
                guard.remove(key_ref);
            }
        }
    }

    pub(crate) fn invalidate_index_after_uncertain_rebalance(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
    ) {
        self.invalidate_cached_index(tenant, bucket, name);
        self.clear_rebalance_fence_key(tenant, bucket, name);
    }

    pub(crate) fn refresh_index_after_rebalance(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        updated: Arc<IndexRecord>,
    ) {
        let key_owned = IndexCacheKey(tenant.to_owned(), bucket.to_owned(), name.to_owned());
        let stale = {
            let mut guard = self.index_cache.write().expect("index cache lock");
            let prev = guard
                .records
                .get(&key_owned)
                .map(|(_, rec)| Arc::clone(rec));
            self.index_cache_epoch.fetch_add(1, Ordering::AcqRel);
            guard.insert(
                key_owned.clone(),
                Arc::clone(&updated),
                tokio::time::Instant::now(),
            );
            prev
        };
        if let Some(stale) = stale {
            self.evict_replaced_index_preserving(&stale, &[updated.as_ref()], tenant, bucket, name);
        }
        retire_global_tree_entry(
            &self.global_tree_cache,
            &self.global_tree_inflight,
            &updated.id.tenant,
            &updated.id.index,
        );
        self.invalidate_cached_group_directory(&updated.id.tenant, &updated.id.index);
        let guard = self
            .rebalance_fences
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(state) = guard.get(&key_owned).and_then(std::sync::Weak::upgrade) {
            *state
                .authoritative
                .write()
                .expect("fence authoritative lock") = Some(updated);
        }
    }

    fn retire_matching_warm_state(
        &self,
        key_owned: &IndexCacheKey,
        before_warm: &WarmHintSnapshot,
        replacement: Option<&IndexRecord>,
        already_retired: Option<&IndexRecord>,
    ) {
        let should_retire = |rec: &IndexRecord| {
            replacement.is_none_or(|new_rec| !same_physical_record(rec, new_rec))
                && already_retired.is_none_or(|done| !same_physical_record(rec, done))
        };
        let push_unique = |retired: &mut Vec<Arc<IndexRecord>>, rec: Arc<IndexRecord>| {
            if !retired
                .iter()
                .any(|existing| same_physical_record(existing, &rec))
            {
                retired.push(rec);
            }
        };
        let mut retired = Vec::new();
        {
            let mut state = self
                .warm_hint_tracker
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let key_ref: &dyn IndexKeyRef = key_owned;
            if let Some((exp_epoch, _, exp_rec)) = &before_warm.flight
                && should_retire(exp_rec)
            {
                if state.in_flight.get(key_ref).is_some_and(|f| {
                    f.epoch == *exp_epoch && same_physical_record(&f.record, exp_rec)
                }) && let Some(flight) = state.in_flight.remove(key_ref)
                {
                    if let Some(abort) = flight.abort {
                        abort.abort();
                    }
                    push_unique(&mut retired, flight.record);
                } else if state.recent.peek(key_ref).is_some_and(|e| {
                    e.flight_epoch == *exp_epoch && same_physical_record(&e.record, exp_rec)
                }) && let Some(entry) = state.recent.pop(key_ref)
                {
                    push_unique(&mut retired, entry.record);
                } else {
                    push_unique(&mut retired, Arc::clone(exp_rec));
                }
            }
            if let Some((exp_cached_at, exp_flight_epoch, exp_ev_ep, _, exp_rec)) =
                &before_warm.recent
                && should_retire(exp_rec)
            {
                if state.recent.peek(key_ref).is_some_and(|e| {
                    e.cached_at == *exp_cached_at
                        && e.flight_epoch == *exp_flight_epoch
                        && e.eviction_epoch == *exp_ev_ep
                        && same_physical_record(&e.record, exp_rec)
                }) && let Some(entry) = state.recent.pop(key_ref)
                {
                    push_unique(&mut retired, entry.record);
                } else {
                    push_unique(&mut retired, Arc::clone(exp_rec));
                }
            }
            for rec in &retired {
                if replacement.is_none_or(|new_rec| !same_physical_record(rec, new_rec)) {
                    state.invalidate_key_for_record(&key_owned.0, &key_owned.1, &key_owned.2, rec);
                }
            }
        }
        let preserved: [&IndexRecord; 1] = match replacement {
            Some(new_rec) => [new_rec],
            None => {
                for rec in retired {
                    self.retire_physical_index_caches(
                        (&key_owned.0, &key_owned.1, &key_owned.2),
                        &rec,
                        &[],
                    );
                }
                return;
            }
        };
        for rec in retired {
            self.retire_physical_index_caches(
                (&key_owned.0, &key_owned.1, &key_owned.2),
                &rec,
                &preserved,
            );
        }
    }

    #[cfg(test)]
    async fn lookup_read_index_with_epoch(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
    ) -> ApiResult<(Arc<IndexRecord>, bool, (u64, u64, u64))> {
        self.lookup_read_index_with_epoch_catalog(tenant, bucket, name)
            .await
            .map_err(Failure::from)
    }

    pub(super) async fn lookup_read_index_with_epoch_catalog(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
    ) -> crate::catalog::CatalogResult<(Arc<IndexRecord>, bool, (u64, u64, u64))> {
        let now = tokio::time::Instant::now();
        let key_ref = (tenant, bucket, name);
        let hit_eviction_epoch = self.engine.current_tenant_eviction_epoch(tenant);
        let (hit, start_epoch, start_version, start_auth_version) = {
            let guard = self.index_cache.read().expect("index cache lock");
            (
                guard.get(&key_ref, now),
                self.index_cache_epoch.load(Ordering::Acquire),
                guard.slot_version(&key_ref as &dyn IndexKeyRef),
                guard.authoritative_version(&key_ref as &dyn IndexKeyRef),
            )
        };
        if let Some((record, should_soft_refresh)) = hit {
            if should_soft_refresh {
                self.maybe_spawn_index_refresh(
                    tenant,
                    bucket,
                    name,
                    &record,
                    start_epoch,
                    start_version,
                );
            }
            return Ok((
                record,
                true,
                (start_epoch, hit_eviction_epoch, start_auth_version),
            ));
        }
        let flight = acquire_flight_gate(
            &self.index_cache_inflight,
            &key_ref as &dyn IndexKeyRef,
            || IndexCacheKey(tenant.to_owned(), bucket.to_owned(), name.to_owned()),
        );
        let _flight_guard = flight.lock().await;
        let now = tokio::time::Instant::now();
        let recheck_eviction_epoch = self.engine.current_tenant_eviction_epoch(tenant);
        let key_owned = IndexCacheKey(tenant.to_owned(), bucket.to_owned(), name.to_owned());
        let (recheck, expected_before, before_version, before_auth_version, epoch) = {
            let mut guard = self.index_cache.write().expect("index cache lock");
            let cur_epoch = self.index_cache_epoch.load(Ordering::Acquire);
            let before_version = guard.slot_version(&key_ref as &dyn IndexKeyRef);
            let hit = guard.get(&key_ref, now);
            if hit.is_some() {
                let before_auth_version = guard.authoritative_version(&key_ref as &dyn IndexKeyRef);
                (hit, None, before_version, before_auth_version, cur_epoch)
            } else {
                let before_auth_version = guard.pin_authoritative_version(&key_owned);
                let before = guard
                    .records
                    .get(&key_ref as &dyn IndexKeyRef)
                    .map(|(_, existing)| Arc::clone(existing));
                (None, before, before_version, before_auth_version, cur_epoch)
            }
        };
        if let Some((record, should_soft_refresh)) = recheck {
            if should_soft_refresh {
                self.maybe_spawn_index_refresh(
                    tenant,
                    bucket,
                    name,
                    &record,
                    epoch,
                    before_version,
                );
            }
            return Ok((
                record,
                true,
                (epoch, recheck_eviction_epoch, before_auth_version),
            ));
        }
        let _pin_guard = PinnedAuthVersionGuard {
            cache: Arc::clone(&self.index_cache),
            key: key_owned.clone(),
        };
        let miss_eviction_epoch = recheck_eviction_epoch;
        let fetch_started = tokio::time::Instant::now();
        let before_warm = {
            let state = self
                .warm_hint_tracker
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let flight = state
                .in_flight
                .get(&key_owned as &dyn IndexKeyRef)
                .map(|flight| {
                    (
                        flight.epoch,
                        flight.physical_index_id.clone(),
                        Arc::clone(&flight.record),
                    )
                });
            let recent = state
                .recent
                .peek(&key_owned as &dyn IndexKeyRef)
                .map(|entry| {
                    (
                        entry.cached_at,
                        entry.flight_epoch,
                        entry.eviction_epoch,
                        entry.physical_index_id.clone(),
                        Arc::clone(&entry.record),
                    )
                });
            WarmHintSnapshot { flight, recent }
        };
        let record = match self.catalog.get_index(tenant, bucket, name).await {
            Ok(rec) => Arc::new(rec),
            Err(err @ (CatalogError::NotFound | CatalogError::Conflict)) => {
                let (stale_to_evict, retire_warm) = {
                    let mut guard = self.index_cache.write().expect("index cache lock");
                    let same_auth_version = guard
                        .authoritative_version(&key_owned as &dyn IndexKeyRef)
                        == before_auth_version;
                    let current_record =
                        guard.records.get(&key_owned).map(|(_, existing)| existing);
                    match (same_auth_version, &expected_before, current_record) {
                        (true, Some(exp), Some(existing))
                            if same_physical_record(existing, exp) =>
                        {
                            self.index_cache_epoch.fetch_add(1, Ordering::AcqRel);
                            (guard.invalidate(tenant, bucket, name), false)
                        }
                        (true, Some(exp), None) => {
                            self.index_cache_epoch.fetch_add(1, Ordering::AcqRel);
                            guard.bump_version(&key_owned);
                            (Some(Arc::clone(exp)), true)
                        }
                        (true, None, None) => {
                            guard.bump_version(&key_owned);
                            (None, true)
                        }
                        _ => (None, false),
                    }
                };
                if let Some(ref stale) = stale_to_evict {
                    self.evict_replaced_index(stale, tenant, bucket, name);
                }
                if retire_warm {
                    self.retire_matching_warm_state(
                        &key_owned,
                        &before_warm,
                        None,
                        stale_to_evict.as_deref(),
                    );
                }
                return Err(err);
            }
            Err(err) => return Err(err),
        };
        let (
            stale_to_evict,
            retire_warm,
            pending_insert_auth_version,
            mut inserted_epoch,
            mut inserted_auth_version,
        ) = {
            let mut guard = self.index_cache.write().expect("index cache lock");
            let now = tokio::time::Instant::now();
            let same_auth_version =
                guard.authoritative_version(&key_owned as &dyn IndexKeyRef) == before_auth_version;
            if !same_auth_version {
                (None, false, None, None, None)
            } else {
                let current_entry = guard
                    .records
                    .get(&key_owned)
                    .map(|(_, existing)| existing.clone());
                let within_ttl =
                    now.saturating_duration_since(fetch_started) < INDEX_RECORD_CACHE_TTL;
                match (&expected_before, current_entry) {
                    (Some(exp), Some(existing)) if same_physical_record(&existing, exp) => {
                        if !same_physical_record(&existing, &record) {
                            self.index_cache_epoch.fetch_add(1, Ordering::AcqRel);
                            guard.invalidate(tenant, bucket, name);
                            let expected_auth =
                                guard.authoritative_version(&key_owned as &dyn IndexKeyRef);
                            (
                                Some(existing),
                                false,
                                within_ttl.then_some(expected_auth),
                                None,
                                None,
                            )
                        } else if within_ttl {
                            guard.insert(key_owned.clone(), record.clone(), fetch_started);
                            (
                                None,
                                false,
                                None,
                                Some(self.index_cache_epoch.load(Ordering::Acquire)),
                                Some(guard.authoritative_version(&key_owned as &dyn IndexKeyRef)),
                            )
                        } else {
                            (None, false, None, None, None)
                        }
                    }
                    (Some(exp), None) => {
                        if !same_physical_record(exp, &record) {
                            self.index_cache_epoch.fetch_add(1, Ordering::AcqRel);
                            guard.bump_version(&key_owned);
                            let expected_auth =
                                guard.authoritative_version(&key_owned as &dyn IndexKeyRef);
                            (
                                Some(Arc::clone(exp)),
                                before_warm.has_mismatched(&record),
                                within_ttl.then_some(expected_auth),
                                None,
                                None,
                            )
                        } else if before_warm.has_mismatched(&record) {
                            self.index_cache_epoch.fetch_add(1, Ordering::AcqRel);
                            guard.bump_version(&key_owned);
                            let expected_auth =
                                guard.authoritative_version(&key_owned as &dyn IndexKeyRef);
                            (None, true, within_ttl.then_some(expected_auth), None, None)
                        } else if within_ttl {
                            guard.insert(key_owned.clone(), record.clone(), fetch_started);
                            (
                                None,
                                false,
                                None,
                                Some(self.index_cache_epoch.load(Ordering::Acquire)),
                                Some(guard.authoritative_version(&key_owned as &dyn IndexKeyRef)),
                            )
                        } else {
                            (None, false, None, None, None)
                        }
                    }
                    (None, None) => {
                        if before_warm.has_mismatched(&record) {
                            self.index_cache_epoch.fetch_add(1, Ordering::AcqRel);
                            guard.bump_version(&key_owned);
                            let expected_auth =
                                guard.authoritative_version(&key_owned as &dyn IndexKeyRef);
                            (None, true, within_ttl.then_some(expected_auth), None, None)
                        } else if within_ttl {
                            guard.insert(key_owned.clone(), record.clone(), fetch_started);
                            (
                                None,
                                false,
                                None,
                                Some(self.index_cache_epoch.load(Ordering::Acquire)),
                                Some(guard.authoritative_version(&key_owned as &dyn IndexKeyRef)),
                            )
                        } else {
                            (None, false, None, None, None)
                        }
                    }
                    _ => (None, false, None, None, None),
                }
            }
        };
        if let Some(ref stale) = stale_to_evict {
            self.evict_replaced_index_preserving(stale, &[record.as_ref()], tenant, bucket, name);
        }
        if retire_warm {
            self.retire_matching_warm_state(
                &key_owned,
                &before_warm,
                Some(&record),
                stale_to_evict.as_deref(),
            );
        }
        if let Some(expected_auth) = pending_insert_auth_version {
            let mut guard = self.index_cache.write().expect("index cache lock");
            let now = tokio::time::Instant::now();
            if now.saturating_duration_since(fetch_started) < INDEX_RECORD_CACHE_TTL
                && guard.authoritative_version(&key_owned as &dyn IndexKeyRef) == expected_auth
                && !guard.records.contains_key(&key_owned)
            {
                guard.insert(key_owned.clone(), record.clone(), fetch_started);
                inserted_epoch = Some(self.index_cache_epoch.load(Ordering::Acquire));
                inserted_auth_version =
                    Some(guard.authoritative_version(&key_owned as &dyn IndexKeyRef));
            }
        }
        let effective_index_epoch = inserted_epoch.unwrap_or(epoch);
        let effective_auth_version = inserted_auth_version.unwrap_or(before_auth_version);
        Ok((
            record,
            false,
            (
                effective_index_epoch,
                miss_eviction_epoch,
                effective_auth_version,
            ),
        ))
    }

    pub(super) async fn lookup_read_index_with_hit_catalog(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
    ) -> crate::catalog::CatalogResult<(Arc<IndexRecord>, bool)> {
        self.lookup_read_index_with_epoch_catalog(tenant, bucket, name)
            .await
            .map(|(record, hit, _)| (record, hit))
    }

    pub(super) async fn lookup_read_index_with_hit(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
    ) -> ApiResult<(Arc<IndexRecord>, bool)> {
        self.lookup_read_index_with_hit_catalog(tenant, bucket, name)
            .await
            .map_err(Failure::from)
    }

    pub(super) async fn refresh_cached_read_index_catalog(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        stale: &IndexRecord,
    ) -> crate::catalog::CatalogResult<(Arc<IndexRecord>, bool)> {
        self.refresh_cached_read_index_inner(tenant, bucket, name, stale, async {})
            .await
    }

    pub(super) async fn refresh_cached_read_index(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        stale: &IndexRecord,
    ) -> ApiResult<(Arc<IndexRecord>, bool)> {
        self.refresh_cached_read_index_catalog(tenant, bucket, name, stale)
            .await
            .map_err(Failure::from)
    }

    #[cfg(test)]
    async fn refresh_cached_read_index_with_hook(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        stale: &IndexRecord,
        after_epoch_bump: impl FnOnce(),
    ) -> ApiResult<(Arc<IndexRecord>, bool)> {
        self.refresh_cached_read_index_inner(tenant, bucket, name, stale, async move {
            after_epoch_bump();
        })
        .await
        .map_err(Failure::from)
    }

    #[cfg(test)]
    async fn refresh_cached_read_index_with_async_hook(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        stale: &IndexRecord,
        after_epoch_bump: impl std::future::Future<Output = ()>,
    ) -> ApiResult<(Arc<IndexRecord>, bool)> {
        self.refresh_cached_read_index_inner(tenant, bucket, name, stale, after_epoch_bump)
            .await
            .map_err(Failure::from)
    }

    async fn refresh_cached_read_index_inner(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        stale: &IndexRecord,
        after_epoch_bump: impl std::future::Future<Output = ()>,
    ) -> crate::catalog::CatalogResult<(Arc<IndexRecord>, bool)> {
        let key_owned = IndexCacheKey(tenant.to_owned(), bucket.to_owned(), name.to_owned());
        let (epoch, before_version, before_auth_version) = {
            let mut guard = self.index_cache.write().expect("index cache lock");
            (
                self.index_cache_epoch.load(Ordering::Acquire),
                guard.slot_version(&key_owned as &dyn IndexKeyRef),
                guard.pin_authoritative_version(&key_owned),
            )
        };
        let _pin_guard = PinnedAuthVersionGuard {
            cache: Arc::clone(&self.index_cache),
            key: key_owned.clone(),
        };
        let fetch_started = tokio::time::Instant::now();
        let fresh = match self.catalog.get_index(tenant, bucket, name).await {
            Ok(fresh) => Arc::new(fresh),
            Err(error @ (CatalogError::NotFound | CatalogError::Conflict)) => {
                let should_evict = {
                    let mut guard = self.index_cache.write().expect("index cache lock");
                    let mut inflight = self
                        .index_cache_inflight
                        .lock()
                        .expect("index cache inflight lock");
                    let fg_active = inflight
                        .get(&key_owned as &dyn IndexKeyRef)
                        .is_some_and(|w| w.strong_count() > 0);
                    let can_invalidate = !fg_active
                        && guard.authoritative_version(&key_owned as &dyn IndexKeyRef)
                            == before_auth_version
                        && guard
                            .records
                            .get(&key_owned)
                            .is_none_or(|(_, existing)| same_physical_record(existing, stale));
                    if can_invalidate {
                        self.index_cache_epoch.fetch_add(1, Ordering::AcqRel);
                        guard.invalidate(tenant, bucket, name);
                        inflight.remove(&key_owned);
                        true
                    } else {
                        false
                    }
                };
                if should_evict {
                    self.evict_replaced_index(stale, tenant, bucket, name);
                }
                return Err(error);
            }
            Err(error) => return Err(error),
        };
        let changed = !same_physical_record(&fresh, stale);
        if changed {
            let (should_evict, pending_insert) = {
                let mut guard = self.index_cache.write().expect("index cache lock");
                let now = tokio::time::Instant::now();
                let mut inflight = self
                    .index_cache_inflight
                    .lock()
                    .expect("index cache inflight lock");
                let fg_active = inflight
                    .get(&key_owned as &dyn IndexKeyRef)
                    .is_some_and(|w| w.strong_count() > 0);
                let can_retire = !fg_active
                    && guard.authoritative_version(&key_owned as &dyn IndexKeyRef)
                        == before_auth_version
                    && guard
                        .records
                        .get(&key_owned)
                        .is_none_or(|(_, existing)| same_physical_record(existing, stale));
                let original_cached_at = guard
                    .records
                    .get(&key_owned)
                    .map(|(cached_at, _)| *cached_at);
                let original_unexpired = original_cached_at
                    .is_none_or(|ts| now.saturating_duration_since(ts) < INDEX_RECORD_CACHE_TTL);
                let can_publish_fresh = self.index_cache_epoch.load(Ordering::Acquire) == epoch
                    && guard.slot_version(&key_owned as &dyn IndexKeyRef) == before_version
                    && original_unexpired
                    && now.saturating_duration_since(fetch_started) < INDEX_RECORD_CACHE_TTL;
                if can_retire {
                    let next_epoch = self
                        .index_cache_epoch
                        .fetch_add(1, Ordering::AcqRel)
                        .wrapping_add(1);
                    guard.invalidate(tenant, bucket, name);
                    inflight.remove(&key_owned);
                    let expected_version = guard.slot_version(&key_owned as &dyn IndexKeyRef);
                    (
                        true,
                        can_publish_fresh.then_some((
                            next_epoch,
                            expected_version,
                            original_cached_at,
                        )),
                    )
                } else {
                    (false, None)
                }
            };
            if should_evict {
                after_epoch_bump.await;
                self.evict_replaced_index_preserving(
                    stale,
                    &[fresh.as_ref()],
                    tenant,
                    bucket,
                    name,
                );
                if let Some((expected_epoch, expected_version, original_cached_at)) = pending_insert
                {
                    let mut guard = self.index_cache.write().expect("index cache lock");
                    let now = tokio::time::Instant::now();
                    let fg_active = self
                        .index_cache_inflight
                        .lock()
                        .expect("index cache inflight lock")
                        .get(&key_owned as &dyn IndexKeyRef)
                        .is_some_and(|w| w.strong_count() > 0);
                    let original_still_unexpired = original_cached_at.is_none_or(|ts| {
                        now.saturating_duration_since(ts) < INDEX_RECORD_CACHE_TTL
                    });
                    if !fg_active
                        && original_still_unexpired
                        && now.saturating_duration_since(fetch_started) < INDEX_RECORD_CACHE_TTL
                        && self.index_cache_epoch.load(Ordering::Acquire) == expected_epoch
                        && guard.slot_version(&key_owned as &dyn IndexKeyRef) == expected_version
                        && !guard.records.contains_key(&key_owned)
                    {
                        guard.insert(key_owned, fresh.clone(), fetch_started);
                    }
                }
            }
        } else {
            let mut guard = self.index_cache.write().expect("index cache lock");
            let now = tokio::time::Instant::now();
            let fg_active = self
                .index_cache_inflight
                .lock()
                .expect("index cache inflight lock")
                .get(&key_owned as &dyn IndexKeyRef)
                .is_some_and(|w| w.strong_count() > 0);
            if !fg_active
                && self.index_cache_epoch.load(Ordering::Acquire) == epoch
                && guard.slot_version(&key_owned as &dyn IndexKeyRef) == before_version
                && now.saturating_duration_since(fetch_started) < INDEX_RECORD_CACHE_TTL
                && guard
                    .records
                    .get(&key_owned)
                    .is_some_and(|(cached_at, existing)| {
                        existing.id == stale.id
                            && existing.shard_ids == stale.shard_ids
                            && now.saturating_duration_since(*cached_at) < INDEX_RECORD_CACHE_TTL
                    })
            {
                guard.insert(key_owned, fresh.clone(), fetch_started);
            }
        }
        Ok((fresh, changed))
    }

    pub(super) async fn lookup_read_index(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
    ) -> ApiResult<Arc<IndexRecord>> {
        self.lookup_read_index_with_hit_catalog(tenant, bucket, name)
            .await
            .map(|(record, _)| record)
            .map_err(Failure::from)
    }

    pub(super) fn invalidate_cached_index(&self, tenant: &str, bucket: &str, name: &str) {
        let key = (tenant, bucket, name);
        let key_ref: &dyn IndexKeyRef = &key;
        let removed = {
            let mut guard = self.index_cache.write().expect("index cache lock");
            let removed = guard.invalidate(tenant, bucket, name);
            self.index_cache_epoch.fetch_add(1, Ordering::AcqRel);
            self.index_cache_inflight
                .lock()
                .expect("index cache inflight lock")
                .remove(key_ref);
            removed
        };
        self.warm_hint_tracker
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .invalidate_key(tenant, bucket, name);
        if let Some(record) = removed {
            self.invalidate_cached_global_tree(tenant, &record.id.index);
        } else {
            let _trees = self
                .global_tree_cache
                .write()
                .expect("global tree cache lock");
            self.global_tree_epoch.fetch_add(1, Ordering::AcqRel);
        }
        self.clear_rebalance_fence_key(tenant, bucket, name);
    }

    #[cfg(test)]
    pub(super) fn invalidate_cached_index_if_matches(&self, tenant: &str, expected: &IndexRecord) {
        self.invalidate_cached_index_if_matches_with_replacement(tenant, expected, None);
    }

    pub(super) fn invalidate_cached_index_if_matches_with_replacement(
        &self,
        tenant: &str,
        expected: &IndexRecord,
        replacement: Option<&IndexRecord>,
    ) {
        let key = (tenant, expected.bucket.as_str(), expected.name.as_str());
        let key_ref: &dyn IndexKeyRef = &key;
        // Keep global lock order: warm_hint_tracker -> index_cache -> index_cache_inflight / global_tree_cache / Engine.
        let mut warm_state = self
            .warm_hint_tracker
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let guard = {
            let mut guard = self.index_cache.write().expect("index cache lock");
            match guard.records.get(key_ref) {
                Some((_, current)) if same_physical_record(current, expected) => {
                    let removed = guard.invalidate(tenant, &expected.bucket, &expected.name);
                    self.index_cache_epoch.fetch_add(1, Ordering::AcqRel);
                    if removed.is_some() {
                        self.index_cache_inflight
                            .lock()
                            .expect("index cache inflight lock")
                            .remove(key_ref);
                    }
                }
                Some(_) => {}
                None => {
                    // Fence outstanding lookups/refreshes that observed this empty slot before
                    // validation detected `expected` was retired, without perturbing a
                    // replacement's global epoch or active inflight gate.
                    guard.bump_version(&IndexCacheKey(
                        tenant.to_owned(),
                        expected.bucket.clone(),
                        expected.name.clone(),
                    ));
                }
            }
            guard
        };
        warm_state.invalidate_key_for_record(tenant, &expected.bucket, &expected.name, expected);
        let mut local_preserved: Vec<Arc<IndexRecord>> = Vec::with_capacity(3);
        let mut push_live = |candidate: &Arc<IndexRecord>| {
            if !same_physical_record(candidate, expected)
                && replacement.is_none_or(|rep| !same_physical_record(candidate, rep))
                && !local_preserved
                    .iter()
                    .any(|seen| same_physical_record(seen, candidate))
            {
                local_preserved.push(Arc::clone(candidate));
            }
        };
        if let Some((_, current)) = guard.records.get(key_ref) {
            push_live(current);
        }
        if let Some(flight) = warm_state.in_flight.get(key_ref) {
            push_live(&flight.record);
        }
        if let Some(recent) = warm_state.recent.peek(key_ref) {
            push_live(&recent.record);
        }
        let mut preserved: Vec<&IndexRecord> =
            Vec::with_capacity(local_preserved.len() + usize::from(replacement.is_some()));
        for cur in &local_preserved {
            preserved.push(cur.as_ref());
        }
        if let Some(cur) = replacement {
            preserved.push(cur);
        }
        retire_physical_index_caches_with(
            &self.engine,
            &self.global_tree_cache,
            &self.global_tree_inflight,
            tenant,
            expected,
            &preserved,
        );
        let topology_changed = replacement.is_none_or(|rep| {
            rep.effective_shards() != expected.effective_shards()
                || rep.virtual_partition_map != expected.virtual_partition_map
        });
        if topology_changed {
            self.invalidate_cached_group_directory(tenant, &expected.id.index);
        }
    }

    pub(super) async fn verify_index_unchanged_strong(
        &self,
        tenant: &str,
        record: &IndexRecord,
    ) -> crate::Result<()> {
        let key = (
            tenant.to_owned(),
            record.bucket.clone(),
            record.name.clone(),
        );
        let current = match self
            .strong_index_verify_coalescer
            .coalesce(&key, || async {
                self.catalog
                    .get_index(tenant, &record.bucket, &record.name)
                    .await
                    .map_err(catalog_error_to_engine_error)
            })
            .await
        {
            Ok(current) => current,
            Err(error @ (Error::AlreadyExists | Error::NotFound)) => {
                self.invalidate_cached_index_if_matches_with_replacement(tenant, record, None);
                return Err(error);
            }
            Err(error) => return Err(error),
        };
        if !same_physical_record(&current, record) {
            self.invalidate_cached_index_if_matches_with_replacement(
                tenant,
                record,
                Some(&current),
            );
            return Err(Error::NotFound);
        }
        Ok(())
    }

    pub(super) fn invalidate_cached_bucket(&self, tenant: &str, bucket: &str) {
        let removed = {
            let mut guard = self.index_cache.write().expect("index cache lock");
            let removed = guard.invalidate_bucket(tenant, bucket);
            self.index_cache_epoch.fetch_add(1, Ordering::AcqRel);
            self.index_cache_inflight
                .lock()
                .expect("index cache inflight lock")
                .retain(|k, _| !(k.0 == tenant && k.1 == bucket));
            removed
        };
        self.warm_hint_tracker
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .invalidate_bucket(tenant, bucket);
        if removed.is_empty() {
            let _trees = self
                .global_tree_cache
                .write()
                .expect("global tree cache lock");
            self.global_tree_epoch.fetch_add(1, Ordering::AcqRel);
        } else {
            for record in removed {
                self.invalidate_cached_global_tree(tenant, &record.id.index);
            }
        }
    }

    pub(super) fn invalidate_cached_global_tree(&self, tenant: &str, logical_index: &str) {
        let key = (tenant, logical_index);
        let key_ref: &dyn GlobalTreeKeyRef = &key;
        let mut trees = self
            .global_tree_cache
            .write()
            .expect("global tree cache lock");
        trees.invalidate(tenant, logical_index);
        self.global_tree_epoch.fetch_add(1, Ordering::AcqRel);
        self.global_tree_inflight
            .lock()
            .expect("global tree inflight lock")
            .remove(key_ref);
        drop(trees);
        self.invalidate_cached_group_directory(tenant, logical_index);
    }

    #[cfg(test)]
    fn evict_retired_global_tree(&self, tenant: &str, logical_index: &str) {
        retire_global_tree_entry(
            &self.global_tree_cache,
            &self.global_tree_inflight,
            tenant,
            logical_index,
        );
    }

    #[cfg(test)]
    pub(super) fn pending_strong_verify_waiters(&self, id: &(String, String, String)) -> usize {
        self.strong_index_verify_coalescer.pending_waiters(id)
    }

    fn maybe_spawn_global_tree_refresh(
        &self,
        tenant: &str,
        logical_index: &str,
        expected_epochs: (u64, u64, u64, u64),
    ) {
        let (epoch, start_eviction_epoch, start_version, start_retire_seq) = expected_epochs;
        let key_ref = (tenant, logical_index);
        if self.global_tree_epoch.load(Ordering::Acquire) != epoch
            || self.engine.current_tenant_eviction_epoch(tenant) != start_eviction_epoch
            || self
                .global_tree_cache
                .read()
                .expect("global tree cache lock")
                .slot_version(&key_ref as &dyn GlobalTreeKeyRef)
                != start_version
        {
            return;
        }
        let Ok(permit) = self.global_tree_bg_sem.clone().try_acquire_owned() else {
            return;
        };
        let key = {
            let mut inflight = self
                .global_tree_bg_inflight
                .lock()
                .expect("global tree bg inflight lock");
            if inflight.contains(&key_ref as &dyn GlobalTreeKeyRef) {
                return;
            }
            let key = GlobalTreeKey(tenant.to_owned(), logical_index.to_owned());
            inflight.insert(key.clone());
            key
        };
        let engine = self.engine.clone();
        let cache = self.global_tree_cache.clone();
        let cache_epoch = self.global_tree_epoch.clone();
        let fg_inflight = Arc::clone(&self.global_tree_inflight);
        let bg_inflight = self.global_tree_bg_inflight.clone();
        let pin_result = {
            let mut trees = cache.write().expect("global tree cache lock");
            if cache_epoch.load(Ordering::Acquire) != epoch
                || engine.current_tenant_eviction_epoch(tenant) != start_eviction_epoch
                || trees.slot_version(&key_ref as &dyn GlobalTreeKeyRef) != start_version
            {
                None
            } else {
                Some(trees.pin_load(key.clone()))
            }
        };
        let _bg_guard = BgInflightGuard {
            inflight: bg_inflight,
            key: Some(key.clone()),
            _permit: permit,
        };
        let Some((load_id, pinned_version)) = pin_result else {
            return;
        };
        let load_guard = OwnedGlobalTreeLoadGuard {
            cache: Arc::clone(&cache),
            load_id,
        };
        tokio::spawn(async move {
            let _bg_guard = _bg_guard;
            let _load_guard = load_guard;
            let _ = refresh_global_tree_entry(
                engine.as_ref(),
                GlobalTreeRefreshFence {
                    cache: cache.as_ref(),
                    cache_epoch: cache_epoch.as_ref(),
                    fg_inflight: fg_inflight.as_ref(),
                    expected_epochs: (epoch, start_eviction_epoch, pinned_version),
                    load_id,
                    start_retire_seq,
                    require_fresh_existing: true,
                    warm_flight: None,
                },
                &key.0,
                &key.1,
                || engine.current_tenant_eviction_epoch(&key.0) == start_eviction_epoch,
            )
            .await;
        });
    }

    pub(super) async fn hint_cache_warm_lookup_and_trigger_catalog(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
    ) -> crate::catalog::CatalogResult<CacheWarmHintResult> {
        let (record, _, (idx_ep, ev_ep, auth_ver)) = self
            .lookup_read_index_with_epoch_catalog(tenant, bucket, name)
            .await?;
        Ok(self.trigger_cache_warm_hint_with_fence(record, Some((idx_ep, ev_ep)), Some(auth_ver)))
    }

    #[cfg(test)]
    pub(super) async fn hint_cache_warm_lookup_and_trigger(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
    ) -> ApiResult<CacheWarmHintResult> {
        self.hint_cache_warm_lookup_and_trigger_catalog(tenant, bucket, name)
            .await
            .map_err(Failure::from)
    }

    #[cfg(test)]
    pub(super) fn trigger_cache_warm_hint_fenced(
        &self,
        record: Arc<IndexRecord>,
        expected_epochs: Option<(u64, u64)>,
    ) -> CacheWarmHintResult {
        self.trigger_cache_warm_hint_with_fence(record, expected_epochs, None)
    }

    fn trigger_cache_warm_hint_with_fence(
        &self,
        record: Arc<IndexRecord>,
        expected_epochs: Option<(u64, u64)>,
        expected_auth_version: Option<u64>,
    ) -> CacheWarmHintResult {
        let shard_count = record.shard_count();
        if !self.engine.cache_prewarm_available() {
            return CacheWarmHintResult {
                namespace: record.bucket.clone(),
                status: CacheWarmStatus::Skipped,
                shard_count,
                shards_scheduled: 0,
            };
        }
        let key = IndexCacheKey(
            record.id.tenant.clone(),
            record.bucket.clone(),
            record.name.clone(),
        );
        let physical_index_id = record.id.index.clone();
        let (begin, start_eviction_epoch) = {
            let mut state = self
                .warm_hint_tracker
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let cur_eviction_epoch = self.engine.current_tenant_eviction_epoch(&key.0);
            let (cur_index_epoch, cur_auth_version, cache_fence_failed) = {
                let key_ref: &dyn IndexKeyRef = &(key.0.as_str(), key.1.as_str(), key.2.as_str());
                let guard = self.index_cache.read().expect("index cache lock");
                let cur_index_epoch = self.index_cache_epoch.load(Ordering::Acquire);
                let cur_auth_version = guard.authoritative_version(key_ref);
                let mismatch = match guard.records.get(key_ref) {
                    Some((_, current)) => !same_physical_record(current, &record),
                    None => expected_epochs.is_some() || expected_auth_version.is_some(),
                };
                (cur_index_epoch, cur_auth_version, mismatch)
            };
            if cache_fence_failed
                || expected_epochs.is_some_and(|(idx_ep, ev_ep)| {
                    cur_index_epoch != idx_ep || cur_eviction_epoch != ev_ep
                })
                || expected_auth_version.is_some_and(|auth_ver| cur_auth_version != auth_ver)
            {
                (WarmHintBegin::Skipped, cur_eviction_epoch)
            } else {
                let outcome = state.begin(
                    &key,
                    self.warm_hint_cooldown,
                    cur_eviction_epoch,
                    &record,
                    || self.warm_hint_sem.clone().try_acquire_owned().ok(),
                );
                (outcome, cur_eviction_epoch)
            }
        };
        let started = match begin {
            WarmHintBegin::InFlight => {
                return CacheWarmHintResult {
                    namespace: record.bucket.clone(),
                    status: CacheWarmStatus::InFlight,
                    shard_count,
                    shards_scheduled: 0,
                };
            }
            WarmHintBegin::AlreadyWarm => {
                return CacheWarmHintResult {
                    namespace: record.bucket.clone(),
                    status: CacheWarmStatus::AlreadyWarm,
                    shard_count,
                    shards_scheduled: 0,
                };
            }
            WarmHintBegin::Skipped => {
                return CacheWarmHintResult {
                    namespace: record.bucket.clone(),
                    status: CacheWarmStatus::Skipped,
                    shard_count,
                    shards_scheduled: 0,
                };
            }
            WarmHintBegin::Started(started) => started,
        };
        let epoch = started.epoch;
        let permit = started.permit;
        let done_tx = started.done_tx;

        let target_shards: Vec<(IndexId, (u64, u64), crate::engine::PinnedIndexEpochGuard)> =
            record
                .effective_shards()
                .iter()
                .take(MAX_WARM_HINT_SHARDS)
                .cloned()
                .map(|shard_id| {
                    let (shard_pin, shard_idx_ep) = self.engine.pin_index_epoch(&shard_id);
                    (shard_id, (start_eviction_epoch, shard_idx_ep.1), shard_pin)
                })
                .collect();
        let shards_scheduled = target_shards.len();
        let tracker = Arc::clone(&self.warm_hint_tracker.0);
        let engine = Arc::clone(&self.engine);
        let global_tree_cache = Arc::clone(&self.global_tree_cache);
        let global_tree_epoch = Arc::clone(&self.global_tree_epoch);
        let global_tree_inflight = Arc::clone(&self.global_tree_inflight);
        let is_sharded = record.is_sharded();
        let logical_index = record.id.index.clone();
        let warm_gd_target = (self.group_directory_enabled
            && record.effective_shards().len() >= GROUP_DIRECTORY_MIN_SHARDS)
            .then(|| {
                let gd_key = crate::checkpoint::GroupDirectoryCacheKey::new(
                    key.0.as_str(),
                    logical_index.as_str(),
                );
                let gd_epoch = self
                    .group_directory_cache
                    .read()
                    .expect("group directory cache lock")
                    .current_epoch(&gd_key);
                (
                    gd_key,
                    Self::group_directory_binding_for_record(&record),
                    record.effective_shards().to_vec(),
                    gd_epoch,
                    Arc::clone(&self.group_directory_cache),
                    Arc::clone(&self.group_directory_publish_order),
                    Arc::clone(&self.group_directory_refresh_last_ms),
                    Arc::clone(&self.group_directory_refresh_in_flight),
                    self.clock_epoch_ms,
                    self.clock_start,
                )
            });
        let global_tree_pin = is_sharded.then(|| {
            let (epoch, load_id, version, retire_seq) = {
                let mut guard = global_tree_cache.write().expect("global tree cache lock");
                let retire_seq = guard.current_shard_retire_seq();
                let (load_id, version) =
                    guard.pin_load(GlobalTreeKey(key.0.clone(), logical_index.clone()));
                (
                    global_tree_epoch.load(Ordering::Acquire),
                    load_id,
                    version,
                    retire_seq,
                )
            };
            (
                OwnedGlobalTreeLoadGuard {
                    cache: Arc::clone(&global_tree_cache),
                    load_id,
                },
                epoch,
                load_id,
                version,
                retire_seq,
            )
        });
        // Construct the guard prior to spawning so dropping an unpolled future still cleans up.
        let guard = WarmHintFlightGuard {
            tracker: Arc::clone(&tracker),
            engine: Arc::clone(&engine),
            key: key.clone(),
            epoch,
            start_eviction_epoch,
            physical_index_id,
            permit: Some(permit),
            completed_cleanly: false,
            done_tx,
        };
        let handle = tokio::spawn(async move {
            let mut guard = guard;
            let cancelled = Arc::new(AtomicBool::new(false));
            let any_shard_incomplete = Arc::new(AtomicBool::new(false));
            let flight_valid = {
                let engine = Arc::clone(&engine);
                let tracker = Arc::clone(&tracker);
                let key = guard.key.clone();
                let cancelled = Arc::clone(&cancelled);
                move || -> bool {
                    !cancelled.load(Ordering::Relaxed)
                        && engine.current_tenant_eviction_epoch(&key.0) == start_eviction_epoch
                        && tracker
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .is_flight_current(&key, epoch)
                }
            };
            let body = async {
                if !flight_valid() {
                    drop(global_tree_pin);
                    cancelled.store(true, Ordering::Relaxed);
                    return;
                }
                if let Some((
                    _tree_load_guard,
                    start_global_tree_epoch,
                    tree_load_id,
                    start_global_tree_version,
                    start_retire_seq,
                )) = global_tree_pin
                {
                    let warm_commit_valid = || -> bool { !cancelled.load(Ordering::Relaxed) };
                    match tokio::time::timeout(
                        Duration::from_secs(5),
                        engine
                            .background_prewarm_read_context()
                            .scope(refresh_global_tree_entry(
                                engine.as_ref(),
                                GlobalTreeRefreshFence {
                                    cache: global_tree_cache.as_ref(),
                                    cache_epoch: global_tree_epoch.as_ref(),
                                    fg_inflight: global_tree_inflight.as_ref(),
                                    expected_epochs: (
                                        start_global_tree_epoch,
                                        start_eviction_epoch,
                                        start_global_tree_version,
                                    ),
                                    load_id: tree_load_id,
                                    start_retire_seq,
                                    require_fresh_existing: false,
                                    warm_flight: Some(WarmFlightFence {
                                        tracker: tracker.as_ref(),
                                        key: &guard.key,
                                        epoch,
                                        cancelled: cancelled.as_ref(),
                                    }),
                                },
                                &guard.key.0,
                                &logical_index,
                                warm_commit_valid,
                            )),
                    )
                    .await
                    {
                        Ok(true) => {}
                        Ok(false) | Err(_) => {
                            if !flight_valid() {
                                cancelled.store(true, Ordering::Relaxed);
                                return;
                            }
                            any_shard_incomplete.store(true, Ordering::Relaxed);
                        }
                    }
                }
                stream::iter(target_shards)
                    .for_each_concurrent(
                        WARM_HINT_SHARD_CONCURRENCY,
                        |(shard_id, shard_expected_epoch, _shard_pin)| {
                            let engine = Arc::clone(&engine);
                            let cancelled = Arc::clone(&cancelled);
                            let any_shard_incomplete = Arc::clone(&any_shard_incomplete);
                            let flight_valid = &flight_valid;
                            async move {
                                let _shard_pin = _shard_pin;
                                if !flight_valid() {
                                    cancelled.store(true, Ordering::Relaxed);
                                    return;
                                }
                                if !engine
                                    .prewarm_index_from_storage_bounded(
                                        &shard_id,
                                        Some(shard_expected_epoch),
                                    )
                                    .await
                                {
                                    any_shard_incomplete.store(true, Ordering::Relaxed);
                                }
                            }
                        },
                    )
                    .await;
            };
            let timed_ok = tokio::time::timeout(WARM_HINT_TASK_DEADLINE, body)
                .await
                .is_ok();
            let current = tracker
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_flight_current(&guard.key, epoch);
            guard.completed_cleanly = timed_ok
                && !cancelled.load(Ordering::Relaxed)
                && !any_shard_incomplete.load(Ordering::Relaxed)
                && current
                && engine.current_tenant_eviction_epoch(&guard.key.0) == start_eviction_epoch;
            if guard.completed_cleanly
                && let Some((
                    gd_key,
                    gd_binding,
                    gd_shards,
                    gd_epoch,
                    gd_cache,
                    gd_publish_order,
                    gd_last_ms,
                    gd_in_flight,
                    clock_epoch_ms,
                    clock_start,
                )) = warm_gd_target
            {
                let elapsed = u64::try_from(clock_start.elapsed().as_millis()).unwrap_or(u64::MAX);
                let now_ms = clock_epoch_ms.saturating_add(elapsed);
                if let Some(refresh_guard) =
                    reserve_group_directory_refresh(&gd_last_ms, &gd_in_flight, &gd_key, now_ms)
                {
                    refresh_group_directory_from_resident_cache_inner(
                        &engine,
                        &gd_cache,
                        &gd_publish_order,
                        refresh_guard,
                        gd_binding,
                        &gd_shards,
                        GROUP_DIRECTORY_WARM_MAX_STALENESS_MS,
                        gd_epoch,
                        now_ms,
                        None,
                    );
                }
            }
        });
        self.warm_hint_tracker
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .attach_abort(&key, epoch, handle.abort_handle());
        CacheWarmHintResult {
            namespace: record.bucket.clone(),
            status: CacheWarmStatus::Accepted,
            shard_count,
            shards_scheduled,
        }
    }

    /// Subscribes to the active `hint_cache_warm` flight's completion receiver if one exists.
    #[doc(hidden)]
    pub fn subscribe_warm_hint_done(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
    ) -> Option<tokio::sync::watch::Receiver<bool>> {
        let state = self
            .warm_hint_tracker
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let key = (tenant, bucket, name);
        let key_ref: &dyn IndexKeyRef = &key;
        state
            .in_flight
            .get(key_ref)
            .map(|flight| flight.done.clone())
    }

    /// Waits for any in-flight `hint_cache_warm` background task for `(tenant, bucket, name)`
    /// to complete.
    #[doc(hidden)]
    pub async fn wait_for_warm_hint(&self, tenant: &str, bucket: &str, name: &str) {
        loop {
            let rx = {
                let state = self
                    .warm_hint_tracker
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let key = (tenant, bucket, name);
                let key_ref: &dyn IndexKeyRef = &key;
                state
                    .in_flight
                    .get(key_ref)
                    .map(|flight| flight.done.clone())
            };
            match rx {
                Some(mut rx) => {
                    let _ = rx.wait_for(|done| *done).await;
                }
                None => break,
            }
        }
    }

    pub(super) async fn load_cached_global_tree(
        &self,
        tenant: &str,
        logical_index: &str,
    ) -> crate::Result<Option<Arc<crate::checkpoint::LoadedGlobalReadTree>>> {
        let now = tokio::time::Instant::now();
        let start_eviction_epoch = self.engine.current_tenant_eviction_epoch(tenant);
        let key_ref = (tenant, logical_index);
        let (hit, start_epoch, start_version, start_retire_seq) = {
            let guard = self
                .global_tree_cache
                .read()
                .expect("global tree cache lock");
            (
                guard.get(&key_ref, now, start_eviction_epoch),
                self.global_tree_epoch.load(Ordering::Acquire),
                guard.slot_version(&key_ref as &dyn GlobalTreeKeyRef),
                guard.current_shard_retire_seq(),
            )
        };
        if let Some((tree, should_soft_refresh)) = hit {
            if should_soft_refresh {
                self.maybe_spawn_global_tree_refresh(
                    tenant,
                    logical_index,
                    (
                        start_epoch,
                        start_eviction_epoch,
                        start_version,
                        start_retire_seq,
                    ),
                );
            }
            return Ok(tree);
        }
        enum MissPin {
            Hit(
                Option<Arc<crate::checkpoint::LoadedGlobalReadTree>>,
                bool,
                (u64, u64, u64, u64),
            ),
            Miss(u64, u64, u64, u64),
        }
        let pin = {
            let now = tokio::time::Instant::now();
            let mut guard = self
                .global_tree_cache
                .write()
                .expect("global tree cache lock");
            let epoch = self.global_tree_epoch.load(Ordering::Acquire);
            let retire_seq = guard.current_shard_retire_seq();
            if let Some((tree, should_soft_refresh)) =
                guard.get(&key_ref, now, start_eviction_epoch)
            {
                let version = guard.slot_version(&key_ref as &dyn GlobalTreeKeyRef);
                MissPin::Hit(
                    tree,
                    should_soft_refresh,
                    (epoch, start_eviction_epoch, version, retire_seq),
                )
            } else {
                let (load_id, version) =
                    guard.pin_load(GlobalTreeKey(tenant.to_owned(), logical_index.to_owned()));
                MissPin::Miss(epoch, version, retire_seq, load_id)
            }
        };
        let (start_epoch, start_version, start_retire_seq, load_id) = match pin {
            MissPin::Hit(tree, should_soft_refresh, epochs) => {
                if should_soft_refresh {
                    self.maybe_spawn_global_tree_refresh(tenant, logical_index, epochs);
                }
                return Ok(tree);
            }
            MissPin::Miss(epoch, version, retire_seq, load_id) => {
                (epoch, version, retire_seq, load_id)
            }
        };
        let _load_guard = OwnedGlobalTreeLoadGuard {
            cache: Arc::clone(&self.global_tree_cache),
            load_id,
        };
        let flight = acquire_flight_gate(
            &self.global_tree_inflight,
            &key_ref as &dyn GlobalTreeKeyRef,
            || GlobalTreeKey(tenant.to_owned(), logical_index.to_owned()),
        );
        let _flight_guard = flight.lock().await;
        let now = tokio::time::Instant::now();
        let recheck_eviction_epoch = self.engine.current_tenant_eviction_epoch(tenant);
        let (recheck, recheck_epoch, recheck_version, recheck_retire_seq) = {
            let guard = self
                .global_tree_cache
                .read()
                .expect("global tree cache lock");
            (
                guard.get(&key_ref, now, recheck_eviction_epoch),
                self.global_tree_epoch.load(Ordering::Acquire),
                guard.slot_version(&key_ref as &dyn GlobalTreeKeyRef),
                guard.current_shard_retire_seq(),
            )
        };
        if let Some((tree, should_soft_refresh)) = recheck {
            if should_soft_refresh {
                self.maybe_spawn_global_tree_refresh(
                    tenant,
                    logical_index,
                    (
                        recheck_epoch,
                        recheck_eviction_epoch,
                        recheck_version,
                        recheck_retire_seq,
                    ),
                );
            }
            return Ok(tree);
        }
        let loaded =
            crate::checkpoint::load_global_read_tree(self.engine.blobs(), tenant, logical_index)
                .await?
                .map(Arc::new);
        let retired_tree = {
            let mut guard = self
                .global_tree_cache
                .write()
                .expect("global tree cache lock");
            let retired_tree = loaded.as_ref().is_some_and(|tree| {
                guard.is_shard_set_retired_for_load(
                    load_id,
                    tenant,
                    logical_index,
                    &tree.manifest.shard_ids,
                    start_retire_seq,
                )
            });
            if !retired_tree
                && self.global_tree_epoch.load(Ordering::Acquire) == start_epoch
                && self.engine.current_tenant_eviction_epoch(tenant) == start_eviction_epoch
                && guard.slot_version(&key_ref as &dyn GlobalTreeKeyRef) == start_version
            {
                guard.insert(
                    GlobalTreeKey(tenant.to_owned(), logical_index.to_owned()),
                    loaded.clone(),
                    tokio::time::Instant::now(),
                    start_eviction_epoch,
                );
            }
            retired_tree
        };
        if retired_tree { Ok(None) } else { Ok(loaded) }
    }

    pub(super) async fn write_index(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
    ) -> ApiResult<IndexRecord> {
        self.catalog
            .get_index(tenant, bucket, name)
            .await
            .map_err(|error| {
                if matches!(error, CatalogError::Dependency(_)) {
                    self.engine
                        .metrics()
                        .observe_api_write_unavailable("catalog", None);
                }
                error.into()
            })
    }

    pub(super) async fn write(
        &self,
        principal: &Principal,
        id: &IndexId,
        request_id: &str,
        mutations: Vec<Mutation>,
        put_bytes: Option<usize>,
        fresh_server_id: bool,
    ) -> ApiResult<()> {
        self.write_raw(
            principal,
            id,
            request_id,
            mutations,
            put_bytes,
            fresh_server_id,
            None,
            None,
        )
        .await
        .map_err(|err| err.failure)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) async fn write_fenced_engine(
        &self,
        principal: &Principal,
        id: &IndexId,
        request_id: &str,
        mutations: Vec<Mutation>,
        put_bytes: Option<usize>,
        fresh_server_id: bool,
        min_fence_epoch: Option<u64>,
        rebalance_guard: Option<Arc<HeldRebalanceFenceGuard>>,
    ) -> crate::Result<()> {
        self.write_fenced_engine_with_freshness_guard(
            principal,
            id,
            request_id,
            mutations,
            put_bytes,
            fresh_server_id,
            min_fence_epoch,
            rebalance_guard,
            None,
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) async fn write_fenced_engine_with_freshness_guard(
        &self,
        principal: &Principal,
        id: &IndexId,
        request_id: &str,
        mutations: Vec<Mutation>,
        put_bytes: Option<usize>,
        fresh_server_id: bool,
        min_fence_epoch: Option<u64>,
        rebalance_guard: Option<Arc<HeldRebalanceFenceGuard>>,
        freshness_guard: Option<Arc<tokio::sync::OwnedRwLockReadGuard<()>>>,
        freshness_fence: Option<group_commit::FreshnessWriteFence>,
    ) -> crate::Result<()> {
        self.write_raw_with_freshness_guard(
            principal,
            id,
            request_id,
            mutations,
            put_bytes,
            fresh_server_id,
            min_fence_epoch,
            rebalance_guard,
            freshness_guard,
            freshness_fence,
        )
        .await
        .map_err(group_commit::WriteError::into_engine_error)
    }

    #[allow(clippy::too_many_arguments)]
    async fn write_raw(
        &self,
        principal: &Principal,
        id: &IndexId,
        request_id: &str,
        mutations: Vec<Mutation>,
        put_bytes: Option<usize>,
        fresh_server_id: bool,
        min_fence_epoch: Option<u64>,
        rebalance_guard: Option<Arc<HeldRebalanceFenceGuard>>,
    ) -> std::result::Result<(), group_commit::WriteError> {
        self.write_raw_with_freshness_guard(
            principal,
            id,
            request_id,
            mutations,
            put_bytes,
            fresh_server_id,
            min_fence_epoch,
            rebalance_guard,
            None,
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn write_raw_with_freshness_guard(
        &self,
        principal: &Principal,
        id: &IndexId,
        request_id: &str,
        mutations: Vec<Mutation>,
        put_bytes: Option<usize>,
        fresh_server_id: bool,
        min_fence_epoch: Option<u64>,
        rebalance_guard: Option<Arc<HeldRebalanceFenceGuard>>,
        freshness_guard: Option<Arc<tokio::sync::OwnedRwLockReadGuard<()>>>,
        freshness_fence: Option<group_commit::FreshnessWriteFence>,
    ) -> std::result::Result<(), group_commit::WriteError> {
        let predecessor =
            self.writer_predecessor(id)
                .map_err(|failure| group_commit::WriteError {
                    failure,
                    error: Arc::new(Error::Dependency("writer routing unavailable".into())),
                })?;
        let lane = self.writes.lane(id);
        let arrived = std::time::Instant::now();
        if let Some(queue) = &self.group_queue {
            return queue
                .submit(
                    self,
                    lane,
                    principal,
                    id,
                    group_commit::Write {
                        _rebalance_guard: rebalance_guard,
                        _freshness_guard: freshness_guard,
                        freshness_fence,
                        min_fence_epoch,
                        _route_permit: writer_routes::WRITE_TARGET
                            .try_with(|(_, _, permit)| permit.clone())
                            .ok(),
                        predecessor,
                        id: request_id.into(),
                        mutations,
                        arrived,
                        put_bytes,
                        fresh_server_id,
                    },
                )
                .await;
        }
        let _admission = lane
            .enter()
            .await
            .map_err(|reason| group_commit::WriteError::from_rejection(&self.engine, reason))?;
        group_commit::FOREGROUND_WRITE
            .scope(self.metrics(), async {
                let _guard = rebalance_guard;
                let _freshness = freshness_guard;
                if put_bytes.is_some() {
                    self.metrics().observe_commit_wait(arrived.elapsed());
                    self.metrics().observe_put_group(1);
                }
                Box::pin(self.commit_mutations(
                    principal,
                    id,
                    predecessor.as_ref(),
                    min_fence_epoch,
                    freshness_fence.as_ref(),
                    request_id,
                    mutations,
                    fresh_server_id,
                ))
                .await
            })
            .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn commit_mutations(
        &self,
        principal: &Principal,
        id: &IndexId,
        predecessor: Option<&WriterToken>,
        min_fence_epoch: Option<u64>,
        freshness_fence: Option<&group_commit::FreshnessWriteFence>,
        request_id: &str,
        mutations: Vec<Mutation>,
        fresh_server_id: bool,
    ) -> std::result::Result<(), group_commit::WriteError> {
        group_commit::commit_mutations_fresh(
            &self.engine,
            &self.config.writer_owner,
            predecessor,
            min_fence_epoch,
            freshness_fence,
            principal,
            id,
            request_id,
            mutations,
            fresh_server_id,
        )
        .await
        .0
    }
}
pub(super) fn validate_idempotency_token(token: &str) -> ApiResult<()> {
    if token.is_empty()
        || token.len() > 128
        || !token.bytes().all(|b| b.is_ascii() && !b.is_ascii_control())
    {
        return Err(invalid(
            "Idempotency token must be 1..=128 printable ASCII bytes",
        ));
    }
    Ok(())
}
pub(super) fn resolve_caller_token<'a>(
    header_token: Option<&'a str>,
    input: &'a Value,
) -> ApiResult<Option<&'a str>> {
    let body_token = input
        .get("clientToken")
        .map(|value| {
            value
                .as_str()
                .ok_or_else(|| invalid("Invalid string field"))
        })
        .transpose()?;
    if let Some(token) = body_token {
        validate_idempotency_token(token)?;
    }
    match (header_token, body_token) {
        (Some(header), Some(body)) if header != body => Err(invalid(
            "Conflicting idempotency key header and clientToken",
        )),
        (Some(token), _) | (_, Some(token)) => Ok(Some(token)),
        (None, None) => Ok(None),
    }
}

pub(super) fn write_request_identity(
    id: &IndexId,
    operation: &str,
    caller_token: Option<&str>,
    server_request_id: &str,
) -> (String, bool) {
    match caller_token {
        Some(token) => (idempotency_write_id(id, operation, token), false),
        None => (server_request_id.to_owned(), true),
    }
}
fn idempotency_write_id(id: &IndexId, operation: &str, token: &str) -> String {
    let mut hash = Sha256::new();
    hash.update(b"s3search/idempotency-write-id/v1");
    for part in [id.tenant.as_str(), id.index.as_str(), operation, token] {
        hash.update((part.len() as u64).to_le_bytes());
        hash.update(part.as_bytes());
    }
    let digest = hash.finalize();
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&digest[..16]);
    // RFC 4122/9562 version 5 + variant bits; always passes validate_write_id.
    bytes[6] = (bytes[6] & 0x0f) | 0x50;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    let write_id = uuid::Uuid::from_bytes(bytes).to_string();
    debug_assert!(s3v_format::layout::validate_write_id(&write_id).is_ok());
    write_id
}
impl Api {
    fn page_token_mac(&self, encoded: &str) -> HmacSha256 {
        let mut mac = HmacSha256::new_from_slice(&self.page_token_key[..])
            .expect("HMAC accepts any key length");
        mac.update(b"s3search/list-vectors-token/v1\0");
        mac.update(encoded.as_bytes());
        mac
    }

    pub(super) fn encode_page_token(&self, payload: &PageTokenPayload) -> ApiResult<String> {
        let json = serde_json::to_vec(payload).map_err(|_| unavailable())?;
        let compressed = zstd::bulk::compress(&json, 3).map_err(|_| unavailable())?;
        let encoded = URL_SAFE_NO_PAD.encode(&compressed);
        let signature = self.page_token_mac(&encoded).finalize().into_bytes();
        let sig_hex: String = signature.iter().map(|b| format!("{b:02x}")).collect();
        let token = format!("v1.{encoded}.{sig_hex}");
        if token.len() > MAX_PAGE_TOKEN_BYTES {
            return Err(unavailable());
        }
        Ok(token)
    }

    pub(super) fn decode_page_token(&self, token: &str) -> ApiResult<PageTokenPayload> {
        let rest = token
            .strip_prefix("v1.")
            .ok_or_else(|| invalid("Invalid pagination token"))?;
        let (encoded, signature) = rest
            .split_once('.')
            .ok_or_else(|| invalid("Invalid pagination token"))?;
        if encoded.is_empty()
            || signature.len() != 64
            || !signature
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            return Err(invalid("Invalid pagination token"));
        }
        let bytes = (0..32)
            .map(|i| {
                u8::from_str_radix(&signature[i * 2..i * 2 + 2], 16)
                    .map_err(|_| invalid("Invalid token signature"))
            })
            .collect::<ApiResult<Vec<_>>>()?;
        self.page_token_mac(encoded)
            .verify_slice(&bytes)
            .map_err(|_| invalid("Pagination token signature mismatch"))?;
        let compressed = URL_SAFE_NO_PAD
            .decode(encoded)
            .map_err(|_| invalid("Invalid pagination token"))?;
        let json = zstd::bulk::decompress(&compressed, MAX_PAGE_TOKEN_UNCOMPRESSED_BYTES)
            .map_err(|_| invalid("Invalid pagination token"))?;
        let payload: PageTokenPayload =
            serde_json::from_slice(&json).map_err(|_| invalid("Invalid pagination token"))?;
        if payload.v != 1 {
            return Err(invalid("Invalid pagination token"));
        }
        Ok(payload)
    }
}

// Serde's built-in recursion limit bounds nesting; reject duplicate JSON members
// before converting into Value, including duplicates inside metadata/filter objects.
pub(super) struct StrictValue(pub(super) Value);
impl<'de> Deserialize<'de> for StrictValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        deserializer.deserialize_any(StrictVisitor)
    }
}
struct StrictVisitor;
impl<'de> Visitor<'de> for StrictVisitor {
    type Value = StrictValue;
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("bounded JSON value with unique object members")
    }
    fn visit_bool<E: de::Error>(self, v: bool) -> std::result::Result<Self::Value, E> {
        Ok(StrictValue(json!(v)))
    }
    fn visit_i64<E: de::Error>(self, v: i64) -> std::result::Result<Self::Value, E> {
        Ok(StrictValue(json!(v)))
    }
    fn visit_u64<E: de::Error>(self, v: u64) -> std::result::Result<Self::Value, E> {
        Ok(StrictValue(json!(v)))
    }
    fn visit_f64<E: de::Error>(self, v: f64) -> std::result::Result<Self::Value, E> {
        serde_json::Number::from_f64(v)
            .map(|n| StrictValue(Value::Number(n)))
            .ok_or_else(|| E::custom("nonfinite number"))
    }
    fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<Self::Value, E> {
        Ok(StrictValue(Value::String(v.into())))
    }
    fn visit_string<E: de::Error>(self, v: String) -> std::result::Result<Self::Value, E> {
        Ok(StrictValue(Value::String(v)))
    }
    fn visit_none<E: de::Error>(self) -> std::result::Result<Self::Value, E> {
        Ok(StrictValue(Value::Null))
    }
    fn visit_unit<E: de::Error>(self) -> std::result::Result<Self::Value, E> {
        Ok(StrictValue(Value::Null))
    }
    fn visit_seq<A: SeqAccess<'de>>(
        self,
        mut seq: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut values = Vec::new();
        while let Some(StrictValue(value)) = seq.next_element()? {
            values.push(value);
        }
        Ok(StrictValue(Value::Array(values)))
    }
    fn visit_map<A: MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut values = Map::new();
        while let Some(key) = map.next_key::<String>()? {
            if values.contains_key(&key) {
                return Err(de::Error::custom("duplicate JSON member"));
            }
            let StrictValue(value) = map.next_value()?;
            values.insert(key, value);
        }
        Ok(StrictValue(Value::Object(values)))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AdmissionWorkloadClass {
    PointRead,
    VectorQuery,
    FilteredOrHybridQuery,
    BatchQuery(usize),
    Mutation { batch_len: usize },
    Admin,
}

impl AdmissionWorkloadClass {
    pub(super) fn label(self) -> &'static str {
        match self {
            Self::PointRead => "point_read",
            Self::VectorQuery => "vector_query",
            Self::FilteredOrHybridQuery => "filtered_or_hybrid_query",
            Self::BatchQuery(_) => "batch_query",
            Self::Mutation { .. } => "mutation",
            Self::Admin => "admin",
        }
    }

    pub(super) fn units(self) -> u64 {
        match self {
            Self::PointRead | Self::VectorQuery | Self::Admin => 1,
            Self::FilteredOrHybridQuery => 4,
            Self::BatchQuery(len) => u64::try_from(len).unwrap_or(16).clamp(1, 16),
            Self::Mutation { batch_len } => u64::try_from(batch_len.max(1).div_ceil(16))
                .unwrap_or(16)
                .clamp(1, 16),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum QueryModePeek {
    LexicalOrHybrid,
    Other,
}

impl<'de> Deserialize<'de> for QueryModePeek {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct QueryModePeekVisitor;

        impl Visitor<'_> for QueryModePeekVisitor {
            type Value = QueryModePeek;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a query mode string")
            }

            fn visit_str<E: de::Error>(self, value: &str) -> std::result::Result<Self::Value, E> {
                Ok(match value {
                    "lexical" | "hybrid" => QueryModePeek::LexicalOrHybrid,
                    _ => QueryModePeek::Other,
                })
            }
        }

        deserializer.deserialize_str(QueryModePeekVisitor)
    }
}

pub(super) fn deserialize_seq_len<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<usize, D::Error> {
    struct SeqLenVisitor;

    impl<'de> Visitor<'de> for SeqLenVisitor {
        type Value = usize;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a sequence")
        }

        fn visit_seq<A: SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> std::result::Result<Self::Value, A::Error> {
            let mut count = 0usize;
            while let Some(de::IgnoredAny) = seq.next_element()? {
                count = count.saturating_add(1);
            }
            Ok(count)
        }
    }

    deserializer.deserialize_seq(SeqLenVisitor)
}

pub(super) fn deserialize_seq_non_empty<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<bool, D::Error> {
    struct SeqNonEmptyVisitor;

    impl<'de> Visitor<'de> for SeqNonEmptyVisitor {
        type Value = bool;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a sequence")
        }

        fn visit_seq<A: SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> std::result::Result<Self::Value, A::Error> {
            let mut non_empty = false;
            while let Some(de::IgnoredAny) = seq.next_element()? {
                non_empty = true;
            }
            Ok(non_empty)
        }
    }

    deserializer.deserialize_seq(SeqNonEmptyVisitor)
}

tokio::task_local! {
    pub(in crate::api) static ACTIVE_WORK_ACCOUNTING: crate::admission::WorkAccountingHandle;
}

#[cfg(test)]
tokio::task_local! {
    static ACTUAL_S3V_WORK_UNITS_TEST_CALLS: std::sync::Arc<std::sync::atomic::AtomicU64>;
}

pub(super) fn charge_active_request_work(units: u64) {
    let _ = ACTIVE_WORK_ACCOUNTING.try_with(|handle| handle.charge_extra(units));
}

pub(in crate::api) struct AdmissionReconcileGuard {
    permit: crate::admission::AdmissionPermit,
    metrics: Arc<crate::metrics::Metrics>,
    reconciled: bool,
}

impl AdmissionReconcileGuard {
    pub(in crate::api) fn new(
        permit: crate::admission::AdmissionPermit,
        metrics: Arc<crate::metrics::Metrics>,
    ) -> Self {
        Self {
            permit,
            metrics,
            reconciled: false,
        }
    }

    pub(in crate::api) fn estimated_units(&self) -> u64 {
        self.permit.estimated_units()
    }

    pub(in crate::api) fn work_handle(&self) -> crate::admission::WorkAccountingHandle {
        self.permit.work_handle()
    }

    pub(in crate::api) fn used_borrowed_slot(&self) -> bool {
        self.permit.used_borrowed_slot()
    }

    pub(in crate::api) fn finish(mut self, actual_units: u64) {
        let summary = self.permit.reconcile_actual(actual_units);
        self.metrics.observe_admission_reconcile(&summary);
        self.reconciled = true;
    }
}

impl Drop for AdmissionReconcileGuard {
    fn drop(&mut self) {
        if !self.reconciled {
            let uncompensated_units = self.permit.cancel_unreconciled();
            self.metrics.observe_admission_cancelled_unreconciled(
                self.permit.estimated_units(),
                uncompensated_units,
            );
        }
    }
}

#[derive(serde::Deserialize)]
struct S3vQueryWorkloadPeek {
    #[serde(default)]
    filter: Option<serde::de::IgnoredAny>,
}

#[derive(serde::Deserialize)]
struct S3vQueryEstimatePeek {
    #[serde(default)]
    filter: Option<serde::de::IgnoredAny>,
    #[serde(default, rename = "topK")]
    top_k: Option<usize>,
    #[serde(default, rename = "returnMetadata")]
    return_metadata: bool,
}

#[derive(serde::Deserialize)]
struct S3vPutWorkloadPeek {
    #[serde(default, deserialize_with = "deserialize_seq_len")]
    vectors: usize,
}

#[derive(serde::Deserialize)]
struct S3vDeleteWorkloadPeek {
    #[serde(default, deserialize_with = "deserialize_seq_len")]
    keys: usize,
}

fn estimate_s3v_work_units(operation: &str, body: &[u8], workload: AdmissionWorkloadClass) -> u64 {
    let op = operation.strip_prefix('/').unwrap_or(operation);
    match op {
        "QueryVectors" => {
            if let Ok(peek) = serde_json::from_slice::<S3vQueryEstimatePeek>(body) {
                let base = if peek.filter.is_some() { 4u64 } else { 1u64 };
                let top_k_extra = peek.top_k.unwrap_or(10).saturating_sub(10).div_ceil(25) as u64;
                let meta_extra = u64::from(peek.return_metadata);
                (base + top_k_extra + meta_extra).clamp(1, 16)
            } else {
                workload.units()
            }
        }
        "GetVectors" => {
            let batch_len =
                serde_json::from_slice::<S3vDeleteWorkloadPeek>(body).map_or(1, |peek| peek.keys);
            u64::try_from(batch_len.max(1).div_ceil(16))
                .unwrap_or(16)
                .clamp(1, 16)
        }
        _ => workload.units(),
    }
}

fn actual_s3v_work_units(
    operation: &str,
    status: u16,
    response_body: Option<&Value>,
    estimated_units: u64,
    request_body: &[u8],
) -> u64 {
    #[cfg(test)]
    {
        let _ = ACTUAL_S3V_WORK_UNITS_TEST_CALLS
            .try_with(|calls| calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
    }
    if (400..500).contains(&status) {
        return 1;
    }
    if status >= 500 {
        return estimated_units.max(1);
    }
    let op = operation.strip_prefix('/').unwrap_or(operation);
    match op {
        "QueryVectors" => {
            let hits_len = response_body
                .and_then(|v| v.get("vectors"))
                .and_then(Value::as_array)
                .map_or(0usize, Vec::len);
            if hits_len == 0 {
                return 1;
            }
            let peek = serde_json::from_slice::<S3vQueryEstimatePeek>(request_body).ok();
            let filtered = peek.as_ref().is_some_and(|p| p.filter.is_some());
            let meta = peek.as_ref().is_some_and(|p| p.return_metadata);
            let base = if filtered { 4u64 } else { 1u64 };
            let hit_cost = hits_len.saturating_sub(10).div_ceil(25) as u64;
            let meta_cost = u64::from(meta && hits_len > 0);
            (base + hit_cost + meta_cost).clamp(1, 16)
        }
        "GetVectors" | "ListVectors" => {
            let hits_len = response_body
                .and_then(|v| v.get("vectors"))
                .and_then(Value::as_array)
                .map_or(0usize, Vec::len);
            u64::try_from(hits_len.max(1).div_ceil(16))
                .unwrap_or(16)
                .clamp(1, 16)
        }
        "PutVectors" | "DeleteVectors" => estimated_units.max(1),
        _ => 1,
    }
}

fn classify_s3v_operation(
    operation: &str,
    body: &[u8],
) -> (crate::policy::BudgetClass, AdmissionWorkloadClass) {
    let op = operation.strip_prefix('/').unwrap_or(operation);
    let class = operation_budget(op);
    let workload = match op {
        "GetVectors"
        | "GetVectorBucket"
        | "GetIndex"
        | "ListVectorBuckets"
        | "ListIndexes"
        | "GetVectorBucketPolicy"
        | "ListTagsForResource" => AdmissionWorkloadClass::PointRead,
        "ListVectors" => AdmissionWorkloadClass::VectorQuery,
        "QueryVectors" => {
            if serde_json::from_slice::<S3vQueryWorkloadPeek>(body)
                .ok()
                .is_some_and(|peek| peek.filter.is_some())
            {
                AdmissionWorkloadClass::FilteredOrHybridQuery
            } else {
                AdmissionWorkloadClass::VectorQuery
            }
        }
        "PutVectors" => {
            let batch_len =
                serde_json::from_slice::<S3vPutWorkloadPeek>(body).map_or(1, |peek| peek.vectors);
            AdmissionWorkloadClass::Mutation { batch_len }
        }
        "DeleteVectors" => {
            let batch_len =
                serde_json::from_slice::<S3vDeleteWorkloadPeek>(body).map_or(1, |peek| peek.keys);
            AdmissionWorkloadClass::Mutation { batch_len }
        }
        _ => AdmissionWorkloadClass::Admin,
    };
    (class, workload)
}

fn operation_budget(operation: &str) -> crate::policy::BudgetClass {
    use crate::policy::BudgetClass as B;
    match operation.strip_prefix('/').unwrap_or(operation) {
        "GetVectors"
        | "QueryVectors"
        | "ListVectors"
        | "GetVectorBucket"
        | "GetIndex"
        | "ListVectorBuckets"
        | "ListIndexes"
        | "GetVectorBucketPolicy"
        | "ListTagsForResource" => B::Query,
        "PutVectors" => B::Write,
        "DeleteVectors"
        | "DeleteIndex"
        | "DeleteVectorBucket"
        | "DeleteVectorBucketPolicy"
        | "UntagResource" => B::Maintenance,
        _ => B::Admin,
    }
}
pub(super) fn admission_response(
    error: crate::admission::AdmissionError,
    request_id: String,
) -> ApiResponse {
    use crate::admission::AdmissionError as A;
    let (status, code, message, retry) = match error {
        A::RateLimited { retry_after_ms } => (
            429,
            "TooManyRequestsException",
            "Local rate budget exhausted",
            Some(retry_after_ms),
        ),
        A::BudgetExhausted => (
            429,
            "TooManyRequestsException",
            "Finite allocation exhausted",
            Some(1000),
        ),
        A::TenantConcurrency => (
            429,
            "TooManyRequestsException",
            "Tenant concurrency exhausted",
            Some(100),
        ),
        A::CredentialConcurrency => (
            429,
            "TooManyRequestsException",
            "Credential concurrency exhausted",
            Some(100),
        ),
        A::Blocked => (
            403,
            "AccessDeniedException",
            "Tenant policy blocks this operation",
            None,
        ),
        A::CredentialRevoked => (403, "AccessDeniedException", "Credential revoked", None),
        A::WeightExceedsLimit => (
            400,
            "ValidationException",
            "Request weight exceeds configured tenant policy limit",
            None,
        ),
        A::InvalidInput => (400, "ValidationException", "Invalid admission input", None),
        A::LeaseExpired => (
            503,
            "ServiceUnavailableException",
            "Policy allocation expired",
            Some(1000),
        ),
        A::UnknownTenant | A::PolicyUnavailable => (
            503,
            "ServiceUnavailableException",
            "Policy allocation unavailable",
            Some(1000),
        ),
        _ => (
            503,
            "ServiceUnavailableException",
            "Policy allocation cannot be verified",
            Some(1000),
        ),
    };
    ApiResponse {
        status,
        error_code: Some(code),
        body: json!({"message":message}),
        resource_id: None,
        retry_after_ms: retry,
        request_id,
    }
}

#[cfg(test)]
mod query_capacity_tests {
    use super::*;

    #[test]
    fn centroid_page_scratch_capacity_is_too_many_requests() {
        let failure = Failure::from(Error::Capacity(
            "query failed: centroid page scratch".into(),
        ));
        assert_eq!(failure.status, 429);
        assert_eq!(failure.code, "TooManyRequestsException");
        assert_eq!(failure.message, "Local capacity exhausted");

        let dep_failure = Failure::from(Error::Dependency("storage unavailable".into()));
        assert_eq!(dep_failure.status, 503);
        assert_eq!(dep_failure.code, "ServiceUnavailableException");
    }

    #[test]
    fn catalog_local_capacity_is_429_dependency_is_503_and_quota_is_400() {
        let local_capacity = Failure::from(CatalogError::Dependency(Box::new(
            s3v_objstore::Error::Capacity("decryption operations".into()),
        )));
        assert_eq!(local_capacity.status, 429);
        assert_eq!(local_capacity.code, "TooManyRequestsException");

        let dependency = Failure::from(CatalogError::Dependency(Box::new(
            s3v_objstore::Error::Dependency("s3 unavailable".into()),
        )));
        assert_eq!(dependency.status, 503);
        assert_eq!(dependency.code, "ServiceUnavailableException");

        let capacity = Failure::from(CatalogError::Capacity);
        assert_eq!(capacity.status, 400);
        assert_eq!(capacity.code, "ServiceQuotaExceededException");
    }

    #[test]
    fn caller_token_disables_fresh_server_id_while_server_uuid_enables_it() {
        let id = IndexId {
            tenant: "tenant".into(),
            index: "idx".into(),
        };
        let server_id = uuid::Uuid::new_v4().to_string();
        let (put_fresh_id, put_fresh) = write_request_identity(&id, "PutVectors", None, &server_id);
        assert_eq!(put_fresh_id, server_id);
        assert!(put_fresh);

        let (del_fresh_id, del_fresh) =
            write_request_identity(&id, "DeleteVectors", None, &server_id);
        assert_eq!(del_fresh_id, server_id);
        assert!(del_fresh);

        let (put_tok_id, put_tok_fresh) =
            write_request_identity(&id, "PutVectors", Some("client-req-1"), &server_id);
        assert_eq!(
            put_tok_id,
            idempotency_write_id(&id, "PutVectors", "client-req-1")
        );
        assert!(!put_tok_fresh);

        let (del_tok_id, del_tok_fresh) =
            write_request_identity(&id, "DeleteVectors", Some("client-req-2"), &server_id);
        assert_eq!(
            del_tok_id,
            idempotency_write_id(&id, "DeleteVectors", "client-req-2")
        );
        assert!(!del_tok_fresh);
    }

    #[tokio::test]
    async fn global_tree_cache_singleflight_coalesces_concurrent_loads_and_respects_ttl() {
        use object_store::{ObjectStore, path::Path};
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Debug)]
        struct CountingObjectStore {
            inner: Arc<object_store::memory::InMemory>,
            head_gets: AtomicUsize,
        }

        impl fmt::Display for CountingObjectStore {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("CountingObjectStore")
            }
        }

        #[async_trait::async_trait]
        impl ObjectStore for CountingObjectStore {
            async fn put_opts(
                &self,
                location: &Path,
                payload: object_store::PutPayload,
                opts: object_store::PutOptions,
            ) -> object_store::Result<object_store::PutResult> {
                self.inner.put_opts(location, payload, opts).await
            }

            async fn put_multipart_opts(
                &self,
                location: &Path,
                opts: object_store::PutMultipartOptions,
            ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
                self.inner.put_multipart_opts(location, opts).await
            }

            async fn get_opts(
                &self,
                location: &Path,
                options: object_store::GetOptions,
            ) -> object_store::Result<object_store::GetResult> {
                if location.as_ref().ends_with("/head") {
                    self.head_gets.fetch_add(1, Ordering::SeqCst);
                    tokio::task::yield_now().await;
                }
                self.inner.get_opts(location, options).await
            }

            fn delete_stream(
                &self,
                locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
            ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
                self.inner.delete_stream(locations)
            }

            fn list(
                &self,
                prefix: Option<&Path>,
            ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
            {
                self.inner.list(prefix)
            }

            async fn list_with_delimiter(
                &self,
                prefix: Option<&Path>,
            ) -> object_store::Result<object_store::ListResult> {
                self.inner.list_with_delimiter(prefix).await
            }

            async fn copy_opts(
                &self,
                from: &Path,
                to: &Path,
                options: object_store::CopyOptions,
            ) -> object_store::Result<()> {
                self.inner.copy_opts(from, to, options).await
            }
        }

        let backing = Arc::new(CountingObjectStore {
            inner: Arc::new(object_store::memory::InMemory::new()),
            head_gets: AtomicUsize::new(0),
        });
        let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
        let catalog = Arc::new(crate::catalog::MemoryCatalog::new(metadata.clone()));
        let blobs = Arc::new(crate::storage::ObjectStoreBlob::new(backing.clone()));
        let engine = Arc::new(Engine::new(metadata, blobs));
        let api = Arc::new(
            Api::new(
                engine,
                catalog,
                ApiConfig {
                    region: "us-west-2".into(),
                    account_id: "123456789012".into(),
                    writer_owner: "singleflight-test".into(),
                },
            )
            .unwrap(),
        );

        let futs = (0..16).map(|_| api.load_cached_global_tree("tenant-sf", "idx-sf"));
        let results = futures::future::try_join_all(futs).await.unwrap();
        assert!(results.iter().all(Option::is_none));
        assert_eq!(
            backing.head_gets.load(Ordering::SeqCst),
            1,
            "16 concurrent cold global-tree loads must coalesce into 1 backend GET"
        );

        // Instant invalidation clears the cached negative entry and triggers 1 fresh load.
        api.invalidate_cached_global_tree("tenant-sf", "idx-sf");
        assert!(
            api.load_cached_global_tree("tenant-sf", "idx-sf")
                .await
                .unwrap()
                .is_none()
        );
        assert_eq!(backing.head_gets.load(Ordering::SeqCst), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn index_record_cache_expires_after_ttl() {
        let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
        let catalog = Arc::new(crate::catalog::MemoryCatalog::new(metadata.clone()));
        let blobs = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let engine = Arc::new(Engine::new(metadata, blobs));
        let api = Arc::new(
            Api::new(
                engine,
                catalog.clone(),
                ApiConfig {
                    region: "us-west-2".into(),
                    account_id: "123456789012".into(),
                    writer_owner: "ttl-test".into(),
                },
            )
            .unwrap(),
        );
        catalog
            .create_bucket("tenant-ttl", "bucket-a")
            .await
            .unwrap();
        let schema = crate::model::IndexSchema {
            version: crate::model::FORMAT_VERSION,
            dimension: 2,
            metric: crate::model::Metric::Cosine,
        };
        catalog
            .create_index("tenant-ttl", "bucket-a", "default", &schema)
            .await
            .unwrap();

        let (_, hit1) = api
            .lookup_read_index_with_hit("tenant-ttl", "bucket-a", "default")
            .await
            .unwrap();
        assert!(!hit1);
        let (_, hit2) = api
            .lookup_read_index_with_hit("tenant-ttl", "bucket-a", "default")
            .await
            .unwrap();
        assert!(hit2);

        tokio::time::advance(INDEX_RECORD_CACHE_TTL + Duration::from_secs(1)).await;
        let (_, hit3) = api
            .lookup_read_index_with_hit("tenant-ttl", "bucket-a", "default")
            .await
            .unwrap();
        assert!(
            !hit3,
            "cached IndexRecord must expire after INDEX_RECORD_CACHE_TTL"
        );
    }

    pub(super) type CatalogGate = (
        tokio::sync::oneshot::Sender<()>,
        tokio::sync::oneshot::Receiver<()>,
    );

    pub(super) struct GatedCountingCatalog {
        pub(super) inner: crate::catalog::MemoryCatalog,
        pub(super) get_calls: std::sync::atomic::AtomicUsize,
        pub(super) pending_gate: std::sync::Mutex<Option<CatalogGate>>,
        pub(super) next_get_error: std::sync::Mutex<Option<CatalogError>>,
    }

    #[async_trait::async_trait]
    impl Catalog for GatedCountingCatalog {
        async fn create_bucket(
            &self,
            tenant: &str,
            name: &str,
        ) -> crate::catalog::CatalogResult<crate::catalog::BucketRecord> {
            self.inner.create_bucket(tenant, name).await
        }

        async fn get_bucket(
            &self,
            tenant: &str,
            name: &str,
        ) -> crate::catalog::CatalogResult<crate::catalog::BucketRecord> {
            self.inner.get_bucket(tenant, name).await
        }

        async fn list_buckets(
            &self,
            tenant: &str,
            request: crate::catalog::ListRequest<'_>,
        ) -> crate::catalog::CatalogResult<crate::catalog::Page<crate::catalog::BucketRecord>>
        {
            self.inner.list_buckets(tenant, request).await
        }

        async fn create_index(
            &self,
            tenant: &str,
            bucket: &str,
            name: &str,
            schema: &crate::model::IndexSchema,
        ) -> crate::catalog::CatalogResult<IndexRecord> {
            self.inner.create_index(tenant, bucket, name, schema).await
        }

        async fn get_index(
            &self,
            tenant: &str,
            bucket: &str,
            name: &str,
        ) -> crate::catalog::CatalogResult<IndexRecord> {
            self.get_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let gate = self.pending_gate.lock().unwrap().take();
            if let Some((entered_tx, release_rx)) = gate {
                let _ = entered_tx.send(());
                let _ = release_rx.await;
            } else {
                tokio::task::yield_now().await;
            }
            if let Some(err) = self.next_get_error.lock().unwrap().take() {
                return Err(err);
            }
            self.inner.get_index(tenant, bucket, name).await
        }

        async fn list_indexes(
            &self,
            tenant: &str,
            bucket: &str,
            request: crate::catalog::ListRequest<'_>,
        ) -> crate::catalog::CatalogResult<crate::catalog::Page<IndexRecord>> {
            self.inner.list_indexes(tenant, bucket, request).await
        }
    }

    #[tokio::test(start_paused = true)]
    async fn index_record_cache_shares_arc_coalesces_misses_and_soft_refreshes_with_epoch_fencing()
    {
        use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
        use tokio::sync::oneshot;

        let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
        let inner = crate::catalog::MemoryCatalog::new(metadata.clone());
        let catalog = Arc::new(super::query_capacity_tests::GatedCountingCatalog {
            inner,
            get_calls: AtomicUsize::new(0),
            pending_gate: std::sync::Mutex::new(None),
            next_get_error: std::sync::Mutex::new(None),
        });
        let blobs = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let engine = Arc::new(Engine::new(metadata, blobs));
        let api = Arc::new(
            Api::new(
                engine,
                catalog.clone(),
                ApiConfig {
                    region: "us-west-2".into(),
                    account_id: "123456789012".into(),
                    writer_owner: "index-swr-test".into(),
                },
            )
            .unwrap(),
        );
        catalog
            .create_bucket("tenant-swr", "bucket-a")
            .await
            .unwrap();
        let schema = crate::model::IndexSchema {
            version: crate::model::FORMAT_VERSION,
            dimension: 2,
            metric: crate::model::Metric::Cosine,
        };
        catalog
            .create_index("tenant-swr", "bucket-a", "idx-1", &schema)
            .await
            .unwrap();

        // 16 concurrent cold lookups coalesce to 1 catalog GET and share one Arc.
        let futs =
            (0..16).map(|_| api.lookup_read_index_with_hit("tenant-swr", "bucket-a", "idx-1"));
        let results = futures::future::try_join_all(futs).await.unwrap();
        assert_eq!(catalog.get_calls.load(AtomicOrdering::SeqCst), 1);
        assert_eq!(results.iter().filter(|(_, hit)| !*hit).count(), 1);
        let first_arc = results[0].0.clone();
        assert!(results.iter().all(|(rec, _)| Arc::ptr_eq(rec, &first_arc)));

        // Direct hit shares the exact same Arc without hitting the catalog.
        let (hit_arc, hit) = api
            .lookup_read_index_with_hit("tenant-swr", "bucket-a", "idx-1")
            .await
            .unwrap();
        assert!(hit);
        assert!(Arc::ptr_eq(&hit_arc, &first_arc));
        assert_eq!(catalog.get_calls.load(AtomicOrdering::SeqCst), 1);

        // Past TTL / 2, hit serves stale Arc immediately and spawns 1 background SWR refresh.
        tokio::time::advance(INDEX_RECORD_CACHE_TTL / 2 + Duration::from_secs(1)).await;
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        *catalog.pending_gate.lock().unwrap() = Some((entered_tx, release_rx));
        let (swr_arc, swr_hit) = api
            .lookup_read_index_with_hit("tenant-swr", "bucket-a", "idx-1")
            .await
            .unwrap();
        assert!(swr_hit);
        assert!(Arc::ptr_eq(&swr_arc, &first_arc));
        entered_rx.await.unwrap();
        let _ = release_tx.send(());
        while !api.index_cache_bg_inflight.lock().unwrap().is_empty() {
            tokio::task::yield_now().await;
        }
        assert_eq!(catalog.get_calls.load(AtomicOrdering::SeqCst), 2);

        let (refreshed_arc, refreshed_hit) = api
            .lookup_read_index_with_hit("tenant-swr", "bucket-a", "idx-1")
            .await
            .unwrap();
        assert!(refreshed_hit);
        assert!(!Arc::ptr_eq(&refreshed_arc, &swr_arc));
        assert_eq!(catalog.get_calls.load(AtomicOrdering::SeqCst), 2);

        // Invalidation while background SWR is in-flight fences out the stale write.
        tokio::time::advance(INDEX_RECORD_CACHE_TTL / 2 + Duration::from_secs(1)).await;
        let (entered_tx2, entered_rx2) = oneshot::channel();
        let (release_tx2, release_rx2) = oneshot::channel();
        *catalog.pending_gate.lock().unwrap() = Some((entered_tx2, release_rx2));
        let (stale_arc, stale_hit) = api
            .lookup_read_index_with_hit("tenant-swr", "bucket-a", "idx-1")
            .await
            .unwrap();
        assert!(stale_hit);
        assert!(Arc::ptr_eq(&stale_arc, &refreshed_arc));
        entered_rx2.await.unwrap();
        api.invalidate_cached_index("tenant-swr", "bucket-a", "idx-1");
        let _ = release_tx2.send(());
        while !api.index_cache_bg_inflight.lock().unwrap().is_empty() {
            tokio::task::yield_now().await;
        }
        assert_eq!(catalog.get_calls.load(AtomicOrdering::SeqCst), 3);

        let (post_inv_arc, post_inv_hit) = api
            .lookup_read_index_with_hit("tenant-swr", "bucket-a", "idx-1")
            .await
            .unwrap();
        assert!(!post_inv_hit);
        assert!(!Arc::ptr_eq(&post_inv_arc, &stale_arc));
        assert_eq!(catalog.get_calls.load(AtomicOrdering::SeqCst), 4);
    }

    #[tokio::test(start_paused = true)]
    async fn global_tree_cache_rwlock_soft_refreshes_and_respects_invalidation_epoch() {
        use object_store::{ObjectStore, path::Path};
        use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
        use tokio::sync::oneshot;

        type Gate = (oneshot::Sender<()>, oneshot::Receiver<()>);

        #[derive(Debug)]
        struct GatedObjectStore {
            inner: Arc<object_store::memory::InMemory>,
            head_gets: AtomicUsize,
            pending_gate: std::sync::Mutex<Option<Gate>>,
        }

        impl fmt::Display for GatedObjectStore {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("GatedObjectStore")
            }
        }

        #[async_trait::async_trait]
        impl ObjectStore for GatedObjectStore {
            async fn put_opts(
                &self,
                location: &Path,
                payload: object_store::PutPayload,
                opts: object_store::PutOptions,
            ) -> object_store::Result<object_store::PutResult> {
                self.inner.put_opts(location, payload, opts).await
            }

            async fn put_multipart_opts(
                &self,
                location: &Path,
                opts: object_store::PutMultipartOptions,
            ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
                self.inner.put_multipart_opts(location, opts).await
            }

            async fn get_opts(
                &self,
                location: &Path,
                options: object_store::GetOptions,
            ) -> object_store::Result<object_store::GetResult> {
                if location.as_ref().ends_with("/head") {
                    self.head_gets.fetch_add(1, AtomicOrdering::SeqCst);
                    let gate = self.pending_gate.lock().unwrap().take();
                    if let Some((entered_tx, release_rx)) = gate {
                        let _ = entered_tx.send(());
                        let _ = release_rx.await;
                    }
                }
                self.inner.get_opts(location, options).await
            }

            fn delete_stream(
                &self,
                locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
            ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
                self.inner.delete_stream(locations)
            }

            fn list(
                &self,
                prefix: Option<&Path>,
            ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
            {
                self.inner.list(prefix)
            }

            async fn list_with_delimiter(
                &self,
                prefix: Option<&Path>,
            ) -> object_store::Result<object_store::ListResult> {
                self.inner.list_with_delimiter(prefix).await
            }

            async fn copy_opts(
                &self,
                from: &Path,
                to: &Path,
                options: object_store::CopyOptions,
            ) -> object_store::Result<()> {
                self.inner.copy_opts(from, to, options).await
            }
        }

        let backing = Arc::new(GatedObjectStore {
            inner: Arc::new(object_store::memory::InMemory::new()),
            head_gets: AtomicUsize::new(0),
            pending_gate: std::sync::Mutex::new(None),
        });
        let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
        let catalog = Arc::new(crate::catalog::MemoryCatalog::new(metadata.clone()));
        let blobs = Arc::new(crate::storage::ObjectStoreBlob::new(backing.clone()));
        let engine = Arc::new(Engine::new(metadata, blobs));
        let api = Arc::new(
            Api::new(
                engine,
                catalog,
                ApiConfig {
                    region: "us-west-2".into(),
                    account_id: "123456789012".into(),
                    writer_owner: "gt-swr-test".into(),
                },
            )
            .unwrap(),
        );

        assert!(
            api.load_cached_global_tree("tenant-gt", "idx-gt")
                .await
                .unwrap()
                .is_none()
        );
        assert_eq!(backing.head_gets.load(AtomicOrdering::SeqCst), 1);

        // Warm hit before TTL/2 triggers no background refresh.
        assert!(
            api.load_cached_global_tree("tenant-gt", "idx-gt")
                .await
                .unwrap()
                .is_none()
        );
        assert_eq!(backing.head_gets.load(AtomicOrdering::SeqCst), 1);

        // Past TTL/2, hit returns immediately and spawns 1 background SWR load.
        tokio::time::advance(GLOBAL_TREE_CACHE_TTL / 2 + Duration::from_secs(1)).await;
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        *backing.pending_gate.lock().unwrap() = Some((entered_tx, release_rx));
        assert!(
            api.load_cached_global_tree("tenant-gt", "idx-gt")
                .await
                .unwrap()
                .is_none()
        );
        entered_rx.await.unwrap();
        let _ = release_tx.send(());
        while !api.global_tree_bg_inflight.lock().unwrap().is_empty() {
            tokio::task::yield_now().await;
        }
        assert_eq!(backing.head_gets.load(AtomicOrdering::SeqCst), 2);

        // SWR updated cached_at, so advancing just below TTL/2 from refresh remains a warm hit.
        tokio::time::advance(GLOBAL_TREE_CACHE_TTL / 2 - Duration::from_secs(2)).await;
        assert!(
            api.load_cached_global_tree("tenant-gt", "idx-gt")
                .await
                .unwrap()
                .is_none()
        );
        assert_eq!(backing.head_gets.load(AtomicOrdering::SeqCst), 2);

        // Invalidation while background SWR is in-flight fences out the stale write.
        tokio::time::advance(Duration::from_secs(3)).await;
        let (entered_tx2, entered_rx2) = oneshot::channel();
        let (release_tx2, release_rx2) = oneshot::channel();
        *backing.pending_gate.lock().unwrap() = Some((entered_tx2, release_rx2));
        assert!(
            api.load_cached_global_tree("tenant-gt", "idx-gt")
                .await
                .unwrap()
                .is_none()
        );
        entered_rx2.await.unwrap();
        api.invalidate_cached_global_tree("tenant-gt", "idx-gt");
        let _ = release_tx2.send(());
        while !api.global_tree_bg_inflight.lock().unwrap().is_empty() {
            tokio::task::yield_now().await;
        }
        assert_eq!(backing.head_gets.load(AtomicOrdering::SeqCst), 3);

        // Next lookup misses because the fenced SWR did not repopulate the cache.
        assert!(
            api.load_cached_global_tree("tenant-gt", "idx-gt")
                .await
                .unwrap()
                .is_none()
        );
        assert_eq!(backing.head_gets.load(AtomicOrdering::SeqCst), 4);
    }
}

#[cfg(test)]
mod admission_metrics_tests {
    use super::*;

    struct ZeroClock;
    impl crate::admission::AdmissionClock for ZeroClock {
        fn now(&self) -> Duration {
            Duration::ZERO
        }
    }

    #[test]
    fn admission_metrics_enforced_workload_and_zero_credential_labels() {
        let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::new());
        let catalog = Arc::new(crate::catalog::MemoryCatalog::new(metadata.clone()));
        let blob = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let engine = Arc::new(Engine::new(metadata, blob));
        let plain_api = Api::new(
            engine,
            catalog,
            ApiConfig {
                region: "us-west-2".into(),
                account_id: "000000000000".into(),
                writer_owner: "api".into(),
            },
        )
        .unwrap();
        let before = String::from_utf8(plain_api.metrics().encode_for_test().unwrap()).unwrap();
        assert!(
            before.contains("s3search_admission_enforced 0"),
            "expected admission_enforced 0 before with_admission: {before}"
        );

        let proc_id = uuid::Uuid::new_v4().to_string();
        let admission = Arc::new(
            crate::admission::LocalAdmission::new(
                crate::admission::AdmissionConfig {
                    cell: "cell_a".into(),
                    process: proc_id.clone(),
                    tenants: vec!["tenant_a".into()],
                    tenant_foreground_concurrency: 4,
                    tenant_maintenance_concurrency: 1,
                    refresh_concurrency: 2,
                    clock_uncertainty: Duration::from_secs(1),
                },
                Arc::new(ZeroClock),
            )
            .unwrap()
            .with_per_credential_concurrency(1)
            .unwrap(),
        );
        let attempt = admission
            .begin_refresh("tenant_a", crate::policy::BudgetClass::Query)
            .unwrap();
        let mut limits = crate::policy::Limits::development();
        limits.max_concurrency = 4;
        limits.budgets[crate::policy::BudgetClass::Query.index()].burst = 8;
        admission
            .install(
                &attempt,
                crate::policy::AllocationLease {
                    allocation_id: attempt.allocation_id().into(),
                    tenant: "tenant_a".into(),
                    cell: "cell_a".into(),
                    process: proc_id,
                    budget: crate::policy::BudgetClass::Query,
                    epoch: 1,
                    policy_revision: 1,
                    issued_at_ms: 60_000,
                    expires_at_ms: 90_000,
                    window: 1,
                    units: 8,
                    concurrency: 4,
                    policy: crate::policy::EffectivePolicy {
                        tenant: "tenant_a".into(),
                        revision: 1,
                        tier: crate::policy::TierRef {
                            tenant: None,
                            id: "std".into(),
                            version: 1,
                        },
                        status: crate::policy::TenantStatus::Active,
                        limits,
                        revoked_access_keys: vec![],
                        effective_by_ms: 30_000,
                    },
                },
            )
            .unwrap();

        let api = plain_api.with_admission(admission);
        let principal = Principal::local("tenant_a".into()).unwrap();
        let permit = api
            .admit_budget_weighted_estimated(
                &principal,
                "SENSITIVE_KEY_ALPHA",
                crate::policy::BudgetClass::Query,
                AdmissionWorkloadClass::FilteredOrHybridQuery,
                AdmissionWorkloadClass::FilteredOrHybridQuery.units(),
            )
            .unwrap();
        let rejected = api.admit_budget_weighted_estimated(
            &principal,
            "SENSITIVE_KEY_ALPHA",
            crate::policy::BudgetClass::Query,
            AdmissionWorkloadClass::PointRead,
            AdmissionWorkloadClass::PointRead.units(),
        );
        assert!(matches!(
            rejected,
            Err(crate::admission::AdmissionError::CredentialConcurrency)
        ));
        drop(permit);

        let after = String::from_utf8(api.metrics().encode_for_test().unwrap()).unwrap();
        assert!(after.contains("s3search_admission_enforced 1"));
        assert!(after.contains(
            r#"s3search_admission_workload_total{outcome="allow",workload="filtered_or_hybrid_query"} 1"#
        ));
        assert!(after.contains(
            r#"s3search_admission_workload_total{outcome="caller_concurrency",workload="point_read"} 1"#
        ));
        assert!(
            !after.contains("SENSITIVE_KEY_ALPHA"),
            "credential key leaked into Prometheus metrics: {after}"
        );
    }

    #[tokio::test]
    async fn estimation_and_post_execution_reconciliation_wire_and_metrics() {
        let q_small = br#"{"queryVector":{"float32":[1.0,2.0]},"topK":10}"#;
        let (_, w_small) = classify_s3v_operation("QueryVectors", q_small);
        assert_eq!(estimate_s3v_work_units("QueryVectors", q_small, w_small), 1);

        let q_heavy = br#"{"queryVector":{"float32":[1.0,2.0]},"topK":100,"filter":{"tag":"a"},"returnMetadata":true}"#;
        let (_, w_heavy) = classify_s3v_operation("QueryVectors", q_heavy);
        assert_eq!(estimate_s3v_work_units("QueryVectors", q_heavy, w_heavy), 9);

        let get_batch = serde_json::to_vec(
            &json!({ "keys": (0..33).map(|i| format!("k-{i}")).collect::<Vec<_>>() }),
        )
        .unwrap();
        let (_, w_get) = classify_s3v_operation("GetVectors", &get_batch);
        assert_eq!(estimate_s3v_work_units("GetVectors", &get_batch, w_get), 3);

        let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::new());
        let catalog = Arc::new(crate::catalog::MemoryCatalog::new(metadata.clone()));
        let blob = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let engine = Arc::new(Engine::new(metadata, blob));
        let plain_api = Api::new(
            engine.clone(),
            catalog.clone(),
            ApiConfig {
                region: "us-west-2".into(),
                account_id: "000000000000".into(),
                writer_owner: "api".into(),
            },
        )
        .unwrap();
        let principal = Principal::local("tenant_rec".into()).unwrap();
        // With admission: None, dispatch executes without admission overhead or reconcile metrics
        // and skips actual_s3v_work_units JSON re-parse work on the wire path completely.
        let wire_calls = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let resp_plain = ACTUAL_S3V_WORK_UNITS_TEST_CALLS
            .scope(
                wire_calls.clone(),
                plain_api.dispatch_authenticated_wire_with_id(
                    &principal,
                    "SECRET_CRED",
                    "QueryVectors",
                    br#"{"vectorBucketName":"missing","indexName":"idx","queryVector":{"float32":[1.0]},"topK":10}"#,
                    None,
                    None,
                    "req-plain-wire".into(),
                ),
            )
            .await;
        assert_eq!(resp_plain.status, 404);
        assert_eq!(wire_calls.load(std::sync::atomic::Ordering::Relaxed), 0);
        let (_, bypassed_actual) = plain_api
            .dispatch_wire_inner(
                &principal,
                "ListVectorBuckets",
                b"{}",
                None,
                None,
                "req-plain-direct".into(),
                None,
            )
            .await;
        assert_eq!(bypassed_actual, None);
        assert_eq!(wire_calls.load(std::sync::atomic::Ordering::Relaxed), 0);
        let plain_prom = String::from_utf8(plain_api.metrics().encode_for_test().unwrap()).unwrap();
        assert!(plain_prom.contains("s3search_admission_enforced 0"));
        assert!(plain_prom.contains(r#"s3search_admission_reconcile_total{outcome="refund"} 0"#));

        let proc_id = uuid::Uuid::new_v4().to_string();
        let admission = Arc::new(
            crate::admission::LocalAdmission::new(
                crate::admission::AdmissionConfig {
                    cell: "cell_r".into(),
                    process: proc_id.clone(),
                    tenants: vec!["tenant_rec".into()],
                    tenant_foreground_concurrency: 4,
                    tenant_maintenance_concurrency: 1,
                    refresh_concurrency: 2,
                    clock_uncertainty: Duration::from_secs(1),
                },
                Arc::new(ZeroClock),
            )
            .unwrap(),
        );
        let attempt = admission
            .begin_refresh("tenant_rec", crate::policy::BudgetClass::Query)
            .unwrap();
        let mut limits = crate::policy::Limits::development();
        limits.max_concurrency = 4;
        limits.budgets[crate::policy::BudgetClass::Query.index()].burst = 20;
        limits.budgets[crate::policy::BudgetClass::Query.index()].max_grant_units = 20;
        admission
            .install(
                &attempt,
                crate::policy::AllocationLease {
                    allocation_id: attempt.allocation_id().into(),
                    tenant: "tenant_rec".into(),
                    cell: "cell_r".into(),
                    process: admission.process().into(),
                    budget: crate::policy::BudgetClass::Query,
                    epoch: 1,
                    policy_revision: 1,
                    issued_at_ms: 60_000,
                    expires_at_ms: 90_000,
                    window: 1,
                    units: 20,
                    concurrency: 4,
                    policy: crate::policy::EffectivePolicy {
                        tenant: "tenant_rec".into(),
                        revision: 1,
                        tier: crate::policy::TierRef {
                            tenant: None,
                            id: "std".into(),
                            version: 1,
                        },
                        status: crate::policy::TenantStatus::Active,
                        limits,
                        revoked_access_keys: vec![],
                        effective_by_ms: 30_000,
                    },
                },
            )
            .unwrap();
        drop(attempt);

        let api = plain_api.with_admission(admission.clone());
        // A GetVectors batch of 33 keys estimates 3 units, fails 404 (no bucket/index), and reconciles to 1 (refunds 2).
        let batch_req = serde_json::to_vec(&json!({
            "vectorBucketName": "missing",
            "indexName": "idx",
            "keys": (0..33).map(|i| format!("k-{i}")).collect::<Vec<_>>()
        }))
        .unwrap();
        let resp_err = api
            .dispatch_authenticated_with_id(
                &principal,
                "SECRET_CRED",
                "GetVectors",
                &batch_req,
                None,
                None,
                "req-refund".into(),
            )
            .await;
        assert_eq!(resp_err.status, 404);
        assert_eq!(
            admission
                .remaining_units("tenant_rec", crate::policy::BudgetClass::Query)
                .unwrap(),
            Some(19)
        );
        let prom = String::from_utf8(api.metrics().encode_for_test().unwrap()).unwrap();
        assert!(prom.contains(r#"s3search_admission_reconcile_total{outcome="refund"} 1"#));
        assert!(prom.contains(r#"s3search_admission_reconcile_units_total{kind="refunded"} 2"#));
        assert!(!prom.contains("SECRET_CRED"));

        // Overrun beyond bounded debt cap reports uncompensated units in Prometheus metrics.
        let mut overrun_limits = crate::policy::Limits::development();
        overrun_limits.max_concurrency = 4;
        overrun_limits.budgets[crate::policy::BudgetClass::Query.index()].burst = 2;
        overrun_limits.budgets[crate::policy::BudgetClass::Query.index()].max_grant_units = 2;
        let attempt_over = admission
            .begin_refresh("tenant_rec", crate::policy::BudgetClass::Query)
            .unwrap();
        admission
            .install(
                &attempt_over,
                crate::policy::AllocationLease {
                    allocation_id: attempt_over.allocation_id().into(),
                    tenant: "tenant_rec".into(),
                    cell: "cell_r".into(),
                    process: admission.process().into(),
                    budget: crate::policy::BudgetClass::Query,
                    epoch: 2,
                    policy_revision: 2,
                    issued_at_ms: 60_000,
                    expires_at_ms: 90_000,
                    window: 1,
                    units: 2,
                    concurrency: 4,
                    policy: crate::policy::EffectivePolicy {
                        tenant: "tenant_rec".into(),
                        revision: 2,
                        tier: crate::policy::TierRef {
                            tenant: None,
                            id: "std".into(),
                            version: 1,
                        },
                        status: crate::policy::TenantStatus::Active,
                        limits: overrun_limits,
                        revoked_access_keys: vec![],
                        effective_by_ms: 30_000,
                    },
                },
            )
            .unwrap();
        let p_over = admission
            .admit_estimated(
                "tenant_rec",
                Some("CRED_OVER"),
                crate::policy::BudgetClass::Query,
                2,
            )
            .unwrap();
        let s_over = p_over.reconcile_actual(7);
        assert_eq!(s_over.uncompensated_units, 3);
        api.metrics().observe_admission_reconcile(&s_over);
        drop(p_over);
        let prom_over = String::from_utf8(api.metrics().encode_for_test().unwrap()).unwrap();
        assert!(
            prom_over
                .contains(r#"s3search_admission_reconcile_units_total{kind="uncompensated"} 3"#)
        );
    }

    #[test]
    fn admission_cancelled_unreconciled_overrun_records_uncompensated_metrics() {
        use crate::admission::{AdmissionClock, AdmissionConfig, LocalAdmission};
        use crate::policy::{
            AllocationLease, BudgetClass, EffectivePolicy, Limits, TenantStatus, TierRef,
        };

        struct FixedZeroClock;
        impl AdmissionClock for FixedZeroClock {
            fn now(&self) -> Duration {
                Duration::ZERO
            }
        }

        let metrics = Arc::new(crate::metrics::Metrics::default());
        let admission = Arc::new(
            LocalAdmission::new(
                AdmissionConfig {
                    cell: "cell_cancel".into(),
                    process: uuid::Uuid::new_v4().to_string(),
                    tenants: vec!["tenant_cancel".into()],
                    tenant_foreground_concurrency: 4,
                    tenant_maintenance_concurrency: 1,
                    refresh_concurrency: 2,
                    clock_uncertainty: Duration::from_secs(1),
                },
                Arc::new(FixedZeroClock),
            )
            .unwrap(),
        );

        let mut limits = Limits::development();
        limits.max_concurrency = 4;
        limits.budgets[BudgetClass::Query.index()].burst = 2;
        limits.budgets[BudgetClass::Query.index()].max_grant_units = 2;
        let attempt = admission
            .begin_refresh("tenant_cancel", BudgetClass::Query)
            .unwrap();
        admission
            .install(
                &attempt,
                AllocationLease {
                    allocation_id: attempt.allocation_id().into(),
                    tenant: "tenant_cancel".into(),
                    cell: "cell_cancel".into(),
                    process: admission.process().into(),
                    budget: BudgetClass::Query,
                    epoch: 1,
                    policy_revision: 1,
                    issued_at_ms: 60_000,
                    expires_at_ms: 90_000,
                    window: 1,
                    units: 2,
                    concurrency: 4,
                    policy: EffectivePolicy {
                        tenant: "tenant_cancel".into(),
                        revision: 1,
                        tier: TierRef {
                            tenant: None,
                            id: "std".into(),
                            version: 1,
                        },
                        status: TenantStatus::Active,
                        limits,
                        revoked_access_keys: vec![],
                        effective_by_ms: 30_000,
                    },
                },
            )
            .unwrap();
        drop(attempt);

        let permit = admission
            .admit_estimated("tenant_cancel", Some("CRED_CANCEL"), BudgetClass::Query, 2)
            .unwrap();
        let guard = AdmissionReconcileGuard::new(permit, metrics.clone());
        // Bucket is now 0 and debt_cap is 2; 5 extra units leave 3 uncompensated units.
        guard.work_handle().charge_extra(5);
        drop(guard);

        let prom = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
        assert!(
            prom.contains(
                r#"s3search_admission_reconcile_total{outcome="cancelled_unreconciled"} 1"#
            )
        );
        assert!(prom.contains(r#"s3search_admission_reconcile_units_total{kind="estimated"} 2"#));
        assert!(
            prom.contains(r#"s3search_admission_reconcile_units_total{kind="uncompensated"} 3"#)
        );
        assert_eq!(admission.snapshot().unwrap().active_requests, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::BudgetClass;

    #[test]
    fn zero_alloc_seq_and_query_mode_peek_deserializers() {
        #[derive(serde::Deserialize)]
        struct SeqProbe {
            #[serde(default, deserialize_with = "deserialize_seq_len")]
            len: usize,
            #[serde(default, deserialize_with = "deserialize_seq_non_empty")]
            non_empty: bool,
            #[serde(default)]
            mode: Option<QueryModePeek>,
        }

        let empty = serde_json::from_slice::<SeqProbe>(br#"{"len":[],"non_empty":[]}"#).unwrap();
        assert_eq!(empty.len, 0);
        assert!(!empty.non_empty);
        assert_eq!(empty.mode, None);

        let missing = serde_json::from_slice::<SeqProbe>(br#"{}"#).unwrap();
        assert_eq!(missing.len, 0);
        assert!(!missing.non_empty);
        assert_eq!(missing.mode, None);

        let populated = serde_json::from_slice::<SeqProbe>(
            br#"{"len":[1,"two",{"three":3}],"non_empty":[null],"mode":"lexic\u0061l"}"#,
        )
        .unwrap();
        assert_eq!(populated.len, 3);
        assert!(populated.non_empty);
        assert_eq!(populated.mode, Some(QueryModePeek::LexicalOrHybrid));

        let hybrid_escaped =
            serde_json::from_slice::<SeqProbe>(br#"{"mode":"hybri\u0064"}"#).unwrap();
        assert_eq!(hybrid_escaped.mode, Some(QueryModePeek::LexicalOrHybrid));

        let other_mode = serde_json::from_slice::<SeqProbe>(br#"{"mode":"vector"}"#).unwrap();
        assert_eq!(other_mode.mode, Some(QueryModePeek::Other));

        let null_mode = serde_json::from_slice::<SeqProbe>(br#"{"mode":null}"#).unwrap();
        assert_eq!(null_mode.mode, None);

        assert!(serde_json::from_slice::<SeqProbe>(br#"{"len":null}"#).is_err());
        assert!(serde_json::from_slice::<SeqProbe>(br#"{"non_empty":null}"#).is_err());
        assert!(serde_json::from_slice::<SeqProbe>(br#"{"len":{}}"#).is_err());
        assert!(serde_json::from_slice::<SeqProbe>(br#"{"non_empty":"x"}"#).is_err());
        assert!(serde_json::from_slice::<SeqProbe>(br#"{"mode":123}"#).is_err());
    }

    #[test]
    fn s3v_workload_classification_table() {
        let put_1 = br#"{"vectors":[{"key":"k1"}]}"#.to_vec();
        let put_16 = serde_json::to_vec(&json!({
            "vectors": vec![json!({"key": "k"}); 16]
        }))
        .unwrap();
        let put_17 = serde_json::to_vec(&json!({
            "vectors": vec![json!({"key": "k"}); 17]
        }))
        .unwrap();
        let put_256 = serde_json::to_vec(&json!({
            "vectors": vec![json!({"key": "k"}); 256]
        }))
        .unwrap();
        let put_1024 = serde_json::to_vec(&json!({
            "vectors": vec![json!({"key": "k"}); 1024]
        }))
        .unwrap();
        let delete_16 = serde_json::to_vec(&json!({
            "keys": vec!["k"; 16]
        }))
        .unwrap();
        let delete_17 = serde_json::to_vec(&json!({
            "keys": vec!["k"; 17]
        }))
        .unwrap();
        let delete_512 = serde_json::to_vec(&json!({
            "keys": vec!["k"; 512]
        }))
        .unwrap();

        struct Case<'a> {
            name: &'static str,
            operation: &'static str,
            body: &'a [u8],
            expected_budget: BudgetClass,
            expected_workload: AdmissionWorkloadClass,
            expected_units: u64,
        }

        let cases = [
            Case {
                name: "get_vectors_point_read",
                operation: "GetVectors",
                body: br#"{"keys":["k1"]}"#,
                expected_budget: BudgetClass::Query,
                expected_workload: AdmissionWorkloadClass::PointRead,
                expected_units: 1,
            },
            Case {
                name: "get_vectors_leading_slash",
                operation: "/GetVectors",
                body: br#"{"keys":["k1"]}"#,
                expected_budget: BudgetClass::Query,
                expected_workload: AdmissionWorkloadClass::PointRead,
                expected_units: 1,
            },
            Case {
                name: "get_vector_bucket_point_read",
                operation: "GetVectorBucket",
                body: b"{}",
                expected_budget: BudgetClass::Query,
                expected_workload: AdmissionWorkloadClass::PointRead,
                expected_units: 1,
            },
            Case {
                name: "get_index_point_read",
                operation: "GetIndex",
                body: b"{}",
                expected_budget: BudgetClass::Query,
                expected_workload: AdmissionWorkloadClass::PointRead,
                expected_units: 1,
            },
            Case {
                name: "list_vector_buckets_point_read",
                operation: "ListVectorBuckets",
                body: b"{}",
                expected_budget: BudgetClass::Query,
                expected_workload: AdmissionWorkloadClass::PointRead,
                expected_units: 1,
            },
            Case {
                name: "list_indexes_point_read",
                operation: "ListIndexes",
                body: b"{}",
                expected_budget: BudgetClass::Query,
                expected_workload: AdmissionWorkloadClass::PointRead,
                expected_units: 1,
            },
            Case {
                name: "get_vector_bucket_policy_point_read",
                operation: "GetVectorBucketPolicy",
                body: b"{}",
                expected_budget: BudgetClass::Query,
                expected_workload: AdmissionWorkloadClass::PointRead,
                expected_units: 1,
            },
            Case {
                name: "list_tags_for_resource_point_read",
                operation: "ListTagsForResource",
                body: b"{}",
                expected_budget: BudgetClass::Query,
                expected_workload: AdmissionWorkloadClass::PointRead,
                expected_units: 1,
            },
            Case {
                name: "list_vectors_vector_query",
                operation: "ListVectors",
                body: b"{}",
                expected_budget: BudgetClass::Query,
                expected_workload: AdmissionWorkloadClass::VectorQuery,
                expected_units: 1,
            },
            Case {
                name: "query_vectors_unfiltered",
                operation: "QueryVectors",
                body: br#"{"queryVector":{"float32":[1.0,2.0]},"topK":10}"#,
                expected_budget: BudgetClass::Query,
                expected_workload: AdmissionWorkloadClass::VectorQuery,
                expected_units: 1,
            },
            Case {
                name: "query_vectors_null_filter_is_unfiltered",
                operation: "QueryVectors",
                body: br#"{"queryVector":{"float32":[1.0,2.0]},"filter":null}"#,
                expected_budget: BudgetClass::Query,
                expected_workload: AdmissionWorkloadClass::VectorQuery,
                expected_units: 1,
            },
            Case {
                name: "query_vectors_malformed_fallback",
                operation: "QueryVectors",
                body: b"{not-json",
                expected_budget: BudgetClass::Query,
                expected_workload: AdmissionWorkloadClass::VectorQuery,
                expected_units: 1,
            },
            Case {
                name: "query_vectors_filtered",
                operation: "QueryVectors",
                body: br#"{"queryVector":{"float32":[1.0,2.0]},"filter":{"tag":"a"}}"#,
                expected_budget: BudgetClass::Query,
                expected_workload: AdmissionWorkloadClass::FilteredOrHybridQuery,
                expected_units: 4,
            },
            Case {
                name: "put_vectors_empty",
                operation: "PutVectors",
                body: br#"{"vectors":[]}"#,
                expected_budget: BudgetClass::Write,
                expected_workload: AdmissionWorkloadClass::Mutation { batch_len: 0 },
                expected_units: 1,
            },
            Case {
                name: "put_vectors_missing_field",
                operation: "PutVectors",
                body: b"{}",
                expected_budget: BudgetClass::Write,
                expected_workload: AdmissionWorkloadClass::Mutation { batch_len: 0 },
                expected_units: 1,
            },
            Case {
                name: "put_vectors_null_fallback",
                operation: "PutVectors",
                body: br#"{"vectors":null}"#,
                expected_budget: BudgetClass::Write,
                expected_workload: AdmissionWorkloadClass::Mutation { batch_len: 1 },
                expected_units: 1,
            },
            Case {
                name: "put_vectors_malformed_fallback",
                operation: "PutVectors",
                body: b"{not-json",
                expected_budget: BudgetClass::Write,
                expected_workload: AdmissionWorkloadClass::Mutation { batch_len: 1 },
                expected_units: 1,
            },
            Case {
                name: "put_vectors_non_seq_fallback",
                operation: "PutVectors",
                body: br#"{"vectors":{}}"#,
                expected_budget: BudgetClass::Write,
                expected_workload: AdmissionWorkloadClass::Mutation { batch_len: 1 },
                expected_units: 1,
            },
            Case {
                name: "put_vectors_1",
                operation: "PutVectors",
                body: &put_1,
                expected_budget: BudgetClass::Write,
                expected_workload: AdmissionWorkloadClass::Mutation { batch_len: 1 },
                expected_units: 1,
            },
            Case {
                name: "put_vectors_16_weight_1",
                operation: "PutVectors",
                body: &put_16,
                expected_budget: BudgetClass::Write,
                expected_workload: AdmissionWorkloadClass::Mutation { batch_len: 16 },
                expected_units: 1,
            },
            Case {
                name: "put_vectors_17_weight_2",
                operation: "PutVectors",
                body: &put_17,
                expected_budget: BudgetClass::Write,
                expected_workload: AdmissionWorkloadClass::Mutation { batch_len: 17 },
                expected_units: 2,
            },
            Case {
                name: "put_vectors_256_weight_16",
                operation: "PutVectors",
                body: &put_256,
                expected_budget: BudgetClass::Write,
                expected_workload: AdmissionWorkloadClass::Mutation { batch_len: 256 },
                expected_units: 16,
            },
            Case {
                name: "put_vectors_1024_capped_at_16",
                operation: "PutVectors",
                body: &put_1024,
                expected_budget: BudgetClass::Write,
                expected_workload: AdmissionWorkloadClass::Mutation { batch_len: 1024 },
                expected_units: 16,
            },
            Case {
                name: "delete_vectors_empty",
                operation: "DeleteVectors",
                body: br#"{"keys":[]}"#,
                expected_budget: BudgetClass::Maintenance,
                expected_workload: AdmissionWorkloadClass::Mutation { batch_len: 0 },
                expected_units: 1,
            },
            Case {
                name: "delete_vectors_missing_field",
                operation: "DeleteVectors",
                body: b"{}",
                expected_budget: BudgetClass::Maintenance,
                expected_workload: AdmissionWorkloadClass::Mutation { batch_len: 0 },
                expected_units: 1,
            },
            Case {
                name: "delete_vectors_null_fallback",
                operation: "DeleteVectors",
                body: br#"{"keys":null}"#,
                expected_budget: BudgetClass::Maintenance,
                expected_workload: AdmissionWorkloadClass::Mutation { batch_len: 1 },
                expected_units: 1,
            },
            Case {
                name: "delete_vectors_malformed_fallback",
                operation: "DeleteVectors",
                body: b"{not-json",
                expected_budget: BudgetClass::Maintenance,
                expected_workload: AdmissionWorkloadClass::Mutation { batch_len: 1 },
                expected_units: 1,
            },
            Case {
                name: "delete_vectors_16_weight_1",
                operation: "DeleteVectors",
                body: &delete_16,
                expected_budget: BudgetClass::Maintenance,
                expected_workload: AdmissionWorkloadClass::Mutation { batch_len: 16 },
                expected_units: 1,
            },
            Case {
                name: "delete_vectors_17_weight_2",
                operation: "DeleteVectors",
                body: &delete_17,
                expected_budget: BudgetClass::Maintenance,
                expected_workload: AdmissionWorkloadClass::Mutation { batch_len: 17 },
                expected_units: 2,
            },
            Case {
                name: "delete_vectors_512_capped_at_16",
                operation: "DeleteVectors",
                body: &delete_512,
                expected_budget: BudgetClass::Maintenance,
                expected_workload: AdmissionWorkloadClass::Mutation { batch_len: 512 },
                expected_units: 16,
            },
            Case {
                name: "create_index_admin",
                operation: "CreateIndex",
                body: b"{}",
                expected_budget: BudgetClass::Admin,
                expected_workload: AdmissionWorkloadClass::Admin,
                expected_units: 1,
            },
            Case {
                name: "delete_index_maintenance_admin",
                operation: "DeleteIndex",
                body: b"{}",
                expected_budget: BudgetClass::Maintenance,
                expected_workload: AdmissionWorkloadClass::Admin,
                expected_units: 1,
            },
        ];

        for case in cases {
            let (budget, workload) = classify_s3v_operation(case.operation, case.body);
            assert_eq!(budget, case.expected_budget, "case {}", case.name);
            assert_eq!(workload, case.expected_workload, "case {}", case.name);
            assert_eq!(workload.units(), case.expected_units, "case {}", case.name);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn warm_hint_fencing_guards_lookup_race_eviction_deadline_and_panic_cleanup() {
        use std::sync::atomic::AtomicUsize;
        use tokio::sync::oneshot;

        let tenant = "tenant-warm-fence";
        let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
        let catalog = Arc::new(super::query_capacity_tests::GatedCountingCatalog {
            inner: crate::catalog::MemoryCatalog::new(metadata.clone()),
            get_calls: AtomicUsize::new(0),
            pending_gate: std::sync::Mutex::new(None),
            next_get_error: std::sync::Mutex::new(None),
        });
        let blobs = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let engine = Arc::new(
            Engine::new(metadata, blobs)
                .with_checkpoint_cache(8 * 1024 * 1024)
                .with_centroid_blocks(true),
        );
        let api = Arc::new(
            Api::new(
                Arc::clone(&engine),
                catalog.clone(),
                ApiConfig {
                    region: "us-west-2".into(),
                    account_id: "123456789012".into(),
                    writer_owner: "warm-fence-test".into(),
                },
            )
            .unwrap(),
        );
        catalog.create_bucket(tenant, "ns-race").await.unwrap();
        let rec = Arc::new(
            catalog
                .create_index(
                    tenant,
                    "ns-race",
                    "default",
                    &crate::model::IndexSchema {
                        version: crate::model::FORMAT_VERSION,
                        dimension: 2,
                        metric: crate::model::Metric::Cosine,
                    },
                )
                .await
                .unwrap(),
        );

        // 1. Eviction while catalog lookup is blocked fences registration (`Skipped`).
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        *catalog.pending_gate.lock().unwrap() = Some((entered_tx, release_rx));
        let api_lookup = Arc::clone(&api);
        let task = tokio::spawn(async move {
            api_lookup
                .hint_cache_warm_lookup_and_trigger(tenant, "ns-race", "default")
                .await
        });
        entered_rx.await.unwrap();
        api.evict_tenant_cache(tenant);
        let _ = release_tx.send(());
        let raced = task.await.unwrap().unwrap();
        assert_eq!(raced.status, CacheWarmStatus::Skipped);
        assert_eq!(raced.shards_scheduled, 0);
        assert!(api.warm_hint_tracker.lock().unwrap().in_flight.is_empty());
        assert!(api.warm_hint_tracker.lock().unwrap().recent.is_empty());

        // 2. Direct `engine.evict_tenant_cache` and physical index replacement invalidate cooldown.
        let r1 = api.trigger_cache_warm_hint_fenced(Arc::clone(&rec), None);
        assert_eq!(r1.status, CacheWarmStatus::Accepted);
        api.wait_for_warm_hint(tenant, "ns-race", "default").await;
        assert_eq!(
            api.trigger_cache_warm_hint_fenced(Arc::clone(&rec), None)
                .status,
            CacheWarmStatus::AlreadyWarm
        );

        // Direct engine eviction bypasses `Api` hooks, yet invalidates `recent` via eviction_epoch.
        engine.evict_tenant_cache(tenant);
        let r2 = api.trigger_cache_warm_hint_fenced(Arc::clone(&rec), None);
        assert_eq!(r2.status, CacheWarmStatus::Accepted);
        api.wait_for_warm_hint(tenant, "ns-race", "default").await;
        assert_eq!(
            api.trigger_cache_warm_hint_fenced(Arc::clone(&rec), None)
                .status,
            CacheWarmStatus::AlreadyWarm
        );

        // Physical index ID change under same logical namespace also invalidates `recent`.
        let mut replaced_rec = (*rec).clone();
        replaced_rec.id.index = format!("{}-v2", rec.id.index);
        let replaced_rec = Arc::new(replaced_rec);
        let r3 = api.trigger_cache_warm_hint_fenced(Arc::clone(&replaced_rec), None);
        assert_eq!(r3.status, CacheWarmStatus::Accepted);
        api.wait_for_warm_hint(tenant, "ns-race", "default").await;

        // 3. Direct eviction while waiting on `background.acquire_owned()`, real spawned task
        //    panic cleanup, production `WARM_HINT_TASK_DEADLINE` expiry, global-tree fencing/error
        //    propagation, and small-budget retention rejection.
        struct PausedSnapshotMetadata {
            inner: crate::metadata::memory::MemoryMetadata,
            snapshot_calls: std::sync::atomic::AtomicUsize,
            snapshot_entered: std::sync::atomic::AtomicUsize,
            pause_snapshot: std::sync::atomic::AtomicBool,
            panic_on_snapshot: std::sync::atomic::AtomicBool,
            snapshot_release: tokio::sync::Notify,
        }

        #[async_trait::async_trait]
        impl crate::metadata::Metadata for PausedSnapshotMetadata {
            async fn create_index(
                &self,
                id: &IndexId,
                schema: &crate::model::IndexSchema,
            ) -> crate::Result<()> {
                self.inner.create_index(id, schema).await
            }

            async fn schema(&self, id: &IndexId) -> crate::Result<crate::model::IndexSchema> {
                self.inner.schema(id).await
            }

            async fn claim_writer(&self, id: &IndexId, owner: &str) -> crate::Result<WriterToken> {
                self.inner.claim_writer(id, owner).await
            }

            async fn lookup_request(
                &self,
                id: &IndexId,
                request_id: &str,
                digest: &str,
            ) -> crate::Result<Option<crate::model::CommitToken>> {
                self.inner.lookup_request(id, request_id, digest).await
            }

            async fn commit(
                &self,
                request: crate::metadata::CommitRequest<'_>,
            ) -> crate::Result<crate::model::CommitToken> {
                self.inner.commit(request).await
            }

            async fn publish_manifest(
                &self,
                request: crate::metadata::PublishManifestRequest<'_>,
            ) -> crate::Result<crate::model::ManifestRef> {
                self.inner.publish_manifest(request).await
            }

            fn supports_lifecycle(&self) -> bool {
                self.inner.supports_lifecycle()
            }

            async fn retire_resource(
                &self,
                id: &IndexId,
            ) -> crate::Result<crate::model::ResourceRetirement> {
                self.inner.retire_resource(id).await
            }

            async fn resource_retirement(
                &self,
                id: &IndexId,
            ) -> crate::Result<Option<crate::model::ResourceRetirement>> {
                self.inner.resource_retirement(id).await
            }

            async fn lifecycle_view(
                &self,
                id: &IndexId,
            ) -> crate::Result<crate::model::LifecycleView> {
                self.inner.lifecycle_view(id).await
            }

            async fn acquire_pin(
                &self,
                id: &IndexId,
                pin_id: &str,
                kind: crate::model::PinKind,
                ttl: std::time::Duration,
            ) -> crate::Result<crate::model::SnapshotPin> {
                self.inner.acquire_pin(id, pin_id, kind, ttl).await
            }

            async fn release_pin(&self, token: &crate::model::PinToken) -> crate::Result<()> {
                self.inner.release_pin(token).await
            }

            async fn reserve_upload(
                &self,
                id: &IndexId,
                object: &crate::model::ObjectRef,
                class: crate::quota::UploadClass,
            ) -> crate::Result<()> {
                self.inner.reserve_upload(id, object, class).await
            }

            async fn validate_upload_reservation(
                &self,
                id: &IndexId,
                object: &crate::model::ObjectRef,
                class: crate::quota::UploadClass,
            ) -> crate::Result<()> {
                self.inner
                    .validate_upload_reservation(id, object, class)
                    .await
            }

            async fn snapshot(&self, id: &IndexId) -> crate::Result<Snapshot> {
                self.snapshot_calls
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if self
                    .panic_on_snapshot
                    .load(std::sync::atomic::Ordering::SeqCst)
                {
                    panic!("simulated snapshot panic inside warm hint worker");
                }
                if self
                    .pause_snapshot
                    .load(std::sync::atomic::Ordering::SeqCst)
                {
                    self.snapshot_entered
                        .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    while self
                        .pause_snapshot
                        .load(std::sync::atomic::Ordering::SeqCst)
                    {
                        let notified = self.snapshot_release.notified();
                        if !self
                            .pause_snapshot
                            .load(std::sync::atomic::Ordering::SeqCst)
                        {
                            break;
                        }
                        notified.await;
                    }
                }
                self.inner.snapshot(id).await
            }
        }

        struct CountingBlobStore {
            inner: Arc<dyn crate::storage::BlobStore>,
            gets: std::sync::atomic::AtomicUsize,
            pause_global_tree_head: std::sync::atomic::AtomicBool,
            fail_global_tree_head: std::sync::atomic::AtomicBool,
            global_tree_head_entered: std::sync::atomic::AtomicUsize,
            global_tree_head_release: tokio::sync::Notify,
        }

        #[async_trait::async_trait]
        impl crate::storage::BlobStore for CountingBlobStore {
            async fn put(
                &self,
                prefix: &str,
                data: bytes::Bytes,
            ) -> crate::Result<crate::model::ObjectRef> {
                self.inner.put(prefix, data).await
            }

            async fn get(
                &self,
                reference: &crate::model::ObjectRef,
            ) -> crate::Result<bytes::Bytes> {
                self.gets.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                self.inner.get(reference).await
            }

            async fn get_plaintext_ranges(
                &self,
                reference: &crate::model::ObjectRef,
                ranges: &[std::ops::Range<u64>],
            ) -> crate::Result<Vec<bytes::Bytes>> {
                self.gets.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                self.inner.get_plaintext_ranges(reference, ranges).await
            }

            async fn delete(
                &self,
                id: &IndexId,
                reference: &crate::model::ObjectRef,
            ) -> crate::Result<()> {
                self.inner.delete(id, reference).await
            }

            async fn read_global_tree_head(
                &self,
                key: &str,
            ) -> crate::Result<Option<(bytes::Bytes, Option<String>)>> {
                self.global_tree_head_entered
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if self
                    .pause_global_tree_head
                    .load(std::sync::atomic::Ordering::SeqCst)
                {
                    while self
                        .pause_global_tree_head
                        .load(std::sync::atomic::Ordering::SeqCst)
                    {
                        let notified = self.global_tree_head_release.notified();
                        if !self
                            .pause_global_tree_head
                            .load(std::sync::atomic::Ordering::SeqCst)
                        {
                            break;
                        }
                        notified.await;
                    }
                }
                if self
                    .fail_global_tree_head
                    .load(std::sync::atomic::Ordering::SeqCst)
                {
                    return Err(crate::Error::Dependency(
                        "injected global tree head error".into(),
                    ));
                }
                self.inner.read_global_tree_head(key).await
            }
        }

        let paused_meta = Arc::new(PausedSnapshotMetadata {
            inner: crate::metadata::memory::MemoryMetadata::default(),
            snapshot_calls: std::sync::atomic::AtomicUsize::new(0),
            snapshot_entered: std::sync::atomic::AtomicUsize::new(0),
            pause_snapshot: std::sync::atomic::AtomicBool::new(false),
            panic_on_snapshot: std::sync::atomic::AtomicBool::new(false),
            snapshot_release: tokio::sync::Notify::new(),
        });
        let counting_blobs = Arc::new(CountingBlobStore {
            inner: Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
                object_store::memory::InMemory::new(),
            ))),
            gets: std::sync::atomic::AtomicUsize::new(0),
            pause_global_tree_head: std::sync::atomic::AtomicBool::new(false),
            fail_global_tree_head: std::sync::atomic::AtomicBool::new(false),
            global_tree_head_entered: std::sync::atomic::AtomicUsize::new(0),
            global_tree_head_release: tokio::sync::Notify::new(),
        });
        let dl_engine = Arc::new(
            Engine::with_limits(
                paused_meta.clone(),
                counting_blobs.clone(),
                crate::engine::EngineLimits {
                    background_operations: 4,
                    ..crate::engine::EngineLimits::default()
                },
            )
            .unwrap()
            .with_checkpoint_cache(8 * 1024 * 1024)
            .with_centroid_blocks(true),
        );
        let dl_catalog = Arc::new(crate::catalog::MemoryCatalog::new(paused_meta.clone()));
        let dl_api = Arc::new(
            Api::new(
                Arc::clone(&dl_engine),
                dl_catalog.clone(),
                ApiConfig {
                    region: "us-west-2".into(),
                    account_id: "123456789012".into(),
                    writer_owner: "warm-deadline-test".into(),
                },
            )
            .unwrap(),
        );
        dl_catalog
            .create_bucket(tenant, "ns-deadline")
            .await
            .unwrap();
        let sharded_rec = Arc::new(
            dl_catalog
                .create_sharded_index_with_routing(
                    tenant,
                    "ns-deadline",
                    "default",
                    &crate::model::IndexSchema {
                        version: crate::model::FORMAT_VERSION,
                        dimension: 2,
                        metric: crate::model::Metric::Cosine,
                    },
                    Vec::new(),
                    MAX_WARM_HINT_SHARDS,
                    crate::catalog::ShardRouting::KeyHash,
                )
                .await
                .unwrap(),
        );
        let dl_principal = Principal::local(tenant.into()).unwrap();
        let shard0 = sharded_rec.effective_shards()[0].clone();
        let w = dl_engine
            .claim_writer(&dl_principal, &shard0, "dl-w")
            .await
            .unwrap();
        dl_engine
            .apply(
                &dl_principal,
                &shard0,
                &w,
                "dl-put",
                vec![Mutation::Upsert {
                    document: crate::model::Document {
                        key: "k-dl".into(),
                        vector: vec![1.0, 0.0],
                        metadata: Default::default(),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();
        dl_engine
            .checkpoint(&dl_principal, &shard0, &w, 0)
            .await
            .unwrap();
        dl_engine.evict_tenant_cache(tenant);
        counting_blobs
            .gets
            .store(0, std::sync::atomic::Ordering::SeqCst);

        // 3a. Direct eviction while waiting on `background.acquire_owned()` skips metadata & blob reads.
        paused_meta
            .snapshot_calls
            .store(0, std::sync::atomic::Ordering::SeqCst);
        let held_bg_permits = dl_engine.acquire_all_background_permits_for_test().await;
        let ev_bg = dl_engine.current_index_eviction_epoch(&shard0);
        let blocked_prewarm = dl_engine.prewarm_index_from_storage_bounded(&shard0, Some(ev_bg));
        let mut blocked_prewarm = std::pin::pin!(blocked_prewarm);
        assert!(
            futures::poll!(blocked_prewarm.as_mut()).is_pending(),
            "bounded prewarm must wait while background semaphore permits are held"
        );
        dl_engine.evict_tenant_cache(tenant);
        drop(held_bg_permits);
        assert!(!blocked_prewarm.await);
        assert_eq!(
            paused_meta
                .snapshot_calls
                .load(std::sync::atomic::Ordering::SeqCst),
            0,
            "evicted prewarm unblocked from background queue must not call metadata.snapshot"
        );
        assert_eq!(
            counting_blobs
                .gets
                .load(std::sync::atomic::Ordering::SeqCst),
            0
        );

        // 3b. Direct engine eviction during blocked `Metadata::snapshot` prevents cache fill.
        paused_meta
            .snapshot_entered
            .store(0, std::sync::atomic::Ordering::SeqCst);
        paused_meta
            .pause_snapshot
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let ev_before = dl_engine.current_index_eviction_epoch(&shard0);
        let prewarm_engine = Arc::clone(&dl_engine);
        let prewarm_shard = shard0.clone();
        let prewarm_task = tokio::spawn(async move {
            prewarm_engine
                .prewarm_index_from_storage_bounded(&prewarm_shard, Some(ev_before))
                .await
        });
        while paused_meta
            .snapshot_entered
            .load(std::sync::atomic::Ordering::SeqCst)
            == 0
        {
            tokio::task::yield_now().await;
        }
        dl_engine.evict_tenant_cache(tenant);
        paused_meta
            .pause_snapshot
            .store(false, std::sync::atomic::Ordering::SeqCst);
        paused_meta.snapshot_release.notify_waiters();
        assert!(!prewarm_task.await.unwrap());
        assert_eq!(
            counting_blobs
                .gets
                .load(std::sync::atomic::Ordering::SeqCst),
            0,
            "evicted prewarm must exit before reading or caching checkpoint blobs"
        );

        // 3c. Physical index retirement during blocked `Metadata::snapshot` fences both
        //     startup (`prewarm_index_from_storage`) and bounded prewarm without bumping tenant epoch.
        paused_meta
            .snapshot_entered
            .store(0, std::sync::atomic::Ordering::SeqCst);
        paused_meta
            .pause_snapshot
            .store(true, std::sync::atomic::Ordering::SeqCst);
        counting_blobs
            .gets
            .store(0, std::sync::atomic::Ordering::SeqCst);
        let idx_ep_3c = dl_engine.current_index_eviction_epoch(&shard0);
        let startup_prewarm_task = tokio::spawn({
            let engine = Arc::clone(&dl_engine);
            let shard = shard0.clone();
            async move { engine.prewarm_index_from_storage(&shard).await }
        });
        let bounded_prewarm_task = tokio::spawn({
            let engine = Arc::clone(&dl_engine);
            let shard = shard0.clone();
            async move {
                engine
                    .prewarm_index_from_storage_bounded(&shard, Some(idx_ep_3c))
                    .await
            }
        });
        for _ in 0..1024 {
            if paused_meta
                .snapshot_entered
                .load(std::sync::atomic::Ordering::SeqCst)
                >= 2
            {
                break;
            }
            tokio::task::yield_now().await;
        }
        assert!(
            paused_meta
                .snapshot_entered
                .load(std::sync::atomic::Ordering::SeqCst)
                >= 2,
            "both startup and bounded prewarms must enter metadata.snapshot gate"
        );
        let tenant_ep_3c = dl_engine.current_tenant_eviction_epoch(tenant);
        dl_engine.evict_retired_physical_index_cache(&shard0);
        assert_eq!(
            dl_engine.current_tenant_eviction_epoch(tenant),
            tenant_ep_3c,
            "physical prewarm retirement must not bump tenant eviction epoch"
        );
        paused_meta
            .pause_snapshot
            .store(false, std::sync::atomic::Ordering::SeqCst);
        paused_meta.snapshot_release.notify_waiters();
        assert!(!startup_prewarm_task.await.unwrap());
        assert!(!bounded_prewarm_task.await.unwrap());
        assert_eq!(
            counting_blobs
                .gets
                .load(std::sync::atomic::Ordering::SeqCst),
            0,
            "physically retired startup and bounded prewarms must abort before reading blobs"
        );

        // 3d. Publish-triggered prewarm captures physical index epoch before background
        //     admission and aborts if retired between admission and tracker registration or
        //     between tracker registration and spawn.
        {
            let pub_engine = Arc::new(
                Engine::with_limits(
                    paused_meta.clone(),
                    counting_blobs.clone(),
                    crate::engine::EngineLimits {
                        background_operations: 4,
                        ..crate::engine::EngineLimits::default()
                    },
                )
                .unwrap()
                .with_checkpoint_cache(8 * 1024 * 1024)
                .with_centroid_blocks(true)
                .with_prewarm_on_publish(true),
            );
            let snap = crate::metadata::Metadata::snapshot(paused_meta.as_ref(), &shard0)
                .await
                .unwrap();
            let pub_manifest = snap
                .manifest
                .expect("shard0 checkpoint manifest must exist");
            counting_blobs
                .gets
                .store(0, std::sync::atomic::Ordering::SeqCst);

            let tenant_ep_before_adm = pub_engine.current_tenant_eviction_epoch(tenant);
            let mut adm_retired = false;
            pub_engine.maybe_prewarm_published_with_hooks_for_test(
                &shard0,
                &snap.schema,
                &pub_manifest,
                || {
                    pub_engine.evict_retired_physical_index_cache(&shard0);
                    adm_retired = true;
                },
                || {
                    panic!("tracker registration must not run after pre-tracker retirement");
                },
            );
            assert!(adm_retired);
            assert_eq!(
                pub_engine.current_tenant_eviction_epoch(tenant),
                tenant_ep_before_adm
            );
            pub_engine.wait_for_prewarm_for_test(&shard0).await;
            assert_eq!(
                counting_blobs
                    .gets
                    .load(std::sync::atomic::Ordering::SeqCst),
                0
            );

            let tenant_ep_before_trk = pub_engine.current_tenant_eviction_epoch(tenant);
            let mut trk_retired = false;
            pub_engine.maybe_prewarm_published_with_hooks_for_test(
                &shard0,
                &snap.schema,
                &pub_manifest,
                || {},
                || {
                    pub_engine.evict_retired_physical_index_cache(&shard0);
                    trk_retired = true;
                },
            );
            assert!(trk_retired);
            assert_eq!(
                pub_engine.current_tenant_eviction_epoch(tenant),
                tenant_ep_before_trk
            );
            pub_engine.wait_for_prewarm_for_test(&shard0).await;
            assert_eq!(
                counting_blobs
                    .gets
                    .load(std::sync::atomic::Ordering::SeqCst),
                0
            );
        }

        // 4a. Real production panic inside spawned warm hint cleans up guard, releases permit, and retries cleanly.
        let key_dl = IndexCacheKey(tenant.into(), "ns-deadline".into(), "default".into());
        paused_meta
            .panic_on_snapshot
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let panic_outcome = dl_api.trigger_cache_warm_hint_fenced(Arc::clone(&sharded_rec), None);
        assert_eq!(panic_outcome.status, CacheWarmStatus::Accepted);
        dl_api
            .wait_for_warm_hint(tenant, "ns-deadline", "default")
            .await;
        assert!(
            dl_api
                .warm_hint_tracker
                .lock()
                .unwrap()
                .in_flight
                .is_empty()
        );
        assert!(
            dl_api
                .warm_hint_tracker
                .lock()
                .unwrap()
                .recent
                .peek(&key_dl)
                .is_none(),
            "panicked warm hint task must not establish already_warm cooldown"
        );
        assert_eq!(
            dl_api.warm_hint_sem.available_permits(),
            MAX_CONCURRENT_WARM_HINTS
        );
        paused_meta
            .panic_on_snapshot
            .store(false, std::sync::atomic::Ordering::SeqCst);

        // 4b. Production `WARM_HINT_TASK_DEADLINE` (30s < 8 batches x 5s = 40s) expires at ~30s
        //     before all 32 shards can start and avoids cooldown.
        paused_meta
            .snapshot_entered
            .store(0, std::sync::atomic::Ordering::SeqCst);
        paused_meta
            .pause_snapshot
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let deadline_start = tokio::time::Instant::now();
        let dl_outcome = dl_api.trigger_cache_warm_hint_fenced(Arc::clone(&sharded_rec), None);
        assert_eq!(dl_outcome.status, CacheWarmStatus::Accepted);
        assert_eq!(dl_outcome.shards_scheduled, MAX_WARM_HINT_SHARDS);
        dl_api
            .wait_for_warm_hint(tenant, "ns-deadline", "default")
            .await;
        let deadline_elapsed = deadline_start.elapsed();
        let entered = paused_meta
            .snapshot_entered
            .load(std::sync::atomic::Ordering::SeqCst);
        paused_meta
            .pause_snapshot
            .store(false, std::sync::atomic::Ordering::SeqCst);
        paused_meta.snapshot_release.notify_waiters();
        assert!(
            deadline_elapsed >= WARM_HINT_TASK_DEADLINE
                && deadline_elapsed < WARM_HINT_TASK_DEADLINE + std::time::Duration::from_secs(2),
            "expected expiry at production WARM_HINT_TASK_DEADLINE ({:?}), got {:?}",
            WARM_HINT_TASK_DEADLINE,
            deadline_elapsed
        );
        assert!(
            entered > 0 && entered < MAX_WARM_HINT_SHARDS,
            "expected deadline to abort remaining batches before all 32 shards entered (entered={entered})"
        );
        assert!(
            dl_api
                .warm_hint_tracker
                .lock()
                .unwrap()
                .in_flight
                .is_empty()
        );
        assert!(
            dl_api
                .warm_hint_tracker
                .lock()
                .unwrap()
                .recent
                .peek(&key_dl)
                .is_none()
        );
        assert_eq!(
            dl_api.warm_hint_sem.available_permits(),
            MAX_CONCURRENT_WARM_HINTS
        );

        // 5. Sharded global-tree fencing & error propagation:
        // 5a. Direct engine eviction during paused global-tree refresh aborts publication & shard prewarm.
        dl_api.evict_tenant_cache(tenant);
        paused_meta
            .snapshot_calls
            .store(0, std::sync::atomic::Ordering::SeqCst);
        counting_blobs
            .gets
            .store(0, std::sync::atomic::Ordering::SeqCst);
        counting_blobs
            .global_tree_head_entered
            .store(0, std::sync::atomic::Ordering::SeqCst);
        counting_blobs
            .pause_global_tree_head
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let gt_ev_outcome = dl_api.trigger_cache_warm_hint_fenced(Arc::clone(&sharded_rec), None);
        assert_eq!(gt_ev_outcome.status, CacheWarmStatus::Accepted);
        while counting_blobs
            .global_tree_head_entered
            .load(std::sync::atomic::Ordering::SeqCst)
            == 0
        {
            tokio::task::yield_now().await;
        }
        dl_engine.evict_tenant_cache(tenant);
        counting_blobs
            .pause_global_tree_head
            .store(false, std::sync::atomic::Ordering::SeqCst);
        counting_blobs.global_tree_head_release.notify_waiters();
        dl_api
            .wait_for_warm_hint(tenant, "ns-deadline", "default")
            .await;
        assert!(
            !dl_api
                .global_tree_cache
                .read()
                .unwrap()
                .entries
                .contains_key(&(tenant, sharded_rec.id.index.as_str()) as &dyn GlobalTreeKeyRef),
            "direct eviction during global-tree refresh must block global-tree cache publication"
        );
        // Verify epoch-tagged global-tree cache entries are also invalidated on direct engine eviction.
        let stale_ev = dl_engine.current_tenant_eviction_epoch(tenant);
        dl_api.global_tree_cache.write().unwrap().insert(
            GlobalTreeKey(tenant.into(), sharded_rec.id.index.clone()),
            None,
            tokio::time::Instant::now(),
            stale_ev,
        );
        assert!(
            dl_api
                .global_tree_cache
                .read()
                .unwrap()
                .get(
                    &(tenant, sharded_rec.id.index.as_str()),
                    tokio::time::Instant::now(),
                    stale_ev
                )
                .is_some()
        );
        dl_engine.evict_tenant_cache(tenant);
        assert!(
            dl_api
                .global_tree_cache
                .read()
                .unwrap()
                .get(
                    &(tenant, sharded_rec.id.index.as_str()),
                    tokio::time::Instant::now(),
                    dl_engine.current_tenant_eviction_epoch(tenant)
                )
                .is_none(),
            "stale eviction_epoch entry in global_tree_cache must be rejected after engine eviction"
        );
        assert_eq!(
            paused_meta
                .snapshot_calls
                .load(std::sync::atomic::Ordering::SeqCst),
            0,
            "evicted global-tree refresh must stop before scheduling shard prewarms"
        );
        assert!(
            dl_api
                .warm_hint_tracker
                .lock()
                .unwrap()
                .recent
                .peek(&key_dl)
                .is_none()
        );

        // 5b. Failing global-tree read prevents `already_warm` even when all shards warm cleanly;
        //     once global-tree read recovers, retry warms and establishes `already_warm`.
        dl_api.evict_tenant_cache(tenant);
        counting_blobs
            .fail_global_tree_head
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let gt_err_outcome = dl_api.trigger_cache_warm_hint_fenced(Arc::clone(&sharded_rec), None);
        assert_eq!(gt_err_outcome.status, CacheWarmStatus::Accepted);
        dl_api
            .wait_for_warm_hint(tenant, "ns-deadline", "default")
            .await;
        assert!(
            dl_api
                .warm_hint_tracker
                .lock()
                .unwrap()
                .recent
                .peek(&key_dl)
                .is_none(),
            "failed global-tree read must prevent already_warm cooldown"
        );

        // 5c. Explicit 5s global-tree read timeout prevents `already_warm` cooldown even when
        //     shard prewarms proceed cleanly afterward.
        dl_api.evict_tenant_cache(tenant);
        counting_blobs
            .fail_global_tree_head
            .store(false, std::sync::atomic::Ordering::SeqCst);
        counting_blobs
            .pause_global_tree_head
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let gt_to_start = tokio::time::Instant::now();
        let gt_to_outcome = dl_api.trigger_cache_warm_hint_fenced(Arc::clone(&sharded_rec), None);
        assert_eq!(gt_to_outcome.status, CacheWarmStatus::Accepted);
        dl_api
            .wait_for_warm_hint(tenant, "ns-deadline", "default")
            .await;
        let gt_to_elapsed = gt_to_start.elapsed();
        counting_blobs
            .pause_global_tree_head
            .store(false, std::sync::atomic::Ordering::SeqCst);
        counting_blobs.global_tree_head_release.notify_waiters();
        assert!(
            gt_to_elapsed >= std::time::Duration::from_secs(5)
                && gt_to_elapsed < WARM_HINT_TASK_DEADLINE,
            "expected global-tree 5s timeout before task deadline, got {gt_to_elapsed:?}"
        );
        assert!(
            dl_api
                .warm_hint_tracker
                .lock()
                .unwrap()
                .recent
                .peek(&key_dl)
                .is_none(),
            "5s global-tree timeout must prevent already_warm cooldown"
        );

        let gt_ok_outcome = dl_api.trigger_cache_warm_hint_fenced(Arc::clone(&sharded_rec), None);
        assert_eq!(gt_ok_outcome.status, CacheWarmStatus::Accepted);
        dl_api
            .wait_for_warm_hint(tenant, "ns-deadline", "default")
            .await;
        assert_eq!(
            dl_api
                .trigger_cache_warm_hint_fenced(Arc::clone(&sharded_rec), None)
                .status,
            CacheWarmStatus::AlreadyWarm
        );

        // 6. Small-budget cache admission rejection does not establish `already_warm` cooldown
        //    (tested for both centroid RAM cache and base lexical RAM cache).
        let tc_meta = Arc::new(crate::metadata::memory::MemoryMetadata::default());
        let tc_blobs = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let tiny_centroid_engine = Arc::new(
            Engine::new(tc_meta.clone(), tc_blobs)
                .with_checkpoint_cache(8 * 1024 * 1024)
                .with_per_tenant_cache_budget(64)
                .with_centroid_blocks(true),
        );
        let tiny_centroid_catalog = Arc::new(crate::catalog::MemoryCatalog::new(tc_meta));
        let tiny_centroid_api = Arc::new(
            Api::new(
                Arc::clone(&tiny_centroid_engine),
                tiny_centroid_catalog.clone(),
                ApiConfig {
                    region: "us-west-2".into(),
                    account_id: "123456789012".into(),
                    writer_owner: "tiny-centroid-test".into(),
                },
            )
            .unwrap(),
        );
        tiny_centroid_catalog
            .create_bucket(tenant, "ns-tiny-centroid")
            .await
            .unwrap();
        let tiny_c_rec = Arc::new(
            tiny_centroid_catalog
                .create_sharded_index_with_routing(
                    tenant,
                    "ns-tiny-centroid",
                    "default",
                    &crate::model::IndexSchema {
                        version: crate::model::FORMAT_VERSION,
                        dimension: 2,
                        metric: crate::model::Metric::Cosine,
                    },
                    Vec::new(),
                    1,
                    crate::catalog::ShardRouting::KeyHash,
                )
                .await
                .unwrap(),
        );
        let tiny_c_shard = tiny_c_rec.effective_shards()[0].clone();
        let tiny_c_w = tiny_centroid_engine
            .claim_writer(&dl_principal, &tiny_c_shard, "tc-w")
            .await
            .unwrap();
        tiny_centroid_engine
            .apply(
                &dl_principal,
                &tiny_c_shard,
                &tiny_c_w,
                "tc-put",
                vec![Mutation::Upsert {
                    document: crate::model::Document {
                        key: "k-tc".into(),
                        vector: vec![1.0, 0.0],
                        metadata: Default::default(),
                        text: None,
                    },
                }],
            )
            .await
            .unwrap();
        tiny_centroid_engine
            .checkpoint(&dl_principal, &tiny_c_shard, &tiny_c_w, 0)
            .await
            .unwrap();
        tiny_centroid_engine.evict_tenant_cache(tenant);
        assert_eq!(
            tiny_centroid_api
                .trigger_cache_warm_hint_fenced(Arc::clone(&tiny_c_rec), None)
                .status,
            CacheWarmStatus::Accepted
        );
        tiny_centroid_api
            .wait_for_warm_hint(tenant, "ns-tiny-centroid", "default")
            .await;
        assert_eq!(
            tiny_centroid_api
                .trigger_cache_warm_hint_fenced(Arc::clone(&tiny_c_rec), None)
                .status,
            CacheWarmStatus::Accepted,
            "centroid budget rejection must not establish already_warm cooldown"
        );
        tiny_centroid_api
            .wait_for_warm_hint(tenant, "ns-tiny-centroid", "default")
            .await;

        #[cfg(feature = "lexical-search")]
        {
            let tl_meta = Arc::new(crate::metadata::memory::MemoryMetadata::default());
            let tl_blobs = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
                object_store::memory::InMemory::new(),
            )));
            let tiny_lex_engine = Arc::new(
                Engine::new(tl_meta.clone(), tl_blobs)
                    .with_vector_only_checkpoints(true)
                    .with_checkpoint_cache(8 * 1024 * 1024)
                    .with_centroid_blocks(true),
            );
            let tiny_lex_catalog = Arc::new(crate::catalog::MemoryCatalog::new(tl_meta));
            let tiny_lex_api = Arc::new(
                Api::new(
                    Arc::clone(&tiny_lex_engine),
                    tiny_lex_catalog.clone(),
                    ApiConfig {
                        region: "us-west-2".into(),
                        account_id: "123456789012".into(),
                        writer_owner: "tiny-lex-test".into(),
                    },
                )
                .unwrap(),
            );
            tiny_lex_catalog
                .create_bucket(tenant, "ns-tiny-lex")
                .await
                .unwrap();
            let tiny_l_rec = Arc::new(
                tiny_lex_catalog
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-tiny-lex",
                        "default",
                        &crate::model::IndexSchema {
                            version: crate::model::FORMAT_VERSION,
                            dimension: 2,
                            metric: crate::model::Metric::Cosine,
                        },
                        Vec::new(),
                        1,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );
            let tiny_l_shard = tiny_l_rec.effective_shards()[0].clone();
            let tiny_l_w = tiny_lex_engine
                .claim_writer(&dl_principal, &tiny_l_shard, "tl-w")
                .await
                .unwrap();
            tiny_lex_engine
                .apply(
                    &dl_principal,
                    &tiny_l_shard,
                    &tiny_l_w,
                    "tl-put",
                    vec![Mutation::Upsert {
                        document: crate::model::Document {
                            key: "k-tl".into(),
                            vector: vec![1.0, 0.0],
                            metadata: Default::default(),
                            text: Some("searchable lexical pack content".into()),
                        },
                    }],
                )
                .await
                .unwrap();
            tiny_lex_engine
                .checkpoint(&dl_principal, &tiny_l_shard, &tiny_l_w, 0)
                .await
                .unwrap();
            tiny_lex_engine.evict_tenant_cache(tenant);
            tiny_lex_engine.set_base_text_index_cache_max_bytes_for_test(1);
            assert_eq!(
                tiny_lex_api
                    .trigger_cache_warm_hint_fenced(Arc::clone(&tiny_l_rec), None)
                    .status,
                CacheWarmStatus::Accepted
            );
            tiny_lex_api
                .wait_for_warm_hint(tenant, "ns-tiny-lex", "default")
                .await;
            assert_eq!(
                tiny_lex_api
                    .trigger_cache_warm_hint_fenced(Arc::clone(&tiny_l_rec), None)
                    .status,
                CacheWarmStatus::Accepted,
                "lexical RAM cache budget rejection must not establish already_warm cooldown"
            );
            tiny_lex_api
                .wait_for_warm_hint(tenant, "ns-tiny-lex", "default")
                .await;
        }

        // 7a. Direct engine eviction supersedes an active blocked warm flight cleanly:
        //     replacement hint returns `Accepted` (not `InFlight`) and aborts the fenced flight.
        dl_api.evict_tenant_cache(tenant);
        paused_meta
            .snapshot_entered
            .store(0, std::sync::atomic::Ordering::SeqCst);
        paused_meta
            .pause_snapshot
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let first_act = dl_api.trigger_cache_warm_hint_fenced(Arc::clone(&sharded_rec), None);
        assert_eq!(first_act.status, CacheWarmStatus::Accepted);
        while paused_meta
            .snapshot_entered
            .load(std::sync::atomic::Ordering::SeqCst)
            == 0
        {
            tokio::task::yield_now().await;
        }
        let mut first_done = dl_api
            .subscribe_warm_hint_done(tenant, "ns-deadline", "default")
            .expect("first warm flight must be registered in_flight");
        dl_engine.evict_tenant_cache(tenant);
        let replacement_act = dl_api.trigger_cache_warm_hint_fenced(Arc::clone(&sharded_rec), None);
        assert_eq!(
            replacement_act.status,
            CacheWarmStatus::Accepted,
            "direct engine eviction must supersede fenced in-flight warm hint rather than returning InFlight"
        );
        tokio::time::timeout(
            std::time::Duration::from_secs(2),
            first_done.wait_for(|done| *done),
        )
        .await
        .expect("superseded flight must drop and signal done without waiting on unpaused read")
        .expect("superseded watch channel must signal completion");
        paused_meta
            .pause_snapshot
            .store(false, std::sync::atomic::Ordering::SeqCst);
        paused_meta.snapshot_release.notify_waiters();
        dl_api
            .wait_for_warm_hint(tenant, "ns-deadline", "default")
            .await;
        assert_eq!(
            dl_api
                .trigger_cache_warm_hint_fenced(Arc::clone(&sharded_rec), None)
                .status,
            CacheWarmStatus::AlreadyWarm
        );

        // 7b. Namespace replacement invalidates `index_cache` atomically with `index_cache_epoch`
        //     bump before evicting shards, preventing a concurrent hint inside the invalidation
        //     window from reading or scheduling the stale physical index.
        let cached_stale = dl_api
            .lookup_read_index(tenant, "ns-deadline", "default")
            .await
            .unwrap();
        let pre_repl_idx_ep = dl_api.index_cache_epoch.load(Ordering::Acquire);
        let pre_repl_ev_ep = dl_engine.current_tenant_eviction_epoch(tenant);
        dl_catalog
            .delete_index(tenant, "ns-deadline", "default")
            .await
            .unwrap();
        let replacement_rec = Arc::new(
            dl_catalog
                .create_sharded_index_with_routing(
                    tenant,
                    "ns-deadline",
                    "default",
                    &crate::model::IndexSchema {
                        version: crate::model::FORMAT_VERSION,
                        dimension: 2,
                        metric: crate::model::Metric::Cosine,
                    },
                    Vec::new(),
                    MAX_WARM_HINT_SHARDS,
                    crate::catalog::ShardRouting::KeyHash,
                )
                .await
                .unwrap(),
        );
        assert_ne!(cached_stale.id, replacement_rec.id);
        let mut saw_invalidated_window = false;
        let (refreshed, changed) = dl_api
            .refresh_cached_read_index_with_hook(
                tenant,
                "ns-deadline",
                "default",
                &cached_stale,
                || {
                    saw_invalidated_window = true;
                    assert!(
                        dl_api
                            .index_cache
                            .read()
                            .unwrap()
                            .get(
                                &(tenant, "ns-deadline", "default"),
                                tokio::time::Instant::now()
                            )
                            .is_none(),
                        "stale cached index must already be invalidated right after epoch bump"
                    );
                    assert_eq!(
                        dl_api
                            .trigger_cache_warm_hint_fenced(
                                Arc::clone(&cached_stale),
                                Some((pre_repl_idx_ep, pre_repl_ev_ep)),
                            )
                            .status,
                        CacheWarmStatus::Skipped,
                        "concurrent hint for stale physical index inside replacement window must skip"
                    );
                },
            )
            .await
            .unwrap();
        assert!(saw_invalidated_window);
        assert!(changed);
        assert_eq!(refreshed.id, replacement_rec.id);
        let post_refresh = dl_api
            .lookup_read_index(tenant, "ns-deadline", "default")
            .await
            .unwrap();
        assert_eq!(post_refresh.id, replacement_rec.id);

        // 7c. Delayed hint across TTL expiry (both expired-in-cache and pruned-before-fill)
        //     cannot supersede an active replacement physical-index warm flight.
        for prune_before_replacement_lookup in [false, true] {
            dl_api.evict_tenant_cache(tenant);
            paused_meta
                .pause_snapshot
                .store(false, std::sync::atomic::Ordering::SeqCst);
            let old_rec = dl_api
                .lookup_read_index(tenant, "ns-deadline", "default")
                .await
                .unwrap();
            let old_idx_ep = dl_api.index_cache_epoch.load(Ordering::Acquire);
            let old_ev_ep = dl_engine.current_tenant_eviction_epoch(tenant);
            if prune_before_replacement_lookup {
                dl_api
                    .index_cache
                    .write()
                    .unwrap()
                    .invalidate(tenant, "ns-deadline", "default");
            } else {
                tokio::time::advance(INDEX_RECORD_CACHE_TTL + std::time::Duration::from_secs(1))
                    .await;
            }
            dl_catalog
                .delete_index(tenant, "ns-deadline", "default")
                .await
                .unwrap();
            let new_rec = Arc::new(
                dl_catalog
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-deadline",
                        "default",
                        &crate::model::IndexSchema {
                            version: crate::model::FORMAT_VERSION,
                            dimension: 2,
                            metric: crate::model::Metric::Cosine,
                        },
                        Vec::new(),
                        MAX_WARM_HINT_SHARDS,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );
            assert_ne!(old_rec.id, new_rec.id);
            paused_meta
                .snapshot_entered
                .store(0, std::sync::atomic::Ordering::SeqCst);
            paused_meta
                .pause_snapshot
                .store(true, std::sync::atomic::Ordering::SeqCst);
            let hint_b = dl_api
                .hint_cache_warm_lookup_and_trigger(tenant, "ns-deadline", "default")
                .await
                .unwrap();
            assert_eq!(hint_b.status, CacheWarmStatus::Accepted);
            while paused_meta
                .snapshot_entered
                .load(std::sync::atomic::Ordering::SeqCst)
                == 0
            {
                tokio::task::yield_now().await;
            }
            let new_flight_epoch = dl_api
                .warm_hint_tracker
                .lock()
                .unwrap()
                .in_flight
                .get(&(tenant, "ns-deadline", "default") as &dyn IndexKeyRef)
                .unwrap()
                .epoch;
            assert_eq!(
                dl_api
                    .trigger_cache_warm_hint_fenced(
                        Arc::clone(&old_rec),
                        Some((old_idx_ep, old_ev_ep)),
                    )
                    .status,
                CacheWarmStatus::Skipped
            );
            assert_eq!(
                dl_api
                    .trigger_cache_warm_hint_fenced(Arc::clone(&old_rec), None)
                    .status,
                CacheWarmStatus::Skipped,
                "stale physical index must never supersede newer physical flight"
            );
            assert!(
                dl_api
                    .warm_hint_tracker
                    .lock()
                    .unwrap()
                    .is_flight_current(&key_dl, new_flight_epoch),
                "delayed stale hint must leave newer physical flight intact"
            );
            // Extend with both A and B pruned from index_cache (no epoch advance):
            // delayed registration for A carrying expected epochs must still skip.
            dl_api
                .index_cache
                .write()
                .unwrap()
                .invalidate(tenant, "ns-deadline", "default");
            let cur_idx_ep = dl_api.index_cache_epoch.load(Ordering::Acquire);
            let cur_ev_ep = dl_engine.current_tenant_eviction_epoch(tenant);
            assert_eq!(
                dl_api
                    .trigger_cache_warm_hint_fenced(
                        Arc::clone(&old_rec),
                        Some((old_idx_ep, old_ev_ep)),
                    )
                    .status,
                CacheWarmStatus::Skipped,
                "delayed registration with old epochs must skip when both records are pruned"
            );
            assert_eq!(
                dl_api
                    .trigger_cache_warm_hint_fenced(
                        Arc::clone(&old_rec),
                        Some((cur_idx_ep, cur_ev_ep)),
                    )
                    .status,
                CacheWarmStatus::Skipped,
                "fenced registration for pruned key must skip even under current epochs"
            );
            assert!(
                dl_api
                    .warm_hint_tracker
                    .lock()
                    .unwrap()
                    .is_flight_current(&key_dl, new_flight_epoch),
                "pruned-cache fence must leave newer physical flight intact"
            );
            paused_meta
                .pause_snapshot
                .store(false, std::sync::atomic::Ordering::SeqCst);
            paused_meta.snapshot_release.notify_waiters();
            dl_api
                .wait_for_warm_hint(tenant, "ns-deadline", "default")
                .await;
            assert_eq!(
                dl_api
                    .trigger_cache_warm_hint_fenced(Arc::clone(&new_rec), None)
                    .status,
                CacheWarmStatus::AlreadyWarm
            );
        }

        // 7d. Delayed obsolete catalog lookup A completing after invalidation + replacement B
        //     must not evict B or abort B's active warm flight.
        struct DelayedGetIndexCatalog {
            inner: Arc<crate::catalog::MemoryCatalog>,
            pending_gate: std::sync::Mutex<Option<crate::api::query_capacity_tests::CatalogGate>>,
        }

        #[async_trait::async_trait]
        impl crate::catalog::Catalog for DelayedGetIndexCatalog {
            async fn create_bucket(
                &self,
                tenant: &str,
                name: &str,
            ) -> crate::catalog::CatalogResult<crate::catalog::BucketRecord> {
                self.inner.create_bucket(tenant, name).await
            }

            async fn get_bucket(
                &self,
                tenant: &str,
                name: &str,
            ) -> crate::catalog::CatalogResult<crate::catalog::BucketRecord> {
                self.inner.get_bucket(tenant, name).await
            }

            async fn list_buckets(
                &self,
                tenant: &str,
                request: crate::catalog::ListRequest<'_>,
            ) -> crate::catalog::CatalogResult<crate::catalog::Page<crate::catalog::BucketRecord>>
            {
                self.inner.list_buckets(tenant, request).await
            }

            async fn create_index(
                &self,
                tenant: &str,
                bucket: &str,
                name: &str,
                schema: &crate::model::IndexSchema,
            ) -> crate::catalog::CatalogResult<IndexRecord> {
                self.inner.create_index(tenant, bucket, name, schema).await
            }

            async fn get_index(
                &self,
                tenant: &str,
                bucket: &str,
                name: &str,
            ) -> crate::catalog::CatalogResult<IndexRecord> {
                let result = self.inner.get_index(tenant, bucket, name).await;
                let gate = self.pending_gate.lock().unwrap().take();
                if let Some((entered_tx, release_rx)) = gate {
                    let _ = entered_tx.send(());
                    let _ = release_rx.await;
                }
                result
            }

            async fn list_indexes(
                &self,
                tenant: &str,
                bucket: &str,
                request: crate::catalog::ListRequest<'_>,
            ) -> crate::catalog::CatalogResult<crate::catalog::Page<IndexRecord>> {
                self.inner.list_indexes(tenant, bucket, request).await
            }
        }

        {
            let delayed_meta = Arc::new(PausedSnapshotMetadata {
                inner: crate::metadata::memory::MemoryMetadata::new(),
                snapshot_calls: std::sync::atomic::AtomicUsize::new(0),
                snapshot_entered: std::sync::atomic::AtomicUsize::new(0),
                pause_snapshot: std::sync::atomic::AtomicBool::new(false),
                panic_on_snapshot: std::sync::atomic::AtomicBool::new(false),
                snapshot_release: tokio::sync::Notify::new(),
            });
            let delayed_blobs = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
                object_store::memory::InMemory::new(),
            )));
            let delayed_engine = Arc::new(
                Engine::with_limits(
                    delayed_meta.clone(),
                    delayed_blobs,
                    crate::engine::EngineLimits {
                        background_operations: 4,
                        ..crate::engine::EngineLimits::default()
                    },
                )
                .unwrap()
                .with_checkpoint_cache(8 * 1024 * 1024)
                .with_centroid_blocks(true),
            );
            let delayed_memory = Arc::new(crate::catalog::MemoryCatalog::new(delayed_meta.clone()));
            let delayed_gated = Arc::new(DelayedGetIndexCatalog {
                inner: Arc::clone(&delayed_memory),
                pending_gate: std::sync::Mutex::new(None),
            });
            let delayed_api = Arc::new(
                Api::new(
                    Arc::clone(&delayed_engine),
                    delayed_gated.clone(),
                    ApiConfig {
                        region: "us-west-2".into(),
                        account_id: "123456789012".into(),
                        writer_owner: "warm-delayed-test".into(),
                    },
                )
                .unwrap(),
            );
            delayed_memory
                .create_bucket(tenant, "ns-delayed")
                .await
                .unwrap();
            let rec_a = Arc::new(
                delayed_memory
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-delayed",
                        "default",
                        &crate::model::IndexSchema {
                            version: crate::model::FORMAT_VERSION,
                            dimension: 2,
                            metric: crate::model::Metric::Cosine,
                        },
                        Vec::new(),
                        MAX_WARM_HINT_SHARDS,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );

            let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
            let (release_tx, release_rx) = tokio::sync::oneshot::channel();
            *delayed_gated.pending_gate.lock().unwrap() = Some((entered_tx, release_rx));
            let delayed_a = tokio::spawn({
                let api = Arc::clone(&delayed_api);
                async move {
                    api.hint_cache_warm_lookup_and_trigger(tenant, "ns-delayed", "default")
                        .await
                }
            });
            entered_rx.await.unwrap();

            delayed_memory
                .delete_index(tenant, "ns-delayed", "default")
                .await
                .unwrap();
            let rec_b = Arc::new(
                delayed_memory
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-delayed",
                        "default",
                        &crate::model::IndexSchema {
                            version: crate::model::FORMAT_VERSION,
                            dimension: 2,
                            metric: crate::model::Metric::Cosine,
                        },
                        Vec::new(),
                        MAX_WARM_HINT_SHARDS,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );
            assert_ne!(rec_a.id, rec_b.id);
            delayed_api.invalidate_cached_index(tenant, "ns-delayed", "default");

            delayed_meta
                .snapshot_entered
                .store(0, std::sync::atomic::Ordering::SeqCst);
            delayed_meta
                .pause_snapshot
                .store(true, std::sync::atomic::Ordering::SeqCst);
            let res_b = delayed_api
                .hint_cache_warm_lookup_and_trigger(tenant, "ns-delayed", "default")
                .await
                .unwrap();
            assert_eq!(res_b.status, CacheWarmStatus::Accepted);
            while delayed_meta
                .snapshot_entered
                .load(std::sync::atomic::Ordering::SeqCst)
                == 0
            {
                tokio::task::yield_now().await;
            }
            let key_delayed = IndexCacheKey(tenant.into(), "ns-delayed".into(), "default".into());
            let b_flight_epoch = delayed_api
                .warm_hint_tracker
                .lock()
                .unwrap()
                .in_flight
                .get(&(tenant, "ns-delayed", "default") as &dyn IndexKeyRef)
                .unwrap()
                .epoch;
            let b_idx_ep = delayed_api.index_cache_epoch.load(Ordering::Acquire);
            let b_ev_ep = delayed_engine.current_tenant_eviction_epoch(tenant);

            // Resume delayed lookup A after B is installed and warming.
            let _ = release_tx.send(());
            let delayed_res = delayed_a.await.unwrap().unwrap();
            assert_eq!(delayed_res.status, CacheWarmStatus::Skipped);
            assert_eq!(
                delayed_api
                    .index_cache
                    .read()
                    .unwrap()
                    .get(
                        &(tenant, "ns-delayed", "default"),
                        tokio::time::Instant::now(),
                    )
                    .map(|(r, _)| r.id.clone()),
                Some(rec_b.id.clone()),
                "obsolete catalog lookup A must not evict replacement B from index_cache"
            );
            assert_eq!(
                delayed_api.index_cache_epoch.load(Ordering::Acquire),
                b_idx_ep
            );
            assert_eq!(
                delayed_engine.current_tenant_eviction_epoch(tenant),
                b_ev_ep
            );
            assert!(
                delayed_api
                    .warm_hint_tracker
                    .lock()
                    .unwrap()
                    .is_flight_current(&key_delayed, b_flight_epoch),
                "obsolete catalog lookup A must not abort B's active warm flight"
            );

            delayed_meta
                .pause_snapshot
                .store(false, std::sync::atomic::Ordering::SeqCst);
            delayed_meta.snapshot_release.notify_waiters();
            delayed_api
                .wait_for_warm_hint(tenant, "ns-delayed", "default")
                .await;
            assert_eq!(
                delayed_api
                    .trigger_cache_warm_hint_fenced(Arc::clone(&rec_b), None)
                    .status,
                CacheWarmStatus::AlreadyWarm
            );
        }

        // 7e. Tenant eviction invalidates `index_cache` atomically with `index_cache_epoch`
        //     before engine eviction and tracker invalidation, preventing a hint from pairing an
        //     old cached record with post-eviction epochs.
        let cached_before = dl_api
            .lookup_read_index(tenant, "ns-deadline", "default")
            .await
            .unwrap();
        let pre_evict_idx_ep = dl_api.index_cache_epoch.load(Ordering::Acquire);
        let pre_evict_ev_ep = dl_engine.current_tenant_eviction_epoch(tenant);
        let mut saw_evict_hook = false;
        dl_api.evict_tenant_cache_with_hook(tenant, || {
            saw_evict_hook = true;
            assert!(
                dl_api
                    .index_cache
                    .read()
                    .unwrap()
                    .get(
                        &(tenant, "ns-deadline", "default"),
                        tokio::time::Instant::now(),
                    )
                    .is_none(),
                "index_cache entry must already be removed when index_cache_epoch advances"
            );
            let post_bump_idx_ep = dl_api.index_cache_epoch.load(Ordering::Acquire);
            assert!(post_bump_idx_ep > pre_evict_idx_ep);
            assert_eq!(
                dl_api
                    .trigger_cache_warm_hint_fenced(
                        Arc::clone(&cached_before),
                        Some((pre_evict_idx_ep, pre_evict_ev_ep)),
                    )
                    .status,
                CacheWarmStatus::Skipped
            );
            assert_eq!(
                dl_api
                    .trigger_cache_warm_hint_fenced(
                        Arc::clone(&cached_before),
                        Some((post_bump_idx_ep, pre_evict_ev_ep)),
                    )
                    .status,
                CacheWarmStatus::Skipped
            );
        });
        assert!(saw_evict_hook);
        assert!(
            dl_api
                .warm_hint_tracker
                .lock()
                .unwrap()
                .in_flight
                .keys()
                .all(|k| k.0 != tenant)
        );

        // 7f. Delayed background refresh for pruned record A must not evict or replace
        //     replacement B installed at the same index_cache_epoch.
        {
            let bg_meta = Arc::new(PausedSnapshotMetadata {
                inner: crate::metadata::memory::MemoryMetadata::new(),
                snapshot_calls: std::sync::atomic::AtomicUsize::new(0),
                snapshot_entered: std::sync::atomic::AtomicUsize::new(0),
                pause_snapshot: std::sync::atomic::AtomicBool::new(false),
                panic_on_snapshot: std::sync::atomic::AtomicBool::new(false),
                snapshot_release: tokio::sync::Notify::new(),
            });
            let bg_blobs = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
                object_store::memory::InMemory::new(),
            )));
            let bg_engine = Arc::new(
                Engine::with_limits(
                    bg_meta.clone(),
                    bg_blobs,
                    crate::engine::EngineLimits {
                        background_operations: 4,
                        ..crate::engine::EngineLimits::default()
                    },
                )
                .unwrap()
                .with_checkpoint_cache(8 * 1024 * 1024)
                .with_centroid_blocks(true),
            );
            let bg_memory = Arc::new(crate::catalog::MemoryCatalog::new(bg_meta.clone()));
            let bg_gated = Arc::new(DelayedGetIndexCatalog {
                inner: Arc::clone(&bg_memory),
                pending_gate: std::sync::Mutex::new(None),
            });
            let bg_api = Arc::new(
                Api::new(
                    Arc::clone(&bg_engine),
                    bg_gated.clone(),
                    ApiConfig {
                        region: "us-west-2".into(),
                        account_id: "123456789012".into(),
                        writer_owner: "warm-bg-stale-test".into(),
                    },
                )
                .unwrap(),
            );
            bg_memory
                .create_bucket(tenant, "ns-bg-stale")
                .await
                .unwrap();
            let rec_a = Arc::new(
                bg_memory
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-bg-stale",
                        "default",
                        &crate::model::IndexSchema {
                            version: crate::model::FORMAT_VERSION,
                            dimension: 2,
                            metric: crate::model::Metric::Cosine,
                        },
                        Vec::new(),
                        MAX_WARM_HINT_SHARDS,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );
            let cached_a = bg_api
                .lookup_read_index(tenant, "ns-bg-stale", "default")
                .await
                .unwrap();
            assert_eq!(cached_a.id, rec_a.id);

            tokio::time::advance(INDEX_RECORD_CACHE_TTL / 2 + std::time::Duration::from_secs(1))
                .await;
            let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
            let (release_tx, release_rx) = tokio::sync::oneshot::channel();
            *bg_gated.pending_gate.lock().unwrap() = Some((entered_tx, release_rx));
            let hit_a = bg_api
                .lookup_read_index(tenant, "ns-bg-stale", "default")
                .await
                .unwrap();
            assert_eq!(hit_a.id, rec_a.id);
            entered_rx.await.unwrap();

            // Prune A directly from index_cache without bumping index_cache_epoch.
            bg_api
                .index_cache
                .write()
                .unwrap()
                .invalidate(tenant, "ns-bg-stale", "default");
            bg_memory
                .delete_index(tenant, "ns-bg-stale", "default")
                .await
                .unwrap();
            let rec_b = Arc::new(
                bg_memory
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-bg-stale",
                        "default",
                        &crate::model::IndexSchema {
                            version: crate::model::FORMAT_VERSION,
                            dimension: 2,
                            metric: crate::model::Metric::Cosine,
                        },
                        Vec::new(),
                        MAX_WARM_HINT_SHARDS,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );
            assert_ne!(rec_a.id, rec_b.id);
            bg_meta
                .snapshot_entered
                .store(0, std::sync::atomic::Ordering::SeqCst);
            bg_meta
                .pause_snapshot
                .store(true, std::sync::atomic::Ordering::SeqCst);
            let res_b = bg_api
                .hint_cache_warm_lookup_and_trigger(tenant, "ns-bg-stale", "default")
                .await
                .unwrap();
            assert_eq!(res_b.status, CacheWarmStatus::Accepted);
            while bg_meta
                .snapshot_entered
                .load(std::sync::atomic::Ordering::SeqCst)
                == 0
            {
                tokio::task::yield_now().await;
            }
            let key_bg = IndexCacheKey(tenant.into(), "ns-bg-stale".into(), "default".into());
            let b_flight_epoch = bg_api
                .warm_hint_tracker
                .lock()
                .unwrap()
                .in_flight
                .get(&(tenant, "ns-bg-stale", "default") as &dyn IndexKeyRef)
                .unwrap()
                .epoch;
            let b_idx_ep = bg_api.index_cache_epoch.load(Ordering::Acquire);
            let b_ev_ep = bg_engine.current_tenant_eviction_epoch(tenant);

            // Resume delayed background refresh holding stale catalog result A.
            let _ = release_tx.send(());
            while !bg_api.index_cache_bg_inflight.lock().unwrap().is_empty() {
                tokio::task::yield_now().await;
            }
            assert_eq!(
                bg_api
                    .index_cache
                    .read()
                    .unwrap()
                    .get(
                        &(tenant, "ns-bg-stale", "default"),
                        tokio::time::Instant::now(),
                    )
                    .map(|(r, _)| r.id.clone()),
                Some(rec_b.id.clone()),
                "delayed bg refresh after pruning A must not replace B"
            );
            assert_eq!(bg_api.index_cache_epoch.load(Ordering::Acquire), b_idx_ep);
            assert_eq!(bg_engine.current_tenant_eviction_epoch(tenant), b_ev_ep);
            assert!(
                bg_api
                    .warm_hint_tracker
                    .lock()
                    .unwrap()
                    .is_flight_current(&key_bg, b_flight_epoch),
                "delayed bg refresh after pruning A must not abort B's warm flight"
            );
            bg_meta
                .pause_snapshot
                .store(false, std::sync::atomic::Ordering::SeqCst);
            bg_meta.snapshot_release.notify_waiters();
            bg_api
                .wait_for_warm_hint(tenant, "ns-bg-stale", "default")
                .await;
            assert_eq!(
                bg_api
                    .trigger_cache_warm_hint_fenced(Arc::clone(&rec_b), None)
                    .status,
                CacheWarmStatus::AlreadyWarm
            );
        }

        // 7g. Deferred replacement path leaves newer cache entry intact on lost epoch fence
        //     and on same-epoch intervening refill, while preserving replacement warm flights
        //     and tenant/global-tree epochs during retired-index cleanup.
        for bump_epoch_in_window in [true, false] {
            dl_api.evict_tenant_cache(tenant);
            paused_meta
                .pause_snapshot
                .store(false, std::sync::atomic::Ordering::SeqCst);
            let old_rec = dl_api
                .lookup_read_index(tenant, "ns-deadline", "default")
                .await
                .unwrap();
            dl_catalog
                .delete_index(tenant, "ns-deadline", "default")
                .await
                .unwrap();
            let intermediate_rec = Arc::new(
                dl_catalog
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-deadline",
                        "default",
                        &crate::model::IndexSchema {
                            version: crate::model::FORMAT_VERSION,
                            dimension: 2,
                            metric: crate::model::Metric::Cosine,
                        },
                        Vec::new(),
                        MAX_WARM_HINT_SHARDS,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );
            let mut distinct_c = (*intermediate_rec).clone();
            distinct_c.id.index = format!("{}-concurrent-c", intermediate_rec.id.index);
            let distinct_c = Arc::new(distinct_c);
            paused_meta
                .pause_snapshot
                .store(true, std::sync::atomic::Ordering::SeqCst);
            let mut c_flight_epoch = 0;
            let mut hook_ev_ep = 0;
            let mut hook_gt_ep = 0;
            let (_, changed) = dl_api
                .refresh_cached_read_index_with_hook(
                    tenant,
                    "ns-deadline",
                    "default",
                    &old_rec,
                    || {
                        if bump_epoch_in_window {
                            dl_api.index_cache_epoch.fetch_add(1, Ordering::AcqRel);
                        }
                        let hook_idx_ep = dl_api.index_cache_epoch.load(Ordering::Acquire);
                        hook_ev_ep = dl_engine.current_tenant_eviction_epoch(tenant);
                        hook_gt_ep = dl_api.global_tree_epoch.load(Ordering::Acquire);
                        dl_api.index_cache.write().unwrap().insert(
                            IndexCacheKey(tenant.into(), "ns-deadline".into(), "default".into()),
                            Arc::clone(&distinct_c),
                            tokio::time::Instant::now(),
                        );
                        let reg = dl_api.trigger_cache_warm_hint_fenced(
                            Arc::clone(&distinct_c),
                            Some((hook_idx_ep, hook_ev_ep)),
                        );
                        assert_eq!(reg.status, CacheWarmStatus::Accepted);
                        c_flight_epoch = dl_api
                            .warm_hint_tracker
                            .lock()
                            .unwrap()
                            .in_flight
                            .get(&(tenant, "ns-deadline", "default") as &dyn IndexKeyRef)
                            .unwrap()
                            .epoch;
                    },
                )
                .await
                .unwrap();
            assert!(changed);
            assert_eq!(
                dl_api
                    .index_cache
                    .read()
                    .unwrap()
                    .get(
                        &(tenant, "ns-deadline", "default"),
                        tokio::time::Instant::now(),
                    )
                    .map(|(r, _)| r.id.clone()),
                Some(distinct_c.id.clone()),
                "intervening refill during replacement window must never be invalidated or overwritten"
            );
            assert!(
                dl_api
                    .warm_hint_tracker
                    .lock()
                    .unwrap()
                    .is_flight_current(&key_dl, c_flight_epoch),
                "retired-index cleanup must preserve replacement warm flight"
            );
            assert_eq!(dl_engine.current_tenant_eviction_epoch(tenant), hook_ev_ep);
            assert_eq!(dl_api.global_tree_epoch.load(Ordering::Acquire), hook_gt_ep);
            paused_meta
                .pause_snapshot
                .store(false, std::sync::atomic::Ordering::SeqCst);
            paused_meta.snapshot_release.notify_waiters();
            dl_api
                .wait_for_warm_hint(tenant, "ns-deadline", "default")
                .await;
            assert_eq!(
                dl_api
                    .trigger_cache_warm_hint_fenced(Arc::clone(&distinct_c), None)
                    .status,
                CacheWarmStatus::AlreadyWarm
            );
        }

        // 7h. Delayed explicit `refresh_cached_read_index` (both Ok(changed) and Err(NotFound))
        //     must not invalidate newly installed B or cancel B's warm flight.
        {
            let rf_meta = Arc::new(PausedSnapshotMetadata {
                inner: crate::metadata::memory::MemoryMetadata::new(),
                snapshot_calls: std::sync::atomic::AtomicUsize::new(0),
                snapshot_entered: std::sync::atomic::AtomicUsize::new(0),
                pause_snapshot: std::sync::atomic::AtomicBool::new(false),
                panic_on_snapshot: std::sync::atomic::AtomicBool::new(false),
                snapshot_release: tokio::sync::Notify::new(),
            });
            let rf_blobs = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
                object_store::memory::InMemory::new(),
            )));
            let rf_engine = Arc::new(
                Engine::with_limits(
                    rf_meta.clone(),
                    rf_blobs,
                    crate::engine::EngineLimits {
                        background_operations: 4,
                        ..crate::engine::EngineLimits::default()
                    },
                )
                .unwrap()
                .with_checkpoint_cache(8 * 1024 * 1024)
                .with_centroid_blocks(true),
            );
            let rf_memory = Arc::new(crate::catalog::MemoryCatalog::new(rf_meta.clone()));
            let rf_gated = Arc::new(DelayedGetIndexCatalog {
                inner: Arc::clone(&rf_memory),
                pending_gate: std::sync::Mutex::new(None),
            });
            let rf_api = Arc::new(
                Api::new(
                    Arc::clone(&rf_engine),
                    rf_gated.clone(),
                    ApiConfig {
                        region: "us-west-2".into(),
                        account_id: "123456789012".into(),
                        writer_owner: "warm-refresh-race-test".into(),
                    },
                )
                .unwrap(),
            );

            // Sub-case (a): Ok(changed) refresh holding A2 while B installs and warms
            //              (both with B still resident and with B evicted by capacity).
            for evict_b_by_capacity in [false, true] {
                let ns_name = if evict_b_by_capacity {
                    "ns-refresh-cap"
                } else {
                    "ns-refresh-changed"
                };
                rf_memory.create_bucket(tenant, ns_name).await.unwrap();
                let a1 = Arc::new(
                    rf_memory
                        .create_sharded_index_with_routing(
                            tenant,
                            ns_name,
                            "default",
                            &crate::model::IndexSchema {
                                version: crate::model::FORMAT_VERSION,
                                dimension: 2,
                                metric: crate::model::Metric::Cosine,
                            },
                            Vec::new(),
                            MAX_WARM_HINT_SHARDS,
                            crate::catalog::ShardRouting::KeyHash,
                        )
                        .await
                        .unwrap(),
                );
                rf_memory
                    .delete_index(tenant, ns_name, "default")
                    .await
                    .unwrap();
                let a2 = Arc::new(
                    rf_memory
                        .create_sharded_index_with_routing(
                            tenant,
                            ns_name,
                            "default",
                            &crate::model::IndexSchema {
                                version: crate::model::FORMAT_VERSION,
                                dimension: 2,
                                metric: crate::model::Metric::Cosine,
                            },
                            Vec::new(),
                            MAX_WARM_HINT_SHARDS,
                            crate::catalog::ShardRouting::KeyHash,
                        )
                        .await
                        .unwrap(),
                );
                let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
                let (release_tx, release_rx) = tokio::sync::oneshot::channel();
                *rf_gated.pending_gate.lock().unwrap() = Some((entered_tx, release_rx));
                let delayed_rf = tokio::spawn({
                    let api = Arc::clone(&rf_api);
                    let stale = Arc::clone(&a1);
                    async move {
                        api.refresh_cached_read_index(tenant, ns_name, "default", &stale)
                            .await
                    }
                });
                entered_rx.await.unwrap();
                rf_memory
                    .delete_index(tenant, ns_name, "default")
                    .await
                    .unwrap();
                let rec_b = Arc::new(
                    rf_memory
                        .create_sharded_index_with_routing(
                            tenant,
                            ns_name,
                            "default",
                            &crate::model::IndexSchema {
                                version: crate::model::FORMAT_VERSION,
                                dimension: 2,
                                metric: crate::model::Metric::Cosine,
                            },
                            Vec::new(),
                            MAX_WARM_HINT_SHARDS,
                            crate::catalog::ShardRouting::KeyHash,
                        )
                        .await
                        .unwrap(),
                );
                assert_ne!(a2.id, rec_b.id);
                rf_api.invalidate_cached_index(tenant, ns_name, "default");
                rf_meta
                    .snapshot_entered
                    .store(0, std::sync::atomic::Ordering::SeqCst);
                rf_meta
                    .pause_snapshot
                    .store(true, std::sync::atomic::Ordering::SeqCst);
                let res_b = rf_api
                    .hint_cache_warm_lookup_and_trigger(tenant, ns_name, "default")
                    .await
                    .unwrap();
                assert_eq!(res_b.status, CacheWarmStatus::Accepted);
                while rf_meta
                    .snapshot_entered
                    .load(std::sync::atomic::Ordering::SeqCst)
                    == 0
                {
                    tokio::task::yield_now().await;
                }
                let key_rf = IndexCacheKey(tenant.into(), ns_name.into(), "default".into());
                let b_flight_epoch = rf_api
                    .warm_hint_tracker
                    .lock()
                    .unwrap()
                    .in_flight
                    .get(&(tenant, ns_name, "default") as &dyn IndexKeyRef)
                    .unwrap()
                    .epoch;
                let b_idx_ep = rf_api.index_cache_epoch.load(Ordering::Acquire);
                let b_ev_ep = rf_engine.current_tenant_eviction_epoch(tenant);
                if evict_b_by_capacity {
                    let mut cache = rf_api.index_cache.write().unwrap();
                    let dummy_now = tokio::time::Instant::now();
                    for i in 0..MAX_CACHED_INDEX_RECORDS {
                        cache.insert(
                            IndexCacheKey(tenant.into(), format!("rf-dummy-{i}"), "default".into()),
                            Arc::clone(&rec_b),
                            dummy_now,
                        );
                    }
                    assert!(
                        cache
                            .get(&(tenant, ns_name, "default"), dummy_now)
                            .is_none(),
                        "capacity pressure must evict B without bumping index_cache_epoch"
                    );
                }
                let _ = release_tx.send(());
                let _ = delayed_rf.await.unwrap().unwrap();
                let expected_cached = if evict_b_by_capacity {
                    None
                } else {
                    Some(rec_b.id.clone())
                };
                assert_eq!(
                    rf_api
                        .index_cache
                        .read()
                        .unwrap()
                        .get(&(tenant, ns_name, "default"), tokio::time::Instant::now())
                        .map(|(r, _)| r.id.clone()),
                    expected_cached
                );
                assert_eq!(rf_api.index_cache_epoch.load(Ordering::Acquire), b_idx_ep);
                assert_eq!(rf_engine.current_tenant_eviction_epoch(tenant), b_ev_ep);
                assert!(
                    rf_api
                        .warm_hint_tracker
                        .lock()
                        .unwrap()
                        .is_flight_current(&key_rf, b_flight_epoch)
                );
                rf_meta
                    .pause_snapshot
                    .store(false, std::sync::atomic::Ordering::SeqCst);
                rf_meta.snapshot_release.notify_waiters();
                rf_api.wait_for_warm_hint(tenant, ns_name, "default").await;
                assert_eq!(
                    rf_api
                        .trigger_cache_warm_hint_fenced(Arc::clone(&rec_b), None)
                        .status,
                    CacheWarmStatus::AlreadyWarm
                );
            }

            // Sub-case (b): Err(NotFound) refresh holding NotFound while B installs and warms.
            rf_memory
                .create_bucket(tenant, "ns-refresh-notfound")
                .await
                .unwrap();
            let old_nf = Arc::new(
                rf_memory
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-refresh-notfound",
                        "default",
                        &crate::model::IndexSchema {
                            version: crate::model::FORMAT_VERSION,
                            dimension: 2,
                            metric: crate::model::Metric::Cosine,
                        },
                        Vec::new(),
                        MAX_WARM_HINT_SHARDS,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );
            rf_memory
                .delete_index(tenant, "ns-refresh-notfound", "default")
                .await
                .unwrap();
            let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
            let (release_tx, release_rx) = tokio::sync::oneshot::channel();
            *rf_gated.pending_gate.lock().unwrap() = Some((entered_tx, release_rx));
            let delayed_nf = tokio::spawn({
                let api = Arc::clone(&rf_api);
                let stale = Arc::clone(&old_nf);
                async move {
                    api.refresh_cached_read_index(tenant, "ns-refresh-notfound", "default", &stale)
                        .await
                }
            });
            entered_rx.await.unwrap();
            let new_nf = Arc::new(
                rf_memory
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-refresh-notfound",
                        "default",
                        &crate::model::IndexSchema {
                            version: crate::model::FORMAT_VERSION,
                            dimension: 2,
                            metric: crate::model::Metric::Cosine,
                        },
                        Vec::new(),
                        MAX_WARM_HINT_SHARDS,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );
            rf_meta
                .snapshot_entered
                .store(0, std::sync::atomic::Ordering::SeqCst);
            rf_meta
                .pause_snapshot
                .store(true, std::sync::atomic::Ordering::SeqCst);
            let res_nf = rf_api
                .hint_cache_warm_lookup_and_trigger(tenant, "ns-refresh-notfound", "default")
                .await
                .unwrap();
            assert_eq!(res_nf.status, CacheWarmStatus::Accepted);
            while rf_meta
                .snapshot_entered
                .load(std::sync::atomic::Ordering::SeqCst)
                == 0
            {
                tokio::task::yield_now().await;
            }
            let key_nf = IndexCacheKey(
                tenant.into(),
                "ns-refresh-notfound".into(),
                "default".into(),
            );
            let nf_flight_epoch = rf_api
                .warm_hint_tracker
                .lock()
                .unwrap()
                .in_flight
                .get(&(tenant, "ns-refresh-notfound", "default") as &dyn IndexKeyRef)
                .unwrap()
                .epoch;
            let nf_idx_ep = rf_api.index_cache_epoch.load(Ordering::Acquire);
            let nf_ev_ep = rf_engine.current_tenant_eviction_epoch(tenant);
            let _ = release_tx.send(());
            assert!(delayed_nf.await.unwrap().is_err());
            assert_eq!(
                rf_api
                    .index_cache
                    .read()
                    .unwrap()
                    .get(
                        &(tenant, "ns-refresh-notfound", "default"),
                        tokio::time::Instant::now(),
                    )
                    .map(|(r, _)| r.id.clone()),
                Some(new_nf.id.clone())
            );
            assert_eq!(rf_api.index_cache_epoch.load(Ordering::Acquire), nf_idx_ep);
            assert_eq!(rf_engine.current_tenant_eviction_epoch(tenant), nf_ev_ep);
            assert!(
                rf_api
                    .warm_hint_tracker
                    .lock()
                    .unwrap()
                    .is_flight_current(&key_nf, nf_flight_epoch)
            );
            rf_meta
                .pause_snapshot
                .store(false, std::sync::atomic::Ordering::SeqCst);
            rf_meta.snapshot_release.notify_waiters();
            rf_api
                .wait_for_warm_hint(tenant, "ns-refresh-notfound", "default")
                .await;
            assert_eq!(
                rf_api
                    .trigger_cache_warm_hint_fenced(Arc::clone(&new_nf), None)
                    .status,
                CacheWarmStatus::AlreadyWarm
            );

            // Sub-case (c): Ok(unchanged) refresh holding A across B install + capacity eviction.
            rf_memory
                .create_bucket(tenant, "ns-refresh-unchanged")
                .await
                .unwrap();
            let same_a = Arc::new(
                rf_memory
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-refresh-unchanged",
                        "default",
                        &crate::model::IndexSchema {
                            version: crate::model::FORMAT_VERSION,
                            dimension: 2,
                            metric: crate::model::Metric::Cosine,
                        },
                        Vec::new(),
                        MAX_WARM_HINT_SHARDS,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );
            let _ = rf_api
                .lookup_read_index(tenant, "ns-refresh-unchanged", "default")
                .await
                .unwrap();
            let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
            let (release_tx, release_rx) = tokio::sync::oneshot::channel();
            *rf_gated.pending_gate.lock().unwrap() = Some((entered_tx, release_rx));
            let delayed_unchanged = tokio::spawn({
                let api = Arc::clone(&rf_api);
                let stale = Arc::clone(&same_a);
                async move {
                    api.refresh_cached_read_index(tenant, "ns-refresh-unchanged", "default", &stale)
                        .await
                }
            });
            entered_rx.await.unwrap();
            rf_memory
                .delete_index(tenant, "ns-refresh-unchanged", "default")
                .await
                .unwrap();
            let same_b = Arc::new(
                rf_memory
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-refresh-unchanged",
                        "default",
                        &crate::model::IndexSchema {
                            version: crate::model::FORMAT_VERSION,
                            dimension: 2,
                            metric: crate::model::Metric::Cosine,
                        },
                        Vec::new(),
                        MAX_WARM_HINT_SHARDS,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );
            rf_api.invalidate_cached_index(tenant, "ns-refresh-unchanged", "default");
            rf_meta
                .snapshot_entered
                .store(0, std::sync::atomic::Ordering::SeqCst);
            rf_meta
                .pause_snapshot
                .store(true, std::sync::atomic::Ordering::SeqCst);
            let res_same_b = rf_api
                .hint_cache_warm_lookup_and_trigger(tenant, "ns-refresh-unchanged", "default")
                .await
                .unwrap();
            assert_eq!(res_same_b.status, CacheWarmStatus::Accepted);
            while rf_meta
                .snapshot_entered
                .load(std::sync::atomic::Ordering::SeqCst)
                == 0
            {
                tokio::task::yield_now().await;
            }
            {
                let mut cache = rf_api.index_cache.write().unwrap();
                let dummy_now = tokio::time::Instant::now();
                for i in 0..MAX_CACHED_INDEX_RECORDS {
                    cache.insert(
                        IndexCacheKey(
                            tenant.into(),
                            format!("rf-unchanged-dummy-{i}"),
                            "default".into(),
                        ),
                        Arc::clone(&same_b),
                        dummy_now,
                    );
                }
                assert!(
                    cache
                        .get(&(tenant, "ns-refresh-unchanged", "default"), dummy_now)
                        .is_none()
                );
            }
            let _ = release_tx.send(());
            let (_, unchanged_flag) = delayed_unchanged.await.unwrap().unwrap();
            assert!(!unchanged_flag);
            assert!(
                rf_api
                    .index_cache
                    .read()
                    .unwrap()
                    .get(
                        &(tenant, "ns-refresh-unchanged", "default"),
                        tokio::time::Instant::now(),
                    )
                    .is_none(),
                "delayed unchanged refresh must not reinsert stale A after B was evicted by capacity"
            );
            rf_meta
                .pause_snapshot
                .store(false, std::sync::atomic::Ordering::SeqCst);
            rf_meta.snapshot_release.notify_waiters();
            rf_api
                .wait_for_warm_hint(tenant, "ns-refresh-unchanged", "default")
                .await;

            // Sub-case (d): deferred insertion window checks slot_version after capacity eviction.
            rf_memory
                .create_bucket(tenant, "ns-refresh-deferred")
                .await
                .unwrap();
            let def_a = Arc::new(
                rf_memory
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-refresh-deferred",
                        "default",
                        &crate::model::IndexSchema {
                            version: crate::model::FORMAT_VERSION,
                            dimension: 2,
                            metric: crate::model::Metric::Cosine,
                        },
                        Vec::new(),
                        MAX_WARM_HINT_SHARDS,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );
            let _ = rf_api
                .lookup_read_index(tenant, "ns-refresh-deferred", "default")
                .await
                .unwrap();
            rf_memory
                .delete_index(tenant, "ns-refresh-deferred", "default")
                .await
                .unwrap();
            let def_b = Arc::new(
                rf_memory
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-refresh-deferred",
                        "default",
                        &crate::model::IndexSchema {
                            version: crate::model::FORMAT_VERSION,
                            dimension: 2,
                            metric: crate::model::Metric::Cosine,
                        },
                        Vec::new(),
                        MAX_WARM_HINT_SHARDS,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );
            let mut gate_b: Option<Arc<tokio::sync::Mutex<()>>> = None;
            let (_, def_changed) = rf_api
                .refresh_cached_read_index_with_hook(
                    tenant,
                    "ns-refresh-deferred",
                    "default",
                    &def_a,
                    || {
                        let registered = acquire_flight_gate(
                            &rf_api.index_cache_inflight,
                            &(tenant, "ns-refresh-deferred", "default") as &dyn IndexKeyRef,
                            || {
                                IndexCacheKey(
                                    tenant.into(),
                                    "ns-refresh-deferred".into(),
                                    "default".into(),
                                )
                            },
                        );
                        gate_b = Some(registered);
                        let mut cache = rf_api.index_cache.write().unwrap();
                        let dummy_now = tokio::time::Instant::now();
                        cache.insert(
                            IndexCacheKey(
                                tenant.into(),
                                "ns-refresh-deferred".into(),
                                "default".into(),
                            ),
                            Arc::clone(&def_b),
                            dummy_now,
                        );
                        for i in 0..MAX_CACHED_INDEX_RECORDS {
                            cache.insert(
                                IndexCacheKey(
                                    tenant.into(),
                                    format!("rf-def-dummy-{i}"),
                                    "default".into(),
                                ),
                                Arc::clone(&def_b),
                                dummy_now,
                            );
                        }
                    },
                )
                .await
                .unwrap();
            assert!(def_changed);
            let surviving_gate = rf_api
                .index_cache_inflight
                .lock()
                .unwrap()
                .get(&(tenant, "ns-refresh-deferred", "default") as &dyn IndexKeyRef)
                .and_then(std::sync::Weak::upgrade)
                .expect("replacement lookup gate registered after invalidation must remain intact");
            assert!(
                Arc::ptr_eq(&surviving_gate, gate_b.as_ref().unwrap()),
                "refresh cleanup must not remove replacement lookup B's inflight gate"
            );
            drop(surviving_gate);
            drop(gate_b);
            assert!(
                rf_api
                    .index_cache
                    .read()
                    .unwrap()
                    .get(
                        &(tenant, "ns-refresh-deferred", "default"),
                        tokio::time::Instant::now(),
                    )
                    .is_none(),
                "deferred refresh insert must see bumped slot_version after B was inserted and capacity-evicted"
            );
        }

        // 7i. Deterministic saturation (MAX_CONCURRENT_WARM_HINTS = 4), in_flight deduplication,
        //     5th skipped response, and post-drain accepted response under paused virtual time.
        let sat_meta = Arc::new(PausedSnapshotMetadata {
            inner: crate::metadata::memory::MemoryMetadata::new(),
            snapshot_calls: std::sync::atomic::AtomicUsize::new(0),
            snapshot_entered: std::sync::atomic::AtomicUsize::new(0),
            pause_snapshot: std::sync::atomic::AtomicBool::new(false),
            panic_on_snapshot: std::sync::atomic::AtomicBool::new(false),
            snapshot_release: tokio::sync::Notify::new(),
        });
        let sat_blobs = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let sat_engine = Arc::new(
            Engine::with_limits(
                sat_meta.clone(),
                sat_blobs,
                crate::engine::EngineLimits {
                    background_operations: 8,
                    ..crate::engine::EngineLimits::default()
                },
            )
            .unwrap()
            .with_checkpoint_cache(8 * 1024 * 1024)
            .with_centroid_blocks(true),
        );
        let sat_catalog = Arc::new(crate::catalog::MemoryCatalog::new(sat_meta.clone()));
        let sat_api = Arc::new(
            Api::new(
                Arc::clone(&sat_engine),
                sat_catalog.clone(),
                ApiConfig {
                    region: "us-west-2".into(),
                    account_id: "123456789012".into(),
                    writer_owner: "warm-sat-det-test".into(),
                },
            )
            .unwrap(),
        );
        for i in 0..=4 {
            let ns = format!("sat-det-{i}");
            sat_catalog.create_bucket(tenant, &ns).await.unwrap();
            sat_catalog
                .create_sharded_index_with_routing(
                    tenant,
                    &ns,
                    "default",
                    &crate::model::IndexSchema {
                        version: crate::model::FORMAT_VERSION,
                        dimension: 2,
                        metric: crate::model::Metric::Cosine,
                    },
                    Vec::new(),
                    MAX_WARM_HINT_SHARDS,
                    crate::catalog::ShardRouting::KeyHash,
                )
                .await
                .unwrap();
        }
        sat_meta
            .pause_snapshot
            .store(true, std::sync::atomic::Ordering::SeqCst);
        for i in 0..4 {
            let ns = format!("sat-det-{i}");
            let res = sat_api
                .hint_cache_warm_lookup_and_trigger(tenant, &ns, "default")
                .await
                .unwrap();
            assert_eq!(res.status, CacheWarmStatus::Accepted);
            assert_eq!(res.shards_scheduled, MAX_WARM_HINT_SHARDS);
        }
        while sat_meta
            .snapshot_entered
            .load(std::sync::atomic::Ordering::SeqCst)
            < 4
        {
            tokio::task::yield_now().await;
        }
        let dup = sat_api
            .hint_cache_warm_lookup_and_trigger(tenant, "sat-det-0", "default")
            .await
            .unwrap();
        assert_eq!(dup.status, CacheWarmStatus::InFlight);
        assert_eq!(dup.shards_scheduled, 0);
        let fifth = sat_api
            .hint_cache_warm_lookup_and_trigger(tenant, "sat-det-4", "default")
            .await
            .unwrap();
        assert_eq!(fifth.status, CacheWarmStatus::Skipped);
        assert_eq!(fifth.shards_scheduled, 0);
        sat_meta
            .pause_snapshot
            .store(false, std::sync::atomic::Ordering::SeqCst);
        sat_meta.snapshot_release.notify_waiters();
        for i in 0..4 {
            let ns = format!("sat-det-{i}");
            sat_api.wait_for_warm_hint(tenant, &ns, "default").await;
        }
        let post_drain = sat_api
            .hint_cache_warm_lookup_and_trigger(tenant, "sat-det-4", "default")
            .await
            .unwrap();
        assert_eq!(post_drain.status, CacheWarmStatus::Accepted);
        sat_api
            .wait_for_warm_hint(tenant, "sat-det-4", "default")
            .await;
        let post_warm = sat_api
            .hint_cache_warm_lookup_and_trigger(tenant, "sat-det-4", "default")
            .await
            .unwrap();
        assert_eq!(post_warm.status, CacheWarmStatus::AlreadyWarm);

        // 7j. Overlapping same-epoch flight gates cannot evict or overwrite a replacement,
        //     even when replacement B is later evicted by cache capacity pressure.
        for evict_b_by_capacity in [false, true] {
            let overlap_meta = Arc::new(PausedSnapshotMetadata {
                inner: crate::metadata::memory::MemoryMetadata::new(),
                snapshot_calls: std::sync::atomic::AtomicUsize::new(0),
                snapshot_entered: std::sync::atomic::AtomicUsize::new(0),
                pause_snapshot: std::sync::atomic::AtomicBool::new(false),
                panic_on_snapshot: std::sync::atomic::AtomicBool::new(false),
                snapshot_release: tokio::sync::Notify::new(),
            });
            let overlap_blobs = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
                object_store::memory::InMemory::new(),
            )));
            let overlap_engine = Arc::new(
                Engine::with_limits(
                    overlap_meta.clone(),
                    overlap_blobs,
                    crate::engine::EngineLimits {
                        background_operations: 4,
                        ..crate::engine::EngineLimits::default()
                    },
                )
                .unwrap()
                .with_checkpoint_cache(8 * 1024 * 1024)
                .with_centroid_blocks(true),
            );
            let overlap_memory = Arc::new(crate::catalog::MemoryCatalog::new(overlap_meta.clone()));
            let overlap_gated = Arc::new(DelayedGetIndexCatalog {
                inner: Arc::clone(&overlap_memory),
                pending_gate: std::sync::Mutex::new(None),
            });
            let overlap_api = Arc::new(
                Api::new(
                    Arc::clone(&overlap_engine),
                    overlap_gated.clone(),
                    ApiConfig {
                        region: "us-west-2".into(),
                        account_id: "123456789012".into(),
                        writer_owner: "warm-overlap-test".into(),
                    },
                )
                .unwrap(),
            );
            overlap_memory
                .create_bucket(tenant, "ns-overlap")
                .await
                .unwrap();
            let rec_a = Arc::new(
                overlap_memory
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-overlap",
                        "default",
                        &crate::model::IndexSchema {
                            version: crate::model::FORMAT_VERSION,
                            dimension: 2,
                            metric: crate::model::Metric::Cosine,
                        },
                        Vec::new(),
                        MAX_WARM_HINT_SHARDS,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );
            let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
            let (release_tx, release_rx) = tokio::sync::oneshot::channel();
            *overlap_gated.pending_gate.lock().unwrap() = Some((entered_tx, release_rx));
            let lookup_a = tokio::spawn({
                let api = Arc::clone(&overlap_api);
                async move {
                    api.hint_cache_warm_lookup_and_trigger(tenant, "ns-overlap", "default")
                        .await
                }
            });
            entered_rx.await.unwrap();

            overlap_memory
                .delete_index(tenant, "ns-overlap", "default")
                .await
                .unwrap();
            let rec_b = Arc::new(
                overlap_memory
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-overlap",
                        "default",
                        &crate::model::IndexSchema {
                            version: crate::model::FORMAT_VERSION,
                            dimension: 2,
                            metric: crate::model::Metric::Cosine,
                        },
                        Vec::new(),
                        MAX_WARM_HINT_SHARDS,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );
            assert_ne!(rec_a.id, rec_b.id);
            overlap_api.index_cache_inflight.lock().unwrap().remove(&(
                tenant,
                "ns-overlap",
                "default",
            )
                as &dyn IndexKeyRef);

            overlap_meta
                .snapshot_entered
                .store(0, std::sync::atomic::Ordering::SeqCst);
            overlap_meta
                .pause_snapshot
                .store(true, std::sync::atomic::Ordering::SeqCst);
            let res_b = overlap_api
                .hint_cache_warm_lookup_and_trigger(tenant, "ns-overlap", "default")
                .await
                .unwrap();
            assert_eq!(res_b.status, CacheWarmStatus::Accepted);
            while overlap_meta
                .snapshot_entered
                .load(std::sync::atomic::Ordering::SeqCst)
                == 0
            {
                tokio::task::yield_now().await;
            }
            let key_overlap = IndexCacheKey(tenant.into(), "ns-overlap".into(), "default".into());
            let b_flight_epoch = overlap_api
                .warm_hint_tracker
                .lock()
                .unwrap()
                .in_flight
                .get(&(tenant, "ns-overlap", "default") as &dyn IndexKeyRef)
                .unwrap()
                .epoch;
            let b_idx_ep = overlap_api.index_cache_epoch.load(Ordering::Acquire);
            let b_ev_ep = overlap_engine.current_tenant_eviction_epoch(tenant);

            if evict_b_by_capacity {
                let mut cache = overlap_api.index_cache.write().unwrap();
                let dummy_now = tokio::time::Instant::now();
                for i in 0..MAX_CACHED_INDEX_RECORDS {
                    cache.insert(
                        IndexCacheKey(tenant.into(), format!("dummy-{i}"), "default".into()),
                        Arc::clone(&rec_b),
                        dummy_now,
                    );
                }
                assert!(
                    cache
                        .get(&(tenant, "ns-overlap", "default"), dummy_now)
                        .is_none(),
                    "capacity pressure must evict B without bumping index_cache_epoch"
                );
            }

            let _ = release_tx.send(());
            let res_a = lookup_a.await.unwrap().unwrap();
            assert_eq!(res_a.status, CacheWarmStatus::Skipped);
            let expected_cached = if evict_b_by_capacity {
                None
            } else {
                Some(rec_b.id.clone())
            };
            assert_eq!(
                overlap_api
                    .index_cache
                    .read()
                    .unwrap()
                    .get(
                        &(tenant, "ns-overlap", "default"),
                        tokio::time::Instant::now(),
                    )
                    .map(|(r, _)| r.id.clone()),
                expected_cached,
                "overlapping same-epoch lookup A must neither evict nor re-insert after B"
            );
            assert_eq!(
                overlap_api.index_cache_epoch.load(Ordering::Acquire),
                b_idx_ep
            );
            assert_eq!(
                overlap_engine.current_tenant_eviction_epoch(tenant),
                b_ev_ep
            );
            assert!(
                overlap_api
                    .warm_hint_tracker
                    .lock()
                    .unwrap()
                    .is_flight_current(&key_overlap, b_flight_epoch),
                "overlapping same-epoch lookup A must not abort B's warm flight"
            );

            overlap_meta
                .pause_snapshot
                .store(false, std::sync::atomic::Ordering::SeqCst);
            overlap_meta.snapshot_release.notify_waiters();
            overlap_api
                .wait_for_warm_hint(tenant, "ns-overlap", "default")
                .await;
            assert_eq!(
                overlap_api
                    .trigger_cache_warm_hint_fenced(Arc::clone(&rec_b), None)
                    .status,
                CacheWarmStatus::AlreadyWarm
            );
        }

        // 7k. Deterministic active-warm eviction aborts blocked flight, immediately releases all
        //     4 concurrency permits (zero elapsed virtual time), and leaves no cooldown.
        sat_api.evict_tenant_cache(tenant);
        sat_meta
            .snapshot_entered
            .store(0, std::sync::atomic::Ordering::SeqCst);
        sat_meta
            .pause_snapshot
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let act_res = sat_api
            .hint_cache_warm_lookup_and_trigger(tenant, "sat-det-0", "default")
            .await
            .unwrap();
        assert_eq!(act_res.status, CacheWarmStatus::Accepted);
        while sat_meta
            .snapshot_entered
            .load(std::sync::atomic::Ordering::SeqCst)
            == 0
        {
            tokio::task::yield_now().await;
        }
        let mut sat0_done = sat_api
            .subscribe_warm_hint_done(tenant, "sat-det-0", "default")
            .expect("sat-det-0 warm flight must be active while snapshot read is paused");
        let before_abort = tokio::time::Instant::now();
        sat_api.evict_tenant_cache(tenant);
        tokio::time::timeout(
            std::time::Duration::from_millis(500),
            sat0_done.wait_for(|done| *done),
        )
        .await
        .expect("aborted warm hint guard must signal done well below production deadline")
        .expect("aborted warm hint watch channel must remain open until signal");
        assert_eq!(
            before_abort.elapsed(),
            std::time::Duration::ZERO,
            "abort cleanup must complete immediately without advancing virtual time"
        );
        sat_meta
            .snapshot_entered
            .store(0, std::sync::atomic::Ordering::SeqCst);
        for i in 1..=4 {
            let ns = format!("sat-det-{i}");
            let rp = sat_api
                .hint_cache_warm_lookup_and_trigger(tenant, &ns, "default")
                .await
                .unwrap();
            assert_eq!(
                rp.status,
                CacheWarmStatus::Accepted,
                "all 4 warm permits must be available immediately after aborting sat-det-0"
            );
            assert_eq!(rp.shards_scheduled, MAX_WARM_HINT_SHARDS);
        }
        while sat_meta
            .snapshot_entered
            .load(std::sync::atomic::Ordering::SeqCst)
            < 4
        {
            tokio::task::yield_now().await;
        }
        sat_meta
            .pause_snapshot
            .store(false, std::sync::atomic::Ordering::SeqCst);
        sat_meta.snapshot_release.notify_waiters();
        for i in 1..=4 {
            let ns = format!("sat-det-{i}");
            sat_api.wait_for_warm_hint(tenant, &ns, "default").await;
        }
        let rearm = sat_api
            .hint_cache_warm_lookup_and_trigger(tenant, "sat-det-0", "default")
            .await
            .unwrap();
        assert_eq!(
            rearm.status,
            CacheWarmStatus::Accepted,
            "aborted warm flight must not record an already_warm cooldown"
        );
        sat_api
            .wait_for_warm_hint(tenant, "sat-det-0", "default")
            .await;
        let rearm_done = sat_api
            .hint_cache_warm_lookup_and_trigger(tenant, "sat-det-0", "default")
            .await
            .unwrap();
        assert_eq!(rearm_done.status, CacheWarmStatus::AlreadyWarm);

        // 7l. Outstanding reads started before physical-index retirement cannot repopulate
        //     GlobalTreeCache or eventual_snapshot_cache after retirement, while leaving
        //     replacement B's warm flight and epochs intact.
        {
            // Sub-case (a): GlobalTreeCache retired physical index publication fence.
            dl_api.evict_tenant_cache(tenant);
            paused_meta
                .pause_snapshot
                .store(false, std::sync::atomic::Ordering::SeqCst);
            counting_blobs
                .fail_global_tree_head
                .store(false, std::sync::atomic::Ordering::SeqCst);
            let retired_rec = dl_api
                .lookup_read_index(tenant, "ns-deadline", "default")
                .await
                .unwrap();
            counting_blobs
                .global_tree_head_entered
                .store(0, std::sync::atomic::Ordering::SeqCst);
            counting_blobs
                .pause_global_tree_head
                .store(true, std::sync::atomic::Ordering::SeqCst);
            let fg_tree = tokio::spawn({
                let api = Arc::clone(&dl_api);
                let logical_id = retired_rec.id.index.clone();
                async move { api.load_cached_global_tree(tenant, &logical_id).await }
            });
            for _ in 0..1024 {
                if counting_blobs
                    .global_tree_head_entered
                    .load(std::sync::atomic::Ordering::SeqCst)
                    >= 1
                {
                    break;
                }
                assert!(
                    !fg_tree.is_finished(),
                    "foreground global tree read exited before entering read_global_tree_head"
                );
                tokio::task::yield_now().await;
            }
            assert!(
                counting_blobs
                    .global_tree_head_entered
                    .load(std::sync::atomic::Ordering::SeqCst)
                    >= 1
            );
            let fg_tree_queued = tokio::spawn({
                let api = Arc::clone(&dl_api);
                let logical_id = retired_rec.id.index.clone();
                async move { api.load_cached_global_tree(tenant, &logical_id).await }
            });
            for _ in 0..1024 {
                let queued = dl_api
                    .global_tree_inflight
                    .lock()
                    .unwrap()
                    .get(&(tenant, retired_rec.id.index.as_str()) as &dyn GlobalTreeKeyRef)
                    .is_some_and(|w| w.strong_count() >= 2);
                if queued {
                    break;
                }
                tokio::task::yield_now().await;
            }
            assert!(
                dl_api
                    .global_tree_inflight
                    .lock()
                    .unwrap()
                    .get(&(tenant, retired_rec.id.index.as_str()) as &dyn GlobalTreeKeyRef)
                    .is_some_and(|w| w.strong_count() >= 2),
                "second foreground reader must be queued behind fg_tree before retirement"
            );
            // Isolated per-key retirement test: both leader and queued second reader fail to cache
            // without any global-epoch advance or tenant-eviction-epoch advance.
            let iso_gt_ep = dl_api.global_tree_epoch.load(Ordering::Acquire);
            let iso_ev_ep = dl_engine.current_tenant_eviction_epoch(tenant);
            dl_api.evict_retired_global_tree(tenant, &retired_rec.id.index);
            assert_eq!(
                dl_api.global_tree_epoch.load(Ordering::Acquire),
                iso_gt_ep,
                "isolated per-key global tree retirement must not advance global_tree_epoch"
            );
            assert_eq!(
                dl_engine.current_tenant_eviction_epoch(tenant),
                iso_ev_ep,
                "isolated per-key global tree retirement must not advance tenant eviction epoch"
            );
            counting_blobs
                .pause_global_tree_head
                .store(false, std::sync::atomic::Ordering::SeqCst);
            counting_blobs.global_tree_head_release.notify_waiters();
            let _ = fg_tree.await.unwrap().unwrap();
            let _ = fg_tree_queued.await.unwrap().unwrap();
            assert!(
                dl_api
                    .global_tree_cache
                    .read()
                    .unwrap()
                    .get(
                        &(tenant, retired_rec.id.index.as_str()),
                        tokio::time::Instant::now(),
                        iso_ev_ep,
                    )
                    .is_none(),
                "outstanding and queued global tree reads must be fenced by per-key retirement alone"
            );

            // Serialize retired global-tree eviction with `global_tree_inflight` gate removal so a
            // replacement lookup gate cannot be registered while cleanup is mid-flight.
            {
                let gate_key = (tenant, "gt-gate-race");
                let old_gate = acquire_flight_gate(
                    &dl_api.global_tree_inflight,
                    &gate_key as &dyn GlobalTreeKeyRef,
                    || GlobalTreeKey(tenant.into(), "gt-gate-race".into()),
                );
                let evict_thread = {
                    let inflight_guard = dl_api.global_tree_inflight.lock().unwrap();
                    let api_ev = Arc::clone(&dl_api);
                    let handle = std::thread::spawn(move || {
                        api_ev.evict_retired_global_tree(tenant, "gt-gate-race");
                    });
                    for _ in 0..100_000 {
                        if dl_api.global_tree_cache.try_read().is_err() {
                            break;
                        }
                        std::thread::yield_now();
                    }
                    assert!(
                        dl_api.global_tree_cache.try_read().is_err(),
                        "evict_retired_global_tree must hold global_tree_cache write lock across gate removal"
                    );
                    drop(inflight_guard);
                    handle
                };
                evict_thread.join().unwrap();
                drop(old_gate);
                assert!(
                    dl_api
                        .global_tree_inflight
                        .lock()
                        .unwrap()
                        .get(&gate_key as &dyn GlobalTreeKeyRef)
                        .is_none(),
                    "retired global-tree gate must be removed after eviction completes"
                );
                let repl_gate_1 = acquire_flight_gate(
                    &dl_api.global_tree_inflight,
                    &gate_key as &dyn GlobalTreeKeyRef,
                    || GlobalTreeKey(tenant.into(), "gt-gate-race".into()),
                );
                let repl_gate_2 = acquire_flight_gate(
                    &dl_api.global_tree_inflight,
                    &gate_key as &dyn GlobalTreeKeyRef,
                    || GlobalTreeKey(tenant.into(), "gt-gate-race".into()),
                );
                assert!(
                    Arc::ptr_eq(&repl_gate_1, &repl_gate_2),
                    "concurrent replacement lookups must share a single global-tree gate"
                );
            }

            // Now overlap an outstanding read for `retired_rec` with replacement B's warm flight.
            counting_blobs
                .global_tree_head_entered
                .store(0, std::sync::atomic::Ordering::SeqCst);
            counting_blobs
                .pause_global_tree_head
                .store(true, std::sync::atomic::Ordering::SeqCst);
            let fg_tree_concurrent = tokio::spawn({
                let api = Arc::clone(&dl_api);
                let logical_id = retired_rec.id.index.clone();
                async move { api.load_cached_global_tree(tenant, &logical_id).await }
            });
            for _ in 0..1024 {
                if counting_blobs
                    .global_tree_head_entered
                    .load(std::sync::atomic::Ordering::SeqCst)
                    >= 1
                {
                    break;
                }
                tokio::task::yield_now().await;
            }
            dl_catalog
                .delete_index(tenant, "ns-deadline", "default")
                .await
                .unwrap();
            let repl_b = Arc::new(
                dl_catalog
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-deadline",
                        "default",
                        &crate::model::IndexSchema {
                            version: crate::model::FORMAT_VERSION,
                            dimension: 2,
                            metric: crate::model::Metric::Cosine,
                        },
                        Vec::new(),
                        MAX_WARM_HINT_SHARDS,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );
            dl_api.invalidate_cached_index(tenant, "ns-deadline", "default");
            let res_b = dl_api
                .hint_cache_warm_lookup_and_trigger(tenant, "ns-deadline", "default")
                .await
                .unwrap();
            assert_eq!(res_b.status, CacheWarmStatus::Accepted);
            for _ in 0..1024 {
                if counting_blobs
                    .global_tree_head_entered
                    .load(std::sync::atomic::Ordering::SeqCst)
                    >= 2
                {
                    break;
                }
                tokio::task::yield_now().await;
            }
            assert!(
                counting_blobs
                    .global_tree_head_entered
                    .load(std::sync::atomic::Ordering::SeqCst)
                    >= 2,
                "replacement B's warm flight must also enter read_global_tree_head"
            );
            let b_flight_epoch = dl_api
                .warm_hint_tracker
                .lock()
                .unwrap()
                .in_flight
                .get(&(tenant, "ns-deadline", "default") as &dyn IndexKeyRef)
                .unwrap()
                .epoch;
            let b_gt_ep = dl_api.global_tree_epoch.load(Ordering::Acquire);
            let b_ev_ep = dl_engine.current_tenant_eviction_epoch(tenant);
            dl_api.evict_replaced_index(&retired_rec, tenant, "ns-deadline", "default");
            assert_eq!(dl_api.global_tree_epoch.load(Ordering::Acquire), b_gt_ep);
            assert_eq!(dl_engine.current_tenant_eviction_epoch(tenant), b_ev_ep);
            assert!(
                dl_api
                    .warm_hint_tracker
                    .lock()
                    .unwrap()
                    .is_flight_current(&key_dl, b_flight_epoch)
            );
            counting_blobs
                .pause_global_tree_head
                .store(false, std::sync::atomic::Ordering::SeqCst);
            counting_blobs.global_tree_head_release.notify_waiters();
            let _ = fg_tree_concurrent.await.unwrap().unwrap();
            dl_api
                .wait_for_warm_hint(tenant, "ns-deadline", "default")
                .await;
            let post_wait_now = tokio::time::Instant::now();
            assert!(
                dl_api
                    .global_tree_cache
                    .read()
                    .unwrap()
                    .get(
                        &(tenant, retired_rec.id.index.as_str()),
                        post_wait_now,
                        b_ev_ep,
                    )
                    .is_none(),
                "outstanding global tree read for retired physical index must not repopulate cache"
            );
            assert!(
                dl_api
                    .global_tree_cache
                    .read()
                    .unwrap()
                    .get(&(tenant, repl_b.id.index.as_str()), post_wait_now, b_ev_ep)
                    .is_some(),
                "concurrent replacement B's global tree load must publish cleanly"
            );
            assert_eq!(
                dl_api
                    .trigger_cache_warm_hint_fenced(Arc::clone(&repl_b), None)
                    .status,
                CacheWarmStatus::AlreadyWarm
            );

            // Scheduled-but-unpolled background global-tree refresh retired before first poll,
            // plus retirement between cache-hit capture and soft-refresh scheduling.
            dl_catalog.create_bucket(tenant, "ns-gt-bg").await.unwrap();
            let bg_sched_rec = Arc::new(
                dl_catalog
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-gt-bg",
                        "default",
                        &crate::model::IndexSchema {
                            version: crate::model::FORMAT_VERSION,
                            dimension: 2,
                            metric: crate::model::Metric::Cosine,
                        },
                        Vec::new(),
                        MAX_WARM_HINT_SHARDS,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );
            let pre_sched_head_calls = counting_blobs
                .global_tree_head_entered
                .load(std::sync::atomic::Ordering::SeqCst);
            let pre_sched_epochs = (
                dl_api.global_tree_epoch.load(Ordering::Acquire),
                dl_engine.current_tenant_eviction_epoch(tenant),
                dl_api.global_tree_cache.read().unwrap().slot_version(&(
                    tenant,
                    bg_sched_rec.id.index.as_str(),
                )
                    as &dyn GlobalTreeKeyRef),
                dl_api
                    .global_tree_cache
                    .read()
                    .unwrap()
                    .current_shard_retire_seq(),
            );
            dl_api.maybe_spawn_global_tree_refresh(
                tenant,
                &bg_sched_rec.id.index,
                pre_sched_epochs,
            );
            dl_api.evict_replaced_index(&bg_sched_rec, tenant, "ns-gt-bg", "default");
            for _ in 0..1024 {
                if dl_api.global_tree_bg_inflight.lock().unwrap().is_empty() {
                    break;
                }
                tokio::task::yield_now().await;
            }
            assert!(dl_api.global_tree_bg_inflight.lock().unwrap().is_empty());
            assert_eq!(
                counting_blobs
                    .global_tree_head_entered
                    .load(std::sync::atomic::Ordering::SeqCst),
                pre_sched_head_calls,
                "scheduled-but-unpolled global tree refresh must fence before reading storage after retirement"
            );
            assert!(
                dl_api
                    .global_tree_cache
                    .read()
                    .unwrap()
                    .get(
                        &(tenant, bg_sched_rec.id.index.as_str()),
                        tokio::time::Instant::now(),
                        dl_engine.current_tenant_eviction_epoch(tenant),
                    )
                    .is_none()
            );

            dl_catalog
                .create_bucket(tenant, "ns-gt-between")
                .await
                .unwrap();
            let bg_between_rec = Arc::new(
                dl_catalog
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-gt-between",
                        "default",
                        &crate::model::IndexSchema {
                            version: crate::model::FORMAT_VERSION,
                            dimension: 2,
                            metric: crate::model::Metric::Cosine,
                        },
                        Vec::new(),
                        MAX_WARM_HINT_SHARDS,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );
            let between_epochs = (
                dl_api.global_tree_epoch.load(Ordering::Acquire),
                dl_engine.current_tenant_eviction_epoch(tenant),
                dl_api.global_tree_cache.read().unwrap().slot_version(&(
                    tenant,
                    bg_between_rec.id.index.as_str(),
                )
                    as &dyn GlobalTreeKeyRef),
                dl_api
                    .global_tree_cache
                    .read()
                    .unwrap()
                    .current_shard_retire_seq(),
            );
            dl_api.evict_replaced_index(&bg_between_rec, tenant, "ns-gt-between", "default");
            let pre_between_calls = counting_blobs
                .global_tree_head_entered
                .load(std::sync::atomic::Ordering::SeqCst);
            dl_api.maybe_spawn_global_tree_refresh(
                tenant,
                &bg_between_rec.id.index,
                between_epochs,
            );
            for _ in 0..16 {
                tokio::task::yield_now().await;
            }
            assert!(dl_api.global_tree_bg_inflight.lock().unwrap().is_empty());
            assert_eq!(
                counting_blobs
                    .global_tree_head_entered
                    .load(std::sync::atomic::Ordering::SeqCst),
                pre_between_calls,
                "global tree soft refresh retired between hit selection and scheduling must not run"
            );
            assert!(
                dl_api
                    .global_tree_cache
                    .read()
                    .unwrap()
                    .get(
                        &(tenant, bg_between_rec.id.index.as_str()),
                        tokio::time::Instant::now(),
                        dl_engine.current_tenant_eviction_epoch(tenant),
                    )
                    .is_none()
            );

            // Sub-case (b): Engine eventual_snapshot_cache retired physical index fence, including
            //               queued second reader takeover after leader cancellation and soft refresh.
            let ev_meta = Arc::new(PausedSnapshotMetadata {
                inner: crate::metadata::memory::MemoryMetadata::new(),
                snapshot_calls: std::sync::atomic::AtomicUsize::new(0),
                snapshot_entered: std::sync::atomic::AtomicUsize::new(0),
                pause_snapshot: std::sync::atomic::AtomicBool::new(false),
                panic_on_snapshot: std::sync::atomic::AtomicBool::new(false),
                snapshot_release: tokio::sync::Notify::new(),
            });
            let ev_blobs = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
                object_store::memory::InMemory::new(),
            )));
            let ev_engine = Arc::new(
                Engine::with_limits(
                    ev_meta.clone(),
                    ev_blobs,
                    crate::engine::EngineLimits {
                        background_operations: 4,
                        ..crate::engine::EngineLimits::default()
                    },
                )
                .unwrap()
                .with_checkpoint_cache(8 * 1024 * 1024)
                .with_centroid_blocks(true),
            );
            let schema = crate::model::IndexSchema {
                version: crate::model::FORMAT_VERSION,
                dimension: 2,
                metric: crate::model::Metric::Cosine,
            };
            let retired_shard = IndexId {
                tenant: tenant.into(),
                index: "shard-retired".into(),
            };
            let replacement_shard = IndexId {
                tenant: tenant.into(),
                index: "shard-replacement".into(),
            };
            crate::metadata::Metadata::create_index(ev_meta.as_ref(), &retired_shard, &schema)
                .await
                .unwrap();
            crate::metadata::Metadata::create_index(ev_meta.as_ref(), &replacement_shard, &schema)
                .await
                .unwrap();

            ev_meta
                .snapshot_calls
                .store(0, std::sync::atomic::Ordering::SeqCst);
            ev_meta
                .snapshot_entered
                .store(0, std::sync::atomic::Ordering::SeqCst);
            ev_meta
                .pause_snapshot
                .store(true, std::sync::atomic::Ordering::SeqCst);
            let ev_principal = Principal::local(tenant.into()).unwrap();
            let retired_ev_1 = tokio::spawn({
                let e = Arc::clone(&ev_engine);
                let p = ev_principal.clone();
                let s = retired_shard.clone();
                async move {
                    e.select_query_snapshot(
                        &p,
                        &s,
                        crate::engine::ReadConsistency::Eventual {
                            max_staleness_ms: 30_000,
                        },
                    )
                    .await
                }
            });
            for _ in 0..1024 {
                if ev_meta
                    .snapshot_entered
                    .load(std::sync::atomic::Ordering::SeqCst)
                    > 0
                {
                    break;
                }
                assert!(
                    !retired_ev_1.is_finished(),
                    "eventual snapshot task terminated before entering snapshot"
                );
                tokio::task::yield_now().await;
            }
            assert!(
                ev_meta
                    .snapshot_entered
                    .load(std::sync::atomic::Ordering::SeqCst)
                    > 0,
                "eventual snapshot task must enter metadata snapshot gate"
            );
            let retired_ev_2 = tokio::spawn({
                let e = Arc::clone(&ev_engine);
                let p = ev_principal.clone();
                let s = retired_shard.clone();
                async move {
                    e.select_query_snapshot(
                        &p,
                        &s,
                        crate::engine::ReadConsistency::Eventual {
                            max_staleness_ms: 30_000,
                        },
                    )
                    .await
                }
            });
            for _ in 0..1024 {
                if ev_engine.eventual_snapshot_flight_strong_count(&retired_shard) >= 2 {
                    break;
                }
                tokio::task::yield_now().await;
            }
            assert!(
                ev_engine.eventual_snapshot_flight_strong_count(&retired_shard) >= 2,
                "second eventual snapshot reader must queue behind leader before retirement"
            );
            let tenant_ep_before = ev_engine.current_tenant_eviction_epoch(tenant);
            ev_engine.evict_retired_physical_index_cache(&retired_shard);
            assert_eq!(
                ev_engine.current_tenant_eviction_epoch(tenant),
                tenant_ep_before,
                "retiring a dead physical shard must not bump tenant eviction epoch"
            );
            retired_ev_1.abort();
            let _ = retired_ev_1.await;
            ev_meta
                .pause_snapshot
                .store(false, std::sync::atomic::Ordering::SeqCst);
            ev_meta.snapshot_release.notify_waiters();
            let _ = retired_ev_2.await.unwrap().unwrap();
            assert!(
                ev_meta
                    .snapshot_calls
                    .load(std::sync::atomic::Ordering::SeqCst)
                    >= 2,
                "queued second reader must take over initialization after first leader cancellation"
            );
            assert!(
                !ev_engine.has_cached_eventual_snapshot(&retired_shard),
                "queued eventual read taking over after leader cancellation must not repopulate retired cache"
            );
            let _ = ev_engine
                .select_query_snapshot(
                    &ev_principal,
                    &replacement_shard,
                    crate::engine::ReadConsistency::Eventual {
                        max_staleness_ms: 30_000,
                    },
                )
                .await
                .unwrap();
            assert!(ev_engine.has_cached_eventual_snapshot(&replacement_shard));

            let hit_epoch = ev_engine.current_index_eviction_epoch(&replacement_shard);
            ev_engine.evict_retired_physical_index_cache(&replacement_shard);
            let calls_before_bg = ev_meta
                .snapshot_calls
                .load(std::sync::atomic::Ordering::SeqCst);
            ev_engine
                .schedule_eventual_bg_refresh_with_epoch_for_test(&replacement_shard, hit_epoch);
            for _ in 0..16 {
                tokio::task::yield_now().await;
            }
            assert_eq!(
                ev_meta
                    .snapshot_calls
                    .load(std::sync::atomic::Ordering::SeqCst),
                calls_before_bg,
                "eventual soft refresh retired between hit selection and scheduling must not issue metadata read"
            );
            assert!(!ev_engine.has_cached_eventual_snapshot(&replacement_shard));

            // Serialize eventual_snapshot_flights removal with eventual_snapshot_cache eviction
            // and epoch advancement for both physical retirement and tenant eviction.
            for tenant_wide in [false, true] {
                let target_shard = if tenant_wide {
                    &retired_shard
                } else {
                    &replacement_shard
                };
                let pre_epoch = ev_engine.current_index_eviction_epoch(target_shard);
                let evict_handle = ev_engine.with_locked_eventual_snapshot_flights_for_test(|| {
                    let e = Arc::clone(&ev_engine);
                    let s = target_shard.clone();
                    let handle = std::thread::spawn(move || {
                        if tenant_wide {
                            e.evict_tenant_cache(tenant);
                        } else {
                            e.evict_retired_physical_index_cache(&s);
                        }
                    });
                    for _ in 0..100_000 {
                        if ev_engine.is_eventual_snapshot_cache_write_locked_for_test() {
                            break;
                        }
                        std::thread::yield_now();
                    }
                    assert!(
                        ev_engine.is_eventual_snapshot_cache_write_locked_for_test(),
                        "eviction must hold eventual_snapshot_cache write lock across flight removal"
                    );
                    assert_eq!(
                        ev_engine.current_index_eviction_epoch(target_shard),
                        pre_epoch,
                        "epoch must not advance before flight map cleanup is serialized"
                    );
                    handle
                });
                evict_handle.join().unwrap();
                assert_ne!(
                    ev_engine.current_index_eviction_epoch(target_shard),
                    pre_epoch
                );
                assert_eq!(
                    ev_engine.eventual_snapshot_flight_strong_count(target_shard),
                    0
                );

                ev_meta
                    .snapshot_calls
                    .store(0, std::sync::atomic::Ordering::SeqCst);
                ev_meta
                    .snapshot_entered
                    .store(0, std::sync::atomic::Ordering::SeqCst);
                ev_meta
                    .pause_snapshot
                    .store(true, std::sync::atomic::Ordering::SeqCst);
                let r1 = tokio::spawn({
                    let e = Arc::clone(&ev_engine);
                    let p = ev_principal.clone();
                    let s = target_shard.clone();
                    async move {
                        e.select_query_snapshot(
                            &p,
                            &s,
                            crate::engine::ReadConsistency::Eventual {
                                max_staleness_ms: 30_000,
                            },
                        )
                        .await
                    }
                });
                let r2 = tokio::spawn({
                    let e = Arc::clone(&ev_engine);
                    let p = ev_principal.clone();
                    let s = target_shard.clone();
                    async move {
                        e.select_query_snapshot(
                            &p,
                            &s,
                            crate::engine::ReadConsistency::Eventual {
                                max_staleness_ms: 30_000,
                            },
                        )
                        .await
                    }
                });
                for _ in 0..1024 {
                    if ev_engine.eventual_snapshot_flight_strong_count(target_shard) >= 2
                        && ev_meta
                            .snapshot_entered
                            .load(std::sync::atomic::Ordering::SeqCst)
                            >= 1
                    {
                        break;
                    }
                    tokio::task::yield_now().await;
                }
                assert_eq!(
                    ev_engine.eventual_snapshot_flight_strong_count(target_shard),
                    2,
                    "post-eviction concurrent readers must join the same OnceCell flight"
                );
                ev_meta
                    .pause_snapshot
                    .store(false, std::sync::atomic::Ordering::SeqCst);
                ev_meta.snapshot_release.notify_waiters();
                let _ = r1.await.unwrap().unwrap();
                let _ = r2.await.unwrap().unwrap();
                assert_eq!(
                    ev_meta
                        .snapshot_calls
                        .load(std::sync::atomic::Ordering::SeqCst),
                    1,
                    "joined post-eviction readers must execute only one metadata snapshot call"
                );
            }
        }

        // 7m. Conditional validation invalidation leaves replacement B and its active warm
        //     flight intact when called with superseded A, while matching B clears B.
        {
            dl_catalog
                .create_bucket(tenant, "ns-validate")
                .await
                .unwrap();
            let val_a = Arc::new(
                dl_catalog
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-validate",
                        "default",
                        &crate::model::IndexSchema {
                            version: crate::model::FORMAT_VERSION,
                            dimension: 2,
                            metric: crate::model::Metric::Cosine,
                        },
                        Vec::new(),
                        MAX_WARM_HINT_SHARDS,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );
            dl_catalog
                .delete_index(tenant, "ns-validate", "default")
                .await
                .unwrap();
            let val_b = Arc::new(
                dl_catalog
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-validate",
                        "default",
                        &crate::model::IndexSchema {
                            version: crate::model::FORMAT_VERSION,
                            dimension: 2,
                            metric: crate::model::Metric::Cosine,
                        },
                        Vec::new(),
                        MAX_WARM_HINT_SHARDS,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );
            paused_meta
                .snapshot_entered
                .store(0, std::sync::atomic::Ordering::SeqCst);
            paused_meta
                .pause_snapshot
                .store(true, std::sync::atomic::Ordering::SeqCst);
            let warm_b = dl_api
                .hint_cache_warm_lookup_and_trigger(tenant, "ns-validate", "default")
                .await
                .unwrap();
            assert_eq!(warm_b.status, CacheWarmStatus::Accepted);
            while paused_meta
                .snapshot_entered
                .load(std::sync::atomic::Ordering::SeqCst)
                == 0
            {
                tokio::task::yield_now().await;
            }
            let key_val = IndexCacheKey(tenant.into(), "ns-validate".into(), "default".into());
            let b_flight_ep = dl_api
                .warm_hint_tracker
                .lock()
                .unwrap()
                .in_flight
                .get(&(tenant, "ns-validate", "default") as &dyn IndexKeyRef)
                .unwrap()
                .epoch;
            let idx_ep_before = dl_api.index_cache_epoch.load(Ordering::Acquire);
            let ev_ep_before = dl_engine.current_tenant_eviction_epoch(tenant);
            dl_api.invalidate_cached_index_if_matches(tenant, &val_a);
            assert_eq!(
                dl_api
                    .index_cache
                    .read()
                    .unwrap()
                    .get(
                        &(tenant, "ns-validate", "default"),
                        tokio::time::Instant::now()
                    )
                    .map(|(r, _)| r.id.clone()),
                Some(val_b.id.clone()),
                "stale validation invalidation for A must not remove replacement B"
            );
            assert_eq!(
                dl_api.index_cache_epoch.load(Ordering::Acquire),
                idx_ep_before
            );
            assert_eq!(
                dl_engine.current_tenant_eviction_epoch(tenant),
                ev_ep_before
            );
            assert!(
                dl_api
                    .warm_hint_tracker
                    .lock()
                    .unwrap()
                    .is_flight_current(&key_val, b_flight_ep)
            );
            paused_meta
                .pause_snapshot
                .store(false, std::sync::atomic::Ordering::SeqCst);
            paused_meta.snapshot_release.notify_waiters();
            dl_api
                .wait_for_warm_hint(tenant, "ns-validate", "default")
                .await;
            assert_eq!(
                dl_api
                    .trigger_cache_warm_hint_fenced(Arc::clone(&val_b), None)
                    .status,
                CacheWarmStatus::AlreadyWarm
            );
            dl_api.invalidate_cached_index_if_matches(tenant, &val_b);
            assert!(
                dl_api
                    .index_cache
                    .read()
                    .unwrap()
                    .get(
                        &(tenant, "ns-validate", "default"),
                        tokio::time::Instant::now()
                    )
                    .is_none(),
                "matching validation invalidation must clear B from index_cache"
            );
            assert!(dl_api.index_cache_epoch.load(Ordering::Acquire) > idx_ep_before);
            assert_eq!(
                dl_api
                    .trigger_cache_warm_hint_fenced(Arc::clone(&val_b), None)
                    .status,
                CacheWarmStatus::Accepted
            );
            dl_api
                .wait_for_warm_hint(tenant, "ns-validate", "default")
                .await;

            // Empty-slot validation invalidation fences a delayed catalog lookup holding A
            // even after A was capacity-evicted and before replacement B enters cache.
            let val_gated = Arc::new(DelayedGetIndexCatalog {
                inner: Arc::clone(&dl_catalog),
                pending_gate: std::sync::Mutex::new(None),
            });
            let val_api = Arc::new(
                Api::new(
                    Arc::clone(&dl_engine),
                    val_gated.clone(),
                    ApiConfig {
                        region: "us-west-2".into(),
                        account_id: "123456789012".into(),
                        writer_owner: "warm-validate-empty-test".into(),
                    },
                )
                .unwrap(),
            );
            dl_catalog
                .create_bucket(tenant, "ns-validate-empty")
                .await
                .unwrap();
            let val_empty_a = Arc::new(
                dl_catalog
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-validate-empty",
                        "default",
                        &crate::model::IndexSchema {
                            version: crate::model::FORMAT_VERSION,
                            dimension: 2,
                            metric: crate::model::Metric::Cosine,
                        },
                        Vec::new(),
                        MAX_WARM_HINT_SHARDS,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );
            let _ = val_api
                .lookup_read_index(tenant, "ns-validate-empty", "default")
                .await
                .unwrap();
            {
                let mut cache = val_api.index_cache.write().unwrap();
                let dummy_now = tokio::time::Instant::now();
                for i in 0..MAX_CACHED_INDEX_RECORDS {
                    cache.insert(
                        IndexCacheKey(
                            tenant.into(),
                            format!("val-empty-dummy-{i}"),
                            "default".into(),
                        ),
                        Arc::clone(&val_empty_a),
                        dummy_now,
                    );
                }
                assert!(
                    cache
                        .get(&(tenant, "ns-validate-empty", "default"), dummy_now)
                        .is_none(),
                    "capacity pressure must leave slot empty without bumping index_cache_epoch"
                );
            }
            let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
            let (release_tx, release_rx) = tokio::sync::oneshot::channel();
            *val_gated.pending_gate.lock().unwrap() = Some((entered_tx, release_rx));
            let delayed_hint = tokio::spawn({
                let api = Arc::clone(&val_api);
                async move {
                    api.hint_cache_warm_lookup_and_trigger(tenant, "ns-validate-empty", "default")
                        .await
                }
            });
            entered_rx.await.unwrap();
            dl_catalog
                .delete_index(tenant, "ns-validate-empty", "default")
                .await
                .unwrap();
            let _val_empty_b = dl_catalog
                .create_sharded_index_with_routing(
                    tenant,
                    "ns-validate-empty",
                    "default",
                    &crate::model::IndexSchema {
                        version: crate::model::FORMAT_VERSION,
                        dimension: 2,
                        metric: crate::model::Metric::Cosine,
                    },
                    Vec::new(),
                    MAX_WARM_HINT_SHARDS,
                    crate::catalog::ShardRouting::KeyHash,
                )
                .await
                .unwrap();
            val_api.invalidate_cached_index_if_matches(tenant, &val_empty_a);
            let _ = release_tx.send(());
            let delayed_res = delayed_hint.await.unwrap().unwrap();
            assert_eq!(delayed_res.status, CacheWarmStatus::Skipped);
            assert!(
                val_api
                    .index_cache
                    .read()
                    .unwrap()
                    .get(
                        &(tenant, "ns-validate-empty", "default"),
                        tokio::time::Instant::now(),
                    )
                    .is_none(),
                "empty-slot validation invalidation must prevent delayed lookup from resurrecting retired A"
            );
            let tracker_guard = val_api.warm_hint_tracker.lock().unwrap();
            assert!(
                !tracker_guard
                    .in_flight
                    .contains_key(&(tenant, "ns-validate-empty", "default") as &dyn IndexKeyRef)
                    && !tracker_guard
                        .recent
                        .contains(&(tenant, "ns-validate-empty", "default") as &dyn IndexKeyRef),
                "stale empty-slot lookup must not register warm flight or completion cooldown for retired A"
            );
        }

        // 7n. A delayed soft refresh holding expired A cannot renew A over an active
        //     foreground lookup for replacement B or cause B to discard its cache fill.
        {
            let swr_memory = Arc::new(crate::catalog::MemoryCatalog::new(paused_meta.clone()));
            let swr_gated = Arc::new(DelayedGetIndexCatalog {
                inner: Arc::clone(&swr_memory),
                pending_gate: std::sync::Mutex::new(None),
            });
            let swr_api = Arc::new(
                Api::new(
                    Arc::clone(&dl_engine),
                    swr_gated.clone(),
                    ApiConfig {
                        region: "us-west-2".into(),
                        account_id: "123456789012".into(),
                        writer_owner: "warm-swr-fg-race-test".into(),
                    },
                )
                .unwrap(),
            );
            swr_memory
                .create_bucket(tenant, "ns-swr-fg-race")
                .await
                .unwrap();
            let rec_a = Arc::new(
                swr_memory
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-swr-fg-race",
                        "default",
                        &crate::model::IndexSchema {
                            version: crate::model::FORMAT_VERSION,
                            dimension: 2,
                            metric: crate::model::Metric::Cosine,
                        },
                        Vec::new(),
                        MAX_WARM_HINT_SHARDS,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );
            assert_eq!(
                swr_api
                    .lookup_read_index(tenant, "ns-swr-fg-race", "default")
                    .await
                    .unwrap()
                    .id,
                rec_a.id
            );

            tokio::time::advance(INDEX_RECORD_CACHE_TTL / 2 + Duration::from_secs(1)).await;
            let (bg_entered_tx, bg_entered_rx) = tokio::sync::oneshot::channel();
            let (bg_release_tx, bg_release_rx) = tokio::sync::oneshot::channel();
            *swr_gated.pending_gate.lock().unwrap() = Some((bg_entered_tx, bg_release_rx));
            assert_eq!(
                swr_api
                    .lookup_read_index(tenant, "ns-swr-fg-race", "default")
                    .await
                    .unwrap()
                    .id,
                rec_a.id
            );
            bg_entered_rx.await.unwrap();

            tokio::time::advance(INDEX_RECORD_CACHE_TTL).await;
            swr_memory
                .delete_index(tenant, "ns-swr-fg-race", "default")
                .await
                .unwrap();
            let rec_b = Arc::new(
                swr_memory
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-swr-fg-race",
                        "default",
                        &crate::model::IndexSchema {
                            version: crate::model::FORMAT_VERSION,
                            dimension: 2,
                            metric: crate::model::Metric::Cosine,
                        },
                        Vec::new(),
                        MAX_WARM_HINT_SHARDS,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );
            assert_ne!(rec_a.id, rec_b.id);

            let (fg_entered_tx, fg_entered_rx) = tokio::sync::oneshot::channel();
            let (fg_release_tx, fg_release_rx) = tokio::sync::oneshot::channel();
            *swr_gated.pending_gate.lock().unwrap() = Some((fg_entered_tx, fg_release_rx));
            let fg_lookup = tokio::spawn({
                let api = Arc::clone(&swr_api);
                async move {
                    api.lookup_read_index(tenant, "ns-swr-fg-race", "default")
                        .await
                }
            });
            fg_entered_rx.await.unwrap();

            let _ = bg_release_tx.send(());
            for _ in 0..1024 {
                if swr_api.index_cache_bg_inflight.lock().unwrap().is_empty() {
                    break;
                }
                tokio::task::yield_now().await;
            }
            assert!(swr_api.index_cache_bg_inflight.lock().unwrap().is_empty());

            let _ = fg_release_tx.send(());
            let fg_res = fg_lookup.await.unwrap().unwrap();
            assert_eq!(fg_res.id, rec_b.id);
            assert_eq!(
                swr_api
                    .index_cache
                    .read()
                    .unwrap()
                    .get(
                        &(tenant, "ns-swr-fg-race", "default"),
                        tokio::time::Instant::now(),
                    )
                    .map(|(r, _)| r.id.clone()),
                Some(rec_b.id.clone()),
                "delayed soft refresh for expired A must neither renew A nor block caching replacement B"
            );

            // Explicit refresh holding expired A over an active foreground lookup for B
            // must neither renew A nor invalidate B's pending cache fill.
            swr_memory
                .create_bucket(tenant, "ns-explicit-fg-race")
                .await
                .unwrap();
            let exp_a = Arc::new(
                swr_memory
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-explicit-fg-race",
                        "default",
                        &crate::model::IndexSchema {
                            version: crate::model::FORMAT_VERSION,
                            dimension: 2,
                            metric: crate::model::Metric::Cosine,
                        },
                        Vec::new(),
                        MAX_WARM_HINT_SHARDS,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );
            assert_eq!(
                swr_api
                    .lookup_read_index(tenant, "ns-explicit-fg-race", "default")
                    .await
                    .unwrap()
                    .id,
                exp_a.id
            );
            let (rf_entered_tx, rf_entered_rx) = tokio::sync::oneshot::channel();
            let (rf_release_tx, rf_release_rx) = tokio::sync::oneshot::channel();
            *swr_gated.pending_gate.lock().unwrap() = Some((rf_entered_tx, rf_release_rx));
            let explicit_rf = tokio::spawn({
                let api = Arc::clone(&swr_api);
                let stale = Arc::clone(&exp_a);
                async move {
                    api.refresh_cached_read_index(tenant, "ns-explicit-fg-race", "default", &stale)
                        .await
                }
            });
            rf_entered_rx.await.unwrap();

            tokio::time::advance(INDEX_RECORD_CACHE_TTL + Duration::from_secs(1)).await;
            swr_memory
                .delete_index(tenant, "ns-explicit-fg-race", "default")
                .await
                .unwrap();
            let exp_b = Arc::new(
                swr_memory
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-explicit-fg-race",
                        "default",
                        &crate::model::IndexSchema {
                            version: crate::model::FORMAT_VERSION,
                            dimension: 2,
                            metric: crate::model::Metric::Cosine,
                        },
                        Vec::new(),
                        MAX_WARM_HINT_SHARDS,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );
            assert_ne!(exp_a.id, exp_b.id);

            let (fg_b_entered_tx, fg_b_entered_rx) = tokio::sync::oneshot::channel();
            let (fg_b_release_tx, fg_b_release_rx) = tokio::sync::oneshot::channel();
            *swr_gated.pending_gate.lock().unwrap() = Some((fg_b_entered_tx, fg_b_release_rx));
            let fg_b_lookup = tokio::spawn({
                let api = Arc::clone(&swr_api);
                async move {
                    api.lookup_read_index(tenant, "ns-explicit-fg-race", "default")
                        .await
                }
            });
            fg_b_entered_rx.await.unwrap();

            let _ = rf_release_tx.send(());
            let (rf_res, rf_changed) = explicit_rf.await.unwrap().unwrap();
            assert_eq!(rf_res.id, exp_a.id);
            assert!(!rf_changed);

            let _ = fg_b_release_tx.send(());
            let fg_b_res = fg_b_lookup.await.unwrap().unwrap();
            assert_eq!(fg_b_res.id, exp_b.id);
            assert_eq!(
                swr_api
                    .index_cache
                    .read()
                    .unwrap()
                    .get(
                        &(tenant, "ns-explicit-fg-race", "default"),
                        tokio::time::Instant::now(),
                    )
                    .map(|(r, _)| r.id.clone()),
                Some(exp_b.id.clone()),
                "explicit refresh holding expired A must neither renew A nor block caching active foreground B"
            );

            // Explicit refresh holding expired A with no foreground lookup active must not renew expired A.
            swr_memory
                .create_bucket(tenant, "ns-explicit-expired")
                .await
                .unwrap();
            let idle_a = Arc::new(
                swr_memory
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-explicit-expired",
                        "default",
                        &crate::model::IndexSchema {
                            version: crate::model::FORMAT_VERSION,
                            dimension: 2,
                            metric: crate::model::Metric::Cosine,
                        },
                        Vec::new(),
                        MAX_WARM_HINT_SHARDS,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );
            assert_eq!(
                swr_api
                    .lookup_read_index(tenant, "ns-explicit-expired", "default")
                    .await
                    .unwrap()
                    .id,
                idle_a.id
            );
            let (idle_entered_tx, idle_entered_rx) = tokio::sync::oneshot::channel();
            let (idle_release_tx, idle_release_rx) = tokio::sync::oneshot::channel();
            *swr_gated.pending_gate.lock().unwrap() = Some((idle_entered_tx, idle_release_rx));
            let idle_rf = tokio::spawn({
                let api = Arc::clone(&swr_api);
                let stale = Arc::clone(&idle_a);
                async move {
                    api.refresh_cached_read_index(tenant, "ns-explicit-expired", "default", &stale)
                        .await
                }
            });
            idle_entered_rx.await.unwrap();
            tokio::time::advance(INDEX_RECORD_CACHE_TTL + Duration::from_secs(1)).await;
            let _ = idle_release_tx.send(());
            let _ = idle_rf.await.unwrap().unwrap();
            assert!(
                swr_api
                    .index_cache
                    .read()
                    .unwrap()
                    .get(
                        &(tenant, "ns-explicit-expired", "default"),
                        tokio::time::Instant::now(),
                    )
                    .is_none(),
                "explicit refresh must not renew an entry whose TTL already expired while in flight"
            );

            // Delayed changed explicit refresh with an idle foreground gate cannot publish a
            // superseded replacement B once TTL expires before publication, and still evicts A.
            swr_memory
                .create_bucket(tenant, "ns-explicit-changed-expired")
                .await
                .unwrap();
            let chg_a = Arc::new(
                swr_memory
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-explicit-changed-expired",
                        "default",
                        &crate::model::IndexSchema {
                            version: crate::model::FORMAT_VERSION,
                            dimension: 2,
                            metric: crate::model::Metric::Cosine,
                        },
                        Vec::new(),
                        MAX_WARM_HINT_SHARDS,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );
            assert_eq!(
                swr_api
                    .lookup_read_index(tenant, "ns-explicit-changed-expired", "default")
                    .await
                    .unwrap()
                    .id,
                chg_a.id
            );
            swr_memory
                .delete_index(tenant, "ns-explicit-changed-expired", "default")
                .await
                .unwrap();
            let chg_b = Arc::new(
                swr_memory
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-explicit-changed-expired",
                        "default",
                        &crate::model::IndexSchema {
                            version: crate::model::FORMAT_VERSION,
                            dimension: 2,
                            metric: crate::model::Metric::Cosine,
                        },
                        Vec::new(),
                        MAX_WARM_HINT_SHARDS,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );
            let (chg_entered_tx, chg_entered_rx) = tokio::sync::oneshot::channel();
            let (chg_release_tx, chg_release_rx) = tokio::sync::oneshot::channel();
            *swr_gated.pending_gate.lock().unwrap() = Some((chg_entered_tx, chg_release_rx));
            let changed_rf = tokio::spawn({
                let api = Arc::clone(&swr_api);
                let stale = Arc::clone(&chg_a);
                async move {
                    api.refresh_cached_read_index(
                        tenant,
                        "ns-explicit-changed-expired",
                        "default",
                        &stale,
                    )
                    .await
                }
            });
            chg_entered_rx.await.unwrap();

            tokio::time::advance(INDEX_RECORD_CACHE_TTL + Duration::from_secs(1)).await;
            swr_memory
                .delete_index(tenant, "ns-explicit-changed-expired", "default")
                .await
                .unwrap();
            let chg_c = Arc::new(
                swr_memory
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-explicit-changed-expired",
                        "default",
                        &crate::model::IndexSchema {
                            version: crate::model::FORMAT_VERSION,
                            dimension: 2,
                            metric: crate::model::Metric::Cosine,
                        },
                        Vec::new(),
                        MAX_WARM_HINT_SHARDS,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );
            let _ = chg_release_tx.send(());
            let (chg_rf_res, chg_rf_changed) = changed_rf.await.unwrap().unwrap();
            assert_eq!(chg_rf_res.id, chg_b.id);
            assert!(chg_rf_changed);
            assert!(
                !swr_api.index_cache.read().unwrap().records.contains_key(&(
                    tenant,
                    "ns-explicit-changed-expired",
                    "default"
                )
                    as &dyn IndexKeyRef,),
                "expired changed refresh must evict A without publishing superseded B"
            );
            assert_eq!(
                swr_api
                    .lookup_read_index(tenant, "ns-explicit-changed-expired", "default")
                    .await
                    .unwrap()
                    .id,
                chg_c.id
            );

            // In-TTL delayed changed explicit refresh stamps cache lifetime from fetch_started.
            swr_memory
                .create_bucket(tenant, "ns-explicit-changed-ttl-bound")
                .await
                .unwrap();
            let bnd_a = Arc::new(
                swr_memory
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-explicit-changed-ttl-bound",
                        "default",
                        &crate::model::IndexSchema {
                            version: crate::model::FORMAT_VERSION,
                            dimension: 2,
                            metric: crate::model::Metric::Cosine,
                        },
                        Vec::new(),
                        MAX_WARM_HINT_SHARDS,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );
            assert_eq!(
                swr_api
                    .lookup_read_index(tenant, "ns-explicit-changed-ttl-bound", "default")
                    .await
                    .unwrap()
                    .id,
                bnd_a.id
            );
            swr_memory
                .delete_index(tenant, "ns-explicit-changed-ttl-bound", "default")
                .await
                .unwrap();
            let bnd_b = Arc::new(
                swr_memory
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-explicit-changed-ttl-bound",
                        "default",
                        &crate::model::IndexSchema {
                            version: crate::model::FORMAT_VERSION,
                            dimension: 2,
                            metric: crate::model::Metric::Cosine,
                        },
                        Vec::new(),
                        MAX_WARM_HINT_SHARDS,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );
            let (bnd_entered_tx, bnd_entered_rx) = tokio::sync::oneshot::channel();
            let (bnd_release_tx, bnd_release_rx) = tokio::sync::oneshot::channel();
            *swr_gated.pending_gate.lock().unwrap() = Some((bnd_entered_tx, bnd_release_rx));
            let bnd_rf = tokio::spawn({
                let api = Arc::clone(&swr_api);
                let stale = Arc::clone(&bnd_a);
                async move {
                    api.refresh_cached_read_index(
                        tenant,
                        "ns-explicit-changed-ttl-bound",
                        "default",
                        &stale,
                    )
                    .await
                }
            });
            bnd_entered_rx.await.unwrap();

            tokio::time::advance(INDEX_RECORD_CACHE_TTL / 2 + Duration::from_secs(2)).await;
            let _ = bnd_release_tx.send(());
            let _ = bnd_rf.await.unwrap().unwrap();
            assert_eq!(
                swr_api
                    .index_cache
                    .read()
                    .unwrap()
                    .get(
                        &(tenant, "ns-explicit-changed-ttl-bound", "default"),
                        tokio::time::Instant::now(),
                    )
                    .map(|(r, _)| r.id.clone()),
                Some(bnd_b.id.clone())
            );

            tokio::time::advance(INDEX_RECORD_CACHE_TTL / 2).await;
            assert!(
                swr_api
                    .index_cache
                    .read()
                    .unwrap()
                    .get(
                        &(tenant, "ns-explicit-changed-ttl-bound", "default"),
                        tokio::time::Instant::now(),
                    )
                    .is_none(),
                "changed refresh must expire relative to fetch_started rather than commit time"
            );

            // Original entry expiring between invalidation and deferred publication prevents
            // superseded replacement B from being published even if `fetch_started` is still recent.
            swr_memory
                .create_bucket(tenant, "ns-explicit-deferred-orig-expired")
                .await
                .unwrap();
            let def_a = Arc::new(
                swr_memory
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-explicit-deferred-orig-expired",
                        "default",
                        &crate::model::IndexSchema {
                            version: crate::model::FORMAT_VERSION,
                            dimension: 2,
                            metric: crate::model::Metric::Cosine,
                        },
                        Vec::new(),
                        MAX_WARM_HINT_SHARDS,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );
            assert_eq!(
                swr_api
                    .lookup_read_index(tenant, "ns-explicit-deferred-orig-expired", "default")
                    .await
                    .unwrap()
                    .id,
                def_a.id
            );
            tokio::time::advance(INDEX_RECORD_CACHE_TTL - Duration::from_secs(10)).await;
            swr_memory
                .delete_index(tenant, "ns-explicit-deferred-orig-expired", "default")
                .await
                .unwrap();
            let def_b = Arc::new(
                swr_memory
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-explicit-deferred-orig-expired",
                        "default",
                        &crate::model::IndexSchema {
                            version: crate::model::FORMAT_VERSION,
                            dimension: 2,
                            metric: crate::model::Metric::Cosine,
                        },
                        Vec::new(),
                        MAX_WARM_HINT_SHARDS,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );
            let (def_res, def_changed) = swr_api
                .refresh_cached_read_index_with_async_hook(
                    tenant,
                    "ns-explicit-deferred-orig-expired",
                    "default",
                    &def_a,
                    async {
                        tokio::time::advance(Duration::from_secs(11)).await;
                    },
                )
                .await
                .unwrap();
            assert_eq!(def_res.id, def_b.id);
            assert!(def_changed);
            assert!(
                !swr_api.index_cache.read().unwrap().records.contains_key(&(
                    tenant,
                    "ns-explicit-deferred-orig-expired",
                    "default"
                )
                    as &dyn IndexKeyRef,),
                "deferred publication must abort when original entry expires between invalidation and final insert"
            );
        }

        // 7o. Delayed global-tree warm refresh cannot overwrite a newer foreground cache fill
        //     or commit while a foreground global-tree lookup is in flight.
        {
            struct GatedGlobalTreeHeadBlobStore {
                inner: Arc<dyn crate::storage::BlobStore>,
                pending_gate:
                    std::sync::Mutex<Option<crate::api::query_capacity_tests::CatalogGate>>,
            }

            #[async_trait::async_trait]
            impl crate::storage::BlobStore for GatedGlobalTreeHeadBlobStore {
                async fn put(
                    &self,
                    prefix: &str,
                    data: bytes::Bytes,
                ) -> crate::Result<crate::model::ObjectRef> {
                    self.inner.put(prefix, data).await
                }

                async fn get(
                    &self,
                    reference: &crate::model::ObjectRef,
                ) -> crate::Result<bytes::Bytes> {
                    self.inner.get(reference).await
                }

                async fn get_plaintext_ranges(
                    &self,
                    reference: &crate::model::ObjectRef,
                    ranges: &[std::ops::Range<u64>],
                ) -> crate::Result<Vec<bytes::Bytes>> {
                    self.inner.get_plaintext_ranges(reference, ranges).await
                }

                async fn delete(
                    &self,
                    id: &IndexId,
                    reference: &crate::model::ObjectRef,
                ) -> crate::Result<()> {
                    self.inner.delete(id, reference).await
                }

                async fn read_global_tree_head(
                    &self,
                    key: &str,
                ) -> crate::Result<Option<(bytes::Bytes, Option<String>)>> {
                    let result = self.inner.read_global_tree_head(key).await;
                    let gate = self.pending_gate.lock().unwrap().take();
                    if let Some((entered_tx, release_rx)) = gate {
                        let _ = entered_tx.send(());
                        let _ = release_rx.await;
                    }
                    result
                }

                async fn cas_put_global_tree_head(
                    &self,
                    key: &str,
                    data: bytes::Bytes,
                    expected_etag: Option<&str>,
                ) -> crate::Result<crate::model::ObjectRef> {
                    self.inner
                        .cas_put_global_tree_head(key, data, expected_etag)
                        .await
                }
            }

            let gt_raw_blobs: Arc<dyn crate::storage::BlobStore> =
                Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
                    object_store::memory::InMemory::new(),
                )));
            let gt_gated_blobs = Arc::new(GatedGlobalTreeHeadBlobStore {
                inner: Arc::clone(&gt_raw_blobs),
                pending_gate: std::sync::Mutex::new(None),
            });
            let gt_meta = Arc::new(crate::metadata::memory::MemoryMetadata::new());
            let gt_engine = Arc::new(
                Engine::with_limits(
                    gt_meta.clone(),
                    gt_gated_blobs.clone(),
                    crate::engine::EngineLimits {
                        background_operations: 4,
                        ..crate::engine::EngineLimits::default()
                    },
                )
                .unwrap()
                .with_checkpoint_cache(8 * 1024 * 1024)
                .with_centroid_blocks(true),
            );
            let gt_catalog = Arc::new(crate::catalog::MemoryCatalog::new(gt_meta));
            let gt_api = Arc::new(
                Api::new(
                    Arc::clone(&gt_engine),
                    gt_catalog.clone(),
                    ApiConfig {
                        region: "us-west-2".into(),
                        account_id: "123456789012".into(),
                        writer_owner: "warm-gt-overwrite-test".into(),
                    },
                )
                .unwrap(),
            );

            let gt_schema = crate::model::IndexSchema {
                version: crate::model::FORMAT_VERSION,
                dimension: 2,
                metric: crate::model::Metric::Cosine,
            };

            // Sub-case (a): Warm hint reads tree gen 1, pauses before commit; foreground reads
            //               and caches tree gen 2 without local invalidation; warm hint must not
            //               overwrite gen 2 with stale gen 1.
            gt_catalog
                .create_bucket(tenant, "ns-gt-race-a")
                .await
                .unwrap();
            let rec_gt_a = Arc::new(
                gt_catalog
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-gt-race-a",
                        "default",
                        &gt_schema,
                        Vec::new(),
                        MAX_WARM_HINT_SHARDS,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );
            let shards_a = rec_gt_a.effective_shards().to_vec();
            let reps_gen1: Vec<Vec<Vec<f32>>> = shards_a
                .iter()
                .map(|_| vec![vec![1.0, 0.0], vec![0.0, 1.0]])
                .collect();
            let digests_gen1: Vec<String> = (0..shards_a.len())
                .map(|i| format!("digest-gen1-{i}"))
                .collect();
            let head1 = crate::checkpoint::build_and_publish_global_read_tree_from_representatives(
                gt_raw_blobs.as_ref(),
                tenant,
                &rec_gt_a.id.index,
                &gt_schema,
                &shards_a,
                reps_gen1,
                digests_gen1,
                2,
                1,
            )
            .await
            .unwrap();

            let (wh_entered_tx, wh_entered_rx) = tokio::sync::oneshot::channel();
            let (wh_release_tx, wh_release_rx) = tokio::sync::oneshot::channel();
            *gt_gated_blobs.pending_gate.lock().unwrap() = Some((wh_entered_tx, wh_release_rx));
            let wh_res = gt_api
                .hint_cache_warm_lookup_and_trigger(tenant, "ns-gt-race-a", "default")
                .await
                .unwrap();
            assert_eq!(wh_res.status, CacheWarmStatus::Accepted);
            wh_entered_rx.await.unwrap();

            let reps_gen2: Vec<Vec<Vec<f32>>> = shards_a
                .iter()
                .map(|_| vec![vec![0.0, 1.0], vec![1.0, 0.0]])
                .collect();
            let digests_gen2: Vec<String> = (0..shards_a.len())
                .map(|i| format!("digest-gen2-{i}"))
                .collect();
            let head2 = crate::checkpoint::build_and_publish_global_read_tree_from_representatives(
                gt_raw_blobs.as_ref(),
                tenant,
                &rec_gt_a.id.index,
                &gt_schema,
                &shards_a,
                reps_gen2,
                digests_gen2.clone(),
                2,
                1,
            )
            .await
            .unwrap();
            assert_ne!(head1.tree_uuid, head2.tree_uuid);

            let fg_loaded_a = gt_api
                .load_cached_global_tree(tenant, &rec_gt_a.id.index)
                .await
                .unwrap()
                .expect("foreground lookup must load tree gen 2");
            assert_eq!(fg_loaded_a.manifest.shard_manifest_digests, digests_gen2);

            let _ = wh_release_tx.send(());
            gt_api
                .wait_for_warm_hint(tenant, "ns-gt-race-a", "default")
                .await;
            let ev_ep = gt_engine.current_tenant_eviction_epoch(tenant);
            let cached_after_a = gt_api
                .global_tree_cache
                .read()
                .unwrap()
                .get(
                    &(tenant, rec_gt_a.id.index.as_str()),
                    tokio::time::Instant::now(),
                    ev_ep,
                )
                .and_then(|(tree, _)| tree)
                .expect("gen 2 global tree must remain cached");
            assert_eq!(
                cached_after_a.manifest.shard_manifest_digests, digests_gen2,
                "delayed warm refresh holding gen 1 must not overwrite newer foreground tree gen 2"
            );

            // Sub-case (b): Warm hint reads tree gen 1 and pauses before commit while a
            //               foreground lookup for gen 2 is active in `global_tree_inflight`;
            //               warm hint releases first and must yield without writing gen 1 or
            //               blocking foreground gen 2 from populating `GlobalTreeCache`.
            gt_catalog
                .create_bucket(tenant, "ns-gt-race-b")
                .await
                .unwrap();
            let rec_gt_b = Arc::new(
                gt_catalog
                    .create_sharded_index_with_routing(
                        tenant,
                        "ns-gt-race-b",
                        "default",
                        &gt_schema,
                        Vec::new(),
                        MAX_WARM_HINT_SHARDS,
                        crate::catalog::ShardRouting::KeyHash,
                    )
                    .await
                    .unwrap(),
            );
            let shards_b = rec_gt_b.effective_shards().to_vec();
            let b_reps_gen1: Vec<Vec<Vec<f32>>> = shards_b
                .iter()
                .map(|_| vec![vec![1.0, 0.0], vec![0.0, 1.0]])
                .collect();
            let b_digests_gen1: Vec<String> = (0..shards_b.len())
                .map(|i| format!("b-digest-gen1-{i}"))
                .collect();
            let b_head1 =
                crate::checkpoint::build_and_publish_global_read_tree_from_representatives(
                    gt_raw_blobs.as_ref(),
                    tenant,
                    &rec_gt_b.id.index,
                    &gt_schema,
                    &shards_b,
                    b_reps_gen1,
                    b_digests_gen1,
                    2,
                    1,
                )
                .await
                .unwrap();

            let (wh_b_entered_tx, wh_b_entered_rx) = tokio::sync::oneshot::channel();
            let (wh_b_release_tx, wh_b_release_rx) = tokio::sync::oneshot::channel();
            *gt_gated_blobs.pending_gate.lock().unwrap() = Some((wh_b_entered_tx, wh_b_release_rx));
            let wh_b_res = gt_api
                .hint_cache_warm_lookup_and_trigger(tenant, "ns-gt-race-b", "default")
                .await
                .unwrap();
            assert_eq!(wh_b_res.status, CacheWarmStatus::Accepted);
            wh_b_entered_rx.await.unwrap();

            let b_reps_gen2: Vec<Vec<Vec<f32>>> = shards_b
                .iter()
                .map(|_| vec![vec![0.0, 1.0], vec![1.0, 0.0]])
                .collect();
            let b_digests_gen2: Vec<String> = (0..shards_b.len())
                .map(|i| format!("b-digest-gen2-{i}"))
                .collect();
            let b_head2 =
                crate::checkpoint::build_and_publish_global_read_tree_from_representatives(
                    gt_raw_blobs.as_ref(),
                    tenant,
                    &rec_gt_b.id.index,
                    &gt_schema,
                    &shards_b,
                    b_reps_gen2,
                    b_digests_gen2.clone(),
                    2,
                    1,
                )
                .await
                .unwrap();
            assert_ne!(b_head1.tree_uuid, b_head2.tree_uuid);

            let (fg_gt_entered_tx, fg_gt_entered_rx) = tokio::sync::oneshot::channel();
            let (fg_gt_release_tx, fg_gt_release_rx) = tokio::sync::oneshot::channel();
            *gt_gated_blobs.pending_gate.lock().unwrap() =
                Some((fg_gt_entered_tx, fg_gt_release_rx));
            let fg_gt_lookup = tokio::spawn({
                let api = Arc::clone(&gt_api);
                let logical_id = rec_gt_b.id.index.clone();
                async move { api.load_cached_global_tree(tenant, &logical_id).await }
            });
            fg_gt_entered_rx.await.unwrap();

            let _ = wh_b_release_tx.send(());
            gt_api
                .wait_for_warm_hint(tenant, "ns-gt-race-b", "default")
                .await;
            assert!(
                gt_api
                    .global_tree_cache
                    .read()
                    .unwrap()
                    .get(
                        &(tenant, rec_gt_b.id.index.as_str()),
                        tokio::time::Instant::now(),
                        ev_ep,
                    )
                    .is_none(),
                "warm hint must yield to active foreground global-tree lookup without inserting stale gen 1"
            );

            let _ = fg_gt_release_tx.send(());
            let fg_loaded_b = fg_gt_lookup.await.unwrap().unwrap().unwrap();
            assert_eq!(fg_loaded_b.manifest.shard_manifest_digests, b_digests_gen2);
            let cached_after_b = gt_api
                .global_tree_cache
                .read()
                .unwrap()
                .get(
                    &(tenant, rec_gt_b.id.index.as_str()),
                    tokio::time::Instant::now(),
                    ev_ep,
                )
                .and_then(|(tree, _)| tree)
                .expect("foreground gen 2 global tree must be cached");
            assert_eq!(
                cached_after_b.manifest.shard_manifest_digests,
                b_digests_gen2
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn foreground_catalog_miss_invalidates_retired_warm_flight_and_preserves_replacement() {
        use std::sync::atomic::AtomicUsize;
        use tokio::sync::oneshot;

        let tenant = "tenant-fg-miss";
        let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
        let catalog = Arc::new(super::query_capacity_tests::GatedCountingCatalog {
            inner: crate::catalog::MemoryCatalog::new(metadata.clone()),
            get_calls: AtomicUsize::new(0),
            pending_gate: std::sync::Mutex::new(None),
            next_get_error: std::sync::Mutex::new(None),
        });
        let blobs = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let engine = Arc::new(
            Engine::new(metadata, blobs)
                .with_checkpoint_cache(8 * 1024 * 1024)
                .with_centroid_blocks(true),
        );
        let api = Arc::new(
            Api::new(
                Arc::clone(&engine),
                catalog.clone(),
                ApiConfig {
                    region: "us-west-2".into(),
                    account_id: "123456789012".into(),
                    writer_owner: "fg-miss-test".into(),
                },
            )
            .unwrap(),
        );
        let schema = crate::model::IndexSchema {
            version: crate::model::FORMAT_VERSION,
            dimension: 2,
            metric: crate::model::Metric::Cosine,
        };

        // Case A: foreground NotFound on an expired cache record invalidates expired record,
        // active warm flight, and cached global tree for the deleted index.
        catalog.create_bucket(tenant, "ns-fg-miss").await.unwrap();
        let rec_a = Arc::new(
            catalog
                .create_index(tenant, "ns-fg-miss", "default", &schema)
                .await
                .unwrap(),
        );
        let (loaded_a, _, _) = api
            .lookup_read_index_with_epoch(tenant, "ns-fg-miss", "default")
            .await
            .unwrap();
        assert_eq!(loaded_a.id, rec_a.id);

        let ev_ep = engine.current_tenant_eviction_epoch(tenant);
        api.global_tree_cache.write().unwrap().insert(
            GlobalTreeKey(tenant.into(), rec_a.id.index.clone()),
            None,
            tokio::time::Instant::now(),
            ev_ep,
        );
        let held_bg_a = engine.acquire_all_background_permits_for_test().await;
        let warm_a = api.trigger_cache_warm_hint_fenced(Arc::clone(&rec_a), None);
        assert_eq!(warm_a.status, CacheWarmStatus::Accepted);
        assert!(
            api.warm_hint_tracker
                .lock()
                .unwrap()
                .in_flight
                .get(&(tenant, "ns-fg-miss", "default") as &dyn IndexKeyRef)
                .is_some_and(|flight| flight.physical_index_id == rec_a.id.index),
            "warm flight for rec_a must be active before foreground expiration miss"
        );

        tokio::time::advance(INDEX_RECORD_CACHE_TTL + Duration::from_secs(1)).await;
        catalog
            .inner
            .delete_index(tenant, "ns-fg-miss", "default")
            .await
            .unwrap();

        let miss_res = api
            .lookup_read_index_with_epoch(tenant, "ns-fg-miss", "default")
            .await;
        assert!(matches!(
            miss_res,
            Err(Failure {
                code: "NotFoundException",
                ..
            })
        ));
        assert!(
            !api.index_cache
                .read()
                .unwrap()
                .records
                .contains_key(&(tenant, "ns-fg-miss", "default") as &dyn IndexKeyRef),
            "expired index cache entry must be removed on foreground NotFound"
        );
        assert!(
            !api.warm_hint_tracker
                .lock()
                .unwrap()
                .in_flight
                .contains_key(&(tenant, "ns-fg-miss", "default") as &dyn IndexKeyRef),
            "active warm flight for deleted index must be invalidated on foreground NotFound"
        );
        assert!(
            !api.global_tree_cache
                .read()
                .unwrap()
                .entries
                .contains_key(&(tenant, rec_a.id.index.as_str()) as &dyn GlobalTreeKeyRef),
            "global tree entry for deleted index must be retired on foreground NotFound"
        );
        drop(held_bg_a);

        // Case B: intervening replacement inserted while foreground lookup is in-flight must NOT
        // be invalidated when the stale foreground lookup returns NotFound.
        catalog
            .create_bucket(tenant, "ns-fg-replace")
            .await
            .unwrap();
        let rec_old = Arc::new(
            catalog
                .create_index(tenant, "ns-fg-replace", "default", &schema)
                .await
                .unwrap(),
        );
        api.lookup_read_index_with_epoch(tenant, "ns-fg-replace", "default")
            .await
            .unwrap();
        tokio::time::advance(INDEX_RECORD_CACHE_TTL + Duration::from_secs(1)).await;
        catalog
            .inner
            .delete_index(tenant, "ns-fg-replace", "default")
            .await
            .unwrap();

        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        *catalog.pending_gate.lock().unwrap() = Some((entered_tx, release_rx));
        let api_fg = Arc::clone(&api);
        let fg_task = tokio::spawn(async move {
            api_fg
                .lookup_read_index_with_epoch(tenant, "ns-fg-replace", "default")
                .await
        });
        entered_rx.await.unwrap();

        let held_bg_b = engine.acquire_all_background_permits_for_test().await;
        let mut rec_new_val = (*rec_old).clone();
        rec_new_val.id.index = format!("{}-replacement", rec_old.id.index);
        let rec_new = Arc::new(rec_new_val);
        {
            let mut guard = api.index_cache.write().unwrap();
            api.index_cache_epoch.fetch_add(1, Ordering::AcqRel);
            guard.insert(
                IndexCacheKey(tenant.into(), "ns-fg-replace".into(), "default".into()),
                Arc::clone(&rec_new),
                tokio::time::Instant::now(),
            );
        }
        let warm_new = api.trigger_cache_warm_hint_fenced(Arc::clone(&rec_new), None);
        assert_eq!(warm_new.status, CacheWarmStatus::Accepted);

        let _ = release_tx.send(());
        let stale_miss = fg_task.await.unwrap();
        assert!(matches!(
            stale_miss,
            Err(Failure {
                code: "NotFoundException",
                ..
            })
        ));
        assert_eq!(
            api.index_cache
                .read()
                .unwrap()
                .records
                .get(&(tenant, "ns-fg-replace", "default") as &dyn IndexKeyRef)
                .map(|(_, r)| r.id.index.as_str()),
            Some(rec_new.id.index.as_str()),
            "intervening replacement record must be preserved on stale foreground NotFound"
        );
        assert!(
            api.warm_hint_tracker
                .lock()
                .unwrap()
                .in_flight
                .get(&(tenant, "ns-fg-replace", "default") as &dyn IndexKeyRef)
                .is_some_and(|flight| flight.physical_index_id == rec_new.id.index),
            "intervening replacement warm flight must be preserved on stale foreground NotFound"
        );
        drop(held_bg_b);

        // Case C: foreground NotFound after expired index_cache entry was pruned by capacity pressure
        // (empty-slot miss) must still retire the matching warm flight and cached global tree.
        catalog.create_bucket(tenant, "ns-fg-pruned").await.unwrap();
        let rec_c = Arc::new(
            catalog
                .create_index(tenant, "ns-fg-pruned", "default", &schema)
                .await
                .unwrap(),
        );
        api.lookup_read_index_with_epoch(tenant, "ns-fg-pruned", "default")
            .await
            .unwrap();
        api.global_tree_cache.write().unwrap().insert(
            GlobalTreeKey(tenant.into(), rec_c.id.index.clone()),
            None,
            tokio::time::Instant::now(),
            ev_ep,
        );
        let held_bg_c = engine.acquire_all_background_permits_for_test().await;
        let warm_c = api.trigger_cache_warm_hint_fenced(Arc::clone(&rec_c), None);
        assert_eq!(warm_c.status, CacheWarmStatus::Accepted);
        // Simulate unrelated capacity eviction removing `rec_c` from index_cache without retiring its flight.
        api.index_cache
            .write()
            .unwrap()
            .records
            .remove(&(tenant, "ns-fg-pruned", "default") as &dyn IndexKeyRef);
        catalog
            .inner
            .delete_index(tenant, "ns-fg-pruned", "default")
            .await
            .unwrap();

        let pruned_miss = api
            .lookup_read_index_with_epoch(tenant, "ns-fg-pruned", "default")
            .await;
        assert!(matches!(
            pruned_miss,
            Err(Failure {
                code: "NotFoundException",
                ..
            })
        ));
        assert!(
            !api.warm_hint_tracker
                .lock()
                .unwrap()
                .in_flight
                .contains_key(&(tenant, "ns-fg-pruned", "default") as &dyn IndexKeyRef),
            "empty-slot foreground NotFound must retire matching warm flight left after pruning"
        );
        assert!(
            !api.global_tree_cache
                .read()
                .unwrap()
                .entries
                .contains_key(&(tenant, rec_c.id.index.as_str()) as &dyn GlobalTreeKeyRef),
            "empty-slot foreground NotFound must retire cached global tree for pruned index"
        );
        drop(held_bg_c);

        // Case D: empty-slot foreground NotFound must advance the empty slot version so a delayed
        // explicit refresh cannot publish a stale replacement record after deletion.
        catalog
            .create_bucket(tenant, "ns-empty-fence")
            .await
            .unwrap();
        let rec_d = Arc::new(
            catalog
                .create_index(tenant, "ns-empty-fence", "default", &schema)
                .await
                .unwrap(),
        );
        let mut stale_d = (*rec_d).clone();
        stale_d.id.index = format!("{}-stale", rec_d.id.index);

        let (bump_entered_tx, bump_entered_rx) = oneshot::channel();
        let (bump_release_tx, bump_release_rx) = oneshot::channel();
        let api_rf = Arc::clone(&api);
        let rf_task = tokio::spawn(async move {
            api_rf
                .refresh_cached_read_index_inner(
                    tenant,
                    "ns-empty-fence",
                    "default",
                    &stale_d,
                    async move {
                        let _ = bump_entered_tx.send(());
                        let _ = bump_release_rx.await;
                    },
                )
                .await
        });
        bump_entered_rx.await.unwrap();

        catalog
            .inner
            .delete_index(tenant, "ns-empty-fence", "default")
            .await
            .unwrap();
        let fg_empty_miss = api
            .lookup_read_index_with_epoch(tenant, "ns-empty-fence", "default")
            .await;
        assert!(matches!(
            fg_empty_miss,
            Err(Failure {
                code: "NotFoundException",
                ..
            })
        ));

        let _ = bump_release_tx.send(());
        let rf_res = rf_task.await.unwrap().unwrap();
        assert_eq!(rf_res.0.id, rec_d.id);
        assert!(
            !api.index_cache.read().unwrap().records.contains_key(&(
                tenant,
                "ns-empty-fence",
                "default"
            )
                as &dyn IndexKeyRef),
            "delayed explicit refresh must not resurrect deleted index after empty-slot foreground NotFound"
        );

        // Case E1: active warm flight transitioning to `recent` during an empty-slot foreground
        // NotFound must still pop `recent` and retire cached global-tree state.
        catalog.create_bucket(tenant, "ns-fg-e1").await.unwrap();
        let rec_e1 = Arc::new(
            catalog
                .create_index(tenant, "ns-fg-e1", "default", &schema)
                .await
                .unwrap(),
        );
        api.lookup_read_index_with_epoch(tenant, "ns-fg-e1", "default")
            .await
            .unwrap();
        api.global_tree_cache.write().unwrap().insert(
            GlobalTreeKey(tenant.into(), rec_e1.id.index.clone()),
            None,
            tokio::time::Instant::now(),
            ev_ep,
        );
        let held_bg_e1 = engine.acquire_all_background_permits_for_test().await;
        let warm_e1 = api.trigger_cache_warm_hint_fenced(Arc::clone(&rec_e1), None);
        assert_eq!(warm_e1.status, CacheWarmStatus::Accepted);
        api.index_cache
            .write()
            .unwrap()
            .records
            .remove(&(tenant, "ns-fg-e1", "default") as &dyn IndexKeyRef);
        let (e1_entered_tx, e1_entered_rx) = oneshot::channel();
        let (e1_release_tx, e1_release_rx) = oneshot::channel();
        *catalog.pending_gate.lock().unwrap() = Some((e1_entered_tx, e1_release_rx));
        let api_e1 = Arc::clone(&api);
        let e1_task = tokio::spawn(async move {
            api_e1
                .lookup_read_index_with_epoch(tenant, "ns-fg-e1", "default")
                .await
        });
        e1_entered_rx.await.unwrap();
        drop(held_bg_e1);
        api.wait_for_warm_hint(tenant, "ns-fg-e1", "default").await;
        assert!(
            api.warm_hint_tracker
                .lock()
                .unwrap()
                .recent
                .peek(&(tenant, "ns-fg-e1", "default") as &dyn IndexKeyRef)
                .is_some_and(|entry| entry.physical_index_id == rec_e1.id.index),
            "warm flight must transition into recent while foreground lookup is pending"
        );
        catalog
            .inner
            .delete_index(tenant, "ns-fg-e1", "default")
            .await
            .unwrap();
        let _ = e1_release_tx.send(());
        let e1_res = e1_task.await.unwrap();
        assert!(matches!(
            e1_res,
            Err(Failure {
                code: "NotFoundException",
                ..
            })
        ));
        assert!(
            api.warm_hint_tracker
                .lock()
                .unwrap()
                .recent
                .peek(&(tenant, "ns-fg-e1", "default") as &dyn IndexKeyRef)
                .is_none(),
            "empty-slot NotFound must retire warm flight that completed into recent during lookup"
        );
        assert!(
            !api.global_tree_cache
                .read()
                .unwrap()
                .entries
                .contains_key(&(tenant, rec_e1.id.index.as_str()) as &dyn GlobalTreeKeyRef),
            "empty-slot NotFound must retire global tree after active-to-recent warm completion"
        );

        // Case E2: warm flight completed into `recent` before an empty-slot foreground NotFound
        // must pop `recent` and retire its cached global tree.
        catalog.create_bucket(tenant, "ns-fg-e2").await.unwrap();
        let rec_e2 = Arc::new(
            catalog
                .create_index(tenant, "ns-fg-e2", "default", &schema)
                .await
                .unwrap(),
        );
        api.lookup_read_index_with_epoch(tenant, "ns-fg-e2", "default")
            .await
            .unwrap();
        let warm_e2 = api.trigger_cache_warm_hint_fenced(Arc::clone(&rec_e2), None);
        assert_eq!(warm_e2.status, CacheWarmStatus::Accepted);
        api.wait_for_warm_hint(tenant, "ns-fg-e2", "default").await;
        assert!(
            api.warm_hint_tracker
                .lock()
                .unwrap()
                .recent
                .peek(&(tenant, "ns-fg-e2", "default") as &dyn IndexKeyRef)
                .is_some_and(|entry| entry.physical_index_id == rec_e2.id.index)
        );
        api.global_tree_cache.write().unwrap().insert(
            GlobalTreeKey(tenant.into(), rec_e2.id.index.clone()),
            None,
            tokio::time::Instant::now(),
            ev_ep,
        );
        api.index_cache
            .write()
            .unwrap()
            .records
            .remove(&(tenant, "ns-fg-e2", "default") as &dyn IndexKeyRef);
        catalog
            .inner
            .delete_index(tenant, "ns-fg-e2", "default")
            .await
            .unwrap();
        let e2_res = api
            .lookup_read_index_with_epoch(tenant, "ns-fg-e2", "default")
            .await;
        assert!(matches!(
            e2_res,
            Err(Failure {
                code: "NotFoundException",
                ..
            })
        ));
        assert!(
            api.warm_hint_tracker
                .lock()
                .unwrap()
                .recent
                .peek(&(tenant, "ns-fg-e2", "default") as &dyn IndexKeyRef)
                .is_none(),
            "empty-slot NotFound must clear pre-existing recent warm entry"
        );
        assert!(
            !api.global_tree_cache
                .read()
                .unwrap()
                .entries
                .contains_key(&(tenant, rec_e2.id.index.as_str()) as &dyn GlobalTreeKeyRef),
            "empty-slot NotFound must retire global tree cached by recent warm entry"
        );

        // Case F: unrelated namespace invalidation while A's foreground lookup is in-flight must
        // not suppress retirement of A on NotFound.
        catalog
            .create_bucket(tenant, "ns-fg-unrelated-a")
            .await
            .unwrap();
        catalog
            .create_bucket(tenant, "ns-fg-unrelated-b")
            .await
            .unwrap();
        let rec_fa = Arc::new(
            catalog
                .create_index(tenant, "ns-fg-unrelated-a", "default", &schema)
                .await
                .unwrap(),
        );
        catalog
            .create_index(tenant, "ns-fg-unrelated-b", "default", &schema)
            .await
            .unwrap();
        api.lookup_read_index_with_epoch(tenant, "ns-fg-unrelated-a", "default")
            .await
            .unwrap();
        api.lookup_read_index_with_epoch(tenant, "ns-fg-unrelated-b", "default")
            .await
            .unwrap();
        api.global_tree_cache.write().unwrap().insert(
            GlobalTreeKey(tenant.into(), rec_fa.id.index.clone()),
            None,
            tokio::time::Instant::now(),
            ev_ep,
        );
        let held_bg_f = engine.acquire_all_background_permits_for_test().await;
        let warm_fa = api.trigger_cache_warm_hint_fenced(Arc::clone(&rec_fa), None);
        assert_eq!(warm_fa.status, CacheWarmStatus::Accepted);
        tokio::time::advance(INDEX_RECORD_CACHE_TTL + Duration::from_secs(1)).await;
        catalog
            .inner
            .delete_index(tenant, "ns-fg-unrelated-a", "default")
            .await
            .unwrap();
        let (f_entered_tx, f_entered_rx) = oneshot::channel();
        let (f_release_tx, f_release_rx) = oneshot::channel();
        *catalog.pending_gate.lock().unwrap() = Some((f_entered_tx, f_release_rx));
        let api_fa = Arc::clone(&api);
        let fa_task = tokio::spawn(async move {
            api_fa
                .lookup_read_index_with_epoch(tenant, "ns-fg-unrelated-a", "default")
                .await
        });
        f_entered_rx.await.unwrap();
        api.invalidate_cached_index(tenant, "ns-fg-unrelated-b", "default");
        let _ = f_release_tx.send(());
        let fa_res = fa_task.await.unwrap();
        assert!(matches!(
            fa_res,
            Err(Failure {
                code: "NotFoundException",
                ..
            })
        ));
        assert!(
            !api.index_cache.read().unwrap().records.contains_key(&(
                tenant,
                "ns-fg-unrelated-a",
                "default"
            )
                as &dyn IndexKeyRef),
            "unrelated namespace invalidation must not preserve expired record on NotFound"
        );
        assert!(
            !api.warm_hint_tracker
                .lock()
                .unwrap()
                .in_flight
                .contains_key(&(tenant, "ns-fg-unrelated-a", "default") as &dyn IndexKeyRef),
            "unrelated namespace invalidation must not preserve active warm flight on NotFound"
        );
        assert!(
            !api.global_tree_cache
                .read()
                .unwrap()
                .entries
                .contains_key(&(tenant, rec_fa.id.index.as_str()) as &dyn GlobalTreeKeyRef),
            "unrelated namespace invalidation must not preserve global tree on NotFound"
        );
        drop(held_bg_f);

        // Case G: successful foreground lookup returning replacement B after capacity pruning of A
        // must retire A's surviving active flight and recent entry along with A's global tree.
        for (ns, recent_mode) in [("ns-fg-prune-replace", false), ("ns-fg-prune-recent", true)] {
            catalog.create_bucket(tenant, ns).await.unwrap();
            let rec_old_g = Arc::new(
                catalog
                    .create_index(tenant, ns, "default", &schema)
                    .await
                    .unwrap(),
            );
            api.lookup_read_index_with_epoch(tenant, ns, "default")
                .await
                .unwrap();
            let mut held_bg_g = None;
            if recent_mode {
                let warm_g = api.trigger_cache_warm_hint_fenced(Arc::clone(&rec_old_g), None);
                assert_eq!(warm_g.status, CacheWarmStatus::Accepted);
                api.wait_for_warm_hint(tenant, ns, "default").await;
            } else {
                held_bg_g = Some(engine.acquire_all_background_permits_for_test().await);
                let warm_g = api.trigger_cache_warm_hint_fenced(Arc::clone(&rec_old_g), None);
                assert_eq!(warm_g.status, CacheWarmStatus::Accepted);
            }
            api.global_tree_cache.write().unwrap().insert(
                GlobalTreeKey(tenant.into(), rec_old_g.id.index.clone()),
                None,
                tokio::time::Instant::now(),
                ev_ep,
            );
            api.index_cache
                .write()
                .unwrap()
                .records
                .remove(&(tenant, ns, "default") as &dyn IndexKeyRef);
            catalog
                .inner
                .delete_index(tenant, ns, "default")
                .await
                .unwrap();
            let rec_new_g = Arc::new(
                catalog
                    .create_index(tenant, ns, "default", &schema)
                    .await
                    .unwrap(),
            );
            assert_ne!(rec_old_g.id.index, rec_new_g.id.index);

            let (loaded_g, hit_g, _) = api
                .lookup_read_index_with_epoch(tenant, ns, "default")
                .await
                .unwrap();
            assert!(!hit_g);
            assert_eq!(loaded_g.id, rec_new_g.id);
            assert_eq!(
                api.index_cache
                    .read()
                    .unwrap()
                    .records
                    .get(&(tenant, ns, "default") as &dyn IndexKeyRef)
                    .map(|(_, r)| r.id.index.as_str()),
                Some(rec_new_g.id.index.as_str()),
                "{ns}: replacement B must be installed in index_cache"
            );
            {
                let tracker = api.warm_hint_tracker.lock().unwrap();
                assert!(
                    !tracker
                        .in_flight
                        .contains_key(&(tenant, ns, "default") as &dyn IndexKeyRef),
                    "{ns}: old warm flight for pruned A must be retired on replacement B"
                );
                assert!(
                    tracker
                        .recent
                        .peek(&(tenant, ns, "default") as &dyn IndexKeyRef)
                        .is_none(),
                    "{ns}: old recent warm entry for pruned A must be retired on replacement B"
                );
            }
            assert!(
                !api.global_tree_cache
                    .read()
                    .unwrap()
                    .entries
                    .contains_key(&(tenant, rec_old_g.id.index.as_str()) as &dyn GlobalTreeKeyRef),
                "{ns}: cached global tree for pruned A must be retired on replacement B"
            );
            drop(held_bg_g);
        }

        // Case H: CatalogError::Conflict takes the same foreground miss retirement path.
        catalog
            .create_bucket(tenant, "ns-fg-conflict")
            .await
            .unwrap();
        let rec_h = Arc::new(
            catalog
                .create_index(tenant, "ns-fg-conflict", "default", &schema)
                .await
                .unwrap(),
        );
        api.lookup_read_index_with_epoch(tenant, "ns-fg-conflict", "default")
            .await
            .unwrap();
        api.global_tree_cache.write().unwrap().insert(
            GlobalTreeKey(tenant.into(), rec_h.id.index.clone()),
            None,
            tokio::time::Instant::now(),
            ev_ep,
        );
        let held_bg_h = engine.acquire_all_background_permits_for_test().await;
        let warm_h = api.trigger_cache_warm_hint_fenced(Arc::clone(&rec_h), None);
        assert_eq!(warm_h.status, CacheWarmStatus::Accepted);
        tokio::time::advance(INDEX_RECORD_CACHE_TTL + Duration::from_secs(1)).await;
        *catalog.next_get_error.lock().unwrap() = Some(CatalogError::Conflict);
        let conflict_res = api
            .lookup_read_index_with_epoch(tenant, "ns-fg-conflict", "default")
            .await;
        assert!(matches!(
            conflict_res,
            Err(Failure {
                code: "ConflictException",
                ..
            })
        ));
        assert!(
            !api.index_cache.read().unwrap().records.contains_key(&(
                tenant,
                "ns-fg-conflict",
                "default"
            )
                as &dyn IndexKeyRef),
            "Conflict miss must remove expired index_cache record"
        );
        assert!(
            !api.warm_hint_tracker
                .lock()
                .unwrap()
                .in_flight
                .contains_key(&(tenant, "ns-fg-conflict", "default") as &dyn IndexKeyRef),
            "Conflict miss must retire active warm flight"
        );
        assert!(
            !api.global_tree_cache
                .read()
                .unwrap()
                .entries
                .contains_key(&(tenant, rec_h.id.index.as_str()) as &dyn GlobalTreeKeyRef),
            "Conflict miss must retire cached global tree"
        );
        drop(held_bg_h);
    }

    #[tokio::test(start_paused = true)]
    async fn concurrent_passive_cache_pruning_preserves_foreground_retirement_and_replacement_fence()
     {
        use std::sync::atomic::AtomicUsize;
        use tokio::sync::oneshot;

        let tenant = "tenant-passive-prune";
        let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
        let catalog = Arc::new(super::query_capacity_tests::GatedCountingCatalog {
            inner: crate::catalog::MemoryCatalog::new(metadata.clone()),
            get_calls: AtomicUsize::new(0),
            pending_gate: std::sync::Mutex::new(None),
            next_get_error: std::sync::Mutex::new(None),
        });
        let blobs = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let engine = Arc::new(
            Engine::new(metadata, blobs)
                .with_checkpoint_cache(8 * 1024 * 1024)
                .with_centroid_blocks(true),
        );
        let api = Arc::new(
            Api::new(
                Arc::clone(&engine),
                catalog.clone(),
                ApiConfig {
                    region: "us-west-2".into(),
                    account_id: "123456789012".into(),
                    writer_owner: "passive-prune-test".into(),
                },
            )
            .unwrap(),
        );
        let schema = crate::model::IndexSchema {
            version: crate::model::FORMAT_VERSION,
            dimension: 2,
            metric: crate::model::Metric::Cosine,
        };
        let ev_ep = engine.current_tenant_eviction_epoch(tenant);

        // Passive TTL sweep triggered by an unrelated namespace insertion while A's lookup is
        // in-flight must still retire A's warm state and physical caches on NotFound, Conflict,
        // and replacement Ok(rec_b).
        #[derive(Clone, Copy)]
        enum OutcomeKind {
            NotFound,
            Conflict,
            Replacement,
        }
        for (idx, kind) in [
            OutcomeKind::NotFound,
            OutcomeKind::Conflict,
            OutcomeKind::Replacement,
        ]
        .into_iter()
        .enumerate()
        {
            let ns = format!("ns-prune-{idx}");
            let trig_ns = format!("ns-prune-trig-{idx}");
            catalog.create_bucket(tenant, &ns).await.unwrap();
            catalog.create_bucket(tenant, &trig_ns).await.unwrap();
            let rec_a = Arc::new(
                catalog
                    .create_index(tenant, &ns, "default", &schema)
                    .await
                    .unwrap(),
            );
            catalog
                .create_index(tenant, &trig_ns, "default", &schema)
                .await
                .unwrap();
            api.lookup_read_index_with_epoch(tenant, &ns, "default")
                .await
                .unwrap();
            api.global_tree_cache.write().unwrap().insert(
                GlobalTreeKey(tenant.into(), rec_a.id.index.clone()),
                None,
                tokio::time::Instant::now(),
                ev_ep,
            );
            let held_bg = engine.acquire_all_background_permits_for_test().await;
            let warm_res = api.trigger_cache_warm_hint_fenced(Arc::clone(&rec_a), None);
            assert_eq!(warm_res.status, CacheWarmStatus::Accepted);

            tokio::time::advance(INDEX_RECORD_CACHE_TTL + Duration::from_secs(1)).await;

            let (entered_tx, entered_rx) = oneshot::channel();
            let (release_tx, release_rx) = oneshot::channel();
            *catalog.pending_gate.lock().unwrap() = Some((entered_tx, release_rx));
            let api_fg = Arc::clone(&api);
            let ns_fg = ns.clone();
            let fg_task = tokio::spawn(async move {
                api_fg
                    .lookup_read_index_with_epoch(tenant, &ns_fg, "default")
                    .await
            });
            entered_rx.await.unwrap();

            // Unrelated lookup inserts into index_cache and passively prunes expired `ns`.
            api.lookup_read_index_with_epoch(tenant, &trig_ns, "default")
                .await
                .unwrap();
            assert!(
                !api.index_cache.read().unwrap().records.contains_key(&(
                    tenant,
                    ns.as_str(),
                    "default"
                )
                    as &dyn IndexKeyRef),
                "{ns}: unrelated insert must have passively pruned expired record"
            );

            let expected_replacement = match kind {
                OutcomeKind::NotFound => {
                    catalog
                        .inner
                        .delete_index(tenant, &ns, "default")
                        .await
                        .unwrap();
                    None
                }
                OutcomeKind::Conflict => {
                    *catalog.next_get_error.lock().unwrap() = Some(CatalogError::Conflict);
                    None
                }
                OutcomeKind::Replacement => {
                    catalog
                        .inner
                        .delete_index(tenant, &ns, "default")
                        .await
                        .unwrap();
                    Some(Arc::new(
                        catalog
                            .create_index(tenant, &ns, "default", &schema)
                            .await
                            .unwrap(),
                    ))
                }
            };

            let _ = release_tx.send(());
            let fg_outcome = fg_task.await.unwrap();
            match (kind, expected_replacement) {
                (OutcomeKind::NotFound, _) => {
                    assert!(matches!(
                        fg_outcome,
                        Err(Failure {
                            code: "NotFoundException",
                            ..
                        })
                    ));
                }
                (OutcomeKind::Conflict, _) => {
                    assert!(matches!(
                        fg_outcome,
                        Err(Failure {
                            code: "ConflictException",
                            ..
                        })
                    ));
                }
                (OutcomeKind::Replacement, Some(rec_b)) => {
                    let (loaded, hit, _) = fg_outcome.unwrap();
                    assert!(!hit);
                    assert_eq!(loaded.id, rec_b.id);
                    assert_eq!(
                        api.index_cache
                            .read()
                            .unwrap()
                            .records
                            .get(&(tenant, ns.as_str(), "default") as &dyn IndexKeyRef)
                            .map(|(_, r)| r.id.index.as_str()),
                        Some(rec_b.id.index.as_str()),
                        "{ns}: replacement B must be installed after passive pruning of A"
                    );
                }
                (OutcomeKind::Replacement, None) => unreachable!(),
            }
            assert!(
                !api.warm_hint_tracker
                    .lock()
                    .unwrap()
                    .in_flight
                    .contains_key(&(tenant, ns.as_str(), "default") as &dyn IndexKeyRef),
                "{ns}: warm flight for passively pruned A must be retired"
            );
            assert!(
                !api.global_tree_cache
                    .read()
                    .unwrap()
                    .entries
                    .contains_key(&(tenant, rec_a.id.index.as_str()) as &dyn GlobalTreeKeyRef),
                "{ns}: cached global tree for passively pruned A must be retired"
            );
            drop(held_bg);
        }

        // Intervening replacement B followed by passive capacity pruning of B before stale A's
        // lookup returns NotFound must STILL preserve B's active warm flight and global tree.
        catalog
            .create_bucket(tenant, "ns-prune-keep")
            .await
            .unwrap();
        let rec_old = Arc::new(
            catalog
                .create_index(tenant, "ns-prune-keep", "default", &schema)
                .await
                .unwrap(),
        );
        api.lookup_read_index_with_epoch(tenant, "ns-prune-keep", "default")
            .await
            .unwrap();
        tokio::time::advance(INDEX_RECORD_CACHE_TTL + Duration::from_secs(1)).await;
        catalog
            .inner
            .delete_index(tenant, "ns-prune-keep", "default")
            .await
            .unwrap();

        let (k_entered_tx, k_entered_rx) = oneshot::channel();
        let (k_release_tx, k_release_rx) = oneshot::channel();
        *catalog.pending_gate.lock().unwrap() = Some((k_entered_tx, k_release_rx));
        let api_keep = Arc::clone(&api);
        let keep_task = tokio::spawn(async move {
            api_keep
                .lookup_read_index_with_epoch(tenant, "ns-prune-keep", "default")
                .await
        });
        k_entered_rx.await.unwrap();

        let held_bg_keep = engine.acquire_all_background_permits_for_test().await;
        let mut rec_new_val = (*rec_old).clone();
        rec_new_val.id.index = format!("{}-replacement", rec_old.id.index);
        let rec_new = Arc::new(rec_new_val);
        {
            let mut guard = api.index_cache.write().unwrap();
            api.index_cache_epoch.fetch_add(1, Ordering::AcqRel);
            guard.insert(
                IndexCacheKey(tenant.into(), "ns-prune-keep".into(), "default".into()),
                Arc::clone(&rec_new),
                tokio::time::Instant::now(),
            );
        }
        api.global_tree_cache.write().unwrap().insert(
            GlobalTreeKey(tenant.into(), rec_new.id.index.clone()),
            None,
            tokio::time::Instant::now(),
            ev_ep,
        );
        let warm_new = api.trigger_cache_warm_hint_fenced(Arc::clone(&rec_new), None);
        assert_eq!(warm_new.status, CacheWarmStatus::Accepted);

        for bucket_idx in 0..(MAX_CACHED_INDEX_RECORDS / 64) {
            let cap_bucket = format!("ns-cap-bucket-{bucket_idx}");
            catalog.create_bucket(tenant, &cap_bucket).await.unwrap();
            for slot_idx in 0..64 {
                let cap_idx = format!("cap-idx-{slot_idx}");
                catalog
                    .create_index(tenant, &cap_bucket, &cap_idx, &schema)
                    .await
                    .unwrap();
                api.lookup_read_index_with_epoch(tenant, &cap_bucket, &cap_idx)
                    .await
                    .unwrap();
            }
        }
        assert!(
            !api.index_cache.read().unwrap().records.contains_key(&(
                tenant,
                "ns-prune-keep",
                "default"
            )
                as &dyn IndexKeyRef),
            "capacity pressure must passively prune intervening replacement B"
        );

        let _ = k_release_tx.send(());
        let stale_miss = keep_task.await.unwrap();
        assert!(matches!(
            stale_miss,
            Err(Failure {
                code: "NotFoundException",
                ..
            })
        ));
        assert!(
            api.warm_hint_tracker
                .lock()
                .unwrap()
                .in_flight
                .get(&(tenant, "ns-prune-keep", "default") as &dyn IndexKeyRef)
                .is_some_and(|f| same_physical_record(&f.record, &rec_new)),
            "stale NotFound must preserve intervening replacement B warm flight even after capacity pruning"
        );
        assert!(
            api.global_tree_cache
                .read()
                .unwrap()
                .entries
                .contains_key(&(tenant, rec_new.id.index.as_str()) as &dyn GlobalTreeKeyRef),
            "stale NotFound must preserve intervening replacement B global tree even after capacity pruning"
        );
        drop(held_bg_keep);

        // Overflowing authoritative version history (> 2 * MAX_CACHED_INDEX_RECORDS = 2,048 entries)
        // via unrelated insertions while A's lookup is pending must NOT suppress A's foreground
        // retirement or replacement cache publication.
        let auth_fill_total = MAX_CACHED_INDEX_RECORDS * 2 + 64;
        let fill_bucket_count = auth_fill_total.div_ceil(512);
        for t_idx in 0..fill_bucket_count {
            let fill_tenant = format!("tenant-auth-fill-{t_idx}");
            catalog.create_bucket(&fill_tenant, "fill-b").await.unwrap();
            let count = (auth_fill_total - t_idx * 512).min(512);
            for slot_idx in 0..count {
                let fill_idx = format!("i-{slot_idx}");
                catalog
                    .create_index(&fill_tenant, "fill-b", &fill_idx, &schema)
                    .await
                    .unwrap();
            }
        }
        for (idx, kind) in [
            OutcomeKind::NotFound,
            OutcomeKind::Conflict,
            OutcomeKind::Replacement,
        ]
        .into_iter()
        .enumerate()
        {
            let ns = format!("ns-auth-overflow-{idx}");
            catalog.create_bucket(tenant, &ns).await.unwrap();
            let rec_a = Arc::new(
                catalog
                    .create_index(tenant, &ns, "default", &schema)
                    .await
                    .unwrap(),
            );
            api.lookup_read_index_with_epoch(tenant, &ns, "default")
                .await
                .unwrap();
            api.global_tree_cache.write().unwrap().insert(
                GlobalTreeKey(tenant.into(), rec_a.id.index.clone()),
                None,
                tokio::time::Instant::now(),
                ev_ep,
            );
            let held_bg = engine.acquire_all_background_permits_for_test().await;
            let warm_res = api.trigger_cache_warm_hint_fenced(Arc::clone(&rec_a), None);
            assert_eq!(warm_res.status, CacheWarmStatus::Accepted);

            tokio::time::advance(INDEX_RECORD_CACHE_TTL + Duration::from_secs(1)).await;

            let (entered_tx, entered_rx) = oneshot::channel();
            let (release_tx, release_rx) = oneshot::channel();
            *catalog.pending_gate.lock().unwrap() = Some((entered_tx, release_rx));
            let api_fg = Arc::clone(&api);
            let ns_fg = ns.clone();
            let fg_task = tokio::spawn(async move {
                api_fg
                    .lookup_read_index_with_epoch(tenant, &ns_fg, "default")
                    .await
            });
            entered_rx.await.unwrap();

            // Overflow auth_versions and advance auth_version_floor via > 2,048 unrelated lookups.
            for item_idx in 0..auth_fill_total {
                let t_idx = item_idx / 512;
                let slot_idx = item_idx % 512;
                let fill_tenant = format!("tenant-auth-fill-{t_idx}");
                let fill_idx = format!("i-{slot_idx}");
                api.lookup_read_index_with_epoch(&fill_tenant, "fill-b", &fill_idx)
                    .await
                    .unwrap();
            }
            assert!(
                !api.index_cache.read().unwrap().records.contains_key(&(
                    tenant,
                    ns.as_str(),
                    "default"
                )
                    as &dyn IndexKeyRef),
                "{ns}: overflowing unrelated inserts must prune `{ns}`"
            );

            let expected_replacement = match kind {
                OutcomeKind::NotFound => {
                    catalog
                        .inner
                        .delete_index(tenant, &ns, "default")
                        .await
                        .unwrap();
                    None
                }
                OutcomeKind::Conflict => {
                    *catalog.next_get_error.lock().unwrap() = Some(CatalogError::Conflict);
                    None
                }
                OutcomeKind::Replacement => {
                    catalog
                        .inner
                        .delete_index(tenant, &ns, "default")
                        .await
                        .unwrap();
                    Some(Arc::new(
                        catalog
                            .create_index(tenant, &ns, "default", &schema)
                            .await
                            .unwrap(),
                    ))
                }
            };

            let _ = release_tx.send(());
            let fg_outcome = fg_task.await.unwrap();
            match (kind, expected_replacement) {
                (OutcomeKind::NotFound, _) => {
                    assert!(matches!(
                        fg_outcome,
                        Err(Failure {
                            code: "NotFoundException",
                            ..
                        })
                    ));
                }
                (OutcomeKind::Conflict, _) => {
                    assert!(matches!(
                        fg_outcome,
                        Err(Failure {
                            code: "ConflictException",
                            ..
                        })
                    ));
                }
                (OutcomeKind::Replacement, Some(rec_b)) => {
                    let (loaded, hit, _) = fg_outcome.unwrap();
                    assert!(!hit);
                    assert_eq!(loaded.id, rec_b.id);
                    assert_eq!(
                        api.index_cache
                            .read()
                            .unwrap()
                            .records
                            .get(&(tenant, ns.as_str(), "default") as &dyn IndexKeyRef)
                            .map(|(_, r)| r.id.index.as_str()),
                        Some(rec_b.id.index.as_str()),
                        "{ns}: replacement B must publish after auth history overflow"
                    );
                }
                (OutcomeKind::Replacement, None) => unreachable!(),
            }
            assert!(
                !api.warm_hint_tracker
                    .lock()
                    .unwrap()
                    .in_flight
                    .contains_key(&(tenant, ns.as_str(), "default") as &dyn IndexKeyRef),
                "{ns}: warm flight must be retired despite auth history overflow"
            );
            assert!(
                !api.global_tree_cache
                    .read()
                    .unwrap()
                    .entries
                    .contains_key(&(tenant, rec_a.id.index.as_str()) as &dyn GlobalTreeKeyRef),
                "{ns}: cached global tree must be retired despite auth history overflow"
            );
            drop(held_bg);
        }
        assert!(
            api.index_cache
                .read()
                .unwrap()
                .pinned_auth_versions
                .is_empty(),
            "all foreground pinned authoritative versions must be unpinned on completion"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn explicit_refresh_retires_stale_index_across_passive_pruning() {
        use std::sync::atomic::AtomicUsize;
        use tokio::sync::oneshot;

        let tenant = "tenant-explicit-refresh-prune";
        let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
        let catalog = Arc::new(super::query_capacity_tests::GatedCountingCatalog {
            inner: crate::catalog::MemoryCatalog::new(metadata.clone()),
            get_calls: AtomicUsize::new(0),
            pending_gate: std::sync::Mutex::new(None),
            next_get_error: std::sync::Mutex::new(None),
        });
        let blobs = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let engine = Arc::new(
            Engine::new(metadata, blobs)
                .with_checkpoint_cache(8 * 1024 * 1024)
                .with_centroid_blocks(true),
        );
        let api = Arc::new(
            Api::new(
                Arc::clone(&engine),
                catalog.clone(),
                ApiConfig {
                    region: "us-west-2".into(),
                    account_id: "123456789012".into(),
                    writer_owner: "explicit-refresh-prune-test".into(),
                },
            )
            .unwrap(),
        );
        let schema = crate::model::IndexSchema {
            version: crate::model::FORMAT_VERSION,
            dimension: 2,
            metric: crate::model::Metric::Cosine,
        };
        let ev_ep = engine.current_tenant_eviction_epoch(tenant);

        #[derive(Clone, Copy)]
        enum RefreshOutcome {
            NotFound,
            Conflict,
            Replacement,
        }
        for (idx, kind) in [
            RefreshOutcome::NotFound,
            RefreshOutcome::Conflict,
            RefreshOutcome::Replacement,
        ]
        .into_iter()
        .enumerate()
        {
            let ns = format!("ns-rf-prune-{idx}");
            let trig_ns = format!("ns-rf-trig-{idx}");
            catalog.create_bucket(tenant, &ns).await.unwrap();
            catalog.create_bucket(tenant, &trig_ns).await.unwrap();
            let rec_a = Arc::new(
                catalog
                    .create_index(tenant, &ns, "default", &schema)
                    .await
                    .unwrap(),
            );
            catalog
                .create_index(tenant, &trig_ns, "default", &schema)
                .await
                .unwrap();
            api.lookup_read_index_with_epoch(tenant, &ns, "default")
                .await
                .unwrap();
            api.global_tree_cache.write().unwrap().insert(
                GlobalTreeKey(tenant.into(), rec_a.id.index.clone()),
                None,
                tokio::time::Instant::now(),
                ev_ep,
            );
            let held_bg = engine.acquire_all_background_permits_for_test().await;
            let warm_res = api.trigger_cache_warm_hint_fenced(Arc::clone(&rec_a), None);
            assert_eq!(warm_res.status, CacheWarmStatus::Accepted);

            tokio::time::advance(INDEX_RECORD_CACHE_TTL + Duration::from_secs(1)).await;

            let (entered_tx, entered_rx) = oneshot::channel();
            let (release_tx, release_rx) = oneshot::channel();
            *catalog.pending_gate.lock().unwrap() = Some((entered_tx, release_rx));
            let api_rf = Arc::clone(&api);
            let ns_rf = ns.clone();
            let stale_ref = Arc::clone(&rec_a);
            let rf_task = tokio::spawn(async move {
                api_rf
                    .refresh_cached_read_index(tenant, &ns_rf, "default", &stale_ref)
                    .await
            });
            entered_rx.await.unwrap();

            // Unrelated insertion passively sweeps expired `ns` and bumps slot_version without
            // advancing `authoritative_version`.
            api.lookup_read_index_with_epoch(tenant, &trig_ns, "default")
                .await
                .unwrap();
            assert!(
                !api.index_cache.read().unwrap().records.contains_key(&(
                    tenant,
                    ns.as_str(),
                    "default"
                )
                    as &dyn IndexKeyRef),
                "{ns}: unrelated insert must passively prune `{ns}` during explicit refresh"
            );

            match kind {
                RefreshOutcome::NotFound => {
                    catalog
                        .inner
                        .delete_index(tenant, &ns, "default")
                        .await
                        .unwrap();
                }
                RefreshOutcome::Conflict => {
                    *catalog.next_get_error.lock().unwrap() = Some(CatalogError::Conflict);
                }
                RefreshOutcome::Replacement => {
                    catalog
                        .inner
                        .delete_index(tenant, &ns, "default")
                        .await
                        .unwrap();
                    catalog
                        .create_index(tenant, &ns, "default", &schema)
                        .await
                        .unwrap();
                }
            }

            let _ = release_tx.send(());
            let outcome = rf_task.await.unwrap();
            match kind {
                RefreshOutcome::NotFound => assert!(matches!(
                    outcome,
                    Err(Failure {
                        code: "NotFoundException",
                        ..
                    })
                )),
                RefreshOutcome::Conflict => assert!(matches!(
                    outcome,
                    Err(Failure {
                        code: "ConflictException",
                        ..
                    })
                )),
                RefreshOutcome::Replacement => {
                    let (_, changed) = outcome.unwrap();
                    assert!(changed);
                    // Expired original must not be published after passive pruning.
                    assert!(
                        !api.index_cache.read().unwrap().records.contains_key(&(
                            tenant,
                            ns.as_str(),
                            "default"
                        )
                            as &dyn IndexKeyRef),
                        "{ns}: expired explicit refresh must retire stale without publishing over passive prune"
                    );
                }
            }
            assert!(
                !api.warm_hint_tracker
                    .lock()
                    .unwrap()
                    .in_flight
                    .contains_key(&(tenant, ns.as_str(), "default") as &dyn IndexKeyRef),
                "{ns}: explicit refresh must retire stale warm flight across passive pruning"
            );
            assert!(
                !api.global_tree_cache
                    .read()
                    .unwrap()
                    .entries
                    .contains_key(&(tenant, rec_a.id.index.as_str()) as &dyn GlobalTreeKeyRef),
                "{ns}: explicit refresh must retire stale global tree across passive pruning"
            );
            drop(held_bg);
        }

        // Intervening authoritative replacement B while explicit refresh is in-flight must still
        // preserve B even if B is later passively pruned.
        catalog
            .create_bucket(tenant, "ns-rf-preserve")
            .await
            .unwrap();
        let rec_old = Arc::new(
            catalog
                .create_index(tenant, "ns-rf-preserve", "default", &schema)
                .await
                .unwrap(),
        );
        api.lookup_read_index_with_epoch(tenant, "ns-rf-preserve", "default")
            .await
            .unwrap();
        let (p_entered_tx, p_entered_rx) = oneshot::channel();
        let (p_release_tx, p_release_rx) = oneshot::channel();
        *catalog.pending_gate.lock().unwrap() = Some((p_entered_tx, p_release_rx));
        let api_p = Arc::clone(&api);
        let stale_p = Arc::clone(&rec_old);
        let rf_p = tokio::spawn(async move {
            api_p
                .refresh_cached_read_index(tenant, "ns-rf-preserve", "default", &stale_p)
                .await
        });
        p_entered_rx.await.unwrap();

        let held_bg_p = engine.acquire_all_background_permits_for_test().await;
        let mut rec_b_val = (*rec_old).clone();
        rec_b_val.id.index = format!("{}-repl", rec_old.id.index);
        let rec_b = Arc::new(rec_b_val);
        {
            let mut guard = api.index_cache.write().unwrap();
            api.index_cache_epoch.fetch_add(1, Ordering::AcqRel);
            guard.insert(
                IndexCacheKey(tenant.into(), "ns-rf-preserve".into(), "default".into()),
                Arc::clone(&rec_b),
                tokio::time::Instant::now(),
            );
        }
        api.global_tree_cache.write().unwrap().insert(
            GlobalTreeKey(tenant.into(), rec_b.id.index.clone()),
            None,
            tokio::time::Instant::now(),
            ev_ep,
        );
        assert_eq!(
            api.trigger_cache_warm_hint_fenced(Arc::clone(&rec_b), None)
                .status,
            CacheWarmStatus::Accepted
        );
        tokio::time::advance(INDEX_RECORD_CACHE_TTL + Duration::from_secs(1)).await;
        catalog
            .create_bucket(tenant, "ns-rf-preserve-sweep")
            .await
            .unwrap();
        catalog
            .create_index(tenant, "ns-rf-preserve-sweep", "default", &schema)
            .await
            .unwrap();
        api.lookup_read_index_with_epoch(tenant, "ns-rf-preserve-sweep", "default")
            .await
            .unwrap();
        catalog
            .inner
            .delete_index(tenant, "ns-rf-preserve", "default")
            .await
            .unwrap();

        let _ = p_release_tx.send(());
        let p_res = rf_p.await.unwrap();
        assert!(matches!(
            p_res,
            Err(Failure {
                code: "NotFoundException",
                ..
            })
        ));
        assert!(
            api.warm_hint_tracker
                .lock()
                .unwrap()
                .in_flight
                .get(&(tenant, "ns-rf-preserve", "default") as &dyn IndexKeyRef)
                .is_some_and(|f| same_physical_record(&f.record, &rec_b)),
            "stale explicit refresh NotFound must preserve intervening replacement B warm flight"
        );
        assert!(
            api.global_tree_cache
                .read()
                .unwrap()
                .entries
                .contains_key(&(tenant, rec_b.id.index.as_str()) as &dyn GlobalTreeKeyRef),
            "stale explicit refresh NotFound must preserve intervening replacement B global tree"
        );
        assert!(
            api.index_cache
                .read()
                .unwrap()
                .pinned_auth_versions
                .is_empty(),
            "explicit refresh must release pinned authoritative version"
        );
        drop(held_bg_p);
    }

    #[tokio::test(start_paused = true)]
    async fn warm_hint_fencing_compares_complete_shard_set_on_registration_and_dedup() {
        use std::collections::BTreeMap;

        struct ScriptedGetCatalog {
            inner: crate::catalog::MemoryCatalog,
            scripted: std::sync::Mutex<BTreeMap<String, IndexRecord>>,
        }

        #[async_trait::async_trait]
        impl Catalog for ScriptedGetCatalog {
            async fn create_bucket(
                &self,
                tenant: &str,
                name: &str,
            ) -> crate::catalog::CatalogResult<crate::catalog::BucketRecord> {
                self.inner.create_bucket(tenant, name).await
            }

            async fn get_bucket(
                &self,
                tenant: &str,
                name: &str,
            ) -> crate::catalog::CatalogResult<crate::catalog::BucketRecord> {
                self.inner.get_bucket(tenant, name).await
            }

            async fn list_buckets(
                &self,
                tenant: &str,
                request: crate::catalog::ListRequest<'_>,
            ) -> crate::catalog::CatalogResult<crate::catalog::Page<crate::catalog::BucketRecord>>
            {
                self.inner.list_buckets(tenant, request).await
            }

            async fn create_index(
                &self,
                tenant: &str,
                bucket: &str,
                name: &str,
                schema: &crate::model::IndexSchema,
            ) -> crate::catalog::CatalogResult<IndexRecord> {
                self.inner.create_index(tenant, bucket, name, schema).await
            }

            async fn get_index(
                &self,
                tenant: &str,
                bucket: &str,
                name: &str,
            ) -> crate::catalog::CatalogResult<IndexRecord> {
                if let Some(rec) = self.scripted.lock().unwrap().get(bucket).cloned() {
                    return Ok(rec);
                }
                self.inner.get_index(tenant, bucket, name).await
            }

            async fn list_indexes(
                &self,
                tenant: &str,
                bucket: &str,
                request: crate::catalog::ListRequest<'_>,
            ) -> crate::catalog::CatalogResult<crate::catalog::Page<IndexRecord>> {
                self.inner.list_indexes(tenant, bucket, request).await
            }
        }

        let tenant = "tenant-shard-fence";
        let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
        let catalog = Arc::new(ScriptedGetCatalog {
            inner: crate::catalog::MemoryCatalog::new(metadata.clone()),
            scripted: std::sync::Mutex::new(BTreeMap::new()),
        });
        let blobs = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let engine = Arc::new(
            Engine::new(metadata, blobs)
                .with_checkpoint_cache(8 * 1024 * 1024)
                .with_centroid_blocks(true),
        );
        let api = Arc::new(
            Api::new(
                Arc::clone(&engine),
                catalog.clone(),
                ApiConfig {
                    region: "us-west-2".into(),
                    account_id: "123456789012".into(),
                    writer_owner: "shard-fence-test".into(),
                },
            )
            .unwrap(),
        );
        let schema = crate::model::IndexSchema {
            version: crate::model::FORMAT_VERSION,
            dimension: 2,
            metric: crate::model::Metric::Cosine,
        };
        let ns = "ns-shard-set";
        catalog.create_bucket(tenant, ns).await.unwrap();
        let base = catalog
            .inner
            .create_index(tenant, ns, "default", &schema)
            .await
            .unwrap();
        let base_q = catalog
            .inner
            .create_index(tenant, ns, "shard-q", &schema)
            .await
            .unwrap();
        let base_r = catalog
            .inner
            .create_index(tenant, ns, "shard-r", &schema)
            .await
            .unwrap();
        let shard_p = base.id.clone();
        let shard_q = base_q.id;
        let shard_r = base_r.id;
        let mut rec_pq_val = base.clone();
        rec_pq_val.id = shard_p.clone();
        rec_pq_val.shard_ids = vec![shard_p.clone(), shard_q.clone()];
        let rec_pq = Arc::new(rec_pq_val);

        let mut rec_pr_val = base;
        rec_pr_val.id = shard_p.clone();
        rec_pr_val.shard_ids = vec![shard_p.clone(), shard_r.clone()];
        let rec_pr = Arc::new(rec_pr_val);

        let key = IndexCacheKey(tenant.into(), ns.into(), "default".into());
        let ev_ep = engine.current_tenant_eviction_epoch(tenant);
        let insert_global_trees = |rec: &IndexRecord| {
            let now = tokio::time::Instant::now();
            let mut trees = api.global_tree_cache.write().unwrap();
            trees.insert(
                GlobalTreeKey(tenant.into(), rec.id.index.clone()),
                None,
                now,
                ev_ep,
            );
            for sid in rec.effective_shards() {
                trees.insert(
                    GlobalTreeKey(sid.tenant.clone(), sid.index.clone()),
                    None,
                    now,
                    ev_ep,
                );
            }
        };

        // 1. Active flight dedup must compare full shard_ids ([P, Q] vs [P, R]).
        let held_bg_1 = engine.acquire_all_background_permits_for_test().await;
        assert_eq!(
            api.trigger_cache_warm_hint_fenced(Arc::clone(&rec_pq), None)
                .status,
            CacheWarmStatus::Accepted
        );
        let pq_flight_epoch = api
            .warm_hint_tracker
            .lock()
            .unwrap()
            .in_flight
            .get(&key)
            .unwrap()
            .epoch;
        assert_eq!(
            api.trigger_cache_warm_hint_fenced(Arc::clone(&rec_pr), None)
                .status,
            CacheWarmStatus::Accepted,
            "active flight for [P, Q] must not deduplicate [P, R] sharing only first physical ID P"
        );
        let pr_flight_epoch = {
            let tracker = api.warm_hint_tracker.lock().unwrap();
            assert!(!tracker.is_flight_current(&key, pq_flight_epoch));
            let f = tracker.in_flight.get(&key).unwrap();
            assert!(same_physical_record(&f.record, &rec_pr));
            f.epoch
        };

        // Targeted retirement of [P, Q] must leave [P, R]'s active flight intact.
        api.warm_hint_tracker
            .lock()
            .unwrap()
            .invalidate_key_for_record(tenant, ns, "default", &rec_pq);
        assert!(
            api.warm_hint_tracker
                .lock()
                .unwrap()
                .is_flight_current(&key, pr_flight_epoch),
            "targeted retirement of [P, Q] must preserve [P, R] active flight"
        );

        // 2. Recent cooldown dedup & targeted retirement must compare full shard_ids.
        drop(held_bg_1);
        api.wait_for_warm_hint(tenant, ns, "default").await;
        assert_eq!(
            api.trigger_cache_warm_hint_fenced(Arc::clone(&rec_pr), None)
                .status,
            CacheWarmStatus::AlreadyWarm
        );
        api.warm_hint_tracker
            .lock()
            .unwrap()
            .invalidate_key_for_record(tenant, ns, "default", &rec_pq);
        assert!(
            api.warm_hint_tracker
                .lock()
                .unwrap()
                .recent
                .peek(&key)
                .is_some_and(|e| same_physical_record(&e.record, &rec_pr)),
            "targeted retirement of [P, Q] must preserve [P, R] recent entry"
        );
        assert_eq!(
            api.trigger_cache_warm_hint_fenced(Arc::clone(&rec_pq), None)
                .status,
            CacheWarmStatus::Accepted,
            "completed [P, R] entry must not return AlreadyWarm for [P, Q]"
        );
        api.wait_for_warm_hint(tenant, ns, "default").await;
        api.warm_hint_tracker
            .lock()
            .unwrap()
            .invalidate_key(tenant, ns, "default");

        // 3. Delayed registration of [P, Q] after passive pruning + empty-slot replacement to [P, R]
        //    must return Skipped even though `rec_pq.id == rec_pr.id` (P).
        *catalog
            .scripted
            .lock()
            .unwrap()
            .entry(ns.into())
            .or_insert_with(|| (*rec_pq).clone()) = (*rec_pq).clone();
        let (_, _, (pq_idx_ep, pq_ev_ep, pq_auth_ver)) = api
            .lookup_read_index_with_epoch(tenant, ns, "default")
            .await
            .unwrap();
        insert_global_trees(&rec_pq);
        let held_bg_2 = engine.acquire_all_background_permits_for_test().await;
        assert_eq!(
            api.trigger_cache_warm_hint_fenced(Arc::clone(&rec_pq), None)
                .status,
            CacheWarmStatus::Accepted
        );
        // Simulate passive pruning of [P, Q] while catalog switches to [P, R].
        api.index_cache.write().unwrap().records.remove(&key);
        catalog
            .scripted
            .lock()
            .unwrap()
            .insert(ns.into(), (*rec_pr).clone());

        let (loaded_pr, hit_pr, _) = api
            .lookup_read_index_with_epoch(tenant, ns, "default")
            .await
            .unwrap();
        assert!(!hit_pr);
        assert!(same_physical_record(&loaded_pr, &rec_pr));
        assert!(
            !api.global_tree_cache
                .read()
                .unwrap()
                .entries
                .contains_key(
                    &(shard_q.tenant.as_str(), shard_q.index.as_str()) as &dyn GlobalTreeKeyRef
                ),
            "empty-slot replacement [P, Q] -> [P, R] must retire stale shard Q global tree"
        );
        assert_eq!(
            api.trigger_cache_warm_hint_fenced(Arc::clone(&rec_pr), None)
                .status,
            CacheWarmStatus::Accepted
        );
        let pr_active_epoch = api
            .warm_hint_tracker
            .lock()
            .unwrap()
            .in_flight
            .get(&key)
            .unwrap()
            .epoch;

        assert_eq!(
            api.trigger_cache_warm_hint_with_fence(
                Arc::clone(&rec_pq),
                Some((pq_idx_ep, pq_ev_ep)),
                Some(pq_auth_ver),
            )
            .status,
            CacheWarmStatus::Skipped,
            "delayed [P, Q] registration with captured epochs and auth version must skip after [P, R] replacement"
        );
        assert_eq!(
            api.trigger_cache_warm_hint_fenced(Arc::clone(&rec_pq), Some((pq_idx_ep, pq_ev_ep)),)
                .status,
            CacheWarmStatus::Skipped,
            "delayed [P, Q] registration with captured epochs must skip after [P, R] replacement"
        );
        assert_eq!(
            api.trigger_cache_warm_hint_fenced(Arc::clone(&rec_pq), None)
                .status,
            CacheWarmStatus::Skipped,
            "unfenced stale [P, Q] registration must skip against cached [P, R]"
        );
        assert!(
            api.warm_hint_tracker
                .lock()
                .unwrap()
                .is_flight_current(&key, pr_active_epoch),
            "stale [P, Q] registration attempts must preserve active [P, R] flight"
        );

        // 4. Delayed validation retirement for [P, Q] while [P, R] is current (both in index_cache
        //    and after passive pruning from index_cache) must preserve shared shard P's global tree,
        //    physical eviction epoch, and active [P, R] warm flight while retiring obsolete shard Q.
        for prune_current in [false, true] {
            insert_global_trees(&rec_pq);
            insert_global_trees(&rec_pr);
            if prune_current {
                api.index_cache.write().unwrap().records.remove(&key);
            } else {
                api.index_cache.write().unwrap().insert(
                    key.clone(),
                    Arc::clone(&rec_pr),
                    tokio::time::Instant::now(),
                );
            }
            let p_ep_before = engine.current_index_eviction_epoch(&shard_p);
            let q_ep_before = engine.current_index_eviction_epoch(&shard_q);

            api.invalidate_cached_index_if_matches(tenant, &rec_pq);

            assert_eq!(
                engine.current_index_eviction_epoch(&shard_p),
                p_ep_before,
                "prune_current={prune_current}: retiring [P, Q] must not bump shared shard P physical eviction epoch"
            );
            assert!(
                engine.current_index_eviction_epoch(&shard_q).1 > q_ep_before.1,
                "prune_current={prune_current}: retiring [P, Q] must bump obsolete shard Q physical eviction epoch"
            );
            {
                let trees = api.global_tree_cache.read().unwrap();
                assert!(
                    trees
                        .entries
                        .contains_key(&(shard_p.tenant.as_str(), shard_p.index.as_str())
                            as &dyn GlobalTreeKeyRef),
                    "prune_current={prune_current}: shared shard P global tree must be preserved"
                );
                assert!(
                    !trees
                        .entries
                        .contains_key(&(shard_q.tenant.as_str(), shard_q.index.as_str())
                            as &dyn GlobalTreeKeyRef),
                    "prune_current={prune_current}: obsolete shard Q global tree must be retired"
                );
            }
            assert!(
                api.warm_hint_tracker
                    .lock()
                    .unwrap()
                    .is_flight_current(&key, pr_active_epoch),
                "prune_current={prune_current}: active [P, R] warm flight must be preserved"
            );
        }
        drop(held_bg_2);
    }

    #[test]
    fn concurrent_empty_slot_validation_and_warm_registration_never_deadlocks() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let tenant = "tenant-lock-order";
        let (catalog, engine, api, rec_pq, rec_pr) = rt.block_on(async {
            let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
            let catalog = Arc::new(crate::catalog::MemoryCatalog::new(metadata.clone()));
            let blobs = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
                object_store::memory::InMemory::new(),
            )));
            let engine = Arc::new(
                Engine::new(metadata, blobs)
                    .with_checkpoint_cache(8 * 1024 * 1024)
                    .with_centroid_blocks(true),
            );
            let api = Arc::new(
                Api::new(
                    Arc::clone(&engine),
                    catalog.clone(),
                    ApiConfig {
                        region: "us-west-2".into(),
                        account_id: "123456789012".into(),
                        writer_owner: "lock-order-test".into(),
                    },
                )
                .unwrap(),
            );
            let schema = crate::model::IndexSchema {
                version: crate::model::FORMAT_VERSION,
                dimension: 2,
                metric: crate::model::Metric::Cosine,
            };
            catalog.create_bucket(tenant, "ns-lock").await.unwrap();
            let base = catalog
                .create_index(tenant, "ns-lock", "default", &schema)
                .await
                .unwrap();
            let base_q = catalog
                .create_index(tenant, "ns-lock", "shard-q", &schema)
                .await
                .unwrap();
            let base_r = catalog
                .create_index(tenant, "ns-lock", "shard-r", &schema)
                .await
                .unwrap();
            let mut rec_pq_val = base.clone();
            rec_pq_val.shard_ids = vec![base.id.clone(), base_q.id];
            let mut rec_pr_val = base;
            rec_pr_val.shard_ids = vec![rec_pr_val.id.clone(), base_r.id];
            (
                catalog,
                engine,
                api,
                Arc::new(rec_pq_val),
                Arc::new(rec_pr_val),
            )
        });
        let _ = (catalog, engine);

        let barrier = Arc::new(std::sync::Barrier::new(2));
        let (done_tx, done_rx) = std::sync::mpsc::channel();

        let api_val = Arc::clone(&api);
        let rec_pq_val = Arc::clone(&rec_pq);
        let barrier_val = Arc::clone(&barrier);
        let done_val = done_tx.clone();
        let t_val = std::thread::spawn(move || {
            for _ in 0..64 {
                barrier_val.wait();
                api_val.invalidate_cached_index_if_matches(tenant, &rec_pq_val);
            }
            let _ = done_val.send("validation");
        });

        let api_warm = Arc::clone(&api);
        let rec_pr_warm = Arc::clone(&rec_pr);
        let barrier_warm = Arc::clone(&barrier);
        let handle = rt.handle().clone();
        let t_warm = std::thread::spawn(move || {
            let _entered = handle.enter();
            for _ in 0..64 {
                api_warm
                    .warm_hint_tracker
                    .lock()
                    .unwrap()
                    .invalidate_key(tenant, "ns-lock", "default");
                barrier_warm.wait();
                let _ = api_warm.trigger_cache_warm_hint_fenced(Arc::clone(&rec_pr_warm), None);
            }
            let _ = done_tx.send("warm");
        });

        assert!(
            done_rx.recv_timeout(Duration::from_secs(5)).is_ok(),
            "first concurrent worker thread must complete without deadlock"
        );
        assert!(
            done_rx.recv_timeout(Duration::from_secs(5)).is_ok(),
            "second concurrent worker thread must complete without deadlock"
        );
        t_val.join().unwrap();
        t_warm.join().unwrap();
        rt.block_on(api.wait_for_warm_hint(tenant, "ns-lock", "default"));
    }

    #[tokio::test(start_paused = true)]
    async fn shared_shard_replacement_preserves_reusable_tree_across_all_refresh_paths() {
        use crate::checkpoint::{
            GlobalReadTreeManifest, LoadedGlobalReadTree,
            global_read_tree::GLOBAL_READ_TREE_FORMAT_VERSION,
        };
        use std::collections::BTreeMap;

        struct ScriptedRefreshCatalog {
            inner: crate::catalog::MemoryCatalog,
            scripted: std::sync::Mutex<BTreeMap<String, IndexRecord>>,
        }

        #[async_trait::async_trait]
        impl Catalog for ScriptedRefreshCatalog {
            async fn create_bucket(
                &self,
                tenant: &str,
                name: &str,
            ) -> crate::catalog::CatalogResult<crate::catalog::BucketRecord> {
                self.inner.create_bucket(tenant, name).await
            }

            async fn get_bucket(
                &self,
                tenant: &str,
                name: &str,
            ) -> crate::catalog::CatalogResult<crate::catalog::BucketRecord> {
                self.inner.get_bucket(tenant, name).await
            }

            async fn list_buckets(
                &self,
                tenant: &str,
                request: crate::catalog::ListRequest<'_>,
            ) -> crate::catalog::CatalogResult<crate::catalog::Page<crate::catalog::BucketRecord>>
            {
                self.inner.list_buckets(tenant, request).await
            }

            async fn create_index(
                &self,
                tenant: &str,
                bucket: &str,
                name: &str,
                schema: &crate::model::IndexSchema,
            ) -> crate::catalog::CatalogResult<IndexRecord> {
                self.inner.create_index(tenant, bucket, name, schema).await
            }

            async fn get_index(
                &self,
                tenant: &str,
                bucket: &str,
                name: &str,
            ) -> crate::catalog::CatalogResult<IndexRecord> {
                if let Some(rec) = self.scripted.lock().unwrap().get(bucket).cloned() {
                    return Ok(rec);
                }
                self.inner.get_index(tenant, bucket, name).await
            }

            async fn list_indexes(
                &self,
                tenant: &str,
                bucket: &str,
                request: crate::catalog::ListRequest<'_>,
            ) -> crate::catalog::CatalogResult<crate::catalog::Page<IndexRecord>> {
                self.inner.list_indexes(tenant, bucket, request).await
            }
        }

        let tenant = "tenant-shared-root-tree";
        let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
        let catalog = Arc::new(ScriptedRefreshCatalog {
            inner: crate::catalog::MemoryCatalog::new(metadata.clone()),
            scripted: std::sync::Mutex::new(BTreeMap::new()),
        });
        let blobs = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let engine = Arc::new(
            Engine::new(metadata, blobs)
                .with_checkpoint_cache(8 * 1024 * 1024)
                .with_centroid_blocks(true),
        );
        let api = Arc::new(
            Api::new(
                Arc::clone(&engine),
                catalog.clone(),
                ApiConfig {
                    region: "us-west-2".into(),
                    account_id: "123456789012".into(),
                    writer_owner: "shared-root-tree-test".into(),
                },
            )
            .unwrap(),
        );
        let schema = crate::model::IndexSchema {
            version: crate::model::FORMAT_VERSION,
            dimension: 2,
            metric: crate::model::Metric::Cosine,
        };
        let ev_ep = engine.current_tenant_eviction_epoch(tenant);
        let make_tree = |logical: &IndexId, shards: &[IndexId]| {
            Arc::new(LoadedGlobalReadTree {
                manifest: GlobalReadTreeManifest {
                    format_version: GLOBAL_READ_TREE_FORMAT_VERSION,
                    tenant: tenant.into(),
                    logical_index: logical.index.clone(),
                    shard_count: shards.len(),
                    shard_ids: shards.to_vec(),
                    l0_count: 1,
                    l0_centers: Vec::new(),
                    coarse_shard_routing: vec![vec![0]],
                    shard_manifest_digests: vec![],
                    shard_rep_counts: vec![],
                    shard_rep_objects: vec![],
                    partition_map_version: None,
                    partition_map_digest: None,
                    created_at_ms: 1,
                },
                l0_centers_f32: None,
                l0_centers: vec![vec![1.0, 0.0]],
            })
        };

        #[derive(Clone, Copy)]
        enum PathKind {
            Foreground,
            ExplicitRefresh,
            SoftRefresh,
        }
        #[derive(Clone, Copy)]
        enum RootTreeKind {
            ReusableNone,
            ExclusiveOldRouting,
        }
        for path in [
            PathKind::Foreground,
            PathKind::ExplicitRefresh,
            PathKind::SoftRefresh,
        ] {
            for tree_kind in [
                RootTreeKind::ReusableNone,
                RootTreeKind::ExclusiveOldRouting,
            ] {
                let ns = format!(
                    "ns-path-{}-{}",
                    match path {
                        PathKind::Foreground => "fg",
                        PathKind::ExplicitRefresh => "ex",
                        PathKind::SoftRefresh => "sr",
                    },
                    match tree_kind {
                        RootTreeKind::ReusableNone => "reuse",
                        RootTreeKind::ExclusiveOldRouting => "excl",
                    }
                );
                catalog.create_bucket(tenant, &ns).await.unwrap();
                let base = catalog
                    .inner
                    .create_index(tenant, &ns, "default", &schema)
                    .await
                    .unwrap();
                let base_q = catalog
                    .inner
                    .create_index(tenant, &ns, "shard-q", &schema)
                    .await
                    .unwrap();
                let base_r = catalog
                    .inner
                    .create_index(tenant, &ns, "shard-r", &schema)
                    .await
                    .unwrap();
                let shard_p = base.id.clone();
                let shard_q = base_q.id;
                let shard_r = base_r.id;
                let mut rec_pq_val = base.clone();
                rec_pq_val.shard_ids = vec![shard_p.clone(), shard_q.clone()];
                let rec_pq = Arc::new(rec_pq_val);
                let mut rec_pr_val = base;
                rec_pr_val.shard_ids = vec![shard_p.clone(), shard_r];
                let rec_pr = Arc::new(rec_pr_val);

                catalog
                    .scripted
                    .lock()
                    .unwrap()
                    .insert(ns.clone(), (*rec_pq).clone());
                api.lookup_read_index_with_epoch(tenant, &ns, "default")
                    .await
                    .unwrap();

                let now = tokio::time::Instant::now();
                {
                    let mut trees = api.global_tree_cache.write().unwrap();
                    let root_val = match tree_kind {
                        RootTreeKind::ReusableNone => None,
                        RootTreeKind::ExclusiveOldRouting => {
                            Some(make_tree(&shard_p, &[shard_p.clone(), shard_q.clone()]))
                        }
                    };
                    trees.insert(
                        GlobalTreeKey(tenant.into(), shard_p.index.clone()),
                        root_val,
                        now,
                        ev_ep,
                    );
                    trees.insert(
                        GlobalTreeKey(shard_q.tenant.clone(), shard_q.index.clone()),
                        None,
                        now,
                        ev_ep,
                    );
                }
                let p_tree_ver_before = api.global_tree_cache.read().unwrap().slot_version(&(
                    tenant,
                    shard_p.index.as_str(),
                )
                    as &dyn GlobalTreeKeyRef);
                let p_ep_before = engine.current_index_eviction_epoch(&shard_p);
                let q_ep_before = engine.current_index_eviction_epoch(&shard_q);

                catalog
                    .scripted
                    .lock()
                    .unwrap()
                    .insert(ns.clone(), (*rec_pr).clone());

                match path {
                    PathKind::Foreground => {
                        tokio::time::advance(INDEX_RECORD_CACHE_TTL + Duration::from_secs(1)).await;
                        let (loaded, hit, _) = api
                            .lookup_read_index_with_epoch(tenant, &ns, "default")
                            .await
                            .unwrap();
                        assert!(!hit);
                        assert!(same_physical_record(&loaded, &rec_pr));
                    }
                    PathKind::ExplicitRefresh => {
                        let (loaded, changed) = api
                            .refresh_cached_read_index(tenant, &ns, "default", &rec_pq)
                            .await
                            .unwrap();
                        assert!(changed);
                        assert!(same_physical_record(&loaded, &rec_pr));
                    }
                    PathKind::SoftRefresh => {
                        tokio::time::advance(INDEX_RECORD_CACHE_TTL / 2 + Duration::from_secs(1))
                            .await;
                        let (_, hit) = api
                            .lookup_read_index_with_hit(tenant, &ns, "default")
                            .await
                            .unwrap();
                        assert!(hit);
                        while !api.index_cache_bg_inflight.lock().unwrap().is_empty() {
                            tokio::task::yield_now().await;
                        }
                    }
                }

                // Check immediately after transition, with NO reinsertion!
                assert_eq!(
                    engine.current_index_eviction_epoch(&shard_p),
                    p_ep_before,
                    "{ns}: shared shard P physical epoch must be preserved"
                );
                assert!(
                    engine.current_index_eviction_epoch(&shard_q).1 > q_ep_before.1,
                    "{ns}: obsolete shard Q physical epoch must be retired"
                );
                let trees = api.global_tree_cache.read().unwrap();
                let p_key_ref: &dyn GlobalTreeKeyRef = &(tenant, shard_p.index.as_str());
                let q_key_ref: &dyn GlobalTreeKeyRef =
                    &(shard_q.tenant.as_str(), shard_q.index.as_str());
                assert!(
                    !trees.entries.contains_key(q_key_ref),
                    "{ns}: obsolete shard Q global tree must be retired"
                );
                match tree_kind {
                    RootTreeKind::ReusableNone => {
                        assert!(
                            trees.entries.contains_key(p_key_ref),
                            "{ns}: reusable P global tree must be preserved immediately across transition"
                        );
                        assert_eq!(
                            trees.slot_version(p_key_ref),
                            p_tree_ver_before,
                            "{ns}: reusable P global tree slot version must remain undisturbed"
                        );
                    }
                    RootTreeKind::ExclusiveOldRouting => {
                        assert!(
                            !trees.entries.contains_key(p_key_ref),
                            "{ns}: exclusive old [P, Q] routing tree must be retired"
                        );
                    }
                }
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn strong_validation_first_observing_replacement_preserves_shared_shard() {
        let tenant = "tenant-val-first";
        let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
        let catalog = Arc::new(super::query_capacity_tests::GatedCountingCatalog {
            inner: crate::catalog::MemoryCatalog::new(metadata.clone()),
            get_calls: std::sync::atomic::AtomicUsize::new(0),
            pending_gate: std::sync::Mutex::new(None),
            next_get_error: std::sync::Mutex::new(None),
        });
        let blobs = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let engine = Arc::new(
            Engine::new(metadata, blobs)
                .with_checkpoint_cache(8 * 1024 * 1024)
                .with_centroid_blocks(true),
        );
        let schema = crate::model::IndexSchema {
            version: crate::model::FORMAT_VERSION,
            dimension: 2,
            metric: crate::model::Metric::Cosine,
        };
        let ev_ep = engine.current_tenant_eviction_epoch(tenant);

        for empty_cache_and_tracker in [false, true] {
            let ns = if empty_cache_and_tracker {
                "ns-val-empty"
            } else {
                "ns-val-cached"
            };
            catalog.create_bucket(tenant, ns).await.unwrap();
            let base_p = catalog
                .inner
                .create_index(tenant, ns, "default", &schema)
                .await
                .unwrap();
            let base_q = catalog
                .inner
                .create_index(tenant, ns, "shard-q", &schema)
                .await
                .unwrap();
            let base_r = catalog
                .inner
                .create_index(tenant, ns, "shard-r", &schema)
                .await
                .unwrap();
            let shard_p = base_p.id.clone();
            let shard_q = base_q.id;
            let shard_r = base_r.id;

            let mut rec_pq_val = base_p.clone();
            rec_pq_val.shard_ids = vec![shard_p.clone(), shard_q.clone()];
            let rec_pq = Arc::new(rec_pq_val);

            // Install [P, R] directly in MemoryCatalog by replacing the record in a wrapper?
            // Use delete+recreate with shared shard metadata for P/Q/R via verify helper?
            // Note: MemoryCatalog creates a new UUID on recreate, so construct [P, R] sharing shard_p:
            // reuse `verify_index_unchanged_strong` against a small delegating Catalog returning rec_pr.
            struct ReturnReplacementCatalog {
                inner: crate::catalog::MemoryCatalog,
                replacement: Arc<IndexRecord>,
            }
            #[async_trait::async_trait]
            impl Catalog for ReturnReplacementCatalog {
                async fn create_bucket(
                    &self,
                    tenant: &str,
                    name: &str,
                ) -> crate::catalog::CatalogResult<crate::catalog::BucketRecord> {
                    self.inner.create_bucket(tenant, name).await
                }
                async fn get_bucket(
                    &self,
                    tenant: &str,
                    name: &str,
                ) -> crate::catalog::CatalogResult<crate::catalog::BucketRecord> {
                    self.inner.get_bucket(tenant, name).await
                }
                async fn list_buckets(
                    &self,
                    tenant: &str,
                    request: crate::catalog::ListRequest<'_>,
                ) -> crate::catalog::CatalogResult<crate::catalog::Page<crate::catalog::BucketRecord>>
                {
                    self.inner.list_buckets(tenant, request).await
                }
                async fn create_index(
                    &self,
                    tenant: &str,
                    bucket: &str,
                    name: &str,
                    schema: &crate::model::IndexSchema,
                ) -> crate::catalog::CatalogResult<IndexRecord> {
                    self.inner.create_index(tenant, bucket, name, schema).await
                }
                async fn get_index(
                    &self,
                    _tenant: &str,
                    _bucket: &str,
                    _name: &str,
                ) -> crate::catalog::CatalogResult<IndexRecord> {
                    Ok((*self.replacement).clone())
                }
                async fn list_indexes(
                    &self,
                    tenant: &str,
                    bucket: &str,
                    request: crate::catalog::ListRequest<'_>,
                ) -> crate::catalog::CatalogResult<crate::catalog::Page<IndexRecord>>
                {
                    self.inner.list_indexes(tenant, bucket, request).await
                }
            }
            let _ = &catalog;
            let mut repl_pr_val = base_p.clone();
            repl_pr_val.shard_ids = vec![shard_p.clone(), shard_r];
            let val_catalog = Arc::new(ReturnReplacementCatalog {
                inner: crate::catalog::MemoryCatalog::new(Arc::new(
                    crate::metadata::memory::MemoryMetadata::default(),
                )),
                replacement: Arc::new(repl_pr_val),
            });
            let val_api = Arc::new(
                Api::new(
                    Arc::clone(&engine),
                    val_catalog,
                    ApiConfig {
                        region: "us-west-2".into(),
                        account_id: "123456789012".into(),
                        writer_owner: "val-first-repl".into(),
                    },
                )
                .unwrap(),
            );
            let now = tokio::time::Instant::now();
            if !empty_cache_and_tracker {
                val_api.index_cache.write().unwrap().insert(
                    IndexCacheKey(tenant.into(), ns.into(), "default".into()),
                    Arc::clone(&rec_pq),
                    now,
                );
            } else {
                assert!(
                    val_api
                        .warm_hint_tracker
                        .lock()
                        .unwrap()
                        .in_flight
                        .is_empty()
                );
                assert!(val_api.warm_hint_tracker.lock().unwrap().recent.is_empty());
            }
            {
                let mut trees = val_api.global_tree_cache.write().unwrap();
                trees.insert(
                    GlobalTreeKey(tenant.into(), shard_p.index.clone()),
                    None,
                    now,
                    ev_ep,
                );
                trees.insert(
                    GlobalTreeKey(shard_q.tenant.clone(), shard_q.index.clone()),
                    None,
                    now,
                    ev_ep,
                );
            }
            let p_ep_before = engine.current_index_eviction_epoch(&shard_p);
            let q_ep_before = engine.current_index_eviction_epoch(&shard_q);

            let res = val_api.verify_index_unchanged_strong(tenant, &rec_pq).await;
            assert!(matches!(res, Err(Error::NotFound)));
            assert!(
                !val_api
                    .index_cache
                    .read()
                    .unwrap()
                    .records
                    .contains_key(&(tenant, ns, "default") as &dyn IndexKeyRef)
            );
            assert_eq!(
                engine.current_index_eviction_epoch(&shard_p),
                p_ep_before,
                "empty={empty_cache_and_tracker}: first-observer validation replacement must preserve shared P epoch"
            );
            assert!(
                engine.current_index_eviction_epoch(&shard_q).1 > q_ep_before.1,
                "empty={empty_cache_and_tracker}: first-observer validation replacement must retire obsolete Q epoch"
            );
            let trees = val_api.global_tree_cache.read().unwrap();
            assert!(
                trees
                    .entries
                    .contains_key(&(tenant, shard_p.index.as_str()) as &dyn GlobalTreeKeyRef)
            );
            assert!(!trees.entries.contains_key(
                &(shard_q.tenant.as_str(), shard_q.index.as_str()) as &dyn GlobalTreeKeyRef
            ));
        }
    }

    #[tokio::test(start_paused = true)]
    async fn inflight_global_tree_load_and_negative_soft_refresh_cannot_resurrect_retired_shard_set()
     {
        struct GatedTreeBlobStore {
            inner: Arc<crate::storage::ObjectStoreBlob>,
            pause_read: std::sync::atomic::AtomicBool,
            entered: std::sync::atomic::AtomicUsize,
            entered_notify: tokio::sync::Notify,
            release: tokio::sync::Notify,
        }

        #[async_trait::async_trait]
        impl crate::storage::BlobStore for GatedTreeBlobStore {
            async fn put(
                &self,
                prefix: &str,
                data: bytes::Bytes,
            ) -> crate::Result<crate::model::ObjectRef> {
                self.inner.put(prefix, data).await
            }

            async fn get(
                &self,
                reference: &crate::model::ObjectRef,
            ) -> crate::Result<bytes::Bytes> {
                self.inner.get(reference).await
            }

            async fn get_plaintext_ranges(
                &self,
                reference: &crate::model::ObjectRef,
                ranges: &[std::ops::Range<u64>],
            ) -> crate::Result<Vec<bytes::Bytes>> {
                self.inner.get_plaintext_ranges(reference, ranges).await
            }

            async fn delete(
                &self,
                id: &IndexId,
                reference: &crate::model::ObjectRef,
            ) -> crate::Result<()> {
                self.inner.delete(id, reference).await
            }

            async fn read_global_tree_head(
                &self,
                key: &str,
            ) -> crate::Result<Option<(bytes::Bytes, Option<String>)>> {
                if self.pause_read.load(std::sync::atomic::Ordering::SeqCst) {
                    self.entered
                        .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    self.entered_notify.notify_waiters();
                    while self.pause_read.load(std::sync::atomic::Ordering::SeqCst) {
                        let notified = self.release.notified();
                        if !self.pause_read.load(std::sync::atomic::Ordering::SeqCst) {
                            break;
                        }
                        notified.await;
                    }
                }
                self.inner.read_global_tree_head(key).await
            }
        }

        let tenant = "tenant-gt-fence-empty-neg";
        let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
        let catalog = Arc::new(crate::catalog::MemoryCatalog::new(metadata.clone()));
        let raw_blobs = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let gated_blobs = Arc::new(GatedTreeBlobStore {
            inner: Arc::clone(&raw_blobs),
            pause_read: std::sync::atomic::AtomicBool::new(false),
            entered: std::sync::atomic::AtomicUsize::new(0),
            entered_notify: tokio::sync::Notify::new(),
            release: tokio::sync::Notify::new(),
        });
        let blobs: Arc<dyn crate::storage::BlobStore> = gated_blobs.clone();
        let engine = Arc::new(
            Engine::new(metadata, blobs)
                .with_checkpoint_cache(8 * 1024 * 1024)
                .with_centroid_blocks(true),
        );
        let api = Arc::new(
            Api::new(
                Arc::clone(&engine),
                catalog.clone(),
                ApiConfig {
                    region: "us-west-2".into(),
                    account_id: "123456789012".into(),
                    writer_owner: "gt-fence-empty-neg-test".into(),
                },
            )
            .unwrap(),
        );
        let schema = crate::model::IndexSchema {
            version: crate::model::FORMAT_VERSION,
            dimension: 2,
            metric: crate::model::Metric::Cosine,
        };
        catalog.create_bucket(tenant, "ns-fence").await.unwrap();
        let base_p = catalog
            .create_index(tenant, "ns-fence", "default", &schema)
            .await
            .unwrap();
        let base_q = catalog
            .create_index(tenant, "ns-fence", "shard-q", &schema)
            .await
            .unwrap();
        let base_r = catalog
            .create_index(tenant, "ns-fence", "shard-r", &schema)
            .await
            .unwrap();
        let shard_p = base_p.id.clone();
        let shard_q = base_q.id;
        let shard_r = base_r.id;

        let mut rec_pq_val = base_p.clone();
        rec_pq_val.shard_ids = vec![shard_p.clone(), shard_q.clone()];
        let rec_pq = Arc::new(rec_pq_val);
        let mut rec_pr_val = base_p;
        rec_pr_val.shard_ids = vec![shard_p.clone(), shard_r];
        let rec_pr = Arc::new(rec_pr_val);

        let shards_pq = rec_pq.effective_shards().to_vec();
        let reps: Vec<Vec<Vec<f32>>> = shards_pq
            .iter()
            .map(|_| vec![vec![1.0, 0.0], vec![0.0, 1.0]])
            .collect();
        let digests: Vec<String> = (0..shards_pq.len()).map(|i| format!("dig-{i}")).collect();
        crate::checkpoint::build_and_publish_global_read_tree_from_representatives(
            raw_blobs.as_ref(),
            tenant,
            &shard_p.index,
            &schema,
            &shards_pq,
            reps,
            digests,
            2,
            1,
        )
        .await
        .unwrap();

        // Subcase A: foreground load racing against empty-slot shard-set retirement.
        gated_blobs
            .pause_read
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let fg_load = tokio::spawn({
            let api = Arc::clone(&api);
            let idx = shard_p.index.clone();
            async move { api.load_cached_global_tree(tenant, &idx).await }
        });
        while gated_blobs
            .entered
            .load(std::sync::atomic::Ordering::SeqCst)
            == 0
        {
            let notified = gated_blobs.entered_notify.notified();
            if gated_blobs
                .entered
                .load(std::sync::atomic::Ordering::SeqCst)
                > 0
            {
                break;
            }
            notified.await;
        }
        api.retire_physical_index_caches((tenant, "ns-fence", "default"), &rec_pq, &[&rec_pr]);
        gated_blobs
            .pause_read
            .store(false, std::sync::atomic::Ordering::SeqCst);
        gated_blobs.release.notify_waiters();
        let loaded = fg_load.await.unwrap().unwrap();
        assert!(
            loaded.is_none(),
            "foreground load seeing retired [P, Q] tree must reject the retired routing tree"
        );
        assert!(
            !api.global_tree_cache
                .read()
                .unwrap()
                .entries
                .contains_key(&(tenant, shard_p.index.as_str()) as &dyn GlobalTreeKeyRef),
            "empty-slot foreground load must never resurrect a retired [P, Q] routing tree"
        );

        // Subcase B: soft refresh of a cached negative entry racing against shard-set retirement.
        let ev_ep = engine.current_tenant_eviction_epoch(tenant);
        api.global_tree_cache.write().unwrap().insert(
            GlobalTreeKey(tenant.into(), shard_p.index.clone()),
            None,
            tokio::time::Instant::now(),
            ev_ep,
        );
        let neg_ver_before =
            api.global_tree_cache
                .read()
                .unwrap()
                .slot_version(&(tenant, shard_p.index.as_str()) as &dyn GlobalTreeKeyRef);
        tokio::time::advance(GLOBAL_TREE_CACHE_TTL / 2 + Duration::from_secs(1)).await;

        gated_blobs
            .entered
            .store(0, std::sync::atomic::Ordering::SeqCst);
        gated_blobs
            .pause_read
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let soft_hit = api
            .load_cached_global_tree(tenant, &shard_p.index)
            .await
            .unwrap();
        assert!(soft_hit.is_none());
        while gated_blobs
            .entered
            .load(std::sync::atomic::Ordering::SeqCst)
            == 0
        {
            let notified = gated_blobs.entered_notify.notified();
            if gated_blobs
                .entered
                .load(std::sync::atomic::Ordering::SeqCst)
                > 0
            {
                break;
            }
            notified.await;
        }
        api.retire_physical_index_caches((tenant, "ns-fence", "default"), &rec_pq, &[&rec_pr]);
        {
            let trees = api.global_tree_cache.read().unwrap();
            let entry = trees
                .entries
                .get(&(tenant, shard_p.index.as_str()) as &dyn GlobalTreeKeyRef)
                .expect("reusable negative entry must remain cached across retirement");
            assert!(entry.tree.is_none());
            assert_eq!(
                trees.slot_version(&(tenant, shard_p.index.as_str()) as &dyn GlobalTreeKeyRef),
                neg_ver_before,
                "negative entry slot version must stay intact when retiring [P, Q]"
            );
        }
        gated_blobs
            .pause_read
            .store(false, std::sync::atomic::Ordering::SeqCst);
        gated_blobs.release.notify_waiters();
        while !api.global_tree_bg_inflight.lock().unwrap().is_empty() {
            tokio::task::yield_now().await;
        }
        let trees = api.global_tree_cache.read().unwrap();
        let entry = trees
            .entries
            .get(&(tenant, shard_p.index.as_str()) as &dyn GlobalTreeKeyRef)
            .expect("reusable negative entry must remain cached");
        assert!(
            entry.tree.is_none(),
            "negative-entry soft refresh must never resurrect a retired [P, Q] routing tree"
        );
    }

    #[tokio::test]
    async fn intervening_overlapping_replacement_preserves_reacquired_shared_shard() {
        use std::sync::atomic::AtomicBool;
        use tokio::sync::Notify;

        struct OverlappingRefreshMetadata {
            inner: crate::metadata::memory::MemoryMetadata,
            pause_snapshot: AtomicBool,
            snapshot_release: Notify,
        }

        #[async_trait::async_trait]
        impl crate::metadata::Metadata for OverlappingRefreshMetadata {
            async fn create_index(
                &self,
                id: &IndexId,
                schema: &crate::model::IndexSchema,
            ) -> crate::Result<()> {
                self.inner.create_index(id, schema).await
            }
            async fn schema(&self, id: &IndexId) -> crate::Result<crate::model::IndexSchema> {
                self.inner.schema(id).await
            }
            async fn claim_writer(&self, id: &IndexId, owner: &str) -> crate::Result<WriterToken> {
                self.inner.claim_writer(id, owner).await
            }
            async fn lookup_request(
                &self,
                id: &IndexId,
                request_id: &str,
                digest: &str,
            ) -> crate::Result<Option<crate::model::CommitToken>> {
                self.inner.lookup_request(id, request_id, digest).await
            }
            async fn commit(
                &self,
                request: crate::metadata::CommitRequest<'_>,
            ) -> crate::Result<crate::model::CommitToken> {
                self.inner.commit(request).await
            }
            async fn publish_manifest(
                &self,
                request: crate::metadata::PublishManifestRequest<'_>,
            ) -> crate::Result<crate::model::ManifestRef> {
                self.inner.publish_manifest(request).await
            }
            fn supports_lifecycle(&self) -> bool {
                self.inner.supports_lifecycle()
            }
            async fn retire_resource(
                &self,
                id: &IndexId,
            ) -> crate::Result<crate::model::ResourceRetirement> {
                self.inner.retire_resource(id).await
            }
            async fn resource_retirement(
                &self,
                id: &IndexId,
            ) -> crate::Result<Option<crate::model::ResourceRetirement>> {
                self.inner.resource_retirement(id).await
            }
            async fn lifecycle_view(
                &self,
                id: &IndexId,
            ) -> crate::Result<crate::model::LifecycleView> {
                self.inner.lifecycle_view(id).await
            }
            async fn acquire_pin(
                &self,
                id: &IndexId,
                pin_id: &str,
                kind: crate::model::PinKind,
                ttl: std::time::Duration,
            ) -> crate::Result<crate::model::SnapshotPin> {
                self.inner.acquire_pin(id, pin_id, kind, ttl).await
            }
            async fn release_pin(&self, token: &crate::model::PinToken) -> crate::Result<()> {
                self.inner.release_pin(token).await
            }
            async fn reserve_upload(
                &self,
                id: &IndexId,
                object: &crate::model::ObjectRef,
                class: crate::quota::UploadClass,
            ) -> crate::Result<()> {
                self.inner.reserve_upload(id, object, class).await
            }
            async fn validate_upload_reservation(
                &self,
                id: &IndexId,
                object: &crate::model::ObjectRef,
                class: crate::quota::UploadClass,
            ) -> crate::Result<()> {
                self.inner
                    .validate_upload_reservation(id, object, class)
                    .await
            }
            async fn snapshot(&self, id: &IndexId) -> crate::Result<Snapshot> {
                while self.pause_snapshot.load(Ordering::SeqCst) {
                    let notified = self.snapshot_release.notified();
                    if !self.pause_snapshot.load(Ordering::SeqCst) {
                        break;
                    }
                    notified.await;
                }
                self.inner.snapshot(id).await
            }
        }

        struct ScriptedOverlapCatalog {
            inner: crate::catalog::MemoryCatalog,
            scripted: std::sync::Mutex<Option<IndexRecord>>,
        }

        #[async_trait::async_trait]
        impl Catalog for ScriptedOverlapCatalog {
            async fn create_bucket(
                &self,
                tenant: &str,
                name: &str,
            ) -> crate::catalog::CatalogResult<crate::catalog::BucketRecord> {
                self.inner.create_bucket(tenant, name).await
            }
            async fn get_bucket(
                &self,
                tenant: &str,
                name: &str,
            ) -> crate::catalog::CatalogResult<crate::catalog::BucketRecord> {
                self.inner.get_bucket(tenant, name).await
            }
            async fn list_buckets(
                &self,
                tenant: &str,
                request: crate::catalog::ListRequest<'_>,
            ) -> crate::catalog::CatalogResult<crate::catalog::Page<crate::catalog::BucketRecord>>
            {
                self.inner.list_buckets(tenant, request).await
            }
            async fn create_index(
                &self,
                tenant: &str,
                bucket: &str,
                name: &str,
                schema: &crate::model::IndexSchema,
            ) -> crate::catalog::CatalogResult<IndexRecord> {
                self.inner.create_index(tenant, bucket, name, schema).await
            }
            async fn get_index(
                &self,
                tenant: &str,
                bucket: &str,
                name: &str,
            ) -> crate::catalog::CatalogResult<IndexRecord> {
                if let Some(rec) = self.scripted.lock().unwrap().clone() {
                    return Ok(rec);
                }
                self.inner.get_index(tenant, bucket, name).await
            }
            async fn list_indexes(
                &self,
                tenant: &str,
                bucket: &str,
                request: crate::catalog::ListRequest<'_>,
            ) -> crate::catalog::CatalogResult<crate::catalog::Page<IndexRecord>> {
                self.inner.list_indexes(tenant, bucket, request).await
            }
        }

        let tenant = "tenant-overlap-repl";
        let paused_meta = Arc::new(OverlappingRefreshMetadata {
            inner: crate::metadata::memory::MemoryMetadata::new(),
            pause_snapshot: AtomicBool::new(false),
            snapshot_release: Notify::new(),
        });
        let catalog = Arc::new(ScriptedOverlapCatalog {
            inner: crate::catalog::MemoryCatalog::new(paused_meta.clone()),
            scripted: std::sync::Mutex::new(None),
        });
        let blobs = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let engine = Arc::new(
            Engine::with_limits(
                paused_meta.clone(),
                blobs,
                crate::engine::EngineLimits {
                    background_operations: 4,
                    ..crate::engine::EngineLimits::default()
                },
            )
            .unwrap()
            .with_checkpoint_cache(8 * 1024 * 1024)
            .with_centroid_blocks(true),
        );
        let api = Arc::new(
            Api::new(
                Arc::clone(&engine),
                catalog.clone(),
                ApiConfig {
                    region: "us-west-2".into(),
                    account_id: "123456789012".into(),
                    writer_owner: "overlap-repl-test".into(),
                },
            )
            .unwrap(),
        );
        let schema = crate::model::IndexSchema {
            version: crate::model::FORMAT_VERSION,
            dimension: 2,
            metric: crate::model::Metric::Cosine,
        };
        catalog.create_bucket(tenant, "ns-overlap").await.unwrap();
        let base_p = catalog
            .inner
            .create_index(tenant, "ns-overlap", "default", &schema)
            .await
            .unwrap();
        let base_q = catalog
            .inner
            .create_index(tenant, "ns-overlap", "shard-q", &schema)
            .await
            .unwrap();
        let base_r = catalog
            .inner
            .create_index(tenant, "ns-overlap", "shard-r", &schema)
            .await
            .unwrap();
        let base_s = catalog
            .inner
            .create_index(tenant, "ns-overlap", "shard-s", &schema)
            .await
            .unwrap();
        let base_t = catalog
            .inner
            .create_index(tenant, "ns-overlap", "shard-t", &schema)
            .await
            .unwrap();
        let shard_p = base_p.id.clone();
        let shard_q = base_q.id;
        let shard_r = base_r.id;
        let shard_s = base_s.id;
        let shard_t = base_t.id;

        let mut rec_pqt_val = base_p.clone();
        rec_pqt_val.shard_ids = vec![shard_p.clone(), shard_q.clone(), shard_t.clone()];
        let rec_pqt = Arc::new(rec_pqt_val);

        let mut rec_pr_val = base_p.clone();
        rec_pr_val.shard_ids = vec![shard_p.clone(), shard_r];
        let rec_pr = rec_pr_val;

        let mut rec_pqs_val = base_p;
        rec_pqs_val.shard_ids = vec![shard_p.clone(), shard_q.clone(), shard_s.clone()];
        let rec_pqs = Arc::new(rec_pqs_val);

        api.index_cache.write().unwrap().insert(
            IndexCacheKey(tenant.into(), "ns-overlap".into(), "default".into()),
            Arc::clone(&rec_pqt),
            tokio::time::Instant::now(),
        );
        *catalog.scripted.lock().unwrap() = Some(rec_pr);

        let ev_ep = engine.current_tenant_eviction_epoch(tenant);
        let now = tokio::time::Instant::now();
        {
            let mut trees = api.global_tree_cache.write().unwrap();
            for s in [&shard_p, &shard_q, &shard_s, &shard_t] {
                trees.insert(
                    GlobalTreeKey(s.tenant.clone(), s.index.clone()),
                    None,
                    now,
                    ev_ep,
                );
            }
        }
        let p_ep_before = engine.current_index_eviction_epoch(&shard_p);
        let q_ep_before = engine.current_index_eviction_epoch(&shard_q);
        let s_ep_before = engine.current_index_eviction_epoch(&shard_s);
        let t_ep_before = engine.current_index_eviction_epoch(&shard_t);

        paused_meta.pause_snapshot.store(true, Ordering::SeqCst);
        let mut pqs_flight_epoch = 0;
        let (_, changed) = api
            .refresh_cached_read_index_with_hook(tenant, "ns-overlap", "default", &rec_pqt, || {
                api.index_cache.write().unwrap().insert(
                    IndexCacheKey(tenant.into(), "ns-overlap".into(), "default".into()),
                    Arc::clone(&rec_pqs),
                    tokio::time::Instant::now(),
                );
                let hook_idx_ep = api.index_cache_epoch.load(Ordering::Acquire);
                let hook_ev_ep = engine.current_tenant_eviction_epoch(tenant);
                let reg = api.trigger_cache_warm_hint_fenced(
                    Arc::clone(&rec_pqs),
                    Some((hook_idx_ep, hook_ev_ep)),
                );
                assert_eq!(reg.status, CacheWarmStatus::Accepted);
                pqs_flight_epoch = api
                    .warm_hint_tracker
                    .lock()
                    .unwrap()
                    .in_flight
                    .get(&(tenant, "ns-overlap", "default") as &dyn IndexKeyRef)
                    .unwrap()
                    .epoch;
            })
            .await
            .unwrap();
        assert!(changed);

        let key_ref: &dyn IndexKeyRef = &(tenant, "ns-overlap", "default");
        assert!(
            same_physical_record(
                &api.index_cache
                    .read()
                    .unwrap()
                    .get(
                        &(tenant, "ns-overlap", "default"),
                        tokio::time::Instant::now()
                    )
                    .unwrap()
                    .0,
                &rec_pqs,
            ),
            "intervening [P, Q, S] index_cache entry must remain intact"
        );
        assert!(
            api.warm_hint_tracker.lock().unwrap().is_flight_current(
                &IndexCacheKey(tenant.into(), "ns-overlap".into(), "default".into()),
                pqs_flight_epoch,
            ),
            "intervening [P, Q, S] warm flight must stay active"
        );
        assert_eq!(
            engine.current_index_eviction_epoch(&shard_p),
            p_ep_before,
            "shared shard P owned by intervening [P, Q, S] must keep physical epoch"
        );
        assert_eq!(
            engine.current_index_eviction_epoch(&shard_q),
            q_ep_before,
            "re-acquired shard Q owned by intervening [P, Q, S] must keep physical epoch"
        );
        assert_eq!(
            engine.current_index_eviction_epoch(&shard_s),
            s_ep_before,
            "new shard S owned by intervening [P, Q, S] must keep physical epoch"
        );
        assert!(
            engine.current_index_eviction_epoch(&shard_t).1 > t_ep_before.1,
            "obsolete shard T absent from both [P, R] and [P, Q, S] must be retired"
        );
        {
            let trees = api.global_tree_cache.read().unwrap();
            assert!(
                trees
                    .entries
                    .contains_key(&(tenant, shard_q.index.as_str()) as &dyn GlobalTreeKeyRef)
            );
            assert!(
                !trees
                    .entries
                    .contains_key(&(tenant, shard_t.index.as_str()) as &dyn GlobalTreeKeyRef)
            );
        }

        let _ = key_ref;
        paused_meta.pause_snapshot.store(false, Ordering::SeqCst);
        paused_meta.snapshot_release.notify_waiters();
        api.wait_for_warm_hint(tenant, "ns-overlap", "default")
            .await;
        assert_eq!(
            api.trigger_cache_warm_hint_fenced(Arc::clone(&rec_pqs), None)
                .status,
            CacheWarmStatus::AlreadyWarm
        );
    }

    #[tokio::test]
    async fn shared_shard_eviction_epoch_and_global_tree_version_survive_lru_saturation() {
        let tenant = "tenant-lru-saturation";
        let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
        let catalog = Arc::new(crate::catalog::MemoryCatalog::new(metadata.clone()));
        let blobs = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let engine = Arc::new(
            Engine::new(metadata, blobs)
                .with_checkpoint_cache(8 * 1024 * 1024)
                .with_centroid_blocks(true),
        );
        let api = Arc::new(
            Api::new(
                Arc::clone(&engine),
                catalog.clone(),
                ApiConfig {
                    region: "us-west-2".into(),
                    account_id: "123456789012".into(),
                    writer_owner: "lru-sat-test".into(),
                },
            )
            .unwrap(),
        );
        let schema = crate::model::IndexSchema {
            version: crate::model::FORMAT_VERSION,
            dimension: 2,
            metric: crate::model::Metric::Cosine,
        };
        catalog.create_bucket(tenant, "ns-lru").await.unwrap();
        let base_p = catalog
            .create_index(tenant, "ns-lru", "default", &schema)
            .await
            .unwrap();
        let base_q = catalog
            .create_index(tenant, "ns-lru", "shard-q", &schema)
            .await
            .unwrap();
        let base_r = catalog
            .create_index(tenant, "ns-lru", "shard-r", &schema)
            .await
            .unwrap();
        let shard_p = base_p.id.clone();
        let shard_q = base_q.id;
        let shard_r = base_r.id;

        let mut rec_pq_val = base_p.clone();
        rec_pq_val.shard_ids = vec![shard_p.clone(), shard_q.clone()];
        let rec_pq = Arc::new(rec_pq_val);
        let mut rec_pr_val = base_p;
        rec_pr_val.shard_ids = vec![shard_p.clone(), shard_r];
        let rec_pr = Arc::new(rec_pr_val);

        // 1. Saturate both LRU tables (>8,192 entries) with unrelated IDs while leaving P and Q untracked.
        for i in 0..8_400 {
            let unrelated = IndexId {
                tenant: format!("unrelated-tenant-{}", i % 16),
                index: format!("unrelated-idx-{i}"),
            };
            engine.evict_retired_physical_index_cache(&unrelated);
        }
        {
            let mut trees = api.global_tree_cache.write().unwrap();
            for i in 0..8_400 {
                trees.bump_version(GlobalTreeKey(
                    format!("unrelated-gt-tenant-{}", i % 16),
                    format!("unrelated-gt-idx-{i}"),
                ));
            }
        }

        let p_ep_before = engine.current_index_eviction_epoch(&shard_p);
        let q_ep_before = engine.current_index_eviction_epoch(&shard_q);
        let p_tree_ver_before =
            api.global_tree_cache
                .read()
                .unwrap()
                .slot_version(&(tenant, shard_p.index.as_str()) as &dyn GlobalTreeKeyRef);

        // Retiring [P, Q] -> [P, R] must materialize/preserve P and retire untracked Q without changing P.
        api.retire_physical_index_caches((tenant, "ns-lru", "default"), &rec_pq, &[&rec_pr]);

        assert_eq!(
            engine.current_index_eviction_epoch(&shard_p),
            p_ep_before,
            "shared shard P physical epoch must remain stable under LRU saturation"
        );
        assert!(
            engine.current_index_eviction_epoch(&shard_q).1 > q_ep_before.1,
            "retired shard Q physical epoch must still advance"
        );
        assert_eq!(
            api.global_tree_cache
                .read()
                .unwrap()
                .slot_version(&(tenant, shard_p.index.as_str()) as &dyn GlobalTreeKeyRef),
            p_tree_ver_before,
            "preserved P global-tree slot version must stay unchanged under version LRU saturation"
        );

        // 2. Pin P actively (as prewarm/warm flights do) across another full > 8,192 LRU rollover.
        let p_pin_id = IndexId {
            tenant: "tenant-pin-sat".into(),
            index: "shard-p-pin".into(),
        };
        let (ep_pin, pinned_ep) = engine.pin_index_epoch(&p_pin_id);
        let gt_load_id = api
            .global_tree_cache
            .write()
            .unwrap()
            .pin_load(GlobalTreeKey(
                p_pin_id.tenant.clone(),
                p_pin_id.index.clone(),
            ))
            .0;
        let gt_guard = OwnedGlobalTreeLoadGuard {
            cache: Arc::clone(&api.global_tree_cache),
            load_id: gt_load_id,
        };
        let pinned_gt_ver = api.global_tree_cache.read().unwrap().slot_version(&(
            p_pin_id.tenant.as_str(),
            p_pin_id.index.as_str(),
        )
            as &dyn GlobalTreeKeyRef);

        for i in 8_400..17_000 {
            let unrelated = IndexId {
                tenant: format!("unrelated-pin-{}", i % 16),
                index: format!("unrelated-idx-{i}"),
            };
            engine.evict_retired_physical_index_cache(&unrelated);
        }
        {
            let mut trees = api.global_tree_cache.write().unwrap();
            for i in 8_400..17_000 {
                trees.bump_version(GlobalTreeKey(
                    format!("unrelated-pin-{}", i % 16),
                    format!("unrelated-gt-{i}"),
                ));
            }
        }
        assert_eq!(
            engine.current_index_eviction_epoch(&p_pin_id),
            pinned_ep,
            "actively pinned physical eviction epoch must survive >8,192 LRU churn"
        );
        assert_eq!(
            api.global_tree_cache.read().unwrap().slot_version(&(
                p_pin_id.tenant.as_str(),
                p_pin_id.index.as_str()
            )
                as &dyn GlobalTreeKeyRef),
            pinned_gt_ver,
            "actively pinned global-tree slot version must survive >8,192 LRU churn"
        );
        // Genuine retirement of the pinned key itself must still advance both epochs while pinned.
        engine.evict_retired_physical_index_cache(&p_pin_id);
        api.evict_retired_global_tree(&p_pin_id.tenant, &p_pin_id.index);
        assert!(
            engine.current_index_eviction_epoch(&p_pin_id).1 > pinned_ep.1,
            "pinning must not mask direct physical retirement of the pinned index"
        );
        assert!(
            api.global_tree_cache.read().unwrap().slot_version(&(
                p_pin_id.tenant.as_str(),
                p_pin_id.index.as_str()
            )
                as &dyn GlobalTreeKeyRef)
                > pinned_gt_ver,
            "pinning must not mask direct global-tree retirement of the pinned key"
        );
        drop(ep_pin);
        drop(gt_guard);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_warm_hint_global_tree_publication_and_physical_retirement_never_deadlocks()
    {
        let tenant = "tenant-warm-gt-lock-order";
        let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
        let catalog = Arc::new(crate::catalog::MemoryCatalog::new(metadata.clone()));
        let blobs = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let engine = Arc::new(
            Engine::new(metadata, blobs.clone())
                .with_checkpoint_cache(8 * 1024 * 1024)
                .with_centroid_blocks(true),
        );
        let api = Arc::new(
            Api::new(
                Arc::clone(&engine),
                catalog.clone(),
                ApiConfig {
                    region: "us-west-2".into(),
                    account_id: "123456789012".into(),
                    writer_owner: "warm-gt-lock-test".into(),
                },
            )
            .unwrap(),
        );
        let schema = crate::model::IndexSchema {
            version: crate::model::FORMAT_VERSION,
            dimension: 2,
            metric: crate::model::Metric::Cosine,
        };
        catalog.create_bucket(tenant, "ns-lock").await.unwrap();
        let base_p = catalog
            .create_index(tenant, "ns-lock", "default", &schema)
            .await
            .unwrap();
        let base_q = catalog
            .create_index(tenant, "ns-lock", "shard-q", &schema)
            .await
            .unwrap();
        let base_r = catalog
            .create_index(tenant, "ns-lock", "shard-r", &schema)
            .await
            .unwrap();
        let shard_p = base_p.id.clone();
        let shard_q = base_q.id;
        let shard_r = base_r.id;

        let mut rec_pq_val = base_p.clone();
        rec_pq_val.shard_ids = vec![shard_p.clone(), shard_q];
        let rec_pq = Arc::new(rec_pq_val);
        let mut rec_pr_val = base_p;
        rec_pr_val.shard_ids = vec![shard_p.clone(), shard_r];
        let rec_pr = Arc::new(rec_pr_val);

        let key = IndexCacheKey(tenant.into(), "ns-lock".into(), "default".into());
        let shards_pr = rec_pr.effective_shards().to_vec();
        let reps: Vec<Vec<Vec<f32>>> = shards_pr
            .iter()
            .map(|_| vec![vec![1.0, 0.0], vec![0.0, 1.0]])
            .collect();
        let digests: Vec<String> = (0..shards_pr.len()).map(|i| format!("d-{i}")).collect();
        crate::checkpoint::build_and_publish_global_read_tree_from_representatives(
            blobs.as_ref(),
            tenant,
            &shard_p.index,
            &schema,
            &shards_pr,
            reps,
            digests,
            2,
            1,
        )
        .await
        .unwrap();

        tokio::time::timeout(Duration::from_secs(10), async {
            for iter in 0..64u64 {
                api.invalidate_cached_index(tenant, "ns-lock", "default");
                api.index_cache.write().unwrap().insert(
                    key.clone(),
                    Arc::clone(&rec_pr),
                    tokio::time::Instant::now(),
                );
                let ev_ep = engine.current_tenant_eviction_epoch(tenant);
                let (flight_epoch, _permit_guard) = {
                    let mut tracker = api.warm_hint_tracker.lock().unwrap();
                    let permit = api.warm_hint_sem.clone().try_acquire_owned().unwrap();
                    match tracker.begin(&key, Duration::ZERO, ev_ep, &rec_pr, || Some(permit)) {
                        WarmHintBegin::Started(started) => (started.epoch, started.permit),
                        _ => panic!("iter {iter}: unexpected warm begin"),
                    }
                };
                let (load_id, gt_ver, retire_seq, gt_epoch) = {
                    let mut trees = api.global_tree_cache.write().unwrap();
                    let seq = trees.current_shard_retire_seq();
                    let (load_id, ver) =
                        trees.pin_load(GlobalTreeKey(tenant.into(), shard_p.index.clone()));
                    (
                        load_id,
                        ver,
                        seq,
                        api.global_tree_epoch.load(Ordering::Acquire),
                    )
                };
                let load_guard = OwnedGlobalTreeLoadGuard {
                    cache: Arc::clone(&api.global_tree_cache),
                    load_id,
                };
                let barrier = Arc::new(std::sync::Barrier::new(2));
                let cancelled = Arc::new(AtomicBool::new(false));
                let pub_task = tokio::spawn({
                    let api = Arc::clone(&api);
                    let engine = Arc::clone(&engine);
                    let key = key.clone();
                    let logical_index = shard_p.index.clone();
                    let barrier = Arc::clone(&barrier);
                    let cancelled = Arc::clone(&cancelled);
                    async move {
                        let _load_guard = load_guard;
                        barrier.wait();
                        refresh_global_tree_entry(
                            engine.as_ref(),
                            GlobalTreeRefreshFence {
                                cache: api.global_tree_cache.as_ref(),
                                cache_epoch: api.global_tree_epoch.as_ref(),
                                fg_inflight: api.global_tree_inflight.as_ref(),
                                expected_epochs: (gt_epoch, ev_ep, gt_ver),
                                load_id,
                                start_retire_seq: retire_seq,
                                require_fresh_existing: false,
                                warm_flight: Some(WarmFlightFence {
                                    tracker: api.warm_hint_tracker.0.as_ref(),
                                    key: &key,
                                    epoch: flight_epoch,
                                    cancelled: cancelled.as_ref(),
                                }),
                            },
                            tenant,
                            &logical_index,
                            || {
                                !cancelled.load(Ordering::Relaxed)
                                    && engine.current_tenant_eviction_epoch(tenant) == ev_ep
                            },
                        )
                        .await
                    }
                });
                let retire_handle = std::thread::spawn({
                    let api = Arc::clone(&api);
                    let rec_pq = Arc::clone(&rec_pq);
                    let rec_pr = Arc::clone(&rec_pr);
                    let barrier = Arc::clone(&barrier);
                    move || {
                        barrier.wait();
                        api.retire_physical_index_caches(
                            (tenant, "ns-lock", "default"),
                            &rec_pq,
                            &[rec_pr.as_ref()],
                        );
                    }
                });
                let _ = pub_task.await.unwrap();
                tokio::task::spawn_blocking(move || retire_handle.join().unwrap())
                    .await
                    .unwrap();
                api.warm_hint_tracker
                    .lock()
                    .unwrap()
                    .invalidate_key(tenant, "ns-lock", "default");
            }
        })
        .await
        .expect("simultaneous warm-hint global-tree publication and physical retirement must never deadlock");
    }

    #[tokio::test]
    async fn large_shard_replacement_preserves_512_513_and_1024_shards_and_bounds_active_load_history()
     {
        let tenant = "tenant-large-shard-set";
        let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
        let catalog = Arc::new(crate::catalog::MemoryCatalog::new(metadata.clone()));
        let blobs = Arc::new(crate::storage::ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let engine = Arc::new(
            Engine::new(metadata, blobs)
                .with_checkpoint_cache(8 * 1024 * 1024)
                .with_centroid_blocks(true),
        );
        let api = Arc::new(
            Api::new(
                Arc::clone(&engine),
                catalog.clone(),
                ApiConfig {
                    region: "us-west-2".into(),
                    account_id: "123456789012".into(),
                    writer_owner: "large-shard-test".into(),
                },
            )
            .unwrap(),
        );

        // Saturate both LRU caches beyond capacity with unrelated entries first.
        for i in 0..8_500 {
            engine.evict_retired_physical_index_cache(&IndexId {
                tenant: format!("noise-t-{}", i % 32),
                index: format!("noise-idx-{i}"),
            });
        }
        {
            let mut trees = api.global_tree_cache.write().unwrap();
            for i in 0..8_500 {
                trees.bump_version(GlobalTreeKey(
                    format!("noise-t-{}", i % 32),
                    format!("noise-gt-{i}"),
                ));
            }
        }

        for shared_count in [512usize, 513usize, 1_024usize] {
            let ns = format!("ns-shards-{shared_count}");
            let shard_p = IndexId {
                tenant: tenant.into(),
                index: format!("root-p-{shared_count}"),
            };
            let shared_shards: Vec<IndexId> = (0..shared_count)
                .map(|i| {
                    if i == 0 {
                        shard_p.clone()
                    } else {
                        IndexId {
                            tenant: tenant.into(),
                            index: format!("shared-{shared_count}-{i}"),
                        }
                    }
                })
                .collect();
            let retired_q = IndexId {
                tenant: tenant.into(),
                index: format!("retired-q-{shared_count}"),
            };
            let new_r = IndexId {
                tenant: tenant.into(),
                index: format!("new-r-{shared_count}"),
            };
            let mut stale_shards = shared_shards.clone();
            stale_shards.push(retired_q.clone());
            let mut replacement_shards = shared_shards.clone();
            replacement_shards.push(new_r);

            let make_record = |shards: Vec<IndexId>| {
                Arc::new(IndexRecord {
                    id: shard_p.clone(),
                    bucket: ns.clone(),
                    name: "default".into(),
                    schema: crate::model::IndexSchema {
                        version: crate::model::FORMAT_VERSION,
                        dimension: 2,
                        metric: crate::model::Metric::Cosine,
                    },
                    non_filterable_metadata_keys: Vec::new(),
                    shard_ids: shards,
                    shard_buckets: Vec::new(),
                    shard_routing: crate::catalog::ShardRouting::KeyHash,
                    virtual_partition_map: None,
                    write_fence_epoch: 0,
                    last_committed_rebalance: None,
                    tags: Default::default(),
                    created_at_ms: 0,
                })
            };
            let rec_stale = make_record(stale_shards);
            let rec_repl = make_record(replacement_shards);

            let before_phys: Vec<(u64, u64)> = shared_shards
                .iter()
                .map(|s| engine.current_index_eviction_epoch(s))
                .collect();
            let before_versions: Vec<u64> = {
                let trees = api.global_tree_cache.read().unwrap();
                shared_shards
                    .iter()
                    .map(|s| {
                        trees.slot_version(
                            &(s.tenant.as_str(), s.index.as_str()) as &dyn GlobalTreeKeyRef
                        )
                    })
                    .collect()
            };
            let q_before = engine.current_index_eviction_epoch(&retired_q);

            api.retire_physical_index_caches((tenant, &ns, "default"), &rec_stale, &[&rec_repl]);

            assert!(
                engine.current_index_eviction_epoch(&retired_q).1 > q_before.1,
                "{shared_count}: exclusively retired shard Q must advance physical epoch"
            );
            let after_phys: Vec<(u64, u64)> = shared_shards
                .iter()
                .map(|s| engine.current_index_eviction_epoch(s))
                .collect();
            assert_eq!(
                after_phys, before_phys,
                "{shared_count}: all preserved shards must keep physical eviction epoch"
            );
            let after_versions: Vec<u64> = {
                let trees = api.global_tree_cache.read().unwrap();
                shared_shards
                    .iter()
                    .map(|s| {
                        trees.slot_version(
                            &(s.tenant.as_str(), s.index.as_str()) as &dyn GlobalTreeKeyRef
                        )
                    })
                    .collect()
            };
            assert_eq!(
                after_versions, before_versions,
                "{shared_count}: all preserved global-tree slot versions must stay intact"
            );
        }

        // Verify batched eviction of a large (512) exclusively retired shard set alongside 512
        // preserved shards clears populated snapshot/lexical caches for retired shards only.
        {
            let batch_ns = "ns-batch-512-evict";
            let batch_count = 512usize;
            let root_p = IndexId {
                tenant: tenant.into(),
                index: "batch-root-p".into(),
            };
            let preserved_batch: Vec<IndexId> = (0..batch_count)
                .map(|i| {
                    if i == 0 {
                        root_p.clone()
                    } else {
                        IndexId {
                            tenant: tenant.into(),
                            index: format!("batch-preserve-{i}"),
                        }
                    }
                })
                .collect();
            let retired_batch: Vec<IndexId> = (0..batch_count)
                .map(|i| IndexId {
                    tenant: tenant.into(),
                    index: format!("batch-retire-{i}"),
                })
                .collect();
            let sample_schema = crate::model::IndexSchema {
                version: crate::model::FORMAT_VERSION,
                dimension: 2,
                metric: crate::model::Metric::Cosine,
            };
            let sample_snap = Snapshot {
                wal_floor: 0,
                cursor: 1,
                manifest: None,
                slot_cut: None,
                wal: Vec::new(),
                schema: sample_schema.clone(),
            };
            for s in preserved_batch.iter().chain(retired_batch.iter()) {
                engine.seed_cached_eventual_snapshot_for_test(s, sample_snap.clone());
            }
            #[cfg(feature = "lexical-search")]
            let seeded_text = {
                let sample_text = Arc::new(
                    crate::text::TextIndex::build(&sample_schema, &Default::default()).unwrap(),
                );
                let mut pairs = Vec::with_capacity(64);
                for (p, r) in preserved_batch
                    .iter()
                    .take(64)
                    .zip(retired_batch.iter().take(64))
                {
                    engine.seed_text_cache_for_test(p, &sample_snap, Arc::clone(&sample_text));
                    engine.seed_text_cache_for_test(r, &sample_snap, Arc::clone(&sample_text));
                    pairs.push((p, r));
                }
                pairs
            };

            let stale_all: Vec<IndexId> = preserved_batch
                .iter()
                .chain(retired_batch.iter())
                .cloned()
                .collect();
            let mut repl_all = preserved_batch.clone();
            repl_all.push(IndexId {
                tenant: tenant.into(),
                index: "batch-new-r".into(),
            });
            let make_batch_rec = |shards: Vec<IndexId>| {
                Arc::new(IndexRecord {
                    id: root_p.clone(),
                    bucket: batch_ns.into(),
                    name: "default".into(),
                    schema: sample_schema.clone(),
                    non_filterable_metadata_keys: Vec::new(),
                    shard_ids: shards,
                    shard_buckets: Vec::new(),
                    shard_routing: crate::catalog::ShardRouting::KeyHash,
                    virtual_partition_map: None,
                    write_fence_epoch: 0,
                    last_committed_rebalance: None,
                    tags: Default::default(),
                    created_at_ms: 0,
                })
            };
            let rec_batch_stale = make_batch_rec(stale_all);
            let rec_batch_repl = make_batch_rec(repl_all);

            let pres_phys_before: Vec<(u64, u64)> = preserved_batch
                .iter()
                .map(|s| engine.current_index_eviction_epoch(s))
                .collect();
            let ret_phys_before: Vec<(u64, u64)> = retired_batch
                .iter()
                .map(|s| engine.current_index_eviction_epoch(s))
                .collect();

            api.retire_physical_index_caches(
                (tenant, batch_ns, "default"),
                &rec_batch_stale,
                &[&rec_batch_repl],
            );

            for (s, before) in preserved_batch.iter().zip(pres_phys_before.iter()) {
                assert_eq!(
                    engine.current_index_eviction_epoch(s),
                    *before,
                    "preserved shard must retain physical epoch after 512-shard retirement batch"
                );
                assert!(
                    engine.has_cached_eventual_snapshot_for_test(s),
                    "preserved shard must retain populated eventual snapshot cache entry"
                );
            }
            for (s, before) in retired_batch.iter().zip(ret_phys_before.iter()) {
                assert!(
                    engine.current_index_eviction_epoch(s).1 > before.1,
                    "retired shard must advance physical epoch in 512-shard retirement batch"
                );
                assert!(
                    !engine.has_cached_eventual_snapshot_for_test(s),
                    "retired shard must be evicted from eventual snapshot cache"
                );
            }
            #[cfg(feature = "lexical-search")]
            for (p, r) in seeded_text {
                assert!(
                    engine.has_cached_text_index_for_test(p, &sample_snap),
                    "preserved shard must retain populated text index cache entry"
                );
                assert!(
                    !engine.has_cached_text_index_for_test(r, &sample_snap),
                    "retired shard must be evicted from text index cache"
                );
            }
        }

        // Verify active-load retirement history is bounded and fails closed on overflow.
        let p_bound = IndexId {
            tenant: tenant.into(),
            index: "bound-root".into(),
        };
        let (load_id, start_seq) = {
            let mut trees = api.global_tree_cache.write().unwrap();
            let seq = trees.current_shard_retire_seq();
            let (load_id, _) = trees.pin_load(GlobalTreeKey(tenant.into(), p_bound.index.clone()));
            (load_id, seq)
        };
        let _load_guard = OwnedGlobalTreeLoadGuard {
            cache: Arc::clone(&api.global_tree_cache),
            load_id,
        };
        {
            let mut trees = api.global_tree_cache.write().unwrap();
            for i in 0..(MAX_ACTIVE_LOAD_RETIRED_SHARD_SETS + 4) {
                let retired_other = IndexId {
                    tenant: tenant.into(),
                    index: format!("bound-retired-{i}"),
                };
                let _ = trees.retire_batch_preserving(
                    &[(tenant, retired_other.index.as_str())],
                    Some((
                        tenant,
                        p_bound.index.as_str(),
                        &[p_bound.clone(), retired_other.clone()],
                    )),
                    &[(tenant, p_bound.index.as_str())],
                );
            }
            let active = trees
                .active_load_retired_shards
                .get(&load_id)
                .expect("pinned load must be tracked");
            assert!(
                active.overflowed,
                "load history must overflow cleanly after bound"
            );
            assert!(
                active.retired_shard_sets.is_empty(),
                "overflowed active load must release per-load shard-set copies"
            );
            assert!(
                trees.is_shard_set_retired_for_load(
                    load_id,
                    tenant,
                    &p_bound.index,
                    std::slice::from_ref(&p_bound),
                    start_seq,
                ),
                "overflowed load history must fail closed and reject publication conservatively"
            );
        }
    }

    #[test]
    fn group_directory_concurrent_refreshes_preserve_newer_sequence_on_reverse_completion() {
        let cache_lock = RwLock::new(crate::checkpoint::GroupDirectoryCache::default());
        let publish_order = parking_lot::Mutex::new(GroupDirectoryPublishOrder::new(4));
        let last_ms = parking_lot::Mutex::new(LruCache::new(NonZeroUsize::new(1).unwrap()));
        let in_flight = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let key = crate::checkpoint::GroupDirectoryCacheKey::new("tenant-order", "idx-order");
        let other_key = crate::checkpoint::GroupDirectoryCacheKey::new("tenant-other", "idx-other");

        // Cooldown LRU eviction allows two overlapping refreshes for the same key.
        let guard_older = reserve_group_directory_refresh(&last_ms, &in_flight, &key, 1_000)
            .expect("first refresh reservation");
        assert!(
            reserve_group_directory_refresh(&last_ms, &in_flight, &key, 1_000).is_none(),
            "cooldown blocks immediate repeat while entry is resident"
        );
        let guard_other = reserve_group_directory_refresh(&last_ms, &in_flight, &other_key, 1_000)
            .expect("evicting cooldown entry");
        let guard_newer = reserve_group_directory_refresh(&last_ms, &in_flight, &key, 1_000)
            .expect("second concurrent refresh after cooldown LRU eviction");
        assert_eq!(in_flight.load(Ordering::Acquire), 3);

        let binding = crate::checkpoint::GroupDirectoryBinding::new(
            "tenant-order",
            "idx-order",
            2,
            None,
            None,
        );
        let make_members = |generation: u64, tag: &str| {
            let mut hints = s3v_index::centroid_blocks::ClusterFilterHints::default();
            let mut meta = std::collections::BTreeMap::new();
            meta.insert("tag".to_owned(), serde_json::json!(tag));
            hints.observe_metadata(&meta);
            vec![
                crate::checkpoint::MemberShardSummaryInput {
                    shard: 0,
                    generation,
                    covered_wal_position: generation,
                    has_delta_overlay: false,
                    page_filter: None,
                    filter_hints: Some(hints),
                },
                crate::checkpoint::MemberShardSummaryInput {
                    shard: 1,
                    generation: 0,
                    covered_wal_position: 0,
                    has_delta_overlay: false,
                    page_filter: None,
                    filter_hints: None,
                },
            ]
        };
        let older_members = make_members(1, "older");
        let newer_members = make_members(2, "newer");

        let epoch = cache_lock
            .read()
            .expect("group directory cache lock")
            .current_epoch(&key);
        let seq_older = publish_order.lock().allocate_seq();
        let seq_newer = publish_order.lock().allocate_seq();
        assert!(seq_newer > seq_older);

        // Newer refresh finishes and publishes first.
        let (dir_newer, _) = refresh_group_directory_with_epoch(
            &cache_lock,
            &publish_order,
            binding.clone(),
            2,
            &newer_members,
            2_000,
            Some(epoch),
            Some(seq_newer),
        )
        .expect("newer refresh should publish");
        // Older refresh finishes second (reverse order) with the same eviction epoch.
        let err = refresh_group_directory_with_epoch(
            &cache_lock,
            &publish_order,
            binding.clone(),
            2,
            &older_members,
            1_000,
            Some(epoch),
            Some(seq_older),
        )
        .expect_err("older sequence must not overwrite newer published directory");
        assert!(matches!(err, Error::Fenced));

        let installed = cache_lock
            .write()
            .expect("group directory cache lock")
            .get_current(&key)
            .expect("newer directory must stay installed")
            .0;
        assert!(
            Arc::ptr_eq(&installed, &dir_newer),
            "newer directory instance must remain installed after older completion"
        );
        assert_eq!(installed.manifest().created_at_ms, 2_000);

        // Eviction-epoch fencing remains independent: a newer sequence with a stale epoch fails.
        let new_epoch = cache_lock
            .write()
            .expect("group directory cache lock")
            .invalidate(&key);
        assert_ne!(new_epoch, epoch);
        let seq_stale_epoch = publish_order.lock().allocate_seq();
        assert!(seq_stale_epoch > seq_newer);
        let err_epoch = refresh_group_directory_with_epoch(
            &cache_lock,
            &publish_order,
            binding.clone(),
            2,
            &newer_members,
            3_000,
            Some(epoch),
            Some(seq_stale_epoch),
        )
        .expect_err("stale eviction epoch must still be fenced despite newer sequence");
        assert!(matches!(err_epoch, Error::Fenced));
        assert!(
            cache_lock
                .write()
                .expect("group directory cache lock")
                .get_current(&key)
                .is_none(),
            "stale-epoch publish must not repopulate invalidated cache entry"
        );

        // LRU eviction in `publish_order` raises `floor_seq` so older in-flight sequences cannot slip through.
        let seq_before_churn = publish_order.lock().allocate_seq();
        for i in 0..8usize {
            let churn_key =
                crate::checkpoint::GroupDirectoryCacheKey::new("tenant-churn", format!("idx-{i}"));
            let s = publish_order.lock().allocate_seq();
            publish_order.lock().record_published(churn_key, s);
        }
        assert!(
            !publish_order.lock().can_publish(&key, seq_before_churn),
            "sequence older than evicted floor must be rejected after LRU churn"
        );
        let seq_after_churn = publish_order.lock().allocate_seq();
        assert!(publish_order.lock().can_publish(&key, seq_after_churn));
        let (dir_recovered, _) = refresh_group_directory_with_epoch(
            &cache_lock,
            &publish_order,
            binding,
            2,
            &newer_members,
            4_000,
            Some(new_epoch),
            Some(seq_after_churn),
        )
        .expect("fresh sequence at current epoch should publish after churn");
        assert_eq!(dir_recovered.manifest().created_at_ms, 4_000);

        drop((guard_older, guard_other, guard_newer));
        assert_eq!(in_flight.load(Ordering::Acquire), 0);
    }

    #[test]
    fn filter_eligibility_cache_bounds_dynamic_ttl_and_exact_keys() {
        let cache = FilterEligibilityCache::new(2, 1024);
        let now = std::time::Instant::now();
        let make_key = |tenant: &str, idx: &str, seq: u64, content: u64, filt: &[u8]| {
            FilterEligibilityCacheKey {
                tenant: tenant.into(),
                logical_index: idx.into(),
                publish_seq: seq,
                content_epoch: content,
                eviction_epoch: 1,
                canonical_filter: Arc::from(filt),
            }
        };
        let make_val = |eligible: usize, oldest: Option<std::time::Instant>| {
            let mut bits = s3v_format::ShardBitSet::new(8);
            let mut sparse = Vec::new();
            for i in 0..eligible {
                bits.insert(i);
                sparse.push(i);
            }
            CachedFilterEligibility {
                eligible_bits: Arc::new(bits),
                sparse_eligible: Arc::from(sparse.into_boxed_slice()),
                shard_count: 8,
                eligible_count: eligible,
                oldest_excluded_fetched_at: oldest,
                charged_bytes: 0,
            }
        };

        let k1 = make_key("t1", "i1", 1, 10, b"filter-a");
        let k2 = make_key("t1", "i1", 1, 10, b"filter-b");
        let k3 = make_key("t1", "i1", 1, 10, b"filter-c");
        let k_all_elig = make_key("t2", "i2", 1, 10, b"filter-all");
        let k_no_ts = make_key("t2", "i2", 1, 10, b"filter-nots");

        cache.insert(k1.clone(), make_val(2, Some(now)));
        cache.insert(k2.clone(), make_val(3, Some(now)));
        assert_eq!(cache.len(), 2);

        // Exact key lookup hits with dynamic age; wrong content_epoch misses.
        let (elig, _) = cache
            .lookup(&k1, Duration::from_secs(5), now + Duration::from_millis(25))
            .expect("k1 should hit");
        assert_eq!(elig.eligible_indices(), vec![0, 1]);
        assert!(elig.skipped_max_age_ms() >= 25);
        assert!(
            cache
                .lookup(
                    &make_key("t1", "i1", 1, 11, b"filter-a"),
                    Duration::from_secs(5),
                    now
                )
                .is_none()
        );
        // Expired TTL misses dynamically even without mutating the entry.
        assert!(
            cache
                .lookup(
                    &k1,
                    Duration::from_millis(10),
                    now + Duration::from_millis(20)
                )
                .is_none()
        );

        // LRU eviction keeps k1 (promoted by lookup above) and evicts k2.
        cache.insert(k3.clone(), make_val(1, Some(now)));
        assert_eq!(cache.len(), 2);
        assert!(cache.lookup(&k1, Duration::from_secs(5), now).is_some());
        assert!(cache.lookup(&k2, Duration::from_secs(5), now).is_none());
        assert!(cache.lookup(&k3, Duration::from_secs(5), now).is_some());

        // Excluded entry missing oldest_excluded_fetched_at fails closed.
        cache.invalidate_index("t1", "i1");
        assert_eq!(cache.len(), 0);
        cache.insert(k_no_ts.clone(), make_val(2, None));
        assert!(
            cache
                .lookup(&k_no_ts, Duration::from_secs(5), now)
                .is_none()
        );

        // All-eligible entry needs no excluded timestamp.
        cache.insert(k_all_elig.clone(), make_val(8, None));
        let (all_elig, _) = cache
            .lookup(
                &k_all_elig,
                Duration::from_secs(0),
                now + Duration::from_secs(60),
            )
            .expect("all-eligible entry should remain valid");
        assert_eq!(all_elig.eligible_count(), 8);
        assert_eq!(all_elig.skipped_max_age_ms(), 0);

        // Tenant invalidation clears all entries for t2.
        cache.invalidate_tenant("t2");
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.used_bytes(), 0);
    }

    #[test]
    fn freshness_absent_cache_rejects_stale_insert_after_invalidation() {
        let mut cache = FreshnessAbsentCache::new(std::num::NonZeroUsize::new(8).unwrap());
        let key = crate::checkpoint::GroupDirectoryCacheKey::new("t-abs", "idx-abs");
        let epoch_before = cache.epoch;
        cache.invalidate_key(&key);
        let until = std::time::Instant::now() + Duration::from_secs(2);
        assert!(
            !cache.insert_if_epoch(epoch_before, key.clone(), until),
            "stale Absent result must not repopulate negative cache after invalidation"
        );
        assert!(cache.entries_mut().peek(&key).is_none());

        let fresh_epoch = cache.epoch;
        assert!(cache.insert_if_epoch(fresh_epoch, key.clone(), until));
        assert!(cache.entries_mut().peek(&key).is_some());

        cache.invalidate_tenant("t-abs");
        assert!(cache.entries_mut().peek(&key).is_none());
        assert!(!cache.insert_if_epoch(fresh_epoch, key, until));
    }

    #[test]
    fn group_directory_newer_noop_fences_older_refresh_and_eviction() {
        let cache_lock = RwLock::new(crate::checkpoint::GroupDirectoryCache::default());
        let publish_order = parking_lot::Mutex::new(GroupDirectoryPublishOrder::new(4));
        let key = crate::checkpoint::GroupDirectoryCacheKey::new("t-noop-fence", "idx-noop");
        let binding = crate::checkpoint::GroupDirectoryBinding::new(
            "t-noop-fence",
            "idx-noop",
            2,
            None,
            None,
        );
        let make_hints = |tag: &str| {
            let mut hints = s3v_index::centroid_blocks::ClusterFilterHints::default();
            let mut meta = std::collections::BTreeMap::new();
            meta.insert("tag".to_owned(), serde_json::json!(tag));
            hints.observe_metadata(&meta);
            hints
        };
        let complete = vec![
            crate::checkpoint::MemberShardSummaryInput {
                shard: 0,
                generation: 2,
                covered_wal_position: 2,
                has_delta_overlay: false,
                page_filter: Some(s3v_format::checkpoint::PageFilter::default()),
                filter_hints: Some(make_hints("complete")),
            },
            crate::checkpoint::MemberShardSummaryInput {
                shard: 1,
                generation: 2,
                covered_wal_position: 2,
                has_delta_overlay: false,
                page_filter: Some(s3v_format::checkpoint::PageFilter::default()),
                filter_hints: Some(make_hints("complete")),
            },
        ];
        let partial = vec![
            complete[0].clone(),
            crate::checkpoint::MemberShardSummaryInput {
                shard: 1,
                generation: 0,
                covered_wal_position: 0,
                has_delta_overlay: false,
                page_filter: None,
                filter_hints: None,
            },
        ];

        let epoch = cache_lock.read().unwrap().current_epoch(&key);
        let seq_base = publish_order.lock().allocate_seq();
        let (dir_base, _, pub_base, _) = refresh_group_directory_with_epoch_detailed(
            &cache_lock,
            &publish_order,
            binding.clone(),
            2,
            &complete,
            1_000,
            Some(epoch),
            Some(seq_base),
            None,
        )
        .unwrap();
        assert!(pub_base);
        assert_eq!(publish_order.lock().published_seq_of(&key), Some(seq_base));

        // Overlapping older (partial) and newer (complete no-op) refreshes.
        let seq_older = publish_order.lock().allocate_seq();
        let seq_newer = publish_order.lock().allocate_seq();
        let (dir_noop, rebuilt, did_publish, _) = refresh_group_directory_with_epoch_detailed(
            &cache_lock,
            &publish_order,
            binding.clone(),
            2,
            &complete,
            2_000,
            Some(epoch),
            Some(seq_newer),
            None,
        )
        .unwrap();
        assert_eq!(rebuilt, 0);
        assert!(!did_publish);
        assert!(Arc::ptr_eq(&dir_noop, &dir_base));
        // Content revision stays at seq_base while accepted_seq advances to seq_newer.
        assert_eq!(publish_order.lock().published_seq_of(&key), Some(seq_base));

        // Older partial refresh must be fenced out despite content_seq still being seq_base.
        let err = refresh_group_directory_with_epoch_detailed(
            &cache_lock,
            &publish_order,
            binding.clone(),
            2,
            &partial,
            2_100,
            Some(epoch),
            Some(seq_older),
            None,
        )
        .unwrap_err();
        assert!(matches!(err, Error::Fenced), "expected Fenced, got {err:?}");
        assert!(
            cache_lock
                .read()
                .unwrap()
                .peek_current(&key)
                .is_some_and(|(d, _)| d.groups().iter().all(|g| g.complete))
        );

        // Eviction between initial capture and no-op completion must return Error::Fenced.
        let seq_evict = publish_order.lock().allocate_seq();
        let evict_hook = || {
            cache_lock.write().unwrap().invalidate(&key);
        };
        let err_evict = refresh_group_directory_with_epoch_detailed(
            &cache_lock,
            &publish_order,
            binding,
            2,
            &complete,
            3_000,
            Some(epoch),
            Some(seq_evict),
            Some(&evict_hook),
        )
        .unwrap_err();
        assert!(
            matches!(err_evict, Error::Fenced),
            "evicted no-op must return Fenced, got {err_evict:?}"
        );
    }

    #[test]
    fn group_directory_noop_restores_evicted_publish_seq() {
        let cache_lock = RwLock::new(crate::checkpoint::GroupDirectoryCache::default());
        let publish_order = parking_lot::Mutex::new(GroupDirectoryPublishOrder::new(1));
        let key_a = crate::checkpoint::GroupDirectoryCacheKey::new("t-lru-a", "idx-a");
        let binding_a =
            crate::checkpoint::GroupDirectoryBinding::new("t-lru-a", "idx-a", 2, None, None);
        let binding_b =
            crate::checkpoint::GroupDirectoryBinding::new("t-lru-b", "idx-b", 2, None, None);
        let make_members = || {
            (0..2u16)
                .map(|shard| crate::checkpoint::MemberShardSummaryInput {
                    shard,
                    generation: 1,
                    covered_wal_position: 1,
                    has_delta_overlay: false,
                    page_filter: Some(s3v_format::checkpoint::PageFilter::default()),
                    filter_hints: Some(s3v_index::centroid_blocks::ClusterFilterHints::default()),
                })
                .collect::<Vec<_>>()
        };
        let members = make_members();

        let (dir_a, _, _, _) = refresh_group_directory_with_epoch_detailed(
            &cache_lock,
            &publish_order,
            binding_a.clone(),
            2,
            &members,
            1_000,
            None,
            None,
            None,
        )
        .unwrap();
        let _ = refresh_group_directory_with_epoch_detailed(
            &cache_lock,
            &publish_order,
            binding_b,
            2,
            &members,
            1_100,
            None,
            None,
            None,
        )
        .unwrap();
        // A stays cached in GroupDirectoryCache while its publish_seq was evicted from LRU(cap=1).
        assert!(cache_lock.read().unwrap().peek_current(&key_a).is_some());
        assert_eq!(publish_order.lock().published_seq_of(&key_a), None);

        let (repaired, rebuilt, did_publish, _) = refresh_group_directory_with_epoch_detailed(
            &cache_lock,
            &publish_order,
            binding_a,
            2,
            &members,
            1_200,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(rebuilt, 0);
        assert!(
            did_publish,
            "repairing evicted publish_seq must report did_publish=true"
        );
        assert!(Arc::ptr_eq(&repaired, &dir_a));
        assert!(publish_order.lock().published_seq_of(&key_a).is_some());
    }

    #[test]
    fn group_directory_delta_and_unmergeable_hints_avoid_upgrade_churn() {
        let cache_lock = RwLock::new(crate::checkpoint::GroupDirectoryCache::default());
        let publish_order = parking_lot::Mutex::new(GroupDirectoryPublishOrder::new(4));
        let key_d = crate::checkpoint::GroupDirectoryCacheKey::new("t-delta", "idx-d");
        let binding_d =
            crate::checkpoint::GroupDirectoryBinding::new("t-delta", "idx-d", 2, None, None);
        let delta_members = vec![
            crate::checkpoint::MemberShardSummaryInput {
                shard: 0,
                generation: 1,
                covered_wal_position: 1,
                has_delta_overlay: true,
                page_filter: None,
                filter_hints: None,
            },
            crate::checkpoint::MemberShardSummaryInput {
                shard: 1,
                generation: 1,
                covered_wal_position: 1,
                has_delta_overlay: false,
                page_filter: Some(s3v_format::checkpoint::PageFilter::default()),
                filter_hints: Some(s3v_index::centroid_blocks::ClusterFilterHints::default()),
            },
        ];
        let (delta_dir, _, _, _) = refresh_group_directory_with_epoch_detailed(
            &cache_lock,
            &publish_order,
            binding_d.clone(),
            2,
            &delta_members,
            1_000,
            None,
            None,
            None,
        )
        .unwrap();
        let meta = Arc::new(crate::metadata::memory::MemoryMetadata::default());
        let blobs = Arc::new(
            crate::storage::ObjectStoreBlob::with_limits(
                Arc::new(object_store::memory::InMemory::new()),
                8,
                Duration::from_secs(5),
            )
            .unwrap(),
        );
        let engine = Engine::new(meta, blobs);
        let make_snap = |generation: u64, cursor: u64| crate::model::Snapshot {
            schema: crate::model::IndexSchema {
                version: 1,
                dimension: 2,
                metric: crate::model::Metric::Cosine,
            },
            cursor,
            wal_floor: 0,
            manifest: Some(crate::model::ManifestRef {
                format_version: 1,
                generation,
                indexed_through: cursor,
                object: crate::model::ObjectRef {
                    key: "m".into(),
                    sha256: "a".repeat(64),
                    bytes: 16,
                },
            }),
            slot_cut: None,
            wal: Vec::new(),
        };
        let shards_d = vec![
            IndexId {
                tenant: "t-delta".into(),
                index: "s0".into(),
            },
            IndexId {
                tenant: "t-delta".into(),
                index: "s1".into(),
            },
        ];
        engine.seed_cached_eventual_snapshot_for_test(&shards_d[0], make_snap(1, 1));
        engine.seed_cached_eventual_snapshot_for_test(&shards_d[1], make_snap(1, 1));
        let group_certs: Arc<[crate::checkpoint::group_directory::GroupFreshnessCert]> = Arc::from(
            vec![crate::checkpoint::group_directory::GroupFreshnessCert::UNVERIFIED]
                .into_boxed_slice(),
        );
        let upgrade_summary =
            crate::checkpoint::group_directory::GroupDirectoryUpgradeSummary::from_view(
                &delta_dir,
                &group_certs,
            );
        let view = crate::checkpoint::group_directory::VerifiedGroupDirectoryView {
            binding: crate::checkpoint::GroupDirectoryBinding::new(
                "t-delta", "idx-d", 2, None, None,
            ),
            publish_seq: publish_order.lock().published_seq_of(&key_d).unwrap(),
            content_epoch: 1,
            eviction_epoch: 0,
            directory: delta_dir,
            group_certs,
            oldest_verified_at: Some(std::time::Instant::now()),
            upgrade_summary,
        };
        assert!(
            !verified_view_needs_directory_upgrade(
                &engine,
                &shards_d,
                &view,
                &[],
                Default::default()
            ),
            "unchanged delta-bearing group must not trigger continuous upgrade churn"
        );
        // Advancing a delta-bearing shard's cut (e.g., compaction removing deltas) must re-enable refresh.
        engine.seed_cached_eventual_snapshot_for_test(&shards_d[0], make_snap(2, 2));
        assert!(
            verified_view_needs_directory_upgrade(
                &engine,
                &shards_d,
                &view,
                &[],
                Default::default()
            ),
            "changed member cut on delta-bearing group must trigger upgrade"
        );
        let clean_after_delta = vec![
            crate::checkpoint::MemberShardSummaryInput {
                shard: 0,
                generation: 2,
                covered_wal_position: 2,
                has_delta_overlay: false,
                page_filter: Some(s3v_format::checkpoint::PageFilter::default()),
                filter_hints: Some(s3v_index::centroid_blocks::ClusterFilterHints::default()),
            },
            crate::checkpoint::MemberShardSummaryInput {
                shard: 1,
                generation: 1,
                covered_wal_position: 1,
                has_delta_overlay: false,
                page_filter: Some(s3v_format::checkpoint::PageFilter::default()),
                filter_hints: Some(s3v_index::centroid_blocks::ClusterFilterHints::default()),
            },
        ];
        let (clean_dir, clean_rebuilt, clean_pub, _) = refresh_group_directory_with_epoch_detailed(
            &cache_lock,
            &publish_order,
            binding_d,
            2,
            &clean_after_delta,
            2_000,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(clean_pub);
        assert_eq!(clean_rebuilt, 1);
        assert!(!clean_dir.groups()[0].has_delta_overlay);
        assert!(clean_dir.groups()[0].complete);

        // Two individually valid hints whose union exceeds 64 fields remain incomplete,
        // so repeated refreshes must skip full rebuilds and preserve content_seq until
        // a member cut changes.
        let mut hints_a = s3v_index::centroid_blocks::ClusterFilterHints::default();
        let mut hints_b = s3v_index::centroid_blocks::ClusterFilterHints::default();
        let mut meta_a = std::collections::BTreeMap::new();
        let mut meta_b = std::collections::BTreeMap::new();
        for i in 0..40 {
            meta_a.insert(format!("fa_{i}"), serde_json::json!(i));
            meta_b.insert(format!("fb_{i}"), serde_json::json!(i));
        }
        hints_a.observe_metadata(&meta_a);
        hints_b.observe_metadata(&meta_b);
        assert!(hints_a.is_valid() && !hints_a.fields_truncated);
        assert!(hints_b.is_valid() && !hints_b.fields_truncated);
        assert!(
            s3v_index::centroid_blocks::ClusterFilterHints::merge_from_hints([
                Some(&hints_a),
                Some(&hints_b),
            ])
            .is_none()
        );

        let key_u = crate::checkpoint::GroupDirectoryCacheKey::new("t-unmerge", "idx-u");
        let binding_u =
            crate::checkpoint::GroupDirectoryBinding::new("t-unmerge", "idx-u", 2, None, None);
        let unmergeable_members = vec![
            crate::checkpoint::MemberShardSummaryInput {
                shard: 0,
                generation: 1,
                covered_wal_position: 1,
                has_delta_overlay: false,
                page_filter: Some(s3v_format::checkpoint::PageFilter::default()),
                filter_hints: Some(hints_a),
            },
            crate::checkpoint::MemberShardSummaryInput {
                shard: 1,
                generation: 1,
                covered_wal_position: 1,
                has_delta_overlay: false,
                page_filter: Some(s3v_format::checkpoint::PageFilter::default()),
                filter_hints: Some(hints_b),
            },
        ];
        let (unmerge_dir, _, pub_first, full_first) = refresh_group_directory_with_epoch_detailed(
            &cache_lock,
            &publish_order,
            binding_u.clone(),
            2,
            &unmergeable_members,
            1_000,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(pub_first && full_first);
        let seq_first = publish_order.lock().published_seq_of(&key_u).unwrap();
        let unmergeable_cuts = publish_order.lock().unmergeable_groups_of(&key_u);
        assert_eq!(unmergeable_cuts.len(), 1);
        assert!(unmerge_dir.groups()[0].complete);
        assert!(unmerge_dir.groups()[0].aggregate_page_filter.is_some());
        assert!(unmerge_dir.groups()[0].merged_hints.is_none());

        let shards_u = vec![
            IndexId {
                tenant: "t-unmerge".into(),
                index: "s0".into(),
            },
            IndexId {
                tenant: "t-unmerge".into(),
                index: "s1".into(),
            },
        ];
        engine.seed_cached_eventual_snapshot_for_test(&shards_u[0], make_snap(1, 1));
        engine.seed_cached_eventual_snapshot_for_test(&shards_u[1], make_snap(1, 1));
        let verified_now = std::time::Instant::now();
        let group_certs_u: Arc<[crate::checkpoint::group_directory::GroupFreshnessCert]> =
            Arc::from(
                vec![crate::checkpoint::group_directory::GroupFreshnessCert {
                    verified: true,
                    oldest_fetched_at: Some(verified_now),
                }]
                .into_boxed_slice(),
            );
        let upgrade_summary_u =
            crate::checkpoint::group_directory::GroupDirectoryUpgradeSummary::from_view(
                &unmerge_dir,
                &group_certs_u,
            );
        let view_u = crate::checkpoint::group_directory::VerifiedGroupDirectoryView {
            binding: binding_u.clone(),
            publish_seq: seq_first,
            content_epoch: 1,
            eviction_epoch: 0,
            directory: Arc::clone(&unmerge_dir),
            group_certs: group_certs_u,
            oldest_verified_at: Some(verified_now),
            upgrade_summary: upgrade_summary_u,
        };
        assert!(
            !verified_view_needs_directory_upgrade(
                &engine,
                &shards_u,
                &view_u,
                &unmergeable_cuts,
                Default::default()
            ),
            "verified Bloom-only unmergeable group must not trigger upgrade scheduling"
        );

        let (_, rebuilt_second, pub_second, full_second) =
            refresh_group_directory_with_epoch_detailed(
                &cache_lock,
                &publish_order,
                binding_u.clone(),
                2,
                &unmergeable_members,
                5_000,
                None,
                None,
                None,
            )
            .unwrap();
        assert_eq!(rebuilt_second, 0);
        assert!(
            !pub_second,
            "unchanged unmergeable refresh must not rotate publish_seq"
        );
        assert!(
            !full_second,
            "unchanged unmergeable refresh must skip full rebuild"
        );
        assert_eq!(
            publish_order.lock().published_seq_of(&key_u),
            Some(seq_first)
        );

        // When a member cut advances and fails freshness verification, upgrade MUST retry.
        engine.seed_cached_eventual_snapshot_for_test(&shards_u[0], make_snap(2, 2));
        let group_certs_unv: Arc<[crate::checkpoint::group_directory::GroupFreshnessCert]> =
            Arc::from(
                vec![crate::checkpoint::group_directory::GroupFreshnessCert::UNVERIFIED]
                    .into_boxed_slice(),
            );
        let upgrade_summary_unv =
            crate::checkpoint::group_directory::GroupDirectoryUpgradeSummary::from_view(
                &unmerge_dir,
                &group_certs_unv,
            );
        let view_u_unverified = crate::checkpoint::group_directory::VerifiedGroupDirectoryView {
            binding: binding_u.clone(),
            publish_seq: seq_first,
            content_epoch: 1,
            eviction_epoch: 0,
            directory: unmerge_dir,
            group_certs: group_certs_unv,
            oldest_verified_at: Some(verified_now),
            upgrade_summary: upgrade_summary_unv,
        };
        assert!(
            verified_view_needs_directory_upgrade(
                &engine,
                &shards_u,
                &view_u_unverified,
                &unmergeable_cuts,
                Default::default()
            ),
            "unverified view after changed member cut must re-enable upgrade scheduling"
        );
        let merged_ok_members = vec![
            crate::checkpoint::MemberShardSummaryInput {
                shard: 0,
                generation: 2,
                covered_wal_position: 2,
                has_delta_overlay: false,
                page_filter: Some(s3v_format::checkpoint::PageFilter::default()),
                filter_hints: Some(s3v_index::centroid_blocks::ClusterFilterHints::default()),
            },
            crate::checkpoint::MemberShardSummaryInput {
                shard: 1,
                generation: 1,
                covered_wal_position: 1,
                has_delta_overlay: false,
                page_filter: Some(s3v_format::checkpoint::PageFilter::default()),
                filter_hints: Some(s3v_index::centroid_blocks::ClusterFilterHints::default()),
            },
        ];
        let (rebuilt_dir, rebuilt_third, pub_third, full_third) =
            refresh_group_directory_with_epoch_detailed(
                &cache_lock,
                &publish_order,
                binding_u,
                2,
                &merged_ok_members,
                9_000,
                None,
                None,
                None,
            )
            .unwrap();
        assert!(full_third && pub_third);
        assert_eq!(rebuilt_third, 1);
        assert!(
            rebuilt_dir
                .groups()
                .iter()
                .all(|g| g.complete && g.merged_hints.is_some())
        );
        assert!(
            publish_order
                .lock()
                .unmergeable_groups_of(&key_u)
                .is_empty()
        );
    }

    #[test]
    fn verified_view_upgrade_check_short_circuits_when_all_groups_have_merged_hints() {
        let meta = Arc::new(crate::metadata::memory::MemoryMetadata::default());
        let blobs = Arc::new(
            crate::storage::ObjectStoreBlob::with_limits(
                Arc::new(object_store::memory::InMemory::new()),
                8,
                Duration::from_secs(5),
            )
            .unwrap(),
        );
        let engine = Engine::new(meta, blobs).with_checkpoint_cache(4 * 1024 * 1024);

        let shards = vec![
            IndexId {
                tenant: "t-fast".into(),
                index: "s0".into(),
            },
            IndexId {
                tenant: "t-fast".into(),
                index: "s1".into(),
            },
        ];
        let snap = |generation: u64| crate::model::Snapshot {
            schema: crate::model::IndexSchema {
                version: 1,
                dimension: 2,
                metric: crate::model::Metric::Cosine,
            },
            cursor: generation,
            wal_floor: 0,
            manifest: Some(crate::model::ManifestRef {
                format_version: 1,
                generation,
                indexed_through: generation,
                object: crate::model::ObjectRef {
                    key: format!("cp/{generation}"),
                    bytes: 64,
                    sha256: "a".repeat(64),
                },
            }),
            slot_cut: None,
            wal: Vec::new(),
        };
        engine.seed_cached_eventual_snapshot_for_test(&shards[0], snap(1));
        engine.seed_cached_eventual_snapshot_for_test(&shards[1], snap(1));

        let binding = crate::checkpoint::GroupDirectoryBinding::new("t-fast", "idx", 2, None, None);
        let build_dir = |hints: Option<s3v_index::centroid_blocks::ClusterFilterHints>| {
            let members = [0u16, 1u16]
                .into_iter()
                .map(|shard| crate::checkpoint::MemberShardSummaryInput {
                    shard,
                    generation: 1,
                    covered_wal_position: 1,
                    has_delta_overlay: false,
                    page_filter: Some(s3v_format::checkpoint::PageFilter::default()),
                    filter_hints: hints.clone(),
                })
                .collect::<Vec<_>>();
            let cache_lock =
                std::sync::RwLock::new(crate::checkpoint::GroupDirectoryCache::new(1024 * 1024));
            let order = parking_lot::Mutex::new(GroupDirectoryPublishOrder::new(16));
            let (dir, _, _, _) = refresh_group_directory_with_epoch_detailed(
                &cache_lock,
                &order,
                binding.clone(),
                2,
                &members,
                1_000,
                None,
                None,
                None,
            )
            .unwrap();
            dir
        };

        let now = std::time::Instant::now();
        let verified_certs: Arc<[crate::checkpoint::group_directory::GroupFreshnessCert]> =
            Arc::from(
                vec![crate::checkpoint::group_directory::GroupFreshnessCert {
                    verified: true,
                    oldest_fetched_at: Some(now),
                }]
                .into_boxed_slice(),
            );
        let merged_dir = build_dir(Some(
            s3v_index::centroid_blocks::ClusterFilterHints::default(),
        ));
        let merged_summary =
            crate::checkpoint::group_directory::GroupDirectoryUpgradeSummary::from_view(
                &merged_dir,
                &verified_certs,
            );
        assert!(merged_summary.is_fully_upgraded_and_verified());
        let merged_view = crate::checkpoint::group_directory::VerifiedGroupDirectoryView {
            binding: binding.clone(),
            publish_seq: 1,
            content_epoch: 1,
            eviction_epoch: 0,
            directory: merged_dir,
            group_certs: Arc::clone(&verified_certs),
            oldest_verified_at: Some(now),
            upgrade_summary: merged_summary,
        };
        let last_token = engine.shard_hint_upgrade_token("t-fast", &shards);
        // Simulate unrelated hint upgrade in same tenant.
        let other = IndexId {
            tenant: "t-fast".into(),
            index: "other-idx-s0".into(),
        };
        let other_snap = snap(1);
        engine.seed_cached_eventual_snapshot_for_test(&other, other_snap.clone());
        engine.override_shard_filter_summary_for_test(
            &other,
            &other_snap,
            Some(s3v_format::checkpoint::PageFilter::default()),
            Some(s3v_index::centroid_blocks::ClusterFilterHints::default()),
            true,
        );
        assert!(
            !verified_view_needs_directory_upgrade(&engine, &shards, &merged_view, &[], last_token),
            "fully merged & verified view must short-circuit without upgrade checks"
        );

        // Now verify a hintless complete group DOES detect a hint upgrade on its own shard.
        let hintless_dir = build_dir(None);
        let hintless_summary =
            crate::checkpoint::group_directory::GroupDirectoryUpgradeSummary::from_view(
                &hintless_dir,
                &verified_certs,
            );
        assert_eq!(hintless_summary.hintless_complete_group_indices.len(), 1);
        let hintless_view = crate::checkpoint::group_directory::VerifiedGroupDirectoryView {
            binding,
            publish_seq: 1,
            content_epoch: 1,
            eviction_epoch: 0,
            directory: hintless_dir,
            group_certs: verified_certs,
            oldest_verified_at: Some(now),
            upgrade_summary: hintless_summary,
        };
        assert!(
            !verified_view_needs_directory_upgrade(
                &engine,
                &shards,
                &hintless_view,
                &[],
                last_token
            ),
            "unrelated tenant shard upgrade must not trigger hintless group upgrade"
        );
        engine.override_shard_filter_summary_for_test(
            &shards[0],
            &snap(1),
            Some(s3v_format::checkpoint::PageFilter::default()),
            Some(s3v_index::centroid_blocks::ClusterFilterHints::default()),
            true,
        );
        assert!(
            verified_view_needs_directory_upgrade(
                &engine,
                &shards,
                &hintless_view,
                &[],
                last_token
            ),
            "hint upgrade on member shard of hintless complete group must trigger upgrade"
        );
    }
}
