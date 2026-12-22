#[cfg(test)]
use super::CentroidScoringGate;
use super::cache_policy::{CacheClass, tenant_fingerprint};
use super::read_cache::{CheckpointKeyRef, CheckpointPagePartsRef, WalKeyRef, cache_key_hash};
use super::{
    CanonicalPageIdentity, CentroidPageData, CheckpointKey, CheckpointPageKey,
    CheckpointPageKeyRef, CheckpointPointKey, CheckpointPointKeyRef, CoalescedLoads,
    DEFAULT_ANN_WAL_GROUP_SLOTS, Error, FilteredPage, FilteredPageKey, HierarchicalL1Partition,
    HierarchicalPartitionKey, HierarchicalPartitionKeyRef, IndexId, ObjectRef,
    ProtectedCheckpointFactory, ProtectedCheckpointView, ProtectedView, ReadCache, Records,
    ResetEvictingFlag, Result, SharedCentroidPageScratchBudget, SharedDecodedCentroidPageBudget,
    SharedWalBatchBudget, Snapshot, SnapshotCache, SnapshotObserver, SnapshotReadRef, TrackedArc,
    VersionedDocument, WalKey, WalLoads, ann_wal_blocks, centroid_page_budget, compact_search,
    replay_cache, same_cut_replay,
};
use std::{
    collections::BTreeMap,
    num::NonZeroUsize,
    sync::{
        Arc, Mutex,
        atomic::{
            AtomicU64, AtomicUsize,
            Ordering::{AcqRel, Acquire, Relaxed, Release, SeqCst},
        },
    },
    time::Duration,
};
use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore};

const FILTERED_CACHE_BYTES_PER_ENTRY: usize = 16 * 1024;
const MAX_FILTERED_CACHE_ENTRIES: usize = 16 * s3v_format::layout::MAX_PACKED_RECORD_PAGES;
const FILTERED_PAGE_READS: usize = 8;
const COMPACT_CACHE_BYTES_PER_ENTRY: usize = 16 * 1024;
const DIRECTORY_CACHE_BYTES_PER_ENTRY: usize = 4 * 1024;
const MAX_SCALED_CACHE_ENTRIES: usize = 65_536;
const MAX_DIRECTORY_CACHE_ENTRIES: usize = 16_384;
const WAL_CACHE_BYTES_PER_ENTRY: usize = 32 * 1024;
const MIN_WAL_CACHE_ENTRIES: usize = 1024;
const MAX_WAL_CACHE_ENTRIES: usize = 16_384;
const MAX_POINT_RECORD_CACHE_KEYS: usize = 8;
const POINT_RECORD_CACHE_BYTES_PER_ENTRY: usize = 4 * 1024;
const MAX_RERANK_PROMOTION_ENTRIES: usize = 16_384;
const MAX_COLUMNAR_RERANK_INDEX_CACHE_ENTRIES: usize = 16_384;
const MAX_COMPACT_WAVE_SCRATCH_POOL: usize = 64;
const COMPACT_WAVE_SCRATCH_BUDGET_BYTES: usize = 32 * 1024 * 1024;
const DEFAULT_COLD_HYDRATION_WAIT: Duration = Duration::from_secs(6);
const MAX_POOLED_SCRATCH_F32_CAP: usize = 8192;
const MAX_POOLED_SCRATCH_TARGETS_CAP: usize = 1024;
const MAX_POOLED_SCRATCH_RANKED_CAP: usize = 16_384;

/// Lock-free snapshot of cold hydration semaphore, byte-budget, and waiter pressure.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ColdHydrationPressure {
    pub leader_headroom: usize,
    pub leader_limit: usize,
    pub metadata_headroom: usize,
    pub metadata_limit: usize,
    pub non_metadata_bytes_used: usize,
    pub non_metadata_bytes_limit: usize,
    pub total_bytes_used: usize,
    pub total_bytes_limit: usize,
    pub active_waiters: usize,
}

struct ColdWaiterGuard<'a> {
    waiters: &'a AtomicUsize,
}

impl<'a> ColdWaiterGuard<'a> {
    #[inline]
    fn new(waiters: &'a AtomicUsize) -> Self {
        waiters.fetch_add(1, AcqRel);
        Self { waiters }
    }
}

impl Drop for ColdWaiterGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.waiters.fetch_sub(1, AcqRel);
    }
}

pub(super) struct ColdBytePermit {
    budget: Arc<ColdByteBudget>,
    charge: usize,
    for_metadata: bool,
}

impl Drop for ColdBytePermit {
    fn drop(&mut self) {
        if self.charge > 0 {
            {
                let mut state = self.budget.state.lock();
                state.total -= self.charge;
                self.budget.used_total.store(state.total, Release);
                if !self.for_metadata {
                    state.non_metadata -= self.charge;
                    self.budget
                        .used_non_metadata
                        .store(state.non_metadata, Release);
                }
            }
            self.budget.notify.notify_waiters();
        }
    }
}

struct ColdByteState {
    total: usize,
    non_metadata: usize,
}

pub(super) struct ColdByteBudget {
    limit: usize,
    non_metadata_limit: usize,
    used_total: AtomicUsize,
    used_non_metadata: AtomicUsize,
    state: parking_lot::Mutex<ColdByteState>,
    notify: Notify,
}

impl ColdByteBudget {
    fn new(limit: usize) -> Self {
        let limit = limit.max(1);
        let metadata_reserve_bytes = limit.div_ceil(4);
        let non_metadata_limit = limit.saturating_sub(metadata_reserve_bytes);
        Self {
            limit,
            non_metadata_limit,
            used_total: AtomicUsize::new(0),
            used_non_metadata: AtomicUsize::new(0),
            state: parking_lot::Mutex::new(ColdByteState {
                total: 0,
                non_metadata: 0,
            }),
            notify: Notify::new(),
        }
    }

    #[inline]
    pub(super) fn limit(&self) -> usize {
        self.limit
    }

    #[inline]
    pub(super) fn non_metadata_limit(&self) -> usize {
        self.non_metadata_limit
    }

    #[inline]
    pub(super) fn used_lock_free(&self) -> usize {
        self.used_total.load(Acquire)
    }

    #[inline]
    pub(super) fn non_metadata_used_lock_free(&self) -> usize {
        self.used_non_metadata.load(Acquire)
    }

    #[cfg(test)]
    pub(super) fn metadata_reserve_bytes(&self) -> usize {
        self.limit.saturating_sub(self.non_metadata_limit)
    }

    #[cfg(test)]
    pub(super) fn used(&self) -> usize {
        self.state.lock().total
    }

    #[cfg(test)]
    pub(super) fn non_metadata_used(&self) -> usize {
        self.state.lock().non_metadata
    }

    fn try_reserve(&self, charge: usize, for_metadata: bool) -> bool {
        let mut state = self.state.lock();
        let Some(next_total) = state.total.checked_add(charge) else {
            return false;
        };
        if next_total > self.limit {
            return false;
        }
        if !for_metadata {
            let Some(next_non_meta) = state.non_metadata.checked_add(charge) else {
                return false;
            };
            if next_non_meta > self.non_metadata_limit {
                return false;
            }
            state.non_metadata = next_non_meta;
            self.used_non_metadata.store(next_non_meta, Release);
        }
        state.total = next_total;
        self.used_total.store(next_total, Release);
        true
    }

    pub(super) async fn acquire(
        self: &Arc<Self>,
        requested_bytes: usize,
        wait: Duration,
        for_metadata: bool,
        waiters: Option<&AtomicUsize>,
    ) -> Result<ColdBytePermit> {
        let cap = if for_metadata {
            self.limit
        } else {
            self.non_metadata_limit
        };
        let charge = requested_bytes.min(cap);
        if charge == 0 || self.try_reserve(charge, for_metadata) {
            return Ok(ColdBytePermit {
                budget: Arc::clone(self),
                charge,
                for_metadata,
            });
        }
        let _waiter = waiters.map(ColdWaiterGuard::new);
        let deadline = tokio::time::Instant::now() + wait;
        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.try_reserve(charge, for_metadata) {
                return Ok(ColdBytePermit {
                    budget: Arc::clone(self),
                    charge,
                    for_metadata,
                });
            }
            if tokio::time::timeout_at(deadline, notified).await.is_err() {
                if self.try_reserve(charge, for_metadata) {
                    return Ok(ColdBytePermit {
                        budget: Arc::clone(self),
                        charge,
                        for_metadata,
                    });
                }
                let reason = if for_metadata {
                    "cold hydration metadata byte budget exhausted"
                } else {
                    "cold hydration encoded byte budget exhausted"
                };
                return Err(Error::Capacity(reason.into()));
            }
        }
    }
}

pub(super) struct ColdHydrationPermit {
    _semaphore_permit: OwnedSemaphorePermit,
    byte_permit: ColdBytePermit,
}

pub(super) struct BudgetedSnapshotRead<'a> {
    inner: SnapshotReadRef<'a>,
    budget: &'a ColdHydrationBudget,
    for_metadata: bool,
    prepaid: parking_lot::Mutex<Option<(String, ColdBytePermit)>>,
}

#[async_trait::async_trait]
impl super::SnapshotRead for BudgetedSnapshotRead<'_> {
    async fn get(&self, reference: &ObjectRef) -> Result<bytes::Bytes> {
        let taken = {
            let mut prepaid = self.prepaid.lock();
            if prepaid
                .as_ref()
                .is_some_and(|(key, _)| key == &reference.key)
            {
                prepaid.take().map(|(_, permit)| permit)
            } else {
                None
            }
        };
        let _permit = match taken {
            Some(permit) => permit,
            None => {
                self.budget
                    .encoded_bytes
                    .acquire(
                        reference.bytes as usize,
                        self.budget.acquire_timeout,
                        self.for_metadata,
                        Some(&self.budget.waiters),
                    )
                    .await?
            }
        };
        self.inner.get(reference).await
    }

    async fn get_plaintext_ranges(
        &self,
        reference: &ObjectRef,
        ranges: &[std::ops::Range<u64>],
    ) -> Result<Vec<bytes::Bytes>> {
        let total = ranges.iter().fold(0usize, |acc, r| {
            acc.saturating_add(r.end.saturating_sub(r.start) as usize)
        });
        let _permit = self
            .budget
            .encoded_bytes
            .acquire(
                total,
                self.budget.acquire_timeout,
                self.for_metadata,
                Some(&self.budget.waiters),
            )
            .await?;
        self.inner.get_plaintext_ranges(reference, ranges).await
    }

    async fn get_plaintext_ranges_with_descriptor(
        &self,
        reference: &ObjectRef,
        descriptor: Option<&s3v_format::EnvelopeRangeDescriptor>,
        ranges: &[std::ops::Range<u64>],
    ) -> Result<Vec<bytes::Bytes>> {
        let total = ranges.iter().fold(0usize, |acc, r| {
            acc.saturating_add(r.end.saturating_sub(r.start) as usize)
        });
        let _permit = self
            .budget
            .encoded_bytes
            .acquire(
                total,
                self.budget.acquire_timeout,
                self.for_metadata,
                Some(&self.budget.waiters),
            )
            .await?;
        self.inner
            .get_plaintext_ranges_with_descriptor(reference, descriptor, ranges)
            .await
    }

    fn max_concurrent_range_batches(&self) -> usize {
        self.inner.max_concurrent_range_batches()
    }

    fn route_work(&self) -> Option<&super::QueryRouteWork> {
        self.inner.route_work()
    }
}

#[derive(Clone)]
pub(super) struct ColdHydrationBudget {
    pub(super) metadata_reserve: Arc<Semaphore>,
    metadata_limit: usize,
    pub(super) leaders: Arc<Semaphore>,
    leader_limit: usize,
    pub(super) encoded_bytes: Arc<ColdByteBudget>,
    waiters: Arc<AtomicUsize>,
    acquire_timeout: Duration,
}

impl ColdHydrationBudget {
    pub(super) fn new(cache_budget: usize, centroid_reads_limit: usize) -> Self {
        let encoded_limit = (cache_budget / 8).clamp(32 * 1024 * 1024, 256 * 1024 * 1024);
        let metadata_limit = centroid_reads_limit.clamp(4, 32);
        let leader_limit = centroid_reads_limit.max(1);
        Self {
            metadata_reserve: Arc::new(Semaphore::new(metadata_limit)),
            metadata_limit,
            leaders: Arc::new(Semaphore::new(leader_limit)),
            leader_limit,
            encoded_bytes: Arc::new(ColdByteBudget::new(encoded_limit)),
            waiters: Arc::new(AtomicUsize::new(0)),
            acquire_timeout: DEFAULT_COLD_HYDRATION_WAIT,
        }
    }

    pub(super) fn with_centroid_reads_limit(&self, centroid_reads_limit: usize) -> Self {
        let metadata_limit = centroid_reads_limit.clamp(4, 32);
        let leader_limit = centroid_reads_limit.max(1);
        Self {
            metadata_reserve: Arc::new(Semaphore::new(metadata_limit)),
            metadata_limit,
            leaders: Arc::new(Semaphore::new(leader_limit)),
            leader_limit,
            encoded_bytes: Arc::clone(&self.encoded_bytes),
            waiters: Arc::clone(&self.waiters),
            acquire_timeout: self.acquire_timeout,
        }
    }

    #[cfg(test)]
    pub(super) fn with_test_limits(
        metadata_permits: usize,
        leader_permits: usize,
        byte_limit: usize,
        acquire_timeout: Duration,
    ) -> Self {
        let metadata_limit = metadata_permits.max(1);
        let leader_limit = leader_permits.max(1);
        Self {
            metadata_reserve: Arc::new(Semaphore::new(metadata_limit)),
            metadata_limit,
            leaders: Arc::new(Semaphore::new(leader_limit)),
            leader_limit,
            encoded_bytes: Arc::new(ColdByteBudget::new(byte_limit.max(1))),
            waiters: Arc::new(AtomicUsize::new(0)),
            acquire_timeout,
        }
    }

    #[inline]
    pub(super) fn pressure(&self) -> ColdHydrationPressure {
        ColdHydrationPressure {
            leader_headroom: self.leaders.available_permits(),
            leader_limit: self.leader_limit,
            metadata_headroom: self.metadata_reserve.available_permits(),
            metadata_limit: self.metadata_limit,
            non_metadata_bytes_used: self.encoded_bytes.non_metadata_used_lock_free(),
            non_metadata_bytes_limit: self.encoded_bytes.non_metadata_limit(),
            total_bytes_used: self.encoded_bytes.used_lock_free(),
            total_bytes_limit: self.encoded_bytes.limit(),
            active_waiters: self.waiters.load(Acquire),
        }
    }

    pub(super) async fn acquire_metadata(
        &self,
        requested_bytes: usize,
    ) -> Result<ColdHydrationPermit> {
        let permit = match self.metadata_reserve.clone().try_acquire_owned() {
            Ok(permit) => permit,
            Err(_) => {
                let _waiter = ColdWaiterGuard::new(&self.waiters);
                tokio::time::timeout(
                    self.acquire_timeout,
                    self.metadata_reserve.clone().acquire_owned(),
                )
                .await
                .map_err(|_| Error::Capacity("cold metadata hydration reserve exhausted".into()))?
                .expect("cold hydration metadata semaphore")
            }
        };
        let byte_permit = self
            .encoded_bytes
            .acquire(
                requested_bytes,
                self.acquire_timeout,
                true,
                Some(&self.waiters),
            )
            .await?;
        Ok(ColdHydrationPermit {
            _semaphore_permit: permit,
            byte_permit,
        })
    }

    pub(super) async fn acquire_leader(
        &self,
        requested_bytes: usize,
    ) -> Result<ColdHydrationPermit> {
        let permit = match self.leaders.clone().try_acquire_owned() {
            Ok(permit) => permit,
            Err(_) => {
                let _waiter = ColdWaiterGuard::new(&self.waiters);
                tokio::time::timeout(self.acquire_timeout, self.leaders.clone().acquire_owned())
                    .await
                    .map_err(|_| Error::Capacity("cold hydration leader limit exceeded".into()))?
                    .expect("cold hydration leader semaphore")
            }
        };
        let byte_permit = self
            .encoded_bytes
            .acquire(
                requested_bytes,
                self.acquire_timeout,
                false,
                Some(&self.waiters),
            )
            .await?;
        Ok(ColdHydrationPermit {
            _semaphore_permit: permit,
            byte_permit,
        })
    }

    pub(super) fn wrap_store<'a>(
        &'a self,
        permit: ColdHydrationPermit,
        inner: SnapshotReadRef<'a>,
        manifest_object: &ObjectRef,
        for_metadata: bool,
    ) -> (OwnedSemaphorePermit, BudgetedSnapshotRead<'a>) {
        (
            permit._semaphore_permit,
            BudgetedSnapshotRead {
                inner,
                budget: self,
                for_metadata,
                prepaid: parking_lot::Mutex::new(Some((
                    manifest_object.key.clone(),
                    permit.byte_permit,
                ))),
            },
        )
    }
}

#[derive(Clone, Debug)]
struct RerankPromotionEntry {
    accrued_sparse_cost_us: u64,
    sparse_reads: u32,
    last_epoch: u32,
    last_full_attempt_epoch: Option<u32>,
    estimated_resident_bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RerankAdmissionDecision {
    Admitted,
    DeferredNotHotEnough,
    RejectedByPoolPressure,
}

pub(super) struct RerankPromotionHistory {
    entries: parking_lot::Mutex<lru::LruCache<CheckpointPageKey, RerankPromotionEntry>>,
}

impl RerankPromotionHistory {
    pub(super) fn new() -> Self {
        Self {
            entries: parking_lot::Mutex::new(lru::LruCache::new(
                NonZeroUsize::new(MAX_RERANK_PROMOTION_ENTRIES)
                    .expect("non-zero rerank promotion history capacity"),
            )),
        }
    }

    fn sparse_read_cost_us(sparse_get_count: u64, sparse_plaintext_bytes: u64) -> u64 {
        sparse_get_count
            .saturating_mul(4_000)
            .saturating_add(sparse_plaintext_bytes / 64)
            .max(1)
    }

    fn decayed_accrued(entry: &RerankPromotionEntry, current_epoch: u32) -> u64 {
        let elapsed = current_epoch.saturating_sub(entry.last_epoch);
        let half_lives = elapsed / 4;
        entry.accrued_sparse_cost_us >> half_lives.min(63)
    }

    pub(super) fn record_sparse_read(
        &self,
        key: CheckpointPageKey,
        encoded_page_bytes: u64,
        decoded_resident_bytes: usize,
        sparse_get_count: u64,
        sparse_plaintext_bytes: u64,
        current_epoch: u32,
    ) {
        if sparse_get_count == 0 && sparse_plaintext_bytes == 0 {
            return;
        }
        let read_cost_us = Self::sparse_read_cost_us(sparse_get_count, sparse_plaintext_bytes);
        let resident_est = if decoded_resident_bytes > 0 {
            decoded_resident_bytes
        } else {
            usize::try_from(encoded_page_bytes).unwrap_or(usize::MAX)
        };
        let mut guard = self.entries.lock();
        if let Some(entry) = guard.get_mut(&key) {
            let decayed = Self::decayed_accrued(entry, current_epoch);
            entry.accrued_sparse_cost_us = decayed.saturating_add(read_cost_us);
            entry.sparse_reads = entry.sparse_reads.saturating_add(1);
            entry.last_epoch = current_epoch;
            if decoded_resident_bytes > 0 {
                entry.estimated_resident_bytes = decoded_resident_bytes;
            } else if entry.estimated_resident_bytes == 0 && resident_est > 0 {
                entry.estimated_resident_bytes = resident_est;
            }
        } else {
            guard.put(
                key,
                RerankPromotionEntry {
                    accrued_sparse_cost_us: read_cost_us,
                    sparse_reads: 1,
                    last_epoch: current_epoch,
                    last_full_attempt_epoch: None,
                    estimated_resident_bytes: resident_est,
                },
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn admit_full_load_cost(
        &self,
        key: &CheckpointPageKey,
        encoded_page_bytes: u64,
        decoded_resident_bytes: usize,
        anticipated_sparse_gets: u64,
        anticipated_sparse_bytes: u64,
        is_colocated: bool,
        current_epoch: u32,
        pool_limit: usize,
        pool_used: usize,
        rerank_resident_bytes: usize,
        rerank_floor: usize,
        rerank_cache_budget: usize,
        per_tenant_budget: Option<usize>,
    ) -> RerankAdmissionDecision {
        if let Some(cap) = per_tenant_budget
            && (cap == 0 || (decoded_resident_bytes > 0 && decoded_resident_bytes > cap))
        {
            return RerankAdmissionDecision::DeferredNotHotEnough;
        }
        if decoded_resident_bytes > 0 {
            if pool_limit > 0 && decoded_resident_bytes > pool_limit {
                return RerankAdmissionDecision::DeferredNotHotEnough;
            }
            if rerank_cache_budget > 0 && decoded_resident_bytes > rerank_cache_budget {
                return RerankAdmissionDecision::DeferredNotHotEnough;
            }
        }

        let full_load_cost_us = if is_colocated {
            (encoded_page_bytes / 128).max(200)
        } else {
            4_000u64.saturating_add(encoded_page_bytes / 256)
        };
        let pressure_threshold = pool_limit.saturating_sub(pool_limit / 4);
        let is_pressured = pool_limit > 0 && pool_used >= pressure_threshold;
        let displacement_cost_us = if !is_pressured || rerank_resident_bytes < rerank_floor {
            0
        } else {
            full_load_cost_us / 4
        };
        let hysteresis_margin_us = full_load_cost_us / 4;
        let base_required_us = full_load_cost_us.saturating_add(hysteresis_margin_us);
        let required_benefit_us = base_required_us.saturating_add(displacement_cost_us);
        let anticipated_sparse_cost_us =
            if anticipated_sparse_gets == 0 && anticipated_sparse_bytes == 0 {
                0
            } else {
                Self::sparse_read_cost_us(anticipated_sparse_gets, anticipated_sparse_bytes)
            };

        let allow_first_hit_promotion = is_colocated
            || (encoded_page_bytes > 0
                && anticipated_sparse_bytes.saturating_mul(2) > encoded_page_bytes);
        let mut guard = self.entries.lock();
        if let Some(entry) = guard.get_mut(key) {
            let decayed = Self::decayed_accrued(entry, current_epoch);
            let total_benefit_us = decayed.saturating_add(anticipated_sparse_cost_us);
            if let Some(attempt_epoch) = entry.last_full_attempt_epoch
                && current_epoch.saturating_sub(attempt_epoch) < 1
                && (entry.sparse_reads < 4
                    || total_benefit_us < required_benefit_us.saturating_mul(2))
            {
                return RerankAdmissionDecision::DeferredNotHotEnough;
            }
            if displacement_cost_us > 0
                && !allow_first_hit_promotion
                && anticipated_sparse_gets < 2
                && entry.sparse_reads < 2
            {
                return RerankAdmissionDecision::DeferredNotHotEnough;
            }
            if total_benefit_us >= required_benefit_us {
                entry.accrued_sparse_cost_us = 0;
                entry.sparse_reads = 0;
                entry.last_epoch = current_epoch;
                entry.last_full_attempt_epoch = Some(current_epoch);
                if decoded_resident_bytes > 0 {
                    entry.estimated_resident_bytes = decoded_resident_bytes;
                }
                RerankAdmissionDecision::Admitted
            } else if displacement_cost_us > 0 && total_benefit_us >= base_required_us {
                RerankAdmissionDecision::RejectedByPoolPressure
            } else {
                RerankAdmissionDecision::DeferredNotHotEnough
            }
        } else if allow_first_hit_promotion {
            if anticipated_sparse_cost_us >= required_benefit_us {
                guard.put(
                    key.clone(),
                    RerankPromotionEntry {
                        accrued_sparse_cost_us: 0,
                        sparse_reads: 0,
                        last_epoch: current_epoch,
                        last_full_attempt_epoch: Some(current_epoch),
                        estimated_resident_bytes: decoded_resident_bytes,
                    },
                );
                RerankAdmissionDecision::Admitted
            } else if displacement_cost_us > 0 && anticipated_sparse_cost_us >= base_required_us {
                RerankAdmissionDecision::RejectedByPoolPressure
            } else {
                RerankAdmissionDecision::DeferredNotHotEnough
            }
        } else {
            RerankAdmissionDecision::DeferredNotHotEnough
        }
    }

    pub(super) fn evict_tenant(&self, tenant: &str) {
        let mut guard = self.entries.lock();
        let keys: Vec<CheckpointPageKey> = guard
            .iter()
            .filter(|&(k, _)| k.checkpoint.index.tenant == tenant)
            .map(|(k, _)| k.clone())
            .collect();
        for k in keys {
            guard.pop(&k);
        }
    }

    pub(super) fn evict_index(&self, id: &IndexId) {
        let mut guard = self.entries.lock();
        let keys: Vec<CheckpointPageKey> = guard
            .iter()
            .filter(|&(k, _)| &k.checkpoint.index == id)
            .map(|(k, _)| k.clone())
            .collect();
        for k in keys {
            guard.pop(&k);
        }
    }

    pub(super) fn evict_indexes(&self, ids: &std::collections::HashSet<&IndexId>) {
        if ids.is_empty() {
            return;
        }
        let mut guard = self.entries.lock();
        let keys: Vec<CheckpointPageKey> = guard
            .iter()
            .filter(|&(k, _)| ids.contains(&&k.checkpoint.index))
            .map(|(k, _)| k.clone())
            .collect();
        for k in keys {
            guard.pop(&k);
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn clear(&self) {
        self.entries.lock().clear();
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.entries.lock().len()
    }
}

/// Parsed columnar rerank directory header, sorted keys, and sequences cached per page SHA-256.
#[derive(Clone, Debug)]
pub struct CachedColumnarRerankIndex {
    pub header: s3v_format::ColumnarRerankHeader,
    pub keys: Vec<String>,
    pub sequences: Vec<u64>,
}

/// Bounded instance-owned LRU cache of parsed columnar rerank page directories keyed by SHA-256.
struct ColumnarRerankIndexCacheInner {
    entries: lru::LruCache<String, (Arc<CachedColumnarRerankIndex>, usize)>,
    bytes: usize,
    bytes_atomic: Arc<std::sync::atomic::AtomicUsize>,
    byte_budget: usize,
    byte_pool: Option<Arc<super::read_cache::SharedSnapshotBytePool>>,
}

impl ColumnarRerankIndexCacheInner {
    fn remove_key(&mut self, key: &str) -> bool {
        let Some((_, charge)) = self.entries.pop(key) else {
            return false;
        };
        self.bytes -= charge;
        self.bytes_atomic
            .store(self.bytes, std::sync::atomic::Ordering::Release);
        if let Some(pool) = &self.byte_pool {
            pool.release(super::read_cache::PoolEvictionTier::Metadata, charge);
            pool.policy()
                .sub_resident_bytes(CacheClass::ColumnarIndexes, charge);
        }
        true
    }

    fn pop_lru_entry(&mut self) -> Option<(usize, Arc<CachedColumnarRerankIndex>)> {
        let (sha256, (entry, charge)) = self.entries.pop_lru()?;
        self.bytes -= charge;
        self.bytes_atomic
            .store(self.bytes, std::sync::atomic::Ordering::Release);
        if let Some(pool) = &self.byte_pool {
            pool.release(super::read_cache::PoolEvictionTier::Metadata, charge);
            pool.policy()
                .sub_resident_bytes(CacheClass::ColumnarIndexes, charge);
            pool.policy().record_eviction(
                CacheClass::ColumnarIndexes,
                cache_key_hash(&sha256),
                tenant_fingerprint(&entry.header.index.tenant),
                charge,
            );
        }
        Some((charge, entry))
    }

    fn pop_lru_one(&mut self) -> usize {
        self.pop_lru_entry().map_or(0, |(charge, _)| charge)
    }
}

/// Fixed hydration stage labels exported on `s3search_hydration_failures_total{stage,reason}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum HydrationStage {
    Checkpoint = 0,
    Manifest = 1,
    PackedPage = 2,
    CentroidDir = 3,
    CentroidPage = 4,
    CompactCandidate = 5,
    CompactRerank = 6,
    HierarchicalL1 = 7,
    PostingFilter = 8,
    DeltaOverlay = 9,
}

impl HydrationStage {
    pub const COUNT: usize = 10;
    pub const ALL: [Self; Self::COUNT] = [
        Self::Checkpoint,
        Self::Manifest,
        Self::PackedPage,
        Self::CentroidDir,
        Self::CentroidPage,
        Self::CompactCandidate,
        Self::CompactRerank,
        Self::HierarchicalL1,
        Self::PostingFilter,
        Self::DeltaOverlay,
    ];

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Checkpoint => "checkpoint",
            Self::Manifest => "manifest",
            Self::PackedPage => "packed_page",
            Self::CentroidDir => "centroid_dir",
            Self::CentroidPage => "centroid_page",
            Self::CompactCandidate => "compact_candidate",
            Self::CompactRerank => "compact_rerank",
            Self::HierarchicalL1 => "hierarchical_l1",
            Self::PostingFilter => "posting_filter",
            Self::DeltaOverlay => "delta_overlay",
        }
    }
}

/// Fixed failure reason labels exported on `s3search_hydration_failures_total{stage,reason}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum HydrationFailureReason {
    Capacity = 0,
    Dependency = 1,
    S3Throttle = 2,
    BackendError = 3,
    WorkerError = 4,
    Corrupt = 5,
}

impl HydrationFailureReason {
    pub const COUNT: usize = 6;
    pub const ALL: [Self; Self::COUNT] = [
        Self::Capacity,
        Self::Dependency,
        Self::S3Throttle,
        Self::BackendError,
        Self::WorkerError,
        Self::Corrupt,
    ];

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Capacity => "capacity",
            Self::Dependency => "dependency",
            Self::S3Throttle => "s3_throttle",
            Self::BackendError => "backend_error",
            Self::WorkerError => "worker_error",
            Self::Corrupt => "corrupt",
        }
    }
}

/// Snapshot of hydration failure counts indexed by [`HydrationStage`] and [`HydrationFailureReason`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HydrationStageFailures {
    pub counts: [[u64; HydrationFailureReason::COUNT]; HydrationStage::COUNT],
}

impl HydrationStageFailures {
    #[inline]
    pub fn get(&self, stage: HydrationStage, reason: HydrationFailureReason) -> u64 {
        self.counts[stage as usize][reason as usize]
    }

    #[inline]
    pub fn reason_total(&self, reason: HydrationFailureReason) -> u64 {
        let r = reason as usize;
        self.counts
            .iter()
            .fold(0u64, |acc, row| acc.saturating_add(row[r]))
    }
}

#[derive(Default)]
pub(super) struct HydrationFailureCounters {
    counts: [[AtomicU64; HydrationFailureReason::COUNT]; HydrationStage::COUNT],
}

impl HydrationFailureCounters {
    #[inline]
    fn record(&self, stage: HydrationStage, reason: HydrationFailureReason) {
        self.counts[stage as usize][reason as usize].fetch_add(1, Relaxed);
    }

    fn snapshot(&self) -> HydrationStageFailures {
        let mut counts = [[0u64; HydrationFailureReason::COUNT]; HydrationStage::COUNT];
        for (s, row) in counts.iter_mut().enumerate() {
            for (r, cell) in row.iter_mut().enumerate() {
                *cell = self.counts[s][r].load(Acquire);
            }
        }
        HydrationStageFailures { counts }
    }
}

fn is_worker_failure_message(msg: &str) -> bool {
    msg.contains("worker")
        || matches!(
            msg,
            "centroid scoring failed"
                | "centroid overlay scoring failed"
                | "compact candidate scoring failed"
        )
}

fn is_status_boundary(ch: char) -> bool {
    !ch.is_ascii_alphanumeric() && ch != '-' && ch != '_' && ch != '/'
}

fn has_anchored_throttle_status(text: &str) -> bool {
    const CODES: [&str; 2] = ["429", "503"];
    const PREFIXES: [&str; 9] = [
        "status ",
        "status:",
        "status=",
        "status code ",
        "status code:",
        "http ",
        "http/1.1 ",
        "http/2 ",
        "transient ",
    ];
    const SUFFIXES: [&str; 6] = [
        " slowdown",
        " slow down",
        " service unavailable",
        " too many requests",
        " throttled",
        " throttling",
    ];
    for code in CODES {
        let mut offset = 0;
        while let Some(rel) = text[offset..].find(code) {
            let start = offset + rel;
            let end = start + code.len();
            offset = end;

            let right_ok = text[end..].chars().next().is_none_or(is_status_boundary);
            if !right_ok {
                continue;
            }
            let before = &text[..start];
            let trimmed_before = before.trim_end();
            let had_trailing_ws = before.len() > trimmed_before.len();
            let prefix_match = PREFIXES.iter().any(|prefix| {
                if prefix.ends_with(' ') && !had_trailing_ws {
                    return false;
                }
                let p = prefix.trim_end();
                trimmed_before.strip_suffix(p).is_some_and(|rest| {
                    rest.is_empty() || rest.chars().next_back().is_some_and(is_status_boundary)
                })
            });
            let left_ok = before.chars().next_back().is_none_or(is_status_boundary);
            let suffix_match = left_ok
                && SUFFIXES.iter().any(|s| {
                    text[end..].strip_prefix(s).is_some_and(|rest| {
                        rest.chars().next().is_none_or(is_throttle_token_boundary)
                    })
                });
            if prefix_match || suffix_match {
                return true;
            }
        }
    }
    false
}

fn is_throttle_token_boundary(ch: char) -> bool {
    !ch.is_ascii_alphanumeric() && ch != '-' && ch != '_' && ch != '/'
}

fn has_delimited_throttle_token(text: &str, token: &str) -> bool {
    let mut offset = 0;
    while let Some(rel) = text[offset..].find(token) {
        let start = offset + rel;
        let end = start + token.len();
        offset = end;
        let left_ok = text[..start]
            .chars()
            .next_back()
            .is_none_or(is_throttle_token_boundary);
        let right_ok = text[end..]
            .chars()
            .next()
            .is_none_or(is_throttle_token_boundary);
        if left_ok && right_ok {
            return true;
        }
    }
    false
}

fn is_throttle_error_message(raw: &str) -> bool {
    const TOKENS: [&str; 9] = [
        "slowdown",
        "slow down",
        "too many requests",
        "throttled",
        "throttling",
        "requestthrottled",
        "throttlingexception",
        "slowdownexception",
        "serviceunavailable",
    ];
    let text = raw.to_ascii_lowercase();
    TOKENS
        .iter()
        .any(|token| has_delimited_throttle_token(&text, token))
        || has_anchored_throttle_status(&text)
}

fn is_throttle_error_text(err: &(dyn std::error::Error + 'static)) -> bool {
    if let Some(obj_err) = err.downcast_ref::<object_store::Error>() {
        return match obj_err {
            object_store::Error::NotFound { .. }
            | object_store::Error::AlreadyExists { .. }
            | object_store::Error::Precondition { .. }
            | object_store::Error::NotModified { .. }
            | object_store::Error::NotImplemented { .. }
            | object_store::Error::NotSupported { .. }
            | object_store::Error::PermissionDenied { .. }
            | object_store::Error::Unauthenticated { .. }
            | object_store::Error::InvalidPath { .. } => false,
            object_store::Error::Generic { source, .. } => {
                is_throttle_error_message(&source.to_string())
            }
            _ => is_throttle_error_message(&obj_err.to_string()),
        };
    }
    is_throttle_error_message(&err.to_string())
}

/// Aggregate pool-accounted byte counters for one [`SnapshotCache`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SnapshotCacheStats {
    pub budget_bytes: usize,
    pub total_bytes: usize,
    pub live_bytes: usize,
    pub pinned_bytes: usize,
    pub key_bytes: usize,
    pub table_bytes: usize,
    pub scratch_retained_bytes: usize,
    pub hydration_capacity_failures: u64,
    pub hydration_dependency_failures: u64,
    pub hydration_s3_throttle_failures: u64,
    pub hydration_backend_failures: u64,
    pub hydration_worker_failures: u64,
    pub hydration_corrupt_failures: u64,
    pub hydration_flight_timeouts: u64,
    pub hydration_failures_by_stage: HydrationStageFailures,
    pub compact_candidates_bytes: usize,
    pub compact_rerank_bytes: usize,
    pub centroid_directories_bytes: usize,
    pub packed_manifests_bytes: usize,
    pub hierarchical_l1_bytes: usize,
    pub posting_filters_bytes: usize,
    pub filtered_pages_bytes: usize,
    pub columnar_rerank_bytes: usize,
    pub delta_overlays_bytes: usize,
    pub other_bytes: usize,
    pub policy_epoch: u64,
    pub policy_rerank_floor_bytes: usize,
    pub policy_candidates_ceiling_bytes: usize,
    pub policy_metadata_ceiling_bytes: usize,
    pub policy_rerank_target_bytes: usize,
    pub policy_candidates_target_bytes: usize,
    pub policy_cand_relief_hold_epochs: u64,
}

/// One resident cache entry sampled from a single reader's [`SnapshotCache`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ResidentCacheEntry {
    pub tier: &'static str,
    pub tenant: String,
    pub object_key: String,
    pub object_sha256: String,
    pub byte_interval: (u64, u64),
    pub representation: &'static str,
    pub bytes: usize,
}

/// Fleet-wide duplication breakdown for one cache tier or aggregate.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FleetTierDuplication {
    pub unique_resident_bytes: u64,
    pub summed_resident_bytes: u64,
    pub duplicate_fraction: f64,
    pub unique_entries: usize,
    pub total_entries: usize,
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct FleetDedupKey<'a> {
    tenant: &'a str,
    object_key: &'a str,
    object_sha256: &'a str,
    byte_interval: (u64, u64),
    representation: &'a str,
}

fn finalize_fleet_duplication(
    unique_resident_bytes: u64,
    summed_resident_bytes: u64,
    unique_entries: usize,
    total_entries: usize,
) -> FleetTierDuplication {
    let duplicate_fraction = if summed_resident_bytes == 0 {
        0.0
    } else {
        1.0 - (unique_resident_bytes as f64 / summed_resident_bytes as f64)
    };
    FleetTierDuplication {
        unique_resident_bytes,
        summed_resident_bytes,
        duplicate_fraction,
        unique_entries,
        total_entries,
    }
}

fn dedup_entries<'a>(
    entries: impl Iterator<Item = &'a ResidentCacheEntry>,
) -> FleetTierDuplication {
    let mut keys: BTreeMap<FleetDedupKey<'a>, (u64, u64, usize)> = BTreeMap::new();
    for entry in entries {
        let key = FleetDedupKey {
            tenant: entry.tenant.as_str(),
            object_key: entry.object_key.as_str(),
            object_sha256: entry.object_sha256.as_str(),
            byte_interval: entry.byte_interval,
            representation: entry.representation,
        };
        let bytes = entry.bytes as u64;
        keys.entry(key)
            .and_modify(|(max_bytes, sum_bytes, count)| {
                *max_bytes = (*max_bytes).max(bytes);
                *sum_bytes = sum_bytes.saturating_add(bytes);
                *count += 1;
            })
            .or_insert((bytes, bytes, 1));
    }
    let mut unique_bytes = 0u64;
    let mut summed_bytes = 0u64;
    let mut total_entries = 0usize;
    for (max_b, sum_b, count) in keys.values() {
        unique_bytes = unique_bytes.saturating_add(*max_b);
        summed_bytes = summed_bytes.saturating_add(*sum_b);
        total_entries += *count;
    }
    finalize_fleet_duplication(unique_bytes, summed_bytes, keys.len(), total_entries)
}

/// Compute per-tier fleet cache duplication from resident inventories of multiple readers.
pub fn compute_fleet_duplicate_stats(
    readers: &[Vec<ResidentCacheEntry>],
) -> BTreeMap<&'static str, FleetTierDuplication> {
    let mut by_tier: BTreeMap<&'static str, Vec<&ResidentCacheEntry>> = BTreeMap::new();
    for reader in readers {
        for entry in reader {
            by_tier.entry(entry.tier).or_default().push(entry);
        }
    }
    by_tier
        .into_iter()
        .map(|(tier, entries)| (tier, dedup_entries(entries.into_iter())))
        .collect()
}

/// Aggregate fleet-wide cache duplication across all resident cache tiers.
pub fn compute_fleet_duplicate_aggregate(
    readers: &[Vec<ResidentCacheEntry>],
) -> FleetTierDuplication {
    dedup_entries(readers.iter().flat_map(|reader| reader.iter()))
}

fn replay_wal_digest(wal: &[s3v_proto::WalRef]) -> String {
    let mut buf = Vec::new();
    let push_len_bytes = |dst: &mut Vec<u8>, bytes: &[u8]| {
        dst.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        dst.extend_from_slice(bytes);
    };
    buf.extend_from_slice(&(wal.len() as u64).to_le_bytes());
    for entry in wal {
        match entry.slot {
            Some(slot) => {
                buf.push(1);
                buf.extend_from_slice(&slot.to_le_bytes());
            }
            None => buf.push(0),
        }
        buf.extend_from_slice(&entry.token.first_sequence.to_le_bytes());
        buf.extend_from_slice(&entry.token.last_sequence.to_le_bytes());
        push_len_bytes(&mut buf, entry.object.key.as_bytes());
        push_len_bytes(&mut buf, entry.object.sha256.as_bytes());
        buf.extend_from_slice(&entry.object.bytes.to_le_bytes());
        push_len_bytes(&mut buf, entry.digest.as_bytes());
        push_len_bytes(&mut buf, entry.request_id.as_bytes());
    }
    s3v_format::layout::checksum(&buf)
}

fn push_object_entry(
    out: &mut Vec<ResidentCacheEntry>,
    tier: &'static str,
    tenant: &str,
    object: &ObjectRef,
    representation: &'static str,
    bytes: usize,
) {
    out.push(ResidentCacheEntry {
        tier,
        tenant: tenant.to_owned(),
        object_key: object.key.clone(),
        object_sha256: object.sha256.clone(),
        byte_interval: (0, object.bytes),
        representation,
        bytes,
    });
}

fn collect_checkpoint_tier<V>(
    out: &mut Vec<ResidentCacheEntry>,
    cache: &ReadCache<CheckpointKey, V>,
    tier: &'static str,
    representation: &'static str,
) {
    cache.for_each_resident(|key, bytes| {
        push_object_entry(
            out,
            tier,
            &key.index.tenant,
            &key.manifest.object,
            representation,
            bytes,
        );
    });
}

fn collect_checkpoint_page_tier<V>(
    out: &mut Vec<ResidentCacheEntry>,
    cache: &ReadCache<CheckpointPageKey, V>,
    tier: &'static str,
    representation: &'static str,
) {
    cache.for_each_resident(|key, bytes| {
        push_object_entry(
            out,
            tier,
            &key.checkpoint.index.tenant,
            &key.object,
            representation,
            bytes,
        );
    });
}

fn collect_wal_tier<V>(
    out: &mut Vec<ResidentCacheEntry>,
    cache: &ReadCache<WalKey, V>,
    tier: &'static str,
    representation: &'static str,
) {
    cache.for_each_resident(|key, bytes| {
        push_object_entry(
            out,
            tier,
            &key.index.tenant,
            &key.reference.object,
            representation,
            bytes,
        );
    });
}

/// Bounded instance-owned LRU cache of parsed columnar rerank page directories keyed by SHA-256.
pub struct ColumnarRerankIndexCache {
    inner: Arc<parking_lot::Mutex<ColumnarRerankIndexCacheInner>>,
}

fn columnar_rerank_index_charge(sha256: &str, entry: &CachedColumnarRerankIndex) -> usize {
    let key_bytes: usize = entry
        .keys
        .iter()
        .map(|k| k.capacity().saturating_add(size_of::<String>()))
        .sum();
    size_of::<CachedColumnarRerankIndex>()
        .saturating_add(sha256.len())
        .saturating_add(64)
        .saturating_add(key_bytes)
        .saturating_add(entry.sequences.capacity().saturating_mul(size_of::<u64>()))
        .saturating_add(entry.header.index.tenant.capacity())
        .saturating_add(entry.header.index.index.capacity())
}

impl ColumnarRerankIndexCache {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(parking_lot::Mutex::new(ColumnarRerankIndexCacheInner {
                entries: lru::LruCache::new(
                    NonZeroUsize::new(MAX_COLUMNAR_RERANK_INDEX_CACHE_ENTRIES)
                        .expect("non-zero columnar rerank index cache capacity"),
                ),
                bytes: 0,
                bytes_atomic: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                byte_budget: usize::MAX,
                byte_pool: None,
            })),
        }
    }

    pub(super) fn with_budget(
        byte_budget: usize,
        pool: &Arc<super::read_cache::SharedSnapshotBytePool>,
    ) -> Self {
        let entry_cap = if byte_budget == 0 {
            1
        } else {
            scaled_cache_entries(
                byte_budget,
                COMPACT_CACHE_BYTES_PER_ENTRY,
                64,
                MAX_COLUMNAR_RERANK_INDEX_CACHE_ENTRIES,
            )
        };
        let inner = Arc::new(parking_lot::Mutex::new(ColumnarRerankIndexCacheInner {
            entries: lru::LruCache::new(
                NonZeroUsize::new(entry_cap)
                    .expect("non-zero columnar rerank index cache capacity"),
            ),
            bytes: 0,
            bytes_atomic: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            byte_budget,
            byte_pool: Some(Arc::clone(pool)),
        }));
        let inner_w = Arc::downgrade(&inner);
        pool.register_trimmer(
            super::read_cache::PoolEvictionTier::Metadata,
            Box::new(move |target_bytes, hard_cap, deferred| {
                const MAX_COLUMNAR_POP_PER_TRIM: usize = 64;
                let Some(inner) = inner_w.upgrade() else {
                    return super::read_cache::TrimOutcome::Empty;
                };
                let Some(mut guard) = inner.try_lock() else {
                    return super::read_cache::TrimOutcome::Busy;
                };
                let mut freed = 0usize;
                let mut popped_entries = Vec::new();
                while popped_entries.len() < MAX_COLUMNAR_POP_PER_TRIM
                    && freed < target_bytes.max(1)
                {
                    if let Some(cap) = hard_cap
                        && let Some((_, (_, next_charge))) = guard.entries.peek_lru()
                        && freed.saturating_add(*next_charge) > cap
                    {
                        break;
                    }
                    let Some((entry_freed, entry)) = guard.pop_lru_entry() else {
                        break;
                    };
                    freed = freed.saturating_add(entry_freed);
                    popped_entries.push(entry);
                }
                drop(guard);
                if !popped_entries.is_empty() {
                    deferred.push(Box::new(popped_entries));
                }
                if freed > 0 {
                    super::read_cache::TrimOutcome::Freed(freed)
                } else {
                    super::read_cache::TrimOutcome::Empty
                }
            }),
        );
        Self { inner }
    }

    pub fn bytes(&self) -> usize {
        self.inner
            .lock()
            .bytes_atomic
            .load(std::sync::atomic::Ordering::Acquire)
    }

    pub(super) fn bytes_handle(&self) -> Arc<std::sync::atomic::AtomicUsize> {
        Arc::clone(&self.inner.lock().bytes_atomic)
    }

    pub fn get(&self, sha256: &str) -> Option<Arc<CachedColumnarRerankIndex>> {
        let (hit, pool) = {
            let mut guard = self.inner.lock();
            let hit = guard
                .entries
                .get(sha256)
                .map(|(entry, charge)| (Arc::clone(entry), *charge));
            (hit, guard.byte_pool.clone())
        };
        if let Some(pool) = &pool {
            let fp = cache_key_hash(sha256);
            let shard_hint = fp as usize;
            match &hit {
                Some((entry, charge)) => {
                    let _ = entry;
                    pool.policy()
                        .record_hit(CacheClass::ColumnarIndexes, shard_hint, *charge);
                }
                None => {
                    pool.policy()
                        .record_miss(CacheClass::ColumnarIndexes, shard_hint, fp, 0);
                }
            }
        }
        hit.map(|(entry, _)| entry)
    }

    pub fn put(&self, sha256: String, entry: Arc<CachedColumnarRerankIndex>) {
        let charge = columnar_rerank_index_charge(&sha256, &entry);
        let tenant_fp = tenant_fingerprint(&entry.header.index.tenant);
        let fp = cache_key_hash(&sha256);
        let pool = {
            let mut guard = self.inner.lock();
            if guard.byte_budget == 0 || charge > guard.byte_budget {
                let p = guard.byte_pool.clone();
                drop(guard);
                if let Some(pool) = &p {
                    pool.policy().record_rejection(
                        CacheClass::ColumnarIndexes,
                        fp as usize,
                        fp,
                        tenant_fp,
                        charge,
                    );
                }
                return;
            }
            if guard.entries.get(&sha256).is_some() {
                return;
            }
            guard.byte_pool.clone()
        };
        if let Some(pool) = &pool {
            if charge > pool.limit() {
                pool.policy().record_rejection(
                    CacheClass::ColumnarIndexes,
                    fp as usize,
                    fp,
                    tenant_fp,
                    charge,
                );
                return;
            }
            if !pool.has_room(charge) {
                pool.evict_to_make_room(charge, super::read_cache::PoolEvictionTier::Metadata);
            }
        }
        let mut guard = self.inner.lock();
        if guard.entries.get(&sha256).is_some() {
            return;
        }
        while guard.entries.len() >= MAX_COLUMNAR_RERANK_INDEX_CACHE_ENTRIES
            || guard.bytes.saturating_add(charge) > guard.byte_budget
        {
            if guard.pop_lru_one() == 0 {
                return;
            }
        }
        if let Some(pool) = &pool
            && !pool.try_reserve(super::read_cache::PoolEvictionTier::Metadata, charge)
        {
            drop(guard);
            if !pool.evict_to_make_room(charge, super::read_cache::PoolEvictionTier::Metadata) {
                pool.policy().record_rejection(
                    CacheClass::ColumnarIndexes,
                    fp as usize,
                    fp,
                    tenant_fp,
                    charge,
                );
                return;
            }
            guard = self.inner.lock();
            if guard.entries.get(&sha256).is_some() {
                return;
            }
            while guard.entries.len() >= MAX_COLUMNAR_RERANK_INDEX_CACHE_ENTRIES
                || guard.bytes.saturating_add(charge) > guard.byte_budget
            {
                if guard.pop_lru_one() == 0 {
                    return;
                }
            }
            if !pool.try_reserve(super::read_cache::PoolEvictionTier::Metadata, charge) {
                drop(guard);
                pool.policy().record_rejection(
                    CacheClass::ColumnarIndexes,
                    fp as usize,
                    fp,
                    tenant_fp,
                    charge,
                );
                return;
            }
        }
        guard.bytes = guard.bytes.saturating_add(charge);
        let evicted = guard.entries.push(sha256, (entry, charge));
        if let Some((_, (_, old_charge))) = evicted {
            guard.bytes -= old_charge;
            if let Some(pool) = &guard.byte_pool {
                pool.release(super::read_cache::PoolEvictionTier::Metadata, old_charge);
                pool.policy()
                    .sub_resident_bytes(CacheClass::ColumnarIndexes, old_charge);
            }
        }
        if let Some(pool) = &guard.byte_pool {
            pool.policy()
                .add_resident_bytes(CacheClass::ColumnarIndexes, charge);
        }
        guard
            .bytes_atomic
            .store(guard.bytes, std::sync::atomic::Ordering::Release);
    }

    pub fn clear(&self) {
        let mut guard = self.inner.lock();
        let freed = guard.bytes;
        guard.entries.clear();
        guard.bytes = 0;
        guard
            .bytes_atomic
            .store(0, std::sync::atomic::Ordering::Release);
        if freed > 0
            && let Some(pool) = &guard.byte_pool
        {
            pool.release(super::read_cache::PoolEvictionTier::Metadata, freed);
            pool.policy()
                .sub_resident_bytes(CacheClass::ColumnarIndexes, freed);
        }
    }

    pub fn evict_tenant(&self, tenant: &str) -> usize {
        self.evict_matching(|entry| entry.header.index.tenant == tenant)
    }

    pub fn evict_index(&self, id: &IndexId) -> usize {
        self.evict_matching(|entry| &entry.header.index == id)
    }

    pub fn evict_indexes(&self, ids: &std::collections::HashSet<&IndexId>) -> usize {
        if ids.is_empty() {
            return 0;
        }
        self.evict_matching(|entry| ids.contains(&&entry.header.index))
    }

    fn evict_matching(&self, mut pred: impl FnMut(&CachedColumnarRerankIndex) -> bool) -> usize {
        let mut guard = self.inner.lock();
        let keys: Vec<String> = guard
            .entries
            .iter()
            .filter(|(_, (entry, _))| pred(entry))
            .map(|(k, _)| k.clone())
            .collect();
        let mut evicted = 0;
        for k in keys {
            if guard.remove_key(&k) {
                evicted += 1;
            }
        }
        evicted
    }

    pub(super) fn for_each_resident<F: FnMut(&str, &CachedColumnarRerankIndex, usize)>(
        &self,
        mut f: F,
    ) {
        let guard = self.inner.lock();
        for (sha256, (entry, charge)) in guard.entries.iter() {
            f(sha256.as_str(), entry.as_ref(), *charge);
        }
    }
}

impl Default for ColumnarRerankIndexCache {
    fn default() -> Self {
        Self::new()
    }
}

fn scaled_cache_entries(
    sub_budget: usize,
    bytes_per_entry: usize,
    min_entries: usize,
    max_entries: usize,
) -> usize {
    (sub_budget / bytes_per_entry.max(1)).clamp(min_entries, max_entries)
}

fn centroid_directory_charge(key: &CheckpointKey, directory: &ProtectedView) -> usize {
    directory
        .resident_bytes_estimate()
        .max(1024 + 2 * key.manifest.object.bytes as usize + directory.external_centroid_bytes())
}

const MAX_SHARD_SUMMARY_DEDUP_PAGE_FILTERS: usize = 512;

fn compact_dedup_page_filters(filters: &mut Vec<s3v_format::checkpoint::PageFilter>) {
    filters.sort_unstable_by_key(s3v_format::checkpoint::PageFilter::summary_words);
    filters.dedup_by_key(|filter| filter.summary_words());
}

fn build_dedup_page_filters(
    view: &dyn ProtectedCheckpointView,
    packed: bool,
    has_delta_overlay: bool,
    page_count: usize,
    has_aggregate: bool,
) -> Option<Box<[s3v_format::checkpoint::PageFilter]>> {
    if !packed || has_delta_overlay || page_count <= 1 {
        return None;
    }
    let mut unique: Vec<s3v_format::checkpoint::PageFilter> = Vec::new();
    for ordinal in 0..page_count {
        unique.push(view.page_filter_bits(ordinal)?.clone());
        if unique.len() >= 2 * MAX_SHARD_SUMMARY_DEDUP_PAGE_FILTERS {
            compact_dedup_page_filters(&mut unique);
            if unique.len() > MAX_SHARD_SUMMARY_DEDUP_PAGE_FILTERS {
                return None;
            }
        }
    }
    compact_dedup_page_filters(&mut unique);
    if unique.len() > MAX_SHARD_SUMMARY_DEDUP_PAGE_FILTERS {
        return None;
    }
    if unique.len() <= 1 && has_aggregate {
        return None;
    }
    Some(unique.into_boxed_slice())
}

/// Compact shard-level filter summary retained after a full `centroid_directory`
/// is evicted, allowing zero-I/O negative pruning across wide shard sets.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct CachedShardFilterSummary {
    packed: bool,
    has_delta_overlay: bool,
    has_packed_totals: bool,
    empty_pages: bool,
    aggregate_page_filter: Option<s3v_format::checkpoint::PageFilter>,
    dedup_page_filters: Option<Box<[s3v_format::checkpoint::PageFilter]>>,
    merged_hints: Option<s3v_index::centroid_blocks::ClusterFilterHints>,
    l0_sidecar_seeded: bool,
}

impl CachedShardFilterSummary {
    pub(super) fn from_view(view: &dyn ProtectedCheckpointView) -> Self {
        let packed = view.packed();
        let has_delta_overlay = view.has_delta_overlay();
        let page_count = view.page_count();
        let aggregate_page_filter = view.aggregate_page_filter().cloned();
        let dedup_page_filters = build_dedup_page_filters(
            view,
            packed,
            has_delta_overlay,
            page_count,
            aggregate_page_filter.is_some(),
        );
        let merged_hints =
            if packed && view.hierarchical_l0_count() == 0 && !view.has_hierarchical_l0_centers() {
                view.posting_metadata()
                    .filter(|clusters| !clusters.is_empty())
                    .and_then(s3v_index::centroid_blocks::ClusterFilterHints::merge_from_clusters)
            } else {
                None
            };
        Self {
            packed,
            has_delta_overlay,
            has_packed_totals: view.packed_totals().is_some(),
            empty_pages: page_count == 0,
            aggregate_page_filter,
            dedup_page_filters,
            merged_hints,
            l0_sidecar_seeded: false,
        }
    }

    pub(super) fn with_merged_hints(
        mut self,
        merged_hints: s3v_index::centroid_blocks::ClusterFilterHints,
    ) -> Self {
        self.merged_hints = Some(merged_hints);
        self
    }

    pub(super) fn with_l0_sidecar_seeded(mut self, seeded: bool) -> Self {
        self.l0_sidecar_seeded = seeded;
        self
    }

    pub(super) fn definitely_empty(
        &self,
        compiled: &s3v_format::checkpoint::CompiledPageFilter,
        filter: &s3v_filter::Filter,
    ) -> bool {
        if !self.packed || self.has_delta_overlay {
            return false;
        }
        if compiled.is_never() {
            return self.has_packed_totals || self.empty_pages;
        }
        if !compiled.is_always_true()
            && self
                .aggregate_page_filter
                .as_ref()
                .is_some_and(|agg| !compiled.may_match(agg))
        {
            return true;
        }
        if self
            .merged_hints
            .as_ref()
            .is_some_and(|hints| !hints.may_match_filter(filter))
        {
            return true;
        }
        if !compiled.is_always_true()
            && self
                .dedup_page_filters
                .as_ref()
                .is_some_and(|filters| filters.iter().all(|bits| !compiled.may_match(bits)))
        {
            return true;
        }
        if !compiled.is_always_true() && self.aggregate_page_filter.is_none() {
            return self.empty_pages;
        }
        false
    }

    pub(super) fn definitely_empty_by_hints(&self, filter: &s3v_filter::Filter) -> bool {
        self.packed
            && !self.has_delta_overlay
            && self
                .merged_hints
                .as_ref()
                .is_some_and(|hints| !hints.may_match_filter(filter))
    }

    pub(super) fn base_hints_definitely_empty(&self, filter: &s3v_filter::Filter) -> bool {
        self.packed
            && self
                .merged_hints
                .as_ref()
                .is_some_and(|hints| !hints.may_match_filter(filter))
    }

    pub(super) fn charge(&self) -> usize {
        let dedup_bytes = self.dedup_page_filters.as_ref().map_or(0, |filters| {
            filters
                .len()
                .saturating_mul(size_of::<s3v_format::checkpoint::PageFilter>())
        });
        let hints_bytes = self.merged_hints.as_ref().map_or(
            0,
            s3v_index::centroid_blocks::ClusterFilterHints::heap_bytes,
        );
        size_of::<Self>()
            .saturating_add(dedup_bytes)
            .saturating_add(hints_bytes)
            .max(64)
    }
}

/// Compact per-`L0` filter summary retained independently of full `HierarchicalL1Partition`
/// entries so proven-empty `L0` partitions are pruned before `L1` loads.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct CachedL0FilterSummary {
    empty: bool,
    l1_attempted: bool,
    terms_filter: Option<s3v_format::checkpoint::PageFilter>,
    merged_hints: Option<s3v_index::centroid_blocks::ClusterFilterHints>,
}

impl CachedL0FilterSummary {
    pub(super) fn from_partition(partition: &HierarchicalL1Partition) -> Self {
        if partition.clusters.is_empty() {
            return Self {
                empty: true,
                l1_attempted: true,
                terms_filter: Some(s3v_format::checkpoint::PageFilter::default()),
                merged_hints: Some(s3v_index::centroid_blocks::ClusterFilterHints::default()),
            };
        }
        let terms_filter = partition
            .clusters
            .iter()
            .all(|cluster| cluster.filter_terms.is_some())
            .then(|| {
                let mut filter_bits = s3v_format::checkpoint::PageFilter::default();
                for cluster in &partition.clusters {
                    if let Some(terms) = cluster.filter_terms.as_ref() {
                        for &term in terms {
                            filter_bits.insert_term(term);
                        }
                    }
                }
                filter_bits
            });
        let merged_hints = s3v_index::centroid_blocks::ClusterFilterHints::merge_from_clusters(
            &partition.clusters,
        );
        let empty = merged_hints.as_ref().is_some_and(|h| h.row_count == 0);
        Self {
            empty,
            l1_attempted: true,
            terms_filter,
            merged_hints,
        }
    }

    pub(super) fn from_hints(
        hints: s3v_index::centroid_blocks::ClusterFilterHints,
    ) -> Option<Self> {
        // Active L0 partitions are non-empty; refuse malformed zero-row or invalid hints
        // so callers never turn them into an unconditional empty-partition proof.
        if hints.row_count == 0 || !hints.is_valid() {
            return None;
        }
        Some(Self {
            empty: false,
            l1_attempted: false,
            terms_filter: None,
            merged_hints: Some(hints),
        })
    }

    pub(super) fn definitely_empty(
        &self,
        compiled: &s3v_format::checkpoint::CompiledPageFilter,
        filter: &s3v_filter::Filter,
    ) -> bool {
        if self.empty || compiled.is_never() {
            return true;
        }
        if !compiled.is_always_true()
            && self
                .terms_filter
                .as_ref()
                .is_some_and(|terms| !compiled.may_match(terms))
        {
            return true;
        }
        self.merged_hints
            .as_ref()
            .is_some_and(|hints| !hints.may_match_filter(filter))
    }

    pub(super) fn charge(&self) -> usize {
        size_of::<Self>()
            .saturating_add(self.merged_hints.as_ref().map_or(
                0,
                s3v_index::centroid_blocks::ClusterFilterHints::heap_bytes,
            ))
            .max(64)
    }

    #[cfg(test)]
    pub(super) fn has_terms_filter(&self) -> bool {
        self.terms_filter.is_some()
    }

    #[cfg(test)]
    pub(super) fn has_merged_hints(&self) -> bool {
        self.merged_hints.is_some()
    }

    #[cfg(test)]
    pub(super) fn l1_attempted(&self) -> bool {
        self.l1_attempted
    }
}

/// Retains live-allocation accounting or the originating canonical flight while a
/// filtered manifest probe is in flight or upgrading to a centroid directory.
pub(super) enum FilteredProbeGuard {
    Flight(#[allow(dead_code)] super::flights::FlightLease<CanonicalManifestFlightResult>),
    Manifest(#[allow(dead_code)] TrackedArc<Option<ProtectedView>>),
}

/// Controls whether a loaded hierarchical L1 partition is admitted into RAM cache.
#[derive(Clone, Copy)]
pub(super) enum L1PartitionCachePolicy<'a> {
    Always,
    IfMatchesFilter(&'a s3v_filter::Filter),
    SummaryOnly,
}

#[derive(Clone)]
pub(super) struct L1LoadFlightResult {
    pub(super) partition: TrackedArc<HierarchicalL1Partition>,
    pub(super) gen_before: u64,
    pub(super) admission:
        Arc<parking_lot::Mutex<Option<Option<TrackedArc<HierarchicalL1Partition>>>>>,
}

/// View returned by [`SnapshotCache::open_canonical_view_for_filtered_probe`].
pub(super) enum FilteredProbeView {
    Full(TrackedArc<ProtectedView>),
    ManifestOnly(ProtectedView, u64, Option<FilteredProbeGuard>),
}

/// Shared result of opening a canonical manifest checkpoint across planning,
/// filtered probe, directory hydration, and packed-manifest callers.
#[derive(Clone)]
pub(super) struct CanonicalManifestFlightResult {
    pub(super) view: ProtectedView,
    pub(super) gen_before: u64,
    packed_publish: Arc<std::sync::OnceLock<TrackedArc<Option<ProtectedView>>>>,
    #[allow(dead_code)]
    tracked_directory: Option<TrackedArc<ProtectedView>>,
}

impl CanonicalManifestFlightResult {
    pub(super) fn fresh(view: ProtectedView, gen_before: u64) -> Self {
        Self {
            view,
            gen_before,
            packed_publish: Arc::new(std::sync::OnceLock::new()),
            tracked_directory: None,
        }
    }

    fn prepublished(
        view: ProtectedView,
        gen_before: u64,
        cached: TrackedArc<Option<ProtectedView>>,
        tracked_directory: Option<TrackedArc<ProtectedView>>,
    ) -> Self {
        let cell = std::sync::OnceLock::new();
        let _ = cell.set(cached);
        Self {
            view,
            gen_before,
            packed_publish: Arc::new(cell),
            tracked_directory,
        }
    }
}

enum FallbackManifestSource<'a> {
    Manifest(&'a TrackedArc<Option<ProtectedView>>),
    Flight(&'a CanonicalManifestFlightResult),
}

impl<'a> FallbackManifestSource<'a> {
    fn get(&self) -> Option<&'a TrackedArc<Option<ProtectedView>>> {
        match self {
            Self::Manifest(manifest) => Some(manifest),
            Self::Flight(flight) => flight.packed_publish.get(),
        }
    }
}

/// Project a cached [`ProtectedView`] into an optional packed-manifest handle while
/// retaining the source `LiveAllocationGuard` whenever the packed view is returned.
fn packed_manifest_from_directory(
    directory: &TrackedArc<ProtectedView>,
) -> TrackedArc<Option<ProtectedView>> {
    if directory.packed() {
        directory.map_sharing_guard(|view| Some(view.clone()))
    } else {
        TrackedArc::untracked(None)
    }
}

/// Two-level revision token tracking shard filter summary hint upgrades for a
/// logical index's shard slice without global cross-tenant invalidation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShardHintUpgradeToken {
    pub tenant_rev: u64,
    pub shard_rev: u64,
    pub overflow_rev: u64,
}

const HINT_UPGRADE_TENANT_STRIPES: usize = 256;
const HINT_UPGRADE_PER_SHARD_CAP: usize = 16_384;

#[inline]
fn hint_upgrade_tenant_stripe(tenant: &str) -> usize {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in tenant.as_bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    (hash as usize) & (HINT_UPGRADE_TENANT_STRIPES - 1)
}

/// Bounded tracker for same-cut shard filter hint upgrades.
///
/// Updates commit `per_shard` and `overflow_rev` under the write lock before
/// releasing `tenant_stripes`, so callers that read `overflow_rev` /
/// `tenant_stripes` (Acquire) before `per_shard` and before reading
/// `shard_filter_summaries` never miss a committed hint upgrade or let an
/// eviction numerically cancel a legitimate revision increment.
pub(super) struct ShardHintUpgradeTracker {
    tenant_stripes: Box<[std::sync::atomic::AtomicU64; HINT_UPGRADE_TENANT_STRIPES]>,
    per_shard: parking_lot::RwLock<lru::LruCache<IndexId, u64>>,
    overflow_rev: std::sync::atomic::AtomicU64,
}

impl ShardHintUpgradeTracker {
    pub(super) fn new() -> Self {
        Self::with_capacity_inner(HINT_UPGRADE_PER_SHARD_CAP)
    }

    #[cfg(test)]
    pub(super) fn with_capacity(cap: usize) -> Self {
        Self::with_capacity_inner(cap)
    }

    fn with_capacity_inner(cap: usize) -> Self {
        let stripes: Vec<std::sync::atomic::AtomicU64> = (0..HINT_UPGRADE_TENANT_STRIPES)
            .map(|_| std::sync::atomic::AtomicU64::new(0))
            .collect();
        let tenant_stripes = stripes
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!("fixed tenant stripe count"));
        Self {
            tenant_stripes,
            per_shard: parking_lot::RwLock::new(lru::LruCache::new(
                std::num::NonZeroUsize::new(cap).expect("non-zero cap"),
            )),
            overflow_rev: std::sync::atomic::AtomicU64::new(0),
        }
    }

    pub(super) fn record_upgrade(&self, id: &IndexId) {
        {
            let mut map = self.per_shard.write();
            let next = map.get(id).copied().unwrap_or(0).wrapping_add(1);
            if let Some((evicted_key, _)) = map.push(id.clone(), next)
                && evicted_key != *id
            {
                self.overflow_rev.fetch_add(1, Release);
            }
        }
        self.tenant_stripes[hint_upgrade_tenant_stripe(&id.tenant)].fetch_add(1, Release);
    }

    #[inline]
    fn tenant_revision(&self, tenant: &str) -> u64 {
        self.tenant_stripes[hint_upgrade_tenant_stripe(tenant)].load(Acquire)
    }

    fn shard_and_overflow_revision(&self, shards: &[IndexId]) -> (u64, u64) {
        let map = self.per_shard.read();
        let overflow_rev = self.overflow_rev.load(Acquire);
        let mut sum = 0u64;
        for shard in shards {
            if let Some(&rev) = map.peek(shard) {
                sum = sum.wrapping_add(rev);
            }
        }
        (sum, overflow_rev)
    }

    pub(super) fn token_for_shards(
        &self,
        tenant: &str,
        shards: &[IndexId],
    ) -> ShardHintUpgradeToken {
        let tenant_rev = self.tenant_revision(tenant);
        let (shard_rev, overflow_rev) = self.shard_and_overflow_revision(shards);
        ShardHintUpgradeToken {
            tenant_rev,
            shard_rev,
            overflow_rev,
        }
    }

    pub(super) fn has_upgrade_since(
        &self,
        tenant: &str,
        shards: &[IndexId],
        last: ShardHintUpgradeToken,
    ) -> bool {
        if self.overflow_rev.load(Acquire) != last.overflow_rev {
            return true;
        }
        if self.tenant_revision(tenant) == last.tenant_rev {
            return false;
        }
        let (cur_shard, cur_overflow) = self.shard_and_overflow_revision(shards);
        cur_overflow != last.overflow_rev || cur_shard != last.shard_rev
    }
}

pub(super) fn remember_shard_filter_summary_if(
    summaries: &ReadCache<CheckpointKey, CachedShardFilterSummary>,
    hint_upgrades: &ShardHintUpgradeTracker,
    key: &CheckpointKey,
    view: &dyn ProtectedCheckpointView,
    should_commit: &impl Fn() -> bool,
) {
    if summaries.budget == 0 {
        return;
    }
    if let Some(existing) = summaries.peek_ref(key) {
        if existing.merged_hints.is_some()
            || view.hierarchical_l0_count() > 0
            || view.has_hierarchical_l0_centers()
            || view.posting_metadata().is_none()
        {
            return;
        }
        let summary = CachedShardFilterSummary::from_view(view)
            .with_l0_sidecar_seeded(existing.l0_sidecar_seeded);
        if summary.merged_hints.is_none() {
            return;
        }
        let charge = summary.charge();
        let committed = summaries.upsert_if(
            key.clone(),
            summary,
            charge,
            |cur| cur.merged_hints.is_none(),
            should_commit,
        );
        if committed {
            hint_upgrades.record_upgrade(&key.index);
        }
        return;
    }
    let summary = CachedShardFilterSummary::from_view(view);
    let charge = summary.charge();
    if summary.merged_hints.is_some() {
        // Use conditional upsert even when absent so a concurrent Bloom-only
        // insertion cannot cause hints to be silently discarded or spuriously
        // advance the upgrade revision.
        let committed = summaries.upsert_if(
            key.clone(),
            summary,
            charge,
            |cur| cur.merged_hints.is_none(),
            should_commit,
        );
        if committed {
            hint_upgrades.record_upgrade(&key.index);
        }
    } else {
        let _ = summaries.try_remember_if(key.clone(), summary, charge, should_commit);
    }
}

/// Outcome reported by [`SnapshotPrewarmer::prewarm_centroid_directory_if`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CentroidPrewarmOutcome {
    /// Loaded and retained the centroid directory in RAM cache.
    Warmed,
    /// The centroid directory was already resident in RAM cache.
    AlreadyResident,
    /// Skipped or rejected (budget limit, cache disabled, or invalidated before commit).
    NotRetained,
}

/// Non-blocking handle for prewarming a snapshot's centroid directory after commit.
#[derive(Clone)]
pub struct SnapshotPrewarmer {
    factory: Arc<dyn ProtectedCheckpointFactory>,
    centroid_directories: ReadCache<CheckpointKey, ProtectedView>,
    shard_filter_summaries: ReadCache<CheckpointKey, CachedShardFilterSummary>,
    shard_hint_upgrades: Arc<ShardHintUpgradeTracker>,
    packed_manifests: ReadCache<CheckpointKey, Option<ProtectedView>>,
    packed_record_manifests: ReadCache<CheckpointKey, Option<ProtectedView>>,
    packed_manifest_publish_lock: Arc<parking_lot::Mutex<()>>,
    share_checkpoint_loads: bool,
}

impl SnapshotPrewarmer {
    /// Load and cache `key`'s centroid directory if it is not already cached and
    /// `should_commit()` still holds atomically with insertion.
    pub async fn prewarm_centroid_directory_if(
        &self,
        store: SnapshotReadRef<'_>,
        key: &CheckpointKey,
        should_commit: impl Fn() -> bool,
    ) -> Result<CentroidPrewarmOutcome> {
        if self.centroid_directories.budget == 0 || !should_commit() {
            return Ok(CentroidPrewarmOutcome::NotRetained);
        }
        if let Some(directory) = self.centroid_directories.get(key) {
            if !should_commit() {
                return Ok(CentroidPrewarmOutcome::NotRetained);
            }
            remember_shard_filter_summary_if(
                &self.shard_filter_summaries,
                &self.shard_hint_upgrades,
                key,
                directory.as_ref().as_ref(),
                &should_commit,
            );
            return Ok(CentroidPrewarmOutcome::AlreadyResident);
        }
        let directory = self
            .factory
            .open_view(store, &key.index, &key.schema, &key.manifest)
            .await?;
        let is_packed = directory.packed();
        let charge = centroid_directory_charge(key, &directory);
        let summary_view = Arc::clone(&directory);
        let retained = {
            let _pub_guard = self.packed_manifest_publish_lock.lock();
            let retained = self.centroid_directories.try_remember_if(
                key.clone(),
                directory,
                charge,
                &should_commit,
            );
            if retained && is_packed && self.share_checkpoint_loads {
                let _ = self
                    .packed_manifests
                    .invalidate_key_if(key, || self.centroid_directories.peek_ref(key).is_some());
                let _ = self
                    .packed_record_manifests
                    .invalidate_key_if(key, || self.centroid_directories.peek_ref(key).is_some());
            }
            retained
        };
        Ok(if retained {
            remember_shard_filter_summary_if(
                &self.shard_filter_summaries,
                &self.shard_hint_upgrades,
                key,
                summary_view.as_ref(),
                &should_commit,
            );
            CentroidPrewarmOutcome::Warmed
        } else {
            CentroidPrewarmOutcome::NotRetained
        })
    }
}

impl SnapshotCache {
    /// Report packed manifest and WAL residency without warming the cache.
    pub fn packed_residency(&self, index: &IndexId, snapshot: &Snapshot) -> (bool, Vec<bool>) {
        let checkpoint = snapshot.manifest.as_ref().is_some_and(|manifest| {
            let key = CheckpointKeyRef {
                index,
                schema: &snapshot.schema,
                manifest,
            };
            (self.share_checkpoint_loads
                && self
                    .centroid_directories
                    .peek_with_ref(&key, |dir| dir.packed())
                    .unwrap_or(false))
                || self
                    .packed_manifests
                    .peek_with_ref(&key, |manifest| manifest.is_some())
                    .unwrap_or(false)
                || self
                    .packed_record_manifests
                    .peek_with_ref(&key, |manifest| manifest.is_some())
                    .unwrap_or(false)
        });
        let batches = snapshot
            .wal
            .iter()
            .map(|reference| {
                self.wal.peek_exists_ref(&WalKeyRef {
                    index,
                    schema: &snapshot.schema,
                    reference,
                })
            })
            .collect();
        (checkpoint, batches)
    }

    /// Inspect the same identity used by the packed query page cache.
    pub fn packed_page_resident(
        &self,
        index: &IndexId,
        snapshot: &Snapshot,
        object: &ObjectRef,
    ) -> bool {
        let Some(manifest) = &snapshot.manifest else {
            return false;
        };
        let key = CheckpointPagePartsRef {
            checkpoint: CheckpointKeyRef {
                index,
                schema: &snapshot.schema,
                manifest,
            },
            object,
        };
        self.packed_pages.peek_exists_ref(&key)
    }

    /// Return `true` without performing I/O when a cached packed checkpoint
    /// directory proves all pages fail `compiled` and no WAL or delta overlay exists.
    pub fn cached_shard_filter_definitely_empty_compiled(
        &self,
        index: &IndexId,
        snapshot: &Snapshot,
        compiled: &s3v_format::checkpoint::CompiledPageFilter,
        filter: &s3v_filter::Filter,
    ) -> bool {
        let Some(manifest) = &snapshot.manifest else {
            return false;
        };
        let watermark = manifest.indexed_through;
        if snapshot.cursor > watermark
            || snapshot
                .wal
                .iter()
                .any(|entry| entry.token.last_sequence > watermark)
        {
            return false;
        }
        let key = CheckpointKeyRef {
            index,
            schema: &snapshot.schema,
            manifest,
        };
        if let Some(dir) = self.centroid_directories.peek_ref(&key) {
            if !dir.packed() || dir.has_delta_overlay() {
                return false;
            }
            return (!compiled.is_always_true()
                && super::hierarchical_search::all_packed_pages_summarized_zero_match_compiled(
                    dir.as_ref().as_ref(),
                    compiled,
                    filter,
                ))
                || self
                    .shard_filter_summaries
                    .peek_ref(&key)
                    .is_some_and(|summary| summary.definitely_empty_by_hints(filter));
        }
        if let Some(manifest) = self.packed_manifests.peek_ref(&key)
            && let Some(dir) = manifest.as_ref().as_ref()
        {
            if !dir.packed() || dir.has_delta_overlay() {
                return false;
            }
            return (!compiled.is_always_true()
                && super::hierarchical_search::all_packed_pages_summarized_zero_match_compiled(
                    dir.as_ref(),
                    compiled,
                    filter,
                ))
                || self
                    .shard_filter_summaries
                    .peek_ref(&key)
                    .is_some_and(|summary| summary.definitely_empty_by_hints(filter));
        }
        self.shard_filter_summaries
            .peek_ref(&key)
            .is_some_and(|summary| summary.definitely_empty(compiled, filter))
    }

    #[inline]
    pub(super) fn eviction_generation_snapshot(&self) -> u64 {
        self.eviction_generation.load(Acquire)
    }

    pub(super) fn cached_shard_filter_base_hints_definitely_empty(
        &self,
        key: &CheckpointKey,
        filter: &s3v_filter::Filter,
    ) -> bool {
        self.shard_filter_summaries
            .peek_ref(key)
            .is_some_and(|summary| summary.base_hints_definitely_empty(filter))
    }

    /// Upgrade a hierarchical shard's summary with merged `ClusterFilterHints` once every
    /// `0..l0_len` L0 summary is resident with valid, non-truncated hints.
    pub(super) fn maybe_upgrade_shard_filter_summary_from_l0(
        &self,
        key: &CheckpointKey,
        directory: &dyn ProtectedCheckpointView,
        gen_before: u64,
    ) {
        if self.shard_filter_summaries.budget == 0
            || self.l0_filter_summaries.budget == 0
            || !directory.packed()
        {
            return;
        }
        let l0_len = directory.hierarchical_l0_centers_len();
        let declared_l0 = directory.hierarchical_l0_count();
        if l0_len == 0 || (declared_l0 > 0 && declared_l0 != l0_len) {
            return;
        }
        if self
            .shard_filter_summaries
            .peek_ref(key)
            .is_some_and(|summary| summary.merged_hints.is_some())
        {
            return;
        }
        if self.eviction_generation.load(Acquire) != gen_before {
            return;
        }
        let mut l0_summaries = Vec::with_capacity(l0_len);
        for l0 in 0..l0_len {
            let ref_key = HierarchicalPartitionKeyRef {
                checkpoint: key,
                l0,
            };
            let Some(entry) = self.l0_filter_summaries.peek_ref(&ref_key) else {
                return;
            };
            if entry.merged_hints.is_none() {
                return;
            }
            l0_summaries.push(entry);
        }
        let Some(merged_hints) = s3v_index::centroid_blocks::ClusterFilterHints::merge_from_hints(
            l0_summaries.iter().map(|entry| entry.merged_hints.as_ref()),
        ) else {
            return;
        };
        let was_sidecar_seeded = self
            .shard_filter_summaries
            .peek_ref(key)
            .is_some_and(|summary| summary.l0_sidecar_seeded);
        let summary = CachedShardFilterSummary::from_view(directory)
            .with_merged_hints(merged_hints)
            .with_l0_sidecar_seeded(was_sidecar_seeded);
        let charge = summary.charge();
        #[cfg(test)]
        if let Some(hook) = &self.on_shard_upgrade_before_publish_hook {
            hook();
        }
        let still_valid = || self.eviction_generation.load(Acquire) == gen_before;
        let committed = self.shard_filter_summaries.upsert_if(
            key.clone(),
            summary,
            charge,
            |existing| existing.merged_hints.is_none(),
            still_valid,
        );
        if committed {
            self.shard_hint_upgrades.record_upgrade(&key.index);
        }
    }

    fn mark_l0_sidecar_seeded(
        &self,
        key: &CheckpointKey,
        directory: &dyn ProtectedCheckpointView,
        gen_before: u64,
    ) {
        if self.shard_filter_summaries.budget == 0
            || self.eviction_generation.load(Acquire) != gen_before
        {
            return;
        }
        let still_valid = || self.eviction_generation.load(Acquire) == gen_before;
        for _ in 0..2 {
            let existing = self.shard_filter_summaries.peek_ref(key);
            if existing.as_ref().is_some_and(|s| s.l0_sidecar_seeded) {
                return;
            }
            let updated = existing
                .as_deref()
                .cloned()
                .unwrap_or_else(|| CachedShardFilterSummary::from_view(directory))
                .with_l0_sidecar_seeded(true);
            let has_hints = updated.merged_hints.is_some();
            let charge = updated.charge();
            let committed = self.shard_filter_summaries.upsert_if(
                key.clone(),
                updated,
                charge,
                |cur| !cur.l0_sidecar_seeded && (has_hints || cur.merged_hints.is_none()),
                still_valid,
            );
            if committed || !still_valid() {
                return;
            }
        }
    }

    /// Return `true` without performing I/O when a cached packed checkpoint
    /// directory proves all pages fail `filter` and no WAL or delta overlay exists.
    pub fn cached_shard_filter_definitely_empty(
        &self,
        index: &IndexId,
        snapshot: &Snapshot,
        filter: &s3v_filter::Filter,
    ) -> bool {
        let compiled = s3v_format::checkpoint::CompiledPageFilter::compile(filter);
        self.cached_shard_filter_definitely_empty_compiled(index, snapshot, &compiled, filter)
    }

    /// Returns the scoped hint-upgrade token for `shards` under `tenant`.
    /// Must be captured before collecting member summaries for a group directory.
    pub fn shard_hint_upgrade_token(
        &self,
        tenant: &str,
        shards: &[IndexId],
    ) -> ShardHintUpgradeToken {
        self.shard_hint_upgrades.token_for_shards(tenant, shards)
    }

    /// Returns `true` when any shard in `shards` under `tenant` committed a
    /// filter-hint upgrade since `last` (or tracker overflow forced a safe check).
    pub fn shard_hint_upgraded_since(
        &self,
        tenant: &str,
        shards: &[IndexId],
        last: ShardHintUpgradeToken,
    ) -> bool {
        self.shard_hint_upgrades
            .has_upgrade_since(tenant, shards, last)
    }

    /// Zero-I/O, non-promoting peek of a resident shard filter summary matching
    /// `snapshot.manifest` (no LRU promotion, no remote reads, no mutation).
    /// Returns `Some((merged_hints, has_delta_overlay))` only when a matching
    /// entry is resident in `shard_filter_summaries`.
    pub fn peek_resident_shard_filter_hints(
        &self,
        index: &IndexId,
        snapshot: &Snapshot,
    ) -> Option<(Option<s3v_index::centroid_blocks::ClusterFilterHints>, bool)> {
        let manifest = snapshot.manifest.as_ref()?;
        let key = CheckpointKeyRef {
            index,
            schema: &snapshot.schema,
            manifest,
        };
        let summary = self.shard_filter_summaries.peek_ref(&key)?;
        Some((summary.merged_hints.clone(), summary.has_delta_overlay))
    }

    /// Zero-I/O, non-promoting peek of a resident packed shard filter summary
    /// matching `snapshot.manifest` (no LRU promotion, no remote reads, no
    /// mutation). Returns
    /// `Some((aggregate_page_filter, merged_hints, has_delta_overlay))` only
    /// when a matching packed entry is resident in `shard_filter_summaries`.
    pub fn peek_resident_shard_filter_summary(
        &self,
        index: &IndexId,
        snapshot: &Snapshot,
    ) -> Option<(
        Option<s3v_format::checkpoint::PageFilter>,
        Option<s3v_index::centroid_blocks::ClusterFilterHints>,
        bool,
    )> {
        let manifest = snapshot.manifest.as_ref()?;
        let key = CheckpointKeyRef {
            index,
            schema: &snapshot.schema,
            manifest,
        };
        let summary = self.shard_filter_summaries.peek_ref(&key)?;
        if !summary.packed {
            return None;
        }
        Some((
            summary.aggregate_page_filter.clone(),
            summary.merged_hints.clone(),
            summary.has_delta_overlay,
        ))
    }

    /// Total resident bytes currently accounted across all sub-caches of this `SnapshotCache`.
    pub fn resident_bytes(&self) -> usize {
        self.byte_pool.used_bytes()
    }

    /// Aggregate non-evictable bytes pinned by evicted `TrackedArc` handles still held by callers.
    fn pinned_bytes(&self) -> usize {
        self.checkpoints
            .pinned_bytes()
            .saturating_add(self.packed_manifests.pinned_bytes())
            .saturating_add(self.packed_record_manifests.pinned_bytes())
            .saturating_add(self.packed_pages.pinned_bytes())
            .saturating_add(self.packed_point_records.pinned_bytes())
            .saturating_add(self.wal.pinned_bytes())
            .saturating_add(self.replayed.as_ref().map_or(0, ReadCache::pinned_bytes))
            .saturating_add(self.centroids.pinned_bytes())
            .saturating_add(self.centroid_directories.pinned_bytes())
            .saturating_add(self.shard_filter_summaries.pinned_bytes())
            .saturating_add(self.l0_filter_summaries.pinned_bytes())
            .saturating_add(self.centroid_pages.pinned_bytes())
            .saturating_add(self.compact_candidates.pinned_bytes())
            .saturating_add(self.compact_rerank_pages.pinned_bytes())
            .saturating_add(self.hierarchical_l1_partitions.pinned_bytes())
            .saturating_add(self.posting_filters.pinned_bytes())
            .saturating_add(self.delta_overlays.pinned_bytes())
            .saturating_add(self.filtered_pages.pinned_bytes())
            .saturating_add(
                self.wal_key_summaries
                    .as_ref()
                    .map_or(0, ReadCache::pinned_bytes),
            )
            .saturating_add(self.live_wal.as_ref().map_or(0, ReadCache::pinned_bytes))
    }

    /// Lock-free, allocation-free `(non_evictable_used_bytes, non_evictable_limit_bytes)` snapshot
    /// for wave admission and straggler hedge pressure gating.
    ///
    /// Evictable warm LRU entries (`resident_bytes()`) intentionally operate near 100% of
    /// `configured_budget` and must not throttle parallel wave fanout or hedging; only evicted
    /// entries still pinned by active caller handles (`pinned_bytes()`) consume headroom above
    /// `configured_budget`, sized at 25% of `configured_budget` to protect reader memory headroom.
    #[inline]
    pub fn non_evictable_pool_usage(&self) -> (usize, usize) {
        if self.configured_budget == 0 {
            return (0, 0);
        }
        (self.pinned_bytes(), (self.configured_budget / 4).max(1))
    }

    /// Lock-free snapshot of cold hydration semaphore, encoded-byte, and waiter pressure.
    #[inline]
    pub fn cold_hydration_pressure(&self) -> ColdHydrationPressure {
        self.cold_hydration.pressure()
    }

    /// Current byte-accounting breakdown across the shared pool and sub-caches.
    pub fn stats(&self) -> SnapshotCacheStats {
        (self.stats_reporter())()
    }

    /// Lock-free reporter closure capturing the underlying atomic counters of this cache.
    pub fn stats_reporter(&self) -> Arc<dyn Fn() -> SnapshotCacheStats + Send + Sync> {
        let pool = Arc::clone(&self.byte_pool);
        let budget_bytes = self.configured_budget;
        let compact_candidates = self.compact_candidates.total_bytes_handle();
        let compact_rerank = self.compact_rerank_pages.total_bytes_handle();
        let derived_filter_bytes = Arc::clone(&self.derived_filter_bytes);
        let centroid_directories = self.centroid_directories.total_bytes_handle();
        let shard_filter_summaries = self.shard_filter_summaries.total_bytes_handle();
        let l0_filter_summaries = self.l0_filter_summaries.total_bytes_handle();
        let packed_manifests = self.packed_manifests.total_bytes_handle();
        let packed_record_manifests = self.packed_record_manifests.total_bytes_handle();
        let hierarchical_l1 = self.hierarchical_l1_partitions.total_bytes_handle();
        let posting_filters = self.posting_filters.total_bytes_handle();
        let filtered_pages = self.filtered_pages.total_bytes_handle();
        let columnar_rerank = self.columnar_rerank_indexes.bytes_handle();
        let delta_overlays = self.delta_overlays.total_bytes_handle();
        let scratch_retained_bytes = Arc::clone(&self.compact_wave_scratch_bytes);
        let hydration_failures = Arc::clone(&self.hydration_failures);
        let other_handles: Vec<Arc<AtomicUsize>> = [
            Some(self.checkpoints.total_bytes_handle()),
            Some(self.packed_pages.total_bytes_handle()),
            Some(self.packed_point_records.total_bytes_handle()),
            Some(self.wal.total_bytes_handle()),
            Some(self.centroids.total_bytes_handle()),
            Some(self.centroid_pages.total_bytes_handle()),
            self.replayed.as_ref().map(|c| c.total_bytes_handle()),
            self.wal_key_summaries
                .as_ref()
                .map(|c| c.total_bytes_handle()),
        ]
        .into_iter()
        .flatten()
        .collect();
        let read_cache_resident_handles: Vec<Arc<AtomicUsize>> = [
            Some(self.checkpoints.total_bytes_handle()),
            Some(Arc::clone(&packed_manifests)),
            Some(Arc::clone(&packed_record_manifests)),
            Some(self.packed_pages.total_bytes_handle()),
            Some(self.packed_point_records.total_bytes_handle()),
            Some(self.wal.total_bytes_handle()),
            self.replayed.as_ref().map(|c| c.total_bytes_handle()),
            Some(self.centroids.total_bytes_handle()),
            Some(Arc::clone(&centroid_directories)),
            Some(Arc::clone(&shard_filter_summaries)),
            Some(Arc::clone(&l0_filter_summaries)),
            Some(self.centroid_pages.total_bytes_handle()),
            Some(Arc::clone(&compact_candidates)),
            Some(Arc::clone(&compact_rerank)),
            Some(Arc::clone(&hierarchical_l1)),
            Some(Arc::clone(&posting_filters)),
            Some(Arc::clone(&delta_overlays)),
            Some(Arc::clone(&filtered_pages)),
            self.wal_key_summaries
                .as_ref()
                .map(|c| c.total_bytes_handle()),
            self.live_wal.as_ref().map(|c| c.total_bytes_handle()),
        ]
        .into_iter()
        .flatten()
        .collect();
        let live_handles: Vec<Arc<AtomicUsize>> = [
            Some(self.checkpoints.live_bytes_handle()),
            Some(self.packed_manifests.live_bytes_handle()),
            Some(self.packed_record_manifests.live_bytes_handle()),
            Some(self.packed_pages.live_bytes_handle()),
            Some(self.packed_point_records.live_bytes_handle()),
            Some(self.wal.live_bytes_handle()),
            self.replayed.as_ref().map(|c| c.live_bytes_handle()),
            Some(self.centroids.live_bytes_handle()),
            Some(self.centroid_directories.live_bytes_handle()),
            Some(self.shard_filter_summaries.live_bytes_handle()),
            Some(self.l0_filter_summaries.live_bytes_handle()),
            Some(self.centroid_pages.live_bytes_handle()),
            Some(self.compact_candidates.live_bytes_handle()),
            Some(self.compact_rerank_pages.live_bytes_handle()),
            Some(self.hierarchical_l1_partitions.live_bytes_handle()),
            Some(self.posting_filters.live_bytes_handle()),
            Some(self.delta_overlays.live_bytes_handle()),
            Some(self.filtered_pages.live_bytes_handle()),
            self.wal_key_summaries
                .as_ref()
                .map(|c| c.live_bytes_handle()),
            self.live_wal.as_ref().map(|c| c.live_bytes_handle()),
        ]
        .into_iter()
        .flatten()
        .collect();
        let key_handles: Vec<Arc<AtomicUsize>> = [
            Some(self.checkpoints.key_bytes_handle()),
            Some(self.packed_manifests.key_bytes_handle()),
            Some(self.packed_record_manifests.key_bytes_handle()),
            Some(self.packed_pages.key_bytes_handle()),
            Some(self.packed_point_records.key_bytes_handle()),
            Some(self.wal.key_bytes_handle()),
            self.replayed.as_ref().map(|c| c.key_bytes_handle()),
            Some(self.centroids.key_bytes_handle()),
            Some(self.centroid_directories.key_bytes_handle()),
            Some(self.shard_filter_summaries.key_bytes_handle()),
            Some(self.l0_filter_summaries.key_bytes_handle()),
            Some(self.centroid_pages.key_bytes_handle()),
            Some(self.compact_candidates.key_bytes_handle()),
            Some(self.compact_rerank_pages.key_bytes_handle()),
            Some(self.hierarchical_l1_partitions.key_bytes_handle()),
            Some(self.posting_filters.key_bytes_handle()),
            Some(self.delta_overlays.key_bytes_handle()),
            Some(self.filtered_pages.key_bytes_handle()),
            self.wal_key_summaries
                .as_ref()
                .map(|c| c.key_bytes_handle()),
            self.live_wal.as_ref().map(|c| c.key_bytes_handle()),
        ]
        .into_iter()
        .flatten()
        .collect();
        let table_handles: Vec<Arc<AtomicUsize>> = [
            Some(self.checkpoints.table_bytes_handle()),
            Some(self.packed_manifests.table_bytes_handle()),
            Some(self.packed_record_manifests.table_bytes_handle()),
            Some(self.packed_pages.table_bytes_handle()),
            Some(self.packed_point_records.table_bytes_handle()),
            Some(self.wal.table_bytes_handle()),
            self.replayed.as_ref().map(|c| c.table_bytes_handle()),
            Some(self.centroids.table_bytes_handle()),
            Some(self.centroid_directories.table_bytes_handle()),
            Some(self.shard_filter_summaries.table_bytes_handle()),
            Some(self.l0_filter_summaries.table_bytes_handle()),
            Some(self.centroid_pages.table_bytes_handle()),
            Some(self.compact_candidates.table_bytes_handle()),
            Some(self.compact_rerank_pages.table_bytes_handle()),
            Some(self.hierarchical_l1_partitions.table_bytes_handle()),
            Some(self.posting_filters.table_bytes_handle()),
            Some(self.delta_overlays.table_bytes_handle()),
            Some(self.filtered_pages.table_bytes_handle()),
            self.wal_key_summaries
                .as_ref()
                .map(|c| c.table_bytes_handle()),
            self.live_wal.as_ref().map(|c| c.table_bytes_handle()),
        ]
        .into_iter()
        .flatten()
        .collect();
        let flight_timeout_handles = [
            self.checkpoint_loads.timeouts_handle(),
            self.packed_manifest_loads.timeouts_handle(),
            self.packed_page_loads.timeouts_handle(),
            self.centroid_directory_loads.timeouts_handle(),
            self.canonical_manifest_loads.timeouts_handle(),
            self.centroid_page_loads.timeouts_handle(),
            self.compact_candidate_loads.timeouts_handle(),
            self.compact_rerank_loads.timeouts_handle(),
            self.hierarchical_l1_partition_loads.timeouts_handle(),
            self.l0_filter_hint_loads.timeouts_handle(),
            self.posting_filter_loads.timeouts_handle(),
            self.delta_overlay_loads.timeouts_handle(),
        ];
        let interner_key_bytes = self.checkpoint_key_interner.key_bytes_handle();
        Arc::new(move || {
            let derived = derived_filter_bytes.load(Acquire);
            let columnar = columnar_rerank.load(Acquire);
            let read_cache_resident = read_cache_resident_handles
                .iter()
                .fold(0usize, |acc, handle| {
                    acc.saturating_add(handle.load(Acquire))
                });
            let read_cache_live = live_handles.iter().fold(0usize, |acc, handle| {
                acc.saturating_add(handle.load(Acquire))
            });
            let pinned_bytes = read_cache_live.saturating_sub(read_cache_resident);
            let live_bytes = read_cache_live
                .saturating_add(derived)
                .saturating_add(columnar);
            let key_bytes = key_handles
                .iter()
                .fold(interner_key_bytes.load(Acquire), |acc, handle| {
                    acc.saturating_add(handle.load(Acquire))
                });
            let table_bytes = table_handles.iter().fold(0usize, |acc, handle| {
                acc.saturating_add(handle.load(Acquire))
            });
            let hydration_flight_timeouts = flight_timeout_handles
                .iter()
                .fold(0u64, |acc, handle| acc.saturating_add(handle.load(Acquire)));
            let hydration_failures_by_stage = hydration_failures.snapshot();
            let policy_stats = pool.policy().policy_stats();
            SnapshotCacheStats {
                budget_bytes,
                total_bytes: pool.used_bytes(),
                live_bytes,
                pinned_bytes,
                key_bytes,
                table_bytes,
                scratch_retained_bytes: scratch_retained_bytes.load(Acquire),
                hydration_capacity_failures: hydration_failures_by_stage
                    .reason_total(HydrationFailureReason::Capacity),
                hydration_dependency_failures: hydration_failures_by_stage
                    .reason_total(HydrationFailureReason::Dependency),
                hydration_s3_throttle_failures: hydration_failures_by_stage
                    .reason_total(HydrationFailureReason::S3Throttle),
                hydration_backend_failures: hydration_failures_by_stage
                    .reason_total(HydrationFailureReason::BackendError),
                hydration_worker_failures: hydration_failures_by_stage
                    .reason_total(HydrationFailureReason::WorkerError),
                hydration_corrupt_failures: hydration_failures_by_stage
                    .reason_total(HydrationFailureReason::Corrupt),
                hydration_flight_timeouts,
                hydration_failures_by_stage,
                compact_candidates_bytes: compact_candidates.load(Acquire),
                compact_rerank_bytes: compact_rerank.load(Acquire).saturating_add(derived),
                centroid_directories_bytes: centroid_directories
                    .load(Acquire)
                    .saturating_add(shard_filter_summaries.load(Acquire))
                    .saturating_add(l0_filter_summaries.load(Acquire)),
                packed_manifests_bytes: packed_manifests
                    .load(Acquire)
                    .saturating_add(packed_record_manifests.load(Acquire)),
                hierarchical_l1_bytes: hierarchical_l1.load(Acquire),
                posting_filters_bytes: posting_filters.load(Acquire),
                filtered_pages_bytes: filtered_pages.load(Acquire),
                columnar_rerank_bytes: columnar,
                delta_overlays_bytes: delta_overlays.load(Acquire),
                other_bytes: other_handles.iter().fold(0usize, |acc, handle| {
                    acc.saturating_add(handle.load(Acquire))
                }),
                policy_epoch: policy_stats.epoch,
                policy_rerank_floor_bytes: policy_stats.rerank_floor_bytes,
                policy_candidates_ceiling_bytes: policy_stats.candidates_ceiling_bytes,
                policy_metadata_ceiling_bytes: policy_stats.metadata_ceiling_bytes,
                policy_rerank_target_bytes: policy_stats.rerank_target_bytes,
                policy_candidates_target_bytes: policy_stats.candidates_target_bytes,
                policy_cand_relief_hold_epochs: policy_stats.cand_pressure_hold_epochs,
            }
        })
    }

    /// Snapshot every resident object-backed cache entry across all sub-caches.
    pub fn resident_inventory(&self) -> Vec<ResidentCacheEntry> {
        let mut out = Vec::new();
        collect_checkpoint_page_tier(
            &mut out,
            &self.compact_candidates,
            "compact_candidates",
            "compact_candidates",
        );
        self.compact_rerank_pages
            .for_each_resident_entry(|key, page, bytes| {
                push_object_entry(
                    &mut out,
                    "compact_rerank_pages",
                    &key.checkpoint.index.tenant,
                    &key.object,
                    "compact_rerank_page",
                    bytes,
                );
                page.for_each_derived_column(|field, col_bytes| {
                    out.push(ResidentCacheEntry {
                        tier: "compact_rerank_pages",
                        tenant: key.checkpoint.index.tenant.clone(),
                        object_key: format!(
                            "{}#derived_col:{}",
                            key.object.key,
                            s3v_format::layout::checksum(field.as_bytes())
                        ),
                        object_sha256: key.object.sha256.clone(),
                        byte_interval: (0, key.object.bytes),
                        representation: "derived_filter_column",
                        bytes: col_bytes,
                    });
                });
            });
        collect_checkpoint_tier(
            &mut out,
            &self.centroid_directories,
            "centroid_directories",
            "centroid_directory",
        );
        collect_checkpoint_tier(
            &mut out,
            &self.shard_filter_summaries,
            "shard_filter_summaries",
            "shard_filter_summary",
        );
        self.l0_filter_summaries.for_each_resident(|key, bytes| {
            out.push(ResidentCacheEntry {
                tier: "l0_filter_summaries",
                tenant: key.checkpoint.index.tenant.clone(),
                object_key: format!(
                    "{}#l0-summary:{}",
                    key.checkpoint.manifest.object.key, key.l0
                ),
                object_sha256: key.checkpoint.manifest.object.sha256.clone(),
                byte_interval: (0, key.checkpoint.manifest.object.bytes),
                representation: "l0_filter_summary",
                bytes,
            });
        });
        collect_checkpoint_tier(
            &mut out,
            &self.packed_manifests,
            "packed_manifests",
            "packed_manifest",
        );
        collect_checkpoint_tier(
            &mut out,
            &self.packed_record_manifests,
            "packed_manifests",
            "packed_record_manifest",
        );
        collect_checkpoint_page_tier(&mut out, &self.packed_pages, "packed_pages", "packed_page");
        self.packed_point_records.for_each_resident(|key, bytes| {
            let key_digest = s3v_format::layout::checksum(key.key.as_bytes());
            out.push(ResidentCacheEntry {
                tier: "packed_point_records",
                tenant: key.checkpoint.index.tenant.clone(),
                object_key: format!("{}#point:{key_digest}", key.object.key),
                object_sha256: key.object.sha256.clone(),
                byte_interval: (0, key.object.bytes),
                representation: "point_record",
                bytes,
            });
        });
        collect_checkpoint_page_tier(
            &mut out,
            &self.centroid_pages,
            "centroid_pages",
            "centroid_page",
        );
        collect_checkpoint_tier(&mut out, &self.centroids, "centroids", "centroids");
        self.hierarchical_l1_partitions
            .for_each_resident(|key, bytes| {
                out.push(ResidentCacheEntry {
                    tier: "hierarchical_l1_partitions",
                    tenant: key.checkpoint.index.tenant.clone(),
                    object_key: format!("{}#l1:{}", key.checkpoint.manifest.object.key, key.l0),
                    object_sha256: key.checkpoint.manifest.object.sha256.clone(),
                    byte_interval: (0, key.checkpoint.manifest.object.bytes),
                    representation: "hierarchical_l1_partition",
                    bytes,
                });
            });
        self.posting_filters.for_each_resident(|key, bytes| {
            out.push(ResidentCacheEntry {
                tier: "posting_filters",
                tenant: key.checkpoint.index.tenant.clone(),
                object_key: format!(
                    "{}#l1-filters:{}",
                    key.checkpoint.manifest.object.key, key.l0
                ),
                object_sha256: key.checkpoint.manifest.object.sha256.clone(),
                byte_interval: (0, key.checkpoint.manifest.object.bytes),
                representation: "posting_filter_index",
                bytes,
            });
        });
        self.filtered_pages.for_each_resident(|key, bytes| {
            let filter_digest = s3v_format::layout::checksum(key.filter.as_bytes());
            out.push(ResidentCacheEntry {
                tier: "filtered_pages",
                tenant: key.index.tenant.clone(),
                object_key: format!("{}#filter:{filter_digest}", key.object.key),
                object_sha256: key.object.sha256.clone(),
                byte_interval: (0, key.object.bytes),
                representation: "filtered_page",
                bytes,
            });
        });
        collect_wal_tier(&mut out, &self.wal, "wal", "wal_batch");
        if let Some(live_wal) = &self.live_wal {
            collect_wal_tier(&mut out, live_wal, "live_wal", "live_wal_directory");
        }
        if let Some(summaries) = &self.wal_key_summaries {
            collect_wal_tier(&mut out, summaries, "wal_key_summaries", "wal_key_summary");
        }
        collect_checkpoint_tier(
            &mut out,
            &self.delta_overlays,
            "delta_overlays",
            "delta_overlay",
        );
        collect_checkpoint_tier(
            &mut out,
            &self.checkpoints,
            "checkpoints",
            "checkpoint_records",
        );
        if let Some(replayed) = &self.replayed {
            replayed.for_each_resident(|key, bytes| {
                let wal_digest = replay_wal_digest(&key.wal);
                out.push(ResidentCacheEntry {
                    tier: "replayed",
                    tenant: key.checkpoint.index.tenant.clone(),
                    object_key: format!(
                        "{}#replay:slot={}:cursor={}:wal_digest={wal_digest}",
                        key.checkpoint.manifest.object.key, key.cut.terminal_slot, key.cursor,
                    ),
                    object_sha256: key.checkpoint.manifest.object.sha256.clone(),
                    byte_interval: (0, key.checkpoint.manifest.object.bytes),
                    representation: "replay_overlay",
                    bytes,
                });
            });
        }
        self.columnar_rerank_indexes
            .for_each_resident(|sha256, entry, bytes| {
                out.push(ResidentCacheEntry {
                    tier: "columnar_rerank_indexes",
                    tenant: entry.header.index.tenant.clone(),
                    object_key: format!("sha256:{sha256}"),
                    object_sha256: sha256.to_owned(),
                    byte_interval: (0, entry.header.total_bytes),
                    representation: "columnar_rerank_index",
                    bytes,
                });
            });
        out
    }

    pub fn new(
        budget: usize,
        factory: Arc<dyn ProtectedCheckpointFactory>,
        metrics: Arc<dyn SnapshotObserver>,
    ) -> Self {
        Self::new_with_replay_cache(budget, factory, metrics, false)
    }

    /// Reserve a quarter of the cache budget for verified ANN replay results when enabled.
    pub fn new_with_replay_cache(
        budget: usize,
        factory: Arc<dyn ProtectedCheckpointFactory>,
        metrics: Arc<dyn SnapshotObserver>,
        reuse_replay: bool,
    ) -> Self {
        let wal_budget = budget / 8;
        let replay_budget = if reuse_replay { budget / 4 } else { 0 };
        let filtered_budget = if reuse_replay { budget / 8 } else { budget / 4 };
        let canonical_budget = budget - wal_budget - replay_budget - filtered_budget;
        let centroid_dir_budget = budget / 4;
        let compact_candidates_budget = budget * 3 / 4;
        let compact_rerank_budget = budget / 2;
        let hierarchical_l1_budget =
            super::read_cache::SharedSnapshotBytePool::meta_ceiling(budget).max(budget / 6);
        let posting_filters_budget = budget / 8;
        let delta_overlay_budget = budget / 4;
        let columnar_index_budget = budget / 8;
        let packed_manifest_budget = (budget / 8).max(canonical_budget / 16);
        let centroid_page_scratch = SharedCentroidPageScratchBudget::new(metrics.clone());
        let decoded_centroid_pages = SharedDecodedCentroidPageBudget::new(metrics.clone());
        let byte_pool = super::read_cache::SharedSnapshotBytePool::new(budget);
        let attach_pool = budget > 0;
        let mut checkpoints = ReadCache::new(canonical_budget);
        let mut packed_manifests = ReadCache::with_capacity(
            packed_manifest_budget,
            scaled_cache_entries(
                packed_manifest_budget,
                DIRECTORY_CACHE_BYTES_PER_ENTRY,
                512,
                MAX_DIRECTORY_CACHE_ENTRIES,
            ),
        );
        let mut packed_record_manifests = ReadCache::with_capacity(
            packed_manifest_budget,
            scaled_cache_entries(
                packed_manifest_budget,
                DIRECTORY_CACHE_BYTES_PER_ENTRY,
                512,
                MAX_DIRECTORY_CACHE_ENTRIES,
            ),
        );
        let mut packed_pages = ReadCache::with_capacity(
            canonical_budget * 7 / 16,
            scaled_cache_entries(
                canonical_budget * 7 / 16,
                32 * 1024,
                1024,
                MAX_SCALED_CACHE_ENTRIES,
            ),
        );
        let mut packed_point_records = ReadCache::with_capacity(
            canonical_budget / 8,
            scaled_cache_entries(
                canonical_budget / 8,
                POINT_RECORD_CACHE_BYTES_PER_ENTRY,
                1024,
                MAX_SCALED_CACHE_ENTRIES,
            ),
        );
        let mut wal = ReadCache::with_capacity(
            wal_budget,
            scaled_cache_entries(
                wal_budget,
                WAL_CACHE_BYTES_PER_ENTRY,
                MIN_WAL_CACHE_ENTRIES,
                MAX_WAL_CACHE_ENTRIES,
            ),
        );
        wal.enable_fair_tenant_entries();
        let mut replayed = (replay_budget > 0).then(|| ReadCache::new(replay_budget));
        let mut centroids = ReadCache::new(wal_budget / 16);
        let mut centroid_directories = ReadCache::with_capacity(
            centroid_dir_budget,
            scaled_cache_entries(
                centroid_dir_budget,
                DIRECTORY_CACHE_BYTES_PER_ENTRY,
                512,
                MAX_DIRECTORY_CACHE_ENTRIES,
            ),
        );
        let (summary_budget, summary_entries) = if budget == 0 {
            (0, 1)
        } else {
            let sb = (budget / 128)
                .clamp(64 * 1024, 32 * 1024 * 1024)
                .min(budget);
            let se = (sb / 128).clamp(64, 32_768);
            (sb, se)
        };
        let mut shard_filter_summaries = ReadCache::with_capacity(summary_budget, summary_entries);
        let (l0_summary_budget, l0_summary_entries) = if budget == 0 {
            (0, 1)
        } else {
            let lb = (budget / 128)
                .clamp(64 * 1024, 32 * 1024 * 1024)
                .min(budget);
            let le = (lb / 256).clamp(64, 65_536);
            (lb, le)
        };
        let mut l0_filter_summaries =
            ReadCache::with_capacity(l0_summary_budget, l0_summary_entries);
        let mut centroid_pages = ReadCache::new(wal_budget - 2 * (wal_budget / 16));
        let mut compact_candidates = ReadCache::with_capacity(
            compact_candidates_budget,
            scaled_cache_entries(
                compact_candidates_budget,
                COMPACT_CACHE_BYTES_PER_ENTRY,
                1024,
                MAX_SCALED_CACHE_ENTRIES,
            ),
        );
        let mut compact_rerank_pages = ReadCache::with_capacity(
            compact_rerank_budget,
            scaled_cache_entries(
                compact_rerank_budget,
                COMPACT_CACHE_BYTES_PER_ENTRY,
                1024,
                MAX_SCALED_CACHE_ENTRIES,
            ),
        );
        let columnar_rerank_indexes = if attach_pool {
            ColumnarRerankIndexCache::with_budget(columnar_index_budget, &byte_pool)
        } else {
            ColumnarRerankIndexCache::with_budget(0, &byte_pool)
        };
        let mut hierarchical_l1_partitions = ReadCache::with_capacity(
            hierarchical_l1_budget,
            scaled_cache_entries(
                hierarchical_l1_budget,
                COMPACT_CACHE_BYTES_PER_ENTRY,
                1024,
                MAX_SCALED_CACHE_ENTRIES,
            ),
        );
        let mut posting_filters = ReadCache::with_capacity(
            posting_filters_budget,
            scaled_cache_entries(
                posting_filters_budget,
                DIRECTORY_CACHE_BYTES_PER_ENTRY,
                1024,
                MAX_SCALED_CACHE_ENTRIES,
            ),
        );
        let mut delta_overlays = ReadCache::with_capacity(
            delta_overlay_budget,
            scaled_cache_entries(
                delta_overlay_budget,
                COMPACT_CACHE_BYTES_PER_ENTRY,
                1024,
                MAX_SCALED_CACHE_ENTRIES,
            ),
        );
        let filtered_entries =
            (filtered_budget / FILTERED_CACHE_BYTES_PER_ENTRY).clamp(1, MAX_FILTERED_CACHE_ENTRIES);
        let mut filtered_pages = ReadCache::with_capacity(filtered_budget, filtered_entries);
        if attach_pool {
            use super::read_cache::PoolEvictionTier::{Bulk, Directory, Metadata, Rerank};
            checkpoints.attach_byte_pool_with_class(
                Arc::clone(&byte_pool),
                Bulk,
                CacheClass::PackedPages,
            );
            packed_manifests.attach_byte_pool_with_class(
                Arc::clone(&byte_pool),
                Directory,
                CacheClass::Directory,
            );
            packed_record_manifests.attach_byte_pool_with_class(
                Arc::clone(&byte_pool),
                Directory,
                CacheClass::Directory,
            );
            packed_pages.attach_byte_pool_with_class(
                Arc::clone(&byte_pool),
                Bulk,
                CacheClass::PackedPages,
            );
            packed_point_records.attach_byte_pool_with_class(
                Arc::clone(&byte_pool),
                Bulk,
                CacheClass::PointRecords,
            );
            wal.attach_byte_pool_with_class(Arc::clone(&byte_pool), Bulk, CacheClass::Wal);
            if let Some(replayed_cache) = &mut replayed {
                replayed_cache.attach_byte_pool_with_class(
                    Arc::clone(&byte_pool),
                    Bulk,
                    CacheClass::Replay,
                );
            }
            centroids.attach_byte_pool_with_class(
                Arc::clone(&byte_pool),
                Directory,
                CacheClass::Directory,
            );
            centroid_directories.attach_byte_pool_with_class(
                Arc::clone(&byte_pool),
                Directory,
                CacheClass::Directory,
            );
            shard_filter_summaries.attach_byte_pool_with_class(
                Arc::clone(&byte_pool),
                Directory,
                CacheClass::Directory,
            );
            l0_filter_summaries.attach_byte_pool_with_class(
                Arc::clone(&byte_pool),
                Directory,
                CacheClass::Directory,
            );
            centroid_pages.attach_byte_pool_with_class(
                Arc::clone(&byte_pool),
                Bulk,
                CacheClass::CentroidPages,
            );
            compact_candidates.attach_byte_pool_with_class(
                Arc::clone(&byte_pool),
                Bulk,
                CacheClass::CompactCandidates,
            );
            compact_rerank_pages.attach_byte_pool_with_class(
                Arc::clone(&byte_pool),
                Rerank,
                CacheClass::CompactRerank,
            );
            hierarchical_l1_partitions.attach_byte_pool_with_class(
                Arc::clone(&byte_pool),
                Metadata,
                CacheClass::HierarchicalL1,
            );
            posting_filters.attach_byte_pool_with_class(
                Arc::clone(&byte_pool),
                Metadata,
                CacheClass::PostingFilters,
            );
            delta_overlays.attach_byte_pool_with_class(
                Arc::clone(&byte_pool),
                Bulk,
                CacheClass::DeltaOverlay,
            );
            filtered_pages.attach_byte_pool_with_class(
                Arc::clone(&byte_pool),
                Bulk,
                CacheClass::FilteredPages,
            );
        }
        let initial_centroid_reads = if budget == 0 { 4 } else { 8 };
        Self {
            factory,
            metrics,
            configured_budget: budget,
            byte_pool,
            checkpoint_key_interner: super::CheckpointKeyInterner::default(),
            eviction_generation: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            shard_hint_upgrades: Arc::new(ShardHintUpgradeTracker::new()),
            per_tenant_budget: None,
            checkpoints,
            checkpoint_loads: CoalescedLoads::default(),
            share_checkpoint_loads: false,
            cache_packed_pages: false,
            packed_manifests,
            packed_record_manifests,
            packed_manifest_publish_lock: Arc::new(parking_lot::Mutex::new(())),
            packed_manifest_loads: CoalescedLoads::default(),
            packed_pages,
            packed_page_loads: CoalescedLoads::default(),
            packed_point_records,
            // A sequential scan longer than the entry limit evicts the next
            // entries it needs. Fit one full legal WAL within the byte budget.
            wal_loads: None,
            live_wal: None,
            wal_decode_flights: None,
            same_cut_replays: None,
            ann_wal_blocks: None,
            protected_replay_key_limit: 0,
            newest_first_keys: false,
            wal_key_summaries: None,
            wal,
            append_replay: false,
            replayed,
            ann_overlay_flights: Mutex::default(),
            centroids,
            centroid_directories,
            shard_filter_summaries,
            l0_filter_summaries,
            l0_filter_hint_loads: CoalescedLoads::default(),
            centroid_directory_loads: CoalescedLoads::default(),
            canonical_manifest_loads: CoalescedLoads::default(),
            centroid_pages,
            centroid_page_loads: CoalescedLoads::default(),
            compact_candidates,
            compact_candidate_loads: CoalescedLoads::default(),
            compact_rerank_pages,
            derived_filter_bytes: Arc::new(AtomicUsize::new(0)),
            compact_rerank_loads: CoalescedLoads::default(),
            rerank_promotion_history: RerankPromotionHistory::new(),
            compact_wave_scratch: parking_lot::Mutex::new(Vec::new()),
            compact_wave_scratch_bytes: Arc::new(AtomicUsize::new(0)),
            columnar_rerank_indexes,
            hierarchical_l1_partitions,
            hierarchical_l1_partition_loads: CoalescedLoads::default(),
            posting_filters,
            posting_filter_loads: CoalescedLoads::default(),
            delta_overlays,
            delta_overlay_loads: CoalescedLoads::default(),
            centroid_page_scratch,
            decoded_centroid_pages,
            centroid_scoring_cpu_wait: Duration::ZERO,
            posting_cpu_wait_budget: None,
            centroid_reads: Semaphore::new(initial_centroid_reads),
            sparse_rerank_reads: Semaphore::new(initial_centroid_reads.max(1)),
            centroid_read_window: 4,
            cold_hydration: ColdHydrationBudget::new(budget, initial_centroid_reads),
            backend_capacity_classifier: None,
            backend_failure_classifier: None,
            hydration_failures: Arc::new(HydrationFailureCounters::default()),
            candidate_decode: Arc::new(Semaphore::new(4)),
            candidate_decode_fairness: None,
            candidate_decode_limit: 4,
            #[cfg(test)]
            centroid_scoring_gate: None,
            #[cfg(test)]
            after_source_evict_hook: None,
            #[cfg(test)]
            after_l0_summary_evict_hook: None,
            #[cfg(test)]
            on_shard_upgrade_before_publish_hook: None,
            #[cfg(test)]
            after_record_canonical_check_hook: None,
            #[cfg(test)]
            on_canonical_publish_locked_hook: None,
            #[cfg(test)]
            l0_summary_rebuilds: std::sync::atomic::AtomicUsize::new(0),
            filtered_pages,
            filtered_reads: Semaphore::new(FILTERED_PAGE_READS),
        }
    }

    /// Maximum CPU admission wait per posting wave or overlay on this reader.
    pub fn set_centroid_scoring_cpu_wait(&mut self, wait: Duration) {
        self.centroid_scoring_cpu_wait = wait;
    }

    /// Cumulative time a single query may queue for posting-page scoring.
    pub fn set_posting_cpu_wait_budget(&mut self, wait: Duration) {
        self.posting_cpu_wait_budget = Some(wait);
    }

    pub fn with_centroid_read_window(mut self, window: usize) -> Self {
        self.centroid_read_window = window.max(1);
        self.centroid_reads = Semaphore::new(self.centroid_read_window);
        self.sparse_rerank_reads = Semaphore::new(self.centroid_read_window);
        self.cold_hydration = self
            .cold_hydration
            .with_centroid_reads_limit(self.centroid_read_window);
        self
    }

    pub fn with_protected_ann_reads(mut self, permits: usize) -> Self {
        let permits = permits.max(1);
        self.centroid_read_window = permits.clamp(4, 32);
        self.centroid_reads = Semaphore::new(permits);
        self.sparse_rerank_reads = Semaphore::new(permits);
        self.cold_hydration = self.cold_hydration.with_centroid_reads_limit(permits);
        self
    }

    pub fn with_candidate_decode_limit(mut self, limit: usize) -> Self {
        let limit = limit.max(1);
        self.candidate_decode_limit = limit;
        let sem = Arc::new(Semaphore::new(limit));
        let soft = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(limit)
            .min(limit);
        self.candidate_decode_fairness = Some(super::cpu_fairness::register_cpu_fairness(
            &sem, limit, soft,
        ));
        self.candidate_decode = sem;
        self
    }

    pub fn candidate_decode_limit(&self) -> usize {
        self.candidate_decode_limit
    }

    pub fn protected_ann_read_permits(&self) -> (usize, usize) {
        (
            self.centroid_reads.available_permits(),
            self.centroid_read_window,
        )
    }

    pub fn set_centroid_page_scratch_budget(
        &mut self,
        budget: SharedCentroidPageScratchBudget,
    ) -> Result<()> {
        if self.centroid_page_scratch.shares_budget_with(&budget) {
            return Ok(());
        }
        if self.centroid_page_scratch.reserved_bytes() != 0 {
            return Err(Error::Invalid(
                "centroid page scratch budget replacement has live reservations".into(),
            ));
        }
        if self.centroid_page_scratch.has_shared_budget()
            && !self.centroid_page_scratch.shares_budget_with(&budget)
        {
            return Err(Error::Invalid(
                "shared ANN query workspace budgets must replace compact workspace and centroid-page scratch owners together".into(),
            ));
        }
        self.centroid_page_scratch = budget;
        // A cloned retained owner does not run its constructor. Replace the fresh
        // cache's default independent capacity observation without resetting any
        // live charge. In shared mode, the facade getter reports aggregate capacity.
        let observed_capacity = if self.centroid_page_scratch.has_shared_budget() {
            0
        } else {
            self.centroid_page_scratch.capacity_bytes()
        };
        self.metrics
            .set_centroid_page_scratch_gauge("capacity_bytes", observed_capacity);
        Ok(())
    }

    pub fn centroid_page_scratch_budget(&self) -> &SharedCentroidPageScratchBudget {
        &self.centroid_page_scratch
    }

    /// Attach the scratch side during coordinated, both-classes-idle Engine
    /// composition. The caller must attach this same core to the compact facade.
    pub fn set_shared_ann_query_workspace_budget(
        &mut self,
        budget: SharedCentroidPageScratchBudget,
    ) -> Result<()> {
        if self.centroid_page_scratch.reserved_bytes() != 0 {
            return Err(Error::Invalid(
                "centroid page scratch budget replacement has live reservations".into(),
            ));
        }
        if !budget.has_shared_budget() {
            return Err(Error::Invalid(
                "shared ANN query workspace budget required".into(),
            ));
        }
        self.centroid_page_scratch = budget;
        Ok(())
    }

    pub fn set_decoded_centroid_page_budget(
        &mut self,
        budget: SharedDecodedCentroidPageBudget,
    ) -> Result<()> {
        if self.decoded_centroid_pages.reserved_bytes() != 0 {
            return Err(Error::Invalid(
                "decoded centroid page budget replacement has live values".into(),
            ));
        }
        if self.decoded_centroid_pages.has_shared_budget()
            && !self.decoded_centroid_pages.shares_budget_with(&budget)
        {
            return Err(Error::Invalid(
                "shared decoded budgets must replace WAL and centroid-page owners together".into(),
            ));
        }
        self.decoded_centroid_pages = budget;
        Ok(())
    }

    /// Replace the page side during coordinated, all-values-idle Engine composition.
    /// The caller must attach this same aggregate owner to the Engine's WAL facade.
    pub fn set_shared_decoded_value_budget(
        &mut self,
        budget: SharedDecodedCentroidPageBudget,
    ) -> Result<()> {
        if self.decoded_centroid_pages.reserved_bytes() != 0 {
            return Err(Error::Invalid(
                "decoded centroid page budget replacement has live values".into(),
            ));
        }
        if !budget.has_shared_budget() {
            return Err(Error::Invalid(
                "shared decoded value budget required".into(),
            ));
        }
        self.decoded_centroid_pages = budget;
        Ok(())
    }

    pub fn decoded_centroid_page_budget(&self) -> &SharedDecodedCentroidPageBudget {
        &self.decoded_centroid_pages
    }

    #[cfg(test)]
    pub(super) fn set_cold_hydration_for_test(&mut self, budget: ColdHydrationBudget) {
        self.cold_hydration = budget;
    }

    #[doc(hidden)]
    pub fn evict_centroid_directories_for_test(&self, id: &IndexId) -> usize {
        self.centroid_directories.evict_index(id)
    }

    #[doc(hidden)]
    pub fn override_shard_filter_summary_for_test(
        &self,
        index: &IndexId,
        snapshot: &Snapshot,
        page_filter: Option<s3v_format::checkpoint::PageFilter>,
        merged_hints: Option<s3v_index::centroid_blocks::ClusterFilterHints>,
        bump_upgrade_revision: bool,
    ) {
        let Some(manifest) = snapshot.manifest.as_ref() else {
            return;
        };
        let key = CheckpointKey {
            index: index.clone(),
            schema: snapshot.schema.clone(),
            manifest: manifest.clone(),
        };
        let summary = CachedShardFilterSummary {
            packed: true,
            has_delta_overlay: false,
            has_packed_totals: true,
            empty_pages: false,
            aggregate_page_filter: page_filter,
            dedup_page_filters: None,
            merged_hints,
            l0_sidecar_seeded: false,
        };
        let charge = summary.charge();
        let _ = self
            .shard_filter_summaries
            .upsert_if(key, summary, charge, |_| true, || true);
        if bump_upgrade_revision {
            self.shard_hint_upgrades.record_upgrade(index);
        }
    }

    #[cfg(test)]
    pub(super) fn set_centroid_scoring_gate(&mut self, gate: CentroidScoringGate) {
        self.centroid_scoring_gate = Some(gate);
    }

    /// Cap summaries at one quarter of the WAL allocation. Decoded batches may use all remaining bytes.
    pub fn enable_wal_key_summaries(&mut self) {
        let allocation = self.wal.budget + self.live_wal.as_ref().map_or(0, |cache| cache.budget);
        if self.wal_key_summaries.is_none() && self.wal.budget != 0 && allocation >= 4 {
            let bytes = allocation / 4;
            let mut summaries =
                ReadCache::with_capacity(bytes, (bytes / 512).clamp(1, MAX_WAL_CACHE_ENTRIES));
            summaries.enable_fair_tenant_entries();
            if self.configured_budget > 0 {
                summaries.attach_byte_pool_with_class(
                    Arc::clone(&self.byte_pool),
                    super::read_cache::PoolEvictionTier::Bulk,
                    CacheClass::Wal,
                );
            }
            self.wal_key_summaries = Some(summaries);
            self.newest_first_keys = true;
            self.apply_per_tenant_budget();
        }
    }

    pub fn wal_key_summary_usage(&self) -> (usize, usize) {
        self.wal_key_summaries.as_ref().map_or((0, 0), |cache| {
            let summary_bytes = cache.bytes();
            debug_assert!(self.wal.bytes() <= self.wal.budget.saturating_sub(summary_bytes));
            (cache.len(), summary_bytes)
        })
    }

    pub fn enable_newest_first_keys(&mut self) {
        self.newest_first_keys = true;
    }

    /// Index already-verified live batches using at most half the existing WAL
    /// cache slice. The independent key-summary allowance is preserved.
    pub fn enable_verified_wal_decode_reuse(&mut self) {
        if self.live_wal.is_some() {
            return;
        }
        let directory_bytes = (self.wal.budget / 2).min(256 * 1024);
        if directory_bytes < 1024 {
            return;
        }
        let summary_bytes = self
            .wal_key_summaries
            .as_ref()
            .map_or(0, |summaries| summaries.bytes());
        self.wal.budget -= directory_bytes;
        {
            let _evict = self.wal.evict_lock.lock().expect("WAL batches evict");
            self.wal.evicting.store(true, SeqCst);
            let _reset = ResetEvictingFlag(&self.wal.evicting);
            self.wal.trim_to_locked(self.wal.budget - summary_bytes);
        }
        self.install_live_wal_directory(directory_bytes);
    }

    /// Use a metadata-only slice for encrypted reads. All decoded cache limits
    /// remain zero; live values are retained only by active reads.
    pub fn new_uncached_with_verified_wal_reuse(
        reader_budget_bytes: usize,
        factory: Arc<dyn ProtectedCheckpointFactory>,
        metrics: Arc<dyn SnapshotObserver>,
    ) -> Self {
        let mut cache = Self::new(0, factory, metrics);
        let bytes = (reader_budget_bytes / 16).min(128 * 1024);
        if bytes >= 1024 {
            cache.install_live_wal_directory(bytes);
            // If activated, flight keys use a second bounded slice of the same configured
            // budget. Together both metadata allocations use at most one eighth.
            cache.protected_replay_key_limit = bytes.min(reader_budget_bytes - bytes);
        }
        cache
    }

    fn install_live_wal_directory(&mut self, bytes: usize) {
        let mut live_wal =
            ReadCache::with_capacity(bytes, (bytes / 1024).clamp(1, MAX_WAL_CACHE_ENTRIES));
        if self.configured_budget > 0 {
            live_wal.attach_byte_pool_with_class(
                Arc::clone(&self.byte_pool),
                super::read_cache::PoolEvictionTier::Bulk,
                CacheClass::Wal,
            );
        }
        self.live_wal = Some(live_wal);
        self.apply_per_tenant_budget();
    }

    /// Directory entry count, charged metadata bytes and reserved cache slice.
    pub fn verified_wal_decode_directory_usage(&self) -> (usize, usize, usize) {
        self.live_wal.as_ref().map_or((0, 0, 0), |directory| {
            (directory.len(), directory.bytes(), directory.budget)
        })
    }

    /// Join exact foreground WAL reads before GET admission on a positive ordinary
    /// cache. Bind the flights to the same decoded-value owner as the participating reads.
    pub fn enable_verified_wal_decode_flights(
        &mut self,
        owner: SharedWalBatchBudget,
    ) -> Result<()> {
        self.enable_verified_wal_decode_flights_with_participants(owner, 16)
    }

    /// Join exact foreground WAL reads before GET admission with a caller-specified
    /// participant bound. Bind the flights to the same decoded-value owner as the reads.
    pub fn enable_verified_wal_decode_flights_with_participants(
        &mut self,
        owner: SharedWalBatchBudget,
        participants: usize,
    ) -> Result<()> {
        if participants == 0 {
            return Err(Error::Invalid(
                "WAL decode flight participants must be at least 1".into(),
            ));
        }
        if self.wal.budget == 0 || self.live_wal.is_none() {
            return Err(Error::Invalid(
                "WAL decode flights require ordinary verified WAL reuse".into(),
            ));
        }
        self.wal_decode_flights = Some((owner, Arc::new(Semaphore::new(participants))));
        Ok(())
    }

    /// Join full-vector replay only in protected, weak-only readers with the same live-value budget.
    pub fn enable_protected_same_cut_replay(&mut self, owner: SharedWalBatchBudget) -> Result<()> {
        if self.protected_replay_key_limit == 0 {
            return Err(Error::Invalid(
                "same-cut replay requires a protected weak-only reader".into(),
            ));
        }
        self.same_cut_replays = Some(same_cut_replay::SameCutReplays::new(
            owner,
            self.protected_replay_key_limit,
        ));
        Ok(())
    }

    /// Coalesce immutable WAL groups only while protected ANN readers own their values.
    pub fn enable_protected_ann_wal_sharing(&mut self, owner: SharedWalBatchBudget) -> Result<()> {
        self.enable_protected_ann_wal_group_slots(owner, DEFAULT_ANN_WAL_GROUP_SLOTS)
    }

    /// Publish each verified group to other active readers at this native-slot boundary.
    /// A smaller group uses the same directory byte limit and participant permits.
    pub fn enable_protected_ann_wal_group_slots(
        &mut self,
        owner: SharedWalBatchBudget,
        slots: u64,
    ) -> Result<()> {
        if !(1..=DEFAULT_ANN_WAL_GROUP_SLOTS).contains(&slots) {
            return Err(Error::Invalid(
                "protected ANN WAL groups require 1 to 16 slots".into(),
            ));
        }
        if self.protected_replay_key_limit == 0 {
            return Err(Error::Invalid(
                "ANN WAL sharing requires a protected weak-only reader".into(),
            ));
        }
        self.ann_wal_blocks = Some(ann_wal_blocks::AnnWalBlocks::new(
            owner,
            self.protected_replay_key_limit,
            slots,
        ));
        Ok(())
    }

    /// Prefetch inside an elected ANN loader only. Ordinary reads, group overflow
    /// and the logical reservation owner retain their existing policies.
    pub fn set_ann_wal_loader_width(&mut self, width: usize) -> Result<()> {
        self.ann_wal_blocks
            .as_mut()
            .ok_or_else(|| {
                Error::Invalid("ANN loader width requires protected WAL sharing".into())
            })?
            .set_loader_width(width)
    }

    /// Active participants, reachable shared maps, peak key charge and configured key limit.
    pub fn protected_same_cut_replay_usage(&self) -> (usize, usize, usize, usize) {
        self.same_cut_replays
            .as_ref()
            .map_or((0, 0, 0, 0), |replays| replays.usage())
    }

    /// Share only concurrent immutable WAL reads for this engine's storage context.
    pub fn enable_wal_read_sharing(&mut self) {
        self.wal_loads = Some(WalLoads {
            participants: Semaphore::new(16),
            fetch_slots: None,
            loads: Mutex::default(),
        });
    }

    /// Limit simultaneous foreground WAL initializers within this storage context.
    pub fn bound_shared_wal_fetches(&mut self, slots: NonZeroUsize) -> Result<()> {
        let loads = self
            .wal_loads
            .as_mut()
            .ok_or_else(|| Error::Invalid("WAL read sharing required".into()))?;
        if slots.get() > 16 {
            return Err(Error::Invalid("WAL fetch slots must be in 1..=16".into()));
        }
        loads.fetch_slots = Some(Semaphore::new(slots.get()));
        Ok(())
    }

    pub fn share_checkpoint_loads(&mut self, cache_pages: bool) {
        let reserved = if cache_pages {
            self.packed_manifests
                .budget
                .saturating_add(self.packed_pages.budget)
                .saturating_add(self.packed_point_records.budget)
                .min(self.checkpoints.budget)
        } else {
            self.packed_manifests.budget.min(self.checkpoints.budget)
        };
        let mut checkpoints = ReadCache::new(self.checkpoints.budget - reserved);
        if self.configured_budget > 0 {
            checkpoints.attach_byte_pool_with_class(
                Arc::clone(&self.byte_pool),
                super::read_cache::PoolEvictionTier::Bulk,
                CacheClass::PackedPages,
            );
        }
        self.checkpoints = checkpoints;
        self.cache_packed_pages = cache_pages;
        self.share_checkpoint_loads = true;
        self.apply_per_tenant_budget();
    }

    /// Cap how many resident bytes any single tenant may occupy across this cache.
    pub fn set_per_tenant_budget(&mut self, bytes: usize) {
        self.per_tenant_budget = Some(bytes);
        self.apply_per_tenant_budget();
    }

    fn apply_per_tenant_budget(&mut self) {
        let Some(bytes) = self.per_tenant_budget else {
            return;
        };
        let configured_budget = self.configured_budget;
        let disable_per_tenant = configured_budget > 0 && bytes >= configured_budget;
        let sub_cap = |sub_budget: usize| -> Option<usize> {
            if disable_per_tenant {
                return None;
            }
            Some(if bytes == 0 || sub_budget == 0 {
                0
            } else if configured_budget == 0 {
                bytes.min(sub_budget)
            } else {
                ((sub_budget as u128 * bytes as u128) / configured_budget as u128)
                    .min(sub_budget as u128) as usize
            })
        };
        let cap = sub_cap(self.checkpoints.budget);
        self.checkpoints.set_per_tenant_budget(cap);
        let cap = sub_cap(self.packed_manifests.budget);
        self.packed_manifests.set_per_tenant_budget(cap);
        let cap = sub_cap(self.packed_record_manifests.budget);
        self.packed_record_manifests.set_per_tenant_budget(cap);
        let cap = sub_cap(self.packed_pages.budget);
        self.packed_pages.set_per_tenant_budget(cap);
        let cap = sub_cap(self.packed_point_records.budget);
        self.packed_point_records.set_per_tenant_budget(cap);
        let cap = sub_cap(self.centroids.budget);
        self.centroids.set_per_tenant_budget(cap);
        let cap = sub_cap(self.centroid_directories.budget);
        self.centroid_directories.set_per_tenant_budget(cap);
        let cap = sub_cap(self.shard_filter_summaries.budget);
        self.shard_filter_summaries.set_per_tenant_budget(cap);
        let cap = sub_cap(self.l0_filter_summaries.budget);
        self.l0_filter_summaries.set_per_tenant_budget(cap);
        let cap = sub_cap(self.centroid_pages.budget);
        self.centroid_pages.set_per_tenant_budget(cap);
        let cap = sub_cap(self.compact_candidates.budget);
        self.compact_candidates.set_per_tenant_budget(cap);
        let cap = sub_cap(self.compact_rerank_pages.budget);
        self.compact_rerank_pages.set_per_tenant_budget(cap);
        let l1_cap_base = (self.configured_budget / 6).min(self.hierarchical_l1_partitions.budget);
        let cap = sub_cap(l1_cap_base);
        self.hierarchical_l1_partitions.set_per_tenant_budget(cap);
        let cap = sub_cap(self.posting_filters.budget);
        self.posting_filters.set_per_tenant_budget(cap);
        let cap = sub_cap(self.delta_overlays.budget);
        self.delta_overlays.set_per_tenant_budget(cap);
        let cap = sub_cap(self.filtered_pages.budget);
        self.filtered_pages.set_per_tenant_budget(cap);
        let cap = sub_cap(self.wal.budget);
        self.wal.set_per_tenant_budget(cap);
        if let Some(summaries) = &mut self.wal_key_summaries {
            let cap = sub_cap(summaries.budget);
            summaries.set_per_tenant_budget(cap);
        }
        if let Some(live_wal) = &mut self.live_wal {
            let cap = sub_cap(live_wal.budget);
            live_wal.set_per_tenant_budget(cap);
        }
        if let Some(replayed) = &mut self.replayed {
            let cap = sub_cap(replayed.budget);
            replayed.set_per_tenant_budget(cap);
        }
    }

    pub fn columnar_rerank_indexes(&self) -> &ColumnarRerankIndexCache {
        &self.columnar_rerank_indexes
    }

    /// Record completed selective/sparse read work for `key` so subsequent full-page
    /// promotion decisions can weigh accrued sparse S3 RTT/decrypt work against full load cost.
    pub(crate) fn record_compact_rerank_sparse_read(
        &self,
        key: CheckpointPageKey,
        encoded_page_bytes: u64,
        decoded_resident_bytes: usize,
        sparse_get_count: u64,
        sparse_plaintext_bytes: u64,
    ) {
        let current_epoch = self.byte_pool.policy().epoch() as u32;
        self.rerank_promotion_history.record_sparse_read(
            key,
            encoded_page_bytes,
            decoded_resident_bytes,
            sparse_get_count,
            sparse_plaintext_bytes,
            current_epoch,
        );
    }

    /// Cost-based admission for full-page promotion of a selective-range-capable rerank page.
    /// Compares decayed accrued sparse read cost + anticipated sparse cost against estimated
    /// full load cost + pressure-adjusted displacement cost + hysteresis margin, subject to
    /// cooldown after a prior promotion attempt and pool/class headroom limits.
    pub(crate) fn admit_compact_rerank_full_load_cost(
        &self,
        key: CheckpointPageKey,
        encoded_page_bytes: u64,
        decoded_resident_bytes: usize,
        anticipated_sparse_gets: u64,
        anticipated_sparse_bytes: u64,
        is_colocated: bool,
    ) -> bool {
        let policy = self.byte_pool.policy();
        let current_epoch = policy.epoch() as u32;
        let rerank_resident_bytes = policy.class_resident_bytes(CacheClass::CompactRerank);
        let rerank_floor = policy.rerank_floor();
        match self.rerank_promotion_history.admit_full_load_cost(
            &key,
            encoded_page_bytes,
            decoded_resident_bytes,
            anticipated_sparse_gets,
            anticipated_sparse_bytes,
            is_colocated,
            current_epoch,
            self.byte_pool.limit(),
            self.byte_pool.used_bytes(),
            rerank_resident_bytes,
            rerank_floor,
            self.compact_rerank_pages.budget,
            self.compact_rerank_pages.per_tenant_budget,
        ) {
            RerankAdmissionDecision::Admitted => true,
            RerankAdmissionDecision::DeferredNotHotEnough => false,
            RerankAdmissionDecision::RejectedByPoolPressure => {
                let charge = decoded_resident_bytes
                    .max(usize::try_from(encoded_page_bytes).unwrap_or(usize::MAX));
                self.compact_rerank_pages
                    .record_external_policy_rejection(&key, charge);
                false
            }
        }
    }

    /// Pressure-aware admission compatibility shim for selective-range-capable rerank pages,
    /// delegating to [`Self::admit_compact_rerank_full_load_cost`].
    #[cfg(test)]
    pub(crate) fn admit_compact_rerank_full_load(&self, key: &CheckpointPageKey) -> bool {
        const COMPAT_ENCODED_PAGE_BYTES: u64 = 64 * 1024;
        const COMPAT_SPARSE_GETS: u64 = 1;
        const COMPAT_SPARSE_BYTES: u64 = 8 * 1024;
        if self.admit_compact_rerank_full_load_cost(
            key.clone(),
            COMPAT_ENCODED_PAGE_BYTES,
            0,
            COMPAT_SPARSE_GETS,
            COMPAT_SPARSE_BYTES,
            false,
        ) {
            true
        } else {
            self.record_compact_rerank_sparse_read(
                key.clone(),
                COMPAT_ENCODED_PAGE_BYTES,
                0,
                COMPAT_SPARSE_GETS,
                COMPAT_SPARSE_BYTES,
            );
            false
        }
    }

    pub fn set_backend_capacity_classifier(
        &mut self,
        classifier: fn(&(dyn std::error::Error + Send + Sync + 'static)) -> bool,
    ) {
        self.backend_capacity_classifier = Some(classifier);
    }

    pub fn set_backend_failure_classifier(
        &mut self,
        classifier: fn(&(dyn std::error::Error + Send + Sync + 'static)) -> HydrationFailureReason,
    ) {
        self.backend_failure_classifier = Some(classifier);
    }

    pub(super) fn intern_checkpoint_key(&self, key: &CheckpointKey) -> Arc<CheckpointKey> {
        self.checkpoint_key_interner.intern(key)
    }

    #[inline]
    pub(super) fn observe_posting_filter_lookup(
        &self,
        source: &'static str,
        outcome: &'static str,
    ) {
        self.metrics.observe_posting_filter_lookup(source, outcome);
    }

    #[cfg(test)]
    pub(super) fn observe_hydration_result<T>(&self, result: Result<T>) -> Result<T> {
        self.observe_hydration_result_at(HydrationStage::Checkpoint, result)
    }

    fn observe_hydration_error_at(&self, stage: HydrationStage, err: &Error) {
        let reason = match err {
            Error::Capacity(_) => Some(HydrationFailureReason::Capacity),
            Error::Corrupt(_) => Some(HydrationFailureReason::Corrupt),
            Error::Dependency(msg) => Some(if is_worker_failure_message(msg) {
                HydrationFailureReason::WorkerError
            } else {
                HydrationFailureReason::Dependency
            }),
            Error::Backend(src) => {
                if matches!(
                    src.downcast_ref::<s3v_format::layout::LayoutError>(),
                    Some(s3v_format::layout::LayoutError::Capacity(_))
                ) || self
                    .backend_capacity_classifier
                    .is_some_and(|is_capacity| is_capacity(src.as_ref()))
                {
                    Some(HydrationFailureReason::Capacity)
                } else if let Some(classify) = self.backend_failure_classifier {
                    Some(classify(src.as_ref()))
                } else if matches!(
                    src.downcast_ref::<s3v_format::layout::LayoutError>(),
                    Some(s3v_format::layout::LayoutError::Corrupt(_))
                ) {
                    Some(HydrationFailureReason::Corrupt)
                } else if is_throttle_error_text(src.as_ref()) {
                    Some(HydrationFailureReason::S3Throttle)
                } else {
                    Some(HydrationFailureReason::BackendError)
                }
            }
            _ => None,
        };
        if let Some(reason) = reason {
            self.hydration_failures.record(stage, reason);
            if reason == HydrationFailureReason::Capacity {
                let class = match stage {
                    HydrationStage::CompactCandidate => Some(CacheClass::CompactCandidates),
                    HydrationStage::CompactRerank => Some(CacheClass::CompactRerank),
                    HydrationStage::HierarchicalL1 => Some(CacheClass::HierarchicalL1),
                    HydrationStage::PostingFilter => Some(CacheClass::PostingFilters),
                    HydrationStage::Checkpoint
                    | HydrationStage::Manifest
                    | HydrationStage::PackedPage
                    | HydrationStage::CentroidDir
                    | HydrationStage::CentroidPage
                    | HydrationStage::DeltaOverlay => None,
                };
                if let Some(class) = class {
                    self.byte_pool.policy().record_hydration_pressure(class);
                }
            }
        }
    }

    pub(super) fn observe_hydration_result_at<T>(
        &self,
        stage: HydrationStage,
        result: Result<T>,
    ) -> Result<T> {
        if let Err(err) = &result {
            self.observe_hydration_error_at(stage, err);
        }
        result
    }

    pub(super) fn checkout_compact_wave_scratch(
        &self,
        encoding: s3v_index::Encoding,
        enable_tables: bool,
        dimension: usize,
    ) -> compact_search::CompactWaveScratch {
        let popped = {
            let mut pool = self.compact_wave_scratch.lock();
            pool.pop().inspect(|scratch| {
                self.compact_wave_scratch_bytes
                    .fetch_sub(scratch.retained_bytes(), Release);
            })
        };
        match popped {
            Some(mut scratch) => {
                scratch.prepare_for_search(encoding, enable_tables, dimension);
                scratch
            }
            None => compact_search::CompactWaveScratch::new(encoding, enable_tables, dimension),
        }
    }

    pub(super) fn checkin_compact_wave_scratch(
        &self,
        mut scratch: compact_search::CompactWaveScratch,
    ) {
        if !scratch.clear_for_pool(
            MAX_POOLED_SCRATCH_F32_CAP,
            MAX_POOLED_SCRATCH_TARGETS_CAP,
            MAX_POOLED_SCRATCH_RANKED_CAP,
        ) {
            return;
        }
        let limit = self.byte_pool.limit();
        if limit > 0 && self.byte_pool.used_bytes() >= limit.saturating_sub(limit / 8) {
            return;
        }
        let mut pool = self.compact_wave_scratch.lock();
        let incoming = scratch.retained_bytes();
        let current = self.compact_wave_scratch_bytes.load(Acquire);
        if pool.len() < MAX_COMPACT_WAVE_SCRATCH_POOL
            && current.saturating_add(incoming) <= COMPACT_WAVE_SCRATCH_BUDGET_BYTES
        {
            self.compact_wave_scratch_bytes.fetch_add(incoming, Release);
            pool.push(scratch);
        }
    }

    /// Evict all cached entries belonging to `tenant` across all resident caches.
    pub fn evict_tenant(&self, tenant: &str) -> usize {
        self.eviction_generation
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        let mut evicted = 0;
        self.rerank_promotion_history.evict_tenant(tenant);
        evicted += self.checkpoints.evict_tenant(tenant);
        evicted += self.packed_manifests.evict_tenant(tenant);
        evicted += self.packed_record_manifests.evict_tenant(tenant);
        evicted += self.packed_pages.evict_tenant(tenant);
        evicted += self.packed_point_records.evict_tenant(tenant);
        evicted += self.centroids.evict_tenant(tenant);
        evicted += self.centroid_directories.evict_tenant(tenant);
        evicted += self.centroid_pages.evict_tenant(tenant);
        evicted += self.compact_candidates.evict_tenant(tenant);
        evicted += self.compact_rerank_pages.evict_tenant(tenant);
        evicted += self.columnar_rerank_indexes.evict_tenant(tenant);
        evicted += self.hierarchical_l1_partitions.evict_tenant(tenant);
        evicted += self.posting_filters.evict_tenant(tenant);
        evicted += self.delta_overlays.evict_tenant(tenant);
        evicted += self.filtered_pages.evict_tenant(tenant);
        evicted += self.wal.evict_tenant(tenant);
        if let Some(summaries) = &self.wal_key_summaries {
            evicted += summaries.evict_tenant(tenant);
        }
        if let Some(live_wal) = &self.live_wal {
            evicted += live_wal.evict_tenant(tenant);
        }
        if let Some(replayed) = &self.replayed {
            evicted += replayed.evict_tenant(tenant);
        }
        #[cfg(test)]
        if let Some(hook) = &self.after_source_evict_hook {
            hook();
        }
        // Bump generation before clearing L0 summaries so in-flight source readers
        // cannot repopulate L0s, then bump again before clearing shard summaries so
        // no concurrent L0->shard upgrade can survive after eviction returns.
        self.eviction_generation
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        evicted += self.l0_filter_summaries.evict_tenant(tenant);
        #[cfg(test)]
        if let Some(hook) = &self.after_l0_summary_evict_hook {
            hook();
        }
        self.eviction_generation
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        evicted += self.shard_filter_summaries.evict_tenant(tenant);
        self.checkpoint_key_interner.prune();
        evicted
    }

    /// Evict all cached entries belonging to index `id` across all resident caches.
    pub fn evict_index(&self, id: &IndexId) -> usize {
        self.eviction_generation
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        let mut evicted = 0;
        self.rerank_promotion_history.evict_index(id);
        evicted += self.checkpoints.evict_index(id);
        evicted += self.packed_manifests.evict_index(id);
        evicted += self.packed_record_manifests.evict_index(id);
        evicted += self.packed_pages.evict_index(id);
        evicted += self.packed_point_records.evict_index(id);
        evicted += self.centroids.evict_index(id);
        evicted += self.centroid_directories.evict_index(id);
        evicted += self.centroid_pages.evict_index(id);
        evicted += self.compact_candidates.evict_index(id);
        evicted += self.compact_rerank_pages.evict_index(id);
        evicted += self.columnar_rerank_indexes.evict_index(id);
        evicted += self.hierarchical_l1_partitions.evict_index(id);
        evicted += self.posting_filters.evict_index(id);
        evicted += self.delta_overlays.evict_index(id);
        evicted += self.filtered_pages.evict_index(id);
        evicted += self.wal.evict_index(id);
        if let Some(summaries) = &self.wal_key_summaries {
            evicted += summaries.evict_index(id);
        }
        if let Some(live_wal) = &self.live_wal {
            evicted += live_wal.evict_index(id);
        }
        if let Some(replayed) = &self.replayed {
            evicted += replayed.evict_index(id);
        }
        #[cfg(test)]
        if let Some(hook) = &self.after_source_evict_hook {
            hook();
        }
        // Bump generation before clearing L0 summaries so in-flight source readers
        // cannot repopulate L0s, then bump again before clearing shard summaries so
        // no concurrent L0->shard upgrade can survive after eviction returns.
        self.eviction_generation
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        evicted += self.l0_filter_summaries.evict_index(id);
        #[cfg(test)]
        if let Some(hook) = &self.after_l0_summary_evict_hook {
            hook();
        }
        self.eviction_generation
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        evicted += self.shard_filter_summaries.evict_index(id);
        self.checkpoint_key_interner.prune();
        evicted
    }

    /// Evict all cached entries belonging to any index in `ids` with a single pass per cache.
    pub fn evict_indexes(&self, ids: &std::collections::HashSet<&IndexId>) -> usize {
        if ids.is_empty() {
            return 0;
        }
        self.eviction_generation
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        let mut evicted = 0;
        self.rerank_promotion_history.evict_indexes(ids);
        evicted += self.checkpoints.evict_indexes(ids);
        evicted += self.packed_manifests.evict_indexes(ids);
        evicted += self.packed_record_manifests.evict_indexes(ids);
        evicted += self.packed_pages.evict_indexes(ids);
        evicted += self.packed_point_records.evict_indexes(ids);
        evicted += self.centroids.evict_indexes(ids);
        evicted += self.centroid_directories.evict_indexes(ids);
        evicted += self.centroid_pages.evict_indexes(ids);
        evicted += self.compact_candidates.evict_indexes(ids);
        evicted += self.compact_rerank_pages.evict_indexes(ids);
        evicted += self.columnar_rerank_indexes.evict_indexes(ids);
        evicted += self.hierarchical_l1_partitions.evict_indexes(ids);
        evicted += self.posting_filters.evict_indexes(ids);
        evicted += self.delta_overlays.evict_indexes(ids);
        evicted += self.filtered_pages.evict_indexes(ids);
        evicted += self.wal.evict_indexes(ids);
        if let Some(summaries) = &self.wal_key_summaries {
            evicted += summaries.evict_indexes(ids);
        }
        if let Some(live_wal) = &self.live_wal {
            evicted += live_wal.evict_indexes(ids);
        }
        if let Some(replayed) = &self.replayed {
            evicted += replayed.evict_indexes(ids);
        }
        #[cfg(test)]
        if let Some(hook) = &self.after_source_evict_hook {
            hook();
        }
        // Bump generation before clearing L0 summaries so in-flight source readers
        // cannot repopulate L0s, then bump again before clearing shard summaries so
        // no concurrent L0->shard upgrade can survive after eviction returns.
        self.eviction_generation
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        evicted += self.l0_filter_summaries.evict_indexes(ids);
        #[cfg(test)]
        if let Some(hook) = &self.after_l0_summary_evict_hook {
            hook();
        }
        self.eviction_generation
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        evicted += self.shard_filter_summaries.evict_indexes(ids);
        self.checkpoint_key_interner.prune();
        evicted
    }

    pub(super) async fn filtered_page(
        &self,
        store: SnapshotReadRef<'_>,
        checkpoint_key: &CheckpointKey,
        checkpoint: &dyn ProtectedCheckpointView,
        ordinal: usize,
        filter: &s3v_filter::Filter,
        filter_key: &Arc<str>,
    ) -> Result<TrackedArc<FilteredPage>> {
        let CanonicalPageIdentity {
            object,
            watermark,
            first,
            last,
            bytes,
            summary,
        } = checkpoint.page_identity(ordinal);
        let key = FilteredPageKey {
            index: checkpoint_key.index.clone(),
            object: object.into_owned(),
            schema: checkpoint_key.schema.clone(),
            watermark,
            first: first.into(),
            last: last.into(),
            bytes,
            summary,
            filter: filter_key.clone(),
        };
        if let Some(page) = self.filtered_pages.get(&key) {
            self.metrics.observe_filtered_page_lookup(true);
            return Ok(page);
        }
        let _read = self
            .filtered_reads
            .acquire()
            .await
            .expect("cache owns semaphore");
        if let Some(page) = self.filtered_pages.get(&key) {
            self.metrics.observe_filtered_page_lookup(true);
            return Ok(page);
        }
        self.metrics.observe_filtered_page_lookup(false);
        let page = if self.cache_packed_pages {
            Some(
                self.packed_page(store, checkpoint_key, checkpoint, ordinal)
                    .await?,
            )
        } else {
            None
        };
        let (sequences, records) = match page {
            Some(page) => {
                let sequences: Vec<_> = page.values().map(|record| record.sequence).collect();
                let records = if Arc::strong_count(page.as_arc()) == 1 {
                    let mut records = page.unwrap_or_clone();
                    records
                        .retain(|_, record| s3v_filter::matches(filter, &record.document.metadata));
                    records
                } else {
                    page.iter()
                        .filter(|(_, record)| {
                            s3v_filter::matches(filter, &record.document.metadata)
                        })
                        .map(|(key, record)| (key.clone(), record.clone()))
                        .collect()
                };
                (sequences, records)
            }
            None => {
                let mut records = checkpoint.read_page(store, ordinal).await?;
                let sequences: Vec<_> = records.values().map(|record| record.sequence).collect();
                records.retain(|_, record| s3v_filter::matches(filter, &record.document.metadata));
                (sequences, records)
            }
        };
        let charge = 1024
            + key.index.tenant.capacity()
            + key.index.index.capacity()
            + key.object.key.capacity()
            + key.first.capacity()
            + key.last.capacity()
            + filter_key.len()
            + sequences.capacity() * size_of::<u64>()
            + records.values().map(record_charge).sum::<usize>();
        Ok(self.filtered_pages.remember(
            key,
            FilteredPage {
                records: Arc::new(records),
                sequences,
            },
            charge,
        ))
    }

    pub(super) async fn load_tracked(
        &self,
        store: SnapshotReadRef<'_>,
        key: CheckpointKey,
    ) -> Result<TrackedArc<Records>> {
        if let Some(records) = self.checkpoints.get(&key) {
            return Ok(records);
        }
        if !self.share_checkpoint_loads {
            return self.observe_hydration_result_at(
                HydrationStage::Checkpoint,
                self.fetch_checkpoint(store, key).await,
            );
        }
        self.observe_hydration_result_at(
            HydrationStage::Checkpoint,
            self.checkpoint_loads
                .get_or_init(
                    key.clone(),
                    || self.metrics.observe_checkpoint_load("overlap"),
                    self.fetch_checkpoint(store, key),
                )
                .await,
        )
    }

    pub async fn load(
        &self,
        store: SnapshotReadRef<'_>,
        key: CheckpointKey,
    ) -> Result<TrackedArc<Records>> {
        self.load_tracked(store, key).await
    }

    async fn open_packed(
        &self,
        store: SnapshotReadRef<'_>,
        key: &CheckpointKey,
    ) -> Result<Option<ProtectedView>> {
        let view = self
            .factory
            .open_canonical_view(store, &key.index, &key.schema, &key.manifest)
            .await?;
        Ok(view.packed().then_some(view))
    }

    async fn open_packed_records(
        &self,
        store: SnapshotReadRef<'_>,
        key: &CheckpointKey,
    ) -> Result<Option<ProtectedView>> {
        let view = self
            .factory
            .open_record_view(store, &key.index, &key.schema, &key.manifest)
            .await?;
        Ok(view.packed().then_some(view))
    }

    pub(super) async fn packed_manifest_tracked(
        &self,
        store: SnapshotReadRef<'_>,
        key: CheckpointKey,
    ) -> Result<TrackedArc<Option<ProtectedView>>> {
        if self.share_checkpoint_loads
            && let Some(directory) = self.centroid_directories.get(&key)
        {
            return Ok(packed_manifest_from_directory(&directory));
        }
        if let Some(manifest) = self.packed_manifests.get(&key) {
            return Ok(manifest);
        }
        if !self.share_checkpoint_loads {
            return self
                .observe_hydration_result_at(
                    HydrationStage::Manifest,
                    async {
                        let hydration = self
                            .cold_hydration
                            .acquire_metadata(key.manifest.object.bytes as usize)
                            .await?;
                        let (_sem, budgeted) = self.cold_hydration.wrap_store(
                            hydration,
                            store,
                            &key.manifest.object,
                            true,
                        );
                        self.metrics
                            .observe_checkpoint_load("packed_manifest_fetch");
                        self.open_packed(&budgeted, &key).await
                    }
                    .await,
                )
                .map(TrackedArc::untracked);
        }
        let (flight, _lease) = Box::pin(self.open_canonical_manifest_shared(store, &key)).await?;
        Ok(self.publish_packed_manifest_from_flight(&key, &flight))
    }

    pub async fn packed_manifest(
        &self,
        store: SnapshotReadRef<'_>,
        key: CheckpointKey,
    ) -> Result<TrackedArc<Option<ProtectedView>>> {
        self.packed_manifest_tracked(store, key).await
    }

    pub(super) async fn packed_record_manifest_tracked(
        &self,
        store: SnapshotReadRef<'_>,
        key: CheckpointKey,
    ) -> Result<TrackedArc<Option<ProtectedView>>> {
        if self.share_checkpoint_loads
            && let Some(directory) = self.centroid_directories.get(&key)
        {
            return Ok(packed_manifest_from_directory(&directory));
        }
        if let Some(manifest) = self.packed_manifests.get(&key) {
            return Ok(manifest);
        }
        if let Some(manifest) = self.packed_record_manifests.get(&key) {
            return Ok(manifest);
        }
        if !self.share_checkpoint_loads {
            return self
                .observe_hydration_result_at(
                    HydrationStage::Manifest,
                    async {
                        let hydration = self
                            .cold_hydration
                            .acquire_metadata(key.manifest.object.bytes as usize)
                            .await?;
                        let (_sem, budgeted) = self.cold_hydration.wrap_store(
                            hydration,
                            store,
                            &key.manifest.object,
                            true,
                        );
                        self.metrics
                            .observe_checkpoint_load("packed_manifest_fetch");
                        self.open_packed_records(&budgeted, &key).await
                    }
                    .await,
                )
                .map(TrackedArc::untracked);
        }
        let fetch = async {
            if let Some(directory) = self.centroid_directories.get(&key) {
                return Ok(packed_manifest_from_directory(&directory));
            }
            if let Some(manifest) = self.packed_manifests.get(&key) {
                return Ok(manifest);
            }
            if let Some(manifest) = self.packed_record_manifests.get(&key) {
                return Ok(manifest);
            }
            let gen_before = self.eviction_generation.load(Acquire);
            let result = self.observe_hydration_result_at(
                HydrationStage::Manifest,
                async {
                    let hydration = self
                        .cold_hydration
                        .acquire_metadata(key.manifest.object.bytes as usize)
                        .await?;
                    let (_sem, budgeted) = self.cold_hydration.wrap_store(
                        hydration,
                        store,
                        &key.manifest.object,
                        true,
                    );
                    self.metrics
                        .observe_checkpoint_load("packed_manifest_fetch");
                    self.open_packed_records(&budgeted, &key).await
                }
                .await,
            )?;
            let charge = result
                .as_ref()
                .map_or(1024, |view| view.resident_bytes_estimate())
                .max(1024 + 4 * key.manifest.object.bytes as usize);
            let _pub_guard = self.packed_manifest_publish_lock.lock();
            if let Some(directory) = self.centroid_directories.get(&key) {
                return Ok(packed_manifest_from_directory(&directory));
            }
            if let Some(canonical) = self.packed_manifests.get(&key) {
                return Ok(canonical);
            }
            #[cfg(test)]
            if let Some(hook) = &self.after_record_canonical_check_hook {
                hook();
            }
            let still_valid = || self.eviction_generation.load(Acquire) == gen_before;
            Ok(self
                .packed_record_manifests
                .remember_if(key.clone(), result, charge, still_valid))
        };
        self.packed_manifest_loads
            .get_or_init_observed(
                key.clone(),
                || {
                    self.metrics
                        .observe_checkpoint_load("packed_manifest_overlap")
                },
                |err| self.observe_hydration_error_at(HydrationStage::Manifest, err),
                fetch,
            )
            .await
    }

    pub async fn packed_record_manifest(
        &self,
        store: SnapshotReadRef<'_>,
        key: CheckpointKey,
    ) -> Result<TrackedArc<Option<ProtectedView>>> {
        self.packed_record_manifest_tracked(store, key).await
    }

    #[cfg(test)]
    pub(super) async fn canonical_view_for_planning(
        &self,
        store: SnapshotReadRef<'_>,
        key: &CheckpointKey,
    ) -> Result<ProtectedView> {
        self.canonical_view_for_planning_at_gen(store, key)
            .await
            .map(|(view, _)| view.as_ref().clone())
    }

    pub(super) async fn canonical_view_for_planning_at_gen(
        &self,
        store: SnapshotReadRef<'_>,
        key: &CheckpointKey,
    ) -> Result<(TrackedArc<ProtectedView>, u64)> {
        let gen_before_fast = self.eviction_generation.load(Acquire);
        if let Some(directory) = self.centroid_directories.get(key) {
            return Ok((directory, gen_before_fast));
        }
        if let Some(manifest) = self.packed_manifests.get(key) {
            if manifest.as_ref().is_some() {
                let view = manifest.map_sharing_guard(|opt| {
                    opt.as_ref()
                        .expect("packed manifest checked Some above")
                        .clone()
                });
                return Ok((view, gen_before_fast));
            }
            return self
                .centroid_directory_from_view_at_gen_with_gen(store, key, None, None)
                .await;
        }
        if !self.share_checkpoint_loads {
            return self
                .open_canonical_manifest_shared(store, key)
                .await
                .map(|(flight, _)| (TrackedArc::untracked(flight.view), flight.gen_before));
        }
        let (flight, _lease) = Box::pin(self.open_canonical_manifest_shared(store, key)).await?;
        let published = self.publish_packed_manifest_from_flight(key, &flight);
        if flight.view.packed() {
            let tracked = if published.as_ref().is_some() {
                published.map_sharing_guard(|opt| {
                    opt.as_ref()
                        .expect("published packed manifest checked Some above")
                        .clone()
                })
            } else {
                TrackedArc::untracked(flight.view)
            };
            Ok((tracked, flight.gen_before))
        } else {
            Box::pin(self.centroid_directory_from_view_at_gen_with_gen(
                store,
                key,
                Some((flight.view.clone(), flight.gen_before)),
                Some(FallbackManifestSource::Flight(&flight)),
            ))
            .await
        }
    }

    pub(super) fn cached_packed_page(
        &self,
        key: &CheckpointKey,
        checkpoint: &dyn ProtectedCheckpointView,
        ordinal: usize,
    ) -> Option<TrackedArc<Records>> {
        let page = checkpoint.page_identity(ordinal);
        self.packed_pages.get_ref(&CheckpointPageKeyRef {
            checkpoint: key,
            object: page.object.as_ref(),
        })
    }

    pub(super) async fn packed_page_keys(
        &self,
        store: SnapshotReadRef<'_>,
        key: &CheckpointKey,
        checkpoint: &dyn ProtectedCheckpointView,
        ordinal: usize,
        keys: &std::collections::BTreeSet<&str>,
    ) -> Result<TrackedArc<Records>> {
        if let Some(page) = self.cached_packed_page(key, checkpoint, ordinal) {
            return Ok(page);
        }
        if !self.cache_packed_pages {
            self.metrics.observe_checkpoint_load("packed_page_fetch");
            return checkpoint
                .read_page_keys(store, ordinal, keys)
                .await
                .map(TrackedArc::untracked);
        }
        if keys.len() > MAX_POINT_RECORD_CACHE_KEYS || self.packed_point_records.budget == 0 {
            return self.packed_page(store, key, checkpoint, ordinal).await;
        }
        let page = checkpoint.page_identity(ordinal);
        let object = page.object.as_ref();
        let mut records = Records::new();
        let mut missing = std::collections::BTreeSet::new();
        for &record_key in keys {
            let lookup = CheckpointPointKeyRef {
                checkpoint: key,
                object,
                key: record_key,
            };
            if let Some(entry) = self.packed_point_records.get_ref(&lookup) {
                if let Some(doc) = &*entry {
                    records.insert(doc.document.key.clone(), doc.as_ref().clone());
                }
            } else {
                missing.insert(record_key);
            }
        }
        if missing.is_empty() {
            return Ok(TrackedArc::untracked(records));
        }
        self.metrics.observe_checkpoint_load("packed_page_fetch");
        let mut fetched = checkpoint.read_page_keys(store, ordinal, &missing).await?;
        for record_key in missing {
            let doc = fetched.remove(record_key).map(Arc::new);
            let charge = doc.as_deref().map_or(256 + record_key.len(), |d| {
                256 + record_key.len() + record_charge(d)
            });
            let cached = self.packed_point_records.remember(
                CheckpointPointKey {
                    checkpoint: key.clone(),
                    object: object.clone(),
                    key: record_key.into(),
                },
                doc,
                charge,
            );
            if let Some(doc) = &*cached {
                records.insert(doc.document.key.clone(), doc.as_ref().clone());
            }
        }
        Ok(TrackedArc::untracked(records))
    }

    pub async fn packed_page(
        &self,
        store: SnapshotReadRef<'_>,
        key: &CheckpointKey,
        checkpoint: &dyn ProtectedCheckpointView,
        ordinal: usize,
    ) -> Result<TrackedArc<Records>> {
        let page = checkpoint.page_identity(ordinal);
        if let Some(cached_page) = self.packed_pages.get_ref(&CheckpointPageKeyRef {
            checkpoint: key,
            object: page.object.as_ref(),
        }) {
            return Ok(cached_page);
        }
        if !self.cache_packed_pages && !self.share_checkpoint_loads {
            return self
                .observe_hydration_result_at(
                    HydrationStage::PackedPage,
                    async {
                        let _hydration = self
                            .cold_hydration
                            .acquire_leader(page.object.bytes as usize)
                            .await?;
                        self.metrics.observe_checkpoint_load("packed_page_fetch");
                        checkpoint.read_page(store, ordinal).await
                    }
                    .await,
                )
                .map(TrackedArc::untracked);
        }
        let page_key = CheckpointPageKey {
            checkpoint: self.intern_checkpoint_key(key),
            object: page.object.into_owned(),
        };
        self.observe_hydration_result_at(
            HydrationStage::PackedPage,
            self.packed_page_loads
                .get_or_init(
                    page_key.clone(),
                    || self.metrics.observe_checkpoint_load("packed_page_overlap"),
                    async {
                        if self.cache_packed_pages
                            && let Some(page) = self.packed_pages.get(&page_key)
                        {
                            return Ok(page);
                        }
                        let _hydration = self
                            .cold_hydration
                            .acquire_leader(page_key.object.bytes as usize)
                            .await?;
                        self.metrics.observe_checkpoint_load("packed_page_fetch");
                        let records = checkpoint.read_page(store, ordinal).await?;
                        if !self.cache_packed_pages {
                            return Ok::<_, Error>(TrackedArc::untracked(records));
                        }
                        let charge = 1024
                            + page_key.object.bytes as usize
                            + records.values().map(record_charge).sum::<usize>();
                        Ok::<_, Error>(self.packed_pages.remember(page_key, records, charge))
                    },
                )
                .await,
        )
    }

    async fn fetch_checkpoint(
        &self,
        store: SnapshotReadRef<'_>,
        key: CheckpointKey,
    ) -> Result<TrackedArc<Records>> {
        if let Some(records) = self.checkpoints.get(&key) {
            return Ok(records);
        }
        let hydration = self
            .cold_hydration
            .acquire_leader(key.manifest.object.bytes as usize)
            .await?;
        let (_sem, budgeted) =
            self.cold_hydration
                .wrap_store(hydration, store, &key.manifest.object, false);
        self.metrics.observe_checkpoint_load("fetch");
        let (records, encoded_bytes) = self
            .factory
            .records(&budgeted, &key.index, &key.schema, &key.manifest)
            .await?;
        // Charge encoded bytes plus estimated decoded allocation overhead.
        let charge = 1024 + encoded_bytes as usize * 4 + records.len() * 512;
        Ok(self.checkpoints.remember(key, records, charge))
    }

    /// Prewarm handle sharing only the centroid directory cache.
    pub fn prewarmer(&self) -> Option<SnapshotPrewarmer> {
        (self.configured_budget > 0 && self.centroid_directories.budget > 0).then(|| {
            SnapshotPrewarmer {
                factory: Arc::clone(&self.factory),
                centroid_directories: self.centroid_directories.clone(),
                shard_filter_summaries: self.shard_filter_summaries.clone(),
                shard_hint_upgrades: Arc::clone(&self.shard_hint_upgrades),
                packed_manifests: self.packed_manifests.clone(),
                packed_record_manifests: self.packed_record_manifests.clone(),
                packed_manifest_publish_lock: Arc::clone(&self.packed_manifest_publish_lock),
                share_checkpoint_loads: self.share_checkpoint_loads,
            }
        })
    }

    #[cfg(test)]
    pub(super) fn eviction_generation(&self) -> u64 {
        self.eviction_generation.load(Acquire)
    }

    pub(super) async fn centroid_directory_tracked(
        &self,
        store: SnapshotReadRef<'_>,
        key: &CheckpointKey,
    ) -> Result<TrackedArc<ProtectedView>> {
        self.centroid_directory_from_view_at_gen(store, key, None)
            .await
    }

    pub async fn centroid_directory(
        &self,
        store: SnapshotReadRef<'_>,
        key: &CheckpointKey,
    ) -> Result<TrackedArc<ProtectedView>> {
        self.centroid_directory_from_view_at_gen(store, key, None)
            .await
    }

    pub(super) fn cached_centroid_directory(
        &self,
        key: &CheckpointKey,
    ) -> Option<TrackedArc<ProtectedView>> {
        self.centroid_directories.get(key)
    }

    pub(super) async fn open_canonical_manifest_shared(
        &self,
        store: SnapshotReadRef<'_>,
        key: &CheckpointKey,
    ) -> Result<(
        CanonicalManifestFlightResult,
        Option<super::flights::FlightLease<CanonicalManifestFlightResult>>,
    )> {
        if !self.share_checkpoint_loads {
            return self
                .observe_hydration_result_at(
                    HydrationStage::Manifest,
                    async {
                        let gen_before = self.eviction_generation.load(Acquire);
                        let hydration = self
                            .cold_hydration
                            .acquire_metadata(key.manifest.object.bytes as usize)
                            .await?;
                        let (_sem, budgeted) = self.cold_hydration.wrap_store(
                            hydration,
                            store,
                            &key.manifest.object,
                            true,
                        );
                        self.metrics
                            .observe_checkpoint_load("packed_manifest_fetch");
                        let view = self
                            .factory
                            .open_canonical_view(&budgeted, &key.index, &key.schema, &key.manifest)
                            .await?;
                        let still_valid = || self.eviction_generation.load(Acquire) == gen_before;
                        remember_shard_filter_summary_if(
                            &self.shard_filter_summaries,
                            &self.shard_hint_upgrades,
                            key,
                            view.as_ref(),
                            &still_valid,
                        );
                        Ok(CanonicalManifestFlightResult::fresh(view, gen_before))
                    }
                    .await,
                )
                .map(|flight| (flight, None));
        }
        Box::pin(self.canonical_manifest_loads.get_or_init_retained(
            key.clone(),
            || {
                self.metrics
                    .observe_checkpoint_load("packed_manifest_overlap");
            },
            |err| self.observe_hydration_error_at(HydrationStage::Manifest, err),
            async {
                let gen_before = self.eviction_generation.load(Acquire);
                if let Some(directory) = self.centroid_directories.get(key) {
                    let cached = packed_manifest_from_directory(&directory);
                    let dir_view = directory.as_ref().clone();
                    return Ok(CanonicalManifestFlightResult::prepublished(
                        dir_view,
                        gen_before,
                        cached,
                        Some(directory),
                    ));
                }
                if let Some(manifest) = self.packed_manifests.get(key)
                    && let Some(view) = manifest.as_ref().as_ref().cloned()
                {
                    let still_valid = || self.eviction_generation.load(Acquire) == gen_before;
                    remember_shard_filter_summary_if(
                        &self.shard_filter_summaries,
                        &self.shard_hint_upgrades,
                        key,
                        view.as_ref(),
                        &still_valid,
                    );
                    return Ok(CanonicalManifestFlightResult::prepublished(
                        view, gen_before, manifest, None,
                    ));
                }
                let view = self.observe_hydration_result_at(
                    HydrationStage::Manifest,
                    async {
                        let hydration = self
                            .cold_hydration
                            .acquire_metadata(key.manifest.object.bytes as usize)
                            .await?;
                        let (_sem, budgeted) = self.cold_hydration.wrap_store(
                            hydration,
                            store,
                            &key.manifest.object,
                            true,
                        );
                        self.metrics
                            .observe_checkpoint_load("packed_manifest_fetch");
                        self.factory
                            .open_canonical_view(&budgeted, &key.index, &key.schema, &key.manifest)
                            .await
                    }
                    .await,
                )?;
                let still_valid = || self.eviction_generation.load(Acquire) == gen_before;
                remember_shard_filter_summary_if(
                    &self.shard_filter_summaries,
                    &self.shard_hint_upgrades,
                    key,
                    view.as_ref(),
                    &still_valid,
                );
                Ok(CanonicalManifestFlightResult::fresh(view, gen_before))
            },
        ))
        .await
        .map(|(flight, lease)| (flight, Some(lease)))
    }

    pub(super) fn publish_packed_manifest_from_flight(
        &self,
        key: &CheckpointKey,
        flight: &CanonicalManifestFlightResult,
    ) -> TrackedArc<Option<ProtectedView>> {
        if let Some(cached) = flight.packed_publish.get() {
            return cached.clone();
        }
        let result = flight.view.packed().then(|| flight.view.clone());
        let charge = result
            .as_ref()
            .map_or(1024, |view| view.resident_bytes_estimate())
            .max(1024 + 4 * key.manifest.object.bytes as usize);
        let _pub_guard = self.packed_manifest_publish_lock.lock();
        #[cfg(test)]
        if let Some(hook) = &self.on_canonical_publish_locked_hook {
            hook();
        }
        flight
            .packed_publish
            .get_or_init(|| {
                if self.share_checkpoint_loads
                    && let Some(directory) = self.centroid_directories.get(key)
                {
                    let cached = packed_manifest_from_directory(&directory);
                    let _ = self.packed_record_manifests.invalidate_key_if(key, || {
                        self.centroid_directories.peek_ref(key).is_some()
                    });
                    return cached;
                }
                let still_valid = || self.eviction_generation.load(Acquire) == flight.gen_before;
                let cached =
                    self.packed_manifests
                        .remember_if(key.clone(), result, charge, still_valid);
                let _ = self
                    .packed_record_manifests
                    .invalidate_key_if(key, || self.packed_manifests.peek_ref(key).is_some());
                cached
            })
            .clone()
    }

    pub(super) async fn open_canonical_view_for_filtered_probe(
        &self,
        store: SnapshotReadRef<'_>,
        key: &CheckpointKey,
    ) -> Result<FilteredProbeView> {
        if let Some(directory) = self.centroid_directories.get(key) {
            return Ok(FilteredProbeView::Full(directory));
        }
        let gen_before_manifest = self.eviction_generation.load(Acquire);
        if let Some(manifest) = self.packed_manifests.get(key)
            && let Some(view) = manifest.as_ref().as_ref().cloned()
        {
            let still_valid = || self.eviction_generation.load(Acquire) == gen_before_manifest;
            remember_shard_filter_summary_if(
                &self.shard_filter_summaries,
                &self.shard_hint_upgrades,
                key,
                view.as_ref(),
                &still_valid,
            );
            return Ok(FilteredProbeView::ManifestOnly(
                view,
                gen_before_manifest,
                Some(FilteredProbeGuard::Manifest(manifest)),
            ));
        }
        let (flight, lease) = Box::pin(self.open_canonical_manifest_shared(store, key)).await?;
        Ok(FilteredProbeView::ManifestOnly(
            flight.view,
            flight.gen_before,
            lease.map(FilteredProbeGuard::Flight),
        ))
    }

    pub(super) async fn upgrade_filtered_probe_to_directory(
        &self,
        store: SnapshotReadRef<'_>,
        key: &CheckpointKey,
        view: ProtectedView,
        gen_before: u64,
        manifest_guard: Option<FilteredProbeGuard>,
    ) -> Result<TrackedArc<ProtectedView>> {
        let fallback_source = match &manifest_guard {
            Some(FilteredProbeGuard::Manifest(manifest)) => {
                Some(FallbackManifestSource::Manifest(manifest))
            }
            Some(FilteredProbeGuard::Flight(lease)) => {
                lease.value().map(FallbackManifestSource::Flight)
            }
            None => None,
        };
        self.centroid_directory_from_view_at_gen_with_gen(
            store,
            key,
            Some((view, gen_before)),
            fallback_source,
        )
        .await
        .map(|(dir, _)| dir)
    }

    pub(super) async fn centroid_directory_from_view_at_gen(
        &self,
        store: SnapshotReadRef<'_>,
        key: &CheckpointKey,
        view: Option<(ProtectedView, u64)>,
    ) -> Result<TrackedArc<ProtectedView>> {
        self.centroid_directory_from_view_at_gen_with_gen(store, key, view, None)
            .await
            .map(|(dir, _)| dir)
    }

    async fn centroid_directory_from_view_at_gen_with_gen(
        &self,
        store: SnapshotReadRef<'_>,
        key: &CheckpointKey,
        view: Option<(ProtectedView, u64)>,
        fallback_source: Option<FallbackManifestSource<'_>>,
    ) -> Result<(TrackedArc<ProtectedView>, u64)> {
        let gen_before_fast = self.eviction_generation.load(Acquire);
        if let Some(directory) = self.centroid_directories.get(key) {
            return Ok((directory, gen_before_fast));
        }
        Box::pin(self.centroid_directory_loads.get_or_init_observed(
            key.clone(),
            || {},
            |err| self.observe_hydration_error_at(HydrationStage::CentroidDir, err),
            async {
                let gen_before_check = self.eviction_generation.load(Acquire);
                if let Some(directory) = self.centroid_directories.get(key) {
                    return Ok((directory, gen_before_check));
                }
                let (view, gen_before, manifest_flight, _manifest_lease) = match view {
                    Some((view, gen_before)) => (view, gen_before, None, None),
                    None => {
                        let (flight, lease) =
                            Box::pin(self.open_canonical_manifest_shared(store, key)).await?;
                        (flight.view.clone(), flight.gen_before, Some(flight), lease)
                    }
                };
                let (directory, reused_same_arc) = self.observe_hydration_result_at(
                    HydrationStage::CentroidDir,
                    async {
                        let _dir_hydration = self
                            .cold_hydration
                            .acquire_metadata(view.checkpoint_directory_objects_bytes())
                            .await?;
                        Ok(match view.with_centroid_coordinates(store).await? {
                            Some(hydrated) => (hydrated, false),
                            None => (view, true),
                        })
                    }
                    .await,
                )?;
                let is_packed = directory.packed();
                let charge = centroid_directory_charge(key, &directory);
                let still_valid = || self.eviction_generation.load(Acquire) == gen_before;
                remember_shard_filter_summary_if(
                    &self.shard_filter_summaries,
                    &self.shard_hint_upgrades,
                    key,
                    directory.as_ref(),
                    &still_valid,
                );
                let cached = {
                    let _pub_guard = self.packed_manifest_publish_lock.lock();
                    let fallback_manifest = fallback_source
                        .as_ref()
                        .and_then(FallbackManifestSource::get)
                        .or_else(|| {
                            manifest_flight
                                .as_ref()
                                .and_then(|f| f.packed_publish.get())
                        });
                    let existing_guard =
                        if reused_same_arc && is_packed && self.share_checkpoint_loads {
                            self.packed_manifests
                                .peek_guard_if(key, |v| {
                                    v.as_ref().is_some_and(|pv| Arc::ptr_eq(pv, &directory))
                                })
                                .or_else(|| {
                                    fallback_manifest.and_then(|m| {
                                        m.as_ref()
                                            .as_ref()
                                            .is_some_and(|pv| Arc::ptr_eq(pv, &directory))
                                            .then(|| m.guard())
                                            .flatten()
                                    })
                                })
                        } else {
                            None
                        };
                    let cached = self.centroid_directories.remember_if_reusing_guard(
                        key.clone(),
                        directory,
                        charge,
                        still_valid,
                        existing_guard.as_ref(),
                    );
                    if is_packed && self.share_checkpoint_loads {
                        let transferred_guard = existing_guard.filter(|g| cached.shares_guard(g));
                        let _ = self.packed_manifests.invalidate_key_if_entry(key, |entry| {
                            transferred_guard
                                .as_ref()
                                .is_some_and(|g| entry.shares_guard(g))
                                || self.centroid_directories.peek_ref(key).is_some()
                        });
                        let _ = self.packed_record_manifests.invalidate_key_if(key, || {
                            self.centroid_directories.peek_ref(key).is_some()
                        });
                    }
                    cached
                };
                Ok((cached, gen_before))
            },
        ))
        .await
    }

    pub(super) fn cached_centroid_page(
        &self,
        key: &CheckpointKey,
        reference: &ObjectRef,
    ) -> Option<TrackedArc<CentroidPageData>> {
        let page = self.centroid_pages.get_ref(&CheckpointPageKeyRef {
            checkpoint: key,
            object: reference,
        });
        if page.is_some() {
            super::explain::record_centroid_page_cache_hit();
            self.metrics.observe_centroid_page_lookup(true);
        }
        page
    }

    pub(super) async fn centroid_page(
        &self,
        store: SnapshotReadRef<'_>,
        view: &dyn ProtectedCheckpointView,
        key: &CheckpointKey,
        reference: ObjectRef,
    ) -> Result<TrackedArc<CentroidPageData>> {
        if let Some(page) = self.cached_centroid_page(key, &reference) {
            return Ok(page);
        }
        let cache_key = CheckpointPageKey {
            checkpoint: self.intern_checkpoint_key(key),
            object: reference,
        };
        self.observe_hydration_result_at(
            HydrationStage::CentroidPage,
            self.centroid_page_loads
                .get_or_init(cache_key.clone(), || {}, async {
                    if let Some(page) = self.centroid_pages.get(&cache_key) {
                        super::explain::record_centroid_page_cache_hit();
                        self.metrics.observe_centroid_page_lookup(true);
                        return Ok(page);
                    }
                    let _hydration = self
                        .cold_hydration
                        .acquire_leader(cache_key.object.bytes as usize)
                        .await?;
                    let _read = self
                        .centroid_reads
                        .acquire()
                        .await
                        .expect("cache owns semaphore");
                    if let Some(page) = self.centroid_pages.get(&cache_key) {
                        super::explain::record_centroid_page_cache_hit();
                        self.metrics.observe_centroid_page_lookup(true);
                        return Ok(page);
                    }
                    self.metrics.observe_centroid_page_lookup(false);
                    let mut page = view
                        .read_centroid_page_with_budget(
                            store,
                            &cache_key.object,
                            &self.decoded_centroid_pages,
                        )
                        .await?;
                    page.prevalidate_for(&key.schema);
                    self.metrics.observe_centroid_page_read(page.encoded_bytes);
                    let charge = 1024
                        + page
                            .scratch_charge
                            .saturating_sub(centroid_page_budget::CENTROID_PAGE_SCRATCH_OVERHEAD);
                    Ok(self.centroid_pages.remember(cache_key, page, charge))
                })
                .await,
        )
    }

    pub(super) fn cached_hierarchical_l1_partition(
        &self,
        key: &CheckpointKey,
        l0: usize,
    ) -> Option<TrackedArc<HierarchicalL1Partition>> {
        self.hierarchical_l1_partitions
            .get_ref(&HierarchicalPartitionKeyRef {
                checkpoint: key,
                l0,
            })
    }

    pub(crate) fn cached_hierarchical_posting_filters(
        &self,
        key: &CheckpointKey,
        l0: usize,
    ) -> Option<TrackedArc<Arc<s3v_format::PostingFilterIndex>>> {
        self.posting_filters.get_ref(&HierarchicalPartitionKeyRef {
            checkpoint: key,
            l0,
        })
    }

    pub(crate) async fn hierarchical_posting_filters(
        &self,
        store: SnapshotReadRef<'_>,
        key: &CheckpointKey,
        view: &dyn ProtectedCheckpointView,
        partition: &HierarchicalL1Partition,
        timing: Option<&mut super::MaterializationTiming>,
    ) -> Result<Option<TrackedArc<Arc<s3v_format::PostingFilterIndex>>>> {
        let Some(filter_ref) = partition.posting_filters.as_ref() else {
            self.observe_posting_filter_lookup("cache", "absent");
            return Ok(None);
        };
        if let Some(cached) = self.cached_hierarchical_posting_filters(key, partition.l0) {
            self.observe_posting_filter_lookup("cache", "hit");
            return Ok(Some(cached));
        }
        let cache_enabled = self.posting_filters.budget > 0;
        let encoded_bytes = usize::try_from(filter_ref.object.bytes).unwrap_or(usize::MAX);
        // Record caller-level cache miss before joining singleflight so coalesced waiters
        // are counted alongside the leader.
        self.observe_posting_filter_lookup("cache", "miss");
        let _timer = super::PhaseTimer::start(timing.map(|t| &mut t.checkpoint_load));
        if !self.share_checkpoint_loads {
            return self.observe_hydration_result_at(
                HydrationStage::PostingFilter,
                async {
                    let hydration = self.cold_hydration.acquire_metadata(encoded_bytes).await?;
                    let (_sem, budgeted) =
                        self.cold_hydration
                            .wrap_store(hydration, store, &filter_ref.object, true);
                    let loaded = match view.load_posting_filters(&budgeted, partition).await {
                        Ok(Some(index)) => {
                            self.observe_posting_filter_lookup("storage", "hit");
                            index
                        }
                        Ok(None) => {
                            self.observe_posting_filter_lookup("storage", "absent");
                            return Ok(None);
                        }
                        Err(err) => {
                            self.observe_posting_filter_lookup("storage", "error");
                            return Err(err);
                        }
                    };
                    if cache_enabled {
                        let cache_key = HierarchicalPartitionKey {
                            checkpoint: self.intern_checkpoint_key(key),
                            l0: partition.l0,
                        };
                        let charge = posting_filter_index_charge(&loaded);
                        Ok(Some(
                            self.posting_filters.remember(cache_key, loaded, charge),
                        ))
                    } else {
                        Ok(Some(TrackedArc::untracked(loaded)))
                    }
                }
                .await,
            );
        }
        let cache_key = HierarchicalPartitionKey {
            checkpoint: self.intern_checkpoint_key(key),
            l0: partition.l0,
        };
        self.observe_hydration_result_at(
            HydrationStage::PostingFilter,
            self.posting_filter_loads
                .get_or_init(cache_key.clone(), || {}, async {
                    if cache_enabled && let Some(cached) = self.posting_filters.get(&cache_key) {
                        return Ok(Some(cached));
                    }
                    let hydration = self.cold_hydration.acquire_metadata(encoded_bytes).await?;
                    let (_sem, budgeted) =
                        self.cold_hydration
                            .wrap_store(hydration, store, &filter_ref.object, true);
                    let loaded = match view.load_posting_filters(&budgeted, partition).await {
                        Ok(Some(index)) => {
                            self.observe_posting_filter_lookup("storage", "hit");
                            index
                        }
                        Ok(None) => {
                            self.observe_posting_filter_lookup("storage", "absent");
                            return Ok(None);
                        }
                        Err(err) => {
                            self.observe_posting_filter_lookup("storage", "error");
                            return Err(err);
                        }
                    };
                    if cache_enabled {
                        let charge = posting_filter_index_charge(&loaded);
                        Ok(Some(
                            self.posting_filters.remember(cache_key, loaded, charge),
                        ))
                    } else {
                        Ok(Some(TrackedArc::untracked(loaded)))
                    }
                })
                .await,
        )
    }

    fn l0_sidecar_already_seeded(&self, key: &CheckpointKey) -> bool {
        self.shard_filter_summaries
            .peek_ref(key)
            .is_some_and(|summary| summary.l0_sidecar_seeded)
    }

    fn apply_l0_sidecar_hints(
        &self,
        key: &CheckpointKey,
        directory: &dyn ProtectedCheckpointView,
        hints: Option<&[Option<s3v_index::centroid_blocks::ClusterFilterHints>]>,
        gen_before: u64,
    ) {
        if self.eviction_generation.load(Acquire) != gen_before {
            return;
        }
        let Some(hints) = hints else {
            self.mark_l0_sidecar_seeded(key, directory, gen_before);
            return;
        };
        let mut all_usable_hints = true;
        let still_valid = || self.eviction_generation.load(Acquire) == gen_before;
        for (l0, maybe_hint) in hints.iter().enumerate() {
            let Some(hint) = maybe_hint else {
                all_usable_hints = false;
                continue;
            };
            let Some(summary) = CachedL0FilterSummary::from_hints(hint.clone()) else {
                all_usable_hints = false;
                continue;
            };
            let ref_key = HierarchicalPartitionKeyRef {
                checkpoint: key,
                l0,
            };
            for _ in 0..2 {
                if let Some(existing) = self.l0_filter_summaries.peek_ref(&ref_key) {
                    if existing.merged_hints.is_some() {
                        break;
                    }
                    let upgraded = CachedL0FilterSummary {
                        empty: existing.empty,
                        l1_attempted: existing.l1_attempted,
                        terms_filter: existing.terms_filter.clone(),
                        merged_hints: summary.merged_hints.clone(),
                    };
                    let has_terms = upgraded.terms_filter.is_some();
                    let was_l1_attempted = upgraded.l1_attempted;
                    let charge = upgraded.charge();
                    let cache_key = HierarchicalPartitionKey {
                        checkpoint: self.intern_checkpoint_key(key),
                        l0,
                    };
                    let committed = self.l0_filter_summaries.upsert_if(
                        cache_key,
                        upgraded,
                        charge,
                        |cur| {
                            cur.merged_hints.is_none()
                                && (has_terms || cur.terms_filter.is_none())
                                && (was_l1_attempted || !cur.l1_attempted)
                        },
                        still_valid,
                    );
                    if committed || !still_valid() {
                        break;
                    }
                } else {
                    let charge = summary.charge();
                    let cache_key = HierarchicalPartitionKey {
                        checkpoint: self.intern_checkpoint_key(key),
                        l0,
                    };
                    if self.l0_filter_summaries.try_remember_if(
                        cache_key,
                        summary.clone(),
                        charge,
                        still_valid,
                    ) || !still_valid()
                    {
                        break;
                    }
                }
            }
        }
        if all_usable_hints {
            self.maybe_upgrade_shard_filter_summary_from_l0(key, directory, gen_before);
        }
        self.mark_l0_sidecar_seeded(key, directory, gen_before);
    }

    pub(super) async fn seed_l0_filter_summaries_from_sidecar(
        &self,
        store: SnapshotReadRef<'_>,
        key: &CheckpointKey,
        directory: &dyn ProtectedCheckpointView,
        gen_before: u64,
    ) -> Result<()> {
        if !directory.has_l0_filter_hints() || self.l0_filter_summaries.budget == 0 {
            return Ok(());
        }
        let declared_l0 = directory.hierarchical_l0_count();
        let centers_l0 = directory.hierarchical_l0_centers_len();
        if declared_l0 > 0 && centers_l0 > 0 && declared_l0 != centers_l0 {
            return Err(crate::corrupt("hierarchical L0 count mismatch"));
        }
        let expected_l0 = declared_l0.max(centers_l0);
        if expected_l0 == 0 {
            return Err(crate::corrupt(
                "hierarchical L0 filter hints require positive L0 count",
            ));
        }
        if self.eviction_generation.load(Acquire) != gen_before {
            return Ok(());
        }
        if self.l0_sidecar_already_seeded(key) {
            return Ok(());
        }
        let all_resident_with_hints = (0..expected_l0).all(|l0| {
            self.l0_filter_summaries
                .peek_ref(&HierarchicalPartitionKeyRef {
                    checkpoint: key,
                    l0,
                })
                .is_some_and(|entry| entry.merged_hints.is_some())
        });
        if all_resident_with_hints {
            self.maybe_upgrade_shard_filter_summary_from_l0(key, directory, gen_before);
            self.mark_l0_sidecar_seeded(key, directory, gen_before);
            return Ok(());
        }
        let loaded = self
            .l0_filter_hint_loads
            .get_or_init((key.clone(), gen_before), || {}, async {
                if self.eviction_generation.load(Acquire) != gen_before {
                    return Ok(None);
                }
                let Some(hints) = directory.load_l0_filter_hints(store).await? else {
                    if self.eviction_generation.load(Acquire) == gen_before {
                        self.mark_l0_sidecar_seeded(key, directory, gen_before);
                    }
                    return Ok(None);
                };
                if hints.len() != expected_l0 {
                    return Err(crate::corrupt(
                        "hierarchical L0 filter hints length mismatch",
                    ));
                }
                for hint in hints.iter().flatten() {
                    if !hint.is_valid() {
                        return Err(crate::corrupt("hierarchical L0 filter hint invalid"));
                    }
                }
                if self.eviction_generation.load(Acquire) == gen_before {
                    self.apply_l0_sidecar_hints(key, directory, Some(&hints), gen_before);
                }
                Ok(Some(Arc::new(hints)))
            })
            .await?;
        if !self.l0_sidecar_already_seeded(key)
            && self.eviction_generation.load(Acquire) == gen_before
        {
            self.apply_l0_sidecar_hints(
                key,
                directory,
                loaded.as_deref().map(Vec::as_slice),
                gen_before,
            );
        }
        Ok(())
    }

    pub(super) fn remember_l0_filter_summary_if(
        &self,
        key: HierarchicalPartitionKey,
        partition: &HierarchicalL1Partition,
        gen_before: u64,
    ) {
        if self.l0_filter_summaries.budget == 0 {
            return;
        }
        #[cfg(test)]
        self.l0_summary_rebuilds
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let fresh = CachedL0FilterSummary::from_partition(partition);
        let still_valid = || self.eviction_generation.load(Acquire) == gen_before;
        for _ in 0..2 {
            if let Some(existing) = self.l0_filter_summaries.peek_ref(&key) {
                let needs_terms = existing.terms_filter.is_none() && fresh.terms_filter.is_some();
                let needs_hints = existing.merged_hints.is_none() && fresh.merged_hints.is_some();
                let needs_attempted = !existing.l1_attempted;
                if !needs_terms && !needs_hints && !needs_attempted {
                    return;
                }
                let upgraded = CachedL0FilterSummary {
                    empty: existing.empty || fresh.empty,
                    l1_attempted: true,
                    terms_filter: existing
                        .terms_filter
                        .clone()
                        .or_else(|| fresh.terms_filter.clone()),
                    merged_hints: existing
                        .merged_hints
                        .clone()
                        .or_else(|| fresh.merged_hints.clone()),
                };
                let has_terms = upgraded.terms_filter.is_some();
                let has_hints = upgraded.merged_hints.is_some();
                let charge = upgraded.charge();
                let committed = self.l0_filter_summaries.upsert_if(
                    key.clone(),
                    upgraded,
                    charge,
                    |cur| {
                        let preserves_terms = has_terms || cur.terms_filter.is_none();
                        let preserves_hints = has_hints || cur.merged_hints.is_none();
                        let enriches_terms = has_terms && cur.terms_filter.is_none();
                        let enriches_hints = has_hints && cur.merged_hints.is_none();
                        let marks_attempted = !cur.l1_attempted;
                        preserves_terms
                            && preserves_hints
                            && (enriches_terms || enriches_hints || marks_attempted)
                    },
                    still_valid,
                );
                if committed || !still_valid() {
                    return;
                }
                continue;
            }
            let charge = fresh.charge();
            if self.l0_filter_summaries.try_remember_if(
                key.clone(),
                fresh.clone(),
                charge,
                still_valid,
            ) || !still_valid()
            {
                return;
            }
        }
    }

    pub(super) fn cached_l0_filter_definitely_empty(
        &self,
        key: &CheckpointKey,
        l0: usize,
        compiled: &s3v_format::checkpoint::CompiledPageFilter,
        filter: &s3v_filter::Filter,
    ) -> bool {
        let ref_key = HierarchicalPartitionKeyRef {
            checkpoint: key,
            l0,
        };
        if let Some(summary) = self.l0_filter_summaries.peek_ref(&ref_key) {
            return summary.definitely_empty(compiled, filter);
        }
        self.hierarchical_l1_partitions
            .peek_ref(&ref_key)
            .is_some_and(|partition| partition.clusters.iter().all(|c| !c.may_match(filter)))
    }

    pub(super) fn admit_l1_flight(
        &self,
        key: &CheckpointKey,
        flight: &L1LoadFlightResult,
    ) -> TrackedArc<HierarchicalL1Partition> {
        let mut slot = flight.admission.lock();
        match slot.as_ref() {
            Some(Some(cached)) => return cached.clone(),
            Some(None) => return flight.partition.clone(),
            None => {}
        }
        let ref_key = HierarchicalPartitionKeyRef {
            checkpoint: key,
            l0: flight.partition.l0,
        };
        if let Some(cached) = self.hierarchical_l1_partitions.peek_ref(&ref_key) {
            *slot = Some(Some(cached.clone()));
            return cached;
        }
        if self.hierarchical_l1_partitions.budget == 0
            || self.eviction_generation.load(Acquire) != flight.gen_before
        {
            *slot = Some(None);
            return flight.partition.clone();
        }
        let charge = hierarchical_partition_charge(flight.partition.as_ref());
        let tenant_exceeded = self
            .hierarchical_l1_partitions
            .per_tenant_budget
            .is_some_and(|cap| cap == 0 || charge > cap);
        if charge == 0
            || charge > self.hierarchical_l1_partitions.budget
            || charge > self.byte_pool.limit()
            || tenant_exceeded
        {
            *slot = Some(None);
            return flight.partition.clone();
        }
        let cache_key = HierarchicalPartitionKey {
            checkpoint: self.intern_checkpoint_key(key),
            l0: flight.partition.l0,
        };
        let still_valid = || self.eviction_generation.load(Acquire) == flight.gen_before;
        if let Some(cached) = self.hierarchical_l1_partitions.try_remember_if_tracked(
            cache_key,
            (*flight.partition).clone(),
            charge,
            still_valid,
        ) {
            *slot = Some(Some(cached.clone()));
            return cached;
        }
        *slot = Some(None);
        flight.partition.clone()
    }

    pub(super) fn remember_matching_l1_partitions_if(
        &self,
        key: &CheckpointKey,
        flights: &[L1LoadFlightResult],
        filter: Option<&s3v_filter::Filter>,
    ) {
        if self.hierarchical_l1_partitions.budget == 0 {
            return;
        }
        for flight in flights {
            if filter.is_some_and(|f| !flight.partition.clusters.iter().any(|c| c.may_match(f))) {
                continue;
            }
            let _ = self.admit_l1_flight(key, flight);
        }
    }

    #[cfg(test)]
    pub(super) async fn hierarchical_l1_partition(
        &self,
        store: SnapshotReadRef<'_>,
        view: &dyn ProtectedCheckpointView,
        key: &CheckpointKey,
        l0: usize,
    ) -> Result<TrackedArc<HierarchicalL1Partition>> {
        self.hierarchical_l1_partition_inner(store, view, key, l0, L1PartitionCachePolicy::Always)
            .await
    }

    #[cfg(test)]
    pub(super) async fn hierarchical_l1_partition_for_extra_filter(
        &self,
        store: SnapshotReadRef<'_>,
        view: &dyn ProtectedCheckpointView,
        key: &CheckpointKey,
        l0: usize,
        filter: &s3v_filter::Filter,
    ) -> Result<TrackedArc<HierarchicalL1Partition>> {
        self.hierarchical_l1_partition_inner(
            store,
            view,
            key,
            l0,
            L1PartitionCachePolicy::IfMatchesFilter(filter),
        )
        .await
    }

    pub(super) fn ensure_l0_filter_summary(
        &self,
        key: &CheckpointKey,
        l0: usize,
        partition: &HierarchicalL1Partition,
        gen_before: u64,
    ) {
        if self.l0_filter_summaries.budget == 0 {
            return;
        }
        let needs_update = self
            .l0_filter_summaries
            .peek_ref(&HierarchicalPartitionKeyRef {
                checkpoint: key,
                l0,
            })
            .is_none_or(|existing| !existing.l1_attempted);
        if needs_update {
            let summary_key = HierarchicalPartitionKey {
                checkpoint: self.intern_checkpoint_key(key),
                l0,
            };
            self.remember_l0_filter_summary_if(summary_key, partition, gen_before);
        }
    }

    pub(super) async fn hierarchical_l1_partition_inner(
        &self,
        store: SnapshotReadRef<'_>,
        view: &dyn ProtectedCheckpointView,
        key: &CheckpointKey,
        l0: usize,
        cache_policy: L1PartitionCachePolicy<'_>,
    ) -> Result<TrackedArc<HierarchicalL1Partition>> {
        let flight = self
            .hierarchical_l1_partition_flight(store, view, key, l0, cache_policy)
            .await?;
        Ok(flight.partition)
    }

    pub(super) async fn hierarchical_l1_partition_flight(
        &self,
        store: SnapshotReadRef<'_>,
        view: &dyn ProtectedCheckpointView,
        key: &CheckpointKey,
        l0: usize,
        cache_policy: L1PartitionCachePolicy<'_>,
    ) -> Result<L1LoadFlightResult> {
        let gen_before_fast = self.eviction_generation.load(Acquire);
        if let Some(partition) = self.cached_hierarchical_l1_partition(key, l0) {
            self.ensure_l0_filter_summary(key, l0, partition.as_ref(), gen_before_fast);
            return Ok(L1LoadFlightResult {
                admission: Arc::new(parking_lot::Mutex::new(Some(Some(partition.clone())))),
                partition,
                gen_before: gen_before_fast,
            });
        }
        let cache_key = HierarchicalPartitionKey {
            checkpoint: self.intern_checkpoint_key(key),
            l0,
        };
        let cache_enabled = self.hierarchical_l1_partitions.budget > 0;
        let flight = self.observe_hydration_result_at(
            HydrationStage::HierarchicalL1,
            self.hierarchical_l1_partition_loads
                .get_or_init(cache_key.clone(), || {}, async {
                    let gen_before = self.eviction_generation.load(Acquire);
                    if cache_enabled
                        && let Some(partition) = self.hierarchical_l1_partitions.get(&cache_key)
                    {
                        self.ensure_l0_filter_summary(key, l0, partition.as_ref(), gen_before);
                        return Ok(L1LoadFlightResult {
                            admission: Arc::new(parking_lot::Mutex::new(Some(Some(
                                partition.clone(),
                            )))),
                            partition,
                            gen_before,
                        });
                    }
                    let _hydration = self
                        .cold_hydration
                        .acquire_metadata(view.hierarchical_l1_encoded_bytes(l0).unwrap_or(0))
                        .await?;
                    let partition = view.load_hierarchical_l1_partition(store, l0).await?;
                    self.remember_l0_filter_summary_if(
                        cache_key.clone(),
                        partition.as_ref(),
                        gen_before,
                    );
                    let partition = match Arc::try_unwrap(partition) {
                        Ok(owned) => owned,
                        Err(shared) => (*shared).clone(),
                    };
                    Ok(L1LoadFlightResult {
                        partition: TrackedArc::untracked(partition),
                        gen_before,
                        admission: Arc::new(parking_lot::Mutex::new(None)),
                    })
                })
                .await,
        )?;
        let should_cache_l1 = match cache_policy {
            L1PartitionCachePolicy::Always => cache_enabled,
            L1PartitionCachePolicy::IfMatchesFilter(f) => {
                cache_enabled && flight.partition.clusters.iter().any(|c| c.may_match(f))
            }
            L1PartitionCachePolicy::SummaryOnly => false,
        };
        if !should_cache_l1 {
            return Ok(flight);
        }
        let partition = self.admit_l1_flight(key, &flight);
        Ok(L1LoadFlightResult {
            partition,
            gen_before: flight.gen_before,
            admission: flight.admission,
        })
    }

    pub(super) async fn delta_overlay_for_keys(
        &self,
        store: SnapshotReadRef<'_>,
        view: &dyn ProtectedCheckpointView,
        key: &CheckpointKey,
        keys: &std::collections::BTreeSet<&str>,
    ) -> Result<TrackedArc<replay_cache::ReplayOverlay>> {
        if !view.has_delta_overlay() {
            return Ok(TrackedArc::untracked(replay_cache::ReplayOverlay::default()));
        }
        if let Some(overlay) = self.delta_overlays.get(key) {
            return Ok(overlay);
        }
        if self.cache_packed_pages && self.delta_overlays.budget > 0 {
            return self.delta_overlay(store, view, key).await;
        }
        let _hydration = self.observe_hydration_result_at(
            HydrationStage::DeltaOverlay,
            self.cold_hydration
                .acquire_leader(view.delta_overlay_encoded_bytes())
                .await,
        )?;
        let _read = self
            .centroid_reads
            .acquire()
            .await
            .expect("cache owns semaphore");
        let (delta_deleted, delta_records) = self.observe_hydration_result_at(
            HydrationStage::DeltaOverlay,
            view.load_delta_overlay_for_keys(store, keys).await,
        )?;
        let mut changed = delta_deleted;
        for doc_key in delta_records.keys() {
            changed.insert(doc_key.clone());
        }
        Ok(TrackedArc::untracked(replay_cache::ReplayOverlay {
            changed,
            records: delta_records,
        }))
    }

    pub(super) async fn delta_overlay(
        &self,
        store: SnapshotReadRef<'_>,
        view: &dyn ProtectedCheckpointView,
        key: &CheckpointKey,
    ) -> Result<TrackedArc<replay_cache::ReplayOverlay>> {
        if !view.has_delta_overlay() {
            return Ok(TrackedArc::untracked(replay_cache::ReplayOverlay::default()));
        }
        if let Some(overlay) = self.delta_overlays.get(key) {
            super::explain::record_replay_cache_hit();
            return Ok(overlay);
        }
        let cache_enabled = self.delta_overlays.budget > 0;
        self.observe_hydration_result_at(
            HydrationStage::DeltaOverlay,
            self.delta_overlay_loads
                .get_or_init(key.clone(), || {}, async {
                    if cache_enabled && let Some(overlay) = self.delta_overlays.get(key) {
                        super::explain::record_replay_cache_hit();
                        return Ok(overlay);
                    }
                    let _hydration = self
                        .cold_hydration
                        .acquire_leader(view.delta_overlay_encoded_bytes())
                        .await?;
                    let _read = self
                        .centroid_reads
                        .acquire()
                        .await
                        .expect("cache owns semaphore");
                    let (delta_deleted, delta_records) = view.load_delta_overlay(store).await?;
                    let mut changed = delta_deleted;
                    for doc_key in delta_records.keys() {
                        changed.insert(doc_key.clone());
                    }
                    let overlay = replay_cache::ReplayOverlay {
                        changed,
                        records: delta_records,
                    };
                    if cache_enabled {
                        let charge = delta_overlay_charge(&overlay);
                        Ok(self.delta_overlays.remember(key.clone(), overlay, charge))
                    } else {
                        Ok(TrackedArc::untracked(overlay))
                    }
                })
                .await,
        )
    }

    /// Configure the process-wide default for lazy in-RAM derived filter columns on
    /// `CachedRerankPage` when no `with_derived_filter_columns` task-local is active.
    pub fn set_default_derived_filter_columns(enabled: bool) {
        compact_search::set_default_derived_filter_columns(enabled);
    }

    /// Return the current default setting for lazy in-RAM derived filter columns.
    pub fn default_derived_filter_columns() -> bool {
        compact_search::default_derived_filter_columns()
    }

    /// Scope whether compact rerank filtering uses lazy in-RAM derived columns on the current task.
    pub fn with_derived_filter_columns<F>(
        enabled: bool,
        future: F,
    ) -> impl std::future::Future<Output = F::Output>
    where
        F: std::future::Future,
    {
        compact_search::with_derived_filter_columns(enabled, future)
    }

    /// Configure the process-wide default for Path C pre-scoring eligible row masks on
    /// cached rerank pages when no `with_prescore_filter_masks` task-local is active.
    pub fn set_default_prescore_filter_masks(enabled: bool) {
        compact_search::set_default_prescore_filter_masks(enabled);
    }

    /// Return the current default setting for Path C pre-scoring eligible row masks.
    pub fn default_prescore_filter_masks() -> bool {
        compact_search::default_prescore_filter_masks()
    }

    /// Scope whether compact posting scoring uses Path C pre-scoring eligible row masks
    /// over already-resident `CachedRerankPage` entries on the current task.
    pub fn with_prescore_filter_masks<F>(
        enabled: bool,
        future: F,
    ) -> impl std::future::Future<Output = F::Output>
    where
        F: std::future::Future,
    {
        compact_search::with_prescore_filter_masks(enabled, future)
    }

    /// Process-wide count of Path C pre-scoring eligible row masks built and applied
    /// across compact posting targets.
    pub fn prescore_filter_masks_applied_total() -> u64 {
        compact_search::PRESCORE_FILTER_MASKS_APPLIED.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Benchmark Path A (slab JSON `matches_filter_at`) vs Path B (lazy derived columns)
    /// vs Path C (pre-scoring cached bitmask via `fill_filter_mask_with_derived`) on
    /// identical `CachedRerankPage` sets and fixed row selections, returning JSON metrics.
    pub fn benchmark_cached_rerank_filter_case(
        page_docs: &[Vec<VersionedDocument>],
        metric: s3v_proto::Metric,
        filter: &s3v_filter::Filter,
        fallback_probe_field: Option<&str>,
        candidate_rows_per_page: Option<usize>,
        warm_rounds: usize,
        pool_budget: usize,
    ) -> Result<serde_json::Value> {
        let pool_a = super::read_cache::SharedSnapshotBytePool::new(pool_budget);
        let pool_b = super::read_cache::SharedSnapshotBytePool::new(pool_budget);
        let pool_c = super::read_cache::SharedSnapshotBytePool::new(pool_budget);
        let mut pages_a = Vec::with_capacity(page_docs.len());
        let mut pages_b = Vec::with_capacity(page_docs.len());
        let mut pages_c = Vec::with_capacity(page_docs.len());
        let mut base_page_bytes = 0usize;
        for docs in page_docs {
            let mut pa = super::CachedRerankPage::from_validated_sorted_vec(docs.clone(), metric);
            let charge_a = pa.resident_bytes_estimate();
            assert!(
                pool_a.try_reserve(super::read_cache::PoolEvictionTier::Rerank, charge_a),
                "pool_a reserve base page"
            );
            pa.attach_derived_pool(Arc::clone(&pool_a), None);
            pages_a.push(pa);

            let mut pb = super::CachedRerankPage::from_validated_sorted_vec(docs.clone(), metric);
            let charge_b = pb.resident_bytes_estimate();
            assert!(
                pool_b.try_reserve(super::read_cache::PoolEvictionTier::Rerank, charge_b),
                "pool_b reserve base page"
            );
            pb.attach_derived_pool(Arc::clone(&pool_b), None);
            base_page_bytes += charge_b;
            pages_b.push(pb);

            let mut pc = super::CachedRerankPage::from_validated_sorted_vec(docs.clone(), metric);
            let charge_c = pc.resident_bytes_estimate();
            assert!(
                pool_c.try_reserve(super::read_cache::PoolEvictionTier::Rerank, charge_c),
                "pool_c reserve base page"
            );
            pc.attach_derived_pool(Arc::clone(&pool_c), None);
            pages_c.push(pc);
        }

        let row_lists: Vec<Vec<usize>> = pages_a
            .iter()
            .map(|p| {
                let len = p.len();
                match candidate_rows_per_page {
                    Some(k) if k < len && k > 0 => (0..k).map(|i| (i * len) / k).collect(),
                    _ => (0..len).collect(),
                }
            })
            .collect();
        let total_eval_rows: usize = row_lists.iter().map(Vec::len).sum();

        let t_cold_a = std::time::Instant::now();
        let mut matches_a = 0usize;
        for (page, rows) in pages_a.iter().zip(&row_lists) {
            for &row in rows {
                if page.matches_filter_at_with_derived(row, filter, false)? {
                    matches_a += 1;
                }
            }
        }
        let cold_a_us = t_cold_a.elapsed().as_secs_f64() * 1_000_000.0;

        let t_cold_b = std::time::Instant::now();
        let mut matches_b = 0usize;
        for (page, rows) in pages_b.iter().zip(&row_lists) {
            for &row in rows {
                if page.matches_filter_at_with_derived(row, filter, true)? {
                    matches_b += 1;
                }
            }
        }
        let cold_b_us = t_cold_b.elapsed().as_secs_f64() * 1_000_000.0;
        assert_eq!(matches_a, matches_b, "Path A vs Path B match parity");

        let mut mask_buf = Vec::new();
        let t_cold_c = std::time::Instant::now();
        let mut matches_c = 0usize;
        let mut path_c_supported_pages = 0usize;
        for (page, rows) in pages_c.iter().zip(&row_lists) {
            if page.fill_filter_mask_with_derived(filter, &mut mask_buf)? {
                path_c_supported_pages += 1;
                for &row in rows {
                    if ((mask_buf[row >> 6] >> (row & 63)) & 1) != 0 {
                        matches_c += 1;
                    }
                }
            } else {
                for &row in rows {
                    if page.matches_filter_at_with_derived(row, filter, true)? {
                        matches_c += 1;
                    }
                }
            }
        }
        let cold_c_us = t_cold_c.elapsed().as_secs_f64() * 1_000_000.0;
        assert_eq!(matches_a, matches_c, "Path A vs Path C match parity");

        let retained_bytes: usize = pages_b
            .iter()
            .map(super::CachedRerankPage::derived_reserved_bytes)
            .sum();
        assert_eq!(
            pool_b.used_bytes().saturating_sub(base_page_bytes),
            retained_bytes,
            "pool_b accounted derived bytes must equal page reserved sum"
        );
        let retained_bytes_c: usize = pages_c
            .iter()
            .map(super::CachedRerankPage::derived_reserved_bytes)
            .sum();
        assert_eq!(
            pool_c.used_bytes().saturating_sub(base_page_bytes),
            retained_bytes_c,
            "pool_c accounted derived bytes must equal page reserved sum"
        );
        let fallback_pages = fallback_probe_field.map_or(0usize, |field| {
            pages_b
                .iter()
                .filter(|p| p.is_derived_column_fallback(field) == Some(true))
                .count()
        });

        let rounds = warm_rounds.max(1);
        let mut warm_a_ns = 0.0_f64;
        let mut warm_b_ns = 0.0_f64;
        let mut warm_c_ns = 0.0_f64;
        let mut sink_a = 0usize;
        let mut sink_b = 0usize;
        let mut sink_c = 0usize;
        for round in 0..rounds {
            let order = round % 3;
            let run_a = |sink: &mut usize| -> Result<f64> {
                let ta = std::time::Instant::now();
                for (page, rows) in pages_a.iter().zip(&row_lists) {
                    for &row in rows {
                        if page.matches_filter_at_with_derived(row, filter, false)? {
                            *sink += 1;
                        }
                    }
                }
                Ok(ta.elapsed().as_nanos() as f64)
            };
            let run_b = |sink: &mut usize| -> Result<f64> {
                let tb = std::time::Instant::now();
                for (page, rows) in pages_b.iter().zip(&row_lists) {
                    for &row in rows {
                        if page.matches_filter_at_with_derived(row, filter, true)? {
                            *sink += 1;
                        }
                    }
                }
                Ok(tb.elapsed().as_nanos() as f64)
            };
            let mut run_c = |sink: &mut usize| -> Result<f64> {
                let tc = std::time::Instant::now();
                for (page, rows) in pages_c.iter().zip(&row_lists) {
                    if page.fill_filter_mask_with_derived(filter, &mut mask_buf)? {
                        for &row in rows {
                            if ((mask_buf[row >> 6] >> (row & 63)) & 1) != 0 {
                                *sink += 1;
                            }
                        }
                    } else {
                        for &row in rows {
                            if page.matches_filter_at_with_derived(row, filter, true)? {
                                *sink += 1;
                            }
                        }
                    }
                }
                Ok(tc.elapsed().as_nanos() as f64)
            };
            match order {
                0 => {
                    warm_a_ns += run_a(&mut sink_a)?;
                    warm_b_ns += run_b(&mut sink_b)?;
                    warm_c_ns += run_c(&mut sink_c)?;
                }
                1 => {
                    warm_b_ns += run_b(&mut sink_b)?;
                    warm_c_ns += run_c(&mut sink_c)?;
                    warm_a_ns += run_a(&mut sink_a)?;
                }
                _ => {
                    warm_c_ns += run_c(&mut sink_c)?;
                    warm_a_ns += run_a(&mut sink_a)?;
                    warm_b_ns += run_b(&mut sink_b)?;
                }
            }
        }
        assert_eq!(sink_a, matches_a * rounds);
        assert_eq!(sink_b, matches_b * rounds);
        assert_eq!(sink_c, matches_c * rounds);

        let num_pages = pages_b.len().max(1) as f64;
        let warm_a_us_per_page = (warm_a_ns / 1_000.0) / (rounds as f64 * num_pages);
        let warm_b_us_per_page = (warm_b_ns / 1_000.0) / (rounds as f64 * num_pages);
        let warm_c_us_per_page = (warm_c_ns / 1_000.0) / (rounds as f64 * num_pages);
        let warm_a_ns_per_row = warm_a_ns / (rounds as f64 * total_eval_rows.max(1) as f64);
        let warm_b_ns_per_row = warm_b_ns / (rounds as f64 * total_eval_rows.max(1) as f64);
        let warm_c_ns_per_row = warm_c_ns / (rounds as f64 * total_eval_rows.max(1) as f64);
        let cold_b_us_per_page = cold_b_us / num_pages;
        let break_even_reads = if warm_b_us_per_page >= warm_a_us_per_page {
            f64::INFINITY
        } else if cold_b_us_per_page <= warm_a_us_per_page {
            1.0
        } else {
            (cold_b_us_per_page - warm_b_us_per_page) / (warm_a_us_per_page - warm_b_us_per_page)
        };

        drop(pages_a);
        drop(pages_b);
        drop(pages_c);
        assert_eq!(
            pool_b.used_bytes(),
            base_page_bytes,
            "dropping CachedRerankPages must release all derived column pool bytes"
        );
        assert_eq!(
            pool_c.used_bytes(),
            base_page_bytes,
            "dropping Path C CachedRerankPages must release all derived column pool bytes"
        );

        Ok(serde_json::json!({
            "pages": page_docs.len(),
            "eval_rows": total_eval_rows,
            "matches": matches_a,
            "base_page_bytes": base_page_bytes,
            "cold_path_a_us": cold_a_us,
            "cold_build_us": cold_b_us,
            "cold_path_c_us": cold_c_us,
            "cold_build_us_per_page": cold_b_us_per_page,
            "retained_bytes": retained_bytes,
            "retained_bytes_c": retained_bytes_c,
            "retained_pct_of_pages": if base_page_bytes > 0 {
                (retained_bytes as f64 * 100.0) / base_page_bytes as f64
            } else {
                0.0
            },
            "fallback_pages": fallback_pages,
            "path_c_supported_pages": path_c_supported_pages,
            "warm_path_a_us_per_page": warm_a_us_per_page,
            "warm_path_b_us_per_page": warm_b_us_per_page,
            "warm_path_c_us_per_page": warm_c_us_per_page,
            "warm_path_a_ns_per_row": warm_a_ns_per_row,
            "warm_path_b_ns_per_row": warm_b_ns_per_row,
            "warm_path_c_ns_per_row": warm_c_ns_per_row,
            "speedup": if warm_b_us_per_page > 0.0 {
                warm_a_us_per_page / warm_b_us_per_page
            } else {
                0.0
            },
            "speedup_c_vs_a": if warm_c_us_per_page > 0.0 {
                warm_a_us_per_page / warm_c_us_per_page
            } else {
                0.0
            },
            "break_even_reads_per_page": if break_even_reads.is_finite() {
                serde_json::json!(break_even_reads)
            } else {
                serde_json::Value::Null
            },
        }))
    }

    /// Benchmark Path A (slab JSON at rerank) vs Path B (derived columns at rerank) vs
    /// Path C (pre-scoring cached bitmask before approximate posting scoring) across
    /// compact posting pages + cached rerank pages, reporting rows scored and latency.
    #[allow(clippy::too_many_arguments)]
    pub fn benchmark_compact_prescore_path_abc(
        page_docs: &[Vec<VersionedDocument>],
        encoding: s3v_index::Encoding,
        metric: s3v_proto::Metric,
        query: &[f32],
        filter: Option<&s3v_filter::Filter>,
        top_k: usize,
        rerank: usize,
        warm_rounds: usize,
        pool_budget: usize,
    ) -> Result<serde_json::Value> {
        let dim = query.len();
        let center = vec![0.0_f64; dim];
        let mut owned_postings = Vec::with_capacity(page_docs.len());
        let pool_a = super::read_cache::SharedSnapshotBytePool::new(pool_budget);
        let pool_b = super::read_cache::SharedSnapshotBytePool::new(pool_budget);
        let pool_c = super::read_cache::SharedSnapshotBytePool::new(pool_budget);
        let mut pages_a = Vec::with_capacity(page_docs.len());
        let mut pages_b = Vec::with_capacity(page_docs.len());
        let mut pages_c = Vec::with_capacity(page_docs.len());
        for docs in page_docs {
            let encoded = s3v_index::compact_candidates::encode_with_metric(
                encoding,
                metric,
                &center,
                dim,
                docs.iter().map(|doc| (0_u32, doc)),
            )?;
            let owned = s3v_index::compact_candidates::decode_owned(&encoded, encoding, dim)?;
            owned_postings.push(owned);

            let mut pa = super::CachedRerankPage::from_validated_sorted_vec(docs.clone(), metric);
            assert!(pool_a.try_reserve(
                super::read_cache::PoolEvictionTier::Rerank,
                pa.resident_bytes_estimate(),
            ));
            pa.attach_derived_pool(Arc::clone(&pool_a), None);
            pages_a.push(pa);

            let mut pb = super::CachedRerankPage::from_validated_sorted_vec(docs.clone(), metric);
            assert!(pool_b.try_reserve(
                super::read_cache::PoolEvictionTier::Rerank,
                pb.resident_bytes_estimate(),
            ));
            pb.attach_derived_pool(Arc::clone(&pool_b), None);
            pages_b.push(pb);

            let mut pc = super::CachedRerankPage::from_validated_sorted_vec(docs.clone(), metric);
            assert!(pool_c.try_reserve(
                super::read_cache::PoolEvictionTier::Rerank,
                pc.resident_bytes_estimate(),
            ));
            pc.attach_derived_pool(Arc::clone(&pool_c), None);
            pages_c.push(pc);
        }

        let schema = s3v_proto::IndexSchema {
            version: s3v_proto::model::FORMAT_VERSION,
            dimension: dim,
            metric,
        };
        let mut scratch =
            s3v_index::compact_candidates::ClusterScoringScratch::<4>::with_capacity(encoding, dim);
        let q_rot = matches!(
            encoding,
            s3v_index::Encoding::RaBitQ
                | s3v_index::Encoding::ExRaBitQ2
                | s3v_index::Encoding::ExRaBitQ4
        )
        .then(|| s3v_index::rabitq::rotate(dim, &center).ok())
        .flatten();
        let query_coords = s3v_index::coordinates(metric, query);
        let q_rot_vec = if matches!(
            encoding,
            s3v_index::Encoding::RaBitQ
                | s3v_index::Encoding::ExRaBitQ2
                | s3v_index::Encoding::ExRaBitQ4
        ) {
            s3v_index::rabitq::rotate(dim, &query_coords).ok()
        } else {
            None
        };
        let total_rows: usize = page_docs.iter().map(Vec::len).sum();
        let mut mask_buf = Vec::new();

        let mut run_pass = |rerank_pages: &[super::CachedRerankPage],
                            use_derived: bool,
                            use_prescore_mask: bool,
                            mask_buf: &mut Vec<u64>|
         -> Result<(Vec<String>, usize, usize)> {
            let mut candidates: Vec<(f64, usize, usize)> = Vec::new();
            let mut approx_rows_scored = 0usize;
            for (page_idx, (owned, rpage)) in owned_postings.iter().zip(rerank_pages).enumerate() {
                let mask_ready = if use_prescore_mask && let Some(f) = filter {
                    rpage.fill_filter_mask_with_derived(f, mask_buf)?
                } else {
                    false
                };
                if mask_ready {
                    approx_rows_scored += mask_buf
                        .iter()
                        .map(|w| w.count_ones() as usize)
                        .sum::<usize>()
                        .min(owned.len());
                } else {
                    approx_rows_scored += owned.len();
                }
                let mut scorer = scratch.prepare(
                    encoding,
                    dim,
                    Some(&center),
                    metric,
                    query,
                    None,
                    q_rot_vec.as_deref(),
                    q_rot.as_deref(),
                    None,
                    None,
                )?;
                let mut cutoff = f64::INFINITY;
                scorer.score_page_with_rows_masked(
                    owned,
                    &mut cutoff,
                    false,
                    |_| false,
                    mask_ready.then_some(mask_buf.as_slice()),
                    |row_in_page, _, _, _, distance, _| {
                        candidates.push((distance, page_idx, row_in_page as usize));
                    },
                )?;
            }
            candidates.sort_by(|a, b| {
                a.0.total_cmp(&b.0)
                    .then_with(|| (a.1, a.2).cmp(&(b.1, b.2)))
            });
            candidates.truncate(rerank);
            let mut exact_rows_scored = 0usize;
            let mut decoded_slab: Vec<f32> = Vec::new();
            let mut prepared: Vec<(usize, usize, Option<std::ops::Range<usize>>)> =
                Vec::with_capacity(candidates.len());
            for &(_, page_idx, row) in &candidates {
                let page = &rerank_pages[page_idx];
                if let Some(f) = filter
                    && !page.matches_filter_at_with_derived(row, f, use_derived)?
                {
                    continue;
                }
                exact_rows_scored += 1;
                let decoded_range = if page.vector_f32_slice(row).is_some() {
                    None
                } else {
                    let start = decoded_slab.len();
                    page.append_vector_into(row, &mut decoded_slab);
                    Some(start..decoded_slab.len())
                };
                prepared.push((page_idx, row, decoded_range));
            }
            let prevalidated = prepared.iter().map(|(page_idx, row, decoded_range)| {
                let page = &rerank_pages[*page_idx];
                let vector = match decoded_range {
                    None => page
                        .vector_f32_slice(*row)
                        .expect("F32 slice checked during preparation"),
                    Some(range) => &decoded_slab[range.clone()],
                };
                Ok(crate::PrevalidatedBorrowedRecord {
                    key: page.key_at(*row),
                    sequence: page.sequence_at(*row),
                    vector,
                    inv_norm: page.inv_norm_at(*row),
                })
            });
            let hits = crate::score_prevalidated_borrowed_and_overlay_records(
                &schema,
                prevalidated,
                std::iter::empty(),
                query,
                top_k,
                filter,
            )?;
            let keys = hits.into_iter().map(|h| h.key).collect();
            Ok((keys, approx_rows_scored, exact_rows_scored))
        };

        // Warm once (also builds derived columns for B/C) & verify 0 mismatches across A/B/C and JSON.
        let (keys_a, approx_a, exact_a) = run_pass(&pages_a, false, false, &mut mask_buf)?;
        let (keys_b, approx_b, exact_b) = run_pass(&pages_b, true, false, &mut mask_buf)?;
        let (keys_c, approx_c, exact_c) = run_pass(&pages_c, true, true, &mut mask_buf)?;
        assert_eq!(keys_a, keys_b, "Path A vs Path B compact hits mismatch");
        if let Some(f) = filter {
            let mut json_eligible = 0usize;
            for docs in page_docs {
                for doc in docs {
                    if s3v_filter::matches(f, &doc.document.metadata) {
                        json_eligible += 1;
                    }
                }
            }
            if json_eligible <= rerank && approx_c == json_eligible {
                assert_eq!(exact_c, json_eligible);
            }
        } else {
            assert_eq!(keys_a, keys_c, "Unfiltered Path A vs Path C mismatch");
        }

        let rounds = warm_rounds.max(1);
        let mut ns_a = 0.0_f64;
        let mut ns_b = 0.0_f64;
        let mut ns_c = 0.0_f64;
        for round in 0..rounds {
            let mut measure = |rp: &[super::CachedRerankPage], d: bool, m: bool| -> Result<f64> {
                let t = std::time::Instant::now();
                let _ = run_pass(rp, d, m, &mut mask_buf)?;
                Ok(t.elapsed().as_nanos() as f64)
            };
            match round % 3 {
                0 => {
                    ns_a += measure(&pages_a, false, false)?;
                    ns_b += measure(&pages_b, true, false)?;
                    ns_c += measure(&pages_c, true, true)?;
                }
                1 => {
                    ns_b += measure(&pages_b, true, false)?;
                    ns_c += measure(&pages_c, true, true)?;
                    ns_a += measure(&pages_a, false, false)?;
                }
                _ => {
                    ns_c += measure(&pages_c, true, true)?;
                    ns_a += measure(&pages_a, false, false)?;
                    ns_b += measure(&pages_b, true, false)?;
                }
            }
        }
        let us_a = (ns_a / 1_000.0) / rounds as f64;
        let us_b = (ns_b / 1_000.0) / rounds as f64;
        let us_c = (ns_c / 1_000.0) / rounds as f64;

        Ok(serde_json::json!({
            "pages": page_docs.len(),
            "total_rows": total_rows,
            "hits_a": keys_a.len(),
            "hits_b": keys_b.len(),
            "hits_c": keys_c.len(),
            "approx_rows_scored_a": approx_a,
            "approx_rows_scored_b": approx_b,
            "approx_rows_scored_c": approx_c,
            "exact_rows_scored_a": exact_a,
            "exact_rows_scored_b": exact_b,
            "exact_rows_scored_c": exact_c,
            "warm_us_a": us_a,
            "warm_us_b": us_b,
            "warm_us_c": us_c,
            "speedup_c_vs_a": if us_c > 0.0 { us_a / us_c } else { 0.0 },
            "speedup_c_vs_b": if us_c > 0.0 { us_b / us_c } else { 0.0 },
        }))
    }
}

fn delta_overlay_charge(overlay: &replay_cache::ReplayOverlay) -> usize {
    let tombstone_bytes = overlay
        .changed
        .len()
        .saturating_sub(overlay.records.len())
        .saturating_mul(128);
    overlay.records.values().fold(
        1024usize.saturating_add(tombstone_bytes),
        |total, record| total.saturating_add(record_charge(record)),
    )
}

pub(super) fn posting_filter_index_charge(index: &s3v_format::PostingFilterIndex) -> usize {
    const POSTING_FILTER_ENTRY_OVERHEAD: usize = 256;
    index
        .resident_bytes()
        .saturating_add(POSTING_FILTER_ENTRY_OVERHEAD)
}

pub(super) fn hierarchical_partition_charge(partition: &HierarchicalL1Partition) -> usize {
    let mut total = 1024usize.saturating_add(
        partition
            .clusters
            .capacity()
            .saturating_mul(size_of::<s3v_index::centroid_blocks::Cluster>()),
    );
    if let Some(filter_ref) = &partition.posting_filters {
        total = total
            .saturating_add(size_of::<s3v_format::PostingFilterRef>())
            .saturating_add(filter_ref.object.key.capacity())
            .saturating_add(filter_ref.object.sha256.capacity());
    }
    let uses_rabitq_rotation = matches!(
        partition.compact_encoding,
        Some(
            s3v_index::Encoding::RaBitQ
                | s3v_index::Encoding::ExRaBitQ2
                | s3v_index::Encoding::ExRaBitQ4
        )
    );
    for cluster in &partition.clusters {
        let dim = cluster.center.len();
        let padded_rot_dim = if uses_rabitq_rotation && dim > 0 {
            dim.next_power_of_two()
        } else {
            0
        };
        // Account for base `Vec<f64>` center plus lazy `OnceLock` `flat_centers` (f32),
        // padded `rotated_centers_f32` (f32), and `shared_centers` (f64) materialized per query.
        let lazy_center_bytes = dim
            .saturating_mul(size_of::<f32>() + size_of::<f64>())
            .saturating_add(padded_rot_dim.saturating_mul(size_of::<f32>()))
            .saturating_add(64);
        let filter_term_bytes = cluster
            .filter_terms
            .as_ref()
            .map_or(0, |terms| terms.capacity().saturating_mul(size_of::<u64>()));
        let filter_hint_bytes = cluster.filter_hints.as_ref().map_or(0, |hints| {
            hints
                .fields
                .keys()
                .map(|field| {
                    field
                        .capacity()
                        .saturating_add(size_of::<String>())
                        .saturating_add(size_of::<s3v_index::centroid_blocks::ClusterFieldHint>())
                        .saturating_add(64)
                })
                .sum()
        });
        let meta_bytes = cluster
            .columnar_rerank_meta
            .capacity()
            .saturating_mul(size_of::<s3v_format::ColumnarRerankPageMeta>())
            .saturating_add(
                cluster
                    .posting_row_offsets
                    .capacity()
                    .saturating_mul(size_of::<u32>()),
            );
        let descriptor_bytes = cluster
            .rerank_range_descriptors
            .capacity()
            .saturating_mul(size_of::<Option<s3v_format::EnvelopeRangeDescriptor>>())
            .saturating_add(
                cluster
                    .rerank_range_descriptors
                    .iter()
                    .flatten()
                    .map(s3v_format::EnvelopeRangeDescriptor::heap_bytes)
                    .sum::<usize>(),
            );
        let object_ref_bytes: usize = cluster
            .pages
            .iter()
            .chain(cluster.rerank_pages.iter())
            .map(|reference| {
                size_of::<ObjectRef>()
                    .saturating_add(reference.key.capacity())
                    .saturating_add(reference.sha256.capacity())
            })
            .sum();
        total = total
            .saturating_add(256)
            .saturating_add(cluster.center.capacity().saturating_mul(size_of::<f64>()))
            .saturating_add(lazy_center_bytes)
            .saturating_add(filter_term_bytes)
            .saturating_add(filter_hint_bytes)
            .saturating_add(meta_bytes)
            .saturating_add(descriptor_bytes)
            .saturating_add(object_ref_bytes);
    }
    total
}

pub(super) fn json_value_charge(value: &serde_json::Value) -> usize {
    match value {
        serde_json::Value::Null | serde_json::Value::Bool(_) => 5,
        serde_json::Value::Number(_) => 16,
        serde_json::Value::String(s) => s.len().saturating_add(2),
        serde_json::Value::Array(items) => {
            let elems: usize = items.iter().map(json_value_charge).sum();
            elems
                .saturating_add(items.len().saturating_sub(1))
                .saturating_add(2)
        }
        serde_json::Value::Object(map) => {
            let entries: usize = map
                .iter()
                .map(|(k, v)| {
                    k.len()
                        .saturating_add(3)
                        .saturating_add(json_value_charge(v))
                })
                .sum();
            entries
                .saturating_add(map.len().saturating_sub(1))
                .saturating_add(2)
        }
    }
}

pub(super) fn centroid_page_scratch_charge(records: &[VersionedDocument]) -> usize {
    records
        .iter()
        .try_fold(
            centroid_page_budget::CENTROID_PAGE_SCRATCH_OVERHEAD,
            |charge, record| charge.checked_add(record_charge(record)),
        )
        .unwrap_or(usize::MAX)
}

pub(super) fn document_charge(doc: &s3v_proto::Document) -> usize {
    128usize
        .saturating_add(doc.vector.capacity().saturating_mul(size_of::<f32>()))
        .saturating_add(2usize.saturating_mul(doc.key.capacity()))
        .saturating_add(doc.text.as_ref().map_or(0, String::capacity))
        .saturating_add(
            doc.metadata
                .iter()
                .map(|(field, value)| {
                    256usize
                        .saturating_add(field.capacity())
                        .saturating_add(8usize.saturating_mul(super::json_value_charge(value)))
                })
                .fold(0usize, usize::saturating_add),
        )
}

pub(super) fn record_charge(record: &VersionedDocument) -> usize {
    document_charge(&record.document)
}

#[cfg(test)]
mod slice2_cache_tests {
    use super::*;
    use crate::snapshot::{
        CentroidPageData, CompactPageRecords, ProtectedCandidateBatch,
        SharedCompactWorkspaceBudget, UnitObserver,
    };
    use s3v_proto::{
        CommitToken, Document, FORMAT_VERSION, IndexSchema, ManifestRef, Metric, Mutation,
        WalBatch, WalRef,
    };
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::sync::Notify;

    struct BarrierPageView {
        object: ObjectRef,
        entered: Arc<Notify>,
        release: Arc<Notify>,
        reads: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl ProtectedCheckpointView for BarrierPageView {
        fn packed(&self) -> bool {
            true
        }
        fn page_count(&self) -> usize {
            1
        }
        fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
            true
        }
        fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
            CanonicalPageIdentity {
                object: std::borrow::Cow::Borrowed(&self.object),
                watermark: 1,
                first: "a",
                last: "a",
                bytes: self.object.bytes,
                summary: None,
            }
        }
        fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
            None
        }
        fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
            None
        }
        async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
            self.reads.fetch_add(1, Ordering::SeqCst);
            let released = self.release.notified();
            tokio::pin!(released);
            released.as_mut().enable();
            self.entered.notify_one();
            released.await;
            Ok(BTreeMap::from([(
                "a".to_owned(),
                VersionedDocument {
                    sequence: 1,
                    document: Document {
                        key: "a".to_owned(),
                        vector: vec![1.0, 0.0],
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                },
            )]))
        }
        async fn read_centroid_page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
        ) -> Result<CentroidPageData> {
            unreachable!()
        }
        async fn read_centroid_page_with_budget(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: &SharedDecodedCentroidPageBudget,
        ) -> Result<CentroidPageData> {
            unreachable!()
        }
        async fn read_rerank_page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
        ) -> Result<Vec<VersionedDocument>> {
            unreachable!()
        }
        async fn read_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _: usize,
            _: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            unreachable!()
        }
        async fn read_rerank_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            unreachable!()
        }
        async fn read_candidate_batch(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: s3v_index::Encoding,
        ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
            unreachable!()
        }
    }

    struct EmptyStore;

    #[async_trait::async_trait]
    impl crate::snapshot::SnapshotRead for EmptyStore {
        async fn get(&self, _: &ObjectRef) -> Result<bytes::Bytes> {
            unreachable!()
        }
    }

    struct EmptyFactory;

    #[async_trait::async_trait]
    impl ProtectedCheckpointFactory for EmptyFactory {
        async fn original(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<(Records, Option<crate::snapshot::TextArchiveData>)> {
            unreachable!()
        }
        async fn records(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<(Records, u64)> {
            unreachable!()
        }
        async fn keys(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
            _: &BTreeSet<&str>,
        ) -> Result<Records> {
            unreachable!()
        }
        async fn page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
            _: &str,
            _: usize,
            _: &BTreeSet<&str>,
        ) -> Result<Records> {
            unreachable!()
        }
        async fn open_view(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<ProtectedView> {
            unreachable!()
        }
    }

    #[test]
    fn wal_caches_retain_more_than_256_entries() {
        let mut cache = SnapshotCache::new(
            64 * 1024 * 1024,
            Arc::new(EmptyFactory),
            Arc::new(UnitObserver),
        );
        cache.enable_wal_key_summaries();
        cache.enable_verified_wal_decode_reuse();

        let id = IndexId {
            tenant: "t".into(),
            index: "i".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let budget = SharedWalBatchBudget::new(Arc::new(UnitObserver));
        for seq in 1..=300u64 {
            let key = WalKey {
                index: id.clone(),
                schema: schema.clone(),
                reference: WalRef {
                    request_id: format!("req-{seq}"),
                    digest: "0".repeat(64),
                    object: ObjectRef {
                        key: format!("v1/tenants/t/indexes/i/slots/{seq}"),
                        sha256: "a".repeat(64),
                        bytes: 128,
                    },
                    slot: Some(seq),
                    token: CommitToken {
                        first_sequence: seq,
                        last_sequence: seq,
                    },
                },
            };
            let batch = WalBatch {
                format_version: FORMAT_VERSION,
                index: id.clone(),
                schema_version: FORMAT_VERSION,
                request_id: format!("req-{seq}"),
                mutations: vec![Mutation::Delete {
                    key: format!("k-{seq}"),
                }],
            };
            super::super::WalKeySummary::remember(
                cache.wal_key_summaries.as_ref().unwrap(),
                &cache.wal,
                &key,
                &batch,
            );
            let retained =
                cache
                    .wal
                    .remember(key.clone(), budget.retain(batch, 128).unwrap(), 1024);
            cache.live_wal.as_ref().unwrap().observe(&key, &retained);
        }
        assert_eq!(cache.wal.len(), 300);
        assert_eq!(cache.wal_key_summary_usage().0, 300);
        assert!(cache.verified_wal_decode_directory_usage().0 > 0);
        assert_eq!(cache.verified_wal_decode_directory_usage().2, 256 * 1024);
    }

    #[tokio::test]
    async fn wal_cache_scales_entries_with_budget_and_reclaims_wal_budget_without_evicting_quiet_tenant()
     {
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let make_key = |tenant: &str, seq: u64| WalKey {
            index: IndexId {
                tenant: tenant.into(),
                index: "idx".into(),
            },
            schema: schema.clone(),
            reference: WalRef {
                request_id: format!("req-{tenant}-{seq}"),
                digest: "0".repeat(64),
                object: ObjectRef {
                    key: format!("v1/tenants/{tenant}/indexes/idx/slots/{seq}"),
                    sha256: "a".repeat(64),
                    bytes: 128,
                },
                slot: Some(seq),
                token: CommitToken {
                    first_sequence: seq,
                    last_sequence: seq,
                },
            },
        };
        let make_batch = |tenant: &str, seq: u64| WalBatch {
            format_version: FORMAT_VERSION,
            index: IndexId {
                tenant: tenant.into(),
                index: "idx".into(),
            },
            schema_version: FORMAT_VERSION,
            request_id: format!("req-{tenant}-{seq}"),
            mutations: vec![Mutation::Delete {
                key: format!("k-{tenant}-{seq}"),
            }],
        };

        // 1. With a 512 MiB cache budget (64 MiB wal_budget), cache.wal and wal_key_summaries
        //    scale well past the old hardcoded 1,024-entry cap.
        let mut big_cache = SnapshotCache::new(
            512 * 1024 * 1024,
            Arc::new(EmptyFactory),
            Arc::new(UnitObserver),
        );
        big_cache.enable_wal_key_summaries();
        let big_budget = SharedWalBatchBudget::new(Arc::new(UnitObserver));
        for seq in 1..=1_500u64 {
            let key = make_key("solo", seq);
            let batch = make_batch("solo", seq);
            super::super::WalKeySummary::remember(
                big_cache.wal_key_summaries.as_ref().unwrap(),
                &big_cache.wal,
                &key,
                &batch,
            );
            big_cache
                .wal
                .remember(key, big_budget.retain(batch, 128).unwrap(), 1024);
        }
        assert_eq!(
            big_cache.wal.len(),
            1_500,
            "cache.wal must scale past 1,024 entries when budget allows"
        );
        assert_eq!(
            big_cache.wal_key_summary_usage().0,
            1_500,
            "wal_key_summaries must scale past 1,024 entries when budget allows"
        );

        // 2. Under a tight SharedWalBatchBudget (16 batches total: 4 quiet + 12 noisy),
        //    loading a 13th noisy WAL batch via load_wal must self-evict noisy entries
        //    from cache.wal (NOT quiet entries!) and succeed without Error::Capacity.
        let cache = SnapshotCache::new(
            64 * 1024 * 1024,
            Arc::new(EmptyFactory),
            Arc::new(UnitObserver),
        );
        let encode_test_slot = |id: &IndexId, seq: u64, batch: &WalBatch| {
            let batch_digest = s3v_format::layout::checksum(&serde_json::to_vec(batch).unwrap());
            let token = CommitToken {
                first_sequence: seq,
                last_sequence: seq,
            };
            let record = s3v_proto::slot::SlotRecord::Data(s3v_proto::slot::SlotData {
                plan: s3v_proto::slot::SlotPlan {
                    header: s3v_proto::slot::SlotHeader {
                        slot_format_version: s3v_proto::slot::SLOT_FORMAT_VERSION,
                        index: id.clone(),
                        slot: seq,
                        kind: s3v_proto::slot::SlotKind::Data,
                        epoch: 1,
                        owner: "w".into(),
                        attempt_id: "00000000-0000-4000-8000-000000000001".into(),
                    },
                    schema_version: schema.version,
                    request_id: batch.request_id.clone(),
                    batch_digest: batch_digest.clone(),
                    token: token.clone(),
                },
                batch: batch.clone(),
            });
            let encoded = s3v_format::slot::encode_slot(&record, id, &schema).unwrap();
            (encoded, batch_digest, token)
        };
        let noisy_id = IndexId {
            tenant: "noisy".into(),
            index: "idx".into(),
        };
        let seq13 = 13u64;
        let batch13 = make_batch("noisy", seq13);
        let (encoded13, digest13, token13) = encode_test_slot(&noisy_id, seq13, &batch13);
        let entry_bytes = encoded13.len() as u64;
        let tight_budget = SharedWalBatchBudget::with_capacity(
            (entry_bytes as usize) * 16,
            Arc::new(UnitObserver),
        )
        .unwrap();
        let mut quiet_keys = Vec::new();
        for seq in 1..=4u64 {
            let key = make_key("quiet", seq);
            let batch = make_batch("quiet", seq);
            cache.wal.remember(
                key.clone(),
                tight_budget.retain(batch, entry_bytes).unwrap(),
                1024,
            );
            quiet_keys.push(key);
        }
        for seq in 1..=12u64 {
            let key = make_key("noisy", seq);
            let batch = make_batch("noisy", seq);
            cache
                .wal
                .remember(key, tight_budget.retain(batch, entry_bytes).unwrap(), 1024);
        }
        assert_eq!(tight_budget.reserved_bytes(), (entry_bytes as usize) * 16);

        let slot_key13 = s3v_format::layout::slot_key(&noisy_id, seq13).unwrap();
        let ref13 = WalRef {
            request_id: batch13.request_id.clone(),
            digest: digest13,
            object: ObjectRef {
                key: slot_key13.clone(),
                sha256: s3v_format::layout::checksum(&encoded13),
                bytes: entry_bytes,
            },
            slot: Some(seq13),
            token: token13,
        };
        struct OneSlotStore {
            key: String,
            bytes: bytes::Bytes,
        }
        #[async_trait::async_trait]
        impl super::super::SnapshotRead for OneSlotStore {
            async fn get(&self, reference: &ObjectRef) -> Result<bytes::Bytes> {
                if reference.key == self.key {
                    Ok(self.bytes.clone())
                } else {
                    Err(Error::Corrupt("missing test slot".into()))
                }
            }
        }
        let store = OneSlotStore {
            key: slot_key13,
            bytes: encoded13,
        };
        let snap13 = Snapshot {
            schema: schema.clone(),
            cursor: seq13,
            manifest: None,
            wal: vec![ref13],
            slot_cut: None,
            wal_floor: 0,
        };
        let loaded = super::super::wal_replay::load_wal(
            &store,
            &noisy_id,
            &snap13,
            Some(&cache),
            &tight_budget,
            None,
        )
        .await
        .expect("load_wal must self-evict cache.wal under SharedWalBatchBudget pressure");
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].request_id, "req-noisy-13");
        drop(loaded);
        for qk in &quiet_keys {
            assert!(
                cache.wal.get(qk).is_some(),
                "quiet WAL entry {} must survive noisy budget reclamation",
                qk.reference.request_id
            );
        }

        // 3. Exact 4-quiet / 4-noisy boundary: 5th noisy batch needs only 1 eviction and must
        //    keep ALL 4 quiet entries intact (no over-eviction batching).
        let boundary_cache = SnapshotCache::new(
            64 * 1024 * 1024,
            Arc::new(EmptyFactory),
            Arc::new(UnitObserver),
        );
        let boundary_budget =
            SharedWalBatchBudget::with_capacity((entry_bytes as usize) * 8, Arc::new(UnitObserver))
                .unwrap();
        let mut bq_keys = Vec::new();
        for seq in 1..=4u64 {
            let key = make_key("quiet", seq);
            boundary_cache.wal.remember(
                key.clone(),
                boundary_budget
                    .retain(make_batch("quiet", seq), entry_bytes)
                    .unwrap(),
                1024,
            );
            bq_keys.push(key);
        }
        for seq in 1..=4u64 {
            boundary_cache.wal.remember(
                make_key("noisy", seq),
                boundary_budget
                    .retain(make_batch("noisy", seq), entry_bytes)
                    .unwrap(),
                1024,
            );
        }
        let b5_batch = make_batch("noisy", 5);
        let (b5_enc, b5_dig, b5_tok) = encode_test_slot(&noisy_id, 5, &b5_batch);
        let b5_key = s3v_format::layout::slot_key(&noisy_id, 5).unwrap();
        let b5_store = OneSlotStore {
            key: b5_key.clone(),
            bytes: b5_enc.clone(),
        };
        let b5_snap = Snapshot {
            schema: schema.clone(),
            cursor: 5,
            manifest: None,
            wal: vec![WalRef {
                request_id: b5_batch.request_id.clone(),
                digest: b5_dig,
                object: ObjectRef {
                    key: b5_key,
                    sha256: s3v_format::layout::checksum(&b5_enc),
                    bytes: b5_enc.len() as u64,
                },
                slot: Some(5),
                token: b5_tok,
            }],
            slot_cut: None,
            wal_floor: 0,
        };
        let b5_loaded = super::super::wal_replay::load_wal(
            &b5_store,
            &noisy_id,
            &b5_snap,
            Some(&boundary_cache),
            &boundary_budget,
            None,
        )
        .await
        .expect("4-quiet/4-noisy boundary must evict 1 noisy entry and succeed");
        drop(b5_loaded);
        assert_eq!(boundary_cache.wal.len(), 8);
        for qk in &bq_keys {
            assert!(
                boundary_cache.wal.get(qk).is_some(),
                "quiet boundary entry {} must survive 1-entry noisy eviction",
                qk.reference.request_id
            );
        }

        // 4. Oversized reservation (> budget.capacity_bytes()) must fail immediately with 0 evictions.
        let oversized_err = super::super::wal_replay::retain_wal_batch_with_cache_eviction(
            &boundary_budget,
            &boundary_cache,
            "noisy",
            make_batch("noisy", 99),
            (boundary_budget.capacity_bytes() as u64) + 1,
        );
        assert!(matches!(oversized_err, Err(Error::Capacity(_))));
        assert_eq!(
            boundary_cache.wal.len(),
            8,
            "oversized WAL reservation must not evict any cached entries"
        );
    }

    #[tokio::test]
    async fn packed_page_coalesces_concurrent_loads_when_ram_caching_is_disabled() {
        let mut cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(EmptyFactory),
            Arc::new(UnitObserver),
        );
        cache.share_checkpoint_loads(false);
        let cache = Arc::new(cache);
        let store = Arc::new(EmptyStore);
        let view = Arc::new(BarrierPageView {
            object: ObjectRef {
                key: "page-0".into(),
                sha256: "b".repeat(64),
                bytes: 64,
            },
            entered: Arc::new(Notify::new()),
            release: Arc::new(Notify::new()),
            reads: AtomicUsize::new(0),
        });
        let key = CheckpointKey::new(
            IndexId {
                tenant: "t".into(),
                index: "i".into(),
            },
            IndexSchema {
                version: FORMAT_VERSION,
                dimension: 2,
                metric: Metric::Euclidean,
            },
            ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 1,
                object: ObjectRef {
                    key: "manifest".into(),
                    sha256: "c".repeat(64),
                    bytes: 64,
                },
            },
        );

        let f1 = tokio::spawn({
            let cache = Arc::clone(&cache);
            let store = Arc::clone(&store);
            let view = Arc::clone(&view);
            let key = key.clone();
            async move {
                cache
                    .packed_page(store.as_ref(), &key, view.as_ref(), 0)
                    .await
            }
        });
        view.entered.notified().await;
        let f2 = tokio::spawn({
            let cache = Arc::clone(&cache);
            let store = Arc::clone(&store);
            let view = Arc::clone(&view);
            let key = key.clone();
            async move {
                cache
                    .packed_page(store.as_ref(), &key, view.as_ref(), 0)
                    .await
            }
        });
        tokio::task::yield_now().await;
        view.release.notify_one();
        assert_eq!(f1.await.unwrap().unwrap().len(), 1);
        assert_eq!(f2.await.unwrap().unwrap().len(), 1);
        assert_eq!(view.reads.load(Ordering::SeqCst), 1);

        // Sequential call still fetches when cache_packed_pages=false.
        view.release.notify_one();
        cache
            .packed_page(store.as_ref(), &key, view.as_ref(), 0)
            .await
            .unwrap();
        assert_eq!(view.reads.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn packed_page_keys_caches_narrow_point_lookups_and_honors_eviction() {
        struct SelectivePageView {
            object: ObjectRef,
            page_reads: AtomicUsize,
            key_reads: AtomicUsize,
            last_requested_keys: Mutex<Vec<String>>,
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointView for SelectivePageView {
            fn packed(&self) -> bool {
                true
            }
            fn page_count(&self) -> usize {
                1
            }
            fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
                true
            }
            fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
                CanonicalPageIdentity {
                    object: std::borrow::Cow::Borrowed(&self.object),
                    watermark: 1,
                    first: "a",
                    last: "z",
                    bytes: self.object.bytes,
                    summary: None,
                }
            }
            fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
                None
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                None
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                self.page_reads.fetch_add(1, Ordering::SeqCst);
                Ok((0..12)
                    .map(|idx| {
                        let k = format!("k{idx:02}");
                        (
                            k.clone(),
                            VersionedDocument {
                                sequence: 1,
                                document: Document {
                                    key: k,
                                    vector: vec![1.0, idx as f32],
                                    metadata: BTreeMap::new(),
                                    text: None,
                                },
                            },
                        )
                    })
                    .collect())
            }
            async fn read_page_keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                keys: &BTreeSet<&str>,
            ) -> Result<Records> {
                self.key_reads.fetch_add(1, Ordering::SeqCst);
                *self.last_requested_keys.lock().unwrap() =
                    keys.iter().map(|k| (*k).to_owned()).collect();
                let mut out = Records::new();
                for idx in 0..12 {
                    let k = format!("k{idx:02}");
                    if keys.contains(k.as_str()) {
                        out.insert(
                            k.clone(),
                            VersionedDocument {
                                sequence: 1,
                                document: Document {
                                    key: k,
                                    vector: vec![1.0, idx as f32],
                                    metadata: BTreeMap::new(),
                                    text: None,
                                },
                            },
                        );
                    }
                }
                Ok(out)
            }
            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedDecodedCentroidPageBudget,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: s3v_index::Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
        }

        let mut cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(EmptyFactory),
            Arc::new(UnitObserver),
        );
        cache.share_checkpoint_loads(true);
        let store = EmptyStore;
        let view = SelectivePageView {
            object: ObjectRef {
                key: "page-0".into(),
                sha256: "b".repeat(64),
                bytes: 64,
            },
            page_reads: AtomicUsize::new(0),
            key_reads: AtomicUsize::new(0),
            last_requested_keys: Mutex::new(Vec::new()),
        };
        let key = CheckpointKey::new(
            IndexId {
                tenant: "t".into(),
                index: "i".into(),
            },
            IndexSchema {
                version: FORMAT_VERSION,
                dimension: 2,
                metric: Metric::Euclidean,
            },
            ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 1,
                object: ObjectRef {
                    key: "manifest".into(),
                    sha256: "c".repeat(64),
                    bytes: 64,
                },
            },
        );

        // Cold narrow point lookup (<= 8 keys) reads selectively without loading the full page.
        let req1 = BTreeSet::from(["k01", "absent"]);
        let res1 = cache
            .packed_page_keys(&store, &key, &view, 0, &req1)
            .await
            .unwrap();
        assert_eq!(view.page_reads.load(Ordering::SeqCst), 0);
        assert_eq!(view.key_reads.load(Ordering::SeqCst), 1);
        assert!(res1.contains_key("k01"));
        assert!(!res1.contains_key("absent"));

        // Repeated lookup hits both positive and negative point-record entries in RAM.
        let res2 = cache
            .packed_page_keys(&store, &key, &view, 0, &req1)
            .await
            .unwrap();
        assert_eq!(view.key_reads.load(Ordering::SeqCst), 1);
        assert_eq!(res2.len(), 1);
        assert!(res2.contains_key("k01"));

        // Partial overlap only requests the missing key from storage.
        let req3 = BTreeSet::from(["k01", "k02", "absent"]);
        let res3 = cache
            .packed_page_keys(&store, &key, &view, 0, &req3)
            .await
            .unwrap();
        assert_eq!(view.key_reads.load(Ordering::SeqCst), 2);
        assert_eq!(
            view.last_requested_keys.lock().unwrap().as_slice(),
            &["k02"]
        );
        assert_eq!(res3.len(), 2);
        assert!(res3.contains_key("k01"));
        assert!(res3.contains_key("k02"));

        // Wide key lookup (> 8 keys) falls back to full packed-page caching.
        let req_wide = BTreeSet::from([
            "k00", "k01", "k02", "k03", "k04", "k05", "k06", "k07", "k08",
        ]);
        let res_wide = cache
            .packed_page_keys(&store, &key, &view, 0, &req_wide)
            .await
            .unwrap();
        assert_eq!(view.page_reads.load(Ordering::SeqCst), 1);
        assert_eq!(res_wide.len(), 12);

        // Tenant eviction clears both packed_pages and packed_point_records.
        assert!(cache.evict_tenant("t") >= 4);
        cache
            .packed_page_keys(&store, &key, &view, 0, &req1)
            .await
            .unwrap();
        assert_eq!(view.page_reads.load(Ordering::SeqCst), 1);
        assert_eq!(view.key_reads.load(Ordering::SeqCst), 3);
    }

    fn dummy_columnar_header(tenant: &str, index: &str) -> s3v_format::ColumnarRerankHeader {
        s3v_format::ColumnarRerankHeader {
            index: IndexId {
                tenant: tenant.into(),
                index: index.into(),
            },
            schema: IndexSchema {
                version: FORMAT_VERSION,
                dimension: 2,
                metric: Metric::Euclidean,
            },
            cursor: 1,
            precision: s3v_format::VectorStoragePrecision::F32,
            row_count: 1,
            total_bytes: 64,
            key_offsets_offset: 16,
            key_offsets_len: 8,
            sorted_keys_offset: 24,
            sorted_keys_len: 4,
            sequences_offset: 28,
            sequences_len: 8,
            vectors_offset: 36,
            vectors_len: 8,
            metadata_offsets_offset: 44,
            metadata_offsets_len: 8,
            metadata_blob_offset: 52,
            metadata_blob_len: 12,
        }
    }

    #[test]
    fn columnar_rerank_index_cache_evicts_by_tenant_index_and_bounds_capacity() {
        let index_cache = ColumnarRerankIndexCache::default();
        assert!(index_cache.get("missing").is_none());

        let entry_a1 = Arc::new(CachedColumnarRerankIndex {
            header: dummy_columnar_header("tenant-a", "idx-1"),
            keys: vec!["k1".into()],
            sequences: vec![1],
        });
        let entry_a2 = Arc::new(CachedColumnarRerankIndex {
            header: dummy_columnar_header("tenant-a", "idx-2"),
            keys: vec!["k2".into()],
            sequences: vec![2],
        });
        let entry_b1 = Arc::new(CachedColumnarRerankIndex {
            header: dummy_columnar_header("tenant-b", "idx-1"),
            keys: vec!["k3".into()],
            sequences: vec![3],
        });

        index_cache.put("sha-a1".into(), Arc::clone(&entry_a1));
        index_cache.put("sha-a2".into(), Arc::clone(&entry_a2));
        index_cache.put("sha-b1".into(), Arc::clone(&entry_b1));
        assert_eq!(index_cache.get("sha-a1").unwrap().keys, vec!["k1"]);

        assert_eq!(
            index_cache.evict_index(&IndexId {
                tenant: "tenant-a".into(),
                index: "idx-1".into(),
            }),
            1
        );
        assert!(index_cache.get("sha-a1").is_none());
        assert!(index_cache.get("sha-a2").is_some());
        assert!(index_cache.get("sha-b1").is_some());

        assert_eq!(index_cache.evict_tenant("tenant-a"), 1);
        assert!(index_cache.get("sha-a2").is_none());
        assert!(index_cache.get("sha-b1").is_some());

        index_cache.clear();
        assert!(index_cache.get("sha-b1").is_none());

        // LRU capacity bound (4096 entries) evicts oldest entry on overflow.
        for i in 0..=MAX_COLUMNAR_RERANK_INDEX_CACHE_ENTRIES {
            index_cache.put(
                format!("sha-{i}"),
                Arc::new(CachedColumnarRerankIndex {
                    header: dummy_columnar_header("tenant-lru", "idx-lru"),
                    keys: vec![format!("k-{i}")],
                    sequences: vec![i as u64],
                }),
            );
        }
        assert!(index_cache.get("sha-0").is_none());
        assert!(
            index_cache
                .get(&format!("sha-{MAX_COLUMNAR_RERANK_INDEX_CACHE_ENTRIES}"))
                .is_some()
        );

        // SnapshotCache integration: evict_index & evict_tenant clean up columnar_rerank_indexes.
        let snapshot_cache =
            SnapshotCache::new(1024 * 1024, Arc::new(EmptyFactory), Arc::new(UnitObserver));
        snapshot_cache
            .columnar_rerank_indexes()
            .put("s-a1".into(), entry_a1);
        snapshot_cache
            .columnar_rerank_indexes()
            .put("s-a2".into(), entry_a2);
        snapshot_cache
            .columnar_rerank_indexes()
            .put("s-b1".into(), entry_b1);
        assert_eq!(
            snapshot_cache.evict_index(&IndexId {
                tenant: "tenant-a".into(),
                index: "idx-1".into(),
            }),
            1
        );
        assert!(
            snapshot_cache
                .columnar_rerank_indexes()
                .get("s-a1")
                .is_none()
        );
        assert_eq!(snapshot_cache.evict_tenant("tenant-a"), 1);
        assert!(
            snapshot_cache
                .columnar_rerank_indexes()
                .get("s-a2")
                .is_none()
        );
        assert!(
            snapshot_cache
                .columnar_rerank_indexes()
                .get("s-b1")
                .is_some()
        );
    }

    fn make_entry(
        tier: &'static str,
        tenant: &str,
        object_key: &str,
        object_sha256: &str,
        byte_interval: (u64, u64),
        representation: &'static str,
        bytes: usize,
    ) -> ResidentCacheEntry {
        ResidentCacheEntry {
            tier,
            tenant: tenant.to_owned(),
            object_key: object_key.to_owned(),
            object_sha256: object_sha256.to_owned(),
            byte_interval,
            representation,
            bytes,
        }
    }

    #[test]
    fn fleet_duplicate_stats_empty_single_and_identical_readers() {
        let empty = compute_fleet_duplicate_aggregate(&[]);
        assert_eq!(empty.duplicate_fraction, 0.0);
        assert_eq!(empty.unique_resident_bytes, 0);
        assert_eq!(empty.summed_resident_bytes, 0);

        let empty_readers = compute_fleet_duplicate_aggregate(&[Vec::new(), Vec::new()]);
        assert_eq!(empty_readers.duplicate_fraction, 0.0);

        let r0 = vec![
            make_entry("wal", "t1", "wal/1", "sha1", (0, 100), "wal_batch", 1024),
            make_entry(
                "compact_candidates",
                "t1",
                "page/1",
                "sha2",
                (0, 200),
                "compact_candidates",
                2048,
            ),
        ];
        let single = compute_fleet_duplicate_aggregate(std::slice::from_ref(&r0));
        assert_eq!(single.duplicate_fraction, 0.0);
        assert_eq!(single.unique_resident_bytes, 3072);
        assert_eq!(single.summed_resident_bytes, 3072);
        assert_eq!(single.unique_entries, 2);
        assert_eq!(single.total_entries, 2);

        let four_identical =
            compute_fleet_duplicate_aggregate(&[r0.clone(), r0.clone(), r0.clone(), r0]);
        assert!((four_identical.duplicate_fraction - 0.75).abs() < 1e-12);
        assert_eq!(four_identical.unique_resident_bytes, 3072);
        assert_eq!(four_identical.summed_resident_bytes, 3072 * 4);
        assert_eq!(four_identical.unique_entries, 2);
        assert_eq!(four_identical.total_entries, 8);
    }

    #[test]
    fn fleet_duplicate_stats_respects_representation_and_byte_interval_boundaries() {
        let same_object_diff_repr = vec![
            make_entry(
                "compact_candidates",
                "t1",
                "obj/a",
                "shaa",
                (0, 4096),
                "compact_candidates",
                4096,
            ),
            make_entry(
                "compact_candidates",
                "t1",
                "obj/a",
                "shaa",
                (0, 4096),
                "compact_rerank_page",
                8192,
            ),
        ];
        let repr_stats = compute_fleet_duplicate_stats(&[same_object_diff_repr]);
        let tier_stats = repr_stats["compact_candidates"];
        assert_eq!(tier_stats.unique_entries, 2);
        assert_eq!(tier_stats.total_entries, 2);
        assert_eq!(tier_stats.unique_resident_bytes, 12_288);
        assert_eq!(tier_stats.summed_resident_bytes, 12_288);
        assert_eq!(tier_stats.duplicate_fraction, 0.0);

        let same_object_diff_intervals = vec![
            make_entry(
                "packed_pages",
                "t1",
                "obj/b",
                "shab",
                (0, 1024),
                "packed_page",
                1024,
            ),
            make_entry(
                "packed_pages",
                "t1",
                "obj/b",
                "shab",
                (1024, 2048),
                "packed_page",
                1024,
            ),
        ];
        let interval_agg = compute_fleet_duplicate_aggregate(&[same_object_diff_intervals]);
        assert_eq!(interval_agg.unique_entries, 2);
        assert_eq!(interval_agg.unique_resident_bytes, 2048);
        assert_eq!(interval_agg.summed_resident_bytes, 2048);
        assert_eq!(interval_agg.duplicate_fraction, 0.0);

        // Varying entry sizes across readers still preserve unique <= summed.
        let r_a = vec![make_entry(
            "wal",
            "t1",
            "wal/2",
            "sha2",
            (0, 500),
            "wal_batch",
            1200,
        )];
        let r_b = vec![make_entry(
            "wal",
            "t1",
            "wal/2",
            "sha2",
            (0, 500),
            "wal_batch",
            1500,
        )];
        let agg = compute_fleet_duplicate_aggregate(&[r_a, r_b]);
        assert_eq!(agg.unique_resident_bytes, 1500);
        assert_eq!(agg.summed_resident_bytes, 2700);
        assert!(agg.unique_resident_bytes <= agg.summed_resident_bytes);
        assert!(agg.duplicate_fraction > 0.0 && agg.duplicate_fraction < 1.0);
    }

    #[test]
    fn fleet_duplicate_aggregate_dedups_across_different_tier_labels() {
        let e1 = make_entry(
            "compact_candidates",
            "t1",
            "obj/shared",
            "sha-shared",
            (0, 4096),
            "shared_repr",
            100,
        );
        let e2 = make_entry(
            "compact_rerank_pages",
            "t1",
            "obj/shared",
            "sha-shared",
            (0, 4096),
            "shared_repr",
            100,
        );
        let agg = compute_fleet_duplicate_aggregate(&[vec![e1], vec![e2]]);
        assert_eq!(agg.unique_resident_bytes, 100);
        assert_eq!(agg.summed_resident_bytes, 200);
        assert!((agg.duplicate_fraction - 0.5).abs() < 1e-12);
        assert_eq!(agg.unique_entries, 1);
        assert_eq!(agg.total_entries, 2);
    }

    #[test]
    fn resident_inventory_reconciles_derived_columns_and_live_wal() {
        let mut cache = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(EmptyFactory),
            Arc::new(UnitObserver),
        );
        cache.enable_verified_wal_decode_reuse();

        let id = IndexId {
            tenant: "t-inv".into(),
            index: "idx-inv".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let ckpt = CheckpointKey::new(
            id.clone(),
            schema.clone(),
            ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 10,
                object: ObjectRef {
                    key: "manifest-inv".into(),
                    sha256: "m".repeat(64),
                    bytes: 256,
                },
            },
        );
        let docs: Vec<VersionedDocument> = (0..32_u64)
            .map(|i| VersionedDocument {
                sequence: i + 1,
                document: Document {
                    key: format!("doc-{i}"),
                    vector: vec![i as f32, 1.0],
                    metadata: BTreeMap::from([(
                        "tier".to_owned(),
                        serde_json::json!(if i % 2 == 0 { "gold" } else { "silver" }),
                    )]),
                    text: None,
                },
            })
            .collect();
        let mut rpage =
            super::super::CachedRerankPage::from_validated_sorted_vec(docs, Metric::Euclidean);
        let base_charge = rpage.resident_bytes_estimate();
        rpage.attach_derived_pool(
            Arc::clone(&cache.byte_pool),
            Some(Arc::clone(&cache.derived_filter_bytes)),
        );
        let cached_page = cache.compact_rerank_pages.remember(
            CheckpointPageKey {
                checkpoint: Arc::new(ckpt),
                object: ObjectRef {
                    key: "rerank-page-0".into(),
                    sha256: "r".repeat(64),
                    bytes: 4096,
                },
            },
            rpage,
            base_charge,
        );
        let filter = s3v_filter::Filter::Eq {
            field: "tier".into(),
            value: serde_json::json!("gold"),
        };
        assert!(
            cached_page
                .matches_filter_at_with_derived(0, &filter, true)
                .unwrap()
        );
        let derived_bytes = cached_page.derived_reserved_bytes();
        assert!(derived_bytes > 0);

        let wal_budget = SharedWalBatchBudget::new(Arc::new(UnitObserver));
        let wal_key = WalKey {
            index: id.clone(),
            schema,
            reference: WalRef {
                request_id: "req-live-1".into(),
                digest: "d".repeat(64),
                object: ObjectRef {
                    key: "v1/tenants/t-inv/indexes/idx-inv/slots/11".into(),
                    sha256: "w".repeat(64),
                    bytes: 128,
                },
                slot: Some(11),
                token: CommitToken {
                    first_sequence: 11,
                    last_sequence: 11,
                },
            },
        };
        let batch = WalBatch {
            format_version: FORMAT_VERSION,
            index: id,
            schema_version: FORMAT_VERSION,
            request_id: "req-live-1".into(),
            mutations: vec![Mutation::Delete {
                key: "doc-0".into(),
            }],
        };
        let retained = cache.wal.remember(
            wal_key.clone(),
            wal_budget.retain(batch, 128).unwrap(),
            1024,
        );
        cache
            .live_wal
            .as_ref()
            .unwrap()
            .observe(&wal_key, &retained);

        let inv = cache.resident_inventory();
        let inv_sum: usize = inv.iter().map(|e| e.bytes).sum();
        assert_eq!(cache.stats().total_bytes, inv_sum);
        assert!(
            inv.iter()
                .any(|e| e.tier == "live_wal" && e.representation == "live_wal_directory"),
            "live_wal directory entry missing from resident_inventory: {inv:?}"
        );
        assert!(
            inv.iter().any(|e| {
                e.tier == "compact_rerank_pages"
                    && e.representation == "derived_filter_column"
                    && e.bytes == derived_bytes
            }),
            "derived_filter_column entry missing from resident_inventory: {inv:?}"
        );
    }

    #[test]
    fn resident_inventory_hashes_point_keys_and_filters() {
        let cache = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(EmptyFactory),
            Arc::new(UnitObserver),
        );
        let id = IndexId {
            tenant: "t-sec".into(),
            index: "idx-sec".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let ckpt = CheckpointKey::new(
            id.clone(),
            schema.clone(),
            ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 5,
                object: ObjectRef {
                    key: "manifest-sec".into(),
                    sha256: "m".repeat(64),
                    bytes: 128,
                },
            },
        );
        let raw_point_key = "secret-doc-key-98765";
        cache.packed_point_records.remember(
            CheckpointPointKey {
                checkpoint: ckpt,
                object: ObjectRef {
                    key: "packed-page-sec".into(),
                    sha256: "p".repeat(64),
                    bytes: 512,
                },
                key: Arc::from(raw_point_key),
            },
            None,
            256,
        );
        let raw_filter = r#"{"Eq":{"field":"secret_tag","value":"vip-platinum-42"}}"#;
        cache.filtered_pages.remember(
            FilteredPageKey {
                index: id,
                object: ObjectRef {
                    key: "filtered-page-sec".into(),
                    sha256: "f".repeat(64),
                    bytes: 1024,
                },
                schema,
                watermark: 5,
                first: "a".into(),
                last: "z".into(),
                bytes: 1024,
                summary: None,
                filter: Arc::from(raw_filter),
            },
            FilteredPage {
                records: Arc::new(BTreeMap::new()),
                sequences: Vec::new(),
            },
            512,
        );

        let inv = cache.resident_inventory();
        assert_eq!(inv.len(), 2);
        for entry in &inv {
            let dbg = format!("{entry:?}");
            assert!(!dbg.contains(raw_point_key), "leaked raw point key: {dbg}");
            assert!(!dbg.contains("secret_tag"), "leaked filter field: {dbg}");
            assert!(
                !dbg.contains("vip-platinum-42"),
                "leaked filter value: {dbg}"
            );
        }
        assert!(
            inv.iter()
                .any(|e| e.tier == "packed_point_records" && e.object_key.contains("#point:"))
        );
        assert!(
            inv.iter()
                .any(|e| e.tier == "filtered_pages" && e.object_key.contains("#filter:"))
        );
    }

    #[derive(Default)]
    struct RecordingPfObserver(parking_lot::Mutex<Vec<(&'static str, &'static str)>>);

    impl SnapshotObserver for RecordingPfObserver {
        fn observe_checkpoint_load(&self, _: &'static str) {}
        fn observe_centroid_page_lookup(&self, _: bool) {}
        fn observe_centroid_page_read(&self, _: usize) {}
        fn observe_compact_page_read(&self, _: &'static str) {}
        fn observe_filtered_page_lookup(&self, _: bool) {}
        fn observe_posting_filter_lookup(&self, source: &'static str, outcome: &'static str) {
            self.0.lock().push((source, outcome));
        }
        fn observe_centroid_query_route(&self, _: &'static str) {}
    }

    struct CoalescedPfView {
        index: Arc<s3v_format::PostingFilterIndex>,
        loads: AtomicUsize,
        entered: Arc<Notify>,
        release: Arc<Notify>,
    }

    #[async_trait::async_trait]
    impl ProtectedCheckpointView for CoalescedPfView {
        fn packed(&self) -> bool {
            false
        }
        fn page_count(&self) -> usize {
            1
        }
        fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
            true
        }
        fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
            unreachable!()
        }
        fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
            None
        }
        fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
            None
        }
        async fn load_posting_filters(
            &self,
            _: SnapshotReadRef<'_>,
            _: &HierarchicalL1Partition,
        ) -> Result<Option<Arc<s3v_format::PostingFilterIndex>>> {
            self.loads.fetch_add(1, Ordering::SeqCst);
            self.entered.notify_waiters();
            self.release.notified().await;
            Ok(Some(Arc::clone(&self.index)))
        }
        async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
            unreachable!()
        }
        async fn read_centroid_page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
        ) -> Result<CentroidPageData> {
            unreachable!()
        }
        async fn read_centroid_page_with_budget(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: &SharedDecodedCentroidPageBudget,
        ) -> Result<CentroidPageData> {
            unreachable!()
        }
        async fn read_rerank_page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
        ) -> Result<Vec<VersionedDocument>> {
            unreachable!()
        }
        async fn read_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _: usize,
            _: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            unreachable!()
        }
        async fn read_rerank_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            unreachable!()
        }
        async fn read_candidate_batch(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: s3v_index::Encoding,
        ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
            unreachable!()
        }
    }

    #[tokio::test]
    async fn posting_filter_shared_load_counts_every_coalesced_caller_miss() {
        let docs: Vec<VersionedDocument> = (0..16_u64)
            .map(|i| VersionedDocument {
                sequence: i + 1,
                document: Document {
                    key: format!("doc-{i:04}"),
                    vector: vec![1.0, 0.0],
                    metadata: BTreeMap::from([("tag".into(), serde_json::json!("a"))]),
                    text: None,
                },
            })
            .collect();
        let digest = [7u8; 32];
        let encoded = s3v_format::encode_posting_filter_index(
            0,
            500,
            digest,
            &[s3v_format::PostingFilterClusterInput {
                rows: &docs,
                posting_row_offsets: &[0],
            }],
            s3v_format::PostingFilterEncodeOptions::default(),
        )
        .unwrap()
        .unwrap();
        let index = Arc::new(
            s3v_format::decode_posting_filter_index(encoded.clone(), 0, 500, digest).unwrap(),
        );
        let filter_ref = s3v_format::PostingFilterRef {
            object: ObjectRef {
                key: "checkpoints/pf-coalesced/l1-filters/0".into(),
                bytes: encoded.len() as u64,
                sha256: "f".repeat(64),
            },
            plaintext_bytes: encoded.len() as u32,
            row_count: docs.len() as u32,
            layout_sha256: digest,
        };
        let ckpt = CheckpointKey::new(
            IndexId {
                tenant: "t-pf".into(),
                index: "idx-pf".into(),
            },
            IndexSchema {
                version: FORMAT_VERSION,
                dimension: 2,
                metric: Metric::Euclidean,
            },
            ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 16,
                object: ObjectRef {
                    key: "manifest-pf".into(),
                    sha256: "m".repeat(64),
                    bytes: 128,
                },
            },
        );
        let partition = HierarchicalL1Partition::new(0, Vec::new(), None, false)
            .with_posting_filters(Some(filter_ref));
        let observer = Arc::new(RecordingPfObserver::default());
        let mut cache = SnapshotCache::new(256 * 1024, Arc::new(EmptyFactory), observer.clone());
        cache.share_checkpoint_loads(true);

        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let view = CoalescedPfView {
            index,
            loads: AtomicUsize::new(0),
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        };
        let store = EmptyStore;

        let mut leader =
            Box::pin(cache.hierarchical_posting_filters(&store, &ckpt, &view, &partition, None));
        assert!(futures::poll!(&mut leader).is_pending());
        assert_eq!(view.loads.load(Ordering::SeqCst), 1);

        let mut waiters = Vec::new();
        for _ in 0..3 {
            let mut waiter = Box::pin(
                cache.hierarchical_posting_filters(&store, &ckpt, &view, &partition, None),
            );
            assert!(futures::poll!(&mut waiter).is_pending());
            waiters.push(waiter);
        }

        // All four callers must have recorded cache=miss before joining singleflight.
        {
            let events = observer.0.lock();
            assert_eq!(
                events.iter().filter(|&&e| e == ("cache", "miss")).count(),
                4,
                "expected 4 cache=miss events while flight is in progress, got {events:?}"
            );
            assert_eq!(
                events.iter().filter(|&&e| e.0 == "storage").count(),
                0,
                "expected no storage outcome before load finishes, got {events:?}"
            );
        }

        release.notify_waiters();
        assert!(leader.await.unwrap().is_some());
        for waiter in waiters {
            assert!(waiter.await.unwrap().is_some());
        }
        assert_eq!(view.loads.load(Ordering::SeqCst), 1);

        // Warm lookup must record cache=hit without touching storage again.
        assert!(
            cache
                .hierarchical_posting_filters(&store, &ckpt, &view, &partition, None)
                .await
                .unwrap()
                .is_some()
        );
        assert_eq!(view.loads.load(Ordering::SeqCst), 1);

        let events = observer.0.lock();
        assert_eq!(
            events.iter().filter(|&&e| e == ("cache", "miss")).count(),
            4
        );
        assert_eq!(
            events.iter().filter(|&&e| e == ("storage", "hit")).count(),
            1
        );
        assert_eq!(events.iter().filter(|&&e| e == ("cache", "hit")).count(), 1);
        assert_eq!(events.len(), 6, "unexpected lookup events: {events:?}");
    }

    #[test]
    fn throttle_error_text_matches_only_anchored_patterns_and_non_identifier_variants() {
        let cases: Vec<(&str, Box<dyn std::error::Error + 'static>, bool)> = vec![
            (
                "negative_obj_429_503",
                Box::new(std::io::Error::other("obj-429-503")),
                false,
            ),
            (
                "negative_bucket_5030",
                Box::new(std::io::Error::other("bucket-5030")),
                false,
            ),
            (
                "negative_key_1429",
                Box::new(std::io::Error::other("key-1429")),
                false,
            ),
            (
                "negative_path_503",
                Box::new(std::io::Error::other("path/to/503/item")),
                false,
            ),
            (
                "negative_unspaced_status429",
                Box::new(std::io::Error::other("status429")),
                false,
            ),
            (
                "negative_unspaced_http503",
                Box::new(std::io::Error::other("http503")),
                false,
            ),
            (
                "negative_object_store_not_found_with_digits",
                Box::new(object_store::Error::NotFound {
                    path: "obj-429-503/bucket-5030/key-1429".into(),
                    source: Box::new(std::io::Error::other("missing status 503")),
                }),
                false,
            ),
            (
                "negative_unthrottled_index",
                Box::new(std::io::Error::other("missing unthrottled-index")),
                false,
            ),
            (
                "negative_slowdown_history",
                Box::new(std::io::Error::other("corrupt slowdown-history")),
                false,
            ),
            (
                "negative_my_throttling_bucket",
                Box::new(std::io::Error::other("failed my_throttling_bucket")),
                false,
            ),
            (
                "negative_503_slowdown_history",
                Box::new(std::io::Error::other("missing 503 slowdown-history")),
                false,
            ),
            (
                "negative_503_throttled_bucket",
                Box::new(std::io::Error::other("503 throttled-bucket")),
                false,
            ),
            (
                "positive_503_throttled",
                Box::new(std::io::Error::other("503 throttled")),
                true,
            ),
            (
                "negative_object_store_generic_store_name_digits",
                Box::new(object_store::Error::Generic {
                    store: "bucket-5030",
                    source: Box::new(std::io::Error::other("key-1429")),
                }),
                false,
            ),
            (
                "positive_throttling_exception",
                Box::new(std::io::Error::other("ThrottlingException: slow down")),
                true,
            ),
            (
                "positive_status_429",
                Box::new(std::io::Error::other("upstream returned status 429")),
                true,
            ),
            (
                "positive_status_colon_503",
                Box::new(std::io::Error::other("status: 503")),
                true,
            ),
            (
                "positive_status_code_429",
                Box::new(std::io::Error::other("Status Code: 429")),
                true,
            ),
            (
                "positive_http_503",
                Box::new(std::io::Error::other("HTTP 503")),
                true,
            ),
            (
                "positive_http11_503",
                Box::new(std::io::Error::other("HTTP/1.1 503 Service Unavailable")),
                true,
            ),
            (
                "positive_503_slowdown",
                Box::new(std::io::Error::other("503 SlowDown")),
                true,
            ),
            (
                "positive_transient_503",
                Box::new(std::io::Error::other("transient 503")),
                true,
            ),
            (
                "positive_slowdown_word",
                Box::new(std::io::Error::other(
                    "SlowDown: please reduce request rate",
                )),
                true,
            ),
            (
                "positive_throttling_word",
                Box::new(std::io::Error::other("RequestThrottled")),
                true,
            ),
            (
                "positive_too_many_requests",
                Box::new(std::io::Error::other("Too Many Requests")),
                true,
            ),
            (
                "positive_object_store_generic_status_429",
                Box::new(object_store::Error::Generic {
                    store: "s3",
                    source: Box::new(std::io::Error::other("status 429")),
                }),
                true,
            ),
        ];
        for (name, err, expected) in cases {
            assert_eq!(
                is_throttle_error_text(err.as_ref()),
                expected,
                "case {name}: error={err}"
            );
        }
    }

    #[tokio::test]
    async fn hierarchical_l1_overlapping_flight_evaluates_each_callers_policy_and_fences_eviction()
    {
        use tokio::sync::Notify;

        struct OverlappingL1View {
            partition: Arc<HierarchicalL1Partition>,
            loads: AtomicUsize,
            release: Arc<Notify>,
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointView for OverlappingL1View {
            fn packed(&self) -> bool {
                false
            }
            fn page_count(&self) -> usize {
                0
            }
            fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
                false
            }
            fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
                unreachable!()
            }
            fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
                None
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                None
            }
            async fn load_hierarchical_l1_partition(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
            ) -> Result<Arc<HierarchicalL1Partition>> {
                self.loads.fetch_add(1, Ordering::SeqCst);
                self.release.notified().await;
                Ok(Arc::clone(&self.partition))
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                unreachable!()
            }
            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &s3v_proto::ObjectRef,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &s3v_proto::ObjectRef,
                _: &SharedDecodedCentroidPageBudget,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &s3v_proto::ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &s3v_proto::ObjectRef,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &s3v_proto::ObjectRef,
                _: s3v_index::Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
        }

        let matching_doc = VersionedDocument {
            sequence: 1,
            document: s3v_proto::Document {
                key: "d1".into(),
                vector: vec![1.0, 0.0],
                metadata: BTreeMap::from([("cluster".into(), serde_json::json!(7))]),
                text: None,
            },
        };
        let hints =
            s3v_index::centroid_blocks::summarize_hints(std::slice::from_ref(&matching_doc));
        let terms = s3v_index::centroid_blocks::summarize(std::slice::from_ref(&matching_doc));
        let partition = Arc::new(HierarchicalL1Partition::new(
            3,
            vec![s3v_index::centroid_blocks::Cluster {
                center: vec![1.0, 0.0],
                pages: vec![s3v_proto::ObjectRef {
                    key: "cand-3".into(),
                    sha256: "a".repeat(64),
                    bytes: 64,
                }],
                encoding: Some(s3v_index::Encoding::Int8),
                rerank_pages: Vec::new(),
                filter_terms: terms,
                filter_hints: Some(hints),
                colocated_rerank: false,
                columnar_rerank_meta: Vec::new(),
                posting_row_offsets: Vec::new(),
                rerank_range_descriptors: Vec::new(),
            }],
            Some(s3v_index::Encoding::Int8),
            false,
        ));
        let match_filter = s3v_filter::Filter::NumericEq {
            field: "cluster".into(),
            value: serde_json::Number::from(7),
        };
        let miss_filter = s3v_filter::Filter::NumericEq {
            field: "cluster".into(),
            value: serde_json::Number::from(99),
        };

        #[derive(Clone, Copy)]
        enum PolicyTag {
            Always,
            Match,
            Miss,
            SummaryOnly,
        }

        let cases = [
            (
                "summary_leader_always_joiner",
                PolicyTag::SummaryOnly,
                PolicyTag::Always,
                false,
                true,
            ),
            (
                "summary_leader_match_joiner",
                PolicyTag::SummaryOnly,
                PolicyTag::Match,
                false,
                true,
            ),
            (
                "summary_leader_miss_joiner",
                PolicyTag::SummaryOnly,
                PolicyTag::Miss,
                false,
                false,
            ),
            (
                "always_leader_summary_joiner",
                PolicyTag::Always,
                PolicyTag::SummaryOnly,
                false,
                true,
            ),
            (
                "eviction_during_load_fences_both",
                PolicyTag::SummaryOnly,
                PolicyTag::Always,
                true,
                false,
            ),
        ];

        for (name, leader_tag, joiner_tag, evict_midflight, expect_cached) in cases {
            let release = Arc::new(Notify::new());
            let view = Arc::new(OverlappingL1View {
                partition: Arc::clone(&partition),
                loads: AtomicUsize::new(0),
                release: Arc::clone(&release),
            });
            let cache = Arc::new(SnapshotCache::new(
                8 * 1024 * 1024,
                Arc::new(EmptyFactory),
                Arc::new(UnitObserver),
            ));
            let id = IndexId {
                tenant: "t-l1-flight".into(),
                index: format!("idx-{name}"),
            };
            let schema = s3v_proto::IndexSchema {
                version: 1,
                dimension: 2,
                metric: s3v_proto::Metric::Euclidean,
            };
            let manifest = s3v_proto::ManifestRef {
                format_version: s3v_proto::FORMAT_VERSION,
                generation: 1,
                indexed_through: 10,
                object: s3v_proto::ObjectRef {
                    key: format!("m-{name}"),
                    sha256: "b".repeat(64),
                    bytes: 64,
                },
            };
            let key = CheckpointKey::new(id.clone(), schema, manifest);
            let to_policy = |tag: PolicyTag| match tag {
                PolicyTag::Always => L1PartitionCachePolicy::Always,
                PolicyTag::Match => L1PartitionCachePolicy::IfMatchesFilter(&match_filter),
                PolicyTag::Miss => L1PartitionCachePolicy::IfMatchesFilter(&miss_filter),
                PolicyTag::SummaryOnly => L1PartitionCachePolicy::SummaryOnly,
            };

            let store = EmptyStore;
            let mut leader_fut = Box::pin(cache.hierarchical_l1_partition_inner(
                &store,
                view.as_ref(),
                &key,
                3,
                to_policy(leader_tag),
            ));
            assert!(
                futures::poll!(&mut leader_fut).is_pending(),
                "case {name}: leader must suspend inside loader"
            );
            assert_eq!(
                view.loads.load(Ordering::SeqCst),
                1,
                "case {name}: leader must start single-flight load before joiner enters"
            );
            let mut joiner_fut = Box::pin(cache.hierarchical_l1_partition_inner(
                &store,
                view.as_ref(),
                &key,
                3,
                to_policy(joiner_tag),
            ));
            assert!(
                futures::poll!(&mut joiner_fut).is_pending(),
                "case {name}: joiner must attach to leader's in-flight load"
            );
            if evict_midflight {
                cache.evict_index(&id);
            }
            release.notify_waiters();
            let (leader_res, joiner_res) = tokio::join!(leader_fut, joiner_fut);
            leader_res.unwrap_or_else(|e| panic!("case {name}: leader failed: {e}"));
            joiner_res.unwrap_or_else(|e| panic!("case {name}: joiner failed: {e}"));
            assert_eq!(
                view.loads.load(Ordering::SeqCst),
                1,
                "case {name}: concurrent callers must coalesce into a single load"
            );
            assert_eq!(
                cache.cached_hierarchical_l1_partition(&key, 3).is_some(),
                expect_cached,
                "case {name}: unexpected cached L1 admission state"
            );
            if !evict_midflight {
                let interned = cache.intern_checkpoint_key(&key);
                assert!(
                    cache
                        .l0_filter_summaries
                        .peek_ref(&HierarchicalPartitionKey {
                            checkpoint: interned,
                            l0: 3,
                        })
                        .is_some(),
                    "case {name}: l0_filter_summaries must always be populated"
                );
            }
        }

        // Delayed promotion fence: eviction happens BEFORE the SummaryOnly joiner attaches to the
        // pre-eviction single-flight load; promoting with the returned load_gen must NOT reinsert.
        let release = Arc::new(Notify::new());
        let view = Arc::new(OverlappingL1View {
            partition: Arc::clone(&partition),
            loads: AtomicUsize::new(0),
            release: Arc::clone(&release),
        });
        let cache = Arc::new(SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(EmptyFactory),
            Arc::new(UnitObserver),
        ));
        let id = IndexId {
            tenant: "t-l1-delay".into(),
            index: "idx-delay-evict".into(),
        };
        let key = CheckpointKey::new(
            id.clone(),
            s3v_proto::IndexSchema {
                version: 1,
                dimension: 2,
                metric: s3v_proto::Metric::Euclidean,
            },
            s3v_proto::ManifestRef {
                format_version: s3v_proto::FORMAT_VERSION,
                generation: 1,
                indexed_through: 10,
                object: s3v_proto::ObjectRef {
                    key: "m-delay-evict".into(),
                    sha256: "c".repeat(64),
                    bytes: 64,
                },
            },
        );
        let store = EmptyStore;
        let gen_before_leader = cache.eviction_generation_snapshot();
        let mut leader_fut = Box::pin(cache.hierarchical_l1_partition_flight(
            &store,
            view.as_ref(),
            &key,
            3,
            L1PartitionCachePolicy::SummaryOnly,
        ));
        assert!(futures::poll!(&mut leader_fut).is_pending());
        cache.evict_index(&id);
        assert_ne!(cache.eviction_generation_snapshot(), gen_before_leader);
        let mut joiner_fut = Box::pin(cache.hierarchical_l1_partition_flight(
            &store,
            view.as_ref(),
            &key,
            3,
            L1PartitionCachePolicy::SummaryOnly,
        ));
        assert!(futures::poll!(&mut joiner_fut).is_pending());
        release.notify_waiters();
        let (leader_res, joiner_res) = tokio::join!(leader_fut, joiner_fut);
        let leader_flight = leader_res.unwrap();
        let joiner_flight = joiner_res.unwrap();
        assert_eq!(leader_flight.gen_before, gen_before_leader);
        assert_eq!(joiner_flight.gen_before, gen_before_leader);
        cache.remember_matching_l1_partitions_if(&key, &[joiner_flight], Some(&match_filter));
        assert!(
            cache.cached_hierarchical_l1_partition(&key, 3).is_none(),
            "delayed promotion must reject pre-eviction load joined after eviction"
        );

        // Oversized-partition rejection: concurrent Always and delayed SummaryOnly callers must
        // coalesce and share the exact same single-flight allocation without independent clones.
        let release = Arc::new(Notify::new());
        let view = Arc::new(OverlappingL1View {
            partition: Arc::clone(&partition),
            loads: AtomicUsize::new(0),
            release: Arc::clone(&release),
        });
        let tiny_cache = Arc::new(SnapshotCache::new(
            16,
            Arc::new(EmptyFactory),
            Arc::new(UnitObserver),
        ));
        assert!(
            hierarchical_partition_charge(partition.as_ref())
                > tiny_cache.hierarchical_l1_partitions.budget
        );
        let tiny_key = CheckpointKey::new(
            IndexId {
                tenant: "t-l1-over".into(),
                index: "idx-oversized".into(),
            },
            s3v_proto::IndexSchema {
                version: 1,
                dimension: 2,
                metric: s3v_proto::Metric::Euclidean,
            },
            s3v_proto::ManifestRef {
                format_version: s3v_proto::FORMAT_VERSION,
                generation: 1,
                indexed_through: 10,
                object: s3v_proto::ObjectRef {
                    key: "m-oversized".into(),
                    sha256: "d".repeat(64),
                    bytes: 64,
                },
            },
        );
        let mut a_fut = Box::pin(tiny_cache.hierarchical_l1_partition_flight(
            &store,
            view.as_ref(),
            &tiny_key,
            3,
            L1PartitionCachePolicy::Always,
        ));
        let mut b_fut = Box::pin(tiny_cache.hierarchical_l1_partition_flight(
            &store,
            view.as_ref(),
            &tiny_key,
            3,
            L1PartitionCachePolicy::Always,
        ));
        let mut c_fut = Box::pin(tiny_cache.hierarchical_l1_partition_flight(
            &store,
            view.as_ref(),
            &tiny_key,
            3,
            L1PartitionCachePolicy::SummaryOnly,
        ));
        assert!(futures::poll!(&mut a_fut).is_pending());
        assert!(futures::poll!(&mut b_fut).is_pending());
        assert!(futures::poll!(&mut c_fut).is_pending());
        release.notify_waiters();
        let (a_res, b_res, c_res) = tokio::join!(a_fut, b_fut, c_fut);
        let flight_a = a_res.unwrap();
        let flight_b = b_res.unwrap();
        let flight_c = c_res.unwrap();
        assert_eq!(view.loads.load(Ordering::SeqCst), 1);
        tiny_cache.remember_matching_l1_partitions_if(
            &tiny_key,
            std::slice::from_ref(&flight_c),
            Some(&match_filter),
        );
        assert!(
            tiny_cache
                .cached_hierarchical_l1_partition(&tiny_key, 3)
                .is_none()
        );
        assert!(
            matches!(*flight_a.admission.lock(), Some(None)),
            "oversized rejection must be memoized as Some(None)"
        );
        assert!(
            Arc::ptr_eq(flight_a.partition.as_arc(), flight_b.partition.as_arc())
                && Arc::ptr_eq(flight_a.partition.as_arc(), flight_c.partition.as_arc()),
            "concurrent callers on rejected oversized L1 partition must share one Arc allocation"
        );

        // Per-tenant-oversized rejection: partition fits global budget but exceeds per_tenant_budget.
        let release = Arc::new(Notify::new());
        let view = Arc::new(OverlappingL1View {
            partition: Arc::clone(&partition),
            loads: AtomicUsize::new(0),
            release: Arc::clone(&release),
        });
        let mut tenant_cache_inner = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(EmptyFactory),
            Arc::new(UnitObserver),
        );
        tenant_cache_inner.set_per_tenant_budget(16);
        let tenant_cache = Arc::new(tenant_cache_inner);
        let part_charge = hierarchical_partition_charge(partition.as_ref());
        assert!(part_charge <= tenant_cache.hierarchical_l1_partitions.budget);
        assert!(
            tenant_cache
                .hierarchical_l1_partitions
                .per_tenant_budget
                .is_some_and(|cap| part_charge > cap)
        );
        let tenant_key = CheckpointKey::new(
            IndexId {
                tenant: "t-l1-tenant-cap".into(),
                index: "idx-tenant-oversized".into(),
            },
            s3v_proto::IndexSchema {
                version: 1,
                dimension: 2,
                metric: s3v_proto::Metric::Euclidean,
            },
            s3v_proto::ManifestRef {
                format_version: s3v_proto::FORMAT_VERSION,
                generation: 1,
                indexed_through: 10,
                object: s3v_proto::ObjectRef {
                    key: "m-tenant-oversized".into(),
                    sha256: "e".repeat(64),
                    bytes: 64,
                },
            },
        );
        let mut ta_fut = Box::pin(tenant_cache.hierarchical_l1_partition_flight(
            &store,
            view.as_ref(),
            &tenant_key,
            3,
            L1PartitionCachePolicy::Always,
        ));
        let mut tb_fut = Box::pin(tenant_cache.hierarchical_l1_partition_flight(
            &store,
            view.as_ref(),
            &tenant_key,
            3,
            L1PartitionCachePolicy::SummaryOnly,
        ));
        assert!(futures::poll!(&mut ta_fut).is_pending());
        assert!(futures::poll!(&mut tb_fut).is_pending());
        release.notify_waiters();
        let (ta_res, tb_res) = tokio::join!(ta_fut, tb_fut);
        let flight_ta = ta_res.unwrap();
        let flight_tb = tb_res.unwrap();
        assert_eq!(view.loads.load(Ordering::SeqCst), 1);
        tenant_cache.remember_matching_l1_partitions_if(
            &tenant_key,
            std::slice::from_ref(&flight_tb),
            Some(&match_filter),
        );
        assert!(
            tenant_cache
                .cached_hierarchical_l1_partition(&tenant_key, 3)
                .is_none()
        );
        assert!(
            matches!(*flight_ta.admission.lock(), Some(None)),
            "per-tenant-oversized rejection must be memoized as Some(None)"
        );
        assert!(
            Arc::ptr_eq(flight_ta.partition.as_arc(), flight_tb.partition.as_arc()),
            "concurrent callers on per-tenant-oversized L1 partition must share one Arc allocation"
        );
    }
}
