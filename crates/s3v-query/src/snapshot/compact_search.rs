#[cfg(test)]
use super::ProtectedCandidateBatch;
use super::{
    AuthenticatedRerankPage, CachedCandidateBatch, CentroidPageData, CheckpointKey,
    CheckpointPageKey, CheckpointPageKeyRef, DeferredCentroidSearch, Error, FilteredQueryPlan,
    IndexId, MATERIALIZED_READ_CPU_WAIT, MaterializationTiming, PhaseTimer, PreparedVectorQuery,
    ProtectedCheckpointView, ReadCpuPermit, Records, RerankedHit, Result, SearchOutput,
    SelectedRerankCandidate, SelectedRerankRequest, SharedCentroidPageScratchBudget,
    SharedCompactWorkspaceBudget, SharedWalBatchBudget, Snapshot, SnapshotCache, SnapshotRead,
    SnapshotReadRef, TrackedArc, VerifiedRerankRow, active_prepared_query, bounded_read_cpu_permit,
    bounded_read_cpu_permit_with_observer, centroid_page_budget, compact_workspace,
    materialize_reranked_hits, read_cpu_permit, replay_cache, route_plan,
};
use futures::{FutureExt, StreamExt, TryStreamExt};
use s3v_proto::{IndexSchema, ObjectRef, VersionedDocument};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::sync::{Notify, Semaphore};

const DEFAULT_GLOBAL_RERANK_QUORUM_GRACE: Duration = Duration::from_millis(5);
const DEFAULT_FILTERED_GLOBAL_RERANK_QUORUM_GRACE: Duration = Duration::from_millis(25);
const COMPACT_PIPELINE_MIN_BATCH: usize = 4;
pub(super) const RERANK_OFFLOAD_ROW_THRESHOLD: usize = 128;
pub(super) const OVERLAY_OFFLOAD_ROW_THRESHOLD: usize = 32;

#[inline]
pub(super) fn should_offload_rerank(
    cached_len: usize,
    proven_len: usize,
    unval_len: usize,
    overlay_len: usize,
) -> bool {
    overlay_len >= OVERLAY_OFFLOAD_ROW_THRESHOLD
        || cached_len
            .saturating_add(proven_len)
            .saturating_add(unval_len)
            .saturating_add(overlay_len)
            > RERANK_OFFLOAD_ROW_THRESHOLD
}

#[inline]
fn adaptive_fetch_window(base_window: usize, pressure: super::ColdHydrationPressure) -> usize {
    let base = base_window.max(1);
    if pressure.active_waiters > 0 || pressure.leader_headroom <= pressure.leader_limit / 4 {
        base.clamp(1, 4)
    } else if pressure.leader_headroom <= pressure.leader_limit / 2 {
        base.clamp(1, 8)
    } else {
        base
    }
}

pub(super) static EMPTY_RECORDS: std::sync::LazyLock<Arc<Records>> =
    std::sync::LazyLock::new(|| Arc::new(Records::new()));

tokio::task_local! {
    static GLOBAL_RERANK_SLOT: (Arc<GlobalRerankCoordinator>, usize);
}

tokio::task_local! {
    static DERIVED_FILTER_COLUMNS: bool;
}

tokio::task_local! {
    static PRESCORE_FILTER_MASKS: bool;
}

static DERIVED_FILTER_COLUMNS_DEFAULT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(true);

static PRESCORE_FILTER_MASKS_DEFAULT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(true);

pub(super) static PRESCORE_FILTER_MASKS_APPLIED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Scope whether compact rerank filtering uses lazy in-RAM derived columns (`Path B`/`Path C`)
/// or baseline slab JSON evaluation (`Path A`) on the current task.
pub(super) fn with_derived_filter_columns<F>(
    enabled: bool,
    future: F,
) -> impl std::future::Future<Output = F::Output>
where
    F: std::future::Future,
{
    DERIVED_FILTER_COLUMNS.scope(enabled, future)
}

pub(super) fn set_default_derived_filter_columns(enabled: bool) {
    DERIVED_FILTER_COLUMNS_DEFAULT.store(enabled, std::sync::atomic::Ordering::Relaxed);
}

pub(super) fn default_derived_filter_columns() -> bool {
    DERIVED_FILTER_COLUMNS_DEFAULT.load(std::sync::atomic::Ordering::Relaxed)
}

#[inline]
pub(super) fn derived_filter_columns_enabled() -> bool {
    DERIVED_FILTER_COLUMNS
        .try_with(|v| *v)
        .unwrap_or_else(|_| default_derived_filter_columns())
}

/// Scope whether compact posting scoring uses pre-scoring exact eligible row masks (`Path C`)
/// over already-resident `CachedRerankPage` entries on the current task.
pub(super) fn with_prescore_filter_masks<F>(
    enabled: bool,
    future: F,
) -> impl std::future::Future<Output = F::Output>
where
    F: std::future::Future,
{
    PRESCORE_FILTER_MASKS.scope(enabled, future)
}

pub(super) fn set_default_prescore_filter_masks(enabled: bool) {
    PRESCORE_FILTER_MASKS_DEFAULT.store(enabled, std::sync::atomic::Ordering::Relaxed);
}

pub(super) fn default_prescore_filter_masks() -> bool {
    PRESCORE_FILTER_MASKS_DEFAULT.load(std::sync::atomic::Ordering::Relaxed)
}

#[inline]
pub(super) fn prescore_filter_masks_enabled() -> bool {
    PRESCORE_FILTER_MASKS
        .try_with(|v| *v)
        .unwrap_or_else(|_| default_prescore_filter_masks())
}

#[derive(Clone, Copy, Debug)]
pub(super) struct GlobalRerankCandidate {
    pub(super) distance: f64,
    pub(super) sequence: u64,
    pub(super) local_idx: usize,
    pub(super) proven_match: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct GlobalRerankSelection {
    pub(super) keep: Vec<usize>,
    pub(super) pruned_by_cutoff: bool,
}

enum GlobalSlotState {
    Pending,
    Left,
    Submitted {
        encoding: s3v_index::Encoding,
        candidates: Vec<GlobalRerankCandidate>,
    },
}

#[derive(Clone, Copy)]
struct QuorumWatermark {
    encoding: s3v_index::Encoding,
    cutoff_distance: Option<f64>,
    global_budget: usize,
    preserve_cutoff_ties: bool,
}

#[derive(Clone, Copy)]
struct ProvenCutoffCandidate {
    distance: f64,
    sequence: u64,
    slot_order: usize,
    local_idx: usize,
    shard_tag: u64,
    entry_id: Option<u64>,
    current_slot_local: Option<(usize, usize)>,
}

struct GlobalRerankInner {
    slots: Vec<GlobalSlotState>,
    shard_tags: Vec<u64>,
    proven_counts: Vec<usize>,
    slot_late_proven: Vec<Vec<(f64, u64)>>,
    pending_count: usize,
    left_count: usize,
    submitted_count: usize,
    quorum_ready_at: Option<tokio::time::Instant>,
    quorum_deadline: Option<tokio::time::Instant>,
    quorum_deadline_triggered: bool,
    quorum_watermark: Option<QuorumWatermark>,
    finalized_watermark: Option<QuorumWatermark>,
    finalized_best: Vec<CutoffBestEntry>,
    skip_pruning: bool,
    suppress_local_pruning: bool,
    selection: Option<Vec<GlobalRerankSelection>>,
}

enum GlobalSubmitOutcome {
    Wait {
        notify: bool,
    },
    ReadyNone,
    SelectWatermark {
        watermark: QuorumWatermark,
        candidates: Vec<GlobalRerankCandidate>,
    },
}

static NEXT_CUTOFF_ENTRY_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn next_cutoff_entry_id() -> u64 {
    NEXT_CUTOFF_ENTRY_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

fn shard_provenance_tag(shard_id: &IndexId) -> u64 {
    let mut hash = 0xcbf29ce484222325_u64;
    for &byte in shard_id
        .tenant
        .as_bytes()
        .iter()
        .chain(&[0xff_u8])
        .chain(shard_id.index.as_bytes())
    {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x100000001b3_u64);
    }
    hash.max(1)
}

#[derive(Clone, Copy, Debug)]
struct CutoffBestEntry {
    distance: f64,
    sequence: u64,
    shard_tag: u64,
    entry_id: u64,
}

fn cmp_cutoff_best(a: &CutoffBestEntry, b: &CutoffBestEntry) -> std::cmp::Ordering {
    a.distance
        .total_cmp(&b.distance)
        .then_with(|| a.sequence.cmp(&b.sequence))
        .then_with(|| a.entry_id.cmp(&b.entry_id))
}

fn merge_cutoff_best_entries(
    best: &mut Vec<CutoffBestEntry>,
    entries: impl IntoIterator<Item = CutoffBestEntry>,
    budget: usize,
) {
    if budget == 0 {
        best.clear();
        return;
    }
    for entry in entries {
        if let Some(existing) = best.iter_mut().find(|existing| {
            existing.entry_id == entry.entry_id
                || (entry.shard_tag != 0
                    && existing.shard_tag == entry.shard_tag
                    && existing.sequence == entry.sequence)
        }) {
            existing.distance = existing.distance.min(entry.distance);
        } else {
            best.push(entry);
        }
    }
    best.sort_unstable_by(cmp_cutoff_best);
    best.truncate(budget);
}

#[derive(Clone)]
struct GlobalApproxCutoffInner {
    encoding: Option<s3v_index::Encoding>,
    mixed_encoding: bool,
    best: Vec<CutoffBestEntry>,
}

/// Bounded cross-wave approximate candidate cutoff shared across sequential
/// `GlobalRerankCoordinator` waves when total probed shards exceed one wave.
pub struct GlobalApproxCutoff {
    budget: usize,
    inner: Mutex<GlobalApproxCutoffInner>,
}

impl GlobalApproxCutoff {
    pub fn new(budget: usize) -> Self {
        Self {
            budget,
            inner: Mutex::new(GlobalApproxCutoffInner {
                encoding: None,
                mixed_encoding: false,
                best: Vec::new(),
            }),
        }
    }

    /// Returns an isolated snapshot of this cutoff's current state so speculative
    /// attempts cannot contaminate the shared cutoff until one wins.
    pub fn snapshot_isolated(&self) -> Arc<Self> {
        let inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        Arc::new(Self {
            budget: self.budget,
            inner: Mutex::new(inner),
        })
    }

    /// Merges the winning isolated cutoff's bounded best candidates into `self`
    /// while preserving encoding compatibility and deduplicating shared provenance.
    pub fn merge_from(&self, other: &Self) {
        if std::ptr::eq(self, other) {
            return;
        }
        let other_inner = other
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let mut self_inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if self_inner.mixed_encoding {
            return;
        }
        if other_inner.mixed_encoding {
            self_inner.mixed_encoding = true;
            self_inner.best.clear();
            return;
        }
        if let Some(enc) = other_inner.encoding
            && !Self::check_and_set_encoding(&mut self_inner, enc)
        {
            return;
        }
        Self::insert_dedup_sorted(&mut self_inner, other_inner.best, self.budget);
    }

    fn merge_slot_candidates(
        &self,
        encoding: s3v_index::Encoding,
        shard_tag: u64,
        proven_candidates: &[(f64, u64)],
    ) {
        let mut self_inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if self_inner.mixed_encoding || !Self::check_and_set_encoding(&mut self_inner, encoding) {
            return;
        }
        let entries = proven_candidates
            .iter()
            .map(|&(distance, sequence)| CutoffBestEntry {
                distance,
                sequence,
                shard_tag,
                entry_id: next_cutoff_entry_id(),
            });
        Self::insert_dedup_sorted(&mut self_inner, entries, self.budget);
    }

    fn check_and_set_encoding(
        inner: &mut GlobalApproxCutoffInner,
        encoding: s3v_index::Encoding,
    ) -> bool {
        match inner.encoding {
            Some(prev) if prev != encoding => {
                inner.mixed_encoding = true;
                inner.best.clear();
                false
            }
            None => {
                inner.encoding = Some(encoding);
                true
            }
            Some(_) => true,
        }
    }

    fn insert_dedup_sorted(
        inner: &mut GlobalApproxCutoffInner,
        entries: impl IntoIterator<Item = CutoffBestEntry>,
        budget: usize,
    ) {
        merge_cutoff_best_entries(&mut inner.best, entries, budget);
    }

    /// Returns whether this shared cutoff already holds a full budget of compatible entries.
    pub fn is_seeded(&self) -> bool {
        let inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        !inner.mixed_encoding && self.budget > 0 && inner.best.len() >= self.budget
    }

    /// Test-only snapshot of `(distance, sequence, shard_tag)` entries in `GlobalApproxCutoff`.
    #[doc(hidden)]
    pub fn snapshot_entries_for_test(&self) -> Vec<(f64, u64, u64)> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .best
            .iter()
            .map(|entry| (entry.distance, entry.sequence, entry.shard_tag))
            .collect()
    }
}

/// Coordinates global top-`global_budget` compact-rerank selection across concurrent shards
/// so distant shards skip expensive canonical rerank page GETs. Supports bounded straggler
/// quorum release using an upper-bound cutoff watermark so healthy shards do not stall
/// indefinitely behind slow siblings without dropping any global top-`global_budget` candidates.
pub struct GlobalRerankCoordinator {
    global_budget: usize,
    quorum_grace: Duration,
    preserve_cutoff_ties: bool,
    cutoff: Option<Arc<GlobalApproxCutoff>>,
    inner: Mutex<GlobalRerankInner>,
    notify: Notify,
}

impl GlobalRerankCoordinator {
    pub fn new(expected_shards: usize, global_budget: usize) -> Self {
        Self::with_quorum_grace_and_cutoff(
            expected_shards,
            global_budget,
            DEFAULT_GLOBAL_RERANK_QUORUM_GRACE,
            None,
        )
    }

    pub fn new_with_cutoff(
        expected_shards: usize,
        global_budget: usize,
        cutoff: Option<Arc<GlobalApproxCutoff>>,
    ) -> Self {
        Self::with_quorum_grace_and_cutoff(
            expected_shards,
            global_budget,
            DEFAULT_GLOBAL_RERANK_QUORUM_GRACE,
            cutoff,
        )
    }

    pub fn new_filtered_with_cutoff(
        expected_shards: usize,
        global_budget: usize,
        cutoff: Option<Arc<GlobalApproxCutoff>>,
    ) -> Self {
        Self::with_quorum_grace_cutoff_and_ties(
            expected_shards,
            global_budget,
            DEFAULT_FILTERED_GLOBAL_RERANK_QUORUM_GRACE,
            cutoff,
            true,
        )
    }

    pub fn with_quorum_grace(
        expected_shards: usize,
        global_budget: usize,
        quorum_grace: Duration,
    ) -> Self {
        Self::with_quorum_grace_and_cutoff(expected_shards, global_budget, quorum_grace, None)
    }

    pub fn with_quorum_grace_and_cutoff(
        expected_shards: usize,
        global_budget: usize,
        quorum_grace: Duration,
        cutoff: Option<Arc<GlobalApproxCutoff>>,
    ) -> Self {
        Self::with_quorum_grace_cutoff_and_ties(
            expected_shards,
            global_budget,
            quorum_grace,
            cutoff,
            false,
        )
    }

    pub fn with_quorum_grace_cutoff_and_ties(
        expected_shards: usize,
        global_budget: usize,
        quorum_grace: Duration,
        cutoff: Option<Arc<GlobalApproxCutoff>>,
        preserve_cutoff_ties: bool,
    ) -> Self {
        let slots = (0..expected_shards)
            .map(|_| GlobalSlotState::Pending)
            .collect();
        let has_cutoff = cutoff.is_some();
        Self {
            global_budget,
            quorum_grace,
            preserve_cutoff_ties,
            cutoff,
            inner: Mutex::new(GlobalRerankInner {
                slots,
                shard_tags: vec![0; expected_shards],
                proven_counts: vec![0; expected_shards],
                slot_late_proven: vec![Vec::new(); expected_shards],
                pending_count: expected_shards,
                left_count: 0,
                submitted_count: 0,
                quorum_ready_at: None,
                quorum_deadline: None,
                quorum_deadline_triggered: false,
                quorum_watermark: None,
                finalized_watermark: None,
                finalized_best: Vec::new(),
                skip_pruning: (expected_shards <= 1 && !has_cutoff) || global_budget == 0,
                suppress_local_pruning: false,
                selection: None,
            }),
            notify: Notify::new(),
        }
    }

    /// Disables pruning within this coordinator while still publishing proven candidates into
    /// the shared `GlobalApproxCutoff` to seed follow-up probes. Used for small (1-2 shard)
    /// filtered probes when the shared cutoff was empty at probe start, so splitting targets
    /// across width-1 coordinators cannot self-prune against siblings in the same probe.
    pub fn with_suppress_local_pruning(self, enabled: bool) -> Self {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .suppress_local_pruning = enabled;
        self
    }

    fn effective_quorum(total_slots: usize, left_count: usize) -> usize {
        let active = total_slots.saturating_sub(left_count);
        if active <= 2 {
            active
        } else {
            active.saturating_sub((active / 8).max(1)).max(2)
        }
    }

    fn maybe_arm_quorum_deadline(&self, inner: &mut GlobalRerankInner) {
        if inner.skip_pruning
            || inner.selection.is_some()
            || inner.quorum_watermark.is_some()
            || inner.quorum_deadline.is_some()
            || inner.pending_count == 0
        {
            return;
        }
        let quorum = Self::effective_quorum(inner.slots.len(), inner.left_count);
        if quorum > 0 && inner.submitted_count >= quorum {
            let now = tokio::time::Instant::now();
            if inner.quorum_ready_at.is_none() {
                inner.quorum_ready_at = Some(now);
            }
            inner.quorum_deadline = now.checked_add(self.quorum_grace);
        }
    }

    fn finalize_locked(
        inner: &mut GlobalRerankInner,
        global_budget: usize,
        cutoff: Option<&GlobalApproxCutoff>,
        preserve_cutoff_ties: bool,
        is_quorum: bool,
    ) {
        if inner.selection.is_some() || inner.quorum_watermark.is_some() || inner.skip_pruning {
            return;
        }
        let mut expected_encoding: Option<s3v_index::Encoding> = None;
        let proven_scores: usize = inner
            .slots
            .iter()
            .filter_map(|state| match state {
                GlobalSlotState::Submitted { candidates, .. } => {
                    Some(candidates.iter().filter(|c| c.proven_match).count())
                }
                _ => None,
            })
            .sum();
        let mut proven: Vec<ProvenCutoffCandidate> =
            Vec::with_capacity(proven_scores.saturating_add(cutoff.map_or(0, |c| c.budget)));
        for (slot, state) in inner.slots.iter().enumerate() {
            if let GlobalSlotState::Submitted {
                encoding,
                candidates,
            } = state
            {
                if let Some(first) = expected_encoding {
                    if *encoding != first {
                        inner.skip_pruning = true;
                        inner.quorum_deadline = None;
                        if let Some(shared) = cutoff {
                            let mut shared_inner = shared
                                .inner
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            shared_inner.mixed_encoding = true;
                            shared_inner.best.clear();
                        }
                        return;
                    }
                } else {
                    expected_encoding = Some(*encoding);
                }
                let shard_tag = inner.shard_tags.get(slot).copied().unwrap_or(0);
                for candidate in candidates {
                    if candidate.proven_match {
                        proven.push(ProvenCutoffCandidate {
                            distance: candidate.distance,
                            sequence: candidate.sequence,
                            slot_order: slot + 1,
                            local_idx: candidate.local_idx,
                            shard_tag,
                            entry_id: None,
                            current_slot_local: Some((slot + 1, candidate.local_idx)),
                        });
                    }
                }
            }
        }
        if is_quorum && expected_encoding.is_none() {
            inner.quorum_deadline = None;
            return;
        }
        let mut cutoff_guard = cutoff.map(|shared| {
            shared
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        });
        if let (Some(shared_inner), Some(enc)) = (cutoff_guard.as_deref_mut(), expected_encoding) {
            if !shared_inner.mixed_encoding && shared_inner.encoding.is_some_and(|prev| prev != enc)
            {
                shared_inner.mixed_encoding = true;
                shared_inner.best.clear();
            } else if !shared_inner.mixed_encoding {
                for &existing in &shared_inner.best {
                    if existing.shard_tag != 0
                        && let Some(matched) = proven.iter_mut().find(|cand| {
                            cand.shard_tag == existing.shard_tag
                                && cand.sequence == existing.sequence
                        })
                    {
                        // Existing cross-wave survivor wins tie-break (`slot_order = 0`) and
                        // keeps its entry identity without double-counting the shard candidate.
                        matched.slot_order = 0;
                        matched.local_idx = 0;
                        matched.entry_id = Some(existing.entry_id);
                        continue;
                    }
                    // Slot order `0` lets existing cross-wave survivors win exact `(distance, sequence)` ties.
                    proven.push(ProvenCutoffCandidate {
                        distance: existing.distance,
                        sequence: existing.sequence,
                        slot_order: 0,
                        local_idx: 0,
                        shard_tag: existing.shard_tag,
                        entry_id: Some(existing.entry_id),
                        current_slot_local: None,
                    });
                }
            }
        }
        let cmp = |a: &ProvenCutoffCandidate, b: &ProvenCutoffCandidate| {
            a.distance
                .total_cmp(&b.distance)
                .then_with(|| a.sequence.cmp(&b.sequence))
                .then_with(|| a.slot_order.cmp(&b.slot_order))
                .then_with(|| a.local_idx.cmp(&b.local_idx))
        };
        let cutoff_distance = if global_budget == 0 {
            proven.clear();
            None
        } else if proven.len() > global_budget {
            proven.select_nth_unstable_by(global_budget - 1, cmp);
            let cutoff = proven[global_budget - 1].distance;
            proven.truncate(global_budget);
            Some(cutoff)
        } else if proven.len() == global_budget {
            proven
                .iter()
                .map(|cand| cand.distance)
                .max_by(f64::total_cmp)
        } else {
            None
        };
        if let (Some(shared_inner), Some(enc)) = (cutoff_guard.as_deref_mut(), expected_encoding)
            && !shared_inner.mixed_encoding
            && let Some(shared) = cutoff
        {
            if proven.len() > shared.budget {
                proven.sort_unstable_by(cmp);
            }
            shared_inner.encoding = Some(enc);
            shared_inner.best.clear();
            shared_inner
                .best
                .extend(
                    proven
                        .iter()
                        .take(shared.budget)
                        .map(|cand| CutoffBestEntry {
                            distance: cand.distance,
                            sequence: cand.sequence,
                            shard_tag: cand.shard_tag,
                            entry_id: cand.entry_id.unwrap_or_else(next_cutoff_entry_id),
                        }),
                );
        }
        drop(cutoff_guard);
        if expected_encoding.is_some() && !inner.skip_pruning && global_budget > 0 {
            inner.finalized_best = proven
                .iter()
                .take(global_budget)
                .map(|cand| CutoffBestEntry {
                    distance: cand.distance,
                    sequence: cand.sequence,
                    shard_tag: cand.shard_tag,
                    entry_id: cand.entry_id.unwrap_or_else(next_cutoff_entry_id),
                })
                .collect();
            inner.finalized_best.sort_unstable_by(cmp_cutoff_best);
        } else {
            inner.finalized_best.clear();
        }
        let suppress_local = inner.suppress_local_pruning;
        let effective_cutoff_distance = if suppress_local {
            None
        } else {
            cutoff_distance
        };
        let mut selection = vec![GlobalRerankSelection::default(); inner.slots.len()];
        if suppress_local {
            for (slot, state) in inner.slots.iter().enumerate() {
                if let GlobalSlotState::Submitted { candidates, .. } = state {
                    let slot_sel = &mut selection[slot];
                    slot_sel.keep.extend(candidates.iter().map(|c| c.local_idx));
                    slot_sel.pruned_by_cutoff = false;
                }
            }
        } else if preserve_cutoff_ties {
            for (slot, state) in inner.slots.iter().enumerate() {
                if let GlobalSlotState::Submitted { candidates, .. } = state {
                    let slot_sel = &mut selection[slot];
                    for candidate in candidates {
                        if effective_cutoff_distance.is_none_or(|limit| candidate.distance <= limit)
                        {
                            slot_sel.keep.push(candidate.local_idx);
                        }
                    }
                    slot_sel.pruned_by_cutoff = effective_cutoff_distance.is_some()
                        && slot_sel.keep.len() < candidates.len();
                }
            }
        } else {
            for cand in proven {
                if let Some((slot_plus_one, local_idx)) = cand.current_slot_local
                    && slot_plus_one > 0
                {
                    selection[slot_plus_one - 1].keep.push(local_idx);
                }
            }
            for (slot, state) in inner.slots.iter().enumerate() {
                if let GlobalSlotState::Submitted { candidates, .. } = state {
                    let slot_sel = &mut selection[slot];
                    for candidate in candidates {
                        if !candidate.proven_match
                            && effective_cutoff_distance
                                .is_none_or(|limit| candidate.distance <= limit)
                        {
                            slot_sel.keep.push(candidate.local_idx);
                        }
                    }
                    slot_sel.pruned_by_cutoff = effective_cutoff_distance.is_some()
                        && slot_sel.keep.len() < candidates.len();
                }
            }
        }
        inner.selection = Some(selection);
        if let Some(encoding) = expected_encoding {
            let watermark = QuorumWatermark {
                encoding,
                cutoff_distance: effective_cutoff_distance,
                global_budget,
                preserve_cutoff_ties,
            };
            inner.finalized_watermark = Some(watermark);
            if is_quorum {
                inner.quorum_deadline_triggered = true;
                inner.quorum_watermark = Some(watermark);
            }
        }
    }

    fn finalized_watermark_locked(inner: &GlobalRerankInner) -> Option<QuorumWatermark> {
        if inner.skip_pruning {
            return None;
        }
        inner.quorum_watermark.or(inner.finalized_watermark)
    }

    fn merge_late_proven_locked(
        inner: &mut GlobalRerankInner,
        cutoff: Option<&GlobalApproxCutoff>,
        slot: usize,
        encoding: s3v_index::Encoding,
        global_budget: usize,
        candidates: &[GlobalRerankCandidate],
    ) -> Option<QuorumWatermark> {
        if inner.skip_pruning {
            return None;
        }
        let mut watermark = Self::finalized_watermark_locked(inner)?;
        if encoding != watermark.encoding || global_budget == 0 {
            return Some(watermark);
        }
        // Require stable shard provenance before merging late/repeat submissions so
        // untagged callers cannot double-count a single candidate across repeat calls.
        let shard_tag = inner.shard_tags.get(slot).copied().unwrap_or(0);
        if shard_tag == 0 {
            return Some(watermark);
        }
        let local_ceiling = (inner.finalized_best.len() == global_budget)
            .then(|| inner.finalized_best.last().map(|entry| entry.distance))
            .flatten();
        let may_improve_local = candidates.iter().any(|c| {
            c.proven_match
                && c.distance.is_finite()
                && local_ceiling.is_none_or(|limit| c.distance < limit)
        });
        if !may_improve_local {
            return Some(watermark);
        }
        let new_entries: Vec<CutoffBestEntry> = candidates
            .iter()
            .filter(|c| {
                c.proven_match
                    && c.distance.is_finite()
                    && local_ceiling.is_none_or(|limit| c.distance <= limit)
            })
            .map(|c| CutoffBestEntry {
                distance: c.distance,
                sequence: c.sequence,
                shard_tag,
                entry_id: next_cutoff_entry_id(),
            })
            .collect();
        if new_entries.is_empty() {
            return Some(watermark);
        }
        merge_cutoff_best_entries(
            &mut inner.finalized_best,
            new_entries.iter().copied(),
            global_budget,
        );
        if let Some(slot_proven) = inner.slot_late_proven.get_mut(slot) {
            slot_proven.extend(new_entries.iter().map(|e| (e.distance, e.sequence)));
            // Deduplicate by sequence (retaining minimum distance) before truncating so repeated
            // retry submissions cannot displace a distinct candidate from `slot_late_proven`.
            slot_proven.sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.total_cmp(&b.0)));
            slot_proven.dedup_by_key(|entry| entry.1);
            slot_proven.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            slot_proven.truncate(global_budget);
        }
        if !inner.suppress_local_pruning
            && inner.finalized_best.len() == global_budget
            && let Some(new_cutoff) = inner.finalized_best.last().map(|entry| entry.distance)
        {
            watermark.cutoff_distance = Some(
                watermark
                    .cutoff_distance
                    .map_or(new_cutoff, |old| old.min(new_cutoff)),
            );
        }
        inner.finalized_watermark = Some(watermark);
        if inner.quorum_watermark.is_some() {
            inner.quorum_watermark = Some(watermark);
        }
        if let Some(shared) = cutoff {
            let mut shared_inner = shared
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if !shared_inner.mixed_encoding
                && shared_inner.encoding.is_none_or(|enc| enc == encoding)
            {
                shared_inner.encoding = Some(encoding);
                merge_cutoff_best_entries(&mut shared_inner.best, new_entries, shared.budget);
            }
        }
        Some(watermark)
    }

    fn select_late_against_watermark(
        watermark: &QuorumWatermark,
        encoding: s3v_index::Encoding,
        candidates: Vec<GlobalRerankCandidate>,
    ) -> Option<GlobalRerankSelection> {
        if encoding != watermark.encoding {
            return None;
        }
        let total_submitted = candidates.len();
        let mut keep = Vec::with_capacity(candidates.len());
        if watermark.preserve_cutoff_ties {
            for candidate in candidates {
                if watermark
                    .cutoff_distance
                    .is_none_or(|limit| candidate.distance <= limit)
                {
                    keep.push(candidate.local_idx);
                }
            }
        } else {
            let mut proven = Vec::with_capacity(candidates.len());
            for candidate in candidates {
                if candidate.proven_match {
                    proven.push(candidate);
                } else if watermark
                    .cutoff_distance
                    .is_none_or(|limit| candidate.distance <= limit)
                {
                    keep.push(candidate.local_idx);
                }
            }
            proven.sort_by(|a, b| {
                a.distance
                    .total_cmp(&b.distance)
                    .then_with(|| a.sequence.cmp(&b.sequence))
                    .then_with(|| a.local_idx.cmp(&b.local_idx))
            });
            for candidate in proven.into_iter().take(watermark.global_budget) {
                if watermark
                    .cutoff_distance
                    .is_some_and(|limit| candidate.distance > limit || candidate.distance.is_nan())
                {
                    break;
                }
                keep.push(candidate.local_idx);
            }
        }
        let pruned_by_cutoff = watermark.cutoff_distance.is_some() && keep.len() < total_submitted;
        Some(GlobalRerankSelection {
            keep,
            pruned_by_cutoff,
        })
    }

    fn leave(&self, slot: usize) {
        let notify = {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(slot_state) = inner.slots.get_mut(slot) else {
                return;
            };
            if matches!(*slot_state, GlobalSlotState::Pending) {
                *slot_state = GlobalSlotState::Left;
                inner.pending_count = inner.pending_count.saturating_sub(1);
                inner.left_count += 1;
                if inner.pending_count == 0 {
                    Self::finalize_locked(
                        &mut inner,
                        self.global_budget,
                        self.cutoff.as_deref(),
                        self.preserve_cutoff_ties,
                        false,
                    );
                    true
                } else {
                    let prev_deadline = inner.quorum_deadline;
                    self.maybe_arm_quorum_deadline(&mut inner);
                    prev_deadline.is_none() && inner.quorum_deadline.is_some()
                }
            } else {
                false
            }
        };
        if notify {
            self.notify.notify_waiters();
        }
    }

    /// Returns the number of shard slots registered on this coordinator.
    pub fn expected_shards(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .slots
            .len()
    }

    /// Attaches stable shard provenance to `slot` so speculative retries against
    /// a shared `GlobalApproxCutoff` never double-count candidates from the same shard.
    pub fn set_slot_shard_id(&self, slot: usize, shard_id: &IndexId) {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(tag) = inner.shard_tags.get_mut(slot) {
            *tag = shard_provenance_tag(shard_id);
        }
    }

    /// Returns the number of filter-proven candidates submitted by `slot` before cross-shard
    /// cutoff pruning, or `0` if `slot` did not submit candidates.
    pub fn slot_proven_count(&self, slot: usize) -> usize {
        let inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.proven_counts.get(slot).copied().unwrap_or(0)
    }

    /// Records the cumulative filter-proven candidate count observed by `slot` (e.g. across
    /// extra-L0 expansion batches) using monotonic `max` so retries never double-count.
    pub fn record_slot_proven_count(&self, slot: usize, proven_count: usize) {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(entry) = inner.proven_counts.get_mut(slot) {
            *entry = (*entry).max(proven_count);
        }
    }

    /// Publishes only a winning shard slot's submitted proven candidates into `target`
    /// so speculative primary attempts running against an isolated wave cutoff never
    /// contaminate the shared cross-wave cutoff if they fail or lose a hedge race.
    pub fn merge_slot_cutoff(&self, slot: usize, target: &GlobalApproxCutoff) {
        let (encoding, shard_tag, proven_candidates): (
            Option<s3v_index::Encoding>,
            u64,
            Vec<(f64, u64)>,
        ) = {
            let inner = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut proven = Vec::new();
            let encoding = match inner.slots.get(slot) {
                Some(GlobalSlotState::Submitted {
                    encoding,
                    candidates,
                }) => {
                    proven.extend(
                        candidates
                            .iter()
                            .filter(|c| c.proven_match)
                            .map(|c| (c.distance, c.sequence)),
                    );
                    Some(*encoding)
                }
                _ => inner.finalized_watermark.map(|w| w.encoding),
            };
            if let Some(late) = inner.slot_late_proven.get(slot) {
                proven.extend(late.iter().copied());
            }
            let shard_tag = inner.shard_tags.get(slot).copied().unwrap_or(0);
            (encoding, shard_tag, proven)
        };
        if let Some(encoding) = encoding
            && !proven_candidates.is_empty()
        {
            target.merge_slot_candidates(encoding, shard_tag, &proven_candidates);
        }
    }

    /// Test-only helper to submit one candidate into `slot` and wait for coordinator finalization.
    #[doc(hidden)]
    pub async fn submit_test_candidate(
        &self,
        slot: usize,
        distance: f64,
        sequence: u64,
        proven_match: bool,
    ) -> bool {
        let cand = GlobalRerankCandidate {
            distance,
            sequence,
            local_idx: 0,
            proven_match,
        };
        self.submit_and_wait(slot, s3v_index::Encoding::Int8, vec![cand])
            .await
            .is_some()
    }

    /// Monotonic instant when this coordinator first reached quorum readiness, if any.
    pub fn quorum_ready_at(&self) -> Option<tokio::time::Instant> {
        let inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.quorum_ready_at
    }

    /// Whether the quorum grace timer finalized a watermark ahead of slower wave members.
    pub fn quorum_deadline_triggered(&self) -> bool {
        let inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.quorum_deadline_triggered
    }

    /// Wait until this coordinator either completes all slots or finalizes a quorum watermark.
    /// Returns `true` when quorum watermark fired with pending stragglers still running.
    pub async fn wait_quorum_or_done(&self) -> bool {
        loop {
            let (deadline, notified) = {
                let inner = self
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if inner.pending_count == 0 {
                    return false;
                }
                if inner.quorum_watermark.is_some() {
                    return true;
                }
                (inner.quorum_deadline, self.notify.notified())
            };
            match deadline {
                Some(until) => {
                    tokio::select! {
                        () = notified => {}
                        () = tokio::time::sleep_until(until) => {
                            let mut finalize_notify = false;
                            {
                                let mut inner = self
                                    .inner
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                if inner.pending_count > 0
                                    && inner.selection.is_none()
                                    && !inner.skip_pruning
                                    && inner.quorum_deadline.is_some_and(|d| tokio::time::Instant::now() >= d)
                                {
                                    Self::finalize_locked(
                                        &mut inner,
                                        self.global_budget,
                                        self.cutoff.as_deref(),
                                        self.preserve_cutoff_ties,
                                        true,
                                    );
                                    finalize_notify = true;
                                }
                            }
                            if finalize_notify {
                                self.notify.notify_waiters();
                            }
                        }
                    }
                }
                None => notified.await,
            }
        }
    }

    /// Submit one shard's candidate distances and filter certainty states and wait until all
    /// participating shards finish or quorum grace expires ahead of slow stragglers. Returns
    /// `Some(selection)` or `None` if cross-shard pruning is disabled/aborted.
    pub(super) async fn submit_and_wait(
        &self,
        slot: usize,
        encoding: s3v_index::Encoding,
        candidates: Vec<GlobalRerankCandidate>,
    ) -> Option<GlobalRerankSelection> {
        let proven_count = candidates.iter().filter(|c| c.proven_match).count();
        let immediate = {
            let mut inner = self.inner.lock().expect("global rerank lock");
            if inner.skip_pruning {
                let slot_state = inner.slots.get_mut(slot)?;
                if !matches!(*slot_state, GlobalSlotState::Pending) {
                    return None;
                }
                *slot_state = GlobalSlotState::Left;
                inner.proven_counts[slot] = proven_count;
                inner.pending_count = inner.pending_count.saturating_sub(1);
                inner.left_count += 1;
                GlobalSubmitOutcome::ReadyNone
            } else if inner.quorum_watermark.is_some() {
                let slot_state = inner.slots.get_mut(slot)?;
                let is_pending = matches!(*slot_state, GlobalSlotState::Pending);
                if is_pending {
                    *slot_state = GlobalSlotState::Left;
                    inner.proven_counts[slot] = proven_count;
                    inner.pending_count = inner.pending_count.saturating_sub(1);
                    inner.left_count += 1;
                }
                match Self::merge_late_proven_locked(
                    &mut inner,
                    self.cutoff.as_deref(),
                    slot,
                    encoding,
                    self.global_budget,
                    &candidates,
                ) {
                    Some(watermark) => GlobalSubmitOutcome::SelectWatermark {
                        watermark,
                        candidates,
                    },
                    None => GlobalSubmitOutcome::ReadyNone,
                }
            } else {
                let slot_state = inner.slots.get_mut(slot)?;
                if !matches!(*slot_state, GlobalSlotState::Pending) {
                    match Self::merge_late_proven_locked(
                        &mut inner,
                        self.cutoff.as_deref(),
                        slot,
                        encoding,
                        self.global_budget,
                        &candidates,
                    ) {
                        Some(watermark) => GlobalSubmitOutcome::SelectWatermark {
                            watermark,
                            candidates,
                        },
                        None => GlobalSubmitOutcome::ReadyNone,
                    }
                } else {
                    *slot_state = GlobalSlotState::Submitted {
                        encoding,
                        candidates,
                    };
                    inner.proven_counts[slot] = proven_count;
                    inner.pending_count = inner.pending_count.saturating_sub(1);
                    inner.submitted_count += 1;
                    if inner.pending_count == 0 {
                        Self::finalize_locked(
                            &mut inner,
                            self.global_budget,
                            self.cutoff.as_deref(),
                            self.preserve_cutoff_ties,
                            false,
                        );
                        GlobalSubmitOutcome::Wait { notify: true }
                    } else {
                        let prev_deadline = inner.quorum_deadline;
                        self.maybe_arm_quorum_deadline(&mut inner);
                        GlobalSubmitOutcome::Wait {
                            notify: prev_deadline.is_none() && inner.quorum_deadline.is_some(),
                        }
                    }
                }
            }
        };
        let notify_now = match immediate {
            GlobalSubmitOutcome::ReadyNone => return None,
            GlobalSubmitOutcome::SelectWatermark {
                watermark,
                candidates,
            } => {
                return Self::select_late_against_watermark(&watermark, encoding, candidates);
            }
            GlobalSubmitOutcome::Wait { notify } => notify,
        };
        if notify_now {
            self.notify.notify_waiters();
        }
        loop {
            let (deadline, notified) = {
                let mut inner = self.inner.lock().expect("global rerank lock");
                if inner.pending_count == 0
                    || inner.quorum_watermark.is_some()
                    || inner.skip_pruning
                {
                    if inner.skip_pruning {
                        return None;
                    }
                    return Some(
                        inner
                            .selection
                            .as_mut()
                            .and_then(|map| map.get_mut(slot))
                            .map(std::mem::take)
                            .unwrap_or_default(),
                    );
                }
                (inner.quorum_deadline, self.notify.notified())
            };
            match deadline {
                Some(until) => {
                    tokio::select! {
                        () = notified => {}
                        () = tokio::time::sleep_until(until) => {
                            let mut finalize_notify = false;
                            {
                                let mut inner = self.inner.lock().expect("global rerank lock");
                                if inner.pending_count > 0
                                    && inner.selection.is_none()
                                    && !inner.skip_pruning
                                    && inner.quorum_deadline.is_some_and(|d| tokio::time::Instant::now() >= d)
                                {
                                    Self::finalize_locked(
                                        &mut inner,
                                        self.global_budget,
                                        self.cutoff.as_deref(),
                                        self.preserve_cutoff_ties,
                                        true,
                                    );
                                    finalize_notify = true;
                                }
                            }
                            if finalize_notify {
                                self.notify.notify_waiters();
                            }
                        }
                    }
                }
                None => notified.await,
            }
        }
    }
}

struct ShardRerankGuard {
    coordinator: Arc<GlobalRerankCoordinator>,
    slot: usize,
}

impl Drop for ShardRerankGuard {
    fn drop(&mut self) {
        self.coordinator.leave(self.slot);
    }
}

pub(super) fn record_current_global_rerank_proven_count(proven_count: usize) {
    let _ = GLOBAL_RERANK_SLOT.try_with(|(coord, slot)| {
        coord.record_slot_proven_count(*slot, proven_count);
    });
}

/// Bind a shard future to a `GlobalRerankCoordinator` slot with an RAII exit guard so early
/// exits or cancellations release waiting sibling shards cleanly.
pub async fn with_global_rerank_shard<F>(
    coordinator: Arc<GlobalRerankCoordinator>,
    shard_slot: usize,
    future: F,
) -> F::Output
where
    F: std::future::Future,
{
    let _guard = ShardRerankGuard {
        coordinator: Arc::clone(&coordinator),
        slot: shard_slot,
    };
    GLOBAL_RERANK_SLOT
        .scope((coordinator, shard_slot), future)
        .await
}

struct RetainedCentroidPage {
    page: TrackedArc<CentroidPageData>,
    _reservation: centroid_page_budget::CentroidPageScratchReservation,
}

impl std::ops::Deref for RetainedCentroidPage {
    type Target = CentroidPageData;

    fn deref(&self) -> &Self::Target {
        &self.page
    }
}

impl RetainedCentroidPage {
    fn new(
        page: TrackedArc<CentroidPageData>,
        scratch: &SharedCentroidPageScratchBudget,
    ) -> Result<Self> {
        let charge = page.scratch_charge;
        Ok(Self {
            page,
            _reservation: scratch.try_reserve(charge)?,
        })
    }
}

// The two hash sets store one sequence and one owned key per visited posting.
// The per-row allowance covers their entries and table overhead. The per-page
// allowance covers small sets and the reservation entry.
pub(super) fn centroid_identity_charge(records: &[VersionedDocument]) -> usize {
    records
        .iter()
        .fold(0, |charge: usize, record| {
            charge
                .saturating_add(96)
                .saturating_add(record.document.key.len())
        })
        .saturating_add(if records.is_empty() { 0 } else { 512 })
}

#[derive(Default)]
struct PostingScores {
    sequences: HashSet<u64>,
    keys: HashSet<Box<str>>,
    identities: Vec<centroid_page_budget::CentroidPageScratchReservation>,
    best: Vec<(crate::SearchHit, VersionedDocument)>,
}

impl PostingScores {
    fn verify_identities(
        &mut self,
        page: &CentroidPageData,
        scratch: &SharedCentroidPageScratchBudget,
    ) -> Result<()> {
        self.identities
            .push(scratch.try_reserve(centroid_identity_charge(&page.records))?);
        self.sequences.reserve(page.records.len());
        self.keys.reserve(page.records.len());
        for record in &page.records {
            let key = record.document.key.as_str();
            if !self.sequences.insert(record.sequence) || self.keys.contains(key) {
                return Err(Error::Corrupt(
                    "checkpoint duplicate centroid record identity".into(),
                ));
            }
            self.keys.insert(key.into());
        }
        Ok(())
    }

    fn merge(&mut self, ranked: Vec<(&VersionedDocument, f64)>, top_k: usize) {
        for (record, distance) in ranked {
            let key = &record.document.key;
            let index = self.best.partition_point(|(hit, _)| {
                hit.distance
                    .total_cmp(&distance)
                    .then_with(|| hit.key.cmp(key))
                    .is_lt()
            });
            if index == top_k {
                break;
            }
            if self.best.len() == top_k {
                self.best.pop();
            }
            self.best.insert(
                index,
                (
                    crate::SearchHit {
                        key: key.clone(),
                        distance,
                        sequence: record.sequence,
                    },
                    record.clone(),
                ),
            );
        }
    }
}

#[cfg(test)]
#[derive(Clone)]
pub(super) struct CentroidScoringGate {
    started: Arc<Mutex<Option<std::sync::mpsc::Sender<()>>>>,
    release: Arc<Mutex<Option<std::sync::mpsc::Receiver<()>>>>,
}

#[cfg(test)]
impl CentroidScoringGate {
    pub(super) fn channel() -> (
        Self,
        std::sync::mpsc::Receiver<()>,
        std::sync::mpsc::Sender<()>,
    ) {
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        (
            Self {
                started: Arc::new(Mutex::new(Some(started_tx))),
                release: Arc::new(Mutex::new(Some(release_rx))),
            },
            started_rx,
            release_tx,
        )
    }

    pub(super) fn wait(self) {
        let started = self.started.lock().unwrap().take();
        if let Some(started) = started {
            started.send(()).unwrap();
        }
        let release = self.release.lock().unwrap().take();
        if let Some(release) = release {
            release.recv().unwrap();
        }
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) async fn search_centroid_pages(
    blobs: SnapshotReadRef<'_>,
    cache: &SnapshotCache,
    key: &CheckpointKey,
    checkpoint: &dyn ProtectedCheckpointView,
    cpu: Arc<Semaphore>,
    ranked: &[&s3v_index::centroid_blocks::Cluster],
    request: crate::CentroidQuery<'_>,
    overlay: Records,
    changed: BTreeSet<String>,
    timing: Option<&mut MaterializationTiming>,
) -> Result<(Vec<crate::SearchHit>, Arc<Records>)> {
    let overlay = Arc::new(replay_cache::ReplayOverlay {
        changed,
        records: overlay,
    });
    search_centroid_pages_overlay(
        blobs, cache, key, checkpoint, cpu, ranked, request, overlay, timing,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn search_centroid_pages_overlay(
    blobs: SnapshotReadRef<'_>,
    cache: &SnapshotCache,
    key: &CheckpointKey,
    checkpoint: &dyn ProtectedCheckpointView,
    cpu: Arc<Semaphore>,
    ranked: &[&s3v_index::centroid_blocks::Cluster],
    request: crate::CentroidQuery<'_>,
    overlay: impl Into<TrackedArc<replay_cache::ReplayOverlay>>,
    mut timing: Option<&mut MaterializationTiming>,
) -> Result<(Vec<crate::SearchHit>, Arc<Records>)> {
    let overlay = overlay.into();
    let ownership = super::prepared_query::current_shard_key_ownership();
    let overlay_eligible = overlay
        .records
        .iter()
        .filter(|(doc_key, record)| {
            ownership.as_ref().is_none_or(|o| o.owns_key(doc_key))
                && request
                    .filter
                    .is_none_or(|f| s3v_filter::matches(f, &record.document.metadata))
        })
        .count();
    let schema = Arc::new(key.schema.clone());
    let vector: Arc<[f32]> = request.vector.into();
    let filter = request.filter.cloned().map(Arc::new);
    let mut scores = PostingScores::default();
    let top_k = request.top_k;
    let mut posting_wait = cache.posting_cpu_wait_budget;
    let mut remaining = request.probes.min(ranked.len());
    let mut eligible = overlay_eligible;
    let mut encoded_bytes = 0;
    let mut next = 0;
    let work = blobs.route_work();
    let cached_batch_limit = cache.centroid_read_window.max(16);
    let mut fetched = Vec::with_capacity(cached_batch_limit);
    // An empty group consumes no probe. Expand only after the originally
    // selected groups have been scored, as in the full materialization path.
    while next < ranked.len() && (remaining > 0 || eligible < top_k) {
        let end = (next + remaining.max(1)).min(ranked.len());
        let ref_cap: usize = ranked[next..end].iter().map(|c| c.pages.len()).sum();
        let mut refs = Vec::with_capacity(ref_cap);
        for cluster in &ranked[next..end] {
            for (index, page) in cluster.pages.iter().enumerate() {
                refs.push((index + 1 == cluster.pages.len(), page.clone()));
            }
        }
        let mut group_matches = 0;
        let mut refs = refs.into_iter().peekable();
        loop {
            if refs.peek().is_none() {
                break;
            }
            let fetch = PhaseTimer::start(timing.as_deref_mut().map(|t| &mut t.checkpoint_load));
            fetched.clear();
            while fetched.len() < cached_batch_limit {
                let Some((_, reference)) = refs.peek() else {
                    break;
                };
                let Some(page) = cache.cached_centroid_page(key, reference) else {
                    break;
                };
                let bytes = reference.bytes;
                let (last, _) = refs.next().expect("peeked ref must exist");
                if let Some(work) = work {
                    work.read_page(bytes);
                }
                fetched.push((last, page));
            }
            if fetched.is_empty() {
                let mut stream =
                    futures::stream::iter(refs.by_ref().take(cache.centroid_read_window))
                        .map(|(last, reference)| async move {
                            let bytes = reference.bytes;
                            let page = cache
                                .centroid_page(blobs, checkpoint, key, reference)
                                .await?;
                            if let Some(work) = work {
                                work.read_page(bytes);
                            }
                            Ok::<_, Error>((last, page))
                        })
                        .buffered(cache.centroid_read_window);
                while let Some(item) = stream.try_next().await? {
                    fetched.push(item);
                }
            }
            drop(fetch);

            for (_, page) in &fetched {
                encoded_bytes += page.encoded_bytes as u64;
                if encoded_bytes > checkpoint.full_precision_posting_byte_limit() {
                    return Err(Error::Corrupt("checkpoint centroid byte limit".into()));
                }
            }
            let permit = bounded_read_cpu_permit_with_observer(
                cpu.clone(),
                timing.as_deref_mut(),
                "posting_scoring",
                cache.centroid_scoring_cpu_wait,
                posting_wait.as_mut(),
                Some(cache.metrics.as_ref()),
            )
            .await?;
            let _score = PhaseTimer::start(timing.as_deref_mut().map(|t| &mut t.scoring));
            let (schema, vector, filter, overlay_ref, scratch) = (
                schema.clone(),
                vector.clone(),
                filter.clone(),
                overlay.clone(),
                cache.centroid_page_scratch.clone(),
            );
            #[cfg(test)]
            let mut scoring_gate = cache.centroid_scoring_gate.clone();
            let worker_fetched = std::mem::take(&mut fetched);
            let ownership_worker = ownership.clone();
            let (reply, receive) = tokio::sync::oneshot::channel();
            let worker = tokio::task::spawn_blocking(move || {
                super::prepared_query::with_shard_key_ownership_sync(ownership_worker, || {
                    let _permit = permit;
                    let mut scores = scores;
                    let mut worker_fetched = worker_fetched;
                    let result = (|| {
                        let mut counts = Vec::with_capacity(worker_fetched.len());
                        for (last, page) in worker_fetched.drain(..) {
                            let page = RetainedCentroidPage::new(page, &scratch)?;
                            #[cfg(test)]
                            if let Some(gate) = scoring_gate.take() {
                                gate.wait();
                            }
                            scores.verify_identities(&page, &scratch)?;
                            let (count, ranked) = crate::rank_prevalidated_centroid_page(
                                &schema,
                                &page.records,
                                page.precomputed_norms(&schema),
                                &overlay_ref.changed,
                                &vector,
                                top_k,
                                filter.as_deref(),
                            )?;
                            scores.merge(ranked, top_k);
                            counts.push((last, count));
                        }
                        Ok::<_, Error>(counts)
                    })();
                    // A cancelled or failing waiter owns `scores` exclusively here;
                    // ensure its pages and identity scratch drop before releasing CPU.
                    match result {
                        Ok(counts) => {
                            let _ = reply.send(Ok((scores, worker_fetched, counts)));
                        }
                        Err(err) => {
                            drop(worker_fetched);
                            drop(scores);
                            let _ = reply.send(Err(err));
                        }
                    }
                });
            });
            let worker_result = receive
                .await
                .map_err(|_| Error::Dependency("centroid scoring failed".into()));
            // Join worker before propagating errors or returning CPU capacity to callers.
            let _ = worker.await;
            let (updated_scores, reused_fetched, counts) = worker_result??;
            scores = updated_scores;
            fetched = reused_fetched;
            for (last, count) in counts {
                eligible += count;
                group_matches += count;
                super::explain::record_scored_rows(count as u64);
                if last {
                    if let Some(work) = work {
                        work.complete_group();
                    }
                    remaining = remaining.saturating_sub(usize::from(group_matches > 0));
                    group_matches = 0;
                }
            }
        }
        next = end;
    }

    // Once all selected pages pass integrity checks, their identities can drain.
    scores.sequences.clear();
    scores.keys.clear();
    scores.identities.clear();
    if overlay_eligible > 0 {
        let permit = bounded_read_cpu_permit(
            cpu,
            timing.as_deref_mut(),
            "overlay_scoring",
            cache.centroid_scoring_cpu_wait,
            None,
        )
        .await?;
        let _score = PhaseTimer::start(timing.map(|t| &mut t.scoring));
        let ownership_overlay = ownership.clone();
        let (updated_scores, overlay_scored) = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            super::prepared_query::with_shard_key_ownership_sync(ownership_overlay, || {
                let (overlay_scored, ranked) = crate::rank_records(
                    &schema,
                    &overlay.records,
                    &vector,
                    top_k,
                    filter.as_deref(),
                )?;
                scores.merge(ranked, top_k);
                Ok::<_, Error>((scores, overlay_scored))
            })
        })
        .await
        .map_err(|_| Error::Dependency("centroid overlay scoring failed".into()))??;
        scores = updated_scores;
        super::explain::record_scored_rows(overlay_scored as u64);
    }
    if super::prepared_query::skip_matched_records() {
        let hits = scores.best.into_iter().map(|(hit, _)| hit).collect();
        return Ok((hits, Arc::clone(&EMPTY_RECORDS)));
    }
    let mut records = Records::new();
    let hits = scores
        .best
        .into_iter()
        .map(|(hit, record)| {
            records.insert(hit.key.clone(), record);
            hit
        })
        .collect();
    Ok((hits, Arc::new(records)))
}

pub(super) const CLUSTER_NONE: u16 = u16::MAX;
const CLUSTER_ROW_NONE_VALUE: u32 = 0x7FFF_FFFF;
#[cfg(test)]
const CLUSTER_ROW_NONE: u32 = CLUSTER_ROW_NONE_VALUE;
const CLUSTER_ROW_PROVEN_BIT: u32 = 1u32 << 31;

/// Small-string optimized document key for compact ANN candidates.
/// Stores keys up to 46 UTF-8 bytes inline (covering 36-byte UUIDs and 40-byte
/// benchmark keys) to avoid heap allocation while keeping
/// `size_of::<CandidateKey>() == 48` and `size_of::<CompactCandidate>() <= 72`.
#[derive(Debug)]
pub(super) enum CandidateKey {
    Inline { len: u8, buf: [u8; 46] },
    Heap(Box<str>),
}

impl CandidateKey {
    const INLINE_CAP: usize = 46;

    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub(super) fn from_str(s: &str) -> Self {
        if s.len() <= Self::INLINE_CAP {
            let mut buf = [0u8; Self::INLINE_CAP];
            buf[..s.len()].copy_from_slice(s.as_bytes());
            Self::Inline {
                len: s.len() as u8,
                buf,
            }
        } else {
            Self::Heap(Box::from(s))
        }
    }

    #[inline]
    pub(super) fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Inline { len, buf } => &buf[..usize::from(*len)],
            Self::Heap(s) => s.as_bytes(),
        }
    }

    #[inline]
    pub(super) fn as_str(&self) -> &str {
        match self {
            Self::Inline { len, buf } => std::str::from_utf8(&buf[..usize::from(*len)])
                .expect("inline candidate key is valid UTF-8"),
            Self::Heap(s) => s,
        }
    }

    #[inline]
    pub(super) fn assign(&mut self, s: &str) {
        if s.len() <= Self::INLINE_CAP {
            match self {
                Self::Inline { len, buf } => {
                    buf[..s.len()].copy_from_slice(s.as_bytes());
                    *len = s.len() as u8;
                }
                Self::Heap(_) => {
                    *self = Self::from_str(s);
                }
            }
        } else {
            *self = Self::Heap(Box::from(s));
        }
    }

    #[inline]
    #[cfg(test)]
    pub(super) fn into_string(self) -> String {
        match self {
            Self::Inline { .. } => self.as_str().to_owned(),
            Self::Heap(s) => s.into_string(),
        }
    }
}

impl Clone for CandidateKey {
    #[inline]
    fn clone(&self) -> Self {
        match self {
            Self::Inline { len, buf } => Self::Inline {
                len: *len,
                buf: *buf,
            },
            Self::Heap(s) => Self::Heap(s.clone()),
        }
    }
}

impl PartialEq for CandidateKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_bytes() == other.as_bytes()
    }
}

impl Eq for CandidateKey {}

impl PartialOrd for CandidateKey {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CandidateKey {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.as_bytes().cmp(other.as_bytes())
    }
}

// Distances can be negative for the one-bit estimator. Use total_cmp to
// keep the max heap ordered by worst candidate, including the tie-break.
#[derive(Clone)]
pub(super) struct CompactCandidate {
    pub(super) distance: f64,
    pub(super) key: CandidateKey,
    cluster_row: u32,
    ordinal: u16,
    cluster: u16,
    sequence: u64,
}

impl CompactCandidate {
    #[inline]
    pub(super) fn cluster(&self) -> Option<usize> {
        (self.cluster != CLUSTER_NONE).then_some(self.cluster as usize)
    }

    #[inline]
    pub(super) fn from_cluster(cluster: Option<usize>) -> Result<u16> {
        match cluster {
            None => Ok(CLUSTER_NONE),
            Some(index) => {
                let compact = u16::try_from(index).map_err(|_| {
                    Error::Corrupt("compact candidate cluster index exceeds u16 range".into())
                })?;
                if compact == CLUSTER_NONE {
                    return Err(Error::Corrupt(
                        "compact candidate cluster index collides with sentinel".into(),
                    ));
                }
                Ok(compact)
            }
        }
    }

    #[inline]
    pub(super) fn cluster_row(&self) -> Option<u32> {
        let row = self.cluster_row & !CLUSTER_ROW_PROVEN_BIT;
        (row != CLUSTER_ROW_NONE_VALUE).then_some(row)
    }

    #[inline]
    pub(super) fn proven_filter_match(&self) -> bool {
        (self.cluster_row & CLUSTER_ROW_PROVEN_BIT) != 0
    }

    #[inline]
    fn pack_cluster_row(row: Option<u32>, proven_filter_match: bool) -> u32 {
        let base = match row {
            Some(value) if value < CLUSTER_ROW_NONE_VALUE => value,
            _ => CLUSTER_ROW_NONE_VALUE,
        };
        if proven_filter_match {
            base | CLUSTER_ROW_PROVEN_BIT
        } else {
            base
        }
    }
}

impl PartialEq for CompactCandidate {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for CompactCandidate {}

impl PartialOrd for CompactCandidate {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CompactCandidate {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.distance
            .total_cmp(&other.distance)
            .then_with(|| self.key.cmp(&other.key))
            .then_with(|| self.cluster().cmp(&other.cluster()))
            .then_with(|| self.ordinal.cmp(&other.ordinal))
            .then_with(|| self.sequence.cmp(&other.sequence))
    }
}

#[derive(Clone, Copy)]
struct HeapEntry {
    distance: f64,
    slot: u32,
}

pub(super) const COMPACT_HEAP_ENTRY_BYTES: usize = size_of::<HeapEntry>();

#[cold]
#[inline(never)]
fn cmp_candidates_slow(a: &CompactCandidate, b: &CompactCandidate) -> std::cmp::Ordering {
    a.cmp(b)
}

#[derive(Default)]
pub(super) struct CompactCandidateHeap {
    heap: Vec<HeapEntry>,
    slots: Vec<CompactCandidate>,
}

impl CompactCandidateHeap {
    #[inline]
    pub(super) fn with_capacity(capacity: usize) -> Self {
        Self {
            heap: Vec::with_capacity(capacity),
            slots: Vec::with_capacity(capacity),
        }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.heap.len()
    }

    #[inline]
    #[cfg(test)]
    pub(super) fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }

    #[inline]
    pub(super) fn peek_distance(&self) -> Option<f64> {
        self.heap.first().map(|entry| entry.distance)
    }

    #[inline]
    pub(super) fn peek(&self) -> Option<&CompactCandidate> {
        self.heap
            .first()
            .map(|entry| &self.slots[entry.slot as usize])
    }

    #[inline]
    #[cfg(test)]
    pub(super) fn clear(&mut self) {
        self.heap.clear();
        self.slots.clear();
    }

    #[inline]
    pub(super) fn into_vec(self) -> Vec<CompactCandidate> {
        self.slots
    }

    #[inline]
    fn entry_gt(&self, a: HeapEntry, b: HeapEntry) -> bool {
        if a.distance > b.distance {
            return true;
        }
        if a.distance < b.distance {
            return false;
        }
        cmp_candidates_slow(&self.slots[a.slot as usize], &self.slots[b.slot as usize]).is_gt()
    }

    #[inline]
    pub(super) fn push_or_replace(&mut self, limit: usize, candidate: CompactCandidate) -> bool {
        if limit == 0 {
            return false;
        }
        if self.heap.len() < limit {
            let slot = u32::try_from(self.slots.len())
                .expect("compact candidate heap slot index must fit in u32");
            let distance = candidate.distance;
            self.slots.push(candidate);
            let idx = self.heap.len();
            self.heap.push(HeapEntry { distance, slot });
            self.sift_up(idx);
            return true;
        }
        let root = self.heap[0];
        let beats = if candidate.distance < root.distance {
            true
        } else if candidate.distance > root.distance {
            false
        } else {
            cmp_candidates_slow(&candidate, &self.slots[root.slot as usize]).is_lt()
        };
        if !beats {
            return false;
        }
        self.heap[0].distance = candidate.distance;
        self.slots[root.slot as usize] = candidate;
        self.sift_down(0);
        true
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn replace_worst_fields(
        &mut self,
        distance: f64,
        key: &str,
        cluster_row: Option<u32>,
        proven_filter_match: bool,
        ordinal: u16,
        cluster: u16,
        sequence: u64,
    ) {
        debug_assert!(!self.heap.is_empty());
        let root_slot = self.heap[0].slot as usize;
        let worst = &mut self.slots[root_slot];
        worst.distance = distance;
        worst.key.assign(key);
        worst.cluster_row = CompactCandidate::pack_cluster_row(cluster_row, proven_filter_match);
        worst.ordinal = ordinal;
        worst.cluster = cluster;
        worst.sequence = sequence;
        self.heap[0].distance = distance;
        self.sift_down(0);
    }

    fn sift_up(&mut self, mut idx: usize) {
        let entry = self.heap[idx];
        while idx > 0 {
            let parent = (idx - 1) / 2;
            let parent_entry = self.heap[parent];
            if self.entry_gt(entry, parent_entry) {
                self.heap[idx] = parent_entry;
                idx = parent;
            } else {
                break;
            }
        }
        self.heap[idx] = entry;
    }

    fn sift_down(&mut self, mut idx: usize) {
        let len = self.heap.len();
        if len <= 1 {
            return;
        }
        let entry = self.heap[idx];
        loop {
            let left = 2 * idx + 1;
            if left >= len {
                break;
            }
            let right = left + 1;
            let mut child = left;
            let mut child_entry = self.heap[left];
            if right < len {
                let right_entry = self.heap[right];
                if self.entry_gt(right_entry, child_entry) {
                    child = right;
                    child_entry = right_entry;
                }
            }
            if self.entry_gt(child_entry, entry) {
                self.heap[idx] = child_entry;
                idx = child;
            } else {
                break;
            }
        }
        self.heap[idx] = entry;
    }
}

#[allow(clippy::too_many_arguments)]
#[doc(hidden)]
pub async fn search_compact_pages(
    blobs: SnapshotReadRef<'_>,
    cache: &SnapshotCache,
    cpu: Arc<Semaphore>,
    workspace: &SharedCompactWorkspaceBudget,
    key: &CheckpointKey,
    checkpoint: &dyn ProtectedCheckpointView,
    encoding: s3v_index::Encoding,
    clusters: &[&s3v_index::centroid_blocks::Cluster],
    request: crate::CentroidQuery<'_>,
    rerank: Option<usize>,
    overlay: Records,
    changed: &BTreeSet<&str>,
) -> Result<(Vec<crate::SearchHit>, Arc<Records>)> {
    let overlay = Arc::new(replay_cache::ReplayOverlay {
        changed: changed.iter().map(|key| (*key).to_owned()).collect(),
        records: overlay,
    });
    search_compact_pages_timed(
        blobs,
        cache,
        cpu,
        workspace,
        key,
        checkpoint,
        encoding,
        clusters,
        &[],
        &[],
        &[],
        &[],
        request,
        rerank,
        overlay,
        None,
    )
    .await
}

type RankedCluster = (usize, f64);

fn cmp_ranked_cluster(a: &RankedCluster, b: &RankedCluster) -> std::cmp::Ordering {
    a.1.to_bits()
        .cmp(&b.1.to_bits())
        .then_with(|| a.0.cmp(&b.0))
}

fn prepare_ranked_clusters(ranked: &mut [RankedCluster], partial_probes: Option<usize>) -> usize {
    if let Some(k) = partial_probes.filter(|&k| k > 0 && k < ranked.len()) {
        ranked.select_nth_unstable_by(k - 1, cmp_ranked_cluster);
        ranked[..k].sort_by(cmp_ranked_cluster);
        k
    } else {
        ranked.sort_by(cmp_ranked_cluster);
        ranked.len()
    }
}

/// Extends an already sorted, partitioned prefix `ranked[..sorted_prefix]` to at
/// least `needed_end` entries using doubling batch partial selection so sparse
/// expansion avoids sorting the entire remaining suffix.
fn extend_ranked_clusters(
    ranked: &mut [RankedCluster],
    sorted_prefix: usize,
    needed_end: usize,
) -> usize {
    if needed_end <= sorted_prefix || sorted_prefix >= ranked.len() {
        return sorted_prefix.min(ranked.len());
    }
    let doubled = sorted_prefix.saturating_mul(2).max(16);
    let target_end = needed_end.max(doubled).min(ranked.len());
    let rel_k = target_end - sorted_prefix;
    let tail = &mut ranked[sorted_prefix..];
    if rel_k >= tail.len() {
        tail.sort_by(cmp_ranked_cluster);
        ranked.len()
    } else {
        tail.select_nth_unstable_by(rel_k - 1, cmp_ranked_cluster);
        tail[..rel_k].sort_by(cmp_ranked_cluster);
        target_end
    }
}

enum ClusterCenter {
    None,
    Shared(Arc<[f64]>),
    Owned(Vec<f64>),
}

impl ClusterCenter {
    #[inline]
    fn as_deref(&self) -> Option<&[f64]> {
        match self {
            Self::None => None,
            Self::Shared(arc) => Some(arc.as_ref()),
            Self::Owned(vec) => Some(vec.as_slice()),
        }
    }
}

/// Per-cluster persistent posting-aligned filter index attachment.
#[derive(Clone)]
pub(super) struct ClusterPostingFilter {
    pub index: TrackedArc<Arc<s3v_format::PostingFilterIndex>>,
    pub cluster_idx: usize,
}

/// Validate that a decoded persistent posting filter index matches `cluster`'s
/// page count, row offsets, and contiguous rerank metadata row count.
pub(super) fn validate_cluster_posting_filter(
    cluster: &s3v_index::centroid_blocks::Cluster,
    index: &s3v_format::PostingFilterIndex,
    cluster_idx: usize,
) -> Result<()> {
    let Some(expected_pages) = index.cluster_page_count(cluster_idx) else {
        return Err(Error::Corrupt(
            "posting filter cluster index out of bounds".into(),
        ));
    };
    if expected_pages != cluster.pages.len() {
        return Err(Error::Corrupt(
            "posting filter page count disagrees with cluster pages".into(),
        ));
    }
    if cluster.posting_row_offsets.len() == cluster.pages.len() && !cluster.pages.is_empty() {
        for (page_idx, &offset) in cluster.posting_row_offsets.iter().enumerate() {
            let Some(range) = index.cluster_page_row_range(cluster_idx, page_idx) else {
                return Err(Error::Corrupt(
                    "posting filter page range out of bounds".into(),
                ));
            };
            if range.start != offset as usize {
                return Err(Error::Corrupt(
                    "posting filter page offset disagrees with cluster posting_row_offsets".into(),
                ));
            }
        }
    }
    if !cluster.columnar_rerank_meta.is_empty()
        && cluster.columnar_rerank_meta.len() == cluster.rerank_pages.len()
    {
        let mut expected_row = 0usize;
        let mut contiguous = true;
        for meta in &cluster.columnar_rerank_meta {
            if meta.first_cluster_row as usize != expected_row {
                contiguous = false;
                break;
            }
            expected_row = expected_row.saturating_add(meta.row_count as usize);
        }
        if contiguous && index.cluster_row_count(cluster_idx) != Some(expected_row as u32) {
            return Err(Error::Corrupt(
                "posting filter row count disagrees with cluster rerank metadata".into(),
            ));
        }
    }
    Ok(())
}

struct SelectedClusterTarget {
    index: usize,
    member: usize,
    center: ClusterCenter,
    c_rot: Option<Arc<[f32]>>,
    q_rel_norm_sq: f64,
    local: bool,
    page_count: usize,
    page_row_offset: Option<u32>,
    eligible_mask: Option<std::ops::Range<usize>>,
    eligible_mask_rows: usize,
    eligible_mask_ones: usize,
    eligible_mask_all_proven: bool,
    proven_mask: Option<std::ops::Range<usize>>,
    proven_all_match_rows: Option<usize>,
    expected_persistent_rows: Option<usize>,
}

fn verified_proven_cluster_page_rows(
    cluster: &s3v_index::centroid_blocks::Cluster,
    page_idx: usize,
    filter: &s3v_filter::Filter,
) -> Option<usize> {
    let hints = cluster.filter_hints.as_ref()?;
    if !cluster.definitely_matches_all(filter) {
        return None;
    }
    let hint_rows = usize::try_from(hints.row_count).ok()?;
    if cluster.pages.len() == 1 {
        if page_idx != 0 {
            return None;
        }
        if !cluster.columnar_rerank_meta.is_empty() {
            let rerank_total = cluster
                .columnar_rerank_meta
                .iter()
                .try_fold(0usize, |acc, m| {
                    acc.checked_add(usize::try_from(m.row_count).ok()?)
                })?;
            if rerank_total != hint_rows {
                return None;
            }
        }
        return Some(hint_rows);
    }
    if cluster.columnar_rerank_meta.is_empty()
        || cluster.posting_row_offsets.len() != cluster.pages.len()
        || cluster.posting_row_offsets.first().copied() != Some(0)
        || cluster.posting_row_offsets.windows(2).any(|w| w[0] > w[1])
    {
        return None;
    }
    let rerank_total = cluster
        .columnar_rerank_meta
        .iter()
        .try_fold(0usize, |acc, m| {
            acc.checked_add(usize::try_from(m.row_count).ok()?)
        })?;
    if rerank_total != hint_rows {
        return None;
    }
    let start = usize::try_from(*cluster.posting_row_offsets.get(page_idx)?).ok()?;
    let end = match cluster.posting_row_offsets.get(page_idx + 1) {
        Some(&next) => usize::try_from(next).ok()?,
        None => rerank_total,
    };
    end.checked_sub(start).filter(|_| end <= rerank_total)
}

struct ScoredBatchItem {
    clusters: std::ops::Range<usize>,
    batch: TrackedArc<CachedCandidateBatch>,
}

struct CompactScoringScratch {
    tables: Option<Box<s3v_index::compact_candidates::PreparedRaBitQTables<4>>>,
    f32_buf: Vec<f32>,
}

impl CompactScoringScratch {
    fn new(enable_tables: bool, dimension: usize) -> Self {
        let tables = enable_tables
            .then(s3v_index::compact_candidates::PreparedRaBitQTables::<4>::boxed_empty_bitplane);
        let padded_dim = dimension.next_power_of_two();
        let f32_buf = if tables.is_some() && padded_dim >= 256 {
            Vec::with_capacity(padded_dim)
        } else {
            Vec::new()
        };
        Self { tables, f32_buf }
    }

    fn fill_tables(
        &mut self,
        encoding: s3v_index::Encoding,
        dimension: usize,
        q_rot: Option<&[f32]>,
        c_rot: Option<&[f32]>,
    ) -> Result<Option<&s3v_index::compact_candidates::PreparedRaBitQTables<4>>> {
        if matches!(
            encoding,
            s3v_index::Encoding::RaBitQ
                | s3v_index::Encoding::ExRaBitQ2
                | s3v_index::Encoding::ExRaBitQ4
        ) && let (Some(qr), Some(cr)) = (q_rot, c_rot)
            && let Some(tables) = self.tables.as_deref_mut()
            && tables.fill_rotated_diff_f32_with_scratch(dimension, qr, cr, &mut self.f32_buf)?
        {
            return Ok(self.tables.as_deref());
        }
        Ok(None)
    }
}

pub(super) struct CompactWaveScratch {
    scoring: CompactScoringScratch,
    cluster_scratch: s3v_index::compact_candidates::ClusterScoringScratch<4>,
    wave_nonempty: Vec<usize>,
    targets: Vec<SelectedClusterTarget>,
    scored_batches: Vec<ScoredBatchItem>,
    ranked: Vec<(usize, f64)>,
    cluster_batch_pairs: Vec<(usize, usize, usize)>,
    batch_ranges: Vec<std::ops::Range<usize>>,
    batch_items: Vec<(usize, TrackedArc<CachedCandidateBatch>)>,
    misses: Vec<(ObjectRef, usize)>,
    nonempty: Vec<bool>,
    eligible_mask_words: Vec<u64>,
    proven_mask_words: Vec<u64>,
    eligible_mask_scratch: Vec<u64>,
    cluster_scratch_untouched: bool,
}

impl CompactWaveScratch {
    #[inline]
    fn uses_tables(encoding: s3v_index::Encoding, enable_tables: bool) -> bool {
        matches!(
            encoding,
            s3v_index::Encoding::RaBitQ
                | s3v_index::Encoding::ExRaBitQ2
                | s3v_index::Encoding::ExRaBitQ4
        ) && enable_tables
    }

    pub(super) fn new(
        encoding: s3v_index::Encoding,
        enable_tables: bool,
        dimension: usize,
    ) -> Self {
        let uses_tables = Self::uses_tables(encoding, enable_tables);
        let cluster_scratch = if uses_tables {
            s3v_index::compact_candidates::ClusterScoringScratch::new()
        } else {
            s3v_index::compact_candidates::ClusterScoringScratch::with_capacity(encoding, dimension)
        };
        Self {
            scoring: CompactScoringScratch::new(enable_tables, dimension),
            cluster_scratch,
            wave_nonempty: Vec::new(),
            targets: Vec::new(),
            scored_batches: Vec::new(),
            ranked: Vec::new(),
            cluster_batch_pairs: Vec::new(),
            batch_ranges: Vec::new(),
            batch_items: Vec::new(),
            misses: Vec::new(),
            nonempty: Vec::new(),
            eligible_mask_words: Vec::new(),
            proven_mask_words: Vec::new(),
            eligible_mask_scratch: Vec::new(),
            cluster_scratch_untouched: uses_tables,
        }
    }

    #[cfg(test)]
    pub(super) fn reserve_eligible_mask_words_for_test(&mut self, additional: usize) {
        self.eligible_mask_words.reserve(additional);
    }

    pub(super) fn retained_bytes(&self) -> usize {
        size_of::<Self>()
            .saturating_add(
                self.scoring
                    .f32_buf
                    .capacity()
                    .saturating_mul(size_of::<f32>()),
            )
            .saturating_add(self.scoring.tables.as_deref().map_or(0, |tables| {
                size_of_val(tables).saturating_add(tables.heap_bytes())
            }))
            .saturating_add(
                self.wave_nonempty
                    .capacity()
                    .saturating_mul(size_of::<usize>()),
            )
            .saturating_add(
                self.targets
                    .capacity()
                    .saturating_mul(size_of::<SelectedClusterTarget>()),
            )
            .saturating_add(
                self.scored_batches
                    .capacity()
                    .saturating_mul(size_of::<ScoredBatchItem>()),
            )
            .saturating_add(
                self.ranked
                    .capacity()
                    .saturating_mul(size_of::<(usize, f64)>()),
            )
            .saturating_add(
                self.cluster_batch_pairs
                    .capacity()
                    .saturating_mul(size_of::<(usize, usize, usize)>()),
            )
            .saturating_add(
                self.batch_ranges
                    .capacity()
                    .saturating_mul(size_of::<std::ops::Range<usize>>()),
            )
            .saturating_add(
                self.batch_items
                    .capacity()
                    .saturating_mul(size_of::<(usize, TrackedArc<CachedCandidateBatch>)>()),
            )
            .saturating_add(
                self.misses
                    .capacity()
                    .saturating_mul(size_of::<(ObjectRef, usize)>()),
            )
            .saturating_add(self.nonempty.capacity().saturating_mul(size_of::<bool>()))
            .saturating_add(
                self.eligible_mask_words
                    .capacity()
                    .saturating_mul(size_of::<u64>()),
            )
            .saturating_add(
                self.proven_mask_words
                    .capacity()
                    .saturating_mul(size_of::<u64>()),
            )
            .saturating_add(
                self.eligible_mask_scratch
                    .capacity()
                    .saturating_mul(size_of::<u64>()),
            )
            .saturating_add(self.cluster_scratch.retained_bytes())
    }

    pub(super) fn prepare_for_search(
        &mut self,
        encoding: s3v_index::Encoding,
        enable_tables: bool,
        dimension: usize,
    ) {
        if enable_tables && self.scoring.tables.is_none() {
            self.scoring.tables = Some(
                s3v_index::compact_candidates::PreparedRaBitQTables::<4>::boxed_empty_bitplane(),
            );
        }
        self.scoring.f32_buf.clear();
        let padded_dim = dimension.checked_next_power_of_two().unwrap_or(0);
        if enable_tables && padded_dim >= 256 && self.scoring.f32_buf.capacity() < padded_dim {
            self.scoring.f32_buf.reserve(padded_dim);
        }
        self.wave_nonempty.clear();
        self.targets.clear();
        self.scored_batches.clear();
        self.ranked.clear();
        self.cluster_batch_pairs.clear();
        self.batch_ranges.clear();
        self.batch_items.clear();
        self.misses.clear();
        self.nonempty.clear();
        self.eligible_mask_words.clear();
        self.proven_mask_words.clear();
        self.eligible_mask_scratch.clear();
        if !Self::uses_tables(encoding, enable_tables) && self.cluster_scratch_untouched {
            self.cluster_scratch =
                s3v_index::compact_candidates::ClusterScoringScratch::with_capacity(
                    encoding, dimension,
                );
            self.cluster_scratch_untouched = false;
        }
    }

    pub(super) fn clear_for_pool(
        &mut self,
        max_f32_cap: usize,
        max_targets_cap: usize,
        max_ranked_cap: usize,
    ) -> bool {
        self.wave_nonempty.clear();
        self.targets.clear();
        self.scored_batches.clear();
        self.scoring.f32_buf.clear();
        self.ranked.clear();
        self.cluster_batch_pairs.clear();
        self.batch_ranges.clear();
        self.batch_items.clear();
        self.misses.clear();
        self.nonempty.clear();
        self.eligible_mask_words.clear();
        self.proven_mask_words.clear();
        self.eligible_mask_scratch.clear();
        self.scoring.f32_buf.capacity() <= max_f32_cap
            && self.targets.capacity() <= max_targets_cap
            && self.scored_batches.capacity() <= max_targets_cap
            && self.wave_nonempty.capacity() <= max_targets_cap
            && self.cluster_batch_pairs.capacity() <= max_targets_cap
            && self.batch_ranges.capacity() <= max_targets_cap
            && self.batch_items.capacity() <= max_targets_cap
            && self.misses.capacity() <= max_targets_cap
            && self.ranked.capacity() <= max_ranked_cap
            && self.nonempty.capacity() <= max_ranked_cap
            && self.eligible_mask_words.capacity() <= max_ranked_cap
            && self.proven_mask_words.capacity() <= max_ranked_cap
            && self.eligible_mask_scratch.capacity() <= max_f32_cap
    }

    #[cfg(test)]
    pub(super) fn f32_buf_capacity(&self) -> usize {
        self.scoring.f32_buf.capacity()
    }

    #[cfg(test)]
    pub(super) fn has_tables(&self) -> bool {
        self.scoring.tables.is_some()
    }

    #[cfg(test)]
    pub(super) fn targets_capacity(&self) -> usize {
        self.targets.capacity()
    }

    #[cfg(test)]
    pub(super) fn scored_batches_capacity(&self) -> usize {
        self.scored_batches.capacity()
    }

    #[cfg(test)]
    pub(super) fn wave_nonempty_capacity(&self) -> usize {
        self.wave_nonempty.capacity()
    }

    #[cfg(test)]
    pub(super) fn reserve_f32_buf_for_test(&mut self, additional: usize) {
        self.scoring.f32_buf.reserve(additional);
    }

    #[cfg(test)]
    pub(super) fn reserve_targets_for_test(&mut self, additional: usize) {
        self.targets.reserve(additional);
    }

    #[cfg(test)]
    pub(super) fn reserve_scored_batches_for_test(&mut self, additional: usize) {
        self.scored_batches.reserve(additional);
    }

    #[cfg(test)]
    pub(super) fn reserve_wave_nonempty_for_test(&mut self, additional: usize) {
        self.wave_nonempty.reserve(additional);
    }

    #[cfg(test)]
    pub(super) fn ranked_capacity(&self) -> usize {
        self.ranked.capacity()
    }

    #[cfg(test)]
    pub(super) fn cluster_batch_pairs_capacity(&self) -> usize {
        self.cluster_batch_pairs.capacity()
    }

    #[cfg(test)]
    pub(super) fn batch_ranges_capacity(&self) -> usize {
        self.batch_ranges.capacity()
    }

    #[cfg(test)]
    pub(super) fn batch_items_capacity(&self) -> usize {
        self.batch_items.capacity()
    }

    #[cfg(test)]
    pub(super) fn misses_capacity(&self) -> usize {
        self.misses.capacity()
    }

    #[cfg(test)]
    pub(super) fn nonempty_capacity(&self) -> usize {
        self.nonempty.capacity()
    }

    #[cfg(test)]
    pub(super) fn reserve_ranked_for_test(&mut self, additional: usize) {
        self.ranked.reserve(additional);
    }

    #[cfg(test)]
    pub(super) fn reserve_cluster_batch_pairs_for_test(&mut self, additional: usize) {
        self.cluster_batch_pairs.reserve(additional);
    }

    #[cfg(test)]
    pub(super) fn reserve_batch_ranges_for_test(&mut self, additional: usize) {
        self.batch_ranges.reserve(additional);
    }

    #[cfg(test)]
    pub(super) fn reserve_batch_items_for_test(&mut self, additional: usize) {
        self.batch_items.reserve(additional);
    }

    #[cfg(test)]
    pub(super) fn reserve_misses_for_test(&mut self, additional: usize) {
        self.misses.reserve(additional);
    }

    #[cfg(test)]
    pub(super) fn reserve_nonempty_for_test(&mut self, additional: usize) {
        self.nonempty.reserve(additional);
    }

    #[cfg(test)]
    pub(super) fn push_dummy_batch_item_for_test(
        &mut self,
        batch: Arc<dyn ProtectedCandidateBatch>,
    ) {
        self.batch_items
            .push((0, TrackedArc::untracked(CachedCandidateBatch(batch))));
    }

    #[cfg(test)]
    pub(super) fn push_dummy_target_for_test(
        &mut self,
        center: Arc<[f64]>,
        c_rot: Option<Arc<[f32]>>,
    ) {
        self.targets.push(SelectedClusterTarget {
            index: 0,
            member: 0,
            center: ClusterCenter::Shared(center),
            c_rot,
            q_rel_norm_sq: 0.0,
            local: false,
            page_count: 1,
            page_row_offset: None,
            eligible_mask: None,
            eligible_mask_rows: 0,
            eligible_mask_ones: 0,
            eligible_mask_all_proven: false,
            proven_mask: None,
            proven_all_match_rows: None,
            expected_persistent_rows: None,
        });
    }

    #[cfg(test)]
    pub(super) fn cluster_scratch_retained_bytes(&self) -> usize {
        self.cluster_scratch.retained_bytes()
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn score_owned_page_for_test(
        &mut self,
        encoding: s3v_index::Encoding,
        dimension: usize,
        center: Option<&[f64]>,
        metric: s3v_proto::Metric,
        query: &[f32],
        q_rot: Option<&[f64]>,
        q_rot_f32: Option<&[f32]>,
        c_rot: Option<&[f32]>,
        page: &s3v_index::compact_candidates::OwnedPage,
    ) -> Result<Vec<(u32, u64, String, f64)>> {
        let tables = self
            .scoring
            .fill_tables(encoding, dimension, q_rot_f32, c_rot)?;
        if tables.is_none() {
            self.cluster_scratch_untouched = false;
        }
        let mut scorer = self.cluster_scratch.prepare(
            encoding, dimension, center, metric, query, None, q_rot, None, None, tables,
        )?;
        let mut cutoff = f64::INFINITY;
        let mut out = Vec::new();
        scorer.score_page(
            page,
            &mut cutoff,
            false,
            |_| false,
            |ordinal, sequence, key, distance, _| {
                out.push((ordinal, sequence, key.to_string(), distance));
            },
        )?;
        Ok(out)
    }
}

struct PooledCompactWaveScratch<'a> {
    cache: &'a SnapshotCache,
    scratch: Option<CompactWaveScratch>,
}

impl Drop for PooledCompactWaveScratch<'_> {
    fn drop(&mut self) {
        if let Some(scratch) = self.scratch.take() {
            self.cache.checkin_compact_wave_scratch(scratch);
        }
    }
}

struct RerankCacheMiss {
    ordinal: usize,
    cluster: Option<usize>,
    use_cache: bool,
    start: usize,
    end: usize,
    has_colocated: bool,
    estimated_resident_bytes: usize,
    anticipated_gets: u64,
    colocated_base_offset: Option<u64>,
    prefer_columnar: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RerankCollectionMode {
    HitsOnly,
    Deferred,
    Materialized,
}

struct CachedRerankHit {
    page: TrackedArc<super::CachedRerankPage>,
    row: usize,
    inv_norm: Option<f64>,
    prevalidated: bool,
    proven_match: bool,
}

struct ProvenUncachedOrigin {
    key: String,
    sequence: u64,
    vector: Arc<[f32]>,
    page: Arc<AuthenticatedRerankPage>,
    row: VerifiedRerankRow,
}

#[inline]
fn candidate_row_in_columnar_meta(
    candidate: &CompactCandidate,
    meta: &s3v_format::ColumnarRerankPageMeta,
) -> Option<u32> {
    candidate.cluster_row().filter(|&row| {
        row >= meta.first_cluster_row && row < meta.first_cluster_row.saturating_add(meta.row_count)
    })
}

fn resolve_colocated_base_offset(
    colocated_rerank: Option<&bytes::Bytes>,
    has_colocated: bool,
    reference: &ObjectRef,
) -> Option<u64> {
    if let Some(bytes) = colocated_rerank {
        if bytes.starts_with(s3v_format::COLOCATED_BLOCK_MAGIC) {
            s3v_format::decode_colocated_cluster_block(bytes)
                .ok()
                .map(|(_, range)| range.start as u64)
        } else {
            Some(0)
        }
    } else if has_colocated || reference.key.contains("/l1-postings/") {
        None
    } else {
        Some(0)
    }
}

fn estimate_rerank_resident_bytes(
    rerank_object: &ObjectRef,
    columnar_meta: Option<&s3v_format::ColumnarRerankPageMeta>,
    dimension: usize,
) -> usize {
    if let Some(meta) = columnar_meta {
        let rows = meta.row_count as usize;
        let vec_bytes = rows
            .saturating_mul(dimension)
            .saturating_mul(meta.precision.bytes_per_element());
        let meta_bytes = usize::try_from(meta.metadata_blob_len).unwrap_or(usize::MAX);
        usize::try_from(meta.total_plaintext_bytes)
            .unwrap_or(usize::MAX)
            .max(vec_bytes.saturating_add(meta_bytes))
            .max(1024)
    } else {
        usize::try_from(rerank_object.bytes)
            .unwrap_or(usize::MAX)
            .max(1024)
    }
}

fn rerank_record_plaintext_bytes(
    record: &VersionedDocument,
    include_metadata: bool,
    include_text: bool,
) -> u64 {
    let mut bytes = (record.document.vector.len() * std::mem::size_of::<f32>()) as u64
        + record.document.key.len() as u64
        + std::mem::size_of::<u64>() as u64;
    if include_text && let Some(text) = &record.document.text {
        bytes = bytes.saturating_add(text.len() as u64);
    }
    if include_metadata {
        for (k, v) in &record.document.metadata {
            bytes = bytes
                .saturating_add(k.len() as u64)
                .saturating_add(super::json_value_charge(v) as u64);
        }
    }
    bytes.max(1)
}

#[allow(clippy::too_many_arguments)]
fn score_compact_rerank_hits_only(
    schema: &IndexSchema,
    cached_hits: &[CachedRerankHit],
    proven_uncached_records: &[Arc<VersionedDocument>],
    unvalidated_records: &[Arc<VersionedDocument>],
    overlay: &replay_cache::ReplayOverlay,
    request: crate::CentroidQuery<'_>,
    any_f16: bool,
    use_derived_columns: bool,
) -> Result<Vec<crate::SearchHit>> {
    if !any_f16 {
        let cached_iter = cached_hits.iter().filter_map(|hit| {
            if !hit.proven_match
                && let Some(f) = request.filter
            {
                match hit
                    .page
                    .matches_filter_at_with_derived(hit.row, f, use_derived_columns)
                {
                    Ok(true) => {}
                    Ok(false) => return None,
                    Err(err) => return Some(Err(err)),
                }
            }
            Some(Ok(crate::PrevalidatedBorrowedRecord {
                key: hit.page.key_at(hit.row),
                sequence: hit.page.sequence_at(hit.row),
                vector: hit
                    .page
                    .vector_f32_slice(hit.row)
                    .expect("checked F32 slices above"),
                inv_norm: hit.inv_norm,
            }))
        });
        score_rerank_hits(
            schema,
            cached_iter,
            proven_uncached_records,
            unvalidated_records,
            overlay,
            request,
        )
    } else {
        let mut filtered_cached: Vec<(usize, Option<(usize, usize)>)> =
            Vec::with_capacity(cached_hits.len());
        let mut total_f16_elems = 0usize;
        for (idx, hit) in cached_hits.iter().enumerate() {
            if !hit.proven_match
                && let Some(f) = request.filter
                && !hit
                    .page
                    .matches_filter_at_with_derived(hit.row, f, use_derived_columns)?
            {
                continue;
            }
            let elem_len = if hit.page.vector_f32_slice(hit.row).is_none() {
                let len = hit.page.vector_len(hit.row);
                total_f16_elems = total_f16_elems.saturating_add(len);
                len
            } else {
                0
            };
            filtered_cached.push((idx, (elem_len > 0).then_some((elem_len, 0))));
        }
        let mut decoded_f16_vecs: Vec<f32> = Vec::with_capacity(total_f16_elems);
        for (idx, range) in &mut filtered_cached {
            if let Some(slot) = range {
                let hit = &cached_hits[*idx];
                let start = decoded_f16_vecs.len();
                hit.page.append_vector_into(hit.row, &mut decoded_f16_vecs);
                *slot = (start, decoded_f16_vecs.len());
            }
        }
        let cached_iter = filtered_cached.iter().map(|&(idx, range)| {
            let hit = &cached_hits[idx];
            let vector = match range {
                None => hit
                    .page
                    .vector_f32_slice(hit.row)
                    .expect("F32 slice checked above"),
                Some((start, end)) => &decoded_f16_vecs[start..end],
            };
            Ok(crate::PrevalidatedBorrowedRecord {
                key: hit.page.key_at(hit.row),
                sequence: hit.page.sequence_at(hit.row),
                vector,
                inv_norm: hit.inv_norm,
            })
        });
        score_rerank_hits(
            schema,
            cached_iter,
            proven_uncached_records,
            unvalidated_records,
            overlay,
            request,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn score_compact_rerank_hits_tagged(
    schema: &IndexSchema,
    cached_hits: &[CachedRerankHit],
    proven_base: usize,
    proven_uncached_origins: &[ProvenUncachedOrigin],
    unval_base: usize,
    unvalidated_records: &[Arc<VersionedDocument>],
    overlay: &replay_cache::ReplayOverlay,
    request: crate::CentroidQuery<'_>,
    any_f16: bool,
    use_derived_columns: bool,
) -> Result<Vec<(crate::SearchHit, usize)>> {
    if !any_f16 {
        let cached_iter = cached_hits.iter().enumerate().filter_map(|(idx, hit)| {
            if !hit.proven_match
                && let Some(f) = request.filter
            {
                match hit
                    .page
                    .matches_filter_at_with_derived(hit.row, f, use_derived_columns)
                {
                    Ok(true) => {}
                    Ok(false) => return None,
                    Err(err) => return Some(Err(err)),
                }
            }
            Some(Ok((
                crate::PrevalidatedBorrowedRecord {
                    key: hit.page.key_at(hit.row),
                    sequence: hit.page.sequence_at(hit.row),
                    vector: hit
                        .page
                        .vector_f32_slice(hit.row)
                        .expect("checked F32 slices above"),
                    inv_norm: hit.inv_norm,
                },
                idx,
            )))
        });
        score_rerank_hits_tagged(
            schema,
            cached_iter,
            proven_base,
            proven_uncached_origins,
            unval_base,
            unvalidated_records,
            overlay,
            request,
        )
    } else {
        let mut filtered_cached: Vec<(usize, Option<(usize, usize)>)> =
            Vec::with_capacity(cached_hits.len());
        let mut total_f16_elems = 0usize;
        for (idx, hit) in cached_hits.iter().enumerate() {
            if !hit.proven_match
                && let Some(f) = request.filter
                && !hit
                    .page
                    .matches_filter_at_with_derived(hit.row, f, use_derived_columns)?
            {
                continue;
            }
            let elem_len = if hit.page.vector_f32_slice(hit.row).is_none() {
                let len = hit.page.vector_len(hit.row);
                total_f16_elems = total_f16_elems.saturating_add(len);
                len
            } else {
                0
            };
            filtered_cached.push((idx, (elem_len > 0).then_some((elem_len, 0))));
        }
        let mut decoded_f16_vecs: Vec<f32> = Vec::with_capacity(total_f16_elems);
        for (idx, range) in &mut filtered_cached {
            if let Some(slot) = range {
                let hit = &cached_hits[*idx];
                let start = decoded_f16_vecs.len();
                hit.page.append_vector_into(hit.row, &mut decoded_f16_vecs);
                *slot = (start, decoded_f16_vecs.len());
            }
        }
        let cached_iter = filtered_cached.iter().map(|&(idx, range)| {
            let hit = &cached_hits[idx];
            let vector = match range {
                None => hit
                    .page
                    .vector_f32_slice(hit.row)
                    .expect("F32 slice checked above"),
                Some((start, end)) => &decoded_f16_vecs[start..end],
            };
            Ok((
                crate::PrevalidatedBorrowedRecord {
                    key: hit.page.key_at(hit.row),
                    sequence: hit.page.sequence_at(hit.row),
                    vector,
                    inv_norm: hit.inv_norm,
                },
                idx,
            ))
        });
        score_rerank_hits_tagged(
            schema,
            cached_iter,
            proven_base,
            proven_uncached_origins,
            unval_base,
            unvalidated_records,
            overlay,
            request,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn score_rerank_hits<'a, I>(
    schema: &s3v_proto::IndexSchema,
    cached_iter: I,
    proven_uncached_records: &'a [Arc<VersionedDocument>],
    unvalidated_records: &'a [Arc<VersionedDocument>],
    overlay: &'a replay_cache::ReplayOverlay,
    request: crate::CentroidQuery<'_>,
) -> Result<Vec<crate::SearchHit>>
where
    I: IntoIterator<Item = Result<crate::PrevalidatedBorrowedRecord<'a>>>,
{
    let proven_uncached_iter = proven_uncached_records.iter().map(|record| {
        Ok(crate::PrevalidatedBorrowedRecord {
            key: record.document.key.as_str(),
            sequence: record.sequence,
            vector: &record.document.vector,
            inv_norm: None,
        })
    });
    crate::score_prevalidated_borrowed_and_overlay_records(
        schema,
        cached_iter.into_iter().chain(proven_uncached_iter),
        unvalidated_records
            .iter()
            .map(|record| (&record.document.key, record.as_ref()))
            .chain(overlay.records.iter()),
        request.vector,
        request.top_k,
        request.filter,
    )
}

#[allow(clippy::too_many_arguments)]
fn score_rerank_hits_tagged<'a, I>(
    schema: &s3v_proto::IndexSchema,
    cached_iter: I,
    proven_base: usize,
    proven_uncached_origins: &'a [ProvenUncachedOrigin],
    unval_base: usize,
    unvalidated_records: &'a [Arc<VersionedDocument>],
    overlay: &'a replay_cache::ReplayOverlay,
    request: crate::CentroidQuery<'_>,
) -> Result<Vec<(crate::SearchHit, usize)>>
where
    I: IntoIterator<Item = Result<(crate::PrevalidatedBorrowedRecord<'a>, usize)>>,
{
    let proven_uncached_iter = proven_uncached_origins
        .iter()
        .enumerate()
        .map(|(idx, origin)| {
            Ok((
                crate::PrevalidatedBorrowedRecord {
                    key: origin.key.as_str(),
                    sequence: origin.sequence,
                    vector: origin.vector.as_ref(),
                    inv_norm: None,
                },
                proven_base + idx,
            ))
        });
    crate::score_prevalidated_borrowed_and_overlay_tagged(
        schema,
        cached_iter.into_iter().chain(proven_uncached_iter),
        unvalidated_records
            .iter()
            .enumerate()
            .map(|(idx, record)| (&record.document.key, record.as_ref(), unval_base + idx))
            .chain(overlay.records.iter().map(|(k, v)| (k, v, usize::MAX))),
        request.vector,
        request.top_k,
        request.filter,
    )
}

#[inline]
fn candidate_beats_worst(worst: &CompactCandidate, distance: f64, key: &str) -> bool {
    if distance > worst.distance {
        return false;
    }
    if distance == worst.distance
        && distance
            .total_cmp(&worst.distance)
            .then_with(|| key.as_bytes().cmp(worst.key.as_bytes()))
            .is_ge()
    {
        return false;
    }
    true
}

struct CompactScoreContext<'a> {
    vector: &'a [f32],
    metric: s3v_proto::Metric,
    prevalidated_query_norm: Option<Option<f64>>,
    q_rot: Option<&'a [f64]>,
    cursor: u64,
    has_changed: bool,
    changed: &'a BTreeSet<String>,
    ownership: Option<&'a super::prepared_query::ShardKeyOwnership>,
    has_filter: bool,
    limit: usize,
    top_k: usize,
    overlay_eligible: usize,
}

struct ColocatedRerankStore<'a> {
    inner: SnapshotReadRef<'a>,
    expected: &'a ObjectRef,
    payload: &'a bytes::Bytes,
}

#[async_trait::async_trait]
impl SnapshotRead for ColocatedRerankStore<'_> {
    async fn get(&self, reference: &ObjectRef) -> Result<bytes::Bytes> {
        if reference == self.expected {
            Ok(self.payload.clone())
        } else {
            self.inner.get(reference).await
        }
    }

    async fn get_plaintext_ranges(
        &self,
        reference: &ObjectRef,
        ranges: &[std::ops::Range<u64>],
    ) -> Result<Vec<bytes::Bytes>> {
        if reference == self.expected {
            let map_layout = |err: s3v_format::layout::LayoutError| match err {
                s3v_format::layout::LayoutError::Invalid(m) => Error::Invalid(m),
                s3v_format::layout::LayoutError::Corrupt(m) => Error::Corrupt(m),
                s3v_format::layout::LayoutError::Capacity(m) => Error::Capacity(m),
                s3v_format::layout::LayoutError::Unauthorized => {
                    Error::Invalid("unauthorized layout access".into())
                }
            };
            s3v_format::layout::validate_plaintext_ranges(ranges).map_err(map_layout)?;
            s3v_format::layout::slice_plaintext_ranges(self.payload, ranges).map_err(map_layout)
        } else {
            self.inner.get_plaintext_ranges(reference, ranges).await
        }
    }

    async fn get_plaintext_ranges_with_descriptor(
        &self,
        reference: &ObjectRef,
        descriptor: Option<&s3v_format::EnvelopeRangeDescriptor>,
        ranges: &[std::ops::Range<u64>],
    ) -> Result<Vec<bytes::Bytes>> {
        if reference == self.expected {
            self.get_plaintext_ranges(reference, ranges).await
        } else {
            self.inner
                .get_plaintext_ranges_with_descriptor(reference, descriptor, ranges)
                .await
        }
    }

    fn max_concurrent_range_batches(&self) -> usize {
        self.inner.max_concurrent_range_batches()
    }

    fn route_work(&self) -> Option<&super::QueryRouteWork> {
        self.inner.route_work()
    }
}

#[inline]
fn count_mask_ones(words: &[u64], bit_len: usize) -> usize {
    if bit_len == 0 {
        return 0;
    }
    let required_words = bit_len.div_ceil(64);
    let tail_bits = bit_len & 63;
    let mut ones = 0usize;
    for (idx, &raw_word) in words[..required_words].iter().enumerate() {
        let w = if idx + 1 == required_words && tail_bits != 0 {
            raw_word & ((1_u64 << tail_bits) - 1)
        } else {
            raw_word
        };
        ones += w.count_ones() as usize;
    }
    ones
}

#[allow(clippy::too_many_arguments)]
fn try_build_target_filter_mask(
    cache: &SnapshotCache,
    checkpoint_key: &CheckpointKey,
    cluster: &s3v_index::centroid_blocks::Cluster,
    page_idx: usize,
    filter: Option<&s3v_filter::Filter>,
    use_prescore_masks: bool,
    eligible_mask_words: &mut Vec<u64>,
    mask_scratch: &mut Vec<u64>,
) -> Result<Option<(std::ops::Range<usize>, usize, usize)>> {
    if !use_prescore_masks || !cache.cache_packed_pages || cache.compact_rerank_pages.budget == 0 {
        return Ok(None);
    }
    let Some(filter) = filter else {
        return Ok(None);
    };
    if cluster.rerank_pages.is_empty() {
        return Ok(None);
    }
    if cluster.pages.len() == 1 && cluster.rerank_pages.len() == 1 {
        if page_idx != 0
            || (!cluster.posting_row_offsets.is_empty() && cluster.posting_row_offsets != [0])
            || (!cluster.columnar_rerank_meta.is_empty()
                && (cluster.columnar_rerank_meta.len() != 1
                    || cluster.columnar_rerank_meta[0].first_cluster_row != 0))
        {
            return Ok(None);
        }
        let Some(rerank_page) = cache.compact_rerank_pages.peek_ref(&CheckpointPageKeyRef {
            checkpoint: checkpoint_key,
            object: &cluster.rerank_pages[0],
        }) else {
            return Ok(None);
        };
        let posting_len = rerank_page.len();
        if !cluster.columnar_rerank_meta.is_empty()
            && cluster.columnar_rerank_meta[0].row_count as usize != posting_len
        {
            return Ok(None);
        }
        if !rerank_page.fill_filter_mask_with_derived(filter, mask_scratch)? {
            return Ok(None);
        }
        let words = posting_len.div_ceil(64);
        let start_word = eligible_mask_words.len();
        eligible_mask_words.extend_from_slice(&mask_scratch[..words]);
        let end_word = start_word + words;
        let ones = count_mask_ones(&eligible_mask_words[start_word..end_word], posting_len);
        return Ok(Some((start_word..end_word, posting_len, ones)));
    }
    if cluster.posting_row_offsets.is_empty() || cluster.columnar_rerank_meta.is_empty() {
        return Ok(None);
    }
    if cluster.posting_row_offsets.len() != cluster.pages.len()
        || cluster.columnar_rerank_meta.len() != cluster.rerank_pages.len()
        || page_idx >= cluster.posting_row_offsets.len()
        || cluster.posting_row_offsets[0] != 0
        || cluster.posting_row_offsets.windows(2).any(|w| w[0] > w[1])
    {
        return Ok(None);
    }
    let mut expected_row = 0usize;
    for meta in &cluster.columnar_rerank_meta {
        if meta.first_cluster_row as usize != expected_row {
            return Ok(None);
        }
        expected_row = expected_row.saturating_add(meta.row_count as usize);
    }
    let total_cluster_rows = expected_row;
    let posting_start = cluster.posting_row_offsets[page_idx] as usize;
    let posting_end = if page_idx + 1 < cluster.posting_row_offsets.len() {
        cluster.posting_row_offsets[page_idx + 1] as usize
    } else {
        total_cluster_rows
    };
    if posting_start >= posting_end || posting_end > total_cluster_rows {
        return Ok(None);
    }
    let posting_len = posting_end - posting_start;
    let first_r = cluster.columnar_rerank_meta.partition_point(|m| {
        (m.first_cluster_row as usize).saturating_add(m.row_count as usize) <= posting_start
    });
    let mut end_r = first_r;
    while end_r < cluster.columnar_rerank_meta.len()
        && (cluster.columnar_rerank_meta[end_r].first_cluster_row as usize) < posting_end
    {
        end_r += 1;
    }
    if first_r >= end_r {
        return Ok(None);
    }
    let mut resident_pages: Vec<(usize, TrackedArc<super::CachedRerankPage>)> =
        Vec::with_capacity(end_r - first_r);
    for r in first_r..end_r {
        let Some(rerank_page) = cache.compact_rerank_pages.peek_ref(&CheckpointPageKeyRef {
            checkpoint: checkpoint_key,
            object: &cluster.rerank_pages[r],
        }) else {
            return Ok(None);
        };
        if rerank_page.len() != cluster.columnar_rerank_meta[r].row_count as usize {
            return Ok(None);
        }
        resident_pages.push((r, rerank_page));
    }
    let words = posting_len.div_ceil(64);
    let start_word = eligible_mask_words.len();
    eligible_mask_words.resize(start_word + words, 0);
    let end_word = start_word + words;
    for (r, rerank_page) in resident_pages {
        let meta = &cluster.columnar_rerank_meta[r];
        let meta_start = meta.first_cluster_row as usize;
        let meta_end = meta_start + meta.row_count as usize;
        let ov_start = posting_start.max(meta_start);
        let ov_end = posting_end.min(meta_end);
        let local_range = (ov_start - meta_start)..(ov_end - meta_start);
        let dest_bit_offset = ov_start - posting_start;
        match rerank_page.fill_filter_mask_range_with_derived(
            filter,
            local_range,
            dest_bit_offset,
            &mut eligible_mask_words[start_word..end_word],
            mask_scratch,
        ) {
            Ok(true) => {}
            Ok(false) => {
                eligible_mask_words.truncate(start_word);
                return Ok(None);
            }
            Err(err) => {
                eligible_mask_words.truncate(start_word);
                return Err(err);
            }
        }
    }
    let ones = count_mask_ones(&eligible_mask_words[start_word..end_word], posting_len);
    Ok(Some((start_word..end_word, posting_len, ones)))
}

#[inline]
fn bit_is_set(words: &[u64], idx: usize) -> bool {
    let word = idx >> 6;
    word < words.len() && (words[word] & (1_u64 << (idx & 63))) != 0
}

struct ReservedPostingFilterMask {
    // Drop owned bitmap buffers ahead of the workspace reservation.
    mask: s3v_format::PostingFilterMask,
    _reservation: compact_workspace::CompactWorkspaceReservation,
}

fn persistent_page_mask_charge(page_rows: usize) -> Result<usize> {
    let words = page_rows.div_ceil(64);
    let bitmap_bytes = words
        .checked_mul(size_of::<u64>() * 2)
        .ok_or_else(|| Error::Capacity(compact_workspace::COMPACT_WORKSPACE_ERROR.into()))?;
    let entry_overhead = size_of::<((usize, usize), s3v_format::PostingFilterMask)>()
        .checked_add(32)
        .ok_or_else(|| Error::Capacity(compact_workspace::COMPACT_WORKSPACE_ERROR.into()))?;
    bitmap_bytes
        .checked_add(entry_overhead)
        .ok_or_else(|| Error::Capacity(compact_workspace::COMPACT_WORKSPACE_ERROR.into()))
}

#[derive(Default)]
struct ResolvedTargetFilterMask {
    eligible_mask: Option<std::ops::Range<usize>>,
    eligible_mask_rows: usize,
    eligible_mask_ones: usize,
    eligible_mask_all_proven: bool,
    proven_mask: Option<std::ops::Range<usize>>,
    proven_all_match_rows: Option<usize>,
    expected_persistent_rows: Option<usize>,
}

#[allow(clippy::too_many_arguments)]
fn resolve_target_filter_mask(
    cache: &SnapshotCache,
    checkpoint_key: &CheckpointKey,
    cluster: &s3v_index::centroid_blocks::Cluster,
    page_idx: usize,
    filter: Option<&s3v_filter::Filter>,
    persistent_mask: Option<&s3v_format::PostingFilterMask>,
    use_prescore_masks: bool,
    eligible_mask_words: &mut Vec<u64>,
    proven_mask_words: &mut Vec<u64>,
    mask_scratch: &mut Vec<u64>,
) -> Result<ResolvedTargetFilterMask> {
    let Some(filter) = filter else {
        return Ok(ResolvedTargetFilterMask::default());
    };
    let hint_proven_rows = verified_proven_cluster_page_rows(cluster, page_idx, filter);
    if let Some(hint_rows) = hint_proven_rows {
        let expected_persistent_rows = if let Some(mask) = persistent_mask {
            if mask.row_count != hint_rows {
                return Err(Error::Corrupt(
                    "posting filter row count disagrees with cluster filter hints".into(),
                ));
            }
            Some(mask.row_count)
        } else {
            None
        };
        return Ok(ResolvedTargetFilterMask {
            proven_all_match_rows: Some(hint_rows),
            expected_persistent_rows,
            ..ResolvedTargetFilterMask::default()
        });
    }

    let mut expected_persistent_rows = None;
    if let Some(mask) = persistent_mask {
        let row_count = mask.row_count;
        expected_persistent_rows = Some(row_count);
        if mask.is_all_proven() {
            return Ok(ResolvedTargetFilterMask {
                proven_all_match_rows: Some(row_count),
                expected_persistent_rows,
                ..ResolvedTargetFilterMask::default()
            });
        }
        let words = row_count.div_ceil(64);
        if mask.is_all_rejected() {
            let start = eligible_mask_words.len();
            eligible_mask_words.resize(start + words, 0);
            return Ok(ResolvedTargetFilterMask {
                eligible_mask: Some(start..(start + words)),
                eligible_mask_rows: row_count,
                eligible_mask_ones: 0,
                eligible_mask_all_proven: true,
                proven_mask: None,
                proven_all_match_rows: None,
                expected_persistent_rows,
            });
        }
        if mask.is_exact() {
            let start = eligible_mask_words.len();
            eligible_mask_words.extend_from_slice(&mask.possible[..words]);
            let ones = mask.possible_count();
            return Ok(ResolvedTargetFilterMask {
                eligible_mask: Some(start..(start + words)),
                eligible_mask_rows: row_count,
                eligible_mask_ones: ones,
                eligible_mask_all_proven: true,
                proven_mask: None,
                proven_all_match_rows: None,
                expected_persistent_rows,
            });
        }
        let possible_count = mask.possible_count();
        let proven_count = mask.proven_count();
        if possible_count < row_count {
            let e_start = eligible_mask_words.len();
            eligible_mask_words.extend_from_slice(&mask.possible[..words]);
            let proven_mask = if proven_count > 0 {
                let p_start = proven_mask_words.len();
                proven_mask_words.extend_from_slice(&mask.proven[..words]);
                Some(p_start..(p_start + words))
            } else {
                None
            };
            return Ok(ResolvedTargetFilterMask {
                eligible_mask: Some(e_start..(e_start + words)),
                eligible_mask_rows: row_count,
                eligible_mask_ones: possible_count,
                eligible_mask_all_proven: false,
                proven_mask,
                proven_all_match_rows: None,
                expected_persistent_rows,
            });
        }
        if proven_count > 0 {
            let p_start = proven_mask_words.len();
            proven_mask_words.extend_from_slice(&mask.proven[..words]);
            return Ok(ResolvedTargetFilterMask {
                eligible_mask: None,
                eligible_mask_rows: row_count,
                eligible_mask_ones: 0,
                eligible_mask_all_proven: false,
                proven_mask: Some(p_start..(p_start + words)),
                proven_all_match_rows: None,
                expected_persistent_rows,
            });
        }
    }

    if let Some((range, rows, ones)) = try_build_target_filter_mask(
        cache,
        checkpoint_key,
        cluster,
        page_idx,
        Some(filter),
        use_prescore_masks,
        eligible_mask_words,
        mask_scratch,
    )? {
        if expected_persistent_rows.is_none_or(|exp| exp == rows) {
            return Ok(ResolvedTargetFilterMask {
                eligible_mask: Some(range),
                eligible_mask_rows: rows,
                eligible_mask_ones: ones,
                eligible_mask_all_proven: true,
                proven_mask: None,
                proven_all_match_rows: None,
                expected_persistent_rows,
            });
        }
        eligible_mask_words.truncate(range.start);
    }

    Ok(ResolvedTargetFilterMask {
        expected_persistent_rows,
        ..ResolvedTargetFilterMask::default()
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CompactFrameScore {
    eligible: bool,
    scored_rows: u64,
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn score_compact_frame(
    ctx: &CompactScoreContext<'_>,
    target: &SelectedClusterTarget,
    frame: &super::ports::CandidateFrame<'_>,
    scorer: &mut s3v_index::compact_candidates::PreparedClusterScorer<'_, 4>,
    cutoff: &mut f64,
    candidates_in: &mut compact_workspace::CompactCandidates,
    candidates_truncated: &mut bool,
    masked_skipped_unchanged: &mut usize,
    eligible_mask_words: &[u64],
    proven_mask_words: &[u64],
    track_scored: bool,
) -> Result<CompactFrameScore> {
    if target.page_count > usize::from(u16::MAX) + 1 {
        return Err(Error::Corrupt(
            "compact candidate page count exceeds ordinal range".into(),
        ));
    }
    let target_cluster = CompactCandidate::from_cluster(target.local.then_some(target.index))?;
    let was_full_before = candidates_in.values.len() >= ctx.limit;
    let prev_len = candidates_in.values.len();
    let mut visited_overflow = false;
    let actual_frame_len = if target.expected_persistent_rows.is_some()
        || target.eligible_mask.is_some()
        || target.proven_mask.is_some()
        || target.proven_all_match_rows.is_some()
    {
        Some(frame.frame_len(ctx.vector.len())?)
    } else {
        None
    };
    if let Some(expected_rows) = target.expected_persistent_rows
        && actual_frame_len != Some(expected_rows)
    {
        return Err(Error::Corrupt(
            "posting filter index row count disagrees with posting page".into(),
        ));
    }
    let mask_info = match target.eligible_mask.as_ref() {
        Some(range) => {
            if actual_frame_len != Some(target.eligible_mask_rows) {
                None
            } else {
                Some((
                    &eligible_mask_words[range.clone()],
                    target.eligible_mask_ones,
                ))
            }
        }
        None => None,
    };
    let eligible_mask = mask_info.map(|(words, _)| words);
    let proven_by_full_cluster = match target.proven_all_match_rows {
        Some(expected_rows) => actual_frame_len == Some(expected_rows),
        None => false,
    };
    let all_admitted_proven = !ctx.has_filter
        || proven_by_full_cluster
        || (eligible_mask.is_some() && target.eligible_mask_all_proven);
    let proven_mask = if all_admitted_proven {
        None
    } else {
        target.proven_mask.as_ref().and_then(|range| {
            (actual_frame_len == Some(target.eligible_mask_rows))
                .then_some(&proven_mask_words[range.clone()])
        })
    };
    let (eligible, scored_rows) = frame.score_threshold_with_cluster_scorer_masked(
        scorer,
        target.center.as_deref(),
        ctx.metric,
        ctx.vector,
        target.page_count,
        ctx.cursor,
        cutoff,
        ctx.has_changed,
        |key| ctx.changed.contains(key) || ctx.ownership.is_some_and(|owner| !owner.owns_key(key)),
        eligible_mask,
        |row_in_page, ordinal, sequence, key, distance, cutoff_ref| {
            let decoded_row = target
                .page_row_offset
                .and_then(|base| base.checked_add(row_in_page));
            let row_proven = all_admitted_proven
                || proven_mask.is_some_and(|words| bit_is_set(words, row_in_page as usize));
            let compact_ordinal = ordinal as u16;
            if candidates_in.values.len() < ctx.limit {
                candidates_in.values.push_or_replace(
                    ctx.limit,
                    CompactCandidate {
                        distance,
                        key: CandidateKey::from_str(key),
                        cluster_row: CompactCandidate::pack_cluster_row(decoded_row, row_proven),
                        ordinal: compact_ordinal,
                        cluster: target_cluster,
                        sequence,
                    },
                );
                if candidates_in.values.len() == ctx.limit {
                    *cutoff_ref = candidates_in
                        .values
                        .peek_distance()
                        .expect("non-empty heap");
                }
                return;
            }
            visited_overflow = true;
            let Some(worst) = candidates_in.values.peek() else {
                return;
            };
            if !candidate_beats_worst(worst, distance, key) {
                return;
            }
            candidates_in.values.replace_worst_fields(
                distance,
                key,
                decoded_row,
                row_proven,
                compact_ordinal,
                target_cluster,
                sequence,
            );
            *cutoff_ref = candidates_in
                .values
                .peek_distance()
                .expect("non-empty heap");
        },
    )?;
    if let Some((mask, ones)) = mask_info {
        PRESCORE_FILTER_MASKS_APPLIED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let accounted = candidates_in
            .values
            .len()
            .saturating_add(*masked_skipped_unchanged)
            .saturating_add(ctx.overlay_eligible);
        if accounted < ctx.top_k {
            let needed = ctx.top_k - accounted;
            let skipped = if !ctx.has_changed {
                target.eligible_mask_rows.saturating_sub(ones).min(needed)
            } else {
                frame.count_unmasked_unchanged_up_to(ctx.vector.len(), mask, needed, |key| {
                    ctx.changed.contains(key)
                })?
            };
            *masked_skipped_unchanged = masked_skipped_unchanged.saturating_add(skipped);
        }
    }
    let mask_count = mask_info.map(|(_, ones)| ones);
    let frame_candidate_count = mask_count.or_else(|| frame.decoded_len());
    let any_masked_candidate = mask_count.is_none_or(|ones| ones > 0);
    if visited_overflow
        || (was_full_before && eligible && any_masked_candidate)
        || (prev_len < ctx.limit
            && candidates_in.values.len() == ctx.limit
            && frame_candidate_count.is_none_or(|n| n > ctx.limit - prev_len))
    {
        *candidates_truncated = true;
    }
    let scored_rows = if track_scored { scored_rows } else { 0 };
    Ok(CompactFrameScore {
        eligible,
        scored_rows,
    })
}

#[allow(clippy::too_many_arguments)]
fn prepare_compact_scoring_batch(
    scoring_scratch: &mut CompactWaveScratch,
    ready_batches: &mut Vec<(usize, TrackedArc<CachedCandidateBatch>)>,
    clusters: &[&s3v_index::centroid_blocks::Cluster],
    use_precomputed_dists: bool,
    coordinates: &[f64],
    can_omit_center_base: bool,
    cluster_rotations: &[Option<&Arc<[f32]>>],
    cluster_centers: &[&Arc<[f64]>],
    schema_dim: usize,
    checkpoint_page_count: usize,
    colocated_reranks: &mut BTreeMap<(usize, usize), bytes::Bytes>,
    cache: &SnapshotCache,
    checkpoint_key: &CheckpointKey,
    filter: Option<&s3v_filter::Filter>,
    persistent_page_masks: &mut HashMap<(usize, usize), ReservedPostingFilterMask>,
    use_prescore_masks: bool,
) -> Result<()> {
    scoring_scratch.targets.clear();
    scoring_scratch
        .targets
        .reserve(scoring_scratch.cluster_batch_pairs.len());
    scoring_scratch.scored_batches.clear();
    scoring_scratch.scored_batches.reserve(ready_batches.len());
    scoring_scratch.eligible_mask_words.clear();
    scoring_scratch.proven_mask_words.clear();
    for (batch_idx, batch) in ready_batches.drain(..) {
        let can_omit_center = can_omit_center_base && batch.0.supports_prepared_rabitq();
        let colocated_slice = batch.0.colocated_rerank_slice();
        let start = scoring_scratch.targets.len();
        for &(_, index, page_idx) in
            &scoring_scratch.cluster_batch_pairs[scoring_scratch.batch_ranges[batch_idx].clone()]
        {
            let (orig_idx, ranked_dist_sq) = scoring_scratch.ranked[index];
            let cluster = clusters[orig_idx];
            let dist_sq = if use_precomputed_dists
                && (!ranked_dist_sq.is_finite() || ranked_dist_sq <= 1e-4)
            {
                s3v_index::squared_distance(&cluster.center, coordinates)
            } else {
                ranked_dist_sq
            };
            let local = !cluster.rerank_pages.is_empty();
            let page_count = if local {
                cluster.rerank_pages.len()
            } else {
                checkpoint_page_count
            };
            let page_row_offset = if local {
                cluster
                    .posting_row_offsets
                    .get(page_idx)
                    .copied()
                    .or_else(|| (cluster.pages.len() == 1).then_some(0))
            } else {
                None
            };
            let persistent_mask = persistent_page_masks.remove(&(index, page_idx));
            let resolved_mask = resolve_target_filter_mask(
                cache,
                checkpoint_key,
                cluster,
                page_idx,
                filter,
                persistent_mask.as_ref().map(|entry| &entry.mask),
                use_prescore_masks,
                &mut scoring_scratch.eligible_mask_words,
                &mut scoring_scratch.proven_mask_words,
                &mut scoring_scratch.eligible_mask_scratch,
            )?;
            drop(persistent_mask);
            if let Some(ref slice) = colocated_slice
                && local
            {
                let rerank_ordinal = if cluster.rerank_pages.len() == 1 {
                    0
                } else {
                    page_idx
                };
                if rerank_ordinal < cluster.rerank_pages.len() {
                    colocated_reranks
                        .entry((index, rerank_ordinal))
                        .or_insert_with(|| slice.clone());
                }
            }
            let c_rot = cluster_rotations
                .get(orig_idx)
                .and_then(|rot| *rot)
                .map(Arc::clone);
            let center = if can_omit_center
                && c_rot.is_some()
                && dist_sq.is_finite()
                && cluster.center.len() == schema_dim
            {
                ClusterCenter::None
            } else if let Some(shared) = cluster_centers.get(orig_idx) {
                ClusterCenter::Shared(Arc::clone(*shared))
            } else {
                ClusterCenter::Owned(cluster.center.clone())
            };
            scoring_scratch.targets.push(SelectedClusterTarget {
                index,
                member: orig_idx,
                center,
                c_rot,
                q_rel_norm_sq: dist_sq,
                local,
                page_count,
                page_row_offset,
                eligible_mask: resolved_mask.eligible_mask,
                eligible_mask_rows: resolved_mask.eligible_mask_rows,
                eligible_mask_ones: resolved_mask.eligible_mask_ones,
                eligible_mask_all_proven: resolved_mask.eligible_mask_all_proven,
                proven_mask: resolved_mask.proven_mask,
                proven_all_match_rows: resolved_mask.proven_all_match_rows,
                expected_persistent_rows: resolved_mask.expected_persistent_rows,
            });
        }
        let end = scoring_scratch.targets.len();
        scoring_scratch.scored_batches.push(ScoredBatchItem {
            clusters: start..end,
            batch,
        });
    }
    Ok(())
}

type CompactScoringWorkerOutput = Result<(
    compact_workspace::CompactCandidates,
    CompactWaveScratch,
    bool,
    usize,
)>;

#[allow(clippy::too_many_arguments)]
fn spawn_compact_scoring_worker(
    permit: ReadCpuPermit,
    mut worker_scratch: CompactWaveScratch,
    mut candidates_in: compact_workspace::CompactCandidates,
    clear_wave_nonempty: bool,
    wave_len: usize,
    limit: usize,
    top_k: usize,
    overlay_eligible: usize,
    mut masked_skipped_unchanged: usize,
    encoding: s3v_index::Encoding,
    vector: Arc<[f32]>,
    metric: s3v_proto::Metric,
    prevalidated_query_norm: Option<Option<f64>>,
    q_rot: Option<Arc<[f64]>>,
    q_rot_f32: Option<Arc<[f32]>>,
    cursor: u64,
    has_filter: bool,
    overlay_ref: TrackedArc<replay_cache::ReplayOverlay>,
    ownership: Option<super::prepared_query::ShardKeyOwnership>,
    #[cfg(test)] workspace: SharedCompactWorkspaceBudget,
) -> (
    tokio::sync::oneshot::Receiver<CompactScoringWorkerOutput>,
    tokio::task::JoinHandle<()>,
) {
    let has_changed = !overlay_ref.changed.is_empty() || ownership.is_some();
    let explain = super::explain::capture();
    let (reply, receive) = tokio::sync::oneshot::channel();
    let worker = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let mut batch_truncated = false;
        let mut batch_scored = 0u64;
        let result = (|| {
            let CompactWaveScratch {
                scoring,
                cluster_scratch,
                wave_nonempty,
                targets,
                scored_batches,
                eligible_mask_words,
                proven_mask_words,
                cluster_scratch_untouched,
                ..
            } = &mut worker_scratch;
            if clear_wave_nonempty {
                wave_nonempty.clear();
                wave_nonempty.reserve(wave_len);
            }
            let mut cutoff = if candidates_in.values.len() == limit {
                candidates_in
                    .values
                    .peek_distance()
                    .expect("non-empty heap")
            } else {
                f64::INFINITY
            };
            let ctx = CompactScoreContext {
                vector: &vector,
                metric,
                prevalidated_query_norm,
                q_rot: q_rot.as_deref(),
                cursor,
                has_changed,
                changed: &overlay_ref.changed,
                ownership: ownership.as_ref(),
                has_filter,
                limit,
                top_k,
                overlay_eligible,
            };
            for item in scored_batches.iter() {
                let item_targets = &targets[item.clusters.clone()];
                if item_targets.is_empty() {
                    continue;
                }
                if item_targets.len() == 1 {
                    let target = &item_targets[0];
                    let Some(frame) = item.batch.0.frame_for_member(target.member)? else {
                        return Err(Error::Corrupt(
                            "candidate bundle missing selected centroid".into(),
                        ));
                    };
                    let tables = scoring.fill_tables(
                        encoding,
                        vector.len(),
                        q_rot_f32.as_deref(),
                        target.c_rot.as_deref(),
                    )?;
                    if tables.is_none() {
                        *cluster_scratch_untouched = false;
                    }
                    let mut scorer = cluster_scratch.prepare(
                        encoding,
                        vector.len(),
                        target.center.as_deref(),
                        ctx.metric,
                        ctx.vector,
                        ctx.prevalidated_query_norm,
                        ctx.q_rot,
                        None,
                        Some(target.q_rel_norm_sq),
                        tables,
                    )?;
                    let scored = score_compact_frame(
                        &ctx,
                        target,
                        &frame,
                        &mut scorer,
                        &mut cutoff,
                        &mut candidates_in,
                        &mut batch_truncated,
                        &mut masked_skipped_unchanged,
                        eligible_mask_words,
                        proven_mask_words,
                        explain.is_some(),
                    )?;
                    if scored.eligible {
                        wave_nonempty.push(target.index);
                    }
                    if explain.is_some() {
                        batch_scored = batch_scored.saturating_add(scored.scored_rows);
                    }
                    continue;
                }
                let frames = item.batch.0.frames(item_targets[0].member)?;
                for target in item_targets {
                    let tables = scoring.fill_tables(
                        encoding,
                        vector.len(),
                        q_rot_f32.as_deref(),
                        target.c_rot.as_deref(),
                    )?;
                    if tables.is_none() {
                        *cluster_scratch_untouched = false;
                    }
                    let mut scorer = cluster_scratch.prepare(
                        encoding,
                        vector.len(),
                        target.center.as_deref(),
                        ctx.metric,
                        ctx.vector,
                        ctx.prevalidated_query_norm,
                        ctx.q_rot,
                        None,
                        Some(target.q_rel_norm_sq),
                        tables,
                    )?;
                    let mut found = false;
                    for (_, frame) in frames.iter().filter(|(id, _)| *id == target.member) {
                        found = true;
                        let scored = score_compact_frame(
                            &ctx,
                            target,
                            frame,
                            &mut scorer,
                            &mut cutoff,
                            &mut candidates_in,
                            &mut batch_truncated,
                            &mut masked_skipped_unchanged,
                            eligible_mask_words,
                            proven_mask_words,
                            explain.is_some(),
                        )?;
                        if scored.eligible {
                            wave_nonempty.push(target.index);
                        }
                        if explain.is_some() {
                            batch_scored = batch_scored.saturating_add(scored.scored_rows);
                        }
                    }
                    if !found {
                        return Err(Error::Corrupt(
                            "candidate bundle missing selected centroid".into(),
                        ));
                    }
                }
            }
            Ok(())
        })();
        // Release batch Arcs and target vectors before returning reusable capacity.
        worker_scratch.scored_batches.clear();
        worker_scratch.targets.clear();
        #[cfg(test)]
        let result = workspace.complete_scoring_for_test(result, candidates_in.values.len());
        match result {
            Ok(()) => {
                if let Some(collector) = &explain {
                    collector.record_scored_rows(batch_scored);
                }
                if let Err(unsent) = reply.send(Ok((
                    candidates_in,
                    worker_scratch,
                    batch_truncated,
                    masked_skipped_unchanged,
                ))) && let Ok((candidates_in, worker_scratch, _, _)) = unsent
                {
                    drop(worker_scratch);
                    compact_workspace::release_candidates_for_worker(candidates_in);
                }
            }
            Err(error) => {
                drop(worker_scratch);
                compact_workspace::release_candidates_for_worker(candidates_in);
                let _ = reply.send(Err(error));
            }
        }
        #[cfg(test)]
        workspace.after_worker_for_test();
    });
    (receive, worker)
}

fn finalize_compact_wave_remaining(
    scratch: &mut CompactWaveScratch,
    wave_len: usize,
    next: usize,
    remaining: &mut usize,
) {
    scratch.nonempty.clear();
    scratch.nonempty.resize(wave_len, false);
    for &index in &scratch.wave_nonempty {
        scratch.nonempty[index - next] = true;
    }
    *remaining = remaining.saturating_sub(
        scratch
            .nonempty
            .iter()
            .filter(|&&eligible| eligible)
            .count(),
    );
    scratch.cluster_batch_pairs.clear();
    scratch.batch_ranges.clear();
    scratch.nonempty.clear();
}

#[allow(clippy::too_many_arguments)]
async fn load_or_fetch_candidate_batch(
    blobs: SnapshotReadRef<'_>,
    cache: &SnapshotCache,
    key: &CheckpointKey,
    checkpoint: &dyn ProtectedCheckpointView,
    encoding: s3v_index::Encoding,
    cache_candidates: bool,
    reference: ObjectRef,
    batch_idx: usize,
    cpu: Option<crate::snapshot::CandidateDecodeBudget>,
) -> Result<(usize, TrackedArc<CachedCandidateBatch>)> {
    if cache_candidates
        && let Some(cached) = cache.compact_candidates.get_ref(&CheckpointPageKeyRef {
            checkpoint: key,
            object: &reference,
        })
    {
        super::explain::record_compact_candidate_cache_hit();
        return Ok((batch_idx, cached));
    }
    let page_key = CheckpointPageKey {
        checkpoint: cache.intern_checkpoint_key(key),
        object: reference.clone(),
    };
    let cached = cache.observe_hydration_result_at(
        super::HydrationStage::CompactCandidate,
        cache
            .compact_candidate_loads
            .get_or_init(page_key.clone(), || {}, async {
                if cache_candidates && let Some(cached) = cache.compact_candidates.get(&page_key) {
                    super::explain::record_compact_candidate_cache_hit();
                    return Ok(cached);
                }
                let _hydration = cache
                    .cold_hydration
                    .acquire_leader(reference.bytes as usize)
                    .await?;
                let batch = {
                    let read_permit = cache
                        .centroid_reads
                        .acquire()
                        .await
                        .expect("cache owns semaphore");
                    checkpoint
                        .read_candidate_batch_with_cpu_and_read_permit(
                            blobs,
                            &reference,
                            encoding,
                            cpu,
                            Some(read_permit),
                        )
                        .await?
                };
                cache.metrics.observe_compact_page_read("candidate");
                let wrapped = CachedCandidateBatch(batch);
                if cache_candidates {
                    let encoded_bytes = usize::try_from(reference.bytes).unwrap_or(usize::MAX);
                    let charge = wrapped
                        .0
                        .resident_bytes_estimate()
                        .max(encoded_bytes)
                        .max(1024);
                    Ok(cache.compact_candidates.remember(page_key, wrapped, charge))
                } else {
                    Ok(TrackedArc::untracked(wrapped))
                }
            })
            .await,
    )?;
    Ok((batch_idx, cached))
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn search_compact_pages_timed(
    blobs: SnapshotReadRef<'_>,
    cache: &SnapshotCache,
    cpu: Arc<Semaphore>,
    workspace: &SharedCompactWorkspaceBudget,
    key: &CheckpointKey,
    checkpoint: &dyn ProtectedCheckpointView,
    encoding: s3v_index::Encoding,
    clusters: &[&s3v_index::centroid_blocks::Cluster],
    cluster_rotations: &[Option<&Arc<[f32]>>],
    cluster_centers: &[&Arc<[f64]>],
    cluster_distances: &[f64],
    cluster_posting_filters: &[Option<ClusterPostingFilter>],
    request: crate::CentroidQuery<'_>,
    rerank: Option<usize>,
    overlay: impl Into<TrackedArc<replay_cache::ReplayOverlay>>,
    timing: Option<&mut MaterializationTiming>,
) -> Result<(Vec<crate::SearchHit>, Arc<Records>)> {
    let (hits, records, _, _) = search_compact_pages_timed_with_truncation(
        blobs,
        cache,
        cpu,
        workspace,
        key,
        checkpoint,
        encoding,
        clusters,
        cluster_rotations,
        cluster_centers,
        cluster_distances,
        cluster_posting_filters,
        request,
        rerank,
        overlay,
        timing,
    )
    .await?;
    Ok((hits, records))
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn search_compact_pages_deferred(
    blobs: SnapshotReadRef<'_>,
    cache: &SnapshotCache,
    cpu: Arc<Semaphore>,
    workspace: &SharedCompactWorkspaceBudget,
    key: &CheckpointKey,
    checkpoint: &dyn ProtectedCheckpointView,
    encoding: s3v_index::Encoding,
    clusters: &[&s3v_index::centroid_blocks::Cluster],
    cluster_rotations: &[Option<&Arc<[f32]>>],
    cluster_centers: &[&Arc<[f64]>],
    cluster_distances: &[f64],
    cluster_posting_filters: &[Option<ClusterPostingFilter>],
    request: crate::CentroidQuery<'_>,
    rerank: Option<usize>,
    overlay: impl Into<TrackedArc<replay_cache::ReplayOverlay>>,
    timing: Option<&mut MaterializationTiming>,
) -> Result<SearchOutput> {
    let outcome = search_compact_pages_deferred_with_truncation(
        blobs,
        cache,
        cpu,
        workspace,
        key,
        checkpoint,
        encoding,
        clusters,
        cluster_rotations,
        cluster_centers,
        cluster_distances,
        cluster_posting_filters,
        request,
        rerank,
        overlay,
        timing,
    )
    .await?;
    Ok(outcome.output)
}

pub(super) struct CompactDeferredSearchOutcome {
    pub(super) output: SearchOutput,
    pub(super) truncated: bool,
    pub(super) globally_pruned: bool,
    pub(super) proven_before_prune: usize,
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn search_compact_pages_deferred_with_truncation(
    blobs: SnapshotReadRef<'_>,
    cache: &SnapshotCache,
    cpu: Arc<Semaphore>,
    workspace: &SharedCompactWorkspaceBudget,
    key: &CheckpointKey,
    checkpoint: &dyn ProtectedCheckpointView,
    encoding: s3v_index::Encoding,
    clusters: &[&s3v_index::centroid_blocks::Cluster],
    cluster_rotations: &[Option<&Arc<[f32]>>],
    cluster_centers: &[&Arc<[f64]>],
    cluster_distances: &[f64],
    cluster_posting_filters: &[Option<ClusterPostingFilter>],
    request: crate::CentroidQuery<'_>,
    rerank: Option<usize>,
    overlay: impl Into<TrackedArc<replay_cache::ReplayOverlay>>,
    timing: Option<&mut MaterializationTiming>,
) -> Result<CompactDeferredSearchOutcome> {
    let mode = if super::prepared_query::skip_matched_records() {
        RerankCollectionMode::HitsOnly
    } else {
        RerankCollectionMode::Deferred
    };
    search_compact_pages_core(
        blobs,
        cache,
        cpu,
        workspace,
        key,
        checkpoint,
        encoding,
        clusters,
        cluster_rotations,
        cluster_centers,
        cluster_distances,
        cluster_posting_filters,
        request,
        rerank,
        overlay,
        timing,
        mode,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn search_compact_pages_timed_with_truncation(
    blobs: SnapshotReadRef<'_>,
    cache: &SnapshotCache,
    cpu: Arc<Semaphore>,
    workspace: &SharedCompactWorkspaceBudget,
    key: &CheckpointKey,
    checkpoint: &dyn ProtectedCheckpointView,
    encoding: s3v_index::Encoding,
    clusters: &[&s3v_index::centroid_blocks::Cluster],
    cluster_rotations: &[Option<&Arc<[f32]>>],
    cluster_centers: &[&Arc<[f64]>],
    cluster_distances: &[f64],
    cluster_posting_filters: &[Option<ClusterPostingFilter>],
    request: crate::CentroidQuery<'_>,
    rerank: Option<usize>,
    overlay: impl Into<TrackedArc<replay_cache::ReplayOverlay>>,
    timing: Option<&mut MaterializationTiming>,
) -> Result<(Vec<crate::SearchHit>, Arc<Records>, bool, bool)> {
    let mode = if super::prepared_query::skip_matched_records() {
        RerankCollectionMode::HitsOnly
    } else {
        RerankCollectionMode::Materialized
    };
    let CompactDeferredSearchOutcome {
        output,
        truncated,
        globally_pruned,
        ..
    } = search_compact_pages_core(
        blobs,
        cache,
        cpu,
        workspace,
        key,
        checkpoint,
        encoding,
        clusters,
        cluster_rotations,
        cluster_centers,
        cluster_distances,
        cluster_posting_filters,
        request,
        rerank,
        overlay,
        timing,
        mode,
    )
    .await?;
    let (hits, records) = match output {
        SearchOutput::HitsOnly(hits) => (hits, Arc::clone(&EMPTY_RECORDS)),
        SearchOutput::Materialized { hits, records } => (hits, records),
        SearchOutput::Deferred(winners) => {
            let records = materialize_reranked_hits(
                &winners,
                Some(checkpoint),
                Some(blobs),
                &key.schema,
                key.manifest.indexed_through,
                workspace,
            )
            .await?;
            let hits = winners.into_iter().map(RerankedHit::into_hit).collect();
            (hits, records)
        }
    };
    Ok((hits, records, truncated, globally_pruned))
}

#[allow(clippy::too_many_arguments)]
async fn search_compact_pages_core(
    blobs: SnapshotReadRef<'_>,
    cache: &SnapshotCache,
    cpu: Arc<Semaphore>,
    workspace: &SharedCompactWorkspaceBudget,
    key: &CheckpointKey,
    checkpoint: &dyn ProtectedCheckpointView,
    encoding: s3v_index::Encoding,
    clusters: &[&s3v_index::centroid_blocks::Cluster],
    cluster_rotations: &[Option<&Arc<[f32]>>],
    cluster_centers: &[&Arc<[f64]>],
    cluster_distances: &[f64],
    cluster_posting_filters: &[Option<ClusterPostingFilter>],
    request: crate::CentroidQuery<'_>,
    rerank: Option<usize>,
    overlay: impl Into<TrackedArc<replay_cache::ReplayOverlay>>,
    mut timing: Option<&mut MaterializationTiming>,
    mode: RerankCollectionMode,
) -> Result<CompactDeferredSearchOutcome> {
    use s3v_index::{coordinates, squared_distance};
    let overlay = overlay.into();
    let ownership = super::prepared_query::current_shard_key_ownership();

    let overlay_eligible = overlay
        .records
        .iter()
        .filter(|(doc_key, record)| {
            ownership.as_ref().is_none_or(|o| o.owns_key(doc_key))
                && request
                    .filter
                    .is_none_or(|f| s3v_filter::matches(f, &record.document.metadata))
        })
        .count();
    let prepared = active_prepared_query(key.schema.metric, key.schema.dimension, request.vector);
    let vector: Arc<[f32]> = prepared.as_deref().map_or_else(
        || Arc::from(request.vector),
        PreparedVectorQuery::vector_arc,
    );
    let owned_coordinates;
    let coordinates: &[f64] = match prepared.as_deref() {
        Some(prepared) => prepared.coordinates(),
        None => {
            owned_coordinates = coordinates(key.schema.metric, &vector);
            &owned_coordinates
        }
    };
    let q_rot: Option<Arc<[f64]>> = if matches!(
        encoding,
        s3v_index::Encoding::RaBitQ
            | s3v_index::Encoding::ExRaBitQ2
            | s3v_index::Encoding::ExRaBitQ4
    ) {
        match prepared.as_deref() {
            Some(prepared) => prepared.rotated_query_arc(),
            None => s3v_index::rabitq::rotate(key.schema.dimension, coordinates)
                .ok()
                .map(Arc::from),
        }
    } else {
        None
    };
    let q_rot_f32: Option<Arc<[f32]>> = if matches!(
        encoding,
        s3v_index::Encoding::RaBitQ
            | s3v_index::Encoding::ExRaBitQ2
            | s3v_index::Encoding::ExRaBitQ4
    ) {
        match prepared.as_deref() {
            Some(prepared) => prepared.rotated_query_f32_arc(),
            None => q_rot
                .as_deref()
                .and_then(super::ports::narrow_f64_to_f32_arc),
        }
    } else {
        None
    };
    let use_precomputed_dists = cluster_distances.len() == clusters.len();
    let skip_matched = super::prepared_query::skip_matched_records();
    let max_candidates = compact_workspace::max_selected_candidates_for_budget_with_payload(
        workspace,
        key.schema.dimension,
        !skip_matched,
        !skip_matched,
    );
    let limit = rerank
        .unwrap_or_else(|| {
            match encoding {
                s3v_index::Encoding::Int8 => 32,
                s3v_index::Encoding::OneBit => 512,
                s3v_index::Encoding::RaBitQ => 128,
                s3v_index::Encoding::ExRaBitQ2 => 32,
                s3v_index::Encoding::ExRaBitQ4 => 16,
            }
            .min(max_candidates)
        })
        .max(request.top_k);
    let mut candidates = workspace.candidates(limit)?;
    let mut colocated_reranks: BTreeMap<(usize, usize), bytes::Bytes> = BTreeMap::new();
    let mut bundle_wait = cache.posting_cpu_wait_budget;
    let mut scoring_scratch_guard = PooledCompactWaveScratch {
        cache,
        scratch: Some(cache.checkout_compact_wave_scratch(
            encoding,
            matches!(
                encoding,
                s3v_index::Encoding::RaBitQ
                    | s3v_index::Encoding::ExRaBitQ2
                    | s3v_index::Encoding::ExRaBitQ4
            ) && q_rot_f32.is_some(),
            vector.len(),
        )),
    };
    let use_derived_columns = derived_filter_columns_enabled();
    let use_prescore_masks = use_derived_columns && prescore_filter_masks_enabled();
    let all_clusters_proven = request.filter.is_none_or(|f| {
        !clusters.is_empty()
            && clusters.iter().enumerate().all(|(idx, c)| {
                !c.pages.is_empty()
                    && ((0..c.pages.len())
                        .all(|p| verified_proven_cluster_page_rows(c, p, f).is_some())
                        || cluster_posting_filters
                            .get(idx)
                            .and_then(Option::as_ref)
                            .is_some_and(|pf| {
                                pf.index
                                    .evaluate_cluster_cardinality(pf.cluster_idx, f)
                                    .is_ok_and(|card| card.total_rows > 0 && card.is_all_proven())
                            }))
            })
    });
    let partial_probes = all_clusters_proven.then_some(request.probes);
    let (total_ranked, mut sorted_prefix) = {
        let ranked = &mut scoring_scratch_guard
            .scratch
            .as_mut()
            .expect("compact scratch present")
            .ranked;
        ranked.clear();
        ranked.reserve(clusters.len());
        if use_precomputed_dists {
            ranked.extend(cluster_distances.iter().copied().enumerate());
        } else {
            ranked.extend(
                clusters
                    .iter()
                    .copied()
                    .enumerate()
                    .map(|(orig_idx, cluster)| {
                        let dist_sq = squared_distance(&cluster.center, coordinates);
                        (orig_idx, dist_sq)
                    }),
            );
        }
        let sorted_prefix = prepare_ranked_clusters(ranked, partial_probes);
        (ranked.len(), sorted_prefix)
    };
    let mut candidates_truncated = false;
    let mut masked_skipped_unchanged: usize = 0;
    let mut remaining = request.probes.min(total_ranked);
    let mut next = 0;
    let mut refs: Vec<&ObjectRef> = Vec::new();
    let mut positions: HashMap<&ObjectRef, usize> = HashMap::new();
    while next < total_ranked
        && (remaining > 0
            || candidates
                .values
                .len()
                .saturating_add(masked_skipped_unchanged)
                .saturating_add(overlay_eligible)
                < request.top_k)
    {
        let end = (next + remaining.max(1)).min(total_ranked);
        let cursor = key.manifest.indexed_through;
        let wave_len = end - next;
        let cache_candidates = cache.cache_packed_pages && cache.compact_candidates.budget > 0;
        let mut persistent_page_masks: HashMap<(usize, usize), ReservedPostingFilterMask> =
            HashMap::new();
        let has_misses = {
            let scratch = scoring_scratch_guard
                .scratch
                .as_mut()
                .expect("compact scratch present");
            if end > sorted_prefix {
                sorted_prefix = extend_ranked_clusters(&mut scratch.ranked, sorted_prefix, end);
            }
            refs.clear();
            scratch.cluster_batch_pairs.clear();
            if wave_len > 32 {
                positions.clear();
                positions.reserve(wave_len);
            }
            for (index, &(orig_idx, _)) in scratch.ranked.iter().enumerate().take(end).skip(next) {
                let cluster = clusters[orig_idx];
                let persistent = request.filter.and_then(|_| {
                    cluster_posting_filters
                        .get(orig_idx)
                        .and_then(Option::as_ref)
                });
                if let Some(pf) = persistent {
                    validate_cluster_posting_filter(cluster, &pf.index, pf.cluster_idx)?;
                }
                for (page_idx, reference) in cluster.pages.iter().enumerate() {
                    if let (Some(filter), Some(pf)) = (request.filter, persistent) {
                        let range = pf
                            .index
                            .cluster_page_row_range(pf.cluster_idx, page_idx)
                            .ok_or_else(|| {
                                Error::Corrupt(format!(
                                    "corrupt posting filter index: posting filter cluster {} page {} out of bounds",
                                    pf.cluster_idx, page_idx
                                ))
                            })?;
                        let page_rows = range.end.checked_sub(range.start).ok_or_else(|| {
                            Error::Corrupt(
                                "corrupt posting filter index: inverted page row range".into(),
                            )
                        })?;
                        let reservation =
                            workspace.try_reserve(persistent_page_mask_charge(page_rows)?)?;
                        let mask = pf
                            .index
                            .evaluate_cluster_page_mask(pf.cluster_idx, page_idx, filter)
                            .map_err(|err| {
                                Error::Corrupt(format!("corrupt posting filter index: {err}"))
                            })?;
                        if mask.is_all_rejected() {
                            drop(mask);
                            drop(reservation);
                            PRESCORE_FILTER_MASKS_APPLIED
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            continue;
                        }
                        persistent_page_masks.insert(
                            (index, page_idx),
                            ReservedPostingFilterMask {
                                mask,
                                _reservation: reservation,
                            },
                        );
                    }
                    let batch_idx = if wave_len <= 32 {
                        if let Some(pos) = refs.iter().position(|&existing| existing == reference) {
                            pos
                        } else {
                            let pos = refs.len();
                            refs.push(reference);
                            pos
                        }
                    } else {
                        *positions.entry(reference).or_insert_with(|| {
                            let pos = refs.len();
                            refs.push(reference);
                            pos
                        })
                    };
                    scratch
                        .cluster_batch_pairs
                        .push((batch_idx, index, page_idx));
                }
            }
            scratch.cluster_batch_pairs.sort_unstable_by_key(
                |&(batch_idx, ranked_idx, page_idx)| (batch_idx, ranked_idx, page_idx),
            );
            scratch.batch_ranges.clear();
            scratch.batch_ranges.resize(refs.len(), 0..0);
            let mut pair_cursor = 0;
            while pair_cursor < scratch.cluster_batch_pairs.len() {
                let batch_idx = scratch.cluster_batch_pairs[pair_cursor].0;
                let start = pair_cursor;
                pair_cursor += 1;
                while pair_cursor < scratch.cluster_batch_pairs.len()
                    && scratch.cluster_batch_pairs[pair_cursor].0 == batch_idx
                {
                    pair_cursor += 1;
                }
                scratch.batch_ranges[batch_idx] = start..pair_cursor;
            }
            scratch.batch_items.clear();
            scratch.batch_items.reserve(refs.len());
            scratch.misses.clear();
            for (batch_idx, &reference) in refs.iter().enumerate() {
                if cache_candidates {
                    let page_key = CheckpointPageKeyRef {
                        checkpoint: key,
                        object: reference,
                    };
                    if let Some(cached) = cache.compact_candidates.get_ref(&page_key) {
                        super::explain::record_compact_candidate_cache_hit();
                        scratch.batch_items.push((batch_idx, cached));
                        continue;
                    }
                }
                scratch.misses.push((reference.clone(), batch_idx));
            }
            !scratch.misses.is_empty()
        };

        let cpu_wait = if cache.centroid_scoring_cpu_wait.is_zero() {
            MATERIALIZED_READ_CPU_WAIT
                .try_with(|wait| *wait)
                .unwrap_or_default()
        } else {
            cache.centroid_scoring_cpu_wait
        };
        let prevalidated_query_norm = prepared
            .as_deref()
            .filter(|p| p.is_valid_query())
            .map(|p| p.query_norm());
        let checkpoint_page_count = checkpoint.page_count();
        let can_omit_center_base = q_rot_f32.is_some();

        let should_pipeline = {
            let scratch = scoring_scratch_guard
                .scratch
                .as_ref()
                .expect("compact scratch present");
            has_misses
                && (!scratch.batch_items.is_empty()
                    || scratch.misses.len() > COMPACT_PIPELINE_MIN_BATCH)
        };
        let fetch_window =
            adaptive_fetch_window(cache.centroid_read_window, cache.cold_hydration_pressure());
        let decode_gate_limit = crate::snapshot::lookup_cpu_fairness(&cache.candidate_decode)
            .map(|f| f.per_tenant_uncontended_cap())
            .unwrap_or(cache.candidate_decode_limit)
            .min(cache.candidate_decode_limit)
            .max(1);
        let decode_budget = crate::snapshot::CandidateDecodeBudget {
            shared: Arc::clone(&cache.candidate_decode),
            wait: cpu_wait,
            query_gate: cpu_wait
                .is_zero()
                .then(|| Arc::new(Semaphore::new(decode_gate_limit))),
        };

        if !should_pipeline {
            let mut ready_batches = {
                let scratch = scoring_scratch_guard
                    .scratch
                    .as_mut()
                    .expect("compact scratch present");
                std::mem::take(&mut scratch.batch_items)
            };
            if has_misses {
                let fetch =
                    PhaseTimer::start(timing.as_deref_mut().map(|t| &mut t.checkpoint_load));
                let misses_owned: Vec<(ObjectRef, usize)> = {
                    let scratch = scoring_scratch_guard
                        .scratch
                        .as_mut()
                        .expect("compact scratch present");
                    scratch.misses.drain(..).collect()
                };
                let fetched = futures::stream::iter(misses_owned)
                    .map({
                        let decode_budget = decode_budget.clone();
                        move |(reference, batch_idx)| {
                            load_or_fetch_candidate_batch(
                                blobs,
                                cache,
                                key,
                                checkpoint,
                                encoding,
                                cache_candidates,
                                reference,
                                batch_idx,
                                Some(decode_budget.clone()),
                            )
                        }
                    })
                    .buffer_unordered(fetch_window);
                let items: Vec<(usize, TrackedArc<CachedCandidateBatch>)> =
                    fetched.try_collect().await?;
                drop(fetch);
                ready_batches.extend(items);
            }
            if !ready_batches.is_empty() {
                let permit = bounded_read_cpu_permit_with_observer(
                    cpu.clone(),
                    timing.as_deref_mut(),
                    "bundle_scoring",
                    cpu_wait,
                    bundle_wait.as_mut(),
                    Some(cache.metrics.as_ref()),
                )
                .await?;
                let _score = PhaseTimer::start(timing.as_deref_mut().map(|t| &mut t.scoring));
                let worker_scratch = {
                    let scoring_scratch = scoring_scratch_guard
                        .scratch
                        .as_mut()
                        .expect("compact scratch present before worker dispatch");
                    prepare_compact_scoring_batch(
                        scoring_scratch,
                        &mut ready_batches,
                        clusters,
                        use_precomputed_dists,
                        coordinates,
                        can_omit_center_base,
                        cluster_rotations,
                        cluster_centers,
                        key.schema.dimension,
                        checkpoint_page_count,
                        &mut colocated_reranks,
                        cache,
                        key,
                        request.filter,
                        &mut persistent_page_masks,
                        use_prescore_masks,
                    )?;
                    if !has_misses
                        && scoring_scratch.batch_items.capacity() < ready_batches.capacity()
                    {
                        scoring_scratch.batch_items = ready_batches;
                    }
                    scoring_scratch_guard
                        .scratch
                        .take()
                        .expect("compact scratch present before spawn_blocking")
                };
                let (receive, worker) = spawn_compact_scoring_worker(
                    permit,
                    worker_scratch,
                    candidates,
                    true,
                    wave_len,
                    limit,
                    request.top_k,
                    overlay_eligible,
                    masked_skipped_unchanged,
                    encoding,
                    vector.clone(),
                    key.schema.metric,
                    prevalidated_query_norm,
                    q_rot.clone(),
                    q_rot_f32.clone(),
                    cursor,
                    request.filter.is_some(),
                    overlay.clone(),
                    ownership.clone(),
                    #[cfg(test)]
                    workspace.clone(),
                );
                let worker_result = receive
                    .await
                    .map_err(|_| Error::Dependency("compact candidate scoring failed".into()));
                let _ = worker.await;
                let (updated, mut updated_scratch, truncated, updated_masked_skipped) =
                    worker_result??;
                candidates = updated;
                candidates_truncated |= truncated;
                masked_skipped_unchanged = updated_masked_skipped;
                finalize_compact_wave_remaining(
                    &mut updated_scratch,
                    wave_len,
                    next,
                    &mut remaining,
                );
                scoring_scratch_guard.scratch = Some(updated_scratch);
            }
        } else {
            let microbatch_cap = (fetch_window / 2).clamp(COMPACT_PIPELINE_MIN_BATCH, 8);
            let (mut ready_batches, misses_owned) = {
                let scratch = scoring_scratch_guard
                    .scratch
                    .as_mut()
                    .expect("compact scratch present");
                let hits = std::mem::take(&mut scratch.batch_items);
                let misses: Vec<(ObjectRef, usize)> = scratch.misses.drain(..).collect();
                (hits, misses)
            };
            let next_ready_cap = fetch_window.min(misses_owned.len());
            let mut fetched = futures::stream::iter(misses_owned)
                .map({
                    let decode_budget = decode_budget.clone();
                    move |(reference, batch_idx)| {
                        load_or_fetch_candidate_batch(
                            blobs,
                            cache,
                            key,
                            checkpoint,
                            encoding,
                            cache_candidates,
                            reference,
                            batch_idx,
                            Some(decode_budget.clone()),
                        )
                    }
                })
                .buffer_unordered(fetch_window);
            let mut next_ready: Vec<(usize, TrackedArc<CachedCandidateBatch>)> =
                Vec::with_capacity(next_ready_cap);
            let mut fetched_done = false;
            let mut is_first_microbatch = true;
            let mut scored_any_microbatch = false;

            while !ready_batches.is_empty() || !fetched_done {
                if ready_batches.is_empty() {
                    let fetch =
                        PhaseTimer::start(timing.as_deref_mut().map(|t| &mut t.checkpoint_load));
                    let min_batch = if is_first_microbatch {
                        1
                    } else {
                        COMPACT_PIPELINE_MIN_BATCH
                    };
                    while ready_batches.len() < min_batch {
                        match fetched.try_next().await {
                            Ok(Some(item)) => ready_batches.push(item),
                            Ok(None) => {
                                fetched_done = true;
                                break;
                            }
                            Err(err) => return Err(err),
                        }
                    }
                    if !fetched_done {
                        while ready_batches.len() < microbatch_cap {
                            match fetched.try_next().now_or_never() {
                                Some(Ok(Some(item))) => ready_batches.push(item),
                                Some(Ok(None)) => {
                                    fetched_done = true;
                                    break;
                                }
                                Some(Err(err)) => return Err(err),
                                None => break,
                            }
                        }
                    }
                    drop(fetch);
                }
                if ready_batches.is_empty() {
                    break;
                }
                scored_any_microbatch = true;
                let permit = bounded_read_cpu_permit_with_observer(
                    cpu.clone(),
                    timing.as_deref_mut(),
                    "bundle_scoring",
                    cpu_wait,
                    bundle_wait.as_mut(),
                    Some(cache.metrics.as_ref()),
                )
                .await?;
                let _score = PhaseTimer::start(timing.as_deref_mut().map(|t| &mut t.scoring));
                let worker_scratch = {
                    let scoring_scratch = scoring_scratch_guard
                        .scratch
                        .as_mut()
                        .expect("compact scratch present before worker dispatch");
                    prepare_compact_scoring_batch(
                        scoring_scratch,
                        &mut ready_batches,
                        clusters,
                        use_precomputed_dists,
                        coordinates,
                        can_omit_center_base,
                        cluster_rotations,
                        cluster_centers,
                        key.schema.dimension,
                        checkpoint_page_count,
                        &mut colocated_reranks,
                        cache,
                        key,
                        request.filter,
                        &mut persistent_page_masks,
                        use_prescore_masks,
                    )?;
                    scoring_scratch_guard
                        .scratch
                        .take()
                        .expect("compact scratch present before spawn_blocking")
                };
                let (mut receive, worker) = spawn_compact_scoring_worker(
                    permit,
                    worker_scratch,
                    candidates,
                    is_first_microbatch,
                    wave_len,
                    limit,
                    request.top_k,
                    overlay_eligible,
                    masked_skipped_unchanged,
                    encoding,
                    vector.clone(),
                    key.schema.metric,
                    prevalidated_query_norm,
                    q_rot.clone(),
                    q_rot_f32.clone(),
                    cursor,
                    request.filter.is_some(),
                    overlay.clone(),
                    ownership.clone(),
                    #[cfg(test)]
                    workspace.clone(),
                );
                is_first_microbatch = false;

                let mut fetch_err: Option<Error> = None;
                let worker_result = loop {
                    if fetched_done || fetch_err.is_some() || next_ready.len() >= fetch_window {
                        break receive.await;
                    }
                    tokio::select! {
                        biased;
                        res = &mut receive => break res,
                        item = fetched.try_next() => match item {
                            Ok(Some(batch)) => next_ready.push(batch),
                            Ok(None) => fetched_done = true,
                            Err(err) => fetch_err = Some(err),
                        }
                    }
                };
                let _ = worker.await;
                let (updated, updated_scratch, truncated, updated_masked_skipped) = match (
                    worker_result
                        .map_err(|_| Error::Dependency("compact candidate scoring failed".into())),
                    fetch_err,
                ) {
                    (Ok(Ok(parts)), None) => parts,
                    (Ok(Ok((updated, updated_scratch, _, _))), Some(err)) => {
                        candidates = updated;
                        scoring_scratch_guard.scratch = Some(updated_scratch);
                        drop(candidates);
                        return Err(err);
                    }
                    (Ok(Err(worker_err)), _) => return Err(worker_err),
                    (Err(_), Some(err)) => return Err(err),
                    (Err(recv_err), None) => return Err(recv_err),
                };
                candidates = updated;
                candidates_truncated |= truncated;
                masked_skipped_unchanged = updated_masked_skipped;
                scoring_scratch_guard.scratch = Some(updated_scratch);
                std::mem::swap(&mut ready_batches, &mut next_ready);
                next_ready.clear();
            }
            if scored_any_microbatch {
                let scratch = scoring_scratch_guard
                    .scratch
                    .as_mut()
                    .expect("compact scratch present after pipelined wave");
                finalize_compact_wave_remaining(scratch, wave_len, next, &mut remaining);
            }
        }
        next = end;
    }

    let (candidate_heap, candidate_reservation) = candidates.into_parts();
    let mut candidate_vec = candidate_heap.into_vec();
    let mut proven_before_prune = 0usize;
    let mut globally_pruned = false;
    if let Ok((coordinator, slot)) =
        GLOBAL_RERANK_SLOT.try_with(|pair| (Arc::clone(&pair.0), pair.1))
    {
        let mut scores = Vec::with_capacity(candidate_vec.len());
        for (idx, candidate) in candidate_vec.iter().enumerate() {
            let proven_match = candidate.proven_filter_match();
            if proven_match {
                proven_before_prune += 1;
            }
            scores.push(GlobalRerankCandidate {
                distance: candidate.distance,
                sequence: candidate.sequence,
                local_idx: idx,
                proven_match,
            });
        }
        let selection = coordinator.submit_and_wait(slot, encoding, scores).await;
        if let Some(GlobalRerankSelection {
            mut keep,
            pruned_by_cutoff,
        }) = selection
        {
            globally_pruned = pruned_by_cutoff;
            keep.sort_unstable();
            keep.dedup();
            let mut keep_idx = 0usize;
            let mut item_idx = 0usize;
            candidate_vec.retain(|_| {
                let idx = item_idx;
                item_idx += 1;
                if keep.get(keep_idx) == Some(&idx) {
                    keep_idx += 1;
                    true
                } else {
                    false
                }
            });
        }
    }

    if candidate_vec.is_empty() {
        drop(candidate_vec);
        drop(candidate_reservation);
        drop(scoring_scratch_guard);
        if overlay.records.is_empty() {
            let output = match mode {
                RerankCollectionMode::HitsOnly => SearchOutput::HitsOnly(Vec::new()),
                RerankCollectionMode::Deferred => SearchOutput::Deferred(Vec::new()),
                RerankCollectionMode::Materialized => SearchOutput::Materialized {
                    hits: Vec::new(),
                    records: Arc::clone(&EMPTY_RECORDS),
                },
            };
            return Ok(CompactDeferredSearchOutcome {
                output,
                truncated: candidates_truncated,
                globally_pruned,
                proven_before_prune,
            });
        }
        let (scored, hits, overlay) = if overlay.records.len() >= OVERLAY_OFFLOAD_ROW_THRESHOLD {
            let permit = bounded_read_cpu_permit_with_observer(
                cpu.clone(),
                timing.as_deref_mut(),
                "rerank",
                cache.centroid_scoring_cpu_wait,
                None,
                Some(cache.metrics.as_ref()),
            )
            .await?;
            let _score = PhaseTimer::start(timing.map(|t| &mut t.scoring));
            let ownership = super::prepared_query::current_shard_key_ownership();
            let schema = key.schema.clone();
            let vector = request.vector.to_vec();
            let filter = request.filter.cloned();
            let top_k = request.top_k;
            tokio::task::spawn_blocking(move || {
                let _permit = permit;
                super::prepared_query::with_shard_key_ownership_sync(ownership, || {
                    let (scored, hits) = crate::score_records_with_count(
                        &schema,
                        overlay.records.iter(),
                        &vector,
                        top_k,
                        filter.as_ref(),
                    )?;
                    Ok::<_, Error>((scored, hits, overlay))
                })
            })
            .await
            .map_err(|_| Error::Dependency("compact rerank scoring failed".into()))??
        } else {
            let _score = PhaseTimer::start(timing.map(|t| &mut t.scoring));
            let (scored, hits) = crate::score_records_with_count(
                &key.schema,
                overlay.records.iter(),
                request.vector,
                request.top_k,
                request.filter,
            )?;
            (scored, hits, overlay)
        };
        super::explain::record_scored_rows(scored as u64);
        let output = match mode {
            RerankCollectionMode::HitsOnly => SearchOutput::HitsOnly(hits),
            RerankCollectionMode::Deferred => {
                let mut winners = Vec::with_capacity(hits.len());
                for hit in hits {
                    let record = overlay
                        .records
                        .get(&hit.key)
                        .cloned()
                        .expect("scored overlay candidate");
                    let doc = Arc::new(record);
                    let res = workspace
                        .try_reserve(compact_workspace::retained_document_charge(&doc)?)?;
                    winners.push(RerankedHit::ready(hit, doc, Some(res)));
                }
                SearchOutput::Deferred(winners)
            }
            RerankCollectionMode::Materialized => {
                let matched = hits
                    .iter()
                    .map(|hit| {
                        let record = overlay
                            .records
                            .get(&hit.key)
                            .cloned()
                            .expect("scored overlay candidate");
                        (hit.key.clone(), record)
                    })
                    .collect();
                SearchOutput::Materialized {
                    hits,
                    records: Arc::new(matched),
                }
            }
        };
        return Ok(CompactDeferredSearchOutcome {
            output,
            truncated: candidates_truncated,
            globally_pruned,
            proven_before_prune,
        });
    }

    let skip_matched = matches!(mode, RerankCollectionMode::HitsOnly)
        || super::prepared_query::skip_matched_records();
    let _candidate_reservation = candidate_reservation;
    let mut candidates = candidate_vec;
    let mut strictly_increasing = true;
    let mut prev_sequence = 0u64;
    for (idx, candidate) in candidates.iter().enumerate() {
        if idx > 0 && candidate.sequence <= prev_sequence {
            strictly_increasing = false;
            break;
        }
        prev_sequence = candidate.sequence;
    }
    if !strictly_increasing {
        candidates.sort_unstable_by_key(|candidate| candidate.sequence);
        if candidates
            .windows(2)
            .any(|pair| pair[0].sequence == pair[1].sequence)
        {
            return Err(Error::Corrupt(
                "duplicate compact candidate sequence".into(),
            ));
        }
    }
    candidates.sort_unstable_by_key(|c| (c.cluster, c.ordinal));

    let selected_count = candidates.len();
    super::explain::record_reranked_rows(selected_count as u64);
    let use_rerank_cache = cache.cache_packed_pages && cache.compact_rerank_pages.budget > 0;
    let mut cached_hits: Vec<CachedRerankHit> = if use_rerank_cache {
        Vec::with_capacity(selected_count)
    } else {
        Vec::new()
    };
    let mut unvalidated_records: Vec<Arc<VersionedDocument>> = if use_rerank_cache {
        Vec::new()
    } else {
        Vec::with_capacity(selected_count)
    };
    let mut proven_uncached_records: Vec<Arc<VersionedDocument>> = Vec::new();
    let mut proven_uncached_origins: Vec<ProvenUncachedOrigin> = Vec::new();
    let mut cache_misses: Vec<RerankCacheMiss> = Vec::new();
    let has_overlay_records = !overlay.records.is_empty();
    let ranked_slice = scoring_scratch_guard
        .scratch
        .as_ref()
        .expect("compact scratch present")
        .ranked
        .as_slice();
    let mut reserve_vec_only = 0usize;
    let mut reserve_meta_only = 0usize;
    let mut reserve_full_doc = 0usize;
    let mut group_start = 0usize;
    for group in candidates.chunk_by(|a, b| (a.cluster, a.ordinal) == (b.cluster, b.ordinal)) {
        let group_end = group_start + group.len();
        let first = &group[0];
        let ordinal = first.ordinal as usize;
        let cluster = first.cluster();
        let local: Option<&ObjectRef> =
            cluster.map(|cluster| &clusters[ranked_slice[cluster].0].rerank_pages[ordinal]);
        let mut hit_cache = false;
        if use_rerank_cache && (local.is_some() || checkpoint.packed()) {
            let owned_rerank_object: std::borrow::Cow<'_, ObjectRef> = local
                .map(std::borrow::Cow::Borrowed)
                .unwrap_or_else(|| checkpoint.page_identity(ordinal).object);
            let rerank_object: &ObjectRef = owned_rerank_object.as_ref();
            let rerank_key = CheckpointPageKeyRef {
                checkpoint: key,
                object: rerank_object,
            };
            if let Some(cached) = cache.compact_rerank_pages.get_ref(&rerank_key) {
                super::explain::record_compact_rerank_cache_hit();
                for candidate in group {
                    let Some(row) = cached.lookup_row(
                        candidate.key.as_str(),
                        candidate.sequence,
                        candidate.cluster_row(),
                    ) else {
                        return Err(Error::Corrupt(
                            "compact candidate disagrees with canonical record".into(),
                        ));
                    };
                    if has_overlay_records && overlay.records.contains_key(candidate.key.as_str()) {
                        return Err(Error::Corrupt("duplicate compact candidate key".into()));
                    }
                    if !cached.prevalidated() {
                        reserve_full_doc += 1;
                    }
                    cached_hits.push(CachedRerankHit {
                        page: cached.clone(),
                        row,
                        inv_norm: cached.inv_norm_at(row),
                        prevalidated: cached.prevalidated(),
                        proven_match: candidate.proven_filter_match(),
                    });
                }
                hit_cache = true;
            }
        }
        if hit_cache {
            group_start = group_end;
            continue;
        }

        if cache_misses.capacity() == 0 {
            cache_misses.reserve(candidates.len() - group_start);
        }
        let colocated_rerank = cluster.and_then(|c| colocated_reranks.get(&(c, ordinal)));
        let has_resident_colocated = colocated_rerank.is_some();
        let has_colocated = has_resident_colocated
            || cluster.is_some_and(|c| clusters[ranked_slice[c].0].colocated_rerank);
        let columnar_meta = cluster.and_then(|c| {
            clusters[ranked_slice[c].0]
                .columnar_rerank_meta
                .get(ordinal)
        });
        let prefer_columnar =
            local.is_some_and(|reference| checkpoint.rerank_page_prefers_selective(reference));
        let colocated_base_offset = local.and_then(|reference| {
            resolve_colocated_base_offset(colocated_rerank, has_colocated, reference)
        });
        let page_deferrable = !skip_matched
            && local.is_some()
            && prefer_columnar
            && columnar_meta.is_some()
            && colocated_base_offset.is_some();
        let mut group_meta_rows = 0usize;
        let mut group_vec_only = 0usize;
        let mut group_meta_only = 0usize;
        let mut group_full_doc = 0usize;
        for candidate in group {
            let cand_deferrable = page_deferrable
                && columnar_meta
                    .is_some_and(|meta| candidate_row_in_columnar_meta(candidate, meta).is_some());
            if skip_matched {
                if request.filter.is_some() && !candidate.proven_filter_match() {
                    group_meta_only += 1;
                    group_meta_rows += 1;
                } else {
                    group_vec_only += 1;
                }
            } else if cand_deferrable {
                if request.filter.is_some() && !candidate.proven_filter_match() {
                    group_full_doc += 1;
                    group_meta_rows += 1;
                } else {
                    group_vec_only += 1;
                }
            } else {
                group_full_doc += 1;
                group_meta_rows += 1;
            }
        }
        let estimated_resident_bytes = local.map_or(0, |reference| {
            estimate_rerank_resident_bytes(reference, columnar_meta, key.schema.dimension)
        });
        let anticipated_gets = if has_resident_colocated {
            0
        } else if !has_colocated
            && columnar_meta.is_some_and(|meta| {
                meta.total_plaintext_bytes > 64 * 1024
                    && group.len().saturating_mul(4) < meta.row_count as usize
                    && group
                        .iter()
                        .all(|c| candidate_row_in_columnar_meta(c, meta).is_some())
            })
        {
            if group_meta_rows > 0 { 2 } else { 1 }
        } else {
            2
        };
        let promote_full = if use_rerank_cache
            && let Some(reference) = local
            && (has_colocated || prefer_columnar)
        {
            let per_vec_bytes = key.schema.dimension.saturating_mul(
                columnar_meta.map_or(std::mem::size_of::<f32>(), |m| {
                    m.precision.bytes_per_element()
                }),
            );
            let avg_meta_bytes = columnar_meta.map_or(256usize, |m| {
                let rows = (m.row_count as usize).max(1);
                (m.metadata_blob_len as usize / rows).max(1)
            });
            let anticipated_bytes = (group.len() as u64)
                .saturating_mul(per_vec_bytes as u64 + 8)
                .saturating_add((group_meta_rows as u64).saturating_mul(avg_meta_bytes as u64));
            let owned_rerank_key = CheckpointPageKey {
                checkpoint: cache.intern_checkpoint_key(key),
                object: reference.clone(),
            };
            cache.admit_compact_rerank_full_load_cost(
                owned_rerank_key,
                reference.bytes,
                estimated_resident_bytes,
                anticipated_gets,
                anticipated_bytes,
                has_colocated,
            )
        } else {
            use_rerank_cache && (local.is_some() || checkpoint.packed())
        };
        if !promote_full {
            reserve_vec_only += group_vec_only;
            reserve_meta_only += group_meta_only;
            reserve_full_doc += group_full_doc;
        }
        cache_misses.push(RerankCacheMiss {
            ordinal,
            cluster,
            use_cache: promote_full,
            start: group_start,
            end: group_end,
            has_colocated,
            estimated_resident_bytes,
            anticipated_gets,
            colocated_base_offset,
            prefer_columnar,
        });
        group_start = group_end;
    }

    // Reserve a conservative bounded payload for every selected canonical record
    // before its full-precision page read, independently of the replay overlay.
    let _selected_records = if reserve_meta_only == 0 && reserve_full_doc == 0 {
        workspace.select_records_with_payload(
            reserve_vec_only,
            key.schema.dimension,
            false,
            false,
        )?
    } else if reserve_vec_only == 0 && reserve_meta_only == 0 {
        workspace.select_records_with_payload(reserve_full_doc, key.schema.dimension, true, true)?
    } else {
        let selected_charge = compact_workspace::selected_record_charge_with_payload(
            reserve_vec_only,
            key.schema.dimension,
            false,
            false,
        )?
        .checked_add(compact_workspace::selected_record_charge_with_payload(
            reserve_meta_only,
            key.schema.dimension,
            true,
            false,
        )?)
        .and_then(|c| {
            c.checked_add(
                compact_workspace::selected_record_charge_with_payload(
                    reserve_full_doc,
                    key.schema.dimension,
                    true,
                    true,
                )
                .ok()?,
            )
        })
        .ok_or_else(|| Error::Invalid("compact ANN workspace charge overflow".into()))?;
        workspace.try_reserve(selected_charge)?
    };
    #[cfg(test)]
    workspace.before_rerank_read_for_test().await;

    if !cache_misses.is_empty() {
        enum DecodedRerankEntry {
            Cached(CachedRerankHit),
            ProvenColumnar(ProvenUncachedOrigin),
            Uncached(Arc<VersionedDocument>, bool),
        }
        let candidates_slice = candidates.as_slice();
        let colocated_reranks_ref = &colocated_reranks;
        let mut pages = futures::stream::iter(cache_misses)
            .map(|miss| async move {
                let candidates = &candidates_slice[miss.start..miss.end];
                let ordinal = miss.ordinal;
                let local: Option<&ObjectRef> = miss
                    .cluster
                    .map(|cluster| &clusters[ranked_slice[cluster].0].rerank_pages[ordinal]);
                let colocated_rerank = miss
                    .cluster
                    .and_then(|cluster| colocated_reranks_ref.get(&(cluster, ordinal)));
                let cache_object: Option<std::borrow::Cow<'_, ObjectRef>> =
                    miss.use_cache.then(|| {
                        local
                            .map(std::borrow::Cow::Borrowed)
                            .unwrap_or_else(|| checkpoint.page_identity(ordinal).object)
                    });
                if let Some(rerank_object) = cache_object {
                    let rerank_key = CheckpointPageKey {
                        checkpoint: cache.intern_checkpoint_key(key),
                        object: rerank_object.into_owned(),
                    };
                    let cached = cache.observe_hydration_result_at(
                        super::HydrationStage::CompactRerank,
                        cache
                            .compact_rerank_loads
                            .get_or_init(rerank_key.clone(), || {}, async {
                                if let Some(cached) = cache.compact_rerank_pages.get(&rerank_key) {
                                    super::explain::record_compact_rerank_cache_hit();
                                    return Ok(cached);
                                }
                                let mut page = if let Some(reference) = local {
                                    let list = if let Some(colocated) = colocated_rerank {
                                        let colocated_store = ColocatedRerankStore {
                                            inner: blobs,
                                            expected: reference,
                                            payload: colocated,
                                        };
                                        checkpoint
                                            .read_rerank_page(&colocated_store, reference)
                                            .await?
                                    } else {
                                        let _hydration = cache
                                            .cold_hydration
                                            .acquire_leader(reference.bytes as usize)
                                            .await?;
                                        let _read = cache
                                            .centroid_reads
                                            .acquire()
                                            .await
                                            .expect("cache owns semaphore");
                                        checkpoint.read_rerank_page(blobs, reference).await?
                                    };
                                    for pair in list.windows(2) {
                                        if pair[0].document.key >= pair[1].document.key {
                                            return Err(Error::Corrupt(
                                                "duplicate or unsorted key in compact rerank page"
                                                    .into(),
                                            ));
                                        }
                                    }
                                    super::CachedRerankPage::from_validated_sorted_vec(
                                        list,
                                        key.schema.metric,
                                    )
                                } else {
                                    let _hydration = cache
                                        .cold_hydration
                                        .acquire_leader(rerank_key.object.bytes as usize)
                                        .await?;
                                    let records = {
                                        let _read = cache
                                            .centroid_reads
                                            .acquire()
                                            .await
                                            .expect("cache owns semaphore");
                                        checkpoint.read_page(blobs, ordinal).await?
                                    };
                                    super::CachedRerankPage::from_validated_records(
                                        records,
                                        key.schema.metric,
                                    )
                                };
                                if cache.configured_budget > 0 {
                                    page.attach_derived_pool(
                                        Arc::clone(&cache.byte_pool),
                                        Some(Arc::clone(&cache.derived_filter_bytes)),
                                    );
                                }
                                cache.metrics.observe_compact_page_read("rerank");
                                let charge = rerank_records_charge(&page);
                                Ok(cache
                                    .compact_rerank_pages
                                    .remember(rerank_key, page, charge))
                            })
                            .await,
                    )?;
                    let mut entries: Vec<DecodedRerankEntry> = Vec::with_capacity(candidates.len());
                    for candidate in candidates {
                        let Some(row) = cached.lookup_row(
                            candidate.key.as_str(),
                            candidate.sequence,
                            candidate.cluster_row(),
                        ) else {
                            return Err(Error::Corrupt(
                                "compact candidate disagrees with canonical record".into(),
                            ));
                        };
                        entries.push(DecodedRerankEntry::Cached(CachedRerankHit {
                            page: cached.clone(),
                            row,
                            inv_norm: cached.inv_norm_at(row),
                            prevalidated: cached.prevalidated(),
                            proven_match: candidate.proven_filter_match(),
                        }));
                    }
                    Ok(entries)
                } else {
                    let columnar_meta = miss.cluster.and_then(|c| {
                        clusters[ranked_slice[c].0]
                            .columnar_rerank_meta
                            .get(ordinal)
                    });
                    let range_descriptor = miss.cluster.and_then(|c| {
                        clusters[ranked_slice[c].0]
                            .rerank_range_descriptors
                            .get(ordinal)
                            .and_then(Option::as_ref)
                    });
                    let page_deferrable = !skip_matched
                        && local.is_some()
                        && miss.prefer_columnar
                        && columnar_meta.is_some()
                        && miss.colocated_base_offset.is_some();
                    let per_row_metadata: Vec<bool> = candidates
                        .iter()
                        .map(|c| {
                            let cand_deferrable = page_deferrable
                                && columnar_meta.is_some_and(|m| {
                                    candidate_row_in_columnar_meta(c, m).is_some()
                                });
                            if skip_matched || cand_deferrable {
                                request.filter.is_some() && !c.proven_filter_match()
                            } else {
                                true
                            }
                        })
                        .collect();
                    let any_row_metadata = per_row_metadata.iter().any(|&v| v);
                    let mut page = if let Some(reference) = local {
                        let selected: Vec<SelectedRerankCandidate<'_>> = candidates
                            .iter()
                            .map(|c| SelectedRerankCandidate {
                                key: c.key.as_str(),
                                sequence: c.sequence,
                                cluster_row: c.cluster_row(),
                            })
                            .collect();
                        let rerank_request = SelectedRerankRequest {
                            selected: &selected,
                            include_metadata: any_row_metadata,
                            per_row_metadata: Some(&per_row_metadata),
                            colocated_rerank,
                            columnar_meta,
                            range_descriptor,
                            index_cache: cache.columnar_rerank_indexes(),
                        };
                        if colocated_rerank.is_some() {
                            checkpoint
                                .read_selected_rerank_page_mixed_with_workspace(
                                    blobs,
                                    reference,
                                    rerank_request,
                                    workspace,
                                )
                                .await?
                        } else {
                            let _read = cache
                                .sparse_rerank_reads
                                .acquire()
                                .await
                                .expect("cache owns semaphore");
                            checkpoint
                                .read_selected_rerank_page_mixed_with_workspace(
                                    blobs,
                                    reference,
                                    rerank_request,
                                    workspace,
                                )
                                .await?
                        }
                    } else {
                        let _read = cache
                            .sparse_rerank_reads
                            .acquire()
                            .await
                            .expect("cache owns semaphore");
                        checkpoint
                            .read_page_with_workspace(blobs, ordinal, workspace)
                            .await?
                    };
                    cache.metrics.observe_compact_page_read("rerank");
                    let auth_page = if page_deferrable
                        && let Some(reference) = local
                        && let Some(meta) = columnar_meta
                        && let Some(base_offset) = miss.colocated_base_offset
                    {
                        Some(Arc::new(AuthenticatedRerankPage::new(
                            key.clone(),
                            reference.clone(),
                            meta.clone(),
                            range_descriptor.cloned(),
                            base_offset,
                            colocated_rerank.cloned(),
                            miss.has_colocated,
                        )))
                    } else {
                        None
                    };
                    let mut entries: Vec<DecodedRerankEntry> = Vec::with_capacity(candidates.len());
                    let mut observed_plaintext_bytes = 0u64;
                    for (idx, candidate) in candidates.iter().enumerate() {
                        let (mut record, verified_row_in_page) = page
                            .select_record_with_verified_row(
                                candidate.key.as_str(),
                                candidate.sequence,
                            )
                            .ok_or_else(|| {
                                Error::Corrupt(
                                    "compact candidate disagrees with canonical record".into(),
                                )
                            })?;
                        if let Some(verified_row) = verified_row_in_page
                            && let Some(cand_row) = candidate.cluster_row()
                            && cand_row != verified_row
                        {
                            return Err(Error::Corrupt(
                                "compact candidate ordinal disagrees with verified rerank row"
                                    .into(),
                            ));
                        }
                        let row_needs_meta = per_row_metadata[idx];
                        observed_plaintext_bytes =
                            observed_plaintext_bytes.saturating_add(rerank_record_plaintext_bytes(
                                &record,
                                row_needs_meta,
                                !skip_matched && row_needs_meta,
                            ));
                        let defer_row = if !skip_matched
                            && !row_needs_meta
                            && let (Some(auth), Some(meta)) = (auth_page.as_ref(), columnar_meta)
                            && let Some(verified_row) = verified_row_in_page
                        {
                            let meta_end = meta.first_cluster_row.saturating_add(meta.row_count);
                            if verified_row >= meta.first_cluster_row && verified_row < meta_end {
                                Some((
                                    Arc::clone(auth),
                                    VerifiedRerankRow::new(verified_row, candidate.sequence),
                                ))
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some((auth, verified_row)) = defer_row {
                            s3v_format::validate_document(&key.schema, &record.document)
                                .map_err(|_| Error::Corrupt("invalid query record".into()))?;
                            let vector = Arc::from(record.document.vector);
                            entries.push(DecodedRerankEntry::ProvenColumnar(
                                ProvenUncachedOrigin {
                                    key: record.document.key,
                                    sequence: record.sequence,
                                    vector,
                                    page: auth,
                                    row: verified_row,
                                },
                            ));
                        } else {
                            if skip_matched || !row_needs_meta {
                                s3v_format::validate_document(&key.schema, &record.document)
                                    .map_err(|_| Error::Corrupt("invalid query record".into()))?;
                                if skip_matched {
                                    record.document.text = None;
                                }
                                if !row_needs_meta {
                                    record.document.metadata.clear();
                                }
                            }
                            entries.push(DecodedRerankEntry::Uncached(
                                Arc::new(record),
                                candidate.proven_filter_match(),
                            ));
                        }
                    }
                    if use_rerank_cache
                        && let Some(reference) = local
                        && (miss.has_colocated || miss.prefer_columnar)
                    {
                        let owned_rerank_key = CheckpointPageKey {
                            checkpoint: cache.intern_checkpoint_key(key),
                            object: reference.clone(),
                        };
                        cache.record_compact_rerank_sparse_read(
                            owned_rerank_key,
                            reference.bytes,
                            miss.estimated_resident_bytes,
                            miss.anticipated_gets,
                            observed_plaintext_bytes,
                        );
                    }
                    Ok(entries)
                }
            })
            .buffer_unordered(adaptive_fetch_window(
                cache.centroid_read_window,
                cache.cold_hydration_pressure(),
            ));
        let fetch = PhaseTimer::start(timing.as_deref_mut().map(|t| &mut t.checkpoint_load));
        while let Some(page) = pages.try_next().await? {
            for entry in page {
                match entry {
                    DecodedRerankEntry::Cached(hit) => {
                        if has_overlay_records
                            && overlay.records.contains_key(hit.page.key_at(hit.row))
                        {
                            return Err(Error::Corrupt("duplicate compact candidate key".into()));
                        }
                        cached_hits.push(hit);
                    }
                    DecodedRerankEntry::ProvenColumnar(origin) => {
                        if has_overlay_records && overlay.records.contains_key(&origin.key) {
                            return Err(Error::Corrupt("duplicate compact candidate key".into()));
                        }
                        proven_uncached_origins.push(origin);
                    }
                    DecodedRerankEntry::Uncached(record, proven_match) => {
                        if has_overlay_records && overlay.records.contains_key(&record.document.key)
                        {
                            return Err(Error::Corrupt("duplicate compact candidate key".into()));
                        }
                        if skip_matched && proven_match {
                            proven_uncached_records.push(record);
                        } else {
                            unvalidated_records.push(record);
                        }
                    }
                }
            }
        }
        drop(fetch);
    }
    drop(scoring_scratch_guard);
    let total_resolved = cached_hits.len()
        + unvalidated_records.len()
        + proven_uncached_records.len()
        + proven_uncached_origins.len();
    if total_resolved > 1 {
        let mut resolved_keys: Vec<&str> = Vec::with_capacity(total_resolved);
        resolved_keys.extend(cached_hits.iter().map(|hit| hit.page.key_at(hit.row)));
        resolved_keys.extend(
            unvalidated_records
                .iter()
                .map(|record| record.document.key.as_str()),
        );
        resolved_keys.extend(
            proven_uncached_records
                .iter()
                .map(|record| record.document.key.as_str()),
        );
        resolved_keys.extend(
            proven_uncached_origins
                .iter()
                .map(|origin| origin.key.as_str()),
        );
        resolved_keys.sort_unstable();
        if resolved_keys.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(Error::Corrupt("duplicate compact candidate key".into()));
        }
    }
    if cached_hits.iter().any(|hit| !hit.prevalidated) {
        let mut idx = 0usize;
        while idx < cached_hits.len() {
            if !cached_hits[idx].prevalidated {
                let hit = cached_hits.swap_remove(idx);
                unvalidated_records.push(Arc::new(hit.page.materialize_document_at(hit.row)?));
            } else {
                idx += 1;
            }
        }
    }
    let any_f16 = cached_hits
        .iter()
        .any(|hit| hit.page.vector_f32_slice(hit.row).is_none());
    let offload = should_offload_rerank(
        cached_hits.len(),
        if skip_matched {
            proven_uncached_records.len()
        } else {
            proven_uncached_origins.len()
        },
        unvalidated_records.len(),
        overlay.records.len(),
    );

    if skip_matched {
        let hits = if offload {
            let permit = bounded_read_cpu_permit_with_observer(
                cpu.clone(),
                timing.as_deref_mut(),
                "rerank",
                cache.centroid_scoring_cpu_wait,
                None,
                Some(cache.metrics.as_ref()),
            )
            .await?;
            let _score = PhaseTimer::start(timing.map(|t| &mut t.scoring));
            let ownership = super::prepared_query::current_shard_key_ownership();
            let schema = key.schema.clone();
            let vector = request.vector.to_vec();
            let filter = request.filter.cloned();
            let top_k = request.top_k;
            let probes = request.probes;
            tokio::task::spawn_blocking(move || {
                let _permit = permit;
                super::prepared_query::with_shard_key_ownership_sync(ownership, || {
                    score_compact_rerank_hits_only(
                        &schema,
                        &cached_hits,
                        &proven_uncached_records,
                        &unvalidated_records,
                        &overlay,
                        crate::CentroidQuery {
                            vector: &vector,
                            top_k,
                            probes,
                            filter: filter.as_ref(),
                        },
                        any_f16,
                        use_derived_columns,
                    )
                })
            })
            .await
            .map_err(|_| Error::Dependency("compact rerank scoring failed".into()))??
        } else {
            let _score = PhaseTimer::start(timing.map(|t| &mut t.scoring));
            score_compact_rerank_hits_only(
                &key.schema,
                &cached_hits,
                &proven_uncached_records,
                &unvalidated_records,
                &overlay,
                request,
                any_f16,
                use_derived_columns,
            )?
        };
        return Ok(CompactDeferredSearchOutcome {
            output: SearchOutput::HitsOnly(hits),
            truncated: candidates_truncated,
            globally_pruned,
            proven_before_prune,
        });
    }

    let proven_base = cached_hits.len();
    let unval_base = proven_base + proven_uncached_origins.len();
    let permit = if offload {
        Some(
            bounded_read_cpu_permit_with_observer(
                cpu.clone(),
                timing.as_deref_mut(),
                "rerank",
                cache.centroid_scoring_cpu_wait,
                None,
                Some(cache.metrics.as_ref()),
            )
            .await?,
        )
    } else {
        None
    };
    let _score = PhaseTimer::start(timing.map(|t| &mut t.scoring));
    let (tagged_hits, cached_hits, proven_uncached_origins, unvalidated_records, overlay) =
        if offload {
            let ownership = super::prepared_query::current_shard_key_ownership();
            let schema = key.schema.clone();
            let vector = request.vector.to_vec();
            let filter = request.filter.cloned();
            let top_k = request.top_k;
            let probes = request.probes;
            tokio::task::spawn_blocking(move || {
                let _permit = permit;
                super::prepared_query::with_shard_key_ownership_sync(ownership, || {
                    let tagged_hits = score_compact_rerank_hits_tagged(
                        &schema,
                        &cached_hits,
                        proven_base,
                        &proven_uncached_origins,
                        unval_base,
                        &unvalidated_records,
                        &overlay,
                        crate::CentroidQuery {
                            vector: &vector,
                            top_k,
                            probes,
                            filter: filter.as_ref(),
                        },
                        any_f16,
                        use_derived_columns,
                    )?;
                    Ok::<_, Error>((
                        tagged_hits,
                        cached_hits,
                        proven_uncached_origins,
                        unvalidated_records,
                        overlay,
                    ))
                })
            })
            .await
            .map_err(|_| Error::Dependency("compact rerank scoring failed".into()))??
        } else {
            let tagged_hits = score_compact_rerank_hits_tagged(
                &key.schema,
                &cached_hits,
                proven_base,
                &proven_uncached_origins,
                unval_base,
                &unvalidated_records,
                &overlay,
                request,
                any_f16,
                use_derived_columns,
            )?;
            (
                tagged_hits,
                cached_hits,
                proven_uncached_origins,
                unvalidated_records,
                overlay,
            )
        };

    if matches!(mode, RerankCollectionMode::Materialized) && proven_uncached_origins.is_empty() {
        let mut hits = Vec::with_capacity(tagged_hits.len());
        let mut records = Records::new();
        for (hit, tag) in tagged_hits {
            let doc = if tag < proven_base {
                let cached = &cached_hits[tag];
                let record = cached.page.materialize_document_at(cached.row)?;
                crate::validate_document(&key.schema, &record.document)
                    .map_err(|_| Error::Corrupt("invalid query record".into()))?;
                record
            } else if tag == usize::MAX {
                overlay
                    .records
                    .get(&hit.key)
                    .cloned()
                    .expect("scored compact candidate")
            } else {
                unvalidated_records[tag - unval_base].as_ref().clone()
            };
            records.insert(hit.key.clone(), doc);
            hits.push(hit);
        }
        drop(_selected_records);
        return Ok(CompactDeferredSearchOutcome {
            output: SearchOutput::Materialized {
                hits,
                records: Arc::new(records),
            },
            truncated: candidates_truncated,
            globally_pruned,
            proven_before_prune,
        });
    }

    drop(_selected_records);
    let mut winners: Vec<RerankedHit> = Vec::with_capacity(tagged_hits.len());
    for (hit, tag) in tagged_hits {
        let reranked = if tag < proven_base {
            let cached = &cached_hits[tag];
            RerankedHit::cached(hit, cached.page.clone(), cached.row)
        } else if tag < unval_base {
            let origin = &proven_uncached_origins[tag - proven_base];
            let vec_bytes = crate::checked_f32_vector_bytes(
                1,
                origin.vector.len(),
                |_| Error::Invalid("compact rerank dimension must be 1..=4096".into()),
                |_, _| Error::Invalid("compact ANN workspace charge overflow".into()),
            )?;
            let reservation = workspace.try_reserve(vec_bytes)?;
            RerankedHit::columnar(
                hit,
                Arc::clone(&origin.page),
                origin.row,
                Arc::clone(&origin.vector),
                Some(reservation),
            )
        } else if tag == usize::MAX {
            let record = overlay
                .records
                .get(&hit.key)
                .cloned()
                .expect("scored compact candidate");
            let doc = Arc::new(record);
            let res = workspace.try_reserve(compact_workspace::retained_document_charge(&doc)?)?;
            RerankedHit::ready(hit, doc, Some(res))
        } else {
            let record = Arc::clone(&unvalidated_records[tag - unval_base]);
            let res =
                workspace.try_reserve(compact_workspace::retained_document_charge(&record)?)?;
            RerankedHit::ready(hit, record, Some(res))
        };
        winners.push(reranked);
    }

    Ok(CompactDeferredSearchOutcome {
        output: SearchOutput::Deferred(winners),
        truncated: candidates_truncated,
        globally_pruned,
        proven_before_prune,
    })
}

pub(super) fn rerank_records_charge(records: &super::CachedRerankPage) -> usize {
    records.resident_bytes_estimate()
}

fn search_centroids_overlay(
    centroids: &s3v_index::Centroids,
    schema: &IndexSchema,
    base: &Records,
    overlay: &Records,
    changed: &BTreeSet<String>,
    query: crate::CentroidQuery<'_>,
    prepared: Option<&PreparedVectorQuery>,
) -> Result<(Vec<crate::SearchHit>, Records)> {
    let crate::CentroidQuery {
        vector,
        top_k,
        probes,
        ..
    } = query;
    let prepared =
        prepared.filter(|prepared| prepared.matches(schema.metric, schema.dimension, vector));
    let owned_coordinates;
    let vector_coordinates: &[f64] = match prepared {
        Some(prepared) => prepared.coordinates(),
        None => {
            owned_coordinates = s3v_index::coordinates(schema.metric, vector);
            &owned_coordinates
        }
    };
    let ranked = centroids.rank(vector_coordinates);
    let mut candidates = Vec::with_capacity(top_k);
    let mut nonempty = 0;
    for (i, _) in ranked {
        let before = candidates.len();
        candidates.extend(
            centroids.keys()[i]
                .iter()
                .filter(|key| {
                    !changed.contains(key.as_str())
                        && super::prepared_query::shard_owns_key(key.as_str())
                })
                .map(|key| (key, &base[key])),
        );
        nonempty += usize::from(candidates.len() != before);
        if nonempty >= probes && candidates.len() + overlay.len() >= top_k {
            break;
        }
    }
    let (scored, hits) = crate::score_records_with_count(
        schema,
        candidates.into_iter().chain(overlay),
        vector,
        top_k,
        None,
    )?;
    super::explain::record_scored_rows(scored as u64);
    let records = hits
        .iter()
        .map(|hit| {
            let record = overlay.get(&hit.key).unwrap_or_else(|| &base[&hit.key]);
            (hit.key.clone(), record.clone())
        })
        .collect();
    Ok((hits, records))
}

pub(super) async fn merge_delta_and_wal_overlay(
    blobs: SnapshotReadRef<'_>,
    cache: &SnapshotCache,
    key: &CheckpointKey,
    directory: &dyn ProtectedCheckpointView,
    wal_overlay: impl Into<TrackedArc<replay_cache::ReplayOverlay>>,
) -> Result<TrackedArc<replay_cache::ReplayOverlay>> {
    let wal_overlay = wal_overlay.into();
    if !directory.has_delta_overlay() {
        return Ok(wal_overlay);
    }
    let delta_overlay = cache.delta_overlay(blobs, directory, key).await?;
    if delta_overlay.changed.is_empty() && delta_overlay.records.is_empty() {
        return Ok(wal_overlay);
    }
    if wal_overlay.changed.is_empty() && wal_overlay.records.is_empty() {
        return Ok(delta_overlay);
    }
    let mut changed = delta_overlay.changed.clone();
    changed.extend(wal_overlay.changed.iter().cloned());

    let mut records = delta_overlay.records.clone();
    if !wal_overlay.changed.is_empty() {
        records.retain(|doc_key, _| !wal_overlay.changed.contains(doc_key));
    }
    for (doc_key, doc) in &wal_overlay.records {
        records.insert(doc_key.clone(), doc.clone());
    }
    Ok(TrackedArc::untracked(replay_cache::ReplayOverlay {
        changed,
        records,
    }))
}

#[allow(clippy::too_many_arguments)]
pub async fn search_centroid_snapshot(
    blobs: SnapshotReadRef<'_>,
    id: &IndexId,
    snapshot: Snapshot,
    cache: &SnapshotCache,
    budget: &SharedWalBatchBudget,
    cpu: Arc<Semaphore>,
    workspace: &SharedCompactWorkspaceBudget,
    compact_rerank: Option<usize>,
    request: crate::CentroidQuery<'_>,
) -> Result<Option<(Vec<crate::SearchHit>, Arc<Records>)>> {
    search_centroid_snapshot_planned(
        blobs,
        id,
        snapshot,
        cache,
        budget,
        cpu,
        workspace,
        compact_rerank,
        request,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn search_centroid_snapshot_planned(
    blobs: SnapshotReadRef<'_>,
    id: &IndexId,
    snapshot: Snapshot,
    cache: &SnapshotCache,
    budget: &SharedWalBatchBudget,
    cpu: Arc<Semaphore>,
    workspace: &SharedCompactWorkspaceBudget,
    compact_rerank: Option<usize>,
    request: crate::CentroidQuery<'_>,
    plan: Option<&FilteredQueryPlan<'_>>,
) -> Result<Option<(Vec<crate::SearchHit>, Arc<Records>)>> {
    search_centroid_snapshot_observed(
        blobs,
        id,
        snapshot,
        cache,
        budget,
        cpu,
        workspace,
        compact_rerank,
        request,
        plan,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn search_centroid_snapshot_deferred(
    blobs: SnapshotReadRef<'_>,
    id: &IndexId,
    snapshot: Snapshot,
    cache: &SnapshotCache,
    budget: &SharedWalBatchBudget,
    cpu: Arc<Semaphore>,
    workspace: &SharedCompactWorkspaceBudget,
    compact_rerank: Option<usize>,
    request: crate::CentroidQuery<'_>,
) -> Result<Option<DeferredCentroidSearch>> {
    search_centroid_snapshot_planned_deferred(
        blobs,
        id,
        snapshot,
        cache,
        budget,
        cpu,
        workspace,
        compact_rerank,
        request,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn search_centroid_snapshot_planned_deferred(
    blobs: SnapshotReadRef<'_>,
    id: &IndexId,
    snapshot: Snapshot,
    cache: &SnapshotCache,
    budget: &SharedWalBatchBudget,
    cpu: Arc<Semaphore>,
    workspace: &SharedCompactWorkspaceBudget,
    compact_rerank: Option<usize>,
    request: crate::CentroidQuery<'_>,
    plan: Option<&FilteredQueryPlan<'_>>,
) -> Result<Option<DeferredCentroidSearch>> {
    search_centroid_snapshot_observed_deferred(
        blobs,
        id,
        snapshot,
        cache,
        budget,
        cpu,
        workspace,
        compact_rerank,
        request,
        plan,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn search_centroid_snapshot_observed_deferred(
    blobs: SnapshotReadRef<'_>,
    id: &IndexId,
    snapshot: Snapshot,
    cache: &SnapshotCache,
    budget: &SharedWalBatchBudget,
    cpu: Arc<Semaphore>,
    workspace: &SharedCompactWorkspaceBudget,
    compact_rerank: Option<usize>,
    request: crate::CentroidQuery<'_>,
    plan: Option<&FilteredQueryPlan<'_>>,
    mut timing: Option<&mut MaterializationTiming>,
) -> Result<Option<DeferredCentroidSearch>> {
    let Some(manifest) = snapshot.manifest.clone() else {
        cache
            .metrics
            .observe_centroid_query_route("exact_no_checkpoint");
        return Ok(None);
    };
    crate::validate_snapshot_membership(&snapshot)?;
    let key = CheckpointKey {
        index: id.clone(),
        schema: snapshot.schema.clone(),
        manifest: manifest.clone(),
    };
    let loaded;
    let mut zero_match_manifest: Option<(
        super::ProtectedView,
        Option<super::cache::FilteredProbeGuard>,
    )> = None;
    let directory_arc: Arc<dyn ProtectedCheckpointView> = {
        let _directory_load =
            PhaseTimer::start(timing.as_deref_mut().map(|t| &mut t.checkpoint_load));
        match plan.and_then(|plan| plan.centroid_view(&key)) {
            Some(view) => Arc::clone(view),
            None => match cache.cached_centroid_directory(&key) {
                Some(loaded_dir) => {
                    loaded = loaded_dir;
                    Arc::clone(loaded.as_ref())
                }
                None => match request.filter {
                    Some(filter) => match cache
                        .open_canonical_view_for_filtered_probe(blobs, &key)
                        .await?
                    {
                        super::cache::FilteredProbeView::Full(loaded_dir) => {
                            loaded = loaded_dir;
                            Arc::clone(loaded.as_ref())
                        }
                        super::cache::FilteredProbeView::ManifestOnly(
                            view,
                            gen_before,
                            manifest_guard,
                        ) => {
                            if super::hierarchical_search::is_manifest_only_zero_match(
                                cache, &key, &view, filter,
                            ) {
                                let arc = Arc::clone(&view);
                                zero_match_manifest = Some((view, manifest_guard));
                                arc
                            } else {
                                loaded = Box::pin(cache.upgrade_filtered_probe_to_directory(
                                    blobs,
                                    &key,
                                    view,
                                    gen_before,
                                    manifest_guard,
                                ))
                                .await?;
                                Arc::clone(loaded.as_ref())
                            }
                        }
                    },
                    None => {
                        loaded = cache.centroid_directory_tracked(blobs, &key).await?;
                        Arc::clone(loaded.as_ref())
                    }
                },
            },
        }
    };
    if let (Some((view, _manifest_guard)), Some(filter)) = (zero_match_manifest, request.filter) {
        return Ok(Some(
            super::hierarchical_search::finish_manifest_only_zero_match(
                blobs,
                &snapshot,
                cache,
                budget,
                cpu,
                workspace,
                &key,
                &view,
                request,
                filter,
                timing.as_deref_mut(),
            )
            .await?,
        ));
    }
    let directory = directory_arc.as_ref();
    let planned_rank = plan.and_then(|plan| plan.ranked_ordinals(&key, request));
    if directory.has_hierarchical_l0_centers() {
        let request = crate::CentroidQuery {
            probes: request
                .probes
                .min(s3v_format::layout::MAX_TREE_PACKED_RECORD_PAGES),
            ..request
        };
        let output = super::hierarchical_search::search_hierarchical_snapshot_observed_deferred(
            blobs,
            &snapshot,
            cache,
            budget,
            cpu,
            workspace,
            compact_rerank,
            &key,
            directory,
            request,
            None,
            timing,
        )
        .boxed()
        .await?;
        return Ok(Some(DeferredCentroidSearch {
            output,
            view: Some(directory_arc),
            schema: key.schema,
            cursor: snapshot.cursor,
        }));
    }
    let request = crate::CentroidQuery {
        probes: route_plan::clamp_probes(directory, request.probes),
        ..request
    };
    if directory.compact_encoding().is_some() && request.filter.is_some() {
        cache
            .metrics
            .observe_centroid_query_route("exact_filter_coverage");
        return Ok(None);
    }
    let clusters = match (directory.clusters(), request.filter) {
        (Some(clusters), filter) => Some(match planned_rank {
            Some(ordinals) => ordinals.iter().map(|&ordinal| &clusters[ordinal]).collect(),
            None => clusters
                .iter()
                .filter(|cluster| filter.is_none_or(|filter| cluster.may_match(filter)))
                .collect::<Vec<_>>(),
        }),
        (None, None) if !directory.packed() && cache.centroid_pages.budget != 0 => None,
        (None, _) => {
            cache
                .metrics
                .observe_centroid_query_route("exact_no_directory");
            return Ok(None);
        }
    };
    let wal_overlay = cache
        .ann_overlay_with_cpu(
            blobs,
            &key,
            &snapshot,
            budget,
            Some(&cpu),
            timing.as_deref_mut(),
        )
        .await?;
    let overlay = merge_delta_and_wal_overlay(blobs, cache, &key, directory, wal_overlay).await?;
    if let Some(mut clusters) = clusters {
        let route = match request.filter {
            Some(_) => "ann_filtered_checkpoint",
            None => "ann_checkpoint",
        };
        cache.metrics.observe_centroid_query_route(route);
        if let Some(encoding) = directory.compact_encoding() {
            let output = search_compact_pages_deferred(
                blobs,
                cache,
                cpu,
                workspace,
                &key,
                directory,
                encoding,
                &clusters,
                &[],
                &[],
                &[],
                &[],
                request,
                compact_rerank,
                overlay,
                timing,
            )
            .await?;
            return Ok(Some(DeferredCentroidSearch {
                output,
                view: Some(directory_arc),
                schema: key.schema,
                cursor: snapshot.cursor,
            }));
        }
        if planned_rank.is_none() {
            route_plan::rank_postings(
                key.schema.metric,
                request.vector,
                &mut clusters,
                |cluster| &cluster.center,
            );
        }
        let (hits, records) = search_centroid_pages_overlay(
            blobs, cache, &key, directory, cpu, &clusters, request, overlay, timing,
        )
        .await?;
        let output = wrap_ready_search_output(hits, &records, workspace)?;
        return Ok(Some(DeferredCentroidSearch {
            output,
            view: Some(directory_arc),
            schema: key.schema,
            cursor: snapshot.cursor,
        }));
    }
    let load = PhaseTimer::start(timing.as_deref_mut().map(|t| &mut t.checkpoint_load));
    let base = cache.load_tracked(blobs, key.clone()).await?;
    drop(load);
    if base.len() < s3v_index::MIN_RECORDS {
        cache
            .metrics
            .observe_centroid_query_route("exact_small_checkpoint");
        return Ok(None);
    }
    cache.metrics.observe_centroid_query_route("ann_in_memory");

    let permit = read_cpu_permit(cpu, timing.as_deref_mut(), "centroid_scoring")?;
    let _score = PhaseTimer::start(timing.map(|t| &mut t.scoring));
    let vector = request.vector.to_vec();
    let prepared =
        active_prepared_query(snapshot.schema.metric, snapshot.schema.dimension, &vector);
    let (top_k, probes) = (request.top_k, request.probes);
    let existing = cache.centroids.get(&key);
    let build_base = base.clone();
    let schema = snapshot.schema.clone();
    let ownership = super::prepared_query::current_shard_key_ownership();
    let (built, hits, candidates) = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        super::prepared_query::with_shard_key_ownership_sync(ownership, || {
            let built = existing
                .is_none()
                .then(|| s3v_index::Centroids::build(&schema, &build_base))
                .transpose()?;
            let index = existing
                .as_deref()
                .or(built.as_ref())
                .expect("derived centroid index");
            let (hits, candidates) = search_centroids_overlay(
                index,
                &schema,
                &base,
                &overlay.records,
                &overlay.changed,
                crate::CentroidQuery {
                    vector: &vector,
                    top_k,
                    probes,
                    filter: None,
                },
                prepared.as_deref(),
            )?;
            Ok::<_, Error>((built, hits, candidates))
        })
    })
    .await
    .map_err(|_| Error::Dependency("centroid worker failed".into()))??;
    if let Some(built) = built {
        let charge = built.estimated_bytes();
        cache.centroids.remember(key, built, charge);
    }
    let output = wrap_ready_search_output(hits, &candidates, workspace)?;
    Ok(Some(DeferredCentroidSearch {
        output,
        view: Some(directory_arc),
        schema: snapshot.schema,
        cursor: snapshot.cursor,
    }))
}

pub(super) fn wrap_ready_search_output(
    hits: Vec<crate::SearchHit>,
    records: &Records,
    workspace: &SharedCompactWorkspaceBudget,
) -> Result<SearchOutput> {
    if super::prepared_query::skip_matched_records() {
        return Ok(SearchOutput::HitsOnly(hits));
    }
    let mut winners = Vec::with_capacity(hits.len());
    for hit in hits {
        let doc = Arc::new(
            records
                .get(&hit.key)
                .cloned()
                .expect("scored ready candidate record"),
        );
        let res = workspace.try_reserve(compact_workspace::retained_document_charge(&doc)?)?;
        winners.push(RerankedHit::ready(hit, doc, Some(res)));
    }
    Ok(SearchOutput::Deferred(winners))
}

#[allow(clippy::too_many_arguments)]
pub async fn search_centroid_snapshot_observed(
    blobs: SnapshotReadRef<'_>,
    id: &IndexId,
    snapshot: Snapshot,
    cache: &SnapshotCache,
    budget: &SharedWalBatchBudget,
    cpu: Arc<Semaphore>,
    workspace: &SharedCompactWorkspaceBudget,
    compact_rerank: Option<usize>,
    request: crate::CentroidQuery<'_>,
    plan: Option<&FilteredQueryPlan<'_>>,
    timing: Option<&mut MaterializationTiming>,
) -> Result<Option<(Vec<crate::SearchHit>, Arc<Records>)>> {
    let Some(deferred) = search_centroid_snapshot_observed_deferred(
        blobs,
        id,
        snapshot,
        cache,
        budget,
        cpu,
        workspace,
        compact_rerank,
        request,
        plan,
        timing,
    )
    .await?
    else {
        return Ok(None);
    };
    deferred
        .into_materialized_or_hits(Some(blobs), workspace)
        .await
        .map(Some)
}

#[cfg(test)]
#[path = "compact_search/global_rerank_tests.rs"]
mod global_rerank_tests;

#[cfg(test)]
#[path = "compact_search/compact_candidate_tests.rs"]
mod compact_candidate_tests;

#[cfg(test)]
#[path = "compact_search/colocated_rerank_tests.rs"]
mod colocated_rerank_tests;

#[cfg(test)]
#[path = "compact_search/persistent_posting_filter_tests.rs"]
mod persistent_posting_filter_tests;

#[cfg(test)]
#[path = "compact_search/deferred_materialization_tests.rs"]
mod deferred_materialization_tests;
