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
            let permit = bounded_read_cpu_permit(
                cpu.clone(),
                timing.as_deref_mut(),
                "posting_scoring",
                cache.centroid_scoring_cpu_wait,
                posting_wait.as_mut(),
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
                    let _read = cache
                        .centroid_reads
                        .acquire()
                        .await
                        .expect("cache owns semaphore");
                    checkpoint
                        .read_candidate_batch_with_cpu(blobs, &reference, encoding, cpu)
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
                scratch.ranked[sorted_prefix..].sort_by(cmp_ranked_cluster);
                sorted_prefix = total_ranked;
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
        let decode_budget = crate::snapshot::CandidateDecodeBudget {
            shared: Arc::clone(&cache.candidate_decode),
            wait: cpu_wait,
            query_gate: cpu_wait
                .is_zero()
                .then(|| Arc::new(Semaphore::new(cache.candidate_decode_limit.max(1)))),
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
                    while ready_batches.len() < COMPACT_PIPELINE_MIN_BATCH {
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
        let _score = PhaseTimer::start(timing.map(|t| &mut t.scoring));
        let (scored, hits) = crate::score_records_with_count(
            &key.schema,
            overlay.records.iter(),
            request.vector,
            request.top_k,
            request.filter,
        )?;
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
    let _score = PhaseTimer::start(timing.map(|t| &mut t.scoring));
    let any_f16 = cached_hits
        .iter()
        .any(|hit| hit.page.vector_f32_slice(hit.row).is_none());

    if skip_matched {
        let hits = if !any_f16 {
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
                &key.schema,
                cached_iter,
                &proven_uncached_records,
                &unvalidated_records,
                &overlay,
                request,
            )?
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
                &key.schema,
                cached_iter,
                &proven_uncached_records,
                &unvalidated_records,
                &overlay,
                request,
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
    let tagged_hits = if !any_f16 {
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
            &key.schema,
            cached_iter,
            proven_base,
            &proven_uncached_origins,
            unval_base,
            &unvalidated_records,
            &overlay,
            request,
        )?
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
            &key.schema,
            cached_iter,
            proven_base,
            &proven_uncached_origins,
            unval_base,
            &unvalidated_records,
            &overlay,
            request,
        )?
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
        .ann_overlay(blobs, &key, &snapshot, budget, timing.as_deref_mut())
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
mod global_rerank_tests {
    use super::*;
    use std::time::Duration;

    fn sorted_opt(opt: Option<GlobalRerankSelection>) -> Option<Vec<usize>> {
        opt.map(|mut selection| {
            selection.keep.sort_unstable();
            selection.keep
        })
    }

    fn proven(scores: Vec<(f64, u64, usize)>) -> Vec<GlobalRerankCandidate> {
        scores
            .into_iter()
            .map(|(distance, sequence, local_idx)| GlobalRerankCandidate {
                distance,
                sequence,
                local_idx,
                proven_match: true,
            })
            .collect()
    }

    fn mixed(scores: Vec<(f64, u64, usize, bool)>) -> Vec<GlobalRerankCandidate> {
        scores
            .into_iter()
            .map(
                |(distance, sequence, local_idx, proven_match)| GlobalRerankCandidate {
                    distance,
                    sequence,
                    local_idx,
                    proven_match,
                },
            )
            .collect()
    }

    #[tokio::test]
    async fn global_rerank_prunes_weak_shards_to_zero_candidates() {
        let coord = Arc::new(GlobalRerankCoordinator::new(3, 3));
        let (r0, r1, r2) = tokio::join!(
            with_global_rerank_shard(coord.clone(), 0, async {
                coord
                    .submit_and_wait(
                        0,
                        s3v_index::Encoding::RaBitQ,
                        proven(vec![(0.1, 1, 0), (0.3, 2, 1), (0.9, 3, 2)]),
                    )
                    .await
            }),
            with_global_rerank_shard(coord.clone(), 1, async {
                coord
                    .submit_and_wait(
                        1,
                        s3v_index::Encoding::RaBitQ,
                        proven(vec![(0.2, 4, 0), (1.5, 5, 1)]),
                    )
                    .await
            }),
            with_global_rerank_shard(coord.clone(), 2, async {
                coord
                    .submit_and_wait(
                        2,
                        s3v_index::Encoding::RaBitQ,
                        proven(vec![(2.0, 6, 0), (3.0, 7, 1)]),
                    )
                    .await
            }),
        );
        assert_eq!(sorted_opt(r0), Some(vec![0, 1]));
        assert_eq!(sorted_opt(r1), Some(vec![0]));
        assert_eq!(sorted_opt(r2), Some(vec![]));
    }

    #[tokio::test]
    async fn global_rerank_early_exit_sibling_releases_waiters() {
        let coord = Arc::new(GlobalRerankCoordinator::new(2, 2));
        let waiter = with_global_rerank_shard(coord.clone(), 0, async {
            coord
                .submit_and_wait(0, s3v_index::Encoding::RaBitQ, proven(vec![(0.4, 10, 0)]))
                .await
        });
        let early_exit = with_global_rerank_shard(coord.clone(), 1, async {
            // Simulates a non-compact or empty shard returning before compact search.
            42usize
        });
        let (kept, exited) = tokio::time::timeout(Duration::from_secs(2), async {
            tokio::join!(waiter, early_exit)
        })
        .await
        .expect("early-exit sibling must unblock waiting shard immediately");
        assert_eq!(exited, 42);
        assert_eq!(sorted_opt(kept), Some(vec![0]));
    }

    #[tokio::test]
    async fn global_rerank_mixed_encoding_skips_pruning_safely() {
        let coord = Arc::new(GlobalRerankCoordinator::new(2, 1));
        let (r0, r1) = tokio::join!(
            with_global_rerank_shard(coord.clone(), 0, async {
                coord
                    .submit_and_wait(0, s3v_index::Encoding::RaBitQ, proven(vec![(0.1, 1, 0)]))
                    .await
            }),
            with_global_rerank_shard(coord.clone(), 1, async {
                coord
                    .submit_and_wait(1, s3v_index::Encoding::Int8, proven(vec![(5.0, 2, 0)]))
                    .await
            }),
        );
        assert_eq!(r0, None);
        assert_eq!(r1, None);
    }

    #[tokio::test]
    async fn global_rerank_quorum_releases_fast_shards_and_filters_straggler() {
        tokio::time::pause();
        let coord = Arc::new(GlobalRerankCoordinator::with_quorum_grace(
            4,
            2,
            Duration::from_millis(5),
        ));
        let (tx_straggler, rx_straggler) = tokio::sync::oneshot::channel::<()>();

        let c0 = Arc::clone(&coord);
        let c1 = Arc::clone(&coord);
        let c2 = Arc::clone(&coord);
        let c3 = Arc::clone(&coord);

        let quorum_fut = async move {
            tokio::join!(
                with_global_rerank_shard(c0.clone(), 0, async {
                    c0.submit_and_wait(
                        0,
                        s3v_index::Encoding::RaBitQ,
                        proven(vec![(0.2, 1, 0), (2.0, 2, 1)]),
                    )
                    .await
                }),
                with_global_rerank_shard(c1.clone(), 1, async {
                    c1.submit_and_wait(
                        1,
                        s3v_index::Encoding::RaBitQ,
                        proven(vec![(0.5, 3, 0), (1.0, 4, 1)]),
                    )
                    .await
                }),
                with_global_rerank_shard(c2.clone(), 2, async {
                    c2.submit_and_wait(2, s3v_index::Encoding::RaBitQ, proven(vec![(1.5, 5, 0)]))
                        .await
                }),
            )
        };
        let straggler_fut = tokio::spawn(with_global_rerank_shard(c3.clone(), 3, async move {
            let _ = rx_straggler.await;
            c3.submit_and_wait(
                3,
                s3v_index::Encoding::RaBitQ,
                proven(vec![(0.1, 10, 0), (0.9, 11, 1)]),
            )
            .await
        }));

        // Quorum (3/4 shards) must release after 5ms grace WITHOUT waiting for shard 3!
        let (r0, r1, r2) = tokio::time::timeout(Duration::from_secs(1), quorum_fut)
            .await
            .expect("quorum shards must release ahead of straggler");
        assert_eq!(sorted_opt(r0), Some(vec![0]));
        assert_eq!(sorted_opt(r1), Some(vec![0]));
        assert_eq!(sorted_opt(r2), Some(vec![]));

        // Now release straggler shard 3: its 0.1 candidate <= watermark (0.5) is kept,
        // while its 0.9 candidate > 0.5 is pruned immediately!
        tx_straggler.send(()).unwrap();
        let r3 = straggler_fut.await.unwrap();
        assert_eq!(sorted_opt(r3), Some(vec![0]));
    }

    #[tokio::test]
    async fn global_rerank_quorum_watermark_exact_cutoff_parity() {
        tokio::time::pause();

        // Case 1: combined.len() == global_budget (max distance in unsorted combined sets cutoff).
        let coord_eq = Arc::new(GlobalRerankCoordinator::with_quorum_grace(
            4,
            4,
            Duration::from_millis(5),
        ));
        let (tx_eq, rx_eq) = tokio::sync::oneshot::channel::<()>();
        let (c0, c1, c2, c3) = (
            Arc::clone(&coord_eq),
            Arc::clone(&coord_eq),
            Arc::clone(&coord_eq),
            Arc::clone(&coord_eq),
        );
        let quorum_eq = async move {
            tokio::join!(
                with_global_rerank_shard(c0.clone(), 0, async {
                    c0.submit_and_wait(
                        0,
                        s3v_index::Encoding::RaBitQ,
                        proven(vec![(0.8, 1, 0), (0.2, 2, 1)]),
                    )
                    .await
                }),
                with_global_rerank_shard(c1.clone(), 1, async {
                    c1.submit_and_wait(1, s3v_index::Encoding::RaBitQ, proven(vec![(0.5, 3, 0)]))
                        .await
                }),
                with_global_rerank_shard(c2.clone(), 2, async {
                    c2.submit_and_wait(2, s3v_index::Encoding::RaBitQ, proven(vec![(0.8, 4, 0)]))
                        .await
                }),
            )
        };
        let straggler_eq = tokio::spawn(with_global_rerank_shard(c3.clone(), 3, async move {
            let _ = rx_eq.await;
            c3.submit_and_wait(
                3,
                s3v_index::Encoding::RaBitQ,
                proven(vec![(0.800001, 12, 0), (0.8, 11, 1), (0.1, 10, 2)]),
            )
            .await
        }));
        let (r0, r1, r2) = tokio::time::timeout(Duration::from_secs(1), quorum_eq)
            .await
            .expect("quorum shards release for == budget");
        assert_eq!(sorted_opt(r0), Some(vec![0, 1]));
        assert_eq!(sorted_opt(r1), Some(vec![0]));
        assert_eq!(sorted_opt(r2), Some(vec![0]));
        tx_eq.send(()).unwrap();
        let r3 = straggler_eq.await.unwrap();
        assert_eq!(sorted_opt(r3), Some(vec![1, 2]));

        // Case 2: combined.len() > global_budget with ties at the cutoff boundary.
        let coord_gt = Arc::new(GlobalRerankCoordinator::with_quorum_grace(
            4,
            3,
            Duration::from_millis(5),
        ));
        let (tx_gt, rx_gt) = tokio::sync::oneshot::channel::<()>();
        let (c0, c1, c2, c3) = (
            Arc::clone(&coord_gt),
            Arc::clone(&coord_gt),
            Arc::clone(&coord_gt),
            Arc::clone(&coord_gt),
        );
        let quorum_gt = async move {
            tokio::join!(
                with_global_rerank_shard(c0.clone(), 0, async {
                    c0.submit_and_wait(
                        0,
                        s3v_index::Encoding::RaBitQ,
                        proven(vec![(0.9, 5, 0), (0.3, 2, 1), (0.5, 8, 2)]),
                    )
                    .await
                }),
                with_global_rerank_shard(c1.clone(), 1, async {
                    c1.submit_and_wait(
                        1,
                        s3v_index::Encoding::RaBitQ,
                        proven(vec![(0.5, 4, 0), (0.1, 1, 1)]),
                    )
                    .await
                }),
                with_global_rerank_shard(c2.clone(), 2, async {
                    c2.submit_and_wait(
                        2,
                        s3v_index::Encoding::RaBitQ,
                        proven(vec![(0.5, 3, 0), (1.2, 6, 1)]),
                    )
                    .await
                }),
            )
        };
        let straggler_gt = tokio::spawn(with_global_rerank_shard(c3.clone(), 3, async move {
            let _ = rx_gt.await;
            c3.submit_and_wait(
                3,
                s3v_index::Encoding::RaBitQ,
                proven(vec![(0.5001, 22, 0), (0.5, 21, 1), (0.4, 20, 2)]),
            )
            .await
        }));
        let (r0, r1, r2) = tokio::time::timeout(Duration::from_secs(1), quorum_gt)
            .await
            .expect("quorum shards release for > budget");
        assert_eq!(sorted_opt(r0), Some(vec![1]));
        assert_eq!(sorted_opt(r1), Some(vec![1]));
        assert_eq!(sorted_opt(r2), Some(vec![0]));
        tx_gt.send(()).unwrap();
        let r3 = straggler_gt.await.unwrap();
        assert_eq!(sorted_opt(r3), Some(vec![1, 2]));
    }

    #[tokio::test]
    async fn global_approx_cutoff_prunes_multi_wave_192_shards_as_superset() {
        let budget = 16usize;
        let shard_count = 192usize;
        let all_scores: Vec<Vec<(f64, u64, usize)>> = (0..shard_count)
            .map(|shard| {
                // First wave has crisp near candidates (0.01..0.16); wave 2 has one close tie/winner
                // (0.015 on shard 65); wave 3 has only distant candidates (0.50..0.90).
                if shard < 16 {
                    vec![
                        (0.01 * (shard as f64 + 1.0), (shard as u64) + 1, 0),
                        (0.80 + 0.001 * shard as f64, (shard as u64) + 1000, 1),
                    ]
                } else if shard == 65 {
                    vec![(0.015, 5000, 0), (0.95, 5001, 1)]
                } else {
                    vec![
                        (0.50 + 0.001 * shard as f64, (shard as u64) + 2000, 0),
                        (0.75 + 0.001 * shard as f64, (shard as u64) + 3000, 1),
                    ]
                }
            })
            .collect();

        // Monolithic reference over all 192 shards.
        let mono_coord = Arc::new(GlobalRerankCoordinator::new(shard_count, budget));
        let mono_futs = all_scores.iter().enumerate().map(|(slot, scores)| {
            let coord = Arc::clone(&mono_coord);
            let scores = proven(scores.clone());
            with_global_rerank_shard(coord.clone(), slot, async move {
                coord
                    .submit_and_wait(slot, s3v_index::Encoding::ExRaBitQ4, scores)
                    .await
                    .unwrap()
                    .keep
            })
        });
        let mono_kept = futures::future::join_all(mono_futs).await;

        // Multi-wave (3 x 64 shards) sharing GlobalApproxCutoff.
        let cutoff = Arc::new(GlobalApproxCutoff::new(budget));
        let mut wave_kept = Vec::with_capacity(shard_count);
        for wave in all_scores.chunks(64) {
            let coord = Arc::new(GlobalRerankCoordinator::new_with_cutoff(
                wave.len(),
                budget,
                Some(Arc::clone(&cutoff)),
            ));
            let futs = wave.iter().enumerate().map(|(slot, scores)| {
                let c = Arc::clone(&coord);
                let scores = proven(scores.clone());
                with_global_rerank_shard(c.clone(), slot, async move {
                    c.submit_and_wait(slot, s3v_index::Encoding::ExRaBitQ4, scores)
                        .await
                        .unwrap()
                        .keep
                })
            });
            wave_kept.extend(futures::future::join_all(futs).await);
        }

        // 1) Multi-wave kept set is a 100% superset of monolithic kept set.
        for (shard, (mono, wave)) in mono_kept.iter().zip(&wave_kept).enumerate() {
            for idx in mono {
                assert!(
                    wave.contains(idx),
                    "shard {shard} missing monolithic survivor {idx}"
                );
            }
        }
        // 2) Close candidate in wave 2 (shard 65) survives.
        assert!(wave_kept[65].contains(&0));
        // 3) All distant shards in wave 3 (128..192) skip rerank completely!
        for (shard, kept) in wave_kept.iter().enumerate().take(shard_count).skip(128) {
            assert!(
                kept.is_empty(),
                "expected wave-3 distant shard {shard} to prune to 0, got {kept:?}"
            );
        }

        // Single-shard trailing wave with prior cutoff (e.g. 65 shards = 64 + 1) still prunes!
        let cutoff_trail = Arc::new(GlobalApproxCutoff::new(1));
        let c1 = Arc::new(GlobalRerankCoordinator::new_with_cutoff(
            2,
            1,
            Some(Arc::clone(&cutoff_trail)),
        ));
        let _ = tokio::join!(
            with_global_rerank_shard(c1.clone(), 0, async {
                c1.submit_and_wait(
                    0,
                    s3v_index::Encoding::ExRaBitQ4,
                    proven(vec![(0.05, 1, 0)]),
                )
                .await
            }),
            with_global_rerank_shard(c1.clone(), 1, async {
                c1.submit_and_wait(
                    1,
                    s3v_index::Encoding::ExRaBitQ4,
                    proven(vec![(0.90, 2, 0)]),
                )
                .await
            }),
        );
        let c_tail = Arc::new(GlobalRerankCoordinator::new_with_cutoff(
            1,
            1,
            Some(Arc::clone(&cutoff_trail)),
        ));
        let tail_kept = with_global_rerank_shard(c_tail.clone(), 0, async {
            c_tail
                .submit_and_wait(
                    0,
                    s3v_index::Encoding::ExRaBitQ4,
                    proven(vec![(0.80, 3, 0)]),
                )
                .await
        })
        .await;
        assert_eq!(sorted_opt(tail_kept), Some(Vec::new()));
    }

    #[tokio::test]
    async fn global_approx_cutoff_handles_mixed_encoding_and_quorum_across_waves() {
        tokio::time::pause();
        // Mixed encodings across waves must disable cross-wave seeding safely without dropping
        // current-wave uniform candidates or panicking.
        let cutoff = Arc::new(GlobalApproxCutoff::new(1));
        let w1 = Arc::new(GlobalRerankCoordinator::new_with_cutoff(
            2,
            1,
            Some(Arc::clone(&cutoff)),
        ));
        let (r0, r1) = tokio::join!(
            with_global_rerank_shard(w1.clone(), 0, async {
                w1.submit_and_wait(0, s3v_index::Encoding::RaBitQ, proven(vec![(0.01, 1, 0)]))
                    .await
            }),
            with_global_rerank_shard(w1.clone(), 1, async {
                w1.submit_and_wait(1, s3v_index::Encoding::RaBitQ, proven(vec![(0.50, 2, 0)]))
                    .await
            }),
        );
        assert_eq!(sorted_opt(r0), Some(vec![0]));
        assert_eq!(sorted_opt(r1), Some(vec![]));

        let w2 = Arc::new(GlobalRerankCoordinator::new_with_cutoff(
            2,
            1,
            Some(Arc::clone(&cutoff)),
        ));
        let (e0, e1) = tokio::join!(
            with_global_rerank_shard(w2.clone(), 0, async {
                w2.submit_and_wait(
                    0,
                    s3v_index::Encoding::ExRaBitQ4,
                    proven(vec![(0.80, 3, 0)]),
                )
                .await
            }),
            with_global_rerank_shard(w2.clone(), 1, async {
                w2.submit_and_wait(
                    1,
                    s3v_index::Encoding::ExRaBitQ4,
                    proven(vec![(0.95, 4, 0)]),
                )
                .await
            }),
        );
        // Must still prune uniformly within Wave 2 rather than pruning Wave 2 against RaBitQ 0.01.
        assert_eq!(sorted_opt(e0), Some(vec![0]));
        assert_eq!(sorted_opt(e1), Some(vec![]));

        // Quorum grace inside Wave 1 still publishes cutoff for Wave 2 cleanly.
        let cutoff_q = Arc::new(GlobalApproxCutoff::new(2));
        let coord_q = Arc::new(GlobalRerankCoordinator::with_quorum_grace_and_cutoff(
            4,
            2,
            Duration::from_millis(5),
            Some(Arc::clone(&cutoff_q)),
        ));
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        let coord_s = Arc::clone(&coord_q);
        let straggler = tokio::spawn(with_global_rerank_shard(coord_s.clone(), 3, async move {
            let _ = rx.await;
            coord_s
                .submit_and_wait(3, s3v_index::Encoding::RaBitQ, proven(vec![(0.90, 99, 0)]))
                .await
        }));
        let _ = tokio::time::timeout(Duration::from_secs(1), async {
            tokio::join!(
                with_global_rerank_shard(coord_q.clone(), 0, async {
                    coord_q
                        .submit_and_wait(0, s3v_index::Encoding::RaBitQ, proven(vec![(0.05, 1, 0)]))
                        .await
                }),
                with_global_rerank_shard(coord_q.clone(), 1, async {
                    coord_q
                        .submit_and_wait(1, s3v_index::Encoding::RaBitQ, proven(vec![(0.10, 2, 0)]))
                        .await
                }),
                with_global_rerank_shard(coord_q.clone(), 2, async {
                    coord_q
                        .submit_and_wait(2, s3v_index::Encoding::RaBitQ, proven(vec![(0.40, 3, 0)]))
                        .await
                }),
            )
        })
        .await
        .expect("wave 1 quorum releases");
        tx.send(()).unwrap();
        assert_eq!(sorted_opt(straggler.await.unwrap()), Some(Vec::new()));

        let wave2_q = Arc::new(GlobalRerankCoordinator::new_with_cutoff(
            2,
            2,
            Some(Arc::clone(&cutoff_q)),
        ));
        let (q0, q1) = tokio::join!(
            with_global_rerank_shard(wave2_q.clone(), 0, async {
                wave2_q
                    .submit_and_wait(0, s3v_index::Encoding::RaBitQ, proven(vec![(0.02, 10, 0)]))
                    .await
            }),
            with_global_rerank_shard(wave2_q.clone(), 1, async {
                wave2_q
                    .submit_and_wait(1, s3v_index::Encoding::RaBitQ, proven(vec![(0.60, 11, 0)]))
                    .await
            }),
        );
        assert_eq!(sorted_opt(q0), Some(vec![0]));
        assert_eq!(sorted_opt(q1), Some(Vec::new()));

        // Verify cross-wave exact `(distance, sequence)` ties prefer existing prior-wave
        // survivors rather than causing redundant canonical GETs on tied later-wave rows.
        let tie_cutoff = Arc::new(GlobalApproxCutoff::new(2));
        let tie_w1 = Arc::new(GlobalRerankCoordinator::new_with_cutoff(
            2,
            2,
            Some(Arc::clone(&tie_cutoff)),
        ));
        let (tw1_a, tw1_b) = tokio::join!(
            with_global_rerank_shard(tie_w1.clone(), 0, async {
                tie_w1
                    .submit_and_wait(0, s3v_index::Encoding::RaBitQ, proven(vec![(0.05, 1, 0)]))
                    .await
            }),
            with_global_rerank_shard(tie_w1.clone(), 1, async {
                tie_w1
                    .submit_and_wait(1, s3v_index::Encoding::RaBitQ, proven(vec![(0.10, 2, 0)]))
                    .await
            }),
        );
        assert_eq!(sorted_opt(tw1_a), Some(vec![0]));
        assert_eq!(sorted_opt(tw1_b), Some(vec![0]));
        let tie_w2 = Arc::new(GlobalRerankCoordinator::new_with_cutoff(
            2,
            2,
            Some(Arc::clone(&tie_cutoff)),
        ));
        let (tw2_a, tw2_b) = tokio::join!(
            with_global_rerank_shard(tie_w2.clone(), 0, async {
                tie_w2
                    .submit_and_wait(0, s3v_index::Encoding::RaBitQ, proven(vec![(0.10, 2, 0)]))
                    .await
            }),
            with_global_rerank_shard(tie_w2.clone(), 1, async {
                tie_w2
                    .submit_and_wait(1, s3v_index::Encoding::RaBitQ, proven(vec![(0.20, 3, 0)]))
                    .await
            }),
        );
        assert_eq!(sorted_opt(tw2_a), Some(Vec::new()));
        assert_eq!(sorted_opt(tw2_b), Some(Vec::new()));
    }

    #[tokio::test]
    async fn late_proven_count_and_merge_slot_cutoff_table() {
        let make_id = |name: &str| s3v_proto::IndexId {
            tenant: "t-late".into(),
            index: name.into(),
        };

        // 1. record_slot_proven_count is monotonic max and safe for out-of-bounds slots.
        let coord = GlobalRerankCoordinator::new_filtered_with_cutoff(2, 4, None);
        coord.record_slot_proven_count(1, 0);
        assert_eq!(coord.slot_proven_count(1), 0);
        coord.record_slot_proven_count(1, 3);
        assert_eq!(coord.slot_proven_count(1), 3);
        coord.record_slot_proven_count(1, 1);
        assert_eq!(coord.slot_proven_count(1), 3);
        coord.record_slot_proven_count(99, 7);
        assert_eq!(coord.slot_proven_count(99), 0);

        // 2. Slot initially submitted vec![] (Submitted), then supplied late proven candidates
        //    after finalization; merge_slot_cutoff must publish those late candidates.
        let c_sub = Arc::new(GlobalRerankCoordinator::new_filtered_with_cutoff(
            2, 2, None,
        ));
        c_sub.set_slot_shard_id(0, &make_id("s0"));
        c_sub.set_slot_shard_id(1, &make_id("s1"));
        let _ = tokio::join!(
            with_global_rerank_shard(c_sub.clone(), 0, async {
                c_sub
                    .submit_and_wait(0, s3v_index::Encoding::RaBitQ, proven(vec![(0.50, 1, 0)]))
                    .await
            }),
            with_global_rerank_shard(c_sub.clone(), 1, async {
                c_sub
                    .submit_and_wait(1, s3v_index::Encoding::RaBitQ, Vec::new())
                    .await
            }),
        );
        let late_sel = c_sub
            .submit_and_wait(
                1,
                s3v_index::Encoding::RaBitQ,
                proven(vec![(0.10, 10, 0), (0.20, 11, 1), (0.90, 12, 2)]),
            )
            .await;
        assert!(late_sel.is_some());
        let target_sub = Arc::new(GlobalApproxCutoff::new(2));
        c_sub.merge_slot_cutoff(1, &target_sub);
        let probe_sub = Arc::new(GlobalRerankCoordinator::new_filtered_with_cutoff(
            1,
            2,
            Some(Arc::clone(&target_sub)),
        ));
        let pruned_sub = with_global_rerank_shard(probe_sub.clone(), 0, async {
            probe_sub
                .submit_and_wait(0, s3v_index::Encoding::RaBitQ, proven(vec![(0.30, 99, 0)]))
                .await
        })
        .await;
        assert_eq!(
            sorted_opt(pruned_sub),
            Some(Vec::new()),
            "late proven candidates from Submitted slot must tighten target cutoff"
        );

        // 3. Slot arrived after quorum watermark (Left) and supplied late proven candidates;
        //    merge_slot_cutoff must resolve encoding from finalized_watermark and publish them.
        tokio::time::pause();
        let c_left = Arc::new(GlobalRerankCoordinator::with_quorum_grace_cutoff_and_ties(
            4,
            2,
            Duration::from_millis(5),
            None,
            true,
        ));
        for i in 0..4 {
            c_left.set_slot_shard_id(i, &make_id(&format!("l{i}")));
        }
        let waiters = async {
            tokio::join!(
                with_global_rerank_shard(c_left.clone(), 0, async {
                    c_left
                        .submit_and_wait(0, s3v_index::Encoding::RaBitQ, proven(vec![(0.50, 1, 0)]))
                        .await
                }),
                with_global_rerank_shard(c_left.clone(), 1, async {
                    c_left
                        .submit_and_wait(1, s3v_index::Encoding::RaBitQ, proven(vec![(0.60, 2, 0)]))
                        .await
                }),
                with_global_rerank_shard(c_left.clone(), 2, async {
                    c_left
                        .submit_and_wait(2, s3v_index::Encoding::RaBitQ, proven(vec![(0.70, 3, 0)]))
                        .await
                }),
            )
        };
        let _ = waiters.await;
        assert!(
            c_left.quorum_deadline_triggered(),
            "quorum grace deadline must fire for straggling slot 3"
        );
        let _ = c_left
            .submit_and_wait(
                3,
                s3v_index::Encoding::RaBitQ,
                proven(vec![(0.05, 30, 0), (0.08, 31, 1)]),
            )
            .await;
        let target_left = Arc::new(GlobalApproxCutoff::new(2));
        c_left.merge_slot_cutoff(3, &target_left);
        let probe_left = Arc::new(GlobalRerankCoordinator::new_filtered_with_cutoff(
            1,
            2,
            Some(Arc::clone(&target_left)),
        ));
        let pruned_left = with_global_rerank_shard(probe_left.clone(), 0, async {
            probe_left
                .submit_and_wait(0, s3v_index::Encoding::RaBitQ, proven(vec![(0.15, 99, 0)]))
                .await
        })
        .await;
        assert_eq!(
            sorted_opt(pruned_left),
            Some(Vec::new()),
            "late proven candidates from Left slot must tighten target cutoff"
        );

        // 4. Overlapping late retries for both Submitted and Left slots must deduplicate by
        //    sequence before truncating to global_budget so repeated (0.10, 10) never drops (0.20, 11).
        for (name, is_left) in [("submitted_slot", false), ("left_slot", true)] {
            let coord_dup = if is_left {
                Arc::new(GlobalRerankCoordinator::with_quorum_grace_cutoff_and_ties(
                    4,
                    2,
                    Duration::from_millis(5),
                    None,
                    true,
                ))
            } else {
                Arc::new(GlobalRerankCoordinator::new_filtered_with_cutoff(
                    2, 2, None,
                ))
            };
            let target_slot = if is_left { 3 } else { 1 };
            for i in 0..=target_slot {
                coord_dup.set_slot_shard_id(i, &make_id(&format!("{name}-s{i}")));
            }
            if is_left {
                let _ = tokio::join!(
                    with_global_rerank_shard(coord_dup.clone(), 0, async {
                        coord_dup
                            .submit_and_wait(
                                0,
                                s3v_index::Encoding::RaBitQ,
                                proven(vec![(0.50, 1, 0)]),
                            )
                            .await
                    }),
                    with_global_rerank_shard(coord_dup.clone(), 1, async {
                        coord_dup
                            .submit_and_wait(
                                1,
                                s3v_index::Encoding::RaBitQ,
                                proven(vec![(0.60, 2, 0)]),
                            )
                            .await
                    }),
                    with_global_rerank_shard(coord_dup.clone(), 2, async {
                        coord_dup
                            .submit_and_wait(
                                2,
                                s3v_index::Encoding::RaBitQ,
                                proven(vec![(0.70, 3, 0)]),
                            )
                            .await
                    }),
                );
            } else {
                let _ = tokio::join!(
                    with_global_rerank_shard(coord_dup.clone(), 0, async {
                        coord_dup
                            .submit_and_wait(
                                0,
                                s3v_index::Encoding::RaBitQ,
                                proven(vec![(0.50, 1, 0)]),
                            )
                            .await
                    }),
                    with_global_rerank_shard(coord_dup.clone(), 1, async {
                        coord_dup
                            .submit_and_wait(1, s3v_index::Encoding::RaBitQ, Vec::new())
                            .await
                    }),
                );
            }
            let _ = coord_dup
                .submit_and_wait(
                    target_slot,
                    s3v_index::Encoding::RaBitQ,
                    proven(vec![(0.10, 10, 0)]),
                )
                .await;
            let _ = coord_dup
                .submit_and_wait(
                    target_slot,
                    s3v_index::Encoding::RaBitQ,
                    proven(vec![(0.10, 10, 0), (0.20, 11, 1)]),
                )
                .await;
            let target_dup = Arc::new(GlobalApproxCutoff::new(2));
            coord_dup.merge_slot_cutoff(target_slot, &target_dup);
            let probe_dup = Arc::new(GlobalRerankCoordinator::new_filtered_with_cutoff(
                1,
                2,
                Some(Arc::clone(&target_dup)),
            ));
            let pruned_dup = with_global_rerank_shard(probe_dup.clone(), 0, async {
                probe_dup
                    .submit_and_wait(0, s3v_index::Encoding::RaBitQ, proven(vec![(0.25, 99, 0)]))
                    .await
            })
            .await;
            assert_eq!(
                sorted_opt(pruned_dup),
                Some(Vec::new()),
                "case {name}: dedup-before-truncate must keep distinct second candidate (0.20, 11)"
            );
        }

        // 5. suppress_local_pruning (captured from !shared_seed.is_seeded() at probe start)
        //    prevents width-1 split coordinators of a 2-target probe from pruning against each
        //    other when the shared cutoff started empty, while seeding shared_seed for follow-up.
        let shared_seed = Arc::new(GlobalApproxCutoff::new(2));
        assert!(!shared_seed.is_seeded());
        let suppress_initial = !shared_seed.is_seeded();
        let initial_a = Arc::new(
            GlobalRerankCoordinator::new_filtered_with_cutoff(1, 2, Some(Arc::clone(&shared_seed)))
                .with_suppress_local_pruning(suppress_initial),
        );
        initial_a.set_slot_shard_id(0, &make_id("init-a"));
        let sel_a = with_global_rerank_shard(initial_a.clone(), 0, async {
            initial_a
                .submit_and_wait(
                    0,
                    s3v_index::Encoding::RaBitQ,
                    proven(vec![(0.05, 1, 0), (0.10, 2, 1), (0.30, 3, 2), (0.40, 4, 3)]),
                )
                .await
        })
        .await
        .expect("initial shard A selection present");
        assert_eq!(sel_a.keep.len(), 4);
        assert!(!sel_a.pruned_by_cutoff);
        assert!(
            shared_seed.is_seeded(),
            "first width-1 coordinator must seed shared_seed for follow-up probes"
        );
        // Second width-1 coordinator from the SAME initial 2-target probe keeps suppress_initial=true.
        let initial_b = Arc::new(
            GlobalRerankCoordinator::new_filtered_with_cutoff(1, 2, Some(Arc::clone(&shared_seed)))
                .with_suppress_local_pruning(suppress_initial),
        );
        initial_b.set_slot_shard_id(0, &make_id("init-b"));
        let sel_b = with_global_rerank_shard(initial_b.clone(), 0, async {
            initial_b
                .submit_and_wait(0, s3v_index::Encoding::RaBitQ, proven(vec![(0.25, 88, 0)]))
                .await
        })
        .await
        .expect("initial shard B selection present");
        assert_eq!(
            sel_b.keep,
            vec![0],
            "second width-1 coordinator of same initial probe must not prune against shard A"
        );
        assert!(!sel_b.pruned_by_cutoff);

        // Follow-up probe created after shared_seed is seeded captures suppress=false and prunes.
        let suppress_next = !shared_seed.is_seeded();
        assert!(!suppress_next);
        let followup_coord = Arc::new(
            GlobalRerankCoordinator::new_filtered_with_cutoff(1, 2, Some(Arc::clone(&shared_seed)))
                .with_suppress_local_pruning(suppress_next),
        );
        followup_coord.set_slot_shard_id(0, &make_id("next-s0"));
        let next_sel = with_global_rerank_shard(followup_coord.clone(), 0, async {
            followup_coord
                .submit_and_wait(0, s3v_index::Encoding::RaBitQ, proven(vec![(0.25, 99, 0)]))
                .await
        })
        .await;
        assert_eq!(
            sorted_opt(next_sel),
            Some(Vec::new()),
            "follow-up coordinator must prune against cutoff seeded by initial probe"
        );
    }

    #[tokio::test]
    async fn mixed_encoding_quorum_releases_waiters_before_straggler_without_spinning() {
        tokio::time::pause();
        let coord = Arc::new(GlobalRerankCoordinator::with_quorum_grace(
            4,
            2,
            Duration::from_millis(5),
        ));
        let (straggler_tx, straggler_rx) = tokio::sync::oneshot::channel::<()>();
        let coord_s = Arc::clone(&coord);
        let straggler = tokio::spawn(with_global_rerank_shard(coord_s.clone(), 3, async move {
            let _ = straggler_rx.await;
            coord_s
                .submit_and_wait(3, s3v_index::Encoding::RaBitQ, proven(vec![(0.9, 9, 0)]))
                .await
        }));

        let waiter_fut = async {
            tokio::join!(
                with_global_rerank_shard(coord.clone(), 0, async {
                    coord
                        .submit_and_wait(0, s3v_index::Encoding::RaBitQ, proven(vec![(0.05, 1, 0)]))
                        .await
                }),
                with_global_rerank_shard(coord.clone(), 1, async {
                    coord
                        .submit_and_wait(
                            1,
                            s3v_index::Encoding::ExRaBitQ4,
                            proven(vec![(0.06, 2, 0)]),
                        )
                        .await
                }),
                with_global_rerank_shard(coord.clone(), 2, async {
                    coord
                        .submit_and_wait(2, s3v_index::Encoding::RaBitQ, proven(vec![(0.10, 3, 0)]))
                        .await
                }),
            )
        };
        tokio::pin!(waiter_fut);
        // Poll once to register all three fast shards before advancing paused clock past quorum grace.
        assert!(futures::poll!(waiter_fut.as_mut()).is_pending());
        tokio::time::advance(Duration::from_millis(6)).await;
        let (r0, r1, r2) = tokio::time::timeout(Duration::from_millis(50), waiter_fut)
            .await
            .expect("mixed-encoding quorum must release waiters immediately without spinning");
        assert_eq!((r0, r1, r2), (None, None, None));

        straggler_tx.send(()).unwrap();
        let r3 = tokio::time::timeout(Duration::from_millis(50), straggler)
            .await
            .expect("straggler must exit without waiting after skip_pruning is set")
            .unwrap();
        assert_eq!(r3, None);
    }

    #[tokio::test]
    async fn global_rerank_unresolved_never_advances_cutoff_or_prunes_proven_matches() {
        struct Case {
            name: &'static str,
            global_budget: usize,
            shard0: Vec<(f64, u64, usize, bool)>,
            shard1: Vec<(f64, u64, usize, bool)>,
            expected0: GlobalRerankSelection,
            expected1: GlobalRerankSelection,
        }
        let cases = [
            Case {
                name: "very_close_unresolved_cannot_prune_proven_matches",
                global_budget: 2,
                shard0: vec![(0.01, 1, 0, false), (0.02, 2, 1, false)],
                shard1: vec![(5.0, 3, 0, true), (6.0, 4, 1, true)],
                expected0: GlobalRerankSelection {
                    keep: vec![0, 1],
                    pruned_by_cutoff: false,
                },
                expected1: GlobalRerankSelection {
                    keep: vec![0, 1],
                    pruned_by_cutoff: false,
                },
            },
            Case {
                name: "unresolved_cannot_combine_with_proven_to_meet_budget",
                global_budget: 3,
                shard0: vec![(0.05, 1, 0, false), (0.10, 2, 1, false)],
                shard1: vec![(1.0, 3, 0, true), (2.0, 4, 1, true)],
                expected0: GlobalRerankSelection {
                    keep: vec![0, 1],
                    pruned_by_cutoff: false,
                },
                expected1: GlobalRerankSelection {
                    keep: vec![0, 1],
                    pruned_by_cutoff: false,
                },
            },
        ];
        for case in cases {
            let coord = Arc::new(GlobalRerankCoordinator::new(2, case.global_budget));
            let coord0 = Arc::clone(&coord);
            let coord1 = Arc::clone(&coord);
            let s0 = case.shard0;
            let s1 = case.shard1;
            let (r0, r1) = tokio::join!(
                with_global_rerank_shard(coord0.clone(), 0, async move {
                    coord0
                        .submit_and_wait(0, s3v_index::Encoding::ExRaBitQ4, mixed(s0))
                        .await
                        .unwrap()
                }),
                with_global_rerank_shard(coord1.clone(), 1, async move {
                    coord1
                        .submit_and_wait(1, s3v_index::Encoding::ExRaBitQ4, mixed(s1))
                        .await
                        .unwrap()
                }),
            );
            let sort_sel = |mut sel: GlobalRerankSelection| {
                sel.keep.sort_unstable();
                sel
            };
            assert_eq!(sort_sel(r0), case.expected0, "{}", case.name);
            assert_eq!(sort_sel(r1), case.expected1, "{}", case.name);
        }
    }

    #[tokio::test]
    async fn global_rerank_cold_all_unresolved_preserves_all_candidates_without_starvation() {
        let coord = Arc::new(GlobalRerankCoordinator::new_filtered_with_cutoff(
            3, 2, None,
        ));
        let (r0, r1, r2) = tokio::join!(
            with_global_rerank_shard(coord.clone(), 0, async {
                coord
                    .submit_and_wait(
                        0,
                        s3v_index::Encoding::ExRaBitQ4,
                        mixed(vec![(0.1, 1, 0, false), (0.2, 2, 1, false)]),
                    )
                    .await
                    .unwrap()
            }),
            with_global_rerank_shard(coord.clone(), 1, async {
                coord
                    .submit_and_wait(
                        1,
                        s3v_index::Encoding::ExRaBitQ4,
                        mixed(vec![(0.3, 3, 0, false), (0.9, 4, 1, false)]),
                    )
                    .await
                    .unwrap()
            }),
            with_global_rerank_shard(coord.clone(), 2, async {
                coord
                    .submit_and_wait(
                        2,
                        s3v_index::Encoding::ExRaBitQ4,
                        mixed(vec![(5.0, 5, 0, false)]),
                    )
                    .await
                    .unwrap()
            }),
        );
        assert!(!r0.pruned_by_cutoff);
        assert!(!r1.pruned_by_cutoff);
        assert!(!r2.pruned_by_cutoff);
        assert_eq!(r0.keep, vec![0, 1]);
        assert_eq!(r1.keep, vec![0, 1]);
        assert_eq!(r2.keep, vec![0]);
    }

    #[tokio::test]
    async fn global_rerank_proven_cutoff_prunes_distant_unresolved_and_keeps_close_unresolved() {
        let coord = Arc::new(GlobalRerankCoordinator::new_filtered_with_cutoff(
            3, 2, None,
        ));
        let (r0, r1, r2) = tokio::join!(
            with_global_rerank_shard(coord.clone(), 0, async {
                coord
                    .submit_and_wait(
                        0,
                        s3v_index::Encoding::ExRaBitQ4,
                        mixed(vec![
                            (0.2, 1, 0, true),
                            (0.4, 2, 1, true),
                            (0.9, 3, 2, true),
                        ]),
                    )
                    .await
                    .unwrap()
            }),
            with_global_rerank_shard(coord.clone(), 1, async {
                coord
                    .submit_and_wait(
                        1,
                        s3v_index::Encoding::ExRaBitQ4,
                        mixed(vec![
                            (0.1, 10, 0, false),
                            (0.4, 11, 1, false),
                            (0.5, 12, 2, false),
                        ]),
                    )
                    .await
                    .unwrap()
            }),
            with_global_rerank_shard(coord.clone(), 2, async {
                coord
                    .submit_and_wait(
                        2,
                        s3v_index::Encoding::ExRaBitQ4,
                        mixed(vec![(0.7, 20, 0, false), (0.8, 21, 1, false)]),
                    )
                    .await
                    .unwrap()
            }),
        );
        assert_eq!(
            r0,
            GlobalRerankSelection {
                keep: vec![0, 1],
                pruned_by_cutoff: true,
            }
        );
        assert_eq!(
            r1,
            GlobalRerankSelection {
                keep: vec![0, 1],
                pruned_by_cutoff: true,
            }
        );
        assert_eq!(
            r2,
            GlobalRerankSelection {
                keep: vec![],
                pruned_by_cutoff: true,
            }
        );
    }

    #[tokio::test]
    async fn global_rerank_cross_wave_cutoff_ignores_unresolved_and_propagates_proven() {
        let cutoff = Arc::new(GlobalApproxCutoff::new(2));

        // Wave 1 has only Unresolved candidates: must NOT seed GlobalApproxCutoff.
        let w1_cold = Arc::new(GlobalRerankCoordinator::new_with_cutoff(
            2,
            2,
            Some(Arc::clone(&cutoff)),
        ));
        let (c0, c1) = tokio::join!(
            with_global_rerank_shard(w1_cold.clone(), 0, async {
                w1_cold
                    .submit_and_wait(
                        0,
                        s3v_index::Encoding::ExRaBitQ4,
                        mixed(vec![(0.01, 1, 0, false), (0.02, 2, 1, false)]),
                    )
                    .await
                    .unwrap()
            }),
            with_global_rerank_shard(w1_cold.clone(), 1, async {
                w1_cold
                    .submit_and_wait(
                        1,
                        s3v_index::Encoding::ExRaBitQ4,
                        mixed(vec![(0.03, 3, 0, false)]),
                    )
                    .await
                    .unwrap()
            }),
        );
        assert!(!c0.pruned_by_cutoff && c0.keep == vec![0, 1]);
        assert!(!c1.pruned_by_cutoff && c1.keep == vec![0]);

        // Wave 2 establishes a ProvenMatch cutoff at 0.30.
        let w2_warm = Arc::new(GlobalRerankCoordinator::new_with_cutoff(
            2,
            2,
            Some(Arc::clone(&cutoff)),
        ));
        let _ = tokio::join!(
            with_global_rerank_shard(w2_warm.clone(), 0, async {
                w2_warm
                    .submit_and_wait(
                        0,
                        s3v_index::Encoding::ExRaBitQ4,
                        mixed(vec![(0.20, 10, 0, true), (0.80, 11, 1, false)]),
                    )
                    .await
                    .unwrap()
            }),
            with_global_rerank_shard(w2_warm.clone(), 1, async {
                w2_warm
                    .submit_and_wait(
                        1,
                        s3v_index::Encoding::ExRaBitQ4,
                        mixed(vec![(0.30, 12, 0, true)]),
                    )
                    .await
                    .unwrap()
            }),
        );

        // Wave 3 sees the ProvenMatch cutoff (0.30): keeps <= 0.30 (both proven and unresolved)
        // and prunes > 0.30 (both proven and unresolved).
        let w3 = Arc::new(GlobalRerankCoordinator::new_with_cutoff(
            2,
            2,
            Some(Arc::clone(&cutoff)),
        ));
        let (p0, p1) = tokio::join!(
            with_global_rerank_shard(w3.clone(), 0, async {
                w3.submit_and_wait(
                    0,
                    s3v_index::Encoding::ExRaBitQ4,
                    mixed(vec![(0.25, 20, 0, false), (0.60, 21, 1, false)]),
                )
                .await
                .unwrap()
            }),
            with_global_rerank_shard(w3.clone(), 1, async {
                w3.submit_and_wait(
                    1,
                    s3v_index::Encoding::ExRaBitQ4,
                    mixed(vec![(0.50, 22, 0, true)]),
                )
                .await
                .unwrap()
            }),
        );
        assert_eq!(
            p0,
            GlobalRerankSelection {
                keep: vec![0],
                pruned_by_cutoff: true,
            }
        );
        assert_eq!(
            p1,
            GlobalRerankSelection {
                keep: vec![],
                pruned_by_cutoff: true,
            }
        );
    }

    #[tokio::test]
    async fn global_rerank_quorum_watermark_preserves_unresolved_without_proven_cutoff_and_prunes_with_it()
     {
        tokio::time::pause();

        // Case A: fast shards only have Unresolved matches -> cutoff_distance is None ->
        // late straggler keeps both close and distant Unresolved rows without pruning.
        let cold_coord = Arc::new(GlobalRerankCoordinator::with_quorum_grace(
            4,
            2,
            Duration::from_millis(5),
        ));
        let (tx_a, rx_a) = tokio::sync::oneshot::channel::<()>();
        let straggler_a_coord = Arc::clone(&cold_coord);
        let straggler_a = tokio::spawn(with_global_rerank_shard(
            straggler_a_coord.clone(),
            3,
            async move {
                let _ = rx_a.await;
                straggler_a_coord
                    .submit_and_wait(
                        3,
                        s3v_index::Encoding::ExRaBitQ4,
                        mixed(vec![(0.05, 10, 0, false), (9.0, 11, 1, false)]),
                    )
                    .await
                    .unwrap()
            },
        ));
        let _ = tokio::time::timeout(Duration::from_secs(1), async {
            tokio::join!(
                with_global_rerank_shard(cold_coord.clone(), 0, async {
                    cold_coord
                        .submit_and_wait(
                            0,
                            s3v_index::Encoding::ExRaBitQ4,
                            mixed(vec![(0.1, 1, 0, false)]),
                        )
                        .await
                }),
                with_global_rerank_shard(cold_coord.clone(), 1, async {
                    cold_coord
                        .submit_and_wait(
                            1,
                            s3v_index::Encoding::ExRaBitQ4,
                            mixed(vec![(0.2, 2, 0, false)]),
                        )
                        .await
                }),
                with_global_rerank_shard(cold_coord.clone(), 2, async {
                    cold_coord
                        .submit_and_wait(
                            2,
                            s3v_index::Encoding::ExRaBitQ4,
                            mixed(vec![(0.3, 3, 0, false)]),
                        )
                        .await
                }),
            )
        })
        .await
        .expect("cold quorum releases");
        tx_a.send(()).unwrap();
        let late_a = straggler_a.await.unwrap();
        assert_eq!(
            late_a,
            GlobalRerankSelection {
                keep: vec![0, 1],
                pruned_by_cutoff: false,
            }
        );

        // Case B: fast shards have 2 ProvenMatch rows (0.2, 0.4) -> cutoff_distance = Some(0.4) ->
        // late straggler keeps <= 0.4 Unresolved and prunes > 0.4 Unresolved.
        let warm_coord = Arc::new(GlobalRerankCoordinator::with_quorum_grace(
            4,
            2,
            Duration::from_millis(5),
        ));
        let (tx_b, rx_b) = tokio::sync::oneshot::channel::<()>();
        let straggler_b_coord = Arc::clone(&warm_coord);
        let straggler_b = tokio::spawn(with_global_rerank_shard(
            straggler_b_coord.clone(),
            3,
            async move {
                let _ = rx_b.await;
                straggler_b_coord
                    .submit_and_wait(
                        3,
                        s3v_index::Encoding::ExRaBitQ4,
                        mixed(vec![
                            (0.1, 20, 0, false),
                            (0.4, 21, 1, false),
                            (0.8, 22, 2, false),
                        ]),
                    )
                    .await
                    .unwrap()
            },
        ));
        let _ = tokio::time::timeout(Duration::from_secs(1), async {
            tokio::join!(
                with_global_rerank_shard(warm_coord.clone(), 0, async {
                    warm_coord
                        .submit_and_wait(
                            0,
                            s3v_index::Encoding::ExRaBitQ4,
                            mixed(vec![(0.2, 1, 0, true)]),
                        )
                        .await
                }),
                with_global_rerank_shard(warm_coord.clone(), 1, async {
                    warm_coord
                        .submit_and_wait(
                            1,
                            s3v_index::Encoding::ExRaBitQ4,
                            mixed(vec![(0.4, 2, 0, true)]),
                        )
                        .await
                }),
                with_global_rerank_shard(warm_coord.clone(), 2, async {
                    warm_coord
                        .submit_and_wait(
                            2,
                            s3v_index::Encoding::ExRaBitQ4,
                            mixed(vec![(0.9, 3, 0, false)]),
                        )
                        .await
                }),
            )
        })
        .await
        .expect("warm quorum releases");
        tx_b.send(()).unwrap();
        let late_b = straggler_b.await.unwrap();
        assert_eq!(
            late_b,
            GlobalRerankSelection {
                keep: vec![0, 1],
                pruned_by_cutoff: true,
            }
        );
    }

    #[tokio::test]
    async fn global_rerank_filtered_preserves_equal_distance_cutoff_ties_across_cold_warm_and_waves()
     {
        tokio::time::pause();

        // Single-wave cold vs warm vs mixed: global_budget = 2, with 4 equal-distance ties at 0.50
        // plus one strictly worse candidate at 0.90.
        for (name, p0, p1, p2, expect_pruned) in [
            ("all_cold", false, false, false, false),
            ("mixed_warm_cold", true, false, false, true),
            ("all_warm", true, true, true, true),
        ] {
            let coord = Arc::new(GlobalRerankCoordinator::new_filtered_with_cutoff(
                3, 2, None,
            ));
            let (r0, r1, r2) = tokio::join!(
                with_global_rerank_shard(coord.clone(), 0, async {
                    coord
                        .submit_and_wait(
                            0,
                            s3v_index::Encoding::ExRaBitQ4,
                            mixed(vec![(0.50, 1, 0, p0), (0.50, 2, 1, p0)]),
                        )
                        .await
                        .unwrap()
                }),
                with_global_rerank_shard(coord.clone(), 1, async {
                    coord
                        .submit_and_wait(
                            1,
                            s3v_index::Encoding::ExRaBitQ4,
                            mixed(vec![(0.50, 100, 0, p1)]),
                        )
                        .await
                        .unwrap()
                }),
                with_global_rerank_shard(coord.clone(), 2, async {
                    coord
                        .submit_and_wait(
                            2,
                            s3v_index::Encoding::ExRaBitQ4,
                            mixed(vec![(0.50, 200, 0, p2), (0.90, 201, 1, p2)]),
                        )
                        .await
                        .unwrap()
                }),
            );
            assert_eq!(
                r0,
                GlobalRerankSelection {
                    keep: vec![0, 1],
                    pruned_by_cutoff: false,
                },
                "{name} r0"
            );
            assert_eq!(
                r1,
                GlobalRerankSelection {
                    keep: vec![0],
                    pruned_by_cutoff: false,
                },
                "{name} r1"
            );
            assert_eq!(
                r2,
                GlobalRerankSelection {
                    keep: if expect_pruned { vec![0] } else { vec![0, 1] },
                    pruned_by_cutoff: expect_pruned,
                },
                "{name} r2"
            );
        }

        // Cross-wave: Wave 1 establishes cutoff = 0.50 from 2 proven ties; Wave 2 has both proven
        // and unresolved 0.50 ties plus 0.90 -> all 0.50 ties survive while 0.90 is pruned!
        let shared = Arc::new(GlobalApproxCutoff::new(2));
        let w1 = Arc::new(GlobalRerankCoordinator::new_filtered_with_cutoff(
            2,
            2,
            Some(Arc::clone(&shared)),
        ));
        let _ = tokio::join!(
            with_global_rerank_shard(w1.clone(), 0, async {
                w1.submit_and_wait(
                    0,
                    s3v_index::Encoding::ExRaBitQ4,
                    mixed(vec![(0.50, 1, 0, true)]),
                )
                .await
            }),
            with_global_rerank_shard(w1.clone(), 1, async {
                w1.submit_and_wait(
                    1,
                    s3v_index::Encoding::ExRaBitQ4,
                    mixed(vec![(0.50, 2, 0, true)]),
                )
                .await
            }),
        );
        let w2 = Arc::new(GlobalRerankCoordinator::new_filtered_with_cutoff(
            2,
            2,
            Some(Arc::clone(&shared)),
        ));
        let (w2_a, w2_b) = tokio::join!(
            with_global_rerank_shard(w2.clone(), 0, async {
                w2.submit_and_wait(
                    0,
                    s3v_index::Encoding::ExRaBitQ4,
                    mixed(vec![(0.50, 50, 0, true), (0.90, 51, 1, true)]),
                )
                .await
                .unwrap()
            }),
            with_global_rerank_shard(w2.clone(), 1, async {
                w2.submit_and_wait(
                    1,
                    s3v_index::Encoding::ExRaBitQ4,
                    mixed(vec![(0.50, 60, 0, false), (0.90, 61, 1, false)]),
                )
                .await
                .unwrap()
            }),
        );
        assert_eq!(
            w2_a,
            GlobalRerankSelection {
                keep: vec![0],
                pruned_by_cutoff: true,
            }
        );
        assert_eq!(
            w2_b,
            GlobalRerankSelection {
                keep: vec![0],
                pruned_by_cutoff: true,
            }
        );

        // Quorum straggler with preserve_cutoff_ties = true: keeps all > global_budget proven ties.
        let q_coord = Arc::new(GlobalRerankCoordinator::with_quorum_grace_cutoff_and_ties(
            4,
            2,
            Duration::from_millis(5),
            None,
            true,
        ));
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        let q_coord_s = Arc::clone(&q_coord);
        let late = tokio::spawn(with_global_rerank_shard(q_coord_s.clone(), 3, async move {
            let _ = rx.await;
            q_coord_s
                .submit_and_wait(
                    3,
                    s3v_index::Encoding::ExRaBitQ4,
                    mixed(vec![
                        (0.50, 90, 0, true),
                        (0.50, 91, 1, true),
                        (0.50, 92, 2, true),
                        (0.90, 93, 3, true),
                    ]),
                )
                .await
                .unwrap()
        }));
        let _ = tokio::time::timeout(Duration::from_secs(1), async {
            tokio::join!(
                with_global_rerank_shard(q_coord.clone(), 0, async {
                    q_coord
                        .submit_and_wait(
                            0,
                            s3v_index::Encoding::ExRaBitQ4,
                            mixed(vec![(0.50, 1, 0, true)]),
                        )
                        .await
                }),
                with_global_rerank_shard(q_coord.clone(), 1, async {
                    q_coord
                        .submit_and_wait(
                            1,
                            s3v_index::Encoding::ExRaBitQ4,
                            mixed(vec![(0.50, 2, 0, true)]),
                        )
                        .await
                }),
                with_global_rerank_shard(q_coord.clone(), 2, async {
                    q_coord
                        .submit_and_wait(
                            2,
                            s3v_index::Encoding::ExRaBitQ4,
                            mixed(vec![(0.90, 3, 0, false)]),
                        )
                        .await
                }),
            )
        })
        .await
        .expect("filtered tie quorum releases");
        tx.send(()).unwrap();
        assert_eq!(
            late.await.unwrap(),
            GlobalRerankSelection {
                keep: vec![0, 1, 2],
                pruned_by_cutoff: true,
            }
        );
    }

    #[tokio::test]
    async fn global_rerank_coordinator_slot_proven_count_tracks_all_paths() {
        let cand = |dist: f64, seq: u64, idx: usize, proven: bool| GlobalRerankCandidate {
            distance: dist,
            sequence: seq,
            local_idx: idx,
            proven_match: proven,
        };

        // 1. Normal pruned wave + unproven slot + unsubmitted left slot + out-of-bounds slot.
        let coord = Arc::new(GlobalRerankCoordinator::new_filtered_with_cutoff(
            4, 1, None,
        ));
        let (sel0, sel1, sel2, ()) = tokio::join!(
            with_global_rerank_shard(coord.clone(), 0, async {
                coord
                    .submit_and_wait(
                        0,
                        s3v_index::Encoding::ExRaBitQ4,
                        vec![cand(0.1, 1, 0, true), cand(0.2, 2, 1, true)],
                    )
                    .await
                    .unwrap()
            }),
            with_global_rerank_shard(coord.clone(), 1, async {
                coord
                    .submit_and_wait(
                        1,
                        s3v_index::Encoding::ExRaBitQ4,
                        vec![
                            cand(0.8, 3, 0, true),
                            cand(0.9, 4, 1, true),
                            cand(1.0, 5, 2, false),
                        ],
                    )
                    .await
                    .unwrap()
            }),
            with_global_rerank_shard(coord.clone(), 2, async {
                coord
                    .submit_and_wait(
                        2,
                        s3v_index::Encoding::ExRaBitQ4,
                        vec![cand(0.05, 6, 0, false), cand(0.06, 7, 1, false)],
                    )
                    .await
                    .unwrap()
            }),
            with_global_rerank_shard(coord.clone(), 3, async {}),
        );
        assert_eq!(sel0.keep, vec![0]);
        assert!(sel1.keep.is_empty());
        assert_eq!(sel2.keep, vec![0, 1]);
        assert_eq!(coord.slot_proven_count(0), 2);
        assert_eq!(coord.slot_proven_count(1), 2);
        assert_eq!(coord.slot_proven_count(2), 0);
        assert_eq!(coord.slot_proven_count(3), 0);
        assert_eq!(coord.slot_proven_count(99), 0);

        // 2. Late straggler arriving after quorum_watermark still records proven count.
        let q_coord = Arc::new(GlobalRerankCoordinator::with_quorum_grace_cutoff_and_ties(
            3,
            1,
            Duration::from_millis(5),
            None,
            true,
        ));
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        let q_coord_late = Arc::clone(&q_coord);
        let late = tokio::spawn(with_global_rerank_shard(
            q_coord_late.clone(),
            2,
            async move {
                let _ = rx.await;
                q_coord_late
                    .submit_and_wait(
                        2,
                        s3v_index::Encoding::ExRaBitQ4,
                        vec![cand(0.9, 10, 0, true), cand(0.95, 11, 1, false)],
                    )
                    .await
                    .unwrap()
            },
        ));
        let _ = tokio::time::timeout(Duration::from_secs(1), async {
            tokio::join!(
                with_global_rerank_shard(q_coord.clone(), 0, async {
                    q_coord
                        .submit_and_wait(
                            0,
                            s3v_index::Encoding::ExRaBitQ4,
                            vec![cand(0.1, 1, 0, true)],
                        )
                        .await
                }),
                with_global_rerank_shard(q_coord.clone(), 1, async {
                    q_coord
                        .submit_and_wait(
                            1,
                            s3v_index::Encoding::ExRaBitQ4,
                            vec![cand(0.2, 2, 0, true)],
                        )
                        .await
                }),
            )
        })
        .await
        .expect("quorum completes");
        tx.send(()).unwrap();
        let late_sel = late.await.unwrap();
        assert!(late_sel.keep.is_empty());
        assert_eq!(q_coord.slot_proven_count(2), 1);

        // 3. skip_pruning path (e.g. global_budget == 0) still records proven count.
        let skip_coord = Arc::new(GlobalRerankCoordinator::new_filtered_with_cutoff(
            2, 0, None,
        ));
        let res = skip_coord
            .submit_and_wait(
                0,
                s3v_index::Encoding::ExRaBitQ4,
                vec![
                    cand(0.1, 1, 0, true),
                    cand(0.2, 2, 1, true),
                    cand(0.3, 3, 2, false),
                ],
            )
            .await;
        assert!(res.is_none());
        assert_eq!(skip_coord.slot_proven_count(0), 2);
        assert_eq!(skip_coord.slot_proven_count(1), 0);
    }

    #[tokio::test]
    async fn global_rerank_repeat_submit_applies_finalized_watermark_table() {
        struct Case {
            name: &'static str,
            expected_shards: usize,
            quorum_grace: Duration,
            skip_pruning: bool,
            repeat_encoding: s3v_index::Encoding,
            expected_keep: Option<Vec<usize>>,
            expected_pruned: bool,
        }

        let cand =
            |distance: f64, sequence: u64, local_idx: usize, proven: bool| GlobalRerankCandidate {
                distance,
                sequence,
                local_idx,
                proven_match: proven,
            };
        let cases = [
            Case {
                name: "normal_finalize_prunes_above_cutoff_and_keeps_ties",
                expected_shards: 2,
                quorum_grace: Duration::from_secs(5),
                skip_pruning: false,
                repeat_encoding: s3v_index::Encoding::ExRaBitQ4,
                // Default untagged constructors skip late tightening so untagged repeats
                // evaluate cleanly against the finalized 0.40 watermark.
                expected_keep: Some(vec![0, 1]),
                expected_pruned: true,
            },
            Case {
                name: "quorum_finalize_prunes_above_cutoff_and_keeps_ties",
                expected_shards: 3,
                quorum_grace: Duration::from_millis(5),
                skip_pruning: false,
                repeat_encoding: s3v_index::Encoding::ExRaBitQ4,
                expected_keep: Some(vec![0, 1]),
                expected_pruned: true,
            },
            Case {
                name: "skip_pruning_returns_none",
                expected_shards: 2,
                quorum_grace: Duration::from_secs(5),
                skip_pruning: true,
                repeat_encoding: s3v_index::Encoding::ExRaBitQ4,
                expected_keep: None,
                expected_pruned: false,
            },
            Case {
                name: "encoding_mismatch_returns_none",
                expected_shards: 2,
                quorum_grace: Duration::from_secs(5),
                skip_pruning: false,
                repeat_encoding: s3v_index::Encoding::Int8,
                expected_keep: None,
                expected_pruned: false,
            },
        ];

        for case in cases {
            let coord = Arc::new(GlobalRerankCoordinator::with_quorum_grace_cutoff_and_ties(
                case.expected_shards,
                2,
                case.quorum_grace,
                None,
                true,
            ));
            if case.skip_pruning {
                coord.inner.lock().unwrap().skip_pruning = true;
                let _ = coord
                    .submit_and_wait(
                        0,
                        s3v_index::Encoding::ExRaBitQ4,
                        vec![cand(0.20, 1, 0, true)],
                    )
                    .await;
            } else if case.quorum_grace < Duration::from_secs(1) {
                // effective_quorum(3, 0) == 2; leave slot 2 pending so quorum grace finalizes.
                let _ = tokio::join!(
                    coord.submit_and_wait(
                        0,
                        s3v_index::Encoding::ExRaBitQ4,
                        vec![cand(0.20, 1, 0, true)],
                    ),
                    coord.submit_and_wait(
                        1,
                        s3v_index::Encoding::ExRaBitQ4,
                        vec![cand(0.40, 2, 0, true)],
                    ),
                );
                assert!(coord.quorum_deadline_triggered());
            } else {
                let _ = tokio::join!(
                    coord.submit_and_wait(
                        0,
                        s3v_index::Encoding::ExRaBitQ4,
                        vec![cand(0.20, 1, 0, true)],
                    ),
                    coord.submit_and_wait(
                        1,
                        s3v_index::Encoding::ExRaBitQ4,
                        vec![cand(0.40, 2, 0, true)],
                    ),
                );
            }

            let repeat = coord
                .submit_and_wait(
                    0,
                    case.repeat_encoding,
                    vec![
                        cand(0.15, 10, 0, true),
                        cand(0.40, 11, 1, false),
                        cand(0.41, 12, 2, true),
                    ],
                )
                .await;
            match case.expected_keep {
                None => assert!(repeat.is_none(), "case '{}': expected None", case.name),
                Some(expected) => {
                    let sel = repeat
                        .unwrap_or_else(|| panic!("case '{}': expected Some selection", case.name));
                    assert_eq!(sel.keep, expected, "case '{}'", case.name);
                    assert_eq!(
                        sel.pruned_by_cutoff, case.expected_pruned,
                        "case '{}'",
                        case.name
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn global_rerank_late_and_repeat_monotonic_watermark_tightening_table() {
        let cand =
            |distance: f64, sequence: u64, local_idx: usize, proven: bool| GlobalRerankCandidate {
                distance,
                sequence,
                local_idx,
                proven_match: proven,
            };

        // 1. Initial finalize with < global_budget proven candidates (cutoff = None):
        //    repeat-slot proven candidates establish and tighten the cutoff and update GlobalApproxCutoff.
        {
            let shared = Arc::new(GlobalApproxCutoff::new(2));
            let coord = Arc::new(GlobalRerankCoordinator::with_quorum_grace_cutoff_and_ties(
                2,
                2,
                Duration::from_secs(5),
                Some(Arc::clone(&shared)),
                true,
            ));
            {
                let mut inner = coord.inner.lock().unwrap();
                inner.shard_tags[0] = 101;
                inner.shard_tags[1] = 102;
            }
            let _ = tokio::join!(
                coord.submit_and_wait(
                    0,
                    s3v_index::Encoding::ExRaBitQ4,
                    vec![cand(0.50, 1, 0, true)],
                ),
                coord.submit_and_wait(
                    1,
                    s3v_index::Encoding::ExRaBitQ4,
                    vec![cand(0.80, 2, 0, false)],
                ),
            );
            assert_eq!(
                coord
                    .inner
                    .lock()
                    .unwrap()
                    .finalized_watermark
                    .unwrap()
                    .cutoff_distance,
                None
            );
            let sel1 = coord
                .submit_and_wait(
                    0,
                    s3v_index::Encoding::ExRaBitQ4,
                    vec![
                        cand(0.20, 10, 0, true),
                        cand(0.30, 11, 1, true),
                        cand(0.45, 12, 2, false),
                        cand(0.90, 13, 3, true),
                    ],
                )
                .await
                .expect("repeat selection");
            assert_eq!(sel1.keep, vec![0, 1]);
            assert!(sel1.pruned_by_cutoff);
            assert_eq!(
                coord
                    .inner
                    .lock()
                    .unwrap()
                    .finalized_watermark
                    .unwrap()
                    .cutoff_distance,
                Some(0.30)
            );
            let shared_entries = shared.snapshot_entries_for_test();
            assert_eq!(shared_entries.len(), 2);
            assert_eq!(shared_entries[0].0, 0.20);
            assert_eq!(shared_entries[1].0, 0.30);

            let sel2 = coord
                .submit_and_wait(
                    1,
                    s3v_index::Encoding::ExRaBitQ4,
                    vec![cand(0.25, 20, 0, true), cand(0.31, 21, 1, false)],
                )
                .await
                .expect("subsequent repeat selection");
            assert_eq!(sel2.keep, vec![0]);
            assert!(sel2.pruned_by_cutoff);
            assert_eq!(
                coord
                    .inner
                    .lock()
                    .unwrap()
                    .finalized_watermark
                    .unwrap()
                    .cutoff_distance,
                Some(0.25)
            );
        }

        // 2. Late-quorum submission tightens Some(0.80) down to Some(0.20) for subsequent late/repeat submissions.
        {
            let shared = Arc::new(GlobalApproxCutoff::new(2));
            let coord = Arc::new(GlobalRerankCoordinator::with_quorum_grace_cutoff_and_ties(
                4,
                2,
                Duration::from_millis(5),
                Some(Arc::clone(&shared)),
                true,
            ));
            {
                let mut inner = coord.inner.lock().unwrap();
                inner.shard_tags[0] = 301;
                inner.shard_tags[1] = 302;
                inner.shard_tags[2] = 303;
                inner.shard_tags[3] = 304;
            }
            // effective_quorum(4, 0) == 3; slots 0,1,2 finalize at cutoff Some(0.80).
            let _ = tokio::join!(
                coord.submit_and_wait(
                    0,
                    s3v_index::Encoding::ExRaBitQ4,
                    vec![cand(0.70, 1, 0, true)],
                ),
                coord.submit_and_wait(
                    1,
                    s3v_index::Encoding::ExRaBitQ4,
                    vec![cand(0.80, 2, 0, true)],
                ),
                coord.submit_and_wait(
                    2,
                    s3v_index::Encoding::ExRaBitQ4,
                    vec![cand(0.90, 3, 0, true)],
                ),
            );
            assert!(coord.quorum_deadline_triggered());
            assert_eq!(
                coord
                    .inner
                    .lock()
                    .unwrap()
                    .quorum_watermark
                    .unwrap()
                    .cutoff_distance,
                Some(0.80)
            );
            let late = coord
                .submit_and_wait(
                    3,
                    s3v_index::Encoding::ExRaBitQ4,
                    vec![
                        cand(0.10, 4, 0, true),
                        cand(0.20, 5, 1, true),
                        cand(0.50, 6, 2, false),
                    ],
                )
                .await
                .expect("late quorum selection");
            assert_eq!(late.keep, vec![0, 1]);
            assert!(late.pruned_by_cutoff);
            assert_eq!(
                coord
                    .inner
                    .lock()
                    .unwrap()
                    .quorum_watermark
                    .unwrap()
                    .cutoff_distance,
                Some(0.20)
            );
            let repeat = coord
                .submit_and_wait(
                    0,
                    s3v_index::Encoding::ExRaBitQ4,
                    vec![cand(0.20, 7, 0, false), cand(0.21, 8, 1, false)],
                )
                .await
                .expect("repeat after late quorum tightening");
            assert_eq!(repeat.keep, vec![0]);
            assert!(repeat.pruned_by_cutoff);
        }

        // 3. Duplicate (shard_tag, sequence) repeat submissions do not inflate finalized_best or tighten cutoff.
        {
            let coord = Arc::new(GlobalRerankCoordinator::new_filtered_with_cutoff(
                2, 2, None,
            ));
            {
                let mut inner = coord.inner.lock().unwrap();
                inner.shard_tags[0] = 201;
                inner.shard_tags[1] = 202;
            }
            let _ = tokio::join!(
                coord.submit_and_wait(
                    0,
                    s3v_index::Encoding::ExRaBitQ4,
                    vec![cand(0.40, 55, 0, true)],
                ),
                coord.submit_and_wait(
                    1,
                    s3v_index::Encoding::ExRaBitQ4,
                    vec![cand(0.90, 66, 0, false)],
                ),
            );
            let dup = coord
                .submit_and_wait(
                    0,
                    s3v_index::Encoding::ExRaBitQ4,
                    vec![cand(0.40, 55, 0, true), cand(0.80, 56, 1, false)],
                )
                .await
                .expect("duplicate repeat");
            assert_eq!(dup.keep, vec![0, 1]);
            assert!(!dup.pruned_by_cutoff);
            let inner = coord.inner.lock().unwrap();
            assert_eq!(inner.finalized_best.len(), 1);
            assert_eq!(inner.finalized_watermark.unwrap().cutoff_distance, None);
        }

        // 4. Unproven candidates, NaN distances, and mismatched encodings never tighten watermark or shared cutoff.
        {
            let shared = Arc::new(GlobalApproxCutoff::new(2));
            let coord = Arc::new(GlobalRerankCoordinator::with_quorum_grace_cutoff_and_ties(
                2,
                2,
                Duration::from_secs(5),
                Some(Arc::clone(&shared)),
                true,
            ));
            {
                let mut inner = coord.inner.lock().unwrap();
                inner.shard_tags[0] = 401;
                inner.shard_tags[1] = 402;
            }
            let _ = tokio::join!(
                coord.submit_and_wait(
                    0,
                    s3v_index::Encoding::ExRaBitQ4,
                    vec![cand(0.50, 1, 0, true)],
                ),
                coord.submit_and_wait(
                    1,
                    s3v_index::Encoding::ExRaBitQ4,
                    vec![cand(0.80, 2, 0, true)],
                ),
            );
            let _ = coord
                .submit_and_wait(
                    0,
                    s3v_index::Encoding::ExRaBitQ4,
                    vec![cand(0.01, 3, 0, false), cand(f64::NAN, 4, 1, true)],
                )
                .await;
            let mismatch = coord
                .submit_and_wait(0, s3v_index::Encoding::Int8, vec![cand(0.01, 5, 0, true)])
                .await;
            assert!(mismatch.is_none());
            assert_eq!(
                coord
                    .inner
                    .lock()
                    .unwrap()
                    .finalized_watermark
                    .unwrap()
                    .cutoff_distance,
                Some(0.80)
            );
            let shared_entries = shared.snapshot_entries_for_test();
            assert_eq!(shared_entries.len(), 2);
            assert_eq!(shared_entries[0].0, 0.50);
            assert_eq!(shared_entries[1].0, 0.80);
        }

        // 5. Untagged (shard_tag == 0) repeat submissions never double-count or tighten cutoff
        //    in either tie-preservation mode.
        for preserve_ties in [true, false] {
            let coord = Arc::new(GlobalRerankCoordinator::with_quorum_grace_cutoff_and_ties(
                2,
                2,
                Duration::from_secs(5),
                None,
                preserve_ties,
            ));
            let _ = tokio::join!(
                coord.submit_and_wait(
                    0,
                    s3v_index::Encoding::ExRaBitQ4,
                    vec![cand(0.10, 1, 0, true)],
                ),
                coord.submit_and_wait(
                    1,
                    s3v_index::Encoding::ExRaBitQ4,
                    vec![cand(0.90, 9, 0, false)],
                ),
            );
            let repeat = coord
                .submit_and_wait(
                    0,
                    s3v_index::Encoding::ExRaBitQ4,
                    vec![cand(0.10, 1, 0, true), cand(0.20, 2, 1, true)],
                )
                .await
                .expect("untagged repeat selection");
            assert_eq!(repeat.keep, vec![0, 1], "preserve_ties={preserve_ties}");
            assert!(!repeat.pruned_by_cutoff, "preserve_ties={preserve_ties}");
            assert_eq!(
                coord
                    .inner
                    .lock()
                    .unwrap()
                    .finalized_watermark
                    .unwrap()
                    .cutoff_distance,
                None,
                "preserve_ties={preserve_ties}"
            );
        }
    }

    #[tokio::test]
    async fn global_approx_cutoff_snapshot_isolated_and_merge_from_deduplicates_shard_attempts() {
        let cand = |distance: f64, sequence: u64, local_idx: usize| GlobalRerankCandidate {
            distance,
            sequence,
            local_idx,
            proven_match: true,
        };
        let shard0 = IndexId {
            tenant: "t".into(),
            index: "s0".into(),
        };
        let shard1 = IndexId {
            tenant: "t".into(),
            index: "s1".into(),
        };
        let shard2 = IndexId {
            tenant: "t".into(),
            index: "s2".into(),
        };
        let shared = Arc::new(GlobalApproxCutoff::new(3));

        // Initial wave establishes (0.10, s0), (0.20, s1), (0.30, s2).
        let init_coord = Arc::new(GlobalRerankCoordinator::new_with_cutoff(
            3,
            3,
            Some(Arc::clone(&shared)),
        ));
        init_coord.set_slot_shard_id(0, &shard0);
        init_coord.set_slot_shard_id(1, &shard1);
        init_coord.set_slot_shard_id(2, &shard2);
        let _ = tokio::join!(
            with_global_rerank_shard(init_coord.clone(), 0, async {
                init_coord
                    .submit_and_wait(0, s3v_index::Encoding::ExRaBitQ4, vec![cand(0.10, 1, 0)])
                    .await
            }),
            with_global_rerank_shard(init_coord.clone(), 1, async {
                init_coord
                    .submit_and_wait(1, s3v_index::Encoding::ExRaBitQ4, vec![cand(0.20, 1, 0)])
                    .await
            }),
            with_global_rerank_shard(init_coord.clone(), 2, async {
                init_coord
                    .submit_and_wait(2, s3v_index::Encoding::ExRaBitQ4, vec![cand(0.30, 1, 0)])
                    .await
            }),
        );

        // Speculative duplicate on shard0 uses isolated cutoff snapshot: must not duplicate
        // shard0's (0.10, seq=1) candidate or drop shard2's (0.30, seq=1) cutoff slot.
        let iso = shared.snapshot_isolated();
        let dup_coord = Arc::new(GlobalRerankCoordinator::new_with_cutoff(
            1,
            3,
            Some(Arc::clone(&iso)),
        ));
        dup_coord.set_slot_shard_id(0, &shard0);
        let dup_sel = with_global_rerank_shard(dup_coord.clone(), 0, async {
            dup_coord
                .submit_and_wait(
                    0,
                    s3v_index::Encoding::ExRaBitQ4,
                    vec![cand(0.10, 1, 0), cand(0.25, 2, 1)],
                )
                .await
                .unwrap()
        })
        .await;
        assert_eq!(dup_sel.keep, vec![0, 1]);
        shared.merge_from(&iso);

        let entries: Vec<(f64, u64)> = {
            let guard = shared.inner.lock().unwrap();
            guard
                .best
                .iter()
                .map(|entry| (entry.distance, entry.sequence))
                .collect()
        };
        assert_eq!(entries, vec![(0.10, 1), (0.20, 1), (0.25, 2)]);
    }

    #[test]
    fn score_compact_frame_flags_plaintext_truncation_when_heap_full() {
        use crate::snapshot::CandidateFrame;
        use s3v_index::Encoding;
        use s3v_index::compact_candidates;
        use s3v_proto::{Document, Metric};

        let dim = 2usize;
        let center = vec![0.0_f64, 0.0];
        let docs = [
            VersionedDocument {
                sequence: 1,
                document: Document {
                    key: "k0".into(),
                    vector: vec![0.1, 0.0],
                    metadata: BTreeMap::new(),
                    text: None,
                },
            },
            VersionedDocument {
                sequence: 2,
                document: Document {
                    key: "k1".into(),
                    vector: vec![5.0, 0.0],
                    metadata: BTreeMap::new(),
                    text: None,
                },
            },
        ];
        let p0 = compact_candidates::encode(
            Encoding::Int8,
            &center,
            dim,
            std::iter::once((0u32, &docs[0])),
        )
        .unwrap();
        let p1 = compact_candidates::encode(
            Encoding::Int8,
            &center,
            dim,
            std::iter::once((0u32, &docs[1])),
        )
        .unwrap();
        let decoded0 = compact_candidates::decode_owned(&p0, Encoding::Int8, dim).unwrap();
        let query = vec![0.0_f32, 0.0];
        let prepared = crate::snapshot::PreparedVectorQuery::new(Metric::Euclidean, dim, &query);
        let changed = BTreeSet::new();
        let ctx = CompactScoreContext {
            metric: Metric::Euclidean,
            vector: &query,
            prevalidated_query_norm: Some(prepared.query_norm()),
            q_rot: None,
            cursor: 10,
            limit: 1,
            top_k: 1,
            overlay_eligible: 0,
            has_changed: false,
            changed: &changed,
            ownership: None,
            has_filter: false,
        };
        let target0 = SelectedClusterTarget {
            index: 0,
            member: 0,
            center: ClusterCenter::Shared(Arc::from(center.clone())),
            c_rot: None,
            q_rel_norm_sq: 0.0,
            local: true,
            page_count: 1,
            page_row_offset: Some(0),
            eligible_mask: None,
            eligible_mask_rows: 0,
            eligible_mask_ones: 0,
            eligible_mask_all_proven: false,
            proven_mask: None,
            proven_all_match_rows: None,
            expected_persistent_rows: None,
        };
        let target1 = SelectedClusterTarget {
            index: 1,
            member: 1,
            center: ClusterCenter::Shared(Arc::from(center)),
            c_rot: None,
            q_rel_norm_sq: 0.0,
            local: true,
            page_count: 1,
            page_row_offset: Some(0),
            eligible_mask: None,
            eligible_mask_rows: 0,
            eligible_mask_ones: 0,
            eligible_mask_all_proven: false,
            proven_mask: None,
            proven_all_match_rows: None,
            expected_persistent_rows: None,
        };
        let mut cluster_scratch = s3v_index::compact_candidates::ClusterScoringScratch::default();
        let workspace = SharedCompactWorkspaceBudget::with_capacity(
            8 * 1024 * 1024,
            Arc::new(crate::snapshot::UnitObserver),
        )
        .unwrap();
        let mut candidates = workspace.candidates(1).unwrap();
        let mut cutoff = f64::INFINITY;
        let mut truncated = false;
        let mut masked_skipped = 0usize;
        let mut scorer0 = cluster_scratch
            .prepare(
                Encoding::Int8,
                dim,
                target0.center.as_deref(),
                ctx.metric,
                ctx.vector,
                ctx.prevalidated_query_norm,
                ctx.q_rot,
                None,
                Some(target0.q_rel_norm_sq),
                None,
            )
            .unwrap();
        let e0 = score_compact_frame(
            &ctx,
            &target0,
            &CandidateFrame::from_decoded(&decoded0),
            &mut scorer0,
            &mut cutoff,
            &mut candidates,
            &mut truncated,
            &mut masked_skipped,
            &[],
            &[],
            false,
        )
        .unwrap()
        .eligible;
        assert!(e0);
        assert!(!truncated);
        assert_eq!(masked_skipped, 0);

        // Plaintext frame whose row exceeds cutoff with empty `changed` must still mark
        // `candidates_truncated = true` when the heap is already full.
        let mut scorer1 = cluster_scratch
            .prepare(
                Encoding::Int8,
                dim,
                target1.center.as_deref(),
                ctx.metric,
                ctx.vector,
                ctx.prevalidated_query_norm,
                ctx.q_rot,
                None,
                Some(target1.q_rel_norm_sq),
                None,
            )
            .unwrap();
        let e1 = score_compact_frame(
            &ctx,
            &target1,
            &CandidateFrame::from_plaintext(&p1, Encoding::Int8),
            &mut scorer1,
            &mut cutoff,
            &mut candidates,
            &mut truncated,
            &mut masked_skipped,
            &[],
            &[],
            false,
        )
        .unwrap()
        .eligible;
        assert!(e1);
        assert!(truncated);
        assert_eq!(masked_skipped, 0);
    }

    #[test]
    fn score_compact_frame_mask_row_mismatch_falls_back_to_unresolved() {
        use crate::snapshot::CandidateFrame;
        use s3v_index::Encoding;
        use s3v_index::compact_candidates;
        use s3v_proto::{Document, Metric};

        let dim = 2usize;
        let center = vec![0.0_f64, 0.0];
        let doc0 = VersionedDocument {
            sequence: 1,
            document: Document {
                key: "k-mismatch-0".into(),
                vector: vec![0.1, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        };
        let doc1 = VersionedDocument {
            sequence: 2,
            document: Document {
                key: "k-mismatch-1".into(),
                vector: vec![0.2, 0.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        };
        let payload = compact_candidates::encode(
            Encoding::Int8,
            &center,
            dim,
            [(0u32, &doc0), (1u32, &doc1)],
        )
        .unwrap();
        let decoded = compact_candidates::decode_owned(&payload, Encoding::Int8, dim).unwrap();
        let query = vec![0.0_f32, 0.0];
        let prepared = crate::snapshot::PreparedVectorQuery::new(Metric::Euclidean, dim, &query);
        let changed = BTreeSet::new();
        let ctx = CompactScoreContext {
            metric: Metric::Euclidean,
            vector: &query,
            prevalidated_query_norm: Some(prepared.query_norm()),
            q_rot: None,
            cursor: 10,
            limit: 4,
            top_k: 2,
            overlay_eligible: 0,
            has_changed: false,
            changed: &changed,
            ownership: None,
            has_filter: true,
        };
        let target = SelectedClusterTarget {
            index: 0,
            member: 0,
            center: ClusterCenter::Shared(Arc::from(center)),
            c_rot: None,
            q_rel_norm_sq: 0.0,
            local: true,
            page_count: 2,
            page_row_offset: Some(0),
            eligible_mask: Some(0..1),
            eligible_mask_rows: 99,
            eligible_mask_ones: 1,
            eligible_mask_all_proven: true,
            proven_mask: None,
            proven_all_match_rows: None,
            expected_persistent_rows: None,
        };
        let mut cluster_scratch = s3v_index::compact_candidates::ClusterScoringScratch::default();
        let workspace = SharedCompactWorkspaceBudget::with_capacity(
            8 * 1024 * 1024,
            Arc::new(crate::snapshot::UnitObserver),
        )
        .unwrap();
        let mut candidates = workspace.candidates(4).unwrap();
        let mut cutoff = f64::INFINITY;
        let mut truncated = false;
        let mut masked_skipped = 0usize;
        let mut scorer = cluster_scratch
            .prepare(
                Encoding::Int8,
                dim,
                target.center.as_deref(),
                ctx.metric,
                ctx.vector,
                ctx.prevalidated_query_norm,
                ctx.q_rot,
                None,
                Some(target.q_rel_norm_sq),
                None,
            )
            .unwrap();
        let eligible_mask_words = [1u64];
        let scored = score_compact_frame(
            &ctx,
            &target,
            &CandidateFrame::from_decoded(&decoded),
            &mut scorer,
            &mut cutoff,
            &mut candidates,
            &mut truncated,
            &mut masked_skipped,
            &eligible_mask_words,
            &[],
            true,
        )
        .unwrap();
        assert!(scored.eligible);
        assert_eq!(
            scored.scored_rows, 2,
            "mask length mismatch must count the full frame actually scored rather than stale eligible_mask_ones"
        );
        let emitted = candidates.into_parts().0.into_vec();
        assert_eq!(emitted.len(), 2);
        assert!(
            emitted.iter().all(|c| !c.proven_filter_match()),
            "mask length mismatch must fall back to unresolved"
        );
        let collector = Arc::new(crate::snapshot::QueryExplainCollector::new());
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        rt.block_on(crate::snapshot::explain::scope(
            Arc::clone(&collector),
            async {
                crate::snapshot::explain::record_scored_rows(scored.scored_rows);
            },
        ));
        assert_eq!(collector.finish().observed.scored_rows, 2);
    }

    #[test]
    fn score_compact_frame_valid_mask_excludes_wal_changed_and_non_owned_rows() {
        use crate::snapshot::{CandidateFrame, ShardKeyOwnership};
        use s3v_format::VirtualPartitionMap;
        use s3v_index::{Encoding, compact_candidates};
        use s3v_proto::{Document, Metric};

        let dim = 2usize;
        let center = vec![0.0_f64, 0.0];
        let docs = [
            VersionedDocument {
                sequence: 1,
                document: Document {
                    key: "k-owned".into(),
                    vector: vec![0.1, 0.0],
                    metadata: BTreeMap::new(),
                    text: None,
                },
            },
            VersionedDocument {
                sequence: 2,
                document: Document {
                    key: "k-other".into(),
                    vector: vec![0.2, 0.0],
                    metadata: BTreeMap::new(),
                    text: None,
                },
            },
        ];
        let payload = compact_candidates::encode(
            Encoding::Int8,
            &center,
            dim,
            [(0u32, &docs[0]), (1u32, &docs[1])],
        )
        .unwrap();
        let decoded = compact_candidates::decode_owned(&payload, Encoding::Int8, dim).unwrap();
        let query = vec![0.0_f32, 0.0];
        let prepared = crate::snapshot::PreparedVectorQuery::new(Metric::Euclidean, dim, &query);
        let target = SelectedClusterTarget {
            index: 0,
            member: 0,
            center: ClusterCenter::Shared(Arc::from(center)),
            c_rot: None,
            q_rel_norm_sq: 0.0,
            local: true,
            page_count: 2,
            page_row_offset: Some(0),
            eligible_mask: Some(0..1),
            eligible_mask_rows: 2,
            eligible_mask_ones: 2,
            eligible_mask_all_proven: true,
            proven_mask: None,
            proven_all_match_rows: None,
            expected_persistent_rows: None,
        };
        let mask_words = [0b11_u64];

        // Find a 2-shard virtual partition map that places k-owned and k-other on distinct shards.
        let mut pmap =
            VirtualPartitionMap::uniform(2, 64, s3v_format::ShardRouting::KeyHash).unwrap();
        let mut owner_shard = pmap.shard_for_key("k-owned");
        let mut other_shard = pmap.shard_for_key("k-other");
        if owner_shard == other_shard {
            let p_other = pmap.virtual_partition_for_key("k-other");
            let alt = ((owner_shard + 1) % 2) as u16;
            let mut next_owners = pmap.owners().to_vec();
            next_owners[p_other] = alt;
            pmap = VirtualPartitionMap::from_parts(
                2,
                2,
                2,
                s3v_format::ShardRouting::KeyHash,
                next_owners,
            )
            .unwrap();
            owner_shard = pmap.shard_for_key("k-owned");
            other_shard = pmap.shard_for_key("k-other");
        }
        assert_ne!(owner_shard, other_shard);
        let ownership = ShardKeyOwnership::new(Arc::new(pmap), owner_shard);

        let changed_one = BTreeSet::from(["k-other".to_owned()]);
        let changed_both = BTreeSet::from(["k-owned".to_owned(), "k-other".to_owned()]);
        let empty = BTreeSet::new();
        for (name, changed, owner, expected_scored) in [
            ("wal_changed_one", &changed_one, None, 1u64),
            ("ownership_excludes_one", &empty, Some(&ownership), 1u64),
            ("all_masked_excluded", &changed_both, None, 0u64),
        ] {
            let ctx = CompactScoreContext {
                metric: Metric::Euclidean,
                vector: &query,
                prevalidated_query_norm: Some(prepared.query_norm()),
                q_rot: None,
                cursor: 10,
                limit: 4,
                top_k: 2,
                overlay_eligible: 0,
                has_changed: true,
                changed,
                ownership: owner,
                has_filter: true,
            };
            let mut cluster_scratch =
                s3v_index::compact_candidates::ClusterScoringScratch::default();
            let workspace = SharedCompactWorkspaceBudget::with_capacity(
                8 * 1024 * 1024,
                Arc::new(crate::snapshot::UnitObserver),
            )
            .unwrap();
            let mut candidates = workspace.candidates(4).unwrap();
            let mut cutoff = f64::INFINITY;
            let mut truncated = false;
            let mut masked_skipped = 0usize;
            let mut scorer = cluster_scratch
                .prepare(
                    Encoding::Int8,
                    dim,
                    target.center.as_deref(),
                    ctx.metric,
                    ctx.vector,
                    ctx.prevalidated_query_norm,
                    ctx.q_rot,
                    None,
                    Some(target.q_rel_norm_sq),
                    None,
                )
                .unwrap();
            let scored = score_compact_frame(
                &ctx,
                &target,
                &CandidateFrame::from_decoded(&decoded),
                &mut scorer,
                &mut cutoff,
                &mut candidates,
                &mut truncated,
                &mut masked_skipped,
                &mask_words,
                &[],
                true,
            )
            .unwrap();
            assert_eq!(
                scored.scored_rows, expected_scored,
                "case {name}: valid mask must exclude skipped rows from scored_rows"
            );
        }

        // Exercise every distinct scoring-order contract:
        // - Plaintext masked Int8 computes distance before checking exclusion (2).
        // - Decoded unmasked Int8 computes distance before checking exclusion (2).
        // - Decoded masked ExRaBitQ4 at dim=2 uses NibbleF32 pre-exclusion (1).
        // - Decoded masked ExRaBitQ4 at dim=256 uses BitPlane post-exclusion on x86_64 and ARM64 (2).
        let unmasked_target = SelectedClusterTarget {
            index: target.index,
            member: target.member,
            center: ClusterCenter::Shared(Arc::from(target.center.as_deref().unwrap())),
            c_rot: None,
            q_rel_norm_sq: target.q_rel_norm_sq,
            local: target.local,
            page_count: target.page_count,
            page_row_offset: target.page_row_offset,
            eligible_mask: None,
            eligible_mask_rows: 0,
            eligible_mask_ones: 0,
            eligible_mask_all_proven: false,
            proven_mask: None,
            proven_all_match_rows: None,
            expected_persistent_rows: None,
        };
        let exrabitq_payload = compact_candidates::encode(
            Encoding::ExRaBitQ4,
            target.center.as_deref().unwrap(),
            dim,
            [(0u32, &docs[0]), (1u32, &docs[1])],
        )
        .unwrap();
        let exrabitq_decoded =
            compact_candidates::decode_owned(&exrabitq_payload, Encoding::ExRaBitQ4, dim).unwrap();
        let bp_dim = 256usize;
        let bp_center = vec![0.0_f64; bp_dim];
        let bp_query = vec![0.0_f32; bp_dim];
        let bp_prepared =
            crate::snapshot::PreparedVectorQuery::new(Metric::Euclidean, bp_dim, &bp_query);
        let mut bp_vec_a = vec![0.0_f32; bp_dim];
        let mut bp_vec_b = vec![0.0_f32; bp_dim];
        bp_vec_a[0] = 0.1;
        bp_vec_b[0] = 0.2;
        let bp_docs = [
            VersionedDocument {
                sequence: 1,
                document: Document {
                    key: "k-owned".into(),
                    vector: bp_vec_a,
                    metadata: BTreeMap::new(),
                    text: None,
                },
            },
            VersionedDocument {
                sequence: 2,
                document: Document {
                    key: "k-other".into(),
                    vector: bp_vec_b,
                    metadata: BTreeMap::new(),
                    text: None,
                },
            },
        ];
        let bp_payload = compact_candidates::encode(
            Encoding::ExRaBitQ4,
            &bp_center,
            bp_dim,
            [(0u32, &bp_docs[0]), (1u32, &bp_docs[1])],
        )
        .unwrap();
        let bp_decoded =
            compact_candidates::decode_owned(&bp_payload, Encoding::ExRaBitQ4, bp_dim).unwrap();
        let bp_target = SelectedClusterTarget {
            index: 0,
            member: 0,
            center: ClusterCenter::Shared(Arc::from(bp_center)),
            c_rot: None,
            q_rel_norm_sq: 0.0,
            local: true,
            page_count: 2,
            page_row_offset: Some(0),
            eligible_mask: Some(0..1),
            eligible_mask_rows: 2,
            eligible_mask_ones: 2,
            eligible_mask_all_proven: true,
            proven_mask: None,
            proven_all_match_rows: None,
            expected_persistent_rows: None,
        };
        for (
            name,
            encoding,
            frame_dim,
            frame_query,
            frame_prepared,
            frame,
            frame_target,
            words,
            expected_scored,
        ) in [
            (
                "plaintext_masked_int8",
                Encoding::Int8,
                dim,
                &query,
                &prepared,
                CandidateFrame::from_plaintext(&payload, Encoding::Int8),
                &target,
                &mask_words[..],
                2u64,
            ),
            (
                "decoded_unmasked_int8",
                Encoding::Int8,
                dim,
                &query,
                &prepared,
                CandidateFrame::from_decoded(&decoded),
                &unmasked_target,
                &[][..],
                2u64,
            ),
            (
                "decoded_masked_exrabitq4_nibble",
                Encoding::ExRaBitQ4,
                dim,
                &query,
                &prepared,
                CandidateFrame::from_decoded(&exrabitq_decoded),
                &target,
                &mask_words[..],
                1u64,
            ),
            (
                "decoded_masked_exrabitq4_bitplane",
                Encoding::ExRaBitQ4,
                bp_dim,
                &bp_query,
                &bp_prepared,
                CandidateFrame::from_decoded(&bp_decoded),
                &bp_target,
                &mask_words[..],
                2u64,
            ),
        ] {
            let ctx = CompactScoreContext {
                metric: Metric::Euclidean,
                vector: frame_query,
                prevalidated_query_norm: Some(frame_prepared.query_norm()),
                q_rot: None,
                cursor: 10,
                limit: 4,
                top_k: 2,
                overlay_eligible: 0,
                has_changed: true,
                changed: &changed_one,
                ownership: None,
                has_filter: true,
            };
            let mut cluster_scratch =
                s3v_index::compact_candidates::ClusterScoringScratch::default();
            let workspace = SharedCompactWorkspaceBudget::with_capacity(
                8 * 1024 * 1024,
                Arc::new(crate::snapshot::UnitObserver),
            )
            .unwrap();
            let mut candidates = workspace.candidates(4).unwrap();
            let mut cutoff = f64::INFINITY;
            let mut truncated = false;
            let mut masked_skipped = 0usize;
            let mut scorer = cluster_scratch
                .prepare(
                    encoding,
                    frame_dim,
                    frame_target.center.as_deref(),
                    ctx.metric,
                    ctx.vector,
                    ctx.prevalidated_query_norm,
                    ctx.q_rot,
                    None,
                    Some(frame_target.q_rel_norm_sq),
                    None,
                )
                .unwrap();
            let scored = score_compact_frame(
                &ctx,
                frame_target,
                &frame,
                &mut scorer,
                &mut cutoff,
                &mut candidates,
                &mut truncated,
                &mut masked_skipped,
                words,
                &[],
                true,
            )
            .unwrap();
            assert_eq!(
                scored.scored_rows, expected_scored,
                "case {name}: scored_rows must match dispatched kernel distance count"
            );
        }
    }

    #[test]
    fn compact_cluster_partial_selection_matches_full_sort_with_ties_and_expansion() {
        let distances = [0.75_f64, 0.25, 0.5, 0.25, 0.9, 0.5, 0.1, 0.5, 0.25];
        let clusters: Vec<s3v_index::centroid_blocks::Cluster> = distances
            .iter()
            .enumerate()
            .map(|(idx, _)| s3v_index::centroid_blocks::Cluster {
                center: vec![idx as f64],
                pages: Vec::new(),
                encoding: Some(s3v_index::Encoding::RaBitQ),
                rerank_pages: Vec::new(),
                filter_terms: None,
                filter_hints: None,
                colocated_rerank: false,
                columnar_rerank_meta: Vec::new(),
                posting_row_offsets: Vec::new(),
                rerank_range_descriptors: Vec::new(),
            })
            .collect();
        let make_ranked = || distances.iter().copied().enumerate().collect::<Vec<_>>();

        let mut expected = make_ranked();
        expected.sort_by_key(|a| a.1.to_bits());
        let expected_pairs: Vec<(usize, u64)> =
            expected.iter().map(|(i, d)| (*i, d.to_bits())).collect();

        for partial_probes in [
            None,
            Some(0),
            Some(1),
            Some(2),
            Some(3),
            Some(5),
            Some(clusters.len() - 1),
            Some(clusters.len()),
            Some(clusters.len() + 3),
        ] {
            let mut ranked = make_ranked();
            let mut sorted_prefix = prepare_ranked_clusters(&mut ranked, partial_probes);
            let prefix_pairs: Vec<(usize, u64)> = ranked[..sorted_prefix]
                .iter()
                .map(|(i, d)| (*i, d.to_bits()))
                .collect();
            assert_eq!(
                prefix_pairs,
                expected_pairs[..sorted_prefix],
                "prefix mismatch for partial_probes={partial_probes:?}"
            );

            // Simulate empty-cluster expansion past `sorted_prefix`.
            let expand_end = (sorted_prefix + 1).min(ranked.len());
            if expand_end > sorted_prefix {
                ranked[sorted_prefix..].sort_by(cmp_ranked_cluster);
                sorted_prefix = ranked.len();
            }
            assert_eq!(sorted_prefix, ranked.len());
            let full_pairs: Vec<(usize, u64)> =
                ranked.iter().map(|(i, d)| (*i, d.to_bits())).collect();
            assert_eq!(
                full_pairs, expected_pairs,
                "expanded full order mismatch for partial_probes={partial_probes:?}"
            );
        }
    }
}

#[cfg(test)]
mod compact_candidate_tests {
    use super::*;

    fn candidate(
        distance: f64,
        key: &str,
        cluster: Option<usize>,
        ordinal: u16,
        sequence: u64,
    ) -> CompactCandidate {
        CompactCandidate {
            distance,
            key: CandidateKey::from_str(key),
            cluster_row: CLUSTER_ROW_NONE,
            ordinal,
            cluster: CompactCandidate::from_cluster(cluster).expect("test cluster fits in u16"),
            sequence,
        }
    }

    #[test]
    fn compact_candidate_layout_is_at_most_72_bytes_and_round_trips_cluster() {
        assert_eq!(
            size_of::<CandidateKey>(),
            48,
            "expected CandidateKey == 48 bytes, got {}",
            size_of::<CandidateKey>()
        );
        assert!(
            size_of::<CompactCandidate>() <= 72,
            "expected CompactCandidate <= 72 bytes, got {}",
            size_of::<CompactCandidate>()
        );
        assert_eq!(CompactCandidate::from_cluster(None).unwrap(), CLUSTER_NONE);
        assert!(CompactCandidate::from_cluster(Some(CLUSTER_NONE as usize)).is_err());
        assert!(CompactCandidate::from_cluster(Some(usize::from(u16::MAX) + 1)).is_err());
        for cluster in [None, Some(0), Some(1), Some(CLUSTER_NONE as usize - 1)] {
            let item = candidate(0.5, "doc", cluster, 7, 9);
            assert_eq!(item.cluster(), cluster);
            assert_eq!(item.cluster_row(), None);
            assert!(!item.proven_filter_match());
        }
        let max_valid_row = CLUSTER_ROW_NONE_VALUE - 1;
        for (row, proven_match, expected_row) in [
            (Some(0), false, Some(0)),
            (Some(42), true, Some(42)),
            (Some(max_valid_row), true, Some(max_valid_row)),
            (Some(CLUSTER_ROW_NONE_VALUE), true, None),
            (Some(u32::MAX), true, None),
            (None, true, None),
        ] {
            let mut packed = candidate(0.25, "packed", Some(1), 2, 3);
            packed.cluster_row = CompactCandidate::pack_cluster_row(row, proven_match);
            assert_eq!(packed.cluster_row(), expected_row);
            assert_eq!(packed.proven_filter_match(), proven_match);
        }

        let mut heap = CompactCandidateHeap::with_capacity(2);
        assert!(heap.push_or_replace(2, candidate(5.0, "a", Some(0), 1, 1)));
        assert!(heap.push_or_replace(2, candidate(4.0, "b", Some(0), 2, 2)));
        heap.replace_worst_fields(3.0, "c", Some(11), true, 3, 0, 3);
        let vec_after_up = heap.into_vec();
        let c_entry = vec_after_up.iter().find(|c| c.key.as_str() == "c").unwrap();
        assert!(c_entry.proven_filter_match());
        assert_eq!(c_entry.cluster_row(), Some(11));

        let mut flip_heap = CompactCandidateHeap::with_capacity(1);
        let mut proven_cand = candidate(5.0, "p", Some(0), 1, 1);
        proven_cand.cluster_row = CompactCandidate::pack_cluster_row(Some(9), true);
        assert!(flip_heap.push_or_replace(1, proven_cand));
        flip_heap.replace_worst_fields(2.0, "u", Some(12), false, 2, 0, 2);
        let flipped = flip_heap.into_vec();
        assert!(!flipped[0].proven_filter_match());
        assert_eq!(flipped[0].cluster_row(), Some(12));
    }

    #[test]
    fn candidate_key_round_trips_and_assign_transitions() {
        let uuid36 = "550e8400-e29b-41d4-a716-446655440000";
        assert_eq!(uuid36.len(), 36);
        let bench40 = "s255__bulk-000000000000002a-000000000000";
        assert_eq!(bench40.len(), 40);
        let k46 = "a".repeat(46);
        let k47 = "b".repeat(47);
        let utf8_inline = format!("{}ab", "🦀".repeat(11)); // 11 * 4 + 2 = 46 bytes
        let utf8_heap = "🦀".repeat(12); // 48 bytes

        for (raw, expect_inline) in [
            ("", true),
            ("x", true),
            (uuid36, true),
            (bench40, true),
            (k46.as_str(), true),
            (k47.as_str(), false),
            (utf8_inline.as_str(), true),
            (utf8_heap.as_str(), false),
        ] {
            let key = CandidateKey::from_str(raw);
            assert_eq!(matches!(key, CandidateKey::Inline { .. }), expect_inline);
            assert_eq!(key.as_str(), raw);
            let cloned = key.clone();
            assert_eq!(cloned, key);
            assert_eq!(cloned.as_str(), raw);
            assert_eq!(key.into_string(), raw);
        }

        // Inline -> Inline (shrink and grow without leaking stale tail bytes)
        let mut key = CandidateKey::from_str(&k46);
        assert!(matches!(key, CandidateKey::Inline { .. }));
        key.assign("short");
        assert!(matches!(key, CandidateKey::Inline { .. }));
        assert_eq!(key.as_str(), "short");
        assert_eq!(key, CandidateKey::from_str("short"));
        key.assign(uuid36);
        assert!(matches!(key, CandidateKey::Inline { .. }));
        assert_eq!(key.as_str(), uuid36);
        key.assign(bench40);
        assert!(matches!(key, CandidateKey::Inline { .. }));
        assert_eq!(key.as_str(), bench40);
        key.assign(&utf8_inline);
        assert!(matches!(key, CandidateKey::Inline { .. }));
        assert_eq!(key.as_str(), utf8_inline);
        key.assign("");
        assert!(matches!(key, CandidateKey::Inline { .. }));
        assert_eq!(key.as_str(), "");

        // Inline -> Heap
        key.assign(&k47);
        assert!(matches!(key, CandidateKey::Heap(_)));
        assert_eq!(key.as_str(), k47);
        assert_eq!(key.clone().into_string(), k47);

        // Heap -> Heap
        key.assign(&utf8_heap);
        assert!(matches!(key, CandidateKey::Heap(_)));
        assert_eq!(key.as_str(), utf8_heap);

        // Heap -> Inline (46B and 36B UUID)
        key.assign(&k46);
        assert!(matches!(key, CandidateKey::Inline { .. }));
        assert_eq!(key.as_str(), k46);
        assert_eq!(key.clone().into_string(), k46);
        key.assign(uuid36);
        assert!(matches!(key, CandidateKey::Inline { .. }));
        assert_eq!(key.as_str(), uuid36);

        // Ordering across Inline and Heap variants matches &str ordering
        let ordered = [
            "",
            uuid36,
            "a",
            "aa",
            &k46,
            &k47,
            bench40,
            &utf8_inline,
            &utf8_heap,
        ];
        for (i, lhs_raw) in ordered.iter().enumerate() {
            let lhs = CandidateKey::from_str(lhs_raw);
            for (j, rhs_raw) in ordered.iter().enumerate() {
                let rhs = CandidateKey::from_str(rhs_raw);
                assert_eq!(lhs.cmp(&rhs), lhs_raw.cmp(rhs_raw), "pair ({i}, {j})");
                assert_eq!(lhs == rhs, lhs_raw == rhs_raw, "eq ({i}, {j})");
            }
        }
    }

    #[test]
    fn compact_candidate_ord_preserves_exact_deterministic_tie_breaking() {
        let ordered = [
            candidate(-0.0, "a", None, 0, 0),
            candidate(0.0, "a", None, 0, 0),
            candidate(0.0, "a", None, 0, 1),
            candidate(0.0, "a", None, 1, 0),
            candidate(0.0, "a", Some(0), 0, 0),
            candidate(0.0, "a", Some(1), 0, 0),
            candidate(0.0, "b", None, 0, 0),
        ];
        for (i, lhs) in ordered.iter().enumerate() {
            assert_eq!(lhs.cmp(lhs), std::cmp::Ordering::Equal);
            assert!(lhs == lhs);
            for (j, rhs) in ordered.iter().enumerate() {
                let expected = i.cmp(&j);
                assert_eq!(lhs.cmp(rhs), expected, "pair ({i}, {j})");
                assert_eq!(lhs.partial_cmp(rhs), Some(expected), "pair ({i}, {j})");
                assert_eq!(lhs == rhs, expected.is_eq(), "pair ({i}, {j})");
            }
        }
    }

    #[test]
    fn candidate_beats_worst_preserves_exact_tie_break_and_signed_zero() {
        let worst = candidate(1.0, "m", Some(1), 2, 10);
        assert!(!candidate_beats_worst(&worst, 1.5, "a"));
        assert!(!candidate_beats_worst(&worst, 1.0, "z"));
        assert!(!candidate_beats_worst(&worst, 1.0, "m"));
        assert!(candidate_beats_worst(&worst, 1.0, "a"));
        assert!(candidate_beats_worst(&worst, 0.5, "z"));

        let pos_zero = candidate(0.0, "a", None, 0, 1);
        assert!(candidate_beats_worst(&pos_zero, -0.0, "z"));
        assert!(!candidate_beats_worst(&pos_zero, 0.0, "a"));

        let neg_zero = candidate(-0.0, "m", None, 0, 1);
        assert!(!candidate_beats_worst(&neg_zero, 0.0, "a"));
        assert!(candidate_beats_worst(&neg_zero, -0.0, "a"));
    }

    #[test]
    fn compact_candidate_heap_matches_binary_heap_across_ties_signed_zero_nan_and_eviction() {
        use std::collections::BinaryHeap;

        assert_eq!(size_of::<HeapEntry>(), 16);
        assert_eq!(size_of::<HeapEntry>(), size_of::<(f64, u32)>());

        let mut empty = CompactCandidateHeap::with_capacity(4);
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.peek_distance(), None);
        assert!(empty.peek().is_none());
        assert!(!empty.push_or_replace(0, candidate(1.0, "zero", None, 0, 1)));
        assert!(empty.is_empty());
        assert!(empty.into_vec().is_empty());

        let long_a = format!("{}-a", "x".repeat(48));
        let long_b = format!("{}-b", "x".repeat(48));
        let neg_nan = f64::from_bits(0xfff8_0000_0000_0001);
        let pos_nan = f64::NAN;

        let tie_inputs = vec![
            candidate(0.5, "m", Some(1), 2, 10),
            candidate(0.5, "m", Some(1), 2, 5),
            candidate(0.5, "m", Some(1), 1, 99),
            candidate(0.5, "m", Some(0), 9, 99),
            candidate(0.5, "m", None, 9, 99),
            candidate(0.5, "a", Some(5), 5, 5),
            candidate(0.5, &long_b, None, 0, 1),
            candidate(0.5, &long_a, None, 0, 2),
        ];

        let signed_zero_inputs = vec![
            candidate(0.0, "a", None, 0, 1),
            candidate(-0.0, "z", Some(3), 7, 9),
            candidate(0.0, "b", None, 0, 2),
            candidate(-0.0, "a", None, 0, 1),
            candidate(-0.0, "a", None, 0, 0),
            candidate(0.0, "a", None, 0, 0),
        ];

        let nan_inputs = vec![
            candidate(pos_nan, "pnan-b", None, 0, 2),
            candidate(f64::INFINITY, "inf", None, 0, 1),
            candidate(1.0, "one", None, 0, 1),
            candidate(pos_nan, "pnan-a", None, 0, 1),
            candidate(-1.0, "neg-one", None, 0, 1),
            candidate(f64::NEG_INFINITY, "ninf", None, 0, 1),
            candidate(neg_nan, "nnan-b", None, 0, 2),
            candidate(neg_nan, "nnan-a", None, 0, 1),
        ];

        let duplicate_inputs = vec![
            candidate(1.0, "dup", Some(1), 1, 1),
            candidate(1.0, "dup", Some(1), 1, 1),
            candidate(1.0, "dup", Some(1), 1, 1),
            candidate(0.5, "dup-low", None, 0, 2),
            candidate(1.0, "dup", Some(1), 1, 1),
            candidate(0.5, "dup-low", None, 0, 2),
            candidate(-0.0, "dup-zero", None, 0, 3),
            candidate(-0.0, "dup-zero", None, 0, 3),
        ];

        let mut prng_inputs = Vec::new();
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let dist_pool = [
            -2.5,
            -0.0,
            0.0,
            0.25,
            0.25,
            1.0,
            pos_nan,
            neg_nan,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for step in 0..200u64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let dist = dist_pool[((seed >> 32) as usize) % dist_pool.len()];
            let key = if (seed & 1) == 0 {
                format!("k-{}", (seed >> 8) % 12)
            } else {
                format!("{}-{}", "p".repeat(48), (seed >> 8) % 12)
            };
            let cluster = match (seed >> 16) % 4 {
                0 => None,
                v => Some(v as usize - 1),
            };
            let ordinal = ((seed >> 20) % 5) as u16;
            let seq = (step / 3) + ((seed >> 24) % 4);
            prng_inputs.push(candidate(dist, &key, cluster, ordinal, seq));
        }

        let cases: &[(&str, usize, &[CompactCandidate])] = &[
            ("ties_limit_1", 1, &tie_inputs),
            ("ties_limit_3", 3, &tie_inputs),
            ("ties_limit_5", 5, &tie_inputs),
            ("signed_zero_limit_1", 1, &signed_zero_inputs),
            ("signed_zero_limit_3", 3, &signed_zero_inputs),
            ("nan_limit_1", 1, &nan_inputs),
            ("nan_limit_3", 3, &nan_inputs),
            ("nan_limit_6", 6, &nan_inputs),
            ("duplicates_limit_2", 2, &duplicate_inputs),
            ("duplicates_limit_4", 4, &duplicate_inputs),
            ("prng_limit_1", 1, &prng_inputs),
            ("prng_limit_4", 4, &prng_inputs),
            ("prng_limit_16", 16, &prng_inputs),
        ];

        let snapshot_key = |c: &CompactCandidate| {
            (
                c.distance.to_bits(),
                c.key.as_str().to_owned(),
                c.cluster(),
                c.ordinal,
                c.sequence,
            )
        };

        for &(name, limit, inputs) in cases {
            let mut heap = CompactCandidateHeap::with_capacity(limit);
            let mut ref_heap: BinaryHeap<CompactCandidate> = BinaryHeap::with_capacity(limit);

            for (step, item) in inputs.iter().enumerate() {
                let inserted_fast = heap.push_or_replace(limit, item.clone());
                let inserted_ref = if ref_heap.len() < limit {
                    ref_heap.push(item.clone());
                    true
                } else if let Some(mut worst) = ref_heap.peek_mut() {
                    if item < &*worst {
                        *worst = item.clone();
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                assert_eq!(inserted_fast, inserted_ref, "{name} step {step} inserted");
                assert_eq!(heap.len(), ref_heap.len(), "{name} step {step} len");
                assert_eq!(
                    heap.is_empty(),
                    ref_heap.is_empty(),
                    "{name} step {step} empty"
                );
                assert_eq!(
                    heap.peek_distance().map(f64::to_bits),
                    ref_heap.peek().map(|c| c.distance.to_bits()),
                    "{name} step {step} peek_distance"
                );
                assert_eq!(
                    heap.peek().map(snapshot_key),
                    ref_heap.peek().map(snapshot_key),
                    "{name} step {step} peek"
                );
            }

            let mut got = heap.into_vec();
            got.sort();
            let mut expected = ref_heap.into_vec();
            expected.sort();
            let got_keys: Vec<_> = got.iter().map(snapshot_key).collect();
            let expected_keys: Vec<_> = expected.iter().map(snapshot_key).collect();
            assert_eq!(got_keys, expected_keys, "{name} final sorted set");
        }

        // Verify clear() resets state cleanly for subsequent reuse and replace_worst_fields works.
        let mut reusable = CompactCandidateHeap::with_capacity(2);
        assert!(reusable.push_or_replace(2, candidate(5.0, "first", Some(0), 1, 1)));
        assert!(reusable.push_or_replace(2, candidate(4.0, &long_b, Some(1), 2, 2)));
        reusable.replace_worst_fields(
            3.0,
            &long_a,
            Some(7),
            false,
            3,
            CompactCandidate::from_cluster(Some(2)).unwrap(),
            3,
        );
        assert_eq!(reusable.peek_distance(), Some(4.0));
        reusable.replace_worst_fields(2.0, "tiny", Some(8), false, 4, CLUSTER_NONE, 4);
        assert_eq!(reusable.peek_distance(), Some(3.0));
        reusable.clear();
        assert!(reusable.is_empty());
        assert_eq!(reusable.peek_distance(), None);
        assert!(reusable.push_or_replace(2, candidate(1.5, "after-clear", None, 0, 9)));
        assert_eq!(reusable.len(), 1);
        assert_eq!(reusable.peek_distance(), Some(1.5));
    }
}

#[cfg(test)]
mod colocated_rerank_tests {
    use super::*;
    use crate::snapshot::{
        CandidateFrame, CanonicalPageIdentity, CompactPageRecords, CompactWorkspaceReservation,
        ProtectedCheckpointFactory, SharedCompactWorkspaceBudget, SharedDecodedCentroidPageBudget,
        SnapshotObserver, SnapshotRead, UnitObserver,
    };
    use s3v_index::{Encoding, centroid_blocks::Cluster, compact_candidates};
    use s3v_proto::{Document, IndexSchema, ManifestRef, Metric};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct RecordedSelectedRequest {
        selected: Vec<(String, u64, Option<u32>)>,
        include_metadata: bool,
        colocated_rerank: Option<bytes::Bytes>,
        columnar_meta: Option<s3v_format::ColumnarRerankPageMeta>,
    }

    struct ColocatedBatch {
        payload: bytes::Bytes,
        colocated_slice: std::sync::Mutex<Option<bytes::Bytes>>,
        retain_colocated: bool,
    }

    impl ProtectedCandidateBatch for ColocatedBatch {
        fn frames(&self, single_member: usize) -> Result<Vec<(usize, CandidateFrame<'_>)>> {
            Ok(vec![(
                single_member,
                CandidateFrame::from_plaintext(&self.payload, Encoding::Int8),
            )])
        }

        fn frame_for_member(&self, _member: usize) -> Result<Option<CandidateFrame<'_>>> {
            Ok(Some(CandidateFrame::from_plaintext(
                &self.payload,
                Encoding::Int8,
            )))
        }

        fn colocated_rerank_slice(&self) -> Option<bytes::Bytes> {
            let mut guard = self.colocated_slice.lock().unwrap();
            if self.retain_colocated {
                guard.clone()
            } else {
                guard.take()
            }
        }
    }

    struct DecodedColocatedBatch {
        page: compact_candidates::OwnedPage,
        colocated_slice: std::sync::Mutex<Option<bytes::Bytes>>,
    }

    impl ProtectedCandidateBatch for DecodedColocatedBatch {
        fn frames(&self, single_member: usize) -> Result<Vec<(usize, CandidateFrame<'_>)>> {
            Ok(vec![(
                single_member,
                CandidateFrame::from_decoded(&self.page),
            )])
        }

        fn frame_for_member(&self, _member: usize) -> Result<Option<CandidateFrame<'_>>> {
            Ok(Some(CandidateFrame::from_decoded(&self.page)))
        }

        fn colocated_rerank_slice(&self) -> Option<bytes::Bytes> {
            self.colocated_slice.lock().unwrap().take()
        }
    }

    struct ColocatedView {
        clusters_list: Vec<Cluster>,
        batches: HashMap<String, Arc<dyn ProtectedCandidateBatch>>,
        rerank_docs: Vec<VersionedDocument>,
        selected_requests: Mutex<Vec<RecordedSelectedRequest>>,
        full_rerank_reads: AtomicUsize,
        full_rerank_via_colocated: AtomicUsize,
        remote_store_gets: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl ProtectedCheckpointView for ColocatedView {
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
            unreachable!()
        }
        fn clusters(&self) -> Option<&[Cluster]> {
            Some(&self.clusters_list)
        }
        fn compact_encoding(&self) -> Option<Encoding> {
            Some(Encoding::Int8)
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
            store: SnapshotReadRef<'_>,
            reference: &ObjectRef,
        ) -> Result<Vec<VersionedDocument>> {
            self.full_rerank_reads.fetch_add(1, Ordering::SeqCst);
            if let Ok(bytes) = store.get(reference).await
                && bytes.as_ref() == b"colocated-rerank-payload"
            {
                self.full_rerank_via_colocated
                    .fetch_add(1, Ordering::SeqCst);
            } else {
                self.remote_store_gets.fetch_add(1, Ordering::SeqCst);
            }
            Ok(self.rerank_docs.clone())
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
        async fn read_selected_rerank_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _reference: &ObjectRef,
            request: SelectedRerankRequest<'_>,
            workspace: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            let selected = request
                .selected
                .iter()
                .map(|c| (c.key.to_owned(), c.sequence, c.cluster_row))
                .collect();
            self.selected_requests
                .lock()
                .unwrap()
                .push(RecordedSelectedRequest {
                    selected,
                    include_metadata: request.include_metadata,
                    colocated_rerank: request.colocated_rerank.cloned(),
                    columnar_meta: request.columnar_meta.cloned(),
                });
            let mut records = Records::new();
            for item in request.selected {
                if let Some(doc) = self
                    .rerank_docs
                    .iter()
                    .find(|d| d.document.key == item.key && d.sequence == item.sequence)
                {
                    records.insert(doc.document.key.clone(), doc.clone());
                }
            }
            let reservation: CompactWorkspaceReservation = workspace
                .retain_page_records(
                    s3v_format::checkpoint::PackedRecordsStats {
                        record_count: records.len(),
                        header_bytes: 64,
                    },
                    2,
                    compact_workspace::CompactPageKind::LocalRerank,
                )
                .unwrap();
            Ok(CompactPageRecords::new(records, reservation))
        }
        async fn read_candidate_batch(
            &self,
            _: SnapshotReadRef<'_>,
            reference: &ObjectRef,
            _: Encoding,
        ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
            Ok(Arc::clone(&self.batches[&reference.key]))
        }
    }

    struct DummyStore;

    #[async_trait::async_trait]
    impl SnapshotRead for DummyStore {
        async fn get(&self, _: &ObjectRef) -> Result<bytes::Bytes> {
            Err(Error::Dependency("remote store not expected".into()))
        }
    }

    struct DummyFactory;

    #[async_trait::async_trait]
    impl ProtectedCheckpointFactory for DummyFactory {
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
        ) -> Result<crate::snapshot::ProtectedView> {
            unreachable!()
        }
    }

    fn doc(key: &str, vec: Vec<f32>, sequence: u64) -> VersionedDocument {
        VersionedDocument {
            sequence,
            document: Document {
                key: key.to_owned(),
                vector: vec,
                metadata: BTreeMap::new(),
                text: None,
            },
        }
    }

    fn obj(key: &str) -> ObjectRef {
        ObjectRef {
            key: key.to_owned(),
            sha256: "a".repeat(64),
            bytes: 256,
        }
    }

    #[tokio::test]
    async fn colocated_rerank_slice_routes_first_hit_without_extra_get_and_computes_cluster_row() {
        let docs = vec![
            doc("k0", vec![0.1, 0.0], 1),
            doc("k1", vec![0.2, 0.0], 2),
            doc("k2", vec![0.3, 0.0], 3),
            doc("k3", vec![0.4, 0.0], 4),
        ];
        let payload0 = compact_candidates::encode_with_metric(
            Encoding::Int8,
            Metric::Euclidean,
            &[0.0, 0.0],
            2,
            [(0u32, &docs[0]), (0u32, &docs[1])],
        )
        .unwrap();
        let payload1 = compact_candidates::encode_with_metric(
            Encoding::Int8,
            Metric::Euclidean,
            &[0.0, 0.0],
            2,
            [(0u32, &docs[2]), (0u32, &docs[3])],
        )
        .unwrap();
        let meta0 = s3v_format::ColumnarRerankPageMeta {
            row_count: 4,
            first_cluster_row: 0,
            precision: s3v_format::VectorStoragePrecision::F16,
            sequences_offset: 120,
            vectors_offset: 152,
            metadata_offsets_offset: 168,
            metadata_blob_offset: 188,
            metadata_blob_len: 0,
            total_plaintext_bytes: 188,
        };
        let colocated_bytes = bytes::Bytes::from_static(b"colocated-rerank-payload");
        let cluster = Cluster {
            center: vec![0.0, 0.0],
            pages: vec![obj("cand-0"), obj("cand-1")],
            encoding: Some(Encoding::Int8),
            rerank_pages: vec![obj("rerank-0")],
            filter_terms: None,
            filter_hints: None,
            colocated_rerank: true,
            columnar_rerank_meta: vec![meta0.clone()],
            posting_row_offsets: vec![0, 2],
            rerank_range_descriptors: Vec::new(),
        };
        let view = ColocatedView {
            clusters_list: vec![cluster.clone()],
            batches: HashMap::from([
                (
                    "cand-0".into(),
                    Arc::new(DecodedColocatedBatch {
                        page: compact_candidates::decode_owned(&payload0, Encoding::Int8, 2)
                            .unwrap(),
                        colocated_slice: std::sync::Mutex::new(Some(colocated_bytes.clone())),
                    }) as Arc<dyn ProtectedCandidateBatch>,
                ),
                (
                    "cand-1".into(),
                    Arc::new(ColocatedBatch {
                        payload: payload1,
                        colocated_slice: std::sync::Mutex::new(Some(colocated_bytes.clone())),
                        retain_colocated: false,
                    }) as Arc<dyn ProtectedCandidateBatch>,
                ),
            ]),
            rerank_docs: docs,
            selected_requests: Mutex::new(Vec::new()),
            full_rerank_reads: AtomicUsize::new(0),
            full_rerank_via_colocated: AtomicUsize::new(0),
            remote_store_gets: AtomicUsize::new(0),
        };

        let id = IndexId {
            tenant: "t".into(),
            index: "i".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let key = CheckpointKey::new(
            id,
            schema,
            ManifestRef {
                format_version: 1,
                generation: 1,
                indexed_through: 10,
                object: obj("manifest"),
            },
        );
        let observer: Arc<dyn SnapshotObserver> = Arc::new(UnitObserver);
        let mut cache = SnapshotCache::new(4 * 1024 * 1024, Arc::new(DummyFactory), observer);
        cache.share_checkpoint_loads(true);
        let workspace =
            SharedCompactWorkspaceBudget::with_capacity(4 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let cpu = Arc::new(Semaphore::new(2));
        let clusters = [&cluster];
        let changed = BTreeSet::new();
        let request = crate::CentroidQuery {
            vector: &[0.0, 0.0],
            top_k: 4,
            probes: 1,
            filter: None,
        };

        // 1st hit (with skip_matched_records=true): uses selective path with colocated_rerank,
        // include_metadata=false, columnar_meta=Some(meta0), and exact cluster_row 0..4 across
        // both decoded and plaintext posting frames. Zero full rerank reads!
        let (hits1, _) = super::super::prepared_query::with_skip_matched_records(true, async {
            search_compact_pages(
                &DummyStore,
                &cache,
                cpu.clone(),
                &workspace,
                &key,
                &view,
                Encoding::Int8,
                &clusters,
                request,
                Some(4),
                Records::new(),
                &changed,
            )
            .await
        })
        .await
        .unwrap();
        assert_eq!(hits1.len(), 4);
        assert_eq!(view.full_rerank_reads.load(Ordering::SeqCst), 0);
        {
            let recorded = view.selected_requests.lock().unwrap();
            assert_eq!(recorded.len(), 1);
            assert!(!recorded[0].include_metadata);
            assert_eq!(recorded[0].colocated_rerank, Some(colocated_bytes.clone()));
            assert_eq!(recorded[0].columnar_meta, Some(meta0.clone()));
            let mut rows: Vec<(String, u64, Option<u32>)> = recorded[0].selected.clone();
            rows.sort_by_key(|(_, seq, _)| *seq);
            assert_eq!(
                rows,
                vec![
                    ("k0".into(), 1, Some(0)),
                    ("k1".into(), 2, Some(1)),
                    ("k2".into(), 3, Some(2)),
                    ("k3".into(), 4, Some(3)),
                ]
            );
        }

        // 2nd hit promotes full rerank page (since warm candidate cache dropped colocated_slice,
        // fallback read_rerank_page fetches it once and caches in compact_rerank_pages).
        let (hits2, _) = search_compact_pages(
            &DummyStore,
            &cache,
            cpu.clone(),
            &workspace,
            &key,
            &view,
            Encoding::Int8,
            &clusters,
            request,
            Some(4),
            Records::new(),
            &changed,
        )
        .await
        .unwrap();
        assert_eq!(hits2, hits1);
        assert_eq!(view.full_rerank_reads.load(Ordering::SeqCst), 1);
        assert_eq!(view.remote_store_gets.load(Ordering::SeqCst), 1);

        // 3rd hit serves directly from compact_rerank_pages with zero new reads.
        let (hits3, _) = search_compact_pages(
            &DummyStore,
            &cache,
            cpu.clone(),
            &workspace,
            &key,
            &view,
            Encoding::Int8,
            &clusters,
            request,
            Some(4),
            Records::new(),
            &changed,
        )
        .await
        .unwrap();
        assert_eq!(hits3, hits1);
        assert_eq!(view.full_rerank_reads.load(Ordering::SeqCst), 1);
        assert_eq!(view.selected_requests.lock().unwrap().len(), 1);

        // Uncached cold path with skip_matched_records=false sets include_metadata=true and
        // single-page cluster defaults posting_row_offsets to 0. Also verify 2nd-hit promotion
        // from colocated_rerank uses ColocatedRerankStore with zero remote store GETs.
        let docs2 = vec![doc("p0", vec![0.1, 0.0], 1), doc("p1", vec![0.2, 0.0], 2)];
        let p_payload = compact_candidates::encode_with_metric(
            Encoding::Int8,
            Metric::Euclidean,
            &[0.0, 0.0],
            2,
            [(0u32, &docs2[0]), (0u32, &docs2[1])],
        )
        .unwrap();
        let cluster2 = Cluster {
            center: vec![0.0, 0.0],
            pages: vec![obj("cand-single")],
            encoding: Some(Encoding::Int8),
            rerank_pages: vec![obj("rerank-single")],
            filter_terms: None,
            filter_hints: None,
            colocated_rerank: true,
            columnar_rerank_meta: vec![meta0],
            posting_row_offsets: Vec::new(),
            rerank_range_descriptors: Vec::new(),
        };
        let view2 = ColocatedView {
            clusters_list: vec![cluster2.clone()],
            batches: HashMap::from([(
                "cand-single".into(),
                Arc::new(ColocatedBatch {
                    payload: p_payload,
                    colocated_slice: std::sync::Mutex::new(Some(colocated_bytes)),
                    retain_colocated: true,
                }) as Arc<dyn ProtectedCandidateBatch>,
            )]),
            rerank_docs: docs2,
            selected_requests: Mutex::new(Vec::new()),
            full_rerank_reads: AtomicUsize::new(0),
            full_rerank_via_colocated: AtomicUsize::new(0),
            remote_store_gets: AtomicUsize::new(0),
        };
        let zero_cache = SnapshotCache::new(0, Arc::new(DummyFactory), Arc::new(UnitObserver));
        let clusters2 = [&cluster2];
        let (hits_cold, _) = search_compact_pages(
            &DummyStore,
            &zero_cache,
            cpu.clone(),
            &workspace,
            &key,
            &view2,
            Encoding::Int8,
            &clusters2,
            request,
            Some(2),
            Records::new(),
            &changed,
        )
        .await
        .unwrap();
        assert_eq!(hits_cold.len(), 2);
        {
            let recorded2 = view2.selected_requests.lock().unwrap();
            assert_eq!(recorded2.len(), 1);
            assert!(recorded2[0].include_metadata);
            let mut rows2 = recorded2[0].selected.clone();
            rows2.sort_by_key(|(_, seq, _)| *seq);
            assert_eq!(
                rows2,
                vec![("p0".into(), 1, Some(0)), ("p1".into(), 2, Some(1))]
            );
        }

        let mut cache_promote = SnapshotCache::new(
            4 * 1024 * 1024,
            Arc::new(DummyFactory),
            Arc::new(UnitObserver),
        );
        cache_promote.share_checkpoint_loads(true);
        // Colocated 0-GET awareness: small in-RAM colocated slices stay selective without
        // promoting into `compact_rerank_pages` (0 full_rerank_reads, 0 remote_store_gets).
        for _ in 0..2 {
            search_compact_pages(
                &DummyStore,
                &cache_promote,
                cpu.clone(),
                &workspace,
                &key,
                &view2,
                Encoding::Int8,
                &clusters2,
                request,
                Some(2),
                Records::new(),
                &changed,
            )
            .await
            .unwrap();
        }
        assert_eq!(view2.selected_requests.lock().unwrap().len(), 3);
        assert_eq!(view2.full_rerank_reads.load(Ordering::SeqCst), 0);
        assert_eq!(view2.remote_store_gets.load(Ordering::SeqCst), 0);

        // Once accrued colocated decode debt exceeds full-page cost, promotion uses the
        // resident colocated slice via `ColocatedRerankStore` with zero remote store GETs.
        cache_promote.record_compact_rerank_sparse_read(
            CheckpointPageKey {
                checkpoint: Arc::new(key.clone()),
                object: cluster2.rerank_pages[0].clone(),
            },
            cluster2.rerank_pages[0].bytes,
            1024,
            0,
            64 * 1024,
        );
        search_compact_pages(
            &DummyStore,
            &cache_promote,
            cpu.clone(),
            &workspace,
            &key,
            &view2,
            Encoding::Int8,
            &clusters2,
            request,
            Some(2),
            Records::new(),
            &changed,
        )
        .await
        .unwrap();
        assert_eq!(view2.selected_requests.lock().unwrap().len(), 3);
        assert_eq!(view2.full_rerank_reads.load(Ordering::SeqCst), 1);
        assert_eq!(view2.full_rerank_via_colocated.load(Ordering::SeqCst), 1);
        assert_eq!(view2.remote_store_gets.load(Ordering::SeqCst), 0);
    }

    struct NotifyOnDrop(Arc<Notify>);

    impl Drop for NotifyOnDrop {
        fn drop(&mut self) {
            self.0.notify_one();
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn pipelined_posting_fetch_overlaps_scoring_releases_cpu_on_wait_and_propagates_late_error()
     {
        use crate::snapshot::CompactPageKind;
        use s3v_index::compact_candidates::{self, OwnedPage};

        struct PipelinedView {
            clusters_list: Vec<Cluster>,
            batches: HashMap<String, Arc<dyn ProtectedCandidateBatch>>,
            docs: Vec<VersionedDocument>,
            slow_key: &'static str,
            fast_ready_target: usize,
            all_fast_fetched: Arc<Notify>,
            slow_started: Arc<Notify>,
            slow_notify: Arc<Notify>,
            gate_seen: Arc<AtomicUsize>,
            fail_key: Option<String>,
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointView for PipelinedView {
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
                    object: std::borrow::Cow::Borrowed(&self.clusters_list[0].rerank_pages[0]),
                    watermark: self.docs.len() as u64,
                    first: &self.docs[0].document.key,
                    last: &self.docs.last().unwrap().document.key,
                    bytes: 128,
                    summary: None,
                }
            }
            fn clusters(&self) -> Option<&[Cluster]> {
                Some(&self.clusters_list)
            }
            fn compact_encoding(&self) -> Option<Encoding> {
                Some(Encoding::Int8)
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, ordinal: usize) -> Result<Records> {
                assert_eq!(ordinal, 0);
                Ok(self
                    .docs
                    .iter()
                    .map(|r| (r.document.key.clone(), r.clone()))
                    .collect())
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
                Ok(self.docs.clone())
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                ordinal: usize,
                workspace: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                assert_eq!(ordinal, 0);
                let records: Records = self
                    .docs
                    .iter()
                    .map(|r| (r.document.key.clone(), r.clone()))
                    .collect();
                let res = workspace.retain_page_records(
                    s3v_format::checkpoint::PackedRecordsStats {
                        record_count: records.len(),
                        header_bytes: 64,
                    },
                    records.len(),
                    CompactPageKind::Canonical,
                )?;
                Ok(CompactPageRecords::new(records, res))
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                reference: &ObjectRef,
                workspace: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                let key_filter = &reference.key;
                let map: Records = self
                    .docs
                    .iter()
                    .filter(|r| {
                        key_filter == "rerank-0"
                            || format!("cand-{}", r.document.key) == *key_filter
                    })
                    .map(|r| (r.document.key.clone(), r.clone()))
                    .collect();
                let res = workspace.retain_page_records(
                    s3v_format::checkpoint::PackedRecordsStats {
                        record_count: map.len(),
                        header_bytes: 64,
                    },
                    map.len(),
                    CompactPageKind::Canonical,
                )?;
                Ok(CompactPageRecords::new(map, res))
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                reference: &ObjectRef,
                _: Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                if reference.key == self.slow_key {
                    // Slowest page waits for explicit test notification so callers verify CPU
                    // permits drop across slow I/O before waking this miss.
                    self.slow_started.notify_one();
                    self.slow_notify.notified().await;
                    if self.fail_key.as_deref() == Some(self.slow_key) {
                        return Err(Error::Corrupt("late posting batch corrupt".into()));
                    }
                } else {
                    tokio::task::yield_now().await;
                    let seen = self.gate_seen.fetch_add(1, Ordering::SeqCst) + 1;
                    if seen == self.fast_ready_target {
                        self.all_fast_fetched.notify_one();
                    }
                }
                Ok(Arc::clone(&self.batches[&reference.key]))
            }
        }

        struct PipeBatch {
            member: usize,
            page: OwnedPage,
            scored_pages: Arc<AtomicUsize>,
        }
        impl ProtectedCandidateBatch for PipeBatch {
            fn frames(&self, _: usize) -> Result<Vec<(usize, CandidateFrame<'_>)>> {
                self.scored_pages.fetch_add(1, Ordering::SeqCst);
                Ok(vec![(
                    self.member,
                    CandidateFrame::from_decoded(&self.page),
                )])
            }
            fn frame_for_member(&self, _: usize) -> Result<Option<CandidateFrame<'_>>> {
                self.scored_pages.fetch_add(1, Ordering::SeqCst);
                Ok(Some(CandidateFrame::from_decoded(&self.page)))
            }
        }

        let docs: Vec<VersionedDocument> = (0..6)
            .map(|i| VersionedDocument {
                sequence: (i + 1) as u64,
                document: Document {
                    key: format!("k{i}"),
                    vector: vec![(i as f32) * 0.25, 0.0],
                    metadata: BTreeMap::new(),
                    text: None,
                },
            })
            .collect();
        let rerank_ref = ObjectRef {
            key: "rerank-0".into(),
            bytes: 1,
            sha256: String::new(),
        };
        let scored_pages = Arc::new(AtomicUsize::new(0));
        let mut clusters = Vec::new();
        let mut batches: HashMap<String, Arc<dyn ProtectedCandidateBatch>> = HashMap::new();
        for (i, doc) in docs.iter().enumerate() {
            let center = vec![(i as f64) * 0.25, 0.0];
            let payload = compact_candidates::encode(
                Encoding::Int8,
                &center,
                2,
                std::iter::once((0u32, doc)),
            )
            .unwrap();
            let owned = compact_candidates::decode_owned(&payload, Encoding::Int8, 2).unwrap();
            let key = format!("cand-k{i}");
            clusters.push(Cluster {
                center,
                pages: vec![ObjectRef {
                    key: key.clone(),
                    bytes: 1,
                    sha256: String::new(),
                }],
                encoding: Some(Encoding::Int8),
                rerank_pages: vec![rerank_ref.clone()],
                filter_terms: None,
                filter_hints: None,
                colocated_rerank: false,
                columnar_rerank_meta: Vec::new(),
                posting_row_offsets: Vec::new(),
                rerank_range_descriptors: Vec::new(),
            });
            batches.insert(
                key,
                Arc::new(PipeBatch {
                    member: i,
                    page: owned,
                    scored_pages: Arc::clone(&scored_pages),
                }),
            );
        }

        let id = IndexId {
            tenant: "pipe-ns".into(),
            index: "pipe-idx".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let manifest = ManifestRef {
            format_version: 1,
            generation: 1,
            indexed_through: 6,
            object: ObjectRef {
                key: "pipe-manifest".into(),
                sha256: "a".repeat(64),
                bytes: 64,
            },
        };
        let key = CheckpointKey::new(id, schema, manifest);
        let mut cache_init = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(DummyFactory),
            Arc::new(UnitObserver),
        );
        cache_init.share_checkpoint_loads(true);
        let cache = Arc::new(cache_init);
        // Pre-warm cand-k0 in cache so Case 1 tests mixed hit + 5 misses pipelining!
        cache.compact_candidates.remember(
            CheckpointPageKey {
                checkpoint: Arc::new(key.clone()),
                object: clusters[0].pages[0].clone(),
            },
            crate::snapshot::CachedCandidateBatch(Arc::clone(&batches["cand-k0"])),
            1024,
        );

        let workspace =
            SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let cpu = Arc::new(Semaphore::new(1));
        let all_fast_fetched = Arc::new(Notify::new());
        let slow_started = Arc::new(Notify::new());
        let slow_notify = Arc::new(Notify::new());
        let gate_seen = Arc::new(AtomicUsize::new(0));
        let view = Arc::new(PipelinedView {
            clusters_list: clusters.clone(),
            batches: batches.clone(),
            docs: docs.clone(),
            slow_key: "cand-k5",
            fast_ready_target: 4,
            all_fast_fetched: Arc::clone(&all_fast_fetched),
            slow_started: Arc::clone(&slow_started),
            slow_notify: Arc::clone(&slow_notify),
            gate_seen: Arc::clone(&gate_seen),
            fail_key: None,
        });
        let changed = BTreeSet::new();
        let req = crate::CentroidQuery {
            vector: &[0.0, 0.0],
            top_k: 2,
            probes: 6,
            filter: None,
        };
        let (gate, control) = crate::snapshot::compact_workspace::CompactWorkspaceGate::channel();
        let mut gated_ws =
            SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        gated_ws.set_workspace_gate(gate);

        let v_clone = Arc::clone(&view);
        let c_clone = cache.clone();
        let cpu_clone = Arc::clone(&cpu);
        let key_clone = key.clone();
        let ws_task = gated_ws.clone();
        let task = tokio::spawn(async move {
            let refs: Vec<&Cluster> = v_clone.clusters_list.iter().collect();
            let ch = BTreeSet::new();
            search_compact_pages(
                &DummyStore,
                &c_clone,
                cpu_clone,
                &ws_task,
                &key_clone,
                v_clone.as_ref(),
                Encoding::Int8,
                &refs,
                req,
                Some(2),
                Records::new(),
                &ch,
            )
            .await
        });
        drop(gated_ws);

        // Snapshot `last_scored_pages` while the worker is blocked at `Scored(_)` (before sending
        // `control.release`) so a queued `WorkerReturned` never reads a later worker's counter.
        // Wait for all 4 fast misses (cand-k1..k4) to finish fetching during batch #1 so batch #2
        // scores all 4 together cleanly before we release `slow_notify` for cand-k5.
        let cpu_ev1 = Arc::clone(&cpu);
        let scored_pages_case1 = Arc::clone(&scored_pages);
        let ev1 = tokio::task::spawn_blocking(move || {
            let rt = tokio::runtime::Handle::current();
            let mut scored_batches = 0usize;
            let mut last_scored_pages = 0usize;
            let mut waited_fast = false;
            let mut released_slow = false;
            while let Ok(ev) = control.events.recv_timeout(Duration::from_secs(2)) {
                match ev {
                    crate::snapshot::compact_workspace::CompactWorkspaceEvent::Scored(_) => {
                        scored_batches += 1;
                        last_scored_pages = scored_pages_case1.load(Ordering::SeqCst);
                        if !waited_fast && last_scored_pages == 1 {
                            waited_fast = true;
                            rt.block_on(async {
                                tokio::time::timeout(
                                    Duration::from_secs(2),
                                    all_fast_fetched.notified(),
                                )
                                .await
                                .expect("all 4 fast misses must fetch before releasing batch 1");
                            });
                        }
                        let _ = control.release.send(());
                    }
                    crate::snapshot::compact_workspace::CompactWorkspaceEvent::WorkerReturned => {
                        if !released_slow && last_scored_pages == 5 {
                            released_slow = true;
                            let _notify_guard = NotifyOnDrop(Arc::clone(&slow_notify));
                            rt.block_on(async {
                                tokio::time::timeout(
                                    Duration::from_secs(2),
                                    slow_started.notified(),
                                )
                                .await
                                .expect("cand-k5 fetch must start before release");
                                let _p = tokio::time::timeout(
                                    Duration::from_secs(2),
                                    cpu_ev1.acquire(),
                                )
                                .await
                                .expect("CPU permit must be available while waiting on slow miss")
                                .unwrap();
                            });
                        }
                    }
                    crate::snapshot::compact_workspace::CompactWorkspaceEvent::WorkspaceReleased => {
                        let _ = control.release.send(());
                        break;
                    }
                }
            }
            assert!(
                released_slow,
                "expected all 5 fast pages to score and return CPU permit before WorkspaceReleased"
            );
            assert!(
                scored_batches >= 2,
                "cached hit and fast misses must score before slow miss finishes (scored={scored_batches})"
            );
        });
        let (hits, _) = tokio::time::timeout(Duration::from_secs(5), task)
            .await
            .expect("pipelined search timed out")
            .unwrap()
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), ev1)
            .await
            .expect("observer timed out")
            .unwrap();
        assert_eq!(hits[0].key, "k0");
        assert_eq!(hits[1].key, "k1");

        // Case 2: Late corruption on cand-k4 MUST fail closed even after 4 cold fast misses
        // (cand-k0..k3 == COMPACT_PIPELINE_MIN_BATCH) fill the candidate heap!
        scored_pages.store(0, Ordering::SeqCst);
        let cold_cache = SnapshotCache::new(0, Arc::new(DummyFactory), Arc::new(UnitObserver));
        let all_fast_fetched2 = Arc::new(Notify::new());
        let slow_started2 = Arc::new(Notify::new());
        let slow_notify2 = Arc::new(Notify::new());
        let view_err = Arc::new(PipelinedView {
            clusters_list: clusters[..5].to_vec(),
            batches,
            docs,
            slow_key: "cand-k4",
            fast_ready_target: 4,
            all_fast_fetched: Arc::clone(&all_fast_fetched2),
            slow_started: Arc::clone(&slow_started2),
            slow_notify: Arc::clone(&slow_notify2),
            gate_seen: Arc::new(AtomicUsize::new(0)),
            fail_key: Some("cand-k4".into()),
        });
        let (gate2, control2) = crate::snapshot::compact_workspace::CompactWorkspaceGate::channel();
        let mut gated_ws2 =
            SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        gated_ws2.set_workspace_gate(gate2);
        let scored_pages_case2 = Arc::clone(&scored_pages);
        let cpu_check = Arc::clone(&cpu);
        let notify_err = tokio::task::spawn_blocking(move || {
            let rt = tokio::runtime::Handle::current();
            let mut last_scored_pages = 0usize;
            let mut released_slow = false;
            while let Ok(ev) = control2.events.recv_timeout(Duration::from_secs(2)) {
                match ev {
                    crate::snapshot::compact_workspace::CompactWorkspaceEvent::Scored(_) => {
                        last_scored_pages = scored_pages_case2.load(Ordering::SeqCst);
                        let _ = control2.release.send(());
                    }
                    crate::snapshot::compact_workspace::CompactWorkspaceEvent::WorkerReturned => {
                        if !released_slow && last_scored_pages == 4 {
                            released_slow = true;
                            let _notify_guard = NotifyOnDrop(Arc::clone(&slow_notify2));
                            rt.block_on(async {
                                tokio::time::timeout(
                                    Duration::from_secs(2),
                                    slow_started2.notified(),
                                )
                                .await
                                .expect("cand-k4 fetch must start before release");
                                // Confirm worker CPU permit actually dropped before releasing slow miss.
                                let _p = tokio::time::timeout(
                                    Duration::from_secs(2),
                                    cpu_check.acquire(),
                                )
                                .await
                                .expect("CPU permit must drop after WorkerReturned")
                                .unwrap();
                            });
                        }
                    }
                    crate::snapshot::compact_workspace::CompactWorkspaceEvent::WorkspaceReleased => {
                        let _ = control2.release.send(());
                        break;
                    }
                }
            }
            assert!(
                released_slow,
                "expected all 4 cold fast misses to score and return CPU permit in Case 2"
            );
        });
        let req_err = crate::CentroidQuery { probes: 5, ..req };
        let err = tokio::time::timeout(Duration::from_secs(5), async {
            let refs_err: Vec<&Cluster> = view_err.clusters_list.iter().collect();
            search_compact_pages(
                &DummyStore,
                &cold_cache,
                cpu,
                &gated_ws2,
                &key,
                view_err.as_ref(),
                Encoding::Int8,
                &refs_err,
                req_err,
                Some(2),
                Records::new(),
                &changed,
            )
            .await
        })
        .await
        .expect("late-error pipelined search timed out")
        .unwrap_err();
        drop(gated_ws2);
        tokio::time::timeout(Duration::from_secs(5), notify_err)
            .await
            .expect("notify_err timed out")
            .unwrap();
        let _ = workspace;
        assert!(err.to_string().contains("late posting batch corrupt"));
    }

    struct CountingCandidateObserver {
        candidate_reads: AtomicUsize,
    }

    impl CountingCandidateObserver {
        fn new() -> Self {
            Self {
                candidate_reads: AtomicUsize::new(0),
            }
        }

        fn candidate_reads(&self) -> usize {
            self.candidate_reads.load(Ordering::SeqCst)
        }
    }

    impl SnapshotObserver for CountingCandidateObserver {
        fn observe_checkpoint_load(&self, _: &'static str) {}
        fn observe_centroid_page_lookup(&self, _: bool) {}
        fn observe_centroid_page_read(&self, _: usize) {}
        fn observe_compact_page_read(&self, kind: &'static str) {
            if kind == "candidate" {
                self.candidate_reads.fetch_add(1, Ordering::SeqCst);
            }
        }
        fn observe_filtered_page_lookup(&self, _: bool) {}
        fn observe_centroid_query_route(&self, _: &'static str) {}
    }

    struct SizedBatch {
        member: usize,
        page: compact_candidates::OwnedPage,
        resident_bytes: usize,
    }

    impl ProtectedCandidateBatch for SizedBatch {
        fn frames(&self, _: usize) -> Result<Vec<(usize, CandidateFrame<'_>)>> {
            Ok(vec![(
                self.member,
                CandidateFrame::from_decoded(&self.page),
            )])
        }

        fn frame_for_member(&self, _: usize) -> Result<Option<CandidateFrame<'_>>> {
            Ok(Some(CandidateFrame::from_decoded(&self.page)))
        }

        fn resident_bytes_estimate(&self) -> usize {
            self.resident_bytes
        }
    }

    struct CorruptWorkerBatch;

    impl ProtectedCandidateBatch for CorruptWorkerBatch {
        fn frames(&self, _: usize) -> Result<Vec<(usize, CandidateFrame<'_>)>> {
            Err(Error::Corrupt("injected worker scoring error".into()))
        }

        fn frame_for_member(&self, _: usize) -> Result<Option<CandidateFrame<'_>>> {
            Err(Error::Corrupt("injected worker scoring error".into()))
        }
    }

    struct MockBatchView {
        batches: HashMap<String, Arc<dyn ProtectedCandidateBatch>>,
        fail_key: Option<String>,
        read_calls: AtomicUsize,
        gate_key: Option<String>,
        gate_started: Option<Arc<Notify>>,
        gate_release: Option<Arc<Notify>>,
    }

    #[async_trait::async_trait]
    impl ProtectedCheckpointView for MockBatchView {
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
            unreachable!()
        }
        fn clusters(&self) -> Option<&[Cluster]> {
            None
        }
        fn compact_encoding(&self) -> Option<Encoding> {
            Some(Encoding::Int8)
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
            reference: &ObjectRef,
            _: Encoding,
        ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
            self.read_calls.fetch_add(1, Ordering::SeqCst);
            if self.gate_key.as_deref() == Some(reference.key.as_str()) {
                if let Some(started) = &self.gate_started {
                    started.notify_one();
                }
                if let Some(release) = &self.gate_release {
                    release.notified().await;
                }
            }
            if self.fail_key.as_deref() == Some(reference.key.as_str()) {
                return Err(Error::Corrupt(format!("corrupt batch: {}", reference.key)));
            }
            Ok(Arc::clone(&self.batches[&reference.key]))
        }
    }

    fn make_test_checkpoint_key(suffix: &str) -> CheckpointKey {
        CheckpointKey::new(
            IndexId {
                tenant: format!("tenant-{suffix}"),
                index: format!("index-{suffix}"),
            },
            IndexSchema {
                version: 1,
                dimension: 2,
                metric: Metric::Euclidean,
            },
            ManifestRef {
                format_version: 1,
                generation: 1,
                indexed_through: 20,
                object: ObjectRef {
                    key: format!("manifest-{suffix}"),
                    sha256: "a".repeat(64),
                    bytes: 64,
                },
            },
        )
    }

    fn make_sized_batch(
        member: usize,
        doc_val: &VersionedDocument,
        resident_bytes: usize,
    ) -> Arc<dyn ProtectedCandidateBatch> {
        let payload = compact_candidates::encode(
            Encoding::Int8,
            &[0.0, 0.0],
            2,
            std::iter::once((0u32, doc_val)),
        )
        .unwrap();
        let page = compact_candidates::decode_owned(&payload, Encoding::Int8, 2).unwrap();
        Arc::new(SizedBatch {
            member,
            page,
            resident_bytes,
        })
    }

    #[tokio::test]
    async fn load_or_fetch_candidate_batch_cache_hit_bypasses_semaphore_store_and_metric() {
        let observer = Arc::new(CountingCandidateObserver::new());
        let observer_dyn: Arc<dyn SnapshotObserver> = observer.clone();
        let cache = SnapshotCache::new(4 * 1024 * 1024, Arc::new(DummyFactory), observer_dyn)
            .with_centroid_read_window(2);
        let key = make_test_checkpoint_key("hit");
        let reference = ObjectRef {
            key: "cand-hit".into(),
            bytes: 512,
            sha256: String::new(),
        };
        let preloaded = make_sized_batch(0, &doc("k0", vec![0.1, 0.0], 1), 2048);
        cache.compact_candidates.remember(
            CheckpointPageKey {
                checkpoint: Arc::new(key.clone()),
                object: reference.clone(),
            },
            crate::snapshot::CachedCandidateBatch(Arc::clone(&preloaded)),
            2048,
        );

        // Exhaust all semaphore permits so any semaphore acquisition on a cache hit would time out.
        let _exhausted = cache.centroid_reads.acquire_many(2).await.unwrap();
        let view = MockBatchView {
            batches: HashMap::new(),
            fail_key: Some("cand-hit".into()),
            read_calls: AtomicUsize::new(0),
            gate_key: None,
            gate_started: None,
            gate_release: None,
        };

        let (batch_idx, returned) = tokio::time::timeout(
            Duration::from_secs(2),
            load_or_fetch_candidate_batch(
                &DummyStore,
                &cache,
                &key,
                &view,
                Encoding::Int8,
                true,
                reference,
                7,
                None,
            ),
        )
        .await
        .expect("cache hit must bypass semaphore")
        .unwrap();

        assert_eq!(batch_idx, 7);
        assert!(Arc::ptr_eq(&returned.0, &preloaded));
        assert_eq!(view.read_calls.load(Ordering::SeqCst), 0);
        assert_eq!(observer.candidate_reads(), 0);
        assert_eq!(cache.compact_candidates.bytes(), 2048);
    }

    #[tokio::test]
    async fn load_or_fetch_candidate_batch_coalesces_misses_and_records_exact_charge() {
        let cases = [
            ("resident-wins", 4096usize, 512u64, 4096usize),
            ("encoded-wins", 512usize, 2500u64, 2500usize),
            ("floor-1024", 256usize, 128u64, 1024usize),
        ];

        for (case_name, resident_bytes, encoded_bytes, expected_charge) in cases {
            let observer = Arc::new(CountingCandidateObserver::new());
            let observer_dyn: Arc<dyn SnapshotObserver> = observer.clone();
            let cache = Arc::new(
                SnapshotCache::new(4 * 1024 * 1024, Arc::new(DummyFactory), observer_dyn)
                    .with_centroid_read_window(2),
            );
            let key = make_test_checkpoint_key(case_name);
            let reference = ObjectRef {
                key: format!("cand-{case_name}"),
                bytes: encoded_bytes,
                sha256: String::new(),
            };
            let batch = make_sized_batch(0, &doc("k0", vec![0.1, 0.0], 1), resident_bytes);
            let mut batches = HashMap::new();
            batches.insert(reference.key.clone(), Arc::clone(&batch));
            let fetch_started = Arc::new(Notify::new());
            let release_fetch = Arc::new(Notify::new());
            let view = Arc::new(MockBatchView {
                batches,
                fail_key: None,
                read_calls: AtomicUsize::new(0),
                gate_key: Some(reference.key.clone()),
                gate_started: Some(Arc::clone(&fetch_started)),
                gate_release: Some(Arc::clone(&release_fetch)),
            });

            let t1 = tokio::spawn({
                let cache = Arc::clone(&cache);
                let key = key.clone();
                let view = Arc::clone(&view);
                let reference = reference.clone();
                async move {
                    load_or_fetch_candidate_batch(
                        &DummyStore,
                        &cache,
                        &key,
                        view.as_ref(),
                        Encoding::Int8,
                        true,
                        reference,
                        1,
                        None,
                    )
                    .await
                }
            });

            tokio::time::timeout(Duration::from_secs(2), fetch_started.notified())
                .await
                .unwrap_or_else(|_| panic!("{case_name}: first fetch did not start"));

            let t2 = tokio::spawn({
                let cache = Arc::clone(&cache);
                let key = key.clone();
                let view = Arc::clone(&view);
                let reference = reference.clone();
                async move {
                    load_or_fetch_candidate_batch(
                        &DummyStore,
                        &cache,
                        &key,
                        view.as_ref(),
                        Encoding::Int8,
                        true,
                        reference,
                        2,
                        None,
                    )
                    .await
                }
            });

            tokio::time::timeout(Duration::from_secs(2), async {
                while cache.compact_candidate_loads.telemetry().overlaps < 1 {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap_or_else(|_| panic!("{case_name}: second caller did not join flight"));

            release_fetch.notify_one();

            let (idx1, b1) = t1.await.unwrap().unwrap();
            let (idx2, b2) = t2.await.unwrap().unwrap();
            assert_eq!(idx1, 1, "{case_name}");
            assert_eq!(idx2, 2, "{case_name}");
            assert!(Arc::ptr_eq(&b1.0, &batch), "{case_name}");
            assert!(Arc::ptr_eq(&b2.0, &batch), "{case_name}");
            assert_eq!(view.read_calls.load(Ordering::SeqCst), 1, "{case_name}");
            assert_eq!(observer.candidate_reads(), 1, "{case_name}");
            assert_eq!(
                cache.compact_candidate_loads.telemetry().overlaps,
                1,
                "{case_name}"
            );
            assert_eq!(
                cache.compact_candidates.bytes(),
                expected_charge,
                "{case_name}"
            );
            assert_eq!(cache.centroid_reads.available_permits(), 2, "{case_name}");
        }
    }

    #[tokio::test]
    async fn load_or_fetch_candidate_batch_respects_cache_flag_and_propagates_store_error() {
        let observer = Arc::new(CountingCandidateObserver::new());
        let observer_dyn: Arc<dyn SnapshotObserver> = observer.clone();
        let cache = SnapshotCache::new(4 * 1024 * 1024, Arc::new(DummyFactory), observer_dyn)
            .with_centroid_read_window(2);
        let key = make_test_checkpoint_key("uncached-and-err");
        let uncached_ref = ObjectRef {
            key: "cand-uncached".into(),
            bytes: 2048,
            sha256: String::new(),
        };
        let err_ref = ObjectRef {
            key: "cand-err".into(),
            bytes: 2048,
            sha256: String::new(),
        };
        let batch = make_sized_batch(0, &doc("k0", vec![0.1, 0.0], 1), 2048);
        let mut batches = HashMap::new();
        batches.insert(uncached_ref.key.clone(), Arc::clone(&batch));
        let view = MockBatchView {
            batches,
            fail_key: Some(err_ref.key.clone()),
            read_calls: AtomicUsize::new(0),
            gate_key: None,
            gate_started: None,
            gate_release: None,
        };

        for call_idx in 0..2 {
            let (batch_idx, returned) = load_or_fetch_candidate_batch(
                &DummyStore,
                &cache,
                &key,
                &view,
                Encoding::Int8,
                false,
                uncached_ref.clone(),
                call_idx,
                None,
            )
            .await
            .unwrap();
            assert_eq!(batch_idx, call_idx);
            assert!(Arc::ptr_eq(&returned.0, &batch));
        }
        assert_eq!(view.read_calls.load(Ordering::SeqCst), 2);
        assert_eq!(observer.candidate_reads(), 2);
        assert!(
            cache
                .compact_candidates
                .get(&CheckpointPageKey {
                    checkpoint: Arc::new(key.clone()),
                    object: uncached_ref,
                })
                .is_none()
        );
        assert_eq!(cache.compact_candidates.bytes(), 0);

        let err = match load_or_fetch_candidate_batch(
            &DummyStore,
            &cache,
            &key,
            &view,
            Encoding::Int8,
            true,
            err_ref.clone(),
            9,
            None,
        )
        .await
        {
            Ok(_) => panic!("expected store read error to propagate"),
            Err(err) => err,
        };
        assert!(err.to_string().contains("corrupt batch: cand-err"));
        assert_eq!(view.read_calls.load(Ordering::SeqCst), 3);
        assert_eq!(observer.candidate_reads(), 2);
        assert!(
            cache
                .compact_candidates
                .get(&CheckpointPageKey {
                    checkpoint: Arc::new(key),
                    object: err_ref,
                })
                .is_none()
        );
        assert_eq!(cache.compact_candidates.bytes(), 0);
        assert_eq!(cache.centroid_reads.available_permits(), 2);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn pipelined_multi_microbatch_parity_and_error_scratch_recovery() {
        use crate::snapshot::CompactPageKind;

        struct ParityView {
            clusters_list: Vec<Cluster>,
            batches: HashMap<String, Arc<dyn ProtectedCandidateBatch>>,
            docs: Vec<VersionedDocument>,
            fail_fetch_key: Option<String>,
            fetch_gate_key: Option<String>,
            fetch_started: Option<Arc<Notify>>,
            fetch_release: Option<Arc<Notify>>,
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointView for ParityView {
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
                    object: std::borrow::Cow::Borrowed(&self.clusters_list[0].rerank_pages[0]),
                    watermark: self.docs.len() as u64,
                    first: &self.docs[0].document.key,
                    last: &self.docs.last().unwrap().document.key,
                    bytes: 128,
                    summary: None,
                }
            }
            fn clusters(&self) -> Option<&[Cluster]> {
                Some(&self.clusters_list)
            }
            fn compact_encoding(&self) -> Option<Encoding> {
                Some(Encoding::Int8)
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
                Ok(self.docs.clone())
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
                workspace: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                let map: Records = self
                    .docs
                    .iter()
                    .map(|r| (r.document.key.clone(), r.clone()))
                    .collect();
                let res = workspace.retain_page_records(
                    s3v_format::checkpoint::PackedRecordsStats {
                        record_count: map.len(),
                        header_bytes: 64,
                    },
                    map.len(),
                    CompactPageKind::Canonical,
                )?;
                Ok(CompactPageRecords::new(map, res))
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                reference: &ObjectRef,
                _: Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                if self.fetch_gate_key.as_deref() == Some(reference.key.as_str()) {
                    if let Some(started) = &self.fetch_started {
                        started.notify_one();
                    }
                    if let Some(release) = &self.fetch_release {
                        release.notified().await;
                    }
                } else {
                    tokio::task::yield_now().await;
                }
                if self.fail_fetch_key.as_deref() == Some(reference.key.as_str()) {
                    return Err(Error::Corrupt("injected fetch failure".into()));
                }
                Ok(Arc::clone(&self.batches[&reference.key]))
            }
        }

        // 10 clusters * 2 docs each = 20 docs; with fetch_window = 4 (microbatch_cap = 4),
        // cold misses trigger 3 microbatches (4 + 4 + 2) in one wave.
        let mut docs = Vec::new();
        let mut clusters = Vec::new();
        let mut batches: HashMap<String, Arc<dyn ProtectedCandidateBatch>> = HashMap::new();
        let rerank_ref = ObjectRef {
            key: "rerank-parity".into(),
            bytes: 1,
            sha256: String::new(),
        };
        for c in 0..10usize {
            let center = vec![(c as f64) * 0.5, 0.0];
            let d0 = doc(
                &format!("d{c}-0"),
                vec![(c as f32) * 0.5, 0.05],
                (c * 2 + 1) as u64,
            );
            let d1 = doc(
                &format!("d{c}-1"),
                vec![(c as f32) * 0.5 + 0.1, 0.05],
                (c * 2 + 2) as u64,
            );
            let payload = compact_candidates::encode(
                Encoding::Int8,
                &center,
                2,
                [(0u32, &d0), (0u32, &d1)].into_iter(),
            )
            .unwrap();
            let owned = compact_candidates::decode_owned(&payload, Encoding::Int8, 2).unwrap();
            let batch_key = format!("cand-parity-{c}");
            docs.push(d0);
            docs.push(d1);
            clusters.push(Cluster {
                center,
                pages: vec![ObjectRef {
                    key: batch_key.clone(),
                    bytes: 1024,
                    sha256: String::new(),
                }],
                encoding: Some(Encoding::Int8),
                rerank_pages: vec![rerank_ref.clone()],
                filter_terms: None,
                filter_hints: None,
                colocated_rerank: false,
                columnar_rerank_meta: Vec::new(),
                posting_row_offsets: Vec::new(),
                rerank_range_descriptors: Vec::new(),
            });
            batches.insert(
                batch_key,
                Arc::new(SizedBatch {
                    member: c,
                    page: owned,
                    resident_bytes: 1024,
                }),
            );
        }

        let key = make_test_checkpoint_key("parity");
        let cluster_refs: Vec<&Cluster> = clusters.iter().collect();
        let cpu = Arc::new(Semaphore::new(1));
        let workspace =
            SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let empty_overlay = Arc::new(replay_cache::ReplayOverlay {
            changed: BTreeSet::new(),
            records: Records::new(),
        });

        let healthy_view = ParityView {
            clusters_list: clusters.clone(),
            batches: batches.clone(),
            docs: docs.clone(),
            fail_fetch_key: None,
            fetch_gate_key: None,
            fetch_started: None,
            fetch_release: None,
        };

        // Pre-warmed non-pipelined cache vs cold multi-microbatch pipelined cache across
        // both truncated (`rerank = Some(3)`) and untruncated (`rerank = Some(30)`) runs.
        for (top_k, rerank_limit, expected_truncated) in
            [(2usize, 3usize, true), (20usize, 30usize, false)]
        {
            let warm_observer = Arc::new(CountingCandidateObserver::new());
            let mut warm_cache = SnapshotCache::new(
                8 * 1024 * 1024,
                Arc::new(DummyFactory),
                warm_observer.clone(),
            )
            .with_centroid_read_window(4);
            warm_cache.share_checkpoint_loads(true);
            for cluster in &clusters {
                let obj = &cluster.pages[0];
                warm_cache.compact_candidates.remember(
                    CheckpointPageKey {
                        checkpoint: Arc::new(key.clone()),
                        object: obj.clone(),
                    },
                    crate::snapshot::CachedCandidateBatch(Arc::clone(&batches[&obj.key])),
                    1024,
                );
            }

            let req = crate::CentroidQuery {
                vector: &[0.0, 0.0],
                top_k,
                probes: 10,
                filter: None,
            };
            let (non_pipe_hits, _, non_pipe_truncated, _) =
                search_compact_pages_timed_with_truncation(
                    &DummyStore,
                    &warm_cache,
                    Arc::clone(&cpu),
                    &workspace,
                    &key,
                    &healthy_view,
                    Encoding::Int8,
                    &cluster_refs,
                    &[],
                    &[],
                    &[],
                    &[],
                    req,
                    Some(rerank_limit),
                    Arc::clone(&empty_overlay),
                    None,
                )
                .await
                .unwrap();
            assert_eq!(warm_observer.candidate_reads(), 0);
            assert_eq!(non_pipe_truncated, expected_truncated);

            let pipe_cache = SnapshotCache::new(
                8 * 1024 * 1024,
                Arc::new(DummyFactory),
                Arc::new(UnitObserver),
            )
            .with_centroid_read_window(4);
            let (gate, control) =
                crate::snapshot::compact_workspace::CompactWorkspaceGate::channel();
            let mut gated_ws = SharedCompactWorkspaceBudget::with_capacity(
                8 * 1024 * 1024,
                Arc::new(UnitObserver),
            )
            .unwrap();
            gated_ws.set_workspace_gate(gate);

            let ev_counter = tokio::task::spawn_blocking(move || {
                let mut scored_batches = 0usize;
                while let Ok(ev) = control.events.recv_timeout(Duration::from_secs(2)) {
                    match ev {
                        crate::snapshot::compact_workspace::CompactWorkspaceEvent::Scored(_) => {
                            scored_batches += 1;
                            let _ = control.release.send(());
                        }
                        crate::snapshot::compact_workspace::CompactWorkspaceEvent::WorkerReturned => {
                            let _ = control.release.send(());
                        }
                        crate::snapshot::compact_workspace::CompactWorkspaceEvent::WorkspaceReleased => {
                            let _ = control.release.send(());
                            break;
                        }
                    }
                }
                scored_batches
            });

            let (pipe_hits, _, pipe_truncated, _) = search_compact_pages_timed_with_truncation(
                &DummyStore,
                &pipe_cache,
                Arc::clone(&cpu),
                &gated_ws,
                &key,
                &healthy_view,
                Encoding::Int8,
                &cluster_refs,
                &[],
                &[],
                &[],
                &[],
                req,
                Some(rerank_limit),
                Arc::clone(&empty_overlay),
                None,
            )
            .await
            .unwrap();
            let scored_batches = ev_counter.await.unwrap();
            assert!(
                scored_batches >= 2,
                "expected multi-microbatch pipelined scoring (got {scored_batches})"
            );
            assert_eq!(pipe_truncated, non_pipe_truncated);
            let non_pipe_summary: Vec<_> = non_pipe_hits
                .iter()
                .map(|h| (h.key.clone(), h.sequence, h.distance.to_bits()))
                .collect();
            let pipe_summary: Vec<_> = pipe_hits
                .iter()
                .map(|h| (h.key.clone(), h.sequence, h.distance.to_bits()))
                .collect();
            assert_eq!(pipe_summary, non_pipe_summary);
            assert_eq!(gated_ws.reserved_bytes(), 0);
        }

        // Fetch error during multi-microbatch pipelined wave must return scratch to pool,
        // release workspace reservations, and allow subsequent healthy searches to succeed.
        let req_parity = crate::CentroidQuery {
            vector: &[0.0, 0.0],
            top_k: 2,
            probes: 10,
            filter: None,
        };
        let (baseline_hits, _, baseline_truncated, _) = search_compact_pages_timed_with_truncation(
            &DummyStore,
            &SnapshotCache::new(
                8 * 1024 * 1024,
                Arc::new(DummyFactory),
                Arc::new(UnitObserver),
            )
            .with_centroid_read_window(4),
            Arc::clone(&cpu),
            &workspace,
            &key,
            &healthy_view,
            Encoding::Int8,
            &cluster_refs,
            &[],
            &[],
            &[],
            &[],
            req_parity,
            Some(3),
            Arc::clone(&empty_overlay),
            None,
        )
        .await
        .unwrap();

        let recovery_cache = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(DummyFactory),
            Arc::new(UnitObserver),
        )
        .with_centroid_read_window(4);
        let recovery_ws =
            SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let fetch_started = Arc::new(Notify::new());
        let fetch_release = Arc::new(Notify::new());
        let fetch_err_view = Arc::new(ParityView {
            clusters_list: clusters.clone(),
            batches: batches.clone(),
            docs: docs.clone(),
            fail_fetch_key: Some("cand-parity-9".into()),
            fetch_gate_key: Some("cand-parity-9".into()),
            fetch_started: Some(Arc::clone(&fetch_started)),
            fetch_release: Some(Arc::clone(&fetch_release)),
        });

        let release_task = tokio::spawn({
            let started = Arc::clone(&fetch_started);
            let release = Arc::clone(&fetch_release);
            async move {
                started.notified().await;
                release.notify_one();
            }
        });

        let fetch_err = search_compact_pages_timed_with_truncation(
            &DummyStore,
            &recovery_cache,
            Arc::clone(&cpu),
            &recovery_ws,
            &key,
            fetch_err_view.as_ref(),
            Encoding::Int8,
            &cluster_refs,
            &[],
            &[],
            &[],
            &[],
            req_parity,
            Some(3),
            Arc::clone(&empty_overlay),
            None,
        )
        .await
        .unwrap_err();
        release_task.await.unwrap();
        assert!(fetch_err.to_string().contains("injected fetch failure"));
        assert_eq!(recovery_ws.reserved_bytes(), 0);
        assert_eq!(recovery_cache.compact_wave_scratch.lock().len(), 1);

        // Reuse the same cache/pooled scratch and workspace on a healthy search.
        let (after_fetch_err_hits, _, after_fetch_err_truncated, _) =
            search_compact_pages_timed_with_truncation(
                &DummyStore,
                &recovery_cache,
                Arc::clone(&cpu),
                &recovery_ws,
                &key,
                &healthy_view,
                Encoding::Int8,
                &cluster_refs,
                &[],
                &[],
                &[],
                &[],
                req_parity,
                Some(3),
                Arc::clone(&empty_overlay),
                None,
            )
            .await
            .unwrap();
        assert_eq!(after_fetch_err_truncated, baseline_truncated);
        assert_eq!(
            after_fetch_err_hits
                .iter()
                .map(|h| (&h.key, h.sequence, h.distance.to_bits()))
                .collect::<Vec<_>>(),
            baseline_hits
                .iter()
                .map(|h| (&h.key, h.sequence, h.distance.to_bits()))
                .collect::<Vec<_>>()
        );
        assert_eq!(recovery_ws.reserved_bytes(), 0);

        // Worker error during later microbatch must release workspace reservations and recover
        // cleanly for subsequent queries.
        let worker_err_cache =
            SnapshotCache::new(0, Arc::new(DummyFactory), Arc::new(UnitObserver))
                .with_centroid_read_window(4);
        let mut bad_batches = batches;
        bad_batches.insert("cand-parity-6".into(), Arc::new(CorruptWorkerBatch));
        let worker_err_view = ParityView {
            clusters_list: clusters.clone(),
            batches: bad_batches,
            docs: docs.clone(),
            fail_fetch_key: None,
            fetch_gate_key: None,
            fetch_started: None,
            fetch_release: None,
        };
        let worker_err = search_compact_pages_timed_with_truncation(
            &DummyStore,
            &worker_err_cache,
            Arc::clone(&cpu),
            &recovery_ws,
            &key,
            &worker_err_view,
            Encoding::Int8,
            &cluster_refs,
            &[],
            &[],
            &[],
            &[],
            req_parity,
            Some(3),
            Arc::clone(&empty_overlay),
            None,
        )
        .await
        .unwrap_err();
        assert!(
            worker_err
                .to_string()
                .contains("injected worker scoring error")
        );
        assert_eq!(recovery_ws.reserved_bytes(), 0);

        let (after_worker_err_hits, _, after_worker_err_truncated, _) =
            search_compact_pages_timed_with_truncation(
                &DummyStore,
                &worker_err_cache,
                cpu,
                &recovery_ws,
                &key,
                &healthy_view,
                Encoding::Int8,
                &cluster_refs,
                &[],
                &[],
                &[],
                &[],
                req_parity,
                Some(3),
                empty_overlay,
                None,
            )
            .await
            .unwrap();
        assert_eq!(after_worker_err_truncated, baseline_truncated);
        assert_eq!(
            after_worker_err_hits
                .iter()
                .map(|h| (&h.key, h.sequence, h.distance.to_bits()))
                .collect::<Vec<_>>(),
            baseline_hits
                .iter()
                .map(|h| (&h.key, h.sequence, h.distance.to_bits()))
                .collect::<Vec<_>>()
        );
        assert_eq!(recovery_ws.reserved_bytes(), 0);
    }

    #[tokio::test]
    async fn globally_pruned_filtered_shard_still_scores_wal_overlay_and_skips_rerank_reads() {
        use crate::snapshot::CanonicalPageIdentity;
        use s3v_filter::Filter;
        use s3v_proto::Document;

        struct CountingRerankView {
            cluster: Cluster,
            batch: Arc<dyn ProtectedCandidateBatch>,
            rerank_calls: AtomicUsize,
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointView for CountingRerankView {
            fn packed(&self) -> bool {
                true
            }
            fn page_count(&self) -> usize {
                1
            }
            fn page_may_match(&self, _: usize, _: &Filter) -> bool {
                true
            }
            fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
                CanonicalPageIdentity {
                    object: std::borrow::Cow::Borrowed(&self.cluster.rerank_pages[0]),
                    watermark: 1,
                    first: "cold-far",
                    last: "cold-far",
                    bytes: 128,
                    summary: None,
                }
            }
            fn clusters(&self) -> Option<&[Cluster]> {
                Some(std::slice::from_ref(&self.cluster))
            }
            fn compact_encoding(&self) -> Option<Encoding> {
                Some(Encoding::Int8)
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
                self.rerank_calls.fetch_add(1, Ordering::SeqCst);
                unreachable!("globally pruned shard must not fetch rerank pages")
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
                self.rerank_calls.fetch_add(1, Ordering::SeqCst);
                unreachable!("globally pruned shard must not fetch rerank pages")
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                Ok(Arc::clone(&self.batch))
            }
            async fn read_selected_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: SelectedRerankRequest<'_>,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                self.rerank_calls.fetch_add(1, Ordering::SeqCst);
                unreachable!("globally pruned shard must not fetch selective rerank pages")
            }
        }

        let center = vec![0.0_f64, 0.0];
        let cold_doc = VersionedDocument {
            sequence: 1,
            document: Document {
                key: "cold-far".into(),
                vector: vec![9.0, 0.0],
                metadata: BTreeMap::from([("tag".into(), serde_json::json!("target"))]),
                text: None,
            },
        };
        let encoded = compact_candidates::encode(
            Encoding::Int8,
            &center,
            2,
            std::iter::once((0u32, &cold_doc)),
        )
        .unwrap();
        let owned = compact_candidates::decode_owned(&encoded, Encoding::Int8, 2).unwrap();
        let batch: Arc<dyn ProtectedCandidateBatch> = Arc::new(SizedBatch {
            member: 0,
            page: owned,
            resident_bytes: 1024,
        });
        let cluster = Cluster {
            center,
            pages: vec![ObjectRef {
                key: "cand-cold".into(),
                bytes: 256,
                sha256: String::new(),
            }],
            encoding: Some(Encoding::Int8),
            rerank_pages: vec![ObjectRef {
                key: "rerank-cold".into(),
                bytes: 256,
                sha256: String::new(),
            }],
            filter_terms: None,
            filter_hints: None,
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: vec![0],
            rerank_range_descriptors: Vec::new(),
        };
        let view = CountingRerankView {
            cluster: cluster.clone(),
            batch,
            rerank_calls: AtomicUsize::new(0),
        };
        let key = make_test_checkpoint_key("pruned-wal");
        let wal_doc = VersionedDocument {
            sequence: 2,
            document: Document {
                key: "wal-match".into(),
                vector: vec![0.2, 0.0],
                metadata: BTreeMap::from([("tag".into(), serde_json::json!("target"))]),
                text: None,
            },
        };
        let overlay = Arc::new(crate::snapshot::replay_cache::ReplayOverlay {
            changed: BTreeSet::new(),
            records: BTreeMap::from([(wal_doc.document.key.clone(), wal_doc)]),
        });
        let filter = Filter::Eq {
            field: "tag".into(),
            value: serde_json::Value::String("target".into()),
        };
        let coord = Arc::new(GlobalRerankCoordinator::new(2, 1));
        let cluster_refs = [&cluster];
        let cache = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(DummyFactory),
            Arc::new(UnitObserver),
        );
        let ws =
            SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let cpu = Arc::new(Semaphore::new(2));

        let (pruned_res, _sibling) = tokio::join!(
            with_global_rerank_shard(coord.clone(), 0, async {
                search_compact_pages_timed_with_truncation(
                    &DummyStore,
                    &cache,
                    cpu,
                    &ws,
                    &key,
                    &view,
                    Encoding::Int8,
                    &cluster_refs,
                    &[],
                    &[],
                    &[],
                    &[],
                    crate::CentroidQuery {
                        vector: &[0.0, 0.0],
                        top_k: 2,
                        probes: 1,
                        filter: Some(&filter),
                    },
                    Some(4),
                    overlay,
                    None,
                )
                .await
                .unwrap()
            }),
            with_global_rerank_shard(coord.clone(), 1, async {
                coord
                    .submit_and_wait(
                        1,
                        Encoding::Int8,
                        vec![GlobalRerankCandidate {
                            distance: 0.01,
                            sequence: 99,
                            local_idx: 0,
                            proven_match: true,
                        }],
                    )
                    .await
            }),
        );

        let (hits, records, _, globally_pruned) = pruned_res;
        assert!(
            globally_pruned,
            "distant unresolved shard must be pruned by proven cutoff"
        );
        assert_eq!(
            view.rerank_calls.load(Ordering::SeqCst),
            0,
            "pruned shard must perform 0 rerank page reads"
        );
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].key, "wal-match");
        assert!(records.contains_key("wal-match"));
    }

    #[tokio::test]
    async fn warm_derived_filtered_shard_prunes_distant_cold_shard_without_manual_proven_injection()
    {
        use crate::snapshot::CanonicalPageIdentity;
        use s3v_filter::Filter;
        use s3v_proto::Document;

        struct MultiRoleView {
            cluster: Cluster,
            batch: Arc<dyn ProtectedCandidateBatch>,
            rerank_docs: Vec<VersionedDocument>,
            rerank_calls: AtomicUsize,
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointView for MultiRoleView {
            fn packed(&self) -> bool {
                true
            }
            fn page_count(&self) -> usize {
                1
            }
            fn page_may_match(&self, _: usize, _: &Filter) -> bool {
                true
            }
            fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
                CanonicalPageIdentity {
                    object: std::borrow::Cow::Borrowed(&self.cluster.rerank_pages[0]),
                    watermark: self.rerank_docs.len() as u64,
                    first: &self.rerank_docs[0].document.key,
                    last: &self.rerank_docs.last().unwrap().document.key,
                    bytes: 256,
                    summary: None,
                }
            }
            fn clusters(&self) -> Option<&[Cluster]> {
                Some(std::slice::from_ref(&self.cluster))
            }
            fn compact_encoding(&self) -> Option<Encoding> {
                Some(Encoding::Int8)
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
                self.rerank_calls.fetch_add(1, Ordering::SeqCst);
                Ok(self.rerank_docs.clone())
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
                workspace: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                self.rerank_calls.fetch_add(1, Ordering::SeqCst);
                let map: Records = self
                    .rerank_docs
                    .iter()
                    .map(|d| (d.document.key.clone(), d.clone()))
                    .collect();
                let res = workspace.retain_page_records(
                    s3v_format::checkpoint::PackedRecordsStats {
                        record_count: map.len(),
                        header_bytes: 64,
                    },
                    map.len(),
                    crate::snapshot::CompactPageKind::Canonical,
                )?;
                Ok(CompactPageRecords::new(map, res))
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                Ok(Arc::clone(&self.batch))
            }
            async fn read_selected_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                request: SelectedRerankRequest<'_>,
                workspace: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                self.rerank_calls.fetch_add(1, Ordering::SeqCst);
                let mut map = Records::new();
                for sel in request.selected {
                    if let Some(doc) = self
                        .rerank_docs
                        .iter()
                        .find(|d| d.document.key == sel.key && d.sequence == sel.sequence)
                    {
                        map.insert(doc.document.key.clone(), doc.clone());
                    }
                }
                let res = workspace.retain_page_records(
                    s3v_format::checkpoint::PackedRecordsStats {
                        record_count: map.len(),
                        header_bytes: 64,
                    },
                    map.len(),
                    crate::snapshot::CompactPageKind::Canonical,
                )?;
                Ok(CompactPageRecords::new(map, res))
            }
        }

        let make_role = |prefix: &str,
                         docs: Vec<VersionedDocument>,
                         warm_cache: Option<&SnapshotCache>,
                         key: &CheckpointKey| {
            let center = vec![0.0_f64, 0.0];
            let encoded = compact_candidates::encode(
                Encoding::Int8,
                &center,
                2,
                docs.iter().map(|d| (0u32, d)),
            )
            .unwrap();
            let owned = compact_candidates::decode_owned(&encoded, Encoding::Int8, 2).unwrap();
            let rerank_ref = ObjectRef {
                key: format!("{prefix}-rerank"),
                bytes: 256,
                sha256: String::new(),
            };
            let cluster = Cluster {
                center,
                pages: vec![ObjectRef {
                    key: format!("{prefix}-cand"),
                    bytes: 256,
                    sha256: String::new(),
                }],
                encoding: Some(Encoding::Int8),
                rerank_pages: vec![rerank_ref.clone()],
                filter_terms: None,
                filter_hints: None,
                colocated_rerank: false,
                columnar_rerank_meta: Vec::new(),
                posting_row_offsets: vec![0],
                rerank_range_descriptors: Vec::new(),
            };
            if let Some(cache) = warm_cache {
                let mut page = crate::snapshot::CachedRerankPage::from_validated_sorted_vec(
                    docs.clone(),
                    s3v_proto::Metric::Euclidean,
                );
                page.attach_derived_pool(
                    Arc::clone(&cache.byte_pool),
                    Some(Arc::clone(&cache.derived_filter_bytes)),
                );
                let rerank_key = CheckpointPageKey {
                    checkpoint: Arc::new(key.clone()),
                    object: rerank_ref,
                };
                cache.compact_rerank_pages.remember(rerank_key, page, 1024);
            }
            let batch: Arc<dyn ProtectedCandidateBatch> = Arc::new(SizedBatch {
                member: 0,
                page: owned,
                resident_bytes: 1024,
            });
            MultiRoleView {
                cluster,
                batch,
                rerank_docs: docs,
                rerank_calls: AtomicUsize::new(0),
            }
        };

        let key0 = make_test_checkpoint_key("warm-s0");
        let key1 = make_test_checkpoint_key("cold-s1");
        let key2 = make_test_checkpoint_key("cold-s2");
        let mut warm_cache0 = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(DummyFactory),
            Arc::new(UnitObserver),
        );
        warm_cache0.share_checkpoint_loads(true);
        let mut cold_cache1 = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(DummyFactory),
            Arc::new(UnitObserver),
        );
        cold_cache1.share_checkpoint_loads(true);
        let mut cold_cache2 = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(DummyFactory),
            Arc::new(UnitObserver),
        );
        cold_cache2.share_checkpoint_loads(true);

        let view0 = make_role(
            "s0",
            vec![
                VersionedDocument {
                    sequence: 1,
                    document: Document {
                        key: "w-drop".into(),
                        vector: vec![0.05, 0.0],
                        metadata: BTreeMap::from([("tag".into(), serde_json::json!("skip"))]),
                        text: None,
                    },
                },
                VersionedDocument {
                    sequence: 2,
                    document: Document {
                        key: "w-keep-0".into(),
                        vector: vec![0.1, 0.0],
                        metadata: BTreeMap::from([("tag".into(), serde_json::json!("target"))]),
                        text: None,
                    },
                },
                VersionedDocument {
                    sequence: 3,
                    document: Document {
                        key: "w-keep-1".into(),
                        vector: vec![0.2, 0.0],
                        metadata: BTreeMap::from([("tag".into(), serde_json::json!("target"))]),
                        text: None,
                    },
                },
            ],
            Some(&warm_cache0),
            &key0,
        );
        let view1 = make_role(
            "s1",
            vec![
                VersionedDocument {
                    sequence: 4,
                    document: Document {
                        key: "cold-close".into(),
                        vector: vec![0.14, 0.0],
                        metadata: BTreeMap::from([("tag".into(), serde_json::json!("target"))]),
                        text: None,
                    },
                },
                VersionedDocument {
                    sequence: 5,
                    document: Document {
                        key: "cold-far".into(),
                        vector: vec![2.0, 0.0],
                        metadata: BTreeMap::from([("tag".into(), serde_json::json!("target"))]),
                        text: None,
                    },
                },
            ],
            None,
            &key1,
        );
        let view2 = make_role(
            "s2",
            vec![VersionedDocument {
                sequence: 6,
                document: Document {
                    key: "cold-only-far".into(),
                    vector: vec![3.0, 0.0],
                    metadata: BTreeMap::from([("tag".into(), serde_json::json!("target"))]),
                    text: None,
                },
            }],
            None,
            &key2,
        );

        let empty_overlay = Arc::new(crate::snapshot::replay_cache::ReplayOverlay {
            changed: BTreeSet::new(),
            records: Records::new(),
        });
        let filter = Filter::Eq {
            field: "tag".into(),
            value: serde_json::Value::String("target".into()),
        };
        let coord = Arc::new(GlobalRerankCoordinator::new_filtered_with_cutoff(
            3, 2, None,
        ));
        let ws =
            SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let cpu = Arc::new(Semaphore::new(4));
        let query = crate::CentroidQuery {
            vector: &[0.0, 0.0],
            top_k: 2,
            probes: 1,
            filter: Some(&filter),
        };
        let c0_refs = [&view0.cluster];
        let c1_refs = [&view1.cluster];
        let c2_refs = [&view2.cluster];

        let (r0, r1, r2) = tokio::join!(
            with_global_rerank_shard(coord.clone(), 0, async {
                search_compact_pages_timed_with_truncation(
                    &DummyStore,
                    &warm_cache0,
                    Arc::clone(&cpu),
                    &ws,
                    &key0,
                    &view0,
                    Encoding::Int8,
                    &c0_refs,
                    &[],
                    &[],
                    &[],
                    &[],
                    query,
                    Some(4),
                    Arc::clone(&empty_overlay),
                    None,
                )
                .await
                .unwrap()
            }),
            with_global_rerank_shard(coord.clone(), 1, async {
                search_compact_pages_timed_with_truncation(
                    &DummyStore,
                    &cold_cache1,
                    Arc::clone(&cpu),
                    &ws,
                    &key1,
                    &view1,
                    Encoding::Int8,
                    &c1_refs,
                    &[],
                    &[],
                    &[],
                    &[],
                    query,
                    Some(4),
                    Arc::clone(&empty_overlay),
                    None,
                )
                .await
                .unwrap()
            }),
            with_global_rerank_shard(coord.clone(), 2, async {
                search_compact_pages_timed_with_truncation(
                    &DummyStore,
                    &cold_cache2,
                    Arc::clone(&cpu),
                    &ws,
                    &key2,
                    &view2,
                    Encoding::Int8,
                    &c2_refs,
                    &[],
                    &[],
                    &[],
                    &[],
                    query,
                    Some(4),
                    Arc::clone(&empty_overlay),
                    None,
                )
                .await
                .unwrap()
            }),
        );

        let (hits0, _, _, _) = r0;
        let (hits1, _, _, pruned1) = r1;
        let (hits2, _, _, pruned2) = r2;
        assert_eq!(
            hits0.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
            vec!["w-keep-0", "w-keep-1"]
        );
        assert!(pruned1, "shard 1 should prune distant cold-far");
        assert_eq!(
            hits1.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
            vec!["cold-close"]
        );
        assert!(
            pruned2,
            "shard 2 should prune distant cold-only-far completely"
        );
        assert!(hits2.is_empty());
        assert_eq!(view2.rerank_calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn filtered_equal_distance_ties_produce_identical_top_k_cold_and_warm() {
        use crate::snapshot::CanonicalPageIdentity;
        use s3v_filter::Filter;
        use s3v_proto::Document;

        struct TieView {
            cluster: Cluster,
            batch: Arc<dyn ProtectedCandidateBatch>,
            docs: Vec<VersionedDocument>,
            rerank_calls: AtomicUsize,
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointView for TieView {
            fn packed(&self) -> bool {
                true
            }
            fn page_count(&self) -> usize {
                1
            }
            fn page_may_match(&self, _: usize, _: &Filter) -> bool {
                true
            }
            fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
                CanonicalPageIdentity {
                    object: std::borrow::Cow::Borrowed(&self.cluster.rerank_pages[0]),
                    watermark: 1,
                    first: &self.docs[0].document.key,
                    last: &self.docs[0].document.key,
                    bytes: 128,
                    summary: None,
                }
            }
            fn clusters(&self) -> Option<&[Cluster]> {
                Some(std::slice::from_ref(&self.cluster))
            }
            fn compact_encoding(&self) -> Option<Encoding> {
                Some(Encoding::Int8)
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
                self.rerank_calls.fetch_add(1, Ordering::SeqCst);
                Ok(self.docs.clone())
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
                workspace: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                self.rerank_calls.fetch_add(1, Ordering::SeqCst);
                let map: Records = self
                    .docs
                    .iter()
                    .map(|d| (d.document.key.clone(), d.clone()))
                    .collect();
                let res = workspace.retain_page_records(
                    s3v_format::checkpoint::PackedRecordsStats {
                        record_count: map.len(),
                        header_bytes: 64,
                    },
                    map.len(),
                    crate::snapshot::CompactPageKind::Canonical,
                )?;
                Ok(CompactPageRecords::new(map, res))
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                Ok(Arc::clone(&self.batch))
            }
            async fn read_selected_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                request: SelectedRerankRequest<'_>,
                workspace: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                self.rerank_calls.fetch_add(1, Ordering::SeqCst);
                let mut map = Records::new();
                for sel in request.selected {
                    if let Some(doc) = self
                        .docs
                        .iter()
                        .find(|d| d.document.key == sel.key && d.sequence == sel.sequence)
                    {
                        map.insert(doc.document.key.clone(), doc.clone());
                    }
                }
                let res = workspace.retain_page_records(
                    s3v_format::checkpoint::PackedRecordsStats {
                        record_count: map.len(),
                        header_bytes: 64,
                    },
                    map.len(),
                    crate::snapshot::CompactPageKind::Canonical,
                )?;
                Ok(CompactPageRecords::new(map, res))
            }
        }

        let make_tie_shard = |name: &str, key_str: &str, vec: Vec<f32>, seq: u64| {
            let center = vec![0.0_f64, 0.0];
            let doc = VersionedDocument {
                sequence: seq,
                document: Document {
                    key: key_str.into(),
                    vector: vec,
                    metadata: BTreeMap::from([("tag".into(), serde_json::json!("target"))]),
                    text: None,
                },
            };
            let docs = vec![doc];
            let encoded = compact_candidates::encode(
                Encoding::Int8,
                &center,
                2,
                docs.iter().map(|d| (0u32, d)),
            )
            .unwrap();
            let owned = compact_candidates::decode_owned(&encoded, Encoding::Int8, 2).unwrap();
            let rerank_ref = ObjectRef {
                key: format!("{name}-rerank"),
                bytes: 128,
                sha256: String::new(),
            };
            let cluster = Cluster {
                center,
                pages: vec![ObjectRef {
                    key: format!("{name}-cand"),
                    bytes: 128,
                    sha256: String::new(),
                }],
                encoding: Some(Encoding::Int8),
                rerank_pages: vec![rerank_ref.clone()],
                filter_terms: None,
                filter_hints: None,
                colocated_rerank: false,
                columnar_rerank_meta: Vec::new(),
                posting_row_offsets: vec![0],
                rerank_range_descriptors: Vec::new(),
            };
            let view = TieView {
                cluster,
                batch: Arc::new(SizedBatch {
                    member: 0,
                    page: owned,
                    resident_bytes: 1024,
                }),
                docs: docs.clone(),
                rerank_calls: AtomicUsize::new(0),
            };
            (view, docs, rerank_ref)
        };

        let empty_overlay = Arc::new(crate::snapshot::replay_cache::ReplayOverlay {
            changed: BTreeSet::new(),
            records: Records::new(),
        });
        let filter = Filter::Eq {
            field: "tag".into(),
            value: serde_json::Value::String("target".into()),
        };
        let ws =
            SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let cpu = Arc::new(Semaphore::new(4));
        let query = crate::CentroidQuery {
            vector: &[0.0, 0.0],
            top_k: 1,
            probes: 1,
            filter: Some(&filter),
        };

        let mut winners = Vec::new();
        for warm in [false, true] {
            let (v0, docs0, rr0) = make_tie_shard("tie-z", "doc-z", vec![0.1, 0.0], 1);
            let (v1, docs1, rr1) = make_tie_shard("tie-a", "doc-a", vec![0.1, 0.0], 5);
            let (v2, _, _) = make_tie_shard("tie-far", "doc-far", vec![2.0, 0.0], 2);

            let k0 = make_test_checkpoint_key(&format!("tie0-{warm}"));
            let k1 = make_test_checkpoint_key(&format!("tie1-{warm}"));
            let k2 = make_test_checkpoint_key(&format!("tie2-{warm}"));

            let mut c0 = SnapshotCache::new(
                8 * 1024 * 1024,
                Arc::new(DummyFactory),
                Arc::new(UnitObserver),
            );
            c0.share_checkpoint_loads(true);
            let mut c1 = SnapshotCache::new(
                8 * 1024 * 1024,
                Arc::new(DummyFactory),
                Arc::new(UnitObserver),
            );
            c1.share_checkpoint_loads(true);
            let mut c2 = SnapshotCache::new(
                8 * 1024 * 1024,
                Arc::new(DummyFactory),
                Arc::new(UnitObserver),
            );
            c2.share_checkpoint_loads(true);

            if warm {
                for (cache, ck, docs, rr) in [(&c0, &k0, docs0, rr0), (&c1, &k1, docs1, rr1)] {
                    let mut page = crate::snapshot::CachedRerankPage::from_validated_sorted_vec(
                        docs,
                        s3v_proto::Metric::Euclidean,
                    );
                    page.attach_derived_pool(
                        Arc::clone(&cache.byte_pool),
                        Some(Arc::clone(&cache.derived_filter_bytes)),
                    );
                    cache.compact_rerank_pages.remember(
                        CheckpointPageKey {
                            checkpoint: Arc::new(ck.clone()),
                            object: rr,
                        },
                        page,
                        1024,
                    );
                }
            }

            let coord = Arc::new(GlobalRerankCoordinator::new_filtered_with_cutoff(
                3, 1, None,
            ));
            let r0_ref = [&v0.cluster];
            let r1_ref = [&v1.cluster];
            let r2_ref = [&v2.cluster];
            let (res0, res1, res2) = tokio::join!(
                with_global_rerank_shard(coord.clone(), 0, async {
                    search_compact_pages_timed_with_truncation(
                        &DummyStore,
                        &c0,
                        Arc::clone(&cpu),
                        &ws,
                        &k0,
                        &v0,
                        Encoding::Int8,
                        &r0_ref,
                        &[],
                        &[],
                        &[],
                        &[],
                        query,
                        Some(4),
                        Arc::clone(&empty_overlay),
                        None,
                    )
                    .await
                    .unwrap()
                }),
                with_global_rerank_shard(coord.clone(), 1, async {
                    search_compact_pages_timed_with_truncation(
                        &DummyStore,
                        &c1,
                        Arc::clone(&cpu),
                        &ws,
                        &k1,
                        &v1,
                        Encoding::Int8,
                        &r1_ref,
                        &[],
                        &[],
                        &[],
                        &[],
                        query,
                        Some(4),
                        Arc::clone(&empty_overlay),
                        None,
                    )
                    .await
                    .unwrap()
                }),
                with_global_rerank_shard(coord.clone(), 2, async {
                    search_compact_pages_timed_with_truncation(
                        &DummyStore,
                        &c2,
                        Arc::clone(&cpu),
                        &ws,
                        &k2,
                        &v2,
                        Encoding::Int8,
                        &r2_ref,
                        &[],
                        &[],
                        &[],
                        &[],
                        query,
                        Some(4),
                        Arc::clone(&empty_overlay),
                        None,
                    )
                    .await
                    .unwrap()
                }),
            );
            let mut merged = res0.0;
            merged.extend(res1.0);
            merged.extend(res2.0);
            merged.sort_by(|a, b| {
                a.distance
                    .total_cmp(&b.distance)
                    .then_with(|| a.key.cmp(&b.key))
            });
            assert_eq!(merged[0].key, "doc-a", "warm={warm}");
            if warm {
                assert!(res2.3, "warm proven cutoff must prune far shard");
                assert_eq!(v2.rerank_calls.load(Ordering::SeqCst), 0);
            }
            winners.push(merged[0].key.clone());
        }
        assert_eq!(winners, vec!["doc-a", "doc-a"]);
    }

    struct DecodeAdmissionView {
        clusters_list: Vec<Cluster>,
        batches: BTreeMap<String, Arc<dyn ProtectedCandidateBatch>>,
        docs: Vec<VersionedDocument>,
        wait_for_decode_permit: bool,
        use_blocking_decode: bool,
        fetch_barrier: Option<Arc<tokio::sync::Barrier>>,
    }

    #[async_trait::async_trait]
    impl ProtectedCheckpointView for DecodeAdmissionView {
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
                object: std::borrow::Cow::Borrowed(&self.clusters_list[0].rerank_pages[0]),
                watermark: self.docs.len() as u64,
                first: &self.docs[0].document.key,
                last: &self.docs.last().unwrap().document.key,
                bytes: 128,
                summary: None,
            }
        }
        fn clusters(&self) -> Option<&[Cluster]> {
            Some(&self.clusters_list)
        }
        fn compact_encoding(&self) -> Option<Encoding> {
            Some(Encoding::Int8)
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
            Ok(self.docs.clone())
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
            workspace: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            let map: Records = self
                .docs
                .iter()
                .map(|r| (r.document.key.clone(), r.clone()))
                .collect();
            let res = workspace.retain_page_records(
                s3v_format::checkpoint::PackedRecordsStats {
                    record_count: map.len(),
                    header_bytes: 64,
                },
                map.len(),
                crate::snapshot::CompactPageKind::Canonical,
            )?;
            Ok(CompactPageRecords::new(map, res))
        }
        async fn read_candidate_batch(
            &self,
            store: SnapshotReadRef<'_>,
            reference: &ObjectRef,
            encoding: Encoding,
        ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
            self.read_candidate_batch_with_cpu(store, reference, encoding, None)
                .await
        }
        async fn read_candidate_batch_with_cpu(
            &self,
            _: SnapshotReadRef<'_>,
            reference: &ObjectRef,
            _: Encoding,
            cpu: Option<crate::snapshot::CandidateDecodeBudget>,
        ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
            if let Some(barrier) = &self.fetch_barrier {
                barrier.wait().await;
            }
            let (_query_permit, permit) = if let Some(budget) = cpu {
                let query_permit = if let Some(gate) = budget.query_gate {
                    Some(
                        gate.acquire_owned()
                            .await
                            .map_err(|_| Error::Capacity("CPU operations".into()))?,
                    )
                } else {
                    None
                };
                let permit = if self.wait_for_decode_permit && !budget.wait.is_zero() {
                    Some(
                        tokio::time::timeout(budget.wait, budget.shared.acquire_owned())
                            .await
                            .map_err(|_| Error::Capacity("CPU operations".into()))?
                            .map_err(|_| Error::Capacity("CPU operations".into()))?,
                    )
                } else {
                    Some(
                        budget
                            .shared
                            .try_acquire_owned()
                            .map_err(|_| Error::Capacity("CPU operations".into()))?,
                    )
                };
                (query_permit, permit)
            } else {
                (None, None)
            };
            let batch = self
                .batches
                .get(&reference.key)
                .cloned()
                .ok_or_else(|| Error::Corrupt("missing decode admission test batch".into()))?;
            if self.use_blocking_decode {
                tokio::task::spawn_blocking(move || {
                    let _query_permit = _query_permit;
                    let _permit = permit;
                    std::thread::yield_now();
                    batch
                })
                .await
                .map_err(|_| Error::Dependency("decode worker failed".into()))
            } else {
                Ok(batch)
            }
        }
    }

    type DecodeAdmissionFixture = (
        Vec<Cluster>,
        BTreeMap<String, Arc<dyn ProtectedCandidateBatch>>,
        Vec<VersionedDocument>,
    );

    fn make_decode_fixture(count: usize, suffix: &str) -> DecodeAdmissionFixture {
        let rerank_ref = ObjectRef {
            key: format!("rerank-{suffix}"),
            bytes: 512,
            sha256: String::new(),
        };
        let mut clusters = Vec::with_capacity(count);
        let mut batches: BTreeMap<String, Arc<dyn ProtectedCandidateBatch>> = BTreeMap::new();
        let mut docs = Vec::with_capacity(count);
        for i in 0..count {
            let key = format!("cand-dec-{suffix}-{i}");
            let doc_i = doc(
                &format!("doc-{suffix}-{i}"),
                vec![(i as f32) * 10.0, 0.0],
                (i + 1) as u64,
            );
            let payload = compact_candidates::encode(
                Encoding::Int8,
                &[(i as f64) * 10.0, 0.0],
                2,
                std::iter::once((0u32, &doc_i)),
            )
            .unwrap();
            let owned = compact_candidates::decode_owned(&payload, Encoding::Int8, 2).unwrap();
            batches.insert(
                key.clone(),
                Arc::new(SizedBatch {
                    member: i,
                    page: owned,
                    resident_bytes: 1024,
                }),
            );
            docs.push(doc_i);
            clusters.push(Cluster {
                center: vec![(i as f64) * 10.0, 0.0],
                pages: vec![ObjectRef {
                    key,
                    bytes: 1024,
                    sha256: String::new(),
                }],
                encoding: Some(Encoding::Int8),
                rerank_pages: vec![rerank_ref.clone()],
                filter_terms: None,
                filter_hints: None,
                colocated_rerank: false,
                columnar_rerank_meta: Vec::new(),
                posting_row_offsets: Vec::new(),
                rerank_range_descriptors: Vec::new(),
            });
        }
        (clusters, batches, docs)
    }

    #[tokio::test]
    async fn mixed_cache_hits_and_misses_preserve_cached_winner_with_zero_wait_single_cpu() {
        let (clusters, batches, docs) = make_decode_fixture(2, "mixed");
        let key = make_test_checkpoint_key("mixed");
        let cache = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(DummyFactory),
            Arc::new(UnitObserver),
        )
        .with_centroid_read_window(4)
        .with_candidate_decode_limit(1);
        cache.compact_candidates.remember(
            CheckpointPageKey {
                checkpoint: Arc::new(key.clone()),
                object: clusters[0].pages[0].clone(),
            },
            CachedCandidateBatch(Arc::clone(&batches[&clusters[0].pages[0].key])),
            1024,
        );
        let view = DecodeAdmissionView {
            clusters_list: clusters.clone(),
            batches,
            docs,
            wait_for_decode_permit: false,
            use_blocking_decode: false,
            fetch_barrier: None,
        };
        let cpu = Arc::new(Semaphore::new(1));
        let ws =
            SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let empty_overlay = Arc::new(replay_cache::ReplayOverlay {
            changed: BTreeSet::new(),
            records: Records::new(),
        });
        let qvec = [0.0_f32, 0.0];
        let req = crate::CentroidQuery {
            vector: &qvec,
            top_k: 2,
            probes: 2,
            filter: None,
        };
        let cluster_refs: Vec<&Cluster> = clusters.iter().collect();
        let (hits, _, _, _) = search_compact_pages_timed_with_truncation(
            &DummyStore,
            &cache,
            cpu,
            &ws,
            &key,
            &view,
            Encoding::Int8,
            &cluster_refs,
            &[],
            &[],
            &[],
            &[],
            req,
            Some(2),
            empty_overlay,
            None,
        )
        .await
        .unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(
            hits[0].key, "doc-mixed-0",
            "cached winning hit must be scored"
        );
        assert_eq!(hits[1].key, "doc-mixed-1");
    }

    #[tokio::test]
    async fn non_pipelined_all_miss_batch_below_pipeline_threshold_scores_with_single_decode_permit()
     {
        let (clusters, batches, docs) = make_decode_fixture(2, "nonpipe-allmiss");
        let key = make_test_checkpoint_key("nonpipe-allmiss");
        let cache = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(DummyFactory),
            Arc::new(UnitObserver),
        )
        .with_centroid_read_window(4)
        .with_candidate_decode_limit(1);
        let view = DecodeAdmissionView {
            clusters_list: clusters.clone(),
            batches,
            docs,
            wait_for_decode_permit: false,
            use_blocking_decode: true,
            fetch_barrier: None,
        };
        let cpu = Arc::new(Semaphore::new(1));
        let ws =
            SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let empty_overlay = Arc::new(replay_cache::ReplayOverlay {
            changed: BTreeSet::new(),
            records: Records::new(),
        });
        let qvec = [0.0_f32, 0.0];
        let req = crate::CentroidQuery {
            vector: &qvec,
            top_k: 2,
            probes: 2,
            filter: None,
        };
        let cluster_refs: Vec<&Cluster> = clusters.iter().collect();
        let (hits, _, _, _) = search_compact_pages_timed_with_truncation(
            &DummyStore,
            &cache,
            cpu,
            &ws,
            &key,
            &view,
            Encoding::Int8,
            &cluster_refs,
            &[],
            &[],
            &[],
            &[],
            req,
            Some(2),
            empty_overlay,
            None,
        )
        .await
        .unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].key, "doc-nonpipe-allmiss-0");
        assert_eq!(hits[1].key, "doc-nonpipe-allmiss-1");
    }

    #[tokio::test]
    async fn pipelined_decode_does_not_deadlock_on_single_scoring_cpu_permit() {
        let (clusters, batches, docs) = make_decode_fixture(6, "pipe-nodeadlock");
        let key = make_test_checkpoint_key("pipe-nodeadlock");
        let mut cache = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(DummyFactory),
            Arc::new(UnitObserver),
        )
        .with_centroid_read_window(4)
        .with_candidate_decode_limit(1);
        cache.set_centroid_scoring_cpu_wait(Duration::from_millis(200));
        let view = DecodeAdmissionView {
            clusters_list: clusters.clone(),
            batches,
            docs,
            wait_for_decode_permit: true,
            use_blocking_decode: true,
            fetch_barrier: None,
        };
        let cpu = Arc::new(Semaphore::new(1));
        let ws =
            SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let empty_overlay = Arc::new(replay_cache::ReplayOverlay {
            changed: BTreeSet::new(),
            records: Records::new(),
        });
        let qvec = [0.0_f32, 0.0];
        let req = crate::CentroidQuery {
            vector: &qvec,
            top_k: 3,
            probes: 6,
            filter: None,
        };
        let cluster_refs: Vec<&Cluster> = clusters.iter().collect();
        let (hits, _, _, _) = tokio::time::timeout(
            Duration::from_secs(5),
            search_compact_pages_timed_with_truncation(
                &DummyStore,
                &cache,
                cpu,
                &ws,
                &key,
                &view,
                Encoding::Int8,
                &cluster_refs,
                &[],
                &[],
                &[],
                &[],
                req,
                Some(3),
                empty_overlay,
                None,
            ),
        )
        .await
        .expect("pipelined search with separate decode semaphore must not deadlock")
        .unwrap();
        assert_eq!(hits[0].key, "doc-pipe-nodeadlock-0");
    }

    #[tokio::test]
    async fn zero_wait_query_keeps_parallel_storage_fetches_while_serializing_decode() {
        let (clusters, batches, docs) = make_decode_fixture(2, "zero-wait-cap");
        let key = make_test_checkpoint_key("zero-wait-cap");
        let cache = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(DummyFactory),
            Arc::new(UnitObserver),
        )
        .with_centroid_read_window(2)
        .with_candidate_decode_limit(1);
        let view = DecodeAdmissionView {
            clusters_list: clusters.clone(),
            batches,
            docs,
            wait_for_decode_permit: false,
            use_blocking_decode: true,
            fetch_barrier: Some(Arc::new(tokio::sync::Barrier::new(2))),
        };
        let cpu = Arc::new(Semaphore::new(1));
        let ws =
            SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let empty_overlay = Arc::new(replay_cache::ReplayOverlay {
            changed: BTreeSet::new(),
            records: Records::new(),
        });
        let qvec = [0.0_f32, 0.0];
        let req = crate::CentroidQuery {
            vector: &qvec,
            top_k: 2,
            probes: 2,
            filter: None,
        };
        let cluster_refs: Vec<&Cluster> = clusters.iter().collect();
        let (hits, _, _, _) = tokio::time::timeout(
            Duration::from_secs(2),
            search_compact_pages_timed_with_truncation(
                &DummyStore,
                &cache,
                cpu.clone(),
                &ws,
                &key,
                &view,
                Encoding::Int8,
                &cluster_refs,
                &[],
                &[],
                &[],
                &[],
                req,
                Some(2),
                empty_overlay.clone(),
                None,
            ),
        )
        .await
        .expect("storage fetches must overlap concurrently despite candidate_decode_limit == 1")
        .unwrap();
        assert_eq!(hits[0].key, "doc-zero-wait-cap-0");

        // External saturation on candidate_decode still rejects immediately when cpu_wait is zero.
        let (sat_clusters, sat_batches, sat_docs) = make_decode_fixture(1, "zero-wait-sat");
        let sat_key = make_test_checkpoint_key("zero-wait-sat");
        let sat_view = DecodeAdmissionView {
            clusters_list: sat_clusters.clone(),
            batches: sat_batches,
            docs: sat_docs,
            wait_for_decode_permit: false,
            use_blocking_decode: false,
            fetch_barrier: None,
        };
        let sat_refs: Vec<&Cluster> = sat_clusters.iter().collect();
        let _occupied = cache.candidate_decode.clone().try_acquire_owned().unwrap();
        let err = search_compact_pages_timed_with_truncation(
            &DummyStore,
            &cache,
            cpu,
            &ws,
            &sat_key,
            &sat_view,
            Encoding::Int8,
            &sat_refs,
            &[],
            &[],
            &[],
            &[],
            req,
            Some(2),
            empty_overlay,
            None,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, Error::Capacity(ref msg) if msg == "CPU operations"),
            "external candidate_decode saturation must reject with CPU capacity, got {err:?}"
        );
    }

    #[tokio::test]
    async fn definitely_matches_all_skips_metadata_while_still_filtering_overlay() {
        use s3v_filter::Filter;
        use s3v_index::centroid_blocks::{ClusterFieldHint, ClusterFilterHints};
        use s3v_proto::Document;
        use std::sync::Mutex;

        struct SelectiveMetaSpyView {
            cluster: Cluster,
            batch: Arc<dyn ProtectedCandidateBatch>,
            docs: Vec<VersionedDocument>,
            seen_include_metadata: Arc<Mutex<Vec<bool>>>,
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointView for SelectiveMetaSpyView {
            fn packed(&self) -> bool {
                true
            }
            fn page_count(&self) -> usize {
                1
            }
            fn page_may_match(&self, _: usize, _: &Filter) -> bool {
                true
            }
            fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
                CanonicalPageIdentity {
                    object: std::borrow::Cow::Borrowed(&self.cluster.rerank_pages[0]),
                    watermark: self.docs.len() as u64,
                    first: &self.docs[0].document.key,
                    last: &self.docs.last().unwrap().document.key,
                    bytes: 4096,
                    summary: None,
                }
            }
            fn clusters(&self) -> Option<&[Cluster]> {
                Some(std::slice::from_ref(&self.cluster))
            }
            fn compact_encoding(&self) -> Option<Encoding> {
                Some(Encoding::Int8)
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
                Ok(self.docs.clone())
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
                workspace: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                let map: Records = self
                    .docs
                    .iter()
                    .map(|d| (d.document.key.clone(), d.clone()))
                    .collect();
                let res = workspace.retain_page_records(
                    s3v_format::checkpoint::PackedRecordsStats {
                        record_count: map.len(),
                        header_bytes: 64,
                    },
                    map.len(),
                    crate::snapshot::CompactPageKind::Canonical,
                )?;
                Ok(CompactPageRecords::new(map, res))
            }
            fn rerank_page_prefers_selective(&self, _: &ObjectRef) -> bool {
                true
            }
            async fn read_selected_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                request: SelectedRerankRequest<'_>,
                workspace: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                self.seen_include_metadata
                    .lock()
                    .unwrap()
                    .push(request.include_metadata);
                let mut map = Records::new();
                for sel in request.selected {
                    let mut doc = self
                        .docs
                        .iter()
                        .find(|d| d.document.key == sel.key && d.sequence == sel.sequence)
                        .expect("selected candidate exists")
                        .clone();
                    if !request.include_metadata {
                        doc.document.metadata.clear();
                    }
                    map.insert(doc.document.key.clone(), doc);
                }
                let res = workspace.retain_page_records(
                    s3v_format::checkpoint::PackedRecordsStats {
                        record_count: map.len(),
                        header_bytes: 64,
                    },
                    map.len(),
                    crate::snapshot::CompactPageKind::Canonical,
                )?;
                Ok(CompactPageRecords::new(map, res))
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                Ok(Arc::clone(&self.batch))
            }
        }

        let make_doc = |k: &str, x: f32, shard: i64, seq: u64| VersionedDocument {
            sequence: seq,
            document: Document {
                key: k.to_owned(),
                vector: vec![x, 0.0],
                metadata: BTreeMap::from([("shard".to_owned(), serde_json::json!(shard))]),
                text: None,
            },
        };
        let docs = vec![make_doc("cp-0", 0.2, 0, 1), make_doc("cp-1", 0.4, 1, 2)];
        let payload = compact_candidates::encode(
            Encoding::Int8,
            &[0.0, 0.0],
            2,
            docs.iter().map(|d| (0u32, d)),
        )
        .unwrap();
        let owned = compact_candidates::decode_owned(&payload, Encoding::Int8, 2).unwrap();
        let batch: Arc<dyn ProtectedCandidateBatch> = Arc::new(SizedBatch {
            member: 0,
            page: owned,
            resident_bytes: 1024,
        });
        let cluster = Cluster {
            center: vec![0.0, 0.0],
            pages: vec![ObjectRef {
                key: "cand-proven".into(),
                bytes: 256,
                sha256: String::new(),
            }],
            encoding: Some(Encoding::Int8),
            rerank_pages: vec![ObjectRef {
                key: "rerank-proven".into(),
                bytes: 4096,
                sha256: String::new(),
            }],
            filter_terms: None,
            filter_hints: Some(ClusterFilterHints {
                row_count: 2,
                fields: BTreeMap::from([(
                    "shard".into(),
                    ClusterFieldHint {
                        present_count: 2,
                        numeric_count: 2,
                        min_number: Some(serde_json::Number::from(0)),
                        max_number: Some(serde_json::Number::from(1)),
                    },
                )]),
                fields_truncated: false,
            }),
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
            rerank_range_descriptors: Vec::new(),
        };
        let key = make_test_checkpoint_key("proven-all");
        let cache = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(DummyFactory),
            Arc::new(UnitObserver),
        );
        let seen_include_metadata = Arc::new(Mutex::new(Vec::new()));
        let view = SelectiveMetaSpyView {
            cluster: cluster.clone(),
            batch,
            docs,
            seen_include_metadata: Arc::clone(&seen_include_metadata),
        };
        let cpu = Arc::new(Semaphore::new(1));
        let ws =
            SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let overlay = Arc::new(replay_cache::ReplayOverlay {
            changed: BTreeSet::new(),
            records: Records::from([
                (
                    "overlay-bad".to_owned(),
                    make_doc("overlay-bad", 0.05, -1, 10),
                ),
                ("overlay-ok".to_owned(), make_doc("overlay-ok", 0.3, 2, 11)),
            ]),
        });
        let qvec = [0.0_f32, 0.0];
        let cluster_refs = [&cluster];

        // Subcase A: `shard >= 0` is proven for all cluster rows -> `include_metadata == false`,
        // checkpoint docs pass, matching overlay passes, non-matching overlay is still filtered.
        let broad_filter = Filter::Gte {
            field: "shard".into(),
            value: serde_json::Number::from(0),
        };
        let req_broad = crate::CentroidQuery {
            vector: &qvec,
            top_k: 4,
            probes: 1,
            filter: Some(&broad_filter),
        };
        let (hits_broad, _, _, _) = crate::snapshot::with_skip_matched_records(
            true,
            search_compact_pages_timed_with_truncation(
                &DummyStore,
                &cache,
                cpu.clone(),
                &ws,
                &key,
                &view,
                Encoding::Int8,
                &cluster_refs,
                &[],
                &[],
                &[],
                &[],
                req_broad,
                Some(4),
                Arc::clone(&overlay),
                None,
            ),
        )
        .await
        .unwrap();
        assert_eq!(
            *seen_include_metadata.lock().unwrap(),
            vec![false],
            "proven all-match filter with skip_matched must suppress metadata fetches"
        );
        let broad_keys: Vec<&str> = hits_broad.iter().map(|h| h.key.as_str()).collect();
        assert_eq!(broad_keys, vec!["cp-0", "overlay-ok", "cp-1"]);

        // Subcase B: `shard >= 1` is only partial on 0..=1 -> `include_metadata == true` and `cp-0` is filtered out.
        let partial_filter = Filter::Gte {
            field: "shard".into(),
            value: serde_json::Number::from(1),
        };
        let req_partial = crate::CentroidQuery {
            vector: &qvec,
            top_k: 4,
            probes: 1,
            filter: Some(&partial_filter),
        };
        let (hits_partial, _, _, _) = crate::snapshot::with_skip_matched_records(
            true,
            search_compact_pages_timed_with_truncation(
                &DummyStore,
                &cache,
                cpu.clone(),
                &ws,
                &key,
                &view,
                Encoding::Int8,
                &cluster_refs,
                &[],
                &[],
                &[],
                &[],
                req_partial,
                Some(4),
                overlay,
                None,
            ),
        )
        .await
        .unwrap();
        assert_eq!(
            *seen_include_metadata.lock().unwrap(),
            vec![false, true],
            "partial filter must keep include_metadata = true"
        );
        let partial_keys: Vec<&str> = hits_partial.iter().map(|h| h.key.as_str()).collect();
        assert_eq!(partial_keys, vec!["overlay-ok", "cp-1"]);

        // Subcase C: 2-row posting frame whose hints only claim `row_count: 1` must fail closed,
        // keep `include_metadata = true`, and filter out any non-matching row in rerank.
        let incomplete_docs = vec![
            make_doc("inc-0", 0.2, 0, 1),
            make_doc("inc-bad", 0.1, -5, 2),
        ];
        let inc_payload = compact_candidates::encode(
            Encoding::Int8,
            &[0.0, 0.0],
            2,
            incomplete_docs.iter().map(|d| (0u32, d)),
        )
        .unwrap();
        let inc_owned = compact_candidates::decode_owned(&inc_payload, Encoding::Int8, 2).unwrap();
        let inc_cluster = Cluster {
            center: vec![0.0, 0.0],
            pages: vec![ObjectRef {
                key: "cand-incomplete".into(),
                bytes: 256,
                sha256: String::new(),
            }],
            encoding: Some(Encoding::Int8),
            rerank_pages: vec![ObjectRef {
                key: "rerank-incomplete".into(),
                bytes: 4096,
                sha256: String::new(),
            }],
            filter_terms: None,
            filter_hints: Some(ClusterFilterHints {
                row_count: 1,
                fields: BTreeMap::from([(
                    "shard".into(),
                    ClusterFieldHint {
                        present_count: 1,
                        numeric_count: 1,
                        min_number: Some(serde_json::Number::from(0)),
                        max_number: Some(serde_json::Number::from(0)),
                    },
                )]),
                fields_truncated: false,
            }),
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
            rerank_range_descriptors: Vec::new(),
        };
        let inc_meta_flags = Arc::new(Mutex::new(Vec::new()));
        let inc_view = SelectiveMetaSpyView {
            cluster: inc_cluster.clone(),
            batch: Arc::new(SizedBatch {
                member: 0,
                page: inc_owned,
                resident_bytes: 1024,
            }),
            docs: incomplete_docs,
            seen_include_metadata: Arc::clone(&inc_meta_flags),
        };
        let inc_key = make_test_checkpoint_key("incomplete-hints");
        let inc_overlay = Arc::new(replay_cache::ReplayOverlay {
            changed: BTreeSet::new(),
            records: Records::new(),
        });
        let (inc_hits, _, _, _) = crate::snapshot::with_skip_matched_records(
            true,
            search_compact_pages_timed_with_truncation(
                &DummyStore,
                &cache,
                cpu,
                &ws,
                &inc_key,
                &inc_view,
                Encoding::Int8,
                &[&inc_cluster],
                &[],
                &[],
                &[],
                &[],
                req_broad,
                Some(4),
                inc_overlay,
                None,
            ),
        )
        .await
        .unwrap();
        assert_eq!(
            *inc_meta_flags.lock().unwrap(),
            vec![true],
            "mismatched hint row_count must keep include_metadata = true"
        );
        let inc_keys: Vec<&str> = inc_hits.iter().map(|h| h.key.as_str()).collect();
        assert_eq!(inc_keys, vec!["inc-0"]);
    }

    #[test]
    fn verified_proven_cluster_page_rows_rejects_overflowing_multipage_offsets_without_underflow() {
        use s3v_filter::Filter;
        use s3v_format::{ColumnarRerankPageMeta, VectorStoragePrecision};
        use s3v_index::centroid_blocks::{ClusterFieldHint, ClusterFilterHints};

        let make_meta = |first_row: u32, rows: u32| ColumnarRerankPageMeta {
            first_cluster_row: first_row,
            row_count: rows,
            precision: VectorStoragePrecision::F16,
            sequences_offset: 0,
            vectors_offset: 0,
            metadata_offsets_offset: 0,
            metadata_blob_offset: 0,
            metadata_blob_len: 0,
            total_plaintext_bytes: 0,
        };
        let make_cluster =
            |offsets: Vec<u32>, meta: Vec<ColumnarRerankPageMeta>, hint_rows: u64| Cluster {
                center: vec![0.0, 0.0],
                pages: (0..offsets.len())
                    .map(|p| ObjectRef {
                        key: format!("cand-{p}"),
                        bytes: 64,
                        sha256: String::new(),
                    })
                    .collect(),
                encoding: Some(Encoding::Int8),
                rerank_pages: Vec::new(),
                filter_terms: None,
                filter_hints: Some(ClusterFilterHints {
                    row_count: hint_rows,
                    fields: BTreeMap::from([(
                        "shard".into(),
                        ClusterFieldHint {
                            present_count: hint_rows,
                            numeric_count: hint_rows,
                            min_number: Some(serde_json::Number::from(0)),
                            max_number: Some(serde_json::Number::from(0)),
                        },
                    )]),
                    fields_truncated: false,
                }),
                colocated_rerank: false,
                columnar_rerank_meta: meta,
                posting_row_offsets: offsets,
                rerank_range_descriptors: Vec::new(),
            };

        let filter = Filter::Gte {
            field: "shard".into(),
            value: serde_json::Number::from(0),
        };
        // Previously panicked via eager `then_some(10 - 12)` on final page when offset > rerank_total.
        let malformed = make_cluster(vec![0, 12], vec![make_meta(0, 6), make_meta(6, 4)], 10);
        assert_eq!(
            verified_proven_cluster_page_rows(&malformed, 0, &filter),
            None
        );
        assert_eq!(
            verified_proven_cluster_page_rows(&malformed, 1, &filter),
            None
        );

        // Well-formed multi-page layout matches exact per-page row spans.
        let valid = make_cluster(vec![0, 6], vec![make_meta(0, 6), make_meta(6, 4)], 10);
        assert_eq!(
            verified_proven_cluster_page_rows(&valid, 0, &filter),
            Some(6)
        );
        assert_eq!(
            verified_proven_cluster_page_rows(&valid, 1, &filter),
            Some(4)
        );
        assert_eq!(verified_proven_cluster_page_rows(&valid, 2, &filter), None);

        // Mismatched hint row_count fails closed.
        let mismatched = make_cluster(vec![0, 6], vec![make_meta(0, 6), make_meta(6, 4)], 9);
        assert_eq!(
            verified_proven_cluster_page_rows(&mismatched, 0, &filter),
            None
        );
        assert_eq!(
            verified_proven_cluster_page_rows(&mismatched, 1, &filter),
            None
        );
    }

    #[tokio::test]
    async fn f16_cached_rerank_page_scores_identically_in_compact_search() {
        use s3v_proto::Metric;

        for metric in [Metric::Euclidean, Metric::Cosine] {
            let schema = IndexSchema {
                version: 1,
                dimension: 2,
                metric,
            };
            let key = CheckpointKey::new(
                IndexId {
                    tenant: "t-f16".into(),
                    index: format!("idx-{metric:?}"),
                },
                schema,
                s3v_proto::ManifestRef {
                    format_version: 1,
                    generation: 1,
                    indexed_through: 20,
                    object: ObjectRef {
                        key: "cp-f16".into(),
                        bytes: 128,
                        sha256: String::new(),
                    },
                },
            );
            // F16-exact coordinates: 1.0, 0.5, 0.25, 0.0
            let docs = vec![
                doc("f16-far", vec![0.25, 1.0], 1),
                doc("f16-near", vec![1.0, 0.25], 2),
            ];
            let payload = compact_candidates::encode_with_metric(
                Encoding::Int8,
                metric,
                &[0.5, 0.5],
                2,
                docs.iter().map(|d| (0u32, d)),
            )
            .unwrap();
            let owned = compact_candidates::decode_owned(&payload, Encoding::Int8, 2).unwrap();
            let batch: Arc<dyn ProtectedCandidateBatch> = Arc::new(SizedBatch {
                member: 0,
                page: owned,
                resident_bytes: 1024,
            });
            let rerank_ref = ObjectRef {
                key: format!("rerank-f16-{metric:?}"),
                bytes: 512,
                sha256: String::new(),
            };
            let cluster = Cluster {
                center: vec![0.5, 0.5],
                pages: vec![ObjectRef {
                    key: format!("cand-f16-{metric:?}"),
                    bytes: 256,
                    sha256: String::new(),
                }],
                encoding: Some(Encoding::Int8),
                rerank_pages: vec![rerank_ref.clone()],
                filter_terms: None,
                filter_hints: None,
                colocated_rerank: false,
                columnar_rerank_meta: Vec::new(),
                posting_row_offsets: Vec::new(),
                rerank_range_descriptors: Vec::new(),
            };
            let mut sorted_docs = docs.clone();
            sorted_docs.sort_by(|a, b| a.document.key.cmp(&b.document.key));
            let rpage =
                crate::snapshot::CachedRerankPage::from_validated_sorted_vec(sorted_docs, metric);
            assert!(rpage.is_f16(), "F16-exact docs must pack into F16 storage");
            let charge = rerank_records_charge(&rpage);

            let mut cache = SnapshotCache::new(
                8 * 1024 * 1024,
                Arc::new(DummyFactory),
                Arc::new(UnitObserver),
            );
            cache.share_checkpoint_loads(true);
            cache.compact_rerank_pages.remember(
                CheckpointPageKey {
                    checkpoint: Arc::new(key.clone()),
                    object: rerank_ref,
                },
                rpage,
                charge,
            );
            let view = DecodeAdmissionView {
                clusters_list: vec![cluster.clone()],
                batches: BTreeMap::from([(cluster.pages[0].key.clone(), batch)]),
                docs,
                wait_for_decode_permit: false,
                use_blocking_decode: false,
                fetch_barrier: None,
            };
            let cpu = Arc::new(Semaphore::new(1));
            let ws = SharedCompactWorkspaceBudget::with_capacity(
                8 * 1024 * 1024,
                Arc::new(UnitObserver),
            )
            .unwrap();
            let empty_overlay = Arc::new(replay_cache::ReplayOverlay {
                changed: BTreeSet::new(),
                records: Records::new(),
            });
            let qvec = [1.0_f32, 0.25];
            let req = crate::CentroidQuery {
                vector: &qvec,
                top_k: 2,
                probes: 1,
                filter: None,
            };
            let cluster_refs = [&cluster];
            let (hits, _, _, _) = search_compact_pages_timed_with_truncation(
                &DummyStore,
                &cache,
                cpu,
                &ws,
                &key,
                &view,
                Encoding::Int8,
                &cluster_refs,
                &[],
                &[],
                &[],
                &[],
                req,
                Some(2),
                empty_overlay,
                None,
            )
            .await
            .unwrap();
            assert_eq!(hits[0].key, "f16-near");
            assert!(
                hits[0].distance.abs() < 1e-6,
                "exact distance for identical query must remain ~0 in F16 ({metric:?}): {}",
                hits[0].distance
            );
            assert_eq!(hits[1].key, "f16-far");
        }
    }
}

#[cfg(test)]
mod persistent_posting_filter_tests {
    use super::*;
    use crate::snapshot::{
        CandidateFrame, CanonicalPageIdentity, CentroidPageData, CompactPageRecords,
        ProtectedCandidateBatch, ProtectedCheckpointFactory, ProtectedCheckpointView,
        ProtectedView, SharedCompactWorkspaceBudget, SharedDecodedCentroidPageBudget,
        SnapshotCache, SnapshotObserver, SnapshotRead, SnapshotReadRef, TextArchiveData,
        UnitObserver, with_skip_matched_records,
    };
    use bytes::Bytes;
    use s3v_format::{
        EnvelopeRangeDescriptor, PostingFilterClusterInput, PostingFilterEncodeOptions,
        PostingFilterIndex, decode_posting_filter_index, encode_posting_filter_index,
    };
    use s3v_index::{Encoding, centroid_blocks::Cluster, compact_candidates};
    use s3v_proto::{
        Document, FORMAT_VERSION, IndexId, IndexSchema, ManifestRef, Metric, ObjectRef,
        VersionedDocument,
    };
    use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};

    #[derive(Default)]
    struct PfPeakWorkspaceObserver {
        current_reserved: AtomicI64,
        peak_reserved: AtomicI64,
        rejected: AtomicUsize,
    }

    impl PfPeakWorkspaceObserver {
        fn peak_reserved(&self) -> usize {
            usize::try_from(self.peak_reserved.load(Ordering::SeqCst)).unwrap_or(0)
        }

        fn current_reserved(&self) -> i64 {
            self.current_reserved.load(Ordering::SeqCst)
        }

        fn rejected(&self) -> usize {
            self.rejected.load(Ordering::SeqCst)
        }
    }

    impl SnapshotObserver for PfPeakWorkspaceObserver {
        fn observe_checkpoint_load(&self, _: &'static str) {}
        fn observe_centroid_page_lookup(&self, _: bool) {}
        fn observe_centroid_page_read(&self, _: usize) {}
        fn observe_compact_page_read(&self, _: &'static str) {}
        fn observe_filtered_page_lookup(&self, _: bool) {}
        fn observe_centroid_query_route(&self, _: &'static str) {}

        fn adjust_compact_workspace_reserved(&self, delta: i64) {
            let next = self.current_reserved.fetch_add(delta, Ordering::SeqCst) + delta;
            let mut peak = self.peak_reserved.load(Ordering::SeqCst);
            while next > peak {
                match self.peak_reserved.compare_exchange_weak(
                    peak,
                    next,
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                ) {
                    Ok(_) => break,
                    Err(observed) => peak = observed,
                }
            }
        }

        fn observe_compact_workspace(&self, outcome: &'static str) {
            if outcome == "rejected" {
                self.rejected.fetch_add(1, Ordering::SeqCst);
            }
        }
    }

    struct PfDummyStore;

    #[async_trait::async_trait]
    impl SnapshotRead for PfDummyStore {
        async fn get(&self, _: &ObjectRef) -> Result<Bytes> {
            unreachable!("test view serves pages directly")
        }
    }

    struct PfDummyFactory;

    #[async_trait::async_trait]
    impl ProtectedCheckpointFactory for PfDummyFactory {
        async fn original(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<(Records, Option<TextArchiveData>)> {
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

    struct PfOwnedBatch {
        member: usize,
        page: compact_candidates::OwnedPage,
    }

    impl ProtectedCandidateBatch for PfOwnedBatch {
        fn frames(&self, _single_member: usize) -> Result<Vec<(usize, CandidateFrame<'_>)>> {
            Ok(vec![(
                self.member,
                CandidateFrame::from_decoded(&self.page),
            )])
        }
    }

    struct PfRecordingView {
        clusters: Vec<Cluster>,
        batches: BTreeMap<String, Arc<dyn ProtectedCandidateBatch>>,
        rerank_pages: BTreeMap<String, Vec<VersionedDocument>>,
        candidate_reads: Arc<AtomicUsize>,
        selected_include_metadata: Arc<parking_lot::Mutex<Vec<bool>>>,
        selected_descriptors: Arc<parking_lot::Mutex<Vec<Option<EnvelopeRangeDescriptor>>>>,
    }

    #[async_trait::async_trait]
    impl ProtectedCheckpointView for PfRecordingView {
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
        fn clusters(&self) -> Option<&[Cluster]> {
            Some(&self.clusters)
        }
        fn compact_encoding(&self) -> Option<Encoding> {
            Some(Encoding::Int8)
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
            reference: &ObjectRef,
        ) -> Result<Vec<VersionedDocument>> {
            Ok(self
                .rerank_pages
                .get(&reference.key)
                .cloned()
                .unwrap_or_default())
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
            reference: &ObjectRef,
            workspace: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            let docs = self
                .rerank_pages
                .get(&reference.key)
                .cloned()
                .unwrap_or_default();
            let records: Records = docs
                .into_iter()
                .map(|doc| (doc.document.key.clone(), doc))
                .collect();
            let reservation = workspace.retain_page_records(
                s3v_format::checkpoint::PackedRecordsStats {
                    record_count: records.len(),
                    header_bytes: 64,
                },
                2,
                compact_workspace::CompactPageKind::LocalRerank,
            )?;
            Ok(CompactPageRecords::new(records, reservation))
        }
        async fn read_selected_rerank_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            reference: &ObjectRef,
            request: SelectedRerankRequest<'_>,
            workspace: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            self.selected_include_metadata
                .lock()
                .push(request.include_metadata);
            self.selected_descriptors
                .lock()
                .push(request.range_descriptor.cloned());
            let selected_keys: BTreeSet<&str> = request.selected.iter().map(|c| c.key).collect();
            let docs = self
                .rerank_pages
                .get(&reference.key)
                .cloned()
                .unwrap_or_default();
            let mut records = Records::new();
            for mut doc in docs {
                if selected_keys.contains(doc.document.key.as_str()) {
                    if !request.include_metadata {
                        doc.document.metadata.clear();
                    }
                    records.insert(doc.document.key.clone(), doc);
                }
            }
            let reservation = workspace.retain_page_records(
                s3v_format::checkpoint::PackedRecordsStats {
                    record_count: records.len(),
                    header_bytes: 64,
                },
                2,
                compact_workspace::CompactPageKind::LocalRerank,
            )?;
            Ok(CompactPageRecords::new(records, reservation))
        }
        async fn read_candidate_batch(
            &self,
            _: SnapshotReadRef<'_>,
            reference: &ObjectRef,
            _: Encoding,
        ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
            self.candidate_reads.fetch_add(1, Ordering::SeqCst);
            self.batches
                .get(&reference.key)
                .cloned()
                .ok_or_else(|| Error::Corrupt(format!("missing candidate batch {}", reference.key)))
        }
    }

    fn pf_test_key(tag: &str, dim: usize, indexed_through: u64) -> CheckpointKey {
        CheckpointKey {
            index: IndexId {
                tenant: "t-pf".into(),
                index: format!("idx-{tag}"),
            },
            schema: IndexSchema {
                version: FORMAT_VERSION,
                dimension: dim,
                metric: Metric::Euclidean,
            },
            manifest: ManifestRef {
                generation: 1,
                format_version: FORMAT_VERSION,
                object: ObjectRef {
                    key: format!("checkpoints/{tag}/manifest"),
                    bytes: 128,
                    sha256: "a".repeat(64),
                },
                indexed_through,
            },
        }
    }

    fn pf_make_doc(
        key: &str,
        seq: u64,
        vector: Vec<f32>,
        metadata: BTreeMap<String, serde_json::Value>,
    ) -> VersionedDocument {
        VersionedDocument {
            sequence: seq,
            document: Document {
                key: key.into(),
                vector,
                metadata,
                text: None,
            },
        }
    }

    fn pf_encode_index(
        docs: &[VersionedDocument],
        offsets: &[u32],
        options: PostingFilterEncodeOptions,
    ) -> Arc<PostingFilterIndex> {
        let digest = [0x42u8; 32];
        let encoded = encode_posting_filter_index(
            0,
            1000,
            digest,
            &[PostingFilterClusterInput {
                rows: docs,
                posting_row_offsets: offsets,
            }],
            options,
        )
        .expect("encode posting filter index")
        .expect("non-empty posting filter index");
        Arc::new(decode_posting_filter_index(encoded, 0, 1000, digest).expect("decode"))
    }

    fn pf_build_single_cluster_fixture(
        tag: &str,
        docs: &[VersionedDocument],
        offsets: &[u32],
        descriptors: Vec<Option<EnvelopeRangeDescriptor>>,
    ) -> (Cluster, PfRecordingView) {
        let center = vec![0.0_f64, 0.0];
        let mut pages = Vec::new();
        let mut batches: BTreeMap<String, Arc<dyn ProtectedCandidateBatch>> = BTreeMap::new();
        for (page_idx, &start) in offsets.iter().enumerate() {
            let end = offsets
                .get(page_idx + 1)
                .map_or(docs.len(), |&next| next as usize);
            let slice = &docs[start as usize..end];
            let payload = compact_candidates::encode(
                Encoding::Int8,
                &center,
                2,
                slice.iter().map(|d| (0u32, d)),
            )
            .expect("encode compact candidates");
            let owned =
                compact_candidates::decode_owned(&payload, Encoding::Int8, 2).expect("decode");
            let key = format!("cand-{tag}-p{page_idx}");
            pages.push(ObjectRef {
                key: key.clone(),
                bytes: payload.len() as u64,
                sha256: "b".repeat(64),
            });
            batches.insert(
                key,
                Arc::new(PfOwnedBatch {
                    member: 0,
                    page: owned,
                }),
            );
        }
        let rerank_ref = ObjectRef {
            key: format!("rerank-{tag}-0"),
            bytes: 1024,
            sha256: "c".repeat(64),
        };
        let cluster = Cluster {
            center,
            pages,
            encoding: Some(Encoding::Int8),
            rerank_pages: vec![rerank_ref.clone()],
            filter_terms: None,
            filter_hints: None,
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: offsets.to_vec(),
            rerank_range_descriptors: descriptors,
        };
        let view = PfRecordingView {
            clusters: vec![cluster.clone()],
            batches,
            rerank_pages: BTreeMap::from([(rerank_ref.key, docs.to_vec())]),
            candidate_reads: Arc::new(AtomicUsize::new(0)),
            selected_include_metadata: Arc::new(parking_lot::Mutex::new(Vec::new())),
            selected_descriptors: Arc::new(parking_lot::Mutex::new(Vec::new())),
        };
        (cluster, view)
    }

    #[tokio::test]
    async fn cold_persistent_posting_filter_exact_mask_suppresses_metadata_and_forwards_descriptor()
    {
        let mut docs = Vec::new();
        for idx in 0..24usize {
            let tag = if idx % 4 == 0 {
                "hit"
            } else if idx % 2 == 0 {
                "miss-a"
            } else {
                "miss-b"
            };
            let dist = if tag == "hit" {
                (idx as f32 + 1.0) * 0.1
            } else {
                // Place non-matching rows closer to the query than matching rows to prove
                // prescoring skips them before candidate selection.
                (idx as f32) * 0.001
            };
            let mut meta = BTreeMap::new();
            meta.insert("tag".into(), serde_json::json!(tag));
            meta.insert("shard".into(), serde_json::json!((idx % 3) as i64));
            docs.push(pf_make_doc(
                &format!("doc-{idx:02}"),
                (idx + 1) as u64,
                vec![dist, 0.0],
                meta,
            ));
        }

        let offsets = [0u32, 12];
        let pf_index = pf_encode_index(&docs, &offsets, PostingFilterEncodeOptions::default());
        let expected_descriptor = EnvelopeRangeDescriptor::from_verified_header(
            4096,
            1024,
            [0x11u8; 32],
            Bytes::from_static(b"S3SE-header-bytes-for-test"),
        )
        .expect("valid descriptor");
        let (cluster, view) = pf_build_single_cluster_fixture(
            "cold-exact",
            &docs,
            &offsets,
            vec![Some(expected_descriptor.clone())],
        );

        // Cold cache: budget == 0 guarantees cache_packed_pages == false and compact_rerank_pages.budget == 0.
        let cache = SnapshotCache::new(0, Arc::new(PfDummyFactory), Arc::new(UnitObserver));
        assert!(!cache.cache_packed_pages);
        assert_eq!(cache.compact_rerank_pages.budget, 0);

        let key = pf_test_key("cold-exact", 2, 100);
        let cpu = Arc::new(Semaphore::new(2));
        let ws =
            SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let overlay = Arc::new(replay_cache::ReplayOverlay {
            changed: BTreeSet::new(),
            records: Records::new(),
        });
        let filter = s3v_filter::Filter::Eq {
            field: "tag".into(),
            value: serde_json::json!("hit"),
        };
        let query_vec = [0.0_f32, 0.0];
        let req = crate::CentroidQuery {
            vector: &query_vec,
            top_k: 4,
            probes: 1,
            filter: Some(&filter),
        };
        let pf_attachments = [Some(ClusterPostingFilter {
            index: TrackedArc::untracked(pf_index),
            cluster_idx: 0,
        })];

        let (hits, _, _, _) = with_skip_matched_records(true, async {
            search_compact_pages_timed_with_truncation(
                &PfDummyStore,
                &cache,
                cpu,
                &ws,
                &key,
                &view,
                Encoding::Int8,
                &[&cluster],
                &[],
                &[],
                &[],
                &pf_attachments,
                req,
                Some(4),
                overlay,
                None,
            )
            .await
            .unwrap()
        })
        .await;

        let all_records: Records = docs
            .iter()
            .map(|d| (d.document.key.clone(), d.clone()))
            .collect();
        let expected_hits =
            crate::exact_search(&key.schema, &all_records, &query_vec, 4, Some(&filter)).unwrap();
        let got_keys: Vec<&str> = hits.iter().map(|h| h.key.as_str()).collect();
        let exp_keys: Vec<&str> = expected_hits.iter().map(|h| h.key.as_str()).collect();
        assert_eq!(got_keys, exp_keys);

        let metadata_flags = view.selected_include_metadata.lock().clone();
        assert!(!metadata_flags.is_empty());
        assert!(
            metadata_flags.iter().all(|&flag| !flag),
            "exact persistent mask must suppress metadata fetches when skip_matched_records is active"
        );
        let descriptors = view.selected_descriptors.lock().clone();
        assert_eq!(descriptors, vec![Some(expected_descriptor)]);
    }

    #[tokio::test]
    async fn partial_numeric_block_overlap_never_marks_unresolved_proven_and_verifies_metadata() {
        // 280 distinct numeric values exceed max_dict_cardinality (256), forcing NumericBlocks.
        let mut docs = Vec::with_capacity(280);
        for idx in 0..280usize {
            let (score, dist) = if idx == 0 {
                // Non-matching row inside straddling block [0..=100] with closest vector!
                (10.0_f64, 0.0001_f32)
            } else if idx < 64 {
                // Block 0 straddles `score >= 50` (min=10, max=100) => Unresolved (possible=1, proven=0).
                let v = if idx == 1 {
                    100.0
                } else {
                    50.0 + idx as f64 * 0.5
                };
                (v, 0.05 + idx as f32 * 0.01)
            } else if idx < 128 {
                // Block 1 all Proven (`score >= 200`).
                (200.0 + (idx - 64) as f64, 0.02 + (idx - 64) as f32 * 0.01)
            } else {
                // Blocks 2..4 all Rejected (`score <= -100`), placed very close to prove they are masked out.
                (-500.0 + idx as f64, 0.0002 + idx as f32 * 0.00001)
            };
            let mut meta = BTreeMap::new();
            meta.insert("score".into(), serde_json::json!(score));
            docs.push(pf_make_doc(
                &format!("num-{idx:03}"),
                (idx + 1) as u64,
                vec![dist, 0.0],
                meta,
            ));
        }

        let offsets = [0u32];
        let pf_index = pf_encode_index(
            &docs,
            &offsets,
            PostingFilterEncodeOptions {
                numeric_block_rows: 64,
                ..PostingFilterEncodeOptions::default()
            },
        );
        let filter = s3v_filter::Filter::Gte {
            field: "score".into(),
            value: serde_json::Number::from(50),
        };
        let page_mask = pf_index.evaluate_cluster_page_mask(0, 0, &filter).unwrap();
        assert_eq!(page_mask.row_proof(0), s3v_format::FilterProof::Unresolved);
        assert_eq!(page_mask.row_proof(64), s3v_format::FilterProof::Proven);
        assert_eq!(page_mask.row_proof(128), s3v_format::FilterProof::Rejected);

        // Directly verify score_compact_frame sets CLUSTER_ROW_PROVEN_BIT ONLY on proven rows.
        {
            let center = vec![0.0_f64, 0.0];
            let payload = compact_candidates::encode(
                Encoding::Int8,
                &center,
                2,
                docs.iter().map(|d| (0u32, d)),
            )
            .unwrap();
            let decoded = compact_candidates::decode_owned(&payload, Encoding::Int8, 2).unwrap();
            let query = [0.0_f32, 0.0];
            let prepared = crate::snapshot::PreparedVectorQuery::new(Metric::Euclidean, 2, &query);
            let changed = BTreeSet::new();
            let ctx = CompactScoreContext {
                metric: Metric::Euclidean,
                vector: &query,
                prevalidated_query_norm: Some(prepared.query_norm()),
                q_rot: None,
                cursor: 500,
                limit: 16,
                top_k: 4,
                overlay_eligible: 0,
                has_changed: false,
                changed: &changed,
                has_filter: true,
                ownership: None,
            };
            let words = page_mask.row_count.div_ceil(64);
            let target = SelectedClusterTarget {
                index: 0,
                member: 0,
                center: ClusterCenter::Shared(Arc::from(center)),
                c_rot: None,
                q_rel_norm_sq: 0.0,
                local: true,
                page_count: 1,
                page_row_offset: Some(0),
                eligible_mask: Some(0..words),
                eligible_mask_rows: page_mask.row_count,
                eligible_mask_ones: page_mask.possible_count(),
                eligible_mask_all_proven: false,
                proven_mask: Some(0..words),
                proven_all_match_rows: None,
                expected_persistent_rows: Some(page_mask.row_count),
            };
            let mut cluster_scratch =
                s3v_index::compact_candidates::ClusterScoringScratch::default();
            let ws = SharedCompactWorkspaceBudget::with_capacity(
                8 * 1024 * 1024,
                Arc::new(UnitObserver),
            )
            .unwrap();
            let mut candidates = ws.candidates(16).unwrap();
            let mut cutoff = f64::INFINITY;
            let mut truncated = false;
            let mut masked_skipped = 0usize;
            let mut scorer = cluster_scratch
                .prepare(
                    Encoding::Int8,
                    2,
                    target.center.as_deref(),
                    ctx.metric,
                    ctx.vector,
                    ctx.prevalidated_query_norm,
                    ctx.q_rot,
                    None,
                    Some(target.q_rel_norm_sq),
                    None,
                )
                .unwrap();
            score_compact_frame(
                &ctx,
                &target,
                &CandidateFrame::from_decoded(&decoded),
                &mut scorer,
                &mut cutoff,
                &mut candidates,
                &mut truncated,
                &mut masked_skipped,
                &page_mask.possible,
                &page_mask.proven,
                false,
            )
            .unwrap();
            let emitted = candidates.into_parts().0.into_vec();
            let row0 = emitted
                .iter()
                .find(|c| c.key.as_str() == "num-000")
                .expect("unresolved row 0 admitted for rerank");
            assert!(
                !row0.proven_filter_match(),
                "unresolved row MUST NOT have CLUSTER_ROW_PROVEN_BIT set"
            );
            let row64 = emitted
                .iter()
                .find(|c| c.key.as_str() == "num-064")
                .expect("proven row 64 admitted");
            assert!(
                row64.proven_filter_match(),
                "proven row MUST have CLUSTER_ROW_PROVEN_BIT set"
            );
            assert!(
                emitted
                    .iter()
                    .all(|c| !c.key.as_str().starts_with("num-128")),
                "rejected block rows must never enter candidate heap"
            );
        }

        // End-to-end cold search: rerank MUST fetch metadata and reject num-000 (score=10).
        let (cluster, view) =
            pf_build_single_cluster_fixture("partial-num", &docs, &offsets, Vec::new());
        let cache = SnapshotCache::new(0, Arc::new(PfDummyFactory), Arc::new(UnitObserver));
        let key = pf_test_key("partial-num", 2, 500);
        let cpu = Arc::new(Semaphore::new(2));
        let ws =
            SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let overlay = Arc::new(replay_cache::ReplayOverlay {
            changed: BTreeSet::new(),
            records: Records::new(),
        });
        let query_vec = [0.0_f32, 0.0];
        let req = crate::CentroidQuery {
            vector: &query_vec,
            top_k: 5,
            probes: 1,
            filter: Some(&filter),
        };
        let pf_attachments = [Some(ClusterPostingFilter {
            index: TrackedArc::untracked(pf_index),
            cluster_idx: 0,
        })];

        let (hits, _, _, _) = with_skip_matched_records(true, async {
            search_compact_pages_timed_with_truncation(
                &PfDummyStore,
                &cache,
                cpu,
                &ws,
                &key,
                &view,
                Encoding::Int8,
                &[&cluster],
                &[],
                &[],
                &[],
                &pf_attachments,
                req,
                Some(16),
                overlay,
                None,
            )
            .await
            .unwrap()
        })
        .await;

        assert!(
            hits.iter().all(|h| h.key != "num-000"),
            "non-matching unresolved candidate must be rejected at rerank"
        );
        let all_records: Records = docs
            .iter()
            .map(|d| (d.document.key.clone(), d.clone()))
            .collect();
        let expected =
            crate::exact_search(&key.schema, &all_records, &query_vec, 5, Some(&filter)).unwrap();
        assert_eq!(
            hits.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
            expected.iter().map(|h| h.key.as_str()).collect::<Vec<_>>()
        );
        let metadata_flags = view.selected_include_metadata.lock().clone();
        assert!(
            metadata_flags.iter().any(|&flag| flag),
            "unresolved candidates must require include_metadata=true at rerank"
        );
    }

    #[tokio::test]
    async fn broad_filter_all_proven_without_filter_hints_suppresses_metadata_reads() {
        let mut docs = Vec::new();
        for idx in 0..16usize {
            let mut meta = BTreeMap::new();
            meta.insert("shard".into(), serde_json::json!((idx % 4) as i64));
            docs.push(pf_make_doc(
                &format!("broad-{idx:02}"),
                (idx + 1) as u64,
                vec![(idx as f32 + 1.0) * 0.1, 0.0],
                meta,
            ));
        }
        let offsets = [0u32];
        let pf_index = pf_encode_index(&docs, &offsets, PostingFilterEncodeOptions::default());
        let (cluster, view) =
            pf_build_single_cluster_fixture("broad-proven", &docs, &offsets, Vec::new());
        assert!(cluster.filter_hints.is_none());

        let cache = SnapshotCache::new(0, Arc::new(PfDummyFactory), Arc::new(UnitObserver));
        let key = pf_test_key("broad-proven", 2, 100);
        let cpu = Arc::new(Semaphore::new(2));
        let ws =
            SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let overlay = Arc::new(replay_cache::ReplayOverlay {
            changed: BTreeSet::new(),
            records: Records::new(),
        });
        let filter = s3v_filter::Filter::Gte {
            field: "shard".into(),
            value: serde_json::Number::from(0),
        };
        let query_vec = [0.0_f32, 0.0];
        let req = crate::CentroidQuery {
            vector: &query_vec,
            top_k: 4,
            probes: 1,
            filter: Some(&filter),
        };
        let pf_attachments = [Some(ClusterPostingFilter {
            index: TrackedArc::untracked(pf_index),
            cluster_idx: 0,
        })];

        let (hits, _, _, _) = with_skip_matched_records(true, async {
            search_compact_pages_timed_with_truncation(
                &PfDummyStore,
                &cache,
                cpu,
                &ws,
                &key,
                &view,
                Encoding::Int8,
                &[&cluster],
                &[],
                &[],
                &[],
                &pf_attachments,
                req,
                Some(4),
                overlay,
                None,
            )
            .await
            .unwrap()
        })
        .await;

        assert_eq!(
            hits.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
            vec!["broad-00", "broad-01", "broad-02", "broad-03"]
        );
        let metadata_flags = view.selected_include_metadata.lock().clone();
        assert!(!metadata_flags.is_empty());
        assert!(
            metadata_flags.iter().all(|&flag| !flag),
            "all-proven persistent index must suppress metadata fetches even with filter_hints == None"
        );
    }

    #[tokio::test]
    async fn wal_overlay_deletes_upserts_and_all_rejected_base_skips_posting_fetches() {
        let mut docs = Vec::new();
        for idx in 0..8usize {
            let tag = if idx < 4 { "keep" } else { "drop" };
            let mut meta = BTreeMap::new();
            meta.insert("tag".into(), serde_json::json!(tag));
            docs.push(pf_make_doc(
                &format!("ov-{idx:02}"),
                (idx + 1) as u64,
                vec![(idx as f32 + 1.0) * 0.1, 0.0],
                meta,
            ));
        }
        let offsets = [0u32];
        let pf_index = pf_encode_index(&docs, &offsets, PostingFilterEncodeOptions::default());
        let (cluster, view) =
            pf_build_single_cluster_fixture("overlay-exact", &docs, &offsets, Vec::new());

        let cache = SnapshotCache::new(0, Arc::new(PfDummyFactory), Arc::new(UnitObserver));
        let key = pf_test_key("overlay-exact", 2, 100);
        let cpu = Arc::new(Semaphore::new(2));
        let ws =
            SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let pf_attachments = [Some(ClusterPostingFilter {
            index: TrackedArc::untracked(pf_index),
            cluster_idx: 0,
        })];

        // Case 1: delete matching row ov-00, demote matching ov-01 -> "drop", promote non-matching ov-05 -> "keep".
        let mut changed = BTreeSet::new();
        changed.insert("ov-00".to_owned());
        changed.insert("ov-01".to_owned());
        changed.insert("ov-05".to_owned());
        let mut records = Records::new();
        records.insert(
            "ov-01".into(),
            pf_make_doc(
                "ov-01",
                201,
                vec![0.02, 0.0],
                BTreeMap::from([("tag".into(), serde_json::json!("drop"))]),
            ),
        );
        records.insert(
            "ov-05".into(),
            pf_make_doc(
                "ov-05",
                202,
                vec![0.01, 0.0],
                BTreeMap::from([("tag".into(), serde_json::json!("keep"))]),
            ),
        );
        let overlay = Arc::new(replay_cache::ReplayOverlay { changed, records });
        let filter_keep = s3v_filter::Filter::Eq {
            field: "tag".into(),
            value: serde_json::json!("keep"),
        };
        let query_vec = [0.0_f32, 0.0];
        let (hits, _, _, _) = search_compact_pages_timed_with_truncation(
            &PfDummyStore,
            &cache,
            Arc::clone(&cpu),
            &ws,
            &key,
            &view,
            Encoding::Int8,
            &[&cluster],
            &[],
            &[],
            &[],
            &pf_attachments,
            crate::CentroidQuery {
                vector: &query_vec,
                top_k: 4,
                probes: 1,
                filter: Some(&filter_keep),
            },
            Some(8),
            overlay,
            None,
        )
        .await
        .unwrap();
        assert_eq!(
            hits.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
            vec!["ov-05", "ov-02", "ov-03"]
        );

        // Case 2: filter matches 0 base rows ("wal-only") + 1 matching overlay record.
        // Base posting page MUST NOT be fetched at all!
        view.candidate_reads.store(0, Ordering::SeqCst);
        let overlay_only = Arc::new(replay_cache::ReplayOverlay {
            changed: BTreeSet::from(["wal-new".to_owned()]),
            records: BTreeMap::from([(
                "wal-new".into(),
                pf_make_doc(
                    "wal-new",
                    300,
                    vec![0.05, 0.0],
                    BTreeMap::from([("tag".into(), serde_json::json!("wal-only"))]),
                ),
            )]),
        });
        let filter_wal_only = s3v_filter::Filter::Eq {
            field: "tag".into(),
            value: serde_json::json!("wal-only"),
        };
        let (hits_wal, _, _, _) = search_compact_pages_timed_with_truncation(
            &PfDummyStore,
            &cache,
            cpu,
            &ws,
            &key,
            &view,
            Encoding::Int8,
            &[&cluster],
            &[],
            &[],
            &[],
            &pf_attachments,
            crate::CentroidQuery {
                vector: &query_vec,
                top_k: 4,
                probes: 1,
                filter: Some(&filter_wal_only),
            },
            Some(8),
            overlay_only,
            None,
        )
        .await
        .unwrap();
        assert_eq!(
            hits_wal.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
            vec!["wal-new"]
        );
        assert_eq!(
            view.candidate_reads.load(Ordering::SeqCst),
            0,
            "all-rejected base posting page must be skipped without fetching"
        );
    }

    #[tokio::test]
    async fn corrupt_or_misaligned_posting_filter_index_fails_closed() {
        let mut docs = Vec::new();
        for idx in 0..10usize {
            let mut meta = BTreeMap::new();
            meta.insert("tag".into(), serde_json::json!("ok"));
            docs.push(pf_make_doc(
                &format!("corrupt-{idx:02}"),
                (idx + 1) as u64,
                vec![(idx as f32 + 1.0) * 0.1, 0.0],
                meta,
            ));
        }
        let offsets = [0u32];
        let (cluster, view) =
            pf_build_single_cluster_fixture("corrupt-pf", &docs, &offsets, Vec::new());

        let cache = SnapshotCache::new(0, Arc::new(PfDummyFactory), Arc::new(UnitObserver));
        let key = pf_test_key("corrupt-pf", 2, 100);
        let cpu = Arc::new(Semaphore::new(2));
        let ws =
            SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let overlay = Arc::new(replay_cache::ReplayOverlay {
            changed: BTreeSet::new(),
            records: Records::new(),
        });
        let filter = s3v_filter::Filter::Eq {
            field: "tag".into(),
            value: serde_json::json!("ok"),
        };
        let query_vec = [0.0_f32, 0.0];
        let req = crate::CentroidQuery {
            vector: &query_vec,
            top_k: 4,
            probes: 1,
            filter: Some(&filter),
        };

        // Case A: row count mismatch (index built for 6 rows, actual posting page has 10 rows).
        let short_index =
            pf_encode_index(&docs[..6], &[0u32], PostingFilterEncodeOptions::default());
        let err_rows = search_compact_pages_timed_with_truncation(
            &PfDummyStore,
            &cache,
            Arc::clone(&cpu),
            &ws,
            &key,
            &view,
            Encoding::Int8,
            &[&cluster],
            &[],
            &[],
            &[],
            &[Some(ClusterPostingFilter {
                index: TrackedArc::untracked(Arc::clone(&short_index)),
                cluster_idx: 0,
            })],
            req,
            Some(4),
            Arc::clone(&overlay),
            None,
        )
        .await;
        assert!(
            matches!(err_rows, Err(Error::Corrupt(_))),
            "row count mismatch must fail closed with Error::Corrupt, got {err_rows:?}"
        );

        // Case B: page count mismatch (index has 2 pages, cluster has 1 page).
        let two_page_index =
            pf_encode_index(&docs, &[0u32, 5], PostingFilterEncodeOptions::default());
        let err_pages = search_compact_pages_timed_with_truncation(
            &PfDummyStore,
            &cache,
            Arc::clone(&cpu),
            &ws,
            &key,
            &view,
            Encoding::Int8,
            &[&cluster],
            &[],
            &[],
            &[],
            &[Some(ClusterPostingFilter {
                index: TrackedArc::untracked(two_page_index),
                cluster_idx: 0,
            })],
            req,
            Some(4),
            Arc::clone(&overlay),
            None,
        )
        .await;
        assert!(
            matches!(err_pages, Err(Error::Corrupt(_))),
            "page count mismatch must fail closed with Error::Corrupt, got {err_pages:?}"
        );

        // Case C: out-of-bounds cluster_idx.
        let err_bounds = search_compact_pages_timed_with_truncation(
            &PfDummyStore,
            &cache,
            cpu,
            &ws,
            &key,
            &view,
            Encoding::Int8,
            &[&cluster],
            &[],
            &[],
            &[],
            &[Some(ClusterPostingFilter {
                index: TrackedArc::untracked(short_index),
                cluster_idx: 7,
            })],
            req,
            Some(4),
            overlay,
            None,
        )
        .await;
        assert!(
            matches!(err_bounds, Err(Error::Corrupt(_))),
            "out-of-bounds cluster_idx must fail closed with Error::Corrupt, got {err_bounds:?}"
        );
    }

    #[tokio::test]
    async fn persistent_page_masks_enforce_compact_workspace_budget() {
        let rejected_pages = 16usize;
        let retained_pages = 64usize;
        let total_pages = rejected_pages + retained_pages;
        let rows_per_page = 256usize;
        let total_rows = total_pages * rows_per_page;

        let mut docs = Vec::with_capacity(total_rows);
        let mut offsets = Vec::with_capacity(total_pages);
        for page_idx in 0..total_pages {
            offsets.push((page_idx * rows_per_page) as u32);
            for local_row in 0..rows_per_page {
                let global_idx = page_idx * rows_per_page + local_row;
                let is_hit = page_idx >= rejected_pages && local_row % 64 == 0;
                let tag = if is_hit { "hit" } else { "miss" };
                let dist = if is_hit {
                    1.0 + (global_idx as f32) * 0.001
                } else {
                    0.01 + (global_idx as f32) * 0.00001
                };
                let mut meta = BTreeMap::new();
                meta.insert("tag".into(), serde_json::json!(tag));
                docs.push(pf_make_doc(
                    &format!("budget-{global_idx:05}"),
                    (global_idx + 1) as u64,
                    vec![dist, 0.0],
                    meta,
                ));
            }
        }

        let pf_index = pf_encode_index(&docs, &offsets, PostingFilterEncodeOptions::default());
        let (cluster, view) =
            pf_build_single_cluster_fixture("mask-budget", &docs, &offsets, Vec::new());

        let cache = SnapshotCache::new(0, Arc::new(PfDummyFactory), Arc::new(UnitObserver));
        let key = pf_test_key("mask-budget", 2, (total_rows + 100) as u64);
        let cpu = Arc::new(Semaphore::new(2));
        let overlay = Arc::new(replay_cache::ReplayOverlay {
            changed: BTreeSet::new(),
            records: Records::new(),
        });
        let filter = s3v_filter::Filter::Eq {
            field: "tag".into(),
            value: serde_json::json!("hit"),
        };
        let query_vec = [0.0_f32, 0.0];
        let limit = 4usize;
        let pf_attachments = [Some(ClusterPostingFilter {
            index: TrackedArc::untracked(pf_index),
            cluster_idx: 0,
        })];

        let candidate_bytes = compact_workspace::candidate_charge(limit).unwrap();
        let selected_bytes =
            compact_workspace::selected_record_charge_with_payload(limit, 2, false, false).unwrap();
        let rerank_page_bytes = compact_workspace::page_charge(
            s3v_format::checkpoint::PackedRecordsStats {
                record_count: limit,
                header_bytes: 64,
            },
            2,
            compact_workspace::CompactPageKind::LocalRerank,
        )
        .unwrap();
        let normal_peak = candidate_bytes + selected_bytes + rerank_page_bytes;
        let per_page_mask_bytes = persistent_page_mask_charge(rows_per_page).unwrap();
        let retained_masks_bytes = retained_pages * per_page_mask_bytes;
        let total_all_pages_bytes = total_pages * per_page_mask_bytes;

        // Deliberately tight budget: fits normal overhead plus a small fraction of masks,
        // but cannot fit all retained persistent page masks simultaneously.
        let tight_budget = normal_peak + per_page_mask_bytes * 8;
        assert!(
            tight_budget < candidate_bytes + retained_masks_bytes,
            "tight budget ({tight_budget}) must be smaller than candidate + retained masks ({})",
            candidate_bytes + retained_masks_bytes
        );

        // Verify the tight budget comfortably accommodates normal execution without persistent masks.
        let baseline_observer = Arc::new(PfPeakWorkspaceObserver::default());
        let baseline_ws =
            SharedCompactWorkspaceBudget::with_capacity(tight_budget, baseline_observer.clone())
                .unwrap();
        let unfiltered_req = crate::CentroidQuery {
            vector: &query_vec,
            top_k: limit,
            probes: 1,
            filter: None,
        };
        let (baseline_hits, _, _, _) = with_skip_matched_records(true, async {
            search_compact_pages_timed_with_truncation(
                &PfDummyStore,
                &cache,
                Arc::clone(&cpu),
                &baseline_ws,
                &key,
                &view,
                Encoding::Int8,
                &[&cluster],
                &[],
                &[],
                &[],
                &[],
                unfiltered_req,
                Some(limit),
                Arc::clone(&overlay),
                None,
            )
            .await
            .unwrap()
        })
        .await;
        assert_eq!(baseline_hits.len(), limit);
        assert_eq!(baseline_ws.reserved_bytes(), 0);
        assert_eq!(baseline_observer.current_reserved(), 0);

        // 1. With persistent masks under the tight budget, admission must fail cleanly with Error::Capacity.
        view.candidate_reads.store(0, Ordering::SeqCst);
        let tight_observer = Arc::new(PfPeakWorkspaceObserver::default());
        let tight_ws =
            SharedCompactWorkspaceBudget::with_capacity(tight_budget, tight_observer.clone())
                .unwrap();
        let filtered_req = crate::CentroidQuery {
            vector: &query_vec,
            top_k: limit,
            probes: 1,
            filter: Some(&filter),
        };
        let err = with_skip_matched_records(true, async {
            search_compact_pages_timed_with_truncation(
                &PfDummyStore,
                &cache,
                Arc::clone(&cpu),
                &tight_ws,
                &key,
                &view,
                Encoding::Int8,
                &[&cluster],
                &[],
                &[],
                &[],
                &pf_attachments,
                filtered_req,
                Some(limit),
                Arc::clone(&overlay),
                None,
            )
            .await
        })
        .await;
        assert!(
            matches!(err, Err(Error::Capacity(_))),
            "insufficient workspace budget for persistent page masks must fail with Error::Capacity, got {err:?}"
        );
        assert_eq!(
            view.candidate_reads.load(Ordering::SeqCst),
            0,
            "capacity failure during mask admission must happen before fetching candidate pages"
        );
        assert!(
            tight_observer.rejected() >= 1,
            "workspace observer must record rejected admission"
        );
        assert!(
            tight_observer.peak_reserved() <= tight_budget,
            "peak reserved {} exceeded tight budget {}",
            tight_observer.peak_reserved(),
            tight_budget
        );
        assert_eq!(tight_ws.reserved_bytes(), 0);
        assert_eq!(tight_observer.current_reserved(), 0);

        // 2. With sufficient budget for retained masks (strictly smaller than charging all-rejected
        //    pages cumulatively), the query succeeds, stays within budget, returns exact results,
        //    and releases all workspace permits on completion.
        let sufficient_budget = (candidate_bytes + retained_masks_bytes).max(normal_peak);
        assert!(
            sufficient_budget < candidate_bytes + total_all_pages_bytes,
            "sufficient budget ({sufficient_budget}) should prove rejected pages release reservations immediately (< {})",
            candidate_bytes + total_all_pages_bytes
        );
        view.candidate_reads.store(0, Ordering::SeqCst);
        let sufficient_observer = Arc::new(PfPeakWorkspaceObserver::default());
        let sufficient_ws = SharedCompactWorkspaceBudget::with_capacity(
            sufficient_budget,
            sufficient_observer.clone(),
        )
        .unwrap();
        let (hits, _, _, _) = with_skip_matched_records(true, async {
            search_compact_pages_timed_with_truncation(
                &PfDummyStore,
                &cache,
                cpu,
                &sufficient_ws,
                &key,
                &view,
                Encoding::Int8,
                &[&cluster],
                &[],
                &[],
                &[],
                &pf_attachments,
                filtered_req,
                Some(limit),
                overlay,
                None,
            )
            .await
            .unwrap()
        })
        .await;

        let all_records: Records = docs
            .iter()
            .map(|d| (d.document.key.clone(), d.clone()))
            .collect();
        let expected_hits =
            crate::exact_search(&key.schema, &all_records, &query_vec, limit, Some(&filter))
                .unwrap();
        assert_eq!(
            hits.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
            expected_hits
                .iter()
                .map(|h| h.key.as_str())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            view.candidate_reads.load(Ordering::SeqCst),
            retained_pages,
            "all-rejected pages must be skipped while retained pages are fetched"
        );
        assert_eq!(sufficient_observer.rejected(), 0);
        assert!(
            sufficient_observer.peak_reserved() >= candidate_bytes + retained_masks_bytes,
            "peak reserved {} must reflect retained persistent page masks (>= {})",
            sufficient_observer.peak_reserved(),
            candidate_bytes + retained_masks_bytes
        );
        assert!(
            sufficient_observer.peak_reserved() <= sufficient_budget,
            "peak reserved {} exceeded configured budget {}",
            sufficient_observer.peak_reserved(),
            sufficient_budget
        );
        assert_eq!(sufficient_ws.reserved_bytes(), 0);
        assert_eq!(sufficient_observer.current_reserved(), 0);
    }
}

#[cfg(test)]
mod deferred_materialization_tests {
    use super::*;
    use crate::SearchHit;
    use crate::snapshot::{
        CandidateFrame, CanonicalPageIdentity, CompactPageRecords, ProtectedCandidateBatch,
        ProtectedCheckpointFactory, SharedDecodedCentroidPageBudget, UnitObserver,
        WinnerMetadataRequest, with_skip_matched_records,
    };
    use s3v_filter::Filter;
    use s3v_format::{
        ColumnarRerankPageMeta, ColumnarRowMetadata, PostingFilterClusterInput,
        PostingFilterEncodeOptions, PostingFilterIndex, VectorStoragePrecision,
        decode_posting_filter_index, encode_posting_filter_index,
    };
    use s3v_index::{Encoding, centroid_blocks::Cluster, compact_candidates};
    use s3v_proto::{Document, FORMAT_VERSION, ManifestRef, Metric, ObjectRef, VersionedDocument};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct DeferredDummyStore;

    #[async_trait::async_trait]
    impl SnapshotRead for DeferredDummyStore {
        async fn get(&self, _: &ObjectRef) -> Result<bytes::Bytes> {
            Err(Error::Dependency("unexpected raw store GET".into()))
        }
    }

    struct DeferredDummyFactory;

    #[async_trait::async_trait]
    impl ProtectedCheckpointFactory for DeferredDummyFactory {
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
        ) -> Result<crate::snapshot::ProtectedView> {
            unreachable!()
        }
    }

    struct DeferredBatch {
        page: compact_candidates::OwnedPage,
    }

    impl ProtectedCandidateBatch for DeferredBatch {
        fn frames(&self, member: usize) -> Result<Vec<(usize, CandidateFrame<'_>)>> {
            Ok(vec![(member, CandidateFrame::from_decoded(&self.page))])
        }

        fn resident_bytes_estimate(&self) -> usize {
            1024
        }
    }

    #[derive(Clone)]
    struct RecordedMixedStageA {
        keys: Vec<String>,
        per_row_metadata: Option<Vec<bool>>,
        include_metadata: bool,
    }

    type RecordedStageBRows = (String, Vec<(String, u64, u32)>);

    struct DeferredColumnarSpyView {
        cluster: Cluster,
        batch: Arc<dyn ProtectedCandidateBatch>,
        docs: Vec<VersionedDocument>,
        stage_a_requests: Mutex<Vec<RecordedMixedStageA>>,
        stage_b_requests: Mutex<Vec<RecordedStageBRows>>,
        full_reads: AtomicUsize,
        fail_stage_a: AtomicBool,
        stage_a_gate: Mutex<
            Option<(
                tokio::sync::oneshot::Sender<()>,
                tokio::sync::oneshot::Receiver<()>,
            )>,
        >,
        verified_row_overrides: Mutex<BTreeMap<String, u32>>,
    }

    #[async_trait::async_trait]
    impl ProtectedCheckpointView for DeferredColumnarSpyView {
        fn packed(&self) -> bool {
            true
        }
        fn page_count(&self) -> usize {
            1
        }
        fn page_may_match(&self, _: usize, _: &Filter) -> bool {
            true
        }
        fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
            CanonicalPageIdentity {
                object: std::borrow::Cow::Borrowed(&self.cluster.rerank_pages[0]),
                watermark: self.docs.len() as u64,
                first: &self.docs[0].document.key,
                last: &self.docs.last().unwrap().document.key,
                bytes: self.cluster.rerank_pages[0].bytes,
                summary: None,
            }
        }
        fn clusters(&self) -> Option<&[Cluster]> {
            Some(std::slice::from_ref(&self.cluster))
        }
        fn compact_encoding(&self) -> Option<Encoding> {
            Some(Encoding::Int8)
        }
        fn rerank_page_prefers_selective(&self, _: &ObjectRef) -> bool {
            true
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
            self.full_reads.fetch_add(1, Ordering::SeqCst);
            Ok(self.docs.clone())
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
        async fn read_selected_rerank_page_with_workspace(
            &self,
            store: SnapshotReadRef<'_>,
            reference: &ObjectRef,
            request: SelectedRerankRequest<'_>,
            workspace: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            self.read_selected_rerank_page_mixed_with_workspace(
                store, reference, request, workspace,
            )
            .await
        }
        async fn read_selected_rerank_page_mixed_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            request: SelectedRerankRequest<'_>,
            workspace: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            let gate = self.stage_a_gate.lock().unwrap().take();
            if let Some((started, resume)) = gate {
                let _ = started.send(());
                let _ = resume.await;
            }
            if self.fail_stage_a.load(Ordering::SeqCst) {
                return Err(Error::Dependency("injected selective read failure".into()));
            }
            self.stage_a_requests
                .lock()
                .unwrap()
                .push(RecordedMixedStageA {
                    keys: request.selected.iter().map(|s| s.key.to_owned()).collect(),
                    per_row_metadata: request.per_row_metadata.map(<[bool]>::to_vec),
                    include_metadata: request.include_metadata,
                });
            let dim = self.docs[0].document.vector.len();
            let mut map = Records::new();
            let mut verified_rows = BTreeMap::new();
            let overrides = self.verified_row_overrides.lock().unwrap().clone();
            for (idx, sel) in request.selected.iter().enumerate() {
                let (pos, doc_ref) = self
                    .docs
                    .iter()
                    .enumerate()
                    .find(|(_, d)| d.document.key == sel.key && d.sequence == sel.sequence)
                    .expect("selected candidate exists");
                let mut doc = doc_ref.clone();
                let need_meta = request
                    .per_row_metadata
                    .map_or(request.include_metadata, |flags| flags[idx]);
                if !need_meta {
                    doc.document.metadata.clear();
                    doc.document.text = None;
                }
                if let Some(meta) = request.columnar_meta {
                    let row_in_page = overrides
                        .get(&doc.document.key)
                        .copied()
                        .unwrap_or_else(|| meta.first_cluster_row + pos as u32);
                    verified_rows.insert(doc.document.key.clone(), row_in_page);
                }
                map.insert(doc.document.key.clone(), doc);
            }
            let res = workspace.retain_page_records(
                s3v_format::checkpoint::PackedRecordsStats {
                    record_count: map.len(),
                    header_bytes: 64,
                },
                dim,
                compact_workspace::CompactPageKind::LocalRerank,
            )?;
            Ok(CompactPageRecords::new(map, res).with_verified_rows(verified_rows))
        }
        async fn read_winner_metadata_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            request: WinnerMetadataRequest<'_>,
            _: &SharedCompactWorkspaceBudget,
        ) -> Result<Vec<ColumnarRowMetadata>> {
            let rows: Vec<(String, u64, u32)> = request
                .rows
                .iter()
                .map(|r| (r.key.to_owned(), r.expected_sequence, r.row_in_page))
                .collect();
            self.stage_b_requests
                .lock()
                .unwrap()
                .push((request.reference.key.clone(), rows));
            let mut out = Vec::with_capacity(request.rows.len());
            for row in request.rows {
                let doc = self
                    .docs
                    .iter()
                    .find(|d| d.document.key == row.key && d.sequence == row.expected_sequence)
                    .expect("winner doc exists");
                out.push(ColumnarRowMetadata {
                    text: doc.document.text.clone(),
                    metadata: doc.document.metadata.clone(),
                });
            }
            Ok(out)
        }
        async fn read_candidate_batch(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: Encoding,
        ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
            Ok(Arc::clone(&self.batch))
        }
    }

    fn make_mixed_fixture(
        dim: usize,
        encoded_rerank_bytes: u64,
        meta_blob_len: u64,
    ) -> (
        CheckpointKey,
        Cluster,
        Vec<VersionedDocument>,
        Arc<PostingFilterIndex>,
        Arc<DeferredColumnarSpyView>,
    ) {
        // 4 docs on one page:
        // - d0 (proven match, closest): x=0.1
        // - d1 (unresolved match, 2nd closest): x=0.2
        // - d2 (proven match, 3rd closest - loses top_k=2): x=0.4
        // - d3 (unresolved non-match): x=0.05 (filtered out in Stage A!)
        let make_doc = |k: &str, x: f32, tag: &str, tier: &str, seq: u64| {
            let mut vector = vec![0.0_f32; dim];
            vector[0] = x;
            VersionedDocument {
                sequence: seq,
                document: Document {
                    key: k.to_owned(),
                    vector,
                    metadata: BTreeMap::from([
                        ("tag".into(), serde_json::json!(tag)),
                        ("tier".into(), serde_json::json!(tier)),
                    ]),
                    text: Some(format!("body-{k}")),
                },
            }
        };
        let docs = vec![
            make_doc("d0", 0.1, "keep", "gold", 1),
            make_doc("d1", 0.2, "keep", "silver", 2),
            make_doc("d2", 0.4, "keep", "gold", 3),
            make_doc("d3", 0.05, "drop", "silver", 4),
        ];
        let center = vec![0.0_f64; dim];
        let payload = compact_candidates::encode(
            Encoding::Int8,
            &center,
            dim,
            docs.iter().map(|d| (0u32, d)),
        )
        .unwrap();
        let owned = compact_candidates::decode_owned(&payload, Encoding::Int8, dim).unwrap();
        let row_count = docs.len() as u32;
        let meta = ColumnarRerankPageMeta {
            row_count,
            first_cluster_row: 0,
            precision: VectorStoragePrecision::F32,
            sequences_offset: 64,
            vectors_offset: 64 + u64::from(row_count) * 8,
            metadata_offsets_offset: 64 + u64::from(row_count) * (8 + (dim as u64) * 4),
            metadata_blob_offset: 64
                + u64::from(row_count) * (8 + (dim as u64) * 4)
                + (u64::from(row_count) + 1) * 4,
            metadata_blob_len: meta_blob_len,
            total_plaintext_bytes: 64
                + u64::from(row_count) * (8 + (dim as u64) * 4)
                + (u64::from(row_count) + 1) * 4
                + meta_blob_len,
        };
        let cluster = Cluster {
            center,
            pages: vec![ObjectRef {
                key: "cand-mixed".into(),
                sha256: "1".repeat(64),
                bytes: 512,
            }],
            encoding: Some(Encoding::Int8),
            rerank_pages: vec![ObjectRef {
                key: "rerank-mixed".into(),
                sha256: "2".repeat(64),
                bytes: encoded_rerank_bytes,
            }],
            filter_terms: None,
            filter_hints: None,
            colocated_rerank: false,
            columnar_rerank_meta: vec![meta],
            posting_row_offsets: vec![0],
            rerank_range_descriptors: Vec::new(),
        };
        let id = IndexId {
            tenant: "t-def".into(),
            index: "i-def".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: dim,
            metric: Metric::Euclidean,
        };
        let key = CheckpointKey::new(
            id.clone(),
            schema.clone(),
            ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 10,
                object: ObjectRef {
                    key: "manifest-def".into(),
                    sha256: "3".repeat(64),
                    bytes: 128,
                },
            },
        );
        // Posting filter proves `tier == "gold"` on d0 and d2, leaves d1/d3 unresolved.
        let pf_docs = vec![
            VersionedDocument {
                sequence: 1,
                document: Document {
                    key: "d0".into(),
                    vector: docs[0].document.vector.clone(),
                    metadata: BTreeMap::from([("tier".into(), serde_json::json!("gold"))]),
                    text: None,
                },
            },
            VersionedDocument {
                sequence: 2,
                document: Document {
                    key: "d1".into(),
                    vector: docs[1].document.vector.clone(),
                    metadata: BTreeMap::from([("tier".into(), serde_json::json!("other"))]),
                    text: None,
                },
            },
            VersionedDocument {
                sequence: 3,
                document: Document {
                    key: "d2".into(),
                    vector: docs[2].document.vector.clone(),
                    metadata: BTreeMap::from([("tier".into(), serde_json::json!("gold"))]),
                    text: None,
                },
            },
            VersionedDocument {
                sequence: 4,
                document: Document {
                    key: "d3".into(),
                    vector: docs[3].document.vector.clone(),
                    metadata: BTreeMap::from([("tier".into(), serde_json::json!("other"))]),
                    text: None,
                },
            },
        ];
        let digest = [0x42u8; 32];
        let encoded_pf = encode_posting_filter_index(
            0,
            10,
            digest,
            &[PostingFilterClusterInput {
                rows: &pf_docs,
                posting_row_offsets: &[0],
            }],
            PostingFilterEncodeOptions::default(),
        )
        .unwrap()
        .unwrap();
        let pf = Arc::new(decode_posting_filter_index(encoded_pf, 0, 10, digest).unwrap());
        let view = Arc::new(DeferredColumnarSpyView {
            cluster: cluster.clone(),
            batch: Arc::new(DeferredBatch { page: owned }),
            docs: docs.clone(),
            stage_a_requests: Mutex::new(Vec::new()),
            stage_b_requests: Mutex::new(Vec::new()),
            full_reads: AtomicUsize::new(0),
            fail_stage_a: AtomicBool::new(false),
            stage_a_gate: Mutex::new(None),
            verified_row_overrides: Mutex::new(BTreeMap::new()),
        });
        (key, cluster, docs, pf, view)
    }

    #[tokio::test]
    async fn deferred_mixed_proven_and_unresolved_skips_stage_a_metadata_and_materializes_winners_only()
     {
        let (key, cluster, docs, pf, view) = make_mixed_fixture(4, 128 * 1024, 256);
        let cache = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(DeferredDummyFactory),
            Arc::new(UnitObserver),
        );
        let ws =
            SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let cpu = Arc::new(Semaphore::new(2));
        let overlay = Arc::new(replay_cache::ReplayOverlay {
            changed: BTreeSet::new(),
            records: Records::new(),
        });
        let pf_attach = vec![Some(ClusterPostingFilter {
            index: TrackedArc::untracked(pf),
            cluster_idx: 0,
        })];
        // Compound OR filter: `tier == "gold"` is proven for d0 & d2, while `tag == "keep"` is
        // unresolved on d1 & d3 -> mixed proven + unresolved rows on the same page!
        let filter = Filter::Or {
            filters: vec![
                Filter::Eq {
                    field: "tier".into(),
                    value: serde_json::json!("gold"),
                },
                Filter::Eq {
                    field: "tag".into(),
                    value: serde_json::json!("keep"),
                },
            ],
        };
        let qvec = [0.0_f32; 4];
        let request = crate::CentroidQuery {
            vector: &qvec,
            top_k: 2,
            probes: 1,
            filter: Some(&filter),
        };

        // 1. Materialized compatibility mode runs Stage A (mixed per-row metadata) + Stage B
        //    only for the proven top_k winner `d0` (`d1` already has full doc from Stage A,
        //    `d2` lost top_k=2, `d3` was rejected by filter in Stage A).
        let (hits, records, _, _) = search_compact_pages_timed_with_truncation(
            &DeferredDummyStore,
            &cache,
            cpu.clone(),
            &ws,
            &key,
            view.as_ref(),
            Encoding::Int8,
            &[&cluster],
            &[],
            &[],
            &[],
            &pf_attach,
            request,
            Some(4),
            Arc::clone(&overlay),
            None,
        )
        .await
        .unwrap();
        assert_eq!(
            hits.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
            vec!["d0", "d1"]
        );
        assert_eq!(records.len(), 2);
        assert_eq!(records["d0"], docs[0]);
        assert_eq!(records["d1"], docs[1]);
        assert_eq!(ws.reserved_bytes(), 0);

        {
            let stage_a = view.stage_a_requests.lock().unwrap();
            assert_eq!(stage_a.len(), 1);
            assert!(stage_a[0].include_metadata);
            let flags = stage_a[0].per_row_metadata.as_ref().unwrap();
            let flag_by_key: BTreeMap<&str, bool> = stage_a[0]
                .keys
                .iter()
                .zip(flags.iter())
                .map(|(k, &f)| (k.as_str(), f))
                .collect();
            assert!(
                !flag_by_key["d0"],
                "proven row d0 must skip Stage A metadata"
            );
            assert!(
                !flag_by_key["d2"],
                "proven row d2 must skip Stage A metadata"
            );
            assert!(
                flag_by_key["d1"],
                "unresolved row d1 must fetch Stage A metadata"
            );
            assert!(
                flag_by_key["d3"],
                "unresolved row d3 must fetch Stage A metadata"
            );

            let stage_b = view.stage_b_requests.lock().unwrap();
            assert_eq!(stage_b.len(), 1);
            assert_eq!(stage_b[0].0, "rerank-mixed");
            assert_eq!(
                stage_b[0].1,
                vec![("d0".to_owned(), 1, 0)],
                "Stage B must only read metadata for winning proven row d0"
            );
        }

        // 2. skip_matched_records = true fast path: ZERO Stage B calls, empty Records, exact hits.
        view.stage_a_requests.lock().unwrap().clear();
        view.stage_b_requests.lock().unwrap().clear();
        let (fast_hits, fast_records, _, _) = with_skip_matched_records(true, async {
            search_compact_pages_timed_with_truncation(
                &DeferredDummyStore,
                &cache,
                cpu.clone(),
                &ws,
                &key,
                view.as_ref(),
                Encoding::Int8,
                &[&cluster],
                &[],
                &[],
                &[],
                &pf_attach,
                request,
                Some(4),
                Arc::clone(&overlay),
                None,
            )
            .await
            .unwrap()
        })
        .await;
        assert_eq!(fast_hits, hits);
        assert!(fast_records.is_empty());
        assert!(view.stage_b_requests.lock().unwrap().is_empty());
        assert_eq!(ws.reserved_bytes(), 0);

        let deferred_fast = with_skip_matched_records(true, async {
            search_compact_pages_deferred(
                &DeferredDummyStore,
                &cache,
                cpu,
                &ws,
                &key,
                view.as_ref(),
                Encoding::Int8,
                &[&cluster],
                &[],
                &[],
                &[],
                &pf_attach,
                request,
                Some(4),
                overlay,
                None,
            )
            .await
            .unwrap()
        })
        .await;
        assert!(matches!(deferred_fast, SearchOutput::HitsOnly(ref h) if *h == hits));
        assert!(view.stage_b_requests.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn deferred_overlay_deleted_and_updated_keys_keep_ready_precedence() {
        let (key, cluster, _docs, pf, view) = make_mixed_fixture(4, 128 * 1024, 256);
        let cache = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(DeferredDummyFactory),
            Arc::new(UnitObserver),
        );
        let ws =
            SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let cpu = Arc::new(Semaphore::new(2));
        let pf_attach = vec![Some(ClusterPostingFilter {
            index: TrackedArc::untracked(pf),
            cluster_idx: 0,
        })];

        // Delete `d1` and `d3` and overwrite `d0` in WAL overlay with a fresher sequence & closer vector.
        let updated_d0 = VersionedDocument {
            sequence: 15,
            document: Document {
                key: "d0".into(),
                vector: vec![0.02, 0.0, 0.0, 0.0],
                metadata: BTreeMap::from([("tier".into(), serde_json::json!("gold"))]),
                text: Some("overlay-d0".into()),
            },
        };
        let overlay = Arc::new(replay_cache::ReplayOverlay {
            changed: BTreeSet::from(["d0".to_owned(), "d1".to_owned(), "d3".to_owned()]),
            records: Records::from([("d0".to_owned(), updated_d0.clone())]),
        });
        let qvec = [0.0_f32; 4];
        let output = search_compact_pages_deferred(
            &DeferredDummyStore,
            &cache,
            cpu,
            &ws,
            &key,
            view.as_ref(),
            Encoding::Int8,
            &[&cluster],
            &[],
            &[],
            &[],
            &pf_attach,
            crate::CentroidQuery {
                vector: &qvec,
                top_k: 2,
                probes: 1,
                filter: None,
            },
            Some(4),
            overlay,
            None,
        )
        .await
        .unwrap();
        let (hits, records) = output
            .into_materialized_or_hits(
                Some(view.as_ref()),
                Some(&DeferredDummyStore),
                &key.schema,
                15,
                &ws,
            )
            .await
            .unwrap();
        assert_eq!(
            hits.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
            vec!["d0", "d2"]
        );
        assert_eq!(records["d0"], updated_d0);
        // Only checkpoint winner `d2` hit Stage B; `d0` came from HitSource::Ready overlay.
        let stage_b = view.stage_b_requests.lock().unwrap();
        assert_eq!(stage_b.len(), 1);
        assert_eq!(stage_b[0].1, vec![("d2".to_owned(), 3, 2)]);
        assert_eq!(ws.reserved_bytes(), 0);
    }

    #[tokio::test]
    async fn cost_based_rerank_promotion_promotes_high_byte_reads_and_ignores_failed_or_cancelled_reads()
     {
        let dim = 256;
        let (key, cluster, _docs, _pf, view) = make_mixed_fixture(dim, 64 * 1024, 16 * 1024);
        let mut cache = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(DeferredDummyFactory),
            Arc::new(UnitObserver),
        );
        cache.share_checkpoint_loads(true);
        let ws =
            SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let cpu = Arc::new(Semaphore::new(2));
        let overlay = Arc::new(replay_cache::ReplayOverlay {
            changed: BTreeSet::new(),
            records: Records::new(),
        });
        let qvec = vec![0.0_f32; dim];
        let request = crate::CentroidQuery {
            vector: &qvec,
            top_k: 4,
            probes: 1,
            filter: None,
        };

        // 1. Failed selective read accrues zero debt and does not promote.
        view.fail_stage_a.store(true, Ordering::SeqCst);
        let err = search_compact_pages_timed_with_truncation(
            &DeferredDummyStore,
            &cache,
            cpu.clone(),
            &ws,
            &key,
            view.as_ref(),
            Encoding::Int8,
            &[&cluster],
            &[],
            &[],
            &[],
            &[],
            request,
            Some(4),
            Arc::clone(&overlay),
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, Error::Dependency(_)));
        assert_eq!(cache.rerank_promotion_history.len(), 0);
        assert_eq!(view.full_reads.load(Ordering::SeqCst), 0);

        // 2. Cancelled selective read (dropped mid-flight) accrues zero debt and does not promote.
        view.fail_stage_a.store(false, Ordering::SeqCst);
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let (_resume_tx, resume_rx) = tokio::sync::oneshot::channel();
        *view.stage_a_gate.lock().unwrap() = Some((started_tx, resume_rx));
        let cluster_refs = [&cluster];
        {
            let fut = search_compact_pages_timed_with_truncation(
                &DeferredDummyStore,
                &cache,
                cpu.clone(),
                &ws,
                &key,
                view.as_ref(),
                Encoding::Int8,
                &cluster_refs,
                &[],
                &[],
                &[],
                &[],
                request,
                Some(4),
                Arc::clone(&overlay),
                None,
            );
            tokio::pin!(fut);
            tokio::select! {
                _ = &mut fut => panic!("expected selective read to block on gate"),
                res = started_rx => res.unwrap(),
            }
        }
        assert_eq!(cache.rerank_promotion_history.len(), 0);
        assert_eq!(view.full_reads.load(Ordering::SeqCst), 0);

        // 3. Repeated completed selective reads accrue cost until promotion occurs.
        //    For 64 KiB page (`full_load_cost_us = 4256`, `required_benefit_us = 5320`),
        //    1 completed 4-doc read records `observed_gets = 2` (`>= 8000 us`) without promoting
        //    on the first unseen hit, and the 2nd query promotes to full `CachedRerankPage`.
        search_compact_pages_timed_with_truncation(
            &DeferredDummyStore,
            &cache,
            cpu.clone(),
            &ws,
            &key,
            view.as_ref(),
            Encoding::Int8,
            &[&cluster],
            &[],
            &[],
            &[],
            &[],
            request,
            Some(4),
            Arc::clone(&overlay),
            None,
        )
        .await
        .unwrap();
        assert_eq!(view.full_reads.load(Ordering::SeqCst), 0);
        assert_eq!(cache.rerank_promotion_history.len(), 1);

        search_compact_pages_timed_with_truncation(
            &DeferredDummyStore,
            &cache,
            cpu,
            &ws,
            &key,
            view.as_ref(),
            Encoding::Int8,
            &[&cluster],
            &[],
            &[],
            &[],
            &[],
            request,
            Some(4),
            overlay,
            None,
        )
        .await
        .unwrap();
        assert_eq!(view.full_reads.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn ready_reranked_hit_retains_workspace_budget_until_drop_and_rejects_capacity_overflow()
    {
        let doc = VersionedDocument {
            sequence: 7,
            document: Document {
                key: "ready-doc".into(),
                vector: vec![0.1, 0.2, 0.3, 0.4],
                metadata: BTreeMap::from([("tier".into(), serde_json::json!("gold"))]),
                text: Some("x".repeat(8 * 1024)),
            },
        };
        let expected_charge = compact_workspace::retained_document_charge(&doc).unwrap();
        let cand_charge = compact_workspace::candidate_charge(4).unwrap();
        assert!(expected_charge > cand_charge);

        let hits = vec![SearchHit {
            key: "ready-doc".into(),
            distance: 0.1,
            sequence: 7,
        }];
        let records = Records::from([("ready-doc".to_owned(), doc.clone())]);

        let ws = SharedCompactWorkspaceBudget::with_capacity(
            cand_charge + expected_charge,
            Arc::new(UnitObserver),
        )
        .unwrap();
        let output = wrap_ready_search_output(hits.clone(), &records, &ws).unwrap();
        assert_eq!(ws.reserved_bytes(), expected_charge);
        drop(output);
        assert_eq!(ws.reserved_bytes(), 0);

        let tight_ws = SharedCompactWorkspaceBudget::with_capacity(
            expected_charge - 1,
            Arc::new(UnitObserver),
        )
        .unwrap();
        let err = match wrap_ready_search_output(hits, &records, &tight_ws) {
            Ok(_) => panic!("expected capacity overflow for undersized workspace"),
            Err(err) => err,
        };
        assert!(matches!(err, Error::Capacity(_)));
        assert_eq!(tight_ws.reserved_bytes(), 0);

        let (key, _cluster, _docs, _pf, view) = make_mixed_fixture(4, 128 * 1024, 256);
        let cache = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(DeferredDummyFactory),
            Arc::new(UnitObserver),
        );
        let cpu = Arc::new(Semaphore::new(1));
        let overlay = Arc::new(replay_cache::ReplayOverlay {
            changed: BTreeSet::from(["ready-doc".to_owned()]),
            records: Records::from([("ready-doc".to_owned(), doc)]),
        });
        let qvec = [0.0_f32; 4];
        let request = crate::CentroidQuery {
            vector: &qvec,
            top_k: 1,
            probes: 1,
            filter: None,
        };

        let deferred = search_compact_pages_deferred(
            &DeferredDummyStore,
            &cache,
            cpu.clone(),
            &ws,
            &key,
            view.as_ref(),
            Encoding::Int8,
            &[],
            &[],
            &[],
            &[],
            &[],
            request,
            Some(4),
            Arc::clone(&overlay),
            None,
        )
        .await
        .unwrap();
        assert_eq!(ws.reserved_bytes(), expected_charge);
        drop(deferred);
        assert_eq!(ws.reserved_bytes(), 0);

        let err = match search_compact_pages_deferred(
            &DeferredDummyStore,
            &cache,
            cpu,
            &tight_ws,
            &key,
            view.as_ref(),
            Encoding::Int8,
            &[],
            &[],
            &[],
            &[],
            &[],
            request,
            Some(4),
            overlay,
            None,
        )
        .await
        {
            Ok(_) => panic!("expected overlay deferred search to enforce retained doc budget"),
            Err(err) => err,
        };
        assert!(matches!(err, Error::Capacity(_)));
        assert_eq!(tight_ws.reserved_bytes(), 0);
    }

    #[tokio::test]
    async fn deferred_columnar_rejects_mismatched_cluster_row_ordinal() {
        let (key, cluster, _docs, pf, view) = make_mixed_fixture(4, 128 * 1024, 256);
        // Candidate d0 carries cluster_row = Some(0), while Stage A reports physical row 2.
        view.verified_row_overrides
            .lock()
            .unwrap()
            .insert("d0".into(), 2);
        let cache = SnapshotCache::new(
            8 * 1024 * 1024,
            Arc::new(DeferredDummyFactory),
            Arc::new(UnitObserver),
        );
        let ws =
            SharedCompactWorkspaceBudget::with_capacity(8 * 1024 * 1024, Arc::new(UnitObserver))
                .unwrap();
        let cpu = Arc::new(Semaphore::new(2));
        let overlay = Arc::new(replay_cache::ReplayOverlay {
            changed: BTreeSet::new(),
            records: Records::new(),
        });
        let pf_attach = vec![Some(ClusterPostingFilter {
            index: TrackedArc::untracked(pf),
            cluster_idx: 0,
        })];
        let filter = Filter::And {
            filters: vec![
                Filter::Eq {
                    field: "tier".into(),
                    value: serde_json::json!("gold"),
                },
                Filter::Eq {
                    field: "tag".into(),
                    value: serde_json::json!("keep"),
                },
            ],
        };
        let qvec = [0.0_f32; 4];
        let err = match search_compact_pages_deferred(
            &DeferredDummyStore,
            &cache,
            cpu,
            &ws,
            &key,
            view.as_ref(),
            Encoding::Int8,
            &[&cluster],
            &[],
            &[],
            &[],
            &pf_attach,
            crate::CentroidQuery {
                vector: &qvec,
                top_k: 2,
                probes: 1,
                filter: Some(&filter),
            },
            Some(4),
            overlay,
            None,
        )
        .await
        {
            Ok(_) => panic!("expected mismatched cluster_row ordinal to fail closed"),
            Err(err) => err,
        };
        assert!(matches!(err, Error::Corrupt(_)));
        assert_eq!(ws.reserved_bytes(), 0);
    }

    #[tokio::test]
    async fn multi_shard_isolated_wave_cutoff_publishes_only_winning_slots() {
        let shared = Arc::new(GlobalApproxCutoff::new(2));
        let wave_cutoff = shared.snapshot_isolated();
        let coord = Arc::new(GlobalRerankCoordinator::new_with_cutoff(
            3,
            2,
            Some(wave_cutoff),
        ));
        let s0 = IndexId {
            tenant: "t".into(),
            index: "s0".into(),
        };
        let s1 = IndexId {
            tenant: "t".into(),
            index: "s1".into(),
        };
        let s2 = IndexId {
            tenant: "t".into(),
            index: "s2".into(),
        };
        coord.set_slot_shard_id(0, &s0);
        coord.set_slot_shard_id(1, &s1);
        coord.set_slot_shard_id(2, &s2);

        let (r0, r1, r2) = tokio::join!(
            coord.submit_test_candidate(0, 0.05, 111, true),
            coord.submit_test_candidate(1, 0.25, 333, true),
            coord.submit_test_candidate(2, 0.35, 444, true),
        );
        assert!(r0 && r1 && r2);
        // Coordinator finalization against isolated wave_cutoff must NOT mutate shared_cutoff.
        assert!(shared.snapshot_entries_for_test().is_empty());

        // Slot 0 loses to a hedge duplicate returning (0.15, 222); slots 1 & 2 win as primaries.
        let dup_iso = shared.snapshot_isolated();
        let dup_coord = GlobalRerankCoordinator::new_with_cutoff(1, 2, Some(Arc::clone(&dup_iso)));
        dup_coord.set_slot_shard_id(0, &s0);
        assert!(dup_coord.submit_test_candidate(0, 0.15, 222, true).await);

        shared.merge_from(&dup_iso);
        coord.merge_slot_cutoff(1, &shared);
        coord.merge_slot_cutoff(2, &shared);

        let entries = shared.snapshot_entries_for_test();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].1, 222);
        assert!((entries[0].0 - 0.15).abs() < 1e-12);
        assert_eq!(entries[1].1, 333);
        assert!((entries[1].0 - 0.25).abs() < 1e-12);
        assert!(
            entries.iter().all(|(_, seq, _)| *seq != 111),
            "losing primary candidate seq=111 must never appear in shared_cutoff: {entries:?}"
        );
    }

    #[test]
    fn adaptive_fetch_window_scales_down_under_pressure() {
        let mk = |headroom, limit, waiters| super::super::ColdHydrationPressure {
            leader_headroom: headroom,
            leader_limit: limit,
            metadata_headroom: 32,
            metadata_limit: 32,
            non_metadata_bytes_used: 0,
            non_metadata_bytes_limit: 1024,
            total_bytes_used: 0,
            total_bytes_limit: 1024,
            active_waiters: waiters,
        };
        let cases = [
            ("idle_32", 32, mk(64, 64, 0), 32),
            ("half_headroom", 32, mk(32, 64, 0), 8),
            ("quarter_headroom", 32, mk(16, 64, 0), 4),
            ("active_waiter_forces_4", 32, mk(64, 64, 1), 4),
            ("small_base_preserved", 2, mk(0, 64, 3), 2),
            ("zero_base_clamped_1", 0, mk(64, 64, 0), 1),
        ];
        for (name, base, pressure, expected) in cases {
            assert_eq!(
                adaptive_fetch_window(base, pressure),
                expected,
                "case={name}"
            );
        }
    }

    #[tokio::test]
    async fn asymmetric_three_shard_wave_waits_for_15ms_winner_and_releases_100ms_straggler() {
        let proven = |scores: Vec<(f64, u64, usize)>| -> Vec<GlobalRerankCandidate> {
            scores
                .into_iter()
                .map(|(distance, sequence, local_idx)| GlobalRerankCandidate {
                    distance,
                    sequence,
                    local_idx,
                    proven_match: true,
                })
                .collect()
        };
        tokio::time::pause();
        let coord = Arc::new(GlobalRerankCoordinator::new_filtered_with_cutoff(
            3, 2, None,
        ));
        let c0 = Arc::clone(&coord);
        let c1 = Arc::clone(&coord);
        let c2 = Arc::clone(&coord);

        let (r0, r1, r2) = tokio::join!(
            async move {
                tokio::time::sleep(Duration::from_millis(15)).await;
                c0.submit_and_wait(
                    0,
                    s3v_index::Encoding::ExRaBitQ4,
                    proven(vec![(0.05, 1, 0), (0.06, 2, 1)]),
                )
                .await
            },
            async move {
                tokio::time::sleep(Duration::from_millis(1)).await;
                c1.submit_and_wait(
                    1,
                    s3v_index::Encoding::ExRaBitQ4,
                    proven(vec![(5.0, 3, 0), (6.0, 4, 1)]),
                )
                .await
            },
            async move {
                tokio::time::sleep(Duration::from_millis(1)).await;
                c2.submit_and_wait(
                    2,
                    s3v_index::Encoding::ExRaBitQ4,
                    proven(vec![(7.0, 5, 0), (8.0, 6, 1)]),
                )
                .await
            }
        );
        assert_eq!(r0.unwrap().keep, vec![0, 1]);
        assert!(
            r1.unwrap().keep.is_empty(),
            "distant shard 1 must be pruned"
        );
        assert!(
            r2.unwrap().keep.is_empty(),
            "distant shard 2 must be pruned"
        );

        // A 100ms straggler must still release the fast quorum after the 25ms default grace.
        let coord_s = Arc::new(GlobalRerankCoordinator::new_filtered_with_cutoff(
            3, 2, None,
        ));
        let s0 = Arc::clone(&coord_s);
        let s1 = Arc::clone(&coord_s);
        let s2 = Arc::clone(&coord_s);
        let t0 = tokio::time::Instant::now();
        let (tx_done, rx_done) = tokio::sync::oneshot::channel();
        let fast = tokio::spawn(async move {
            let (a, b) = tokio::join!(
                s1.submit_and_wait(1, s3v_index::Encoding::ExRaBitQ4, proven(vec![(5.0, 3, 0)])),
                s2.submit_and_wait(2, s3v_index::Encoding::ExRaBitQ4, proven(vec![(6.0, 4, 0)])),
            );
            let elapsed = t0.elapsed();
            let _ = tx_done.send((a, b, elapsed));
        });
        let slow = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(100)).await;
            s0.submit_and_wait(
                0,
                s3v_index::Encoding::ExRaBitQ4,
                proven(vec![(0.05, 1, 0)]),
            )
            .await
        });
        let (a, b, elapsed) = rx_done.await.unwrap();
        assert_eq!(a.unwrap().keep, vec![0]);
        assert_eq!(b.unwrap().keep, vec![0]);
        assert!(
            elapsed >= Duration::from_millis(25) && elapsed < Duration::from_millis(50),
            "quorum must release near 25ms default grace, got {elapsed:?}"
        );
        fast.await.unwrap();
        assert_eq!(slow.await.unwrap().unwrap().keep, vec![0]);
    }

    #[tokio::test]
    async fn sparse_rerank_semaphore_does_not_block_cold_hydration_centroid_reads() {
        struct NoopFactory;
        #[async_trait::async_trait]
        impl super::super::ProtectedCheckpointFactory for NoopFactory {
            async fn original(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &s3v_proto::ManifestRef,
            ) -> Result<(Records, Option<super::super::TextArchiveData>)> {
                unreachable!()
            }
            async fn records(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &s3v_proto::ManifestRef,
            ) -> Result<(Records, u64)> {
                unreachable!()
            }
            async fn keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &s3v_proto::ManifestRef,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &s3v_proto::ManifestRef,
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
                _: &s3v_proto::ManifestRef,
            ) -> Result<super::super::ProtectedView> {
                unreachable!()
            }
        }
        let cache = SnapshotCache::new(
            16 * 1024 * 1024,
            Arc::new(NoopFactory),
            Arc::new(super::super::ports::UnitObserver),
        )
        .with_protected_ann_reads(1);
        let _sparse_held = cache.sparse_rerank_reads.acquire().await.unwrap();
        assert_eq!(cache.sparse_rerank_reads.available_permits(), 0);
        let leader = cache.cold_hydration.acquire_leader(1024).await.unwrap();
        let centroid =
            tokio::time::timeout(Duration::from_millis(100), cache.centroid_reads.acquire())
                .await
                .expect("centroid_reads must not wait on sparse_rerank_reads")
                .unwrap();
        drop(centroid);
        drop(leader);
    }

    #[tokio::test]
    async fn bounded_read_cpu_permit_with_observer_records_all_outcomes() {
        tokio::time::pause();
        struct RecordingObserver(Arc<Mutex<Vec<(&'static str, &'static str)>>>);
        impl super::super::SnapshotObserver for RecordingObserver {
            fn observe_checkpoint_load(&self, _: &'static str) {}
            fn observe_centroid_page_lookup(&self, _: bool) {}
            fn observe_centroid_page_read(&self, _: usize) {}
            fn observe_compact_page_read(&self, _: &'static str) {}
            fn observe_filtered_page_lookup(&self, _: bool) {}
            fn observe_centroid_query_route(&self, _: &'static str) {}
            fn observe_cpu_permit_event(&self, stage: &'static str, outcome: &'static str) {
                self.0.lock().unwrap().push((stage, outcome));
            }
        }
        let events = Arc::new(Mutex::new(Vec::new()));
        let obs = RecordingObserver(Arc::clone(&events));

        let cpu = Arc::new(Semaphore::new(1));
        let p = bounded_read_cpu_permit_with_observer(
            Arc::clone(&cpu),
            None,
            "bundle_scoring",
            Duration::from_millis(50),
            None,
            Some(&obs),
        )
        .await
        .unwrap();
        assert!(
            bounded_read_cpu_permit_with_observer(
                Arc::clone(&cpu),
                None,
                "bundle_scoring",
                Duration::ZERO,
                None,
                Some(&obs),
            )
            .await
            .is_err()
        );
        assert!(
            bounded_read_cpu_permit_with_observer(
                Arc::clone(&cpu),
                None,
                "bundle_scoring",
                Duration::from_millis(5),
                None,
                Some(&obs),
            )
            .await
            .is_err()
        );
        let cpu_wait = Arc::clone(&cpu);
        let releaser = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(5)).await;
            drop(p);
        });
        let _p2 = bounded_read_cpu_permit_with_observer(
            cpu_wait,
            None,
            "bundle_scoring",
            Duration::from_millis(200),
            None,
            Some(&obs),
        )
        .await
        .unwrap();
        releaser.await.unwrap();
        let closed_cpu = Arc::new(Semaphore::new(1));
        closed_cpu.close();
        assert!(
            bounded_read_cpu_permit_with_observer(
                closed_cpu,
                None,
                "bundle_scoring",
                Duration::from_millis(50),
                None,
                Some(&obs),
            )
            .await
            .is_err()
        );

        let got = events.lock().unwrap().clone();
        assert_eq!(
            got,
            vec![
                ("posting_scoring", "immediate"),
                ("posting_scoring", "zero_wait_rejected"),
                ("posting_scoring", "timeout"),
                ("posting_scoring", "waited"),
                ("posting_scoring", "closed"),
            ]
        );
    }
}
