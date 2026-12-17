//! Logical workspace ownership for compact ANN candidate and rerank state.
//!
//! Candidate charges cover heap/grouping element payloads and maximum owned-key
//! bytes. Selected-record charges use conservative validated document bounds.
//! Fresh canonical/local-rerank charges cover inline documents, vector payloads,
//! decoded string/metadata payloads and map-key copies. Replay overlays,
//! cached/shared pages, raw object bytes, ranking inputs, returned hits/body
//! records, container/allocator overhead and RSS are separate. This grants no
//! query, snapshot, Root, key, publication or deletion authority.

use super::{
    CompactCandidate, SnapshotObserver,
    ann_query_workspace_budget::{AnnQueryWorkspaceOwnership, SharedAnnQueryWorkspaceBudget},
    compact_search::CompactCandidateHeap,
};
use crate::{QueryError as Error, Result};
use s3v_proto::{ObjectRef, VersionedDocument};
use std::sync::Arc;
use tokio::sync::OwnedSemaphorePermit;

// 512 MiB logical permit headroom covers multi-shard concurrent rerank under
// `selected_record_charge`'s worst-case text + metadata bound without premature 429s.
pub const DEFAULT_COMPACT_WORKSPACE_BYTES: usize = 512 * 1024 * 1024;
pub const MAX_COMPACT_WORKSPACE_BYTES: usize = 4 * 1024 * 1024 * 1024;
pub(super) const COMPACT_WORKSPACE_ERROR: &str = "compact ANN workspace";

#[doc(hidden)]
#[derive(Clone, Copy)]
pub enum CompactPageKind {
    Canonical,
    LocalRerank,
}

#[cfg(test)]
type RerankReadGate = (
    tokio::sync::oneshot::Sender<()>,
    tokio::sync::oneshot::Receiver<()>,
);

#[derive(Clone)]
pub struct SharedCompactWorkspaceBudget {
    owner: AnnQueryWorkspaceOwnership,
    observer: Arc<dyn SnapshotObserver>,
    #[cfg(test)]
    gate: Option<CompactWorkspaceGate>,
    #[cfg(test)]
    rerank_read_gate: Arc<std::sync::Mutex<Option<RerankReadGate>>>,
}

#[doc(hidden)]
pub struct CompactWorkspaceReservation {
    owner: SharedCompactWorkspaceBudget,
    permit: Option<OwnedSemaphorePermit>,
    bytes: i64,
}

pub(super) struct CompactCandidates {
    // Keep the covered allocation ahead of its reservation on ordinary drops.
    pub(super) values: CompactCandidateHeap,
    reservation: CompactWorkspaceReservation,
}

impl CompactCandidates {
    pub(super) fn into_parts(self) -> (CompactCandidateHeap, CompactWorkspaceReservation) {
        (self.values, self.reservation)
    }
}

fn checked_sum(bytes: impl IntoIterator<Item = usize>) -> Result<usize> {
    crate::checked_byte_sum(bytes, || {
        Error::Invalid("compact ANN workspace charge overflow".into())
    })
}

pub(super) fn candidate_charge(limit: usize) -> Result<usize> {
    // Each key has at most the validated 46-byte inline payload (<= 72-byte
    // `CompactCandidate`) or the validated 256-byte UTF-8 payload on the heap.
    // Keys move from the heap into groups/requests instead of being cloned. The
    // heap index entry `(f64, u32)`, sequence set, group/request outer element
    // and one candidate grouping vector are named separately from excluded
    // BTreeMap nodes and collection spare capacity.
    let per_candidate = checked_sum([
        size_of::<CompactCandidate>(),
        super::compact_search::COMPACT_HEAP_ENTRY_BYTES,
        s3v_filter::MAX_ID_BYTES,
        size_of::<Vec<CompactCandidate>>(),
        size_of::<(usize, Option<ObjectRef>, Vec<CompactCandidate>)>(),
        size_of::<u64>(),
    ])?;
    limit
        .checked_mul(per_candidate)
        .ok_or_else(|| Error::Invalid("compact ANN workspace charge overflow".into()))
}

pub(super) fn retained_document_charge(doc: &VersionedDocument) -> Result<usize> {
    let vector = if doc.document.vector.is_empty() {
        0
    } else {
        vector_charge(1, doc.document.vector.len())?
    };
    let metadata = s3v_format::json_encoded_len(&doc.document.metadata)
        .map_err(|_| Error::Invalid("compact ANN workspace metadata length overflow".into()))?;
    checked_sum([
        size_of::<VersionedDocument>(),
        doc.document.key.len(),
        vector,
        doc.document.text.as_deref().map_or(0, str::len),
        metadata,
    ])
}

pub(super) fn selected_record_charge_with_payload(
    count: usize,
    dimension: usize,
    include_metadata: bool,
    include_text: bool,
) -> Result<usize> {
    // The protected reader has already validated its canonical records. This
    // conservative bound includes inline document state, one document key, vector
    // elements, plus optional text and/or encoded metadata bounds when retained.
    let vector = vector_charge(1, dimension)?;
    let text_bytes = if include_text {
        s3v_format::MAX_TEXT_BYTES
    } else {
        0
    };
    let metadata_bytes = if include_metadata {
        s3v_filter::MAX_METADATA_BYTES
    } else {
        0
    };
    let per_record = checked_sum([
        size_of::<VersionedDocument>(),
        s3v_filter::MAX_ID_BYTES,
        vector,
        text_bytes,
        metadata_bytes,
    ])?;
    count
        .checked_mul(per_record)
        .ok_or_else(|| Error::Invalid("compact ANN workspace charge overflow".into()))
}

#[cfg(test)]
pub(super) fn selected_record_charge(count: usize, dimension: usize) -> Result<usize> {
    selected_record_charge_with_payload(count, dimension, true, true)
}

pub(super) fn max_selected_candidates_for_budget_with_payload(
    workspace: &SharedCompactWorkspaceBudget,
    dimension: usize,
    include_metadata: bool,
    include_text: bool,
) -> usize {
    let per_record =
        selected_record_charge_with_payload(1, dimension, include_metadata, include_text)
            .unwrap_or(usize::MAX);
    ((workspace.capacity_bytes() / 2) / per_record.max(1)).max(1)
}

#[cfg(test)]
pub(super) fn max_selected_candidates_for_budget(
    workspace: &SharedCompactWorkspaceBudget,
    dimension: usize,
) -> usize {
    max_selected_candidates_for_budget_with_payload(workspace, dimension, true, true)
}

pub(super) type PageStats = s3v_format::checkpoint::PackedRecordsStats;

pub(super) fn page_charge(
    stats: PageStats,
    dimension: usize,
    kind: CompactPageKind,
) -> Result<usize> {
    let strings_and_map_key = stats
        .header_bytes
        .checked_mul(2)
        .ok_or_else(|| Error::Invalid("compact ANN workspace charge overflow".into()))?;
    let inline_records = stats
        .record_count
        .checked_mul(size_of::<VersionedDocument>())
        .ok_or_else(|| Error::Invalid("compact ANN workspace charge overflow".into()))?;
    let last_key = if stats.record_count > 0 && matches!(kind, CompactPageKind::Canonical) {
        s3v_filter::MAX_ID_BYTES
    } else {
        0
    };
    checked_sum([
        inline_records,
        vector_charge(stats.record_count, dimension)?,
        strings_and_map_key,
        last_key,
    ])
}

fn vector_charge(count: usize, dimension: usize) -> Result<usize> {
    crate::checked_f32_vector_bytes(
        count,
        dimension,
        |_| Error::Invalid("compact rerank dimension must be 1..=4096".into()),
        |_, _| Error::Invalid("compact ANN workspace charge overflow".into()),
    )
}

pub(super) type CanonicalStats = s3v_format::checkpoint::CanonicalPageStats;

pub(super) fn canonical_page_charge(stats: CanonicalStats, dimension: usize) -> Result<usize> {
    let inline_records = stats
        .record_count
        .checked_mul(size_of::<VersionedDocument>())
        .ok_or_else(|| Error::Invalid("compact ANN workspace charge overflow".into()))?;
    // The bounded JSON representation conservatively covers decoded document
    // strings and the additional map-key copies. Vector elements have their own
    // checked dimensional charge; this does not claim the raw object buffer.
    let decoded_strings_and_map_keys = stats
        .encoded_bytes
        .checked_mul(2)
        .ok_or_else(|| Error::Invalid("compact ANN workspace charge overflow".into()))?;
    let last_key = if stats.record_count > 0 {
        s3v_filter::MAX_ID_BYTES
    } else {
        0
    };
    checked_sum([
        inline_records,
        vector_charge(stats.record_count, dimension)?,
        decoded_strings_and_map_keys,
        last_key,
    ])
}

impl SharedCompactWorkspaceBudget {
    pub fn new(observer: Arc<dyn SnapshotObserver>) -> Self {
        Self::with_capacity(DEFAULT_COMPACT_WORKSPACE_BYTES, observer)
            .expect("default compact ANN workspace limit is valid")
    }

    pub fn with_capacity(
        capacity_bytes: usize,
        observer: Arc<dyn SnapshotObserver>,
    ) -> Result<Self> {
        if !(1..=MAX_COMPACT_WORKSPACE_BYTES).contains(&capacity_bytes) {
            return Err(Error::Invalid(
                "compact ANN workspace budget must be 1 byte..4 GiB".into(),
            ));
        }
        observer.set_compact_workspace_gauge("capacity_bytes", capacity_bytes);
        Ok(Self {
            owner: AnnQueryWorkspaceOwnership::independent(capacity_bytes),
            observer,
            #[cfg(test)]
            gate: None,
            #[cfg(test)]
            rerank_read_gate: Arc::new(std::sync::Mutex::new(None)),
        })
    }

    /// Attach an explicitly co-configured shared owner. Compact admission and
    /// exact reservation deltas remain separate; independent capacity is zero.
    pub fn with_shared_budget(
        owner: Arc<SharedAnnQueryWorkspaceBudget>,
        observer: Arc<dyn SnapshotObserver>,
    ) -> Self {
        observer.set_compact_workspace_gauge("capacity_bytes", 0);
        Self {
            owner: AnnQueryWorkspaceOwnership::Shared(owner),
            observer,
            #[cfg(test)]
            gate: None,
            #[cfg(test)]
            rerank_read_gate: Arc::new(std::sync::Mutex::new(None)),
        }
    }

    #[doc(hidden)]
    pub fn retain_page_records(
        &self,
        stats: PageStats,
        dimension: usize,
        kind: CompactPageKind,
    ) -> Result<CompactWorkspaceReservation> {
        self.try_reserve(page_charge(stats, dimension, kind)?)
    }

    #[doc(hidden)]
    pub fn retain_canonical_records(
        &self,
        stats: s3v_format::checkpoint::CanonicalPageStats,
        dimension: usize,
    ) -> Result<CompactWorkspaceReservation> {
        self.try_reserve(canonical_page_charge(stats, dimension)?)
    }

    pub(super) fn try_reserve(&self, bytes: usize) -> Result<CompactWorkspaceReservation> {
        let permit = self.owner.try_acquire(bytes);
        let Some(permit) = permit else {
            self.observer.observe_compact_workspace("rejected");
            return Err(Error::Capacity(COMPACT_WORKSPACE_ERROR.into()));
        };
        let bytes = permit.num_permits();
        self.observer
            .adjust_compact_workspace_reserved(bytes as i64);
        self.observer.observe_compact_workspace("admitted");
        Ok(CompactWorkspaceReservation {
            owner: self.clone(),
            permit: Some(permit),
            bytes: bytes as i64,
        })
    }

    pub(super) fn candidates(&self, limit: usize) -> Result<CompactCandidates> {
        if limit == 0 {
            return Err(Error::Invalid(
                "compact ANN candidate limit must be positive".into(),
            ));
        }
        // Admission precedes the heap's explicit preallocation. One reservation
        // follows the heap, then its moved keys/group arrays through every worker.
        let reservation = self.try_reserve(candidate_charge(limit)?)?;
        let values = CompactCandidateHeap::with_capacity(limit);
        Ok(CompactCandidates {
            values,
            reservation,
        })
    }

    pub(super) fn select_records_with_payload(
        &self,
        count: usize,
        dimension: usize,
        include_metadata: bool,
        include_text: bool,
    ) -> Result<CompactWorkspaceReservation> {
        self.try_reserve(selected_record_charge_with_payload(
            count,
            dimension,
            include_metadata,
            include_text,
        )?)
    }

    /// The independent limit, or the whole shared limit when one is attached.
    pub fn capacity_bytes(&self) -> usize {
        self.owner.capacity_bytes()
    }

    /// Live charged bytes for this owner, including the other class when shared.
    pub fn reserved_bytes(&self) -> usize {
        self.owner.reserved_bytes()
    }

    pub fn has_shared_budget(&self) -> bool {
        self.owner.is_shared()
    }

    pub fn shares_ann_query_workspace_budget(&self, owner: &SharedAnnQueryWorkspaceBudget) -> bool {
        matches!(
            &self.owner,
            AnnQueryWorkspaceOwnership::Shared(current) if current.shares_with(owner)
        )
    }

    pub fn shares_budget_with(&self, other: &Self) -> bool {
        self.owner.shares_owner_with(&other.owner)
    }

    #[cfg(test)]
    pub(super) fn set_workspace_gate(&mut self, gate: CompactWorkspaceGate) {
        self.gate = Some(gate);
    }

    #[cfg(test)]
    pub(super) fn arm_rerank_read_gate(
        &mut self,
    ) -> (
        tokio::sync::oneshot::Receiver<()>,
        tokio::sync::oneshot::Sender<()>,
    ) {
        let (started, reached) = tokio::sync::oneshot::channel();
        let (release, resume) = tokio::sync::oneshot::channel();
        *self.rerank_read_gate.lock().unwrap() = Some((started, resume));
        (reached, release)
    }

    #[cfg(test)]
    pub(super) async fn before_rerank_read_for_test(&self) {
        let gate = self.rerank_read_gate.lock().unwrap().take();
        if let Some((started, resume)) = gate {
            started.send(()).unwrap();
            resume.await.unwrap();
        }
    }

    #[cfg(test)]
    pub(super) fn complete_scoring_for_test<T>(
        &self,
        result: Result<T>,
        candidates: usize,
    ) -> Result<T> {
        if let Some(ref gate) = self.gate
            && gate.complete(
                CompactWorkspaceEvent::Scored(candidates),
                gate.fail.load(std::sync::atomic::Ordering::SeqCst),
            )
        {
            return Err(Error::Dependency(
                "injected compact ANN scoring failure".into(),
            ));
        }
        result
    }

    #[cfg(test)]
    pub(super) fn after_workspace_release_for_test(&self) {
        if let Some(ref gate) = self.gate {
            gate.wait(CompactWorkspaceEvent::WorkspaceReleased);
        }
    }

    #[cfg(test)]
    pub(super) fn after_worker_for_test(&self) {
        if let Some(ref gate) = self.gate {
            gate.announce(CompactWorkspaceEvent::WorkerReturned);
        }
    }
}

impl Drop for CompactWorkspaceReservation {
    fn drop(&mut self) {
        // Apply only this guard's own delta, including on detached worker cleanup.
        drop(self.permit.take());
        self.owner
            .observer
            .adjust_compact_workspace_reserved(-self.bytes);
    }
}

/// Explicitly drop candidate allocations before their reservation, while the
/// calling scorer still owns its CPU permit. Used on error and on a failed
/// result handoff after caller cancellation; successful output retains the state.
pub(super) fn release_candidates_for_worker(candidates: CompactCandidates) {
    let owner = candidates.reservation.owner.clone();
    let (values, reservation) = candidates.into_parts();
    drop(values);
    drop(reservation);
    #[cfg(test)]
    owner.after_workspace_release_for_test();
    #[cfg(not(test))]
    drop(owner);
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum CompactWorkspaceEvent {
    Scored(usize),
    WorkspaceReleased,
    WorkerReturned,
}

#[cfg(test)]
pub(super) struct CompactWorkspaceControl {
    pub(super) events: std::sync::mpsc::Receiver<CompactWorkspaceEvent>,
    pub(super) release: std::sync::mpsc::Sender<()>,
    pub(super) fail: Arc<std::sync::atomic::AtomicBool>,
}

#[cfg(test)]
#[derive(Clone)]
pub(super) struct CompactWorkspaceGate {
    events: std::sync::mpsc::Sender<CompactWorkspaceEvent>,
    release: Arc<std::sync::Mutex<std::sync::mpsc::Receiver<()>>>,
    fail: Arc<std::sync::atomic::AtomicBool>,
}

#[cfg(test)]
impl CompactWorkspaceGate {
    pub(super) fn channel() -> (Self, CompactWorkspaceControl) {
        let (events, event_receiver) = std::sync::mpsc::channel();
        let (release, release_receiver) = std::sync::mpsc::channel();
        let fail = Arc::new(std::sync::atomic::AtomicBool::new(false));
        (
            Self {
                events,
                release: Arc::new(std::sync::Mutex::new(release_receiver)),
                fail: fail.clone(),
            },
            CompactWorkspaceControl {
                events: event_receiver,
                release,
                fail,
            },
        )
    }

    fn wait(&self, event: CompactWorkspaceEvent) {
        self.announce(event);
        self.release.lock().unwrap().recv().unwrap();
    }

    fn complete(&self, event: CompactWorkspaceEvent, fail: bool) -> bool {
        self.wait(event);
        fail
    }

    fn announce(&self, event: CompactWorkspaceEvent) {
        self.events.send(event).unwrap();
    }
}

#[cfg(test)]
mod layout_tests {
    use super::*;

    #[test]
    fn candidate_charge_tracks_compact_candidate_layout() {
        assert!(
            size_of::<CompactCandidate>() <= 72,
            "expected CompactCandidate <= 72 bytes, got {}",
            size_of::<CompactCandidate>()
        );
        let one = candidate_charge(1).expect("candidate_charge(1) should succeed");
        assert!(one >= size_of::<CompactCandidate>() + s3v_filter::MAX_ID_BYTES);
    }
}
