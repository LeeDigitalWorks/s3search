//! Core in-memory runtime state, cursor, and publication base reuse types for slots.
use super::*;
use tokio::time::Instant;

pub(in super::super) struct Loaded {
    pub(in super::super) id: IndexId,
    pub(in super::super) selected: crate::slot_claim::SelectedSlot,
    pub(super) root_bytes: Option<Bytes>,
    pub(in super::super) retirement_pages: Vec<ObjectRef>,
    pub(super) recovery: Option<SlotRecoveryProjection>,
    pub(in super::super) state: IndexState,
}

#[derive(Clone)]
pub(in super::super) struct UnsealedDirectSlot {
    pub(super) plan: SlotPlan,
    pub(super) object: ObjectRef,
}

pub(in super::super) struct CollapsedWriterState {
    pub(super) attempt: WriterAttempt,
    pub(super) base_loaded: Box<Loaded>,
    pub(super) next_slot: u64,
    pub(super) next_sequence: u64,
    pub(super) unsealed: Vec<UnsealedDirectSlot>,
    pub(super) unsealed_bytes: usize,
    pub(super) last_rollup: Instant,
}

#[derive(Clone)]
pub(in super::super) struct CachedPublishedBase {
    pub(super) control_bytes: Bytes,
    pub(super) cut_identity: SlotCutIdentity,
    pub(super) cut: SealedCut,
    pub(super) frontier: SlotFrontier,
    pub(super) next_slot: u64,
    pub(super) root_identity: SlotRootIdentity,
    pub(super) root_bytes: Bytes,
    pub(super) retirement_pages: Vec<ObjectRef>,
    pub(super) recovery: Option<SlotRecoveryProjection>,
    pub(super) state: IndexState,
}

impl Loaded {
    pub(super) fn observe_stage_depth(&self) {
        s3v_objstore::provider_timing::observe_stage_depth(|| {
            let watermark = self
                .state
                .manifest
                .as_ref()
                .map_or(0, |m| m.indexed_through);
            self.state
                .wal
                .iter()
                .filter(|w| w.token.last_sequence > watermark)
                .count()
        });
    }
}

#[derive(Default)]
pub(in super::super) struct ReplayedRecoveryHistory {
    pub(in super::super) released: BTreeMap<String, SlotRecoveryRecord>,
    pub(in super::super) latest: Option<(ObjectRef, SlotRecoveryHistoryPage)>,
    pub(in super::super) pages: Vec<(ObjectRef, SlotRecoveryHistoryPage)>,
}

pub(in super::super) fn creates_pending_tickets(
    before: &BTreeMap<String, crate::StoredTicket>,
    after: &BTreeMap<String, crate::StoredTicket>,
) -> bool {
    after.iter().any(|(id, candidate)| {
        !candidate.ticket.completed && before.get(id).is_none_or(|prior| prior.ticket.completed)
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in super::super) enum ObservationPurpose {
    Claim,
    Append,
}

pub(in super::super) struct DiscoveryCursor {
    pub(super) control_bytes: Bytes,
    pub(super) publisher: WriterAttempt,
    pub(super) base: CutBase,
    pub(super) admission: CutBase,
    pub(super) compaction_generation: u64,
    pub(super) purpose: ObservationPurpose,
    pub(super) members: Vec<CutMember>,
    pub(super) next_slot: u64,
    pub(super) next_sequence: u64,
    pub(super) own_fence: bool,
    pub(super) incoming: bool,
}

/// The content of a data slot has already passed physical read-back or
/// authenticated discovery during this append. Never persist this shortcut.
pub(in super::super) struct VerifiedDataSlot<'a> {
    pub(super) object: ObjectRef,
    pub(super) plan: &'a SlotPlan,
}

pub(in super::super) enum ObservedRecord {
    Data(SlotPlan),
    Fence(SlotFence),
}

impl From<SlotRecord> for ObservedRecord {
    fn from(record: SlotRecord) -> Self {
        match record {
            SlotRecord::Data(data) => Self::Data(data.plan),
            SlotRecord::Fence(fence) => Self::Fence(fence),
        }
    }
}

pub(in super::super) struct ObservationCandidate {
    pub(super) cut: SealedCut,
    pub(super) identity: SlotCutIdentity,
    pub(super) selects_incoming_fence: bool,
    pub(super) continuing: bool,
}

#[derive(Clone)]
pub(in super::super) struct ApiClaim {
    pub(super) predecessor: SlotAllocation,
    pub(super) attempt_id: String,
}

impl ApiClaim {
    pub(super) fn new(predecessor: SlotAllocation) -> Self {
        Self {
            predecessor,
            attempt_id: uuid::Uuid::new_v4().to_string(),
        }
    }
}

#[derive(Clone)]
pub(in super::super) struct FencedApiClaim {
    pub(super) owner: String,
    pub(super) fence_epoch: u64,
    pub(super) claim: ApiClaim,
}

// This optional experiment tracks only calls currently acquiring their append mutex.
#[derive(Default)]
pub(in super::super) struct WaitingAppends(std::sync::Mutex<BTreeMap<IndexId, usize>>);

impl WaitingAppends {
    pub(super) fn register<'a>(&'a self, id: &'a IndexId) -> AppendWait<'a> {
        *self
            .0
            .lock()
            .expect("append waiters")
            .entry(id.clone())
            .or_default() += 1;
        AppendWait(self, id)
    }

    pub(super) fn has_waiter(&self, id: &IndexId) -> bool {
        self.0.lock().expect("append waiters").contains_key(id)
    }
}

pub(in super::super) struct AppendWait<'a>(pub(super) &'a WaitingAppends, pub(super) &'a IndexId);

impl Drop for AppendWait<'_> {
    fn drop(&mut self) {
        let mut entries = self.0.0.lock().expect("append waiters");
        let count = entries.get_mut(self.1).expect("registered waiter");
        *count -= 1;
        if *count == 0 {
            entries.remove(self.1);
        }
    }
}

pub(in super::super) type IndexLocks = Mutex<BTreeMap<IndexId, Arc<Mutex<()>>>>;

tokio::task_local! {
    pub(super) static PUBLICATION_BASE: std::cell::RefCell<Option<(uuid::Uuid, Box<Loaded>)>>;
}

/// Retain at most one verified metadata projection for the physical publication.
pub async fn with_publication_base_reuse<T>(run: impl Future<Output = T>) -> T {
    PUBLICATION_BASE.scope(Default::default(), run).await
}
