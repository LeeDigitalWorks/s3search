//! Logical ownership of live, privately shared decoded WAL-batch values.
//!
//! The charge is the stored object's declared byte length, not decoder allocation
//! or RSS. Each value owns one reservation behind its private Arc; cache/query
//! clones neither add a second charge nor release ownership while another clone
//! remains. Input bytes, decode/transient allocations, replayed maps, returned
//! records, CPU, cache-resident estimates and other query scratch are separate.
//! This grants no snapshot, key, Root, publication or deletion authority.
use super::{
    SnapshotObserver,
    decoded_value_budget::{DecodedValueOwnership, SharedDecodedValueBudget},
};
use crate::{QueryError as Error, Result};
use s3v_proto::WalBatch;
use std::ops::Deref;
use std::sync::Arc;
use tokio::sync::OwnedSemaphorePermit;

pub const DEFAULT_WAL_BATCH_BUDGET_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_WAL_BATCH_BUDGET_BYTES: usize = 4 * 1024 * 1024 * 1024;
pub(super) const WAL_BATCH_BUDGET_ERROR: &str = "decoded WAL batch bytes";

#[derive(Clone)]
pub struct SharedWalBatchBudget {
    pub(super) fetch_width: usize,
    owner: DecodedValueOwnership,
    observer: Arc<dyn SnapshotObserver>,
    #[cfg(test)]
    replay_gate: Option<ReplayGate>,
}

pub(super) struct BudgetedWalBatch {
    batch: WalBatch,
    _reservation: WalBatchReservation,
}

impl BudgetedWalBatch {
    pub(super) fn reserved_by(&self, owner: &SharedWalBatchBudget) -> bool {
        self._reservation.owner.shares_budget_with(owner)
    }

    pub(super) fn batch(&self) -> &WalBatch {
        &self.batch
    }
}

impl Deref for BudgetedWalBatch {
    type Target = WalBatch;

    fn deref(&self) -> &Self::Target {
        &self.batch
    }
}

pub struct WalBatchReservation {
    owner: SharedWalBatchBudget,
    permit: Option<OwnedSemaphorePermit>,
    bytes: i64,
}

impl std::fmt::Debug for WalBatchReservation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WalBatchReservation")
            .field("bytes", &self.bytes)
            .field("has_permit", &self.permit.is_some())
            .finish()
    }
}

impl WalBatchReservation {
    pub fn absorb(&mut self, mut other: Self) {
        assert!(self.owner.shares_budget_with(&other.owner));
        match (&mut self.permit, other.permit.take()) {
            (Some(left), Some(right)) => left.merge(right),
            (None, Some(right)) => self.permit = Some(right),
            (_, None) => {}
        }
        self.bytes = self.bytes.saturating_add(other.bytes);
        other.bytes = 0;
    }

    pub fn shrink_to(&mut self, new_bytes: u64) {
        let target = i64::try_from(new_bytes).unwrap_or(i64::MAX);
        if target >= self.bytes {
            return;
        }
        let diff = (self.bytes - target) as usize;
        if diff == 0 {
            return;
        }
        if let Some(permit) = self.permit.as_mut()
            && let Some(surplus) = permit.split(diff)
        {
            drop(surplus);
            self.bytes -= diff as i64;
            self.owner
                .observer
                .adjust_decoded_wal_batch_reserved(-(diff as i64));
        }
        if self.bytes == 0 {
            drop(self.permit.take());
        }
    }

    pub fn bytes(&self) -> u64 {
        self.bytes.max(0) as u64
    }
}

impl SharedWalBatchBudget {
    pub fn new(observer: Arc<dyn SnapshotObserver>) -> Self {
        Self::with_capacity(DEFAULT_WAL_BATCH_BUDGET_BYTES, observer)
            .expect("default decoded WAL batch limit is valid")
    }

    pub fn with_capacity(
        capacity_bytes: usize,
        observer: Arc<dyn SnapshotObserver>,
    ) -> Result<Self> {
        if !(1..=MAX_WAL_BATCH_BUDGET_BYTES).contains(&capacity_bytes) {
            return Err(Error::Invalid(
                "decoded WAL batch budget must be 1 byte..4 GiB".into(),
            ));
        }
        observer.set_decoded_wal_batch_gauge("capacity_bytes", capacity_bytes);
        Ok(Self {
            fetch_width: 1,
            owner: DecodedValueOwnership::independent(capacity_bytes),
            observer,
            #[cfg(test)]
            replay_gate: None,
        })
    }

    /// Attach an explicitly co-configured shared owner. Per-type admission and
    /// exact reservation deltas remain separate; its independent capacity is zero.
    pub fn with_shared_budget(
        owner: Arc<SharedDecodedValueBudget>,
        observer: Arc<dyn SnapshotObserver>,
    ) -> Self {
        observer.set_decoded_wal_batch_gauge("capacity_bytes", 0);
        Self {
            fetch_width: 1,
            owner: DecodedValueOwnership::Shared(owner),
            observer,
            #[cfg(test)]
            replay_gate: None,
        }
    }

    /// Per-read prefetch bound. All reads still use the store's shared permits.
    pub fn with_fetch_width(mut self, width: usize) -> Result<Self> {
        if !(1..=4).contains(&width) {
            return Err(Error::Invalid("WAL fetch width must be 1..=4".into()));
        }
        self.fetch_width = width;
        Ok(self)
    }

    fn try_acquire_reservation_quiet(&self, bytes: u64) -> Option<WalBatchReservation> {
        let permit = self.owner.try_acquire(bytes)?;
        let reserved = permit.num_permits();
        self.observer
            .adjust_decoded_wal_batch_reserved(reserved as i64);
        self.observer.observe_decoded_wal_batch("admitted");
        Some(WalBatchReservation {
            owner: self.clone(),
            permit: Some(permit),
            bytes: reserved as i64,
        })
    }

    pub(super) fn try_retain_quiet(
        &self,
        batch: WalBatch,
        bytes: u64,
    ) -> std::result::Result<BudgetedWalBatch, WalBatch> {
        match self.try_acquire_reservation_quiet(bytes) {
            Some(reservation) => Ok(BudgetedWalBatch {
                batch,
                _reservation: reservation,
            }),
            None => Err(batch),
        }
    }

    pub(super) fn record_rejected(&self) -> Error {
        self.observer.observe_decoded_wal_batch("rejected");
        Error::Capacity(WAL_BATCH_BUDGET_ERROR.into())
    }

    fn acquire_reservation(&self, bytes: u64) -> Result<WalBatchReservation> {
        self.try_acquire_reservation_quiet(bytes)
            .ok_or_else(|| self.record_rejected())
    }

    pub fn try_reserve_bytes(&self, bytes: u64) -> Result<WalBatchReservation> {
        self.reserve_transient_bytes(bytes)
    }

    pub(super) fn reserve_transient_bytes(&self, bytes: u64) -> Result<WalBatchReservation> {
        if bytes == 0 {
            return Ok(WalBatchReservation {
                owner: self.clone(),
                permit: None,
                bytes: 0,
            });
        }
        self.acquire_reservation(bytes)
    }

    pub(super) fn retain(&self, batch: WalBatch, bytes: u64) -> Result<BudgetedWalBatch> {
        let reservation = self.acquire_reservation(bytes)?;
        Ok(BudgetedWalBatch {
            batch,
            _reservation: reservation,
        })
    }

    /// The independent limit, or the whole shared limit when one is attached.
    pub fn capacity_bytes(&self) -> usize {
        self.owner.capacity_bytes()
    }

    /// Live charged bytes for this owner. For a shared owner this includes the
    /// other type's live values, making it the replacement/coordination fence.
    pub fn reserved_bytes(&self) -> usize {
        self.owner.reserved_bytes()
    }

    pub fn has_shared_budget(&self) -> bool {
        self.owner.is_shared()
    }

    pub fn shares_decoded_value_budget(&self, owner: &SharedDecodedValueBudget) -> bool {
        matches!(
            &self.owner,
            DecodedValueOwnership::Shared(current) if current.shares_with(owner)
        )
    }

    pub fn shares_budget_with(&self, other: &Self) -> bool {
        self.owner.shares_owner_with(&other.owner)
    }

    #[cfg(test)]
    pub(super) fn set_replay_gate(&mut self, gate: ReplayGate) {
        self.replay_gate = Some(gate);
    }

    #[cfg(test)]
    pub(super) fn complete_replay_for_test<T>(&self, result: Result<T>) -> Result<T> {
        if let Some(ref gate) = self.replay_gate {
            gate.wait(ReplayEvent::Completed);
            if gate.fail.load(std::sync::atomic::Ordering::SeqCst) {
                return Err(Error::Dependency("injected WAL replay failure".into()));
            }
        }
        result
    }

    #[cfg(test)]
    pub(super) fn after_batch_drop_for_test(&self) {
        if let Some(ref gate) = self.replay_gate {
            gate.wait(ReplayEvent::BatchesReleased);
        }
    }
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ReplayEvent {
    Completed,
    BatchesReleased,
}

#[cfg(test)]
pub(super) struct ReplayControl {
    pub(super) events: std::sync::mpsc::Receiver<ReplayEvent>,
    pub(super) release: std::sync::mpsc::Sender<()>,
    pub(super) fail: Arc<std::sync::atomic::AtomicBool>,
}

#[cfg(test)]
#[derive(Clone)]
pub(super) struct ReplayGate {
    events: std::sync::mpsc::Sender<ReplayEvent>,
    release: Arc<std::sync::Mutex<std::sync::mpsc::Receiver<()>>>,
    fail: Arc<std::sync::atomic::AtomicBool>,
}

#[cfg(test)]
impl ReplayGate {
    pub(super) fn channel() -> (Self, ReplayControl) {
        let (events, event_receiver) = std::sync::mpsc::channel();
        let (release, release_receiver) = std::sync::mpsc::channel();
        let fail = Arc::new(std::sync::atomic::AtomicBool::new(false));
        (
            Self {
                events,
                release: Arc::new(std::sync::Mutex::new(release_receiver)),
                fail: fail.clone(),
            },
            ReplayControl {
                events: event_receiver,
                release,
                fail,
            },
        )
    }

    fn wait(&self, event: ReplayEvent) {
        self.events.send(event).unwrap();
        self.release.lock().unwrap().recv().unwrap();
    }
}

impl Drop for WalBatchReservation {
    fn drop(&mut self) {
        drop(self.permit.take());
        self.owner
            .observer
            .adjust_decoded_wal_batch_reserved(-self.bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};

    fn batch() -> WalBatch {
        WalBatch {
            format_version: 1,
            index: s3v_proto::IndexId {
                tenant: "synthetic".into(),
                index: "batch".into(),
            },
            schema_version: 1,
            request_id: "request".into(),
            mutations: Vec::new(),
        }
    }

    #[derive(Default)]
    struct Observer {
        capacity: AtomicUsize,
        reserved: AtomicI64,
        admitted: AtomicUsize,
        rejected: AtomicUsize,
    }

    impl SnapshotObserver for Observer {
        fn observe_checkpoint_load(&self, _: &'static str) {}
        fn observe_centroid_page_lookup(&self, _: bool) {}
        fn observe_centroid_page_read(&self, _: usize) {}
        fn observe_compact_page_read(&self, _: &'static str) {}
        fn observe_filtered_page_lookup(&self, _: bool) {}
        fn observe_centroid_query_route(&self, _: &'static str) {}
        fn set_decoded_wal_batch_gauge(&self, kind: &'static str, value: usize) {
            assert_eq!(kind, "capacity_bytes");
            self.capacity.store(value, Ordering::SeqCst);
        }
        fn adjust_decoded_wal_batch_reserved(&self, delta: i64) {
            self.reserved.fetch_add(delta, Ordering::SeqCst);
        }
        fn observe_decoded_wal_batch(&self, outcome: &'static str) {
            match outcome {
                "admitted" => self.admitted.fetch_add(1, Ordering::SeqCst),
                "rejected" => self.rejected.fetch_add(1, Ordering::SeqCst),
                _ => unreachable!(),
            };
        }
    }

    #[test]
    fn reservations_are_bounded_and_release_exactly_once() {
        let observer = Arc::new(Observer::default());
        for capacity in [0, MAX_WAL_BATCH_BUDGET_BYTES + 1, usize::MAX] {
            assert!(SharedWalBatchBudget::with_capacity(capacity, observer.clone()).is_err());
        }
        let budget = SharedWalBatchBudget::with_capacity(12, observer.clone()).unwrap();
        assert!(budget.shares_budget_with(&budget.clone()));
        assert_eq!(budget.capacity_bytes(), 12);
        assert_eq!(observer.capacity.load(Ordering::SeqCst), 12);
        let first = Arc::new(budget.retain(batch(), 6).unwrap());
        let shared = Arc::clone(&first);
        assert_eq!(budget.reserved_bytes(), 6);
        assert!(matches!(
            budget.retain(batch(), 7),
            Err(Error::Capacity(message)) if message == WAL_BATCH_BUDGET_ERROR
        ));
        assert!(budget.retain(batch(), u64::MAX).is_err());
        drop(first);
        assert_eq!(budget.reserved_bytes(), 6);
        drop(shared);
        assert_eq!(budget.reserved_bytes(), 0);
        assert_eq!(observer.reserved.load(Ordering::SeqCst), 0);
        assert_eq!(observer.admitted.load(Ordering::SeqCst), 1);
        assert_eq!(observer.rejected.load(Ordering::SeqCst), 2);
        assert!(budget.retain(batch(), 0).is_ok());
        assert_eq!(budget.reserved_bytes(), 0);
    }
}
