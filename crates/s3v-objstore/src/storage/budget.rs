use super::{
    AdmissionRefusal, CheckpointAdmissionSample, Error, Result, StorageObserver,
    admission_trace::{AdmissionTrace, Tracked},
    cpu_owner_label,
};
use futures::StreamExt;
use std::{
    collections::HashMap,
    sync::{Arc, RwLock, Weak},
};
use tokio::sync::{Mutex, Semaphore};

/// Outcomes of a top-level active immutable-I/O acquisition, not a whole blob operation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ImmutableIoWaitOutcome {
    Acquired,
    Deadline,
    Cancelled,
    Closed,
}

impl ImmutableIoWaitOutcome {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Acquired => "acquired",
            Self::Deadline => "deadline",
            Self::Cancelled => "cancelled",
            Self::Closed => "closed",
        }
    }
}

#[derive(Default)]
pub(super) struct ImmutableIoWaitObservation {
    // Weak observation avoids a Budget -> Metrics -> Collector -> Budget cycle.
    observer: RwLock<Option<Weak<dyn StorageObserver>>>,
}

impl std::fmt::Debug for ImmutableIoWaitObservation {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("ImmutableIoWaitObservation")
    }
}

impl ImmutableIoWaitObservation {
    fn attach<O>(&self, observer: &Arc<O>)
    where
        O: StorageObserver + 'static,
    {
        let observer: Arc<dyn StorageObserver> = observer.clone();
        if let Ok(mut attached) = self.observer.write() {
            *attached = Some(Arc::downgrade(&observer));
        }
    }

    fn observer(&self) -> Option<Arc<dyn StorageObserver>> {
        self.observer.read().ok()?.as_ref()?.upgrade()
    }
}

pub(super) struct ActiveIoWait {
    observer: Option<Arc<dyn StorageObserver>>,
    started: tokio::time::Instant,
    finished: bool,
}

impl ActiveIoWait {
    pub(super) fn new(observation: &Arc<ImmutableIoWaitObservation>) -> Self {
        Self {
            observer: observation.observer(),
            started: tokio::time::Instant::now(),
            finished: false,
        }
    }

    pub(super) fn finish(mut self, outcome: ImmutableIoWaitOutcome) {
        self.finished = true;
        self.observe(outcome);
    }

    fn observe(&self, outcome: ImmutableIoWaitOutcome) {
        if let Some(observer) = &self.observer {
            observer.observe_immutable_io_active_wait(outcome, self.started.elapsed());
        }
    }
}

impl Drop for ActiveIoWait {
    fn drop(&mut self) {
        if !self.finished {
            self.observe(ImmutableIoWaitOutcome::Cancelled);
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum ActiveAcquireError {
    Deadline,
    Closed,
}

impl ActiveAcquireError {
    pub(crate) fn into_error(self, deadline_error: impl FnOnce() -> Error) -> Error {
        match self {
            Self::Deadline => deadline_error(),
            Self::Closed => Error::Dependency("storage is closed".into()),
        }
    }
}

/// Shared active and queued-admission ownership for immutable-object I/O.
///
/// This excludes the separate conditional-operation owner. Raw native-inventory
/// listings and readiness HEADs join only with explicit raw-read sharing; other
/// raw cleanup is not folded into that option. Cloning shares permits; it does
/// not multiply capacity or establish mixed-load fairness.
#[derive(Clone, Debug)]
pub struct ImmutableIoBudget {
    pub(super) active: Arc<Semaphore>,
    pub(super) pending: Arc<Semaphore>,
    pub(super) background_pending: Option<Arc<Semaphore>>,
    pub(super) query_pending: Option<Arc<Semaphore>>,
    pub(super) checkpoint_pending: Option<Arc<CheckpointWalReserve>>,
    pub(super) snapshot_waiters: Arc<Semaphore>,
    pub(super) checkpoint_waiter: Option<Arc<Semaphore>>,
    pub(super) capacity: (usize, usize),
    pub(super) raw_read_sharing: bool,
    pub(super) admission_trace: AdmissionTrace,
    pub(super) wait_observation: Arc<ImmutableIoWaitObservation>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PendingLane {
    Background,
    Query,
    Priority,
}

pub(super) fn current_pending_lane() -> PendingLane {
    match cpu_owner_label() {
        "checkpoint_build" | "cleanup" | "indexing_visit" => PendingLane::Background,
        "hot_query" | "quiet_query" => PendingLane::Query,
        _ => PendingLane::Priority,
    }
}

pub(crate) struct PendingPermit {
    // Drop `_pending` before `_lane` so shared capacity frees in reverse of acquisition order.
    pub(super) _pending: tokio::sync::OwnedSemaphorePermit,
    pub(super) _lane: Option<tokio::sync::OwnedSemaphorePermit>,
}

pub(super) fn try_lane_pending(
    background_pending: &Option<Arc<Semaphore>>,
    query_pending: &Option<Arc<Semaphore>>,
) -> std::result::Result<Option<tokio::sync::OwnedSemaphorePermit>, ()> {
    match current_pending_lane() {
        PendingLane::Background => match background_pending {
            Some(lane) => lane.clone().try_acquire_owned().map(Some).map_err(|_| ()),
            None => Ok(None),
        },
        PendingLane::Query => match query_pending {
            Some(lane) => lane.clone().try_acquire_owned().map(Some).map_err(|_| ()),
            None => Ok(None),
        },
        PendingLane::Priority => Ok(None),
    }
}

#[derive(Debug)]
pub(super) struct CheckpointWalReserve {
    pub(super) permit: Arc<Semaphore>,
    pub(super) grants: std::sync::atomic::AtomicU64,
    pub(super) general_full_at_grant: std::sync::atomic::AtomicU64,
}

impl Default for ImmutableIoBudget {
    fn default() -> Self {
        Self::with_concurrency(Self::DEFAULT_CONCURRENCY)
            .expect("valid default storage concurrency")
    }
}

impl ImmutableIoBudget {
    pub const DEFAULT_CONCURRENCY: usize = 8;
    pub const MAX_CONCURRENCY: usize = 256;

    pub fn with_concurrency(concurrency: usize) -> Result<Self> {
        Self::with_checkpoint_wal_reserve(concurrency, false)
    }

    pub fn with_checkpoint_wal_reserve(concurrency: usize, reserve: bool) -> Result<Self> {
        if !(1..=Self::MAX_CONCURRENCY).contains(&concurrency) {
            return Err(Error::Invalid("storage concurrency must be 1..=256".into()));
        }
        let (background_pending, query_pending) = if concurrency >= 4 {
            (
                Some(Arc::new(Semaphore::new((concurrency / 4).max(2)))),
                Some(Arc::new(Semaphore::new(concurrency))),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            active: Arc::new(Semaphore::new(concurrency)),
            pending: Arc::new(Semaphore::new(concurrency * 2 - usize::from(reserve))),
            background_pending,
            query_pending,
            checkpoint_pending: reserve.then(|| {
                Arc::new(CheckpointWalReserve {
                    permit: Arc::new(Semaphore::new(1)),
                    grants: 0.into(),
                    general_full_at_grant: 0.into(),
                })
            }),
            snapshot_waiters: Arc::new(Semaphore::new(2)),
            checkpoint_waiter: None,
            capacity: (concurrency, concurrency * 2),
            raw_read_sharing: false,
            admission_trace: Default::default(),
            wait_observation: Arc::new(ImmutableIoWaitObservation::default()),
        })
    }

    /// Split the existing two pending-admission waiters between ordinary reads
    /// and checkpoint work. All operations still acquire the same pending and
    /// active permits. A waiter never reserves provider capacity while idle.
    pub fn with_bounded_checkpoint_admission(concurrency: usize) -> Result<Self> {
        let mut budget = Self::with_concurrency(concurrency)?;
        budget.snapshot_waiters = Arc::new(Semaphore::new(1));
        budget.checkpoint_waiter = Some(Arc::new(Semaphore::new(1)));
        Ok(budget)
    }

    pub fn take_checkpoint_admission_samples(&self) -> (Vec<CheckpointAdmissionSample>, usize) {
        self.admission_trace.take_checkpoint_samples()
    }

    /// Configured (active, pending) logical permit counts, not network,
    /// memory, or disk capacity. Live owner availability is sampled separately.
    pub fn capacity(&self) -> (usize, usize) {
        self.capacity
    }

    /// Select this owner explicitly for raw native-inventory listings and
    /// readiness HEADs. This is immutable configuration copied into attached
    /// adapters, not a runtime toggle or an additional independent permit pool.
    /// Conditional coordination, startup-probe cleanup and retirement deletion
    /// retain their existing admission contracts.
    pub fn with_raw_read_sharing(mut self, enabled: bool) -> Self {
        self.raw_read_sharing = enabled;
        self
    }

    /// Enable bounded holder samples on immutable adapter admission refusals.
    pub fn with_admission_trace(mut self) -> Self {
        self.admission_trace = AdmissionTrace::enabled();
        self
    }

    pub fn admission_refusals(&self) -> Option<(Vec<AdmissionRefusal>, usize)> {
        self.admission_trace.snapshot()
    }

    pub fn includes_raw_reads(&self) -> bool {
        self.raw_read_sharing
    }

    /// Attach weak acquisition observation. The caller retains the strong
    /// observer reference, so metrics cannot keep an entire resource owner alive.
    /// Clones and adapters that share the budget share this observation slot.
    pub fn with_io_wait_observer<O>(self, observer: &Arc<O>) -> Self
    where
        O: StorageObserver + 'static,
    {
        self.attach_io_wait_observer(observer);
        self
    }

    #[doc(hidden)]
    pub fn attach_io_wait_observer<O>(&self, observer: &Arc<O>)
    where
        O: StorageObserver + 'static,
    {
        self.wait_observation.attach(observer);
    }

    pub fn active_owner(&self) -> Arc<Semaphore> {
        self.active.clone()
    }

    pub fn available_pending(&self) -> usize {
        self.pending.available_permits()
            + self
                .checkpoint_pending
                .as_ref()
                .map_or(0, |s| s.permit.available_permits())
    }

    /// Grants and the subset sampled with no ordinary pending permit free.
    pub fn checkpoint_wal_grants(&self) -> (u64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        self.checkpoint_pending.as_ref().map_or((0, 0), |r| {
            (
                r.grants.load(Relaxed),
                r.general_full_at_grant.load(Relaxed),
            )
        })
    }

    /// Shared general-purpose admission. A reserved checkpoint permit, when
    /// configured, is accessible only inside the WAL GET path.
    pub fn pending_owner(&self) -> Arc<Semaphore> {
        self.pending.clone()
    }

    pub(crate) fn try_owned_pending(&self) -> Result<Tracked<PendingPermit>> {
        let record_refusal = || {
            self.admission_trace.refused(|| {
                (
                    self.capacity.1 - self.available_pending(),
                    self.capacity.0 - self.active.available_permits(),
                )
            });
            Error::Capacity("storage pending operation limit".into())
        };
        let lane = try_lane_pending(&self.background_pending, &self.query_pending)
            .map_err(|()| record_refusal())?;
        let pending = self
            .pending
            .clone()
            .try_acquire_owned()
            .map_err(|_| record_refusal())?;
        Ok(self.admission_trace.pending(PendingPermit {
            _pending: pending,
            _lane: lane,
        }))
    }

    pub fn shares_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.active, &other.active) && Arc::ptr_eq(&self.pending, &other.pending)
    }

    /// Own active capability across provider work or a returned stream. A list
    /// leaves its deadline to the enclosing inventory operation; readiness and
    /// startup-probe cleanup pass their existing bounded deadline. Weak
    /// observation and cancellation match the borrowed acquisition helper.
    pub(crate) async fn acquire_owned_active_at(
        &self,
        deadline: Option<tokio::time::Instant>,
    ) -> std::result::Result<Tracked<tokio::sync::OwnedSemaphorePermit>, ActiveAcquireError> {
        let acquiring = self.admission_trace.acquiring_active();
        let wait = ActiveIoWait::new(&self.wait_observation);
        let acquisition = self.active.clone().acquire_owned();
        let acquired = if let Some(deadline) = deadline {
            match tokio::time::timeout_at(deadline, acquisition).await {
                Ok(result) => result.map_err(|_| ActiveAcquireError::Closed),
                Err(_) => Err(ActiveAcquireError::Deadline),
            }
        } else {
            acquisition.await.map_err(|_| ActiveAcquireError::Closed)
        };
        match acquired {
            Ok(permit) => {
                wait.finish(ImmutableIoWaitOutcome::Acquired);
                Ok(AdmissionTrace::acquired(permit, acquiring))
            }
            Err(error) => {
                wait.finish(match error {
                    ActiveAcquireError::Deadline => ImmutableIoWaitOutcome::Deadline,
                    ActiveAcquireError::Closed => ImmutableIoWaitOutcome::Closed,
                });
                Err(error)
            }
        }
    }
}

// A returned listing must release its provider stream before these guards.
// BoxStream is already pinned; permits and the stream are movable for poll_next.
pub(super) struct AdmittedRawReadList {
    pub(super) stream:
        futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>,
    pub(super) _active: Tracked<tokio::sync::OwnedSemaphorePermit>,
    pub(super) _pending: Tracked<PendingPermit>,
}

impl Unpin for AdmittedRawReadList {}

impl futures::Stream for AdmittedRawReadList {
    type Item = object_store::Result<object_store::ObjectMeta>;

    fn poll_next(
        self: std::pin::Pin<&mut Self>,
        context: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        self.get_mut().stream.poll_next_unpin(context)
    }
}

/// Weak-referenced per-key mutex table serializing operations on identical object paths
/// while allowing distinct keys to run concurrently up to `ImmutableIoBudget`.
#[derive(Default)]
pub(super) struct KeyLocks {
    entries: std::sync::Mutex<HashMap<String, Weak<Mutex<()>>>>,
}

pub(super) struct KeyLock {
    locks: Arc<KeyLocks>,
    key: String,
    pub(super) lock: Arc<Mutex<()>>,
}

impl KeyLocks {
    pub(super) fn acquire(self: &Arc<Self>, key: &str) -> KeyLock {
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if entries.len() > 64 {
            entries.retain(|_, weak| weak.strong_count() > 0);
        }
        let lock = entries.get(key).and_then(Weak::upgrade).unwrap_or_else(|| {
            let created = Arc::new(Mutex::new(()));
            entries.insert(key.to_owned(), Arc::downgrade(&created));
            created
        });
        KeyLock {
            locks: Arc::clone(self),
            key: key.to_owned(),
            lock,
        }
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.entries.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

impl KeyLock {
    pub(super) fn mutex(&self) -> &Mutex<()> {
        &self.lock
    }
}

impl Drop for KeyLock {
    fn drop(&mut self) {
        let mut entries = self.locks.entries.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(weak) = entries.get(&self.key)
            && std::ptr::eq(weak.as_ptr(), Arc::as_ptr(&self.lock))
            && Arc::strong_count(&self.lock) == 1
        {
            entries.remove(&self.key);
        }
    }
}
