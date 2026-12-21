use super::{Error, Result, WalKey, read_cache::FastBuildHasher, wal_batch_budget};
use std::{
    collections::HashMap,
    hash::Hash,
    sync::{
        Arc, Mutex, Weak,
        atomic::{
            AtomicU64,
            Ordering::{Relaxed, Release},
        },
    },
    time::Duration,
};
use tokio::sync::{OnceCell, Semaphore};

type Loads<K, T> =
    Mutex<HashMap<K, Weak<OnceCell<std::result::Result<T, SharedFlightError>>>, FastBuildHasher>>;
type WalFlightLoads = Mutex<HashMap<WalKey, Weak<OnceCell<Arc<bytes::Bytes>>>, FastBuildHasher>>;

#[derive(Clone)]
enum SharedFlightError {
    Invalid(String),
    Corrupt(String),
    Capacity(String),
    Dependency(String),
    Backend(Arc<dyn std::error::Error + Send + Sync>),
}

impl SharedFlightError {
    fn from_error(err: &Error) -> Self {
        match err {
            Error::Invalid(msg) => Self::Invalid(msg.clone()),
            Error::Corrupt(msg) => Self::Corrupt(msg.clone()),
            Error::Capacity(msg) => Self::Capacity(msg.clone()),
            Error::Dependency(msg) => Self::Dependency(msg.clone()),
            Error::Json(err) => Self::Corrupt(err.to_string()),
            Error::Index(err) => match err {
                s3v_index::Error::Invalid(msg) => Self::Invalid(msg.clone()),
                s3v_index::Error::Capacity(msg) => Self::Capacity(msg.clone()),
                s3v_index::Error::Corrupt(msg) => Self::Corrupt(msg.clone()),
                s3v_index::Error::Json(err) => Self::Corrupt(err.to_string()),
                s3v_index::Error::Format(err) => Self::Corrupt(err.to_string()),
            },
            Error::Backend(src) => Self::Backend(Arc::clone(src)),
        }
    }

    fn to_error(&self) -> Error {
        match self {
            Self::Invalid(msg) => Error::Invalid(msg.clone()),
            Self::Corrupt(msg) => Error::Corrupt(msg.clone()),
            Self::Capacity(msg) => Error::Capacity(msg.clone()),
            Self::Dependency(msg) => Error::Dependency(msg.clone()),
            Self::Backend(src) => Error::Backend(Arc::clone(src)),
        }
    }
}

// Size for multi-shard query fanout + concurrent clients (shards x L0/rerank fanout)
// while underlying `centroid_reads` and `ImmutableIoBudget` enforce storage backpressure.
const DEFAULT_FLIGHT_PARTICIPANTS: usize = 4_096;
const DEFAULT_FLIGHT_WAITER_TIMEOUT: Duration = Duration::from_secs(15);

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FlightTelemetrySnapshot {
    pub overlaps: u64,
    pub overflows: u64,
    pub timeouts: u64,
    pub active_waiters: u64,
    pub peak_waiters: u64,
}

#[derive(Default)]
struct FlightTelemetry {
    overlaps: AtomicU64,
    overflows: AtomicU64,
    timeouts: Arc<AtomicU64>,
    active_waiters: AtomicU64,
    peak_waiters: AtomicU64,
}

#[cfg(test)]
impl FlightTelemetry {
    fn snapshot(&self) -> FlightTelemetrySnapshot {
        FlightTelemetrySnapshot {
            overlaps: self.overlaps.load(Relaxed),
            overflows: self.overflows.load(Relaxed),
            timeouts: self.timeouts.load(Relaxed),
            active_waiters: self.active_waiters.load(Relaxed),
            peak_waiters: self.peak_waiters.load(Relaxed),
        }
    }
}

struct ActiveWaiterGuard<'a>(&'a FlightTelemetry);

impl Drop for ActiveWaiterGuard<'_> {
    fn drop(&mut self) {
        self.0.active_waiters.fetch_sub(1, Relaxed);
    }
}

pub(super) struct CoalescedLoads<K, T> {
    pub(super) participants: Arc<Semaphore>,
    loads: Loads<K, T>,
    waiter_timeout: Duration,
    telemetry: FlightTelemetry,
    #[cfg(test)]
    overlap_notify: tokio::sync::Notify,
}

impl<K, T> Default for CoalescedLoads<K, T> {
    fn default() -> Self {
        Self::new(DEFAULT_FLIGHT_PARTICIPANTS, DEFAULT_FLIGHT_WAITER_TIMEOUT)
    }
}

impl<K, T> CoalescedLoads<K, T> {
    pub(super) fn new(max_participants: usize, waiter_timeout: Duration) -> Self {
        Self {
            participants: Arc::new(Semaphore::new(max_participants.max(1))),
            loads: Mutex::default(),
            waiter_timeout,
            telemetry: FlightTelemetry::default(),
            #[cfg(test)]
            overlap_notify: tokio::sync::Notify::new(),
        }
    }

    pub(super) fn timeouts_handle(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.telemetry.timeouts)
    }

    #[cfg(test)]
    pub(super) fn telemetry(&self) -> FlightTelemetrySnapshot {
        self.telemetry.snapshot()
    }

    #[cfg(test)]
    pub(super) async fn wait_for_overlaps(&self, target: u64) {
        loop {
            let notified = self.overlap_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self
                .telemetry
                .overlaps
                .load(std::sync::atomic::Ordering::Acquire)
                >= target
            {
                return;
            }
            notified.await;
        }
    }
}

pub(super) struct FlightLease<T> {
    _flight: Arc<OnceCell<std::result::Result<T, SharedFlightError>>>,
    _permit: tokio::sync::OwnedSemaphorePermit,
}

impl<T> FlightLease<T> {
    pub(super) fn value(&self) -> Option<&T> {
        self._flight.get().and_then(|res| res.as_ref().ok())
    }
}

impl<K: Eq + Hash + Clone, T: Clone> CoalescedLoads<K, T> {
    pub(super) fn get_or_init<'a>(
        &'a self,
        key: K,
        on_overlap: impl FnOnce() + 'a,
        init: impl std::future::Future<Output = Result<T>> + 'a,
    ) -> impl std::future::Future<Output = Result<T>> + 'a {
        self.get_or_init_observed(key, on_overlap, |_| {}, init)
    }

    pub(super) fn get_or_init_observed<'a>(
        &'a self,
        key: K,
        on_overlap: impl FnOnce() + 'a,
        on_flight_error: impl FnOnce(&Error) + 'a,
        init: impl std::future::Future<Output = Result<T>> + 'a,
    ) -> impl std::future::Future<Output = Result<T>> + 'a {
        self.get_or_init_mapped(key, on_overlap, on_flight_error, init, |(value, _)| value)
    }

    pub(super) fn get_or_init_retained<'a>(
        &'a self,
        key: K,
        on_overlap: impl FnOnce() + 'a,
        on_flight_error: impl FnOnce(&Error) + 'a,
        init: impl std::future::Future<Output = Result<T>> + 'a,
    ) -> impl std::future::Future<Output = Result<(T, FlightLease<T>)>> + 'a {
        self.get_or_init_mapped(key, on_overlap, on_flight_error, init, |pair| pair)
    }

    async fn get_or_init_mapped<R>(
        &self,
        key: K,
        on_overlap: impl FnOnce(),
        on_flight_error: impl FnOnce(&Error),
        init: impl std::future::Future<Output = Result<T>>,
        map: impl FnOnce((T, FlightLease<T>)) -> R,
    ) -> Result<R> {
        let Ok(permit) = Arc::clone(&self.participants).try_acquire_owned() else {
            self.telemetry.overflows.fetch_add(1, Relaxed);
            let err = Error::Capacity("shared checkpoint load participant limit exceeded".into());
            on_flight_error(&err);
            return Err(err);
        };
        let (flight, overlap) = checkpoint_flight(&self.loads, key);
        let mut leader_error: Option<Error> = None;
        let shared_init = || async {
            match init.await {
                Ok(value) => Ok(value),
                Err(err) => {
                    let shared = SharedFlightError::from_error(&err);
                    leader_error = Some(err);
                    Err(shared)
                }
            }
        };
        if overlap {
            on_overlap();
            self.telemetry.overlaps.fetch_add(1, Release);
            #[cfg(test)]
            self.overlap_notify.notify_waiters();
            let active = self.telemetry.active_waiters.fetch_add(1, Relaxed) + 1;
            self.telemetry.peak_waiters.fetch_max(active, Relaxed);
            let _waiter = ActiveWaiterGuard(&self.telemetry);
            return match tokio::time::timeout(self.waiter_timeout, flight.get_or_init(shared_init))
                .await
            {
                Ok(Ok(value)) => Ok(map((
                    value.clone(),
                    FlightLease {
                        _flight: flight,
                        _permit: permit,
                    },
                ))),
                Ok(Err(shared)) => Err(leader_error.unwrap_or_else(|| shared.to_error())),
                Err(_) => {
                    self.telemetry.timeouts.fetch_add(1, Relaxed);
                    let err =
                        Error::Capacity("shared checkpoint load waiter timeout exceeded".into());
                    on_flight_error(&err);
                    Err(err)
                }
            };
        }
        match flight.get_or_init(shared_init).await {
            Ok(value) => Ok(map((
                value.clone(),
                FlightLease {
                    _flight: flight,
                    _permit: permit,
                },
            ))),
            Err(shared) => Err(leader_error.unwrap_or_else(|| shared.to_error())),
        }
    }
}

fn checkpoint_flight<K: Eq + Hash, T>(
    loads: &Loads<K, T>,
    key: K,
) -> (
    Arc<OnceCell<std::result::Result<T, SharedFlightError>>>,
    bool,
) {
    let mut loads = loads.lock().expect("checkpoint loads");
    if loads.len() >= 32 {
        loads.retain(|_, flight| flight.strong_count() != 0);
    }
    let entry = loads.entry(key).or_default();
    if let Some(flight) = entry.upgrade() {
        (flight, true)
    } else {
        let flight = Arc::new(OnceCell::new());
        *entry = Arc::downgrade(&flight);
        (flight, false)
    }
}

fn wal_flight(loads: &WalFlightLoads, key: WalKey) -> Arc<OnceCell<Arc<bytes::Bytes>>> {
    let mut loads = loads.lock().expect("wal loads");
    if loads.len() >= 32 {
        loads.retain(|_, flight| flight.strong_count() != 0);
    }
    let entry = loads.entry(key).or_default();
    if let Some(flight) = entry.upgrade() {
        flight
    } else {
        let flight = Arc::new(OnceCell::new());
        *entry = Arc::downgrade(&flight);
        flight
    }
}

// Participants include initializers and waiters. Overflow follows ordinary store admission.
pub(super) struct WalLoads {
    pub(super) participants: Semaphore,
    pub(super) loads: WalFlightLoads,
    pub(super) fetch_slots: Option<Semaphore>,
}

impl WalLoads {
    pub(super) async fn read(
        &self,
        key: &WalKey,
        fetch: impl Future<Output = Result<bytes::Bytes>>,
    ) -> Result<bytes::Bytes> {
        let Ok(_permit) = self.participants.try_acquire() else {
            // Overflow cannot add another waiter. It may use spare fetch capacity.
            let _slot = self
                .fetch_slots
                .as_ref()
                .map(|slots| slots.try_acquire())
                .transpose()
                .map_err(|_| Error::Capacity("WAL fetch admission".into()))?;
            return fetch.await;
        };
        let flight = wal_flight(&self.loads, key.clone());
        // OnceCell releases initialization on error or cancellation. A surviving
        // waiter can then issue its own authorized GET under its own deadline.
        let bytes = flight
            .get_or_try_init(|| async {
                // Only a flight initializer waits. Participants bound this queue;
                // the request deadline and cancellation cover both wait and GET.
                let _slot = match &self.fetch_slots {
                    Some(slots) => Some(
                        tokio::time::timeout(Duration::from_millis(50), slots.acquire())
                            .await
                            .map_err(|_| Error::Capacity("WAL fetch admission".into()))?
                            .expect("private WAL semaphore"),
                    ),
                    None => None,
                };
                fetch.await.map(Arc::new)
            })
            .await?;
        Ok(bytes.as_ref().clone())
    }
}

#[derive(Default)]
pub(super) struct LiveWalEntry {
    pub(super) batch: super::WeakTrackedArc<wal_batch_budget::BudgetedWalBatch>,
    pub(super) flight: Weak<VerifiedWalFlight>,
}

#[derive(Default)]
pub(super) struct VerifiedWalFlight {
    pub(super) payload: OnceCell<bytes::Bytes>,
    pub(super) batch: OnceCell<super::TrackedArc<wal_batch_budget::BudgetedWalBatch>>,
}

pub(super) struct WalFlightParticipant {
    pub(super) flight: Arc<VerifiedWalFlight>,
    pub(super) _permit: tokio::sync::OwnedSemaphorePermit,
}
