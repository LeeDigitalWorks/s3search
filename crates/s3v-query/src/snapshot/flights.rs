use super::{Error, Result, WalKey, read_cache::FastBuildHasher, wal_batch_budget};
use std::{
    collections::HashMap,
    hash::Hash,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
    time::Duration,
};
use tokio::sync::{OnceCell, Semaphore};

type Loads<K, V> = Mutex<HashMap<K, Weak<OnceCell<Arc<V>>>, FastBuildHasher>>;

// Size for multi-shard query fanout + concurrent clients (shards x L0/rerank fanout)
// while underlying `centroid_reads` and `ImmutableIoBudget` enforce storage backpressure.
const DEFAULT_FLIGHT_PARTICIPANTS: usize = 4_096;
const DEFAULT_FLIGHT_WAITER_TIMEOUT: Duration = Duration::from_secs(10);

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
    timeouts: AtomicU64,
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

pub(super) struct CoalescedLoads<K, V> {
    pub(super) participants: Semaphore,
    loads: Loads<K, V>,
    waiter_timeout: Duration,
    telemetry: FlightTelemetry,
}

impl<K, V> Default for CoalescedLoads<K, V> {
    fn default() -> Self {
        Self::new(DEFAULT_FLIGHT_PARTICIPANTS, DEFAULT_FLIGHT_WAITER_TIMEOUT)
    }
}

impl<K, V> CoalescedLoads<K, V> {
    pub(super) fn new(max_participants: usize, waiter_timeout: Duration) -> Self {
        Self {
            participants: Semaphore::new(max_participants.max(1)),
            loads: Mutex::default(),
            waiter_timeout,
            telemetry: FlightTelemetry::default(),
        }
    }

    #[cfg(test)]
    pub(super) fn telemetry(&self) -> FlightTelemetrySnapshot {
        self.telemetry.snapshot()
    }
}

impl<K: Eq + Hash + Clone, V> CoalescedLoads<K, V> {
    pub(super) async fn get_or_init(
        &self,
        key: K,
        on_overlap: impl FnOnce(),
        init: impl std::future::Future<Output = Result<Arc<V>>>,
    ) -> Result<Arc<V>> {
        let Ok(_permit) = self.participants.try_acquire() else {
            self.telemetry.overflows.fetch_add(1, Relaxed);
            return Err(Error::Capacity(
                "shared checkpoint load participant limit exceeded".into(),
            ));
        };
        let (flight, overlap) = checkpoint_flight(&self.loads, key);
        if overlap {
            on_overlap();
            self.telemetry.overlaps.fetch_add(1, Relaxed);
            let active = self.telemetry.active_waiters.fetch_add(1, Relaxed) + 1;
            self.telemetry.peak_waiters.fetch_max(active, Relaxed);
            let _waiter = ActiveWaiterGuard(&self.telemetry);
            return match tokio::time::timeout(self.waiter_timeout, flight.get_or_try_init(|| init))
                .await
            {
                Ok(result) => result.map(Arc::clone),
                Err(_) => {
                    self.telemetry.timeouts.fetch_add(1, Relaxed);
                    Err(Error::Dependency(
                        "shared checkpoint load waiter timeout exceeded".into(),
                    ))
                }
            };
        }
        flight.get_or_try_init(|| init).await.map(Arc::clone)
    }
}

fn checkpoint_flight<K: Eq + Hash, V>(
    loads: &Loads<K, V>,
    key: K,
) -> (Arc<OnceCell<Arc<V>>>, bool) {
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

// Participants include initializers and waiters. Overflow follows ordinary store admission.
pub(super) struct WalLoads {
    pub(super) participants: Semaphore,
    pub(super) loads: Loads<WalKey, bytes::Bytes>,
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
        let (flight, _) = checkpoint_flight(&self.loads, key.clone());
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
    pub(super) batch: Weak<wal_batch_budget::BudgetedWalBatch>,
    pub(super) flight: Weak<VerifiedWalFlight>,
}

#[derive(Default)]
pub(super) struct VerifiedWalFlight {
    pub(super) payload: OnceCell<bytes::Bytes>,
    pub(super) batch: OnceCell<Arc<wal_batch_budget::BudgetedWalBatch>>,
}

pub(super) struct WalFlightParticipant {
    pub(super) flight: Arc<VerifiedWalFlight>,
    pub(super) _permit: tokio::sync::OwnedSemaphorePermit,
}
