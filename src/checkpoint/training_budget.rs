//! Upfront logical ownership of explicit centroid-training array allowances.
//!
//! Covers named sample and working-array element payloads during checkpoint
//! planning. Input records, canonical/directory pages, retained centers/keys,
//! sorting/container overhead and other allocations are excluded. This is not
//! checkpoint RAM/RSS, an aggregate process memory budget, or authority.
use crate::{Error, Result, metrics::Metrics};
use std::sync::Arc;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

pub(crate) const DEFAULT_TRAINING_BUDGET_BYTES: u64 = 8 * 1024 * 1024;
pub(crate) const MAX_TRAINING_BUDGET_BYTES: u64 = 4 * 1024 * 1024 * 1024;
pub(crate) const TRAINING_BUDGET_ERROR: &str = "build centroid training bytes";

#[derive(Clone)]
pub(crate) struct BuildCentroidTrainingBudget {
    permits: Arc<Semaphore>,
    metrics: Arc<Metrics>,
    capacity_bytes: u64,
    #[cfg(test)]
    worker_gate: Option<TrainingGate>,
}

pub(crate) struct TrainingReservation {
    permit: Option<OwnedSemaphorePermit>,
    bytes: usize,
    metrics: Arc<Metrics>,
}

impl BuildCentroidTrainingBudget {
    pub(crate) fn new(capacity_bytes: u64, metrics: Arc<Metrics>) -> Result<Self> {
        if !(1..=MAX_TRAINING_BUDGET_BYTES).contains(&capacity_bytes) {
            return Err(Error::Invalid(
                "centroid training budget must be 1 byte..4 GiB".into(),
            ));
        }
        let permits = usize::try_from(capacity_bytes)
            .map_err(|_| Error::Invalid("centroid training budget exceeds this platform".into()))?;
        metrics.set_build_training_gauge("capacity_bytes", capacity_bytes);
        Ok(Self {
            permits: Arc::new(Semaphore::new(permits)),
            metrics,
            capacity_bytes,
            #[cfg(test)]
            worker_gate: None,
        })
    }

    pub(crate) fn try_reserve(&self, bytes: usize) -> Result<TrainingReservation> {
        let permit = u32::try_from(bytes)
            .ok()
            .and_then(|bytes| self.permits.clone().try_acquire_many_owned(bytes).ok());
        let Some(permit) = permit else {
            self.metrics.observe_build_training_reservation("rejected");
            return Err(Error::Capacity(TRAINING_BUDGET_ERROR.into()));
        };
        self.metrics.observe_build_training_reservation("admitted");
        self.metrics
            .adjust_build_training_reserved(i64::try_from(bytes).expect("u32-backed permits"));
        Ok(TrainingReservation {
            permit: Some(permit),
            bytes,
            metrics: self.metrics.clone(),
        })
    }

    /// Compute the checked layout and take one planning-worker reservation
    /// before any Centroids::build allocation. The guard must remain in the
    /// worker, not in an upload or publication authority position.
    pub(crate) fn reserve_worker(
        &self,
        record_count: usize,
        dimension: usize,
    ) -> Result<TrainingReservation> {
        let bytes = s3v_index::training_charge(record_count, dimension).map_err(Error::from)?;
        let reservation = self.try_reserve(bytes)?;
        #[cfg(test)]
        if let Some(ref gate) = self.worker_gate {
            gate.wait(TrainingWorkerEvent::Reserved);
        }
        Ok(reservation)
    }

    pub(crate) fn capacity_bytes(&self) -> u64 {
        self.capacity_bytes
    }

    pub(crate) fn available_bytes(&self) -> usize {
        self.permits.available_permits()
    }

    #[cfg(test)]
    pub(crate) fn shares_budget_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.permits, &other.permits)
    }

    #[cfg(test)]
    pub(crate) fn set_worker_gate(&mut self, gate: TrainingGate) {
        self.worker_gate = Some(gate);
    }

    #[cfg(test)]
    pub(crate) fn fail_worker_for_test(&self) {
        self.worker_gate.as_ref().unwrap().fail_worker();
    }

    #[cfg(test)]
    pub(crate) fn complete_worker_for_test<T>(&self, result: Result<T>) -> Result<T> {
        if let Some(ref gate) = self.worker_gate {
            // The caller has already run the real planner and still owns both
            // its training reservation and CPU permit at this boundary.
            gate.wait(TrainingWorkerEvent::Planned);
            if gate.fail_worker.load(std::sync::atomic::Ordering::SeqCst) {
                return Err(Error::Dependency("injected training worker failure".into()));
            }
        }
        result
    }

    #[cfg(test)]
    pub(crate) fn after_reservation_for_test(&self) {
        if let Some(ref gate) = self.worker_gate {
            gate.wait(TrainingWorkerEvent::ReservationReleased);
        }
    }
}

impl Drop for TrainingReservation {
    fn drop(&mut self) {
        drop(self.permit.take());
        self.metrics
            .adjust_build_training_reserved(-(self.bytes as i64));
    }
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TrainingWorkerEvent {
    Reserved,
    Planned,
    ReservationReleased,
}

#[cfg(test)]
pub(crate) struct TrainingGateControl {
    pub(crate) events: std::sync::mpsc::Receiver<TrainingWorkerEvent>,
    pub(crate) release: std::sync::mpsc::Sender<()>,
}

#[cfg(test)]
#[derive(Clone)]
pub(crate) struct TrainingGate {
    events: std::sync::mpsc::Sender<TrainingWorkerEvent>,
    release: Arc<std::sync::Mutex<std::sync::mpsc::Receiver<()>>>,
    fail_worker: Arc<std::sync::atomic::AtomicBool>,
}

#[cfg(test)]
impl TrainingGate {
    pub(crate) fn channel() -> (Self, TrainingGateControl) {
        let (events_tx, events_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        (
            Self {
                events: events_tx,
                release: Arc::new(std::sync::Mutex::new(release_rx)),
                fail_worker: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            },
            TrainingGateControl {
                events: events_rx,
                release: release_tx,
            },
        )
    }

    pub(crate) fn fail_worker(&self) {
        self.fail_worker
            .store(true, std::sync::atomic::Ordering::SeqCst);
    }

    fn wait(&self, event: TrainingWorkerEvent) {
        self.events.send(event).unwrap();
        self.release.lock().unwrap().recv().unwrap();
    }
}

#[cfg(test)]
impl Default for BuildCentroidTrainingBudget {
    fn default() -> Self {
        Self::new(DEFAULT_TRAINING_BUDGET_BYTES, Default::default()).unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reservations_are_bounded_and_release_exactly_once_with_fixed_metrics() {
        let metrics = Arc::new(Metrics::default());
        for capacity in [0, MAX_TRAINING_BUDGET_BYTES + 1, u64::MAX] {
            assert!(BuildCentroidTrainingBudget::new(capacity, metrics.clone()).is_err());
        }
        let capacity = s3v_index::training_charge(1024, 256).unwrap();
        let budget = BuildCentroidTrainingBudget::new(capacity as u64, metrics.clone()).unwrap();
        let first = budget.reserve_worker(1024, 256).unwrap();
        assert_eq!(budget.available_bytes(), 0);
        assert!(matches!(
            budget.try_reserve(1),
            Err(Error::Capacity(message)) if message == TRAINING_BUDGET_ERROR
        ));
        assert!(budget.try_reserve(usize::MAX).is_err());
        drop(first);
        assert_eq!(budget.available_bytes(), capacity);
        assert!(budget.shares_budget_with(&budget.clone()));
        let text = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
        for expected in [
            format!(
                "s3search_build_centroid_training_bytes{{kind=\"capacity_bytes\"}} {capacity}\n"
            ),
            "s3search_build_centroid_training_bytes{kind=\"reserved_bytes\"} 0\n".into(),
            "s3search_build_centroid_training_reservations_total{outcome=\"admitted\"} 1\n".into(),
            "s3search_build_centroid_training_reservations_total{outcome=\"rejected\"} 2\n".into(),
        ] {
            assert!(text.contains(&expected), "missing metric: {expected}");
        }
        assert!(!text.contains("tenant="));
        assert_eq!(budget.capacity_bytes(), capacity as u64);
    }
}

#[cfg(test)]
mod worker_tests;
