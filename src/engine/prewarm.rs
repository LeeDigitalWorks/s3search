use crate::model::IndexId;
use std::{collections::HashMap, num::NonZeroUsize, sync::Arc};

const PREWARM_EPOCH_CACHE_ENTRIES: usize = 4_096;

struct PrewarmFlight {
    epoch: u64,
    generation: u64,
    abort: Option<tokio::task::AbortHandle>,
    #[cfg(test)]
    done: tokio::sync::watch::Receiver<bool>,
}

struct PrewarmState {
    epochs: lru::LruCache<IndexId, u64>,
    epoch_floor: u64,
    next_epoch: u64,
    in_flight: HashMap<IndexId, PrewarmFlight>,
}

impl Default for PrewarmState {
    fn default() -> Self {
        Self {
            epochs: lru::LruCache::new(
                NonZeroUsize::new(PREWARM_EPOCH_CACHE_ENTRIES)
                    .expect("prewarm epoch cache entry cap must be non-zero"),
            ),
            epoch_floor: 0,
            next_epoch: 1,
            in_flight: HashMap::new(),
        }
    }
}

impl PrewarmState {
    fn epoch_of(&self, id: &IndexId) -> u64 {
        self.epochs.peek(id).copied().unwrap_or(self.epoch_floor)
    }

    fn bump_index(&mut self, id: &IndexId) -> u64 {
        let epoch = self.next_epoch;
        self.next_epoch = self.next_epoch.saturating_add(1);
        if let Some((_, evicted_epoch)) = self.epochs.push(id.clone(), epoch) {
            self.epoch_floor = self.epoch_floor.max(evicted_epoch);
        }
        epoch
    }

    fn bump_tenant(&mut self, tenant: &str) {
        let epoch = self.next_epoch;
        self.next_epoch = self.next_epoch.saturating_add(1);
        let matching: Vec<IndexId> = self
            .epochs
            .iter()
            .filter(|(id, _)| id.tenant == tenant)
            .map(|(id, _)| id.clone())
            .collect();
        for id in matching {
            self.epochs.pop(&id);
        }
        self.epoch_floor = self.epoch_floor.max(epoch);
    }

    fn bump_all(&mut self) {
        let epoch = self.next_epoch;
        self.next_epoch = self.next_epoch.saturating_add(1);
        self.epochs.clear();
        self.epoch_floor = self.epoch_floor.max(epoch);
    }
}

#[derive(Default)]
pub(super) struct PrewarmTracker {
    state: std::sync::Mutex<PrewarmState>,
}

pub(super) struct PrewarmFlightGuard {
    tracker: Arc<PrewarmTracker>,
    id: IndexId,
    epoch: u64,
    #[cfg(test)]
    done_tx: tokio::sync::watch::Sender<bool>,
}

impl Drop for PrewarmFlightGuard {
    fn drop(&mut self) {
        self.tracker.finish(&self.id, self.epoch);
        #[cfg(test)]
        let _ = self.done_tx.send(true);
    }
}

impl PrewarmTracker {
    pub(super) fn begin(
        self: &Arc<Self>,
        id: &IndexId,
        generation: u64,
    ) -> Option<(u64, PrewarmFlightGuard)> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(active) = state.in_flight.get(id)
            && active.generation >= generation
        {
            return None;
        }
        if let Some(previous) = state.in_flight.remove(id)
            && let Some(abort) = previous.abort
        {
            abort.abort();
        }
        let epoch = state.bump_index(id);
        #[cfg(test)]
        let (done_tx, done) = tokio::sync::watch::channel(false);
        state.in_flight.insert(
            id.clone(),
            PrewarmFlight {
                epoch,
                generation,
                abort: None,
                #[cfg(test)]
                done,
            },
        );
        Some((
            epoch,
            PrewarmFlightGuard {
                tracker: Arc::clone(self),
                id: id.clone(),
                epoch,
                #[cfg(test)]
                done_tx,
            },
        ))
    }

    pub(super) fn attach_abort(&self, id: &IndexId, epoch: u64, abort: tokio::task::AbortHandle) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.epoch_of(id) != epoch {
            abort.abort();
            return;
        }
        if let Some(flight) = state.in_flight.get_mut(id)
            && flight.epoch == epoch
        {
            flight.abort = Some(abort);
        }
    }

    pub(super) fn is_current(&self, id: &IndexId, epoch: u64) -> bool {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .epoch_of(id)
            == epoch
    }

    pub(super) fn finish(&self, id: &IndexId, epoch: u64) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state
            .in_flight
            .get(id)
            .is_some_and(|flight| flight.epoch == epoch)
        {
            state.in_flight.remove(id);
        }
    }

    pub(super) fn invalidate_index(&self, id: &IndexId) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.bump_index(id);
        if let Some(flight) = state.in_flight.remove(id)
            && let Some(abort) = flight.abort
        {
            abort.abort();
        }
    }

    pub(super) fn invalidate_tenant(&self, tenant: &str) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.bump_tenant(tenant);
        let matching: Vec<IndexId> = state
            .in_flight
            .keys()
            .filter(|id| id.tenant == tenant)
            .cloned()
            .collect();
        for id in matching {
            if let Some(flight) = state.in_flight.remove(&id)
                && let Some(abort) = flight.abort
            {
                abort.abort();
            }
        }
    }

    pub(super) fn invalidate_all(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.bump_all();
        for (_, flight) in state.in_flight.drain() {
            if let Some(abort) = flight.abort {
                abort.abort();
            }
        }
    }

    #[cfg(test)]
    pub(super) fn flight_done(&self, id: &IndexId) -> Option<tokio::sync::watch::Receiver<bool>> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .in_flight
            .get(id)
            .map(|flight| flight.done.clone())
    }

    #[cfg(test)]
    pub(super) fn active_count(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .in_flight
            .len()
    }
}

#[derive(Default)]
pub(super) struct PrewarmLifecycle(Arc<PrewarmTracker>);

impl std::ops::Deref for PrewarmLifecycle {
    type Target = Arc<PrewarmTracker>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Drop for PrewarmLifecycle {
    fn drop(&mut self) {
        self.0.invalidate_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epochs_stay_bounded_with_monotonic_floor_under_index_churn() {
        let tracker = Arc::new(PrewarmTracker::default());
        let first_id = IndexId {
            tenant: "tenant-a".into(),
            index: "idx-first".into(),
        };
        let (first_epoch, first_guard) = tracker.begin(&first_id, 1).unwrap();
        drop(first_guard);
        assert!(tracker.is_current(&first_id, first_epoch));

        let survivor_id = IndexId {
            tenant: "tenant-b".into(),
            index: "idx-survivor".into(),
        };
        let mut survivor_epoch = 0;

        for i in 0..(PREWARM_EPOCH_CACHE_ENTRIES + 512) {
            let id = if i == PREWARM_EPOCH_CACHE_ENTRIES + 511 {
                survivor_id.clone()
            } else {
                IndexId {
                    tenant: "tenant-a".into(),
                    index: format!("idx-{i}"),
                }
            };
            let (epoch, guard) = tracker.begin(&id, 1).unwrap();
            if id == survivor_id {
                survivor_epoch = epoch;
            }
            drop(guard);
        }

        {
            let state = tracker.state.lock().unwrap();
            assert_eq!(state.epochs.len(), PREWARM_EPOCH_CACHE_ENTRIES);
            assert!(state.epoch_floor > first_epoch);
        }
        assert!(!tracker.is_current(&first_id, first_epoch));
        assert!(tracker.is_current(&survivor_id, survivor_epoch));

        tracker.invalidate_tenant("tenant-a");
        assert!(tracker.is_current(&survivor_id, survivor_epoch));

        let evicted_epoch = {
            let state = tracker.state.lock().unwrap();
            state.epoch_floor
        };
        tracker.invalidate_tenant("tenant-b");
        assert!(!tracker.is_current(&survivor_id, survivor_epoch));
        {
            let state = tracker.state.lock().unwrap();
            assert!(state.epoch_floor > evicted_epoch);
        }

        let (fresh_epoch, fresh_guard) = tracker.begin(&survivor_id, 2).unwrap();
        drop(fresh_guard);
        assert!(tracker.is_current(&survivor_id, fresh_epoch));
        tracker.invalidate_all();
        assert!(!tracker.is_current(&survivor_id, fresh_epoch));
        assert_eq!(tracker.state.lock().unwrap().epochs.len(), 0);
    }

    #[test]
    fn finish_and_flight_guard_drop_survive_poisoned_mutex() {
        let tracker = Arc::new(PrewarmTracker::default());
        let id1 = IndexId {
            tenant: "t".into(),
            index: "i1".into(),
        };
        let id2 = IndexId {
            tenant: "t".into(),
            index: "i2".into(),
        };
        let (_e1, guard1) = tracker.begin(&id1, 1).unwrap();
        let (e2, guard2) = tracker.begin(&id2, 1).unwrap();
        std::mem::forget(guard2);

        let tracker_clone = Arc::clone(&tracker);
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _lock = tracker_clone.state.lock().unwrap();
            panic!("poison prewarm tracker");
        }));

        drop(guard1);
        tracker.finish(&id2, e2);
        assert_eq!(tracker.active_count(), 0);
    }
}
