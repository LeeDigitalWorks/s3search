use crate::model::IndexId;
use std::{collections::HashMap, sync::Arc};

struct PrewarmFlight {
    epoch: u64,
    generation: u64,
    abort: Option<tokio::task::AbortHandle>,
    #[cfg(test)]
    done: tokio::sync::watch::Receiver<bool>,
}

#[derive(Default)]
struct PrewarmState {
    epochs: HashMap<IndexId, u64>,
    in_flight: HashMap<IndexId, PrewarmFlight>,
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
        let mut state = self.state.lock().expect("prewarm tracker lock");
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
        let next_epoch = state.epochs.entry(id.clone()).or_insert(0);
        *next_epoch += 1;
        let epoch = *next_epoch;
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
        let mut state = self.state.lock().expect("prewarm tracker lock");
        if state.epochs.get(id) != Some(&epoch) {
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
            .expect("prewarm tracker lock")
            .epochs
            .get(id)
            == Some(&epoch)
    }

    pub(super) fn finish(&self, id: &IndexId, epoch: u64) {
        let mut state = self.state.lock().expect("prewarm tracker lock");
        if state
            .in_flight
            .get(id)
            .is_some_and(|flight| flight.epoch == epoch)
        {
            state.in_flight.remove(id);
        }
    }

    pub(super) fn invalidate_index(&self, id: &IndexId) {
        let mut state = self.state.lock().expect("prewarm tracker lock");
        let next_epoch = state.epochs.entry(id.clone()).or_insert(0);
        *next_epoch += 1;
        if let Some(flight) = state.in_flight.remove(id)
            && let Some(abort) = flight.abort
        {
            abort.abort();
        }
    }

    pub(super) fn invalidate_tenant(&self, tenant: &str) {
        let mut state = self.state.lock().expect("prewarm tracker lock");
        for (id, epoch) in state.epochs.iter_mut() {
            if id.tenant == tenant {
                *epoch += 1;
            }
        }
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
        let mut state = self.state.lock().expect("prewarm tracker lock");
        for epoch in state.epochs.values_mut() {
            *epoch += 1;
        }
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
            .expect("prewarm tracker lock")
            .in_flight
            .get(id)
            .map(|flight| flight.done.clone())
    }

    #[cfg(test)]
    pub(super) fn active_count(&self) -> usize {
        self.state
            .lock()
            .expect("prewarm tracker lock")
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
