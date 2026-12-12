//! Bound foreground mutations for an index before claiming engine capacity.
use crate::model::IndexId;
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, Weak},
    time::Duration,
};
use tokio::sync::{Semaphore, SemaphorePermit};

const ACTIVE_WRITES: usize = 2;
pub(crate) const DEFAULT_INDEX_WRITE_WAIT_MS: usize = 250;
pub(crate) const MAX_INDEX_WRITE_WAIT_MS: usize = 2_000;

pub(super) struct WriteAdmission {
    lanes: Mutex<BTreeMap<IndexId, Weak<WriteLane>>>,
    wait: Duration,
}

impl Default for WriteAdmission {
    fn default() -> Self {
        Self::with_wait(Duration::from_millis(DEFAULT_INDEX_WRITE_WAIT_MS as u64))
    }
}

impl WriteAdmission {
    pub(super) fn with_wait(wait: Duration) -> Self {
        Self {
            lanes: Mutex::default(),
            wait,
        }
    }

    pub(super) fn lane(&self, index: &IndexId) -> Arc<WriteLane> {
        let mut lanes = self.lanes.lock().expect("write admission map");
        if let Some(lane) = lanes.get(index).and_then(Weak::upgrade) {
            return lane;
        }
        // The enclosing API bounds simultaneous requests. Inactive index IDs
        // are discarded on insertion, including after a cancelled request.
        lanes.retain(|_, lane| lane.strong_count() != 0);
        let lane = Arc::new(WriteLane {
            queue: super::group_commit::IndexQueue::default(),
            slots: Semaphore::new(ACTIVE_WRITES + 1),
            writers: Semaphore::new(ACTIVE_WRITES),
            wait: self.wait,
        });
        lanes.insert(index.clone(), Arc::downgrade(&lane));
        lane
    }
}

pub(super) struct WriteLane {
    pub(super) queue: super::group_commit::IndexQueue,
    slots: Semaphore,
    writers: Semaphore,
    pub(super) wait: Duration,
}

impl WriteLane {
    pub(super) async fn enter(
        &self,
    ) -> Result<(SemaphorePermit<'_>, SemaphorePermit<'_>), &'static str> {
        // Allow one waiter beyond the active writes for this index.
        let slot = self.slots.try_acquire().map_err(|_| "queue_full")?;
        let writer = tokio::time::timeout(self.wait, self.writers.acquire())
            .await
            .map_err(|_| "wait_timeout")?
            .expect("index write permits are never closed");
        Ok((slot, writer))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(start_paused = true)]
    async fn hot_index_bounds_waiters_and_releases_cancelled_and_expired_slots() {
        let admission = WriteAdmission::default();
        let id = IndexId {
            tenant: "busy".into(),
            index: "points".into(),
        };
        let lane = admission.lane(&id);
        let active = lane.enter().await.unwrap();
        let second = lane.enter().await.unwrap();
        let other = admission.lane(&IndexId {
            tenant: "quiet".into(),
            ..id.clone()
        });
        let _independent = other.enter().await.unwrap();

        let same_lane = admission.lane(&id);
        let mut waiting = Box::pin(same_lane.enter());
        assert!(futures::poll!(waiting.as_mut()).is_pending());
        assert_eq!(lane.enter().await.unwrap_err(), "queue_full");
        drop(waiting);
        let started = tokio::time::Instant::now();
        assert_eq!(lane.enter().await.unwrap_err(), "wait_timeout");
        assert!((250..=251).contains(&started.elapsed().as_millis()));
        let mut waiting = Box::pin(lane.enter());
        assert!(futures::poll!(waiting.as_mut()).is_pending());
        drop(active);
        drop(second);
        let _next = waiting.await.unwrap();
    }

    #[tokio::test(start_paused = true)]
    async fn rollout_wait_allows_slow_writer_without_expanding_queue_or_blocking_other_tenant() {
        let admission = WriteAdmission::with_wait(Duration::from_millis(2_000));
        let id = IndexId {
            tenant: "busy".into(),
            index: "points".into(),
        };
        let lane = admission.lane(&id);
        let first = lane.enter().await.unwrap();
        let second = lane.enter().await.unwrap();
        let mut waiting = Box::pin(lane.enter());
        assert!(futures::poll!(waiting.as_mut()).is_pending());
        tokio::time::advance(Duration::from_secs(1)).await;
        assert!(futures::poll!(waiting.as_mut()).is_pending());
        assert_eq!(lane.enter().await.unwrap_err(), "queue_full");
        let other = admission.lane(&IndexId {
            tenant: "quiet".into(),
            ..id
        });
        let _independent = other.enter().await.unwrap();
        drop(first);
        let _third = waiting.await.unwrap();
        let started = tokio::time::Instant::now();
        assert_eq!(lane.enter().await.unwrap_err(), "wait_timeout");
        assert!((2_000..=2_001).contains(&started.elapsed().as_millis()));
        drop(second);
        let _next = lane.enter().await.unwrap();
    }
}
