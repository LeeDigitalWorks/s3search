//! Request-scoped samples of actual semaphore ownership. The guard travels with
//! the permit into the blocking worker, which may outlive the request future.
use crate::Result;
use serde::Serialize;
use std::{
    cell::Cell,
    future::Future,
    hash::{BuildHasher, RandomState},
    sync::{
        Arc, LazyLock,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

const MAX_HOLDS: u32 = 64;

#[derive(Serialize)]
pub struct ReadCpuEvent {
    pub event: &'static str,
    pub cpu_scope: u64,
    pub pool: u64,
    pub stage: &'static str,
    pub start_ns: u64,
    pub end_ns: u64,
}

type Emit = fn(ReadCpuEvent);

struct Scope {
    id: u64,
    holds: Cell<u32>,
    emit: Emit,
}

tokio::task_local! { static SCOPE: Scope; }

pub async fn with_read_cpu_trace<F: Future>(emit: Emit, future: F) -> (F::Output, u64) {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let result = SCOPE
        .scope(
            Scope {
                id,
                holds: Cell::new(0),
                emit,
            },
            future,
        )
        .await;
    (result, id)
}

pub(super) fn now_ns() -> u64 {
    static START: LazyLock<Instant> = LazyLock::new(Instant::now);
    START.elapsed().as_nanos() as u64
}

pub(super) fn pool_id(cpu: &Arc<Semaphore>) -> u64 {
    static HASH: LazyLock<RandomState> = LazyLock::new(RandomState::new);
    HASH.hash_one(Arc::as_ptr(cpu))
}

#[derive(Clone, Copy)]
pub(super) struct Attempt {
    scope: u64,
    pool: u64,
    stage: &'static str,
    start: u64,
    emit: Emit,
}

impl Attempt {
    pub(super) fn current(cpu: &Arc<Semaphore>, stage: &'static str) -> Option<Self> {
        SCOPE
            .try_with(|scope| {
                // Process-local, opaque identity. Only overlapping lifetimes are compared.
                Self {
                    scope: scope.id,
                    pool: pool_id(cpu),
                    stage,
                    start: now_ns(),
                    emit: scope.emit,
                }
            })
            .ok()
    }

    fn event(self, event: &'static str, end: u64) -> ReadCpuEvent {
        ReadCpuEvent {
            event,
            cpu_scope: self.scope,
            pool: self.pool,
            stage: self.stage,
            start_ns: self.start,
            end_ns: end,
        }
    }

    pub(super) fn finish(
        attempt: Option<Self>,
        result: Result<(
            OwnedSemaphorePermit,
            Option<super::cpu_fairness::TenantCpuSlot>,
        )>,
        stage: &'static str,
    ) -> Result<ReadCpuPermit> {
        let Some(mut sample) = attempt else {
            return result.map(|(permit, tenant)| ReadCpuPermit {
                permit: Some(super::checkpoint_cpu_trace::Permit::track(
                    permit,
                    stage,
                    super::checkpoint_cpu_trace::read_owner,
                )),
                _tenant: tenant,
                sample: None,
            });
        };
        let now = now_ns();
        match result {
            Ok((permit, tenant)) => {
                let record = SCOPE.with(|scope| {
                    let n = scope.holds.get();
                    if n < MAX_HOLDS {
                        scope.holds.set(n + 1);
                        true
                    } else {
                        false
                    }
                });
                sample.start = now;
                Ok(ReadCpuPermit {
                    permit: Some(super::checkpoint_cpu_trace::Permit::track(
                        permit,
                        stage,
                        super::checkpoint_cpu_trace::read_owner,
                    )),
                    _tenant: tenant,
                    sample: record.then_some(sample),
                })
            }
            Err(error) => {
                (sample.emit)(sample.event("read_cpu_refusal", now));
                Err(error)
            }
        }
    }
}

pub struct ReadCpuPermit {
    permit: Option<super::checkpoint_cpu_trace::Permit>,
    // Field drop order releases the global semaphore permit BEFORE the per-tenant fair slot.
    _tenant: Option<super::cpu_fairness::TenantCpuSlot>,
    sample: Option<Attempt>,
}

impl Drop for ReadCpuPermit {
    fn drop(&mut self) {
        if let Some(sample) = self.sample {
            let end = now_ns();
            drop(self.permit.take());
            (sample.emit)(sample.event("read_cpu_hold", end));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use tokio::sync::oneshot;

    #[tokio::test]
    async fn cancelled_read_still_attributes_blocking_cpu_owner() {
        static EVENTS: Mutex<Vec<ReadCpuEvent>> = Mutex::new(Vec::new());
        fn record(event: ReadCpuEvent) {
            EVENTS.lock().unwrap().push(event);
        }
        let cpu = Arc::new(Semaphore::new(1));
        let other = cpu.clone();
        let (started, ready) = oneshot::channel();
        let (release, wait) = std::sync::mpsc::channel();
        let (dropped, done) = oneshot::channel();
        let task = tokio::spawn(with_read_cpu_trace(record, async move {
            let permit = super::super::materialized_read_cpu_permit(other, None, "wal_replay")
                .await
                .unwrap();
            tokio::task::spawn_blocking(move || {
                let _ = started.send(());
                wait.recv().unwrap();
                drop(permit);
                let _ = dropped.send(());
            })
            .await
            .unwrap();
        }));
        ready.await.unwrap();
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        let (refused, requester) = with_read_cpu_trace(
            record,
            super::super::materialized_read_cpu_permit(cpu.clone(), None, "exact_scoring"),
        )
        .await;
        assert!(refused.is_err());
        assert_eq!(cpu.available_permits(), 0);
        release.send(()).unwrap();
        done.await.unwrap();
        assert_eq!(cpu.available_permits(), 1);
        let events = EVENTS.lock().unwrap();
        let [refusal, holder] = events.as_slice() else {
            panic!("expected one refusal and one hold");
        };
        assert_eq!(
            (refusal.event, holder.event),
            ("read_cpu_refusal", "read_cpu_hold")
        );
        assert_eq!(refusal.cpu_scope, requester);
        assert_ne!(holder.cpu_scope, requester);
        assert_eq!(holder.pool, refusal.pool);
        assert!(holder.start_ns <= refusal.start_ns && refusal.end_ns <= holder.end_ns);
    }
}
