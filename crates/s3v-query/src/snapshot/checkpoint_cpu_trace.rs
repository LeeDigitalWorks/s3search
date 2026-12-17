//! Bounded process-local ownership at checkpoint encryption contention. Ordinary
//! acquisitions log nothing. A sampled holder emits its release even when its
//! blocking worker outlives the request that scheduled it.
use super::read_cpu_trace::{now_ns, pool_id};
use futures::task::{ArcWake, AtomicWaker, waker_ref};
use serde::Serialize;
use std::future::{Future, poll_fn};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};
use std::task::Context;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

const MAX_TRACKED: usize = 128;
const MAX_SNAPSHOT: usize = 16;

pub fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED
        .get_or_init(|| std::env::var("S3SEARCH_CHECKPOINT_CPU_OWNER_TRACE").as_deref() == Ok("1"))
}

tokio::task_local! { static READ_OWNER: &'static str; }

pub fn with_read_owner<F: std::future::Future>(
    owner: &'static str,
    run: F,
) -> impl std::future::Future<Output = F::Output> {
    READ_OWNER.scope(owner, run)
}

pub(super) fn read_owner() -> &'static str {
    READ_OWNER
        .try_with(|owner| *owner)
        .unwrap_or("read_unclassified")
}

#[derive(Clone, Copy, Serialize)]
pub struct Holder {
    pub id: u64,
    pub stage: &'static str,
    pub owner: &'static str,
    pub start_ns: u64,
}

struct Active {
    pool: u64,
    holder: Holder,
    sampled: bool,
}

#[derive(Default)]
struct Registry {
    next: u64,
    active: Vec<Active>,
    waiters: Vec<QueuedWaiter>,
    waiter_registration_bypasses: u64,
}
static REGISTRY: LazyLock<Mutex<Registry>> = LazyLock::new(Default::default);

// Observe notifications on the semaphore acquisition future itself. A wake is
// distinct from a successful return. Record any repoll that still found it pending.
struct GrantWake {
    at_ns: AtomicU64,
    caller: AtomicWaker,
}

impl ArcWake for GrantWake {
    fn wake_by_ref(arc: &Arc<Self>) {
        // Permit::drop can trigger this notification while holding REGISTRY.
        // Never take that lock in this callback.
        let _ =
            arc.at_ns
                .compare_exchange(0, now_ns().max(1), Ordering::Release, Ordering::Relaxed);
        arc.caller.wake();
    }
}

struct QueuedWaiter {
    id: u64,
    pool: u64,
    owner: &'static str,
    stage: &'static str,
    wake: Arc<GrantWake>,
    sampled: bool,
}

#[derive(Clone, Serialize)]
pub struct WokenWaiter {
    pub id: u64,
    pub owner: &'static str,
    pub stage: &'static str,
    pub woken_ns: u64,
}

struct WaitRegistration {
    id: u64,
    outcome: &'static str,
    pending_after_wake: bool,
}

impl Drop for WaitRegistration {
    fn drop(&mut self) {
        let mut registry = REGISTRY.lock().unwrap();
        let i = registry
            .waiters
            .iter()
            .position(|w| w.id == self.id)
            .expect("registered CPU waiter");
        let waiter = registry.waiters.swap_remove(i);
        let end_ns = now_ns();
        drop(registry);
        if waiter.sampled {
            eprintln!(
                "{}",
                serde_json::json!({"event":"cpu_waiter_resume","pool":waiter.pool,
                "id":waiter.id,"owner":waiter.owner,"stage":waiter.stage,"woken_ns":waiter.wake.at_ns.load(Ordering::Acquire),
                "end_ns":end_ns,"outcome":self.outcome,"pending_after_wake": self.pending_after_wake})
            );
        }
    }
}

pub async fn acquire(
    cpu: Arc<Semaphore>,
    stage: &'static str,
    owner: impl FnOnce() -> &'static str,
) -> Result<OwnedSemaphorePermit, tokio::sync::AcquireError> {
    if observing_handoffs() {
        observe_acquire(cpu, stage, owner).await
    } else {
        cpu.acquire_owned().await
    }
}

fn observing_handoffs() -> bool {
    static OBSERVE: OnceLock<bool> = OnceLock::new();
    *OBSERVE.get_or_init(|| std::env::var("S3SEARCH_CPU_HANDOFF_TRACE").as_deref() == Ok("1"))
}

async fn observe_acquire(
    cpu: Arc<Semaphore>,
    stage: &'static str,
    owner: impl FnOnce() -> &'static str,
) -> Result<OwnedSemaphorePermit, tokio::sync::AcquireError> {
    // Poll the same acquisition as the unobserved path, including Tokio's
    // cooperative budget. A speculative try_acquire would bypass that budget.
    let registered = {
        let mut registry = REGISTRY.lock().unwrap();
        if registry.waiters.len() < MAX_TRACKED {
            let wake = Arc::new(GrantWake {
                at_ns: AtomicU64::new(0),
                caller: AtomicWaker::new(),
            });
            registry.next += 1;
            let id = registry.next;
            registry.waiters.push(QueuedWaiter {
                id,
                pool: pool_id(&cpu),
                stage,
                owner: owner(),
                wake: wake.clone(),
                sampled: false,
            });
            Some((
                WaitRegistration {
                    id,
                    outcome: "cancelled",
                    pending_after_wake: false,
                },
                wake,
            ))
        } else {
            registry.waiter_registration_bypasses =
                registry.waiter_registration_bypasses.saturating_add(1);
            None
        }
    };
    let Some((mut registration, wake)) = registered else {
        return cpu.acquire_owned().await;
    };
    let mut acquisition = std::pin::pin!(cpu.acquire_owned());
    let result = poll_fn(|cx| {
        wake.caller.register(cx.waker());
        let previously_woken = wake.at_ns.load(Ordering::Acquire) != 0;
        // A task with no cooperative budget arranges its own wake before it
        // touches the semaphore. Only proxy polls able to enter the semaphore.
        let poll = if tokio::task::coop::has_budget_remaining() {
            acquisition
                .as_mut()
                .poll(&mut Context::from_waker(&waker_ref(&wake)))
        } else {
            acquisition.as_mut().poll(cx)
        };
        if previously_woken && poll.is_pending() {
            registration.pending_after_wake = true;
        }
        poll
    })
    .await;
    registration.outcome = if result.is_ok() { "acquired" } else { "closed" };
    result
}

#[derive(Clone, Serialize)]
pub struct Snapshot {
    pub pool: u64,
    pub snapshot_ns: u64,
    pub available_permits: usize,
    pub holders: Vec<Holder>,
    pub dropped_holders: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub woken_waiters: Vec<WokenWaiter>,
    pub handoff_trace: bool,
    pub dropped_woken_waiters: usize,
    pub process_waiter_registration_bypasses: u64,
}

pub fn snapshot(cpu: &Arc<Semaphore>) -> Snapshot {
    snapshot_locked(cpu, &mut REGISTRY.lock().unwrap())
}

// A zero-wait scorer gets its usual single attempt. Holding the registry lock
// across that attempt keeps tracked acquisitions/releases from changing the
// recorded roster between refusal and observation. Untracked permits remain unknown.
pub(super) fn try_posting_permit(cpu: Arc<Semaphore>) -> Result<OwnedSemaphorePermit, Snapshot> {
    let mut registry = REGISTRY.lock().unwrap();
    cpu.clone()
        .try_acquire_owned()
        .map_err(|_| snapshot_locked(&cpu, &mut registry))
}

fn snapshot_locked(cpu: &Arc<Semaphore>, registry: &mut Registry) -> Snapshot {
    let pool = pool_id(cpu);
    let mut result = Snapshot {
        pool,
        snapshot_ns: now_ns(),
        available_permits: cpu.available_permits(),
        holders: Vec::new(),
        dropped_holders: 0,
        woken_waiters: Vec::new(),
        handoff_trace: observing_handoffs(),
        dropped_woken_waiters: 0,
        process_waiter_registration_bypasses: registry.waiter_registration_bypasses,
    };
    for active in registry.active.iter_mut().filter(|a| a.pool == pool) {
        if result.holders.len() == MAX_SNAPSHOT {
            result.dropped_holders += 1;
        } else {
            active.sampled = true;
            result.holders.push(active.holder);
        }
    }
    if !cpu.is_closed() {
        for waiter in registry.waiters.iter_mut().filter(|w| w.pool == pool) {
            let woken_ns = waiter.wake.at_ns.load(Ordering::Acquire);
            if woken_ns > 0 && woken_ns <= result.snapshot_ns {
                if result.woken_waiters.len() >= MAX_SNAPSHOT {
                    result.dropped_woken_waiters += 1;
                    continue;
                }
                waiter.sampled = true;
                result.woken_waiters.push(WokenWaiter {
                    id: waiter.id,
                    owner: waiter.owner,
                    stage: waiter.stage,
                    woken_ns,
                });
            }
        }
    }
    result
}

pub struct Permit {
    permit: Option<OwnedSemaphorePermit>,
    id: Option<u64>,
}

impl Permit {
    pub fn track(
        permit: OwnedSemaphorePermit,
        stage: &'static str,
        owner: impl FnOnce() -> &'static str,
    ) -> Self {
        if enabled() {
            Self::registered(permit, stage, owner())
        } else {
            Self {
                permit: Some(permit),
                id: None,
            }
        }
    }

    pub(super) fn registered(
        permit: OwnedSemaphorePermit,
        stage: &'static str,
        owner: &'static str,
    ) -> Self {
        let pool = pool_id(permit.semaphore());
        let mut registry = REGISTRY.lock().unwrap();
        let id = if registry.active.len() < MAX_TRACKED {
            registry.next += 1;
            let id = registry.next;
            registry.active.push(Active {
                pool,
                holder: Holder {
                    id,
                    stage,
                    owner,
                    start_ns: now_ns(),
                },
                sampled: false,
            });
            Some(id)
        } else {
            None
        };
        Self {
            permit: Some(permit),
            id,
        }
    }
}

impl Drop for Permit {
    fn drop(&mut self) {
        let Some(id) = self.id else {
            return;
        };
        let mut registry = REGISTRY.lock().unwrap();
        let i = registry
            .active
            .iter()
            .position(|a| a.holder.id == id)
            .expect("live CPU holder");
        let active = registry.active.swap_remove(i);
        drop(self.permit.take());
        let end_ns = now_ns();
        drop(registry);
        if active.sampled {
            let h = active.holder;
            eprintln!(
                "{}",
                serde_json::json!({"event":"checkpoint_cpu_holder_release","pool":active.pool,
                "id":h.id,"stage":h.stage,"owner":h.owner,"start_ns":h.start_ns,"end_ns":end_ns})
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn posting_refusal_observes_four_woken_decryptions_before_any_acquisition_returns() {
        let pool = Arc::new(Semaphore::new(4));
        let held = (0..4)
            .map(|_| {
                Permit::registered(
                    pool.clone().try_acquire_owned().unwrap(),
                    "wal_replay",
                    "point_read",
                )
            })
            .collect::<Vec<_>>();
        let mut queued = (0..4)
            .map(|_| Box::pin(observe_acquire(pool.clone(), "decrypt", || "hot_query")))
            .collect::<Vec<_>>();
        for waiter in &mut queued {
            assert!(futures::poll!(waiter.as_mut()).is_pending());
        }
        let before = try_posting_permit(pool.clone()).unwrap_err();
        assert_eq!(before.holders.len(), 4);
        assert!(before.woken_waiters.is_empty());
        // No task can repoll the acquisition futures until this test explicitly does.
        drop(held);
        let pending = try_posting_permit(pool.clone()).unwrap_err();
        assert_eq!(pending.available_permits, 0);
        assert!(pending.holders.is_empty());
        assert_eq!(pending.woken_waiters.len(), 4);
        for waiter in &pending.woken_waiters {
            assert_eq!((waiter.stage, waiter.owner), ("decrypt", "hot_query"));
            assert!(waiter.woken_ns <= pending.snapshot_ns);
        }
        // Cancellation after notification returns the reserved permit. The
        // other three acquisitions must each be Ready on their very next poll.
        drop(queued.pop().unwrap());
        assert_eq!(pool.available_permits(), 1);
        let mut granted = Vec::new();
        for mut waiter in queued {
            let std::task::Poll::Ready(Ok(permit)) = futures::poll!(waiter.as_mut()) else {
                panic!("notified semaphore acquisition should be ready");
            };
            granted.push(Permit::registered(permit, "decrypt", "hot_query"));
        }
        let after = snapshot(&pool);
        assert!(after.woken_waiters.is_empty());
        assert_eq!((after.holders.len(), after.available_permits), (3, 1));
        drop(granted);
        assert_eq!(pool.available_permits(), 4);
    }

    #[test]
    fn snapshot_keeps_pool_identity_and_exposes_untracked_capacity() {
        let pool = Arc::new(Semaphore::new(4));
        let other = Arc::new(Semaphore::new(1));
        let mut owners = Vec::new();
        for _ in 0..3 {
            owners.push(Permit::registered(
                pool.clone().try_acquire_owned().unwrap(),
                "decrypt",
                "hot_query",
            ));
        }
        let unknown = pool.clone().try_acquire_owned().unwrap();
        let _other =
            Permit::registered(other.try_acquire_owned().unwrap(), "encrypt", "publication");
        let s = snapshot(&pool);
        assert_eq!(
            (s.holders.len(), s.available_permits, s.dropped_holders),
            (3, 0, 0)
        );
        assert!(
            s.holders
                .iter()
                .all(|h| h.start_ns <= s.snapshot_ns && h.stage == "decrypt")
        );
        drop(unknown);
        owners.pop();
        let released = snapshot(&pool);
        assert_eq!((released.holders.len(), released.available_permits), (2, 2));
    }
}
