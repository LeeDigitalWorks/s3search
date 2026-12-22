use super::{
    AdmissionRefusal, CheckpointAdmissionSample, Error, Result, StorageObserver,
    admission_trace::{AdmissionTrace, Tracked},
    cpu_owner_label, current_io_tenant,
};
use futures::StreamExt;
use std::{
    collections::{HashMap, HashSet, VecDeque},
    future::Future,
    sync::{
        Arc, Mutex as StdMutex, RwLock, Weak,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use tokio::{
    sync::{Mutex, Notify, Semaphore},
    time::Instant,
};

tokio::task_local! {
    static IO_CONTENTION_FLAG: Option<Arc<AtomicBool>>;
}

/// Scope a contention flag for `future`; set to `true` only when a caller waits
/// behind multi-tenant I/O fairness (`other_active > 0`).
pub fn with_io_contention_tracker<F: Future>(
    flag: Arc<AtomicBool>,
    future: F,
) -> impl Future<Output = F::Output> {
    IO_CONTENTION_FLAG.scope(Some(flag), future)
}

/// Scope an optional I/O contention flag for `future` (propagating `None` explicitly clears).
pub fn with_optional_io_contention_tracker<F: Future>(
    flag: Option<Arc<AtomicBool>>,
    future: F,
) -> impl Future<Output = F::Output> {
    IO_CONTENTION_FLAG.scope(flag, future)
}

/// Capture the active I/O contention tracker flag, if any.
pub fn current_io_contention_tracker() -> Option<Arc<AtomicBool>> {
    IO_CONTENTION_FLAG.try_with(Clone::clone).ok().flatten()
}

fn mark_io_contended() {
    let _ = IO_CONTENTION_FLAG.try_with(|opt| {
        if let Some(flag) = opt {
            flag.store(true, Ordering::Relaxed);
        }
    });
}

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
    TenantCapacity,
    Closed,
}

impl ActiveAcquireError {
    pub(crate) fn into_error(self, deadline_error: impl FnOnce() -> Error) -> Error {
        match self {
            Self::Deadline => deadline_error(),
            Self::TenantCapacity => Error::Capacity("tenant storage concurrency limit".into()),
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
    pub(super) tenant_fairness: Option<Arc<TenantIoFairness>>,
    pub(super) checkpoint_pending: Option<Arc<CheckpointWalReserve>>,
    pub(super) snapshot_waiters: Arc<Semaphore>,
    pub(super) checkpoint_waiter: Option<Arc<Semaphore>>,
    pub(super) capacity: (usize, usize),
    pub(super) raw_read_sharing: bool,
    pub(super) admission_trace: AdmissionTrace,
    pub(super) wait_observation: Arc<ImmutableIoWaitObservation>,
}

const TENANT_IO_HOLD: Duration = Duration::from_secs(2);
const TENANT_IO_EVICT_AFTER: Duration = Duration::from_secs(10);
const MAX_FAIRNESS_TENANTS: usize = 256;
const MAX_OVERFLOW_MEMBERS: usize = 1024;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum TenantKey {
    Named(Arc<str>),
    Overflow,
}

struct WaiterSlot {
    id: u64,
    notify: Arc<Notify>,
}

struct TenantIoEntry {
    pending: usize,
    pending_query: usize,
    active: usize,
    last_seen: Instant,
    waiters: VecDeque<WaiterSlot>,
    pending_waiters: VecDeque<WaiterSlot>,
}

impl TenantIoEntry {
    fn is_idle(&self) -> bool {
        self.pending == 0
            && self.active == 0
            && self.waiters.is_empty()
            && self.pending_waiters.is_empty()
    }
}

#[derive(Default)]
struct TenantIoState {
    tenants: HashMap<TenantKey, TenantIoEntry>,
    overflow_members: HashSet<Arc<str>>,
    overflow_saturated: bool,
    next_waiter_id: u64,
}

/// Per-tenant dynamic cap and FIFO fair-share gate layered onto `ImmutableIoBudget`.
///
/// Always preserves arrival headroom even under multi-tenant contention.
/// Only active when a foreground tenant key is present in `IoContext` and the
/// operation is not running on the `Background` maintenance lane.
#[derive(Debug)]
pub(super) struct TenantIoFairness {
    concurrency: usize,
    pending_capacity: usize,
    query_pending_capacity: Option<usize>,
    state: StdMutex<TenantIoState>,
}

impl std::fmt::Debug for TenantIoState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let active_waiters: usize = self.tenants.values().map(|e| e.waiters.len()).sum();
        f.debug_struct("TenantIoState")
            .field("tenant_count", &self.tenants.len())
            .field("active_waiters", &active_waiters)
            .finish()
    }
}

impl TenantIoFairness {
    pub(super) fn new(
        concurrency: usize,
        pending_capacity: usize,
        query_pending_capacity: Option<usize>,
    ) -> Self {
        Self {
            concurrency,
            pending_capacity,
            query_pending_capacity,
            state: StdMutex::new(TenantIoState::default()),
        }
    }

    fn resolve_key(state: &mut TenantIoState, tenant: &Arc<str>) -> TenantKey {
        let named = TenantKey::Named(Arc::clone(tenant));
        let overflow_entry = state.tenants.get(&TenantKey::Overflow);
        let has_overflow = overflow_entry.is_some();
        let overflow_active = overflow_entry.is_some_and(|e| !e.is_idle());
        if !overflow_active && (!state.overflow_members.is_empty() || state.overflow_saturated) {
            state.overflow_members.clear();
            state.overflow_saturated = false;
        }
        if overflow_active && state.overflow_members.contains(tenant) {
            return TenantKey::Overflow;
        }
        if state.tenants.contains_key(&named) {
            return named;
        }
        // Once overflow membership saturates, route all unknown tenants to Overflow until it drains
        // so an untracked overflow tenant can never be promoted to a separate Named bucket.
        if overflow_active && state.overflow_saturated {
            return TenantKey::Overflow;
        }
        // TenantKey has only Named and Overflow variants.
        let named_count = state.tenants.len() - usize::from(has_overflow);
        if named_count < MAX_FAIRNESS_TENANTS {
            named
        } else {
            if state.overflow_members.len() < MAX_OVERFLOW_MEMBERS {
                state.overflow_members.insert(Arc::clone(tenant));
            } else {
                state.overflow_saturated = true;
            }
            TenantKey::Overflow
        }
    }

    fn evict_stale(state: &mut TenantIoState, now: Instant) {
        if state.tenants.len() >= 64 {
            state.tenants.retain(|k, entry| {
                if matches!(k, TenantKey::Overflow) && entry.is_idle() {
                    return false;
                }
                !entry.is_idle()
                    || now.saturating_duration_since(entry.last_seen) < TENANT_IO_EVICT_AFTER
            });
            let overflow_active = state
                .tenants
                .get(&TenantKey::Overflow)
                .is_some_and(|e| !e.is_idle());
            if !overflow_active {
                state.overflow_members.clear();
                state.overflow_saturated = false;
            }
        }
    }

    fn pool_limits(&self) -> (usize, usize, Option<usize>) {
        let active_reserve = (self.concurrency / 8).clamp(2, 16);
        let pending_reserve = (self.concurrency / 4).clamp(4, 32);
        let active_pool = self.concurrency.saturating_sub(active_reserve).max(1);
        let pending_pool = self.pending_capacity.saturating_sub(pending_reserve).max(1);
        let query_pool = self.query_pending_capacity.map(|qcap| {
            let q_reserve = (qcap / 8).clamp(2, 16);
            qcap.saturating_sub(q_reserve).max(1)
        });
        (active_pool, pending_pool, query_pool)
    }

    fn aggregate_usage(tenants: &HashMap<TenantKey, TenantIoEntry>) -> (usize, usize, usize) {
        let mut active = 0usize;
        let mut pending = 0usize;
        let mut pending_query = 0usize;
        for e in tenants.values() {
            active += e.active;
            pending += e.pending;
            pending_query += e.pending_query;
        }
        (active, pending, pending_query)
    }

    /// Computes `(active_cap, pending_cap, query_pending_cap, earliest_hold_expiry, is_contended)`.
    /// Always reserves arrival headroom before dividing remaining pool across active tenants.
    fn caps_and_contended_for(
        &self,
        tenants: &HashMap<TenantKey, TenantIoEntry>,
        key: &TenantKey,
        now: Instant,
    ) -> (usize, usize, Option<usize>, Option<Instant>, bool) {
        let mut other_active = 0usize;
        let mut earliest_hold_expiry: Option<Instant> = None;
        for (k, e) in tenants {
            if k == key {
                continue;
            }
            let held_busy = !e.is_idle();
            let elapsed = now.saturating_duration_since(e.last_seen);
            if held_busy {
                other_active += 1;
            } else if elapsed < TENANT_IO_HOLD {
                other_active += 1;
                let expiry = e.last_seen + TENANT_IO_HOLD;
                earliest_hold_expiry =
                    Some(earliest_hold_expiry.map_or(expiry, |cur| cur.min(expiry)));
            }
        }
        let n = other_active + 1;
        let (active_pool, pending_pool, query_pool) = self.pool_limits();
        let active_cap = (active_pool / n).max(2).min(self.concurrency);
        let pending_cap = (pending_pool / n).max(4).min(self.pending_capacity);
        let query_cap = query_pool.map(|qp| {
            (qp / n)
                .max(2)
                .min(self.query_pending_capacity.unwrap_or(qp))
        });
        (
            active_cap,
            pending_cap,
            query_cap,
            earliest_hold_expiry,
            other_active > 0,
        )
    }

    fn caps_for(
        &self,
        tenants: &HashMap<TenantKey, TenantIoEntry>,
        key: &TenantKey,
        now: Instant,
    ) -> (usize, usize, Option<usize>, Option<Instant>) {
        let (active_cap, pending_cap, query_cap, earliest_hold_expiry, _) =
            self.caps_and_contended_for(tenants, key, now);
        (active_cap, pending_cap, query_cap, earliest_hold_expiry)
    }

    fn current_scoped_tenant() -> Option<Arc<str>> {
        if current_pending_lane() == PendingLane::Background {
            return None;
        }
        current_io_tenant()
    }

    fn wake_front_waiters(state: &TenantIoState, key: &TenantKey, wake_others: bool) {
        if let Some(entry) = state.tenants.get(key)
            && let Some(front) = entry.waiters.front()
        {
            front.notify.notify_one();
        }
        if wake_others {
            for (k, entry) in &state.tenants {
                if k != key
                    && let Some(front) = entry.waiters.front()
                {
                    front.notify.notify_one();
                }
            }
        }
    }

    fn wake_front_pending_waiters(state: &TenantIoState, key: &TenantKey, wake_others: bool) {
        if let Some(entry) = state.tenants.get(key)
            && let Some(front) = entry.pending_waiters.front()
        {
            front.notify.notify_one();
        }
        if wake_others {
            for (k, entry) in &state.tenants {
                if k != key
                    && let Some(front) = entry.pending_waiters.front()
                {
                    front.notify.notify_one();
                }
            }
        }
    }

    pub(super) fn try_acquire_pending(
        self: &Arc<Self>,
    ) -> std::result::Result<Option<TenantPendingGuard>, ()> {
        let Some(tenant) = Self::current_scoped_tenant() else {
            return Ok(None);
        };
        let is_query = current_pending_lane() == PendingLane::Query;
        let now = Instant::now();
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        Self::evict_stale(&mut state, now);
        let key = Self::resolve_key(&mut state, &tenant);
        let (_, pending_cap, query_cap, _) = self.caps_for(&state.tenants, &key, now);
        let (_, total_pending, total_pending_query) = Self::aggregate_usage(&state.tenants);
        let (_, pending_pool, query_pool) = self.pool_limits();
        let entry = state.tenants.entry(key.clone()).or_insert(TenantIoEntry {
            pending: 0,
            pending_query: 0,
            active: 0,
            last_seen: now,
            waiters: VecDeque::new(),
            pending_waiters: VecDeque::new(),
        });
        entry.last_seen = now;
        // Only Query operations wait in `pending_waiters`; Priority writes must never be
        // starved behind queued Query fan-out when general pending capacity is available.
        if is_query && !entry.pending_waiters.is_empty() {
            return Err(());
        }
        // Preserve aggregate reserve against staggered arrivals: an already-active tenant cannot
        // dip into the arrival reserve; only a tenant with 0 outstanding permits gets 1 foothold slot.
        let pending_pool_ok = total_pending < pending_pool || entry.pending == 0;
        if entry.pending >= pending_cap || !pending_pool_ok {
            return Err(());
        }
        if is_query {
            let query_pool_ok =
                query_pool.is_none_or(|qp| total_pending_query < qp) || entry.pending_query == 0;
            if query_cap.is_some_and(|cap| entry.pending_query >= cap) || !query_pool_ok {
                return Err(());
            }
        }
        entry.pending += 1;
        if is_query {
            entry.pending_query += 1;
        }
        Ok(Some(TenantPendingGuard {
            fairness: Arc::clone(self),
            key,
            is_query,
        }))
    }

    pub(super) async fn acquire_pending_at(
        self: &Arc<Self>,
        deadline: Instant,
    ) -> std::result::Result<Option<TenantPendingGuard>, ()> {
        let Some(tenant) = Self::current_scoped_tenant() else {
            return Ok(None);
        };
        let is_query = current_pending_lane() == PendingLane::Query;
        let mut registered: Option<(TenantKey, u64, Arc<Notify>)> = None;
        let mut guard_slot: Option<PendingWaiterGuard> = None;
        loop {
            let (notified, hold_wake) = {
                let now = Instant::now();
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                Self::evict_stale(&mut state, now);
                let key = match &registered {
                    Some((k, _, _)) => k.clone(),
                    None => Self::resolve_key(&mut state, &tenant),
                };
                let (_, pending_cap, query_cap, earliest_hold_expiry, is_contended) =
                    self.caps_and_contended_for(&state.tenants, &key, now);
                let (_, total_pending, total_pending_query) = Self::aggregate_usage(&state.tenants);
                let (_, pending_pool, query_pool) = self.pool_limits();
                let entry = state.tenants.entry(key.clone()).or_insert(TenantIoEntry {
                    pending: 0,
                    pending_query: 0,
                    active: 0,
                    last_seen: now,
                    waiters: VecDeque::new(),
                    pending_waiters: VecDeque::new(),
                });
                entry.last_seen = now;
                let may_take = match &registered {
                    None => entry.pending_waiters.is_empty(),
                    Some((_, my_id, _)) => entry
                        .pending_waiters
                        .front()
                        .is_some_and(|w| w.id == *my_id),
                };
                let pending_pool_ok = total_pending < pending_pool || entry.pending == 0;
                let query_ok = !is_query
                    || (query_cap.is_none_or(|cap| entry.pending_query < cap)
                        && (query_pool.is_none_or(|qp| total_pending_query < qp)
                            || entry.pending_query == 0));
                if may_take && entry.pending < pending_cap && pending_pool_ok && query_ok {
                    entry.pending += 1;
                    if is_query {
                        entry.pending_query += 1;
                    }
                    if let Some((_, my_id, _)) = registered.take() {
                        if entry.pending_waiters.front().is_some_and(|w| w.id == my_id) {
                            entry.pending_waiters.pop_front();
                        } else {
                            entry.pending_waiters.retain(|w| w.id != my_id);
                        }
                    }
                    if let Some(mut wg) = guard_slot.take() {
                        wg.disarm();
                    }
                    if entry.pending < pending_cap
                        && total_pending + 1 < pending_pool
                        && (!is_query
                            || (query_cap.is_none_or(|cap| entry.pending_query < cap)
                                && query_pool.is_none_or(|qp| total_pending_query + 1 < qp)))
                        && let Some(front) = entry.pending_waiters.front()
                    {
                        front.notify.notify_one();
                    }
                    return Ok(Some(TenantPendingGuard {
                        fairness: Arc::clone(self),
                        key,
                        is_query,
                    }));
                }
                let notify = match &registered {
                    Some((_, _, n)) => Arc::clone(n),
                    None => {
                        let max_per_tenant = self.pending_capacity.max(16);
                        let max_total = self.pending_capacity.saturating_mul(2).max(32);
                        let total_waiters: usize = state
                            .tenants
                            .values()
                            .map(|e| e.pending_waiters.len())
                            .sum();
                        if total_waiters >= max_total
                            || state
                                .tenants
                                .get(&key)
                                .is_some_and(|e| e.pending_waiters.len() >= max_per_tenant)
                        {
                            return Err(());
                        }
                        state.next_waiter_id = state.next_waiter_id.wrapping_add(1);
                        let id = state.next_waiter_id;
                        let n = Arc::new(Notify::new());
                        state
                            .tenants
                            .get_mut(&key)
                            .expect("inserted above")
                            .pending_waiters
                            .push_back(WaiterSlot {
                                id,
                                notify: Arc::clone(&n),
                            });
                        registered = Some((key.clone(), id, Arc::clone(&n)));
                        guard_slot = Some(PendingWaiterGuard {
                            fairness: Arc::clone(self),
                            key: key.clone(),
                            id,
                            active: true,
                        });
                        n
                    }
                };
                if is_contended {
                    mark_io_contended();
                }
                let mut notified = Box::pin(notify.notified_owned());
                notified.as_mut().enable();
                (notified, earliest_hold_expiry)
            };
            if let Some(hw) = hold_wake {
                let wake_at = deadline.min(hw);
                tokio::select! {
                    () = notified => {}
                    () = tokio::time::sleep_until(wake_at) => {
                        if wake_at == deadline && Instant::now() >= deadline {
                            return Err(());
                        }
                    }
                }
            } else if tokio::time::timeout_at(deadline, notified).await.is_err() {
                return Err(());
            }
        }
    }

    pub(super) fn try_acquire_active(
        self: &Arc<Self>,
    ) -> std::result::Result<Option<TenantActiveGuard>, ()> {
        let Some(tenant) = Self::current_scoped_tenant() else {
            return Ok(None);
        };
        let now = Instant::now();
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        Self::evict_stale(&mut state, now);
        let key = Self::resolve_key(&mut state, &tenant);
        let (active_cap, _, _, _) = self.caps_for(&state.tenants, &key, now);
        let (total_active, _, _) = Self::aggregate_usage(&state.tenants);
        let (active_pool, _, _) = self.pool_limits();
        let entry = state.tenants.entry(key.clone()).or_insert(TenantIoEntry {
            pending: 0,
            pending_query: 0,
            active: 0,
            last_seen: now,
            waiters: VecDeque::new(),
            pending_waiters: VecDeque::new(),
        });
        entry.last_seen = now;
        let pool_ok = total_active < active_pool || entry.active == 0;
        if entry.active >= active_cap || !pool_ok || !entry.waiters.is_empty() {
            return Err(());
        }
        entry.active += 1;
        Ok(Some(TenantActiveGuard {
            fairness: Arc::clone(self),
            key,
        }))
    }

    pub(super) async fn acquire_active_at(
        self: &Arc<Self>,
        deadline: Option<Instant>,
    ) -> std::result::Result<Option<TenantActiveGuard>, ActiveAcquireError> {
        let Some(tenant) = Self::current_scoped_tenant() else {
            return Ok(None);
        };
        let mut registered: Option<(TenantKey, u64, Arc<Notify>)> = None;
        let mut guard_slot: Option<ActiveWaiterGuard> = None;
        loop {
            let (notified, hold_wake) = {
                let now = Instant::now();
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                Self::evict_stale(&mut state, now);
                let key = match &registered {
                    Some((k, _, _)) => k.clone(),
                    None => Self::resolve_key(&mut state, &tenant),
                };
                let (active_cap, _, _, earliest_hold_expiry, is_contended) =
                    self.caps_and_contended_for(&state.tenants, &key, now);
                let (total_active, _, _) = Self::aggregate_usage(&state.tenants);
                let (active_pool, _, _) = self.pool_limits();
                let entry = state.tenants.entry(key.clone()).or_insert(TenantIoEntry {
                    pending: 0,
                    pending_query: 0,
                    active: 0,
                    last_seen: now,
                    waiters: VecDeque::new(),
                    pending_waiters: VecDeque::new(),
                });
                entry.last_seen = now;
                let may_take = match &registered {
                    None => entry.waiters.is_empty(),
                    Some((_, my_id, _)) => entry.waiters.front().is_some_and(|w| w.id == *my_id),
                };
                let pool_ok = total_active < active_pool || entry.active == 0;
                if may_take && entry.active < active_cap && pool_ok {
                    entry.active += 1;
                    // Remove our own FIFO waiter slot before returning (guard disarmed).
                    if let Some((_, my_id, _)) = registered.take() {
                        if entry.waiters.front().is_some_and(|w| w.id == my_id) {
                            entry.waiters.pop_front();
                        } else {
                            entry.waiters.retain(|w| w.id != my_id);
                        }
                    }
                    if let Some(mut wg) = guard_slot.take() {
                        wg.disarm();
                    }
                    // If extra slots remain eligible (e.g. hold expired), wake the next FIFO waiter.
                    if entry.active < active_cap
                        && total_active + 1 < active_pool
                        && let Some(front) = entry.waiters.front()
                    {
                        front.notify.notify_one();
                    }
                    return Ok(Some(TenantActiveGuard {
                        fairness: Arc::clone(self),
                        key,
                    }));
                }
                if is_contended {
                    mark_io_contended();
                }
                let notify = match &registered {
                    Some((_, _, n)) => Arc::clone(n),
                    None => {
                        state.next_waiter_id = state.next_waiter_id.wrapping_add(1);
                        let id = state.next_waiter_id;
                        let n = Arc::new(Notify::new());
                        state
                            .tenants
                            .get_mut(&key)
                            .expect("inserted above")
                            .waiters
                            .push_back(WaiterSlot {
                                id,
                                notify: Arc::clone(&n),
                            });
                        registered = Some((key.clone(), id, Arc::clone(&n)));
                        guard_slot = Some(ActiveWaiterGuard {
                            fairness: Arc::clone(self),
                            key: key.clone(),
                            id,
                            active: true,
                        });
                        n
                    }
                };
                let mut notified = Box::pin(notify.notified_owned());
                // Register waiter interest while holding the mutex so a concurrent release cannot be lost.
                notified.as_mut().enable();
                (notified, earliest_hold_expiry)
            };
            match (deadline, hold_wake) {
                (Some(dl), Some(hw)) => {
                    let wake_at = dl.min(hw);
                    tokio::select! {
                        () = notified => {}
                        () = tokio::time::sleep_until(wake_at) => {
                            if wake_at == dl && Instant::now() >= dl {
                                return Err(ActiveAcquireError::TenantCapacity);
                            }
                        }
                    }
                }
                (Some(dl), None) => {
                    if tokio::time::timeout_at(dl, notified).await.is_err() {
                        return Err(ActiveAcquireError::TenantCapacity);
                    }
                }
                (None, Some(hw)) => {
                    tokio::select! {
                        () = notified => {}
                        () = tokio::time::sleep_until(hw) => {}
                    }
                }
                (None, None) => {
                    notified.await;
                }
            }
        }
    }
}

struct ActiveWaiterGuard {
    fairness: Arc<TenantIoFairness>,
    key: TenantKey,
    id: u64,
    active: bool,
}

impl ActiveWaiterGuard {
    fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for ActiveWaiterGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let mut state = self
            .fairness
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (wake_next, became_idle) = if let Some(entry) = state.tenants.get_mut(&self.key) {
            let was_front = entry.waiters.front().is_some_and(|w| w.id == self.id);
            entry.waiters.retain(|w| w.id != self.id);
            let idle = entry.is_idle();
            if idle {
                entry.last_seen = Instant::now();
            }
            (was_front, idle)
        } else {
            (false, false)
        };
        if wake_next || became_idle {
            TenantIoFairness::wake_front_waiters(&state, &self.key, became_idle);
        }
        if became_idle {
            TenantIoFairness::wake_front_pending_waiters(&state, &self.key, true);
        }
    }
}

struct PendingWaiterGuard {
    fairness: Arc<TenantIoFairness>,
    key: TenantKey,
    id: u64,
    active: bool,
}

impl PendingWaiterGuard {
    fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for PendingWaiterGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let mut state = self
            .fairness
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (wake_next, became_idle) = if let Some(entry) = state.tenants.get_mut(&self.key) {
            let was_front = entry
                .pending_waiters
                .front()
                .is_some_and(|w| w.id == self.id);
            entry.pending_waiters.retain(|w| w.id != self.id);
            let idle = entry.is_idle();
            if idle {
                entry.last_seen = Instant::now();
            }
            (was_front, idle)
        } else {
            (false, false)
        };
        if wake_next || became_idle {
            TenantIoFairness::wake_front_pending_waiters(&state, &self.key, became_idle);
        }
        if became_idle {
            TenantIoFairness::wake_front_waiters(&state, &self.key, true);
        }
    }
}

pub(super) struct TenantPendingGuard {
    fairness: Arc<TenantIoFairness>,
    key: TenantKey,
    is_query: bool,
}

impl Drop for TenantPendingGuard {
    fn drop(&mut self) {
        let mut state = self
            .fairness
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (_, total_pending_before, total_query_before) =
            TenantIoFairness::aggregate_usage(&state.tenants);
        let (_, pending_pool, query_pool) = self.fairness.pool_limits();
        let became_idle = if let Some(entry) = state.tenants.get_mut(&self.key) {
            entry.pending = entry.pending.saturating_sub(1);
            if self.is_query {
                entry.pending_query = entry.pending_query.saturating_sub(1);
            }
            entry.last_seen = Instant::now();
            entry.is_idle()
        } else {
            false
        };
        let pool_opened = total_pending_before >= pending_pool
            || (self.is_query && query_pool.is_some_and(|qp| total_query_before >= qp));
        TenantIoFairness::wake_front_pending_waiters(&state, &self.key, became_idle || pool_opened);
        if became_idle {
            TenantIoFairness::wake_front_waiters(&state, &self.key, true);
        }
    }
}

pub(super) struct TenantActiveGuard {
    fairness: Arc<TenantIoFairness>,
    key: TenantKey,
}

impl Drop for TenantActiveGuard {
    fn drop(&mut self) {
        let mut state = self
            .fairness
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (total_before, _, _) = TenantIoFairness::aggregate_usage(&state.tenants);
        let (active_pool, _, _) = self.fairness.pool_limits();
        let became_idle = if let Some(entry) = state.tenants.get_mut(&self.key) {
            entry.active = entry.active.saturating_sub(1);
            entry.last_seen = Instant::now();
            entry.is_idle()
        } else {
            false
        };
        let pool_opened = total_before >= active_pool;
        TenantIoFairness::wake_front_waiters(&state, &self.key, became_idle || pool_opened);
        if became_idle {
            TenantIoFairness::wake_front_pending_waiters(&state, &self.key, true);
        }
    }
}

#[cfg(test)]
impl TenantIoFairness {
    pub(super) fn active_waiters(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .tenants
            .values()
            .map(|e| e.waiters.len())
            .sum()
    }

    pub(super) fn pending_waiters(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .tenants
            .values()
            .map(|e| e.pending_waiters.len())
            .sum()
    }
}

pub(super) struct ActivePermit<'a> {
    // Release the global semaphore permit before decrementing the per-tenant counter and waking waiters.
    pub(super) _global: Tracked<tokio::sync::SemaphorePermit<'a>>,
    pub(super) _tenant: Option<TenantActiveGuard>,
}

pub(crate) struct OwnedActivePermit {
    // Release the global semaphore permit before decrementing the per-tenant counter and waking waiters.
    pub(super) _global: Tracked<tokio::sync::OwnedSemaphorePermit>,
    pub(super) _tenant: Option<TenantActiveGuard>,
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
    // Drop `_pending` before `_lane` and `_tenant_pending` so shared capacity frees in reverse order.
    pub(super) _pending: tokio::sync::OwnedSemaphorePermit,
    pub(super) _lane: Option<tokio::sync::OwnedSemaphorePermit>,
    pub(super) _tenant_pending: Option<TenantPendingGuard>,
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
        let tenant_fairness = (concurrency >= 8).then(|| {
            Arc::new(TenantIoFairness::new(
                concurrency,
                concurrency * 2,
                query_pending.as_ref().map(|_| concurrency),
            ))
        });
        Ok(Self {
            active: Arc::new(Semaphore::new(concurrency)),
            pending: Arc::new(Semaphore::new(concurrency * 2 - usize::from(reserve))),
            background_pending,
            query_pending,
            tenant_fairness,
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
        let tenant_pending = match &self.tenant_fairness {
            Some(fairness) => fairness
                .try_acquire_pending()
                .map_err(|()| record_refusal())?,
            None => None,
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
            _tenant_pending: tenant_pending,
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
    ) -> std::result::Result<OwnedActivePermit, ActiveAcquireError> {
        let acquiring = self.admission_trace.acquiring_active();
        let wait = ActiveIoWait::new(&self.wait_observation);
        let tenant_guard = match &self.tenant_fairness {
            Some(fairness) => match fairness.acquire_active_at(deadline).await {
                Ok(guard) => guard,
                Err(error) => {
                    wait.finish(match error {
                        ActiveAcquireError::Deadline | ActiveAcquireError::TenantCapacity => {
                            ImmutableIoWaitOutcome::Deadline
                        }
                        ActiveAcquireError::Closed => ImmutableIoWaitOutcome::Closed,
                    });
                    return Err(error);
                }
            },
            None => None,
        };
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
                Ok(OwnedActivePermit {
                    _global: AdmissionTrace::acquired(permit, acquiring),
                    _tenant: tenant_guard,
                })
            }
            Err(error) => {
                wait.finish(match error {
                    ActiveAcquireError::Deadline | ActiveAcquireError::TenantCapacity => {
                        ImmutableIoWaitOutcome::Deadline
                    }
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
    pub(super) _active: OwnedActivePermit,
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
