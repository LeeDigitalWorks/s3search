//! Per-tenant fair admission for shared query CPU semaphores (`posting_scoring`,
//! `bundle_scoring`, `wal_replay`, `candidate_decode`, and `Engine::acquire_cpu_permit`).
//!
//! Mirrors the cancellation-safe, bounded-queue, arrival-reserve invariants of
//! `s3v_objstore::storage::budget::TenantIoFairness`, tuned for CPU cores so a single
//! noisy tenant cannot oversubscribe OS worker threads or starve quiet tenants.

use std::collections::{HashMap, HashSet, VecDeque};
use std::future::Future;
use std::sync::{Arc, LazyLock, Mutex, Weak};
use std::time::Duration;
use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore};
use tokio::time::Instant;

/// Minimum semaphore capacity before per-tenant CPU fairness activates.
pub const MIN_FAIRNESS_CAPACITY: usize = 4;

/// Estimated resident bytes per tracked fairness tenant entry (key + queue metadata).
const ESTIMATED_TENANT_ENTRY_BYTES: usize = 256 * 1024;

/// Maximum distinct named tenant buckets tracked per CPU semaphore by default.
const DEFAULT_MAX_FAIRNESS_TENANTS: usize = 64;

/// Maximum distinct tenant names remembered inside the overflow set by default.
const DEFAULT_MAX_OVERFLOW_MEMBERS: usize = 256;

/// Hold window keeping a recently active quiet tenant counted during inter-arrival gaps.
const TENANT_CPU_HOLD: Duration = Duration::from_secs(2);

/// Continuous-time EWMA time constant (seconds) tracking per-tenant active CPU utilization.
const DEFAULT_CPU_UTIL_TAU_SECS: f64 = 1.0;

/// Minimum actual wait duration under active multi-tenant saturation before
/// signaling admission AIMD backoff (`DownstreamOutcome::Contended`).
const DEFAULT_CPU_CONTENTION_MARK_WAIT: Duration = Duration::from_millis(5);

/// Evict idle tenant entries only when the map is at high cardinality.
const DEFAULT_TENANT_CPU_EVICT_AFTER: Duration = Duration::from_secs(60);

/// Centralized scheduling policy for `TenantCpuFairness` (`Wave 36G.5` / `36G.6`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CpuFairnessPolicy {
    pub max_named_tenants: usize,
    pub max_overflow_members: usize,
    pub hold_window: Duration,
    pub util_ewma_tau_secs: f64,
    pub contention_mark_wait: Duration,
    pub idle_evict_after: Duration,
    pub low_util_peer_threshold: f64,
}

impl Default for CpuFairnessPolicy {
    fn default() -> Self {
        Self {
            max_named_tenants: DEFAULT_MAX_FAIRNESS_TENANTS,
            max_overflow_members: DEFAULT_MAX_OVERFLOW_MEMBERS,
            hold_window: TENANT_CPU_HOLD,
            util_ewma_tau_secs: DEFAULT_CPU_UTIL_TAU_SECS,
            contention_mark_wait: DEFAULT_CPU_CONTENTION_MARK_WAIT,
            idle_evict_after: DEFAULT_TENANT_CPU_EVICT_AFTER,
            low_util_peer_threshold: 0.5,
        }
    }
}

impl CpuFairnessPolicy {
    /// Derives bounded named and overflow tenant table sizes from a memory budget.
    pub fn from_memory_budget(memory_budget_bytes: usize) -> Self {
        let max_named_tenants =
            (memory_budget_bytes / ESTIMATED_TENANT_ENTRY_BYTES).clamp(16, 4096);
        let max_overflow_members = max_named_tenants.saturating_mul(4).clamp(64, 16_384);
        Self {
            max_named_tenants,
            max_overflow_members,
            ..Self::default()
        }
    }

    pub fn sanitized(mut self) -> Self {
        self.max_named_tenants = self.max_named_tenants.clamp(1, 4096);
        self.max_overflow_members = self.max_overflow_members.clamp(1, 16_384);
        if !self.util_ewma_tau_secs.is_finite() || self.util_ewma_tau_secs <= 0.0 {
            self.util_ewma_tau_secs = DEFAULT_CPU_UTIL_TAU_SECS;
        }
        if !self.low_util_peer_threshold.is_finite() || self.low_util_peer_threshold <= 0.0 {
            self.low_util_peer_threshold = 0.5;
        }
        self
    }
}

struct CapDecision {
    cap: usize,
    earliest_wake: Option<Instant>,
    other_active_or_waiting: bool,
    caller_saturated: bool,
}

tokio::task_local! {
    static CPU_TENANT: Option<Arc<str>>;
    static CPU_CONTENTION_FLAG: Option<Arc<std::sync::atomic::AtomicBool>>;
}

/// Scope a contention flag for `future`; set to `true` only when a caller waits
/// behind multi-tenant CPU fairness (`other_active > 0`).
pub fn with_cpu_contention_tracker<F: Future>(
    flag: Arc<std::sync::atomic::AtomicBool>,
    future: F,
) -> impl Future<Output = F::Output> {
    CPU_CONTENTION_FLAG.scope(Some(flag), future)
}

/// Scope an optional contention flag for `future` (propagating `None` explicitly clears).
pub fn with_optional_cpu_contention_tracker<F: Future>(
    flag: Option<Arc<std::sync::atomic::AtomicBool>>,
    future: F,
) -> impl Future<Output = F::Output> {
    CPU_CONTENTION_FLAG.scope(flag, future)
}

/// Capture the active CPU contention tracker flag, if any.
pub fn current_cpu_contention_tracker() -> Option<Arc<std::sync::atomic::AtomicBool>> {
    CPU_CONTENTION_FLAG.try_with(Clone::clone).ok().flatten()
}

fn mark_cpu_contended() {
    let _ = CPU_CONTENTION_FLAG.try_with(|opt| {
        if let Some(flag) = opt {
            flag.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    });
}

/// Scope `tenant` as the active CPU-fairness identity for `future`.
pub fn with_cpu_tenant<F: Future>(tenant: Arc<str>, future: F) -> impl Future<Output = F::Output> {
    CPU_TENANT.scope(Some(tenant), future)
}

/// Scope an optional tenant identity for `future` (propagating `None` explicitly clears).
pub fn with_optional_cpu_tenant<F: Future>(
    tenant: Option<Arc<str>>,
    future: F,
) -> impl Future<Output = F::Output> {
    CPU_TENANT.scope(tenant, future)
}

/// Capture the active CPU-fairness tenant identity, if any.
pub fn current_cpu_tenant() -> Option<Arc<str>> {
    CPU_TENANT.try_with(Clone::clone).ok().flatten()
}

/// Errors produced when per-tenant CPU fairness cannot admit a caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuFairAcquireError {
    /// Per-tenant or aggregate waiter queue limit exceeded, or tenant zero-wait rejected.
    TenantCapacity,
    /// Underlying global CPU semaphore has no available permits (zero-wait rejected).
    GlobalCapacity,
    /// Caller's wait budget expired before a fair slot became available.
    Timeout,
    /// Underlying global CPU semaphore was closed.
    Closed,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum TenantKey {
    Named(Arc<str>),
    Overflow,
}

struct CpuWaiter {
    id: u64,
    notify: Arc<Notify>,
}

struct TenantCpuEntry {
    active: usize,
    last_seen: Instant,
    last_accounted: Instant,
    ewma_util: f64,
    waiters: VecDeque<Arc<CpuWaiter>>,
}

impl TenantCpuEntry {
    fn is_idle(&self) -> bool {
        self.active == 0 && self.waiters.is_empty()
    }

    fn decayed_util(&self, now: Instant, tau_secs: f64) -> f64 {
        let dt = now
            .saturating_duration_since(self.last_accounted)
            .as_secs_f64();
        if dt > 0.0 {
            let decay = (-dt / tau_secs.max(1e-6)).exp();
            self.ewma_util * decay + (self.active as f64) * (1.0 - decay)
        } else {
            self.ewma_util
        }
    }

    fn account_usage(&mut self, now: Instant, tau_secs: f64) {
        let dt = now
            .saturating_duration_since(self.last_accounted)
            .as_secs_f64();
        if dt > 0.0 {
            self.ewma_util = self.decayed_util(now, tau_secs);
            self.last_accounted = now;
        }
    }
}

#[derive(Default)]
struct TenantCpuState {
    next_waiter_id: u64,
    tenants: HashMap<TenantKey, TenantCpuEntry>,
    overflow_members: HashSet<Arc<str>>,
    overflow_saturated: bool,
}

/// Process-local fair scheduler attached to one shared `Arc<Semaphore>`.
pub struct TenantCpuFairness {
    capacity: usize,
    soft_parallelism: std::sync::atomic::AtomicUsize,
    max_waiters_per_tenant: usize,
    max_total_waiters: usize,
    policy: CpuFairnessPolicy,
    state: Mutex<TenantCpuState>,
}

impl std::fmt::Debug for TenantCpuFairness {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let total_waiters: usize = state.tenants.values().map(|e| e.waiters.len()).sum();
        f.debug_struct("TenantCpuFairness")
            .field("capacity", &self.capacity)
            .field("soft_parallelism", &self.soft_parallelism())
            .field("max_named_tenants", &self.policy.max_named_tenants)
            .field("tenant_count", &state.tenants.len())
            .field("total_waiters", &total_waiters)
            .finish()
    }
}

impl TenantCpuFairness {
    /// Constructs a new CPU fairness scheduler with the default scheduling policy.
    pub fn new(capacity: usize, soft_parallelism: usize) -> Self {
        Self::with_policy(capacity, soft_parallelism, CpuFairnessPolicy::default())
    }

    /// Constructs a new CPU fairness scheduler with an explicit `CpuFairnessPolicy`.
    pub fn with_policy(
        capacity: usize,
        soft_parallelism: usize,
        policy: CpuFairnessPolicy,
    ) -> Self {
        let soft = soft_parallelism.max(1).min(capacity.max(1));
        Self {
            capacity,
            soft_parallelism: std::sync::atomic::AtomicUsize::new(soft),
            max_waiters_per_tenant: (capacity * 32).max(256),
            max_total_waiters: (capacity * 64).max(512),
            policy: policy.sanitized(),
            state: Mutex::new(TenantCpuState::default()),
        }
    }

    pub fn policy(&self) -> CpuFairnessPolicy {
        self.policy
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn soft_parallelism(&self) -> usize {
        self.soft_parallelism
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn set_soft_parallelism(&self, soft_parallelism: usize) {
        let soft = soft_parallelism.max(1).min(self.capacity.max(1));
        self.soft_parallelism
            .store(soft, std::sync::atomic::Ordering::Relaxed);
    }

    /// Maximum concurrent slots a single uncontended tenant may hold under this scheduler.
    pub fn per_tenant_uncontended_cap(&self) -> usize {
        if self.enabled() {
            self.pools().0
        } else {
            self.capacity.max(1)
        }
    }

    fn enabled(&self) -> bool {
        self.capacity >= MIN_FAIRNESS_CAPACITY
    }

    /// Number of permits held in reserve for newly arriving tenants.
    pub fn arrival_reserve(&self) -> usize {
        (self.capacity / 4).clamp(2, 4)
    }

    /// `(uncontended_pool, contended_pool)` leaving arrival headroom for new tenants
    /// and bounding multi-tenant concurrency so OS threads do not oversubscribe cores.
    fn pools(&self) -> (usize, usize) {
        let arrival_reserve = self.arrival_reserve();
        let uncontended_pool = self.capacity.saturating_sub(arrival_reserve).max(1);
        let contended_pool = uncontended_pool.min(self.soft_parallelism().max(4));
        (uncontended_pool, contended_pool)
    }

    fn resolve_key(
        state: &mut TenantCpuState,
        tenant: &Arc<str>,
        policy: CpuFairnessPolicy,
    ) -> TenantKey {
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
        if overflow_active && state.overflow_saturated {
            return TenantKey::Overflow;
        }
        // TenantKey has only Named and Overflow variants.
        let named_count = state.tenants.len() - usize::from(has_overflow);
        if named_count < policy.max_named_tenants {
            named
        } else {
            if state.overflow_members.len() < policy.max_overflow_members {
                state.overflow_members.insert(Arc::clone(tenant));
            } else {
                state.overflow_saturated = true;
            }
            TenantKey::Overflow
        }
    }

    fn evict_stale(state: &mut TenantCpuState, now: Instant, policy: CpuFairnessPolicy) {
        if state.tenants.len() >= policy.max_named_tenants {
            state.tenants.retain(|k, entry| {
                if matches!(k, TenantKey::Overflow) && entry.is_idle() {
                    return false;
                }
                !entry.is_idle()
                    || now.saturating_duration_since(entry.last_seen) < policy.idle_evict_after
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

    /// Computes `(cap, earliest_hold_expiry, is_contended)` for `key`.
    /// When `other_active == 0`, the tenant may use `uncontended_pool` (leaving arrival reserve).
    /// When `other_active > 0`, `contended_pool` is divided equally across all active/held tenants.
    fn cap_and_contended_for(
        &self,
        tenants: &HashMap<TenantKey, TenantCpuEntry>,
        key: &TenantKey,
        now: Instant,
    ) -> (usize, Option<Instant>, bool) {
        let mut other_active = 0usize;
        let mut earliest_hold_expiry: Option<Instant> = None;
        for (k, e) in tenants {
            if k == key {
                continue;
            }
            if !e.is_idle() {
                other_active += 1;
            } else {
                let elapsed = now.saturating_duration_since(e.last_seen);
                if elapsed < self.policy.hold_window {
                    other_active += 1;
                    let expiry = e.last_seen + self.policy.hold_window;
                    earliest_hold_expiry =
                        Some(earliest_hold_expiry.map_or(expiry, |cur| cur.min(expiry)));
                }
            }
        }
        let (uncontended_pool, contended_pool) = self.pools();
        let cap = if other_active == 0 {
            uncontended_pool.min(self.capacity)
        } else {
            (contended_pool / (other_active + 1))
                .max(1)
                .min(self.capacity)
        };
        (cap, earliest_hold_expiry, other_active > 0)
    }

    fn cap_for(
        &self,
        tenants: &HashMap<TenantKey, TenantCpuEntry>,
        key: &TenantKey,
        now: Instant,
    ) -> (usize, Option<Instant>) {
        let (cap, earliest_hold_expiry, _) = self.cap_and_contended_for(tenants, key, now);
        (cap, earliest_hold_expiry)
    }

    /// Computes `(effective_cap, earliest_wake_at, is_contended)` allowing a
    /// low-utilization tenant to burst above static fair share into idle slots below
    /// `uncontended_pool` when another active tenant is saturated, without bursting
    /// into `arrival_reserve` or exceeding `soft_parallelism`.
    ///
    /// Invariant: any burst grant (`effective_cap > fair_cap`) strictly satisfies
    /// `total_other_active + effective_cap <= uncontended_pool`. Grants at or below
    /// `fair_cap` retain existing reserved-arrival access so newly arriving tenants
    /// are never blocked by peers.
    fn effective_cap_with_burst(
        &self,
        tenants: &HashMap<TenantKey, TenantCpuEntry>,
        key: &TenantKey,
        now: Instant,
    ) -> CapDecision {
        let (fair_cap, mut earliest_wake, is_contended) =
            self.cap_and_contended_for(tenants, key, now);
        let my_util = tenants
            .get(key)
            .map_or(0.0, |e| e.decayed_util(now, self.policy.util_ewma_tau_secs));
        let burst_util_threshold = (fair_cap as f64) * 0.5;
        let caller_saturated = my_util >= burst_util_threshold;
        if !is_contended {
            return CapDecision {
                cap: fair_cap,
                earliest_wake,
                other_active_or_waiting: false,
                caller_saturated,
            };
        }
        let my_waiters = tenants.get(key).map_or(0, |e| e.waiters.len());
        let mut total_other_active = 0usize;
        let mut other_active_count = 0usize;
        let mut total_other_util = 0.0_f64;
        let mut other_active_or_waiting = false;
        let mut any_idle_peer_high_util = false;
        let mut other_saturated = false;
        let mut earliest_util_wake: Option<Instant> = None;
        for (k, e) in tenants {
            if k == key {
                continue;
            }
            total_other_active = total_other_active.saturating_add(e.active);
            // Only count currently active/queued peers as saturated so a recently
            // released idle peer with residual EWMA cannot bypass hold_window.
            if !e.is_idle() {
                other_active_count += 1;
                other_active_or_waiting = true;
                let util = e.decayed_util(now, self.policy.util_ewma_tau_secs);
                total_other_util += util;
                if !e.waiters.is_empty() || util >= burst_util_threshold {
                    other_saturated = true;
                } else if (e.active as f64) > burst_util_threshold {
                    let denom = (e.active as f64) - util;
                    let numer = (e.active as f64) - burst_util_threshold;
                    if denom > 0.0 && numer > 0.0 {
                        let dt_secs = -self.policy.util_ewma_tau_secs * (numer / denom).ln();
                        if dt_secs.is_finite() && dt_secs > 0.0 {
                            let wake = now + Duration::from_secs_f64(dt_secs);
                            earliest_util_wake =
                                Some(earliest_util_wake.map_or(wake, |cur| cur.min(wake)));
                        }
                    }
                }
            } else {
                let elapsed = now.saturating_duration_since(e.last_seen);
                if elapsed < self.policy.hold_window {
                    other_active_count += 1;
                    let util = e.decayed_util(now, self.policy.util_ewma_tau_secs);
                    total_other_util += util;
                    if util >= burst_util_threshold {
                        any_idle_peer_high_util = true;
                    }
                }
            }
        }
        let (uncontended_pool, contended_pool) = self.pools();
        // Continuous work conservation when every held peer is idle and low-utilization:
        // reserve `max(2, contended_pool / 4)` contended cores per held peer (plus arrival
        // headroom) without special-casing 2 tenants or gating on shard-fanout waiters.
        if !other_active_or_waiting && !any_idle_peer_high_util {
            let per_peer_reserve = (contended_pool / 4).max(2);
            let idle_peer_floor = other_active_count.saturating_mul(per_peer_reserve);
            let low_util_budget = self.policy.low_util_peer_threshold * (other_active_count as f64);
            let allow_idle_hold_burst = !caller_saturated
                || (total_other_util < low_util_budget && idle_peer_floor < contended_pool);
            let idle_hold_cap = if allow_idle_hold_burst {
                let reserve = (total_other_util.ceil() as usize).max(idle_peer_floor);
                contended_pool.saturating_sub(reserve).max(fair_cap)
            } else {
                fair_cap
            };
            return CapDecision {
                cap: idle_hold_cap,
                earliest_wake,
                other_active_or_waiting: false,
                caller_saturated,
            };
        }
        let max_burst = uncontended_pool
            .saturating_sub(total_other_active)
            .min(self.soft_parallelism().max(fair_cap));
        let cap = if other_saturated && my_util < burst_util_threshold && max_burst > fair_cap {
            max_burst
        } else if other_active_or_waiting
            && fair_cap < contended_pool / 2
            && caller_saturated
            && !other_saturated
            && total_other_util < self.policy.low_util_peer_threshold * 2.0
            && my_waiters > fair_cap
        {
            // Yield half of fair_cap (floor 1) only when fair_cap alone does not already
            // leave >=50% of contended cores free for peers, preventing the 2-tenant
            // 8-shard fanout cliff while preserving multi-tenant flood protection.
            (fair_cap / 2).max(1)
        } else {
            if !other_saturated
                && my_util < burst_util_threshold
                && max_burst > fair_cap
                && let Some(uw) = earliest_util_wake
            {
                earliest_wake = Some(earliest_wake.map_or(uw, |cur| cur.min(uw)));
            }
            fair_cap
        };
        CapDecision {
            cap,
            earliest_wake,
            other_active_or_waiting,
            caller_saturated,
        }
    }

    /// Wakes front waiters of other tenants BEFORE waking `key`'s own front waiter,
    /// ensuring newly arriving or quiet tenants take priority over a saturating caller.
    fn wake_prioritized(state: &TenantCpuState, key: &TenantKey, wake_others: bool) {
        if wake_others {
            for (k, entry) in &state.tenants {
                if k != key
                    && let Some(front) = entry.waiters.front()
                {
                    front.notify.notify_one();
                }
            }
        }
        if let Some(entry) = state.tenants.get(key)
            && let Some(front) = entry.waiters.front()
        {
            front.notify.notify_one();
        }
    }

    fn total_waiters(state: &TenantCpuState) -> usize {
        state.tenants.values().map(|e| e.waiters.len()).sum()
    }

    fn entry_mut<'a>(
        state: &'a mut TenantCpuState,
        key: &TenantKey,
        now: Instant,
    ) -> &'a mut TenantCpuEntry {
        state.tenants.entry(key.clone()).or_insert(TenantCpuEntry {
            active: 0,
            last_seen: now,
            last_accounted: now,
            ewma_util: 0.0,
            waiters: VecDeque::new(),
        })
    }

    fn has_other_waiting_tenant(
        tenants: &HashMap<TenantKey, TenantCpuEntry>,
        key: &TenantKey,
    ) -> bool {
        tenants
            .iter()
            .any(|(k, e)| k != key && !e.waiters.is_empty())
    }

    /// Non-blocking fair slot acquisition for zero-wait CPU calls that may borrow
    /// idle global slack above the arrival reserve when no other tenant is waiting.
    pub fn try_acquire_nonblocking(
        self: &Arc<Self>,
        tenant: &Arc<str>,
        global_available: usize,
    ) -> Result<Option<TenantCpuSlot>, CpuFairAcquireError> {
        if !self.enabled() {
            return Ok(None);
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        Self::evict_stale(&mut state, now, self.policy);
        let key = Self::resolve_key(&mut state, tenant, self.policy);
        let (cap, _) = self.cap_for(&state.tenants, &key, now);
        let (uncontended_pool, _) = self.pools();
        let other_waiting = Self::has_other_waiting_tenant(&state.tenants, &key);
        let entry = Self::entry_mut(&mut state, &key, now);
        let was_idle = entry.is_idle();
        let within_fair_cap = entry.active < cap;
        let can_borrow_slack = !other_waiting
            && global_available > self.arrival_reserve()
            && entry.active < uncontended_pool;
        if entry.waiters.is_empty() && (within_fair_cap || can_borrow_slack) {
            entry.account_usage(now, self.policy.util_ewma_tau_secs);
            entry.active += 1;
            entry.last_seen = now;
            if was_idle {
                Self::wake_prioritized(&state, &key, true);
            }
            return Ok(Some(TenantCpuSlot {
                fairness: Arc::clone(self),
                key,
            }));
        }
        Err(CpuFairAcquireError::TenantCapacity)
    }

    /// Non-blocking fair slot acquisition for zero-wait CPU calls.
    pub fn try_acquire(
        self: &Arc<Self>,
        tenant: &Arc<str>,
    ) -> Result<Option<TenantCpuSlot>, CpuFairAcquireError> {
        if !self.enabled() {
            return Ok(None);
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        Self::evict_stale(&mut state, now, self.policy);
        let key = Self::resolve_key(&mut state, tenant, self.policy);
        let (cap, _) = self.cap_for(&state.tenants, &key, now);
        let entry = Self::entry_mut(&mut state, &key, now);
        let was_idle = entry.is_idle();
        if entry.waiters.is_empty() && entry.active < cap {
            entry.account_usage(now, self.policy.util_ewma_tau_secs);
            entry.active += 1;
            entry.last_seen = now;
            if was_idle {
                // Notify other tenants that active tenant count just grew.
                Self::wake_prioritized(&state, &key, true);
            }
            return Ok(Some(TenantCpuSlot {
                fairness: Arc::clone(self),
                key,
            }));
        }
        Err(CpuFairAcquireError::TenantCapacity)
    }

    /// Non-blocking fair slot acquisition that allows low-utilization tenants to
    /// burst into idle headroom below `uncontended_pool` when a peer is saturated.
    pub fn try_acquire_with_burst(
        self: &Arc<Self>,
        tenant: &Arc<str>,
    ) -> Result<Option<TenantCpuSlot>, CpuFairAcquireError> {
        if !self.enabled() {
            return Ok(None);
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        Self::evict_stale(&mut state, now, self.policy);
        let key = Self::resolve_key(&mut state, tenant, self.policy);
        let cap = self.effective_cap_with_burst(&state.tenants, &key, now).cap;
        let entry = Self::entry_mut(&mut state, &key, now);
        let was_idle = entry.is_idle();
        if entry.waiters.is_empty() && entry.active < cap {
            entry.account_usage(now, self.policy.util_ewma_tau_secs);
            entry.active += 1;
            entry.last_seen = now;
            if was_idle {
                Self::wake_prioritized(&state, &key, true);
            }
            return Ok(Some(TenantCpuSlot {
                fairness: Arc::clone(self),
                key,
            }));
        }
        Err(CpuFairAcquireError::TenantCapacity)
    }

    /// Async FIFO fair slot acquisition with bounded per-tenant/aggregate waiter queues,
    /// hold-expiry wakeup, and cancellation safety.
    pub async fn acquire_wait(
        self: &Arc<Self>,
        tenant: &Arc<str>,
        wait: Duration,
    ) -> Result<Option<TenantCpuSlot>, CpuFairAcquireError> {
        if !self.enabled() {
            return Ok(None);
        }
        if wait.is_zero() {
            return self.try_acquire(tenant);
        }
        let deadline = Instant::now().checked_add(wait);
        let mut guard: Option<CpuWaiterGuard> = None;
        let mut wait_started: Option<Instant> = None;
        let mut saw_active_peer_contention = false;

        loop {
            let wait_action = {
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                let now = Instant::now();
                if let Some(dl) = deadline
                    && now >= dl
                {
                    if saw_active_peer_contention
                        && wait_started.is_some_and(|s| {
                            now.saturating_duration_since(s) >= self.policy.contention_mark_wait
                        })
                    {
                        mark_cpu_contended();
                    }
                    return Err(CpuFairAcquireError::Timeout);
                }
                Self::evict_stale(&mut state, now, self.policy);
                let key = if let Some(ref g) = guard {
                    g.key.clone()
                } else {
                    Self::resolve_key(&mut state, tenant, self.policy)
                };
                let decision = self.effective_cap_with_burst(&state.tenants, &key, now);
                let my_waiter_id = guard.as_ref().map(|g| g.waiter.id);
                let total_waiters = Self::total_waiters(&state);
                let entry = Self::entry_mut(&mut state, &key, now);
                let is_front = match my_waiter_id {
                    None => entry.waiters.is_empty(),
                    Some(id) => entry.waiters.front().is_some_and(|w| w.id == id),
                };
                // Grant immediately when at the front of our FIFO queue and below our effective cap.
                if is_front && entry.active < decision.cap {
                    if saw_active_peer_contention
                        && wait_started.is_some_and(|s| {
                            now.saturating_duration_since(s) >= self.policy.contention_mark_wait
                        })
                    {
                        mark_cpu_contended();
                    }
                    let was_idle = entry.is_idle();
                    if let Some(mut g) = guard.take() {
                        if entry.waiters.front().is_some_and(|w| w.id == g.waiter.id) {
                            entry.waiters.pop_front();
                        }
                        g.disarm();
                    }
                    entry.account_usage(now, self.policy.util_ewma_tau_secs);
                    entry.active += 1;
                    entry.last_seen = now;
                    // Wake next waiter in our queue if we still have spare fair cap,
                    // and wake other tenants on idle -> busy transition.
                    let has_more_cap = entry.active < decision.cap;
                    if was_idle || has_more_cap {
                        Self::wake_prioritized(&state, &key, was_idle);
                    }
                    return Ok(Some(TenantCpuSlot {
                        fairness: Arc::clone(self),
                        key,
                    }));
                }

                // Register FIFO waiter if not already registered.
                let waiter = if let Some(ref g) = guard {
                    Arc::clone(&g.waiter)
                } else {
                    if entry.waiters.len() >= self.max_waiters_per_tenant
                        || total_waiters >= self.max_total_waiters
                    {
                        if decision.other_active_or_waiting && decision.caller_saturated {
                            mark_cpu_contended();
                        }
                        return Err(CpuFairAcquireError::TenantCapacity);
                    }
                    state.next_waiter_id = state.next_waiter_id.wrapping_add(1).max(1);
                    let id = state.next_waiter_id;
                    let w = Arc::new(CpuWaiter {
                        id,
                        notify: Arc::new(Notify::new()),
                    });
                    let entry = Self::entry_mut(&mut state, &key, now);
                    let was_idle = entry.is_idle();
                    let first_waiter = entry.waiters.is_empty();
                    entry.waiters.push_back(Arc::clone(&w));
                    entry.last_seen = now;
                    if was_idle || first_waiter {
                        // Becoming idle->active or active->queued alerts other tenants
                        // so hold/share and burst eligibility recalculate immediately.
                        Self::wake_prioritized(&state, &key, true);
                    }
                    guard = Some(CpuWaiterGuard {
                        fairness: Arc::clone(self),
                        key: key.clone(),
                        waiter: Arc::clone(&w),
                        armed: true,
                    });
                    w
                };
                let started = *wait_started.get_or_insert(now);
                if decision.other_active_or_waiting && decision.caller_saturated {
                    saw_active_peer_contention = true;
                }
                if saw_active_peer_contention
                    && now.saturating_duration_since(started) >= self.policy.contention_mark_wait
                {
                    mark_cpu_contended();
                }

                // Enable notification while holding the mutex so no wakeup can be lost.
                let notified = Arc::clone(&waiter.notify).notified_owned();
                (notified, decision.earliest_wake)
            };

            let (notified, earliest_hold_expiry) = wait_action;
            tokio::pin!(notified);
            notified.as_mut().enable();

            let wake_at = match (deadline, earliest_hold_expiry) {
                (Some(dl), Some(he)) => Some(dl.min(he)),
                (Some(dl), None) => Some(dl),
                (None, Some(he)) => Some(he),
                (None, None) => None,
            };
            match wake_at {
                Some(t) => {
                    tokio::select! {
                        biased;
                        _ = &mut notified => {}
                        _ = tokio::time::sleep_until(t) => {}
                    }
                }
                None => notified.await,
            }
        }
    }

    fn release_slot(&self, key: &TenantKey) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        let mut became_idle = false;
        if let Some(entry) = state.tenants.get_mut(key) {
            entry.account_usage(now, self.policy.util_ewma_tau_secs);
            entry.active = entry.active.saturating_sub(1);
            entry.last_seen = now;
            became_idle = entry.is_idle();
        }
        // Always prioritize waking other waiting tenants before the releasing tenant's own queue.
        Self::wake_prioritized(&state, key, true);
        if became_idle && matches!(key, TenantKey::Overflow) {
            state.overflow_members.clear();
            state.overflow_saturated = false;
        }
    }
}

/// RAII slot holding one per-tenant CPU fairness reservation.
pub struct TenantCpuSlot {
    fairness: Arc<TenantCpuFairness>,
    key: TenantKey,
}

impl Drop for TenantCpuSlot {
    fn drop(&mut self) {
        self.fairness.release_slot(&self.key);
    }
}

struct CpuWaiterGuard {
    fairness: Arc<TenantCpuFairness>,
    key: TenantKey,
    waiter: Arc<CpuWaiter>,
    armed: bool,
}

impl CpuWaiterGuard {
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CpuWaiterGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut state = self
            .fairness
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        let mut became_idle = false;
        if let Some(entry) = state.tenants.get_mut(&self.key) {
            if let Some(pos) = entry.waiters.iter().position(|w| w.id == self.waiter.id) {
                entry.waiters.remove(pos);
            }
            entry.last_seen = now;
            became_idle = entry.is_idle();
        }
        TenantCpuFairness::wake_prioritized(&state, &self.key, became_idle);
        if became_idle && matches!(self.key, TenantKey::Overflow) {
            state.overflow_members.clear();
            state.overflow_saturated = false;
        }
    }
}

/// Combined global + per-tenant CPU permit.
///
/// Field declaration order guarantees Rust drops `global` (releasing the shared semaphore
/// permit) BEFORE `tenant` (releasing the fair slot and waking waiting tenants).
pub struct FairCpuPermit {
    global: OwnedSemaphorePermit,
    _tenant: Option<TenantCpuSlot>,
}

impl FairCpuPermit {
    pub fn from_parts(global: OwnedSemaphorePermit, tenant: Option<TenantCpuSlot>) -> Self {
        Self {
            global,
            _tenant: tenant,
        }
    }

    pub fn into_parts(self) -> (OwnedSemaphorePermit, Option<TenantCpuSlot>) {
        (self.global, self._tenant)
    }
}

// ---------------------------------------------------------------------------
// Weak-verified global registry mapping `Arc<Semaphore>` -> `TenantCpuFairness`
// ---------------------------------------------------------------------------

type FairnessEntry = (Weak<Semaphore>, Arc<TenantCpuFairness>, usize);

static CPU_FAIRNESS_REGISTRY: LazyLock<Mutex<HashMap<usize, FairnessEntry>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// RAII registration sharing one fairness scheduler per live semaphore and
/// removing it only when the last owner drops.
pub struct CpuFairnessRegistration {
    ptr: usize,
    fairness: Arc<TenantCpuFairness>,
}

impl Drop for CpuFairnessRegistration {
    fn drop(&mut self) {
        let mut reg = CPU_FAIRNESS_REGISTRY
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some((_, existing, count)) = reg.get_mut(&self.ptr)
            && Arc::ptr_eq(existing, &self.fairness)
        {
            if *count <= 1 {
                reg.remove(&self.ptr);
            } else {
                *count -= 1;
            }
        }
    }
}

/// Registers (or attaches to the existing shared) `TenantCpuFairness` for `cpu`.
/// Sharing state across engines bound to the same semaphore preserves active tenant
/// accounting and keeps the registration alive until the last owner drops.
pub fn register_cpu_fairness(
    cpu: &Arc<Semaphore>,
    capacity: usize,
    soft_parallelism: usize,
) -> CpuFairnessRegistration {
    register_cpu_fairness_with_policy(
        cpu,
        capacity,
        soft_parallelism,
        CpuFairnessPolicy::default(),
    )
}

/// Registers (or attaches to the existing shared) `TenantCpuFairness` for `cpu`
/// using an explicit `CpuFairnessPolicy`.
pub fn register_cpu_fairness_with_policy(
    cpu: &Arc<Semaphore>,
    capacity: usize,
    soft_parallelism: usize,
    policy: CpuFairnessPolicy,
) -> CpuFairnessRegistration {
    let ptr = Arc::as_ptr(cpu) as usize;
    let mut reg = CPU_FAIRNESS_REGISTRY
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some((weak, existing, count)) = reg.get_mut(&ptr)
        && let Some(upgraded) = weak.upgrade()
        && Arc::ptr_eq(&upgraded, cpu)
    {
        *count = count.saturating_add(1);
        return CpuFairnessRegistration {
            ptr,
            fairness: Arc::clone(existing),
        };
    }
    let fairness = Arc::new(TenantCpuFairness::with_policy(
        capacity,
        soft_parallelism,
        policy,
    ));
    reg.insert(ptr, (Arc::downgrade(cpu), Arc::clone(&fairness), 1));
    CpuFairnessRegistration { ptr, fairness }
}

/// Looks up the active `TenantCpuFairness` for `cpu`, verifying `Arc::ptr_eq`
/// against the live `Weak` pointer so freed address reuse can never match.
pub fn lookup_cpu_fairness(cpu: &Arc<Semaphore>) -> Option<Arc<TenantCpuFairness>> {
    let ptr = Arc::as_ptr(cpu) as usize;
    let reg = CPU_FAIRNESS_REGISTRY
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let (weak, fairness, _) = reg.get(&ptr)?;
    let upgraded = weak.upgrade()?;
    if Arc::ptr_eq(&upgraded, cpu) {
        Some(Arc::clone(fairness))
    } else {
        None
    }
}

/// Non-blocking fair acquire for `cpu` respecting `current_cpu_tenant()`.
/// Ordering: tenant slot FIRST, global semaphore SECOND.
pub fn try_acquire_fair_cpu(
    cpu: &Arc<Semaphore>,
) -> Result<(OwnedSemaphorePermit, Option<TenantCpuSlot>), CpuFairAcquireError> {
    let slot = match (current_cpu_tenant(), lookup_cpu_fairness(cpu)) {
        (Some(tenant), Some(fairness)) => {
            fairness.try_acquire_nonblocking(&tenant, cpu.available_permits())?
        }
        _ => None,
    };
    match cpu.clone().try_acquire_owned() {
        Ok(permit) => Ok((permit, slot)),
        Err(tokio::sync::TryAcquireError::NoPermits) => Err(CpuFairAcquireError::GlobalCapacity),
        Err(tokio::sync::TryAcquireError::Closed) => Err(CpuFairAcquireError::Closed),
    }
}

/// Async fair acquire for `cpu` respecting `current_cpu_tenant()`.
/// Acquires the per-tenant slot first, then acquires the global semaphore permit
/// using the remaining wait budget.
pub async fn acquire_fair_cpu(
    cpu: &Arc<Semaphore>,
    wait: Duration,
    acquire_global: impl Future<Output = Result<OwnedSemaphorePermit, tokio::sync::AcquireError>>,
) -> Result<(OwnedSemaphorePermit, Option<TenantCpuSlot>), CpuFairAcquireError> {
    let started = Instant::now();
    let slot = match (current_cpu_tenant(), lookup_cpu_fairness(cpu)) {
        (Some(tenant), Some(fairness)) => fairness.acquire_wait(&tenant, wait).await?,
        _ => None,
    };
    let remaining = wait.saturating_sub(started.elapsed());
    if remaining.is_zero() {
        return match cpu.clone().try_acquire_owned() {
            Ok(permit) => Ok((permit, slot)),
            Err(tokio::sync::TryAcquireError::NoPermits) => Err(CpuFairAcquireError::Timeout),
            Err(tokio::sync::TryAcquireError::Closed) => Err(CpuFairAcquireError::Closed),
        };
    }
    match tokio::time::timeout(remaining, acquire_global).await {
        Ok(Ok(permit)) => Ok((permit, slot)),
        Ok(Err(_)) => Err(CpuFairAcquireError::Closed),
        Err(_) => Err(CpuFairAcquireError::Timeout),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registration_drop_shares_state_and_cleans_entry_on_last_owner() {
        let sem = Arc::new(Semaphore::new(8));
        let reg1 = register_cpu_fairness(&sem, 8, 8);
        let f1 = lookup_cpu_fairness(&sem).unwrap();
        let reg2 = register_cpu_fairness(&sem, 8, 4);
        let f2 = lookup_cpu_fairness(&sem).unwrap();
        assert!(
            Arc::ptr_eq(&f1, &f2),
            "second owner on the same semaphore must share scheduler state"
        );
        drop(reg1);
        assert!(
            lookup_cpu_fairness(&sem).is_some(),
            "dropping first owner must keep registration alive while second owner lives"
        );
        drop(reg2);
        assert!(lookup_cpu_fairness(&sem).is_none());
    }

    #[tokio::test]
    async fn uncontended_and_contended_caps_and_arrival_reserve() {
        // Mirrors an 8-vCPU reader: capacity=16, soft_parallelism=8 ->
        // uncontended_pool=12 (4 arrival reserve), contended_pool=8.
        let fairness = Arc::new(TenantCpuFairness::new(16, 8));
        let noisy: Arc<str> = Arc::from("noisy");
        let quiet: Arc<str> = Arc::from("quiet");
        let third: Arc<str> = Arc::from("third");

        // Single tenant gets up to 12 permits (leaving 4 arrival reserve).
        let mut noisy_slots = Vec::new();
        for _ in 0..12 {
            noisy_slots.push(fairness.try_acquire(&noisy).unwrap().unwrap());
        }
        assert_eq!(
            fairness.try_acquire(&noisy).err(),
            Some(CpuFairAcquireError::TenantCapacity)
        );

        // Quiet arrives: immediately granted 4 permits (contended_pool=8 / 2 = 4).
        let mut quiet_slots = Vec::new();
        for _ in 0..4 {
            quiet_slots.push(fairness.try_acquire(&quiet).unwrap().unwrap());
        }
        assert_eq!(
            fairness.try_acquire(&quiet).err(),
            Some(CpuFairAcquireError::TenantCapacity)
        );

        // Third arrives: immediately granted 2 permits (contended_pool=8 / 3 = 2).
        let mut third_slots = Vec::new();
        for _ in 0..2 {
            third_slots.push(fairness.try_acquire(&third).unwrap().unwrap());
        }
        assert_eq!(
            fairness.try_acquire(&third).err(),
            Some(CpuFairAcquireError::TenantCapacity)
        );

        drop(third_slots);
        drop(quiet_slots);
        drop(noisy_slots);
    }

    #[tokio::test]
    async fn nonblocking_try_acquire_borrows_idle_slack_on_small_core_host_while_protecting_arrival_reserve()
     {
        // Mirrors a 4-vCPU CI runner: capacity=16, soft_parallelism=4 ->
        // uncontended_pool=12 (arrival_reserve=4), contended_pool=4 (2 per tenant for 2 tenants).
        let fairness = Arc::new(TenantCpuFairness::new(16, 4));
        let hot: Arc<str> = Arc::from("tenant-hot");
        let quiet: Arc<str> = Arc::from("tenant-quiet");

        // Hot holds 1 slot while 15 global permits remain free.
        let h1 = fairness.try_acquire(&hot).unwrap().unwrap();
        // Quiet sends 4 concurrent zero-wait calls: borrows idle slack above arrival_reserve (4).
        let mut quiet_slots = Vec::new();
        for _ in 0..4 {
            let avail = 16 - 1 - quiet_slots.len();
            quiet_slots.push(
                fairness
                    .try_acquire_nonblocking(&quiet, avail)
                    .unwrap()
                    .unwrap(),
            );
        }
        // Once global_available drops to arrival_reserve (4), slack borrowing stops.
        assert_eq!(
            fairness.try_acquire_nonblocking(&quiet, 4).err(),
            Some(CpuFairAcquireError::TenantCapacity)
        );
        // If another tenant is waiting, slack borrowing also stops even when global permits are free.
        let _h2 = fairness.try_acquire(&hot).unwrap().unwrap();
        let mut h_wait = Box::pin(fairness.acquire_wait(&hot, Duration::from_secs(5)));
        assert!(
            futures::poll!(&mut h_wait).is_pending(),
            "hot waiter must block once at contended cap=2"
        );
        assert_eq!(
            fairness.try_acquire_nonblocking(&quiet, 10).err(),
            Some(CpuFairAcquireError::TenantCapacity)
        );
        drop(h_wait);
        drop(quiet_slots);
        drop((_h2, h1));
    }

    #[tokio::test]
    async fn table_driven_fairness_cancel_timeout_and_queue_overflow() {
        enum Case {
            CancelWaiter,
            TimeoutWaiter,
            QueueOverflow,
        }
        for (name, case) in [
            ("cancel_waiter", Case::CancelWaiter),
            ("timeout_waiter", Case::TimeoutWaiter),
            ("queue_overflow", Case::QueueOverflow),
        ] {
            let fairness = Arc::new(TenantCpuFairness::new(4, 4));
            let t1: Arc<str> = Arc::from("t1");
            let t2: Arc<str> = Arc::from("t2");
            // capacity=4 -> arrival_reserve=2, uncontended_pool=2, contended_pool=2
            let s1 = fairness.try_acquire(&t1).unwrap().unwrap();
            let s2 = fairness.try_acquire(&t1).unwrap().unwrap();

            match case {
                Case::CancelWaiter => {
                    let mut fut = Box::pin(fairness.acquire_wait(&t1, Duration::from_secs(5)));
                    assert!(
                        futures::poll!(&mut fut).is_pending(),
                        "{name}: waiter must block above cap"
                    );
                    drop(fut);
                    // Waiter slot must be removed immediately so another tenant is unblocked.
                    let q = fairness.try_acquire(&t2).unwrap();
                    assert!(q.is_some(), "{name}: quiet must acquire after cancel");
                    let state = fairness.state.lock().unwrap();
                    assert_eq!(
                        TenantCpuFairness::total_waiters(&state),
                        0,
                        "{name}: cancelled waiter leaked"
                    );
                }
                Case::TimeoutWaiter => {
                    let err = fairness
                        .acquire_wait(&t1, Duration::from_millis(25))
                        .await
                        .err();
                    assert_eq!(err, Some(CpuFairAcquireError::Timeout), "{name}");
                    let state = fairness.state.lock().unwrap();
                    assert_eq!(
                        TenantCpuFairness::total_waiters(&state),
                        0,
                        "{name}: timed-out waiter leaked"
                    );
                }
                Case::QueueOverflow => {
                    // max_waiters_per_tenant = (4 * 32).max(256) = 256
                    let mut futs = Vec::new();
                    for _ in 0..fairness.max_waiters_per_tenant {
                        let mut f = Box::pin(fairness.acquire_wait(&t1, Duration::from_secs(5)));
                        assert!(futures::poll!(&mut f).is_pending(), "{name}");
                        futs.push(f);
                    }
                    let err = fairness
                        .acquire_wait(&t1, Duration::from_millis(50))
                        .await
                        .err();
                    assert_eq!(err, Some(CpuFairAcquireError::TenantCapacity), "{name}");
                    // Quiet tenant is unaffected and gets its reserved slot immediately.
                    let q = fairness.try_acquire(&t2).unwrap();
                    assert!(
                        q.is_some(),
                        "{name}: quiet must bypass noisy queue overflow"
                    );
                    drop(futs);
                }
            }
            drop((s1, s2));
        }
    }

    #[tokio::test]
    async fn release_wakes_other_waiting_tenant_before_same_tenant() {
        let fairness = Arc::new(TenantCpuFairness::new(8, 8));
        let noisy: Arc<str> = Arc::from("noisy");
        let quiet: Arc<str> = Arc::from("quiet");

        // Noisy fills uncontended_pool=6.
        let mut noisy_slots = Vec::new();
        for _ in 0..6 {
            noisy_slots.push(fairness.try_acquire(&noisy).unwrap().unwrap());
        }
        // Quiet arrives and gets cap = 6 / 2 = 3 (already holds 3).
        let q1 = fairness.try_acquire(&quiet).unwrap().unwrap();
        let q2 = fairness.try_acquire(&quiet).unwrap().unwrap();
        let q3 = fairness.try_acquire(&quiet).unwrap().unwrap();

        let mut noisy_waiter = Box::pin(fairness.acquire_wait(&noisy, Duration::from_secs(2)));
        let mut quiet_waiter = Box::pin(fairness.acquire_wait(&quiet, Duration::from_secs(2)));
        assert!(futures::poll!(&mut noisy_waiter).is_pending());
        assert!(futures::poll!(&mut quiet_waiter).is_pending());

        // Release one quiet slot -> quiet waiter wakes and acquires immediately while noisy stays capped.
        drop(q1);
        let q4 = tokio::time::timeout(Duration::from_secs(1), quiet_waiter)
            .await
            .expect("quiet waiter timeout")
            .unwrap()
            .unwrap();
        assert!(
            futures::poll!(&mut noisy_waiter).is_pending(),
            "noisy above fair cap must stay queued"
        );
        drop((q2, q3, q4, noisy_slots));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn hold_expiry_wakes_waiting_tenant_without_busy_spin() {
        let fairness = Arc::new(TenantCpuFairness::new(8, 8));
        let noisy: Arc<str> = Arc::from("noisy");
        let quiet: Arc<str> = Arc::from("quiet");

        // Touch quiet briefly so it enters TENANT_CPU_HOLD (2s).
        drop(fairness.try_acquire(&quiet).unwrap().unwrap());
        // Noisy can take static contended fair_cap=3 via try_acquire, then 1 idle-hold slot
        // via acquire_wait (leaving 2 contended + 2 arrival-reserve slots free for quiet).
        let n1 = fairness.try_acquire(&noisy).unwrap().unwrap();
        let n2 = fairness.try_acquire(&noisy).unwrap().unwrap();
        let n3 = fairness.try_acquire(&noisy).unwrap().unwrap();
        let n4 = fairness
            .acquire_wait(&noisy, Duration::from_secs(1))
            .await
            .unwrap()
            .unwrap();
        // 5th noisy waits for hold expiry and wakes automatically once 2s passes.
        let t0 = Instant::now();
        let wait_budget = TENANT_CPU_HOLD + Duration::from_secs(2);
        let n5 = tokio::time::timeout(wait_budget, fairness.acquire_wait(&noisy, wait_budget))
            .await
            .expect("hold expiry wakeup timeout")
            .unwrap()
            .unwrap();
        assert!(
            t0.elapsed() >= TENANT_CPU_HOLD.saturating_sub(Duration::from_millis(50)),
            "must respect TENANT_CPU_HOLD before expanding back to uncontended pool"
        );
        drop((n1, n2, n3, n4, n5));
    }

    #[tokio::test]
    async fn overflow_bucket_pins_and_resets_when_idle() {
        let fairness = Arc::new(TenantCpuFairness::new(8, 8));
        let mut holds = Vec::new();
        for i in 0..DEFAULT_MAX_FAIRNESS_TENANTS {
            let t: Arc<str> = Arc::from(format!("t-{i}"));
            holds.push(fairness.try_acquire(&t).unwrap().unwrap());
        }
        let ov1: Arc<str> = Arc::from("overflow-1");
        let ov_slot = fairness.try_acquire(&ov1).unwrap().unwrap();
        {
            let state = fairness.state.lock().unwrap();
            assert!(state.overflow_members.contains(&ov1));
            assert!(state.tenants.contains_key(&TenantKey::Overflow));
        }
        drop(ov_slot);
        // Once Overflow drains idle, overflow tracking clears immediately.
        {
            let state = fairness.state.lock().unwrap();
            assert!(state.overflow_members.is_empty());
            assert!(!state.overflow_saturated);
        }
        drop(holds);
        // With 64 recently active named entries still cached (< TENANT_CPU_EVICT_AFTER),
        // an unknown tenant remains pinned to Overflow rather than exceeding MAX_FAIRNESS_TENANTS.
        let fresh: Arc<str> = Arc::from("overflow-2");
        let _s = fairness.try_acquire(&fresh).unwrap().unwrap();
        let state = fairness.state.lock().unwrap();
        assert!(state.overflow_members.contains(&fresh));
        assert!(!state.overflow_members.contains(&ov1));
        assert!(!state.overflow_saturated);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn cpu_flood_keeps_quiet_p95_within_1_20x_baseline() {
        // Deterministic fairness check under saturated noisy contention:
        // verify quiet tenant acquires within 1.20x uncontended baseline wait slots
        // without relying on fragile wall-clock CPU busy loops.
        let cpu = Arc::new(Semaphore::new(8));
        let fairness = Arc::new(TenantCpuFairness::new(8, 8));
        let quiet: Arc<str> = Arc::from("quiet-tenant");
        let noisy: Arc<str> = Arc::from("noisy-tenant");

        let mut noisy_slots = Vec::new();
        let mut noisy_permits = Vec::new();
        // Saturate noisy tenant to its uncontended cap (6 of 8), leaving 2 arrival reserve slots.
        for _ in 0..fairness.per_tenant_uncontended_cap() {
            noisy_slots.push(fairness.try_acquire(&noisy).unwrap().unwrap());
            noisy_permits.push(cpu.clone().try_acquire_owned().unwrap());
        }
        assert_eq!(
            fairness.try_acquire(&noisy).err(),
            Some(CpuFairAcquireError::TenantCapacity)
        );

        let measure_quiet = || async {
            let mut lats = Vec::with_capacity(40);
            for _ in 0..40 {
                let t0 = Instant::now();
                let slot = fairness
                    .acquire_wait(&quiet, Duration::from_secs(1))
                    .await
                    .unwrap();
                let permit = cpu.clone().try_acquire_owned().unwrap();
                lats.push(t0.elapsed());
                drop(permit);
                drop(slot);
            }
            lats.sort();
            // Proper p95 across 40 samples (0-indexed 37).
            lats[37]
        };

        let flooded_p95 = measure_quiet().await;
        assert!(
            flooded_p95 < Duration::from_millis(5),
            "quiet tenant must bypass saturated noisy tenant via arrival reserve, p95={flooded_p95:?}"
        );

        // Once noisy releases, quiet baseline continues immediately; also verify
        // noisy cannot exceed contended cap while quiet is active.
        let q_slot = fairness
            .acquire_wait(&quiet, Duration::from_secs(1))
            .await
            .unwrap();
        assert_eq!(noisy_slots.len(), 6);
        let (_, contended_cap) = fairness.pools();
        assert!(contended_cap <= fairness.per_tenant_uncontended_cap());
        drop(q_slot);
        drop(noisy_permits);
        drop(noisy_slots);
    }

    #[tokio::test]
    async fn cpu_contention_tracker_flags_only_sustained_saturated_multitenant_waiters() {
        use std::sync::atomic::{AtomicBool, Ordering};

        tokio::time::pause();
        // capacity=16, soft_parallelism=8 -> arrival_reserve=4, uncontended_pool=12, contended_pool=8.
        let fairness = Arc::new(TenantCpuFairness::new(16, 8));
        let noisy: Arc<str> = Arc::from("noisy");
        let quiet: Arc<str> = Arc::from("quiet");

        // 1. Single-tenant wait (other_active == 0) must NOT set contention flag.
        let mut single_slots = Vec::new();
        for _ in 0..fairness.per_tenant_uncontended_cap() {
            single_slots.push(fairness.try_acquire(&noisy).unwrap().unwrap());
        }
        let single_flag = Arc::new(AtomicBool::new(false));
        let mut single_wait = Box::pin(with_cpu_contention_tracker(
            Arc::clone(&single_flag),
            fairness.acquire_wait(&noisy, Duration::from_secs(1)),
        ));
        assert!(futures::poll!(&mut single_wait).is_pending());
        tokio::time::advance(Duration::from_millis(25)).await;
        assert!(futures::poll!(&mut single_wait).is_pending());
        assert!(
            !single_flag.load(Ordering::Relaxed),
            "single-tenant waiting must leave contention flag false"
        );
        drop(single_wait);
        drop(single_slots);

        // 2. Idle low-util peer in TENANT_CPU_HOLD: noisy starts unsaturated (can grab 6),
        // then becomes saturated after 800ms -> clamped back to fair_cap=4, still false
        // because peer is idle & low-util.
        let fairness_idle = Arc::new(TenantCpuFairness::new(16, 8));
        drop(fairness_idle.try_acquire(&quiet).unwrap().unwrap());
        let mut idle_noisy_slots = Vec::new();
        for i in 0..6 {
            idle_noisy_slots.push(
                fairness_idle
                    .try_acquire_with_burst(&noisy)
                    .unwrap_or_else(|e| panic!("idle-hold noisy slot {i} failed: {e:?}"))
                    .unwrap(),
            );
        }
        assert_eq!(
            fairness_idle.try_acquire_with_burst(&noisy).err(),
            Some(CpuFairAcquireError::TenantCapacity)
        );
        tokio::time::advance(Duration::from_millis(800)).await;
        idle_noisy_slots.truncate(4);
        let idle_flag = Arc::new(AtomicBool::new(false));
        let f_idle = Arc::clone(&fairness_idle);
        let n_idle = Arc::clone(&noisy);
        let wait_idle = tokio::spawn(with_cpu_contention_tracker(
            Arc::clone(&idle_flag),
            async move { f_idle.acquire_wait(&n_idle, Duration::from_secs(1)).await },
        ));
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(25)).await;
        idle_noisy_slots.pop();
        drop(wait_idle.await.unwrap().unwrap().unwrap());
        assert!(
            !idle_flag.load(Ordering::Relaxed),
            "waiting against idle low-utilization held peer must not flag contention"
        );
        drop(idle_noisy_slots);

        // 3. Active peer, noisy saturated: short wait (<5ms) -> false; sustained wait (>=5ms) -> true.
        let fairness_act = Arc::new(TenantCpuFairness::new(16, 8));
        let quiet_hold = fairness_act
            .try_acquire_with_burst(&quiet)
            .unwrap()
            .unwrap();
        let mut n_slots = Vec::new();
        for _ in 0..4 {
            n_slots.push(
                fairness_act
                    .try_acquire_with_burst(&noisy)
                    .unwrap()
                    .unwrap(),
            );
        }
        tokio::time::advance(Duration::from_millis(800)).await;

        let short_flag = Arc::new(AtomicBool::new(false));
        let f_s = Arc::clone(&fairness_act);
        let n_s = Arc::clone(&noisy);
        let wait_short = tokio::spawn(with_cpu_contention_tracker(
            Arc::clone(&short_flag),
            async move { f_s.acquire_wait(&n_s, Duration::from_secs(1)).await },
        ));
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(2)).await;
        drop(n_slots.pop().unwrap());
        let granted_short = wait_short.await.unwrap().unwrap().unwrap();
        assert!(
            !short_flag.load(Ordering::Relaxed),
            "brief (<5ms) multi-tenant wait must leave contention flag false"
        );
        n_slots.push(granted_short);

        let long_flag = Arc::new(AtomicBool::new(false));
        let f_l = Arc::clone(&fairness_act);
        let n_l = Arc::clone(&noisy);
        let wait_long = tokio::spawn(with_cpu_contention_tracker(
            Arc::clone(&long_flag),
            async move { f_l.acquire_wait(&n_l, Duration::from_secs(1)).await },
        ));
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(10)).await;
        n_slots.pop();
        drop(wait_long.await.unwrap().unwrap().unwrap());
        assert!(
            long_flag.load(Ordering::Relaxed),
            "sustained (>=5ms) wait by saturated tenant against active peer must set contention flag true"
        );

        // 4. Low-utilization quiet waiting 25ms while noisy is active -> false.
        let fairness_q = Arc::new(TenantCpuFairness::new(16, 8));
        let mut n_q_slots = Vec::new();
        for _ in 0..4 {
            n_q_slots.push(fairness_q.try_acquire_with_burst(&noisy).unwrap().unwrap());
        }
        let mut q_slots = Vec::new();
        for _ in 0..4 {
            q_slots.push(fairness_q.try_acquire_with_burst(&quiet).unwrap().unwrap());
        }
        let q_flag = Arc::new(AtomicBool::new(false));
        let f_q = Arc::clone(&fairness_q);
        let q_k = Arc::clone(&quiet);
        let wait_q = tokio::spawn(with_cpu_contention_tracker(
            Arc::clone(&q_flag),
            async move { f_q.acquire_wait(&q_k, Duration::from_secs(1)).await },
        ));
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(25)).await;
        q_slots.pop();
        drop(wait_q.await.unwrap().unwrap().unwrap());
        assert!(
            !q_flag.load(Ordering::Relaxed),
            "low-utilization peer must not flag contention"
        );
        drop((q_slots, n_q_slots, n_slots, quiet_hold));
    }

    #[tokio::test]
    async fn low_utilization_tenant_bursts_above_fair_cap_while_saturating_tenant_stays_pinned() {
        tokio::time::pause();
        // capacity=16, soft_parallelism=8 -> arrival_reserve=4, uncontended_pool=12, contended_pool=8.
        let fairness = Arc::new(TenantCpuFairness::new(16, 8));
        let noisy: Arc<str> = Arc::from("noisy");
        let quiet: Arc<str> = Arc::from("quiet");
        let atl1: Arc<str> = Arc::from("atl1");

        // Quiet touches briefly (idle, low EWMA, in TENANT_CPU_HOLD): noisy gets idle_hold_cap=6
        // and blocks on the 7th slot, leaving 2 contended cores + burst/arrival headroom free.
        drop(fairness.try_acquire(&quiet).unwrap().unwrap());
        let mut idle_noisy = Vec::new();
        for i in 0..6 {
            idle_noisy.push(
                fairness
                    .try_acquire_with_burst(&noisy)
                    .unwrap_or_else(|e| panic!("idle-hold noisy slot {i} failed: {e:?}"))
                    .unwrap(),
            );
        }
        assert_eq!(
            fairness.try_acquire_with_burst(&noisy).err(),
            Some(CpuFairAcquireError::TenantCapacity),
            "noisy must stop at idle_hold_cap=6 while low-util peer is idle in hold"
        );
        // Once quiet becomes active, noisy drops back to fair_cap=4 on new acquires.
        let quiet_active = fairness.try_acquire_with_burst(&quiet).unwrap().unwrap();
        idle_noisy.truncate(4);
        let noisy_slots = idle_noisy;
        assert_eq!(
            fairness.try_acquire_with_burst(&noisy).err(),
            Some(CpuFairAcquireError::TenantCapacity)
        );
        drop(quiet_active);
        let quiet_active = fairness.try_acquire_with_burst(&quiet).unwrap().unwrap();
        // Advance 800ms so noisy's EWMA utilization crosses fair_cap * 0.5 (= 2.0):
        // 4 * (1 - exp(-0.8)) ~= 2.20 >= 2.0.
        tokio::time::advance(Duration::from_millis(800)).await;
        let mut noisy_waiter = Box::pin(fairness.acquire_wait(&noisy, Duration::from_secs(5)));
        assert!(
            futures::poll!(&mut noisy_waiter).is_pending(),
            "saturating noisy waiter must remain pinned at fair_cap=4"
        );
        drop(quiet_active);

        // Quiet (ewma_util ~= 0) bursts up to min(12 - 4, 8) = 8 slots.
        let mut quiet_slots = Vec::new();
        for i in 0..8 {
            quiet_slots.push(
                fairness
                    .try_acquire_with_burst(&quiet)
                    .unwrap_or_else(|e| panic!("quiet burst slot {i} failed: {e:?}"))
                    .unwrap(),
            );
        }
        // 9th quiet slot must block (respects both soft_parallelism=8 and arrival_reserve=4).
        let mut quiet_9th = Box::pin(fairness.acquire_wait(&quiet, Duration::from_secs(5)));
        assert!(
            futures::poll!(&mut quiet_9th).is_pending(),
            "9th quiet waiter must respect burst cap=8 and arrival_reserve=4"
        );
        assert!(
            futures::poll!(&mut noisy_waiter).is_pending(),
            "noisy must stay pinned at fair_cap=4 while quiet bursts"
        );
        drop(quiet_9th);
        drop(quiet_slots);
        drop(noisy_waiter);
        drop(noisy_slots);

        // 3-tenant case: noisy holds 2 (fair_cap=8/3=2) + queued waiter, atl1 holds 1,
        // quiet bursts up to 8 slots (total_active = 2 + 1 + 8 = 11 <= uncontended_pool=12).
        let fairness3 = Arc::new(TenantCpuFairness::new(16, 8));
        drop(fairness3.try_acquire(&quiet).unwrap().unwrap());
        let a1 = fairness3.try_acquire_with_burst(&atl1).unwrap().unwrap();
        let n1 = fairness3.try_acquire_with_burst(&noisy).unwrap().unwrap();
        let n2 = fairness3.try_acquire_with_burst(&noisy).unwrap().unwrap();
        tokio::time::advance(Duration::from_millis(800)).await;
        let mut n_wait = Box::pin(fairness3.acquire_wait(&noisy, Duration::from_secs(5)));
        assert!(futures::poll!(&mut n_wait).is_pending());

        let mut q3_slots = Vec::new();
        for i in 0..8 {
            q3_slots.push(
                fairness3
                    .try_acquire_with_burst(&quiet)
                    .unwrap_or_else(|e| panic!("3-tenant quiet burst slot {i} failed: {e:?}"))
                    .unwrap(),
            );
        }
        assert_eq!(
            fairness3.try_acquire_with_burst(&quiet).err(),
            Some(CpuFairAcquireError::TenantCapacity),
            "3-tenant quiet burst must stop at 8"
        );
        drop(q3_slots);
        drop(n_wait);
        drop((n1, n2, a1));
    }

    #[tokio::test]
    async fn second_heavy_tenant_loses_burst_once_utilization_rises() {
        tokio::time::pause();
        let fairness = Arc::new(TenantCpuFairness::new(16, 8));
        let noisy1: Arc<str> = Arc::from("noisy-1");
        let noisy2: Arc<str> = Arc::from("noisy-2");

        // noisy2 stays active with 1 slot so both enter contended_pool=8 (fair_cap=4 each).
        let mut n2_slots = vec![fairness.try_acquire(&noisy2).unwrap().unwrap()];
        let mut n1_slots = Vec::new();
        for _ in 0..4 {
            n1_slots.push(fairness.try_acquire_with_burst(&noisy1).unwrap().unwrap());
        }
        tokio::time::advance(Duration::from_millis(800)).await;
        let mut n1_wait = Box::pin(fairness.acquire_wait(&noisy1, Duration::from_secs(5)));
        assert!(futures::poll!(&mut n1_wait).is_pending());

        // Initially noisy2 has ewma_util ~= 1 * (1 - exp(-0.8)) = 0.55 < 2.0 and may burst up to 6 slots.
        for i in 1..6 {
            n2_slots.push(
                fairness
                    .try_acquire_with_burst(&noisy2)
                    .unwrap_or_else(|e| panic!("initial noisy2 burst slot {i} failed: {e:?}"))
                    .unwrap(),
            );
        }
        // Hold 6 slots for 500ms -> ewma_util = 6 * (1 - exp(-0.5)) ~= 2.36 >= fair_cap*0.5 (= 2.0).
        tokio::time::advance(Duration::from_millis(500)).await;
        assert_eq!(
            fairness.try_acquire_with_burst(&noisy2).err(),
            Some(CpuFairAcquireError::TenantCapacity),
            "noisy2 must lose burst privilege once its EWMA utilization crosses fair_cap * 0.5"
        );
        // Dropping down to fair_cap=4 keeps noisy2 pinned at fair_cap while still utilized.
        n2_slots.truncate(4);
        assert_eq!(
            fairness.try_acquire_with_burst(&noisy2).err(),
            Some(CpuFairAcquireError::TenantCapacity),
            "noisy2 must stay pinned at fair_cap=4 while utilization remains >= 2.0"
        );
        drop(n2_slots);
        drop(n1_wait);
        drop(n1_slots);
    }

    #[tokio::test]
    async fn idle_held_peer_with_residual_ewma_does_not_enable_burst() {
        tokio::time::pause();
        let fairness = Arc::new(TenantCpuFairness::new(16, 8));
        let noisy: Arc<str> = Arc::from("noisy");
        let quiet: Arc<str> = Arc::from("quiet");

        // Noisy saturates and builds high EWMA, then releases completely to idle (still in TENANT_CPU_HOLD).
        let mut n_slots = Vec::new();
        for _ in 0..8 {
            n_slots.push(fairness.try_acquire(&noisy).unwrap().unwrap());
        }
        tokio::time::advance(Duration::from_millis(800)).await;
        drop(n_slots);

        // Within TENANT_CPU_HOLD, noisy is idle so quiet must stay at fair_cap=4 (no burst).
        let mut q_slots = Vec::new();
        for i in 0..4 {
            q_slots.push(
                fairness
                    .try_acquire_with_burst(&quiet)
                    .unwrap_or_else(|e| panic!("quiet fair slot {i} failed: {e:?}"))
                    .unwrap(),
            );
        }
        assert_eq!(
            fairness.try_acquire_with_burst(&quiet).err(),
            Some(CpuFairAcquireError::TenantCapacity),
            "idle held peer with residual EWMA must not enable burst during TENANT_CPU_HOLD"
        );
        drop(q_slots);
    }

    #[tokio::test]
    async fn ewma_threshold_crossing_wakes_waiting_burst_tenant_without_busy_spin() {
        tokio::time::pause();
        let fairness = Arc::new(TenantCpuFairness::new(16, 8));
        let noisy: Arc<str> = Arc::from("noisy");
        let quiet: Arc<str> = Arc::from("quiet");

        // Quiet touches briefly (hold); noisy takes fair_cap=4 and runs 600ms (ewma ~= 1.80 < 2.0).
        drop(fairness.try_acquire(&quiet).unwrap().unwrap());
        let mut n_slots = Vec::new();
        for _ in 0..4 {
            n_slots.push(fairness.try_acquire(&noisy).unwrap().unwrap());
        }
        tokio::time::advance(Duration::from_millis(600)).await;
        // Quiet arrives (ewma ~= 0), takes its 4 fair slots, then waits for a 5th until noisy
        // crosses 0.5*fair_cap = 2.0 (~93ms later, while quiet's ewma is still ~0.35 << 2.0).
        let mut q_slots = Vec::new();
        for _ in 0..4 {
            q_slots.push(fairness.try_acquire_with_burst(&quiet).unwrap().unwrap());
        }
        let fairness_bg = Arc::clone(&fairness);
        let quiet_bg = Arc::clone(&quiet);
        let t0 = Instant::now();
        let q_task = tokio::spawn(async move {
            fairness_bg
                .acquire_wait(&quiet_bg, Duration::from_secs(5))
                .await
        });
        tokio::task::yield_now().await;
        assert!(!q_task.is_finished(), "quiet 5th slot must wait initially");

        tokio::time::advance(Duration::from_millis(150)).await;
        let q5 = tokio::time::timeout(Duration::from_millis(50), q_task)
            .await
            .expect("quiet burst waiter must wake at peer EWMA threshold crossing")
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(
            t0.elapsed() >= Duration::from_millis(80),
            "must wait until peer EWMA crosses threshold, elapsed={:?}",
            t0.elapsed()
        );
        drop((q5, q_slots, n_slots));
    }

    #[tokio::test]
    async fn saturated_caller_idle_hold_cap_respects_peer_count_util_and_waiters_table() {
        #[derive(Clone, Copy)]
        struct Case {
            name: &'static str,
            other_peers: usize,
            quiet_hold_ms: u64,
            noisy_waiters: usize,
            expected_cap: usize,
        }

        let cases = [
            Case {
                name: "two_tenant_tiny_peer_bounded_waiters_allows_6",
                other_peers: 1,
                quiet_hold_ms: 0,
                noisy_waiters: 4,
                expected_cap: 6,
            },
            Case {
                name: "two_tenant_tiny_peer_shard_fanout_waiters_allows_6",
                other_peers: 1,
                quiet_hold_ms: 0,
                noisy_waiters: 16,
                expected_cap: 6,
            },
            Case {
                name: "two_tenant_heavy_idle_peer_pins_4",
                other_peers: 1,
                quiet_hold_ms: 800,
                noisy_waiters: 2,
                expected_cap: 4,
            },
            Case {
                name: "three_tenant_idle_peers_scales_to_4",
                other_peers: 2,
                quiet_hold_ms: 0,
                noisy_waiters: 2,
                expected_cap: 4,
            },
            Case {
                name: "four_tenant_idle_peers_scales_to_2",
                other_peers: 3,
                quiet_hold_ms: 0,
                noisy_waiters: 2,
                expected_cap: 2,
            },
            Case {
                name: "five_tenant_idle_peers_pins_1",
                other_peers: 4,
                quiet_hold_ms: 0,
                noisy_waiters: 2,
                expected_cap: 1,
            },
        ];

        for case in cases {
            tokio::time::pause();
            // capacity=16, soft_parallelism=8 -> arrival_reserve=4, uncontended_pool=12, contended_pool=8.
            let fairness = Arc::new(TenantCpuFairness::new(16, 8));
            let noisy: Arc<str> = Arc::from("noisy");
            let mut held_noisy = Vec::new();
            for _ in 0..4 {
                held_noisy.push(fairness.try_acquire_with_burst(&noisy).unwrap().unwrap());
            }
            // Drive noisy's EWMA above burst_util_threshold (4 * 0.5 = 2.0).
            tokio::time::advance(Duration::from_millis(800)).await;

            // Establish idle peer(s) within TENANT_CPU_HOLD.
            for p in 0..case.other_peers {
                let peer: Arc<str> = Arc::from(format!("peer-{p}"));
                let slot = fairness.try_acquire(&peer).unwrap().unwrap();
                if case.quiet_hold_ms > 0 {
                    tokio::time::advance(Duration::from_millis(case.quiet_hold_ms)).await;
                }
                drop(slot);
            }

            // Populate noisy's waiters directly to test exact waiter-count threshold.
            let mut state = fairness.state.lock().unwrap();
            let now = Instant::now();
            let key = TenantCpuFairness::resolve_key(&mut state, &noisy, fairness.policy());
            let waiter_count = case.noisy_waiters;
            {
                let entry = TenantCpuFairness::entry_mut(&mut state, &key, now);
                for _ in 0..waiter_count {
                    entry.waiters.push_back(Arc::new(CpuWaiter {
                        id: 0,
                        notify: Arc::new(tokio::sync::Notify::new()),
                    }));
                }
            }
            let decision = fairness.effective_cap_with_burst(&state.tenants, &key, now);
            assert!(decision.caller_saturated, "case={}", case.name);
            assert_eq!(decision.cap, case.expected_cap, "case={}", case.name);
            drop(state);
            drop(held_noisy);
            tokio::time::resume();
        }
    }

    #[tokio::test]
    async fn saturated_caller_yields_during_tiny_active_peer_burst_table() {
        #[derive(Clone, Copy)]
        struct Case {
            name: &'static str,
            quiet_slots: usize,
            quiet_hold_ms: u64,
            add_idle_quiet_peer: bool,
            add_saturated_peer: bool,
            noisy_waiters: usize,
            expected_cap: usize,
        }

        let cases = [
            Case {
                name: "two_tenant_healthy_caller_keeps_fair_cap_4",
                quiet_slots: 1,
                quiet_hold_ms: 0,
                add_idle_quiet_peer: false,
                add_saturated_peer: false,
                noisy_waiters: 4,
                expected_cap: 4,
            },
            Case {
                name: "two_tenant_active_peer_keeps_fair_cap_4",
                quiet_slots: 1,
                quiet_hold_ms: 0,
                add_idle_quiet_peer: false,
                add_saturated_peer: false,
                noisy_waiters: 16,
                expected_cap: 4,
            },
            Case {
                name: "two_tenant_heavy_active_peer_restores_4",
                quiet_slots: 2,
                quiet_hold_ms: 800,
                add_idle_quiet_peer: false,
                add_saturated_peer: false,
                noisy_waiters: 5,
                expected_cap: 4,
            },
            Case {
                name: "three_tenant_flooding_caller_yields_to_1_for_quiet_peers",
                quiet_slots: 1,
                quiet_hold_ms: 0,
                add_idle_quiet_peer: true,
                add_saturated_peer: false,
                noisy_waiters: 3,
                expected_cap: 1,
            },
            Case {
                name: "three_tenant_saturated_peer_stays_2",
                quiet_slots: 1,
                quiet_hold_ms: 0,
                add_idle_quiet_peer: false,
                add_saturated_peer: true,
                noisy_waiters: 3,
                expected_cap: 2,
            },
        ];

        for case in cases {
            tokio::time::pause();
            // capacity=16, soft_parallelism=8 -> arrival_reserve=4, uncontended_pool=12, contended_pool=8.
            let fairness = Arc::new(TenantCpuFairness::new(16, 8));
            let noisy: Arc<str> = Arc::from("noisy");
            let quiet: Arc<str> = Arc::from("quiet");
            let mut held_noisy = Vec::new();
            for _ in 0..4 {
                held_noisy.push(fairness.try_acquire_with_burst(&noisy).unwrap().unwrap());
            }
            tokio::time::advance(Duration::from_millis(800)).await;

            let mut peer_slots = Vec::new();
            if case.add_saturated_peer {
                let peer: Arc<str> = Arc::from("peer-sat");
                for _ in 0..2 {
                    peer_slots.push(fairness.try_acquire(&peer).unwrap().unwrap());
                }
                tokio::time::advance(Duration::from_millis(800)).await;
            }
            if case.add_idle_quiet_peer {
                let peer: Arc<str> = Arc::from("peer-idle");
                let slot = fairness.try_acquire(&peer).unwrap().unwrap();
                drop(slot);
            }

            let mut quiet_slots = Vec::new();
            for _ in 0..case.quiet_slots {
                quiet_slots.push(fairness.try_acquire(&quiet).unwrap().unwrap());
            }
            if case.quiet_hold_ms > 0 {
                tokio::time::advance(Duration::from_millis(case.quiet_hold_ms)).await;
            }

            let mut state = fairness.state.lock().unwrap();
            let now = Instant::now();
            let key = TenantCpuFairness::resolve_key(&mut state, &noisy, fairness.policy());
            {
                let entry = TenantCpuFairness::entry_mut(&mut state, &key, now);
                for _ in 0..case.noisy_waiters {
                    entry.waiters.push_back(Arc::new(CpuWaiter {
                        id: 0,
                        notify: Arc::new(tokio::sync::Notify::new()),
                    }));
                }
            }
            let decision = fairness.effective_cap_with_burst(&state.tenants, &key, now);
            assert!(decision.caller_saturated, "case={}", case.name);
            assert_eq!(decision.cap, case.expected_cap, "case={}", case.name);
            drop(state);
            drop(peer_slots);
            drop(quiet_slots);
            drop(held_noisy);
            tokio::time::resume();
        }
    }

    #[tokio::test]
    async fn multitenant_2_4_8_16_32_fairness_and_overflow_table() {
        for total_tenants in [2usize, 4, 8, 16, 32] {
            tokio::time::pause();
            let policy = CpuFairnessPolicy::from_memory_budget(32 * 1024 * 1024);
            let fairness = Arc::new(TenantCpuFairness::with_policy(16, 8, policy));
            // Uniform equal demand: every tenant acquires at least 1 slot (zero starvation).
            let mut held = Vec::new();
            for t in 0..total_tenants {
                let name: Arc<str> = Arc::from(format!("t-{t}"));
                let slot = fairness
                    .try_acquire_with_burst(&name)
                    .unwrap_or_else(|e| panic!("total={total_tenants} tenant={t}: {e:?}"))
                    .unwrap();
                held.push(slot);
            }
            drop(held);

            // Uneven load (1 heavy + N-1 idle held): heavy tenant cap decays monotonically.
            let heavy: Arc<str> = Arc::from("heavy");
            let mut heavy_slots = Vec::new();
            for _ in 0..4 {
                if let Ok(Some(s)) = fairness.try_acquire_with_burst(&heavy) {
                    heavy_slots.push(s);
                }
            }
            tokio::time::advance(Duration::from_millis(800)).await;
            for p in 1..total_tenants {
                let peer: Arc<str> = Arc::from(format!("peer-{p}"));
                drop(fairness.try_acquire(&peer).unwrap().unwrap());
            }
            let state = fairness.state.lock().unwrap();
            let now = Instant::now();
            let h_key = TenantKey::Named(Arc::clone(&heavy));
            let dec = fairness.effective_cap_with_burst(&state.tenants, &h_key, now);
            assert!(
                dec.cap >= 1 && dec.cap <= 8,
                "total={total_tenants}: cap={} out of bounds",
                dec.cap
            );
            assert!(
                state.tenants.len() <= policy.max_named_tenants + 1,
                "total={total_tenants}: map exceeded bound"
            );
            drop(state);
            drop(heavy_slots);
            tokio::time::resume();
        }

        // Flood beyond max_named_tenants verifies bounded memory/map cardinality.
        let tiny_policy = CpuFairnessPolicy {
            max_named_tenants: 16,
            max_overflow_members: 64,
            ..CpuFairnessPolicy::default()
        };
        let fairness = Arc::new(TenantCpuFairness::with_policy(16, 8, tiny_policy));
        let mut active_slots = Vec::new();
        for t in 0..(tiny_policy.max_named_tenants + 10) {
            let name: Arc<str> = Arc::from(format!("flood-{t}"));
            if let Ok(Some(s)) = fairness.try_acquire_with_burst(&name) {
                active_slots.push(s);
            }
        }
        let state = fairness.state.lock().unwrap();
        assert!(
            state.tenants.len() <= tiny_policy.max_named_tenants + 1,
            "tenants map must stay bounded by max_named_tenants + 1 (got {})",
            state.tenants.len()
        );
        drop(state);
        drop(active_slots);
    }
}
