//! Bounded in-process admission. Policy authority grants finite pools; requests do no I/O.
use crate::policy::{AllocationLease, BudgetClass, EffectivePolicy, MAX_LEASE_MS, WINDOW_MS};
use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

const MAX_TENANTS: usize = 64;
pub const MAX_TENANT_FOREGROUND_CONCURRENCY: u32 = 1024;
const SCALE: u128 = WINDOW_MS as u128 * 1_000_000;
const CLASSES: [BudgetClass; 5] = [
    BudgetClass::Query,
    BudgetClass::Write,
    BudgetClass::Admin,
    BudgetClass::Work,
    BudgetClass::Maintenance,
];
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum AdmissionError {
    #[error("invalid local admission input")]
    InvalidInput,
    #[error("request weight exceeds configured tenant policy limit")]
    WeightExceedsLimit,
    #[error("unknown admission tenant")]
    UnknownTenant,
    #[error("policy allocation unavailable")]
    PolicyUnavailable,
    #[error("policy allocation expired")]
    LeaseExpired,
    #[error("finite allocation budget exhausted")]
    BudgetExhausted,
    #[error("local burst budget exhausted")]
    RateLimited { retry_after_ms: u64 },
    #[error("tenant operation blocked")]
    Blocked,
    #[error("credential revoked")]
    CredentialRevoked,
    #[error("tenant concurrency exhausted")]
    TenantConcurrency,
    #[error("credential concurrency exhausted")]
    CredentialConcurrency,
    #[error("allocation refresh capacity exhausted")]
    RefreshBusy,
    #[error("invalid allocation lease")]
    InvalidLease,
    #[error("stale allocation lease")]
    StaleLease,
    #[error("local admission clock uncertain")]
    ClockUncertain,
    #[error("local admission state unavailable")]
    StateUnavailable,
}
pub type AdmissionResult<T> = Result<T, AdmissionError>;
pub trait AdmissionClock: Send + Sync {
    fn now(&self) -> Duration;
}
pub struct SystemAdmissionClock {
    origin: Instant,
}
impl Default for SystemAdmissionClock {
    fn default() -> Self {
        Self {
            origin: Instant::now(),
        }
    }
}
impl AdmissionClock for SystemAdmissionClock {
    fn now(&self) -> Duration {
        self.origin.elapsed()
    }
}
pub struct AdmissionConfig {
    pub cell: String,
    /// A fresh canonical UUID for this process lifetime; never restore a previous instance.
    pub process: String,
    pub tenants: Vec<String>,
    pub tenant_foreground_concurrency: u32,
    pub tenant_maintenance_concurrency: u32,
    pub refresh_concurrency: usize,
    pub clock_uncertainty: Duration,
}
/// Weighted Fair Queuing configuration for shared foreground concurrency and excess rate borrowing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WfqConfig {
    /// Total foreground concurrency shared across all tenants on this process.
    pub shared_foreground_concurrency: u32,
    /// Default soft foreground concurrency reservation per tenant.
    pub default_reserved_concurrency: u32,
    /// Cooldown duration protecting a quiet/active tenant's reservation from neighbor borrowing.
    pub reclaim_hold: Duration,
    /// Shared borrowable excess rate units per 60s window (`0` disables excess rate borrowing).
    pub shared_excess_units_per_window: u64,
    /// Shared borrowable excess burst capacity (`0` when excess rate borrowing is disabled).
    pub shared_excess_burst: u64,
}
/// Standalone local policy defaults used when `LocalAdmission` runs without an
/// external Policy Authority daemon. Local static leases renew monotonically on
/// clock advance without resetting token buckets or debt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalStaticPolicyConfig {
    pub tenant_foreground_concurrency: u32,
    pub default_reserved_concurrency: u32,
    pub query_units_per_window: u64,
    pub query_burst: u64,
    pub write_units_per_window: u64,
    pub write_burst: u64,
    pub admin_units_per_window: u64,
    pub admin_burst: u64,
    pub work_units_per_window: u64,
    pub work_burst: u64,
    pub maintenance_units_per_window: u64,
    pub maintenance_burst: u64,
}
impl Default for LocalStaticPolicyConfig {
    fn default() -> Self {
        Self {
            tenant_foreground_concurrency: 64,
            default_reserved_concurrency: 8,
            query_units_per_window: 10_000_000,
            query_burst: 500_000,
            write_units_per_window: 5_000_000,
            write_burst: 250_000,
            admin_units_per_window: 1_000_000,
            admin_burst: 50_000,
            work_units_per_window: 5_000_000,
            work_burst: 250_000,
            maintenance_units_per_window: 1_000_000,
            maintenance_burst: 50_000,
        }
    }
}
impl LocalStaticPolicyConfig {
    pub fn validate(&self) -> AdmissionResult<()> {
        if !(1..=MAX_TENANT_FOREGROUND_CONCURRENCY).contains(&self.tenant_foreground_concurrency)
            || self.default_reserved_concurrency > self.tenant_foreground_concurrency
        {
            return Err(AdmissionError::InvalidInput);
        }
        let pairs = [
            (self.query_units_per_window, self.query_burst),
            (self.write_units_per_window, self.write_burst),
            (self.admin_units_per_window, self.admin_burst),
            (self.work_units_per_window, self.work_burst),
            (self.maintenance_units_per_window, self.maintenance_burst),
        ];
        for (rate, burst) in pairs {
            if rate == 0 || rate > 1_000_000_000 || burst == 0 || burst > rate {
                return Err(AdmissionError::InvalidInput);
            }
        }
        Ok(())
    }

    fn budget_limits(&self) -> [crate::policy::BudgetLimit; 5] {
        [
            crate::policy::BudgetLimit {
                units_per_window: self.query_units_per_window,
                max_grant_units: self.query_units_per_window,
                burst: self.query_burst,
            },
            crate::policy::BudgetLimit {
                units_per_window: self.write_units_per_window,
                max_grant_units: self.write_units_per_window,
                burst: self.write_burst,
            },
            crate::policy::BudgetLimit {
                units_per_window: self.admin_units_per_window,
                max_grant_units: self.admin_units_per_window,
                burst: self.admin_burst,
            },
            crate::policy::BudgetLimit {
                units_per_window: self.work_units_per_window,
                max_grant_units: self.work_units_per_window,
                burst: self.work_burst,
            },
            crate::policy::BudgetLimit {
                units_per_window: self.maintenance_units_per_window,
                max_grant_units: self.maintenance_units_per_window,
                burst: self.maintenance_burst,
            },
        ]
    }
}
impl Default for WfqConfig {
    fn default() -> Self {
        Self {
            shared_foreground_concurrency: 8,
            default_reserved_concurrency: 1,
            reclaim_hold: Duration::from_millis(50),
            shared_excess_units_per_window: 0,
            shared_excess_burst: 0,
        }
    }
}
#[derive(Clone, Debug)]
pub struct WorkAccountingHandle {
    extra_units: Arc<AtomicU64>,
}
impl WorkAccountingHandle {
    /// Record additional execution work units (e.g. a hedged duplicate attempt) for
    /// post-execution reconciliation.
    pub fn charge_extra(&self, units: u64) {
        if units > 0 {
            self.extra_units.fetch_add(units, Ordering::AcqRel);
        }
    }

    pub fn extra_units(&self) -> u64 {
        self.extra_units.load(Ordering::Acquire)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReconcileSummary {
    pub estimated_units: u64,
    pub effective_actual_units: u64,
    pub refunded_units: u64,
    pub overrun_debited_units: u64,
    pub uncompensated_units: u64,
    pub already_reconciled: bool,
    pub skipped_stale_policy: bool,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WfqSnapshot {
    pub wfq_enabled: bool,
    pub total_foreground_active: u32,
    pub shared_foreground_concurrency: u32,
    pub borrow_admissions: u64,
    pub reclaim_admissions: u64,
}
pub struct LocalAdmission {
    inner: Arc<Inner>,
}
struct Inner {
    config: AdmissionConfig,
    clock: Arc<dyn AdmissionClock>,
    state: Mutex<State>,
}
struct WfqState {
    config: WfqConfig,
    excess_bucket: u128,
    excess_refill_at: Duration,
    borrow_admissions: u64,
    reclaim_admissions: u64,
}
struct State {
    tenants: BTreeMap<String, Tenant>,
    last_now: Duration,
    refreshes: usize,
    cursor: usize,
    sequence: u64,
    per_credential_foreground_concurrency: Option<u32>,
    wfq: Option<WfqState>,
    local_static_reserved_target: Option<u32>,
    downstream_cpu_parallelism: Option<u32>,
}
impl State {
    fn recalculate_local_static_reservations(&mut self) {
        let (Some(wfq), Some(target)) = (&self.wfq, self.local_static_reserved_target) else {
            return;
        };
        let shared_cap = wfq.config.shared_foreground_concurrency;
        let default_res = wfq.config.default_reserved_concurrency;
        let mut non_local_reserved = 0u32;
        let mut local_count = 0u32;
        for tenant_state in self.tenants.values() {
            if tenant_state.local_static_managed {
                local_count = local_count.saturating_add(1);
            } else {
                non_local_reserved = non_local_reserved
                    .saturating_add(tenant_state.reserved_concurrency.unwrap_or(default_res));
            }
        }
        let safe_res =
            target.min(shared_cap.saturating_sub(non_local_reserved) / local_count.max(1));
        for tenant_state in self.tenants.values_mut() {
            if tenant_state.local_static_managed {
                tenant_state.reserved_concurrency = Some(safe_res);
            }
        }
    }
}
struct Tenant {
    policy: Option<EffectivePolicy>,
    classes: [Class; 5],
    active: [u32; 5],
    active_by_credential: BTreeMap<String, u32>,
    reserved_concurrency: Option<u32>,
    weight: u32,
    last_active_at: Option<Duration>,
    reclaim_requested_at: Option<Duration>,
    weighted_excess_vtime: u128,
    last_excess_slot_at: Option<Duration>,
    last_excess_rate_at: Option<Duration>,
    excess_rate_waiting: bool,
    local_static_managed: bool,
    pending_retirement: bool,
    downstream_cap: Option<u32>,
    downstream_cap_expires_at: Option<Duration>,
    downstream_cap_last_step_at: Option<Duration>,
    downstream_cap_last_decrease_at: Option<Duration>,
}

/// Post-execution downstream outcome feeding per-tenant AIMD concurrency clamping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DownstreamOutcome {
    None,
    Success,
    Contended,
    Capacity,
}

impl DownstreamOutcome {
    pub const fn from_http_status_and_contention(status: u16, contended: bool) -> Self {
        if status == 429 {
            Self::Capacity
        } else if status < 400 && contended {
            Self::Contended
        } else if status < 400 {
            Self::Success
        } else {
            Self::None
        }
    }

    pub const fn from_http_status(status: u16) -> Self {
        Self::from_http_status_and_contention(status, false)
    }
}

impl Tenant {
    fn clear_downstream_cap(&mut self) {
        self.downstream_cap = None;
        self.downstream_cap_expires_at = None;
        self.downstream_cap_last_step_at = None;
        self.downstream_cap_last_decrease_at = None;
    }

    /// Returns the effective downstream AIMD cap if set. Expiry only clears the cap once
    /// the tenant has drained to `active == 0` so slow in-flight requests cannot cause
    /// a mid-saturation snapback back to the full foreground ceiling.
    fn active_downstream_cap(&self, now: Duration) -> Option<u32> {
        let cap = self.downstream_cap?;
        let active: u32 = self.active[..4].iter().sum();
        if active == 0 && self.downstream_cap_expires_at.is_some_and(|exp| now >= exp) {
            None
        } else {
            Some(cap)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_downstream_feedback(
        &mut self,
        outcome: DownstreamOutcome,
        now: Duration,
        hold: Duration,
        default_reserved: u32,
        fg_ceiling: u32,
        other_active_tenants: u32,
        other_active_requests: u32,
        downstream_cpu_parallelism: Option<u32>,
    ) {
        let other_tenants_active = other_active_tenants > 0;
        let tenant_reserved = self.reserved_concurrency.unwrap_or(default_reserved).max(1);
        let ttl = if other_tenants_active {
            hold.saturating_mul(20).max(Duration::from_secs(2))
        } else {
            hold.saturating_mul(4).max(Duration::from_millis(500))
        };
        let (cap_floor_cap, contended_floor_cap) =
            crate::resource_policy::AdmissionScalingPolicy::default().floor_caps(
                downstream_cpu_parallelism,
                other_active_tenants,
                other_active_requests,
            );
        let cap_floor = tenant_reserved.clamp(1, cap_floor_cap);
        let contended_floor = tenant_reserved.clamp(1, contended_floor_cap);
        match outcome {
            DownstreamOutcome::None => {
                // Bounded liveness under continuous non-success traffic (404/500/503):
                // while active > 0, never snap open on TTL alone; instead step additively
                // once past expiry so a continuously active tenant cannot stay clamped forever.
                let Some(cap) = self.downstream_cap else {
                    return;
                };
                if !self.downstream_cap_expires_at.is_some_and(|exp| now >= exp) {
                    return;
                }
                let active: u32 = self.active[..4].iter().sum();
                if active == 0 {
                    self.clear_downstream_cap();
                    return;
                }
                let step_interval = if other_tenants_active {
                    hold.max(Duration::from_millis(250))
                } else {
                    hold
                };
                if self
                    .downstream_cap_last_step_at
                    .is_none_or(|ts| now >= ts.saturating_add(step_interval))
                {
                    if (!other_tenants_active && cap >= tenant_reserved) || cap >= fg_ceiling {
                        self.clear_downstream_cap();
                    } else {
                        self.downstream_cap = Some(cap.saturating_add(1));
                        self.downstream_cap_last_step_at = Some(now);
                    }
                }
            }
            DownstreamOutcome::Capacity => {
                let active: u32 = self.active[..4].iter().sum();
                let prev_or_active = self
                    .active_downstream_cap(now)
                    .unwrap_or_else(|| active.max(1));
                let next_cap = (prev_or_active / 2).min(tenant_reserved).max(cap_floor);
                self.downstream_cap = Some(next_cap);
                self.downstream_cap_expires_at = Some(now.saturating_add(ttl));
                self.downstream_cap_last_step_at = Some(now);
                self.downstream_cap_last_decrease_at = Some(now);
            }
            DownstreamOutcome::Contended => {
                if !other_tenants_active {
                    return;
                }
                let active: u32 = self.active[..4].iter().sum();
                match self.active_downstream_cap(now) {
                    Some(prev) => {
                        self.downstream_cap_expires_at = Some(now.saturating_add(ttl));
                        self.downstream_cap_last_step_at = Some(now);
                        if self
                            .downstream_cap_last_decrease_at
                            .is_none_or(|ts| now >= ts.saturating_add(hold))
                        {
                            let next_cap = (prev / 2).min(tenant_reserved).max(contended_floor);
                            self.downstream_cap = Some(next_cap);
                            self.downstream_cap_last_decrease_at = Some(now);
                        }
                    }
                    None => {
                        if active <= contended_floor {
                            return;
                        }
                        let next_cap = (active / 2).min(tenant_reserved).max(contended_floor);
                        self.downstream_cap = Some(next_cap);
                        self.downstream_cap_expires_at = Some(now.saturating_add(ttl));
                        self.downstream_cap_last_step_at = Some(now);
                        self.downstream_cap_last_decrease_at = Some(now);
                    }
                }
            }
            DownstreamOutcome::Success => {
                let Some(cap) = self.active_downstream_cap(now) else {
                    self.clear_downstream_cap();
                    return;
                };
                let step_interval = if other_tenants_active {
                    hold.max(Duration::from_millis(250))
                } else {
                    hold
                };
                if self
                    .downstream_cap_last_step_at
                    .is_none_or(|ts| now >= ts.saturating_add(step_interval))
                {
                    if (!other_tenants_active && cap >= tenant_reserved) || cap >= fg_ceiling {
                        self.clear_downstream_cap();
                    } else {
                        self.downstream_cap = Some(cap.saturating_add(1));
                        self.downstream_cap_last_step_at = Some(now);
                        if other_tenants_active {
                            self.downstream_cap_expires_at = Some(now.saturating_add(ttl));
                        }
                    }
                }
            }
        }
    }
}
struct Class {
    lease: Option<LocalLease>,
    pending: Option<Pending>,
    refreshing: Option<u64>,
    failures: u8,
    retry_at: Duration,
    debt_units: u64,
}
struct LocalLease {
    wire: AllocationLease,
    deadline: Duration,
    remaining: u64,
    bucket: u128,
    refill_at: Duration,
    unmet_demand: bool,
    is_local_static: bool,
}
struct Pending {
    id: String,
    first_started: Duration,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefreshTarget {
    pub tenant: String,
    pub budget: BudgetClass,
}
pub struct RefreshAttempt {
    inner: Arc<Inner>,
    tenant: String,
    budget: BudgetClass,
    id: String,
    first_started: Duration,
    sequence: u64,
}
pub struct AdmissionPermit {
    inner: Arc<Inner>,
    tenant: String,
    budget: BudgetClass,
    credential: Option<String>,
    estimated_units: u64,
    lease_epoch: u64,
    policy_revision: u64,
    excess_bucket_used_scaled: u128,
    extra_units: Arc<AtomicU64>,
    reconciled: AtomicBool,
    used_borrowed_slot: bool,
    used_reclaimed_slot: bool,
}
impl AdmissionPermit {
    /// Initial estimated work units reserved at admission time.
    pub fn estimated_units(&self) -> u64 {
        self.estimated_units
    }

    /// Whether this permit borrowed idle foreground concurrency above the tenant's soft share.
    pub fn used_borrowed_slot(&self) -> bool {
        self.used_borrowed_slot
    }

    /// Whether this permit reclaimed the tenant's reserved foreground concurrency while a neighbor held excess.
    pub fn used_reclaimed_slot(&self) -> bool {
        self.used_reclaimed_slot
    }

    /// Returns a cloneable handle for recording additional work units (e.g. hedged duplicates)
    /// during request execution.
    pub fn work_handle(&self) -> WorkAccountingHandle {
        WorkAccountingHandle {
            extra_units: Arc::clone(&self.extra_units),
        }
    }

    /// Records additional work units executed for this request (such as a hedged duplicate attempt).
    pub fn charge_extra_units(&self, units: u64) {
        if units > 0 {
            self.extra_units.fetch_add(units, Ordering::AcqRel);
        }
    }

    /// Reconciles any accrued extra work on cancellation under the policy/lease fence and
    /// returns uncompensated units that exceeded remaining shaping bucket and bounded debt.
    pub(crate) fn cancel_unreconciled(&mut self) -> u64 {
        if self.reconciled.load(Ordering::Acquire) {
            return 0;
        }
        if let Ok(mut state) = self.inner.state.lock() {
            let now = self.inner.clock.now().max(state.last_now);
            state.last_now = now;
            self.apply_cancel_debit(&mut state)
        } else {
            0
        }
    }

    fn apply_cancel_debit(&self, state: &mut State) -> u64 {
        if self.reconciled.swap(true, Ordering::AcqRel) {
            return 0;
        }
        let extra = self.extra_units.load(Ordering::Acquire);
        if extra == 0 {
            return 0;
        }
        let Some(tenant) = state.tenants.get_mut(&self.tenant) else {
            return 0;
        };
        if tenant
            .policy
            .as_ref()
            .is_none_or(|policy| policy.revision != self.policy_revision)
        {
            return 0;
        }
        let budget_idx = self.budget.index();
        let class = &mut tenant.classes[budget_idx];
        if let Some(lease) = class.lease.as_ref()
            && lease.wire.policy_revision == self.policy_revision
        {
            let same_epoch = lease.wire.epoch == self.lease_epoch;
            let (_, uncompensated) = class.apply_overrun_debit(budget_idx, extra, same_epoch);
            uncompensated
        } else {
            0
        }
    }

    /// Two-phase post-execution reconciliation:
    /// - Refunds unused units (`actual < estimated`, capped at `estimated - 1` so at least 1 unit is charged)
    ///   back into `lease.remaining` and the token bucket.
    /// - Debits bounded overrun (`actual > estimated`) without failing an already-completed request.
    /// - Idempotent: subsequent calls after the first return immediately with no additional mutation.
    pub fn reconcile_actual(&self, actual_units: u64) -> ReconcileSummary {
        self.reconcile_actual_with_downstream_outcome(actual_units, DownstreamOutcome::None)
    }

    /// Reconciles actual work units and updates the tenant's downstream-capacity AIMD clamp
    /// on foreground completions (`Success` or `Capacity`). Cancelled drops never call this.
    pub fn reconcile_actual_with_downstream_outcome(
        &self,
        actual_units: u64,
        downstream_outcome: DownstreamOutcome,
    ) -> ReconcileSummary {
        if self.reconciled.swap(true, Ordering::AcqRel) {
            return ReconcileSummary {
                estimated_units: self.estimated_units,
                effective_actual_units: self.estimated_units,
                refunded_units: 0,
                overrun_debited_units: 0,
                uncompensated_units: 0,
                already_reconciled: true,
                skipped_stale_policy: false,
            };
        }
        let extra = self.extra_units.load(Ordering::Acquire);
        let effective_actual = actual_units.max(1).saturating_add(extra);
        let mut refunded_units = 0u64;
        let mut overrun_debited_units = 0u64;
        let mut uncompensated_units = 0u64;
        let mut skipped_stale_policy = false;

        if let Ok(mut state) = self.inner.state.lock() {
            let now = self.inner.clock.now().max(state.last_now);
            state.last_now = now;
            let budget_idx = self.budget.index();
            let fg_ceiling = self.inner.config.tenant_foreground_concurrency;
            let should_apply_feedback = self.budget != BudgetClass::Maintenance
                && (downstream_outcome != DownstreamOutcome::None
                    || state.tenants.get(&self.tenant).is_some_and(|t| {
                        t.downstream_cap.is_some()
                            && t.downstream_cap_expires_at.is_some_and(|exp| now >= exp)
                    }));
            if should_apply_feedback {
                let hold = state
                    .wfq
                    .as_ref()
                    .map(|w| w.config.reclaim_hold)
                    .unwrap_or(Duration::from_millis(50));
                let default_reserved = state
                    .wfq
                    .as_ref()
                    .map(|w| w.config.default_reserved_concurrency)
                    .unwrap_or(fg_ceiling);
                let peer_hold = hold.max(Duration::from_secs(2));
                let mut other_active_tenants = 0u32;
                let mut other_active_requests = 0u32;
                for (name, other) in &state.tenants {
                    if name == &self.tenant {
                        continue;
                    }
                    let reqs = other.active[..4].iter().sum::<u32>();
                    if reqs > 0
                        || other
                            .last_active_at
                            .is_some_and(|ts| now.saturating_sub(ts) < peer_hold)
                    {
                        other_active_tenants = other_active_tenants.saturating_add(1);
                        other_active_requests = other_active_requests.saturating_add(reqs);
                    }
                }
                let downstream_cpu_parallelism = state.downstream_cpu_parallelism;
                if let Some(tenant) = state.tenants.get_mut(&self.tenant) {
                    tenant.apply_downstream_feedback(
                        downstream_outcome,
                        now,
                        hold,
                        default_reserved,
                        fg_ceiling,
                        other_active_tenants,
                        other_active_requests,
                        downstream_cpu_parallelism,
                    );
                }
            }
            let lease_meta = state.tenants.get(&self.tenant).map(|t| {
                let policy_rev = t.policy.as_ref().map(|p| p.revision);
                let lease_info = t.classes[budget_idx].lease.as_ref().map(|lease| {
                    let limit = &lease.wire.policy.limits.budgets[budget_idx];
                    (
                        limit.burst,
                        lease.wire.units,
                        lease.wire.epoch == self.lease_epoch,
                        lease.wire.policy_revision,
                    )
                });
                (policy_rev, lease_info)
            });
            match lease_meta {
                Some((
                    policy_rev,
                    Some((limit_burst, lease_units, same_epoch, lease_policy_rev)),
                )) => {
                    if policy_rev != Some(self.policy_revision)
                        || lease_policy_rev != self.policy_revision
                    {
                        skipped_stale_policy = true;
                    } else if effective_actual < self.estimated_units {
                        let refund = self.estimated_units - effective_actual;
                        refunded_units = refund;
                        let mut remaining_refund_scaled = u128::from(refund) * SCALE;
                        if self.excess_bucket_used_scaled > 0
                            && let Some(wfq) = state.wfq.as_mut()
                        {
                            let ex_cap = u128::from(wfq.config.shared_excess_burst) * SCALE;
                            let ex_refund =
                                remaining_refund_scaled.min(self.excess_bucket_used_scaled);
                            wfq.excess_bucket =
                                wfq.excess_bucket.saturating_add(ex_refund).min(ex_cap);
                            remaining_refund_scaled -= ex_refund;
                        }
                        if let Some(tenant) = state.tenants.get_mut(&self.tenant) {
                            let class = &mut tenant.classes[budget_idx];
                            if class.debt_units > 0 {
                                let whole_refund = u64::try_from(remaining_refund_scaled / SCALE)
                                    .unwrap_or(u64::MAX);
                                let settled = class.debt_units.min(whole_refund);
                                class.debt_units = class.debt_units.saturating_sub(settled);
                                remaining_refund_scaled = remaining_refund_scaled
                                    .saturating_sub(u128::from(settled) * SCALE);
                            }
                            if let Some(lease) = class.lease.as_mut() {
                                if same_epoch {
                                    lease.remaining =
                                        lease.remaining.saturating_add(refund).min(lease_units);
                                }
                                let max_bucket = u128::from(limit_burst.min(lease_units)) * SCALE;
                                lease.bucket = lease
                                    .bucket
                                    .saturating_add(remaining_refund_scaled)
                                    .min(max_bucket);
                            }
                        }
                    } else if effective_actual > self.estimated_units {
                        let raw_overrun = effective_actual - self.estimated_units;
                        if let Some(tenant) = state.tenants.get_mut(&self.tenant) {
                            let (debited, uncompensated) = tenant.classes[budget_idx]
                                .apply_overrun_debit(budget_idx, raw_overrun, same_epoch);
                            overrun_debited_units = debited;
                            uncompensated_units = uncompensated;
                        }
                    }
                }
                Some((policy_rev, None)) if policy_rev != Some(self.policy_revision) => {
                    skipped_stale_policy = true;
                }
                _ => {}
            }
        }

        ReconcileSummary {
            estimated_units: self.estimated_units,
            effective_actual_units: effective_actual,
            refunded_units,
            overrun_debited_units,
            uncompensated_units,
            already_reconciled: false,
            skipped_stale_policy,
        }
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdmissionSnapshot {
    pub known_tenants: usize,
    pub active_leases: usize,
    pub active_requests: u64,
    pub refreshes: usize,
}
fn identifier(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}
fn canonical_uuid(value: &str) -> bool {
    uuid::Uuid::parse_str(value).is_ok_and(|id| id.to_string() == value)
}
#[derive(Clone, Copy, Default)]
struct SlotBorrower {
    weight: u64,
    max_usable: u32,
    other_excess: u32,
    can_admit: bool,
    recent_excess: bool,
    weighted_excess_vtime: u128,
    floor: u32,
    ceil: u32,
}

fn compute_wfq_excess_bounds(excess_pool: u32, borrowers: &mut [SlotBorrower]) {
    let mut remaining_pool = excess_pool;
    let mut unclamped = [true; MAX_TENANTS];
    loop {
        let active_weight: u64 = borrowers
            .iter()
            .enumerate()
            .filter(|(i, _)| unclamped[*i])
            .map(|(_, b)| b.weight)
            .sum();
        if active_weight == 0 || remaining_pool == 0 {
            for (i, b) in borrowers.iter_mut().enumerate() {
                if unclamped[i] {
                    b.floor = 0;
                    b.ceil = 0;
                }
            }
            return;
        }
        let mut clamped_any = false;
        for (i, b) in borrowers.iter_mut().enumerate() {
            if !unclamped[i] {
                continue;
            }
            let raw_floor = u32::try_from((u64::from(remaining_pool) * b.weight) / active_weight)
                .unwrap_or(u32::MAX);
            let raw_ceil = u32::try_from(
                (u64::from(remaining_pool) * b.weight)
                    .div_ceil(active_weight)
                    .max(1),
            )
            .unwrap_or(u32::MAX);
            if b.max_usable <= raw_floor {
                b.floor = b.max_usable;
                b.ceil = b.max_usable;
                remaining_pool = remaining_pool.saturating_sub(b.max_usable);
                unclamped[i] = false;
                clamped_any = true;
            } else {
                b.floor = raw_floor;
                b.ceil = raw_ceil.min(b.max_usable);
            }
        }
        if !clamped_any {
            return;
        }
    }
}

impl Tenant {
    /// Returns `(reachable_fg_concurrency, can_admit_additional_fg)` from currently eligible
    /// foreground leases (permitted, unexpired, current revision, remaining > 0, positive limits).
    fn eligible_foreground_headroom(&self, now: Duration, fg_ceiling_cfg: u32) -> (u32, bool) {
        let active: u32 = self.active[..4].iter().sum();
        let Some(policy) = self.policy.as_ref() else {
            return (active, false);
        };
        let effective_fg_ceiling = self
            .active_downstream_cap(now)
            .map_or(fg_ceiling_cfg, |cap| fg_ceiling_cfg.min(cap));
        let mut entries = [(0u32, 0u64); 4];
        let mut len = 0usize;
        for &cls_budget in &CLASSES[..4] {
            if !policy.permits(cls_budget) {
                continue;
            }
            let Some(lease) = self.classes[cls_budget.index()].lease.as_ref() else {
                continue;
            };
            if (!lease.is_local_static && now >= lease.deadline)
                || lease.wire.policy_revision != policy.revision
            {
                continue;
            }
            let limit = &lease.wire.policy.limits.budgets[cls_budget.index()];
            let effective_remaining = if lease.is_local_static && lease.remaining == 0 {
                lease.wire.units
            } else {
                lease.remaining
            };
            if effective_remaining == 0 || limit.burst == 0 || limit.max_grant_units == 0 {
                continue;
            }
            let cls_cap = effective_fg_ceiling.min(lease.wire.concurrency);
            if cls_cap > active {
                entries[len] = (cls_cap, effective_remaining);
                len += 1;
            }
        }
        entries[..len].sort_unstable_by_key(|&(cap, _)| cap);
        let mut reachable = active;
        for &(cls_cap, rem) in &entries[..len] {
            let add = cls_cap
                .saturating_sub(reachable)
                .min(u32::try_from(rem).unwrap_or(u32::MAX));
            reachable = reachable.saturating_add(add);
        }
        (reachable, reachable > active)
    }

    fn record_excess_slot_contention(
        &mut self,
        now: Duration,
        was_idle_in_excess: bool,
        effective_vtime: u128,
    ) {
        self.last_excess_slot_at = Some(now);
        if was_idle_in_excess {
            self.weighted_excess_vtime = effective_vtime;
        }
    }
}
impl Class {
    fn new() -> Self {
        Self {
            lease: None,
            pending: None,
            refreshing: None,
            failures: 0,
            retry_at: Duration::ZERO,
            debt_units: 0,
        }
    }

    fn settle_debt_from_bucket(&mut self) {
        if self.debt_units == 0 {
            return;
        }
        let Some(lease) = self.lease.as_mut() else {
            return;
        };
        let bucket_whole = u64::try_from(lease.bucket / SCALE).unwrap_or(u64::MAX);
        let settled = self.debt_units.min(bucket_whole);
        lease.bucket = lease.bucket.saturating_sub(u128::from(settled) * SCALE);
        self.debt_units = self.debt_units.saturating_sub(settled);
    }

    fn apply_overrun_debit(
        &mut self,
        budget_idx: usize,
        raw_overrun: u64,
        same_epoch: bool,
    ) -> (u64, u64) {
        let Some(lease) = self.lease.as_mut() else {
            return (0, 0);
        };
        let limit = &lease.wire.policy.limits.budgets[budget_idx];
        let debt_cap = limit.burst.min(limit.max_grant_units);
        if same_epoch {
            let rem_debit = raw_overrun.min(lease.remaining);
            lease.remaining = lease.remaining.saturating_sub(rem_debit);
            if lease.remaining == 0 {
                lease.unmet_demand = true;
            }
        }
        let bucket_whole = u64::try_from(lease.bucket / SCALE).unwrap_or(u64::MAX);
        let bucket_debit = raw_overrun.min(bucket_whole);
        lease.bucket = lease
            .bucket
            .saturating_sub(u128::from(bucket_debit) * SCALE);
        let unapplied = raw_overrun.saturating_sub(bucket_debit);
        let debt_headroom = debt_cap.saturating_sub(self.debt_units);
        let carried = unapplied.min(debt_headroom);
        self.debt_units = self.debt_units.saturating_add(carried);
        let uncompensated = unapplied.saturating_sub(carried);
        (bucket_debit, uncompensated)
    }
}
impl LocalAdmission {
    pub fn new(config: AdmissionConfig, clock: Arc<dyn AdmissionClock>) -> AdmissionResult<Self> {
        if !identifier(&config.cell)
            || !canonical_uuid(&config.process)
            || config.tenants.is_empty()
            || config.tenants.len() > MAX_TENANTS
            || !(1..=MAX_TENANT_FOREGROUND_CONCURRENCY)
                .contains(&config.tenant_foreground_concurrency)
            || config.tenant_maintenance_concurrency != 1
            || !(1..=16).contains(&config.refresh_concurrency)
            || config.clock_uncertainty > Duration::from_secs(5)
        {
            return Err(AdmissionError::InvalidInput);
        }
        let mut tenants = BTreeMap::new();
        for name in &config.tenants {
            if !identifier(name) || tenants.contains_key(name) {
                return Err(AdmissionError::InvalidInput);
            }
            tenants.insert(
                name.clone(),
                Tenant {
                    policy: None,
                    classes: std::array::from_fn(|_| Class::new()),
                    active: [0; 5],
                    active_by_credential: BTreeMap::new(),
                    reserved_concurrency: None,
                    weight: 1,
                    last_active_at: None,
                    reclaim_requested_at: None,
                    weighted_excess_vtime: 0,
                    last_excess_slot_at: None,
                    last_excess_rate_at: None,
                    excess_rate_waiting: false,
                    local_static_managed: false,
                    pending_retirement: false,
                    downstream_cap: None,
                    downstream_cap_expires_at: None,
                    downstream_cap_last_step_at: None,
                    downstream_cap_last_decrease_at: None,
                },
            );
        }
        let last_now = clock.now();
        Ok(Self {
            inner: Arc::new(Inner {
                config,
                clock,
                state: Mutex::new(State {
                    tenants,
                    last_now,
                    refreshes: 0,
                    cursor: 0,
                    sequence: 0,
                    per_credential_foreground_concurrency: None,
                    wfq: None,
                    local_static_reserved_target: None,
                    downstream_cpu_parallelism: None,
                }),
            }),
        })
    }
    /// Cap concurrent active foreground requests per credential key inside each tenant while
    /// keeping `BudgetClass::Maintenance` completely isolated.
    pub fn with_per_credential_concurrency(self, limit: u32) -> AdmissionResult<Self> {
        if limit == 0 {
            return Err(AdmissionError::InvalidInput);
        }
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| AdmissionError::StateUnavailable)?;
        state.per_credential_foreground_concurrency = Some(limit);
        drop(state);
        Ok(self)
    }
    /// Align the downstream AIMD contention/capacity clamp floor with downstream CPU
    /// parallelism (`floor = tenant_reserved.clamp(1, (parallelism / 2).max(1))`).
    pub fn with_downstream_cpu_parallelism(self, parallelism: u32) -> AdmissionResult<Self> {
        if parallelism == 0 {
            return Err(AdmissionError::InvalidInput);
        }
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| AdmissionError::StateUnavailable)?;
        state.downstream_cpu_parallelism = Some(parallelism);
        drop(state);
        Ok(self)
    }
    /// Enable Weighted Fair Queuing with per-tenant reservation shares and shared borrowable
    /// excess capacity for foreground classes (`BudgetClass::Maintenance` stays isolated).
    pub fn with_wfq(self, wfq_config: WfqConfig) -> AdmissionResult<Self> {
        if wfq_config.shared_foreground_concurrency == 0
            || wfq_config.default_reserved_concurrency > wfq_config.shared_foreground_concurrency
            || wfq_config.reclaim_hold.is_zero()
            || (wfq_config.shared_excess_units_per_window > 0
                && wfq_config.shared_excess_burst == 0)
            || (wfq_config.shared_excess_units_per_window == 0
                && wfq_config.shared_excess_burst > 0)
        {
            return Err(AdmissionError::InvalidInput);
        }
        let (mut state, now) = self.locked()?;
        let sum_reserved: u64 = state
            .tenants
            .values()
            .map(|t| {
                u64::from(
                    t.reserved_concurrency
                        .unwrap_or(wfq_config.default_reserved_concurrency),
                )
            })
            .sum();
        if sum_reserved > u64::from(wfq_config.shared_foreground_concurrency) {
            return Err(AdmissionError::InvalidInput);
        }
        let excess_bucket = u128::from(wfq_config.shared_excess_burst) * SCALE;
        state.wfq = Some(WfqState {
            config: wfq_config,
            excess_bucket,
            excess_refill_at: now,
            borrow_admissions: 0,
            reclaim_admissions: 0,
        });
        drop(state);
        Ok(self)
    }
    /// Configure an explicit soft foreground concurrency reservation and WFQ weight for `tenant`.
    pub fn with_tenant_share(
        self,
        tenant: &str,
        reserved_concurrency: u32,
        weight: u32,
    ) -> AdmissionResult<Self> {
        if weight == 0 {
            return Err(AdmissionError::InvalidInput);
        }
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| AdmissionError::StateUnavailable)?;
        if !state.tenants.contains_key(tenant) {
            return Err(AdmissionError::UnknownTenant);
        }
        if let Some(wfq) = &state.wfq {
            let sum_reserved: u64 = state
                .tenants
                .iter()
                .map(|(name, t)| {
                    if name == tenant {
                        u64::from(reserved_concurrency)
                    } else {
                        u64::from(
                            t.reserved_concurrency
                                .unwrap_or(wfq.config.default_reserved_concurrency),
                        )
                    }
                })
                .sum();
            if sum_reserved > u64::from(wfq.config.shared_foreground_concurrency) {
                return Err(AdmissionError::InvalidInput);
            }
        }
        let tenant_state = state
            .tenants
            .get_mut(tenant)
            .expect("checked tenant existence");
        tenant_state.reserved_concurrency = Some(reserved_concurrency);
        tenant_state.weight = weight;
        drop(state);
        Ok(self)
    }
    /// Marks the named already-registered tenants as managed by local static policy
    /// (never overwriting tenants that already hold external Policy Authority leases/refreshes).
    pub fn mark_tenants_local_static(&self, tenants: &[String]) -> AdmissionResult<()> {
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| AdmissionError::StateUnavailable)?;
        for name in tenants {
            let tenant = state
                .tenants
                .get_mut(name)
                .ok_or(AdmissionError::UnknownTenant)?;
            let has_external = tenant.classes.iter().any(|c| {
                c.lease.as_ref().is_some_and(|l| !l.is_local_static)
                    || c.refreshing.is_some()
                    || c.pending.is_some()
            });
            if has_external {
                return Err(AdmissionError::InvalidInput);
            }
            tenant.local_static_managed = true;
        }
        Ok(())
    }
    /// Register newly discovered tenants, retire drained local-static tenants
    /// no longer in `tenants`, and install non-expiring local static policies/leases
    /// for standalone deployments without an external Policy Authority.
    /// Existing tenants retain their active permits, token buckets, and debt.
    /// External PA-managed tenants and their reservations are never overwritten.
    pub fn sync_tenants_with_local_policy(
        &self,
        tenants: impl IntoIterator<Item = String>,
        defaults: &LocalStaticPolicyConfig,
    ) -> AdmissionResult<()> {
        defaults.validate()?;
        let mut incoming = std::collections::BTreeSet::new();
        for name in tenants {
            if !identifier(&name) {
                return Err(AdmissionError::InvalidInput);
            }
            incoming.insert(name);
        }
        let (mut state, now) = self.locked()?;
        // Compute drained removals and prospective count BEFORE mutating state so a failed
        // sync (e.g. > MAX_TENANTS) leaves the entire existing roster and accounting intact.
        let to_remove: Vec<String> = state
            .tenants
            .iter()
            .filter(|(name, t)| {
                t.local_static_managed
                    && !incoming.contains(*name)
                    && t.active.iter().all(|&c| c == 0)
                    && t.active_by_credential.is_empty()
            })
            .map(|(name, _)| name.clone())
            .collect();
        let remove_set: std::collections::BTreeSet<&str> =
            to_remove.iter().map(String::as_str).collect();
        let total_after = state
            .tenants
            .keys()
            .filter(|k| !remove_set.contains(k.as_str()))
            .chain(incoming.iter())
            .collect::<std::collections::BTreeSet<_>>()
            .len();
        if total_after == 0 || total_after > MAX_TENANTS {
            return Err(AdmissionError::InvalidInput);
        }
        let local_ttl = Duration::from_millis(MAX_LEASE_MS)
            .checked_sub(self.inner.config.clock_uncertainty)
            .filter(|d| !d.is_zero())
            .ok_or(AdmissionError::InvalidInput)?;
        let budget_limits = defaults.budget_limits();
        let limits = crate::policy::Limits {
            budgets: budget_limits.clone(),
            max_concurrency: defaults.tenant_foreground_concurrency,
            quotas: crate::quota::QuotaLimits {
                max_indexes: u64::MAX,
                max_live_records: u64::MAX,
                max_logical_bytes: u64::MAX,
                max_reserved_physical_bytes: u64::MAX,
                max_index_records: u64::MAX,
                max_index_logical_bytes: u64::MAX,
            },
        };
        limits
            .validate()
            .map_err(|_| AdmissionError::InvalidInput)?;
        for name in to_remove {
            state.tenants.remove(&name);
        }
        for (name, t) in state.tenants.iter_mut() {
            if t.local_static_managed {
                t.pending_retirement = !incoming.contains(name);
            }
        }
        for name in &incoming {
            if !state.tenants.contains_key(name) {
                state.tenants.insert(
                    name.clone(),
                    Tenant {
                        policy: None,
                        classes: std::array::from_fn(|_| Class::new()),
                        active: [0; 5],
                        active_by_credential: BTreeMap::new(),
                        reserved_concurrency: None,
                        weight: 1,
                        last_active_at: None,
                        reclaim_requested_at: None,
                        weighted_excess_vtime: 0,
                        last_excess_slot_at: None,
                        last_excess_rate_at: None,
                        excess_rate_waiting: false,
                        local_static_managed: true,
                        pending_retirement: false,
                        downstream_cap: None,
                        downstream_cap_expires_at: None,
                        downstream_cap_last_step_at: None,
                        downstream_cap_last_decrease_at: None,
                    },
                );
            }
            let tenant_state = state
                .tenants
                .get_mut(name)
                .expect("inserted or existing tenant");
            // Never overwrite an external PA-managed tenant (even before its first lease arrives).
            if !tenant_state.local_static_managed {
                continue;
            }
            tenant_state.pending_retirement = false;
            if tenant_state.policy.is_none() {
                let policy = EffectivePolicy {
                    tenant: name.clone(),
                    revision: 1,
                    tier: crate::policy::TierRef {
                        tenant: None,
                        id: "local-static".into(),
                        version: 1,
                    },
                    status: crate::policy::TenantStatus::Active,
                    limits: limits.clone(),
                    revoked_access_keys: Vec::new(),
                    effective_by_ms: 0,
                };
                tenant_state.policy = Some(policy.clone());
                for class in CLASSES {
                    let slot = &mut tenant_state.classes[class.index()];
                    if slot.lease.is_none() {
                        let limit = &budget_limits[class.index()];
                        let concurrency = if class == BudgetClass::Maintenance {
                            1
                        } else {
                            defaults.tenant_foreground_concurrency
                        };
                        slot.lease = Some(LocalLease {
                            wire: AllocationLease {
                                allocation_id: format!("local-{}-{}-1", name, class.index()),
                                tenant: name.clone(),
                                cell: self.inner.config.cell.clone(),
                                process: self.inner.config.process.clone(),
                                budget: class,
                                epoch: 1,
                                policy_revision: 1,
                                issued_at_ms: 0,
                                expires_at_ms: MAX_LEASE_MS,
                                window: 0,
                                units: limit.max_grant_units,
                                concurrency,
                                policy: policy.clone(),
                            },
                            deadline: now.saturating_add(local_ttl),
                            remaining: limit.max_grant_units,
                            bucket: u128::from(limit.burst) * SCALE,
                            refill_at: now,
                            unmet_demand: false,
                            is_local_static: true,
                        });
                    }
                }
            }
        }
        state.local_static_reserved_target = Some(
            defaults
                .default_reserved_concurrency
                .min(defaults.tenant_foreground_concurrency),
        );
        state.recalculate_local_static_reservations();
        drop(state);
        Ok(())
    }
    pub fn cell(&self) -> &str {
        &self.inner.config.cell
    }
    pub fn process(&self) -> &str {
        &self.inner.config.process
    }
    fn locked(&self) -> AdmissionResult<(std::sync::MutexGuard<'_, State>, Duration)> {
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| AdmissionError::StateUnavailable)?;
        let now = self.inner.clock.now();
        if now < state.last_now {
            return Err(AdmissionError::ClockUncertain);
        }
        state.last_now = now;
        Ok((state, now))
    }
    /// Fast non-mutating concurrency pre-check used to shed `429` storms before parsing
    /// large request bodies. Returns `Ok(())` whenever tenant/policy/lease/weight validation
    /// must run in `admit_estimated` so canonical non-concurrency errors are preserved.
    pub fn check_concurrency_available(
        &self,
        tenant: &str,
        credential: Option<&str>,
        budget: BudgetClass,
        max_possible_units: u64,
    ) -> AdmissionResult<()> {
        if credential.is_some_and(|key| !identifier(key)) {
            return Ok(());
        }
        let (mut state, now) = self.locked()?;
        let cred_ceiling = state.per_credential_foreground_concurrency;
        let fg_ceiling_cfg = self.inner.config.tenant_foreground_concurrency;
        let maint_ceiling_cfg = self.inner.config.tenant_maintenance_concurrency;
        let Some(tenant_state) = state.tenants.get_mut(tenant) else {
            return Ok(());
        };
        let Some(policy) = tenant_state.policy.as_ref() else {
            return Ok(());
        };
        if credential.is_some_and(|key| policy.revoked_access_keys.iter().any(|id| id == key)) {
            return Ok(());
        }
        if !policy.permits(budget) {
            return Ok(());
        }
        let Some(lease) = tenant_state.classes[budget.index()].lease.as_ref() else {
            return Ok(());
        };
        if !lease.is_local_static && now >= lease.deadline {
            return Ok(());
        }
        if lease.wire.policy_revision != policy.revision {
            return Ok(());
        }
        let limit = &lease.wire.policy.limits.budgets[budget.index()];
        let max_admissible = limit.burst.min(limit.max_grant_units);
        if max_possible_units > max_admissible
            || (!lease.is_local_static && lease.remaining < max_possible_units)
        {
            return Ok(());
        }
        let active = if budget == BudgetClass::Maintenance {
            tenant_state.active[4]
        } else {
            tenant_state.active[..4].iter().sum()
        };
        let ceiling = if budget == BudgetClass::Maintenance {
            maint_ceiling_cfg
        } else {
            fg_ceiling_cfg
        };
        if active >= ceiling.min(lease.wire.concurrency) {
            return Err(AdmissionError::TenantConcurrency);
        }
        if budget != BudgetClass::Maintenance {
            if active == 0
                && tenant_state
                    .downstream_cap_expires_at
                    .is_some_and(|exp| now >= exp)
            {
                tenant_state.clear_downstream_cap();
            } else if let Some(cap) = tenant_state.downstream_cap
                && active >= cap
            {
                return Err(AdmissionError::TenantConcurrency);
            }
            if let (Some(cred_limit), Some(cred)) = (cred_ceiling, credential) {
                let cred_active = tenant_state
                    .active_by_credential
                    .get(cred)
                    .copied()
                    .unwrap_or(0);
                if cred_active >= cred_limit {
                    return Err(AdmissionError::CredentialConcurrency);
                }
            }
        }
        Ok(())
    }
    pub fn admit(
        &self,
        tenant: &str,
        credential: Option<&str>,
        budget: BudgetClass,
        weight: u64,
    ) -> AdmissionResult<AdmissionPermit> {
        self.admit_estimated(tenant, credential, budget, weight)
    }
    /// Admit a request reserving `estimated_units` up front. Callers may later reconcile actual
    /// consumed work via [`AdmissionPermit::reconcile_actual`]; dropping without reconciliation
    /// preserves the initial estimate while releasing concurrency slots immediately.
    pub fn admit_estimated(
        &self,
        tenant: &str,
        credential: Option<&str>,
        budget: BudgetClass,
        estimated_units: u64,
    ) -> AdmissionResult<AdmissionPermit> {
        if estimated_units == 0 || credential.is_some_and(|key| !identifier(key)) {
            return Err(AdmissionError::InvalidInput);
        }
        let (mut state, now) = self.locked()?;
        let cred_ceiling = state.per_credential_foreground_concurrency;
        let fg_ceiling_cfg = self.inner.config.tenant_foreground_concurrency;
        let maint_ceiling_cfg = self.inner.config.tenant_maintenance_concurrency;

        let (active, lease_epoch, policy_revision) = {
            let tenant_state = state
                .tenants
                .get_mut(tenant)
                .ok_or(AdmissionError::UnknownTenant)?;
            let policy = tenant_state
                .policy
                .as_ref()
                .ok_or(AdmissionError::PolicyUnavailable)?;
            if credential.is_some_and(|key| policy.revoked_access_keys.iter().any(|id| id == key)) {
                return Err(AdmissionError::CredentialRevoked);
            }
            if !policy.permits(budget) {
                return Err(AdmissionError::Blocked);
            }
            let lease = tenant_state.classes[budget.index()]
                .lease
                .as_mut()
                .ok_or(AdmissionError::PolicyUnavailable)?;
            let local_ttl = Duration::from_millis(MAX_LEASE_MS)
                .checked_sub(self.inner.config.clock_uncertainty)
                .unwrap_or_else(|| Duration::from_millis(MAX_LEASE_MS));
            if lease.is_local_static && now >= lease.deadline {
                lease.deadline = now.saturating_add(local_ttl);
                lease.remaining = lease.wire.units;
            }
            if now >= lease.deadline {
                return Err(AdmissionError::LeaseExpired);
            }
            if lease.wire.policy_revision != policy.revision {
                return Err(AdmissionError::StaleLease);
            }
            // Only reject weights that exceed the policy's own configured capacity; temporary
            // smaller grants still fail as retryable BudgetExhausted and trigger unmet-demand refresh.
            let limit = &lease.wire.policy.limits.budgets[budget.index()];
            let max_admissible = limit.burst.min(limit.max_grant_units);
            if estimated_units > max_admissible {
                return Err(AdmissionError::WeightExceedsLimit);
            }
            if lease.is_local_static && lease.remaining < estimated_units {
                lease.remaining = lease.wire.units;
            }
            if lease.remaining < estimated_units {
                lease.unmet_demand = true;
                return Err(AdmissionError::BudgetExhausted);
            }
            let active = if budget == BudgetClass::Maintenance {
                tenant_state.active[4]
            } else {
                tenant_state.active[..4].iter().sum()
            };
            let ceiling = if budget == BudgetClass::Maintenance {
                maint_ceiling_cfg
            } else {
                fg_ceiling_cfg
            };
            if active >= ceiling.min(lease.wire.concurrency) {
                return Err(AdmissionError::TenantConcurrency);
            }
            let lease_epoch = lease.wire.epoch;
            let lease_policy_revision = lease.wire.policy_revision;
            if budget != BudgetClass::Maintenance {
                if active == 0
                    && tenant_state
                        .downstream_cap_expires_at
                        .is_some_and(|exp| now >= exp)
                {
                    tenant_state.clear_downstream_cap();
                } else if let Some(cap) = tenant_state.downstream_cap
                    && active >= cap
                {
                    return Err(AdmissionError::TenantConcurrency);
                }
            }
            if budget != BudgetClass::Maintenance
                && let (Some(cred_limit), Some(cred)) = (cred_ceiling, credential)
            {
                let cred_active = tenant_state
                    .active_by_credential
                    .get(cred)
                    .copied()
                    .unwrap_or(0);
                if cred_active >= cred_limit {
                    return Err(AdmissionError::CredentialConcurrency);
                }
            }
            (active, lease_epoch, lease_policy_revision)
        };

        let mut used_borrowed_slot = false;
        let mut used_reclaimed_slot = false;
        let mut effective_tenant_vtime = state.tenants[tenant].weighted_excess_vtime;
        let mut tenant_was_idle_in_excess = false;
        let mut min_rate_contender_vtime: Option<u128> = None;
        let mut rate_window = Duration::from_secs(1);

        if budget != BudgetClass::Maintenance
            && let Some(wfq) = &state.wfq
        {
            let shared_cap = wfq.config.shared_foreground_concurrency;
            let default_res = wfq.config.default_reserved_concurrency;
            let hold = wfq.config.reclaim_hold;
            rate_window = hold.max(Duration::from_secs(1));

            let caller = &state.tenants[tenant];
            let tenant_reserved = caller.reserved_concurrency.unwrap_or(default_res);
            let tenant_weight = u64::from(caller.weight.max(1));
            tenant_was_idle_in_excess = active <= tenant_reserved
                && caller
                    .last_excess_slot_at
                    .is_none_or(|ts| now.saturating_sub(ts) >= hold)
                && caller
                    .last_excess_rate_at
                    .is_none_or(|ts| now.saturating_sub(ts) >= rate_window);

            let caller_ceiling = caller.eligible_foreground_headroom(now, fg_ceiling_cfg).0;
            let mut total_fg_active = 0u32;
            let mut protected_for_others = 0u32;
            let mut protected_reserved_for_others = 0u32;
            let mut other_borrowing_above_reserved = false;
            let mut any_other_reclaim_active = false;
            let mut min_active_vtime: Option<u128> = None;

            for (name, other) in &state.tenants {
                let other_active: u32 = other.active[..4].iter().sum();
                total_fg_active = total_fg_active.saturating_add(other_active);
                if name != tenant {
                    let other_reserved = other.reserved_concurrency.unwrap_or(default_res);
                    let other_reclaim_active = other
                        .reclaim_requested_at
                        .is_some_and(|ts| now.saturating_sub(ts) < hold)
                        && other_active < other_reserved;
                    let is_held = other_active > 0
                        || other
                            .last_active_at
                            .is_some_and(|ts| now.saturating_sub(ts) < hold)
                        || other_reclaim_active;
                    if is_held {
                        protected_for_others =
                            protected_for_others.saturating_add(other_active.max(other_reserved));
                        protected_reserved_for_others =
                            protected_reserved_for_others.saturating_add(other_reserved);
                    }
                    if other_active > other_reserved {
                        other_borrowing_above_reserved = true;
                    }
                    if other_reclaim_active {
                        any_other_reclaim_active = true;
                    }
                    let (_, other_can_admit) =
                        other.eligible_foreground_headroom(now, fg_ceiling_cfg);
                    let other_is_slot_borrower = other_can_admit
                        && (other_active > other_reserved
                            || other
                                .last_excess_slot_at
                                .is_some_and(|ts| now.saturating_sub(ts) < hold));
                    let other_is_rate_contender = other_can_admit
                        && other
                            .last_excess_rate_at
                            .is_some_and(|ts| now.saturating_sub(ts) < rate_window);
                    if other_is_rate_contender {
                        min_rate_contender_vtime = Some(
                            min_rate_contender_vtime.map_or(other.weighted_excess_vtime, |v| {
                                v.min(other.weighted_excess_vtime)
                            }),
                        );
                    }
                    if other_is_slot_borrower || other_is_rate_contender {
                        min_active_vtime =
                            Some(min_active_vtime.map_or(other.weighted_excess_vtime, |v| {
                                v.min(other.weighted_excess_vtime)
                            }));
                    }
                }
            }

            if tenant_was_idle_in_excess {
                effective_tenant_vtime = min_active_vtime.unwrap_or(0);
            }

            if active < tenant_reserved {
                if total_fg_active >= shared_cap {
                    let tenant_state = state
                        .tenants
                        .get_mut(tenant)
                        .expect("checked tenant existence");
                    tenant_state.reclaim_requested_at = Some(now);
                    tenant_state.last_active_at = Some(now);
                    return Err(AdmissionError::TenantConcurrency);
                }
                used_reclaimed_slot = other_borrowing_above_reserved;
            } else {
                if total_fg_active >= shared_cap
                    || any_other_reclaim_active
                    || active
                        .saturating_add(1)
                        .saturating_add(protected_for_others)
                        > shared_cap
                {
                    let tenant_state = state
                        .tenants
                        .get_mut(tenant)
                        .expect("checked tenant existence");
                    tenant_state.record_excess_slot_contention(
                        now,
                        tenant_was_idle_in_excess,
                        effective_tenant_vtime,
                    );
                    return Err(AdmissionError::TenantConcurrency);
                }
                let total_held_reserved =
                    tenant_reserved.saturating_add(protected_reserved_for_others);
                let excess_pool = shared_cap.saturating_sub(total_held_reserved);
                let current_excess_slots = active.saturating_sub(tenant_reserved);
                let slots_remaining_after_grant = shared_cap.saturating_sub(
                    active
                        .saturating_add(1)
                        .saturating_add(protected_for_others),
                );

                let mut borrowers = [SlotBorrower::default(); MAX_TENANTS];
                borrowers[0] = SlotBorrower {
                    weight: tenant_weight,
                    max_usable: caller_ceiling
                        .max(active.saturating_add(1))
                        .saturating_sub(tenant_reserved),
                    ..SlotBorrower::default()
                };
                let mut n_borrowers = 1usize;
                for (name, other) in &state.tenants {
                    if name == tenant {
                        continue;
                    }
                    let other_active: u32 = other.active[..4].iter().sum();
                    let other_reserved = other.reserved_concurrency.unwrap_or(default_res);
                    let recent_excess = other
                        .last_excess_slot_at
                        .is_some_and(|ts| now.saturating_sub(ts) < hold);
                    if other_active <= other_reserved && !recent_excess {
                        continue;
                    }
                    let (other_ceiling, other_can_admit) =
                        other.eligible_foreground_headroom(now, fg_ceiling_cfg);
                    borrowers[n_borrowers] = SlotBorrower {
                        weight: u64::from(other.weight.max(1)),
                        max_usable: other_ceiling.saturating_sub(other_reserved),
                        other_excess: other_active.saturating_sub(other_reserved),
                        can_admit: other_can_admit,
                        recent_excess,
                        weighted_excess_vtime: other.weighted_excess_vtime,
                        floor: 0,
                        ceil: 0,
                    };
                    n_borrowers += 1;
                }
                compute_wfq_excess_bounds(excess_pool, &mut borrowers[..n_borrowers]);
                let tenant_floor = borrowers[0].floor;
                let tenant_ceil = borrowers[0].ceil;

                let mut min_slot_contender_vtime: Option<u128> = None;
                let mut other_unfilled_floor = 0u32;
                let mut has_other_contender_with_headroom = false;
                for b in &borrowers[1..n_borrowers] {
                    other_unfilled_floor =
                        other_unfilled_floor.saturating_add(b.floor.saturating_sub(b.other_excess));
                    if b.other_excess < b.ceil && b.can_admit {
                        has_other_contender_with_headroom = true;
                        if b.recent_excess {
                            min_slot_contender_vtime = Some(
                                min_slot_contender_vtime.map_or(b.weighted_excess_vtime, |v| {
                                    v.min(b.weighted_excess_vtime)
                                }),
                            );
                        }
                    }
                }
                if current_excess_slots >= tenant_floor
                    && (slots_remaining_after_grant < other_unfilled_floor
                        || (current_excess_slots >= tenant_ceil
                            && has_other_contender_with_headroom)
                        || min_slot_contender_vtime
                            .is_some_and(|min_v| effective_tenant_vtime > min_v))
                {
                    let tenant_state = state
                        .tenants
                        .get_mut(tenant)
                        .expect("checked tenant existence");
                    tenant_state.record_excess_slot_contention(
                        now,
                        tenant_was_idle_in_excess,
                        effective_tenant_vtime,
                    );
                    return Err(AdmissionError::TenantConcurrency);
                }
                used_borrowed_slot = true;
            }
        }

        let required = u128::from(estimated_units) * SCALE;
        let mut excess_bucket_used_scaled = 0u128;
        let (own_deficit_nanos, refill_rate, current_bucket_after_refill, remaining_debt) = {
            let tenant_state = state
                .tenants
                .get_mut(tenant)
                .expect("checked tenant existence");
            let class = &mut tenant_state.classes[budget.index()];
            let (units_per_window, burst, lease_units) = {
                let lease = class.lease.as_mut().expect("checked lease existence");
                let limit = &lease.wire.policy.limits.budgets[budget.index()];
                let elapsed = now.saturating_sub(lease.refill_at).as_nanos();
                lease.bucket = lease
                    .bucket
                    .saturating_add(elapsed.saturating_mul(u128::from(limit.units_per_window)))
                    .min(u128::from(limit.burst.min(lease.wire.units)) * SCALE);
                lease.refill_at = now;
                (limit.units_per_window, limit.burst, lease.wire.units)
            };
            let _ = (burst, lease_units);
            class.settle_debt_from_bucket();
            let lease = class.lease.as_ref().expect("checked lease existence");
            let deficit = if class.debt_units > 0 {
                u128::from(class.debt_units)
                    .saturating_mul(SCALE)
                    .saturating_add(required)
                    .saturating_sub(lease.bucket)
            } else {
                required.saturating_sub(lease.bucket)
            };
            (deficit, units_per_window, lease.bucket, class.debt_units)
        };

        if remaining_debt > 0 {
            let nanos = own_deficit_nanos.div_ceil(u128::from(refill_rate));
            let retry_after_ms = u64::try_from(nanos.div_ceil(1_000_000)).unwrap_or(u64::MAX);
            return Err(AdmissionError::RateLimited { retry_after_ms });
        }

        if own_deficit_nanos > 0 {
            let mut rate_satisfied = false;
            let rate_gated =
                min_rate_contender_vtime.is_some_and(|min_v| effective_tenant_vtime > min_v);
            if budget != BudgetClass::Maintenance
                && !rate_gated
                && let Some(wfq) = state.wfq.as_mut()
                && wfq.config.shared_excess_units_per_window > 0
            {
                let ex_elapsed = now.saturating_sub(wfq.excess_refill_at).as_nanos();
                let ex_cap = u128::from(wfq.config.shared_excess_burst) * SCALE;
                wfq.excess_bucket = wfq
                    .excess_bucket
                    .saturating_add(
                        ex_elapsed
                            .saturating_mul(u128::from(wfq.config.shared_excess_units_per_window)),
                    )
                    .min(ex_cap);
                wfq.excess_refill_at = now;
                if current_bucket_after_refill + wfq.excess_bucket >= required {
                    wfq.excess_bucket -= own_deficit_nanos;
                    excess_bucket_used_scaled = own_deficit_nanos;
                    rate_satisfied = true;
                }
            }
            if !rate_satisfied {
                if budget != BudgetClass::Maintenance
                    && let Some(wfq) = &state.wfq
                    && wfq.config.shared_excess_units_per_window > 0
                {
                    let tenant_state = state
                        .tenants
                        .get_mut(tenant)
                        .expect("checked tenant existence");
                    tenant_state.last_excess_rate_at = Some(now);
                    tenant_state.excess_rate_waiting = true;
                    if tenant_was_idle_in_excess {
                        tenant_state.weighted_excess_vtime = effective_tenant_vtime;
                    }
                }
                let nanos = own_deficit_nanos.div_ceil(u128::from(refill_rate));
                let retry_after_ms = u64::try_from(nanos.div_ceil(1_000_000)).unwrap_or(u64::MAX);
                return Err(AdmissionError::RateLimited { retry_after_ms });
            }
        }

        if let Some(wfq) = state.wfq.as_mut() {
            if used_borrowed_slot {
                wfq.borrow_admissions = wfq.borrow_admissions.saturating_add(1);
            }
            if used_reclaimed_slot {
                wfq.reclaim_admissions = wfq.reclaim_admissions.saturating_add(1);
            }
        }

        let tenant_state = state
            .tenants
            .get_mut(tenant)
            .expect("checked tenant existence");
        if used_borrowed_slot || excess_bucket_used_scaled > 0 {
            let weight_u128 = u128::from(tenant_state.weight.max(1));
            if tenant_was_idle_in_excess {
                tenant_state.weighted_excess_vtime = effective_tenant_vtime;
            }
            if used_borrowed_slot {
                tenant_state.weighted_excess_vtime = tenant_state
                    .weighted_excess_vtime
                    .saturating_add((SCALE / weight_u128).max(1));
                tenant_state.last_excess_slot_at = Some(now);
            }
            if excess_bucket_used_scaled > 0 {
                tenant_state.weighted_excess_vtime = tenant_state
                    .weighted_excess_vtime
                    .saturating_add((excess_bucket_used_scaled / weight_u128).max(1));
                tenant_state.last_excess_rate_at = Some(now);
                tenant_state.excess_rate_waiting = false;
            }
        }
        let lease = tenant_state.classes[budget.index()]
            .lease
            .as_mut()
            .expect("checked lease existence");
        if own_deficit_nanos == 0 {
            lease.bucket -= required;
        } else {
            lease.bucket = 0;
        }
        lease.remaining -= estimated_units;
        tenant_state.active[budget.index()] += 1;
        if budget != BudgetClass::Maintenance {
            tenant_state.last_active_at = Some(now);
            tenant_state.reclaim_requested_at = None;
        }
        let tracked_cred = (budget != BudgetClass::Maintenance)
            .then_some(credential)
            .flatten()
            .map(str::to_owned);
        if let Some(ref cred) = tracked_cred {
            tenant_state
                .active_by_credential
                .entry(cred.clone())
                .and_modify(|count| *count += 1)
                .or_insert(1);
        }
        let _ = rate_window;
        Ok(AdmissionPermit {
            inner: self.inner.clone(),
            tenant: tenant.into(),
            budget,
            credential: tracked_cred,
            estimated_units,
            lease_epoch,
            policy_revision,
            excess_bucket_used_scaled,
            extra_units: Arc::new(AtomicU64::new(0)),
            reconciled: AtomicBool::new(false),
            used_borrowed_slot,
            used_reclaimed_slot,
        })
    }
    /// Candidates only; beginning refresh performs the bounded single-flight claim.
    pub fn refresh_plan(&self) -> AdmissionResult<Vec<RefreshTarget>> {
        let (mut state, now) = self.locked()?;
        let names: Vec<_> = state.tenants.keys().cloned().collect();
        let total = names.len() * CLASSES.len();
        let available = self
            .inner
            .config
            .refresh_concurrency
            .saturating_sub(state.refreshes);
        if available == 0 {
            return Ok(Vec::new());
        }
        let mut targets = Vec::with_capacity(available);
        for step in 0..total {
            let index = (state.cursor + step) % total;
            let name = &names[index % names.len()];
            let budget = CLASSES[index / names.len()];
            let tenant = &state.tenants[name];
            let class = &tenant.classes[budget.index()];
            let allowed = tenant
                .policy
                .as_ref()
                .is_none_or(|policy| policy.permits(budget));
            let due = class.lease.as_ref().is_none_or(|lease| {
                if lease.is_local_static {
                    return false;
                }
                lease.remaining == 0
                    || lease.unmet_demand
                    || lease.wire.policy_revision
                        != tenant.policy.as_ref().map_or(0, |p| p.revision)
                    || lease.deadline.saturating_sub(now) <= Duration::from_secs(5)
            });
            if allowed && due && class.refreshing.is_none() && now >= class.retry_at {
                targets.push(RefreshTarget {
                    tenant: name.clone(),
                    budget,
                });
            }
            if targets.len() >= available {
                state.cursor = (index + 1) % total;
                break;
            }
        }
        Ok(targets)
    }
    pub fn begin_refresh(
        &self,
        tenant: &str,
        budget: BudgetClass,
    ) -> AdmissionResult<RefreshAttempt> {
        let (mut state, now) = self.locked()?;
        if !state.tenants.contains_key(tenant) {
            return Err(AdmissionError::UnknownTenant);
        }
        if state.refreshes >= self.inner.config.refresh_concurrency {
            return Err(AdmissionError::RefreshBusy);
        }
        let class = &state.tenants[tenant].classes[budget.index()];
        if class.refreshing.is_some() || now < class.retry_at {
            return Err(AdmissionError::RefreshBusy);
        }
        let sequence = state
            .sequence
            .checked_add(1)
            .ok_or(AdmissionError::StateUnavailable)?;
        state.sequence = sequence;
        let class = &mut state
            .tenants
            .get_mut(tenant)
            .expect("checked tenant")
            .classes[budget.index()];
        if class.pending.as_ref().is_some_and(|pending| {
            now.saturating_sub(pending.first_started) >= Duration::from_millis(MAX_LEASE_MS)
        }) {
            class.pending = None;
        }
        let pending = class.pending.get_or_insert_with(|| Pending {
            id: uuid::Uuid::new_v4().to_string(),
            first_started: now,
        });
        let id = pending.id.clone();
        let first_started = pending.first_started;
        class.refreshing = Some(sequence);
        state.refreshes += 1;
        Ok(RefreshAttempt {
            inner: self.inner.clone(),
            tenant: tenant.into(),
            budget,
            id,
            first_started,
            sequence,
        })
    }
    pub fn install(&self, attempt: &RefreshAttempt, lease: AllocationLease) -> AdmissionResult<()> {
        if !Arc::ptr_eq(&self.inner, &attempt.inner) {
            return Err(AdmissionError::InvalidLease);
        }
        let ttl = lease
            .expires_at_ms
            .checked_sub(lease.issued_at_ms)
            .ok_or(AdmissionError::InvalidLease)?;
        let end = lease
            .window
            .checked_add(1)
            .and_then(|window| window.checked_mul(WINDOW_MS))
            .ok_or(AdmissionError::InvalidLease)?;
        let limit = &lease.policy.limits.budgets[lease.budget.index()];
        if lease.allocation_id != attempt.id
            || lease.tenant != attempt.tenant
            || lease.cell != self.cell()
            || lease.process != self.process()
            || lease.budget != attempt.budget
            || lease.epoch == 0
            || lease.policy_revision != lease.policy.revision
            || lease.policy.tenant != lease.tenant
            || lease.policy.validate().is_err()
            || !(5_000..=MAX_LEASE_MS).contains(&ttl)
            || lease.window != lease.issued_at_ms / WINDOW_MS
            || lease.expires_at_ms > end
            || lease.units == 0
            || lease.units > limit.max_grant_units
            || lease.concurrency == 0
            || (lease.budget == BudgetClass::Maintenance && lease.concurrency > 1)
            || (lease.budget != BudgetClass::Maintenance
                && lease.concurrency > lease.policy.limits.max_concurrency)
            || !lease.policy.permits(lease.budget)
        {
            return Err(AdmissionError::InvalidLease);
        }
        let lifetime = Duration::from_millis(ttl)
            .checked_sub(self.inner.config.clock_uncertainty)
            .ok_or(AdmissionError::LeaseExpired)?;
        let deadline = attempt
            .first_started
            .checked_add(lifetime)
            .ok_or(AdmissionError::ClockUncertain)?;
        let (mut state, now) = self.locked()?;
        let tenant = state
            .tenants
            .get_mut(&attempt.tenant)
            .ok_or(AdmissionError::UnknownTenant)?;
        let class = &mut tenant.classes[attempt.budget.index()];
        if let Some(current) = &class.lease {
            if current.wire.allocation_id == lease.allocation_id {
                if current.wire != lease {
                    return Err(AdmissionError::InvalidLease);
                }
                if tenant
                    .policy
                    .as_ref()
                    .is_some_and(|policy| policy.revision > lease.policy_revision)
                {
                    return Err(AdmissionError::StaleLease);
                }
                return if now < current.deadline {
                    Ok(())
                } else {
                    Err(AdmissionError::LeaseExpired)
                };
            }
            if lease.epoch <= current.wire.epoch {
                return Err(AdmissionError::StaleLease);
            }
        }
        if class.refreshing != Some(attempt.sequence)
            || class.pending.as_ref().is_none_or(|pending| {
                pending.id != attempt.id || pending.first_started != attempt.first_started
            })
        {
            return Err(AdmissionError::StaleLease);
        }
        if tenant
            .policy
            .as_ref()
            .is_some_and(|policy| policy.revision > lease.policy_revision)
        {
            return Err(AdmissionError::StaleLease);
        }
        if tenant.policy.as_ref().is_some_and(|policy| {
            policy.revision == lease.policy_revision && policy != &lease.policy
        }) {
            return Err(AdmissionError::InvalidLease);
        }
        if now >= deadline {
            return Err(AdmissionError::LeaseExpired);
        }
        // A new finite pool cannot create a second initial burst. No shaping credit
        // accumulates through expired allocations or a known blocked policy interval.
        let same_policy = class
            .lease
            .as_ref()
            .is_some_and(|prior| prior.wire.policy_revision == lease.policy_revision)
            && tenant
                .policy
                .as_ref()
                .is_none_or(|policy| policy.revision == lease.policy_revision);
        let mut bucket = if same_policy {
            let prior = class
                .lease
                .as_ref()
                .expect("same_policy requires a prior lease");
            let allowed = tenant.policy.as_ref().is_some_and(|policy| {
                policy.revision == prior.wire.policy_revision && policy.permits(attempt.budget)
            });
            let elapsed = if allowed {
                now.min(prior.deadline)
                    .saturating_sub(prior.refill_at)
                    .as_nanos()
            } else {
                0
            };
            let rate = prior.wire.policy.limits.budgets[attempt.budget.index()].units_per_window;
            prior
                .bucket
                .saturating_add(elapsed.saturating_mul(u128::from(rate)))
                .min(u128::from(lease.units.min(limit.burst)) * SCALE)
        } else {
            u128::from(lease.units.min(limit.burst)) * SCALE
        };
        if same_policy {
            let debt_cap = limit.burst.min(limit.max_grant_units);
            class.debt_units = class.debt_units.min(debt_cap);
            if class.debt_units > 0 {
                let bucket_whole = u64::try_from(bucket / SCALE).unwrap_or(u64::MAX);
                let settled = class.debt_units.min(bucket_whole);
                bucket = bucket.saturating_sub(u128::from(settled) * SCALE);
                class.debt_units = class.debt_units.saturating_sub(settled);
            }
        } else {
            class.debt_units = 0;
        }
        tenant.policy = Some(lease.policy.clone());
        class.lease = Some(LocalLease {
            remaining: lease.units,
            bucket,
            refill_at: now,
            deadline,
            wire: lease,
            unmet_demand: false,
            is_local_static: false,
        });
        class.pending = None;
        class.failures = 0;
        class.retry_at = now;
        Ok(())
    }
    pub fn refresh_failed(&self, attempt: &RefreshAttempt) -> AdmissionResult<()> {
        self.defer_refresh(attempt, None)
    }

    pub(crate) fn defer_refresh(
        &self,
        attempt: &RefreshAttempt,
        retry_after_ms: Option<u64>,
    ) -> AdmissionResult<()> {
        if !Arc::ptr_eq(&self.inner, &attempt.inner) {
            return Err(AdmissionError::InvalidInput);
        }
        let (mut state, now) = self.locked()?;
        let class = &mut state
            .tenants
            .get_mut(&attempt.tenant)
            .ok_or(AdmissionError::UnknownTenant)?
            .classes[attempt.budget.index()];
        if class.refreshing != Some(attempt.sequence)
            || class.pending.as_ref().is_none_or(|p| p.id != attempt.id)
        {
            return Err(AdmissionError::StaleLease);
        }
        class.failures = class.failures.saturating_add(1);
        let delay = retry_after_ms.map_or_else(
            || (200u64 << class.failures.saturating_sub(1).min(5)).min(5_000),
            |delay| delay.clamp(200, WINDOW_MS),
        );
        let jitter =
            uuid::Uuid::parse_str(&attempt.id).map_or(0, |id| u64::from(id.as_bytes()[0]) % 100);
        class.retry_at = now
            .checked_add(Duration::from_millis(delay + jitter))
            .ok_or(AdmissionError::ClockUncertain)?;
        Ok(())
    }
    pub fn snapshot(&self) -> AdmissionResult<AdmissionSnapshot> {
        let (state, now) = self.locked()?;
        Ok(AdmissionSnapshot {
            known_tenants: state.tenants.len(),
            active_leases: state
                .tenants
                .values()
                .flat_map(|tenant| &tenant.classes)
                .filter(|class| {
                    class
                        .lease
                        .as_ref()
                        .is_some_and(|lease| lease.is_local_static || now < lease.deadline)
                })
                .count(),
            active_requests: state
                .tenants
                .values()
                .flat_map(|tenant| tenant.active)
                .map(u64::from)
                .sum(),
            refreshes: state.refreshes,
        })
    }

    pub fn wfq_snapshot(&self) -> AdmissionResult<WfqSnapshot> {
        let (state, _) = self.locked()?;
        let total_foreground_active: u32 = state
            .tenants
            .values()
            .map(|t| t.active[..4].iter().sum::<u32>())
            .sum();
        Ok(match &state.wfq {
            Some(wfq) => WfqSnapshot {
                wfq_enabled: true,
                total_foreground_active,
                shared_foreground_concurrency: wfq.config.shared_foreground_concurrency,
                borrow_admissions: wfq.borrow_admissions,
                reclaim_admissions: wfq.reclaim_admissions,
            },
            None => WfqSnapshot {
                wfq_enabled: false,
                total_foreground_active,
                shared_foreground_concurrency: 0,
                borrow_admissions: 0,
                reclaim_admissions: 0,
            },
        })
    }

    /// Returns the remaining units in `tenant`'s current lease for `budget`, if installed.
    pub fn remaining_units(
        &self,
        tenant: &str,
        budget: BudgetClass,
    ) -> AdmissionResult<Option<u64>> {
        let (state, _) = self.locked()?;
        let tenant_state = state
            .tenants
            .get(tenant)
            .ok_or(AdmissionError::UnknownTenant)?;
        Ok(tenant_state.classes[budget.index()]
            .lease
            .as_ref()
            .map(|lease| lease.remaining))
    }
}
impl RefreshAttempt {
    pub fn allocation_id(&self) -> &str {
        &self.id
    }
    pub fn tenant(&self) -> &str {
        &self.tenant
    }
    pub fn budget(&self) -> BudgetClass {
        self.budget
    }
    pub fn first_started(&self) -> Duration {
        self.first_started
    }
}
impl Drop for RefreshAttempt {
    fn drop(&mut self) {
        if let Ok(mut state) = self.inner.state.lock()
            && let Some(tenant) = state.tenants.get_mut(&self.tenant)
        {
            let class = &mut tenant.classes[self.budget.index()];
            if class.refreshing == Some(self.sequence) {
                class.refreshing = None;
                state.refreshes = state.refreshes.saturating_sub(1);
            }
        }
    }
}

impl Drop for AdmissionPermit {
    fn drop(&mut self) {
        if let Ok(mut state) = self.inner.state.lock() {
            let now = self.inner.clock.now().max(state.last_now);
            state.last_now = now;
            let _ = self.apply_cancel_debit(&mut state);
            let should_retire = if let Some(tenant) = state.tenants.get_mut(&self.tenant) {
                tenant.active[self.budget.index()] =
                    tenant.active[self.budget.index()].saturating_sub(1);
                if self.budget != BudgetClass::Maintenance {
                    tenant.last_active_at = Some(now);
                }
                if let Some(cred) = &self.credential
                    && let Some(count) = tenant.active_by_credential.get_mut(cred)
                {
                    *count = count.saturating_sub(1);
                    if *count == 0 {
                        tenant.active_by_credential.remove(cred);
                    }
                }
                tenant.pending_retirement
                    && tenant.active.iter().all(|&c| c == 0)
                    && tenant.active_by_credential.is_empty()
            } else {
                false
            };
            if should_retire {
                state.tenants.remove(&self.tenant);
                state.recalculate_local_static_reservations();
            }
        }
    }
}

#[cfg(test)]
mod retry_tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    #[derive(Default)]
    struct Clock(AtomicU64);

    impl AdmissionClock for Clock {
        fn now(&self) -> Duration {
            Duration::from_millis(self.0.load(Ordering::Relaxed))
        }
    }

    #[test]
    fn authority_exhaustion_defers_refresh_without_changing_attempt_identity() {
        let clock = Arc::new(Clock::default());
        let admission = LocalAdmission::new(
            AdmissionConfig {
                cell: "fixture".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec!["tenant".into()],
                tenant_foreground_concurrency: 1,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 1,
                clock_uncertainty: Duration::from_secs(1),
            },
            clock.clone(),
        )
        .unwrap();
        let attempt = admission
            .begin_refresh("tenant", BudgetClass::Query)
            .unwrap();
        let id = attempt.allocation_id().to_owned();
        admission.defer_refresh(&attempt, Some(5_500)).unwrap();
        drop(attempt);

        clock.0.store(5_499, Ordering::Relaxed);
        assert!(matches!(
            admission.begin_refresh("tenant", BudgetClass::Query),
            Err(AdmissionError::RefreshBusy)
        ));
        assert!(matches!(
            admission.admit("tenant", None, BudgetClass::Query, 1),
            Err(AdmissionError::PolicyUnavailable)
        ));

        clock.0.store(5_600, Ordering::Relaxed);
        let next = admission
            .begin_refresh("tenant", BudgetClass::Query)
            .unwrap();
        assert_eq!(next.allocation_id(), id);
    }

    #[test]
    fn per_credential_concurrency_fairness_drop_release_and_maintenance_isolation() {
        use crate::policy::{AllocationLease, EffectivePolicy, Limits, TenantStatus, TierRef};

        let clock = Arc::new(Clock::default());
        let admission = LocalAdmission::new(
            AdmissionConfig {
                cell: "fixture".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec!["tenant".into()],
                tenant_foreground_concurrency: 4,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 8,
                clock_uncertainty: Duration::from_secs(1),
            },
            clock,
        )
        .unwrap();
        assert!(matches!(
            LocalAdmission::new(
                AdmissionConfig {
                    cell: "fixture".into(),
                    process: uuid::Uuid::new_v4().to_string(),
                    tenants: vec!["tenant".into()],
                    tenant_foreground_concurrency: 4,
                    tenant_maintenance_concurrency: 1,
                    refresh_concurrency: 2,
                    clock_uncertainty: Duration::from_secs(1),
                },
                Arc::new(Clock::default()),
            )
            .unwrap()
            .with_per_credential_concurrency(0),
            Err(AdmissionError::InvalidInput)
        ));
        let admission = admission.with_per_credential_concurrency(2).unwrap();

        let install = |class: BudgetClass, concurrency: u32, revoked: Vec<String>| {
            let mut limits = Limits::development();
            limits.max_concurrency = 4;
            let attempt = admission.begin_refresh("tenant", class).unwrap();
            let lease = AllocationLease {
                allocation_id: attempt.allocation_id().into(),
                tenant: "tenant".into(),
                cell: admission.cell().into(),
                process: admission.process().into(),
                budget: class,
                epoch: 1,
                policy_revision: 1,
                issued_at_ms: 60_000,
                expires_at_ms: 90_000,
                window: 1,
                units: 64,
                concurrency,
                policy: EffectivePolicy {
                    tenant: "tenant".into(),
                    revision: 1,
                    tier: TierRef {
                        tenant: None,
                        id: "pro".into(),
                        version: 1,
                    },
                    status: TenantStatus::Active,
                    limits,
                    revoked_access_keys: revoked,
                    effective_by_ms: 30_000,
                },
            };
            admission.install(&attempt, lease).unwrap();
        };
        install(BudgetClass::Query, 4, vec!["REVOKED_KEY".into()]);
        install(BudgetClass::Maintenance, 1, vec!["REVOKED_KEY".into()]);

        // Busy credential hits per-credential cap (2) while quiet credential on the same tenant succeeds.
        let p1 = admission
            .admit("tenant", Some("CRED_BUSY"), BudgetClass::Query, 1)
            .unwrap();
        let p2 = admission
            .admit("tenant", Some("CRED_BUSY"), BudgetClass::Query, 1)
            .unwrap();
        assert_eq!(
            admission
                .admit("tenant", Some("CRED_BUSY"), BudgetClass::Query, 1)
                .err(),
            Some(AdmissionError::CredentialConcurrency)
        );
        let q1 = admission
            .admit("tenant", Some("CRED_QUIET"), BudgetClass::Query, 1)
            .unwrap();
        let q2 = admission
            .admit("tenant", Some("CRED_QUIET"), BudgetClass::Query, 1)
            .unwrap();
        // Whole-tenant foreground concurrency is now 4/4, yet Maintenance remains completely isolated.
        assert_eq!(
            admission
                .admit("tenant", Some("CRED_THIRD"), BudgetClass::Query, 1)
                .err(),
            Some(AdmissionError::TenantConcurrency)
        );
        let _maint = admission
            .admit("tenant", Some("CRED_BUSY"), BudgetClass::Maintenance, 1)
            .unwrap();

        // Revoked key fails closed.
        assert_eq!(
            admission
                .admit("tenant", Some("REVOKED_KEY"), BudgetClass::Maintenance, 1)
                .err(),
            Some(AdmissionError::CredentialRevoked)
        );

        // Dropping permits releases both tenant and per-credential slots immediately.
        drop(p1);
        drop(q1);
        let p3 = admission
            .admit("tenant", Some("CRED_BUSY"), BudgetClass::Query, 1)
            .unwrap();
        drop((p2, p3, q2));
        let snap = admission.snapshot().unwrap();
        assert_eq!(snap.active_requests, 1); // only _maint active
    }

    #[test]
    fn weighted_unmet_demand_triggers_immediate_refresh_and_impossible_weight_fails_fast() {
        use crate::policy::{AllocationLease, EffectivePolicy, Limits, TenantStatus, TierRef};

        let clock = Arc::new(Clock::default());
        let admission = LocalAdmission::new(
            AdmissionConfig {
                cell: "fixture".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec!["tenant".into()],
                tenant_foreground_concurrency: 4,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 8,
                clock_uncertainty: Duration::from_secs(1),
            },
            clock.clone(),
        )
        .unwrap();

        let install_lease =
            |epoch: u64, policy_revision: u64, units: u64, burst: u64, max_grant: u64| {
                let mut limits = Limits::development();
                limits.max_concurrency = 4;
                limits.budgets[BudgetClass::Query.index()].units_per_window = 100;
                limits.budgets[BudgetClass::Query.index()].burst = burst;
                limits.budgets[BudgetClass::Query.index()].max_grant_units = max_grant;
                let attempt = admission
                    .begin_refresh("tenant", BudgetClass::Query)
                    .unwrap();
                let issued_at_ms = 60_000 + clock.now().as_millis() as u64;
                let lease = AllocationLease {
                    allocation_id: attempt.allocation_id().into(),
                    tenant: "tenant".into(),
                    cell: admission.cell().into(),
                    process: admission.process().into(),
                    budget: BudgetClass::Query,
                    epoch,
                    policy_revision,
                    issued_at_ms,
                    expires_at_ms: issued_at_ms + 30_000,
                    window: issued_at_ms / WINDOW_MS,
                    units,
                    concurrency: 4,
                    policy: EffectivePolicy {
                        tenant: "tenant".into(),
                        revision: policy_revision,
                        tier: TierRef {
                            tenant: None,
                            id: "pro".into(),
                            version: 1,
                        },
                        status: TenantStatus::Active,
                        limits,
                        revoked_access_keys: Vec::new(),
                        effective_by_ms: 30_000,
                    },
                };
                admission
                    .install(&attempt, lease)
                    .unwrap_or_else(|e| panic!("install epoch={epoch} failed: {e:?}"));
            };

        // Install fresh 32-unit, 30s TTL lease with burst=32, max_grant=32.
        clock.0.store(1_000, Ordering::Relaxed);
        install_lease(1, 1, 32, 32, 32);

        // Consume 29 units (leaving 3).
        drop(
            admission
                .admit("tenant", None, BudgetClass::Query, 16)
                .unwrap(),
        );
        drop(
            admission
                .admit("tenant", None, BudgetClass::Query, 13)
                .unwrap(),
        );
        assert!(
            admission
                .refresh_plan()
                .unwrap()
                .iter()
                .all(|t| t.budget != BudgetClass::Query),
            "non-zero remaining lease with >5s left must not refresh before unmet demand"
        );

        // Weight 4 fails with BudgetExhausted and marks unmet_demand -> refresh_plan surfaces Query immediately.
        assert_eq!(
            admission.admit("tenant", None, BudgetClass::Query, 4).err(),
            Some(AdmissionError::BudgetExhausted)
        );
        let plan = admission.refresh_plan().unwrap();
        assert!(
            plan.contains(&RefreshTarget {
                tenant: "tenant".into(),
                budget: BudgetClass::Query,
            }),
            "unmet weighted demand must make lease due for immediate refresh: {plan:?}"
        );

        // Installing a new lease clears unmet_demand.
        clock.0.store(2_000, Ordering::Relaxed);
        install_lease(2, 1, 32, 32, 32);
        assert!(
            admission
                .refresh_plan()
                .unwrap()
                .iter()
                .all(|t| t.budget != BudgetClass::Query)
        );

        // Policy with burst=2 or max_grant=2 returns non-retryable WeightExceedsLimit without triggering unmet_demand.
        clock.0.store(60_000, Ordering::Relaxed);
        install_lease(3, 2, 10, 2, 10);
        assert_eq!(
            admission.admit("tenant", None, BudgetClass::Query, 4).err(),
            Some(AdmissionError::WeightExceedsLimit)
        );
        assert!(
            admission
                .refresh_plan()
                .unwrap()
                .iter()
                .all(|t| t.budget != BudgetClass::Query)
        );

        // A temporary small grant (units=2) under a larger policy (burst=32, max_grant=32) must
        // fail as retryable BudgetExhausted and record unmet_demand, NOT WeightExceedsLimit.
        install_lease(4, 3, 2, 32, 32);
        assert_eq!(
            admission.admit("tenant", None, BudgetClass::Query, 4).err(),
            Some(AdmissionError::BudgetExhausted)
        );
        let plan_small_grant = admission.refresh_plan().unwrap();
        assert!(
            plan_small_grant.contains(&RefreshTarget {
                tenant: "tenant".into(),
                budget: BudgetClass::Query,
            }),
            "temporary small grant below requested weight must trigger immediate refresh: {plan_small_grant:?}"
        );

        // Truly impossible policy grant (burst=2, max_grant=2, units=2) fails fast with WeightExceedsLimit.
        install_lease(5, 4, 2, 2, 2);
        assert_eq!(
            admission.admit("tenant", None, BudgetClass::Query, 4).err(),
            Some(AdmissionError::WeightExceedsLimit)
        );
        assert!(
            admission
                .refresh_plan()
                .unwrap()
                .iter()
                .all(|t| t.budget != BudgetClass::Query)
        );
    }

    #[test]
    fn wfq_borrowing_and_quiet_tenant_reclaim_never_starves_quiet_tenant() {
        use crate::policy::{AllocationLease, EffectivePolicy, Limits, TenantStatus, TierRef};

        let clock = Arc::new(Clock::default());
        let admission = LocalAdmission::new(
            AdmissionConfig {
                cell: "fixture".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec!["tenant-busy".into(), "tenant-quiet".into()],
                tenant_foreground_concurrency: 6,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 8,
                clock_uncertainty: Duration::from_secs(1),
            },
            clock.clone(),
        )
        .unwrap()
        .with_wfq(WfqConfig {
            shared_foreground_concurrency: 4,
            default_reserved_concurrency: 2,
            reclaim_hold: Duration::from_millis(50),
            shared_excess_units_per_window: 0,
            shared_excess_burst: 0,
        })
        .unwrap();

        let install = |tenant: &str| {
            let mut limits = Limits::development();
            limits.max_concurrency = 6;
            let attempt = admission.begin_refresh(tenant, BudgetClass::Query).unwrap();
            let lease = AllocationLease {
                allocation_id: attempt.allocation_id().into(),
                tenant: tenant.into(),
                cell: admission.cell().into(),
                process: admission.process().into(),
                budget: BudgetClass::Query,
                epoch: 1,
                policy_revision: 1,
                issued_at_ms: 60_000,
                expires_at_ms: 90_000,
                window: 1,
                units: 64,
                concurrency: 6,
                policy: EffectivePolicy {
                    tenant: tenant.into(),
                    revision: 1,
                    tier: TierRef {
                        tenant: None,
                        id: "pro".into(),
                        version: 1,
                    },
                    status: TenantStatus::Active,
                    limits,
                    revoked_access_keys: Vec::new(),
                    effective_by_ms: 30_000,
                },
            };
            admission.install(&attempt, lease).unwrap();
        };
        install("tenant-busy");
        install("tenant-quiet");

        // While tenant-quiet is idle, tenant-busy borrows up to shared_foreground_concurrency = 4.
        let b1 = admission
            .admit("tenant-busy", None, BudgetClass::Query, 1)
            .unwrap();
        let b2 = admission
            .admit("tenant-busy", None, BudgetClass::Query, 1)
            .unwrap();
        let b3 = admission
            .admit("tenant-busy", None, BudgetClass::Query, 1)
            .unwrap();
        let b4 = admission
            .admit("tenant-busy", None, BudgetClass::Query, 1)
            .unwrap();
        assert!(!b1.used_borrowed_slot());
        assert!(!b2.used_borrowed_slot());
        assert!(b3.used_borrowed_slot());
        assert!(b4.used_borrowed_slot());
        assert_eq!(
            admission
                .admit("tenant-busy", None, BudgetClass::Query, 1)
                .err(),
            Some(AdmissionError::TenantConcurrency)
        );

        // While tenant-busy holds all 4 slots (shared_foreground_concurrency = 4),
        // tenant-quiet arriving below its reserved share (2) MUST respect the hard aggregate
        // ceiling (never exceeding 4 active), record a reclaim request, and block busy re-borrow
        // so freed slots go exclusively to tenant-quiet.
        clock.0.store(10, Ordering::Relaxed);
        assert_eq!(
            admission
                .admit("tenant-quiet", None, BudgetClass::Query, 1)
                .err(),
            Some(AdmissionError::TenantConcurrency)
        );
        assert_eq!(admission.wfq_snapshot().unwrap().total_foreground_active, 4);

        // Free 1 borrowed slot: busy is blocked from re-borrowing due to quiet's active reclaim request.
        drop(b4);
        assert_eq!(admission.wfq_snapshot().unwrap().total_foreground_active, 3);
        assert_eq!(
            admission
                .admit("tenant-busy", None, BudgetClass::Query, 1)
                .err(),
            Some(AdmissionError::TenantConcurrency)
        );

        // The freed slot goes exclusively to tenant-quiet with used_reclaimed_slot = true.
        let q1 = admission
            .admit("tenant-quiet", None, BudgetClass::Query, 1)
            .unwrap();
        assert!(q1.used_reclaimed_slot());
        assert_eq!(admission.wfq_snapshot().unwrap().total_foreground_active, 4);

        // Free the second borrowed slot: busy stays capped at 2 reserved slots, quiet claims its 2nd reserved slot.
        drop(b3);
        assert_eq!(
            admission
                .admit("tenant-busy", None, BudgetClass::Query, 1)
                .err(),
            Some(AdmissionError::TenantConcurrency)
        );
        let q2 = admission
            .admit("tenant-quiet", None, BudgetClass::Query, 1)
            .unwrap();
        assert!(!q2.used_reclaimed_slot());
        assert_eq!(admission.wfq_snapshot().unwrap().total_foreground_active, 4);

        // Beyond its reserved share (2), quiet tenant cannot borrow while busy holds its 2 reserved slots.
        assert_eq!(
            admission
                .admit("tenant-quiet", None, BudgetClass::Query, 1)
                .err(),
            Some(AdmissionError::TenantConcurrency)
        );

        // Drop quiet's permits; within reclaim_hold (50ms), busy still cannot re-borrow quiet's reservation.
        drop((q1, q2));
        clock.0.store(30, Ordering::Relaxed);
        assert_eq!(
            admission
                .admit("tenant-busy", None, BudgetClass::Query, 1)
                .err(),
            Some(AdmissionError::TenantConcurrency)
        );

        // Once quiet remains idle past reclaim_hold, busy can borrow idle capacity again.
        clock.0.store(70, Ordering::Relaxed);
        let b3_again = admission
            .admit("tenant-busy", None, BudgetClass::Query, 1)
            .unwrap();
        assert!(b3_again.used_borrowed_slot());

        let wfq_snap = admission.wfq_snapshot().unwrap();
        assert!(wfq_snap.wfq_enabled);
        assert_eq!(wfq_snap.borrow_admissions, 3);
        assert_eq!(wfq_snap.reclaim_admissions, 1);
        drop((b1, b2, b3_again));
        assert_eq!(admission.wfq_snapshot().unwrap().total_foreground_active, 0);
    }

    #[test]
    fn wfq_shared_excess_rate_borrowing_protects_quiet_tenant_bucket() {
        use crate::policy::{AllocationLease, EffectivePolicy, Limits, TenantStatus, TierRef};

        let clock = Arc::new(Clock::default());
        let admission = LocalAdmission::new(
            AdmissionConfig {
                cell: "fixture".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec!["tenant-busy".into(), "tenant-quiet".into()],
                tenant_foreground_concurrency: 4,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 8,
                clock_uncertainty: Duration::from_secs(1),
            },
            clock.clone(),
        )
        .unwrap()
        .with_wfq(WfqConfig {
            shared_foreground_concurrency: 4,
            default_reserved_concurrency: 2,
            reclaim_hold: Duration::from_millis(50),
            shared_excess_units_per_window: 600,
            shared_excess_burst: 6,
        })
        .unwrap();

        let install = |tenant: &str, burst: u64| {
            let mut limits = Limits::development();
            limits.max_concurrency = 4;
            limits.budgets[BudgetClass::Query.index()].units_per_window = 120;
            limits.budgets[BudgetClass::Query.index()].burst = burst;
            limits.budgets[BudgetClass::Query.index()].max_grant_units = 64;
            let attempt = admission.begin_refresh(tenant, BudgetClass::Query).unwrap();
            let lease = AllocationLease {
                allocation_id: attempt.allocation_id().into(),
                tenant: tenant.into(),
                cell: admission.cell().into(),
                process: admission.process().into(),
                budget: BudgetClass::Query,
                epoch: 1,
                policy_revision: 1,
                issued_at_ms: 60_000,
                expires_at_ms: 90_000,
                window: 1,
                units: 64,
                concurrency: 4,
                policy: EffectivePolicy {
                    tenant: tenant.into(),
                    revision: 1,
                    tier: TierRef {
                        tenant: None,
                        id: "pro".into(),
                        version: 1,
                    },
                    status: TenantStatus::Active,
                    limits,
                    revoked_access_keys: Vec::new(),
                    effective_by_ms: 30_000,
                },
            };
            admission.install(&attempt, lease).unwrap();
        };
        install("tenant-busy", 4);
        install("tenant-quiet", 4);

        // tenant-busy exhausts its own burst (4) + borrows shared excess (6) = 10 units total.
        for _ in 0..10 {
            drop(
                admission
                    .admit_estimated("tenant-busy", None, BudgetClass::Query, 1)
                    .unwrap(),
            );
        }
        assert!(matches!(
            admission.admit_estimated("tenant-busy", None, BudgetClass::Query, 1),
            Err(AdmissionError::RateLimited { .. })
        ));

        // tenant-quiet's own reserved burst (4) is completely intact and un-drained.
        for _ in 0..4 {
            drop(
                admission
                    .admit_estimated("tenant-quiet", None, BudgetClass::Query, 1)
                    .unwrap(),
            );
        }
    }

    #[test]
    fn two_phase_estimated_actual_reconciliation_refund_overrun_and_drop() {
        use crate::policy::{AllocationLease, EffectivePolicy, Limits, TenantStatus, TierRef};

        let clock = Arc::new(Clock::default());
        let admission = LocalAdmission::new(
            AdmissionConfig {
                cell: "fixture".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec!["tenant".into()],
                tenant_foreground_concurrency: 4,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 4,
                clock_uncertainty: Duration::from_secs(1),
            },
            clock,
        )
        .unwrap();

        let mut limits = Limits::development();
        limits.max_concurrency = 4;
        limits.budgets[BudgetClass::Query.index()].units_per_window = 100;
        limits.budgets[BudgetClass::Query.index()].burst = 20;
        limits.budgets[BudgetClass::Query.index()].max_grant_units = 20;
        let attempt = admission
            .begin_refresh("tenant", BudgetClass::Query)
            .unwrap();
        admission
            .install(
                &attempt,
                AllocationLease {
                    allocation_id: attempt.allocation_id().into(),
                    tenant: "tenant".into(),
                    cell: admission.cell().into(),
                    process: admission.process().into(),
                    budget: BudgetClass::Query,
                    epoch: 1,
                    policy_revision: 1,
                    issued_at_ms: 60_000,
                    expires_at_ms: 90_000,
                    window: 1,
                    units: 20,
                    concurrency: 4,
                    policy: EffectivePolicy {
                        tenant: "tenant".into(),
                        revision: 1,
                        tier: TierRef {
                            tenant: None,
                            id: "pro".into(),
                            version: 1,
                        },
                        status: TenantStatus::Active,
                        limits,
                        revoked_access_keys: Vec::new(),
                        effective_by_ms: 30_000,
                    },
                },
            )
            .unwrap();

        // 1. Over-estimated request with actual=0 refunds estimated-1 (charges minimum 1 unit).
        let p1 = admission
            .admit_estimated("tenant", None, BudgetClass::Query, 8)
            .unwrap();
        assert_eq!(
            admission
                .remaining_units("tenant", BudgetClass::Query)
                .unwrap(),
            Some(12)
        );
        let summary1 = p1.reconcile_actual(0);
        assert_eq!(summary1.effective_actual_units, 1);
        assert_eq!(summary1.refunded_units, 7);
        assert_eq!(summary1.overrun_debited_units, 0);
        assert!(!summary1.already_reconciled);
        // Second reconcile is idempotent.
        assert!(p1.reconcile_actual(0).already_reconciled);
        drop(p1);
        assert_eq!(
            admission
                .remaining_units("tenant", BudgetClass::Query)
                .unwrap(),
            Some(19)
        );

        // 2. Under-estimated request with extra hedged unit debits bounded overrun without failing.
        let p2 = admission
            .admit_estimated("tenant", None, BudgetClass::Query, 4)
            .unwrap();
        p2.charge_extra_units(1);
        let summary2 = p2.reconcile_actual(6);
        // effective_actual = 6 + 1 = 7; overrun = 7 - 4 = 3
        assert_eq!(summary2.effective_actual_units, 7);
        assert_eq!(summary2.overrun_debited_units, 3);
        drop(p2);
        assert_eq!(
            admission
                .remaining_units("tenant", BudgetClass::Query)
                .unwrap(),
            Some(12)
        );

        // 3. Dropped without reconcile keeps initial estimate and releases concurrency slots.
        let p3 = admission
            .admit_estimated("tenant", None, BudgetClass::Query, 5)
            .unwrap();
        drop(p3);
        assert_eq!(
            admission
                .remaining_units("tenant", BudgetClass::Query)
                .unwrap(),
            Some(7)
        );
        assert_eq!(admission.snapshot().unwrap().active_requests, 0);
    }

    #[test]
    fn wfq_reservation_sum_validation_and_weighted_excess_arbitration() {
        use crate::policy::{AllocationLease, EffectivePolicy, Limits, TenantStatus, TierRef};

        // Sum of reservations exceeding shared_foreground_concurrency must fail in both orders.
        let clock = Arc::new(Clock::default());
        let bad_wfq = LocalAdmission::new(
            AdmissionConfig {
                cell: "fixture".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec!["t1".into(), "t2".into()],
                tenant_foreground_concurrency: 8,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 4,
                clock_uncertainty: Duration::from_secs(1),
            },
            clock.clone(),
        )
        .unwrap()
        .with_tenant_share("t1", 3, 1)
        .unwrap()
        .with_tenant_share("t2", 3, 4)
        .unwrap()
        .with_wfq(WfqConfig {
            shared_foreground_concurrency: 5,
            default_reserved_concurrency: 1,
            reclaim_hold: Duration::from_millis(50),
            shared_excess_units_per_window: 0,
            shared_excess_burst: 0,
        });
        assert!(matches!(bad_wfq, Err(AdmissionError::InvalidInput)));

        let bad_share = LocalAdmission::new(
            AdmissionConfig {
                cell: "fixture".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec!["t1".into(), "t2".into()],
                tenant_foreground_concurrency: 8,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 4,
                clock_uncertainty: Duration::from_secs(1),
            },
            clock.clone(),
        )
        .unwrap()
        .with_wfq(WfqConfig {
            shared_foreground_concurrency: 5,
            default_reserved_concurrency: 1,
            reclaim_hold: Duration::from_millis(50),
            shared_excess_units_per_window: 0,
            shared_excess_burst: 0,
        })
        .unwrap()
        .with_tenant_share("t1", 5, 4);
        assert!(matches!(bad_share, Err(AdmissionError::InvalidInput)));

        // (a) Weighted excess concurrency: shared=7, reserved=1 each (excess_pool=5), weight 1 vs 4.
        let admission = LocalAdmission::new(
            AdmissionConfig {
                cell: "fixture".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec!["t-low".into(), "t-high".into()],
                tenant_foreground_concurrency: 8,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 8,
                clock_uncertainty: Duration::from_secs(1),
            },
            clock.clone(),
        )
        .unwrap()
        .with_wfq(WfqConfig {
            shared_foreground_concurrency: 7,
            default_reserved_concurrency: 1,
            reclaim_hold: Duration::from_millis(50),
            shared_excess_units_per_window: 0,
            shared_excess_burst: 0,
        })
        .unwrap()
        .with_tenant_share("t-low", 1, 1)
        .unwrap()
        .with_tenant_share("t-high", 1, 4)
        .unwrap();

        let install = |adm: &LocalAdmission, tenant: &str, burst: u64, rate: u64| {
            let mut limits = Limits::development();
            limits.max_concurrency = 8;
            let grant = rate.min(512);
            limits.budgets[BudgetClass::Query.index()].units_per_window = rate;
            limits.budgets[BudgetClass::Query.index()].max_grant_units = grant;
            limits.budgets[BudgetClass::Query.index()].burst = burst.min(grant);
            let attempt = adm.begin_refresh(tenant, BudgetClass::Query).unwrap();
            let lease = AllocationLease {
                allocation_id: attempt.allocation_id().into(),
                tenant: tenant.into(),
                cell: adm.cell().into(),
                process: adm.process().into(),
                budget: BudgetClass::Query,
                epoch: 1,
                policy_revision: 1,
                issued_at_ms: 60_000,
                expires_at_ms: 90_000,
                window: 1,
                units: grant,
                concurrency: 8,
                policy: EffectivePolicy {
                    tenant: tenant.into(),
                    revision: 1,
                    tier: TierRef {
                        tenant: None,
                        id: "pro".into(),
                        version: 1,
                    },
                    status: TenantStatus::Active,
                    limits,
                    revoked_access_keys: Vec::new(),
                    effective_by_ms: 30_000,
                },
            };
            adm.install(&attempt, lease).unwrap();
        };
        install(&admission, "t-low", 64, 60_000);
        install(&admission, "t-high", 64, 60_000);

        // Both hold their 1 reserved slot and start contending for excess concurrency.
        let low_r = admission
            .admit("t-low", None, BudgetClass::Query, 1)
            .unwrap();
        let high_r = admission
            .admit("t-high", None, BudgetClass::Query, 1)
            .unwrap();
        let low_b1 = admission
            .admit("t-low", None, BudgetClass::Query, 1)
            .unwrap();
        assert!(low_b1.used_borrowed_slot());
        let high_b1 = admission
            .admit("t-high", None, BudgetClass::Query, 1)
            .unwrap();
        assert!(high_b1.used_borrowed_slot());

        // Now both are active excess slot borrowers: t-low is capped at 1 borrowed slot (5*1/5 = 1),
        // while t-high can borrow 4 slots (5*4/5 = 4).
        assert_eq!(
            admission.admit("t-low", None, BudgetClass::Query, 1).err(),
            Some(AdmissionError::TenantConcurrency)
        );
        let high_b2 = admission
            .admit("t-high", None, BudgetClass::Query, 1)
            .unwrap();
        let high_b3 = admission
            .admit("t-high", None, BudgetClass::Query, 1)
            .unwrap();
        let high_b4 = admission
            .admit("t-high", None, BudgetClass::Query, 1)
            .unwrap();
        assert!(high_b2.used_borrowed_slot());
        assert!(high_b3.used_borrowed_slot());
        assert!(high_b4.used_borrowed_slot());
        assert_eq!(admission.wfq_snapshot().unwrap().total_foreground_active, 7);
        assert_eq!(
            admission.admit("t-high", None, BudgetClass::Query, 1).err(),
            Some(AdmissionError::TenantConcurrency)
        );
        drop((low_r, high_r, low_b1, high_b1, high_b2, high_b3, high_b4));

        // (b) Weighted excess rate borrowing: weight 4 receives ~4x excess rate throughput vs weight 1.
        let rate_clock = Arc::new(Clock::default());
        let rate_adm = LocalAdmission::new(
            AdmissionConfig {
                cell: "fixture".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec!["t-low".into(), "t-high".into()],
                tenant_foreground_concurrency: 4,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 8,
                clock_uncertainty: Duration::from_secs(1),
            },
            rate_clock.clone(),
        )
        .unwrap()
        .with_wfq(WfqConfig {
            shared_foreground_concurrency: 4,
            default_reserved_concurrency: 1,
            reclaim_hold: Duration::from_millis(50),
            shared_excess_units_per_window: 60_000,
            shared_excess_burst: 1,
        })
        .unwrap()
        .with_tenant_share("t-low", 1, 1)
        .unwrap()
        .with_tenant_share("t-high", 1, 4)
        .unwrap();
        install(&rate_adm, "t-low", 1, 60);
        install(&rate_adm, "t-high", 1, 60);

        // Drain each tenant's own 1-unit burst so all subsequent requests contend for shared excess.
        drop(
            rate_adm
                .admit("t-low", None, BudgetClass::Query, 1)
                .unwrap(),
        );
        drop(
            rate_adm
                .admit("t-high", None, BudgetClass::Query, 1)
                .unwrap(),
        );

        let mut low_excess = 0u64;
        let mut high_excess = 0u64;
        for step in 0..50u64 {
            rate_clock.0.store(step * 10, Ordering::Relaxed);
            if let Ok(p) = rate_adm.admit("t-low", None, BudgetClass::Query, 1) {
                low_excess += 1;
                drop(p);
            }
            if let Ok(p) = rate_adm.admit("t-high", None, BudgetClass::Query, 1) {
                high_excess += 1;
                drop(p);
            }
        }
        assert!(
            low_excess >= 6 && high_excess >= low_excess * 3,
            "expected ~4x excess rate throughput for weight=4 vs weight=1, got high={high_excess}, low={low_excess}"
        );
    }

    #[test]
    fn reconcile_policy_fence_renewal_carryover_and_bounded_overrun_debt() {
        use crate::policy::{AllocationLease, EffectivePolicy, Limits, TenantStatus, TierRef};

        let clock = Arc::new(Clock::default());
        let admission = LocalAdmission::new(
            AdmissionConfig {
                cell: "fixture".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec!["tenant".into()],
                tenant_foreground_concurrency: 4,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 4,
                clock_uncertainty: Duration::from_secs(1),
            },
            clock.clone(),
        )
        .unwrap();

        let install_lease =
            |epoch: u64, policy_revision: u64, units: u64, burst: u64, max_grant: u64| {
                let mut limits = Limits::development();
                limits.max_concurrency = 4;
                limits.budgets[BudgetClass::Query.index()].units_per_window = 60_000;
                limits.budgets[BudgetClass::Query.index()].burst = burst;
                limits.budgets[BudgetClass::Query.index()].max_grant_units = max_grant;
                let attempt = admission
                    .begin_refresh("tenant", BudgetClass::Query)
                    .unwrap();
                let issued_at_ms = 60_000 + clock.now().as_millis() as u64;
                let lease = AllocationLease {
                    allocation_id: attempt.allocation_id().into(),
                    tenant: "tenant".into(),
                    cell: admission.cell().into(),
                    process: admission.process().into(),
                    budget: BudgetClass::Query,
                    epoch,
                    policy_revision,
                    issued_at_ms,
                    expires_at_ms: issued_at_ms + 30_000,
                    window: issued_at_ms / WINDOW_MS,
                    units,
                    concurrency: 4,
                    policy: EffectivePolicy {
                        tenant: "tenant".into(),
                        revision: policy_revision,
                        tier: TierRef {
                            tenant: None,
                            id: "pro".into(),
                            version: 1,
                        },
                        status: TenantStatus::Active,
                        limits,
                        revoked_access_keys: Vec::new(),
                        effective_by_ms: 30_000,
                    },
                };
                admission.install(&attempt, lease).unwrap();
            };

        // 1. Same policy renewal: late completion carries shaping-bucket/debt only without mutating new lease's remaining.
        install_lease(1, 1, 20, 10, 20);
        let p_old = admission
            .admit_estimated("tenant", None, BudgetClass::Query, 6)
            .unwrap();
        // Bucket was 10, now 4; remaining was 20, now 14.
        install_lease(2, 1, 20, 10, 20);
        assert_eq!(
            admission
                .remaining_units("tenant", BudgetClass::Query)
                .unwrap(),
            Some(20)
        );
        // Late refund on old epoch (actual=2 -> refund=4): must NOT mutate epoch 2's remaining (20),
        // but carries shaping bucket adjustment (4 -> 8).
        let s_old = p_old.reconcile_actual(2);
        assert!(!s_old.skipped_stale_policy);
        assert_eq!(s_old.refunded_units, 4);
        assert_eq!(
            admission
                .remaining_units("tenant", BudgetClass::Query)
                .unwrap(),
            Some(20)
        );
        drop(p_old);

        // 2. Overrun debt carryover + overflow beyond debt_cap reported as uncompensated_units.
        // Consume 8 units from bucket (leaving bucket=0, remaining=12), then overrun by 15 (> debt_cap=10).
        let p_big = admission
            .admit_estimated("tenant", None, BudgetClass::Query, 8)
            .unwrap();
        let s_over = p_big.reconcile_actual(23);
        // raw_overrun = 15, bucket had 0 -> overrun_debited_units=0, debt_units=10, uncompensated=5.
        assert_eq!(s_over.overrun_debited_units, 0);
        assert_eq!(s_over.uncompensated_units, 5);
        assert!(!s_over.skipped_stale_policy);
        drop(p_big);

        // Attempting new work before settling debt_units (10) fails with BudgetExhausted (remaining=0)
        // or RateLimited once renewed while debt remains.
        clock.0.store(2, Ordering::Relaxed);
        assert!(matches!(
            admission.admit_estimated("tenant", None, BudgetClass::Query, 1),
            Err(AdmissionError::BudgetExhausted)
        ));
        // Same-policy renewal settles partial debt from refilled bucket and carries remaining debt.
        clock.0.store(5, Ordering::Relaxed);
        install_lease(3, 1, 20, 10, 20);
        // Total elapsed = 5ms => 5 units refilled -> settles 5 of 10 debt, leaving 5 debt and 0 bucket.
        assert!(matches!(
            admission.admit_estimated("tenant", None, BudgetClass::Query, 1),
            Err(AdmissionError::RateLimited { .. })
        ));
        // Advance 6ms (6 units refilled) -> settles remaining 5 debt and leaves 1 unit for new request.
        clock.0.store(11, Ordering::Relaxed);
        let p_after_debt = admission
            .admit_estimated("tenant", None, BudgetClass::Query, 1)
            .unwrap();
        drop(p_after_debt);

        // 3. Policy replacement skip + cancellation across policy replacement clears debt and skips stale mutations.
        // Advance 4ms (4 units refilled) for p_stale_reconcile, then 1ms for p_stale_cancel.
        clock.0.store(15, Ordering::Relaxed);
        let p_stale_reconcile = admission
            .admit_estimated("tenant", None, BudgetClass::Query, 4)
            .unwrap();
        clock.0.store(16, Ordering::Relaxed);
        let p_stale_cancel = admission
            .admit_estimated("tenant", None, BudgetClass::Query, 1)
            .unwrap();
        p_stale_cancel.charge_extra_units(5);

        // Replace policy (revision 1 -> revision 2).
        clock.0.store(60_000, Ordering::Relaxed);
        install_lease(4, 2, 30, 15, 30);
        assert_eq!(
            admission
                .remaining_units("tenant", BudgetClass::Query)
                .unwrap(),
            Some(30)
        );
        // Reconciling old-policy permit skips all remaining/bucket/debt mutations.
        let stale_summary = p_stale_reconcile.reconcile_actual(1);
        assert!(stale_summary.skipped_stale_policy);
        assert_eq!(stale_summary.refunded_units, 0);
        assert_eq!(stale_summary.overrun_debited_units, 0);
        assert_eq!(stale_summary.uncompensated_units, 0);
        // Dropping cancelled old-policy permit with extra_units skips all mutations on rev 2.
        drop(p_stale_reconcile);
        drop(p_stale_cancel);
        assert_eq!(
            admission
                .remaining_units("tenant", BudgetClass::Query)
                .unwrap(),
            Some(30)
        );
    }

    #[test]
    fn wfq_single_excess_slot_contender_arriving_at_saturation_shares_by_weight() {
        use crate::policy::{AllocationLease, EffectivePolicy, Limits, TenantStatus, TierRef};

        let clock = Arc::new(Clock::default());
        // Single shared excess slot (shared=3, reserved=1 each) with unequal weights (1 vs 4).
        let admission = LocalAdmission::new(
            AdmissionConfig {
                cell: "fixture".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec!["t-low".into(), "t-high".into()],
                tenant_foreground_concurrency: 4,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 8,
                clock_uncertainty: Duration::from_secs(1),
            },
            clock.clone(),
        )
        .unwrap()
        .with_wfq(WfqConfig {
            shared_foreground_concurrency: 3,
            default_reserved_concurrency: 1,
            reclaim_hold: Duration::from_millis(50),
            shared_excess_units_per_window: 0,
            shared_excess_burst: 0,
        })
        .unwrap()
        .with_tenant_share("t-low", 1, 1)
        .unwrap()
        .with_tenant_share("t-high", 1, 4)
        .unwrap();

        let install = |adm: &LocalAdmission, tenant: &str| {
            let mut limits = Limits::development();
            limits.max_concurrency = 4;
            limits.budgets[BudgetClass::Query.index()].units_per_window = 60_000;
            limits.budgets[BudgetClass::Query.index()].max_grant_units = 512;
            limits.budgets[BudgetClass::Query.index()].burst = 512;
            let attempt = adm.begin_refresh(tenant, BudgetClass::Query).unwrap();
            let lease = AllocationLease {
                allocation_id: attempt.allocation_id().into(),
                tenant: tenant.into(),
                cell: adm.cell().into(),
                process: adm.process().into(),
                budget: BudgetClass::Query,
                epoch: 1,
                policy_revision: 1,
                issued_at_ms: 60_000,
                expires_at_ms: 90_000,
                window: 1,
                units: 512,
                concurrency: 4,
                policy: EffectivePolicy {
                    tenant: tenant.into(),
                    revision: 1,
                    tier: TierRef {
                        tenant: None,
                        id: "pro".into(),
                        version: 1,
                    },
                    status: TenantStatus::Active,
                    limits,
                    revoked_access_keys: Vec::new(),
                    effective_by_ms: 30_000,
                },
            };
            adm.install(&attempt, lease).unwrap();
        };
        install(&admission, "t-low");
        install(&admission, "t-high");

        let low_res = admission
            .admit("t-low", None, BudgetClass::Query, 1)
            .unwrap();
        let high_res = admission
            .admit("t-high", None, BudgetClass::Query, 1)
            .unwrap();

        // t-low acquires the sole excess slot first; t-high arrives while the slot is occupied.
        let low_first = admission
            .admit("t-low", None, BudgetClass::Query, 1)
            .unwrap();
        assert!(low_first.used_borrowed_slot());
        assert_eq!(
            admission.admit("t-high", None, BudgetClass::Query, 1).err(),
            Some(AdmissionError::TenantConcurrency)
        );
        drop(low_first);

        // Over sustained rounds where t-low always tries to reacquire first, t-high must not
        // starve and must receive ~4x the excess admissions of t-low.
        let mut low_excess = 1u64;
        let mut high_excess = 0u64;
        for step in 1..=24u64 {
            clock.0.store(step * 2, Ordering::Relaxed);
            if let Ok(p) = admission.admit("t-low", None, BudgetClass::Query, 1) {
                assert!(p.used_borrowed_slot());
                low_excess += 1;
                // Contender arrives while slot is occupied.
                assert_eq!(
                    admission.admit("t-high", None, BudgetClass::Query, 1).err(),
                    Some(AdmissionError::TenantConcurrency)
                );
                assert!(admission.wfq_snapshot().unwrap().total_foreground_active <= 3);
                drop(p);
                continue;
            }
            if let Ok(p) = admission.admit("t-high", None, BudgetClass::Query, 1) {
                assert!(p.used_borrowed_slot());
                high_excess += 1;
                assert_eq!(
                    admission.admit("t-low", None, BudgetClass::Query, 1).err(),
                    Some(AdmissionError::TenantConcurrency)
                );
                assert!(admission.wfq_snapshot().unwrap().total_foreground_active <= 3);
                drop(p);
            }
        }
        assert!(
            low_excess >= 4 && high_excess >= low_excess * 3,
            "expected ~4x excess slot share without starvation, got high={high_excess}, low={low_excess}"
        );
        drop((low_res, high_res));

        // Subcase with reserved=0: saturation registration must NOT inflate protected_for_others
        // for an idle contender (active == 0 && !reclaim), allowing excess sharing to proceed.
        let z_clock = Arc::new(Clock::default());
        let z_adm = LocalAdmission::new(
            AdmissionConfig {
                cell: "fixture".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec!["z-low".into(), "z-high".into()],
                tenant_foreground_concurrency: 2,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 4,
                clock_uncertainty: Duration::from_secs(1),
            },
            z_clock.clone(),
        )
        .unwrap()
        .with_wfq(WfqConfig {
            shared_foreground_concurrency: 1,
            default_reserved_concurrency: 0,
            reclaim_hold: Duration::from_millis(50),
            shared_excess_units_per_window: 0,
            shared_excess_burst: 0,
        })
        .unwrap()
        .with_tenant_share("z-low", 0, 1)
        .unwrap()
        .with_tenant_share("z-high", 0, 4)
        .unwrap();
        install(&z_adm, "z-low");
        install(&z_adm, "z-high");

        let z_hold = z_adm.admit("z-low", None, BudgetClass::Query, 1).unwrap();
        assert_eq!(
            z_adm.admit("z-high", None, BudgetClass::Query, 1).err(),
            Some(AdmissionError::TenantConcurrency)
        );
        drop(z_hold);

        let mut z_low_wins = 1u64;
        let mut z_high_wins = 0u64;
        for step in 1..=20u64 {
            z_clock.0.store(step * 2, Ordering::Relaxed);
            if let Ok(p) = z_adm.admit("z-low", None, BudgetClass::Query, 1) {
                z_low_wins += 1;
                drop(p);
            } else if let Ok(p) = z_adm.admit("z-high", None, BudgetClass::Query, 1) {
                z_high_wins += 1;
                drop(p);
            }
        }
        assert!(
            z_low_wins >= 4 && z_high_wins >= z_low_wins * 3,
            "expected ~4x excess share with reserved=0, got high={z_high_wins}, low={z_low_wins}"
        );
    }

    #[test]
    fn cross_budget_policy_replacement_fences_reconcile_cancel_and_debt() {
        use crate::policy::{AllocationLease, EffectivePolicy, Limits, TenantStatus, TierRef};

        let clock = Arc::new(Clock::default());
        let admission = LocalAdmission::new(
            AdmissionConfig {
                cell: "fixture".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec!["tenant".into()],
                tenant_foreground_concurrency: 4,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 4,
                clock_uncertainty: Duration::from_secs(1),
            },
            clock.clone(),
        )
        .unwrap();

        let install_class = |budget: BudgetClass, epoch: u64, policy_revision: u64| {
            let mut limits = Limits::development();
            limits.max_concurrency = 4;
            for b in &mut limits.budgets {
                b.units_per_window = 60;
                b.burst = 5;
                b.max_grant_units = 10;
            }
            let attempt = admission.begin_refresh("tenant", budget).unwrap();
            let issued_at_ms = 60_000 + clock.now().as_millis() as u64;
            let lease = AllocationLease {
                allocation_id: attempt.allocation_id().into(),
                tenant: "tenant".into(),
                cell: admission.cell().into(),
                process: admission.process().into(),
                budget,
                epoch,
                policy_revision,
                issued_at_ms,
                expires_at_ms: issued_at_ms + 30_000,
                window: issued_at_ms / WINDOW_MS,
                units: 10,
                concurrency: 4,
                policy: EffectivePolicy {
                    tenant: "tenant".into(),
                    revision: policy_revision,
                    tier: TierRef {
                        tenant: None,
                        id: "pro".into(),
                        version: 1,
                    },
                    status: TenantStatus::Active,
                    limits,
                    revoked_access_keys: Vec::new(),
                    effective_by_ms: 30_000,
                },
            };
            admission.install(&attempt, lease).unwrap();
        };

        // Install rev 1 on both Query and Write.
        install_class(BudgetClass::Query, 1, 1);
        install_class(BudgetClass::Write, 1, 1);

        // Drain Query bucket (5) and accrue bounded overrun debt (4) on Query under rev 1.
        let p_reconcile = admission
            .admit_estimated("tenant", None, BudgetClass::Query, 2)
            .unwrap();
        let p_cancel = admission
            .admit_estimated("tenant", None, BudgetClass::Query, 2)
            .unwrap();
        p_cancel.charge_extra_units(4);
        let p_debt = admission
            .admit_estimated("tenant", None, BudgetClass::Query, 1)
            .unwrap();
        let s_debt = p_debt.reconcile_actual(5);
        assert_eq!(s_debt.overrun_debited_units, 0);
        assert_eq!(s_debt.uncompensated_units, 0);
        drop(p_debt);
        assert_eq!(
            admission
                .remaining_units("tenant", BudgetClass::Query)
                .unwrap(),
            Some(1)
        );

        // Replace tenant.policy to rev 2 via Write's refresh while Query's lease stays at rev 1.
        install_class(BudgetClass::Write, 2, 2);

        // Query reconcile_actual must skip stale rev 1 policy (no refund/debit on old rev 1 lease).
        let stale_summary = p_reconcile.reconcile_actual(1);
        assert!(stale_summary.skipped_stale_policy);
        assert_eq!(stale_summary.refunded_units, 0);
        assert_eq!(stale_summary.overrun_debited_units, 0);
        assert_eq!(stale_summary.uncompensated_units, 0);
        drop(p_reconcile);

        // Cancelled Query permit with extra_units must also skip debiting rev 1 lease/debt.
        let mut p_cancel = p_cancel;
        assert_eq!(p_cancel.cancel_unreconciled(), 0);
        drop(p_cancel);
        assert_eq!(
            admission
                .remaining_units("tenant", BudgetClass::Query)
                .unwrap(),
            Some(1)
        );
        assert_eq!(
            admission.admit("tenant", None, BudgetClass::Query, 1).err(),
            Some(AdmissionError::StaleLease)
        );

        // Refresh Query to rev 2 immediately (no clock advance): rev 1 debt & empty bucket must NOT
        // carry over into rev 2, so a full burst=5 request succeeds immediately.
        install_class(BudgetClass::Query, 2, 2);
        let p_rev2 = admission
            .admit_estimated("tenant", None, BudgetClass::Query, 5)
            .unwrap();
        drop(p_rev2);
    }

    #[test]
    fn wfq_idle_returning_contender_rebases_vtime_and_does_not_starve() {
        let clock = Arc::new(Clock::default());
        let admission = LocalAdmission::new(
            AdmissionConfig {
                cell: "fixture".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec!["tenant-a".into(), "tenant-b".into()],
                tenant_foreground_concurrency: 2,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 4,
                clock_uncertainty: Duration::from_secs(1),
            },
            clock.clone(),
        )
        .unwrap()
        .with_wfq(WfqConfig {
            shared_foreground_concurrency: 3,
            default_reserved_concurrency: 1,
            reclaim_hold: Duration::from_millis(50),
            shared_excess_units_per_window: 0,
            shared_excess_burst: 0,
        })
        .unwrap()
        .with_tenant_share("tenant-a", 1, 1)
        .unwrap()
        .with_tenant_share("tenant-b", 1, 1)
        .unwrap();

        let install = |name: &str| {
            let mut limits = crate::policy::Limits::development();
            limits.max_concurrency = 2;
            limits.budgets[BudgetClass::Query.index()].units_per_window = 60_000;
            limits.budgets[BudgetClass::Query.index()].burst = 512;
            limits.budgets[BudgetClass::Query.index()].max_grant_units = 512;
            let attempt = admission.begin_refresh(name, BudgetClass::Query).unwrap();
            admission
                .install(
                    &attempt,
                    crate::policy::AllocationLease {
                        allocation_id: attempt.allocation_id().into(),
                        tenant: name.into(),
                        cell: "fixture".into(),
                        process: admission.process().into(),
                        budget: BudgetClass::Query,
                        epoch: 1,
                        policy_revision: 1,
                        issued_at_ms: 60_000,
                        expires_at_ms: 90_000,
                        window: 1,
                        units: 512,
                        concurrency: 2,
                        policy: crate::policy::EffectivePolicy {
                            tenant: name.into(),
                            revision: 1,
                            tier: crate::policy::TierRef {
                                tenant: None,
                                id: "pro".into(),
                                version: 1,
                            },
                            status: crate::policy::TenantStatus::Active,
                            limits,
                            revoked_access_keys: vec![],
                            effective_by_ms: 30_000,
                        },
                    },
                )
                .unwrap();
        };
        install("tenant-a");
        install("tenant-b");

        // 1. Tenant A borrows alone for many rounds, accumulating large weighted_excess_vtime.
        let hold_a = admission
            .admit("tenant-a", None, BudgetClass::Query, 1)
            .unwrap();
        for _ in 0..40 {
            let excess_a = admission
                .admit("tenant-a", None, BudgetClass::Query, 1)
                .unwrap();
            drop(excess_a);
        }
        drop(hold_a);

        // 2. Advance clock past both reclaim_hold and rate_window (>= 1s) while both idle.
        clock.0.fetch_add(2_000, Ordering::Relaxed);

        // 3. Tenant B starts borrowing from initial 0 virtual time, holding 1 reserved + 1 excess.
        let res_b = admission
            .admit("tenant-b", None, BudgetClass::Query, 1)
            .unwrap();
        let ex_b = admission
            .admit("tenant-b", None, BudgetClass::Query, 1)
            .unwrap();

        // 4. Tenant A returns, takes its reserved slot, and contends under saturation for excess.
        let res_a = admission
            .admit("tenant-a", None, BudgetClass::Query, 1)
            .unwrap();
        assert_eq!(
            admission
                .admit("tenant-a", None, BudgetClass::Query, 1)
                .err(),
            Some(AdmissionError::TenantConcurrency)
        );
        // Once B releases the single excess slot, returning A must be rebased to B's active epoch
        // and win immediately on fair alternation instead of starving against its old history.
        drop(ex_b);
        clock.0.fetch_add(1, Ordering::Relaxed);
        let mut a_excess_wins = 0usize;
        let mut b_excess_wins = 0usize;
        for step in 1..=10u64 {
            clock.0.fetch_add(step, Ordering::Relaxed);
            if let Ok(p) = admission.admit("tenant-a", None, BudgetClass::Query, 1) {
                a_excess_wins += 1;
                drop(p);
            }
            if let Ok(p) = admission.admit("tenant-b", None, BudgetClass::Query, 1) {
                b_excess_wins += 1;
                drop(p);
            }
        }
        drop(res_a);
        drop(res_b);
        assert!(
            a_excess_wins >= 4 && b_excess_wins >= 4,
            "returning idle tenant must rebase and share fairly: a={a_excess_wins}, b={b_excess_wins}"
        );
    }

    #[test]
    fn wfq_rejects_zero_reclaim_hold_at_configuration_boundary() {
        let clock = Arc::new(Clock::default());
        let base = || {
            LocalAdmission::new(
                AdmissionConfig {
                    cell: "fixture".into(),
                    process: uuid::Uuid::new_v4().to_string(),
                    tenants: vec!["tenant-a".into(), "tenant-b".into()],
                    tenant_foreground_concurrency: 2,
                    tenant_maintenance_concurrency: 1,
                    refresh_concurrency: 4,
                    clock_uncertainty: Duration::from_secs(1),
                },
                clock.clone(),
            )
            .unwrap()
        };
        assert_eq!(
            base()
                .with_wfq(WfqConfig {
                    shared_foreground_concurrency: 2,
                    default_reserved_concurrency: 1,
                    reclaim_hold: Duration::ZERO,
                    shared_excess_units_per_window: 0,
                    shared_excess_burst: 0,
                })
                .err(),
            Some(AdmissionError::InvalidInput)
        );
        assert!(
            base()
                .with_wfq(WfqConfig {
                    shared_foreground_concurrency: 2,
                    default_reserved_concurrency: 1,
                    reclaim_hold: Duration::from_nanos(1),
                    shared_excess_units_per_window: 0,
                    shared_excess_burst: 0,
                })
                .is_ok()
        );
    }

    #[test]
    fn wfq_non_divisible_excess_pool_utilizes_full_capacity_with_weighted_vtime() {
        let install_for = |adm: &LocalAdmission, tenant: &str, concurrency: u32| {
            let mut limits = crate::policy::Limits::development();
            limits.max_concurrency = concurrency;
            limits.budgets[BudgetClass::Query.index()].units_per_window = 60_000;
            limits.budgets[BudgetClass::Query.index()].burst = 512;
            limits.budgets[BudgetClass::Query.index()].max_grant_units = 512;
            let attempt = adm.begin_refresh(tenant, BudgetClass::Query).unwrap();
            adm.install(
                &attempt,
                crate::policy::AllocationLease {
                    allocation_id: attempt.allocation_id().into(),
                    tenant: tenant.into(),
                    cell: "fixture".into(),
                    process: adm.process().into(),
                    budget: BudgetClass::Query,
                    epoch: 1,
                    policy_revision: 1,
                    issued_at_ms: 60_000,
                    expires_at_ms: 90_000,
                    window: 1,
                    units: 512,
                    concurrency,
                    policy: crate::policy::EffectivePolicy {
                        tenant: tenant.into(),
                        revision: 1,
                        tier: crate::policy::TierRef {
                            tenant: None,
                            id: "pro".into(),
                            version: 1,
                        },
                        status: crate::policy::TenantStatus::Active,
                        limits,
                        revoked_access_keys: vec![],
                        effective_by_ms: 30_000,
                    },
                },
            )
            .unwrap();
        };

        // Case A: 5 shared slots, 2 equal weight-1 tenants with reserved=1 each => 3 excess slots.
        // Neither remainder slot is stranded (full 5/5 utilization), and remainder contends via vtime.
        let clock_a = Arc::new(Clock::default());
        let adm_a = LocalAdmission::new(
            AdmissionConfig {
                cell: "fixture".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec!["a".into(), "b".into()],
                tenant_foreground_concurrency: 5,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 4,
                clock_uncertainty: Duration::from_secs(1),
            },
            clock_a.clone(),
        )
        .unwrap()
        .with_wfq(WfqConfig {
            shared_foreground_concurrency: 5,
            default_reserved_concurrency: 1,
            reclaim_hold: Duration::from_millis(50),
            shared_excess_units_per_window: 0,
            shared_excess_burst: 0,
        })
        .unwrap()
        .with_tenant_share("a", 1, 1)
        .unwrap()
        .with_tenant_share("b", 1, 1)
        .unwrap();
        install_for(&adm_a, "a", 5);
        install_for(&adm_a, "b", 5);

        let a_res = adm_a.admit("a", None, BudgetClass::Query, 1).unwrap();
        let b_res = adm_a.admit("b", None, BudgetClass::Query, 1).unwrap();
        let a_ex1 = adm_a.admit("a", None, BudgetClass::Query, 1).unwrap();
        let b_ex1 = adm_a.admit("b", None, BudgetClass::Query, 1).unwrap();
        // Both are at floor=1 excess (4/5 active); the 5th slot must be admitted rather than stranded.
        let a_rem = adm_a.admit("a", None, BudgetClass::Query, 1).unwrap();
        assert_eq!(adm_a.wfq_snapshot().unwrap().total_foreground_active, 5);
        drop(a_rem);
        // Across repeated contention rounds for the 5th remainder slot, weighted virtual time
        // shares it fairly between equal-weight tenants with full 5/5 utilization on every round.
        let mut a_rem_wins = 0usize;
        let mut b_rem_wins = 0usize;
        for _ in 0..10 {
            clock_a.0.fetch_add(1, Ordering::Relaxed);
            if let Ok(p) = adm_a.admit("a", None, BudgetClass::Query, 1) {
                a_rem_wins += 1;
                assert_eq!(adm_a.wfq_snapshot().unwrap().total_foreground_active, 5);
                drop(p);
            } else {
                let p = adm_a.admit("b", None, BudgetClass::Query, 1).unwrap();
                b_rem_wins += 1;
                assert_eq!(adm_a.wfq_snapshot().unwrap().total_foreground_active, 5);
                drop(p);
            }
        }
        assert!(
            a_rem_wins >= 4 && b_rem_wins >= 4,
            "expected fair sharing of remainder slot across equal-weight tenants: a={a_rem_wins}, b={b_rem_wins}"
        );
        drop((a_res, b_res, a_ex1, b_ex1));

        // Case B: 7 shared slots, A (reserved=1, weight=1) & B (reserved=1, weight=2) => 5 excess.
        // Floors are 1 and 3, ceilings 2 and 4; full 7/7 utilization must be reachable, and
        // when releasing the 7th slot A & B share the remainder ~1:2 without exceeding ceilings.
        let clock_b = Arc::new(Clock::default());
        let adm_b = LocalAdmission::new(
            AdmissionConfig {
                cell: "fixture".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec!["a".into(), "b".into()],
                tenant_foreground_concurrency: 7,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 4,
                clock_uncertainty: Duration::from_secs(1),
            },
            clock_b.clone(),
        )
        .unwrap()
        .with_wfq(WfqConfig {
            shared_foreground_concurrency: 7,
            default_reserved_concurrency: 1,
            reclaim_hold: Duration::from_millis(50),
            shared_excess_units_per_window: 0,
            shared_excess_burst: 0,
        })
        .unwrap()
        .with_tenant_share("a", 1, 1)
        .unwrap()
        .with_tenant_share("b", 1, 2)
        .unwrap();
        install_for(&adm_b, "a", 7);
        install_for(&adm_b, "b", 7);

        let a_r = adm_b.admit("a", None, BudgetClass::Query, 1).unwrap();
        let b_r = adm_b.admit("b", None, BudgetClass::Query, 1).unwrap();
        let a_e1 = adm_b.admit("a", None, BudgetClass::Query, 1).unwrap();
        let b_e1 = adm_b.admit("b", None, BudgetClass::Query, 1).unwrap();
        let b_e2 = adm_b.admit("b", None, BudgetClass::Query, 1).unwrap();
        let b_e3 = adm_b.admit("b", None, BudgetClass::Query, 1).unwrap();
        // Now at 6/7 (A at floor=1, B at floor=3); full 7/7 utilization must be reachable
        // without stranding. Advance past any initial setup vtime skew, then measure 24
        // steady-state remainder rounds where 1:2 weights must produce exact 8:16 sharing.
        let rem_7 = adm_b
            .admit("b", None, BudgetClass::Query, 1)
            .or_else(|_| adm_b.admit("a", None, BudgetClass::Query, 1))
            .unwrap();
        assert_eq!(adm_b.wfq_snapshot().unwrap().total_foreground_active, 7);
        drop(rem_7);
        for _ in 0..3 {
            clock_b.0.fetch_add(1, Ordering::Relaxed);
            let p = adm_b
                .admit("a", None, BudgetClass::Query, 1)
                .or_else(|_| adm_b.admit("b", None, BudgetClass::Query, 1))
                .unwrap();
            assert_eq!(adm_b.wfq_snapshot().unwrap().total_foreground_active, 7);
            drop(p);
        }
        let mut a_b_wins = 0usize;
        let mut b_b_wins = 0usize;
        for _ in 0..24 {
            clock_b.0.fetch_add(1, Ordering::Relaxed);
            if let Ok(p) = adm_b.admit("a", None, BudgetClass::Query, 1) {
                a_b_wins += 1;
                assert_eq!(adm_b.wfq_snapshot().unwrap().total_foreground_active, 7);
                drop(p);
            } else {
                let p = adm_b.admit("b", None, BudgetClass::Query, 1).unwrap();
                b_b_wins += 1;
                assert_eq!(adm_b.wfq_snapshot().unwrap().total_foreground_active, 7);
                drop(p);
            }
        }
        assert_eq!(
            (a_b_wins, b_b_wins),
            (8, 16),
            "expected exact 1:2 steady-state remainder distribution across 24 rounds"
        );
        drop((a_r, b_r, a_e1, b_e1, b_e2, b_e3));

        // Case D: Mixed-budget floor protection across foreground classes (Query vs Write):
        // 5 shared slots, equal weight-1 tenants with reserved=1 each. A has Query=5;
        // B has Query=1 and Write=5. A holds 3 Query, B holds 2 Write (5/5). When B releases
        // its excess Write permit, A requesting Query must NOT steal B's protected Write floor.
        let install_class =
            |adm: &LocalAdmission, tenant: &str, budget: BudgetClass, concurrency: u32| {
                let mut limits = crate::policy::Limits::development();
                limits.max_concurrency = 5;
                limits.budgets[BudgetClass::Query.index()].units_per_window = 60_000;
                limits.budgets[BudgetClass::Query.index()].burst = 512;
                limits.budgets[BudgetClass::Query.index()].max_grant_units = 512;
                limits.budgets[BudgetClass::Write.index()].units_per_window = 60_000;
                limits.budgets[BudgetClass::Write.index()].burst = 512;
                limits.budgets[BudgetClass::Write.index()].max_grant_units = 512;
                let attempt = adm.begin_refresh(tenant, budget).unwrap();
                adm.install(
                    &attempt,
                    crate::policy::AllocationLease {
                        allocation_id: attempt.allocation_id().into(),
                        tenant: tenant.into(),
                        cell: "fixture".into(),
                        process: adm.process().into(),
                        budget,
                        epoch: 1,
                        policy_revision: 1,
                        issued_at_ms: 60_000,
                        expires_at_ms: 90_000,
                        window: 1,
                        units: 512,
                        concurrency,
                        policy: crate::policy::EffectivePolicy {
                            tenant: tenant.into(),
                            revision: 1,
                            tier: crate::policy::TierRef {
                                tenant: None,
                                id: "pro".into(),
                                version: 1,
                            },
                            status: crate::policy::TenantStatus::Active,
                            limits,
                            revoked_access_keys: vec![],
                            effective_by_ms: 30_000,
                        },
                    },
                )
                .unwrap();
            };
        let clock_d = Arc::new(Clock::default());
        let adm_d = LocalAdmission::new(
            AdmissionConfig {
                cell: "fixture".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec!["a".into(), "b".into()],
                tenant_foreground_concurrency: 5,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 4,
                clock_uncertainty: Duration::from_secs(1),
            },
            clock_d.clone(),
        )
        .unwrap()
        .with_wfq(WfqConfig {
            shared_foreground_concurrency: 5,
            default_reserved_concurrency: 1,
            reclaim_hold: Duration::from_millis(50),
            shared_excess_units_per_window: 0,
            shared_excess_burst: 0,
        })
        .unwrap()
        .with_tenant_share("a", 1, 1)
        .unwrap()
        .with_tenant_share("b", 1, 1)
        .unwrap();
        install_class(&adm_d, "a", BudgetClass::Query, 5);
        install_class(&adm_d, "b", BudgetClass::Query, 1);
        install_class(&adm_d, "b", BudgetClass::Write, 5);

        let da_1 = adm_d.admit("a", None, BudgetClass::Query, 1).unwrap();
        let db_1 = adm_d.admit("b", None, BudgetClass::Write, 1).unwrap();
        let da_2 = adm_d.admit("a", None, BudgetClass::Query, 1).unwrap();
        let da_3 = adm_d.admit("a", None, BudgetClass::Query, 1).unwrap();
        let db_2 = adm_d.admit("b", None, BudgetClass::Write, 1).unwrap();
        assert_eq!(adm_d.wfq_snapshot().unwrap().total_foreground_active, 5);

        // B releases excess Write permit (`db_2`); A (at excess=2) must NOT be allowed to
        // hold B's protected Write excess floor even though B's Query lease concurrency is 1.
        drop(db_2);
        clock_d.0.fetch_add(1, Ordering::Relaxed);
        assert_eq!(
            adm_d.admit("a", None, BudgetClass::Query, 1).err(),
            Some(AdmissionError::TenantConcurrency)
        );
        let db_reclaimed = adm_d.admit("b", None, BudgetClass::Write, 1).unwrap();
        assert_eq!(adm_d.wfq_snapshot().unwrap().total_foreground_active, 5);
        drop((da_1, da_2, da_3, db_1, db_reclaimed));

        // Case C: Contender floor protection with 3 weight-1 tenants on 4 shared slots (reserved=0):
        // excess_pool=4 => floor=1, ceil=2. When A holds 1, B holds 1, and C contended (0 held),
        // only 1 remainder slot exists beyond C's unfilled floor=1, so A may take the 3rd slot,
        // leaving 1 slot for C; A must NOT steal C's floor when C hasn't reached floor=1.
        let clock_c = Arc::new(Clock::default());
        let adm_c = LocalAdmission::new(
            AdmissionConfig {
                cell: "fixture".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec!["a".into(), "b".into(), "c".into()],
                tenant_foreground_concurrency: 4,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 4,
                clock_uncertainty: Duration::from_secs(1),
            },
            clock_c,
        )
        .unwrap()
        .with_wfq(WfqConfig {
            shared_foreground_concurrency: 4,
            default_reserved_concurrency: 0,
            reclaim_hold: Duration::from_millis(50),
            shared_excess_units_per_window: 0,
            shared_excess_burst: 0,
        })
        .unwrap()
        .with_tenant_share("a", 0, 1)
        .unwrap()
        .with_tenant_share("b", 0, 1)
        .unwrap()
        .with_tenant_share("c", 0, 1)
        .unwrap();
        install_for(&adm_c, "a", 4);
        install_for(&adm_c, "b", 4);
        install_for(&adm_c, "c", 4);

        let a1 = adm_c.admit("a", None, BudgetClass::Query, 1).unwrap();
        let b1 = adm_c.admit("b", None, BudgetClass::Query, 1).unwrap();
        let b2 = adm_c.admit("b", None, BudgetClass::Query, 1).unwrap();
        // Register C as active contender at 0 slots before 4th slot is claimed.
        let c1 = adm_c.admit("c", None, BudgetClass::Query, 1).unwrap();
        assert_eq!(adm_c.wfq_snapshot().unwrap().total_foreground_active, 4);
        drop(c1);
        // After C releases (C contended cleanly or has unfilled floor=1 while 3 slots taken by A+B):
        let _b_or_a_fail = adm_c.admit("b", None, BudgetClass::Query, 1);
        // Regardless of vtime, B already hit ceil=2 while A=1 (< ceil=2) and C=0 (< floor=1):
        // A cannot exceed floor=1 if doing so leaves < other_unfilled_floor, so C can claim its floor!
        assert_eq!(
            adm_c.admit("a", None, BudgetClass::Query, 1).err(),
            Some(AdmissionError::TenantConcurrency)
        );
        let c_floor = adm_c.admit("c", None, BudgetClass::Query, 1).unwrap();
        assert_eq!(adm_c.wfq_snapshot().unwrap().total_foreground_active, 4);
        drop((a1, b1, b2, c_floor));

        // Case E: Expired or policy-stale peer foreground leases must not strand shared capacity:
        // 6 shared slots, equal weight-1 tenants, reserved=0. A holds 3 Query (lease conc=6).
        // B holds 1 Query (valid lease conc=1) and retains an expired Write lease (conc=5).
        // A must still reach full 6/6 capacity (5 slots total), both before and after reclaim_hold.
        let install_lease = |adm: &LocalAdmission,
                             tenant: &str,
                             budget: BudgetClass,
                             concurrency: u32,
                             epoch: u64,
                             revision: u64,
                             policy_revision: u64,
                             ttl_ms: u64,
                             units: u64| {
            let mut limits = crate::policy::Limits::development();
            limits.max_concurrency = 6;
            for cls in &CLASSES[..4] {
                limits.budgets[cls.index()].units_per_window = 60_000;
                limits.budgets[cls.index()].burst = 512;
                limits.budgets[cls.index()].max_grant_units = 512;
            }
            let attempt = adm.begin_refresh(tenant, budget).unwrap();
            adm.install(
                &attempt,
                crate::policy::AllocationLease {
                    allocation_id: attempt.allocation_id().into(),
                    tenant: tenant.into(),
                    cell: "fixture".into(),
                    process: adm.process().into(),
                    budget,
                    epoch,
                    policy_revision,
                    issued_at_ms: 60_000,
                    expires_at_ms: 60_000 + ttl_ms,
                    window: 1,
                    units,
                    concurrency,
                    policy: crate::policy::EffectivePolicy {
                        tenant: tenant.into(),
                        revision,
                        tier: crate::policy::TierRef {
                            tenant: None,
                            id: "pro".into(),
                            version: 1,
                        },
                        status: crate::policy::TenantStatus::Active,
                        limits,
                        revoked_access_keys: vec![],
                        effective_by_ms: 30_000,
                    },
                },
            )
            .unwrap();
        };
        let clock_e = Arc::new(Clock::default());
        let adm_e = LocalAdmission::new(
            AdmissionConfig {
                cell: "fixture".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec!["a".into(), "b".into()],
                tenant_foreground_concurrency: 6,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 4,
                clock_uncertainty: Duration::from_secs(1),
            },
            clock_e.clone(),
        )
        .unwrap()
        .with_wfq(WfqConfig {
            shared_foreground_concurrency: 6,
            default_reserved_concurrency: 0,
            reclaim_hold: Duration::from_millis(50),
            shared_excess_units_per_window: 0,
            shared_excess_burst: 0,
        })
        .unwrap()
        .with_tenant_share("a", 0, 1)
        .unwrap()
        .with_tenant_share("b", 0, 1)
        .unwrap();
        install_lease(&adm_e, "a", BudgetClass::Query, 6, 1, 1, 1, 30_000, 512);
        install_lease(&adm_e, "b", BudgetClass::Query, 1, 1, 1, 1, 30_000, 512);
        install_lease(&adm_e, "b", BudgetClass::Write, 5, 1, 1, 1, 5_000, 512);

        // Advance to 3,995ms (Write expires at 4,000ms), acquire 3 A + 1 B Query slots.
        clock_e.0.fetch_add(3_995, Ordering::Relaxed);
        let ea1 = adm_e.admit("a", None, BudgetClass::Query, 1).unwrap();
        let ea2 = adm_e.admit("a", None, BudgetClass::Query, 1).unwrap();
        let ea3 = adm_e.admit("a", None, BudgetClass::Query, 1).unwrap();
        let eb1 = adm_e.admit("b", None, BudgetClass::Query, 1).unwrap();

        // Advance 10ms to 4,005ms: B's Write lease is expired while B is still inside reclaim_hold.
        clock_e.0.fetch_add(10, Ordering::Relaxed);
        assert_eq!(
            adm_e.admit("b", None, BudgetClass::Write, 1).err(),
            Some(AdmissionError::LeaseExpired)
        );
        let ea4 = adm_e.admit("a", None, BudgetClass::Query, 1).unwrap();
        // Beyond reclaim_hold while B stays active: A must also claim the 6th slot (no stranding).
        clock_e.0.fetch_add(60, Ordering::Relaxed);
        let ea5 = adm_e.admit("a", None, BudgetClass::Query, 1).unwrap();
        assert_eq!(adm_e.wfq_snapshot().unwrap().total_foreground_active, 6);
        drop((ea4, ea5));

        // Stale policy_revision subcase: B Write at epoch=2 rev=1 (stale) vs Query at epoch=2 rev=2.
        install_lease(&adm_e, "b", BudgetClass::Write, 5, 2, 1, 1, 30_000, 512);
        install_lease(&adm_e, "b", BudgetClass::Query, 1, 2, 2, 2, 30_000, 512);
        assert_eq!(
            adm_e.admit("b", None, BudgetClass::Write, 1).err(),
            Some(AdmissionError::StaleLease)
        );
        let ea4_stale = adm_e.admit("a", None, BudgetClass::Query, 1).unwrap();
        let ea5_stale = adm_e.admit("a", None, BudgetClass::Query, 1).unwrap();
        assert_eq!(adm_e.wfq_snapshot().unwrap().total_foreground_active, 6);
        drop((ea4_stale, ea5_stale));

        // No-eligible-lease fallback (`None => other_active`): expire B's Query lease while `eb1`
        // remains active, refresh A's Query lease, and verify A still reaches 6/6.
        clock_e.0.fetch_add(30_000, Ordering::Relaxed);
        assert_eq!(
            adm_e.admit("b", None, BudgetClass::Query, 1).err(),
            Some(AdmissionError::LeaseExpired)
        );
        install_lease(&adm_e, "a", BudgetClass::Query, 6, 2, 1, 1, 30_000, 512);
        let ea4_none = adm_e.admit("a", None, BudgetClass::Query, 1).unwrap();
        let ea5_none = adm_e.admit("a", None, BudgetClass::Query, 1).unwrap();
        assert_eq!(adm_e.wfq_snapshot().unwrap().total_foreground_active, 6);
        drop((ea1, ea2, ea3, ea4_none, ea5_none, eb1));

        // Case F: Exhausted peer leases (remaining == 0) must not strand shared WFQ capacity:
        // 6 shared slots, equal weight-1 tenants, reserved=0. A holds 3 Query (lease conc=6).
        // B holds 1 Query that consumed its final lease unit (`units=1`, lease conc=6).
        // Before refresh, A must reach 6/6 both inside and beyond reclaim_hold; once B refreshes,
        // B's fair floor=3 is protected again.
        let clock_f = Arc::new(Clock::default());
        let adm_f = LocalAdmission::new(
            AdmissionConfig {
                cell: "fixture".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec!["a".into(), "b".into()],
                tenant_foreground_concurrency: 6,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 4,
                clock_uncertainty: Duration::from_secs(1),
            },
            clock_f.clone(),
        )
        .unwrap()
        .with_wfq(WfqConfig {
            shared_foreground_concurrency: 6,
            default_reserved_concurrency: 0,
            reclaim_hold: Duration::from_millis(50),
            shared_excess_units_per_window: 0,
            shared_excess_burst: 0,
        })
        .unwrap()
        .with_tenant_share("a", 0, 1)
        .unwrap()
        .with_tenant_share("b", 0, 1)
        .unwrap();
        install_lease(&adm_f, "a", BudgetClass::Query, 6, 1, 1, 1, 30_000, 512);
        install_lease(&adm_f, "b", BudgetClass::Query, 6, 1, 1, 1, 30_000, 1);

        let fa1 = adm_f.admit("a", None, BudgetClass::Query, 1).unwrap();
        let fa2 = adm_f.admit("a", None, BudgetClass::Query, 1).unwrap();
        let fa3 = adm_f.admit("a", None, BudgetClass::Query, 1).unwrap();
        let fb1 = adm_f.admit("b", None, BudgetClass::Query, 1).unwrap();
        assert_eq!(
            adm_f.admit("b", None, BudgetClass::Query, 1).err(),
            Some(AdmissionError::BudgetExhausted)
        );
        // Independently verify 6/6 utilization inside reclaim_hold AND beyond reclaim_hold:
        let fa4 = adm_f.admit("a", None, BudgetClass::Query, 1).unwrap();
        let fa5 = adm_f.admit("a", None, BudgetClass::Query, 1).unwrap();
        assert_eq!(adm_f.wfq_snapshot().unwrap().total_foreground_active, 6);
        drop((fa4, fa5));

        clock_f.0.fetch_add(60, Ordering::Relaxed);
        let fa4_beyond = adm_f.admit("a", None, BudgetClass::Query, 1).unwrap();
        let fa5_beyond = adm_f.admit("a", None, BudgetClass::Query, 1).unwrap();
        assert_eq!(adm_f.wfq_snapshot().unwrap().total_foreground_active, 6);
        drop((fa4_beyond, fa5_beyond));

        // Refresh B's Query lease: protected floor=3 resumes so B reclaims 2 more slots while A is
        // prevented from taking a 4th slot (`TenantConcurrency`).
        install_lease(&adm_f, "b", BudgetClass::Query, 6, 2, 1, 1, 30_000, 512);
        clock_f.0.fetch_add(1, Ordering::Relaxed);
        let fb2 = adm_f.admit("b", None, BudgetClass::Query, 1).unwrap();
        assert_eq!(
            adm_f.admit("a", None, BudgetClass::Query, 1).err(),
            Some(AdmissionError::TenantConcurrency)
        );
        let fb3 = adm_f.admit("b", None, BudgetClass::Query, 1).unwrap();
        assert_eq!(adm_f.wfq_snapshot().unwrap().total_foreground_active, 6);
        drop((fa1, fa2, fa3, fb1, fb2, fb3));

        // Case F2: Partially depleted leases waterfill unused capacity without dropping B's
        // fundable floor: A (conc=6, units=512) holds 3, B (conc=6, units=2) holds 1 (`rem=1`).
        // A must claim its 4th slot (5/6), be rejected on its 5th (`TenantConcurrency`), leaving B's
        // remaining unit (2nd slot) protected for 6/6. Also verify mixed-class bounded headroom.
        install_lease(&adm_f, "a", BudgetClass::Query, 6, 2, 1, 1, 30_000, 512);
        install_lease(&adm_f, "b", BudgetClass::Query, 6, 3, 1, 1, 30_000, 2);
        let p_a1 = adm_f.admit("a", None, BudgetClass::Query, 1).unwrap();
        let p_a2 = adm_f.admit("a", None, BudgetClass::Query, 1).unwrap();
        let p_a3 = adm_f.admit("a", None, BudgetClass::Query, 1).unwrap();
        let p_b1 = adm_f.admit("b", None, BudgetClass::Query, 1).unwrap();
        let p_a4 = adm_f.admit("a", None, BudgetClass::Query, 1).unwrap();
        assert_eq!(
            adm_f.admit("a", None, BudgetClass::Query, 1).err(),
            Some(AdmissionError::TenantConcurrency)
        );
        let p_b2 = adm_f.admit("b", None, BudgetClass::Query, 1).unwrap();
        assert_eq!(adm_f.wfq_snapshot().unwrap().total_foreground_active, 6);
        drop((p_a1, p_a2, p_a3, p_a4, p_b1, p_b2));

        // Mixed-class cap: B holds Query (conc=1, units=10) + Write (conc=6, units=1) -> at
        // active=1 only Write can add 1 slot (max reachable = 2), so A still reaches 4 slots (6/6).
        let clock_m = Arc::new(Clock::default());
        let adm_m = LocalAdmission::new(
            AdmissionConfig {
                cell: "fixture".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec!["a".into(), "b".into()],
                tenant_foreground_concurrency: 6,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 4,
                clock_uncertainty: Duration::from_secs(1),
            },
            clock_m,
        )
        .unwrap()
        .with_wfq(WfqConfig {
            shared_foreground_concurrency: 6,
            default_reserved_concurrency: 0,
            reclaim_hold: Duration::from_millis(50),
            shared_excess_units_per_window: 0,
            shared_excess_burst: 0,
        })
        .unwrap()
        .with_tenant_share("a", 0, 1)
        .unwrap()
        .with_tenant_share("b", 0, 1)
        .unwrap();
        install_lease(&adm_m, "a", BudgetClass::Query, 6, 1, 1, 1, 30_000, 512);
        install_lease(&adm_m, "b", BudgetClass::Query, 1, 1, 1, 1, 30_000, 10);
        install_lease(&adm_m, "b", BudgetClass::Write, 6, 1, 1, 1, 30_000, 1);
        let m_a1 = adm_m.admit("a", None, BudgetClass::Query, 1).unwrap();
        let m_a2 = adm_m.admit("a", None, BudgetClass::Query, 1).unwrap();
        let m_a3 = adm_m.admit("a", None, BudgetClass::Query, 1).unwrap();
        let m_b1 = adm_m.admit("b", None, BudgetClass::Query, 1).unwrap();
        let m_a4 = adm_m.admit("a", None, BudgetClass::Query, 1).unwrap();
        assert_eq!(
            adm_m.admit("a", None, BudgetClass::Query, 1).err(),
            Some(AdmissionError::TenantConcurrency)
        );
        let m_b2 = adm_m.admit("b", None, BudgetClass::Write, 1).unwrap();
        assert_eq!(adm_m.wfq_snapshot().unwrap().total_foreground_active, 6);
        drop((m_a1, m_a2, m_a3, m_a4, m_b1, m_b2));
    }

    #[test]
    fn wfq_exhausted_peer_does_not_block_shared_excess_rate_borrowing() {
        use crate::policy::{AllocationLease, EffectivePolicy, Limits, TenantStatus, TierRef};

        let clock = Arc::new(Clock::default());
        let admission = LocalAdmission::new(
            AdmissionConfig {
                cell: "fixture".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec!["a".into(), "b".into()],
                tenant_foreground_concurrency: 4,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 4,
                clock_uncertainty: Duration::from_secs(1),
            },
            clock.clone(),
        )
        .unwrap()
        .with_wfq(WfqConfig {
            shared_foreground_concurrency: 4,
            default_reserved_concurrency: 2,
            reclaim_hold: Duration::from_millis(50),
            shared_excess_units_per_window: 600,
            shared_excess_burst: 10,
        })
        .unwrap()
        .with_tenant_share("a", 2, 1)
        .unwrap()
        .with_tenant_share("b", 2, 1)
        .unwrap();

        let install = |tenant: &str, epoch: u64, units: u64| {
            let mut limits = Limits::development();
            limits.max_concurrency = 4;
            limits.budgets[BudgetClass::Query.index()].units_per_window = 512;
            limits.budgets[BudgetClass::Query.index()].burst = 1;
            limits.budgets[BudgetClass::Query.index()].max_grant_units = 512;
            let attempt = admission.begin_refresh(tenant, BudgetClass::Query).unwrap();
            admission
                .install(
                    &attempt,
                    AllocationLease {
                        allocation_id: attempt.allocation_id().into(),
                        tenant: tenant.into(),
                        cell: "fixture".into(),
                        process: admission.process().into(),
                        budget: BudgetClass::Query,
                        epoch,
                        policy_revision: 1,
                        issued_at_ms: 60_000,
                        expires_at_ms: 90_000,
                        window: 1,
                        units,
                        concurrency: 4,
                        policy: EffectivePolicy {
                            tenant: tenant.into(),
                            revision: 1,
                            tier: TierRef {
                                tenant: None,
                                id: "pro".into(),
                                version: 1,
                            },
                            status: TenantStatus::Active,
                            limits,
                            revoked_access_keys: Vec::new(),
                            effective_by_ms: 30_000,
                        },
                    },
                )
                .unwrap();
        };

        install("a", 1, 512);
        install("b", 1, 2);

        // B drains its 1-unit own burst and consumes its final unit from shared excess
        // (`rem=0`, `last_excess_rate_at` stamped at vtime=1*SCALE).
        drop(admission.admit("b", None, BudgetClass::Query, 1).unwrap());
        drop(admission.admit("b", None, BudgetClass::Query, 1).unwrap());
        assert_eq!(
            admission.admit("b", None, BudgetClass::Query, 1).err(),
            Some(AdmissionError::BudgetExhausted)
        );

        // A drains its 1-unit own burst and borrows twice from shared excess (`a.vtime = 2*SCALE
        // > b.vtime = 1*SCALE`): even within rate_window, exhausted B must NOT gate A.
        clock.0.fetch_add(1, Ordering::Relaxed);
        for _ in 0..4 {
            drop(admission.admit("a", None, BudgetClass::Query, 1).unwrap());
        }

        // Once B refreshes (`remaining > 0`) still within `rate_window`, B resumes as an eligible
        // rate contender and its lower vtime gates A (`RateLimited`) while B borrows cleanly.
        install("b", 2, 512);
        clock.0.fetch_add(1, Ordering::Relaxed);
        assert!(matches!(
            admission.admit("a", None, BudgetClass::Query, 1).err(),
            Some(AdmissionError::RateLimited { .. })
        ));
        drop(admission.admit("b", None, BudgetClass::Query, 1).unwrap());
    }

    #[test]
    fn local_static_policy_supports_high_concurrency_dynamic_sync_and_lease_renewal() {
        let clock = Arc::new(Clock::default());
        let policy = LocalStaticPolicyConfig {
            tenant_foreground_concurrency: 128,
            default_reserved_concurrency: 16,
            query_units_per_window: 100,
            query_burst: 20,
            ..LocalStaticPolicyConfig::default()
        };
        let admission = LocalAdmission::new(
            AdmissionConfig {
                cell: "atl1".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec!["atl1".into()],
                tenant_foreground_concurrency: 128,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 1,
                clock_uncertainty: Duration::from_secs(1),
            },
            clock.clone(),
        )
        .unwrap()
        .with_wfq(WfqConfig {
            shared_foreground_concurrency: 24,
            default_reserved_concurrency: 16,
            reclaim_hold: Duration::from_millis(50),
            shared_excess_units_per_window: 0,
            shared_excess_burst: 0,
        })
        .unwrap();

        // Syncing two tenants clamps default_reserved safely (`24 / 2 = 12 <= 16`).
        admission
            .mark_tenants_local_static(&["atl1".into()])
            .unwrap();
        admission
            .sync_tenants_with_local_policy(["atl1".into(), "iso-quiet".into()], &policy)
            .unwrap();
        // L1: snapshot reports active local-static leases even after MAX_LEASE_MS of inactivity.
        clock.0.fetch_add(120_000, Ordering::Relaxed);
        assert_eq!(admission.snapshot().unwrap().active_leases, 10);
        // M1: rotating 64 local-static tenants to a fresh replacement tenant succeeds cleanly.
        let names_64: Vec<String> = (0..64).map(|i| format!("t-{i:02}")).collect();
        let rot = LocalAdmission::new(
            AdmissionConfig {
                cell: "atl1".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec!["t-00".into()],
                tenant_foreground_concurrency: 128,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 1,
                clock_uncertainty: Duration::from_secs(1),
            },
            Arc::new(Clock::default()),
        )
        .unwrap();
        rot.mark_tenants_local_static(&["t-00".into()]).unwrap();
        rot.sync_tenants_with_local_policy(names_64.clone(), &policy)
            .unwrap();
        let mut rotated = names_64[1..].to_vec();
        rotated.push("t-64".into());
        rot.sync_tenants_with_local_policy(rotated.clone(), &policy)
            .unwrap();
        assert_eq!(rot.snapshot().unwrap().known_tenants, 64);

        // H1 regression: failing sync (> MAX_TENANTS with one drained + one active replaced)
        // must NOT mutate existing roster or drop the drained tenant.
        let active_t01 = rot.admit("t-01", None, BudgetClass::Query, 1).unwrap();
        let mut too_many: Vec<String> = rotated[2..].to_vec();
        too_many.push("t-65".into());
        too_many.push("t-66".into());
        assert!(matches!(
            rot.sync_tenants_with_local_policy(too_many, &policy),
            Err(AdmissionError::InvalidInput)
        ));
        assert_eq!(rot.snapshot().unwrap().known_tenants, 64);
        assert!(
            rot.remaining_units("t-02", BudgetClass::Query)
                .unwrap()
                .is_some()
        );
        drop(active_t01);

        // M1 regression: removed active tenant retires and recalculates reservations once drained.
        let draining = LocalAdmission::new(
            AdmissionConfig {
                cell: "atl1".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec!["a".into()],
                tenant_foreground_concurrency: 2,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 1,
                clock_uncertainty: Duration::from_secs(1),
            },
            Arc::new(Clock::default()),
        )
        .unwrap()
        .with_wfq(WfqConfig {
            shared_foreground_concurrency: 2,
            default_reserved_concurrency: 1,
            reclaim_hold: Duration::from_millis(50),
            shared_excess_units_per_window: 0,
            shared_excess_burst: 0,
        })
        .unwrap();
        let drain_policy = LocalStaticPolicyConfig {
            tenant_foreground_concurrency: 2,
            default_reserved_concurrency: 1,
            ..LocalStaticPolicyConfig::default()
        };
        draining.mark_tenants_local_static(&["a".into()]).unwrap();
        draining
            .sync_tenants_with_local_policy(["a".into(), "b".into()], &drain_policy)
            .unwrap();
        let p_a = draining.admit("a", None, BudgetClass::Query, 1).unwrap();
        draining
            .sync_tenants_with_local_policy(["b".into(), "c".into()], &drain_policy)
            .unwrap();
        assert_eq!(draining.snapshot().unwrap().known_tenants, 3);
        drop(p_a);
        assert_eq!(draining.snapshot().unwrap().known_tenants, 2);
        let mut noisy_permits = Vec::new();
        for _ in 0..12 {
            noisy_permits.push(
                admission
                    .admit("atl1", None, BudgetClass::Query, 1)
                    .unwrap(),
            );
        }
        // Borrowing succeeds past reservation (12) while iso-quiet is idle (reclaim holds on contention).
        noisy_permits.push(
            admission
                .admit("atl1", None, BudgetClass::Query, 1)
                .unwrap(),
        );
        assert_eq!(admission.wfq_snapshot().unwrap().borrow_admissions, 1);

        // Advance well past MAX_LEASE_MS (30s): local-static lease renews monotonically without error
        // and preserves active permits.
        clock.0.fetch_add(120_000, Ordering::Relaxed);
        let q = admission
            .admit("iso-quiet", None, BudgetClass::Query, 1)
            .unwrap();
        assert!(q.used_reclaimed_slot());
        assert_eq!(admission.wfq_snapshot().unwrap().reclaim_admissions, 1);

        // Syncing a third tenant mid-flight preserves existing active permits and clamps to `24 / 3 = 8`.
        admission
            .sync_tenants_with_local_policy(
                ["atl1".into(), "iso-quiet".into(), "iso-noisy".into()],
                &policy,
            )
            .unwrap();
        assert_eq!(
            admission.wfq_snapshot().unwrap().total_foreground_active,
            14
        );
        let n = admission
            .admit("iso-noisy", None, BudgetClass::Query, 1)
            .unwrap();
        drop(n);
        drop(q);
        drop(noisy_permits);
        assert_eq!(admission.wfq_snapshot().unwrap().total_foreground_active, 0);
        assert!(
            admission
                .sync_tenants_with_local_policy(
                    ["atl1".into()],
                    &LocalStaticPolicyConfig {
                        tenant_foreground_concurrency: MAX_TENANT_FOREGROUND_CONCURRENCY + 1,
                        ..LocalStaticPolicyConfig::default()
                    },
                )
                .is_err()
        );
    }

    #[test]
    fn downstream_cpu_parallelism_scales_aimd_floor_table() {
        let cases = [
            (
                "cap_none_defaults_to_4",
                DownstreamOutcome::Capacity,
                None,
                12u32,
                0u32,
                4u32,
            ),
            (
                "cap_cpu_4_floor_2",
                DownstreamOutcome::Capacity,
                Some(4u32),
                12,
                0,
                2,
            ),
            (
                "cap_cpu_8_floor_4",
                DownstreamOutcome::Capacity,
                Some(8),
                12,
                0,
                4,
            ),
            (
                "cap_cpu_16_floor_8",
                DownstreamOutcome::Capacity,
                Some(16),
                12,
                0,
                8,
            ),
            (
                "cap_cpu_16_clamped_by_reserved",
                DownstreamOutcome::Capacity,
                Some(16),
                3,
                0,
                3,
            ),
            (
                "cap_cpu_1_floor_1",
                DownstreamOutcome::Capacity,
                Some(1),
                12,
                0,
                1,
            ),
            (
                "cap_cpu_8_two_active_peers_floor_2",
                DownstreamOutcome::Capacity,
                Some(8),
                12,
                2,
                2,
            ),
            (
                "contended_cpu_8_one_peer_floor_12",
                DownstreamOutcome::Contended,
                Some(8),
                16,
                1,
                12,
            ),
            (
                "contended_cpu_8_two_peers_floor_8",
                DownstreamOutcome::Contended,
                Some(8),
                12,
                2,
                8,
            ),
            (
                "contended_cpu_16_one_peer_floor_12",
                DownstreamOutcome::Contended,
                Some(16),
                12,
                1,
                12,
            ),
            (
                "contended_cpu_16_one_peer_reserved_16_clamped_16",
                DownstreamOutcome::Contended,
                Some(16),
                16,
                1,
                16,
            ),
            (
                "contended_cpu_16_two_peers_floor_12",
                DownstreamOutcome::Contended,
                Some(16),
                12,
                2,
                12,
            ),
        ];

        for (name, outcome, parallelism, reserved, active_peers, expected_floor) in cases {
            let clock = Arc::new(Clock::default());
            clock.0.store(1_000, Ordering::Relaxed);
            let mut tenants = vec!["noisy".into(), "quiet".into()];
            for i in 0..active_peers {
                tenants.push(format!("peer-{i}"));
            }
            let mut admission = LocalAdmission::new(
                AdmissionConfig {
                    cell: "atl1".into(),
                    process: uuid::Uuid::new_v4().to_string(),
                    tenants: tenants.clone(),
                    tenant_foreground_concurrency: 24,
                    tenant_maintenance_concurrency: 1,
                    refresh_concurrency: 1,
                    clock_uncertainty: Duration::from_secs(1),
                },
                clock.clone(),
            )
            .unwrap()
            .with_wfq(WfqConfig {
                shared_foreground_concurrency: 64,
                default_reserved_concurrency: reserved,
                reclaim_hold: Duration::from_millis(50),
                ..WfqConfig::default()
            })
            .unwrap();
            if let Some(p) = parallelism {
                admission = admission.with_downstream_cpu_parallelism(p).unwrap();
            }
            let local_cfg = LocalStaticPolicyConfig {
                tenant_foreground_concurrency: 24,
                default_reserved_concurrency: reserved,
                query_units_per_window: 1_000,
                query_burst: 1_000,
                ..LocalStaticPolicyConfig::default()
            };
            admission.mark_tenants_local_static(&tenants).unwrap();
            admission
                .sync_tenants_with_local_policy(tenants, &local_cfg)
                .unwrap();

            let peer_permits: Vec<_> = (0..active_peers)
                .map(|i| {
                    admission
                        .admit_estimated(&format!("peer-{i}"), Some("pk"), BudgetClass::Query, 1)
                        .unwrap()
                })
                .collect();
            let mut permits: Vec<_> = (0..24)
                .map(|_| {
                    admission
                        .admit_estimated("noisy", Some("k1"), BudgetClass::Query, 1)
                        .unwrap()
                })
                .collect();
            for _ in 0..8 {
                permits
                    .pop()
                    .unwrap()
                    .reconcile_actual_with_downstream_outcome(1, outcome);
                clock.0.fetch_add(60, Ordering::Relaxed);
            }
            let cap = admission.inner.state.lock().unwrap().tenants["noisy"].downstream_cap;
            assert_eq!(cap, Some(expected_floor), "case={name}");
            drop(permits);
            drop(peer_permits);
        }

        // Reject zero parallelism.
        let invalid = LocalAdmission::new(
            AdmissionConfig {
                cell: "atl1".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec!["t1".into()],
                tenant_foreground_concurrency: 8,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 1,
                clock_uncertainty: Duration::from_secs(1),
            },
            Arc::new(Clock::default()),
        )
        .unwrap()
        .with_downstream_cpu_parallelism(0);
        assert!(matches!(invalid, Err(AdmissionError::InvalidInput)));
    }

    #[test]
    fn downstream_capacity_aimd_clamps_noisy_tenant_recovers_and_ignores_cancels() {
        let clock = Arc::new(Clock::default());
        clock.0.store(1_000, Ordering::Relaxed);
        let admission = LocalAdmission::new(
            AdmissionConfig {
                cell: "atl1".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec!["noisy".into(), "quiet".into()],
                tenant_foreground_concurrency: 24,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 1,
                clock_uncertainty: Duration::from_secs(1),
            },
            clock.clone(),
        )
        .unwrap()
        .with_wfq(WfqConfig {
            shared_foreground_concurrency: 32,
            default_reserved_concurrency: 12,
            reclaim_hold: Duration::from_millis(50),
            ..WfqConfig::default()
        })
        .unwrap();
        let local_cfg = LocalStaticPolicyConfig {
            tenant_foreground_concurrency: 24,
            default_reserved_concurrency: 12,
            query_units_per_window: 1_000,
            query_burst: 1_000,
            ..LocalStaticPolicyConfig::default()
        };
        admission
            .mark_tenants_local_static(&["noisy".into(), "quiet".into()])
            .unwrap();
        admission
            .sync_tenants_with_local_policy(["noisy".into(), "quiet".into()], &local_cfg)
            .unwrap();

        // Uncontended: no clamp active, full concurrency works.
        let mut noisy_permits = Vec::new();
        for _ in 0..20 {
            noisy_permits.push(
                admission
                    .admit_estimated("noisy", Some("k1"), BudgetClass::Query, 1)
                    .unwrap(),
            );
        }
        // Cancelled drop must NOT activate clamp.
        drop(noisy_permits.pop().unwrap());
        {
            let st = admission.inner.state.lock().unwrap();
            assert_eq!(st.tenants["noisy"].downstream_cap, None);
        }

        // First downstream 429 clamps to min(active/2, reserved).max(4) = min(9, 12) = 9.
        noisy_permits
            .pop()
            .unwrap()
            .reconcile_actual_with_downstream_outcome(1, DownstreamOutcome::Capacity);
        {
            let st = admission.inner.state.lock().unwrap();
            assert_eq!(st.tenants["noisy"].downstream_cap, Some(9));
            assert_eq!(st.tenants["quiet"].downstream_cap, None);
        }
        // Repeat 429s halve down to floor = min(12, 4) = 4.
        for expected in [4, 4] {
            noisy_permits
                .pop()
                .unwrap()
                .reconcile_actual_with_downstream_outcome(1, DownstreamOutcome::Capacity);
            let st = admission.inner.state.lock().unwrap();
            assert_eq!(st.tenants["noisy"].downstream_cap, Some(expected));
        }

        // Drop down to 4 active; 5th noisy request rejected fast, quiet is unaffected.
        noisy_permits.truncate(4);
        assert_eq!(
            admission
                .admit_estimated("noisy", Some("k1"), BudgetClass::Query, 1)
                .err(),
            Some(AdmissionError::TenantConcurrency)
        );
        let quiet_permits: Vec<_> = (0..12)
            .map(|_| {
                admission
                    .admit_estimated("quiet", Some("q1"), BudgetClass::Query, 1)
                    .expect("quiet tenant must stay unaffected by noisy downstream clamp")
            })
            .collect();
        drop(quiet_permits);

        // Additive recovery: because quiet was just active (< 2s peer_hold), contended pacing
        // requires max(hold, 250ms) before stepping cap 4 -> 5.
        clock.0.fetch_add(60, Ordering::Relaxed);
        noisy_permits
            .pop()
            .unwrap()
            .reconcile_actual_with_downstream_outcome(1, DownstreamOutcome::Success);
        {
            let st = admission.inner.state.lock().unwrap();
            assert_eq!(st.tenants["noisy"].downstream_cap, Some(4));
        }
        clock.0.fetch_add(190, Ordering::Relaxed);
        noisy_permits
            .pop()
            .unwrap()
            .reconcile_actual_with_downstream_outcome(1, DownstreamOutcome::Success);
        {
            let st = admission.inner.state.lock().unwrap();
            assert_eq!(st.tenants["noisy"].downstream_cap, Some(5));
        }
        let p4 = admission
            .admit_estimated("noisy", Some("k1"), BudgetClass::Query, 1)
            .unwrap();
        let p5 = admission
            .admit_estimated("noisy", Some("k1"), BudgetClass::Query, 1)
            .unwrap();
        let p6 = admission
            .admit_estimated("noisy", Some("k1"), BudgetClass::Query, 1)
            .unwrap();
        assert_eq!(
            admission
                .admit_estimated("noisy", Some("k1"), BudgetClass::Query, 1)
                .err(),
            Some(AdmissionError::TenantConcurrency)
        );
        drop(p4);
        drop(p5);
        drop(p6);
        drop(noisy_permits);

        // Idle expiry (2s contended TTL) clears clamp completely even without more successes.
        clock.0.fetch_add(2_000, Ordering::Relaxed);
        let p_after = admission
            .admit_estimated("noisy", Some("k1"), BudgetClass::Query, 1)
            .unwrap();
        {
            let st = admission.inner.state.lock().unwrap();
            assert_eq!(st.tenants["noisy"].downstream_cap, None);
        }
        drop(p_after);

        // Long reclaim_hold (600ms) still performs additive recovery before expiry (2400ms),
        // and a clamped tenant drops out of WFQ excess contention so peers can borrow.
        let long_clock = Arc::new(Clock::default());
        long_clock.0.store(1_000, Ordering::Relaxed);
        let long_adm = LocalAdmission::new(
            AdmissionConfig {
                cell: "atl1".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec!["noisy".into(), "quiet".into()],
                tenant_foreground_concurrency: 24,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 1,
                clock_uncertainty: Duration::from_secs(1),
            },
            long_clock.clone(),
        )
        .unwrap()
        .with_wfq(WfqConfig {
            shared_foreground_concurrency: 28,
            default_reserved_concurrency: 8,
            reclaim_hold: Duration::from_millis(600),
            ..WfqConfig::default()
        })
        .unwrap();
        let long_local_cfg = LocalStaticPolicyConfig {
            tenant_foreground_concurrency: 24,
            default_reserved_concurrency: 8,
            query_units_per_window: 1_000,
            query_burst: 1_000,
            ..LocalStaticPolicyConfig::default()
        };
        long_adm
            .mark_tenants_local_static(&["noisy".into(), "quiet".into()])
            .unwrap();
        long_adm
            .sync_tenants_with_local_policy(["noisy".into(), "quiet".into()], &long_local_cfg)
            .unwrap();
        let mut np: Vec<_> = (0..14)
            .map(|_| {
                long_adm
                    .admit_estimated("noisy", Some("k1"), BudgetClass::Query, 1)
                    .unwrap()
            })
            .collect();
        np.pop()
            .unwrap()
            .reconcile_actual_with_downstream_outcome(1, DownstreamOutcome::Capacity);
        {
            let st = long_adm.inner.state.lock().unwrap();
            assert_eq!(st.tenants["noisy"].downstream_cap, Some(7));
        }
        np.pop()
            .unwrap()
            .reconcile_actual_with_downstream_outcome(1, DownstreamOutcome::Capacity);
        {
            let st = long_adm.inner.state.lock().unwrap();
            assert_eq!(st.tenants["noisy"].downstream_cap, Some(4));
            assert_eq!(
                st.tenants["noisy"].eligible_foreground_headroom(long_clock.now(), 24),
                (12, false)
            );
        }
        // Quiet tenant can borrow 8 excess (12 + 16 = 28 == shared_cap) while noisy is clamped at 4.
        let qp: Vec<_> = (0..16)
            .map(|_| {
                long_adm
                    .admit_estimated("quiet", Some("q1"), BudgetClass::Query, 1)
                    .expect("clamped noisy tenant must not block quiet excess borrowing")
            })
            .collect();
        drop(qp);
        long_clock.0.fetch_add(600, Ordering::Relaxed);
        np.pop()
            .unwrap()
            .reconcile_actual_with_downstream_outcome(1, DownstreamOutcome::Success);
        {
            let st = long_adm.inner.state.lock().unwrap();
            assert_eq!(st.tenants["noisy"].downstream_cap, Some(5));
        }
        // long_adm uses reclaim_hold=600ms -> contended TTL=12_000ms.
        long_clock.0.fetch_add(12_000, Ordering::Relaxed);
        // While requests remain in flight (active > 0), wall-clock TTL must NOT snap the cap open.
        assert_eq!(
            long_adm.check_concurrency_available("noisy", Some("k1"), BudgetClass::Query, 1),
            Err(AdmissionError::TenantConcurrency)
        );
        assert_eq!(
            long_adm
                .admit_estimated("noisy", Some("k1"), BudgetClass::Query, 1)
                .err(),
            Some(AdmissionError::TenantConcurrency)
        );
        {
            let st = long_adm.inner.state.lock().unwrap();
            assert_eq!(st.tenants["noisy"].downstream_cap, Some(5));
        }
        // Once the tenant drains to idle (active == 0) past TTL, expiry clears the clamp cleanly.
        drop(np);
        drop(
            long_adm
                .admit_estimated("noisy", Some("k1"), BudgetClass::Query, 1)
                .unwrap(),
        );
        {
            let st = long_adm.inner.state.lock().unwrap();
            assert_eq!(st.tenants["noisy"].downstream_cap, None);
        }
    }

    #[test]
    fn downstream_contention_aimd_holds_steady_without_snapback_and_preserves_single_tenant_and_quiet()
     {
        let clock = Arc::new(Clock::default());
        clock.0.store(1_000, Ordering::Relaxed);
        let admission = LocalAdmission::new(
            AdmissionConfig {
                cell: "atl1".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec!["noisy".into(), "quiet".into()],
                tenant_foreground_concurrency: 24,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 1,
                clock_uncertainty: Duration::from_secs(1),
            },
            clock.clone(),
        )
        .unwrap()
        .with_wfq(WfqConfig {
            shared_foreground_concurrency: 32,
            default_reserved_concurrency: 8,
            reclaim_hold: Duration::from_millis(100),
            ..WfqConfig::default()
        })
        .unwrap();
        let local_cfg = LocalStaticPolicyConfig {
            tenant_foreground_concurrency: 24,
            default_reserved_concurrency: 8,
            query_units_per_window: 1_000,
            query_burst: 1_000,
            ..LocalStaticPolicyConfig::default()
        };
        admission
            .mark_tenants_local_static(&["noisy".into(), "quiet".into()])
            .unwrap();
        admission
            .sync_tenants_with_local_policy(["noisy".into(), "quiet".into()], &local_cfg)
            .unwrap();

        // 1. Single-tenant Contended is a no-op.
        let mut np: Vec<_> = (0..21)
            .map(|_| {
                admission
                    .admit_estimated("noisy", Some("k1"), BudgetClass::Query, 1)
                    .unwrap()
            })
            .collect();
        np.pop()
            .unwrap()
            .reconcile_actual_with_downstream_outcome(1, DownstreamOutcome::Contended);
        {
            let st = admission.inner.state.lock().unwrap();
            assert_eq!(st.tenants["noisy"].downstream_cap, None);
        }

        // 2. Multi-tenant: quiet tenant at active <= 4 is never clamped by Contended.
        let mut qp: Vec<_> = (0..4)
            .map(|_| {
                admission
                    .admit_estimated("quiet", Some("q1"), BudgetClass::Query, 1)
                    .unwrap()
            })
            .collect();
        qp.pop()
            .unwrap()
            .reconcile_actual_with_downstream_outcome(1, DownstreamOutcome::Contended);
        {
            let st = admission.inner.state.lock().unwrap();
            assert_eq!(st.tenants["quiet"].downstream_cap, None);
        }

        // 3. Multi-tenant: noisy at active=20 clamps 20 -> min(10, 8)=8 -> 4 with per-hold rate limit.
        // Drop one permit first so active=19 (or admit one more so active=20 on reconcile).
        let extra_n = admission
            .admit_estimated("noisy", Some("k1"), BudgetClass::Query, 1)
            .unwrap();
        extra_n.reconcile_actual_with_downstream_outcome(1, DownstreamOutcome::Contended);
        {
            let st = admission.inner.state.lock().unwrap();
            assert_eq!(st.tenants["noisy"].downstream_cap, Some(8));
        }
        // Within same hold window, another Contended holds steady at 8 (does not double-halve).
        np.pop()
            .unwrap()
            .reconcile_actual_with_downstream_outcome(1, DownstreamOutcome::Contended);
        {
            let st = admission.inner.state.lock().unwrap();
            assert_eq!(st.tenants["noisy"].downstream_cap, Some(8));
        }
        // Fast concurrency pre-check rejects noisy without consuming work units,
        // while oversized max_possible_units falls through to preserve WeightExceedsLimit.
        assert_eq!(
            admission.check_concurrency_available("noisy", Some("k1"), BudgetClass::Query, 16),
            Err(AdmissionError::TenantConcurrency)
        );
        assert_eq!(
            admission.check_concurrency_available("noisy", Some("k1"), BudgetClass::Query, 1_001),
            Ok(())
        );
        // Remote (non-static) lease with remaining < max_possible_units must defer so
        // canonical admission records unmet_demand for immediate renewal.
        {
            let mut st = admission.inner.state.lock().unwrap();
            let lease = st.tenants.get_mut("noisy").unwrap().classes[BudgetClass::Query.index()]
                .lease
                .as_mut()
                .unwrap();
            let saved = (lease.is_local_static, lease.remaining);
            lease.is_local_static = false;
            lease.remaining = 5;
            drop(st);
            assert_eq!(
                admission.check_concurrency_available("noisy", Some("k1"), BudgetClass::Query, 16),
                Ok(())
            );
            let mut st = admission.inner.state.lock().unwrap();
            let lease = st.tenants.get_mut("noisy").unwrap().classes[BudgetClass::Query.index()]
                .lease
                .as_mut()
                .unwrap();
            lease.is_local_static = saved.0;
            lease.remaining = saved.1;
        }
        // After hold elapses, Contended halves 8 -> 4.
        clock.0.fetch_add(100, Ordering::Relaxed);
        np.pop()
            .unwrap()
            .reconcile_actual_with_downstream_outcome(1, DownstreamOutcome::Contended);
        {
            let st = admission.inner.state.lock().unwrap();
            assert_eq!(st.tenants["noisy"].downstream_cap, Some(4));
        }

        // 4. Success while quiet is still active paces +1 per max(hold, 250ms) past tenant_reserved (8)
        // and extends expiry so it does not snap back to 24 at 500ms or 2000ms.
        clock.0.fetch_add(100, Ordering::Relaxed);
        np.pop()
            .unwrap()
            .reconcile_actual_with_downstream_outcome(1, DownstreamOutcome::Success);
        {
            let st = admission.inner.state.lock().unwrap();
            assert_eq!(
                st.tenants["noisy"].downstream_cap,
                Some(4),
                "contended additive recovery must not step before 250ms"
            );
        }
        let mut expected_cap = 4u32;
        for step in 0..6 {
            clock
                .0
                .fetch_add(if step == 0 { 150 } else { 250 }, Ordering::Relaxed);
            np.pop()
                .unwrap()
                .reconcile_actual_with_downstream_outcome(1, DownstreamOutcome::Success);
            expected_cap += 1;
            let st = admission.inner.state.lock().unwrap();
            assert_eq!(st.tenants["noisy"].downstream_cap, Some(expected_cap));
        }
        // At cap=10 (> tenant_reserved=8), advance 1500ms (< 2000ms TTL): still clamped and steps to 11.
        clock.0.fetch_add(1_500, Ordering::Relaxed);
        np.pop()
            .unwrap()
            .reconcile_actual_with_downstream_outcome(1, DownstreamOutcome::Success);
        {
            let st = admission.inner.state.lock().unwrap();
            assert_eq!(st.tenants["noisy"].downstream_cap, Some(11));
        }
        // Slow in-flight request completing after +5_000ms (> 2s TTL) while active == 11 (10 in np + extra_n)
        // must NOT clear downstream_cap via TTL on check_concurrency_available or admit_estimated, and
        // Contended refreshes the clamp and halves it back down toward floor (11 -> 5 -> 4).
        clock.0.fetch_add(5_000, Ordering::Relaxed);
        assert_eq!(
            admission.check_concurrency_available("noisy", Some("k1"), BudgetClass::Query, 1),
            Err(AdmissionError::TenantConcurrency)
        );
        assert_eq!(
            admission
                .admit_estimated("noisy", Some("k1"), BudgetClass::Query, 1)
                .err(),
            Some(AdmissionError::TenantConcurrency)
        );
        np.pop()
            .unwrap()
            .reconcile_actual_with_downstream_outcome(1, DownstreamOutcome::Contended);
        {
            let st = admission.inner.state.lock().unwrap();
            assert_eq!(st.tenants["noisy"].downstream_cap, Some(5));
        }
        clock.0.fetch_add(100, Ordering::Relaxed);
        np.pop()
            .unwrap()
            .reconcile_actual_with_downstream_outcome(1, DownstreamOutcome::Contended);
        {
            let st = admission.inner.state.lock().unwrap();
            assert_eq!(st.tenants["noisy"].downstream_cap, Some(4));
        }

        // 5. After quiet drops, a short 150ms gap (< 2s peer_hold) keeps noisy in contended mode.
        drop(qp);
        clock.0.fetch_add(150, Ordering::Relaxed);
        np.pop()
            .unwrap()
            .reconcile_actual_with_downstream_outcome(1, DownstreamOutcome::Success);
        {
            let st = admission.inner.state.lock().unwrap();
            assert_eq!(
                st.tenants["noisy"].downstream_cap,
                Some(4),
                "peer_hold (2s) must prevent clearing/stepping on short quiet inter-arrival gaps"
            );
        }
        // Once past the 2s peer_hold window, single-tenant Success steps up cleanly and clears at >= tenant_reserved.
        clock.0.fetch_add(2_000, Ordering::Relaxed);
        for _ in 0..4 {
            clock.0.fetch_add(100, Ordering::Relaxed);
            np.pop()
                .unwrap()
                .reconcile_actual_with_downstream_outcome(1, DownstreamOutcome::Success);
        }
        // Cap is now at tenant_reserved (8); next single-tenant Success clears cleanly to None.
        clock.0.fetch_add(100, Ordering::Relaxed);
        np.pop()
            .unwrap()
            .reconcile_actual_with_downstream_outcome(1, DownstreamOutcome::Success);
        {
            let st = admission.inner.state.lock().unwrap();
            assert_eq!(st.tenants["noisy"].downstream_cap, None);
        }
        assert_eq!(
            admission.check_concurrency_available("noisy", Some("k1"), BudgetClass::Query, 16),
            Ok(())
        );
        drop(np);
        drop(extra_n);
        // 6. Continuous overlapping non-success traffic (404/500/503 -> DownstreamOutcome::None)
        // must NOT trap an expired clamp forever while active > 0, and must NOT snap open immediately.
        let mut none_permits: Vec<_> = (0..9)
            .map(|_| {
                admission
                    .admit_estimated("noisy", Some("k1"), BudgetClass::Query, 1)
                    .unwrap()
            })
            .collect();
        none_permits
            .pop()
            .unwrap()
            .reconcile_actual_with_downstream_outcome(1, DownstreamOutcome::Capacity);
        {
            let st = admission.inner.state.lock().unwrap();
            assert_eq!(st.tenants["noisy"].downstream_cap, Some(4));
        }
        // Before TTL expires, DownstreamOutcome::None is a no-op.
        clock.0.fetch_add(150, Ordering::Relaxed);
        none_permits
            .pop()
            .unwrap()
            .reconcile_actual_with_downstream_outcome(1, DownstreamOutcome::None);
        {
            let st = admission.inner.state.lock().unwrap();
            assert_eq!(st.tenants["noisy"].downstream_cap, Some(4));
        }
        // Past TTL while replacement permits keep active > 0: None steps additively (+1 per hold)
        // and clears cleanly once cap >= tenant_reserved (8).
        clock.0.fetch_add(1_000, Ordering::Relaxed);
        for expected in 5..=8 {
            let replacement = if none_permits.len() < 4 {
                Some(
                    admission
                        .admit_estimated("noisy", Some("k1"), BudgetClass::Query, 1)
                        .unwrap(),
                )
            } else {
                None
            };
            none_permits
                .pop()
                .unwrap()
                .reconcile_actual_with_downstream_outcome(1, DownstreamOutcome::None);
            if let Some(r) = replacement {
                none_permits.push(r);
            }
            let st = admission.inner.state.lock().unwrap();
            assert_eq!(st.tenants["noisy"].downstream_cap, Some(expected));
            drop(st);
            clock.0.fetch_add(100, Ordering::Relaxed);
        }
        none_permits
            .pop()
            .unwrap()
            .reconcile_actual_with_downstream_outcome(1, DownstreamOutcome::None);
        {
            let st = admission.inner.state.lock().unwrap();
            assert_eq!(st.tenants["noisy"].downstream_cap, None);
        }
        drop(none_permits);
    }

    #[test]
    fn contended_and_capacity_both_clamp_to_floor_four_for_high_reserved() {
        let clock = Arc::new(Clock::default());
        clock.0.store(1_000, Ordering::Relaxed);
        let admission = LocalAdmission::new(
            AdmissionConfig {
                cell: "atl1".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec!["atl1".into(), "quiet".into()],
                tenant_foreground_concurrency: 48,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 1,
                clock_uncertainty: Duration::from_secs(1),
            },
            clock.clone(),
        )
        .unwrap()
        .with_wfq(WfqConfig {
            shared_foreground_concurrency: 64,
            default_reserved_concurrency: 16,
            reclaim_hold: Duration::from_millis(100),
            ..WfqConfig::default()
        })
        .unwrap();
        let local_cfg = LocalStaticPolicyConfig {
            tenant_foreground_concurrency: 48,
            default_reserved_concurrency: 16,
            query_units_per_window: 10_000,
            query_burst: 10_000,
            ..LocalStaticPolicyConfig::default()
        };
        admission
            .mark_tenants_local_static(&["atl1".into(), "quiet".into()])
            .unwrap();
        admission
            .sync_tenants_with_local_policy(["atl1".into(), "quiet".into()], &local_cfg)
            .unwrap();

        let _quiet_p = admission
            .admit_estimated("quiet", Some("q1"), BudgetClass::Query, 1)
            .unwrap();

        // Repeated soft Contended events match Capacity floor=4 so HTTP requests do not queue
        // 2x behind CPU fair_cap=4 on posting_scoring.
        let mut ap: Vec<_> = (0..25)
            .map(|_| {
                admission
                    .admit_estimated("atl1", Some("a1"), BudgetClass::Query, 1)
                    .unwrap()
            })
            .collect();
        for expected in [12u32, 6u32, 4u32, 4u32] {
            ap.pop()
                .unwrap()
                .reconcile_actual_with_downstream_outcome(1, DownstreamOutcome::Contended);
            let st = admission.inner.state.lock().unwrap();
            assert_eq!(st.tenants["atl1"].downstream_cap, Some(expected));
            drop(st);
            clock.0.fetch_add(150, Ordering::Relaxed);
        }

        // Hard Capacity (e.g. storage_pending 429 storm) also clamps strictly to floor=4.
        ap.pop()
            .unwrap()
            .reconcile_actual_with_downstream_outcome(1, DownstreamOutcome::Capacity);
        {
            let st = admission.inner.state.lock().unwrap();
            assert_eq!(st.tenants["atl1"].downstream_cap, Some(4));
        }
        drop(ap);
    }

    #[test]
    fn admission_multitenant_2_4_8_16_32_demand_scaling_table() {
        let policy = crate::resource_policy::AdmissionScalingPolicy::default();
        for parallelism in [4u32, 8, 16, 32] {
            let mut prev_cap = u32::MAX;
            let mut prev_contended = u32::MAX;
            for total_tenants in [2u32, 4, 8, 16, 32] {
                let other = total_tenants - 1;
                let (cap_low, cont_low) = policy.floor_caps(Some(parallelism), other, other);
                let (cap_high, cont_high) =
                    policy.floor_caps(Some(parallelism), other, other.saturating_mul(2));
                assert!(cap_low >= 1 && cont_low >= cap_low);
                assert!(cap_high == cap_low && cont_high >= cap_high);
                assert!(
                    cap_low <= prev_cap && cont_low <= prev_contended,
                    "floors must decay monotonically as tenant count rises (p={parallelism}, n={total_tenants})"
                );
                assert!(
                    cont_high <= cont_low,
                    "higher peer demand must never raise contended floor (p={parallelism}, n={total_tenants})"
                );
                prev_cap = cap_low;
                prev_contended = cont_low;
            }
        }
        // Fallback when downstream CPU parallelism is unknown.
        assert_eq!(
            policy.floor_caps(None, 3, 6),
            (policy.fallback_floor, policy.fallback_floor)
        );
    }
}
