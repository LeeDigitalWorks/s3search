//! Bounded in-process admission. Policy authority grants finite pools; requests do no I/O.
use crate::policy::{AllocationLease, BudgetClass, EffectivePolicy, MAX_LEASE_MS, WINDOW_MS};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

const MAX_TENANTS: usize = 64;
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
pub struct LocalAdmission {
    inner: Arc<Inner>,
}
struct Inner {
    config: AdmissionConfig,
    clock: Arc<dyn AdmissionClock>,
    state: Mutex<State>,
}
struct State {
    tenants: BTreeMap<String, Tenant>,
    last_now: Duration,
    refreshes: usize,
    cursor: usize,
    sequence: u64,
    per_credential_foreground_concurrency: Option<u32>,
}
struct Tenant {
    policy: Option<EffectivePolicy>,
    classes: [Class; 5],
    active: [u32; 5],
    active_by_credential: BTreeMap<String, u32>,
}
struct Class {
    lease: Option<LocalLease>,
    pending: Option<Pending>,
    refreshing: Option<u64>,
    failures: u8,
    retry_at: Duration,
}
struct LocalLease {
    wire: AllocationLease,
    deadline: Duration,
    remaining: u64,
    bucket: u128,
    refill_at: Duration,
    unmet_demand: bool,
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
impl Class {
    fn new() -> Self {
        Self {
            lease: None,
            pending: None,
            refreshing: None,
            failures: 0,
            retry_at: Duration::ZERO,
        }
    }
}
impl LocalAdmission {
    pub fn new(config: AdmissionConfig, clock: Arc<dyn AdmissionClock>) -> AdmissionResult<Self> {
        if !identifier(&config.cell)
            || !canonical_uuid(&config.process)
            || config.tenants.is_empty()
            || config.tenants.len() > MAX_TENANTS
            || !(1..=8).contains(&config.tenant_foreground_concurrency)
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
    pub fn admit(
        &self,
        tenant: &str,
        credential: Option<&str>,
        budget: BudgetClass,
        weight: u64,
    ) -> AdmissionResult<AdmissionPermit> {
        if weight == 0 || credential.is_some_and(|key| !identifier(key)) {
            return Err(AdmissionError::InvalidInput);
        }
        let (mut state, now) = self.locked()?;
        let cred_ceiling = state.per_credential_foreground_concurrency;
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
        if weight > max_admissible {
            return Err(AdmissionError::WeightExceedsLimit);
        }
        if lease.remaining < weight {
            lease.unmet_demand = true;
            return Err(AdmissionError::BudgetExhausted);
        }
        let active = if budget == BudgetClass::Maintenance {
            tenant_state.active[4]
        } else {
            tenant_state.active[..4].iter().sum()
        };
        let ceiling = if budget == BudgetClass::Maintenance {
            self.inner.config.tenant_maintenance_concurrency
        } else {
            self.inner.config.tenant_foreground_concurrency
        };
        if active >= ceiling.min(lease.wire.concurrency) {
            return Err(AdmissionError::TenantConcurrency);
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
        let limit = &lease.wire.policy.limits.budgets[budget.index()];
        let elapsed = now.saturating_sub(lease.refill_at).as_nanos();
        lease.bucket = lease
            .bucket
            .saturating_add(elapsed.saturating_mul(u128::from(limit.units_per_window)))
            .min(u128::from(limit.burst.min(lease.wire.units)) * SCALE);
        lease.refill_at = now;
        let required = u128::from(weight) * SCALE;
        if lease.bucket < required {
            let nanos = (required - lease.bucket).div_ceil(u128::from(limit.units_per_window));
            let retry_after_ms = u64::try_from(nanos.div_ceil(1_000_000)).unwrap_or(u64::MAX);
            return Err(AdmissionError::RateLimited { retry_after_ms });
        }
        lease.bucket -= required;
        lease.remaining -= weight;
        tenant_state.active[budget.index()] += 1;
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
        Ok(AdmissionPermit {
            inner: self.inner.clone(),
            tenant: tenant.into(),
            budget,
            credential: tracked_cred,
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
        let bucket = match &class.lease {
            None => u128::from(lease.units.min(limit.burst)) * SCALE,
            Some(prior) => {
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
                let rate =
                    prior.wire.policy.limits.budgets[attempt.budget.index()].units_per_window;
                prior
                    .bucket
                    .saturating_add(elapsed.saturating_mul(u128::from(rate)))
                    .min(u128::from(lease.units.min(limit.burst)) * SCALE)
            }
        };
        tenant.policy = Some(lease.policy.clone());
        class.lease = Some(LocalLease {
            remaining: lease.units,
            bucket,
            refill_at: now,
            deadline,
            wire: lease,
            unmet_demand: false,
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
                        .is_some_and(|lease| now < lease.deadline)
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
        if let Ok(mut state) = self.inner.state.lock()
            && let Some(tenant) = state.tenants.get_mut(&self.tenant)
        {
            tenant.active[self.budget.index()] =
                tenant.active[self.budget.index()].saturating_sub(1);
            if let Some(cred) = &self.credential
                && let Some(count) = tenant.active_by_credential.get_mut(cred)
            {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    tenant.active_by_credential.remove(cred);
                }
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
}
