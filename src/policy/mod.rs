//! Durable policy and finite allocation authority. Transport authenticates actors/cells.
use crate::{metadata::Clock, quota::QuotaLimits};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, sync::Arc};

pub mod memory;
pub const WINDOW_MS: u64 = 60_000;
pub const MAX_LEASE_MS: u64 = 30_000;
pub const MAX_ACTIVE_ALLOCATIONS: usize = 64;
pub const MAX_MEMORY_HISTORY: usize = 4096;
pub type PolicyResult<T> = Result<T, PolicyError>;
#[derive(Debug, thiserror::Error)]
pub enum PolicyError {
    #[error("invalid policy input: {0}")]
    Invalid(String),
    #[error("policy authorization denied")]
    Unauthorized,
    #[error("tenant policy or tier not found")]
    NotFound,
    #[error("policy revision conflicts")]
    Conflict,
    #[error("policy operation identity conflicts")]
    IdempotencyConflict,
    #[error("tenant operation blocked")]
    Blocked,
    #[error("allocation budget exhausted")]
    Exhausted { retry_after_ms: u64 },
    #[error("policy capacity exceeded")]
    Capacity,
    #[error("allocation expired or released")]
    Expired,
    #[error("authority clock regressed")]
    ClockRegression,
    #[error("policy write outcome unknown; reconcile original identity")]
    UnknownOutcome,
    #[error("policy dependency unavailable")]
    Dependency(#[source] Box<dyn std::error::Error + Send + Sync>),
    #[error("policy metadata corrupt")]
    Corrupt,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BudgetClass {
    Query,
    Write,
    Admin,
    Work,
    Maintenance,
}
impl BudgetClass {
    pub fn index(self) -> usize {
        match self {
            Self::Query => 0,
            Self::Write => 1,
            Self::Admin => 2,
            Self::Work => 3,
            Self::Maintenance => 4,
        }
    }
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct BudgetLimit {
    pub units_per_window: u64,
    pub max_grant_units: u64,
    pub burst: u64,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Limits {
    pub budgets: [BudgetLimit; 5],
    pub max_concurrency: u32,
    pub quotas: QuotaLimits,
}
impl Limits {
    pub fn validate(&self) -> PolicyResult<()> {
        if self.max_concurrency == 0 || self.max_concurrency > 4096 {
            return Err(invalid("concurrency must be 1..4096"));
        }
        for b in &self.budgets {
            if b.units_per_window == 0
                || b.units_per_window > 1_000_000_000
                || b.max_grant_units == 0
                || b.max_grant_units > b.units_per_window
                || b.burst == 0
                || b.burst > b.max_grant_units
            {
                return Err(invalid("invalid finite budget"));
            }
        }
        let q = &self.quotas;
        if q.max_index_records > q.max_live_records
            || q.max_index_logical_bytes > q.max_logical_bytes
        {
            return Err(invalid("invalid quota limits"));
        }
        Ok(())
    }
    pub fn development() -> Self {
        Self {
            budgets: std::array::from_fn(|_| BudgetLimit {
                units_per_window: 10_000,
                max_grant_units: 100,
                burst: 100,
            }),
            max_concurrency: 32,
            quotas: QuotaLimits {
                max_indexes: 1024,
                max_live_records: 100_000,
                max_logical_bytes: 1 << 30,
                max_reserved_physical_bytes: 1 << 32,
                max_index_records: 10_000,
                max_index_logical_bytes: 1 << 28,
            },
        }
    }
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct TierRef {
    pub tenant: Option<String>,
    pub id: String,
    pub version: u64,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct TierDefinition {
    pub tier: TierRef,
    pub limits: Limits,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TenantStatus {
    Active,
    ReadOnly,
    WriteBlocked,
    Suspended,
}
impl TenantStatus {
    pub fn permits(self, class: BudgetClass) -> bool {
        match self {
            Self::Active => true,
            Self::ReadOnly => matches!(
                class,
                BudgetClass::Query | BudgetClass::Work | BudgetClass::Maintenance
            ),
            Self::WriteBlocked => class != BudgetClass::Write,
            Self::Suspended => class == BudgetClass::Maintenance,
        }
    }
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct TenantPolicy {
    pub tier: TierRef,
    pub status: TenantStatus,
    pub override_limits: Option<Limits>,
    pub revoked_access_keys: Vec<String>,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct EffectivePolicy {
    pub tenant: String,
    pub revision: u64,
    pub tier: TierRef,
    pub status: TenantStatus,
    pub limits: Limits,
    pub revoked_access_keys: Vec<String>,
    pub effective_by_ms: u64,
}
impl EffectivePolicy {
    pub fn permits(&self, class: BudgetClass) -> bool {
        self.status.permits(class)
    }
    pub fn validate(&self) -> PolicyResult<()> {
        identifier(&self.tenant)?;
        tier_ref(&self.tier)?;
        self.limits.validate()?;
        revocations(&self.revoked_access_keys)?;
        if self.revision == 0
            || self.revision > i64::MAX as u64
            || self
                .tier
                .tenant
                .as_deref()
                .is_some_and(|scope| scope != self.tenant)
        {
            return Err(PolicyError::Corrupt);
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct AdminActor {
    pub id: String,
    pub tenant: Option<String>,
}
/// tenant=None represents the authenticated global administrator.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct AdminChange {
    pub operation_id: String,
    pub actor: AdminActor,
    pub reason: String,
}
impl AdminChange {
    fn validate(&self, tenant: Option<&str>) -> PolicyResult<()> {
        identifier(&self.operation_id)?;
        identifier(&self.actor.id)?;
        if self.reason.trim().is_empty()
            || self.reason.len() > 512
            || self.reason.chars().any(char::is_control)
        {
            return Err(invalid("audit reason required, at most 512 bytes"));
        }
        if let Some(scope) = &self.actor.tenant {
            identifier(scope)?;
            if Some(scope.as_str()) != tenant {
                return Err(PolicyError::Unauthorized);
            }
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct AuditRecord {
    pub operation_id: String,
    pub actor: String,
    pub reason: String,
    pub tenant: Option<String>,
    pub revision: u64,
    pub at_ms: u64,
    pub action: String,
    pub fingerprint: String,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct AllocationRequest {
    pub tenant: String,
    pub cell: String,
    pub process: String,
    pub allocation_id: String,
    pub budget: BudgetClass,
    pub units: u64,
    pub concurrency: u32,
    pub ttl_secs: u64,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct AllocationLease {
    pub allocation_id: String,
    pub tenant: String,
    pub cell: String,
    pub process: String,
    pub budget: BudgetClass,
    pub epoch: u64,
    pub policy_revision: u64,
    pub issued_at_ms: u64,
    pub expires_at_ms: u64,
    pub window: u64,
    pub units: u64,
    pub concurrency: u32,
    pub policy: EffectivePolicy,
}
#[async_trait]
pub trait PolicyAuthority: Send + Sync {
    async fn publish_tier(
        &self,
        change: &AdminChange,
        tier: &TierDefinition,
    ) -> PolicyResult<TierDefinition>;
    async fn set_policy(
        &self,
        change: &AdminChange,
        tenant: &str,
        expected_revision: u64,
        config: &TenantPolicy,
    ) -> PolicyResult<EffectivePolicy>;
    async fn get_policy(&self, tenant: &str) -> PolicyResult<EffectivePolicy>;
    /// None selects the global tier audit; Some(tenant) selects tenant policy audit.
    async fn audit(
        &self,
        tenant: Option<&str>,
        after_revision: u64,
        limit: usize,
    ) -> PolicyResult<Vec<AuditRecord>>;
    async fn audit_tiers(
        &self,
        _tenant: Option<&str>,
        _after_revision: u64,
        _limit: usize,
    ) -> PolicyResult<Vec<AuditRecord>> {
        Err(PolicyError::NotFound)
    }
    async fn grant(&self, request: &AllocationRequest) -> PolicyResult<AllocationLease>;
    async fn allocation(&self, tenant: &str, allocation_id: &str) -> PolicyResult<AllocationLease>;
    async fn release(&self, tenant: &str, allocation_id: &str) -> PolicyResult<()>;
}
pub(crate) fn invalid(s: &str) -> PolicyError {
    PolicyError::Invalid(s.into())
}
pub(crate) fn identifier(s: &str) -> PolicyResult<()> {
    if s.is_empty()
        || s.len() > 128
        || !s
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        Err(invalid(
            "identifier must contain 1..128 ASCII letters/digits/_/-",
        ))
    } else {
        Ok(())
    }
}
pub(crate) fn uuid(s: &str) -> PolicyResult<()> {
    if uuid::Uuid::parse_str(s)
        .ok()
        .is_none_or(|u| u.to_string() != s)
    {
        Err(invalid(
            "allocation/process identity must be canonical UUID",
        ))
    } else {
        Ok(())
    }
}
fn tier_ref(t: &TierRef) -> PolicyResult<()> {
    if let Some(tenant) = &t.tenant {
        identifier(tenant)?;
    }
    identifier(&t.id)?;
    if t.version == 0 || t.version > i64::MAX as u64 {
        return Err(invalid("tier version must be positive"));
    }
    Ok(())
}
fn revocations(ids: &[String]) -> PolicyResult<()> {
    if ids.len() > 64 {
        return Err(invalid("at most 64 revoked access keys"));
    }
    let mut seen = std::collections::BTreeSet::new();
    for id in ids {
        identifier(id)?;
        if !seen.insert(id) {
            return Err(invalid("duplicate revoked access key"));
        }
    }
    Ok(())
}
pub(crate) fn fingerprint<T: Serialize>(value: &T) -> PolicyResult<String> {
    use sha2::{Digest, Sha256};
    Ok(s3v_format::encode_hex_lower(&Sha256::digest(
        serde_json::to_vec(value).map_err(|_| PolicyError::Corrupt)?,
    )))
}
pub(crate) fn now(clock: &Arc<dyn Clock>) -> PolicyResult<u64> {
    clock
        .now_ms()
        .map_err(|e| PolicyError::Dependency(Box::new(e)))
}
#[derive(Clone, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub(crate) struct Ledger {
    pub last_ms: u64,
    pub window: u64,
    pub spent: [u64; 5],
    pub epoch: u64,
    pub active: BTreeMap<String, AllocationLease>,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct GrantReceipt {
    pub request: AllocationRequest,
    pub fingerprint: String,
    pub lease: AllocationLease,
    pub released: bool,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ChangeReceipt<T> {
    pub fingerprint: String,
    pub value: T,
}
pub(crate) fn effective(
    tenant: &str,
    revision: u64,
    config: &TenantPolicy,
    tier: &TierDefinition,
    at: u64,
) -> PolicyResult<EffectivePolicy> {
    identifier(tenant)?;
    tier_ref(&config.tier)?;
    if config
        .tier
        .tenant
        .as_deref()
        .is_some_and(|scope| scope != tenant)
    {
        return Err(PolicyError::Unauthorized);
    }
    revocations(&config.revoked_access_keys)?;
    let limits = config
        .override_limits
        .clone()
        .unwrap_or_else(|| tier.limits.clone());
    limits.validate()?;
    Ok(EffectivePolicy {
        tenant: tenant.into(),
        revision,
        tier: config.tier.clone(),
        status: config.status,
        limits,
        revoked_access_keys: config.revoked_access_keys.clone(),
        effective_by_ms: at
            .checked_add(MAX_LEASE_MS)
            .ok_or(PolicyError::ClockRegression)?,
    })
}
pub(crate) fn validate_policy_receipt(
    policy: &EffectivePolicy,
    tenant: &str,
    expected: u64,
    config: &TenantPolicy,
    tier: &TierDefinition,
) -> PolicyResult<()> {
    policy.validate().map_err(|_| PolicyError::Corrupt)?;
    if policy.tenant != tenant
        || Some(policy.revision) != expected.checked_add(1)
        || policy.tier != config.tier
        || tier.tier != config.tier
        || policy.status != config.status
        || policy.revoked_access_keys != config.revoked_access_keys
        || policy.limits != *config.override_limits.as_ref().unwrap_or(&tier.limits)
    {
        return Err(PolicyError::Corrupt);
    }
    Ok(())
}
pub(crate) fn validate_grant(r: &AllocationRequest) -> PolicyResult<()> {
    identifier(&r.tenant)?;
    identifier(&r.cell)?;
    uuid(&r.process)?;
    uuid(&r.allocation_id)?;
    if r.units == 0 || r.concurrency == 0 || !(5..=30).contains(&r.ttl_secs) {
        return Err(invalid(
            "grant requires positive units/concurrency and TTL 5..30s",
        ));
    }
    Ok(())
}
impl GrantReceipt {
    pub fn validate(&self, tenant: &str, id: &str) -> PolicyResult<()> {
        let r = &self.request;
        let l = &self.lease;
        validate_grant(r).map_err(|_| PolicyError::Corrupt)?;
        l.policy.validate().map_err(|_| PolicyError::Corrupt)?;
        if self.fingerprint != fingerprint(r)?
            || r.tenant != tenant
            || r.allocation_id != id
            || l.tenant != tenant
            || l.allocation_id != id
            || l.cell != r.cell
            || l.process != r.process
            || l.budget != r.budget
            || l.units != r.units
            || l.concurrency != r.concurrency
            || l.epoch == 0
            || l.policy.tenant != tenant
            || l.policy_revision != l.policy.revision
            || l.window != l.issued_at_ms / WINDOW_MS
            || l.expires_at_ms <= l.issued_at_ms
            || l.expires_at_ms - l.issued_at_ms > r.ttl_secs * 1000
            || l.expires_at_ms
                > l.window
                    .checked_add(1)
                    .and_then(|w| w.checked_mul(WINDOW_MS))
                    .ok_or(PolicyError::Corrupt)?
            || l.units > l.policy.limits.budgets[l.budget.index()].max_grant_units
            || !l.policy.permits(l.budget)
        {
            return Err(PolicyError::Corrupt);
        }
        Ok(())
    }
}
impl Ledger {
    pub fn observe(&mut self, at: u64) -> PolicyResult<()> {
        if at < self.last_ms {
            return Err(PolicyError::ClockRegression);
        }
        self.last_ms = at;
        self.active.retain(|_, l| at < l.expires_at_ms);
        let window = at / WINDOW_MS;
        if window < self.window {
            return Err(PolicyError::ClockRegression);
        }
        if window > self.window {
            self.window = window;
            self.spent = [0; 5]
        }
        Ok(())
    }
    pub fn grant(
        &mut self,
        r: &AllocationRequest,
        p: &EffectivePolicy,
        at: u64,
    ) -> PolicyResult<AllocationLease> {
        self.observe(at)?;
        if !p.permits(r.budget) {
            return Err(PolicyError::Blocked);
        }
        let limit = &p.limits.budgets[r.budget.index()];
        if r.units > limit.max_grant_units
            || (r.budget == BudgetClass::Maintenance && r.concurrency > 1)
            || (r.budget != BudgetClass::Maintenance && r.concurrency > p.limits.max_concurrency)
        {
            return Err(invalid("grant exceeds policy chunk/concurrency"));
        }
        if self.active.len() >= MAX_ACTIVE_ALLOCATIONS {
            return Err(PolicyError::Capacity);
        }
        let end = self
            .window
            .checked_add(1)
            .and_then(|w| w.checked_mul(WINDOW_MS))
            .ok_or(PolicyError::ClockRegression)?;
        let expires = at
            .checked_add(r.ttl_secs * 1000)
            .ok_or(PolicyError::ClockRegression)?
            .min(end);
        if expires - at < 5000 {
            return Err(PolicyError::Exhausted {
                retry_after_ms: end - at,
            });
        }
        let used = self.spent[r.budget.index()];
        if used
            .checked_add(r.units)
            .is_none_or(|v| v > limit.units_per_window)
        {
            return Err(PolicyError::Exhausted {
                retry_after_ms: end - at,
            });
        }
        if r.budget != BudgetClass::Maintenance {
            let mut groups = BTreeMap::<(&str, &str), u64>::new();
            for l in self
                .active
                .values()
                .filter(|l| l.budget != BudgetClass::Maintenance)
            {
                let cap = groups.entry((&l.cell, &l.process)).or_default();
                *cap = (*cap).max(u64::from(l.concurrency));
            }
            let group = groups.entry((&r.cell, &r.process)).or_default();
            *group = (*group).max(u64::from(r.concurrency));
            if groups.values().sum::<u64>() > u64::from(p.limits.max_concurrency) {
                return Err(PolicyError::Exhausted {
                    retry_after_ms: self
                        .active
                        .values()
                        .filter(|l| l.budget != BudgetClass::Maintenance)
                        .map(|l| l.expires_at_ms - at)
                        .min()
                        .unwrap_or(end - at),
                });
            }
        }
        let epoch = self.epoch.checked_add(1).ok_or(PolicyError::Capacity)?;
        let lease = AllocationLease {
            allocation_id: r.allocation_id.clone(),
            tenant: r.tenant.clone(),
            cell: r.cell.clone(),
            process: r.process.clone(),
            budget: r.budget,
            epoch,
            policy_revision: p.revision,
            issued_at_ms: at,
            expires_at_ms: expires,
            window: self.window,
            units: r.units,
            concurrency: r.concurrency,
            policy: p.clone(),
        };
        self.spent[r.budget.index()] += r.units;
        self.epoch = epoch;
        self.active.insert(r.allocation_id.clone(), lease.clone());
        if serde_json::to_vec(self)
            .map_err(|_| PolicyError::Corrupt)?
            .len()
            > 90_000
        {
            return Err(PolicyError::Capacity);
        }
        Ok(lease)
    }
}

pub mod refresh;
pub mod service;
pub mod transport;
