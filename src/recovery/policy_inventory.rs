//! Complete read-only policy-family inspection, never mutation-based reconciliation.
use crate::{
    Error, Result,
    policy::{PolicyAuthority, PolicyError},
};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PolicyInventorySnapshot {
    pub tenant: String,
    pub policy_sha256: Option<String>,
    pub audit_sha256: String,
    pub tier_audit_sha256: String,
    pub tier_inventory_sha256: String,
    pub policy_receipts_sha256: String,
    pub tier_receipts_sha256: String,
}
#[async_trait]
pub trait RecoveryPolicyInventory: PolicyAuthority {
    async fn inventory_policy(&self, tenant: &str) -> Result<PolicyInventorySnapshot>;
}
pub(crate) fn policy_error(error: PolicyError) -> Error {
    match error {
        PolicyError::Corrupt => Error::Corrupt("recovery policy authority".into()),
        PolicyError::Unauthorized => Error::Unauthorized,
        PolicyError::NotFound => Error::NotFound,
        PolicyError::Capacity => Error::Capacity("recovery policy inventory".into()),
        PolicyError::Invalid(s) => Error::Invalid(s),
        PolicyError::UnknownOutcome => Error::UnknownOutcome,
        other => Error::Dependency(format!("recovery policy inspection failed: {other}")),
    }
}

use super::inventory::InventoryBudget;
use crate::policy::{
    AuditRecord, ChangeReceipt, EffectivePolicy, GrantReceipt, Ledger, MAX_ACTIVE_ALLOCATIONS,
    TierDefinition, WINDOW_MS,
};
use serde::de::DeserializeOwned;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
#[derive(Clone, Serialize)]
struct Row {
    scope: String,
    kind: String,
    suffix: Value,
    value: Value,
}
#[derive(Default)]
pub(crate) struct PolicyInventoryRows {
    rows: Vec<Row>,
    budget: InventoryBudget,
}
fn bad() -> Error {
    Error::Corrupt("recovery policy inventory rows".into())
}
fn hash<T: Serialize>(value: &T) -> Result<String> {
    Ok(crate::engine::hex_digest(&serde_json::to_vec(value)?))
}
fn decode<T: DeserializeOwned>(value: &Value) -> Result<T> {
    serde_json::from_value(value.clone()).map_err(|_| bad())
}
fn is_hash(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
impl PolicyInventoryRows {
    pub(crate) fn push<S: Serialize, V: Serialize>(
        &mut self,
        scope: &str,
        kind: &str,
        suffix: &S,
        value: &V,
    ) -> Result<()> {
        let row = Row {
            scope: scope.into(),
            kind: kind.into(),
            suffix: serde_json::to_value(suffix)?,
            value: serde_json::to_value(value)?,
        };
        self.budget.charge_serialized(&row)?;
        self.rows.push(row);
        Ok(())
    }

    pub(crate) fn finish(mut self, tenant: &str) -> Result<PolicyInventorySnapshot> {
        let mut keyed = self
            .rows
            .into_iter()
            .map(|row| {
                Ok((
                    serde_json::to_vec(&(&row.scope, &row.kind, &row.suffix))?,
                    row,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        keyed.sort_by(|a, b| a.0.cmp(&b.0));
        self.rows = keyed.into_iter().map(|(_, row)| row).collect();
        let mut seen = BTreeSet::new();
        let mut policy = None;
        let mut ledger = None;
        let mut tiers = BTreeMap::new();
        let mut policy_ops = BTreeMap::new();
        let mut tier_ops = BTreeMap::new();
        let mut allocations = BTreeMap::new();
        let mut audits = BTreeMap::new();
        let mut tier_audits = BTreeMap::new();
        let mut tier_revisions = BTreeMap::new();
        for row in &self.rows {
            if row.scope != tenant && !row.scope.is_empty() {
                return Err(bad());
            }
            if !seen.insert(serde_json::to_vec(&(&row.scope, &row.kind, &row.suffix))?) {
                return Err(bad());
            }
            if matches!(row.kind.as_str(), "policy_operation" | "tier_operation") {
                crate::policy::identifier(row.suffix.as_str().ok_or_else(bad)?)
                    .map_err(|_| bad())?;
            }
            match row.kind.as_str() {
                "tenant" => {
                    let p: EffectivePolicy = decode(&row.value)?;
                    p.validate().map_err(|_| bad())?;
                    if row.scope != tenant
                        || row.suffix != "current"
                        || p.tenant != tenant
                        || policy.replace(p).is_some()
                    {
                        return Err(bad());
                    }
                }
                "ledger" => {
                    let l: Ledger = decode(&row.value)?;
                    if row.scope != tenant
                        || row.suffix != "current"
                        || l.window != l.last_ms / WINDOW_MS
                        || l.active.len() > MAX_ACTIVE_ALLOCATIONS
                        || ledger.replace(l).is_some()
                    {
                        return Err(bad());
                    }
                }
                "tier" => {
                    let t: TierDefinition = decode(&row.value)?;
                    t.limits.validate().map_err(|_| bad())?;
                    crate::policy::identifier(&t.tier.id).map_err(|_| bad())?;
                    if t.tier.tenant.as_deref().unwrap_or("") != row.scope
                        || t.tier.version == 0
                        || t.tier.version > i64::MAX as u64
                        || row.suffix != serde_json::json!([t.tier.id, t.tier.version])
                    {
                        return Err(bad());
                    }
                    tiers.insert((row.scope.clone(), t.tier.id.clone(), t.tier.version), t);
                }
                "policy_operation" => {
                    let r: ChangeReceipt<EffectivePolicy> = decode(&row.value)?;
                    r.value.validate().map_err(|_| bad())?;
                    if row.scope != tenant || r.value.tenant != tenant || !is_hash(&r.fingerprint) {
                        return Err(bad());
                    }
                    policy_ops.insert(row.suffix.as_str().ok_or_else(bad)?.to_string(), r);
                }
                "tier_operation" => {
                    let r: ChangeReceipt<TierDefinition> = decode(&row.value)?;
                    r.value.limits.validate().map_err(|_| bad())?;
                    if r.value.tier.tenant.as_deref().unwrap_or("") != row.scope
                        || !is_hash(&r.fingerprint)
                    {
                        return Err(bad());
                    }
                    tier_ops.insert(
                        (
                            row.scope.clone(),
                            row.suffix.as_str().ok_or_else(bad)?.to_string(),
                        ),
                        r,
                    );
                }
                "allocation" => {
                    let r: GrantReceipt = decode(&row.value)?;
                    let id = row.suffix.as_str().ok_or_else(bad)?;
                    if row.scope != tenant {
                        return Err(bad());
                    }
                    r.validate(tenant, id).map_err(|_| bad())?;
                    allocations.insert(id.to_string(), r);
                }
                "audit" | "tier_audit" => {
                    let a: AuditRecord = decode(&row.value)?;
                    crate::policy::identifier(&a.operation_id).map_err(|_| bad())?;
                    crate::policy::identifier(&a.actor).map_err(|_| bad())?;
                    if a.reason.trim().is_empty()
                        || a.reason.len() > 512
                        || a.reason.chars().any(char::is_control)
                    {
                        return Err(bad());
                    }
                    if a.tenant.as_deref().unwrap_or("") != row.scope
                        || a.revision == 0
                        || a.revision > i64::MAX as u64
                        || row.suffix != serde_json::json!(a.revision)
                        || !is_hash(&a.fingerprint)
                    {
                        return Err(bad());
                    }
                    if row.kind == "audit" {
                        if row.scope != tenant || a.action != "set_policy" {
                            return Err(bad());
                        }
                        audits.insert(a.revision, a);
                    } else {
                        if a.action != "publish_tier" {
                            return Err(bad());
                        }
                        tier_audits.insert((row.scope.clone(), a.revision), a);
                    }
                }
                "tier_revision" => {
                    let revision: u64 = decode(&row.value)?;
                    if row.suffix != "current" || revision == 0 || revision > i64::MAX as u64 {
                        return Err(bad());
                    }
                    tier_revisions.insert(row.scope.clone(), revision);
                }
                _ => return Err(bad()),
            }
        }
        if let Some(p) = &policy {
            if ledger.is_none()
                || audits.len() as u64 != p.revision
                || policy_ops.len() != audits.len()
            {
                return Err(bad());
            }
            for (n, (&revision, audit)) in audits.iter().enumerate() {
                let receipt = policy_ops.get(&audit.operation_id).ok_or_else(bad)?;
                if revision != n as u64 + 1
                    || receipt.value.revision != revision
                    || receipt.fingerprint != audit.fingerprint
                {
                    return Err(bad());
                }
            }
            let definition = tiers
                .get(&(
                    p.tier.tenant.clone().unwrap_or_default(),
                    p.tier.id.clone(),
                    p.tier.version,
                ))
                .ok_or_else(bad)?;
            if definition.tier != p.tier
                || policy_ops
                    .values()
                    .find(|r| r.value.revision == p.revision)
                    .is_none_or(|r| r.value != *p)
            {
                return Err(bad());
            }
        } else if ledger.is_some()
            || !audits.is_empty()
            || !policy_ops.is_empty()
            || !allocations.is_empty()
        {
            return Err(bad());
        }
        for scope in ["", tenant] {
            let scoped: Vec<_> = tier_audits
                .iter()
                .filter(|((s, _), _)| s == scope)
                .collect();
            let count = tiers.keys().filter(|(s, _, _)| s == scope).count();
            if scoped.len() != count
                || tier_ops.keys().filter(|(s, _)| s == scope).count() != count
                || tier_revisions.get(scope).copied().unwrap_or(0) != count as u64
            {
                return Err(bad());
            }
            for (n, ((_, revision), audit)) in scoped.iter().enumerate() {
                let receipt = tier_ops
                    .get(&(scope.to_string(), audit.operation_id.clone()))
                    .ok_or_else(bad)?;
                let t = &receipt.value;
                if *revision != n as u64 + 1
                    || receipt.fingerprint != audit.fingerprint
                    || tiers.get(&(scope.to_string(), t.tier.id.clone(), t.tier.version)) != Some(t)
                {
                    return Err(bad());
                }
            }
        }
        if let Some(ledger) = ledger {
            for (id, lease) in ledger.active {
                let receipt = allocations.get(&id).ok_or_else(bad)?;
                if receipt.released
                    || receipt.lease != lease
                    || lease.epoch == 0
                    || lease.epoch > ledger.epoch
                {
                    return Err(bad());
                }
            }
        }
        let bucket = |kinds: &[&str]| {
            self.rows
                .iter()
                .filter(|r| kinds.contains(&r.kind.as_str()))
                .collect::<Vec<_>>()
        };
        Ok(PolicyInventorySnapshot {
            tenant: tenant.into(),
            policy_sha256: policy.as_ref().map(hash).transpose()?,
            audit_sha256: hash(&bucket(&["audit"]))?,
            tier_audit_sha256: hash(&bucket(&["tier_audit"]))?,
            tier_inventory_sha256: hash(&bucket(&["tier"]))?,
            policy_receipts_sha256: hash(&bucket(&["ledger", "policy_operation", "allocation"]))?,
            tier_receipts_sha256: hash(&bucket(&["tier_operation", "tier_revision"]))?,
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{
        metadata::Clock,
        policy::{
            AdminActor, AdminChange, AllocationRequest, BudgetClass, Limits, PolicyAuthority,
            TenantPolicy, TenantStatus, TierDefinition, TierRef, memory::MemoryPolicy,
        },
    };
    use std::sync::Arc;
    struct FixedClock;
    impl Clock for FixedClock {
        fn now_ms(&self) -> Result<u64> {
            Ok(200000)
        }
    }
    async fn seed(policy: &dyn PolicyAuthority) {
        let change = |id: &str| AdminChange {
            operation_id: id.into(),
            actor: AdminActor {
                id: "synthetic_admin".into(),
                tenant: None,
            },
            reason: "recovery policy inventory".into(),
        };
        for (scope, id, operation) in [
            (None, "global", "global_tier"),
            (Some("tenant".into()), "local", "local_tier"),
        ] {
            policy
                .publish_tier(
                    &change(operation),
                    &TierDefinition {
                        tier: TierRef {
                            tenant: scope,
                            id: id.into(),
                            version: 1,
                        },
                        limits: Limits::development(),
                    },
                )
                .await
                .unwrap();
        }
        policy
            .set_policy(
                &change("set"),
                "tenant",
                0,
                &TenantPolicy {
                    tier: TierRef {
                        tenant: Some("tenant".into()),
                        id: "local".into(),
                        version: 1,
                    },
                    status: TenantStatus::Active,
                    override_limits: None,
                    revoked_access_keys: vec![],
                },
            )
            .await
            .unwrap();
        policy
            .grant(&AllocationRequest {
                tenant: "tenant".into(),
                cell: "cell".into(),
                process: "30000000-0000-4000-8000-000000000001".into(),
                allocation_id: "30000000-0000-4000-8000-000000000002".into(),
                budget: BudgetClass::Query,
                units: 1,
                concurrency: 1,
                ttl_secs: 5,
            })
            .await
            .unwrap();
    }
    #[tokio::test]
    async fn complete_policy_inspection_preserves_receipts_and_no_policy_state() {
        let policy = MemoryPolicy::with_clock(Arc::new(FixedClock));
        seed(&policy).await;
        let before = policy.inventory_policy("tenant").await.unwrap();
        assert!(before.policy_sha256.is_some());
        assert_eq!(before, policy.inventory_policy("tenant").await.unwrap());
        let absent = policy.inventory_policy("absent").await.unwrap();
        assert!(absent.policy_sha256.is_none());
        assert_ne!(
            absent.tier_inventory_sha256,
            hash(&Vec::<Row>::new()).unwrap(),
            "global tier inventory exists even without tenant policy"
        );
        policy
            .release("tenant", "30000000-0000-4000-8000-000000000002")
            .await
            .unwrap();
        let after = policy.inventory_policy("tenant").await.unwrap();
        assert_ne!(before.policy_receipts_sha256, after.policy_receipts_sha256);
        assert_eq!(before.policy_sha256, after.policy_sha256);
    }
    #[test]
    fn incomplete_or_unknown_policy_rows_fail_closed() {
        let mut rows = PolicyInventoryRows::default();
        rows.push("tenant", "unknown", &"x", &serde_json::json!({}))
            .unwrap();
        assert!(matches!(rows.finish("tenant"), Err(Error::Corrupt(_))));
        let mut rows = PolicyInventoryRows::default();
        rows.push("tenant", "ledger", &"current", &Ledger::default())
            .unwrap();
        assert!(matches!(rows.finish("tenant"), Err(Error::Corrupt(_))));
    }
}
