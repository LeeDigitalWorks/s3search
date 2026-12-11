//! Non-durable authority double, never a production fallback.
use super::*;
use crate::metadata::SystemClock;
use tokio::sync::{Mutex, MutexGuard};
#[derive(Default)]
pub(crate) struct State {
    tiers: BTreeMap<(Option<String>, String, u64), TierDefinition>,
    pub(crate) policies: BTreeMap<String, EffectivePolicy>,
    ledgers: BTreeMap<String, Ledger>,
    changes: BTreeMap<(String, String), ChangeReceipt<EffectivePolicy>>,
    tier_changes: BTreeMap<(String, String), ChangeReceipt<TierDefinition>>,
    audits: BTreeMap<(String, u64), AuditRecord>,
    grants: BTreeMap<(String, String), GrantReceipt>,
    global_revisions: BTreeMap<String, u64>,
    history: BTreeMap<String, crate::history::HistoryUsage>,
    history_rows: BTreeMap<(String, Vec<u8>), usize>,
}
impl State {
    fn charge_encoded(
        &mut self,
        tenant: &str,
        class: crate::history::HistoryClass,
        rows: &[(Vec<u8>, Vec<u8>)],
    ) -> PolicyResult<()> {
        let mut usage = self.history.get(tenant).cloned().unwrap_or_default();
        for (key, value) in rows {
            let previous = self.history_rows.get(&(tenant.into(), key.clone()));
            let delta = match previous {
                Some(old) => value.len().saturating_sub(*old),
                None => key
                    .len()
                    .checked_add(value.len())
                    .ok_or(PolicyError::Capacity)?,
            };
            usage
                .reserve(class, delta as u64)
                .map_err(|_| PolicyError::Capacity)?;
        }
        self.history.insert(tenant.into(), usage);
        for (key, value) in rows {
            self.history_rows
                .insert((tenant.into(), key.clone()), value.len());
        }
        Ok(())
    }
}
fn row<K: Serialize, V: Serialize>(key: &K, value: &V) -> PolicyResult<(Vec<u8>, Vec<u8>)> {
    Ok((
        serde_json::to_vec(key).map_err(|_| PolicyError::Corrupt)?,
        serde_json::to_vec(value).map_err(|_| PolicyError::Corrupt)?,
    ))
}
pub struct MemoryPolicy {
    state: Mutex<State>,
    clock: Arc<dyn Clock>,
}
pub struct PolicyGuard<'a> {
    guard: MutexGuard<'a, State>,
    tenant: String,
}
impl PolicyGuard<'_> {
    /// Same guarded tenant counter used by quota/metadata state publication.
    pub fn history_usage(&self) -> crate::history::HistoryUsage {
        self.guard
            .history
            .get(&self.tenant)
            .cloned()
            .unwrap_or_default()
    }
    pub fn reserve_history(
        &mut self,
        class: crate::history::HistoryClass,
        bytes: u64,
    ) -> crate::Result<()> {
        self.guard
            .history
            .entry(self.tenant.clone())
            .or_default()
            .reserve(class, bytes)
    }
    pub fn policy(&self) -> &EffectivePolicy {
        self.guard
            .policies
            .get(&self.tenant)
            .expect("validated guard tenant")
    }
}
impl Default for MemoryPolicy {
    fn default() -> Self {
        Self::with_clock(Arc::new(SystemClock))
    }
}
impl MemoryPolicy {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn with_clock(clock: Arc<dyn Clock>) -> Self {
        Self {
            state: Mutex::new(State::default()),
            clock,
        }
    }
    /// Held through quota mutation: policy updates cannot race the final decision.
    pub async fn policy_guard(&self, tenant: &str) -> PolicyResult<PolicyGuard<'_>> {
        identifier(tenant)?;
        let guard = self.state.lock().await;
        if !guard.policies.contains_key(tenant) {
            return Err(PolicyError::NotFound);
        }
        Ok(PolicyGuard {
            guard,
            tenant: tenant.into(),
        })
    }
}
#[async_trait]
impl PolicyAuthority for MemoryPolicy {
    async fn publish_tier(
        &self,
        change: &AdminChange,
        tier: &TierDefinition,
    ) -> PolicyResult<TierDefinition> {
        change.validate(tier.tier.tenant.as_deref())?;
        tier_ref(&tier.tier)?;
        tier.limits.validate()?;
        let scope = tier.tier.tenant.clone().unwrap_or_default();
        let fingerprint = fingerprint(&(change, tier))?;
        let key = (scope.clone(), change.operation_id.clone());
        let mut state = self.state.lock().await;
        if let Some(prior) = state.tier_changes.get(&key) {
            return if prior.fingerprint == fingerprint {
                Ok(prior.value.clone())
            } else {
                Err(PolicyError::IdempotencyConflict)
            };
        }
        let tier_key = (
            tier.tier.tenant.clone(),
            tier.tier.id.clone(),
            tier.tier.version,
        );
        if state.tiers.contains_key(&tier_key) {
            return Err(PolicyError::Conflict);
        }
        if state.tier_changes.len() >= MAX_MEMORY_HISTORY || state.tiers.len() >= MAX_MEMORY_HISTORY
        {
            return Err(PolicyError::Capacity);
        }
        let at = now(&self.clock)?;
        let revision = state
            .global_revisions
            .get(&scope)
            .copied()
            .unwrap_or(0)
            .checked_add(1)
            .ok_or(PolicyError::Capacity)?;
        state.charge_encoded(
            &scope,
            crate::history::HistoryClass::Privileged,
            &[
                row(&("tier", &tier_key), tier)?,
                row(
                    &("tier_operation", &change.operation_id),
                    &ChangeReceipt {
                        fingerprint: fingerprint.clone(),
                        value: tier.clone(),
                    },
                )?,
                row(&("tier_revision", "current"), &revision)?,
                row(
                    &("tier_audit", revision),
                    &AuditRecord {
                        operation_id: change.operation_id.clone(),
                        actor: change.actor.id.clone(),
                        reason: change.reason.clone(),
                        tenant: tier.tier.tenant.clone(),
                        revision,
                        at_ms: at,
                        action: "publish_tier".into(),
                        fingerprint: fingerprint.clone(),
                    },
                )?,
            ],
        )?;
        state.tiers.insert(tier_key, tier.clone());
        state.tier_changes.insert(
            key,
            ChangeReceipt {
                fingerprint: fingerprint.clone(),
                value: tier.clone(),
            },
        );
        state.global_revisions.insert(scope.clone(), revision);
        state.audits.insert(
            (format!("tier:{scope}"), revision),
            AuditRecord {
                operation_id: change.operation_id.clone(),
                actor: change.actor.id.clone(),
                reason: change.reason.clone(),
                tenant: tier.tier.tenant.clone(),
                revision,
                at_ms: at,
                action: "publish_tier".into(),
                fingerprint,
            },
        );
        Ok(tier.clone())
    }
    async fn set_policy(
        &self,
        change: &AdminChange,
        tenant: &str,
        expected_revision: u64,
        config: &TenantPolicy,
    ) -> PolicyResult<EffectivePolicy> {
        change.validate(Some(tenant))?;
        identifier(tenant)?;
        let fingerprint = fingerprint(&(change, tenant, expected_revision, config))?;
        let key = (tenant.into(), change.operation_id.clone());
        let mut state = self.state.lock().await;
        if let Some(prior) = state.changes.get(&key) {
            return if prior.fingerprint == fingerprint {
                let tier = state
                    .tiers
                    .get(&(
                        config.tier.tenant.clone(),
                        config.tier.id.clone(),
                        config.tier.version,
                    ))
                    .ok_or(PolicyError::Corrupt)?;
                validate_policy_receipt(&prior.value, tenant, expected_revision, config, tier)?;
                Ok(prior.value.clone())
            } else {
                Err(PolicyError::IdempotencyConflict)
            };
        }
        if state.changes.len() >= MAX_MEMORY_HISTORY || state.policies.len() >= MAX_MEMORY_HISTORY {
            return Err(PolicyError::Capacity);
        }
        let current = state.policies.get(tenant).map_or(0, |p| p.revision);
        if current != expected_revision {
            return Err(PolicyError::Conflict);
        }
        let at = now(&self.clock)?;
        let tier = state
            .tiers
            .get(&(
                config.tier.tenant.clone(),
                config.tier.id.clone(),
                config.tier.version,
            ))
            .ok_or(PolicyError::NotFound)?;
        let revision = current.checked_add(1).ok_or(PolicyError::Capacity)?;
        let policy = effective(tenant, revision, config, tier, at)?;
        let mut ledger = state.ledgers.get(tenant).cloned().unwrap_or_default();
        ledger.observe(at)?;
        state.charge_encoded(
            tenant,
            crate::history::HistoryClass::Privileged,
            &[
                row(&("ledger", "current"), &ledger)?,
                row(&("tenant", "current"), &policy)?,
                row(
                    &("policy_operation", &change.operation_id),
                    &ChangeReceipt {
                        fingerprint: fingerprint.clone(),
                        value: policy.clone(),
                    },
                )?,
                row(
                    &("audit", revision),
                    &AuditRecord {
                        operation_id: change.operation_id.clone(),
                        actor: change.actor.id.clone(),
                        reason: change.reason.clone(),
                        tenant: Some(tenant.into()),
                        revision,
                        at_ms: at,
                        action: "set_policy".into(),
                        fingerprint: fingerprint.clone(),
                    },
                )?,
            ],
        )?;
        state.ledgers.insert(tenant.into(), ledger);
        state.policies.insert(tenant.into(), policy.clone());
        state.changes.insert(
            key,
            ChangeReceipt {
                fingerprint: fingerprint.clone(),
                value: policy.clone(),
            },
        );
        state.audits.insert(
            (tenant.into(), revision),
            AuditRecord {
                operation_id: change.operation_id.clone(),
                actor: change.actor.id.clone(),
                reason: change.reason.clone(),
                tenant: Some(tenant.into()),
                revision,
                at_ms: at,
                action: "set_policy".into(),
                fingerprint,
            },
        );
        Ok(policy)
    }
    async fn get_policy(&self, tenant: &str) -> PolicyResult<EffectivePolicy> {
        Ok(self.policy_guard(tenant).await?.policy().clone())
    }
    async fn audit(
        &self,
        tenant: Option<&str>,
        after: u64,
        limit: usize,
    ) -> PolicyResult<Vec<AuditRecord>> {
        if let Some(tenant) = tenant {
            identifier(tenant)?;
        }
        if !(1..=100).contains(&limit) {
            return Err(invalid("audit limit must be 1..100"));
        }
        let scope = tenant.unwrap_or("tier:");
        Ok(self
            .state
            .lock()
            .await
            .audits
            .iter()
            .filter(|((t, r), _)| t == scope && *r > after)
            .take(limit)
            .map(|(_, r)| r.clone())
            .collect())
    }
    async fn audit_tiers(
        &self,
        tenant: Option<&str>,
        after: u64,
        limit: usize,
    ) -> PolicyResult<Vec<AuditRecord>> {
        if let Some(t) = tenant {
            identifier(t)?;
        }
        if !(1..=100).contains(&limit) {
            return Err(invalid("audit limit must be 1..100"));
        }
        let scope = format!("tier:{}", tenant.unwrap_or(""));
        Ok(self
            .state
            .lock()
            .await
            .audits
            .iter()
            .filter(|((t, r), _)| t == &scope && *r > after)
            .take(limit)
            .map(|(_, r)| r.clone())
            .collect())
    }
    async fn grant(&self, r: &AllocationRequest) -> PolicyResult<AllocationLease> {
        validate_grant(r)?;
        let fingerprint = fingerprint(r)?;
        let key = (r.tenant.clone(), r.allocation_id.clone());
        let mut state = self.state.lock().await;
        if let Some(prior) = state.grants.get(&key) {
            prior.validate(&r.tenant, &r.allocation_id)?;
            if prior.fingerprint != fingerprint {
                return Err(PolicyError::IdempotencyConflict);
            }
            return if prior.released {
                Err(PolicyError::Expired)
            } else {
                Ok(prior.lease.clone())
            };
        }
        if state.grants.len() >= MAX_MEMORY_HISTORY {
            return Err(PolicyError::Capacity);
        }
        let policy = state
            .policies
            .get(&r.tenant)
            .ok_or(PolicyError::NotFound)?
            .clone();
        let mut ledger = state.ledgers.get(&r.tenant).cloned().unwrap_or_default();
        let at = now(&self.clock)?;
        ledger.observe(at)?;
        let class = if r.budget == BudgetClass::Maintenance {
            crate::history::HistoryClass::Privileged
        } else {
            crate::history::HistoryClass::Main
        };
        state.charge_encoded(&r.tenant, class, &[row(&("ledger", "current"), &ledger)?])?;
        state.ledgers.insert(r.tenant.clone(), ledger.clone());
        let lease = ledger.grant(r, &policy, at)?;
        state.charge_encoded(
            &r.tenant,
            class,
            &[
                row(&("ledger", "current"), &ledger)?,
                row(
                    &("allocation", &r.allocation_id),
                    &GrantReceipt {
                        request: r.clone(),
                        fingerprint: fingerprint.clone(),
                        lease: lease.clone(),
                        released: false,
                    },
                )?,
            ],
        )?;
        state.ledgers.insert(r.tenant.clone(), ledger);
        state.grants.insert(
            key,
            GrantReceipt {
                request: r.clone(),
                fingerprint,
                lease: lease.clone(),
                released: false,
            },
        );
        Ok(lease)
    }
    async fn allocation(&self, tenant: &str, id: &str) -> PolicyResult<AllocationLease> {
        identifier(tenant)?;
        uuid(id)?;
        let state = self.state.lock().await;
        let receipt = state
            .grants
            .get(&(tenant.into(), id.into()))
            .ok_or(PolicyError::NotFound)?;
        receipt.validate(tenant, id)?;
        if receipt.released {
            return Err(PolicyError::Expired);
        }
        Ok(receipt.lease.clone())
    }
    async fn release(&self, tenant: &str, id: &str) -> PolicyResult<()> {
        identifier(tenant)?;
        uuid(id)?;
        let mut state = self.state.lock().await;
        let receipt = state
            .grants
            .get_mut(&(tenant.into(), id.into()))
            .ok_or(PolicyError::NotFound)?;
        receipt.validate(tenant, id)?;
        receipt.released = true;
        if let Some(ledger) = state.ledgers.get_mut(tenant) {
            ledger.active.remove(id);
        }
        Ok(())
    }
}

#[async_trait]
impl crate::recovery::policy_inventory::RecoveryPolicyInventory for MemoryPolicy {
    async fn inventory_policy(
        &self,
        tenant: &str,
    ) -> crate::Result<crate::recovery::policy_inventory::PolicyInventorySnapshot> {
        use crate::recovery::policy_inventory::{PolicyInventoryRows, policy_error};
        identifier(tenant).map_err(policy_error)?;
        let state = self.state.lock().await;
        let mut rows = PolicyInventoryRows::default();
        if let Some(policy) = state.policies.get(tenant) {
            rows.push(tenant, "tenant", &"current", policy)?;
        }
        if let Some(ledger) = state.ledgers.get(tenant) {
            rows.push(tenant, "ledger", &"current", ledger)?;
        }
        for ((scope, id, version), value) in &state.tiers {
            let scope = scope.as_deref().unwrap_or("");
            if scope.is_empty() || scope == tenant {
                rows.push(scope, "tier", &(id, version), value)?;
            }
        }
        for ((scope, id), value) in &state.changes {
            if scope == tenant {
                rows.push(scope, "policy_operation", id, value)?;
            }
        }
        for ((scope, id), value) in &state.tier_changes {
            if scope.is_empty() || scope == tenant {
                rows.push(scope, "tier_operation", id, value)?;
            }
        }
        for ((scope, id), value) in &state.grants {
            if scope == tenant {
                rows.push(scope, "allocation", id, value)?;
            }
        }
        for ((scope, revision), value) in &state.audits {
            if scope == tenant {
                rows.push(tenant, "audit", revision, value)?;
            } else if let Some(scope) = scope.strip_prefix("tier:")
                && (scope.is_empty() || scope == tenant)
            {
                rows.push(scope, "tier_audit", revision, value)?;
            }
        }
        for (scope, revision) in &state.global_revisions {
            if scope.is_empty() || scope == tenant {
                rows.push(scope, "tier_revision", &"current", revision)?;
            }
        }
        rows.finish(tenant)
    }
}
