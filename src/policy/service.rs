//! Tenant-scoped administrative and cell RPCs over the isolated policy transport.
use crate::{
    policy::*,
    policy_transport::{Identity, PolicyRpc, Role},
};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::Arc;

#[derive(Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Command {
    PublishTier {
        operation_id: String,
        reason: String,
        tier: TierDefinition,
    },
    SetPolicy {
        operation_id: String,
        reason: String,
        expected_revision: u64,
        config: TenantPolicy,
    },
    GetPolicy {},
    Usage {},
    AuditTiers {
        after_revision: u64,
        limit: usize,
    },
    Audit {
        after_revision: u64,
        limit: usize,
    },
    Grant {
        request: AllocationRequest,
    },
    Allocation {
        allocation_id: String,
    },
    Release {
        allocation_id: String,
    },
}
#[async_trait]
pub trait QuotaInspector: Send + Sync {
    async fn usage(&self, tenant: &str) -> crate::Result<crate::quota::QuotaUsage>;
}
pub struct MetadataInspector(pub Arc<dyn crate::metadata::Metadata>);
#[async_trait]
impl QuotaInspector for MetadataInspector {
    async fn usage(&self, tenant: &str) -> crate::Result<crate::quota::QuotaUsage> {
        self.0.quota_usage(tenant).await
    }
}
pub struct Service {
    authority: Arc<dyn PolicyAuthority>,
    metrics: Arc<crate::metrics::Metrics>,
    usage: Option<Arc<dyn QuotaInspector>>,
}
impl Service {
    pub fn new(authority: Arc<dyn PolicyAuthority>) -> Self {
        Self {
            authority,
            usage: None,
            metrics: Arc::new(crate::metrics::Metrics::default()),
        }
    }
    pub fn with_usage(mut self, usage: Arc<dyn QuotaInspector>) -> Self {
        self.usage = Some(usage);
        self
    }
    pub fn with_metrics(mut self, metrics: Arc<crate::metrics::Metrics>) -> Self {
        self.metrics = metrics;
        self
    }
    async fn execute(&self, identity: &Identity, command: Command) -> PolicyResult<Value> {
        let authority = &self.authority;
        let change = |operation_id, reason| AdminChange {
            operation_id,
            reason,
            actor: AdminActor {
                id: identity.id.clone(),
                tenant: Some(identity.tenant.clone()),
            },
        };
        let admin = || {
            if identity.role == Role::Admin {
                Ok(())
            } else {
                Err(PolicyError::Unauthorized)
            }
        };
        match command {
            Command::PublishTier {
                operation_id,
                reason,
                tier,
            } => {
                admin()?;
                // Global tier administration is deliberately unavailable to tenant credentials.
                if tier.tier.tenant.as_deref() != Some(identity.tenant.as_str()) {
                    return Err(PolicyError::Unauthorized);
                }
                json(
                    authority
                        .publish_tier(&change(operation_id, reason), &tier)
                        .await?,
                )
            }
            Command::SetPolicy {
                operation_id,
                reason,
                expected_revision,
                config,
            } => {
                admin()?;
                json(
                    authority
                        .set_policy(
                            &change(operation_id, reason),
                            &identity.tenant,
                            expected_revision,
                            &config,
                        )
                        .await?,
                )
            }
            Command::GetPolicy {} => json(authority.get_policy(&identity.tenant).await?),
            Command::Usage {} => {
                admin()?;
                let inspector = self.usage.as_ref().ok_or(PolicyError::NotFound)?;
                json(
                    inspector
                        .usage(&identity.tenant)
                        .await
                        .map_err(|e| match e {
                            crate::Error::NotFound => PolicyError::NotFound,
                            error => PolicyError::Dependency(Box::new(error)),
                        })?,
                )
            }
            Command::AuditTiers {
                after_revision,
                limit,
            } => {
                admin()?;
                json(
                    authority
                        .audit_tiers(Some(&identity.tenant), after_revision, limit)
                        .await?,
                )
            }
            Command::Audit {
                after_revision,
                limit,
            } => {
                admin()?;
                json(
                    authority
                        .audit(Some(&identity.tenant), after_revision, limit)
                        .await?,
                )
            }
            Command::Grant { request } => {
                if identity.role != Role::Cell
                    || request.tenant != identity.tenant
                    || identity.cell.as_deref() != Some(request.cell.as_str())
                {
                    return Err(PolicyError::Unauthorized);
                }
                json(authority.grant(&request).await?)
            }
            Command::Allocation { allocation_id } => {
                let lease = authority
                    .allocation(&identity.tenant, &allocation_id)
                    .await?;
                if identity.role == Role::Cell
                    && identity.cell.as_deref() != Some(lease.cell.as_str())
                {
                    return Err(PolicyError::Unauthorized);
                }
                json(lease)
            }
            Command::Release { allocation_id } => {
                let lease = authority
                    .allocation(&identity.tenant, &allocation_id)
                    .await?;
                if identity.role == Role::Cell
                    && identity.cell.as_deref() != Some(lease.cell.as_str())
                {
                    return Err(PolicyError::Unauthorized);
                }
                authority.release(&identity.tenant, &allocation_id).await?;
                Ok(serde_json::json!({}))
            }
        }
    }
}
fn json<T: Serialize>(value: T) -> PolicyResult<Value> {
    serde_json::to_value(value).map_err(|_| PolicyError::Corrupt)
}
#[async_trait]
impl PolicyRpc for Service {
    async fn handle(&self, identity: Identity, body: &[u8]) -> (u16, Value) {
        let observation = self.metrics.start_api();
        let command = match serde_json::from_slice::<Command>(body) {
            Ok(command) => command,
            Err(_) => {
                observation.finish(400);
                return (400, serde_json::json!({"error":"invalid"}));
            }
        };
        let response = match self.execute(&identity, command).await {
            Ok(value) => (200, value),
            Err(error) => {
                let (status, code, retry_after_ms) = match error {
                    PolicyError::Invalid(_) => (400, "invalid", None),
                    PolicyError::Unauthorized => (403, "unauthorized", None),
                    PolicyError::NotFound => (404, "not_found", None),
                    PolicyError::Conflict | PolicyError::IdempotencyConflict => {
                        (409, "conflict", None)
                    }
                    PolicyError::Blocked => (403, "blocked", None),
                    PolicyError::Exhausted { retry_after_ms } => {
                        (429, "exhausted", Some(retry_after_ms))
                    }
                    PolicyError::Capacity => (503, "capacity", None),
                    PolicyError::Expired => (409, "expired", None),
                    PolicyError::ClockRegression => (503, "clock_uncertain", None),
                    PolicyError::UnknownOutcome => (408, "unknown_outcome", None),
                    PolicyError::Dependency(_) => (503, "unavailable", None),
                    PolicyError::Corrupt => (500, "corrupt", None),
                };
                (
                    status,
                    serde_json::json!({"error":code,"retry_after_ms":retry_after_ms}),
                )
            }
        };
        observation.finish(response.0);
        response
    }
}
