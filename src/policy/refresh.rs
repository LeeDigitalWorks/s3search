//! Bounded background policy refresh. Request admission never invokes this client.
use crate::{
    admission::{AdmissionConfig, LocalAdmission, SystemAdmissionClock},
    policy::{AllocationRequest, BudgetClass, EffectivePolicy},
    policy_service::Command,
    policy_transport::{RpcClient, RpcError},
};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    net::SocketAddr,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use tokio::task::{JoinHandle, JoinSet};
use zeroize::Zeroizing;

fn deserialize_secret<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Zeroizing<String>, D::Error> {
    String::deserialize(deserializer).map(Zeroizing::new)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Credential {
    tenant: String,
    #[serde(deserialize_with = "deserialize_secret")]
    token: Zeroizing<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    format_version: u32,
    cell: String,
    credentials: Vec<Credential>,
}
pub struct RefreshRuntime {
    pub admission: Arc<LocalAdmission>,
    task: JoinHandle<()>,
}
impl Drop for RefreshRuntime {
    fn drop(&mut self) {
        self.task.abort();
    }
}
impl RefreshRuntime {
    pub fn start(
        bytes: &[u8],
        address: SocketAddr,
        tenants: Vec<String>,
        classes: Vec<BudgetClass>,
        metrics: Arc<crate::metrics::Metrics>,
    ) -> crate::Result<Self> {
        if bytes.len() > 64 * 1024 {
            return Err(crate::Error::Invalid(
                "policy client configuration exceeds limit".into(),
            ));
        }
        let file: File = serde_json::from_slice(bytes)
            .map_err(|_| crate::Error::Invalid("invalid policy client configuration".into()))?;
        let wanted: BTreeSet<_> = tenants.iter().cloned().collect();
        if file.format_version != 1
            || wanted.is_empty()
            || wanted.len() > 64
            || file.credentials.len() != wanted.len()
            || classes.is_empty()
        {
            return Err(crate::Error::Invalid(
                "invalid policy client tenant scope".into(),
            ));
        }
        let mut clients = BTreeMap::new();
        for c in file.credentials {
            if !wanted.contains(&c.tenant) || clients.contains_key(&c.tenant) {
                return Err(crate::Error::Invalid(
                    "policy client tenant scope mismatch".into(),
                ));
            }
            let client = RpcClient::new_secret(address, c.token).map_err(|_| {
                crate::Error::Invalid("invalid local policy endpoint or credential".into())
            })?;
            clients.insert(c.tenant, Arc::new(client.with_metrics(metrics.clone())));
        }
        let admission = Arc::new(
            LocalAdmission::new(
                AdmissionConfig {
                    cell: file.cell,
                    process: uuid::Uuid::new_v4().to_string(),
                    tenants: wanted.into_iter().collect(),
                    tenant_foreground_concurrency: 4,
                    tenant_maintenance_concurrency: 1,
                    refresh_concurrency: 4,
                    clock_uncertainty: Duration::from_secs(1),
                },
                Arc::new(SystemAdmissionClock::default()),
            )
            .map_err(|_| crate::Error::Invalid("invalid local admission configuration".into()))?,
        );
        let local = admission.clone();
        let task = tokio::spawn(async move {
            let mut running = JoinSet::new();
            // Preserve exact ambiguous retries; explicit 640-entry cap, expiry, and successful
            // removal bound history independently from tenant/class count.
            let requests: Arc<Mutex<BTreeMap<String, (Instant, AllocationRequest)>>> =
                Arc::new(Mutex::new(BTreeMap::new()));
            let mut timer = tokio::time::interval(Duration::from_millis(200));
            timer.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                tokio::select! {
                    _ = running.join_next(), if !running.is_empty() => {},
                    _ = timer.tick() => {
                        if let Ok(snapshot) = local.snapshot() { metrics.observe_admission_snapshot(&snapshot); }
                        if let Ok(mut memo) = requests.lock() { memo.retain(|_, (start, _)| start.elapsed() < Duration::from_secs(30)); }
                        if running.len() >= 4 { continue; }
                        let Ok(plan) = local.refresh_plan() else { continue; };
                        for target in plan {
                            if running.len() >= 4 { break; }
                            if !classes.contains(&target.budget) { continue; }
                            let Ok(attempt) = local.begin_refresh(&target.tenant, target.budget) else { continue; };
                            let client = clients[&target.tenant].clone();
                            let local = local.clone();
                            let metrics = metrics.clone();
                            let requests = requests.clone();
                            running.spawn(async move {
                                let previous = requests.lock().ok().and_then(|memo| memo.get(attempt.allocation_id()).map(|(_, r)| r.clone()));
                                let request = if let Some(request) = previous { request } else {
                                    let policy = match client.call(&Command::GetPolicy {}).await.and_then(|v| serde_json::from_value::<EffectivePolicy>(v).map_err(|_| crate::policy_transport::RpcError::Invalid)) {
                                        Ok(policy) if policy.tenant == target.tenant && policy.validate().is_ok() => policy,
                                        _ => { let _ = local.refresh_failed(&attempt); metrics.observe_policy_refresh(false); return; }
                                    };
                                    let request = AllocationRequest { tenant: target.tenant.clone(), cell: local.cell().into(), process: local.process().into(), allocation_id: attempt.allocation_id().into(), budget: target.budget, units: policy.limits.budgets[target.budget.index()].max_grant_units.min(32), concurrency: 1, ttl_secs: 30 };
                                    if let Ok(mut memo) = requests.lock() {
                                        if memo.len() >= 640 { let _ = local.refresh_failed(&attempt); metrics.observe_policy_refresh(false); return; }
                                        memo.insert(request.allocation_id.clone(), (Instant::now(), request.clone()));
                                    }
                                    else { let _ = local.refresh_failed(&attempt); metrics.observe_policy_refresh(false); return; }
                                    request
                                };
                                let result = client.call(&Command::Grant { request }).await.and_then(|v| serde_json::from_value(v).map_err(|_| crate::policy_transport::RpcError::Invalid));
                                let success = match result {
                                    Ok(lease) => {
                                        let installed = local.install(&attempt, lease).is_ok();
                                        if installed {
                                            if let Ok(mut memo) = requests.lock() { memo.remove(attempt.allocation_id()); }
                                        } else { let _ = local.refresh_failed(&attempt); }
                                        installed
                                    }
                                    Err(RpcError::Rejected { status: 429, body })
                                        if body.get("error").and_then(serde_json::Value::as_str) == Some("exhausted") => {
                                        let retry_after_ms = body.get("retry_after_ms").and_then(serde_json::Value::as_u64);
                                        let _ = local.defer_refresh(&attempt, retry_after_ms);
                                        false
                                    }
                                    _ => {
                                        let _ = local.refresh_failed(&attempt);
                                        false
                                    }
                                };
                                metrics.observe_policy_refresh(success);
                            });
                        }
                    }
                }
            }
        });
        Ok(Self { admission, task })
    }
}
