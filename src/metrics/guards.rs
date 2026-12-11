use super::Metrics;
use crate::{Error, Result};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operation {
    CreateIndex,
    ClaimWriter,
    Apply,
    Read,
    Search,
    Checkpoint,
    Lexical,
    Hybrid,
    EnqueueJob,
    RunJob,
    PinSnapshot,
    ReleasePin,
    GcPlan,
    ReapReaders,
    WorkerTick,
    Compact,
    RetireManifests,
    AdvanceRetirementTicket,
    CompleteRetirementTicket,
    DeleteRetired,
    ResourceCleanup,
}
impl Operation {
    pub(super) const ALL: [Self; 21] = [
        Self::CreateIndex,
        Self::ClaimWriter,
        Self::Apply,
        Self::Read,
        Self::Search,
        Self::Checkpoint,
        Self::Lexical,
        Self::Hybrid,
        Self::EnqueueJob,
        Self::RunJob,
        Self::PinSnapshot,
        Self::ReleasePin,
        Self::GcPlan,
        Self::ReapReaders,
        Self::WorkerTick,
        Self::Compact,
        Self::RetireManifests,
        Self::AdvanceRetirementTicket,
        Self::CompleteRetirementTicket,
        Self::DeleteRetired,
        Self::ResourceCleanup,
    ];
    pub(super) fn label(self) -> &'static str {
        match self {
            Self::CreateIndex => "create_index",
            Self::ClaimWriter => "claim_writer",
            Self::Apply => "apply",
            Self::Read => "read",
            Self::Search => "search",
            Self::Checkpoint => "checkpoint",
            Self::Lexical => "lexical",
            Self::Hybrid => "hybrid",
            Self::EnqueueJob => "enqueue_job",
            Self::RunJob => "run_job",
            Self::PinSnapshot => "pin_snapshot",
            Self::ReleasePin => "release_pin",
            Self::GcPlan => "gc_plan",
            Self::ReapReaders => "reap_readers",
            Self::WorkerTick => "worker_tick",
            Self::Compact => "compact",
            Self::RetireManifests => "retire_manifests",
            Self::AdvanceRetirementTicket => "advance_retirement_ticket",
            Self::CompleteRetirementTicket => "complete_retirement_ticket",
            Self::DeleteRetired => "delete_retired",
            Self::ResourceCleanup => "resource_cleanup",
        }
    }
}

#[must_use = "call finish with HTTP status; dropping records cancellation"]
pub struct ApiGuard {
    metrics: Metrics,
    started: Instant,
    finished: bool,
}
impl ApiGuard {
    pub fn finish(mut self, status: u16) {
        let outcome = match status {
            200..=299 => "ok",
            403 => "unauthorized",
            404 => "not_found",
            409 => "conflict",
            429 => "capacity",
            408 => "timeout",
            503 => "dependency",
            500..=599 => "internal",
            _ => "invalid",
        };
        self.metrics
            .observe_api(outcome, self.started.elapsed().as_secs_f64());
        self.finished = true;
    }
}
impl Drop for ApiGuard {
    fn drop(&mut self) {
        if !self.finished {
            self.metrics
                .observe_api("cancelled", self.started.elapsed().as_secs_f64());
        }
    }
}

#[must_use = "dropping the guard records cancellation; call finish with the operation result"]
pub struct OperationGuard {
    metrics: Metrics,
    operation: Operation,
    started: Instant,
    finished: bool,
}

pub(crate) fn capacity_resource(reason: &str) -> &'static str {
    match reason {
        "decryption CPU tasks" => "decrypt_cpu",
        "encryption CPU tasks" => "encrypt_cpu",
        "decryption operations" => "decrypt_operations",
        "storage pending operation limit" => "storage_pending",
        "WAL fetch admission" => "wal_fetch_admission",
        "CPU operations" => "engine_cpu",
        "concurrent operations" => "engine_operations",
        "object coordination operations" => "conditional_operations",
        "object coordination size" => "conditional_size",
        s3v_commit::SLOT_CONTROL_CONTENTION => "slot_control_contention",
        _ => "other_capacity",
    }
}

impl OperationGuard {
    pub fn finish<T>(mut self, result: &Result<T>) {
        if matches!(self.operation, Operation::Search)
            && let Err(Error::Capacity(reason)) = result
        {
            let resource = match capacity_resource(reason) {
                "engine_cpu" => "search_cpu",
                "other_capacity" => "other",
                resource => resource,
            };
            self.metrics
                .search_capacity_rejections
                .with_label_values(&[resource])
                .inc();
        }
        if matches!(self.operation, Operation::Apply)
            && let Err(Error::Capacity(reason)) = result
        {
            let limit = match reason.as_str() {
                crate::metadata::WAL_BATCH_CAPACITY => Some("batches"),
                crate::metadata::WAL_BYTE_CAPACITY => Some("bytes"),
                _ => None,
            };
            if let Some(limit) = limit {
                self.metrics
                    .wal_commit_rejections
                    .with_label_values(&[limit])
                    .inc();
            }
        }
        let outcome = match result {
            Ok(_) => "ok",
            Err(error) => match error {
                Error::Invalid(_) | Error::Json(_) => "invalid",
                Error::NotFound => "not_found",
                Error::AlreadyExists => "already_exists",
                Error::Unauthorized => "unauthorized",
                Error::Unsupported(_) => "unsupported",
                Error::Fenced => "fenced",
                Error::GenerationConflict => "generation_conflict",
                Error::IdempotencyConflict => "idempotency_conflict",
                Error::Capacity(_) => "capacity",
                Error::QuotaExceeded(_) => "quota_exhausted",
                Error::PolicyDenied => "policy_denied",
                Error::RecoveryProtected => "recovery_protected",
                Error::Corrupt(_) => "corrupt",
                Error::Dependency(_) | Error::ObjectStorage { .. } => "dependency",
                #[cfg(feature = "lexical-search")]
                Error::TextIndex { .. } => "dependency",
                Error::UnknownOutcome => "unknown_outcome",
                Error::LeaseExpired => "lease_expired",
            },
        };
        self.metrics.observe(
            self.operation,
            outcome,
            self.started.elapsed().as_secs_f64(),
        );
        self.finished = true;
    }
}
impl Drop for OperationGuard {
    fn drop(&mut self) {
        if !self.finished {
            self.metrics.observe(
                self.operation,
                "cancelled",
                self.started.elapsed().as_secs_f64(),
            );
        }
    }
}

impl ApiGuard {
    pub(super) fn new(metrics: Metrics) -> Self {
        Self {
            metrics,
            started: Instant::now(),
            finished: false,
        }
    }
}

impl OperationGuard {
    pub(super) fn new(metrics: Metrics, operation: Operation) -> Self {
        Self {
            metrics,
            operation,
            started: Instant::now(),
            finished: false,
        }
    }
}

#[derive(Clone, Copy)]
pub enum PolicyRpcOperation {
    GetPolicy,
    Grant,
    Other,
}
impl PolicyRpcOperation {
    pub(super) fn label(self) -> &'static str {
        match self {
            Self::GetPolicy => "get_policy",
            Self::Grant => "grant",
            Self::Other => "other",
        }
    }
}
#[derive(Clone, Copy)]
pub enum PolicyRpcOutcome {
    Ok,
    Rejected,
    Unavailable,
    Invalid,
    Cancelled,
}
impl PolicyRpcOutcome {
    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Rejected => "rejected",
            Self::Unavailable => "unavailable",
            Self::Invalid => "invalid",
            Self::Cancelled => "cancelled",
        }
    }
}
pub struct PolicyRpcGuard {
    metrics: Metrics,
    operation: PolicyRpcOperation,
    outcome: PolicyRpcOutcome,
}
impl PolicyRpcGuard {
    pub fn finish(mut self, outcome: PolicyRpcOutcome) {
        self.outcome = outcome;
    }
}
impl Drop for PolicyRpcGuard {
    fn drop(&mut self) {
        self.metrics
            .policy_rpc
            .with_label_values(&[self.operation.label(), self.outcome.label()])
            .inc();
    }
}

impl PolicyRpcGuard {
    pub(super) fn new(metrics: Metrics, operation: PolicyRpcOperation) -> Self {
        Self {
            metrics,
            operation,
            outcome: PolicyRpcOutcome::Cancelled,
        }
    }
}
