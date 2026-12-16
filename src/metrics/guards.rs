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
    pub(super) const COUNT: usize = Self::ALL.len();
    pub(super) const fn index(self) -> usize {
        self as usize
    }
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ApiOutcome {
    Ok = 0,
    Invalid = 1,
    Unauthorized = 2,
    NotFound = 3,
    Conflict = 4,
    Capacity = 5,
    Timeout = 6,
    Dependency = 7,
    Internal = 8,
    Cancelled = 9,
}

impl ApiOutcome {
    pub(super) const ALL: [Self; 10] = [
        Self::Ok,
        Self::Invalid,
        Self::Unauthorized,
        Self::NotFound,
        Self::Conflict,
        Self::Capacity,
        Self::Timeout,
        Self::Dependency,
        Self::Internal,
        Self::Cancelled,
    ];

    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Invalid => "invalid",
            Self::Unauthorized => "unauthorized",
            Self::NotFound => "not_found",
            Self::Conflict => "conflict",
            Self::Capacity => "capacity",
            Self::Timeout => "timeout",
            Self::Dependency => "dependency",
            Self::Internal => "internal",
            Self::Cancelled => "cancelled",
        }
    }

    pub(super) const fn index(self) -> usize {
        self as usize
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OperationOutcome {
    Ok = 0,
    Invalid = 1,
    NotFound = 2,
    AlreadyExists = 3,
    Unauthorized = 4,
    Fenced = 5,
    LeaseExpired = 6,
    GenerationConflict = 7,
    IdempotencyConflict = 8,
    Capacity = 9,
    QuotaExhausted = 10,
    PolicyDenied = 11,
    RecoveryProtected = 12,
    Corrupt = 13,
    Dependency = 14,
    UnknownOutcome = 15,
    Cancelled = 16,
}

impl OperationOutcome {
    pub(super) const ALL: [Self; 17] = [
        Self::Ok,
        Self::Invalid,
        Self::NotFound,
        Self::AlreadyExists,
        Self::Unauthorized,
        Self::Fenced,
        Self::LeaseExpired,
        Self::GenerationConflict,
        Self::IdempotencyConflict,
        Self::Capacity,
        Self::QuotaExhausted,
        Self::PolicyDenied,
        Self::RecoveryProtected,
        Self::Corrupt,
        Self::Dependency,
        Self::UnknownOutcome,
        Self::Cancelled,
    ];
    pub(super) const COUNT: usize = Self::ALL.len();

    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Invalid => "invalid",
            Self::NotFound => "not_found",
            Self::AlreadyExists => "already_exists",
            Self::Unauthorized => "unauthorized",
            Self::Fenced => "fenced",
            Self::LeaseExpired => "lease_expired",
            Self::GenerationConflict => "generation_conflict",
            Self::IdempotencyConflict => "idempotency_conflict",
            Self::Capacity => "capacity",
            Self::QuotaExhausted => "quota_exhausted",
            Self::PolicyDenied => "policy_denied",
            Self::RecoveryProtected => "recovery_protected",
            Self::Corrupt => "corrupt",
            Self::Dependency => "dependency",
            Self::UnknownOutcome => "unknown_outcome",
            Self::Cancelled => "cancelled",
        }
    }

    pub(super) const fn index(self) -> usize {
        self as usize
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
            200..=299 => ApiOutcome::Ok,
            403 => ApiOutcome::Unauthorized,
            404 => ApiOutcome::NotFound,
            409 => ApiOutcome::Conflict,
            429 => ApiOutcome::Capacity,
            408 => ApiOutcome::Timeout,
            503 => ApiOutcome::Dependency,
            500..=599 => ApiOutcome::Internal,
            _ => ApiOutcome::Invalid,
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
                .observe_api(ApiOutcome::Cancelled, self.started.elapsed().as_secs_f64());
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
        "decryption range buffer" => "decrypt_buffer",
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
                .inner
                .search_capacity_rejections
                .with_label_values(&[resource])
                .inc();
        }
        if matches!(self.operation, Operation::Apply)
            && let Err(Error::Capacity(reason)) = result
        {
            match reason.as_str() {
                crate::metadata::WAL_BATCH_CAPACITY => {
                    self.metrics.inner.wal_commit_rejection_batches.inc();
                }
                crate::metadata::WAL_BYTE_CAPACITY => {
                    self.metrics.inner.wal_commit_rejection_bytes.inc();
                }
                _ => {}
            }
        }
        let outcome = match result {
            Ok(_) => Some(OperationOutcome::Ok),
            Err(error) => match error {
                Error::Invalid(_) | Error::Json(_) => Some(OperationOutcome::Invalid),
                Error::NotFound => Some(OperationOutcome::NotFound),
                Error::AlreadyExists => Some(OperationOutcome::AlreadyExists),
                Error::Unauthorized => Some(OperationOutcome::Unauthorized),
                Error::Unsupported(_) => None,
                Error::Fenced => Some(OperationOutcome::Fenced),
                Error::GenerationConflict => Some(OperationOutcome::GenerationConflict),
                Error::IdempotencyConflict => Some(OperationOutcome::IdempotencyConflict),
                Error::Capacity(_) => Some(OperationOutcome::Capacity),
                Error::QuotaExceeded(_) => Some(OperationOutcome::QuotaExhausted),
                Error::PolicyDenied => Some(OperationOutcome::PolicyDenied),
                Error::RecoveryProtected => Some(OperationOutcome::RecoveryProtected),
                Error::Corrupt(_) => Some(OperationOutcome::Corrupt),
                Error::Dependency(_) | Error::ObjectStorage { .. } => {
                    Some(OperationOutcome::Dependency)
                }
                #[cfg(feature = "lexical-search")]
                Error::TextIndex { .. } => Some(OperationOutcome::Dependency),
                Error::UnknownOutcome => Some(OperationOutcome::UnknownOutcome),
                Error::LeaseExpired => Some(OperationOutcome::LeaseExpired),
            },
        };
        let elapsed = self.started.elapsed().as_secs_f64();
        match outcome {
            Some(outcome) => self.metrics.observe(self.operation, outcome, elapsed),
            None => self.metrics.observe_unsupported(self.operation, elapsed),
        }
        self.finished = true;
    }
}
impl Drop for OperationGuard {
    fn drop(&mut self) {
        if !self.finished {
            self.metrics.observe(
                self.operation,
                OperationOutcome::Cancelled,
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
    GetPolicy = 0,
    Grant = 1,
    Other = 2,
}
impl PolicyRpcOperation {
    pub(super) const ALL: [Self; 3] = [Self::GetPolicy, Self::Grant, Self::Other];
    pub(super) const COUNT: usize = Self::ALL.len();
    pub(super) const fn index(self) -> usize {
        self as usize
    }
    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::GetPolicy => "get_policy",
            Self::Grant => "grant",
            Self::Other => "other",
        }
    }
}
#[derive(Clone, Copy)]
pub enum PolicyRpcOutcome {
    Ok = 0,
    Rejected = 1,
    Unavailable = 2,
    Invalid = 3,
    Cancelled = 4,
}
impl PolicyRpcOutcome {
    pub(super) const ALL: [Self; 5] = [
        Self::Ok,
        Self::Rejected,
        Self::Unavailable,
        Self::Invalid,
        Self::Cancelled,
    ];
    pub(super) const COUNT: usize = Self::ALL.len();
    pub(super) const fn index(self) -> usize {
        self as usize
    }
    pub(super) const fn label(self) -> &'static str {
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
        self.metrics.inner.policy_rpc_handles[self.operation.index()][self.outcome.index()].inc();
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
