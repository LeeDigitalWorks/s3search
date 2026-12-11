//! Opt-in Root timing. Object names and secrets are excluded; publication identity is opt-in.
use crate::Result;
#[cfg(test)]
use s3v_objstore::provider_timing::publication_phase;
use s3v_objstore::{
    Error as StoreError,
    provider_timing::{
        ProviderCall, ProviderTiming, PublicationEvent, PublicationStage, publication_phase_with,
    },
};
use serde_json::json;
use std::{
    cell::{Cell, RefCell},
    collections::HashSet,
    future::Future,
    hash::{BuildHasher, RandomState},
    sync::{Arc, LazyLock},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

#[derive(Clone, Copy)]
pub(super) enum Operation {
    AppendSelection,
    PinAcquire,
    PinRefresh,
    PinRelease,
    ManifestSelection,
    CompactionSelection,
    RetirementGraceBatch,
    CompactionClaimAcquire,
    CompactionClaimRelease,
    CheckpointFailureRecord,
    Cleanup,
}

impl Operation {
    fn label(self) -> &'static str {
        match self {
            Self::AppendSelection => "append_selection",
            Self::PinAcquire => "pin_acquire",
            Self::PinRefresh => "pin_refresh",
            Self::PinRelease => "pin_release",
            Self::ManifestSelection => "manifest_selection",
            Self::CompactionSelection => "compaction_selection",
            Self::RetirementGraceBatch => "retirement_grace_batch",
            Self::CompactionClaimAcquire => "compaction_claim_acquire",
            Self::CompactionClaimRelease => "compaction_claim_release",
            Self::CheckpointFailureRecord => "checkpoint_failure_record",
            Self::Cleanup => "cleanup",
        }
    }
}

tokio::task_local! {
    static TRACE: Trace;
}

fn provider_json(provider: &ProviderTiming) -> serde_json::Value {
    let io = |call| {
        let (calls, elapsed_us) = provider.totals(call);
        json!({"calls": calls, "elapsed_us": elapsed_us, "payload_bytes": provider.payload_bytes(call)})
    };
    json!({
        "conditional_read": io(ProviderCall::ConditionalRead),
        "conditional_write": io(ProviderCall::ConditionalWrite),
        "immutable_read": io(ProviderCall::ImmutableRead),
        "immutable_write": io(ProviderCall::ImmutableWrite),
    })
}

fn log_publication(event: PublicationEvent) {
    eprintln!(
        "{}",
        json!({
            "api_version": 1,
            "event": "publication_provider_timing",
            "publication_id": event.id.as_ref(),
            "publication_scope_id": event.scope_id,
            "elapsed_us": event.elapsed.as_micros(),
            "status": event.status,
            "outcome": if event.status.is_some() { "responded" } else { "cancelled" },
            "stages": event.stages,
            "stage_records_dropped": event.dropped_stages,
            "immutable_write_lock": event.timing.immutable_write_lock_totals(),
            "provider": provider_json(&event.timing),
        })
    );
}

pub(super) async fn trace_publication<T>(
    enabled: bool,
    request_id: &str,
    future: impl Future<Output = T>,
) -> T {
    s3v_objstore::provider_timing::publication_scope(
        enabled,
        request_id,
        Some(log_publication),
        future,
    )
    .await
}

/// Commit errors explicitly marked ambiguous remain unknown in the stage trace.
/// The original result is returned unchanged; completion is not an HTTP ACK.
pub(super) async fn phase<T>(
    stage: PublicationStage,
    future: impl Future<Output = Result<T>>,
) -> Result<T> {
    publication_phase_with(stage, future, |result| match result {
        Ok(_) => "complete",
        Err(crate::CommitError::UnknownOutcome)
        | Err(crate::CommitError::Object(StoreError::UnknownOutcome)) => "unknown",
        Err(crate::CommitError::Capacity(reason))
            if reason == super::slots::CUT_MEMBER_CAPACITY =>
        {
            "cut_member_capacity"
        }
        Err(crate::CommitError::GenerationConflict)
            if matches!(stage, PublicationStage::CommittingRecord) =>
        {
            "request_version_conflict"
        }
        Err(crate::CommitError::Object(StoreError::Capacity(reason)))
            if matches!(
                stage,
                PublicationStage::SealedCut
                    | PublicationStage::CommittingRecord
                    | PublicationStage::RootPublication
            ) && reason == "storage pending operation limit" =>
        {
            "immutable_pending"
        }
        Err(
            error @ (crate::CommitError::Object(StoreError::Capacity(_))
            | crate::CommitError::Capacity(_)),
        ) if matches!(
            stage,
            PublicationStage::CommittingRecord | PublicationStage::RootPublication
        ) =>
        {
            error_cause(error)
        }
        Err(_) => "error",
    })
    .await
}

#[derive(Default)]
struct ReadSet {
    previous: HashSet<String>,
    current: HashSet<String>,
    reads: usize,
    repeated: usize,
}

impl ReadSet {
    fn record(&mut self, identity: &str) {
        self.reads += 1;
        self.repeated += usize::from(self.previous.contains(identity));
        self.current.insert(identity.to_owned());
    }

    fn advance(&mut self) {
        std::mem::swap(&mut self.previous, &mut self.current);
        self.current.clear();
        self.reads = 0;
        self.repeated = 0;
    }
}

#[derive(Default, serde::Serialize)]
pub(super) struct CompactionWindow {
    pub started_us: u64,
    pub predecessor_revision: Option<u64>,
    pub base_loaded_us: Option<u64>,
    pub verification_started_us: Option<u64>,
    pub verification_ended_us: Option<u64>,
    pub final_check_started_us: Option<u64>,
    pub cas_submitted_us: Option<u64>,
    pub cas_finished_us: Option<u64>,
    pub selected: Option<bool>,
    pub observed_control_revision: Option<u64>,
}

pub(super) fn compaction_window(mark: impl FnOnce(&mut CompactionWindow, u64)) {
    let _ = TRACE.try_with(|trace| {
        if let Some(reads) = trace.compaction.borrow_mut().as_mut() {
            mark(&mut reads.window, LOCK_CLOCK.elapsed().as_micros() as u64);
        }
    });
}

pub(super) fn observed_control(bytes: &[u8]) {
    #[derive(serde::Deserialize)]
    struct Revision {
        revision: u64,
    }
    // Trace the authenticated body already returned by the exact predecessor
    // check. An absent/undecodable observation is never a revision advance.
    compaction_window(|w, _| {
        w.observed_control_revision = serde_json::from_slice::<Revision>(bytes)
            .ok()
            .map(|r| r.revision);
    });
}

pub(super) fn grace_batch(
    loaded_revision: u64,
    id: &s3v_proto::IndexId,
    unstamped: usize,
    result: &Result<Option<()>>,
) {
    let _ = TRACE.try_with(|trace| {
        eprintln!("{}", json!({"event":"retirement_grace_batch","root_scope_id":trace.provider.scope_id(),
            "retirement_visit_id":trace.retirement_visit_id,"index":id,"revision":loaded_revision,"unstamped":unstamped,
            "outcome":match result {Ok(Some(())) => "selected", Ok(None) => "predecessor_changed", Err(_) => "error"},
            "cause":result.as_ref().err().map(error_cause)}));
    });
}

pub(super) fn ticket_inventory(state: &crate::IndexState, now_ms: u64) {
    let _ = TRACE.try_with(|trace| {
        let inventory = crate::RetirementInventory::from_state(state, now_ms);
        eprintln!(
            "{}",
            json!({"event":"retirement_ticket_inventory","root_scope_id": trace.provider.scope_id(),
            "retirement_visit_id":trace.retirement_visit_id, "revision":state.revision,
            "wal_compaction":inventory.wal_compaction, "manifests":inventory.manifests})
        );
    });
}

#[derive(Default)]
struct CompactionReads {
    window: CompactionWindow,
    attempt: usize,
    proof_hits: usize,
    cross_visit_proof_hits: usize,
    verified_historical_memberships: usize,
    active_memberships: usize,
    peak_memberships: usize,
    membership_permit_wait_sum: Duration,
    membership_permit_wait_max: Duration,
    membership_permit_cancellations: usize,
    completed_memberships: Vec<u64>,
    membership_spans: Vec<(u64, u64, u64, &'static str)>,
    dropped_spans: usize,
    floors: Option<(u64, u64)>,
    first_error: Option<(&'static str, &'static str)>,
    receipt_intervals: ReceiptIntervals,
    receipts: ReadSet,
    cuts: ReadSet,
}

impl CompactionReads {
    fn emit(&self, scope_id: u64) {
        eprintln!(
            "{}",
            json!({
                "event":"compaction_verification_reads", "root_scope_id":scope_id,
                "window":self.window, "ended_us":LOCK_CLOCK.elapsed().as_micros(),
                "floors_before_and_requested":self.floors,"first_verification_error":self.first_error,
                "attempt":self.attempt, "proof_hits":self.proof_hits, "cross_visit_proof_hits":self.cross_visit_proof_hits, "receipt_reads":self.receipts.reads,
                "receipt_reads_from_previous_attempt":self.receipts.repeated,
                "receipt_lookup_sum_us":self.receipt_intervals.lookup_sum.as_micros(),
                "receipt_adapter_gets":self.receipt_intervals.adapter_gets,
                "receipt_adapter_sum_us":self.receipt_intervals.adapter_sum.as_micros(),
                "receipt_active_us":self.receipt_intervals.elapsed.as_micros(),
                "receipt_completed":self.receipt_intervals.completed,
                "receipt_cancelled":self.receipt_intervals.cancelled,
                "receipt_outstanding":self.receipt_intervals.active,
                "historical_cut_reads":self.cuts.reads,
                "verified_historical_memberships":self.verified_historical_memberships,
                "historical_membership_peak":self.peak_memberships,
                "historical_permit_wait_sum_us":self.membership_permit_wait_sum.as_micros(),
                "historical_permit_wait_max_us":self.membership_permit_wait_max.as_micros(),
                "historical_permit_cancellations":self.membership_permit_cancellations,
                "completed_membership_tags":self.completed_memberships,
                "membership_spans":self.membership_spans, "dropped_spans":self.dropped_spans,
                "historical_cut_reads_from_previous_attempt":self.cuts.repeated,
            })
        );
    }
}

pub(super) fn compaction_attempt(attempt: usize) {
    let _ = TRACE.try_with(|trace| {
        let mut state = trace.compaction.borrow_mut();
        if let Some(reads) = state.as_mut() {
            reads.emit(trace.provider.scope_id());
            reads.receipts.advance();
            reads.receipt_intervals = ReceiptIntervals::default();
            reads.cuts.advance();
            reads.proof_hits = 0;
            reads.cross_visit_proof_hits = 0;
            reads.verified_historical_memberships = 0;
            reads.active_memberships = 0;
            reads.peak_memberships = 0;
            reads.membership_permit_wait_sum = Duration::ZERO;
            reads.membership_permit_wait_max = Duration::ZERO;
            reads.membership_permit_cancellations = 0;
            reads.completed_memberships.clear();
            reads.membership_spans.clear();
            reads.dropped_spans = 0;
            reads.floors = None;
            reads.first_error = None;
            reads.attempt = attempt;
            reads.window = Default::default();
        } else {
            *state = Some(Box::default());
        }
        state.as_mut().unwrap().window.started_us = LOCK_CLOCK.elapsed().as_micros() as u64;
    });
}

/// Time a compaction load on the same monotonic clock as publication mutex spans.
pub(super) async fn compaction_load<T>(
    phase: &'static str,
    load: impl Future<Output = Result<T>>,
) -> Result<T> {
    let Ok(provider) = TRACE.try_with(|trace| trace.provider.clone()) else {
        return load.await;
    };
    let calls = || {
        [
            provider.totals(ProviderCall::ConditionalRead).0,
            provider.totals(ProviderCall::ImmutableRead).0,
        ]
    };
    let before = calls();
    let start = LOCK_CLOCK.elapsed().as_micros();
    let result = load.await;
    let end = LOCK_CLOCK.elapsed().as_micros();
    let after = calls();
    eprintln!(
        "{}",
        json!({"event":"compaction_load_timing","root_scope_id":provider.scope_id(),
        "phase":phase,"start_us":start,"end_us":end,"ok":result.is_ok(),
        "conditional_gets":after[0]-before[0],"immutable_gets":after[1]-before[1]})
    );
    result
}

pub(super) fn compaction_floors(current: u64, requested: u64) {
    let _ = TRACE.try_with(|trace| {
        if let Some(state) = trace.compaction.borrow_mut().as_mut() {
            state.floors = Some((current, requested));
        }
    });
}

fn error_cause(error: &crate::CommitError) -> &'static str {
    use crate::CommitError;
    match error {
        CommitError::Object(StoreError::Capacity(reason)) | CommitError::Capacity(reason)
            if reason == "storage pending operation limit" =>
        {
            "immutable_pending"
        }
        CommitError::Object(StoreError::Capacity(reason))
            if reason == "object coordination operations" =>
        {
            "conditional_admission"
        }
        CommitError::Object(StoreError::Capacity(reason)) if reason == "encryption CPU tasks" => {
            "envelope_cpu"
        }
        CommitError::Capacity(reason) if reason == super::slots::HISTORICAL_MEMBERSHIP_DEADLINE => {
            "historical_membership_deadline"
        }
        CommitError::Capacity(reason) if reason == crate::COMPACTION_OWNER_DEADLINE => {
            "compaction_owner_deadline"
        }
        CommitError::Capacity(reason) if reason == crate::SLOT_CONTROL_CONTENTION => {
            "slot_control_contention"
        }
        CommitError::Capacity(reason) if reason == crate::state::WAL_TICKET_RESERVED => {
            "wal_ticket_reserved"
        }
        CommitError::Capacity(reason) if reason == crate::state::PENDING_RETIREMENT_CAPACITY => {
            "pending_retirement_tickets"
        }
        CommitError::Capacity(reason)
            if matches!(
                reason.as_str(),
                super::slots::ROOT_READ_BYTES | super::slots::ROOT_WRITE_BYTES
            ) =>
        {
            "lifecycle_root_bytes"
        }
        CommitError::Capacity(reason) if reason == super::slots::RETIREMENT_PAGE_BUDGET => {
            "retirement_page_budget"
        }
        CommitError::Object(StoreError::Capacity(_)) | CommitError::Capacity(_) => "capacity",
        CommitError::Corrupt(_) | CommitError::Object(StoreError::Corrupt(_)) => "corrupt",
        CommitError::GenerationConflict => "generation_conflict",
        CommitError::Fenced => "fenced",
        CommitError::LeaseExpired => "expired",
        CommitError::RecoveryProtected => "recovery_protected",
        CommitError::UnknownOutcome | CommitError::Object(StoreError::UnknownOutcome) => {
            "unknown_outcome"
        }
        _ => "other",
    }
}

pub(super) fn verification_error(stage: &'static str, error: &crate::CommitError) {
    let _ = TRACE.try_with(|trace| {
        if let Some(state) = trace.compaction.borrow_mut().as_mut() {
            let cause = error_cause(error);
            state.first_error.get_or_insert((stage, cause));
        }
    });
}

#[derive(Default)]
struct ReceiptIntervals {
    lookup_sum: Duration,
    adapter_sum: Duration,
    adapter_gets: usize,
    active: usize,
    since: Option<Instant>,
    elapsed: Duration,
    completed: usize,
    cancelled: usize,
}

struct ReceiptInterval {
    started: Instant,
    completed: bool,
}

fn record_receipt_get(elapsed: Duration) {
    TRACE.with(|trace| {
        if let Some(reads) = trace.compaction.borrow_mut().as_mut() {
            reads.receipt_intervals.adapter_sum += elapsed;
            reads.receipt_intervals.adapter_gets += 1;
        }
    });
}

impl Drop for ReceiptInterval {
    fn drop(&mut self) {
        let _ = TRACE.try_with(|trace| {
            if let Some(reads) = trace.compaction.borrow_mut().as_mut() {
                let spans = &mut reads.receipt_intervals;
                spans.active -= 1;
                spans.lookup_sum += self.started.elapsed();
                if self.completed {
                    spans.completed += 1;
                } else {
                    spans.cancelled += 1;
                }
                if spans.active == 0 {
                    spans.elapsed += spans
                        .since
                        .take()
                        .expect("active receipt interval")
                        .elapsed();
                }
            }
        });
    }
}

pub(super) async fn compaction_receipt_read<T>(identity: &str, read: impl Future<Output = T>) -> T {
    let mut interval = TRACE
        .try_with(|trace| {
            let mut state = trace.compaction.borrow_mut();
            let reads = state.as_mut()?;
            reads.receipts.record(identity);
            let spans = &mut reads.receipt_intervals;
            if spans.active == 0 {
                spans.since = Some(Instant::now());
            }
            spans.active += 1;
            Some(ReceiptInterval {
                started: Instant::now(),
                completed: false,
            })
        })
        .ok()
        .flatten();
    let Some(span) = &mut interval else {
        return read.await;
    };
    let result =
        s3v_objstore::provider_timing::observe_conditional_reads(record_receipt_get, read).await;
    span.completed = true;
    result
}

pub(super) fn compaction_proof_hit(cross_visit: bool) {
    let _ = TRACE.try_with(|trace| {
        if let Some(reads) = trace.compaction.borrow_mut().as_mut() {
            reads.proof_hits += 1;
            reads.cross_visit_proof_hits += usize::from(cross_visit);
        }
    });
}

pub(super) struct MembershipPermitWait {
    started: Instant,
    cancelled: bool,
}

impl MembershipPermitWait {
    pub(super) fn start() -> Option<Self> {
        TRACE
            .try_with(|_| Self {
                started: Instant::now(),
                cancelled: true,
            })
            .ok()
    }

    pub(super) fn granted(mut self) {
        self.cancelled = false;
    }
}

impl Drop for MembershipPermitWait {
    fn drop(&mut self) {
        let _ = TRACE.try_with(|trace| {
            if let Some(reads) = trace.compaction.borrow_mut().as_mut() {
                let elapsed = self.started.elapsed();
                reads.membership_permit_wait_sum += elapsed;
                reads.membership_permit_wait_max = reads.membership_permit_wait_max.max(elapsed);
                reads.membership_permit_cancellations += usize::from(self.cancelled);
            }
        });
    }
}

// Trace-only identities. Never use these process-local hashes to authorize proof reuse.
pub(super) struct MembershipSpan {
    tag: u64,
    start_us: u64,
    outcome: &'static str,
}

impl MembershipSpan {
    pub(super) fn start(slot: &s3v_proto::ObjectRef, cut: &s3v_proto::ObjectRef) -> Option<Self> {
        static HASHER: LazyLock<RandomState> = LazyLock::new(RandomState::new);
        TRACE
            .try_with(|trace| {
                let mut compaction = trace.compaction.borrow_mut();
                let reads = compaction.as_mut()?;
                reads.active_memberships += 1;
                reads.peak_memberships = reads.peak_memberships.max(reads.active_memberships);
                Some(Self {
                    tag: HASHER.hash_one((
                        &slot.key,
                        &slot.sha256,
                        slot.bytes,
                        &cut.key,
                        &cut.sha256,
                        cut.bytes,
                    )),
                    start_us: trace.started.elapsed().as_micros() as u64,
                    outcome: "cancelled",
                })
            })
            .ok()
            .flatten()
    }

    pub(super) fn finish(mut self, success: bool) {
        self.outcome = if success { "verified" } else { "error" };
    }
}

impl Drop for MembershipSpan {
    fn drop(&mut self) {
        let _ = TRACE.try_with(|trace| {
            let end_us = trace.started.elapsed().as_micros() as u64;
            if let Some(reads) = trace.compaction.borrow_mut().as_mut() {
                reads.active_memberships -= 1;
                if self.outcome == "verified" {
                    reads.verified_historical_memberships += 1;
                    reads.completed_memberships.push(self.tag);
                }
                if reads.membership_spans.len() < 1024 {
                    reads
                        .membership_spans
                        .push((self.tag, self.start_us, end_us, self.outcome));
                } else {
                    reads.dropped_spans += 1;
                }
            }
        });
    }
}

pub(super) fn historical_cut_read(identity: &str) {
    let _ = TRACE.try_with(|trace| {
        if let Some(reads) = trace.compaction.borrow_mut().as_mut() {
            reads.cuts.record(identity);
        }
    });
}

struct Trace {
    retirement_visit_id: Option<u64>,
    compaction: RefCell<Option<Box<CompactionReads>>>,
    operation: Operation,
    started: Instant,
    provider: Arc<ProviderTiming>,
    publication_wait: Cell<Duration>,
    tenure_wait: Cell<Duration>,
    cas_attempts: Cell<u32>,
    conflicts: Cell<u32>,
    retry_started: Cell<Option<Instant>>,
    backoff: Cell<Duration>,
    update_stage: Cell<Option<&'static str>>,
    reselect_reason: Cell<Option<&'static str>>,
    outcome: Cell<&'static str>,
    error_cause: Cell<Option<&'static str>>,
}

impl Drop for Trace {
    fn drop(&mut self) {
        let end = Instant::now();
        if let Some(reads) = self.compaction.get_mut() {
            reads.emit(self.provider.scope_id());
        }
        let retry = self
            .retry_started
            .get()
            .map_or(Duration::ZERO, |started| end - started);
        let unix_time_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .ok()
            .map(|time| time.as_millis());
        eprintln!(
            "{}",
            json!({
                "api_version": 1,
                "event": "root_cas_timing",
                "publication_id": self.provider.publication_id(),
                "publication_scope_id": self.provider.publication_scope_id(),
                "root_scope_id": self.provider.scope_id(),
                "operation": self.operation.label(),
                "retirement_visit_id": self.retirement_visit_id,
                "failed_update_stage": self.update_stage.get(),
                "error_cause": self.error_cause.get(),
                "outcome": self.outcome.get(),
                "reselect_reason": self.reselect_reason.get(),
                "unix_time_ms": unix_time_ms,
                "elapsed_us": (end - self.started).as_micros(),
                "publication_lock_wait_us": self.publication_wait.get().as_micros(),
                "tenure_lock_wait_us": self.tenure_wait.get().as_micros(),
                "cas_attempts": self.cas_attempts.get(),
                "conflicts": self.conflicts.get(),
                "retry_elapsed_us": retry.as_micros(),
                "retry_backoff_us": self.backoff.get().as_micros(),
                "immutable_write_lock": self.provider.immutable_write_lock_totals(),
                "provider": provider_json(&self.provider),
            }),
        );
    }
}

static ENABLED: LazyLock<bool> =
    LazyLock::new(|| std::env::var("S3SEARCH_ROOT_CAS_TRACE").as_deref() == Ok("1"));

pub(super) fn enabled() -> bool {
    *ENABLED
}

pub(super) async fn run<T>(
    operation: Operation,
    future: impl Future<Output = Result<T>>,
) -> Result<T> {
    if !enabled() {
        return future.await;
    }
    // Keep the operation future out of the nested task-local frames. The
    // untraced path still polls directly and allocates no timing state.
    run_traced(operation, Box::pin(future)).await
}

async fn run_traced<T>(operation: Operation, future: impl Future<Output = Result<T>>) -> Result<T> {
    let provider = ProviderTiming::for_root(operation.label());
    let trace = Trace {
        retirement_visit_id: s3v_objstore::retirement_visit_id(),
        compaction: RefCell::default(),
        operation,
        started: Instant::now(),
        provider: provider.clone(),
        publication_wait: Cell::default(),
        tenure_wait: Cell::default(),
        cas_attempts: Cell::default(),
        conflicts: Cell::default(),
        retry_started: Cell::default(),
        backoff: Cell::default(),
        update_stage: Cell::default(),
        reselect_reason: Cell::default(),
        outcome: Cell::new("cancelled"),
        error_cause: Cell::default(),
    };
    TRACE
        .scope(trace, async move {
            let result = provider
                .scope(async move {
                    match operation {
                        Operation::AppendSelection => {
                            phase(PublicationStage::RootPublication, future).await
                        }
                        _ => future.await,
                    }
                })
                .await;
            TRACE.with(|trace| {
                if let Err(error) = &result {
                    trace.error_cause.set(Some(error_cause(error)));
                    trace.outcome.set("error");
                } else if trace.outcome.get() == "cancelled" {
                    trace.outcome.set("complete");
                }
            });
            result
        })
        .await
}

/// Emitted after the new claim wins its exact Root update.
pub(super) fn compaction_generation_takeover(
    previous: Option<u64>,
    current: Option<u64>,
    remaining_at_read_ms: u64,
) {
    eprintln!(
        "{}",
        json!({"event":"compaction_generation_takeover", "api_version":1,
        "previous_generation":previous, "current_generation":current, "remaining_at_read_ms":remaining_at_read_ms})
    );
}

pub(super) fn checkpoint_failure_claim(token: &s3v_proto::JobToken) {
    let _ = TRACE.try_with(|trace| {
        eprintln!(
            "{}",
            json!({"event": "checkpoint_failure_claim", "root_scope_id": trace.provider.scope_id(),
                   "index": &token.index, "job_id": &token.job_id, "epoch": token.epoch})
        );
    });
}

pub(super) fn retirement_claim(id: &s3v_proto::IndexId, stage: &'static str, revision: u64) {
    if enabled() {
        eprintln!(
            "{}",
            json!({"event":"retirement_claim","retirement_visit_id":s3v_objstore::retirement_visit_id(),
            "root_scope_id":TRACE.try_with(|trace| trace.provider.scope_id()).ok(),"stage":stage,"index":id,"revision":revision,
            "unix_time_ms":SystemTime::now().duration_since(UNIX_EPOCH).ok().map(|d| d.as_millis())})
        );
    }
}

fn index_tag(id: &s3v_proto::IndexId) -> u64 {
    static HASHER: LazyLock<RandomState> = LazyLock::new(RandomState::new);
    HASHER.hash_one((&id.tenant, &id.index))
}

/// Sample a bounded aggregate from a rejected Root only while a Root trace is active.
pub(super) fn oversized_root(report: impl FnOnce() -> Option<serde_json::Value>) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT_SAMPLE_MS: AtomicU64 = AtomicU64::new(0);
    let _ = TRACE.try_with(|trace| {
        let now = LOCK_CLOCK.elapsed().as_millis() as u64;
        if NEXT_SAMPLE_MS
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
                (now >= next).then_some(now.saturating_add(5_000))
            })
            .is_ok()
        {
            eprintln!(
                "{}",
                json!({"event":"oversized_lifecycle_root", "api_version":1,
                "root_scope_id":trace.provider.scope_id(), "operation":trace.operation.label(),
                "projection":report()})
            );
        }
    });
}

pub(super) fn compaction_retry_predecessor_cas() {
    let _ = TRACE.try_with(|trace| {
        eprintln!("{}", json!({"event":"compaction_retry_predecessor_cas", "root_scope_id":trace.provider.scope_id()}));
    });
}

pub(super) fn compaction_append_link(decoded_bytes: usize, verified: bool) {
    let _ = TRACE.try_with(|trace| {
        eprintln!(
            "{}",
            json!({"event":"compaction_append_link", "root_scope_id":trace.provider.scope_id(),
            "decoded_bytes":decoded_bytes, "verified":verified})
        );
    });
}

// The next selected revision of this same index is the first update that made
// this base stale. Missing successor records must stay unattributed.
pub(super) fn compaction_prefix_check(
    previous: u64,
    current: u64,
    verified_members: Option<usize>,
) {
    let _ = TRACE.try_with(|trace| {
        eprintln!("{}", json!({"event":"compaction_prefix_check", "root_scope_id":trace.provider.scope_id(),
            "previous_revision":previous, "current_revision":current, "verified_members":verified_members}));
    });
}

pub(super) fn compaction_base_rejected(id: &s3v_proto::IndexId, base_revision: u64) {
    let _ = TRACE.try_with(|trace| {
        eprintln!(
            "{}",
            json!({"event":"compaction_base_rejected", "api_version":1,
                "root_scope_id":trace.provider.scope_id(), "index_tag":index_tag(id),
                "base_revision":base_revision})
        );
    });
}

/// Count membership only after the control CAS succeeds. Opaque index tags
/// distinguish concurrently maintained indexes within this diagnostic process.
pub(super) fn cut_selected(
    id: &s3v_proto::IndexId,
    revision: u64,
    cursor: u64,
    floor: u64,
    watermark: u64,
    before: usize,
    after: usize,
) {
    eprintln!(
        "{}",
        json!({
            "event": "selected_cut_capacity", "index_tag": index_tag(id),
            "revision": revision, "cursor": cursor, "floor": floor, "watermark": watermark,
            "before": before, "after": after, "limit": s3v_proto::control::MAX_CUT_MEMBERS,
            "operation": TRACE.try_with(|trace| trace.operation.label()).ok(),
            "unix_time_ms": SystemTime::now().duration_since(UNIX_EPOCH).ok().map(|d| d.as_millis()),
        })
    );
}

#[derive(Default, serde::Serialize)]
struct TicketCounts {
    selected: usize,
    completed: usize,
    selected_complete: usize,
    selected_objects: usize,
    selected_generation_refs: usize,
}

#[derive(Default)]
pub(super) struct TicketTransitions {
    wal_compaction: TicketCounts,
    manifests: TicketCounts,
}

impl TicketTransitions {
    pub(super) fn between(
        before: &crate::IndexState,
        after: &std::collections::BTreeMap<String, crate::StoredTicket>,
    ) -> Self {
        let mut transitions = Self::default();
        for (id, stored) in after {
            let ticket = &stored.ticket;
            let previous = before.tickets.get(id);
            // A restored terminal archive can re-enter the in-memory map.
            // Its creation revision precedes this transition.
            let new = previous.is_none() && ticket.revision > before.revision;
            let completed =
                ticket.completed && (new || previous.is_some_and(|prior| !prior.ticket.completed));
            let counts = match ticket.kind {
                s3v_proto::RetirementKind::WalCompaction => &mut transitions.wal_compaction,
                s3v_proto::RetirementKind::Manifests => &mut transitions.manifests,
            };
            if new {
                counts.selected += 1;
                counts.selected_objects += ticket.objects.len();
                counts.selected_generation_refs += ticket.generations.len();
            }
            counts.completed += usize::from(completed);
            counts.selected_complete += usize::from(new && completed);
        }
        transitions
    }

    pub(super) fn emit(self, id: &s3v_proto::IndexId, lifecycle_revision: u64) {
        if self.wal_compaction.selected
            + self.wal_compaction.completed
            + self.manifests.selected
            + self.manifests.completed
            == 0
        {
            return;
        }
        eprintln!(
            "{}",
            json!({
                "event":"selected_retirement_tickets", "api_version":1, "lifecycle_revision":lifecycle_revision,
                "root_scope_id": TRACE.try_with(|trace| trace.provider.scope_id()).ok(),
                "index_tag": index_tag(id),
                "unix_time_ms":SystemTime::now().duration_since(UNIX_EPOCH).ok().map(|t| t.as_millis()),
                "wal_compaction": self.wal_compaction, "manifests": self.manifests
            })
        );
    }
}

pub(super) fn append_selection_failed(stage: &'static str) {
    let _ = TRACE.try_with(|trace| {
        if matches!(trace.operation, Operation::AppendSelection) {
            trace.update_stage.set(Some(stage));
        }
    });
}

pub(super) fn update_failed(stage: &'static str) {
    let _ = TRACE.try_with(|trace| trace.update_stage.set(Some(stage)));
}

// A shared clock and an opaque runtime/index identity permit interval joins
// across tasks, including a compaction retry that switches lock strategies.
static LOCK_CLOCK: LazyLock<Instant> = LazyLock::new(Instant::now);
static LOCK_TAGS: LazyLock<RandomState> = LazyLock::new(RandomState::new);

struct PublicationLockSpan {
    tag: u64,
    owner: &'static str,
    scope: u64,
    started_us: u128,
    entered_us: u128,
}

pub(super) struct PublicationGuard<T> {
    guard: Option<T>,
    span: Option<PublicationLockSpan>,
}

impl<T> Drop for PublicationGuard<T> {
    fn drop(&mut self) {
        let ended = self.span.as_ref().map(|_| LOCK_CLOCK.elapsed().as_micros());
        drop(self.guard.take());
        if let (Some(span), Some(end_us)) = (&self.span, ended) {
            eprintln!(
                "{}",
                json!({
                    "event": "publication_mutex_interval", "tag": span.tag, "owner": span.owner,
                    "root_scope_id": span.scope, "start_us": span.started_us,
                    "entered_us": span.entered_us, "end_us": end_us,
                })
            );
        }
    }
}

pub(super) async fn publication_guard<T>(
    table: usize,
    id: &s3v_proto::IndexId,
    owner: &'static str,
    future: impl Future<Output = T>,
) -> PublicationGuard<T> {
    let mut span = TRACE
        .try_with(|trace| PublicationLockSpan {
            tag: LOCK_TAGS.hash_one((table, &id.tenant, &id.index)),
            owner,
            scope: trace.provider.scope_id(),
            started_us: LOCK_CLOCK.elapsed().as_micros(),
            entered_us: 0,
        })
        .ok();
    let guard = wait_for_lock(future, false).await;
    if let Some(s) = &mut span {
        s.entered_us = LOCK_CLOCK.elapsed().as_micros();
    }
    PublicationGuard {
        guard: Some(guard),
        span,
    }
}

pub(super) async fn wait_for_lock<T>(future: impl Future<Output = T>, tenure: bool) -> T {
    let timer = TRACE
        .try_with(|_| Instant::now())
        .ok()
        .map(|start| LockWait { start, tenure });
    let output = future.await;
    drop(timer);
    output
}

struct LockWait {
    start: Instant,
    tenure: bool,
}

impl Drop for LockWait {
    fn drop(&mut self) {
        let _ = TRACE.try_with(|trace| {
            let wait = if self.tenure {
                &trace.tenure_wait
            } else {
                &trace.publication_wait
            };
            wait.set(wait.get() + self.start.elapsed());
        });
    }
}

pub(super) fn cas_attempt() {
    let _ = TRACE.try_with(|trace| trace.cas_attempts.set(trace.cas_attempts.get() + 1));
}

pub(super) fn conflict() {
    let _ = TRACE.try_with(|trace| trace.conflicts.set(trace.conflicts.get() + 1));
}

pub(super) fn retry() {
    let _ = TRACE.try_with(|trace| {
        if trace.retry_started.get().is_none() {
            trace.retry_started.set(Some(Instant::now()));
        }
    });
}

pub(super) async fn backoff(duration: Duration) {
    let started = TRACE.try_with(|_| Instant::now()).ok();
    tokio::time::sleep(duration).await;
    if let Some(started) = started {
        TRACE.with(|trace| trace.backoff.set(trace.backoff.get() + started.elapsed()));
    }
}

pub(super) fn append_refresh_identity_rejected(reason: &'static str, encoded_bytes: u64) {
    let _ = TRACE.try_with(|trace| {
        eprintln!("{}", json!({"event":"append_refresh_identity_rejected", "root_scope_id":trace.provider.scope_id(),
            "reason":reason, "encoded_bytes":encoded_bytes}));
    });
}

pub(super) fn reselect_reason(reason: &'static str) {
    let _ = TRACE.try_with(|trace| trace.reselect_reason.set(Some(reason)));
}

pub(super) fn reselect() {
    let _ = TRACE.try_with(|trace| trace.outcome.set("reselect"));
}

#[cfg(test)]
mod tests {
    use super::*;
    use s3v_objstore::provider_timing::{current_transport_context, publication_scope};

    #[test]
    fn retirement_capacity_causes_are_distinct() {
        for (reason, cause) in [
            (
                crate::state::PENDING_RETIREMENT_CAPACITY,
                "pending_retirement_tickets",
            ),
            (super::super::slots::ROOT_READ_BYTES, "lifecycle_root_bytes"),
            (
                super::super::slots::ROOT_WRITE_BYTES,
                "lifecycle_root_bytes",
            ),
            (
                super::super::slots::RETIREMENT_PAGE_BUDGET,
                "retirement_page_budget",
            ),
            ("other capacity", "capacity"),
        ] {
            assert_eq!(
                error_cause(&crate::CommitError::Capacity(reason.into())),
                cause
            );
        }
    }

    #[test]
    fn retirement_transitions_separate_pending_completions_empty_tickets_and_replays() {
        use s3v_proto::{IndexId, IndexSchema, Metric, RetirementKind, RetirementTicket};
        let mut before = crate::IndexState::new(
            IndexSchema {
                version: s3v_proto::FORMAT_VERSION,
                dimension: 2,
                metric: Metric::Euclidean,
            },
            false,
        );
        before.revision = 7;
        let ticket = |id: &str, kind, revision, completed| crate::StoredTicket {
            fingerprint: String::new(),
            not_before_ms: 123,
            ticket: RetirementTicket {
                index: IndexId {
                    tenant: "tenant".into(),
                    index: "index".into(),
                },
                ticket_id: id.into(),
                kind,
                revision,
                completed,
                next_object: 0,
                objects: Vec::new(),
                generations: Vec::new(),
                wal_floor: 0,
            },
        };
        use RetirementKind::{Manifests, WalCompaction};
        before.tickets.insert(
            "finishing".into(),
            ticket("finishing", WalCompaction, 6, false),
        );
        let mut after = before.tickets.clone();
        after.get_mut("finishing").unwrap().ticket.completed = true;
        after.insert("empty".into(), ticket("empty", WalCompaction, 8, true));
        after.insert("new".into(), ticket("new", Manifests, 8, false));
        after.get_mut("new").unwrap().ticket.generations = vec![2, 3];
        after.insert("replay".into(), ticket("replay", Manifests, 2, true));
        let changes = TicketTransitions::between(&before, &after);
        assert_eq!(
            serde_json::to_value(changes.wal_compaction).unwrap(),
            json!({
                "selected":1,"completed":2,"selected_complete":1,"selected_objects":0,"selected_generation_refs":0
            })
        );
        assert_eq!(
            serde_json::to_value(changes.manifests).unwrap(),
            json!({
                "selected":1,"completed":0,"selected_complete":0,"selected_objects":0,"selected_generation_refs":2
            })
        );
        before.tickets = after.clone();
        before.revision = 8;
        let object = s3v_proto::ObjectRef {
            key: "a".into(),
            sha256: "b".repeat(64),
            bytes: 1,
        };
        let live = before.tickets.get_mut("new").unwrap();
        live.ticket.objects = vec![object.clone(), object];
        live.ticket.next_object = 1;
        let before_grace = crate::RetirementInventory::from_state(&before, 122);
        assert_eq!(before_grace.wal_compaction.pending, 0);
        assert_eq!(before_grace.manifests.grace, 1);
        assert_eq!(before_grace.manifests.eligible, 0);
        assert_eq!(before_grace.manifests.in_progress, 1);
        assert_eq!(before_grace.manifests.objects_remaining, 1);
        assert_eq!(
            crate::RetirementInventory::from_state(&before, 123)
                .manifests
                .eligible,
            1
        );
        before.tickets.get_mut("new").unwrap().not_before_ms = u64::MAX;
        assert_eq!(
            crate::RetirementInventory::from_state(&before, 123)
                .manifests
                .uninitialized,
            1
        );
        // Archive eviction and re-observation do not complete anything.
        after.remove("finishing");
        let replay = TicketTransitions::between(&before, &after);
        assert_eq!(
            replay.wal_compaction.completed + replay.manifests.completed,
            0
        );
        assert_eq!(
            replay.wal_compaction.selected + replay.manifests.selected,
            0
        );
    }

    #[tokio::test]
    async fn retirement_visits_isolate_claim_selection_and_release_roots() {
        let rendezvous = tokio::sync::Barrier::new(2);
        let visit = || {
            s3v_objstore::trace_retirement_visit(async {
                let visit_id = s3v_objstore::retirement_visit_id().unwrap();
                rendezvous.wait().await;
                let mut roots = HashSet::new();
                for operation in [
                    Operation::CompactionClaimAcquire,
                    Operation::CompactionSelection,
                    Operation::CompactionClaimRelease,
                ] {
                    let result = run_traced(operation, async {
                        TRACE.with(|trace| {
                            assert_eq!(trace.retirement_visit_id, Some(visit_id));
                            assert_eq!(trace.operation.label(), operation.label());
                            assert!(roots.insert(trace.provider.scope_id()));
                        });
                        if matches!(operation, Operation::CompactionSelection) {
                            Err(crate::CommitError::GenerationConflict)
                        } else {
                            Ok(())
                        }
                    })
                    .await;
                    if matches!(operation, Operation::CompactionSelection) {
                        assert!(matches!(
                            result,
                            Err(crate::CommitError::GenerationConflict)
                        ));
                    } else {
                        result.unwrap();
                    }
                }
                (visit_id, roots)
            })
        };
        let (left, right) = tokio::join!(visit(), visit());
        assert_ne!(left.0, right.0);
        assert!(left.1.is_disjoint(&right.1));
        assert_eq!(s3v_objstore::retirement_visit_id(), None);
    }

    #[tokio::test]
    async fn root_scope_inherits_only_its_publication_context() {
        publication_scope(true, "synthetic-publication-01", None, async {
            let outer = current_transport_context();
            assert_eq!(outer.root_operation, None);
            let (root_id, publication_id) = run_traced(Operation::AppendSelection, async {
                let context = current_transport_context();
                assert_eq!(context.root_operation, Some("append_selection"));
                assert_eq!(context.publication_scope_id, outer.publication_scope_id);
                assert_ne!(context.scope_id, outer.scope_id);
                Ok::<_, crate::CommitError>((
                    context.scope_id.unwrap(),
                    context.publication_scope_id.unwrap(),
                ))
            })
            .await
            .unwrap();
            assert_ne!(root_id, outer.scope_id.unwrap());
            assert_eq!(publication_id, outer.publication_scope_id.unwrap());
            assert_eq!(current_transport_context(), outer);
            outer
        })
        .await;
        assert_eq!(current_transport_context(), Default::default());
    }

    fn retain_stage_event(event: PublicationEvent) {
        if !event.id.starts_with("root-stage-unit-") {
            return;
        }
        let mut events = EVENTS.lock().unwrap();
        if events.len() == 4 {
            events.remove(0);
        }
        events.push(event);
    }

    static EVENTS: std::sync::Mutex<Vec<PublicationEvent>> = std::sync::Mutex::new(Vec::new());

    #[tokio::test]
    async fn canceled_root_stage_is_not_an_acknowledgment_or_definite_failure() {
        let publication = s3v_objstore::provider_timing::publication_scope(
            true,
            "root-stage-unit-cancel",
            Some(retain_stage_event),
            async {
                publication_phase(PublicationStage::SlotSeal, async {
                    Ok::<(), crate::CommitError>(())
                })
                .await
                .unwrap();
                run_traced(Operation::AppendSelection, async {
                    std::future::pending::<crate::Result<()>>().await
                })
                .await
            },
        );
        let mut publication = Box::pin(publication);
        assert!(futures::poll!(&mut publication).is_pending());
        drop(publication);

        let mut events = EVENTS.lock().unwrap();
        let index = events
            .iter()
            .position(|event| event.id.as_ref() == "root-stage-unit-cancel")
            .unwrap();
        let event = events.remove(index);
        assert_eq!(event.status, None);
        assert_eq!(event.stages.len(), 2);
        assert_eq!(event.stages[0].stage, PublicationStage::SlotSeal);
        assert_eq!(event.stages[0].outcome, "complete");
        assert_eq!(event.stages[0].root_scope_id, None);
        assert_eq!(event.stages[1].stage, PublicationStage::RootPublication);
        assert_eq!(event.stages[1].outcome, "cancelled");
        assert_eq!(event.stages[1].root_operation, Some("append_selection"));
        assert!(event.stages[1].root_scope_id.is_some());
        assert_ne!(event.stages[1].root_scope_id, Some(event.scope_id));
        assert_eq!(
            serde_json::to_value(&event.stages[1]).unwrap()["root_operation"],
            "append_selection"
        );
    }

    #[tokio::test]
    async fn error_reporting_does_not_change_an_applied_step_to_a_caller_result() {
        s3v_objstore::provider_timing::publication_scope(
            true,
            "root-stage-unit-error",
            Some(retain_stage_event),
            async {
                phase(PublicationStage::TerminalReceipt, async {
                    Err::<(), _>(crate::CommitError::UnknownOutcome)
                })
                .await
                .unwrap_err();
                s3v_objstore::provider_timing::complete_publication(503);
            },
        )
        .await;
        let mut events = EVENTS.lock().unwrap();
        let index = events
            .iter()
            .position(|event| event.id.as_ref() == "root-stage-unit-error")
            .unwrap();
        let event = events.remove(index);
        assert_eq!(event.status, Some(503));
        assert_eq!(event.stages.len(), 1);
        assert_eq!(event.stages[0].stage, PublicationStage::TerminalReceipt);
        assert_eq!(event.stages[0].outcome, "unknown");
    }

    #[tokio::test]
    async fn sealed_cut_trace_distinguishes_immutable_refusal_from_other_capacity() {
        let id = "root-stage-unit-sealed-cut";
        s3v_objstore::provider_timing::publication_scope(
            true,
            id,
            Some(retain_stage_event),
            async {
                for reason in ["storage pending operation limit", "different limit"] {
                    phase(PublicationStage::SealedCut, async {
                        Err::<(), _>(crate::CommitError::Object(StoreError::Capacity(
                            reason.into(),
                        )))
                    })
                    .await
                    .unwrap_err();
                }
            },
        )
        .await;
        let mut events = EVENTS.lock().unwrap();
        let index = events.iter().position(|e| e.id.as_ref() == id).unwrap();
        let event = events.remove(index);
        assert_eq!(
            event.stages.iter().map(|s| s.outcome).collect::<Vec<_>>(),
            ["immutable_pending", "error"]
        );
    }

    #[tokio::test]
    async fn committing_and_selection_traces_distinguish_cpu_and_coordination_refusals() {
        let id = "root-stage-unit-capacity";
        s3v_objstore::provider_timing::publication_scope(
            true,
            id,
            Some(retain_stage_event),
            async {
                for stage in [
                    PublicationStage::CommittingRecord,
                    PublicationStage::RootPublication,
                ] {
                    for reason in ["encryption CPU tasks", "object coordination operations"] {
                        phase(stage, async {
                            Err::<(), _>(crate::CommitError::Object(StoreError::Capacity(
                                reason.into(),
                            )))
                        })
                        .await
                        .unwrap_err();
                    }
                }
            },
        )
        .await;
        let mut events = EVENTS.lock().unwrap();
        let index = events.iter().position(|e| e.id.as_ref() == id).unwrap();
        let event = events.remove(index);
        assert_eq!(
            event.stages.iter().map(|s| s.outcome).collect::<Vec<_>>(),
            [
                "envelope_cpu",
                "conditional_admission",
                "envelope_cpu",
                "conditional_admission"
            ]
        );
    }

    #[tokio::test]
    async fn stage_records_are_bounded_and_report_discarded_invocations() {
        s3v_objstore::provider_timing::publication_scope(
            true,
            "root-stage-unit-cap",
            Some(retain_stage_event),
            async {
                for _ in 0..130 {
                    publication_phase(PublicationStage::PlannedRecord, async {
                        Ok::<(), crate::CommitError>(())
                    })
                    .await
                    .unwrap();
                }
            },
        )
        .await;
        let mut events = EVENTS.lock().unwrap();
        let index = events
            .iter()
            .position(|event| event.id.as_ref() == "root-stage-unit-cap")
            .unwrap();
        let event = events.remove(index);
        assert_eq!(event.stages.len(), 128);
        assert!(
            event
                .stages
                .iter()
                .all(|stage| stage.root_scope_id.is_none())
        );
        assert_eq!(event.dropped_stages, 2);
        assert!(
            event
                .stages
                .windows(2)
                .all(|pair| pair[0].started_us <= pair[1].started_us)
        );
        assert_eq!(
            event
                .stages
                .iter()
                .map(|stage| stage.stage_id)
                .collect::<std::collections::BTreeSet<_>>()
                .len(),
            128
        );
        assert!(event.stages.iter().all(|stage| stage.outcome == "complete"));
    }

    #[tokio::test]
    async fn maintenance_root_has_no_publication_identity() {
        run_traced(Operation::Cleanup, async {
            let context = current_transport_context();
            assert_eq!(context.root_operation, Some("cleanup"));
            assert_eq!(context.publication_scope_id, None);
            Ok::<_, crate::CommitError>(())
        })
        .await
        .unwrap();
        assert_eq!(current_transport_context(), Default::default());
    }
}
