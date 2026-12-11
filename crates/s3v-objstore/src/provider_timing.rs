//! Task-local timing of calls made through native storage adapters.
use std::{
    cell::Cell,
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
    time::{Duration, Instant},
};

#[derive(Clone, Copy)]
pub enum ProviderCall {
    ConditionalRead,
    ConditionalWrite,
    ImmutableRead,
    ImmutableWrite,
}

static NEXT_SCOPE_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_STAGE_ID: AtomicU64 = AtomicU64::new(1);
const MAX_PUBLICATION_STAGES: usize = 128;

pub struct PublicationMetadata {
    pub id: Arc<str>,
    pub scope_id: u64,
    started: Instant,
    stage_invocations: AtomicU64,
    stages: Mutex<Vec<PublicationStageRecord>>,
    dropped_stages: AtomicU64,
}

/// Durable protocol steps within one write attempt, not caller-acknowledgment proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PublicationStage {
    WriterResolution,
    LegacyHeadCheck,
    CurrentControlRead,
    SelectedCutAuthentication,
    LifecycleRootRead,
    RequestRecordLookup,
    OccupiedSlotRead,
    SlotPreparation,
    SchemaRead,
    ReceiptLookup,
    QuotaPreflight,
    AppendLoad,
    SlotReservation,
    SlotSeal,
    SealedCut,
    PlannedRecord,
    MemberLocatorWrite,
    CommittingRecord,
    RootPublication,
    TerminalReceipt,
    CompactionWriterTurn,
    CommittingEncryptionRetry,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct PublicationStageRecord {
    pub stage_id: u64,
    pub stage: PublicationStage,
    pub root_operation: Option<&'static str>,
    pub root_scope_id: Option<u64>,
    pub started_us: u128,
    pub elapsed_us: u128,
    /// Completion of this step does not establish the overall write result.
    pub outcome: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub io: Option<Box<StageIo>>,
}

/// Bounded adapter-level breakdown. GET bytes are consumed body chunks;
/// PUT bytes are offered encoded payloads, including failed attempts.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct StageIo {
    pub post_watermark_slots: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub immutable_write_lock: Option<LockWaitTotals>,
    pub operations: BTreeMap<&'static str, BTreeMap<&'static str, StageOperation>>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct StageOperation {
    pub calls: u64,
    pub elapsed_us: u64,
    pub bytes: u64,
}

pub fn observe_stage_depth(depth: impl FnOnce() -> usize) {
    let _ = STAGE_IO.try_with(|io| io.lock().unwrap().post_watermark_slots = Some(depth()));
}

/// Adapter mutex acquisition. Time ends on grant or when the waiting future is dropped.
#[derive(Clone, Default, Debug, PartialEq, Eq, serde::Serialize)]
pub struct LockWaitTotals {
    pub acquired: u64,
    pub cancelled: u64,
    pub elapsed_us: u64,
}

struct LockWait {
    timing: Arc<ProviderTiming>,
    stage: Option<Arc<Mutex<StageIo>>>,
    started: Instant,
    acquired: bool,
}

impl Drop for LockWait {
    fn drop(&mut self) {
        let elapsed = self.started.elapsed().as_micros() as u64;
        let add = |counts: &mut LockWaitTotals| {
            counts.acquired += u64::from(self.acquired);
            counts.cancelled += u64::from(!self.acquired);
            counts.elapsed_us += elapsed;
        };
        self.timing
            .each_scope(|scope| add(&mut scope.immutable_write_lock.lock().unwrap()));
        if let Some(stage) = &self.stage {
            add(stage
                .lock()
                .unwrap()
                .immutable_write_lock
                .get_or_insert_with(Default::default));
        }
    }
}

pub(crate) async fn immutable_write_lock(
    lock: &tokio::sync::Mutex<()>,
) -> tokio::sync::MutexGuard<'_, ()> {
    let Ok(timing) = TIMING.try_with(Arc::clone) else {
        return lock.lock().await;
    };
    let mut wait = LockWait {
        timing,
        stage: STAGE_IO.try_with(Arc::clone).ok(),
        started: Instant::now(),
        acquired: false,
    };
    let guard = lock.lock().await;
    wait.acquired = true;
    guard
}

pub struct ProviderTiming {
    immutable_write_lock: Mutex<LockWaitTotals>,
    calls: [AtomicU64; 4],
    microseconds: [AtomicU64; 4],
    payload_bytes: [AtomicU64; 4],
    scope_id: u64,
    root_operation: Option<&'static str>,
    publication: Option<Arc<PublicationMetadata>>,
    parent: Option<Arc<Self>>,
}

/// Process-local correlation for a connector call. It carries no object names,
/// headers or provider request data and is not durable across process restarts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TransportContext {
    pub scope_id: Option<u64>,
    pub publication_scope_id: Option<u64>,
    pub root_operation: Option<&'static str>,
}

/// Whole-publication totals delivered to the optional native trace observer.
pub struct PublicationEvent {
    pub id: Arc<str>,
    pub scope_id: u64,
    pub elapsed: Duration,
    pub status: Option<u16>,
    pub timing: Arc<ProviderTiming>,
    pub stages: Vec<PublicationStageRecord>,
    pub dropped_stages: u64,
}

struct PublicationState {
    metadata: Arc<PublicationMetadata>,
    provider: Arc<ProviderTiming>,
    started: Instant,
    status: Cell<Option<u16>>,
    observer: Option<fn(PublicationEvent)>,
}

impl Drop for PublicationState {
    fn drop(&mut self) {
        if let Some(observe) = self.observer {
            let mut stages = std::mem::take(
                &mut *self
                    .metadata
                    .stages
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
            );
            stages.sort_unstable_by_key(|stage| (stage.started_us, stage.stage_id));
            observe(PublicationEvent {
                id: self.metadata.id.clone(),
                scope_id: self.metadata.scope_id,
                elapsed: self.started.elapsed(),
                status: self.status.get(),
                timing: self.provider.clone(),
                stages,
                dropped_stages: self.metadata.dropped_stages.load(Relaxed),
            });
        }
    }
}

tokio::task_local! {
    static TIMING: Arc<ProviderTiming>;
    static CONDITIONAL_READ_OBSERVER: fn(Duration);
    static PUBLICATION: PublicationState;
    static STAGE_IO: Arc<Mutex<StageIo>>;
}

/// Observe admitted conditional GETs through body consumption within one traced lookup.
/// The adapter timer ends before decryption. Concurrent sibling futures retain their own scope.
pub async fn observe_conditional_reads<T>(
    observer: fn(Duration),
    future: impl Future<Output = T>,
) -> T {
    CONDITIONAL_READ_OBSERVER.scope(observer, future).await
}

impl Default for ProviderTiming {
    fn default() -> Self {
        Self {
            immutable_write_lock: Default::default(),
            calls: Default::default(),
            microseconds: Default::default(),
            payload_bytes: Default::default(),
            scope_id: NEXT_SCOPE_ID.fetch_add(1, Relaxed),
            root_operation: None,
            publication: None,
            parent: None,
        }
    }
}

impl ProviderTiming {
    pub async fn scope<T>(self: &Arc<Self>, future: impl Future<Output = T>) -> T {
        TIMING.scope(self.clone(), future).await
    }

    /// Root timing contributes to its own scope and any enclosing publication.
    pub fn for_root(operation: &'static str) -> Arc<Self> {
        let enclosing = TIMING.try_with(Arc::clone).ok();
        let publication = PUBLICATION
            .try_with(|scope| (scope.metadata.clone(), scope.provider.clone()))
            .ok();
        let parent = match (enclosing, publication.as_ref()) {
            (_, Some((_, provider))) => Some(provider.clone()),
            (Some(enclosing), None) if enclosing.root_operation.is_some() => {
                enclosing.parent.clone()
            }
            (enclosing, None) => enclosing,
        };
        let publication = publication.map(|(metadata, _)| metadata);
        Arc::new(Self {
            immutable_write_lock: Default::default(),
            calls: Default::default(),
            microseconds: Default::default(),
            payload_bytes: Default::default(),
            scope_id: NEXT_SCOPE_ID.fetch_add(1, Relaxed),
            root_operation: Some(operation),
            publication,
            parent,
        })
    }

    pub fn scope_id(&self) -> u64 {
        self.scope_id
    }

    pub fn publication_id(&self) -> Option<&str> {
        self.publication.as_deref().map(|scope| scope.id.as_ref())
    }

    pub fn publication_scope_id(&self) -> Option<u64> {
        self.publication.as_ref().map(|scope| scope.scope_id)
    }

    pub fn immutable_write_lock_totals(&self) -> LockWaitTotals {
        self.immutable_write_lock.lock().unwrap().clone()
    }

    pub fn totals(&self, call: ProviderCall) -> (u64, u64) {
        let index = call as usize;
        (
            self.calls[index].load(Relaxed),
            self.microseconds[index].load(Relaxed),
        )
    }

    fn each_scope(&self, mut observe: impl FnMut(&Self)) {
        observe(self);
        if let Some(parent) = &self.parent {
            parent.each_scope(observe);
        }
    }

    fn observe_call(&self, call: ProviderCall) {
        self.each_scope(|timing| {
            timing.calls[call as usize].fetch_add(1, Relaxed);
        });
    }

    pub fn payload_bytes(&self, call: ProviderCall) -> u64 {
        self.payload_bytes[call as usize].load(Relaxed)
    }

    fn observe_elapsed(&self, call: ProviderCall, elapsed: Duration, bytes: u64) {
        self.each_scope(|timing| {
            timing.payload_bytes[call as usize].fetch_add(bytes, Relaxed);
            timing.microseconds[call as usize].fetch_add(elapsed.as_micros() as u64, Relaxed);
        });
    }
}

/// Scope only when the caller's opt-in diagnostics require correlation. The
/// ordinary feature-off path directly awaits the existing future, with no
/// publication metadata allocation or provider aggregation overhead.
pub async fn publication_scope<T>(
    enabled: bool,
    request_id: &str,
    observer: Option<fn(PublicationEvent)>,
    future: impl Future<Output = T>,
) -> T {
    if !enabled {
        return future.await;
    }
    let metadata = Arc::new(PublicationMetadata {
        id: Arc::from(request_id),
        scope_id: NEXT_SCOPE_ID.fetch_add(1, Relaxed),
        started: Instant::now(),
        stage_invocations: AtomicU64::new(0),
        stages: Mutex::new(Vec::new()),
        dropped_stages: AtomicU64::new(0),
    });
    let provider = Arc::new(ProviderTiming {
        immutable_write_lock: Default::default(),
        calls: Default::default(),
        microseconds: Default::default(),
        payload_bytes: Default::default(),
        scope_id: metadata.scope_id,
        root_operation: None,
        publication: Some(metadata.clone()),
        parent: None,
    });
    let started = metadata.started;
    PUBLICATION
        .scope(
            PublicationState {
                metadata,
                provider: provider.clone(),
                started,
                status: Cell::new(None),
                observer,
            },
            provider.scope(future),
        )
        .await
}

pub fn complete_publication(status: u16) {
    let _ = PUBLICATION.try_with(|scope| scope.status.set(Some(status)));
}

pub fn current_transport_context() -> TransportContext {
    if let Ok(timing) = TIMING.try_with(Arc::clone) {
        return TransportContext {
            scope_id: Some(timing.scope_id),
            publication_scope_id: timing.publication_scope_id(),
            root_operation: timing.root_operation,
        };
    }
    PUBLICATION
        .try_with(|scope| TransportContext {
            scope_id: Some(scope.metadata.scope_id),
            publication_scope_id: Some(scope.metadata.scope_id),
            root_operation: None,
        })
        .unwrap_or_default()
}

/// Record a protocol step only inside an enabled publication. Dropping the
/// future records cancellation; it does not decide whether storage applied it.
pub async fn publication_phase<T, E>(
    stage: PublicationStage,
    future: impl Future<Output = Result<T, E>>,
) -> Result<T, E> {
    publication_phase_with(stage, future, |result| {
        if result.is_ok() { "complete" } else { "error" }
    })
    .await
}

/// `outcome` may classify explicitly ambiguous errors, but is never called on
/// the unscoped default path. The returned protocol result is never rewritten.
pub async fn publication_phase_with<T, E>(
    stage: PublicationStage,
    future: impl Future<Output = Result<T, E>>,
    outcome: impl FnOnce(&Result<T, E>) -> &'static str,
) -> Result<T, E> {
    let publication = TIMING
        .try_with(|timing| timing.publication.clone())
        .ok()
        .flatten()
        .or_else(|| PUBLICATION.try_with(|scope| scope.metadata.clone()).ok());
    let Some(publication) = publication else {
        return future.await;
    };
    if publication.stage_invocations.fetch_add(1, Relaxed) >= MAX_PUBLICATION_STAGES as u64 {
        publication.dropped_stages.fetch_add(1, Relaxed);
        return future.await;
    }
    let context = current_transport_context();
    let mut timer = PublicationStageTimer {
        publication,
        stage_id: NEXT_STAGE_ID.fetch_add(1, Relaxed),
        stage,
        operation: context.root_operation,
        root_scope_id: context.root_operation.and(context.scope_id),
        started: Instant::now(),
        outcome: "cancelled",
        io: matches!(
            stage,
            PublicationStage::SealedCut | PublicationStage::RootPublication
        )
        .then(|| Arc::new(Mutex::new(StageIo::default()))),
    };
    let result = match timer.io.clone() {
        Some(io) => STAGE_IO.scope(io, future).await,
        None => future.await,
    };
    timer.outcome = outcome(&result);
    result
}

struct PublicationStageTimer {
    publication: Arc<PublicationMetadata>,
    stage_id: u64,
    stage: PublicationStage,
    operation: Option<&'static str>,
    root_scope_id: Option<u64>,
    started: Instant,
    outcome: &'static str,
    io: Option<Arc<Mutex<StageIo>>>,
}

impl Drop for PublicationStageTimer {
    fn drop(&mut self) {
        let record = PublicationStageRecord {
            stage_id: self.stage_id,
            stage: self.stage,
            root_operation: self.operation,
            root_scope_id: self.root_scope_id,
            started_us: (self.started - self.publication.started).as_micros(),
            elapsed_us: self.started.elapsed().as_micros(),
            outcome: self.outcome,
            io: self
                .io
                .as_ref()
                .map(|io| Box::new(std::mem::take(&mut *io.lock().unwrap()))),
        };
        let mut stages = self
            .publication
            .stages
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // The invocation budget was reserved before starting the timer.
        debug_assert!(stages.len() < MAX_PUBLICATION_STAGES);
        stages.push(record);
    }
}

/// Whether transport or Root correlation needs an explicit publication scope.
pub const fn metered_transport_enabled() -> bool {
    false
}

pub(crate) struct ProviderTimer {
    stage: Option<(Arc<Mutex<StageIo>>, &'static str)>,
    bytes: u64,
    timing: Arc<ProviderTiming>,
    call: ProviderCall,
    started: Instant,
}

impl ProviderTimer {
    pub(crate) fn at(call: ProviderCall, key: &str) -> Option<Self> {
        let mut timer = Self::start(call)?;
        timer.stage = STAGE_IO
            .try_with(|io| {
                let family = if key.starts_with("v1/tenants/") {
                    match key.split('/').nth(5) {
                        Some("slot-cuts") => "cut",
                        Some("slot-roots") => "root",
                        Some("slot-retirements") => "retirement",
                        Some("wal") => "wal",
                        _ => "other",
                    }
                } else if key.starts_with("s3search-coordination/v1/") {
                    match key.split('/').nth(4) {
                        Some("slot-control") => "control",
                        Some("requests") => "request",
                        Some("head") => "head",
                        _ => "other",
                    }
                } else {
                    "other"
                };
                (io.clone(), family)
            })
            .ok();
        Some(timer)
    }

    pub(crate) fn add_bytes(timer: &mut Option<Self>, bytes: usize) {
        if let Some(timer) = timer {
            timer.bytes += bytes as u64;
        }
    }

    pub(crate) fn start(call: ProviderCall) -> Option<Self> {
        TIMING
            .try_with(|timing| {
                timing.observe_call(call);
                Self {
                    stage: None,
                    bytes: 0,
                    timing: timing.clone(),
                    call,
                    started: Instant::now(),
                }
            })
            .ok()
    }
}

impl Drop for ProviderTimer {
    fn drop(&mut self) {
        let elapsed = self.started.elapsed();
        if matches!(self.call, ProviderCall::ConditionalRead) {
            let _ = CONDITIONAL_READ_OBSERVER.try_with(|observe| observe(elapsed));
        }
        self.timing.observe_elapsed(self.call, elapsed, self.bytes);
        if let Some((stage, family)) = &self.stage {
            let op = match self.call {
                ProviderCall::ConditionalRead => "conditional_get",
                ProviderCall::ConditionalWrite => "conditional_put",
                ProviderCall::ImmutableRead => "immutable_get",
                ProviderCall::ImmutableWrite => "immutable_put",
            };
            let mut stage = stage.lock().unwrap();
            let total = stage
                .operations
                .entry(op)
                .or_default()
                .entry(family)
                .or_default();
            total.calls += 1;
            total.elapsed_us += elapsed.as_micros() as u64;
            total.bytes += self.bytes;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn conditional_observer_counts_only_scoped_gets_even_on_cancellation() {
        tokio::task_local! { static OBSERVED: Cell<usize>; }
        fn count(_: Duration) {
            OBSERVED.with(|seen| seen.set(seen.get() + 1));
        }
        let provider = ProviderTiming::for_root("compaction_selection");
        OBSERVED
            .scope(
                Cell::new(0),
                provider.scope(async {
                    let mut lookup = Box::pin(observe_conditional_reads(count, async {
                        let _get = ProviderTimer::start(ProviderCall::ConditionalRead).unwrap();
                        drop(ProviderTimer::start(ProviderCall::ConditionalWrite));
                        std::future::pending::<()>().await;
                    }));
                    assert!(futures::poll!(&mut lookup).is_pending());
                    drop(ProviderTimer::start(ProviderCall::ConditionalRead));
                    assert_eq!(OBSERVED.with(Cell::get), 0);
                    drop(lookup);
                    assert_eq!(OBSERVED.with(Cell::get), 1);
                    assert_eq!(provider.totals(ProviderCall::ConditionalRead).0, 2);
                }),
            )
            .await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn root_and_non_root_calls_contribute_once_to_the_publication() {
        publication_scope(true, "synthetic-publication-02", None, async {
            let outer = TIMING.with(Arc::clone);
            let direct = ProviderTimer::start(ProviderCall::ImmutableRead).unwrap();
            drop(direct);
            let root = ProviderTiming::for_root("append_selection");
            root.scope(async {
                let root_call = ProviderTimer::start(ProviderCall::ConditionalWrite).unwrap();
                assert_eq!(
                    current_transport_context().root_operation,
                    Some("append_selection")
                );
                tokio::task::yield_now().await;
                drop(root_call);
                let nested = ProviderTiming::for_root("pin_release");
                nested
                    .scope(async {
                        let nested_call =
                            ProviderTimer::start(ProviderCall::ConditionalRead).unwrap();
                        let context = current_transport_context();
                        assert_eq!(context.root_operation, Some("pin_release"));
                        assert_eq!(context.publication_scope_id, outer.publication_scope_id());
                        tokio::task::yield_now().await;
                        drop(nested_call);
                    })
                    .await;
                assert_eq!(root.totals(ProviderCall::ConditionalRead).0, 0);
                assert_eq!(nested.totals(ProviderCall::ConditionalRead).0, 1);
            })
            .await;
            assert_eq!(outer.totals(ProviderCall::ImmutableRead).0, 1);
            assert_eq!(outer.totals(ProviderCall::ConditionalWrite).0, 1);
            assert_eq!(outer.totals(ProviderCall::ConditionalRead).0, 1);
            assert_eq!(outer.totals(ProviderCall::ImmutableWrite), (0, 0));
            assert_eq!(root.totals(ProviderCall::ConditionalWrite).0, 1);
            assert_eq!(root.totals(ProviderCall::ImmutableRead), (0, 0));
            assert_eq!(current_transport_context().root_operation, None);
        })
        .await;
        assert_eq!(current_transport_context(), Default::default());
    }

    #[tokio::test]
    async fn adapter_wait_records_grants_and_cancelled_waits_separately_from_calls() {
        let lock = tokio::sync::Mutex::new(());
        publication_scope(true, "lock-wait", None, async {
            let outer = TIMING.with(Arc::clone);
            let root = ProviderTiming::for_root("append_selection");
            root.scope(async {
                let held = immutable_write_lock(&lock).await;
                let mut waiting = Box::pin(immutable_write_lock(&lock));
                assert!(futures::poll!(&mut waiting).is_pending());
                drop(waiting);
                drop(held);
                let mut timer = ProviderTimer::start(ProviderCall::ImmutableWrite);
                ProviderTimer::add_bytes(&mut timer, 17);
            })
            .await;
            let wait = root.immutable_write_lock_totals();
            assert_eq!((wait.acquired, wait.cancelled), (1, 1));
            assert_eq!(outer.immutable_write_lock_totals(), wait);
            assert_eq!(outer.totals(ProviderCall::ImmutableWrite).0, 1);
            assert_eq!(outer.payload_bytes(ProviderCall::ImmutableWrite), 17);
            assert_eq!(root.payload_bytes(ProviderCall::ImmutableWrite), 17);
        })
        .await;
    }

    #[tokio::test]
    async fn stage_io_isolated_across_interleaved_futures_and_cancellation() {
        publication_scope(true, "stage-io", None, async {
            let mut held = Box::pin(publication_phase(PublicationStage::SealedCut, async {
                observe_stage_depth(|| 7);
                let mut read = ProviderTimer::at(
                    ProviderCall::ImmutableRead,
                    "v1/tenants/t/indexes/i/slot-cuts/7/x",
                );
                ProviderTimer::add_bytes(&mut read, 13);
                std::future::pending::<Result<(), ()>>().await
            }));
            assert!(futures::poll!(&mut held).is_pending());
            publication_phase(PublicationStage::RootPublication, async {
                observe_stage_depth(|| 9);
                let mut write = ProviderTimer::at(
                    ProviderCall::ConditionalWrite,
                    "s3search-coordination/v1/n/t/slot-control/i",
                );
                ProviderTimer::add_bytes(&mut write, 27);
                Ok::<_, ()>(())
            })
            .await
            .unwrap();
            drop(held);
            PUBLICATION.with(|state| {
                let stages = state.metadata.stages.lock().unwrap();
                assert_eq!(stages.len(), 2);
                for (stage, depth, op, family, bytes, outcome) in [
                    (
                        PublicationStage::SealedCut,
                        7,
                        "immutable_get",
                        "cut",
                        13,
                        "cancelled",
                    ),
                    (
                        PublicationStage::RootPublication,
                        9,
                        "conditional_put",
                        "control",
                        27,
                        "complete",
                    ),
                ] {
                    let record = stages.iter().find(|r| r.stage == stage).unwrap();
                    assert_eq!(record.outcome, outcome);
                    let io = record.io.as_ref().unwrap();
                    assert_eq!(io.post_watermark_slots, Some(depth));
                    assert_eq!(io.operations.len(), 1);
                    let operation = &io.operations[op][family];
                    assert_eq!((operation.calls, operation.bytes), (1, bytes));
                }
            });
        })
        .await;
    }

    #[tokio::test]
    async fn disabled_publication_scope_preserves_unattributed_calls() {
        publication_scope(
            false,
            "synthetic-publication-03",
            Some(|_| {
                panic!("a disabled publication must not be observed");
            }),
            async {
                assert_eq!(current_transport_context(), Default::default());
                assert!(ProviderTimer::start(ProviderCall::ImmutableWrite).is_none());
                let value = publication_phase(PublicationStage::SlotSeal, async {
                    Ok::<_, crate::Error>(42)
                })
                .await
                .unwrap();
                assert_eq!(value, 42);
                assert_eq!(current_transport_context(), Default::default());
            },
        )
        .await;
    }
}
