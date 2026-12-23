use super::{
    CheckpointKey, Error, IndexId, IndexSchema, Mutation, ProtectedCheckpointFactory,
    ReadCpuPermit, Records, Result, SharedWalBatchBudget, Snapshot, SnapshotCache, SnapshotReadRef,
    SnapshotRecords, TextArchiveData, TrackedArc, VersionedDocument, WalFlightParticipant, WalKey,
    WalRef, checkpoint_cpu_trace, read_cache, read_cpu_trace, wal_batch_budget,
    wal_key_summary::WalKeySummary,
};
use futures::StreamExt;
use std::{
    collections::{BTreeMap, BTreeSet},
    hash::{Hash, Hasher},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
    time::{Duration, Instant},
};
use tokio::sync::Semaphore;

/// Per-materialization cache decisions. Byte values use the cache's admission charge.
#[derive(Clone, Copy, Default, serde::Serialize)]
pub struct WalRetentionTiming {
    pub same_cut_replay_hits: u64,
    pub decoded_batches: usize,
    pub live_decode_hits: usize,
    pub live_hits_after_fetch: usize,
    pub coalesced_decodes: usize,
    pub inserted: usize,
    pub bypassed: usize,
    pub already_present: usize,
    pub evicted_on_insert: usize,
    pub maximum_charge: usize,
    pub minimum_budget: Option<usize>,
}

/// Durations summed over completed replay workers for a single request.
#[derive(Default)]
pub struct ReplayWorkerTiming {
    pub queue: Duration,
    pub apply: Duration,
    pub cleanup: Duration,
    pub apply_cpu: Duration,
    pub cleanup_cpu: Duration,
}

impl ReplayWorkerTiming {
    fn add(&mut self, worker: Self) {
        self.queue += worker.queue;
        self.apply += worker.apply;
        self.cleanup += worker.cleanup;
        self.apply_cpu += worker.apply_cpu;
        self.cleanup_cpu += worker.cleanup_cpu;
    }
}

// The worker owns its decoded input through replay. Measure the release of that
// input separately, on the same thread, while the CPU permit is still held.
fn replay_worker<B, T>(
    batches: B,
    clock: Option<(Instant, fn() -> u64)>,
    apply: impl FnOnce(&B) -> T,
) -> (T, ReplayWorkerTiming) {
    let Some((submitted, cpu_ns)) = clock else {
        return (apply(&batches), ReplayWorkerTiming::default());
    };
    let start = Instant::now();
    let start_cpu = cpu_ns();
    let result = apply(&batches);
    let applied = Instant::now();
    let applied_cpu = cpu_ns();
    drop(batches);
    let end_cpu = cpu_ns();
    (
        result,
        ReplayWorkerTiming {
            queue: start - submitted,
            apply: applied - start,
            cleanup: applied.elapsed(),
            apply_cpu: Duration::from_nanos(applied_cpu.saturating_sub(start_cpu)),
            cleanup_cpu: Duration::from_nanos(end_cpu.saturating_sub(applied_cpu)),
        },
    )
}

#[derive(Default)]
pub struct MaterializationTiming {
    /// CPU admission site for an unsuccessful profiled read.
    pub cpu_refusal: Option<&'static str>,
    /// Sample the shared pool only for traced zero-wait posting scoring.
    pub trace_posting_cpu_refusal: bool,
    pub posting_cpu_refusal: Option<checkpoint_cpu_trace::Snapshot>,
    pub read_cpu_wait: Duration,
    pub read_cpu_waits: u32,
    pub posting_cpu_waits: u32,
    pub posting_cpu_wait: Duration,
    pub bundle_cpu_waits: u32,
    pub bundle_cpu_wait: Duration,
    pub posting_cpu_refusal_after_wait: bool,
    pub overlay_cpu_waits: u32,
    pub ann_replay_cache_hit: bool,
    pub ann_prefix_batches: usize,
    pub ann_shared_wal_batches: usize,
    pub ann_wal_join_wait: Duration,
    pub ann_replay_entry_bytes: usize,
    pub checkpoint_load: Duration,
    pub object_reads: Duration,
    pub wal_decode: Duration,
    pub replay: Duration,
    /// Optional thread CPU clock installed by the point-read diagnostics.
    pub replay_thread_cpu_ns: Option<fn() -> u64>,
    pub replay_worker: ReplayWorkerTiming,
    pub scoring: Duration,
    /// Blob calls for selected WAL entries, including failed reads.
    pub wal_blob_fetches: u64,
    /// Selected entries obtained from the checkpoint cache without a Blob call.
    pub wal_cache_hits: u64,
    pub wal_retention: WalRetentionTiming,
    /// Plaintext WAL input bytes after successful Blob reads, before batch decode.
    /// These are logical bytes, not wire traffic or resident allocation.
    pub wal_batch_bytes: u64,
}

tokio::task_local! {
    pub(super) static MATERIALIZED_READ_CPU_WAIT: Duration;
}

tokio::task_local! {
    static CPU_QUEUE_DELAY_EWMA: Arc<QueueDelayEwma>;
}

const QUEUE_DELAY_HALF_LIFE_MS: u64 = 250;
const EWMA_US_BITS: u32 = 24;
const EWMA_US_MAX: u64 = (1_u64 << EWMA_US_BITS) - 1;
const TS_MASK_U40: u64 = (1_u64 << (64 - EWMA_US_BITS)) - 1;
const TS_HALF_RANGE_U40: u64 = 1_u64 << (63 - EWMA_US_BITS);

/// Lock-free atomic EWMA tracking monotonic permit queue delay across reader acquisitions.
///
/// Packs `(last_update_ms: u40, ewma_us: u24)` into a single `AtomicU64` with wrap-aware
/// 40-bit elapsed-time arithmetic so uncontended zero-wait acquisitions avoid extra atomic
/// writes or clock calls once decayed to zero and long uptimes past 49.7 days never stall decay.
pub struct QueueDelayEwma {
    created_at: Instant,
    packed: AtomicU64,
}

impl Default for QueueDelayEwma {
    fn default() -> Self {
        Self::new()
    }
}

impl QueueDelayEwma {
    pub fn new() -> Self {
        Self {
            created_at: Instant::now(),
            packed: AtomicU64::new(0),
        }
    }

    pub fn record_wait(&self, wait: Duration) {
        let wait_us = u32::try_from(wait.as_micros()).unwrap_or(u32::MAX);
        if wait_us == 0 && (self.packed.load(Relaxed) & EWMA_US_MAX) == 0 {
            return;
        }
        let now_ms = u64::try_from(self.created_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.record_wait_at_ms(now_ms, wait_us);
    }

    pub fn record_wait_at_ms(&self, now_ms: u64, wait_us: u32) {
        let clamped_wait = u64::from(wait_us).min(EWMA_US_MAX);
        let wrapped_now = now_ms & TS_MASK_U40;
        let mut prev = self.packed.load(Relaxed);
        for _ in 0..8 {
            let prev_ewma = prev & EWMA_US_MAX;
            if clamped_wait == 0 && prev_ewma == 0 {
                return;
            }
            let prev_ms = (prev >> EWMA_US_BITS) & TS_MASK_U40;
            let (decayed, next_ms) = Self::decay_ewma(prev_ewma, prev_ms, wrapped_now);
            // Alpha = 1/8 smooths isolated jitter while responding promptly to sustained delay.
            let next_ewma = ((decayed * 7 + clamped_wait) / 8).min(EWMA_US_MAX);
            let next = if next_ewma == 0 {
                0
            } else {
                (next_ms << EWMA_US_BITS) | next_ewma
            };
            match self
                .packed
                .compare_exchange_weak(prev, next, Relaxed, Relaxed)
            {
                Ok(_) => return,
                Err(actual) => prev = actual,
            }
        }
    }

    pub fn current(&self) -> Duration {
        let packed = self.packed.load(Relaxed);
        let prev_ewma = packed & EWMA_US_MAX;
        if prev_ewma == 0 {
            return Duration::ZERO;
        }
        let now_ms = u64::try_from(self.created_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.current_at_ms(now_ms)
    }

    pub fn current_at_ms(&self, now_ms: u64) -> Duration {
        let packed = self.packed.load(Relaxed);
        let prev_ewma = packed & EWMA_US_MAX;
        if prev_ewma == 0 {
            return Duration::ZERO;
        }
        let prev_ms = (packed >> EWMA_US_BITS) & TS_MASK_U40;
        let (decayed, _) = Self::decay_ewma(prev_ewma, prev_ms, now_ms & TS_MASK_U40);
        Duration::from_micros(decayed)
    }

    fn decay_ewma(prev_ewma: u64, prev_ms: u64, wrapped_now: u64) -> (u64, u64) {
        if prev_ewma == 0 {
            return (0, wrapped_now);
        }
        let elapsed_ms = wrapped_now.wrapping_sub(prev_ms) & TS_MASK_U40;
        if elapsed_ms > TS_HALF_RANGE_U40 {
            // Do not decay or move clock backwards on an out-of-order stale sample.
            return (prev_ewma, prev_ms);
        }
        if elapsed_ms < QUEUE_DELAY_HALF_LIFE_MS {
            return (prev_ewma, wrapped_now);
        }
        let shifts = elapsed_ms / QUEUE_DELAY_HALF_LIFE_MS;
        let decayed = if shifts >= u64::from(EWMA_US_BITS) {
            0
        } else {
            prev_ewma >> shifts
        };
        (decayed, wrapped_now)
    }
}

/// Scope a reader-wide queue-delay EWMA to CPU permit acquisitions within `future`.
pub fn with_cpu_queue_delay_ewma<F: std::future::Future>(
    ewma: Arc<QueueDelayEwma>,
    future: F,
) -> impl std::future::Future<Output = F::Output> {
    CPU_QUEUE_DELAY_EWMA.scope(ewma, future)
}

/// Record a monotonic CPU permit wait into the active task-local queue-delay EWMA, if any.
pub fn record_active_cpu_queue_wait(wait: Duration) {
    let _ = CPU_QUEUE_DELAY_EWMA.try_with(|ewma| ewma.record_wait(wait));
}

/// Scope bounded CPU admission to the foreground vector read. All CPU work
/// continues to use the caller's existing semaphore and request deadline.
pub fn with_materialized_read_cpu_wait<F: std::future::Future>(
    wait: Duration,
    read: F,
) -> impl std::future::Future<Output = F::Output> {
    MATERIALIZED_READ_CPU_WAIT.scope(wait, read)
}

pub async fn materialized_read_cpu_permit(
    cpu: Arc<Semaphore>,
    timing: Option<&mut MaterializationTiming>,
    stage: &'static str,
) -> Result<ReadCpuPermit> {
    let wait = MATERIALIZED_READ_CPU_WAIT
        .try_with(|wait| *wait)
        .unwrap_or_default();
    bounded_read_cpu_permit(cpu, timing, stage, wait, None).await
}

pub(super) async fn bounded_read_cpu_permit(
    cpu: Arc<Semaphore>,
    timing: Option<&mut MaterializationTiming>,
    stage: &'static str,
    wait: Duration,
    remaining: Option<&mut Duration>,
) -> Result<ReadCpuPermit> {
    bounded_read_cpu_permit_with_observer(cpu, timing, stage, wait, remaining, None).await
}

pub(super) async fn bounded_read_cpu_permit_with_observer(
    cpu: Arc<Semaphore>,
    timing: Option<&mut MaterializationTiming>,
    stage: &'static str,
    wait: Duration,
    remaining: Option<&mut Duration>,
    observer: Option<&dyn super::SnapshotObserver>,
) -> Result<ReadCpuPermit> {
    let attempt = read_cpu_trace::Attempt::current(&cpu, stage);
    let result = raw_bounded_read_cpu_permit(cpu, timing, stage, wait, remaining, observer).await;
    read_cpu_trace::Attempt::finish(attempt, result, stage)
}

#[inline]
fn observer_cpu_permit_stage(stage: &'static str) -> &'static str {
    if stage == "bundle_scoring" {
        "posting_scoring"
    } else {
        stage
    }
}

#[inline]
fn observe_cpu_permit_and_scoring(
    obs: &dyn super::SnapshotObserver,
    metric_stage: &'static str,
    detail_stage: &'static str,
    outcome: &'static str,
) {
    obs.observe_cpu_permit_event(metric_stage, outcome);
    if matches!(detail_stage, "posting_scoring" | "bundle_scoring") {
        obs.observe_cpu_scoring_permit_event(detail_stage, outcome);
    }
}

struct ScoringWaitCancelGuard<'a> {
    observer: Option<&'a dyn super::SnapshotObserver>,
    metric_stage: &'static str,
    detail_stage: &'static str,
    armed: bool,
}

impl Drop for ScoringWaitCancelGuard<'_> {
    fn drop(&mut self) {
        if self.armed
            && let Some(obs) = self.observer
        {
            observe_cpu_permit_and_scoring(obs, self.metric_stage, self.detail_stage, "cancelled");
        }
    }
}

async fn raw_bounded_read_cpu_permit(
    cpu: Arc<Semaphore>,
    timing: Option<&mut MaterializationTiming>,
    stage: &'static str,
    wait: Duration,
    remaining: Option<&mut Duration>,
    observer: Option<&dyn super::SnapshotObserver>,
) -> Result<(
    tokio::sync::OwnedSemaphorePermit,
    Option<super::cpu_fairness::TenantCpuSlot>,
)> {
    let wait = remaining.as_deref().copied().unwrap_or(wait);
    let metric_stage = observer_cpu_permit_stage(stage);
    if wait.is_zero() {
        let res = raw_read_cpu_permit(cpu, timing, stage);
        if let Some(obs) = observer {
            let outcome = match &res {
                Ok(_) => "immediate",
                Err(Error::Capacity(msg)) if msg == "tenant CPU operations" => "tenant_capacity",
                Err(_) => "zero_wait_rejected",
            };
            observe_cpu_permit_and_scoring(obs, metric_stage, stage, outcome);
        }
        return res;
    }
    let fair = super::cpu_fairness::current_cpu_tenant()
        .zip(super::cpu_fairness::lookup_cpu_fairness(&cpu));
    if let Some((ref tenant, ref fairness)) = fair {
        if let Ok(slot) = fairness.try_acquire_with_burst(tenant)
            && let Ok(permit) = cpu.clone().try_acquire_owned()
        {
            record_active_cpu_queue_wait(Duration::ZERO);
            if let Some(obs) = observer {
                observe_cpu_permit_and_scoring(obs, metric_stage, stage, "immediate");
            }
            return Ok((permit, slot));
        }
    } else if let Ok(permit) = cpu.clone().try_acquire_owned() {
        record_active_cpu_queue_wait(Duration::ZERO);
        if let Some(obs) = observer {
            observe_cpu_permit_and_scoring(obs, metric_stage, stage, "immediate");
        }
        return Ok((permit, None));
    }
    let track_queue_wait = CPU_QUEUE_DELAY_EWMA.try_with(|_| ()).is_ok();
    let started = (timing.is_some() || remaining.is_some() || track_queue_wait)
        .then(tokio::time::Instant::now);
    let mut cancel_guard = ScoringWaitCancelGuard {
        observer,
        metric_stage,
        detail_stage: stage,
        armed: true,
    };
    let permit = if fair.is_some() {
        super::cpu_fairness::acquire_fair_cpu(
            &cpu,
            wait,
            checkpoint_cpu_trace::acquire(cpu.clone(), stage, checkpoint_cpu_trace::read_owner),
        )
        .await
    } else {
        match tokio::time::timeout(
            wait,
            checkpoint_cpu_trace::acquire(cpu.clone(), stage, checkpoint_cpu_trace::read_owner),
        )
        .await
        {
            Ok(Ok(permit)) => Ok((permit, None)),
            Ok(Err(_)) => Err(super::cpu_fairness::CpuFairAcquireError::Closed),
            Err(_) => Err(super::cpu_fairness::CpuFairAcquireError::Timeout),
        }
    };
    cancel_guard.armed = false;
    let elapsed = started.map_or(Duration::ZERO, |t| t.elapsed());
    record_active_cpu_queue_wait(elapsed);
    if let Some(remaining) = remaining {
        *remaining = remaining.saturating_sub(elapsed);
    }
    if let Some(timing) = timing {
        timing.read_cpu_waits += 1;
        match stage {
            "posting_scoring" => {
                timing.posting_cpu_waits += 1;
                timing.posting_cpu_wait += elapsed;
            }
            "bundle_scoring" => {
                timing.bundle_cpu_waits += 1;
                timing.bundle_cpu_wait += elapsed;
            }
            "overlay_scoring" => timing.overlay_cpu_waits += 1,
            _ => {}
        }
        timing.read_cpu_wait += elapsed;
        if permit.is_err() {
            timing.cpu_refusal = Some(stage);
            if stage == "posting_scoring" && timing.trace_posting_cpu_refusal {
                timing.posting_cpu_refusal = Some(checkpoint_cpu_trace::snapshot(&cpu));
                timing.posting_cpu_refusal_after_wait = true;
            }
        }
    }
    match permit {
        Ok((permit, slot)) => {
            if let Some(obs) = observer {
                observe_cpu_permit_and_scoring(obs, metric_stage, stage, "waited");
            }
            Ok((permit, slot))
        }
        Err(super::cpu_fairness::CpuFairAcquireError::Closed) => {
            if let Some(obs) = observer {
                observe_cpu_permit_and_scoring(obs, metric_stage, stage, "closed");
            }
            Err(Error::Capacity("CPU operations".into()))
        }
        Err(super::cpu_fairness::CpuFairAcquireError::Timeout) => {
            if let Some(obs) = observer {
                observe_cpu_permit_and_scoring(obs, metric_stage, stage, "timeout");
            }
            Err(Error::Capacity("CPU operations".into()))
        }
        Err(super::cpu_fairness::CpuFairAcquireError::GlobalCapacity) => {
            if let Some(obs) = observer {
                observe_cpu_permit_and_scoring(obs, metric_stage, stage, "zero_wait_rejected");
            }
            Err(Error::Capacity("CPU operations".into()))
        }
        Err(super::cpu_fairness::CpuFairAcquireError::TenantCapacity) => {
            if let Some(obs) = observer {
                observe_cpu_permit_and_scoring(obs, metric_stage, stage, "tenant_capacity");
            }
            Err(Error::Capacity("tenant CPU operations".into()))
        }
    }
}

pub(super) fn read_cpu_permit(
    cpu: Arc<Semaphore>,
    timing: Option<&mut MaterializationTiming>,
    stage: &'static str,
) -> Result<ReadCpuPermit> {
    let attempt = read_cpu_trace::Attempt::current(&cpu, stage);
    read_cpu_trace::Attempt::finish(attempt, raw_read_cpu_permit(cpu, timing, stage), stage)
}

fn raw_read_cpu_permit(
    cpu: Arc<Semaphore>,
    mut timing: Option<&mut MaterializationTiming>,
    stage: &'static str,
) -> Result<(
    tokio::sync::OwnedSemaphorePermit,
    Option<super::cpu_fairness::TenantCpuSlot>,
)> {
    let tenant_slot = match (
        super::cpu_fairness::current_cpu_tenant(),
        super::cpu_fairness::lookup_cpu_fairness(&cpu),
    ) {
        (Some(tenant), Some(fairness)) => {
            match fairness.try_acquire_nonblocking(&tenant, cpu.available_permits()) {
                Ok(slot) => slot,
                Err(super::cpu_fairness::CpuFairAcquireError::TenantCapacity) => {
                    if let Some(timing) = timing.as_deref_mut() {
                        timing.cpu_refusal = Some(stage);
                    }
                    return Err(Error::Capacity("tenant CPU operations".into()));
                }
                Err(_) => {
                    if let Some(timing) = timing.as_deref_mut() {
                        timing.cpu_refusal = Some(stage);
                    }
                    return Err(Error::Capacity("CPU operations".into()));
                }
            }
        }
        _ => None,
    };
    if let Some(timing) = timing.as_deref_mut()
        && stage == "posting_scoring"
        && timing.trace_posting_cpu_refusal
    {
        return checkpoint_cpu_trace::try_posting_permit(cpu)
            .map(|permit| (permit, tenant_slot))
            .map_err(|snapshot| {
                timing.cpu_refusal = Some(stage);
                timing.posting_cpu_refusal = Some(snapshot);
                Error::Capacity("CPU operations".into())
            });
    }
    cpu.try_acquire_owned()
        .map(|permit| (permit, tenant_slot))
        .inspect(|_| record_active_cpu_queue_wait(Duration::ZERO))
        .map_err(|_| {
            if let Some(timing) = timing {
                timing.cpu_refusal = Some(stage);
            }
            Error::Capacity("CPU operations".into())
        })
}

// Sum elapsed wall time for a sequential phase only when request profiling is enabled.
pub(super) struct PhaseTimer<'a>(Option<(&'a mut Duration, Instant)>);

impl<'a> PhaseTimer<'a> {
    pub(super) fn start(slot: Option<&'a mut Duration>) -> Self {
        Self(slot.map(|duration| (duration, Instant::now())))
    }
}

impl Drop for PhaseTimer<'_> {
    fn drop(&mut self) {
        if let Some((elapsed, started)) = self.0.take() {
            *elapsed += started.elapsed();
        }
    }
}

pub async fn materialize_original_snapshot(
    blobs: SnapshotReadRef<'_>,
    factory: &dyn ProtectedCheckpointFactory,
    id: &IndexId,
    snapshot: Snapshot,
    cpu: Arc<Semaphore>,
    budget: &SharedWalBatchBudget,
) -> Result<(SnapshotRecords, Option<TextArchiveData>)> {
    let (cursor, records, archive) = materialize_snapshot(
        blobs,
        factory,
        id,
        snapshot,
        cpu,
        Materialization::Original(None),
        budget,
        None,
    )
    .await?;
    Ok((
        SnapshotRecords {
            cursor,
            records: records.unwrap_or_clone(),
        },
        archive,
    ))
}

pub async fn materialize_checkpoint_input(
    blobs: SnapshotReadRef<'_>,
    factory: &dyn ProtectedCheckpointFactory,
    id: &IndexId,
    snapshot: Snapshot,
    cpu: Arc<Semaphore>,
    changed: &mut BTreeSet<String>,
    budget: &SharedWalBatchBudget,
) -> Result<SnapshotRecords> {
    let (cursor, records, _) = materialize_snapshot(
        blobs,
        factory,
        id,
        snapshot,
        cpu,
        Materialization::Original(Some(changed)),
        budget,
        None,
    )
    .await?;
    Ok(SnapshotRecords {
        cursor,
        records: records.unwrap_or_clone(),
    })
}

#[allow(clippy::too_many_arguments)]
pub async fn materialize_vector_snapshot(
    blobs: SnapshotReadRef<'_>,
    factory: &dyn ProtectedCheckpointFactory,
    id: &IndexId,
    snapshot: Snapshot,
    cpu: Arc<Semaphore>,
    cache: Option<&SnapshotCache>,
    budget: &SharedWalBatchBudget,
    mut timing: Option<&mut MaterializationTiming>,
) -> Result<(u64, TrackedArc<Records>)> {
    let participant = if let Some(replays) = cache.and_then(|c| c.same_cut_replays.as_ref()) {
        // Every request independently selects and validates its own cut before lookup.
        crate::validate_id(id)?;
        crate::validate_snapshot_membership(&snapshot)?;
        replays.join(id, &snapshot, budget, &cpu)
    } else {
        None
    };
    let cursor = snapshot.cursor;
    let work = async {
        materialize_snapshot(
            blobs,
            factory,
            id,
            snapshot,
            cpu,
            Materialization::Vectors(cache),
            budget,
            timing.as_deref_mut(),
        )
        .await
        .map(|(_, records, _)| records)
    };
    let records = if let Some(participant) = participant {
        let (records, hit) = participant.materialize(work).await?;
        if hit && let Some(timing) = timing {
            timing.wal_retention.same_cut_replay_hits += 1;
        }
        records
    } else {
        work.await?
    };
    Ok((cursor, records))
}

#[allow(clippy::too_many_arguments)]
pub async fn materialize_vector_keys(
    blobs: SnapshotReadRef<'_>,
    factory: &dyn ProtectedCheckpointFactory,
    id: &IndexId,
    snapshot: Snapshot,
    cpu: Arc<Semaphore>,
    keys: &[String],
    cache: Option<&SnapshotCache>,
    budget: &SharedWalBatchBudget,
    timing: Option<&mut MaterializationTiming>,
) -> Result<SnapshotRecords> {
    let keys = keys.iter().map(String::as_str).collect();
    let (cursor, records, _) = materialize_snapshot(
        blobs,
        factory,
        id,
        snapshot,
        cpu,
        Materialization::Keys(&keys, cache),
        budget,
        timing,
    )
    .await?;
    let mut records = records.unwrap_or_clone();
    records.retain(|key, _| keys.contains(key.as_str()));
    Ok(SnapshotRecords { cursor, records })
}

enum Materialization<'a> {
    Original(Option<&'a mut BTreeSet<String>>),
    Vectors(Option<&'a SnapshotCache>),
    Keys(&'a BTreeSet<&'a str>, Option<&'a SnapshotCache>),
}

#[allow(clippy::too_many_arguments)]
async fn materialize_snapshot(
    blobs: SnapshotReadRef<'_>,
    factory: &dyn ProtectedCheckpointFactory,
    id: &IndexId,
    mut snapshot: Snapshot,
    cpu: Arc<Semaphore>,
    mode: Materialization<'_>,
    budget: &SharedWalBatchBudget,
    mut timing: Option<&mut MaterializationTiming>,
) -> Result<(u64, TrackedArc<Records>, Option<TextArchiveData>)> {
    crate::validate_id(id)?;
    crate::validate_snapshot_membership(&snapshot)?;
    let newest_keys = match &mode {
        Materialization::Keys(keys, Some(cache))
            if cache.newest_first_keys
                && !keys.is_empty()
                && snapshot.wal.iter().all(|r| r.slot.is_some()) =>
        {
            let mut previous_slot = 0;
            for r in &snapshot.wal {
                let ordinal = s3v_format::layout::slot_ordinal(id, &r.object.key)
                    .map_err(|_| crate::corrupt("invalid point-read slot scope"))?;
                if Some(ordinal) != r.slot || ordinal <= previous_slot {
                    return Err(crate::corrupt("point-read slot ordinal mismatch"));
                }
                previous_slot = ordinal;
            }
            Some(*keys)
        }
        _ => None,
    };
    let (indexed_through, base, archive) = match &snapshot.manifest {
        Some(manifest) => {
            let started = timing.is_some().then(Instant::now);
            let (records, archive) = match &mode {
                Materialization::Original(_) => {
                    let (records, archive) = factory
                        .original(blobs, id, &snapshot.schema, manifest)
                        .await?;
                    (TrackedArc::untracked(records), archive)
                }
                Materialization::Vectors(Some(cache)) => (
                    cache
                        .load_tracked(
                            blobs,
                            CheckpointKey {
                                index: id.clone(),
                                schema: snapshot.schema.clone(),
                                manifest: manifest.clone(),
                            },
                        )
                        .await?,
                    None,
                ),
                Materialization::Keys(keys, cache) => {
                    let key = CheckpointKey {
                        index: id.clone(),
                        schema: snapshot.schema.clone(),
                        manifest: manifest.clone(),
                    };
                    let records = if let Some(base) =
                        cache.and_then(|cache| cache.checkpoints.get(&key))
                    {
                        keys.iter()
                            .filter_map(|key| {
                                base.get(*key)
                                    .map(|value| ((*key).to_owned(), value.clone()))
                            })
                            .collect()
                    } else if let Some(cache) = cache {
                        if let Some(view) = cache
                            .packed_record_manifest(blobs, key.clone())
                            .await?
                            .as_ref()
                            && view.packed()
                        {
                            let view = view.clone();
                            let matching: Vec<usize> = (0..view.page_count())
                                .filter(|&ordinal| {
                                    let (first, last) = view.page_key_bounds(ordinal);
                                    keys.range(first..=last).next().is_some()
                                })
                                .collect();
                            let page_reads = async {
                                let mut records = Records::new();
                                let mut pages =
                                    futures::stream::iter(matching.into_iter().map(|ordinal| {
                                        let view = view.clone();
                                        let key = &key;
                                        async move {
                                            let page = cache
                                                .packed_page_keys(
                                                    blobs,
                                                    key,
                                                    view.as_ref(),
                                                    ordinal,
                                                    keys,
                                                )
                                                .await?;
                                            Ok::<_, Error>((ordinal, page))
                                        }
                                    }))
                                    .buffer_unordered(4);
                                while let Some((ordinal, page)) =
                                    futures::TryStreamExt::try_next(&mut pages).await?
                                {
                                    let (first, last) = view.page_key_bounds(ordinal);
                                    for &requested in keys.range(first..=last) {
                                        if let Some(record) = page.get(requested) {
                                            records.insert(requested.to_owned(), record.clone());
                                        }
                                    }
                                }
                                Ok::<_, Error>(records)
                            };
                            let delta_read = async {
                                if keys.is_empty() || !view.has_delta_overlay() {
                                    return Ok(None);
                                }
                                cache
                                    .delta_overlay_for_keys(blobs, view.as_ref(), &key, keys)
                                    .await
                                    .map(Some)
                            };
                            let (mut records, delta_overlay) =
                                tokio::try_join!(page_reads, delta_read)?;
                            if let Some(delta_overlay) = delta_overlay {
                                for &requested in keys.iter() {
                                    if let Some(record) = delta_overlay.records.get(requested) {
                                        records.insert(requested.to_owned(), record.clone());
                                    } else if delta_overlay.changed.contains(requested) {
                                        records.remove(requested);
                                    }
                                }
                            }
                            records
                        } else {
                            factory
                                .keys(blobs, id, &snapshot.schema, manifest, keys)
                                .await?
                        }
                    } else {
                        factory
                            .keys(blobs, id, &snapshot.schema, manifest, keys)
                            .await?
                    };
                    (TrackedArc::untracked(records), None)
                }
                Materialization::Vectors(None) => {
                    let (records, _) = factory
                        .records(blobs, id, &snapshot.schema, manifest)
                        .await?;
                    (TrackedArc::untracked(records), None)
                }
            };
            if let (Some(timing), Some(started)) = (timing.as_deref_mut(), started) {
                timing.checkpoint_load = started.elapsed();
            }
            (manifest.indexed_through, records, archive)
        }
        None => (0, TrackedArc::untracked(BTreeMap::new()), None),
    };
    snapshot
        .wal
        .retain(|wal| wal.token.last_sequence > indexed_through);
    let has_tail = !snapshot.wal.is_empty();
    // Checkpoint loading already validated records, order and sequences.
    // Complete membership above ensures an empty tail ends at the cursor.
    if !has_tail
        && (matches!(mode, Materialization::Vectors(Some(_)))
            || (matches!(mode, Materialization::Keys(_, _)) && base.is_empty()))
    {
        return Ok((snapshot.cursor, base, None));
    }
    let cache = match &mode {
        Materialization::Vectors(cache) | Materialization::Keys(_, cache) => cache,
        Materialization::Original(_) => &None,
    };
    if let Some(keys) = newest_keys
        && has_tail
    {
        let mut unresolved: BTreeSet<String> = keys.iter().map(|key| (*key).to_owned()).collect();
        let mut records = base.unwrap_or_clone();
        let mut checkpoint_schema = (!records.is_empty()).then(|| snapshot.schema.clone());
        let summaries = cache
            .and_then(|c| c.wal_key_summaries.as_ref())
            .map(|cache| {
                let hashes = keys
                    .iter()
                    .map(|key| WalKeySummary::fingerprint(key))
                    .collect::<Vec<_>>();
                (cache, hashes)
            });
        let candidate_refs: Vec<crate::WalRef> = snapshot
            .wal
            .iter()
            .filter(|reference| {
                !summaries.as_ref().is_some_and(|(cache, hashes)| {
                    WalKeySummary::excludes_chunk(
                        cache,
                        id,
                        &snapshot.schema,
                        std::slice::from_ref(*reference),
                        hashes,
                    )
                })
            })
            .cloned()
            .collect();
        // The base is already authenticated. Walk only non-excluded post-checkpoint
        // slots newest-first. Once a key has a winning mutation, older values cannot supersede it.
        for refs in candidate_refs.rchunks(budget.fetch_width) {
            if unresolved.is_empty() {
                break;
            }
            let batches = load_wal_refs(
                blobs,
                id,
                &snapshot.schema,
                refs,
                *cache,
                budget,
                timing.as_deref_mut(),
            )
            .await?;
            let permit =
                materialized_read_cpu_permit(cpu.clone(), timing.as_deref_mut(), "wal_replay")
                    .await?;
            let started = timing.is_some().then(Instant::now);
            let chunk_refs = refs.to_vec();
            let validate_base = checkpoint_schema.take();
            let clock = timing
                .as_ref()
                .and_then(|t| t.replay_thread_cpu_ns)
                .map(|f| (Instant::now(), f));
            let (result, worker) = tokio::task::spawn_blocking(move || {
                let _permit = permit;
                replay_worker(batches, clock, move |batches| {
                    if let Some(schema) = validate_base {
                        crate::validate_checkpoint_records(&schema, &records, indexed_through)?;
                    }
                    for (reference, batch) in chunk_refs.iter().zip(batches.iter()).rev() {
                        let mut sequence = reference.token.last_sequence;
                        for mutation in batch.mutations.iter().rev() {
                            match mutation {
                                Mutation::Upsert { document }
                                    if unresolved.remove(&document.key) =>
                                {
                                    records.insert(
                                        document.key.clone(),
                                        VersionedDocument {
                                            sequence,
                                            document: document.clone(),
                                        },
                                    );
                                }
                                Mutation::Delete { key } if unresolved.remove(key) => {
                                    records.remove(key);
                                }
                                _ => {}
                            }
                            sequence -= 1;
                        }
                    }
                    Ok::<_, Error>((unresolved, records))
                })
            })
            .await
            .map_err(|_| Error::Dependency("key replay worker failed".into()))?;
            if let Some(t) = timing.as_deref_mut() {
                t.replay_worker.add(worker);
            }
            (unresolved, records) = result?;
            if let (Some(timing), Some(started)) = (timing.as_deref_mut(), started) {
                timing.replay += started.elapsed();
            }
        }
        if let Some(schema) = checkpoint_schema.take() {
            let permit =
                materialized_read_cpu_permit(cpu.clone(), timing.as_deref_mut(), "wal_replay")
                    .await?;
            let started = timing.is_some().then(Instant::now);
            let clock = timing
                .as_ref()
                .and_then(|t| t.replay_thread_cpu_ns)
                .map(|f| (Instant::now(), f));
            let (result, worker) = tokio::task::spawn_blocking(move || {
                let _permit = permit;
                replay_worker(
                    Vec::<TrackedArc<wal_batch_budget::BudgetedWalBatch>>::new(),
                    clock,
                    move |_| {
                        crate::validate_checkpoint_records(&schema, &records, indexed_through)?;
                        Ok::<_, Error>(records)
                    },
                )
            })
            .await
            .map_err(|_| Error::Dependency("key replay worker failed".into()))?;
            if let Some(t) = timing.as_deref_mut() {
                t.replay_worker.add(worker);
            }
            records = result?;
            if let (Some(timing), Some(started)) = (timing.as_deref_mut(), started) {
                timing.replay += started.elapsed();
            }
        }
        return Ok((snapshot.cursor, TrackedArc::untracked(records), None));
    }
    let batches = load_wal(blobs, id, &snapshot, *cache, budget, timing.as_deref_mut()).await?;
    if let Materialization::Original(Some(changed)) = mode {
        changed.extend(
            batches
                .iter()
                .flat_map(|batch| &batch.mutations)
                .map(|mutation| match mutation {
                    Mutation::Upsert { document } => document.key.clone(),
                    Mutation::Delete { key } => key.clone(),
                }),
        );
    }
    let cursor = snapshot.cursor;
    let started = timing.is_some().then(Instant::now);
    let cpu = materialized_read_cpu_permit(cpu, timing.as_deref_mut(), "wal_replay").await?;
    #[cfg(test)]
    let replay_budget = budget.clone();
    let clock = timing
        .as_ref()
        .and_then(|t| t.replay_thread_cpu_ns)
        .map(|f| (Instant::now(), f));
    let (result, worker) = tokio::task::spawn_blocking(move || {
        let _permit = cpu;
        let result = replay_worker(batches, clock, |batches| {
            let result = crate::replay_borrowed(
                &snapshot,
                batches.iter().map(|batch| batch.batch()),
                indexed_through,
                base.unwrap_or_clone(),
            );
            #[cfg(test)]
            let result = replay_budget.complete_replay_for_test(result);
            result
        });
        #[cfg(test)]
        replay_budget.after_batch_drop_for_test();
        result
    })
    .await
    .map_err(|_| Error::Dependency("replay worker failed".into()))?;
    if let Some(t) = timing.as_deref_mut() {
        t.replay_worker.add(worker);
    }
    let records = result?;
    if let (Some(timing), Some(started)) = (timing, started) {
        timing.replay = started.elapsed();
    }
    Ok((
        cursor,
        TrackedArc::untracked(records),
        if has_tail { None } else { archive },
    ))
}

enum WalRead {
    Live(
        TrackedArc<wal_batch_budget::BudgetedWalBatch>,
        Option<usize>,
    ),
    Cached(TrackedArc<wal_batch_budget::BudgetedWalBatch>),
    Fetched(bytes::Bytes, Option<WalFlightParticipant>),
}

struct WalFetchTiming<'a> {
    summary: &'a mut MaterializationTiming,
    attempts: &'a AtomicU64,
}

impl Drop for WalFetchTiming<'_> {
    fn drop(&mut self) {
        self.summary.wal_blob_fetches += self.attempts.load(Relaxed);
    }
}

#[derive(Clone, Copy)]
struct WalKeyRef<'a> {
    index: &'a IndexId,
    schema: &'a IndexSchema,
    reference: &'a WalRef,
}

impl Hash for WalKeyRef<'_> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.index.hash(state);
        self.schema.hash(state);
        read_cache::hash_object_ref_fast(&self.reference.object, state);
        self.reference.token.hash(state);
        self.reference.request_id.hash(state);
        self.reference.digest.hash(state);
        self.reference.slot.hash(state);
    }
}

impl read_cache::KeyEquivalent<WalKey> for WalKeyRef<'_> {
    #[inline]
    fn equivalent(&self, key: &WalKey) -> bool {
        self.index == &key.index && self.schema == &key.schema && self.reference == &key.reference
    }

    #[inline]
    fn tenant(&self) -> &str {
        &self.index.tenant
    }
}

fn live_wal_verified_ref(
    cache: Option<&SnapshotCache>,
    key_ref: &WalKeyRef<'_>,
    owner: &SharedWalBatchBudget,
) -> Option<TrackedArc<wal_batch_budget::BudgetedWalBatch>> {
    let live_wal = cache?.live_wal.as_ref()?;
    let entry = live_wal.get_ref(key_ref)?;
    let batch = entry.lock().expect("live WAL batch").batch.upgrade()?;
    batch.reserved_by(owner).then_some(batch)
}

async fn fetch_wal<'a>(
    blobs: SnapshotReadRef<'_>,
    id: &IndexId,
    schema: &IndexSchema,
    reference: &'a WalRef,
    cache: Option<&SnapshotCache>,
    attempts: Option<&AtomicU64>,
    budget: &SharedWalBatchBudget,
) -> Result<(&'a WalRef, Option<WalKey>, WalRead)> {
    let cache = cache.filter(|cache| {
        cache
            .wal_decode_flights
            .as_ref()
            .is_none_or(|(owner, _)| owner.shares_budget_with(budget))
    });
    let key_ref = WalKeyRef {
        index: id,
        schema,
        reference,
    };
    if let Some(batch) = cache.and_then(|cache| cache.wal.get_ref(&key_ref)) {
        return Ok((reference, None, WalRead::Cached(batch)));
    }
    if let Some(batch) = live_wal_verified_ref(cache, &key_ref, budget) {
        return Ok((reference, None, WalRead::Live(batch, None)));
    }
    let key = cache.map(|_| WalKey {
        index: id.clone(),
        schema: schema.clone(),
        reference: reference.clone(),
    });
    let fetch = async {
        if let Some(attempts) = attempts {
            attempts.fetch_add(1, Relaxed);
        }
        blobs.get(&reference.object).await
    };
    let fetch_key = key.as_ref();
    let fetch = || async move {
        match cache
            .and_then(|cache| cache.wal_loads.as_ref())
            .zip(fetch_key)
        {
            Some((loads, key)) => loads.read(key, fetch).await,
            None => fetch.await,
        }
    };
    let participant = cache.and_then(|cache| {
        let (_, slots) = cache.wal_decode_flights.as_ref()?;
        cache.live_wal.as_ref()?.participate(key.as_ref()?, slots)
    });
    // Any waiter may initialize when the preceding initializer cancels.
    // A participant holds no GET permit while waiting on either cell.
    let bytes = match &participant {
        Some(p) => p.flight.payload.get_or_try_init(fetch).await?.clone(),
        None => fetch().await?,
    };
    let read = if participant.is_some() {
        WalRead::Fetched(bytes, participant)
    } else {
        match cache.and_then(|cache| cache.live_wal.as_ref()?.verified(key.as_ref()?, budget)) {
            Some(batch) => WalRead::Live(batch, Some(bytes.len())),
            None => WalRead::Fetched(bytes, None),
        }
    };
    Ok((reference, key, read))
}

pub(super) fn retain_wal_batch_with_cache_eviction(
    budget: &SharedWalBatchBudget,
    cache: &SnapshotCache,
    tenant: &str,
    batch: s3v_proto::WalBatch,
    object_bytes: u64,
) -> Result<wal_batch_budget::BudgetedWalBatch> {
    if object_bytes > budget.capacity_bytes() as u64 {
        return Err(budget.record_rejected());
    }
    const MAX_EVICTIONS: usize = 512;
    const MAX_ZERO_PROGRESS: usize = 16;
    let mut pending = batch;
    let mut zero_progress = 0usize;
    for _ in 0..MAX_EVICTIONS {
        match budget.try_retain_quiet(pending, object_bytes) {
            Ok(retained) => return Ok(retained),
            Err(returned) => {
                pending = returned;
                let before_reserved = budget.reserved_bytes();
                // Evict one entry at a time so reclamation stops as soon as space suffices
                // without over-evicting quiet tenants in a single batch.
                if cache.wal.evict_for_wal_budget(tenant, 1) == 0 {
                    return Err(budget.record_rejected());
                }
                if budget.reserved_bytes() >= before_reserved {
                    zero_progress += 1;
                    if zero_progress >= MAX_ZERO_PROGRESS {
                        return Err(budget.record_rejected());
                    }
                } else {
                    zero_progress = 0;
                }
            }
        }
    }
    budget
        .try_retain_quiet(pending, object_bytes)
        .map_err(|_| budget.record_rejected())
}

pub(super) async fn load_wal(
    blobs: SnapshotReadRef<'_>,
    id: &IndexId,
    snapshot: &Snapshot,
    cache: Option<&SnapshotCache>,
    budget: &SharedWalBatchBudget,
    timing: Option<&mut MaterializationTiming>,
) -> Result<Vec<TrackedArc<wal_batch_budget::BudgetedWalBatch>>> {
    load_wal_refs(
        blobs,
        id,
        &snapshot.schema,
        &snapshot.wal,
        cache,
        budget,
        timing,
    )
    .await
}

pub(super) async fn load_wal_refs(
    blobs: SnapshotReadRef<'_>,
    id: &IndexId,
    schema: &IndexSchema,
    refs: &[WalRef],
    cache: Option<&SnapshotCache>,
    budget: &SharedWalBatchBudget,
    timing: Option<&mut MaterializationTiming>,
) -> Result<Vec<TrackedArc<wal_batch_budget::BudgetedWalBatch>>> {
    let calls = AtomicU64::new(0);
    let attempts = timing.is_some().then_some(&calls);
    // Ordered prefetch can issue sibling GETs before the consumer sees the
    // first result. Flush attempts on errors and caller cancellation as well.
    let mut timing = timing.map(|summary| WalFetchTiming {
        summary,
        attempts: &calls,
    });
    let mut batches = Vec::with_capacity(refs.len());
    let mut references = refs.iter();
    let mut pending = futures::stream::FuturesOrdered::new();
    loop {
        let started = timing.is_some().then(Instant::now);
        let next = if budget.fetch_width == 1 {
            let Some(reference) = references.next() else {
                break;
            };
            fetch_wal(blobs, id, schema, reference, cache, attempts, budget).await
        } else {
            while pending.len() < budget.fetch_width {
                let Some(reference) = references.next() else {
                    break;
                };
                pending.push_back(fetch_wal(
                    blobs, id, schema, reference, cache, attempts, budget,
                ));
            }
            let Some(next) = pending.next().await else {
                break;
            };
            next
        };
        let (reference, key, read) = next?;
        let received = timing.is_some().then(Instant::now);
        let (payload, participant) = match read {
            WalRead::Live(batch, fetched_bytes) => {
                if let Some(t) = timing.as_mut() {
                    t.summary.wal_retention.live_decode_hits += 1;
                    if let Some(bytes) = fetched_bytes {
                        t.summary.wal_retention.live_hits_after_fetch += 1;
                        t.summary.wal_batch_bytes += bytes as u64;
                        t.summary.object_reads += received.unwrap() - started.unwrap();
                    } else {
                        super::explain::record_wal_cache_hit(1);
                        t.summary.wal_cache_hits += 1;
                    }
                } else if fetched_bytes.is_none() {
                    super::explain::record_wal_cache_hit(1);
                }
                batches.push(batch);
                continue;
            }
            WalRead::Cached(batch) => {
                if let Some(owner) = cache
                    && let Some(summaries) = &owner.wal_key_summaries
                    && reference.slot.is_some()
                {
                    let key_ref = WalKeyRef {
                        index: id,
                        schema,
                        reference,
                    };
                    if summaries.get_ref(&key_ref).is_none() {
                        let identity = WalKey {
                            index: id.clone(),
                            schema: schema.clone(),
                            reference: reference.clone(),
                        };
                        WalKeySummary::remember(summaries, &owner.wal, &identity, batch.batch());
                    }
                }
                if let Some(timing) = timing.as_mut() {
                    timing.summary.wal_cache_hits += 1;
                }
                super::explain::record_wal_cache_hit(1);
                batches.push(batch);
                continue;
            }
            WalRead::Fetched(payload, participant) => (payload, participant),
        };
        const WAL_DECODE_OFFLOAD_BYTES: usize = 4096;
        const WAL_DECODE_MAX_BLOCKING_WORKERS: usize = 64;
        static WAL_DECODE_WORKER_SLOTS: std::sync::LazyLock<Arc<Semaphore>> =
            std::sync::LazyLock::new(|| Arc::new(Semaphore::new(WAL_DECODE_MAX_BLOCKING_WORKERS)));
        let mut initialized = false;
        let decode_and_retain = || async {
            initialized = true;
            if let Some(timing) = timing.as_mut() {
                timing.summary.wal_batch_bytes += payload.len() as u64;
                timing.summary.wal_retention.decoded_batches += 1;
            }
            let batch = if payload.len() >= WAL_DECODE_OFFLOAD_BYTES {
                // Hold the worker slot inside the blocking closure so cancelling a caller
                // cannot spawn unbounded detached WAL decodes while prior workers finish.
                let decode_permit = Arc::clone(&WAL_DECODE_WORKER_SLOTS)
                    .acquire_owned()
                    .await
                    .map_err(|_| Error::Dependency("WAL decode worker slots closed".into()))?;
                let id_owned = id.clone();
                let schema_owned = schema.clone();
                let reference_owned = reference.clone();
                let payload_owned = payload.clone();
                tokio::task::spawn_blocking(move || {
                    let _decode_permit = decode_permit;
                    crate::decode_wal_payload(
                        &id_owned,
                        &schema_owned,
                        &reference_owned,
                        &payload_owned,
                    )
                })
                .await
                .map_err(|_| Error::Dependency("WAL decode worker failed".into()))??
            } else {
                crate::decode_wal_payload(id, schema, reference, &payload)?
            };
            if let (Some(timing), Some(started), Some(received)) =
                (timing.as_mut(), started, received)
            {
                timing.summary.object_reads += received - started;
                timing.summary.wal_decode += received.elapsed();
            }
            let batch = if let Some((cache, key)) = cache.zip(key) {
                if let Some(summaries) = &cache.wal_key_summaries {
                    WalKeySummary::remember(summaries, &cache.wal, &key, &batch);
                }
                let batch = retain_wal_batch_with_cache_eviction(
                    budget,
                    cache,
                    &key.index.tenant,
                    batch,
                    reference.object.bytes,
                )?;
                let charge = 1024 + payload.len() * 4 + batch.mutations.len() * 512;
                let retention = timing.as_mut().map(|t| &mut t.summary.wal_retention);
                let live_key = cache.live_wal.as_ref().map(|_| key.clone());
                let batch = if let Some(summaries) = &cache.wal_key_summaries {
                    // Both insertion paths lock summaries before batches so a concurrent
                    // reservation cannot spend the same free bytes.
                    let _summaries_guard = summaries.evict_lock.lock().expect("WAL key summaries");
                    cache.wal.remember_with_budget(
                        key,
                        batch,
                        charge,
                        cache.wal.budget.saturating_sub(summaries.bytes()),
                        retention,
                    )
                } else {
                    cache
                        .wal
                        .remember_with_budget(key, batch, charge, cache.wal.budget, retention)
                };
                if let Some((live, identity)) = cache.live_wal.as_ref().zip(live_key.as_ref()) {
                    live.observe(identity, &batch);
                }
                batch
            } else {
                TrackedArc::untracked(budget.retain(batch, reference.object.bytes)?)
            };
            Ok::<_, Error>(batch)
        };
        let batch = match participant {
            Some(p) => p
                .flight
                .batch
                .get_or_try_init(decode_and_retain)
                .await?
                .clone(),
            None => decode_and_retain().await?,
        };
        if !initialized {
            super::explain::record_wal_cache_hit(1);
            if let Some(t) = timing.as_mut() {
                t.summary.wal_cache_hits += 1;
                t.summary.wal_retention.coalesced_decodes += 1;
            }
        }
        batches.push(batch);
    }
    Ok(batches)
}

pub async fn checkpoint_tail(
    blobs: SnapshotReadRef<'_>,
    id: &IndexId,
    mut snapshot: Snapshot,
    budget: &SharedWalBatchBudget,
) -> Result<(BTreeSet<String>, Records)> {
    crate::validate_snapshot_membership(&snapshot)?;
    let watermark = snapshot
        .manifest
        .as_ref()
        .map_or(0, |manifest| manifest.indexed_through);
    snapshot
        .wal
        .retain(|wal| wal.token.last_sequence > watermark);
    let batches = load_wal(blobs, id, &snapshot, None, budget, None).await?;
    let records = crate::replay_borrowed(
        &snapshot,
        batches.iter().map(|batch| batch.batch()),
        watermark,
        BTreeMap::new(),
    )?;
    let changed = batches
        .iter()
        .flat_map(|batch| &batch.mutations)
        .map(|mutation| match mutation {
            Mutation::Upsert { document } => document.key.clone(),
            Mutation::Delete { key } => key.clone(),
        })
        .collect();
    drop(batches);
    Ok((changed, records))
}

/// Materialized page of versioned documents that retains its `SharedWalBatchBudget`
/// reservation for as long as the caller keeps the page (or derived records) alive.
#[derive(Debug)]
pub struct MaterializedVectorPage {
    documents: Vec<VersionedDocument>,
    reservation: Option<super::wal_batch_budget::WalBatchReservation>,
}

impl MaterializedVectorPage {
    pub fn empty() -> Self {
        Self {
            documents: Vec::new(),
            reservation: None,
        }
    }

    pub fn documents(&self) -> &[VersionedDocument] {
        &self.documents
    }

    /// Filter kept records in place, truncate to `max_len`, and immediately shrink the held
    /// budget reservation to the retained subset without ever leaving records unbudgeted.
    pub fn filter_and_truncate<F>(&mut self, mut keep: F, max_len: usize)
    where
        F: FnMut(&VersionedDocument) -> bool,
    {
        self.documents.retain(|doc| keep(doc));
        self.documents.truncate(max_len);
        self.recompute_reservation();
    }

    /// Sort, deduplicate by document key, and truncate a merged vector page buffer in place.
    pub fn merge_sorted_vec(
        dst: &mut Vec<VersionedDocument>,
        other: Vec<VersionedDocument>,
        max_len: usize,
    ) {
        dst.extend(other);
        dst.sort_by(|a, b| a.document.key.cmp(&b.document.key));
        dst.dedup_by(|a, b| a.document.key == b.document.key);
        dst.truncate(max_len);
    }

    /// Merge another budgeted vector page in sorted key order, deduplicate, truncate to
    /// `max_len`, and combine+shrink both pages' budget reservations atomically so no live
    /// returned record becomes unbudgeted during the merge.
    pub fn merge_sorted(&mut self, mut other: Self, max_len: usize) {
        let incoming = std::mem::take(&mut other.documents);
        Self::merge_sorted_vec(&mut self.documents, incoming, max_len);
        match (&mut self.reservation, other.reservation.take()) {
            (Some(left), Some(right)) => left.absorb(right),
            (None, Some(right)) => self.reservation = Some(right),
            (_, None) => {}
        }
        self.recompute_reservation();
    }

    fn recompute_reservation(&mut self) {
        let kept_bytes = self.documents.iter().fold(0u64, |acc, doc| {
            acc.saturating_add(super::cache::document_charge(&doc.document) as u64)
        });
        if let Some(res) = self.reservation.as_mut() {
            res.shrink_to(kept_bytes);
        }
        if kept_bytes == 0 {
            self.reservation = None;
        }
    }
}

impl std::ops::Deref for MaterializedVectorPage {
    type Target = [VersionedDocument];

    fn deref(&self) -> &Self::Target {
        &self.documents
    }
}

impl<'a> IntoIterator for &'a MaterializedVectorPage {
    type Item = &'a VersionedDocument;
    type IntoIter = std::slice::Iter<'a, VersionedDocument>;

    fn into_iter(self) -> Self::IntoIter {
        self.documents.iter()
    }
}

enum SelectedPageItem<'a> {
    Checkpoint(VersionedDocument),
    Wal(u64, &'a s3v_proto::Document),
}

#[allow(clippy::too_many_arguments)]
pub async fn materialize_vector_page(
    blobs: SnapshotReadRef<'_>,
    factory: &dyn ProtectedCheckpointFactory,
    id: &IndexId,
    mut snapshot: Snapshot,
    cache: Option<&SnapshotCache>,
    budget: &SharedWalBatchBudget,
    after: &str,
    limit: usize,
) -> Result<MaterializedVectorPage> {
    crate::validate_id(id)?;
    crate::validate_snapshot_membership(&snapshot)?;
    let indexed_through = snapshot
        .manifest
        .as_ref()
        .map_or(0, |manifest| manifest.indexed_through);
    snapshot
        .wal
        .retain(|wal| wal.token.last_sequence > indexed_through);
    let batches = load_wal(blobs, id, &snapshot, cache, budget, None).await?;
    let per_key_overhead = if snapshot.manifest.is_some() {
        128u64
    } else {
        64u64
    };
    let mut transient_reservations = Vec::new();
    let mut pending_index_bytes = 0u64;
    let mut tracked_keys = 0usize;
    let latest = crate::replay_borrowed_page_overlay(
        &snapshot,
        batches.iter().map(|batch| batch.batch()),
        indexed_through,
        after,
        |key| {
            tracked_keys += 1;
            pending_index_bytes = pending_index_bytes
                .saturating_add(per_key_overhead)
                .saturating_add(key.len() as u64);
            if tracked_keys.is_multiple_of(64) {
                let bytes = std::mem::take(&mut pending_index_bytes);
                transient_reservations.push(budget.reserve_transient_bytes(bytes)?);
            }
            Ok(())
        },
    )?;
    if pending_index_bytes > 0 {
        transient_reservations.push(budget.reserve_transient_bytes(pending_index_bytes)?);
    }

    let records = match &snapshot.manifest {
        Some(manifest) => {
            let changed: BTreeSet<&str> = latest.keys().copied().collect();
            factory
                .page(
                    blobs,
                    id,
                    &snapshot.schema,
                    manifest,
                    after,
                    limit,
                    &changed,
                )
                .await?
        }
        None => BTreeMap::new(),
    };
    let mut ckpt_iter = records.into_values().peekable();
    let mut wal_iter = latest.into_values().flatten().peekable();
    let mut selected = Vec::with_capacity(limit.min(1024));
    while selected.len() < limit {
        match (ckpt_iter.peek(), wal_iter.peek()) {
            (Some(ckpt), Some((_, wal))) => {
                let take_wal = wal.key.as_str() <= ckpt.document.key.as_str();
                let equal = wal.key == ckpt.document.key;
                if take_wal {
                    let (seq, doc) = wal_iter.next().expect("peeked WAL entry");
                    if equal {
                        ckpt_iter.next();
                    }
                    selected.push(SelectedPageItem::Wal(seq, doc));
                } else {
                    let doc = ckpt_iter.next().expect("peeked checkpoint entry");
                    selected.push(SelectedPageItem::Checkpoint(doc));
                }
            }
            (Some(_), None) => {
                selected.push(SelectedPageItem::Checkpoint(
                    ckpt_iter.next().expect("peeked checkpoint entry"),
                ));
            }
            (None, Some(_)) => {
                let (seq, doc) = wal_iter.next().expect("peeked WAL entry");
                selected.push(SelectedPageItem::Wal(seq, doc));
            }
            (None, None) => break,
        }
    }
    drop(ckpt_iter);
    drop(wal_iter);

    let retained_bytes = selected.iter().fold(0u64, |acc, item| match item {
        SelectedPageItem::Checkpoint(doc) => {
            acc.saturating_add(super::cache::document_charge(&doc.document) as u64)
        }
        SelectedPageItem::Wal(_, doc) => {
            acc.saturating_add(super::cache::document_charge(doc) as u64)
        }
    });
    let retained_reservation = if retained_bytes > 0 {
        Some(budget.reserve_transient_bytes(retained_bytes)?)
    } else {
        None
    };
    let documents = selected
        .into_iter()
        .map(|item| match item {
            SelectedPageItem::Checkpoint(doc) => doc,
            SelectedPageItem::Wal(sequence, doc) => VersionedDocument {
                sequence,
                document: doc.clone(),
            },
        })
        .collect();
    drop(batches);
    drop(transient_reservations);
    Ok(MaterializedVectorPage {
        documents,
        reservation: retained_reservation,
    })
}

#[cfg(test)]
mod slice2_wal_replay_tests {
    use super::*;
    use crate::snapshot::{
        CanonicalPageIdentity, CentroidPageData, CompactPageRecords, ProtectedCandidateBatch,
        ProtectedCheckpointView, ProtectedView, SharedCompactWorkspaceBudget,
        SharedDecodedCentroidPageBudget, SnapshotRead, UnitObserver,
    };
    use s3v_proto::{
        CommitToken, Document, FORMAT_VERSION, ManifestRef, Metric, ObjectRef, WalBatch, WalRef,
    };
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::sync::Notify;

    struct OverlapKeyView {
        page: (ObjectRef, Records),
        delta_entered: Arc<Notify>,
        page_entered: Arc<Notify>,
        delta_release: Arc<Notify>,
        page_release: Arc<Notify>,
        page_key_reads: AtomicUsize,
        delta_key_reads: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl ProtectedCheckpointView for OverlapKeyView {
        fn packed(&self) -> bool {
            true
        }
        fn page_count(&self) -> usize {
            1
        }
        fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
            true
        }
        fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
            CanonicalPageIdentity {
                object: std::borrow::Cow::Borrowed(&self.page.0),
                watermark: 1,
                first: "a",
                last: "z",
                bytes: self.page.0.bytes,
                summary: None,
            }
        }
        fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
            None
        }
        fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
            None
        }
        async fn load_delta_overlay(
            &self,
            _: SnapshotReadRef<'_>,
        ) -> Result<(BTreeSet<String>, Records)> {
            panic!("should use key-filtered load_delta_overlay_for_keys");
        }
        async fn load_delta_overlay_for_keys(
            &self,
            _: SnapshotReadRef<'_>,
            keys: &BTreeSet<&str>,
        ) -> Result<(BTreeSet<String>, Records)> {
            assert!(keys.contains("a"));
            self.delta_key_reads.fetch_add(1, Ordering::SeqCst);
            let released = self.delta_release.notified();
            tokio::pin!(released);
            released.as_mut().enable();
            self.delta_entered.notify_one();
            released.await;
            Ok((BTreeSet::new(), BTreeMap::new()))
        }
        async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
            panic!("should use key-filtered read_page_keys");
        }
        async fn read_page_keys(
            &self,
            _: SnapshotReadRef<'_>,
            _: usize,
            keys: &BTreeSet<&str>,
        ) -> Result<Records> {
            self.page_key_reads.fetch_add(1, Ordering::SeqCst);
            let released = self.page_release.notified();
            tokio::pin!(released);
            released.as_mut().enable();
            self.page_entered.notify_one();
            released.await;
            Ok(self
                .page
                .1
                .iter()
                .filter(|(k, _)| keys.contains(k.as_str()))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect())
        }
        async fn read_centroid_page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
        ) -> Result<CentroidPageData> {
            unreachable!()
        }
        async fn read_centroid_page_with_budget(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: &SharedDecodedCentroidPageBudget,
        ) -> Result<CentroidPageData> {
            unreachable!()
        }
        async fn read_rerank_page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
        ) -> Result<Vec<VersionedDocument>> {
            unreachable!()
        }
        async fn read_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _: usize,
            _: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            unreachable!()
        }
        async fn read_rerank_page_with_workspace(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: &SharedCompactWorkspaceBudget,
        ) -> Result<CompactPageRecords> {
            unreachable!()
        }
        async fn read_candidate_batch(
            &self,
            _: SnapshotReadRef<'_>,
            _: &ObjectRef,
            _: s3v_index::Encoding,
        ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
            unreachable!()
        }
    }

    struct RecordFactory {
        view: Arc<OverlapKeyView>,
        record_view_opens: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl ProtectedCheckpointFactory for RecordFactory {
        async fn original(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<(Records, Option<TextArchiveData>)> {
            unreachable!()
        }
        async fn records(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<(Records, u64)> {
            unreachable!()
        }
        async fn keys(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
            _: &BTreeSet<&str>,
        ) -> Result<Records> {
            unreachable!()
        }
        async fn page(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
            _: &str,
            _: usize,
            _: &BTreeSet<&str>,
        ) -> Result<Records> {
            unreachable!()
        }
        async fn open_view(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<ProtectedView> {
            panic!("point read should call open_record_view");
        }
        async fn open_record_view(
            &self,
            _: SnapshotReadRef<'_>,
            _: &IndexId,
            _: &IndexSchema,
            _: &ManifestRef,
        ) -> Result<ProtectedView> {
            self.record_view_opens.fetch_add(1, Ordering::SeqCst);
            Ok(self.view.clone())
        }
    }

    struct MapWalStore {
        blobs: Mutex<HashMap<String, bytes::Bytes>>,
        fetched: Mutex<Vec<String>>,
    }

    #[async_trait::async_trait]
    impl SnapshotRead for MapWalStore {
        async fn get(&self, reference: &ObjectRef) -> Result<bytes::Bytes> {
            self.fetched.lock().unwrap().push(reference.key.clone());
            self.blobs
                .lock()
                .unwrap()
                .get(&reference.key)
                .cloned()
                .ok_or_else(|| Error::Corrupt("missing WAL blob".into()))
        }
    }

    #[tokio::test]
    async fn materialize_vector_keys_overlaps_delta_overlay_uses_key_reads_and_skips_excluded_wal()
    {
        let id = IndexId {
            tenant: "t".into(),
            index: "i".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let doc_a = VersionedDocument {
            sequence: 1,
            document: Document {
                key: "a".into(),
                vector: vec![1.0, 2.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        };
        let doc_b = VersionedDocument {
            sequence: 2,
            document: Document {
                key: "b".into(),
                vector: vec![3.0, 4.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        };
        let view = Arc::new(OverlapKeyView {
            page: (
                ObjectRef {
                    key: "page-0".into(),
                    sha256: "1".repeat(64),
                    bytes: 64,
                },
                BTreeMap::from([("a".into(), doc_a.clone()), ("b".into(), doc_b)]),
            ),
            delta_entered: Arc::new(Notify::new()),
            page_entered: Arc::new(Notify::new()),
            delta_release: Arc::new(Notify::new()),
            page_release: Arc::new(Notify::new()),
            page_key_reads: AtomicUsize::new(0),
            delta_key_reads: AtomicUsize::new(0),
        });
        let factory = Arc::new(RecordFactory {
            view: view.clone(),
            record_view_opens: AtomicUsize::new(0),
        });
        let mut cache =
            SnapshotCache::new(4 * 1024 * 1024, factory.clone(), Arc::new(UnitObserver));
        cache.share_checkpoint_loads(false);
        cache.enable_wal_key_summaries();

        let slot1_key = s3v_format::layout::slot_key(&id, 1).unwrap();
        let slot2_key = s3v_format::layout::slot_key(&id, 2).unwrap();
        let ref1 = WalRef {
            request_id: "r1".into(),
            digest: "2".repeat(64),
            object: ObjectRef {
                key: slot1_key.clone(),
                sha256: "3".repeat(64),
                bytes: 64,
            },
            slot: Some(1),
            token: CommitToken {
                first_sequence: 2,
                last_sequence: 2,
            },
        };
        // Populate summary for slot 1 containing only "other", and slot 2 is uncached in summaries.
        let batch1 = WalBatch {
            format_version: FORMAT_VERSION,
            index: id.clone(),
            schema_version: FORMAT_VERSION,
            request_id: "r1".into(),
            mutations: vec![Mutation::Delete {
                key: "other".into(),
            }],
        };
        WalKeySummary::remember(
            cache.wal_key_summaries.as_ref().unwrap(),
            &cache.wal,
            &WalKey {
                index: id.clone(),
                schema: schema.clone(),
                reference: ref1.clone(),
            },
            &batch1,
        );
        let batch2 = WalBatch {
            format_version: FORMAT_VERSION,
            index: id.clone(),
            schema_version: FORMAT_VERSION,
            request_id: "r2".into(),
            mutations: vec![Mutation::Delete {
                key: "other2".into(),
            }],
        };
        let batch2_digest = s3v_format::layout::checksum(&serde_json::to_vec(&batch2).unwrap());
        let token2 = CommitToken {
            first_sequence: 3,
            last_sequence: 3,
        };
        let slot2_record = s3v_proto::slot::SlotRecord::Data(s3v_proto::slot::SlotData {
            plan: s3v_proto::slot::SlotPlan {
                header: s3v_proto::slot::SlotHeader {
                    slot_format_version: s3v_proto::slot::SLOT_FORMAT_VERSION,
                    index: id.clone(),
                    slot: 2,
                    kind: s3v_proto::slot::SlotKind::Data,
                    epoch: 1,
                    owner: "w".into(),
                    attempt_id: "00000000-0000-4000-8000-000000000001".into(),
                },
                schema_version: schema.version,
                request_id: "r2".into(),
                batch_digest: batch2_digest.clone(),
                token: token2.clone(),
            },
            batch: batch2,
        });
        let slot2_bytes = s3v_format::slot::encode_slot(&slot2_record, &id, &schema).unwrap();
        let ref2 = WalRef {
            request_id: "r2".into(),
            digest: batch2_digest,
            object: ObjectRef {
                key: slot2_key.clone(),
                sha256: s3v_format::layout::checksum(&slot2_bytes),
                bytes: slot2_bytes.len() as u64,
            },
            slot: Some(2),
            token: token2,
        };

        let store = Arc::new(MapWalStore {
            blobs: Mutex::new(HashMap::from([(slot2_key.clone(), slot2_bytes)])),
            fetched: Mutex::new(Vec::new()),
        });
        let snapshot = Snapshot {
            schema: schema.clone(),
            cursor: 3,
            wal_floor: 1,
            manifest: Some(ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 1,
                object: ObjectRef {
                    key: "manifest".into(),
                    sha256: "6".repeat(64),
                    bytes: 64,
                },
            }),
            slot_cut: None,
            wal: vec![ref1, ref2],
        };
        let cpu = Arc::new(Semaphore::new(2));
        let budget = SharedWalBatchBudget::new(Arc::new(UnitObserver));
        let keys = vec!["a".to_string()];

        let task = tokio::spawn({
            let store = Arc::clone(&store);
            let factory = Arc::clone(&factory);
            let id = id.clone();
            let cache = cache;
            async move {
                materialize_vector_keys(
                    store.as_ref(),
                    factory.as_ref(),
                    &id,
                    snapshot,
                    cpu,
                    &keys,
                    Some(&cache),
                    &budget,
                    None,
                )
                .await
            }
        });

        // Both page_keys and delta_overlay_for_keys enter concurrently before either is released!
        tokio::join!(view.page_entered.notified(), view.delta_entered.notified());
        view.page_release.notify_one();
        view.delta_release.notify_one();

        let out = task.await.unwrap().unwrap();
        assert_eq!(out.records.get("a"), Some(&doc_a));
        assert_eq!(out.records.len(), 1);
        assert_eq!(factory.record_view_opens.load(Ordering::SeqCst), 1);
        assert_eq!(view.page_key_reads.load(Ordering::SeqCst), 1);
        assert_eq!(view.delta_key_reads.load(Ordering::SeqCst), 1);
        // Mixed chunk: slot1 was skipped by WalKeySummary; only slot2 was fetched!
        assert_eq!(store.fetched.lock().unwrap().as_slice(), &[slot2_key]);
    }

    #[tokio::test]
    async fn wal_key_ref_matches_owned_wal_key_hash_and_hits_resident_and_live_caches() {
        use super::super::{
            WalBatch,
            read_cache::{KeyEquivalent, cache_key_hash},
        };

        let id = IndexId {
            tenant: "tenant-wal-ref".into(),
            index: "idx-wal-ref".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let reference = WalRef {
            request_id: "req-1".into(),
            digest: "4".repeat(64),
            object: ObjectRef {
                key: s3v_format::layout::slot_key(&id, 7).unwrap(),
                sha256: "5".repeat(64),
                bytes: 128,
            },
            slot: Some(7),
            token: CommitToken {
                first_sequence: 10,
                last_sequence: 10,
            },
        };
        let owned = WalKey {
            index: id.clone(),
            schema: schema.clone(),
            reference: reference.clone(),
        };
        let borrowed = WalKeyRef {
            index: &id,
            schema: &schema,
            reference: &reference,
        };
        assert_eq!(cache_key_hash(&borrowed), cache_key_hash(&owned));
        assert!(borrowed.equivalent(&owned));
        assert_eq!(borrowed.tenant(), KeyEquivalent::tenant(&owned));

        let factory = Arc::new(RecordFactory {
            view: Arc::new(OverlapKeyView {
                page: (
                    ObjectRef {
                        key: "unused".into(),
                        sha256: "1".repeat(64),
                        bytes: 1,
                    },
                    BTreeMap::new(),
                ),
                delta_entered: Arc::new(Notify::new()),
                page_entered: Arc::new(Notify::new()),
                delta_release: Arc::new(Notify::new()),
                page_release: Arc::new(Notify::new()),
                page_key_reads: AtomicUsize::new(0),
                delta_key_reads: AtomicUsize::new(0),
            }),
            record_view_opens: AtomicUsize::new(0),
        });
        let mut cache = SnapshotCache::new(1024 * 1024, factory, Arc::new(UnitObserver));
        cache.enable_wal_key_summaries();
        let budget = SharedWalBatchBudget::new(Arc::new(UnitObserver));
        let batch = WalBatch {
            format_version: FORMAT_VERSION,
            index: id.clone(),
            schema_version: FORMAT_VERSION,
            request_id: "req-1".into(),
            mutations: vec![Mutation::Delete { key: "k1".into() }],
        };
        let retained = cache.wal.remember(
            owned.clone(),
            budget.retain(batch, reference.object.bytes).unwrap(),
            1024,
        );

        let store = MapWalStore {
            blobs: Mutex::new(HashMap::new()),
            fetched: Mutex::new(Vec::new()),
        };
        let (_, returned_key, read) = fetch_wal(
            &store,
            &id,
            &schema,
            &reference,
            Some(&cache),
            None,
            &budget,
        )
        .await
        .unwrap();
        assert!(returned_key.is_none());
        assert!(matches!(read, WalRead::Cached(_)));

        // Loading via load_wal_refs on a resident hit still populates missing WalKeySummary.
        let loaded = load_wal_refs(
            &store,
            &id,
            &schema,
            std::slice::from_ref(&reference),
            Some(&cache),
            &budget,
            None,
        )
        .await
        .unwrap();
        assert_eq!(loaded.len(), 1);
        assert!(
            cache
                .wal_key_summaries
                .as_ref()
                .unwrap()
                .get_ref(&borrowed)
                .is_some()
        );

        // Live WAL hit (uncached resident WAL, live_wal holds weak ref while `retained` is alive).
        let live_cache = SnapshotCache::new_uncached_with_verified_wal_reuse(
            1024 * 1024,
            cache.factory.clone(),
            Arc::new(UnitObserver),
        );
        live_cache
            .live_wal
            .as_ref()
            .unwrap()
            .observe(&owned, &retained);
        let (_, live_key, live_read) = fetch_wal(
            &store,
            &id,
            &schema,
            &reference,
            Some(&live_cache),
            None,
            &budget,
        )
        .await
        .unwrap();
        assert!(live_key.is_none());
        assert!(matches!(live_read, WalRead::Live(_, None)));
        assert!(store.fetched.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn materialize_vector_page_avoids_full_wal_clone_and_enforces_budget() {
        let id = IndexId {
            tenant: "t".into(),
            index: "wal-page".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 128,
            metric: Metric::Cosine,
        };
        let doc_count = 200usize;
        let mutations: Vec<Mutation> = (0..doc_count)
            .map(|i| Mutation::Upsert {
                document: Document {
                    key: format!("k-{i:04}"),
                    vector: vec![0.1; 128],
                    metadata: BTreeMap::new(),
                    text: None,
                },
            })
            .collect();
        let batch = WalBatch {
            format_version: FORMAT_VERSION,
            index: id.clone(),
            schema_version: FORMAT_VERSION,
            request_id: "req-wal-page".into(),
            mutations,
        };
        let batch_digest = s3v_format::layout::checksum(&serde_json::to_vec(&batch).unwrap());
        let token = CommitToken {
            first_sequence: 1,
            last_sequence: doc_count as u64,
        };
        let slot1_key = s3v_format::layout::slot_key(&id, 1).unwrap();
        let slot_record = s3v_proto::slot::SlotRecord::Data(s3v_proto::slot::SlotData {
            plan: s3v_proto::slot::SlotPlan {
                header: s3v_proto::slot::SlotHeader {
                    slot_format_version: s3v_proto::slot::SLOT_FORMAT_VERSION,
                    index: id.clone(),
                    slot: 1,
                    kind: s3v_proto::slot::SlotKind::Data,
                    epoch: 1,
                    owner: "w".into(),
                    attempt_id: "00000000-0000-4000-8000-000000000001".into(),
                },
                schema_version: schema.version,
                request_id: "req-wal-page".into(),
                batch_digest: batch_digest.clone(),
                token: token.clone(),
            },
            batch,
        });
        let slot_bytes = s3v_format::slot::encode_slot(&slot_record, &id, &schema).unwrap();
        let slot_len = slot_bytes.len() as u64;
        let wal_ref = WalRef {
            request_id: "req-wal-page".into(),
            digest: batch_digest,
            object: ObjectRef {
                key: slot1_key.clone(),
                sha256: s3v_format::layout::checksum(&slot_bytes),
                bytes: slot_len,
            },
            slot: Some(1),
            token,
        };
        let snapshot = Snapshot {
            schema,
            cursor: doc_count as u64,
            wal_floor: 0,
            manifest: None,
            slot_cut: None,
            wal: vec![wal_ref],
        };
        let store = MapWalStore {
            blobs: Mutex::new(HashMap::from([(slot1_key, slot_bytes)])),
            fetched: Mutex::new(Vec::new()),
        };
        let factory = RecordFactory {
            view: Arc::new(OverlapKeyView {
                page: (
                    ObjectRef {
                        key: "unused".into(),
                        sha256: "1".repeat(64),
                        bytes: 1,
                    },
                    BTreeMap::new(),
                ),
                delta_entered: Arc::new(Notify::new()),
                page_entered: Arc::new(Notify::new()),
                delta_release: Arc::new(Notify::new()),
                page_release: Arc::new(Notify::new()),
                page_key_reads: AtomicUsize::new(0),
                delta_key_reads: AtomicUsize::new(0),
            }),
            record_view_opens: AtomicUsize::new(0),
        };

        // Full 200-doc clone (~200 * 646 bytes = 129 KiB) would blow this budget, whereas
        // decoded slot bytes + 200 index entries (~14 KiB) + 5 cloned docs (~3.3 KiB) fits cleanly.
        let index_bytes = doc_count * (64 + 6);
        let selected_clone_bytes = 5 * (6 + 128 * 4 + 128);
        let tight_capacity = (slot_len as usize) + index_bytes + selected_clone_bytes + 512;
        assert!(
            tight_capacity < (slot_len as usize) + doc_count * (128 * 4 + 128),
            "tight budget ({tight_capacity}) must be strictly smaller than full-WAL clone footprint"
        );
        let tight_budget =
            SharedWalBatchBudget::with_capacity(tight_capacity, Arc::new(UnitObserver)).unwrap();
        let page = materialize_vector_page(
            &store,
            &factory,
            &id,
            snapshot.clone(),
            None,
            &tight_budget,
            "",
            5,
        )
        .await
        .expect("bounded WAL page materialization should succeed without full-WAL clone");
        assert_eq!(page.len(), 5);
        assert_eq!(
            page.iter()
                .map(|r| r.document.key.as_str())
                .collect::<Vec<_>>(),
            vec!["k-0000", "k-0001", "k-0002", "k-0003", "k-0004"]
        );
        // Retained page documents hold their budget reservation until the page itself is dropped.
        assert!(tight_budget.reserved_bytes() > 0);
        drop(page);
        assert_eq!(tight_budget.reserved_bytes(), 0);

        // A budget large enough for decoded slot_len but too small for transient index reservation fails with Capacity.
        let too_tight =
            SharedWalBatchBudget::with_capacity((slot_len as usize) + 64, Arc::new(UnitObserver))
                .unwrap();
        let err = materialize_vector_page(&store, &factory, &id, snapshot, None, &too_tight, "", 5)
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::Capacity(_)),
            "expected Error::Capacity when transient overlay budget is exhausted, got {err:?}"
        );
        assert_eq!(too_tight.reserved_bytes(), 0);
    }

    #[tokio::test]
    async fn materialize_vector_page_accounts_for_large_metadata_values() {
        let id = IndexId {
            tenant: "t".into(),
            index: "wal-page-meta".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Cosine,
        };
        let doc_count = 8usize;
        let large_value = "m".repeat(14 * 1024);
        let mutations: Vec<Mutation> = (0..doc_count)
            .map(|i| Mutation::Upsert {
                document: Document {
                    key: format!("meta-{i:04}"),
                    vector: vec![1.0, 0.0],
                    metadata: BTreeMap::from([(
                        "payload".into(),
                        serde_json::Value::String(large_value.clone()),
                    )]),
                    text: None,
                },
            })
            .collect();
        let batch = WalBatch {
            format_version: FORMAT_VERSION,
            index: id.clone(),
            schema_version: FORMAT_VERSION,
            request_id: "req-wal-page-meta".into(),
            mutations,
        };
        let batch_digest = s3v_format::layout::checksum(&serde_json::to_vec(&batch).unwrap());
        let token = CommitToken {
            first_sequence: 1,
            last_sequence: doc_count as u64,
        };
        let slot1_key = s3v_format::layout::slot_key(&id, 1).unwrap();
        let slot_record = s3v_proto::slot::SlotRecord::Data(s3v_proto::slot::SlotData {
            plan: s3v_proto::slot::SlotPlan {
                header: s3v_proto::slot::SlotHeader {
                    slot_format_version: s3v_proto::slot::SLOT_FORMAT_VERSION,
                    index: id.clone(),
                    slot: 1,
                    kind: s3v_proto::slot::SlotKind::Data,
                    epoch: 1,
                    owner: "w".into(),
                    attempt_id: "00000000-0000-4000-8000-000000000001".into(),
                },
                schema_version: schema.version,
                request_id: "req-wal-page-meta".into(),
                batch_digest: batch_digest.clone(),
                token: token.clone(),
            },
            batch,
        });
        let slot_bytes = s3v_format::slot::encode_slot(&slot_record, &id, &schema).unwrap();
        let slot_len = slot_bytes.len() as u64;
        let wal_ref = WalRef {
            request_id: "req-wal-page-meta".into(),
            digest: batch_digest,
            object: ObjectRef {
                key: slot1_key.clone(),
                sha256: s3v_format::layout::checksum(&slot_bytes),
                bytes: slot_len,
            },
            slot: Some(1),
            token,
        };
        let snapshot = Snapshot {
            schema,
            cursor: doc_count as u64,
            wal_floor: 0,
            manifest: None,
            slot_cut: None,
            wal: vec![wal_ref],
        };
        let store = MapWalStore {
            blobs: Mutex::new(HashMap::from([(slot1_key, slot_bytes)])),
            fetched: Mutex::new(Vec::new()),
        };
        let factory = RecordFactory {
            view: Arc::new(OverlapKeyView {
                page: (
                    ObjectRef {
                        key: "unused".into(),
                        sha256: "1".repeat(64),
                        bytes: 1,
                    },
                    BTreeMap::new(),
                ),
                delta_entered: Arc::new(Notify::new()),
                page_entered: Arc::new(Notify::new()),
                delta_release: Arc::new(Notify::new()),
                page_release: Arc::new(Notify::new()),
                page_key_reads: AtomicUsize::new(0),
                delta_key_reads: AtomicUsize::new(0),
            }),
            record_view_opens: AtomicUsize::new(0),
        };

        // Compressed WAL slot is tiny compared to 5 x 14 KiB decompressed metadata values.
        // Budget fits slot + index entries + metadata-blind header overhead,
        // but MUST fail with Capacity once full materialized metadata values are charged.
        let index_bytes = doc_count * (64 + 9);
        let budget_without_meta_values = (slot_len as usize) + index_bytes + 5 * 512;
        let tight =
            SharedWalBatchBudget::with_capacity(budget_without_meta_values, Arc::new(UnitObserver))
                .unwrap();
        let err = materialize_vector_page(&store, &factory, &id, snapshot, None, &tight, "", 5)
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::Capacity(_)),
            "expected Error::Capacity when selected clone metadata values exceed budget, got {err:?}"
        );
        assert_eq!(tight.reserved_bytes(), 0);
    }

    #[tokio::test]
    async fn materialize_vector_page_retains_budget_while_page_is_live_and_releases_on_drop() {
        let id = IndexId {
            tenant: "t".into(),
            index: "wal-page-retain".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Cosine,
        };
        let large_value = "r".repeat(12 * 1024);
        let mutations: Vec<Mutation> = (0..4usize)
            .map(|i| Mutation::Upsert {
                document: Document {
                    key: format!("ret-{i:04}"),
                    vector: vec![1.0, 0.0],
                    metadata: BTreeMap::from([(
                        "payload".into(),
                        serde_json::Value::String(large_value.clone()),
                    )]),
                    text: None,
                },
            })
            .collect();
        let batch = WalBatch {
            format_version: FORMAT_VERSION,
            index: id.clone(),
            schema_version: FORMAT_VERSION,
            request_id: "req-wal-page-retain".into(),
            mutations,
        };
        let batch_digest = s3v_format::layout::checksum(&serde_json::to_vec(&batch).unwrap());
        let token = CommitToken {
            first_sequence: 1,
            last_sequence: 4,
        };
        let slot1_key = s3v_format::layout::slot_key(&id, 1).unwrap();
        let slot_record = s3v_proto::slot::SlotRecord::Data(s3v_proto::slot::SlotData {
            plan: s3v_proto::slot::SlotPlan {
                header: s3v_proto::slot::SlotHeader {
                    slot_format_version: s3v_proto::slot::SLOT_FORMAT_VERSION,
                    index: id.clone(),
                    slot: 1,
                    kind: s3v_proto::slot::SlotKind::Data,
                    epoch: 1,
                    owner: "w".into(),
                    attempt_id: "00000000-0000-4000-8000-000000000002".into(),
                },
                schema_version: schema.version,
                request_id: "req-wal-page-retain".into(),
                batch_digest: batch_digest.clone(),
                token: token.clone(),
            },
            batch,
        });
        let slot_bytes = s3v_format::slot::encode_slot(&slot_record, &id, &schema).unwrap();
        let slot_len = slot_bytes.len() as u64;
        let expected_page_bytes = 2 * crate::snapshot::cache::document_charge(
            match &match s3v_format::slot::decode_slot(&slot_bytes, &id, &schema, &slot1_key)
                .unwrap()
            {
                s3v_proto::slot::SlotRecord::Data(d) => d.batch.mutations[0].clone(),
                _ => unreachable!(),
            } {
                Mutation::Upsert { document } => document,
                _ => unreachable!(),
            },
        );
        let wal_ref = WalRef {
            request_id: "req-wal-page-retain".into(),
            digest: batch_digest,
            object: ObjectRef {
                key: slot1_key.clone(),
                sha256: s3v_format::layout::checksum(&slot_bytes),
                bytes: slot_len,
            },
            slot: Some(1),
            token,
        };
        let snapshot = Snapshot {
            schema,
            cursor: 4,
            wal_floor: 0,
            manifest: None,
            slot_cut: None,
            wal: vec![wal_ref],
        };
        let store = MapWalStore {
            blobs: Mutex::new(HashMap::from([(slot1_key, slot_bytes)])),
            fetched: Mutex::new(Vec::new()),
        };
        let factory = RecordFactory {
            view: Arc::new(OverlapKeyView {
                page: (
                    ObjectRef {
                        key: "unused".into(),
                        sha256: "1".repeat(64),
                        bytes: 1,
                    },
                    BTreeMap::new(),
                ),
                delta_entered: Arc::new(Notify::new()),
                page_entered: Arc::new(Notify::new()),
                delta_release: Arc::new(Notify::new()),
                page_release: Arc::new(Notify::new()),
                page_key_reads: AtomicUsize::new(0),
                delta_key_reads: AtomicUsize::new(0),
            }),
            record_view_opens: AtomicUsize::new(0),
        };

        // Capacity fits one full page plus transient slot/index overhead, NOT two live retained pages.
        let single_page_budget = (slot_len as usize) + 4 * 128 + expected_page_bytes + 4096;
        assert!(single_page_budget < expected_page_bytes * 2);
        let budget =
            SharedWalBatchBudget::with_capacity(single_page_budget, Arc::new(UnitObserver))
                .unwrap();

        let page1 = materialize_vector_page(
            &store,
            &factory,
            &id,
            snapshot.clone(),
            None,
            &budget,
            "",
            2,
        )
        .await
        .unwrap();
        assert_eq!(page1.len(), 2);
        assert_eq!(budget.reserved_bytes(), expected_page_bytes);

        let err2 = materialize_vector_page(
            &store,
            &factory,
            &id,
            snapshot.clone(),
            None,
            &budget,
            "",
            2,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err2, Error::Capacity(_)),
            "second page must fail with Capacity while page1 remains live: {err2:?}"
        );

        drop(page1);
        assert_eq!(budget.reserved_bytes(), 0);

        let page2 = materialize_vector_page(&store, &factory, &id, snapshot, None, &budget, "", 2)
            .await
            .unwrap();
        assert_eq!(page2.len(), 2);
        assert_eq!(budget.reserved_bytes(), expected_page_bytes);
        drop(page2);
        assert_eq!(budget.reserved_bytes(), 0);
    }

    #[tokio::test]
    async fn materialize_vector_keys_skips_delta_admission_when_checkpoint_has_no_delta_overlay() {
        struct NoDeltaKeyView {
            page: (ObjectRef, Records),
            page_key_reads: AtomicUsize,
            delta_key_reads: AtomicUsize,
        }

        #[async_trait::async_trait]
        impl ProtectedCheckpointView for NoDeltaKeyView {
            fn packed(&self) -> bool {
                true
            }
            fn page_count(&self) -> usize {
                1
            }
            fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
                true
            }
            fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
                CanonicalPageIdentity {
                    object: std::borrow::Cow::Borrowed(&self.page.0),
                    watermark: 1,
                    first: "a",
                    last: "z",
                    bytes: self.page.0.bytes,
                    summary: None,
                }
            }
            fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
                None
            }
            fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
                None
            }
            fn has_delta_overlay(&self) -> bool {
                false
            }
            async fn load_delta_overlay(
                &self,
                _: SnapshotReadRef<'_>,
            ) -> Result<(BTreeSet<String>, Records)> {
                panic!("delta-free checkpoint must not load full delta overlay");
            }
            async fn load_delta_overlay_for_keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: &BTreeSet<&str>,
            ) -> Result<(BTreeSet<String>, Records)> {
                self.delta_key_reads.fetch_add(1, Ordering::SeqCst);
                panic!("delta-free checkpoint must not load keyed delta overlay");
            }
            async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
                unreachable!()
            }
            async fn read_page_keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                keys: &BTreeSet<&str>,
            ) -> Result<Records> {
                self.page_key_reads.fetch_add(1, Ordering::SeqCst);
                Ok(self
                    .page
                    .1
                    .iter()
                    .filter(|(k, _)| keys.contains(k.as_str()))
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect())
            }
            async fn read_centroid_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_centroid_page_with_budget(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedDecodedCentroidPageBudget,
            ) -> Result<CentroidPageData> {
                unreachable!()
            }
            async fn read_rerank_page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
            ) -> Result<Vec<VersionedDocument>> {
                unreachable!()
            }
            async fn read_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: usize,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_rerank_page_with_workspace(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: &SharedCompactWorkspaceBudget,
            ) -> Result<CompactPageRecords> {
                unreachable!()
            }
            async fn read_candidate_batch(
                &self,
                _: SnapshotReadRef<'_>,
                _: &ObjectRef,
                _: s3v_index::Encoding,
            ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
                unreachable!()
            }
        }

        struct NoDeltaFactory(Arc<NoDeltaKeyView>);

        #[async_trait::async_trait]
        impl ProtectedCheckpointFactory for NoDeltaFactory {
            async fn original(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, Option<TextArchiveData>)> {
                unreachable!()
            }
            async fn records(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<(Records, u64)> {
                unreachable!()
            }
            async fn keys(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn page(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
                _: &str,
                _: usize,
                _: &BTreeSet<&str>,
            ) -> Result<Records> {
                unreachable!()
            }
            async fn open_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<ProtectedView> {
                Ok(self.0.clone())
            }
            async fn open_record_view(
                &self,
                _: SnapshotReadRef<'_>,
                _: &IndexId,
                _: &IndexSchema,
                _: &ManifestRef,
            ) -> Result<ProtectedView> {
                Ok(self.0.clone())
            }
        }

        let id = IndexId {
            tenant: "t-nd".into(),
            index: "i-nd".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let doc_a = VersionedDocument {
            sequence: 1,
            document: Document {
                key: "a".into(),
                vector: vec![1.0, 2.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        };
        let view = Arc::new(NoDeltaKeyView {
            page: (
                ObjectRef {
                    key: "page-0".into(),
                    sha256: "1".repeat(64),
                    bytes: 64,
                },
                BTreeMap::from([("a".into(), doc_a.clone())]),
            ),
            page_key_reads: AtomicUsize::new(0),
            delta_key_reads: AtomicUsize::new(0),
        });
        let factory = Arc::new(NoDeltaFactory(view.clone()));
        let mut cache =
            SnapshotCache::new(4 * 1024 * 1024, factory.clone(), Arc::new(UnitObserver));
        cache.cold_hydration = super::super::cache::ColdHydrationBudget::with_test_limits(
            1,
            1,
            1024,
            std::time::Duration::from_millis(20),
        );
        let _held_leader = cache
            .cold_hydration
            .leaders
            .clone()
            .acquire_owned()
            .await
            .unwrap();
        let store = MapWalStore {
            blobs: Mutex::new(HashMap::new()),
            fetched: Mutex::new(Vec::new()),
        };
        let snapshot = Snapshot {
            schema,
            cursor: 1,
            wal_floor: 1,
            manifest: Some(ManifestRef {
                format_version: FORMAT_VERSION,
                generation: 1,
                indexed_through: 1,
                object: ObjectRef {
                    key: "manifest".into(),
                    sha256: "6".repeat(64),
                    bytes: 64,
                },
            }),
            slot_cut: None,
            wal: Vec::new(),
        };
        let out = materialize_vector_keys(
            &store,
            factory.as_ref(),
            &id,
            snapshot,
            Arc::new(Semaphore::new(2)),
            &["a".to_string()],
            Some(&cache),
            &SharedWalBatchBudget::new(Arc::new(UnitObserver)),
            None,
        )
        .await
        .unwrap();
        assert_eq!(out.records.get("a").map(|d| d.sequence), Some(1));
        assert_eq!(view.page_key_reads.load(Ordering::SeqCst), 1);
        assert_eq!(view.delta_key_reads.load(Ordering::SeqCst), 0);
    }
}
