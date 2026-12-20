//! Opt-in, strictly tenant-scoped per-query `EXPLAIN` accumulator.
//!
//! When `options.explain == false`, no task-local collector is installed and
//! every recording helper returns after a single `task_local::try_with` check
//! with zero heap allocation, zero locking, and zero `Instant::now()` calls.
use super::{CostModelEstimate, QueryRouteChoiceReason, QueryRouteDecision, QueryRouteEstimate};
use serde::{Deserialize, Serialize};
use std::{
    future::Future,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed},
    },
    time::Instant,
};

pub const EXPLAIN_SCHEMA_VERSION: u32 = 1;

tokio::task_local! {
    static ACTIVE_EXPLAIN: Arc<QueryExplainCollector>;
    static ACTIVE_SHARD_CTX: ExplainShardContext;
}

#[derive(Clone, Copy, Debug)]
struct ExplainShardContext {
    shard_index: usize,
    routed_round: usize,
}

/// Coarse object storage read family (never stores object keys, buckets, or tenant IDs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IoFamily {
    Wal,
    Posting,
    Checkpoint,
    Other,
}

impl IoFamily {
    pub fn from_label(family: &str) -> Self {
        match family {
            "wal" => Self::Wal,
            "posting" | "candidate_bundle" | "rerank" => Self::Posting,
            "manifest" | "centers" | "records" | "text" => Self::Checkpoint,
            _ => Self::Other,
        }
    }

    #[inline]
    pub const fn tag(self) -> u8 {
        match self {
            Self::Wal => 0,
            Self::Posting => 1,
            Self::Checkpoint => 2,
            Self::Other => 3,
        }
    }

    #[inline]
    pub const fn from_tag(tag: u8) -> Self {
        match tag {
            0 => Self::Wal,
            1 => Self::Posting,
            2 => Self::Checkpoint,
            _ => Self::Other,
        }
    }
}

/// Shared non-atomic I/O counters reused by both `read_trace` and `query_explain`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IoFamilyCounters {
    pub attempts: u64,
    pub successes: u64,
    pub stored_bytes: u64,
    pub returned_bytes: u64,
}

impl IoFamilyCounters {
    pub fn begin(&mut self) {
        self.attempts = self.attempts.saturating_add(1);
    }

    pub fn finish(&mut self, bytes: Option<(u64, u64)>) {
        if let Some((stored, returned)) = bytes {
            self.successes = self.successes.saturating_add(1);
            self.stored_bytes = self.stored_bytes.saturating_add(stored);
            self.returned_bytes = self.returned_bytes.saturating_add(returned);
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryExplain {
    pub schema_version: u32,
    pub plan: ExplainPlan,
    pub estimates: ExplainEstimates,
    pub observed: ExplainObserved,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExplainPlan {
    pub decision: String,
    pub reason: String,
    pub global_tree_used: bool,
    pub expansion_rounds: usize,
    pub stage_b_materialized: bool,
    pub shard_decisions: Vec<ExplainShardPlan>,
}

/// Ordinal-only per-shard routing record (never carries internal `IndexId` or object keys).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExplainShardPlan {
    pub shard_index: usize,
    pub decision: String,
    pub reason: String,
    pub routed_round: usize,
}

/// Planner predictions strictly separated from measured request execution counters.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExplainEstimates {
    pub packed: Option<QueryRouteEstimate>,
    pub ann: Option<QueryRouteEstimate>,
    pub shadow_cost: Option<CostModelEstimate>,
}

/// Measured counters observed strictly during this single authorized request.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExplainObserved {
    pub eligible_shards: usize,
    pub probed_shards: usize,
    pub pruned_empty_shards: usize,
    pub scored_rows: u64,
    pub reranked_rows: u64,
    pub stage_b_pages: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_selected_shards: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expansion_selected_shards: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proof_verified_expansion_shards: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eligibility_source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proof_eligibility_fallback_reason: Option<String>,
    pub cache_hits: ExplainCacheHits,
    pub io: ExplainIoCounters,
    pub timings_us: ExplainTimingsUs,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExplainCacheHits {
    pub wal: u64,
    pub centroid_pages: u64,
    pub compact_candidates: u64,
    pub compact_rerank_pages: u64,
    pub replay_cache: u64,
}

impl ExplainCacheHits {
    pub fn total(&self) -> u64 {
        self.wal
            .saturating_add(self.centroid_pages)
            .saturating_add(self.compact_candidates)
            .saturating_add(self.compact_rerank_pages)
            .saturating_add(self.replay_cache)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExplainIoCounters {
    pub physical_gets: u64,
    pub failed_gets: u64,
    pub stored_bytes_read: u64,
    pub returned_bytes: u64,
    #[serde(default)]
    pub disk_cache_hits: u64,
    pub by_family: ExplainIoFamilyBreakdown,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExplainIoFamilyBreakdown {
    pub wal: IoFamilyCounters,
    pub posting: IoFamilyCounters,
    pub checkpoint: IoFamilyCounters,
    pub other: IoFamilyCounters,
}

/// Per-stage request timings in microseconds.
///
/// `total` covers engine query execution measured by [`QueryExplainCollector`]
/// and excludes HTTP boundary codec work. `request_decode` and
/// `response_encode` are optional additive fields populated at the HTTP layer
/// to measure request deserialization and response serialization separately.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExplainTimingsUs {
    pub total: u64,
    #[serde(default)]
    pub request_decode: u64,
    pub admit_wait: u64,
    pub routing_plan: u64,
    pub snapshot_select: u64,
    pub shard_probe: u64,
    pub wave_quorum_gap_max: u64,
    pub stage_b_merge: u64,
    pub facet_compute: u64,
    #[serde(default)]
    pub response_encode: u64,
}

#[derive(Default)]
struct AtomicFamilyCounters {
    attempts: AtomicU64,
    successes: AtomicU64,
    stored_bytes: AtomicU64,
    returned_bytes: AtomicU64,
}

impl AtomicFamilyCounters {
    fn begin(&self) {
        self.attempts.fetch_add(1, Relaxed);
    }

    fn add_stored_bytes(&self, bytes: u64) {
        self.stored_bytes.fetch_add(bytes, Relaxed);
    }

    fn finish_attempt(&self, succeeded: bool) {
        if succeeded {
            self.successes.fetch_add(1, Relaxed);
        }
    }

    fn add_returned_bytes(&self, bytes: u64) {
        self.returned_bytes.fetch_add(bytes, Relaxed);
    }

    fn snapshot(&self) -> IoFamilyCounters {
        IoFamilyCounters {
            attempts: self.attempts.load(Relaxed),
            successes: self.successes.load(Relaxed),
            stored_bytes: self.stored_bytes.load(Relaxed),
            returned_bytes: self.returned_bytes.load(Relaxed),
        }
    }
}

struct ShardPlanRecord {
    plan: ExplainShardPlan,
    estimates: ExplainEstimates,
}

#[derive(Default)]
struct ExplainMeta {
    top_level_override: Option<(&'static str, &'static str, ExplainEstimates)>,
    shard_records: Vec<ShardPlanRecord>,
    eligibility_source: Option<&'static str>,
    proof_eligibility_fallback_reason: Option<&'static str>,
}

/// Request-scoped accumulator installed only when `options.explain == true`.
pub struct QueryExplainCollector {
    started: Instant,
    meta: Mutex<ExplainMeta>,
    global_tree_used: AtomicBool,
    expansion_rounds: AtomicUsize,
    stage_b_materialized: AtomicBool,
    eligible_shards: AtomicUsize,
    probed_shards: AtomicUsize,
    pruned_empty_shards: AtomicUsize,
    has_sharded_selection_diag: AtomicBool,
    initial_selected_shards: AtomicUsize,
    expansion_selected_shards: AtomicUsize,
    proof_verified_expansion_shards: AtomicUsize,
    scored_rows: AtomicU64,
    reranked_rows: AtomicU64,
    stage_b_pages: AtomicU64,
    hit_wal: AtomicU64,
    hit_centroid_pages: AtomicU64,
    hit_compact_candidates: AtomicU64,
    hit_compact_rerank_pages: AtomicU64,
    hit_replay_cache: AtomicU64,
    disk_cache_hits: AtomicU64,
    io_wal: AtomicFamilyCounters,
    io_posting: AtomicFamilyCounters,
    io_checkpoint: AtomicFamilyCounters,
    io_other: AtomicFamilyCounters,
    time_request_decode_us: AtomicU64,
    time_admit_wait_us: AtomicU64,
    time_routing_plan_us: AtomicU64,
    time_snapshot_select_us: AtomicU64,
    time_shard_probe_us: AtomicU64,
    time_wave_quorum_gap_max_us: AtomicU64,
    time_stage_b_merge_us: AtomicU64,
    time_facet_compute_us: AtomicU64,
    time_response_encode_us: AtomicU64,
}

impl Default for QueryExplainCollector {
    fn default() -> Self {
        Self::new()
    }
}

impl QueryExplainCollector {
    pub fn new() -> Self {
        Self {
            started: Instant::now(),
            meta: Mutex::new(ExplainMeta::default()),
            global_tree_used: AtomicBool::new(false),
            expansion_rounds: AtomicUsize::new(0),
            stage_b_materialized: AtomicBool::new(false),
            eligible_shards: AtomicUsize::new(0),
            probed_shards: AtomicUsize::new(0),
            pruned_empty_shards: AtomicUsize::new(0),
            has_sharded_selection_diag: AtomicBool::new(false),
            initial_selected_shards: AtomicUsize::new(0),
            expansion_selected_shards: AtomicUsize::new(0),
            proof_verified_expansion_shards: AtomicUsize::new(0),
            scored_rows: AtomicU64::new(0),
            reranked_rows: AtomicU64::new(0),
            stage_b_pages: AtomicU64::new(0),
            hit_wal: AtomicU64::new(0),
            hit_centroid_pages: AtomicU64::new(0),
            hit_compact_candidates: AtomicU64::new(0),
            hit_compact_rerank_pages: AtomicU64::new(0),
            hit_replay_cache: AtomicU64::new(0),
            disk_cache_hits: AtomicU64::new(0),
            io_wal: AtomicFamilyCounters::default(),
            io_posting: AtomicFamilyCounters::default(),
            io_checkpoint: AtomicFamilyCounters::default(),
            io_other: AtomicFamilyCounters::default(),
            time_request_decode_us: AtomicU64::new(0),
            time_admit_wait_us: AtomicU64::new(0),
            time_routing_plan_us: AtomicU64::new(0),
            time_snapshot_select_us: AtomicU64::new(0),
            time_shard_probe_us: AtomicU64::new(0),
            time_wave_quorum_gap_max_us: AtomicU64::new(0),
            time_stage_b_merge_us: AtomicU64::new(0),
            time_facet_compute_us: AtomicU64::new(0),
            time_response_encode_us: AtomicU64::new(0),
        }
    }

    fn family(&self, family: IoFamily) -> &AtomicFamilyCounters {
        match family {
            IoFamily::Wal => &self.io_wal,
            IoFamily::Posting => &self.io_posting,
            IoFamily::Checkpoint => &self.io_checkpoint,
            IoFamily::Other => &self.io_other,
        }
    }

    pub fn record_io_attempt(&self, family: IoFamily) {
        self.family(family).begin();
    }

    pub fn record_io_stored_bytes(&self, family: IoFamily, bytes: u64) {
        if bytes > 0 {
            self.family(family).add_stored_bytes(bytes);
        }
    }

    pub fn record_io_finish(&self, family: IoFamily, succeeded: bool) {
        self.family(family).finish_attempt(succeeded);
    }

    pub fn record_returned_bytes(&self, family: IoFamily, bytes: u64) {
        if bytes > 0 {
            self.family(family).add_returned_bytes(bytes);
        }
    }

    pub fn record_disk_cache_hit(&self) {
        self.disk_cache_hits.fetch_add(1, Relaxed);
    }

    pub fn record_scored_rows(&self, n: u64) {
        if n > 0 {
            self.scored_rows.fetch_add(n, Relaxed);
        }
    }

    pub fn finish(&self) -> QueryExplain {
        let total_us = saturating_u64_us(self.started.elapsed().as_micros());
        let wal = self.io_wal.snapshot();
        let posting = self.io_posting.snapshot();
        let checkpoint = self.io_checkpoint.snapshot();
        let other = self.io_other.snapshot();
        let physical_gets = wal
            .attempts
            .saturating_add(posting.attempts)
            .saturating_add(checkpoint.attempts)
            .saturating_add(other.attempts);
        let successes = wal
            .successes
            .saturating_add(posting.successes)
            .saturating_add(checkpoint.successes)
            .saturating_add(other.successes);
        let stored_bytes_read = wal
            .stored_bytes
            .saturating_add(posting.stored_bytes)
            .saturating_add(checkpoint.stored_bytes)
            .saturating_add(other.stored_bytes);
        let returned_bytes = wal
            .returned_bytes
            .saturating_add(posting.returned_bytes)
            .saturating_add(checkpoint.returned_bytes)
            .saturating_add(other.returned_bytes);

        let mut meta = self.meta.lock().expect("explain meta lock");
        let mut shard_records = std::mem::take(&mut meta.shard_records);
        shard_records.sort_by(|a, b| {
            (
                a.plan.routed_round,
                a.plan.shard_index,
                a.plan.decision.as_str(),
                a.plan.reason.as_str(),
            )
                .cmp(&(
                    b.plan.routed_round,
                    b.plan.shard_index,
                    b.plan.decision.as_str(),
                    b.plan.reason.as_str(),
                ))
        });
        let (decision, reason, estimates) =
            if let Some((d, r, est)) = meta.top_level_override.take() {
                (d.to_owned(), r.to_owned(), est)
            } else if let Some(primary) = shard_records.first() {
                (
                    primary.plan.decision.clone(),
                    primary.plan.reason.clone(),
                    primary.estimates.clone(),
                )
            } else {
                (
                    QueryRouteDecision::FallbackSafe.as_str().to_owned(),
                    QueryRouteChoiceReason::MissingStatsFallback
                        .as_str()
                        .to_owned(),
                    ExplainEstimates::default(),
                )
            };
        let eligibility_source = meta.eligibility_source.map(str::to_owned);
        let proof_eligibility_fallback_reason =
            meta.proof_eligibility_fallback_reason.map(str::to_owned);
        drop(meta);
        let shard_decisions = shard_records.into_iter().map(|entry| entry.plan).collect();
        let has_sel_diag = self.has_sharded_selection_diag.load(Relaxed);

        QueryExplain {
            schema_version: EXPLAIN_SCHEMA_VERSION,
            plan: ExplainPlan {
                decision,
                reason,
                global_tree_used: self.global_tree_used.load(Relaxed),
                expansion_rounds: self.expansion_rounds.load(Relaxed),
                stage_b_materialized: self.stage_b_materialized.load(Relaxed),
                shard_decisions,
            },
            estimates,
            observed: ExplainObserved {
                eligible_shards: self.eligible_shards.load(Relaxed),
                probed_shards: self.probed_shards.load(Relaxed),
                pruned_empty_shards: self.pruned_empty_shards.load(Relaxed),
                scored_rows: self.scored_rows.load(Relaxed),
                reranked_rows: self.reranked_rows.load(Relaxed),
                stage_b_pages: self.stage_b_pages.load(Relaxed),
                initial_selected_shards: has_sel_diag
                    .then(|| self.initial_selected_shards.load(Relaxed)),
                expansion_selected_shards: has_sel_diag
                    .then(|| self.expansion_selected_shards.load(Relaxed)),
                proof_verified_expansion_shards: has_sel_diag
                    .then(|| self.proof_verified_expansion_shards.load(Relaxed)),
                eligibility_source,
                proof_eligibility_fallback_reason,
                cache_hits: ExplainCacheHits {
                    wal: self.hit_wal.load(Relaxed),
                    centroid_pages: self.hit_centroid_pages.load(Relaxed),
                    compact_candidates: self.hit_compact_candidates.load(Relaxed),
                    compact_rerank_pages: self.hit_compact_rerank_pages.load(Relaxed),
                    replay_cache: self.hit_replay_cache.load(Relaxed),
                },
                io: ExplainIoCounters {
                    physical_gets,
                    failed_gets: physical_gets.saturating_sub(successes),
                    stored_bytes_read,
                    returned_bytes,
                    disk_cache_hits: self.disk_cache_hits.load(Relaxed),
                    by_family: ExplainIoFamilyBreakdown {
                        wal,
                        posting,
                        checkpoint,
                        other,
                    },
                },
                timings_us: ExplainTimingsUs {
                    total: total_us,
                    request_decode: self.time_request_decode_us.load(Relaxed),
                    admit_wait: self.time_admit_wait_us.load(Relaxed),
                    routing_plan: self.time_routing_plan_us.load(Relaxed),
                    snapshot_select: self.time_snapshot_select_us.load(Relaxed),
                    shard_probe: self.time_shard_probe_us.load(Relaxed),
                    wave_quorum_gap_max: self.time_wave_quorum_gap_max_us.load(Relaxed),
                    stage_b_merge: self.time_stage_b_merge_us.load(Relaxed),
                    facet_compute: self.time_facet_compute_us.load(Relaxed),
                    response_encode: self.time_response_encode_us.load(Relaxed),
                },
            },
        }
    }
}

#[inline]
pub fn saturating_u64_us(micros: u128) -> u64 {
    u64::try_from(micros).unwrap_or(u64::MAX)
}

#[inline]
pub fn is_active() -> bool {
    ACTIVE_EXPLAIN.try_with(|_| ()).is_ok()
}

#[inline]
pub fn capture() -> Option<Arc<QueryExplainCollector>> {
    ACTIVE_EXPLAIN.try_with(Arc::clone).ok()
}

pub async fn scope<F: Future>(collector: Arc<QueryExplainCollector>, fut: F) -> F::Output {
    ACTIVE_EXPLAIN.scope(collector, fut).await
}

pub async fn scope_shard<F: Future>(shard_index: usize, routed_round: usize, fut: F) -> F::Output {
    if !is_active() {
        return fut.await;
    }
    ACTIVE_SHARD_CTX
        .scope(
            ExplainShardContext {
                shard_index,
                routed_round,
            },
            fut,
        )
        .await
}

#[inline]
pub fn start_timer() -> Option<Instant> {
    is_active().then(Instant::now)
}

#[inline]
pub fn record_returned_bytes(family: IoFamily, bytes: u64) {
    if bytes > 0 {
        let _ = ACTIVE_EXPLAIN.try_with(|c| c.record_returned_bytes(family, bytes));
    }
}

pub fn record_plan_and_estimates(
    decision: QueryRouteDecision,
    reason: QueryRouteChoiceReason,
    estimates: ExplainEstimates,
) {
    let _ = ACTIVE_EXPLAIN.try_with(|c| {
        let mut meta = c.meta.lock().expect("explain meta lock");
        let decision_str = decision.as_str();
        let reason_str = reason.as_str();
        if let Ok(ctx) = ACTIVE_SHARD_CTX.try_with(|ctx| *ctx) {
            meta.shard_records.push(ShardPlanRecord {
                plan: ExplainShardPlan {
                    shard_index: ctx.shard_index,
                    decision: decision_str.to_owned(),
                    reason: reason_str.to_owned(),
                    routed_round: ctx.routed_round,
                },
                estimates,
            });
        } else {
            meta.top_level_override = Some((decision_str, reason_str, estimates));
        }
    });
}

pub fn record_route_default(decision: QueryRouteDecision, reason: QueryRouteChoiceReason) {
    let _ = ACTIVE_EXPLAIN.try_with(|c| {
        let mut meta = c.meta.lock().expect("explain meta lock");
        let decision_str = decision.as_str();
        let reason_str = reason.as_str();
        if let Ok(ctx) = ACTIVE_SHARD_CTX.try_with(|ctx| *ctx) {
            let exists = meta.shard_records.iter().any(|entry| {
                entry.plan.routed_round == ctx.routed_round
                    && entry.plan.shard_index == ctx.shard_index
            });
            if !exists {
                meta.shard_records.push(ShardPlanRecord {
                    plan: ExplainShardPlan {
                        shard_index: ctx.shard_index,
                        decision: decision_str.to_owned(),
                        reason: reason_str.to_owned(),
                        routed_round: ctx.routed_round,
                    },
                    estimates: ExplainEstimates::default(),
                });
            }
        } else if meta.top_level_override.is_none() {
            meta.top_level_override = Some((decision_str, reason_str, ExplainEstimates::default()));
        }
    });
}

#[inline]
pub fn record_global_tree_used() {
    let _ = ACTIVE_EXPLAIN.try_with(|c| c.global_tree_used.store(true, Relaxed));
}

#[inline]
pub fn record_expansion_round() {
    let _ = ACTIVE_EXPLAIN.try_with(|c| c.expansion_rounds.fetch_add(1, Relaxed));
}

#[inline]
pub fn current_expansion_round() -> usize {
    ACTIVE_EXPLAIN
        .try_with(|c| c.expansion_rounds.load(Relaxed))
        .unwrap_or(0)
}

#[inline]
pub fn record_stage_b_materialized() {
    let _ = ACTIVE_EXPLAIN.try_with(|c| c.stage_b_materialized.store(true, Relaxed));
}

#[inline]
pub fn record_eligible_shards(n: usize) {
    let _ = ACTIVE_EXPLAIN.try_with(|c| c.eligible_shards.store(n, Relaxed));
}

#[inline]
pub fn record_probed_shards(n: usize) {
    let _ = ACTIVE_EXPLAIN.try_with(|c| c.probed_shards.store(n, Relaxed));
}

#[inline]
pub fn add_probed_shards(n: usize) {
    let _ = ACTIVE_EXPLAIN.try_with(|c| c.probed_shards.fetch_add(n, Relaxed));
}

#[inline]
pub fn record_pruned_empty_shards(n: usize) {
    let _ = ACTIVE_EXPLAIN.try_with(|c| c.pruned_empty_shards.store(n, Relaxed));
}

#[inline]
pub fn record_initial_selected_shards(n: usize) {
    let _ = ACTIVE_EXPLAIN.try_with(|c| {
        c.has_sharded_selection_diag.store(true, Relaxed);
        c.initial_selected_shards.store(n, Relaxed);
    });
}

#[inline]
pub fn add_expansion_selected_shards(n: usize) {
    let _ = ACTIVE_EXPLAIN.try_with(|c| {
        c.has_sharded_selection_diag.store(true, Relaxed);
        c.expansion_selected_shards.fetch_add(n, Relaxed);
    });
}

#[inline]
pub fn add_proof_verified_expansion_shards(n: usize) {
    let _ = ACTIVE_EXPLAIN.try_with(|c| {
        c.has_sharded_selection_diag.store(true, Relaxed);
        c.proof_verified_expansion_shards.fetch_add(n, Relaxed);
    });
}

#[inline]
pub fn record_eligibility_source(source: &'static str) {
    let _ = ACTIVE_EXPLAIN.try_with(|c| {
        let mut meta = c.meta.lock().expect("explain meta lock");
        meta.eligibility_source = Some(source);
    });
}

#[inline]
pub fn record_proof_eligibility_fallback_reason(reason: &'static str) {
    let _ = ACTIVE_EXPLAIN.try_with(|c| {
        let mut meta = c.meta.lock().expect("explain meta lock");
        meta.proof_eligibility_fallback_reason = Some(reason);
    });
}

#[inline]
pub fn record_scored_rows(n: u64) {
    if n > 0 {
        let _ = ACTIVE_EXPLAIN.try_with(|c| c.scored_rows.fetch_add(n, Relaxed));
    }
}

#[inline]
pub fn record_reranked_rows(n: u64) {
    if n > 0 {
        let _ = ACTIVE_EXPLAIN.try_with(|c| c.reranked_rows.fetch_add(n, Relaxed));
    }
}

#[inline]
pub fn record_stage_b_pages(n: u64) {
    if n > 0 {
        let _ = ACTIVE_EXPLAIN.try_with(|c| c.stage_b_pages.fetch_add(n, Relaxed));
    }
}

#[inline]
pub fn record_wal_cache_hit(n: u64) {
    if n > 0 {
        let _ = ACTIVE_EXPLAIN.try_with(|c| c.hit_wal.fetch_add(n, Relaxed));
    }
}

#[inline]
pub fn record_centroid_page_cache_hit() {
    let _ = ACTIVE_EXPLAIN.try_with(|c| c.hit_centroid_pages.fetch_add(1, Relaxed));
}

#[inline]
pub fn record_compact_candidate_cache_hit() {
    let _ = ACTIVE_EXPLAIN.try_with(|c| c.hit_compact_candidates.fetch_add(1, Relaxed));
}

#[inline]
pub fn record_compact_rerank_cache_hit() {
    let _ = ACTIVE_EXPLAIN.try_with(|c| c.hit_compact_rerank_pages.fetch_add(1, Relaxed));
}

#[inline]
pub fn record_replay_cache_hit() {
    let _ = ACTIVE_EXPLAIN.try_with(|c| c.hit_replay_cache.fetch_add(1, Relaxed));
}

#[inline]
pub fn record_request_decode_us(us: u64) {
    let _ = ACTIVE_EXPLAIN.try_with(|c| c.time_request_decode_us.fetch_add(us, Relaxed));
}

#[inline]
pub fn record_admit_wait_us(us: u64) {
    let _ = ACTIVE_EXPLAIN.try_with(|c| c.time_admit_wait_us.fetch_add(us, Relaxed));
}

#[inline]
pub fn record_routing_plan_us(us: u64) {
    let _ = ACTIVE_EXPLAIN.try_with(|c| c.time_routing_plan_us.fetch_add(us, Relaxed));
}

#[inline]
pub fn record_snapshot_select_us(us: u64) {
    let _ = ACTIVE_EXPLAIN.try_with(|c| c.time_snapshot_select_us.fetch_add(us, Relaxed));
}

#[inline]
pub fn record_shard_probe_us(us: u64) {
    let _ = ACTIVE_EXPLAIN.try_with(|c| c.time_shard_probe_us.fetch_add(us, Relaxed));
}

#[inline]
pub fn record_wave_quorum_gap_us(us: u64) {
    let _ = ACTIVE_EXPLAIN.try_with(|c| c.time_wave_quorum_gap_max_us.fetch_max(us, Relaxed));
}

#[inline]
pub fn record_stage_b_merge_us(us: u64) {
    let _ = ACTIVE_EXPLAIN.try_with(|c| c.time_stage_b_merge_us.fetch_add(us, Relaxed));
}

#[inline]
pub fn record_facet_compute_us(us: u64) {
    let _ = ACTIVE_EXPLAIN.try_with(|c| c.time_facet_compute_us.fetch_add(us, Relaxed));
}

#[inline]
pub fn record_response_encode_us(us: u64) {
    let _ = ACTIVE_EXPLAIN.try_with(|c| c.time_response_encode_us.fetch_add(us, Relaxed));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_explain_has_no_active_collector_or_timer() {
        assert!(!is_active());
        assert!(capture().is_none());
        assert!(start_timer().is_none());
        // All recording calls are safe no-ops when disabled.
        record_returned_bytes(IoFamily::Wal, 100);
        record_wal_cache_hit(1);
        record_scored_rows(5);
        record_reranked_rows(2);
    }

    #[tokio::test]
    async fn collector_separates_estimates_from_observed_and_isolates_concurrent_scopes() {
        let a = Arc::new(QueryExplainCollector::new());
        let b = Arc::new(QueryExplainCollector::new());
        let (ea, eb) = tokio::join!(
            scope(Arc::clone(&a), async {
                a.record_io_attempt(IoFamily::Posting);
                a.record_io_stored_bytes(IoFamily::Posting, 200);
                a.record_io_finish(IoFamily::Posting, true);
                record_returned_bytes(IoFamily::Posting, 400);
                a.record_io_attempt(IoFamily::Wal);
                a.record_io_finish(IoFamily::Wal, false);
                record_scored_rows(120);
                record_reranked_rows(12);
                record_wave_quorum_gap_us(50);
                record_wave_quorum_gap_us(125);
                scope_shard(2, 0, async {
                    record_plan_and_estimates(
                        QueryRouteDecision::FilteredAnn,
                        QueryRouteChoiceReason::AnnResidentOrCheaper,
                        ExplainEstimates {
                            packed: None,
                            ann: Some(QueryRouteEstimate {
                                eligible_rows_upper_bound: 500,
                                pages: 4,
                                bytes: 1024,
                                object_gets: 5,
                                object_bytes: 1280,
                                resident_pages: 1,
                                cold_gets: 4,
                                estimated_score_work: 64_000,
                            }),
                            shadow_cost: None,
                        },
                    );
                })
                .await;
                a.finish()
            }),
            scope(Arc::clone(&b), async {
                b.record_disk_cache_hit();
                record_wal_cache_hit(3);
                record_compact_candidate_cache_hit();
                record_compact_rerank_cache_hit();
                record_centroid_page_cache_hit();
                record_replay_cache_hit();
                b.finish()
            }),
        );

        assert_eq!(ea.schema_version, EXPLAIN_SCHEMA_VERSION);
        assert_eq!(ea.plan.decision, "filtered_ann");
        assert_eq!(ea.plan.shard_decisions.len(), 1);
        assert_eq!(ea.plan.shard_decisions[0].shard_index, 2);
        assert_eq!(ea.estimates.ann.unwrap().cold_gets, 4);
        assert_eq!(ea.observed.io.physical_gets, 2);
        assert_eq!(ea.observed.io.failed_gets, 1);
        assert_eq!(ea.observed.io.stored_bytes_read, 200);
        assert_eq!(ea.observed.io.returned_bytes, 400);
        assert_eq!(ea.observed.io.disk_cache_hits, 0);
        assert_eq!(ea.observed.cache_hits.total(), 0);
        assert_eq!(ea.observed.scored_rows, 120);
        assert_eq!(ea.observed.reranked_rows, 12);
        assert_eq!(ea.observed.timings_us.wave_quorum_gap_max, 125);

        assert_eq!(eb.observed.io.physical_gets, 0);
        assert_eq!(eb.observed.io.disk_cache_hits, 1);
        assert_eq!(eb.observed.cache_hits.wal, 3);
        assert_eq!(eb.observed.cache_hits.compact_candidates, 1);
        assert_eq!(eb.observed.cache_hits.compact_rerank_pages, 1);
        assert_eq!(eb.observed.cache_hits.centroid_pages, 1);
        assert_eq!(eb.observed.cache_hits.replay_cache, 1);
        assert_eq!(eb.observed.cache_hits.total(), 7);
        assert!(eb.estimates.ann.is_none());
    }

    #[tokio::test]
    async fn sharded_plan_aggregation_is_deterministic_and_keeps_estimates_coherent() {
        let estimate = |pages: usize, bytes: u64| QueryRouteEstimate {
            eligible_rows_upper_bound: pages as u64 * 10,
            pages,
            bytes,
            object_gets: pages,
            object_bytes: bytes,
            resident_pages: 0,
            cold_gets: pages,
            estimated_score_work: pages as u64 * 100,
        };
        let run = |order: [(
            usize,
            usize,
            QueryRouteDecision,
            QueryRouteChoiceReason,
            ExplainEstimates,
        ); 3]| {
            let collector = Arc::new(QueryExplainCollector::new());
            async move {
                scope(Arc::clone(&collector), async {
                    for (shard_index, routed_round, decision, reason, estimates) in order {
                        scope_shard(shard_index, routed_round, async {
                            record_plan_and_estimates(decision, reason, estimates);
                        })
                        .await;
                    }
                    collector.finish()
                })
                .await
            }
        };

        let s0 = (
            0,
            0,
            QueryRouteDecision::PackedExact,
            QueryRouteChoiceReason::PackedZeroPages,
            ExplainEstimates {
                packed: Some(estimate(0, 0)),
                ann: None,
                shadow_cost: None,
            },
        );
        let s2 = (
            2,
            0,
            QueryRouteDecision::FilteredAnn,
            QueryRouteChoiceReason::AnnResidentOrCheaper,
            ExplainEstimates {
                packed: None,
                ann: Some(estimate(5, 500)),
                shadow_cost: None,
            },
        );
        let s1_r1 = (
            1,
            1,
            QueryRouteDecision::FilteredAnn,
            QueryRouteChoiceReason::AnnResidentOrCheaper,
            ExplainEstimates {
                packed: Some(estimate(9, 900)),
                ann: Some(estimate(3, 300)),
                shadow_cost: None,
            },
        );

        let forward = run([s0.clone(), s2.clone(), s1_r1.clone()]).await;
        let reversed = run([s1_r1, s2, s0]).await;

        assert_eq!(forward.plan, reversed.plan);
        assert_eq!(forward.estimates, reversed.estimates);
        assert_eq!(forward.plan.decision, "packed_exact");
        assert_eq!(forward.plan.reason, "packed_zero_pages");
        // Must NOT borrow ann estimate from shard 2 or shard 1 round 1.
        assert_eq!(forward.estimates.packed, Some(estimate(0, 0)));
        assert!(forward.estimates.ann.is_none());
        let ordinals: Vec<_> = forward
            .plan
            .shard_decisions
            .iter()
            .map(|d| (d.routed_round, d.shard_index))
            .collect();
        assert_eq!(ordinals, vec![(0, 0), (0, 2), (1, 1)]);
    }

    #[tokio::test]
    async fn timings_us_records_request_decode_and_response_encode_and_serde_defaults() {
        record_request_decode_us(11);
        record_response_encode_us(22);

        let collector = Arc::new(QueryExplainCollector::new());
        let explain = scope(Arc::clone(&collector), async {
            record_request_decode_us(17);
            record_request_decode_us(25);
            record_response_encode_us(31);
            record_response_encode_us(9);
            collector.finish()
        })
        .await;

        assert_eq!(explain.schema_version, EXPLAIN_SCHEMA_VERSION);
        assert_eq!(explain.observed.timings_us.request_decode, 42);
        assert_eq!(explain.observed.timings_us.response_encode, 40);

        let json = serde_json::to_vec(&explain.observed.timings_us).expect("serialize timings_us");
        let round_tripped: ExplainTimingsUs =
            serde_json::from_slice(&json).expect("deserialize timings_us");
        assert_eq!(round_tripped, explain.observed.timings_us);

        let legacy_json = br#"{
            "total": 100,
            "admit_wait": 5,
            "routing_plan": 10,
            "snapshot_select": 15,
            "shard_probe": 50,
            "wave_quorum_gap_max": 3,
            "stage_b_merge": 12,
            "facet_compute": 5
        }"#;
        let legacy: ExplainTimingsUs =
            serde_json::from_slice(legacy_json).expect("deserialize legacy timings_us");
        assert_eq!(legacy.total, 100);
        assert_eq!(legacy.request_decode, 0);
        assert_eq!(legacy.response_encode, 0);
        assert_eq!(legacy.shard_probe, 50);
    }
}
