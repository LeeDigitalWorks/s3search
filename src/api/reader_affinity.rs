//! Soft namespace/tenant reader affinity with load-aware fallback and health failover.
//!
//! Computes deterministic Rendezvous (HRW) affinity weights per reader node so
//! removing or draining a reader keeps surviving namespaces pinned to their existing
//! readers without central coordination. Authorization and snapshot validation remain
//! strictly local to the serving reader.

use crate::{Error, Result};
use lru::LruCache;
use parking_lot::Mutex;
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    num::NonZeroUsize,
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

/// Fleet selection policy used by [`ReaderPool::route`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReaderRoutingMode {
    RoundRobin,
    SoftNamespaceAffinity,
    Adaptive,
}

/// Configuration for [`ReaderPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReaderAffinityConfig {
    pub mode: ReaderRoutingMode,
    pub max_primary_inflight: usize,
    /// Weight multiplier in basis points (`10_000` = `1.0x`) applied to node queue delay EWMA.
    pub queue_delay_weight_bps: u32,
    /// Weight multiplier in basis points (`10_000` = `1.0x`) applied to load-scaled service time.
    pub service_time_weight_bps: u32,
    /// Predicted cost bonus (in microseconds) subtracted for NVMe-resident namespaces.
    pub nvme_residency_bonus_us: u64,
    /// Predicted cost bonus (in microseconds) subtracted for RAM-resident namespaces.
    pub ram_residency_bonus_us: u64,
    /// Half-life in milliseconds for staleness decay on node latency EWMAs (`0` disables decay).
    pub latency_half_life_ms: u64,
}

impl Default for ReaderAffinityConfig {
    fn default() -> Self {
        Self {
            mode: ReaderRoutingMode::SoftNamespaceAffinity,
            max_primary_inflight: 64,
            queue_delay_weight_bps: 10_000,
            service_time_weight_bps: 10_000,
            nvme_residency_bonus_us: 5_000,
            ram_residency_bonus_us: 12_000,
            latency_half_life_ms: 1_000,
        }
    }
}

impl ReaderAffinityConfig {
    pub fn validate(&self) -> Result<()> {
        if self.max_primary_inflight == 0 {
            return Err(Error::Invalid(
                "reader_affinity.max_primary_inflight must be >= 1".into(),
            ));
        }
        Ok(())
    }
}

/// Logical routing identity used to establish soft reader affinity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AffinityKey<'a> {
    pub tenant: &'a str,
    pub namespace: &'a str,
    pub cluster_hint: Option<&'a str>,
}

impl<'a> AffinityKey<'a> {
    pub fn new(tenant: &'a str, namespace: &'a str) -> Self {
        Self {
            tenant,
            namespace,
            cluster_hint: None,
        }
    }

    pub fn with_cluster_hint(mut self, cluster_hint: Option<&'a str>) -> Self {
        self.cluster_hint = cluster_hint;
        self
    }
}

/// Static descriptor for one eligible serving reader in a [`ReaderPool`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReaderNodeSpec {
    pub id: String,
    pub endpoint: String,
}

/// Live health, draining, and in-flight state for one reader in a [`ReaderPool`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReaderNodeSnapshot {
    pub id: String,
    pub endpoint: String,
    pub healthy: bool,
    pub draining: bool,
    pub inflight: usize,
}

/// Cached data tier tracked per namespace on each eligible reader node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum ResidencyTier {
    #[default]
    Cold = 0,
    Nvme = 1,
    Ram = 2,
}

/// Aggregate routing decision counters for [`ReaderPool`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReaderAffinityMetrics {
    pub primary_hits: u64,
    pub load_fallbacks: u64,
    pub unhealthy_fallbacks: u64,
    pub no_eligible: u64,
    pub round_robin_dispatches: u64,
    pub residency_hits: u64,
}

const HEALTHY_BIT: u64 = 1 << 63;
const DRAINING_BIT: u64 = 1 << 62;
const INFLIGHT_MASK: u64 = (1 << 62) - 1;
const MAX_OVERFLOW_RETRIES: usize = 8;
const MAX_RESIDENCY_HINTS_PER_NODE: usize = 4_096;
const EWMA_US_BITS: u32 = 28;
const EWMA_US_MAX: u64 = (1_u64 << EWMA_US_BITS) - 1;
const TS_MASK_U36: u64 = (1_u64 << (64 - EWMA_US_BITS)) - 1;
const TS_HALF_RANGE_U36: u64 = 1_u64 << (63 - EWMA_US_BITS);

/// Lock-free atomic EWMA packing `(last_update_ms: u36, ewma_us: u28)` with wrap-aware
/// staleness decay so a slow or idle reader recovers once latency normalizes.
struct PackedLatencyEwma {
    packed: AtomicU64,
}

impl PackedLatencyEwma {
    const fn new() -> Self {
        Self {
            packed: AtomicU64::new(0),
        }
    }

    fn decay(
        prev_ewma: u64,
        prev_ms: u64,
        wrapped_now: u64,
        half_life_ms: u64,
    ) -> Option<(u64, u64)> {
        if prev_ewma == 0 {
            return Some((0, wrapped_now));
        }
        let elapsed_ms = wrapped_now.wrapping_sub(prev_ms) & TS_MASK_U36;
        if elapsed_ms > TS_HALF_RANGE_U36 {
            // Out-of-order stale timestamp: caller must ignore sample without blending.
            return None;
        }
        if half_life_ms == 0 || elapsed_ms < half_life_ms {
            return Some((prev_ewma, wrapped_now));
        }
        let shifts = elapsed_ms / half_life_ms;
        let decayed = if shifts >= u64::from(EWMA_US_BITS) {
            0
        } else {
            prev_ewma >> shifts
        };
        Some((decayed, wrapped_now))
    }

    fn record_at_ms(&self, now_ms: u64, sample_us: u64, half_life_ms: u64, init_direct: bool) {
        let clamped_sample = sample_us.min(EWMA_US_MAX);
        let wrapped_now = now_ms & TS_MASK_U36;
        let mut prev = self.packed.load(Ordering::Relaxed);
        for _ in 0..8 {
            let prev_ewma = prev & EWMA_US_MAX;
            if clamped_sample == 0 && prev_ewma == 0 {
                return;
            }
            let prev_ms = (prev >> EWMA_US_BITS) & TS_MASK_U36;
            let Some((decayed, next_ms)) =
                Self::decay(prev_ewma, prev_ms, wrapped_now, half_life_ms)
            else {
                return;
            };
            let next_ewma = if init_direct && decayed == 0 {
                clamped_sample
            } else {
                // Alpha = 1/4 balances prompt adaptation/recovery with jitter smoothing.
                ((decayed * 3 + clamped_sample) / 4).min(EWMA_US_MAX)
            };
            let next = if next_ewma == 0 {
                0
            } else {
                (next_ms << EWMA_US_BITS) | next_ewma
            };
            match self.packed.compare_exchange_weak(
                prev,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(actual) => prev = actual,
            }
        }
    }

    fn current_us_at_ms(&self, now_ms: u64, half_life_ms: u64) -> u64 {
        let packed = self.packed.load(Ordering::Relaxed);
        let prev_ewma = packed & EWMA_US_MAX;
        if prev_ewma == 0 {
            return 0;
        }
        let prev_ms = (packed >> EWMA_US_BITS) & TS_MASK_U36;
        Self::decay(prev_ewma, prev_ms, now_ms & TS_MASK_U36, half_life_ms)
            .map_or(prev_ewma, |(decayed, _)| decayed)
    }
}

#[inline]
fn is_eligible_bits(bits: u64) -> bool {
    (bits & HEALTHY_BIT) != 0 && (bits & DRAINING_BIT) == 0
}

#[inline]
fn inflight_from_bits(bits: u64) -> usize {
    usize::try_from(bits & INFLIGHT_MASK).unwrap_or(usize::MAX)
}

struct NodeSlot {
    id: String,
    endpoint: String,
    state: AtomicU64,
    queue_delay_ewma_us: PackedLatencyEwma,
    service_time_ewma_us: PackedLatencyEwma,
    residency: Mutex<LruCache<[u8; 16], ResidencyTier>>,
}

struct PoolCounters {
    primary_hits: AtomicU64,
    load_fallbacks: AtomicU64,
    unhealthy_fallbacks: AtomicU64,
    no_eligible: AtomicU64,
    round_robin_dispatches: AtomicU64,
    residency_hits: AtomicU64,
}

impl Default for PoolCounters {
    fn default() -> Self {
        Self {
            primary_hits: AtomicU64::new(0),
            load_fallbacks: AtomicU64::new(0),
            unhealthy_fallbacks: AtomicU64::new(0),
            no_eligible: AtomicU64::new(0),
            round_robin_dispatches: AtomicU64::new(0),
            residency_hits: AtomicU64::new(0),
        }
    }
}

struct ReaderPoolInner {
    nodes: Vec<NodeSlot>,
    config: ReaderAffinityConfig,
    rr_cursor: AtomicUsize,
    counters: PoolCounters,
    created_at: Instant,
}

/// Client/edge-side reader pool implementing soft namespace affinity with load-aware fallback.
///
/// `max_primary_inflight` is a soft placement threshold that triggers spill to alternate readers
/// and falls back to balanced overflow when all eligible readers are above threshold. Hard tenant
/// overload and concurrency enforcement belongs to `crate::admission::LocalAdmission`.
#[derive(Clone)]
pub struct ReaderPool {
    inner: Arc<ReaderPoolInner>,
}

/// RAII lease releasing a reader slot on drop (including request cancellation).
pub struct ReaderLease {
    inner: Arc<ReaderPoolInner>,
    node_index: usize,
}

impl Drop for ReaderLease {
    fn drop(&mut self) {
        self.inner.nodes[self.node_index]
            .state
            .fetch_sub(1, Ordering::AcqRel);
    }
}

/// Selected reader endpoint and RAII lease returned by [`ReaderPool::route`].
pub struct RoutingDecision {
    pub reader_index: usize,
    pub reader_id: String,
    pub endpoint: String,
    pub used_fallback: bool,
    pub lease: ReaderLease,
}

impl ReaderPool {
    pub fn new(nodes: Vec<ReaderNodeSpec>, config: ReaderAffinityConfig) -> Result<Self> {
        config.validate()?;
        if nodes.is_empty() {
            return Err(Error::Invalid(
                "reader pool requires at least one node".into(),
            ));
        }
        let mut seen = HashSet::with_capacity(nodes.len());
        let mut slots = Vec::with_capacity(nodes.len());
        for spec in nodes {
            if spec.id.trim().is_empty() || spec.endpoint.trim().is_empty() {
                return Err(Error::Invalid(
                    "reader node id and endpoint must be non-empty".into(),
                ));
            }
            if !seen.insert(spec.id.clone()) {
                return Err(Error::Invalid(format!(
                    "duplicate reader node id `{}`",
                    spec.id
                )));
            }
            slots.push(NodeSlot {
                id: spec.id,
                endpoint: spec.endpoint,
                state: AtomicU64::new(HEALTHY_BIT),
                queue_delay_ewma_us: PackedLatencyEwma::new(),
                service_time_ewma_us: PackedLatencyEwma::new(),
                residency: Mutex::new(LruCache::new(
                    NonZeroUsize::new(MAX_RESIDENCY_HINTS_PER_NODE)
                        .expect("residency cache capacity must be > 0"),
                )),
            });
        }
        Ok(Self {
            inner: Arc::new(ReaderPoolInner {
                nodes: slots,
                config,
                rr_cursor: AtomicUsize::new(0),
                counters: PoolCounters::default(),
                created_at: Instant::now(),
            }),
        })
    }

    /// Records observed queue delay and service time for `reader_index` in lock-free EWMAs.
    pub fn observe_reader_latency(
        &self,
        reader_index: usize,
        queue_delay: Duration,
        service_time: Duration,
    ) -> Result<()> {
        let now_ms = u64::try_from(self.inner.created_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.observe_reader_latency_at_ms(reader_index, now_ms, queue_delay, service_time)
    }

    /// Deterministic clock-injected variant of [`ReaderPool::observe_reader_latency`].
    pub fn observe_reader_latency_at_ms(
        &self,
        reader_index: usize,
        now_ms: u64,
        queue_delay: Duration,
        service_time: Duration,
    ) -> Result<()> {
        let slot = self
            .inner
            .nodes
            .get(reader_index)
            .ok_or_else(|| Error::Invalid("reader index out of bounds".into()))?;
        let half_life_ms = self.inner.config.latency_half_life_ms;
        let q_us = u64::try_from(queue_delay.as_micros()).unwrap_or(EWMA_US_MAX);
        let s_us = u64::try_from(service_time.as_micros()).unwrap_or(EWMA_US_MAX);
        slot.queue_delay_ewma_us
            .record_at_ms(now_ms, q_us, half_life_ms, false);
        slot.service_time_ewma_us
            .record_at_ms(now_ms, s_us, half_life_ms, true);
        Ok(())
    }

    /// Returns decayed `(queue_delay_ewma_us, service_time_ewma_us)` for `reader_index`.
    pub fn reader_latency_ewma_us(&self, reader_index: usize) -> Result<(u64, u64)> {
        let now_ms = u64::try_from(self.inner.created_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.reader_latency_ewma_us_at_ms(reader_index, now_ms)
    }

    /// Deterministic clock-injected snapshot of `(queue_delay_ewma_us, service_time_ewma_us)`.
    pub fn reader_latency_ewma_us_at_ms(
        &self,
        reader_index: usize,
        now_ms: u64,
    ) -> Result<(u64, u64)> {
        let slot = self
            .inner
            .nodes
            .get(reader_index)
            .ok_or_else(|| Error::Invalid("reader index out of bounds".into()))?;
        let half_life_ms = self.inner.config.latency_half_life_ms;
        Ok((
            slot.queue_delay_ewma_us
                .current_us_at_ms(now_ms, half_life_ms),
            slot.service_time_ewma_us
                .current_us_at_ms(now_ms, half_life_ms),
        ))
    }

    pub fn set_node_health(&self, index: usize, healthy: bool) -> Result<()> {
        let slot = self
            .inner
            .nodes
            .get(index)
            .ok_or_else(|| Error::Invalid("reader index out of bounds".into()))?;
        if healthy {
            slot.state.fetch_or(HEALTHY_BIT, Ordering::AcqRel);
        } else {
            slot.state.fetch_and(!HEALTHY_BIT, Ordering::AcqRel);
        }
        Ok(())
    }

    pub fn set_node_draining(&self, index: usize, draining: bool) -> Result<()> {
        let slot = self
            .inner
            .nodes
            .get(index)
            .ok_or_else(|| Error::Invalid("reader index out of bounds".into()))?;
        if draining {
            slot.state.fetch_or(DRAINING_BIT, Ordering::AcqRel);
        } else {
            slot.state.fetch_and(!DRAINING_BIT, Ordering::AcqRel);
        }
        Ok(())
    }

    pub fn snapshot(&self) -> Vec<ReaderNodeSnapshot> {
        self.inner
            .nodes
            .iter()
            .map(|slot| {
                let bits = slot.state.load(Ordering::Acquire);
                ReaderNodeSnapshot {
                    id: slot.id.clone(),
                    endpoint: slot.endpoint.clone(),
                    healthy: (bits & HEALTHY_BIT) != 0,
                    draining: (bits & DRAINING_BIT) != 0,
                    inflight: inflight_from_bits(bits),
                }
            })
            .collect()
    }

    pub fn metrics_snapshot(&self) -> ReaderAffinityMetrics {
        ReaderAffinityMetrics {
            primary_hits: self.inner.counters.primary_hits.load(Ordering::Relaxed),
            load_fallbacks: self.inner.counters.load_fallbacks.load(Ordering::Relaxed),
            unhealthy_fallbacks: self
                .inner
                .counters
                .unhealthy_fallbacks
                .load(Ordering::Relaxed),
            no_eligible: self.inner.counters.no_eligible.load(Ordering::Relaxed),
            round_robin_dispatches: self
                .inner
                .counters
                .round_robin_dispatches
                .load(Ordering::Relaxed),
            residency_hits: self.inner.counters.residency_hits.load(Ordering::Relaxed),
        }
    }

    /// Records the known cache residency tier of `key` on reader `reader_index`.
    pub fn record_residency(
        &self,
        reader_index: usize,
        key: &AffinityKey<'_>,
        tier: ResidencyTier,
    ) -> Result<()> {
        let slot = self
            .inner
            .nodes
            .get(reader_index)
            .ok_or_else(|| Error::Invalid("reader index out of bounds".into()))?;
        let key_hash = residency_key_hash(key);
        let mut cache = slot.residency.lock();
        if tier == ResidencyTier::Cold {
            cache.pop(&key_hash);
        } else {
            cache.put(key_hash, tier);
        }
        Ok(())
    }

    /// Clears all residency hints cached for reader `reader_index`.
    pub fn clear_node_residency(&self, reader_index: usize) -> Result<()> {
        let slot = self
            .inner
            .nodes
            .get(reader_index)
            .ok_or_else(|| Error::Invalid("reader index out of bounds".into()))?;
        slot.residency.lock().clear();
        Ok(())
    }

    /// Peeks the cached residency tier of `key` on reader `reader_index` without mutating LRU order.
    pub fn residency_tier(
        &self,
        reader_index: usize,
        key: &AffinityKey<'_>,
    ) -> Result<ResidencyTier> {
        let slot = self
            .inner
            .nodes
            .get(reader_index)
            .ok_or_else(|| Error::Invalid("reader index out of bounds".into()))?;
        let key_hash = residency_key_hash(key);
        Ok(slot
            .residency
            .lock()
            .peek(&key_hash)
            .copied()
            .unwrap_or(ResidencyTier::Cold))
    }

    /// Returns the deterministic HRW-primary eligible reader target `(reader_index, id, endpoint)`
    /// without acquiring an active request lease.
    pub fn preferred_warm_target(&self, key: &AffinityKey<'_>) -> Option<(usize, String, String)> {
        let mut best: Option<(u64, usize)> = None;
        for (idx, slot) in self.inner.nodes.iter().enumerate() {
            if !is_eligible_bits(slot.state.load(Ordering::Acquire)) {
                continue;
            }
            let w = hrw_weight(&slot.id, key);
            if best.is_none_or(|(best_w, best_idx)| {
                w > best_w || (w == best_w && slot.id < self.inner.nodes[best_idx].id)
            }) {
                best = Some((w, idx));
            }
        }
        best.map(|(_, idx)| {
            let slot = &self.inner.nodes[idx];
            (idx, slot.id.clone(), slot.endpoint.clone())
        })
    }

    /// Routes using known cache residency first (`Ram` > `Nvme` > `Cold`), breaking ties by
    /// Rendezvous (HRW) affinity and falling back under saturation or unhealthy/draining state.
    pub fn route_residency_aware(&self, key: &AffinityKey<'_>) -> Option<RoutingDecision> {
        self.route_residency_aware_inner(key, || {}, || {})
    }

    #[cfg(test)]
    fn route_residency_aware_with_hook(
        &self,
        key: &AffinityKey<'_>,
        before_acquire: impl FnOnce(),
    ) -> Option<RoutingDecision> {
        self.route_residency_aware_inner(key, before_acquire, || {})
    }

    #[cfg(test)]
    fn route_residency_aware_with_hooks(
        &self,
        key: &AffinityKey<'_>,
        before_acquire: impl FnOnce(),
        before_metrics: impl FnOnce(),
    ) -> Option<RoutingDecision> {
        self.route_residency_aware_inner(key, before_acquire, before_metrics)
    }

    fn route_residency_aware_inner(
        &self,
        key: &AffinityKey<'_>,
        before_acquire: impl FnOnce(),
        before_metrics: impl FnOnce(),
    ) -> Option<RoutingDecision> {
        if self.inner.config.mode == ReaderRoutingMode::RoundRobin {
            return self.route(key);
        }
        let key_hash = residency_key_hash(key);
        let n = self.inner.nodes.len();
        let mut primary_idx = 0usize;
        let mut best_global_weight = 0u64;
        let mut primary_eligible = false;
        let mut eligible: Vec<(ResidencyTier, u64, usize)> = Vec::with_capacity(n);

        for (idx, slot) in self.inner.nodes.iter().enumerate() {
            let w = hrw_weight(&slot.id, key);
            let is_eligible = is_eligible_bits(slot.state.load(Ordering::Acquire));
            let tier = if is_eligible {
                slot.residency
                    .lock()
                    .peek(&key_hash)
                    .copied()
                    .unwrap_or(ResidencyTier::Cold)
            } else {
                ResidencyTier::Cold
            };
            if idx == 0
                || w > best_global_weight
                || (w == best_global_weight && slot.id < self.inner.nodes[primary_idx].id)
            {
                best_global_weight = w;
                primary_idx = idx;
                primary_eligible = is_eligible;
            }
            if is_eligible {
                eligible.push((tier, w, idx));
            }
        }

        if eligible.is_empty() {
            self.inner
                .counters
                .no_eligible
                .fetch_add(1, Ordering::Relaxed);
            return None;
        }

        eligible.sort_unstable_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| self.inner.nodes[a.2].id.cmp(&self.inner.nodes[b.2].id))
        });

        before_acquire();

        let best_eligible_idx = eligible[0].2;
        let cap = self.inner.config.max_primary_inflight;
        let mut chosen = None;
        let mut best_failure = None;
        for &(tier, _, idx) in &eligible {
            match try_acquire_lease_status(&self.inner.nodes[idx], Some(cap)) {
                LeaseAttempt::Acquired => {
                    chosen = Some((tier, idx));
                    break;
                }
                status @ (LeaseAttempt::Ineligible | LeaseAttempt::Saturated) => {
                    if idx == best_eligible_idx {
                        best_failure = Some(status);
                    }
                }
            }
        }

        let (chosen_tier, chosen_idx) = match chosen {
            Some(selected) => selected,
            None => {
                let overflow_candidates: Vec<(u64, usize)> =
                    eligible.iter().map(|&(_, w, idx)| (w, idx)).collect();
                match self.acquire_saturated_least_loaded(&overflow_candidates) {
                    Some(idx) => {
                        let tier = eligible
                            .iter()
                            .find_map(|&(tier, _, e_idx)| (e_idx == idx).then_some(tier))
                            .unwrap_or(ResidencyTier::Cold);
                        (tier, idx)
                    }
                    None => {
                        self.inner
                            .counters
                            .no_eligible
                            .fetch_add(1, Ordering::Relaxed);
                        return None;
                    }
                }
            }
        };

        before_metrics();

        let used_fallback = self.record_selection_metrics(
            primary_idx,
            primary_eligible,
            best_eligible_idx,
            chosen_idx,
            chosen_tier,
            best_failure,
        );
        Some(self.build_decision(chosen_idx, used_fallback))
    }

    /// Scores eligible readers using queue-delay EWMA, load-adjusted service-time EWMA,
    /// and cache residency bonus (`predicted_cost_us = queue_delay_us + service_time_us *
    /// (1 + inflight / max_primary_inflight) - residency_bonus_us(tier)`), breaking ties
    /// deterministically by Rendezvous (HRW) affinity and falling back under saturation or
    /// unhealthy/draining state.
    pub fn route_adaptive(&self, key: &AffinityKey<'_>) -> Option<RoutingDecision> {
        let now_ms = u64::try_from(self.inner.created_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.route_adaptive_at_ms(key, now_ms)
    }

    /// Deterministic clock-injected variant of [`ReaderPool::route_adaptive`].
    pub fn route_adaptive_at_ms(
        &self,
        key: &AffinityKey<'_>,
        now_ms: u64,
    ) -> Option<RoutingDecision> {
        let cfg = &self.inner.config;
        let key_hash = residency_key_hash(key);
        let n = self.inner.nodes.len();
        let mut primary_idx = 0usize;
        let mut best_global_weight = 0u64;
        let mut primary_eligible = false;
        // (predicted_cost_us, hrw_weight, tier, idx)
        let mut eligible: Vec<(i128, u64, ResidencyTier, usize)> = Vec::with_capacity(n);
        let cap = cfg.max_primary_inflight.max(1) as i128;

        for (idx, slot) in self.inner.nodes.iter().enumerate() {
            let w = hrw_weight(&slot.id, key);
            let bits = slot.state.load(Ordering::Acquire);
            let is_eligible = is_eligible_bits(bits);
            if idx == 0
                || w > best_global_weight
                || (w == best_global_weight && slot.id < self.inner.nodes[primary_idx].id)
            {
                best_global_weight = w;
                primary_idx = idx;
                primary_eligible = is_eligible;
            }
            if is_eligible {
                let tier = slot
                    .residency
                    .lock()
                    .peek(&key_hash)
                    .copied()
                    .unwrap_or(ResidencyTier::Cold);
                let inflight = inflight_from_bits(bits) as i128;
                let queue_delay_us = slot
                    .queue_delay_ewma_us
                    .current_us_at_ms(now_ms, cfg.latency_half_life_ms)
                    as i128;
                let service_time_us = slot
                    .service_time_ewma_us
                    .current_us_at_ms(now_ms, cfg.latency_half_life_ms)
                    as i128;
                let q_cost = (queue_delay_us * i128::from(cfg.queue_delay_weight_bps)) / 10_000;
                let load_adjusted_svc = (service_time_us * (cap + inflight)) / cap;
                let s_cost = (load_adjusted_svc * i128::from(cfg.service_time_weight_bps)) / 10_000;
                let bonus = match tier {
                    ResidencyTier::Cold => 0_i128,
                    ResidencyTier::Nvme => cfg.nvme_residency_bonus_us as i128,
                    ResidencyTier::Ram => cfg.ram_residency_bonus_us as i128,
                };
                let predicted_cost_us = q_cost + s_cost - bonus;
                eligible.push((predicted_cost_us, w, tier, idx));
            }
        }

        if eligible.is_empty() {
            self.inner
                .counters
                .no_eligible
                .fetch_add(1, Ordering::Relaxed);
            return None;
        }

        eligible.sort_unstable_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| self.inner.nodes[a.3].id.cmp(&self.inner.nodes[b.3].id))
        });

        let best_eligible_idx = eligible[0].3;
        let cap_usize = cfg.max_primary_inflight;
        let mut chosen = None;
        let mut best_failure = None;
        for &(_, _, tier, idx) in &eligible {
            match try_acquire_lease_status(&self.inner.nodes[idx], Some(cap_usize)) {
                LeaseAttempt::Acquired => {
                    chosen = Some((tier, idx));
                    break;
                }
                status @ (LeaseAttempt::Ineligible | LeaseAttempt::Saturated) => {
                    if idx == best_eligible_idx {
                        best_failure = Some(status);
                    }
                }
            }
        }

        let (chosen_tier, chosen_idx) = match chosen {
            Some(selected) => selected,
            None => {
                let overflow_candidates: Vec<(u64, usize)> =
                    eligible.iter().map(|&(_, w, _, idx)| (w, idx)).collect();
                match self.acquire_saturated_least_loaded(&overflow_candidates) {
                    Some(idx) => {
                        let tier = eligible
                            .iter()
                            .find_map(|&(_, _, tier, e_idx)| (e_idx == idx).then_some(tier))
                            .unwrap_or(ResidencyTier::Cold);
                        (tier, idx)
                    }
                    None => {
                        self.inner
                            .counters
                            .no_eligible
                            .fetch_add(1, Ordering::Relaxed);
                        return None;
                    }
                }
            }
        };

        let used_fallback = self.record_selection_metrics(
            primary_idx,
            primary_eligible,
            best_eligible_idx,
            chosen_idx,
            chosen_tier,
            best_failure,
        );
        Some(self.build_decision(chosen_idx, used_fallback))
    }

    fn record_selection_metrics(
        &self,
        primary_idx: usize,
        primary_eligible: bool,
        best_eligible_idx: usize,
        chosen_idx: usize,
        chosen_tier: ResidencyTier,
        best_failure: Option<LeaseAttempt>,
    ) -> bool {
        if chosen_tier != ResidencyTier::Cold {
            self.inner
                .counters
                .residency_hits
                .fetch_add(1, Ordering::Relaxed);
        }
        let mut recorded_unhealthy = false;
        if chosen_idx != best_eligible_idx {
            match best_failure {
                Some(LeaseAttempt::Ineligible) => {
                    self.inner
                        .counters
                        .unhealthy_fallbacks
                        .fetch_add(1, Ordering::Relaxed);
                    recorded_unhealthy = true;
                }
                Some(LeaseAttempt::Saturated) | Some(LeaseAttempt::Acquired) | None => {
                    self.inner
                        .counters
                        .load_fallbacks
                        .fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        let used_fallback = chosen_idx != primary_idx;
        if !used_fallback {
            self.inner
                .counters
                .primary_hits
                .fetch_add(1, Ordering::Relaxed);
        } else if !recorded_unhealthy
            && best_eligible_idx != primary_idx
            && (!is_eligible_bits(self.inner.nodes[primary_idx].state.load(Ordering::Acquire))
                || !primary_eligible)
        {
            self.inner
                .counters
                .unhealthy_fallbacks
                .fetch_add(1, Ordering::Relaxed);
        }
        used_fallback
    }

    pub fn route(&self, key: &AffinityKey<'_>) -> Option<RoutingDecision> {
        match self.inner.config.mode {
            ReaderRoutingMode::RoundRobin => {
                let n = self.inner.nodes.len();
                let start = self.inner.rr_cursor.fetch_add(1, Ordering::Relaxed) % n;
                for offset in 0..n {
                    let chosen = (start + offset) % n;
                    if try_acquire_lease(&self.inner.nodes[chosen], None) {
                        self.inner
                            .counters
                            .round_robin_dispatches
                            .fetch_add(1, Ordering::Relaxed);
                        return Some(self.build_decision(chosen, false));
                    }
                }
                self.inner
                    .counters
                    .no_eligible
                    .fetch_add(1, Ordering::Relaxed);
                None
            }
            ReaderRoutingMode::SoftNamespaceAffinity => self.route_soft_affinity(key),
            ReaderRoutingMode::Adaptive => self.route_adaptive(key),
        }
    }

    fn route_soft_affinity(&self, key: &AffinityKey<'_>) -> Option<RoutingDecision> {
        let n = self.inner.nodes.len();
        let mut primary_idx = 0usize;
        let mut best_global_weight = 0u64;
        let mut primary_eligible = false;
        let mut eligible: Vec<(u64, usize)> = Vec::with_capacity(n);

        for (idx, slot) in self.inner.nodes.iter().enumerate() {
            let w = hrw_weight(&slot.id, key);
            if idx == 0
                || w > best_global_weight
                || (w == best_global_weight && slot.id < self.inner.nodes[primary_idx].id)
            {
                best_global_weight = w;
                primary_idx = idx;
                primary_eligible = is_eligible_bits(slot.state.load(Ordering::Acquire));
            }
            if is_eligible_bits(slot.state.load(Ordering::Acquire)) {
                eligible.push((w, idx));
            }
        }

        if eligible.is_empty() {
            self.inner
                .counters
                .no_eligible
                .fetch_add(1, Ordering::Relaxed);
            return None;
        }

        let cap = self.inner.config.max_primary_inflight;
        // Fast path: acquire global primary without sorting remaining candidates.
        if primary_eligible && try_acquire_lease(&self.inner.nodes[primary_idx], Some(cap)) {
            self.inner
                .counters
                .primary_hits
                .fetch_add(1, Ordering::Relaxed);
            return Some(self.build_decision(primary_idx, false));
        }

        eligible.sort_unstable_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| self.inner.nodes[a.1].id.cmp(&self.inner.nodes[b.1].id))
        });

        let mut chosen = None;
        for &(_, idx) in &eligible {
            if idx == primary_idx && !primary_eligible {
                continue;
            }
            if try_acquire_lease(&self.inner.nodes[idx], Some(cap)) {
                chosen = Some(idx);
                break;
            }
        }

        let chosen = match chosen {
            Some(idx) => idx,
            None => match self.acquire_saturated_least_loaded(&eligible) {
                Some(idx) => idx,
                None => {
                    self.inner
                        .counters
                        .no_eligible
                        .fetch_add(1, Ordering::Relaxed);
                    return None;
                }
            },
        };

        let used_fallback = chosen != primary_idx;
        if !used_fallback {
            self.inner
                .counters
                .primary_hits
                .fetch_add(1, Ordering::Relaxed);
        } else if !is_eligible_bits(self.inner.nodes[primary_idx].state.load(Ordering::Acquire)) {
            self.inner
                .counters
                .unhealthy_fallbacks
                .fetch_add(1, Ordering::Relaxed);
        } else {
            self.inner
                .counters
                .load_fallbacks
                .fetch_add(1, Ordering::Relaxed);
        }
        Some(self.build_decision(chosen, used_fallback))
    }

    fn acquire_saturated_least_loaded(&self, eligible: &[(u64, usize)]) -> Option<usize> {
        let len = eligible.len();
        for _ in 0..MAX_OVERFLOW_RETRIES {
            let start = self.inner.rr_cursor.fetch_add(1, Ordering::Relaxed) % len;
            let mut best: Option<(usize, u64, usize)> = None;
            for offset in 0..len {
                let idx = eligible[(start + offset) % len].1;
                let cur = self.inner.nodes[idx].state.load(Ordering::Acquire);
                if !is_eligible_bits(cur) {
                    continue;
                }
                let inflight = inflight_from_bits(cur);
                if best.is_none_or(|(_, _, best_inflight)| inflight < best_inflight) {
                    best = Some((idx, cur, inflight));
                }
            }
            let (best_idx, observed_bits, _) = best?;
            if (observed_bits & INFLIGHT_MASK) < INFLIGHT_MASK
                && self.inner.nodes[best_idx]
                    .state
                    .compare_exchange(
                        observed_bits,
                        observed_bits + 1,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_ok()
            {
                return Some(best_idx);
            }
        }
        let start = self.inner.rr_cursor.fetch_add(1, Ordering::Relaxed) % len;
        for offset in 0..len {
            let idx = eligible[(start + offset) % len].1;
            if try_acquire_lease(&self.inner.nodes[idx], None) {
                return Some(idx);
            }
        }
        None
    }

    fn build_decision(&self, chosen: usize, used_fallback: bool) -> RoutingDecision {
        let slot = &self.inner.nodes[chosen];
        RoutingDecision {
            reader_index: chosen,
            reader_id: slot.id.clone(),
            endpoint: slot.endpoint.clone(),
            used_fallback,
            lease: ReaderLease {
                inner: Arc::clone(&self.inner),
                node_index: chosen,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LeaseAttempt {
    Acquired,
    Ineligible,
    Saturated,
}

fn try_acquire_lease_status(slot: &NodeSlot, cap: Option<usize>) -> LeaseAttempt {
    let mut cur = slot.state.load(Ordering::Acquire);
    loop {
        if !is_eligible_bits(cur) {
            return LeaseAttempt::Ineligible;
        }
        let inflight = cur & INFLIGHT_MASK;
        if inflight >= INFLIGHT_MASK {
            return LeaseAttempt::Saturated;
        }
        if cap.is_some_and(|limit| inflight >= limit as u64) {
            return LeaseAttempt::Saturated;
        }
        match slot
            .state
            .compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => return LeaseAttempt::Acquired,
            Err(observed) => cur = observed,
        }
    }
}

fn try_acquire_lease(slot: &NodeSlot, cap: Option<usize>) -> bool {
    try_acquire_lease_status(slot, cap) == LeaseAttempt::Acquired
}

fn hrw_weight(node_id: &str, key: &AffinityKey<'_>) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(node_id.as_bytes());
    hasher.update([0xff]);
    hasher.update(key.tenant.as_bytes());
    hasher.update([0xff]);
    hasher.update(key.namespace.as_bytes());
    if let Some(hint) = key.cluster_hint {
        hasher.update([0xfe]);
        hasher.update(hint.as_bytes());
    }
    let digest = hasher.finalize();
    u64::from_le_bytes(digest[..8].try_into().expect("sha256 has >= 8 bytes"))
}

fn residency_key_hash(key: &AffinityKey<'_>) -> [u8; 16] {
    let mut hasher = Sha256::new();
    hasher.update(b"s3search.reader_residency.v1");
    hasher.update([0xff]);
    hasher.update(key.tenant.as_bytes());
    hasher.update([0xff]);
    hasher.update(key.namespace.as_bytes());
    if let Some(hint) = key.cluster_hint {
        hasher.update([0xfe]);
        hasher.update(hint.as_bytes());
    }
    let digest = hasher.finalize();
    digest[..16].try_into().expect("sha256 has >= 16 bytes")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_nodes(n: usize) -> Vec<ReaderNodeSpec> {
        (0..n)
            .map(|i| ReaderNodeSpec {
                id: format!("reader-{i}"),
                endpoint: format!("http://127.0.0.1:{}", 8080 + i),
            })
            .collect()
    }

    #[test]
    fn config_and_pool_validation_table() {
        assert!(
            ReaderAffinityConfig {
                mode: ReaderRoutingMode::SoftNamespaceAffinity,
                max_primary_inflight: 0,
                ..ReaderAffinityConfig::default()
            }
            .validate()
            .is_err()
        );
        assert!(ReaderPool::new(vec![], ReaderAffinityConfig::default()).is_err());
        assert!(
            ReaderPool::new(
                vec![
                    ReaderNodeSpec {
                        id: "dup".into(),
                        endpoint: "http://a".into()
                    },
                    ReaderNodeSpec {
                        id: "dup".into(),
                        endpoint: "http://b".into()
                    },
                ],
                ReaderAffinityConfig::default(),
            )
            .is_err()
        );
        assert!(
            ReaderPool::new(
                vec![ReaderNodeSpec {
                    id: "".into(),
                    endpoint: "http://a".into()
                }],
                ReaderAffinityConfig::default(),
            )
            .is_err()
        );
    }

    #[test]
    fn soft_affinity_is_deterministic_loads_balance_on_saturation_and_recovers_on_drop() {
        let pool = ReaderPool::new(
            sample_nodes(4),
            ReaderAffinityConfig {
                mode: ReaderRoutingMode::SoftNamespaceAffinity,
                max_primary_inflight: 2,
                ..ReaderAffinityConfig::default()
            },
        )
        .unwrap();

        let key_hint = AffinityKey::new("tenant-a", "ns-hot").with_cluster_hint(Some("shard-3"));
        let hint_a = pool.route(&key_hint).unwrap();
        let hint_a_idx = hint_a.reader_index;
        assert!(!hint_a.used_fallback);
        drop(hint_a);
        let hint_b = pool.route(&key_hint).unwrap();
        assert_eq!(hint_b.reader_index, hint_a_idx);
        assert!(!hint_b.used_fallback);
        drop(hint_b);

        let key_plain = AffinityKey::new("tenant-a", "ns-hot");
        let first = pool.route(&key_plain).unwrap();
        let primary_idx = first.reader_index;
        assert!(!first.used_fallback);

        let second = pool.route(&key_plain).unwrap();
        assert_eq!(second.reader_index, primary_idx);
        assert!(!second.used_fallback);

        // Primary now holds 2/2 inflight; 3rd concurrent request falls back deterministically.
        let fallback = pool.route(&key_plain).unwrap();
        assert_ne!(fallback.reader_index, primary_idx);
        assert!(fallback.used_fallback);
        let fallback_idx = fallback.reader_index;

        // Releasing one primary lease immediately restores primary routing.
        drop(second);
        let recovered = pool.route(&key_plain).unwrap();
        assert_eq!(recovered.reader_index, primary_idx);
        assert!(!recovered.used_fallback);
        drop((first, recovered, fallback));

        let snap = pool.snapshot();
        assert!(snap.iter().all(|n| n.inflight == 0));
        assert_ne!(fallback_idx, primary_idx);
        let metrics = pool.metrics_snapshot();
        assert_eq!(metrics.primary_hits, 5);
        assert_eq!(metrics.load_fallbacks, 1);
    }

    #[test]
    fn unhealthy_or_draining_nodes_failover_and_all_down_returns_none() {
        let pool = ReaderPool::new(sample_nodes(3), ReaderAffinityConfig::default()).unwrap();
        let key = AffinityKey::new("tenant-b", "ns-1");
        let primary = pool.route(&key).unwrap();
        let primary_idx = primary.reader_index;
        drop(primary);

        pool.set_node_health(primary_idx, false).unwrap();
        let backup_a = pool.route(&key).unwrap();
        assert_ne!(backup_a.reader_index, primary_idx);
        assert!(backup_a.used_fallback);
        let backup_idx = backup_a.reader_index;
        drop(backup_a);

        // Draining backup triggers failover to remaining healthy reader.
        pool.set_node_draining(backup_idx, true).unwrap();
        let survivor = pool.route(&key).unwrap();
        assert_ne!(survivor.reader_index, primary_idx);
        assert_ne!(survivor.reader_index, backup_idx);
        let survivor_idx = survivor.reader_index;
        drop(survivor);

        pool.set_node_health(survivor_idx, false).unwrap();
        assert!(pool.route(&key).is_none());
        let metrics = pool.metrics_snapshot();
        assert_eq!(metrics.unhealthy_fallbacks, 2);
        assert_eq!(metrics.no_eligible, 1);
        assert!(pool.snapshot().iter().all(|n| n.inflight == 0));
    }

    #[test]
    fn round_robin_distributes_uniformly_across_eligible_nodes() {
        let pool = ReaderPool::new(
            sample_nodes(4),
            ReaderAffinityConfig {
                mode: ReaderRoutingMode::RoundRobin,
                max_primary_inflight: 8,
                ..ReaderAffinityConfig::default()
            },
        )
        .unwrap();
        let key = AffinityKey::new("tenant-a", "ns-single");
        let mut counts = [0usize; 4];
        for _ in 0..40 {
            let dec = pool.route(&key).unwrap();
            counts[dec.reader_index] += 1;
        }
        assert_eq!(counts, [10, 10, 10, 10]);
        assert_eq!(pool.metrics_snapshot().round_robin_dispatches, 40);
    }

    #[test]
    fn concurrent_drain_fence_prevents_subsequent_lease_acquisition() {
        use std::sync::atomic::AtomicBool;

        let pool = ReaderPool::new(
            sample_nodes(3),
            ReaderAffinityConfig {
                mode: ReaderRoutingMode::SoftNamespaceAffinity,
                max_primary_inflight: 64,
                ..ReaderAffinityConfig::default()
            },
        )
        .unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let drained = Arc::new(AtomicBool::new(false));
        let post_drain_violation = Arc::new(AtomicUsize::new(0));

        let mut handles = Vec::new();
        for tid in 0..4 {
            let pool = pool.clone();
            let stop = Arc::clone(&stop);
            let drained = Arc::clone(&drained);
            let post_drain_violation = Arc::clone(&post_drain_violation);
            handles.push(std::thread::spawn(move || {
                let key =
                    AffinityKey::new("tenant-fence", if tid % 2 == 0 { "ns-a" } else { "ns-b" });
                while !stop.load(Ordering::Acquire) {
                    if let Some(dec) = pool.route(&key) {
                        if drained.load(Ordering::SeqCst) && dec.reader_index == 0 {
                            // Confirm if a post-drain route acquired node 0 after drain became visible.
                            post_drain_violation.fetch_add(1, Ordering::Relaxed);
                        }
                        drop(dec);
                    }
                }
            }));
        }

        std::thread::sleep(std::time::Duration::from_millis(20));
        pool.set_node_draining(0, true).unwrap();
        // Wait until all pre-drain leases on node 0 drain down to zero.
        while pool.snapshot()[0].inflight > 0 {
            std::thread::yield_now();
        }
        drained.store(true, Ordering::SeqCst);
        std::thread::sleep(std::time::Duration::from_millis(30));
        stop.store(true, Ordering::Release);
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(
            post_drain_violation.load(Ordering::Relaxed),
            0,
            "drained node must never acquire a new lease after draining starts"
        );
        assert_eq!(pool.snapshot()[0].inflight, 0);
    }

    #[test]
    fn saturated_least_loaded_fallback_spreads_equal_load_ties_across_nodes() {
        let pool = ReaderPool::new(
            sample_nodes(4),
            ReaderAffinityConfig {
                mode: ReaderRoutingMode::SoftNamespaceAffinity,
                max_primary_inflight: 1,
                ..ReaderAffinityConfig::default()
            },
        )
        .unwrap();
        let key = AffinityKey::new("tenant-hot", "ns-saturated");
        // First 4 leases fill all 4 nodes to cap=1.
        let mut held = Vec::new();
        for _ in 0..4 {
            held.push(pool.route(&key).unwrap());
        }
        assert!(pool.snapshot().iter().all(|n| n.inflight == 1));

        // Next 8 saturated overflow leases must spread evenly across all 4 nodes (+2 each).
        for _ in 0..8 {
            held.push(pool.route(&key).unwrap());
        }
        let inflights: Vec<usize> = pool.snapshot().into_iter().map(|n| n.inflight).collect();
        assert_eq!(
            inflights,
            vec![3, 3, 3, 3],
            "saturated ties must balance evenly rather than concentrating on one node"
        );
        drop(held);
        assert!(pool.snapshot().iter().all(|n| n.inflight == 0));
    }

    #[test]
    fn residency_aware_routing_prefers_ram_then_nvme_then_hrw_with_load_and_health_fallback() {
        let pool = ReaderPool::new(
            sample_nodes(4),
            ReaderAffinityConfig {
                mode: ReaderRoutingMode::SoftNamespaceAffinity,
                max_primary_inflight: 2,
                ..ReaderAffinityConfig::default()
            },
        )
        .unwrap();

        let key = AffinityKey::new("tenant-res", "ns-hot").with_cluster_hint(Some("shard-1"));
        assert!(pool.record_residency(99, &key, ResidencyTier::Ram).is_err());
        assert!(pool.clear_node_residency(99).is_err());
        assert!(pool.residency_tier(99, &key).is_err());

        let (primary_idx, primary_id, _) = pool.preferred_warm_target(&key).unwrap();
        let baseline = pool.route_residency_aware(&key).unwrap();
        assert_eq!(baseline.reader_index, primary_idx);
        assert_eq!(baseline.reader_id, primary_id);
        assert!(!baseline.used_fallback);
        drop(baseline);

        // Cold -> primary HRW hit, no residency_hits yet.
        assert_eq!(pool.metrics_snapshot().primary_hits, 1);
        assert_eq!(pool.metrics_snapshot().residency_hits, 0);

        let nvme_idx = (primary_idx + 1) % 4;
        let ram_idx = (primary_idx + 2) % 4;
        pool.record_residency(nvme_idx, &key, ResidencyTier::Nvme)
            .unwrap();
        assert_eq!(
            pool.residency_tier(nvme_idx, &key).unwrap(),
            ResidencyTier::Nvme
        );

        // Nvme on secondary beats Cold on primary, counted as residency_hit without load_fallback.
        let via_nvme = pool.route_residency_aware(&key).unwrap();
        assert_eq!(via_nvme.reader_index, nvme_idx);
        assert!(via_nvme.used_fallback);
        assert_eq!(pool.metrics_snapshot().residency_hits, 1);
        assert_eq!(pool.metrics_snapshot().load_fallbacks, 0);
        drop(via_nvme);

        // Ram on third node beats Nvme on second node.
        pool.record_residency(ram_idx, &key, ResidencyTier::Ram)
            .unwrap();
        let r1 = pool.route_residency_aware(&key).unwrap();
        let r2 = pool.route_residency_aware(&key).unwrap();
        assert_eq!(r1.reader_index, ram_idx);
        assert_eq!(r2.reader_index, ram_idx);
        assert_eq!(pool.metrics_snapshot().residency_hits, 3);
        assert_eq!(pool.metrics_snapshot().load_fallbacks, 0);

        // Saturate ram_idx (cap=2) -> falls back to Nvme node next, NOT Cold node!
        let r3 = pool.route_residency_aware(&key).unwrap();
        assert_eq!(r3.reader_index, nvme_idx);
        assert_eq!(pool.metrics_snapshot().residency_hits, 4);
        assert_eq!(pool.metrics_snapshot().load_fallbacks, 1);
        drop((r1, r2, r3));

        // Clear Ram node residency + downgrade Nvme back to Cold -> restores HRW primary.
        pool.clear_node_residency(ram_idx).unwrap();
        pool.record_residency(nvme_idx, &key, ResidencyTier::Cold)
            .unwrap();
        assert_eq!(
            pool.residency_tier(ram_idx, &key).unwrap(),
            ResidencyTier::Cold
        );
        assert_eq!(
            pool.residency_tier(nvme_idx, &key).unwrap(),
            ResidencyTier::Cold
        );
        // Saturate a Ram-resident secondary while primary is Cold -> falls back to Cold primary
        // and counts both primary_hits and load_fallbacks.
        pool.record_residency(ram_idx, &key, ResidencyTier::Ram)
            .unwrap();
        let before_sat_primary = pool.metrics_snapshot();
        let s1 = pool.route_residency_aware(&key).unwrap();
        let s2 = pool.route_residency_aware(&key).unwrap();
        assert_eq!(s1.reader_index, ram_idx);
        assert_eq!(s2.reader_index, ram_idx);
        let fallback_primary = pool.route_residency_aware(&key).unwrap();
        assert_eq!(fallback_primary.reader_index, primary_idx);
        assert!(!fallback_primary.used_fallback);
        let after_sat_primary = pool.metrics_snapshot();
        assert_eq!(
            after_sat_primary.primary_hits - before_sat_primary.primary_hits,
            1
        );
        assert_eq!(
            after_sat_primary.load_fallbacks - before_sat_primary.load_fallbacks,
            1
        );
        drop((s1, s2, fallback_primary));
        pool.clear_node_residency(ram_idx).unwrap();
        let restored = pool.route_residency_aware(&key).unwrap();
        assert_eq!(restored.reader_index, primary_idx);
        drop(restored);

        // preferred_warm_target skips draining/unhealthy nodes; route_residency_aware records unhealthy_fallbacks.
        pool.record_residency(ram_idx, &key, ResidencyTier::Ram)
            .unwrap();
        pool.set_node_draining(primary_idx, true).unwrap();
        let warm_target = pool.preferred_warm_target(&key).unwrap();
        assert_ne!(warm_target.0, primary_idx);
        let failover = pool.route_residency_aware(&key).unwrap();
        assert_eq!(failover.reader_index, ram_idx);
        assert_eq!(pool.metrics_snapshot().unhealthy_fallbacks, 1);
        drop(failover);

        // Bounded LRU eviction per node (cap = MAX_RESIDENCY_HINTS_PER_NODE).
        let oldest = AffinityKey::new("tenant-lru", "ns-0");
        pool.record_residency(0, &oldest, ResidencyTier::Ram)
            .unwrap();
        for i in 1..=MAX_RESIDENCY_HINTS_PER_NODE {
            let ns = format!("ns-{i}");
            let k = AffinityKey::new("tenant-lru", &ns);
            pool.record_residency(0, &k, ResidencyTier::Nvme).unwrap();
        }
        assert_eq!(
            pool.residency_tier(0, &oldest).unwrap(),
            ResidencyTier::Cold
        );
        let newest_ns = format!("ns-{MAX_RESIDENCY_HINTS_PER_NODE}");
        let newest = AffinityKey::new("tenant-lru", &newest_ns);
        assert_eq!(
            pool.residency_tier(0, &newest).unwrap(),
            ResidencyTier::Nvme
        );

        // Concurrent draining transition between eligible scan and lease acquisition on a
        // Ram-resident secondary classifies fallback to Cold primary as unhealthy, not load.
        let pool_race = ReaderPool::new(
            sample_nodes(3),
            ReaderAffinityConfig {
                mode: ReaderRoutingMode::SoftNamespaceAffinity,
                max_primary_inflight: 2,
                ..ReaderAffinityConfig::default()
            },
        )
        .unwrap();
        let race_key = AffinityKey::new("tenant-res", "ns-race-drain");
        let race_primary = pool_race.route(&race_key).unwrap().reader_index;
        let race_secondary = (race_primary + 1) % 3;
        pool_race
            .record_residency(race_secondary, &race_key, ResidencyTier::Ram)
            .unwrap();
        let before_drain = pool_race.metrics_snapshot();
        let drain_decision = pool_race
            .route_residency_aware_with_hook(&race_key, || {
                pool_race.set_node_draining(race_secondary, true).unwrap();
            })
            .unwrap();
        assert_eq!(drain_decision.reader_index, race_primary);
        assert!(!drain_decision.used_fallback);
        let after_drain = pool_race.metrics_snapshot();
        assert_eq!(after_drain.primary_hits - before_drain.primary_hits, 1);
        assert_eq!(
            after_drain.unhealthy_fallbacks - before_drain.unhealthy_fallbacks,
            1
        );
        assert_eq!(after_drain.load_fallbacks - before_drain.load_fallbacks, 0);
        assert_eq!(after_drain.residency_hits - before_drain.residency_hits, 0);

        // When preferred == HRW primary fails due to Saturation and transitions to draining
        // before metric accounting, attribute only to load_fallbacks (no double-count).
        let pool_dbl = ReaderPool::new(
            sample_nodes(3),
            ReaderAffinityConfig {
                mode: ReaderRoutingMode::SoftNamespaceAffinity,
                max_primary_inflight: 1,
                ..ReaderAffinityConfig::default()
            },
        )
        .unwrap();
        let dbl_key = AffinityKey::new("tenant-res", "ns-dbl-race");
        let hold_primary = pool_dbl.route(&dbl_key).unwrap();
        let dbl_primary = hold_primary.reader_index;
        let before_dbl = pool_dbl.metrics_snapshot();
        let dbl_decision = pool_dbl
            .route_residency_aware_with_hooks(
                &dbl_key,
                || {},
                || {
                    pool_dbl.set_node_draining(dbl_primary, true).unwrap();
                },
            )
            .unwrap();
        assert_ne!(dbl_decision.reader_index, dbl_primary);
        assert!(dbl_decision.used_fallback);
        let after_dbl = pool_dbl.metrics_snapshot();
        assert_eq!(after_dbl.load_fallbacks - before_dbl.load_fallbacks, 1);
        assert_eq!(
            after_dbl.unhealthy_fallbacks - before_dbl.unhealthy_fallbacks,
            0
        );
        drop((hold_primary, dbl_decision));
    }

    #[test]
    fn adaptive_routing_ewma_wrap_decay_and_slow_reader_recovery() {
        let pool = ReaderPool::new(
            sample_nodes(4),
            ReaderAffinityConfig {
                mode: ReaderRoutingMode::Adaptive,
                max_primary_inflight: 8,
                queue_delay_weight_bps: 10_000,
                service_time_weight_bps: 10_000,
                nvme_residency_bonus_us: 2_000,
                ram_residency_bonus_us: 5_000,
                latency_half_life_ms: 500,
            },
        )
        .unwrap();
        let key = AffinityKey::new("tenant-adp", "ns-hot");
        let (primary_idx, _, _) = pool.preferred_warm_target(&key).unwrap();
        let secondary_idx = (primary_idx + 1) % 4;

        // Cold start ties on 0 cost -> deterministic HRW primary wins.
        let d0 = pool.route_adaptive_at_ms(&key, 0).unwrap();
        assert_eq!(d0.reader_index, primary_idx);
        assert!(!d0.used_fallback);
        drop(d0);

        // Record Ram residency on primary and Nvme on secondary.
        pool.record_residency(primary_idx, &key, ResidencyTier::Ram)
            .unwrap();
        pool.record_residency(secondary_idx, &key, ResidencyTier::Nvme)
            .unwrap();

        // Healthy baseline: primary (1ms svc - 5ms ram = -4ms) beats secondary (1ms svc - 2ms nvme = -1ms).
        pool.observe_reader_latency_at_ms(
            primary_idx,
            10,
            Duration::ZERO,
            Duration::from_millis(1),
        )
        .unwrap();
        pool.observe_reader_latency_at_ms(
            secondary_idx,
            10,
            Duration::ZERO,
            Duration::from_millis(1),
        )
        .unwrap();
        let d1 = pool.route_adaptive_at_ms(&key, 10).unwrap();
        assert_eq!(d1.reader_index, primary_idx);
        drop(d1);

        // Degrade primary with sustained queue delay + slow service time -> shifts to healthy secondary.
        for step in 1..=4 {
            pool.observe_reader_latency_at_ms(
                primary_idx,
                10 + step * 10,
                Duration::from_millis(20),
                Duration::from_millis(25),
            )
            .unwrap();
        }
        let d2 = pool.route_adaptive_at_ms(&key, 50).unwrap();
        assert_ne!(
            d2.reader_index, primary_idx,
            "degraded primary should be avoided"
        );
        assert_eq!(
            d2.reader_index, secondary_idx,
            "healthy Nvme secondary (-1ms) beats Cold peers (0ms)"
        );
        drop(d2);

        // Once primary latency normalizes (via staleness decay across 36-bit timestamp rollover),
        // primary recovers and reclaims its Ram residency affinity.
        let rollover = (1_u64 << 36) - 100;
        pool.observe_reader_latency_at_ms(
            primary_idx,
            rollover,
            Duration::from_millis(20),
            Duration::from_millis(20),
        )
        .unwrap();
        // Out-of-order older timestamp does not corrupt EWMA.
        let stale_check = pool
            .reader_latency_ewma_us_at_ms(primary_idx, rollover - 10)
            .unwrap();
        assert!(stale_check.1 > 5_000);
        // Advancing past rollover + multiple half-lives decays EWMA down toward zero.
        let after_decay = pool
            .reader_latency_ewma_us_at_ms(primary_idx, (1_u64 << 36) + 5_000)
            .unwrap();
        assert!(
            after_decay.0 < 100 && after_decay.1 < 100,
            "expected wrap-aware staleness decay to recover slow node, got {after_decay:?}"
        );
        let recovered = pool
            .route_adaptive_at_ms(&key, (1_u64 << 36) + 5_000)
            .unwrap();
        assert_eq!(recovered.reader_index, primary_idx);
        drop(recovered);

        // Unhealthy/draining failover still works in Adaptive mode.
        pool.set_node_draining(primary_idx, true).unwrap();
        let failover = pool
            .route_adaptive_at_ms(&key, (1_u64 << 36) + 5_010)
            .unwrap();
        assert_eq!(failover.reader_index, secondary_idx);
        drop(failover);
        for idx in 0..4 {
            let _ = pool.set_node_health(idx, false);
        }
        assert!(pool.route(&key).is_none());
    }

    #[test]
    fn packed_latency_ewma_rejects_stale_samples_across_36bit_rollover_without_blending() {
        let ewma = PackedLatencyEwma::new();
        let pre_rollover = TS_MASK_U36 - 5;
        ewma.record_at_ms(pre_rollover, 1_000, 500, true);
        let before_packed = ewma.packed.load(Ordering::Relaxed);
        assert_eq!(ewma.current_us_at_ms(pre_rollover, 500), 1_000);

        // Stale sample immediately before 36-bit rollover must not blend into EWMA or change packed state.
        assert_eq!(
            PackedLatencyEwma::decay(1_000, pre_rollover, pre_rollover - 1, 500),
            None
        );
        ewma.record_at_ms(pre_rollover - 1, 101_000, 500, true);
        assert_eq!(ewma.packed.load(Ordering::Relaxed), before_packed);
        assert_eq!(ewma.current_us_at_ms(pre_rollover, 500), 1_000);

        // Advance cleanly across 36-bit rollover (TS_MASK_U36 + 1 + 5 = wrapped 5).
        let post_rollover = TS_MASK_U36 + 6; // wrapped_now == 5
        ewma.record_at_ms(post_rollover, 1_000, 500, true);
        let post_packed = ewma.packed.load(Ordering::Relaxed);
        assert_eq!(ewma.current_us_at_ms(post_rollover, 500), 1_000);

        // Stale sample from just before rollover (wrapped pre_rollover < post_rollover across wrap)
        // must return None from decay and leave EWMA + timestamp untouched.
        assert_eq!(
            PackedLatencyEwma::decay(1_000, post_rollover & TS_MASK_U36, TS_MASK_U36, 500),
            None
        );
        ewma.record_at_ms(TS_MASK_U36, 101_000, 500, true);
        assert_eq!(ewma.packed.load(Ordering::Relaxed), post_packed);
        assert_eq!(ewma.current_us_at_ms(post_rollover, 500), 1_000);

        // Also verify ReaderPool::observe_reader_latency_at_ms ignores stale samples across rollover.
        let pool = ReaderPool::new(
            sample_nodes(2),
            ReaderAffinityConfig {
                mode: ReaderRoutingMode::Adaptive,
                latency_half_life_ms: 500,
                ..ReaderAffinityConfig::default()
            },
        )
        .unwrap();
        pool.observe_reader_latency_at_ms(
            0,
            post_rollover,
            Duration::ZERO,
            Duration::from_micros(1_000),
        )
        .unwrap();
        pool.observe_reader_latency_at_ms(
            0,
            TS_MASK_U36,
            Duration::ZERO,
            Duration::from_micros(101_000),
        )
        .unwrap();
        assert_eq!(
            pool.reader_latency_ewma_us_at_ms(0, post_rollover).unwrap(),
            (0, 1_000)
        );
    }
}
