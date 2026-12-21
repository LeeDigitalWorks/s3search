#![forbid(unsafe_code)]

//! Adaptive shard probe wave admission policy.

use std::{
    sync::atomic::{AtomicU64, AtomicUsize, Ordering},
    time::{Duration, Instant},
};

pub(crate) const MAX_SHARD_WAVE_WIDTH: usize = 64;
pub(crate) const QUEUE_DELAY_DEADBAND: Duration = Duration::from_millis(2);
pub(crate) const QUEUE_DELAY_HYSTERESIS_CLEAR: Duration = Duration::from_millis(1);
const HYSTERESIS_RECOVERY_STREAK: u8 = 2;

/// Lock-free pressure snapshot guiding shard wave fanout and straggler hedging.
///
/// `pool_used_bytes` / `pool_limit_bytes` measure **non-evictable** cache overhead (evicted entries
/// still pinned by active caller handles against the non-evictable headroom budget), never
/// evictable warm LRU residency. `hydration` tracks `ColdHydrationBudget` permit, byte, and waiter
/// saturation so parallel waves back off before cold-hydration timeouts trigger.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WavePressure {
    pub operation_headroom: usize,
    pub max_operations: usize,
    pub cpu_headroom: usize,
    pub cpu_tasks: usize,
    pub pool_used_bytes: usize,
    pub pool_limit_bytes: usize,
    pub workspace_headroom_bytes: usize,
    pub workspace_limit_bytes: usize,
    pub hydration: s3v_query::snapshot::ColdHydrationPressure,
    pub queue_delay: Duration,
}

#[derive(Clone, Debug)]
pub(crate) struct WaveAdmission {
    configured_max: usize,
    previous_width: usize,
    aimd_cap: usize,
    in_aimd_backoff: bool,
    healthy_streak: u8,
    filtered: bool,
    enforces_per_shard_ops: bool,
}

impl WaveAdmission {
    /// Creates a wave admission controller starting uncontended at `configured_max`.
    pub(crate) fn new(configured_max: usize, filtered: bool, enforces_per_shard_ops: bool) -> Self {
        let configured_max = configured_max.clamp(1, MAX_SHARD_WAVE_WIDTH);
        Self {
            configured_max,
            previous_width: configured_max,
            aimd_cap: configured_max,
            in_aimd_backoff: false,
            healthy_streak: 0,
            filtered,
            enforces_per_shard_ops,
        }
    }

    /// Records queue, memory, or hydration congestion observed outside a dispatch call
    /// (for example, when bounded wave overlap is rejected) without advancing recovery streaks
    /// or mutating `previous_width`.
    pub(crate) fn observe_congestion(&mut self, pressure: WavePressure) {
        let permit_and_mem_target = self.pressure_target(self.configured_max.max(1), pressure);
        let _ = self.apply_congestion_backoff(pressure, permit_and_mem_target);
    }

    fn apply_congestion_backoff(
        &mut self,
        pressure: WavePressure,
        permit_and_mem_target: usize,
    ) -> bool {
        let queue_congested = pressure.queue_delay > QUEUE_DELAY_DEADBAND;
        let resource_congested = is_memory_pressured(pressure) || is_hydration_pressured(pressure);
        if queue_congested || resource_congested {
            self.in_aimd_backoff = true;
            self.healthy_streak = 0;
            if queue_congested {
                let halved = (self.aimd_cap / 2).max(1);
                let delay_us = pressure.queue_delay.as_micros().max(1);
                let deadband_us = QUEUE_DELAY_DEADBAND.as_micros();
                let scaled = (((self.configured_max as u128).saturating_mul(deadband_us))
                    / delay_us)
                    .max(1) as usize;
                self.aimd_cap = halved.min(scaled).max(1);
            }
            if resource_congested {
                self.aimd_cap = self.aimd_cap.min(permit_and_mem_target).max(1);
            }
            return true;
        }
        false
    }

    /// Computes the next shard probe wave width in `1..=remaining.min(configured_max)`,
    /// or `0` when `remaining == 0`.
    pub(crate) fn admitted_width(&mut self, remaining: usize, pressure: WavePressure) -> usize {
        if remaining == 0 {
            return 0;
        }
        let max_width = remaining.min(self.configured_max).max(1);
        let permit_and_mem_target = self.pressure_target(max_width, pressure);

        if self.apply_congestion_backoff(pressure, permit_and_mem_target) {
            // Backoff already applied above.
        } else if self.in_aimd_backoff {
            let queue_recovered = pressure.queue_delay <= QUEUE_DELAY_HYSTERESIS_CLEAR;
            let resource_recovered =
                is_memory_recovered(pressure) && is_hydration_recovered(pressure);
            if queue_recovered && resource_recovered {
                self.healthy_streak = self.healthy_streak.saturating_add(1);
                if self.healthy_streak >= HYSTERESIS_RECOVERY_STREAK {
                    let step = (self.configured_max / 8).max(1);
                    self.aimd_cap = self.aimd_cap.saturating_add(step).min(self.configured_max);
                    if self.aimd_cap >= self.configured_max {
                        self.in_aimd_backoff = false;
                        self.healthy_streak = 0;
                    }
                }
            } else {
                // Hold steady inside the hysteresis band to prevent oscillation.
                self.healthy_streak = 0;
            }
        } else {
            self.aimd_cap = self.configured_max;
        }

        let target = permit_and_mem_target.min(self.aimd_cap).clamp(1, max_width);
        let chosen = if target <= self.previous_width || self.in_aimd_backoff {
            // Drop immediately under pressure, hold inside AIMD recovery, or keep full width while uncontended.
            target
        } else {
            // Ramp back up conservatively after instantaneous permit contention.
            self.previous_width.saturating_mul(2).min(target)
        };

        self.previous_width = chosen;
        chosen
    }

    fn pressure_target(&self, max_width: usize, pressure: WavePressure) -> usize {
        let cpu_ceiling = if self.filtered {
            let headroom_cap = if pressure.cpu_tasks > 0 {
                pressure.cpu_headroom.min(pressure.cpu_tasks)
            } else {
                pressure.cpu_headroom
            };
            // Preserve a bounded CPU floor on unpressured shared-snapshot reads while keeping
            // strict per-shard op mode and memory/hydration-pressured paths clamped to headroom.
            let floor = if !self.enforces_per_shard_ops
                && !is_memory_pressured(pressure)
                && !is_hydration_pressured(pressure)
            {
                (self.configured_max / 4).max(1)
            } else {
                1
            };
            headroom_cap.max(floor)
        } else if pressure.cpu_tasks > 0 {
            let free = pressure.cpu_headroom.min(pressure.cpu_tasks);
            let scaled = self.configured_max.saturating_mul(free) / pressure.cpu_tasks;
            let floor = (self.configured_max / 4).max(1);
            scaled.max(floor)
        } else {
            max_width
        };

        let mut target = max_width.min(cpu_ceiling);
        if self.enforces_per_shard_ops {
            let op_ceiling = if pressure.max_operations > 0 {
                pressure.operation_headroom.min(pressure.max_operations)
            } else {
                pressure.operation_headroom
            }
            .max(1);
            target = target.min(op_ceiling);
        }

        temper_by_resource_pressure(target, pressure, self.filtered).clamp(1, max_width)
    }
}

#[inline]
fn is_headroom_below_pct(headroom: usize, limit: usize, pct: usize) -> bool {
    limit > 0
        && (headroom.min(limit) as u128).saturating_mul(100)
            < (limit as u128).saturating_mul(pct as u128)
}

#[inline]
fn is_used_at_least_pct(used: usize, limit: usize, pct: usize) -> bool {
    limit > 0 && (used as u128).saturating_mul(100) >= (limit as u128).saturating_mul(pct as u128)
}

#[inline]
fn is_used_above_pct(used: usize, limit: usize, pct: usize) -> bool {
    limit > 0 && (used as u128).saturating_mul(100) > (limit as u128).saturating_mul(pct as u128)
}

#[inline]
fn temper_headroom_cap(
    capped: usize,
    target: usize,
    half_cap: usize,
    headroom: usize,
    limit: usize,
    factor_num: u128,
) -> usize {
    let limit_u = limit as u128;
    let headroom_u = headroom.min(limit) as u128;
    let scaled = ((target as u128)
        .saturating_mul(headroom_u)
        .saturating_mul(factor_num)
        / limit_u) as usize;
    capped.min(scaled.max(1).min(half_cap))
}

#[inline]
fn is_hydration_exhausted(h: s3v_query::snapshot::ColdHydrationPressure) -> bool {
    h.active_waiters > 0
        || (h.leader_limit > 0 && h.leader_headroom == 0)
        || (h.metadata_limit > 0 && h.metadata_headroom == 0)
        || (h.non_metadata_bytes_limit > 0
            && h.non_metadata_bytes_used >= h.non_metadata_bytes_limit)
        || (h.total_bytes_limit > 0 && h.total_bytes_used >= h.total_bytes_limit)
}

/// Applies memory and cold-hydration pressure caps to a target wave width.
///
/// Metadata-reserve exhaustion is intentionally treated conservatively (clamping to width 1)
/// so isolated cold-hydration qualification measures the full saturation signal before deciding
/// whether metadata-only contention needs softer tempering for warm workloads.
fn temper_by_resource_pressure(target: usize, pressure: WavePressure, filtered: bool) -> usize {
    let h = pressure.hydration;
    if is_hydration_exhausted(h) {
        return 1;
    }

    let mut capped = target.max(1);
    let half_cap = (target / 2).max(1);
    let factor_num = if filtered { 1u128 } else { 2u128 };

    if pressure.workspace_limit_bytes > 0
        && is_headroom_below_pct(
            pressure.workspace_headroom_bytes,
            pressure.workspace_limit_bytes,
            25,
        )
    {
        capped = temper_headroom_cap(
            capped,
            target,
            half_cap,
            pressure.workspace_headroom_bytes,
            pressure.workspace_limit_bytes,
            factor_num,
        );
    }

    if pressure.pool_limit_bytes > 0 {
        let limit = pressure.pool_limit_bytes as u128;
        let used = pressure.pool_used_bytes as u128;
        if used.saturating_mul(8) >= limit.saturating_mul(7) {
            let pool_headroom = pressure
                .pool_limit_bytes
                .saturating_sub(pressure.pool_used_bytes);
            let pool_factor_num = if filtered { 2u128 } else { 4u128 };
            capped = temper_headroom_cap(
                capped,
                target,
                half_cap,
                pool_headroom,
                pressure.pool_limit_bytes,
                pool_factor_num,
            );
        }
    }

    if is_headroom_below_pct(h.leader_headroom, h.leader_limit, 25) {
        capped = temper_headroom_cap(
            capped,
            target,
            half_cap,
            h.leader_headroom,
            h.leader_limit,
            factor_num,
        );
    }
    if is_headroom_below_pct(h.metadata_headroom, h.metadata_limit, 25) {
        capped = temper_headroom_cap(
            capped,
            target,
            half_cap,
            h.metadata_headroom,
            h.metadata_limit,
            factor_num,
        );
    }
    if is_used_at_least_pct(h.non_metadata_bytes_used, h.non_metadata_bytes_limit, 75) {
        capped = temper_headroom_cap(
            capped,
            target,
            half_cap,
            h.non_metadata_bytes_limit
                .saturating_sub(h.non_metadata_bytes_used),
            h.non_metadata_bytes_limit,
            factor_num,
        );
    }
    if is_used_at_least_pct(h.total_bytes_used, h.total_bytes_limit, 75) {
        capped = temper_headroom_cap(
            capped,
            target,
            half_cap,
            h.total_bytes_limit.saturating_sub(h.total_bytes_used),
            h.total_bytes_limit,
            factor_num,
        );
    }

    capped
}

pub(crate) fn is_hydration_pressured(pressure: WavePressure) -> bool {
    let h = pressure.hydration;
    h.active_waiters > 0
        || is_headroom_below_pct(h.leader_headroom, h.leader_limit, 25)
        || is_headroom_below_pct(h.metadata_headroom, h.metadata_limit, 25)
        || is_used_at_least_pct(h.non_metadata_bytes_used, h.non_metadata_bytes_limit, 75)
        || is_used_at_least_pct(h.total_bytes_used, h.total_bytes_limit, 75)
}

fn is_hydration_recovered(pressure: WavePressure) -> bool {
    let h = pressure.hydration;
    // Require zero waiters, >=30% permit headroom, and <=70% encoded-byte usage to clear backoff.
    h.active_waiters == 0
        && !is_headroom_below_pct(h.leader_headroom, h.leader_limit, 30)
        && !is_headroom_below_pct(h.metadata_headroom, h.metadata_limit, 30)
        && !is_used_above_pct(h.non_metadata_bytes_used, h.non_metadata_bytes_limit, 70)
        && !is_used_above_pct(h.total_bytes_used, h.total_bytes_limit, 70)
}

fn is_memory_pressured(pressure: WavePressure) -> bool {
    let ws_pressured = pressure.workspace_limit_bytes > 0 && {
        let limit = pressure.workspace_limit_bytes as u128;
        let headroom = pressure
            .workspace_headroom_bytes
            .min(pressure.workspace_limit_bytes) as u128;
        headroom.saturating_mul(4) < limit
    };
    let pool_pressured = pressure.pool_limit_bytes > 0 && {
        let limit = pressure.pool_limit_bytes as u128;
        let used = pressure.pool_used_bytes as u128;
        used.saturating_mul(8) >= limit.saturating_mul(7)
    };
    ws_pressured || pool_pressured
}

fn is_memory_recovered(pressure: WavePressure) -> bool {
    let ws_ok = pressure.workspace_limit_bytes == 0 || {
        let limit = pressure.workspace_limit_bytes as u128;
        let headroom = pressure
            .workspace_headroom_bytes
            .min(pressure.workspace_limit_bytes) as u128;
        // 30% headroom required to recover after <25% trigger.
        headroom.saturating_mul(10) >= limit.saturating_mul(3)
    };
    let pool_ok = pressure.pool_limit_bytes == 0 || {
        let limit = pressure.pool_limit_bytes as u128;
        let used = pressure.pool_used_bytes as u128;
        // <= 82% pool usage required to recover after >=87.5% trigger.
        used.saturating_mul(100) <= limit.saturating_mul(82)
    };
    ws_ok && pool_ok
}

const HEDGE_EWMA_US_BITS: u32 = 28;
const HEDGE_EWMA_US_MAX: u64 = (1_u64 << HEDGE_EWMA_US_BITS) - 1;
const HEDGE_TS_MASK_U36: u64 = (1_u64 << (64 - HEDGE_EWMA_US_BITS)) - 1;
const HEDGE_TS_HALF_RANGE_U36: u64 = 1_u64 << (63 - HEDGE_EWMA_US_BITS);

/// Configuration for opt-in delayed duplicate (hedging) on immutable, snapshot-pinned reads.
///
/// Hedging is disabled by default (`enabled = false`) and must only be applied to
/// `ReadConsistency::Eventual` snapshot-pinned reads, never to `Strong` reads or mutable
/// absence probes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StragglerHedgeConfig {
    pub enabled: bool,
    pub min_hedge_delay: Duration,
    pub max_hedge_delay: Duration,
    pub ewma_multiplier_bps: u32,
    pub ewma_half_life_ms: u64,
    pub max_hedges_per_request: usize,
    pub max_global_inflight_hedges: usize,
    pub max_queue_delay: Duration,
    pub min_headroom_pct: usize,
}

impl Default for StragglerHedgeConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            min_hedge_delay: Duration::from_millis(5),
            max_hedge_delay: Duration::from_millis(250),
            ewma_multiplier_bps: 20_000,
            ewma_half_life_ms: 2_000,
            max_hedges_per_request: 2,
            max_global_inflight_hedges: 8,
            max_queue_delay: QUEUE_DELAY_DEADBAND,
            min_headroom_pct: 50,
        }
    }
}

pub(crate) enum HedgeAttemptOutcome<'a> {
    Acquired(HedgeSlotGuard<'a>),
    SuppressedPressure,
    BudgetExhausted,
    Disabled,
}

pub(crate) struct HedgeSlotGuard<'a> {
    inflight: &'a AtomicUsize,
    #[cfg(test)]
    release_notify: &'a tokio::sync::Notify,
}

impl Drop for HedgeSlotGuard<'_> {
    fn drop(&mut self) {
        self.inflight.fetch_sub(1, Ordering::AcqRel);
        #[cfg(test)]
        self.release_notify.notify_waiters();
    }
}

enum DecayResult {
    Updated { decayed: u64, next_ms: u64 },
    Stale,
}

/// Lock-free straggler hedge policy tracking recent shard service-time EWMA and bounding
/// global/per-request duplicate attempts under healthy reader pressure.
pub(crate) struct StragglerHedgePolicy {
    config: StragglerHedgeConfig,
    created_at: Instant,
    service_ewma: AtomicU64,
    global_inflight: AtomicUsize,
    #[cfg(test)]
    release_notify: tokio::sync::Notify,
    #[cfg(test)]
    allowed_test_shards: std::sync::Mutex<Option<Vec<String>>>,
}

impl Default for StragglerHedgePolicy {
    fn default() -> Self {
        Self::new(StragglerHedgeConfig::default())
    }
}

impl StragglerHedgePolicy {
    pub(crate) fn new(mut config: StragglerHedgeConfig) -> Self {
        config.max_hedge_delay = config.max_hedge_delay.max(config.min_hedge_delay);
        Self {
            config,
            created_at: Instant::now(),
            service_ewma: AtomicU64::new(0),
            global_inflight: AtomicUsize::new(0),
            #[cfg(test)]
            release_notify: tokio::sync::Notify::new(),
            #[cfg(test)]
            allowed_test_shards: std::sync::Mutex::new(None),
        }
    }

    #[cfg(test)]
    pub(crate) fn with_test_allowed_shard(self, shard_index: impl Into<String>) -> Self {
        *self.allowed_test_shards.lock().unwrap() = Some(vec![shard_index.into()]);
        self
    }

    #[cfg(test)]
    pub(crate) fn set_test_allowed_shards(&self, shards: Option<Vec<String>>) {
        *self.allowed_test_shards.lock().unwrap() = shards;
    }

    #[cfg(test)]
    pub(crate) fn allows_test_shard(&self, shard_index: &str) -> bool {
        self.allowed_test_shards
            .lock()
            .unwrap()
            .as_deref()
            .is_none_or(|allowed| allowed.iter().any(|s| s == shard_index))
    }

    #[cfg(test)]
    pub(crate) async fn wait_global_inflight_zero(&self) {
        loop {
            let notified = self.release_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.global_inflight.load(Ordering::Acquire) == 0 {
                return;
            }
            notified.await;
        }
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.config.enabled
    }

    pub(crate) fn can_hedge_read(
        consistency: crate::engine::ReadConsistency,
        snapshot_pinned: bool,
    ) -> bool {
        snapshot_pinned && matches!(consistency, crate::engine::ReadConsistency::Eventual { .. })
    }

    pub(crate) fn is_pressure_healthy(&self, pressure: WavePressure) -> bool {
        if pressure.queue_delay > self.config.max_queue_delay {
            return false;
        }
        let min_pct = self.config.min_headroom_pct.min(100);
        if pressure.max_operations > 0
            && pressure.operation_headroom.saturating_mul(100)
                < pressure.max_operations.saturating_mul(min_pct)
        {
            return false;
        }
        if pressure.cpu_tasks > 0
            && pressure.cpu_headroom.saturating_mul(100)
                < pressure.cpu_tasks.saturating_mul(min_pct)
        {
            return false;
        }
        if pressure.workspace_limit_bytes > 0
            && pressure.workspace_headroom_bytes.saturating_mul(100)
                < pressure.workspace_limit_bytes.saturating_mul(min_pct)
        {
            return false;
        }
        if pressure.pool_limit_bytes > 0 {
            let pool_headroom = pressure
                .pool_limit_bytes
                .saturating_sub(pressure.pool_used_bytes);
            if pool_headroom.saturating_mul(100) < pressure.pool_limit_bytes.saturating_mul(min_pct)
            {
                return false;
            }
        }
        let h = pressure.hydration;
        if is_hydration_exhausted(h)
            || is_headroom_below_pct(h.leader_headroom, h.leader_limit, min_pct)
            || is_headroom_below_pct(h.metadata_headroom, h.metadata_limit, min_pct)
            || is_headroom_below_pct(
                h.non_metadata_bytes_limit
                    .saturating_sub(h.non_metadata_bytes_used),
                h.non_metadata_bytes_limit,
                min_pct,
            )
            || is_headroom_below_pct(
                h.total_bytes_limit.saturating_sub(h.total_bytes_used),
                h.total_bytes_limit,
                min_pct,
            )
        {
            return false;
        }
        true
    }

    pub(crate) fn record_shard_service_time(&self, elapsed: Duration) {
        let now_ms = u64::try_from(self.created_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        let us = u64::try_from(elapsed.as_micros()).unwrap_or(HEDGE_EWMA_US_MAX);
        self.record_shard_service_time_at_ms(now_ms, us);
    }

    pub(crate) fn record_shard_service_time_at_ms(&self, now_ms: u64, sample_us: u64) {
        let sample = sample_us.min(HEDGE_EWMA_US_MAX);
        let wrapped_now = now_ms & HEDGE_TS_MASK_U36;
        let mut prev = self.service_ewma.load(Ordering::Relaxed);
        for _ in 0..8 {
            let prev_ewma = prev & HEDGE_EWMA_US_MAX;
            if sample == 0 && prev_ewma == 0 {
                return;
            }
            let prev_ms = (prev >> HEDGE_EWMA_US_BITS) & HEDGE_TS_MASK_U36;
            let (decayed, next_ms) = match Self::decay_ewma(
                prev_ewma,
                prev_ms,
                wrapped_now,
                self.config.ewma_half_life_ms,
            ) {
                DecayResult::Stale => return,
                DecayResult::Updated { decayed, next_ms } => (decayed, next_ms),
            };
            let next_ewma = if decayed == 0 {
                sample
            } else {
                ((decayed * 3 + sample) / 4).min(HEDGE_EWMA_US_MAX)
            };
            let next = if next_ewma == 0 {
                0
            } else {
                (next_ms << HEDGE_EWMA_US_BITS) | next_ewma
            };
            match self.service_ewma.compare_exchange_weak(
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

    pub(crate) fn current_hedge_delay(&self) -> Duration {
        let now_ms = u64::try_from(self.created_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.current_hedge_delay_at_ms(now_ms)
    }

    pub(crate) fn current_hedge_delay_at_ms(&self, now_ms: u64) -> Duration {
        let packed = self.service_ewma.load(Ordering::Relaxed);
        let prev_ewma = packed & HEDGE_EWMA_US_MAX;
        if prev_ewma == 0 {
            return self.config.min_hedge_delay;
        }
        let prev_ms = (packed >> HEDGE_EWMA_US_BITS) & HEDGE_TS_MASK_U36;
        let decayed = match Self::decay_ewma(
            prev_ewma,
            prev_ms,
            now_ms & HEDGE_TS_MASK_U36,
            self.config.ewma_half_life_ms,
        ) {
            DecayResult::Stale => prev_ewma,
            DecayResult::Updated { decayed, .. } => decayed,
        };
        if decayed == 0 {
            return self.config.min_hedge_delay;
        }
        let scaled_us =
            (decayed.saturating_mul(u64::from(self.config.ewma_multiplier_bps))) / 10_000;
        Duration::from_micros(scaled_us)
            .clamp(self.config.min_hedge_delay, self.config.max_hedge_delay)
    }

    pub(crate) fn max_hedges_per_request(&self) -> usize {
        self.config.max_hedges_per_request
    }

    pub(crate) fn try_acquire_hedge(
        &self,
        request_remaining: &AtomicUsize,
        pressure: WavePressure,
    ) -> HedgeAttemptOutcome<'_> {
        if !self.config.enabled {
            return HedgeAttemptOutcome::Disabled;
        }
        if !self.is_pressure_healthy(pressure) {
            return HedgeAttemptOutcome::SuppressedPressure;
        }
        if self.config.max_hedges_per_request == 0 || self.config.max_global_inflight_hedges == 0 {
            return HedgeAttemptOutcome::BudgetExhausted;
        }
        let mut req_cur = request_remaining.load(Ordering::Acquire);
        loop {
            if req_cur == 0 {
                return HedgeAttemptOutcome::BudgetExhausted;
            }
            match request_remaining.compare_exchange_weak(
                req_cur,
                req_cur - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => req_cur = actual,
            }
        }
        let mut global_cur = self.global_inflight.load(Ordering::Acquire);
        loop {
            if global_cur >= self.config.max_global_inflight_hedges {
                request_remaining.fetch_add(1, Ordering::AcqRel);
                return HedgeAttemptOutcome::BudgetExhausted;
            }
            match self.global_inflight.compare_exchange_weak(
                global_cur,
                global_cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return HedgeAttemptOutcome::Acquired(HedgeSlotGuard {
                        inflight: &self.global_inflight,
                        #[cfg(test)]
                        release_notify: &self.release_notify,
                    });
                }
                Err(actual) => global_cur = actual,
            }
        }
    }

    fn decay_ewma(
        prev_ewma: u64,
        prev_ms: u64,
        wrapped_now: u64,
        half_life_ms: u64,
    ) -> DecayResult {
        if prev_ewma == 0 {
            return DecayResult::Updated {
                decayed: 0,
                next_ms: wrapped_now,
            };
        }
        let elapsed_ms = wrapped_now.wrapping_sub(prev_ms) & HEDGE_TS_MASK_U36;
        if elapsed_ms > HEDGE_TS_HALF_RANGE_U36 {
            return DecayResult::Stale;
        }
        if half_life_ms == 0 || elapsed_ms < half_life_ms {
            return DecayResult::Updated {
                decayed: prev_ewma,
                next_ms: wrapped_now,
            };
        }
        let shifts = elapsed_ms / half_life_ms;
        let decayed = if shifts >= u64::from(HEDGE_EWMA_US_BITS) {
            0
        } else {
            prev_ewma >> shifts
        };
        DecayResult::Updated {
            decayed,
            next_ms: wrapped_now,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        engine::{Engine, EngineLimits},
        metadata::memory::MemoryMetadata,
        storage::ObjectStoreBlob,
    };
    use object_store::memory::InMemory;
    use std::sync::Arc;

    fn uncontended_pressure(max_ops: usize, cpu_tasks: usize) -> WavePressure {
        WavePressure {
            operation_headroom: max_ops,
            max_operations: max_ops,
            cpu_headroom: cpu_tasks,
            cpu_tasks,
            pool_used_bytes: 0,
            pool_limit_bytes: 512 * 1024 * 1024,
            workspace_headroom_bytes: 512 * 1024 * 1024,
            workspace_limit_bytes: 512 * 1024 * 1024,
            hydration: s3v_query::snapshot::ColdHydrationPressure::default(),
            queue_delay: Duration::ZERO,
        }
    }

    #[test]
    fn remaining_zero_returns_zero() {
        let mut policy = WaveAdmission::new(16, false, true);
        assert_eq!(policy.admitted_width(0, uncontended_pressure(16, 16)), 0);

        let mut filtered_policy = WaveAdmission::new(16, true, false);
        assert_eq!(
            filtered_policy.admitted_width(0, uncontended_pressure(1, 16)),
            0
        );
    }

    #[test]
    fn uncontended_fast_path_uses_full_configured_width_on_first_wave() {
        for filtered in [false, true] {
            for enforces_ops in [false, true] {
                let mut policy = WaveAdmission::new(16, filtered, enforces_ops);
                let pressure = uncontended_pressure(16, 16);
                assert_eq!(
                    policy.admitted_width(32, pressure),
                    16,
                    "filtered={filtered} enforces_ops={enforces_ops}"
                );
                assert_eq!(
                    policy.admitted_width(7, pressure),
                    7,
                    "filtered={filtered} enforces_ops={enforces_ops}"
                );
            }
        }

        // Clamping bounds: 0 -> 1, > MAX_SHARD_WAVE_WIDTH -> MAX_SHARD_WAVE_WIDTH.
        let mut min_clamped = WaveAdmission::new(0, false, true);
        assert_eq!(
            min_clamped.admitted_width(10, uncontended_pressure(16, 16)),
            1
        );

        let mut max_clamped = WaveAdmission::new(256, false, true);
        assert_eq!(
            max_clamped.admitted_width(128, uncontended_pressure(128, 128)),
            MAX_SHARD_WAVE_WIDTH
        );
    }

    #[test]
    fn filtered_cpu_congestion_drops_immediately_with_forward_progress() {
        let mut policy = WaveAdmission::new(16, true, true);
        let mut pressure = uncontended_pressure(16, 16);

        // Saturate CPU permits down to 1 remaining permit.
        pressure.cpu_headroom = 1;
        assert_eq!(policy.admitted_width(32, pressure), 1);

        // Zero CPU headroom still guarantees forward progress of at least 1.
        pressure.cpu_headroom = 0;
        assert_eq!(policy.admitted_width(31, pressure), 1);
    }

    #[test]
    fn outer_op_permit_does_not_throttle_when_per_shard_ops_disabled() {
        let mut policy = WaveAdmission::new(16, false, false);
        let mut pressure = uncontended_pressure(1, 16);
        // Single outer operation permit is held by caller; CPU permits are free.
        pressure.operation_headroom = 0;

        assert_eq!(policy.admitted_width(16, pressure), 16);

        // When per-shard ops ARE enforced, 0 operation headroom drops to 1.
        let mut strict_policy = WaveAdmission::new(16, false, true);
        assert_eq!(strict_policy.admitted_width(16, pressure), 1);
    }

    #[test]
    fn tight_workspace_and_pool_pressure_shrink_proportionally_above_zero() {
        // Workspace pressure (< 25% headroom).
        let base = uncontended_pressure(16, 16);
        let mut prev = 16usize;
        for headroom in [
            base.workspace_limit_bytes / 4,  // uncontended boundary (25%)
            base.workspace_limit_bytes / 5,  // 20%
            base.workspace_limit_bytes / 8,  // 12.5%
            base.workspace_limit_bytes / 16, // 6.25%
            0,                               // exhausted
        ] {
            let mut p = WaveAdmission::new(16, false, true);
            let mut pressure = base;
            pressure.workspace_headroom_bytes = headroom;
            let width = p.admitted_width(32, pressure);
            assert!((1..=16).contains(&width));
            assert!(
                width <= prev,
                "expected monotonic shrink as workspace headroom drops: headroom={headroom}, width={width}, prev={prev}"
            );
            prev = width;
        }
        assert_eq!(prev, 1);

        // Pool pressure (>= 7/8 used).
        let mut prev_pool = 16usize;
        for used in [
            (base.pool_limit_bytes * 7) / 8 - 1, // below threshold
            (base.pool_limit_bytes * 7) / 8,     // 87.5% used
            (base.pool_limit_bytes * 15) / 16,   // 93.75% used
            base.pool_limit_bytes,               // 100% used
        ] {
            let mut p = WaveAdmission::new(16, false, true);
            let mut pressure = base;
            pressure.pool_used_bytes = used;
            let width = p.admitted_width(32, pressure);
            assert!((1..=16).contains(&width));
            assert!(
                width <= prev_pool,
                "expected monotonic shrink as pool usage rises: used={used}, width={width}, prev={prev_pool}"
            );
            prev_pool = width;
        }
        assert_eq!(prev_pool, 1);

        // Filtered queries remain >= 1 even when both workspace and pool are exhausted.
        let mut exhausted = base;
        exhausted.workspace_headroom_bytes = 0;
        exhausted.pool_used_bytes = exhausted.pool_limit_bytes;
        let mut filtered_policy = WaveAdmission::new(16, true, true);
        assert_eq!(filtered_policy.admitted_width(32, exhausted), 1);

        // Uncached readers report pool_limit_bytes == 0 and must not be throttled.
        let mut uncached = base;
        uncached.pool_used_bytes = 0;
        uncached.pool_limit_bytes = 0;
        let mut uncached_policy = WaveAdmission::new(16, true, true);
        assert_eq!(uncached_policy.admitted_width(32, uncached), 16);
    }

    #[test]
    fn gradual_recovery_when_permits_replenish() {
        let mut policy = WaveAdmission::new(16, true, true);
        let mut pressure = uncontended_pressure(16, 16);

        // Drop sharply under CPU contention.
        pressure.cpu_headroom = 1;
        assert_eq!(policy.admitted_width(64, pressure), 1);

        // Replenish permits fully: width ramps conservatively across waves.
        pressure.cpu_headroom = 16;
        let w2 = policy.admitted_width(63, pressure);
        let w3 = policy.admitted_width(61, pressure);
        let w4 = policy.admitted_width(57, pressure);
        let w5 = policy.admitted_width(49, pressure);
        assert_eq!([w2, w3, w4, w5], [2, 4, 8, 16]);

        // Subsequent wave with fewer remaining shards clamps to remaining.
        assert_eq!(policy.admitted_width(5, pressure), 5);
    }

    #[test]
    fn engine_wave_pressure_reflects_permits_and_uncached_pool() {
        let limits = EngineLimits {
            operations: 4,
            cpu_tasks: 6,
            background_operations: 1,
        };
        let engine = Engine::with_limits(
            Arc::new(MemoryMetadata::default()),
            Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new()))),
            limits,
        )
        .expect("engine limits are valid");

        let initial = engine.wave_pressure();
        assert_eq!(initial.max_operations, 4);
        assert_eq!(initial.operation_headroom, 4);
        assert_eq!(initial.cpu_tasks, 6);
        assert_eq!(initial.cpu_headroom, 6);
        assert_eq!(initial.pool_used_bytes, 0);
        assert_eq!(initial.pool_limit_bytes, 0);
        assert!(initial.workspace_limit_bytes > 0);
        assert_eq!(
            initial.workspace_headroom_bytes,
            initial.workspace_limit_bytes
        );

        let _op_permit = engine.admit_operation().expect("admit operation");
        let after_op = engine.wave_pressure();
        assert_eq!(after_op.operation_headroom, 3);
        assert_eq!(after_op.max_operations, 4);
    }

    #[test]
    fn unfiltered_io_bound_waves_preserve_configured_width_above_cpu_tasks_and_scale_under_contention()
     {
        let pressure = uncontended_pressure(64, 16);
        let mut policy = WaveAdmission::new(64, false, false);
        assert_eq!(policy.admitted_width(96, pressure), 64);
        assert_eq!(policy.admitted_width(32, pressure), 32);

        // Proportional scaling under CPU contention with floor = configured_max / 4 (= 16).
        let mut half_cpu = WaveAdmission::new(64, false, false);
        let mut p_half = pressure;
        p_half.cpu_headroom = 8;
        assert_eq!(half_cpu.admitted_width(96, p_half), 32);

        let mut quarter_cpu = WaveAdmission::new(64, false, false);
        let mut p_quarter = pressure;
        p_quarter.cpu_headroom = 4;
        assert_eq!(quarter_cpu.admitted_width(96, p_quarter), 16);

        let mut zero_cpu = WaveAdmission::new(64, false, false);
        let mut p_zero = pressure;
        p_zero.cpu_headroom = 0;
        assert_eq!(zero_cpu.admitted_width(96, p_zero), 16);

        // Memory pressure still tempers unfiltered waves down to 1 under exhaustion.
        let mut mem_ws = WaveAdmission::new(64, false, false);
        let mut p_ws_exhausted = pressure;
        p_ws_exhausted.workspace_headroom_bytes = 0;
        assert_eq!(mem_ws.admitted_width(96, p_ws_exhausted), 1);

        let mut mem_pool = WaveAdmission::new(64, false, false);
        let mut p_pool_full = pressure;
        p_pool_full.pool_used_bytes = p_pool_full.pool_limit_bytes;
        assert_eq!(mem_pool.admitted_width(96, p_pool_full), 1);
    }

    #[test]
    fn queue_delay_deadband_does_not_throttle_warm_uncontended_waves() {
        for filtered in [false, true] {
            for delay in [
                Duration::ZERO,
                Duration::from_micros(500),
                Duration::from_millis(1),
                QUEUE_DELAY_DEADBAND,
            ] {
                let mut policy = WaveAdmission::new(64, filtered, false);
                let mut pressure = uncontended_pressure(64, 64);
                pressure.queue_delay = delay;
                assert_eq!(
                    policy.admitted_width(96, pressure),
                    64,
                    "deadband delay {delay:?} should never throttle (filtered={filtered})"
                );
                assert_eq!(policy.admitted_width(32, pressure), 32);
            }
        }
    }

    #[test]
    fn queue_delay_aimd_backoff_hysteresis_and_gradual_recovery() {
        let mut policy = WaveAdmission::new(64, false, false);
        let mut pressure = uncontended_pressure(64, 64);

        // Sustained delay above deadband triggers multiplicative AIMD decrease.
        pressure.queue_delay = Duration::from_millis(6);
        let w1 = policy.admitted_width(512, pressure);
        assert!(w1 <= 32, "expected multiplicative backoff, got {w1}");
        let w2 = policy.admitted_width(512, pressure);
        assert!(
            w2 <= (w1 / 2).max(1),
            "continued congestion must keep backing off: w1={w1}, w2={w2}"
        );

        // Severe saturation drives wave width down to 1.
        pressure.queue_delay = Duration::from_millis(200);
        let mut min_w = w2;
        for _ in 0..4 {
            min_w = policy.admitted_width(512, pressure);
        }
        assert_eq!(min_w, 1);

        // Inside hysteresis band (1ms < queue_delay <= 2ms): hold steady without oscillating.
        pressure.queue_delay = Duration::from_millis(2);
        let held_1 = policy.admitted_width(512, pressure);
        let held_2 = policy.admitted_width(512, pressure);
        assert_eq!([held_1, held_2], [1, 1]);

        // Drops below recovery threshold (<= 1ms): requires streak before additive recovery begins.
        pressure.queue_delay = Duration::from_micros(500);
        let streak_1 = policy.admitted_width(512, pressure);
        assert_eq!(streak_1, 1, "first healthy wave stays in hysteresis hold");
        let rec_1 = policy.admitted_width(512, pressure);
        let rec_2 = policy.admitted_width(512, pressure);
        assert_eq!(rec_1, 9, "expected +8 additive recovery from 1 -> 9");
        assert_eq!(rec_2, 17, "expected +8 additive recovery from 9 -> 17");

        // Re-entering hysteresis band pauses additive recovery cleanly.
        pressure.queue_delay = Duration::from_millis(2);
        assert_eq!(policy.admitted_width(512, pressure), 17);

        // Clear back below threshold and verify full recovery to configured_max=64.
        pressure.queue_delay = Duration::ZERO;
        assert_eq!(policy.admitted_width(512, pressure), 17); // streak 1
        let mut last = 17;
        for _ in 0..10 {
            let next = policy.admitted_width(512, pressure);
            assert!(next >= last && next <= 64);
            last = next;
        }
        assert_eq!(last, 64);
    }

    #[test]
    fn memory_pressure_recovery_uses_hysteresis_before_ramping_up() {
        let mut policy = WaveAdmission::new(32, false, false);
        let mut pressure = uncontended_pressure(32, 32);

        // Trigger workspace pressure (< 25% headroom).
        pressure.workspace_headroom_bytes = pressure.workspace_limit_bytes / 10;
        let backed_off = policy.admitted_width(128, pressure);
        assert!(
            backed_off < 32,
            "expected shrink under workspace pressure, got {backed_off}"
        );

        // 26% headroom is above trigger (25%) but below recovery threshold (30%): must hold.
        pressure.workspace_headroom_bytes = (pressure.workspace_limit_bytes * 26) / 100;
        assert_eq!(policy.admitted_width(128, pressure), backed_off);
        assert_eq!(policy.admitted_width(128, pressure), backed_off);

        // 35% headroom clears hysteresis after 2 healthy observations and steps up additively.
        pressure.workspace_headroom_bytes = (pressure.workspace_limit_bytes * 35) / 100;
        assert_eq!(policy.admitted_width(128, pressure), backed_off);
        let recovered = policy.admitted_width(128, pressure);
        assert_eq!(recovered, (backed_off + 4).min(32));
    }

    #[test]
    fn queue_delay_ewma_smooths_outliers_decays_idle_and_tracks_engine_wait() {
        use s3v_query::snapshot::QueueDelayEwma;

        let ewma = QueueDelayEwma::new();
        assert_eq!(ewma.current(), Duration::ZERO);

        // Single 10ms outlier from zero stays inside 2ms deadband (10ms / 8 = 1.25ms).
        ewma.record_wait_at_ms(10, 10_000);
        assert_eq!(ewma.current_at_ms(10), Duration::from_micros(1_250));
        assert!(ewma.current_at_ms(10) <= QUEUE_DELAY_DEADBAND);

        // Sustained 10ms waits lift EWMA above deadband.
        ewma.record_wait_at_ms(20, 10_000);
        let sustained = ewma.current_at_ms(20);
        assert!(
            sustained > QUEUE_DELAY_DEADBAND,
            "expected sustained > 2ms, got {sustained:?}"
        );

        // Idle time decay halves EWMA every 250ms and reaches zero when deeply idle.
        let after_one_half_life = ewma.current_at_ms(270);
        assert!(after_one_half_life < sustained);
        assert_eq!(ewma.current_at_ms(10_000), Duration::ZERO);

        // Long uptimes spanning both the 32-bit (49.7 day) and 40-bit rollover boundaries keep decaying.
        let ewma_49d = QueueDelayEwma::new();
        let u32_boundary = u64::from(u32::MAX);
        ewma_49d.record_wait_at_ms(u32_boundary - 10, 40_000);
        let pre_49d = ewma_49d.current_at_ms(u32_boundary - 10);
        assert_eq!(pre_49d, Duration::from_micros(5_000));
        assert!(pre_49d > QUEUE_DELAY_DEADBAND);
        assert_eq!(ewma_49d.current_at_ms(u32_boundary + 240), pre_49d / 2);
        assert_eq!(
            ewma_49d.current_at_ms(u32_boundary + 10_000),
            Duration::ZERO
        );

        let ewma_roll = QueueDelayEwma::new();
        let u40_rollover = (1_u64 << 40) - 10;
        ewma_roll.record_wait_at_ms(u40_rollover, 40_000);
        let pre_wrap = ewma_roll.current_at_ms(u40_rollover);
        assert_eq!(pre_wrap, Duration::from_micros(5_000));
        assert!(pre_wrap > QUEUE_DELAY_DEADBAND);
        // Stale older timestamp does not rewind or spuriously decay current EWMA.
        assert_eq!(ewma_roll.current_at_ms(u40_rollover - 5), pre_wrap);
        assert_eq!(ewma_roll.current_at_ms((1_u64 << 40) + 240), pre_wrap / 2);
        assert_eq!(
            ewma_roll.current_at_ms((1_u64 << 40) + 10_000),
            Duration::ZERO
        );

        // Engine exposes queue_delay through wave_pressure() and resets via zero-wait admits.
        let engine = Engine::with_limits(
            Arc::new(MemoryMetadata::default()),
            Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new()))),
            EngineLimits {
                operations: 4,
                cpu_tasks: 4,
                background_operations: 1,
            },
        )
        .expect("engine limits");
        assert_eq!(engine.wave_pressure().queue_delay, Duration::ZERO);
        for _ in 0..8 {
            engine.record_permit_wait(Duration::from_millis(8));
        }
        assert!(engine.wave_pressure().queue_delay > QUEUE_DELAY_DEADBAND);

        for _ in 0..64 {
            let _permit = engine.admit_operation().expect("admit");
        }
        assert!(engine.wave_pressure().queue_delay <= QUEUE_DELAY_DEADBAND);
    }

    #[test]
    fn straggler_hedge_policy_ewma_pressure_consistency_and_budget_gates() {
        use crate::engine::ReadConsistency;

        let default_policy = StragglerHedgePolicy::default();
        assert!(!default_policy.is_enabled());
        assert!(!StragglerHedgePolicy::can_hedge_read(
            ReadConsistency::Strong,
            true
        ));
        assert!(!StragglerHedgePolicy::can_hedge_read(
            ReadConsistency::Eventual {
                max_staleness_ms: 1_000,
            },
            false
        ));
        assert!(StragglerHedgePolicy::can_hedge_read(
            ReadConsistency::Eventual {
                max_staleness_ms: 1_000,
            },
            true
        ));

        let policy = StragglerHedgePolicy::new(StragglerHedgeConfig {
            enabled: true,
            min_hedge_delay: Duration::from_millis(5),
            max_hedge_delay: Duration::from_millis(100),
            ewma_multiplier_bps: 20_000,
            ewma_half_life_ms: 500,
            max_hedges_per_request: 2,
            max_global_inflight_hedges: 1,
            max_queue_delay: Duration::from_millis(2),
            min_headroom_pct: 50,
        });

        // EWMA updates and scales hedge delay within [min, max], decaying across rollover.
        policy.record_shard_service_time_at_ms(10, 15_000);
        assert_eq!(
            policy.current_hedge_delay_at_ms(10),
            Duration::from_millis(30)
        );
        let roll = (1_u64 << 36) - 10;
        policy.record_shard_service_time_at_ms(roll, 40_000);
        assert!(
            policy.current_hedge_delay_at_ms((1_u64 << 36) + 2_000) < Duration::from_millis(20)
        );

        // Stale out-of-order samples must NOT modify the packed EWMA or timestamp,
        // both immediately before and immediately after the 36-bit wrap boundary.
        let stale_policy = StragglerHedgePolicy::new(StragglerHedgeConfig {
            enabled: true,
            min_hedge_delay: Duration::from_millis(1),
            max_hedge_delay: Duration::from_millis(500),
            ewma_multiplier_bps: 10_000,
            ewma_half_life_ms: 1_000,
            max_hedges_per_request: 2,
            max_global_inflight_hedges: 4,
            max_queue_delay: Duration::from_millis(2),
            min_headroom_pct: 50,
        });
        let pre_wrap = (1_u64 << 36) - 10;
        stale_policy.record_shard_service_time_at_ms(pre_wrap, 1_000);
        let packed_before_pre = stale_policy.service_ewma.load(Ordering::Relaxed);
        stale_policy.record_shard_service_time_at_ms(pre_wrap - 5, 101_000);
        assert_eq!(
            stale_policy.service_ewma.load(Ordering::Relaxed),
            packed_before_pre,
            "stale sample before 36-bit wrap must leave packed EWMA unchanged"
        );
        assert_eq!(
            stale_policy.current_hedge_delay_at_ms(pre_wrap),
            Duration::from_millis(1)
        );

        // Advance across the 36-bit wrap boundary, then reject a stale sample from pre-wrap.
        let post_wrap = (1_u64 << 36) + 5;
        stale_policy.record_shard_service_time_at_ms(post_wrap, 1_000);
        let packed_after_wrap = stale_policy.service_ewma.load(Ordering::Relaxed);
        stale_policy.record_shard_service_time_at_ms(pre_wrap, 101_000);
        assert_eq!(
            stale_policy.service_ewma.load(Ordering::Relaxed),
            packed_after_wrap,
            "stale pre-wrap sample after 36-bit wrap must leave packed EWMA unchanged"
        );
        stale_policy.record_shard_service_time_at_ms(post_wrap - 2, 101_000);
        assert_eq!(
            stale_policy.service_ewma.load(Ordering::Relaxed),
            packed_after_wrap,
            "stale post-wrap sample must leave packed EWMA unchanged"
        );

        // Pressure gates: requires >= 50% headroom across ops/cpu/workspace/pool and low queue delay.
        let healthy = uncontended_pressure(16, 16);
        assert!(policy.is_pressure_healthy(healthy));

        let mut low_ops = healthy;
        low_ops.operation_headroom = 7; // 7/16 < 50%
        assert!(!policy.is_pressure_healthy(low_ops));

        let mut low_cpu = healthy;
        low_cpu.cpu_headroom = 7; // 7/16 < 50%
        assert!(!policy.is_pressure_healthy(low_cpu));

        let mut high_q = healthy;
        high_q.queue_delay = Duration::from_millis(3);
        assert!(!policy.is_pressure_healthy(high_q));

        let mut low_ws = healthy;
        low_ws.workspace_headroom_bytes = low_ws.workspace_limit_bytes / 3; // 33% < 50%
        assert!(!policy.is_pressure_healthy(low_ws));

        let mut high_pool = healthy;
        high_pool.pool_used_bytes = (high_pool.pool_limit_bytes * 51) / 100; // 49% headroom < 50%
        assert!(!policy.is_pressure_healthy(high_pool));

        // Budget gating and pressure suppression.
        let req_budget = AtomicUsize::new(policy.max_hedges_per_request());
        assert!(matches!(
            policy.try_acquire_hedge(&req_budget, low_ops),
            HedgeAttemptOutcome::SuppressedPressure
        ));
        assert_eq!(req_budget.load(Ordering::Acquire), 2);

        let guard = match policy.try_acquire_hedge(&req_budget, healthy) {
            HedgeAttemptOutcome::Acquired(g) => g,
            _ => panic!("expected hedge slot acquisition"),
        };
        // Global cap = 1 blocks concurrent 2nd hedge without consuming request budget.
        assert!(matches!(
            policy.try_acquire_hedge(&req_budget, healthy),
            HedgeAttemptOutcome::BudgetExhausted
        ));
        assert_eq!(req_budget.load(Ordering::Acquire), 1);
        drop(guard);

        // Second request hedge succeeds after global slot releases; 3rd exhausts per-request cap.
        let guard2 = match policy.try_acquire_hedge(&req_budget, healthy) {
            HedgeAttemptOutcome::Acquired(g) => g,
            _ => panic!("expected 2nd hedge slot acquisition"),
        };
        drop(guard2);
        assert!(matches!(
            policy.try_acquire_hedge(&req_budget, healthy),
            HedgeAttemptOutcome::BudgetExhausted
        ));
    }

    #[tokio::test]
    async fn engine_wave_pressure_warm_evictable_cache_preserves_fanout_and_hedging() {
        use crate::{
            engine::{Principal, VectorReadStage},
            model::{Document, FORMAT_VERSION, IndexId, IndexSchema, Metric, Mutation},
        };
        use std::collections::BTreeMap;

        const CACHE_BUDGET: usize = 128 * 1024;
        let hier_opts = s3v_index::HierarchicalTrainingOptions {
            target_posting_bytes: 32 * 1024,
            l0_clusters: 1,
            l1_per_l0: 1,
            samples_per_centroid: 16,
            colocated_max_bytes: None,
            seed: 7,
            ..Default::default()
        };
        let engine = Engine::with_limits(
            Arc::new(MemoryMetadata::default()),
            Arc::new(ObjectStoreBlob::new(Arc::new(InMemory::new()))),
            EngineLimits {
                operations: 16,
                cpu_tasks: 16,
                background_operations: 2,
            },
        )
        .expect("engine limits are valid")
        .with_vector_only_checkpoints(true)
        .with_checkpoint_cache_policy(CACHE_BUDGET, false)
        .with_hierarchical_ivf(hier_opts)
        .unwrap()
        .with_centroid_probes(4)
        .with_rabitq_compact_candidates(Some(24), true)
        .with_columnar_rerank(Some(s3v_format::VectorStoragePrecision::F16));

        let principal = Principal::local("t-warm-pressure".into()).unwrap();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 16,
            metric: Metric::Cosine,
        };
        let total_docs = s3v_index::MIN_RECORDS.max(256);
        let qvec = vec![1.0_f32; schema.dimension];
        let mut indexes = Vec::with_capacity(14);
        for idx_num in 0..14usize {
            let index = IndexId {
                tenant: "t-warm-pressure".into(),
                index: format!("warm-idx-{idx_num}"),
            };
            engine
                .create_index(&principal, &index, &schema)
                .await
                .unwrap();
            let writer = engine
                .claim_writer(&principal, &index, "writer-1")
                .await
                .unwrap();
            for start in (0..total_docs).step_by(64) {
                let mutations: Vec<Mutation> = (start..(start + 64).min(total_docs))
                    .map(|row| Mutation::Upsert {
                        document: Document {
                            key: format!("doc-{idx_num}-{row}"),
                            vector: vec![(row + 1) as f32; schema.dimension],
                            metadata: BTreeMap::new(),
                            text: None,
                        },
                    })
                    .collect();
                engine
                    .apply(
                        &principal,
                        &index,
                        &writer,
                        &format!("req-{start}"),
                        mutations,
                    )
                    .await
                    .unwrap();
            }
            engine
                .checkpoint(&principal, &index, &writer, 0)
                .await
                .unwrap();
            indexes.push(index);
        }
        'warm: for _ in 0..8usize {
            for index in &indexes {
                let _ = engine
                    .query_vector_documents(
                        &principal,
                        index,
                        &qvec,
                        3,
                        None,
                        &mut VectorReadStage::default(),
                    )
                    .await
                    .unwrap();
                if let Some(stats) = engine.snapshot_cache_stats()
                    && stats.total_bytes * 2 > stats.budget_bytes
                {
                    break 'warm;
                }
            }
        }

        let stats = engine
            .snapshot_cache_stats()
            .expect("checkpoint cache configured");
        assert_eq!(stats.budget_bytes, CACHE_BUDGET);
        assert!(
            stats.total_bytes * 2 > stats.budget_bytes,
            "expected >50% warm evictable cache residency, got stats={stats:?}"
        );
        assert_eq!(stats.pinned_bytes, 0);

        let warm_pressure = engine.wave_pressure();
        assert_eq!(warm_pressure.pool_used_bytes, 0);
        assert_eq!(warm_pressure.pool_limit_bytes, (CACHE_BUDGET / 4).max(1));

        let mut unfiltered_waves = WaveAdmission::new(16, false, false);
        let mut filtered_waves = WaveAdmission::new(16, true, false);
        assert_eq!(unfiltered_waves.admitted_width(16, warm_pressure), 16);
        assert_eq!(filtered_waves.admitted_width(16, warm_pressure), 16);

        let hedge_policy = StragglerHedgePolicy::new(StragglerHedgeConfig {
            enabled: true,
            min_headroom_pct: 50,
            ..Default::default()
        });
        assert!(hedge_policy.is_pressure_healthy(warm_pressure));

        // Genuine non-evictable overhead still suppresses hedging (>50%) and triggers AIMD (>=87.5%).
        let mut half_pinned = warm_pressure;
        half_pinned.pool_used_bytes = (warm_pressure.pool_limit_bytes / 2) + 1;
        assert!(!hedge_policy.is_pressure_healthy(half_pinned));

        let mut high_pinned = warm_pressure;
        high_pinned.pool_used_bytes = (warm_pressure.pool_limit_bytes * 7) / 8;
        assert!(unfiltered_waves.admitted_width(16, high_pinned) < 16);
    }

    #[test]
    fn filtered_wave_cpu_floor_applies_only_when_unpressured_and_shared() {
        let mut pressure = uncontended_pressure(16, 16);
        pressure.cpu_headroom = 1;

        // Shared-snapshot reader (enforces_per_shard_ops = false) without memory pressure
        // grants filtered queries the same configured_max / 4 CPU floor as unfiltered queries.
        let mut shared_filtered = WaveAdmission::new(16, true, false);
        let mut shared_unfiltered = WaveAdmission::new(16, false, false);
        assert_eq!(shared_filtered.admitted_width(32, pressure), 4);
        assert_eq!(shared_unfiltered.admitted_width(32, pressure), 4);

        // Once memory pressure engages (workspace headroom < 25%), filtered drops to 1.
        let mut pressured = pressure;
        pressured.workspace_headroom_bytes = pressured.workspace_limit_bytes / 4 - 1;
        let mut pressured_filtered = WaveAdmission::new(16, true, false);
        assert_eq!(pressured_filtered.admitted_width(32, pressured), 1);

        // Strict per-shard operation mode still clamps filtered to cpu_headroom.max(1).
        let mut strict_filtered = WaveAdmission::new(16, true, true);
        assert_eq!(strict_filtered.admitted_width(32, pressure), 1);

        // Hydration pressure also drops shared-snapshot filtered CPU floor to 1.
        let mut hydration_pressured = pressure;
        hydration_pressured.hydration = s3v_query::snapshot::ColdHydrationPressure {
            leader_headroom: 1,
            leader_limit: 8,
            ..Default::default()
        };
        let mut hyd_filtered = WaveAdmission::new(16, true, false);
        assert_eq!(hyd_filtered.admitted_width(32, hydration_pressured), 1);
    }

    #[test]
    fn wave_admission_responds_to_cold_hydration_pressure_and_hysteresis() {
        use s3v_query::snapshot::ColdHydrationPressure;

        let base = uncontended_pressure(16, 16);
        let cases = [
            (
                "default_unbounded",
                ColdHydrationPressure::default(),
                false,
                16,
            ),
            (
                "default_unbounded_filtered",
                ColdHydrationPressure::default(),
                true,
                16,
            ),
            (
                "active_waiter_unfiltered",
                ColdHydrationPressure {
                    leader_headroom: 8,
                    leader_limit: 8,
                    active_waiters: 1,
                    ..Default::default()
                },
                false,
                1,
            ),
            (
                "active_waiter_filtered",
                ColdHydrationPressure {
                    leader_headroom: 8,
                    leader_limit: 8,
                    active_waiters: 2,
                    ..Default::default()
                },
                true,
                1,
            ),
            (
                "leader_zero_headroom",
                ColdHydrationPressure {
                    leader_headroom: 0,
                    leader_limit: 8,
                    ..Default::default()
                },
                false,
                1,
            ),
            (
                "metadata_zero_headroom",
                ColdHydrationPressure {
                    metadata_headroom: 0,
                    metadata_limit: 4,
                    ..Default::default()
                },
                false,
                1,
            ),
            (
                "leader_at_25_pct_unpressured",
                ColdHydrationPressure {
                    leader_headroom: 25,
                    leader_limit: 100,
                    ..Default::default()
                },
                false,
                16,
            ),
            (
                "leader_below_25_pct_unfiltered",
                ColdHydrationPressure {
                    leader_headroom: 24,
                    leader_limit: 100,
                    ..Default::default()
                },
                false,
                7,
            ),
            (
                "leader_below_25_pct_filtered",
                ColdHydrationPressure {
                    leader_headroom: 24,
                    leader_limit: 100,
                    ..Default::default()
                },
                true,
                3,
            ),
            (
                "metadata_below_25_pct_unfiltered",
                ColdHydrationPressure {
                    metadata_headroom: 20,
                    metadata_limit: 100,
                    ..Default::default()
                },
                false,
                6,
            ),
            (
                "non_metadata_bytes_at_74_pct_unpressured",
                ColdHydrationPressure {
                    non_metadata_bytes_used: 74,
                    non_metadata_bytes_limit: 100,
                    ..Default::default()
                },
                false,
                16,
            ),
            (
                "non_metadata_bytes_at_75_pct_unfiltered",
                ColdHydrationPressure {
                    non_metadata_bytes_used: 75,
                    non_metadata_bytes_limit: 100,
                    ..Default::default()
                },
                false,
                8,
            ),
            (
                "non_metadata_bytes_at_75_pct_filtered",
                ColdHydrationPressure {
                    non_metadata_bytes_used: 75,
                    non_metadata_bytes_limit: 100,
                    ..Default::default()
                },
                true,
                4,
            ),
            (
                "total_bytes_at_75_pct_unfiltered",
                ColdHydrationPressure {
                    total_bytes_used: 75,
                    total_bytes_limit: 100,
                    ..Default::default()
                },
                false,
                8,
            ),
            (
                "usize_max_bytes_overflow_safe",
                ColdHydrationPressure {
                    non_metadata_bytes_used: usize::MAX,
                    non_metadata_bytes_limit: usize::MAX,
                    total_bytes_used: usize::MAX,
                    total_bytes_limit: usize::MAX,
                    ..Default::default()
                },
                false,
                1,
            ),
            (
                "usize_max_leader_healthy_overflow_safe",
                ColdHydrationPressure {
                    leader_headroom: usize::MAX,
                    leader_limit: usize::MAX,
                    ..Default::default()
                },
                false,
                16,
            ),
        ];
        for (name, hydration, filtered, expected) in cases {
            let mut pressure = base;
            pressure.hydration = hydration;
            let mut policy = WaveAdmission::new(16, filtered, false);
            assert_eq!(policy.admitted_width(32, pressure), expected, "case={name}");
        }

        // Verify hysteresis band: after entering backoff on leader < 25%, holding at 29%
        // leader headroom or 71% byte usage does NOT recover; 30% headroom & 70% bytes DO.
        let mut policy = WaveAdmission::new(16, false, false);
        let mut pressured = base;
        pressured.hydration = ColdHydrationPressure {
            leader_headroom: 20,
            leader_limit: 100,
            non_metadata_bytes_used: 75,
            non_metadata_bytes_limit: 100,
            ..Default::default()
        };
        assert_eq!(policy.admitted_width(32, pressured), 6);

        let mut in_band_leader = base;
        in_band_leader.hydration = ColdHydrationPressure {
            leader_headroom: 29,
            leader_limit: 100,
            non_metadata_bytes_used: 70,
            non_metadata_bytes_limit: 100,
            ..Default::default()
        };
        for _ in 0..4 {
            assert_eq!(policy.admitted_width(32, in_band_leader), 6);
        }

        let mut in_band_bytes = base;
        in_band_bytes.hydration = ColdHydrationPressure {
            leader_headroom: 30,
            leader_limit: 100,
            non_metadata_bytes_used: 71,
            non_metadata_bytes_limit: 100,
            ..Default::default()
        };
        for _ in 0..4 {
            assert_eq!(policy.admitted_width(32, in_band_bytes), 6);
        }

        let mut recovered = base;
        recovered.hydration = ColdHydrationPressure {
            leader_headroom: 30,
            leader_limit: 100,
            non_metadata_bytes_used: 70,
            non_metadata_bytes_limit: 100,
            ..Default::default()
        };
        assert_eq!(policy.admitted_width(32, recovered), 6);
        assert_eq!(policy.admitted_width(32, recovered), 8);
    }

    #[test]
    fn straggler_hedge_policy_suppresses_under_cold_hydration_pressure() {
        use s3v_query::snapshot::ColdHydrationPressure;

        let hedge_policy = StragglerHedgePolicy::new(StragglerHedgeConfig {
            enabled: true,
            min_headroom_pct: 50,
            ..Default::default()
        });
        let base = uncontended_pressure(16, 16);
        let cases = [
            ("default_unbounded", ColdHydrationPressure::default(), true),
            (
                "all_at_50_pct_headroom",
                ColdHydrationPressure {
                    leader_headroom: 50,
                    leader_limit: 100,
                    metadata_headroom: 50,
                    metadata_limit: 100,
                    non_metadata_bytes_used: 50,
                    non_metadata_bytes_limit: 100,
                    total_bytes_used: 50,
                    total_bytes_limit: 100,
                    active_waiters: 0,
                },
                true,
            ),
            (
                "active_waiter",
                ColdHydrationPressure {
                    leader_headroom: 100,
                    leader_limit: 100,
                    active_waiters: 1,
                    ..Default::default()
                },
                false,
            ),
            (
                "leader_below_50_pct",
                ColdHydrationPressure {
                    leader_headroom: 49,
                    leader_limit: 100,
                    ..Default::default()
                },
                false,
            ),
            (
                "metadata_below_50_pct",
                ColdHydrationPressure {
                    metadata_headroom: 49,
                    metadata_limit: 100,
                    ..Default::default()
                },
                false,
            ),
            (
                "non_metadata_bytes_above_50_pct",
                ColdHydrationPressure {
                    non_metadata_bytes_used: 51,
                    non_metadata_bytes_limit: 100,
                    ..Default::default()
                },
                false,
            ),
            (
                "total_bytes_above_50_pct",
                ColdHydrationPressure {
                    total_bytes_used: 51,
                    total_bytes_limit: 100,
                    ..Default::default()
                },
                false,
            ),
            (
                "usize_max_bytes_saturated",
                ColdHydrationPressure {
                    total_bytes_used: usize::MAX,
                    total_bytes_limit: usize::MAX,
                    ..Default::default()
                },
                false,
            ),
        ];
        for (name, hydration, expected) in cases {
            let mut pressure = base;
            pressure.hydration = hydration;
            assert_eq!(
                hedge_policy.is_pressure_healthy(pressure),
                expected,
                "case={name}"
            );
        }

        // Verify min_headroom_pct overrides (0, 25, 100) while keeping hard saturation vetoed.
        let zero_pct_policy = StragglerHedgePolicy::new(StragglerHedgeConfig {
            enabled: true,
            min_headroom_pct: 0,
            ..Default::default()
        });
        let pct25_policy = StragglerHedgePolicy::new(StragglerHedgeConfig {
            enabled: true,
            min_headroom_pct: 25,
            ..Default::default()
        });
        let pct100_policy = StragglerHedgePolicy::new(StragglerHedgeConfig {
            enabled: true,
            min_headroom_pct: 100,
            ..Default::default()
        });
        for (name, policy, hydration, expected) in [
            (
                "zero_pct_vetoes_zero_leaders",
                &zero_pct_policy,
                ColdHydrationPressure {
                    leader_headroom: 0,
                    leader_limit: 8,
                    ..Default::default()
                },
                false,
            ),
            (
                "zero_pct_vetoes_zero_metadata",
                &zero_pct_policy,
                ColdHydrationPressure {
                    metadata_headroom: 0,
                    metadata_limit: 4,
                    ..Default::default()
                },
                false,
            ),
            (
                "zero_pct_vetoes_exhausted_non_metadata_bytes",
                &zero_pct_policy,
                ColdHydrationPressure {
                    non_metadata_bytes_used: 100,
                    non_metadata_bytes_limit: 100,
                    ..Default::default()
                },
                false,
            ),
            (
                "zero_pct_vetoes_exhausted_total_bytes",
                &zero_pct_policy,
                ColdHydrationPressure {
                    total_bytes_used: 100,
                    total_bytes_limit: 100,
                    ..Default::default()
                },
                false,
            ),
            (
                "zero_pct_vetoes_active_waiter",
                &zero_pct_policy,
                ColdHydrationPressure {
                    leader_headroom: 8,
                    leader_limit: 8,
                    active_waiters: 1,
                    ..Default::default()
                },
                false,
            ),
            (
                "zero_pct_allows_nonzero_headroom",
                &zero_pct_policy,
                ColdHydrationPressure {
                    leader_headroom: 1,
                    leader_limit: 100,
                    metadata_headroom: 1,
                    metadata_limit: 100,
                    non_metadata_bytes_used: 99,
                    non_metadata_bytes_limit: 100,
                    total_bytes_used: 99,
                    total_bytes_limit: 100,
                    active_waiters: 0,
                },
                true,
            ),
            (
                "pct25_allows_exact_25",
                &pct25_policy,
                ColdHydrationPressure {
                    leader_headroom: 25,
                    leader_limit: 100,
                    ..Default::default()
                },
                true,
            ),
            (
                "pct25_blocks_24",
                &pct25_policy,
                ColdHydrationPressure {
                    leader_headroom: 24,
                    leader_limit: 100,
                    ..Default::default()
                },
                false,
            ),
            (
                "pct100_allows_full",
                &pct100_policy,
                ColdHydrationPressure {
                    leader_headroom: 100,
                    leader_limit: 100,
                    non_metadata_bytes_used: 0,
                    non_metadata_bytes_limit: 100,
                    ..Default::default()
                },
                true,
            ),
            (
                "pct100_blocks_99",
                &pct100_policy,
                ColdHydrationPressure {
                    leader_headroom: 99,
                    leader_limit: 100,
                    ..Default::default()
                },
                false,
            ),
        ] {
            let mut pressure = base;
            pressure.hydration = hydration;
            assert_eq!(
                policy.is_pressure_healthy(pressure),
                expected,
                "threshold case={name}"
            );
        }
    }

    #[test]
    fn observe_congestion_latches_backoff_and_hysteresis_without_advancing_recovery() {
        use s3v_query::snapshot::ColdHydrationPressure;

        let base = uncontended_pressure(16, 16);
        let mut policy = WaveAdmission::new(16, false, false);

        // Initial wave runs at full width.
        assert_eq!(policy.admitted_width(32, base), 16);

        // Overlap rejection observes saturation and latches AIMD backoff to width 1.
        let mut saturated = base;
        saturated.hydration = ColdHydrationPressure {
            leader_headroom: 8,
            leader_limit: 8,
            active_waiters: 1,
            ..Default::default()
        };
        policy.observe_congestion(saturated);

        // Partial recovery into the 25..30% hysteresis band must NOT jump back to full width.
        let mut in_band = base;
        in_band.hydration = ColdHydrationPressure {
            leader_headroom: 27,
            leader_limit: 100,
            ..Default::default()
        };
        assert_eq!(policy.admitted_width(32, in_band), 1);

        // Healthy observations via observe_congestion must not advance recovery streak.
        let mut healthy = base;
        healthy.hydration = ColdHydrationPressure {
            leader_headroom: 100,
            leader_limit: 100,
            ..Default::default()
        };
        for _ in 0..4 {
            policy.observe_congestion(healthy);
        }
        assert_eq!(policy.admitted_width(32, healthy), 1);
        // Second consecutive healthy dispatch advances by configured_max / 8 = 2.
        assert_eq!(policy.admitted_width(32, healthy), 3);
    }
}
