#![forbid(unsafe_code)]

//! Adaptive shard probe wave admission policy.

pub(crate) const MAX_SHARD_WAVE_WIDTH: usize = 64;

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
}

#[derive(Clone, Debug)]
pub(crate) struct WaveAdmission {
    configured_max: usize,
    previous_width: usize,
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
            filtered,
            enforces_per_shard_ops,
        }
    }

    /// Computes the next shard probe wave width in `1..=remaining.min(configured_max)`,
    /// or `0` when `remaining == 0`.
    pub(crate) fn admitted_width(&mut self, remaining: usize, pressure: WavePressure) -> usize {
        if remaining == 0 {
            return 0;
        }
        let max_width = remaining.min(self.configured_max).max(1);
        let target = self.pressure_target(max_width, pressure);

        let chosen = if target <= self.previous_width {
            // Drop immediately under pressure, or keep full width while uncontended.
            target
        } else {
            // Ramp back up conservatively after congestion to avoid re-saturating permits.
            self.previous_width.saturating_mul(2).min(target)
        };

        self.previous_width = chosen;
        chosen
    }

    fn pressure_target(&self, max_width: usize, pressure: WavePressure) -> usize {
        let cpu_ceiling = if self.filtered {
            if pressure.cpu_tasks > 0 {
                pressure.cpu_headroom.min(pressure.cpu_tasks)
            } else {
                pressure.cpu_headroom
            }
            .max(1)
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

        temper_by_memory_pressure(target, pressure, self.filtered).clamp(1, max_width)
    }
}

fn temper_by_memory_pressure(target: usize, pressure: WavePressure, filtered: bool) -> usize {
    let mut capped = target.max(1);
    let half_cap = (target / 2).max(1);

    if pressure.workspace_limit_bytes > 0 {
        let limit = pressure.workspace_limit_bytes as u128;
        let headroom = pressure
            .workspace_headroom_bytes
            .min(pressure.workspace_limit_bytes) as u128;
        if headroom.saturating_mul(4) < limit {
            let factor_num = if filtered { 1u128 } else { 2u128 };
            let scaled = ((target as u128)
                .saturating_mul(headroom)
                .saturating_mul(factor_num)
                / limit) as usize;
            capped = capped.min(scaled.max(1).min(half_cap));
        }
    }

    if pressure.pool_limit_bytes > 0 {
        let limit = pressure.pool_limit_bytes as u128;
        let used = pressure.pool_used_bytes as u128;
        if used.saturating_mul(8) >= limit.saturating_mul(7) {
            let pool_headroom = limit.saturating_sub(used);
            let factor_num = if filtered { 2u128 } else { 4u128 };
            let scaled = ((target as u128)
                .saturating_mul(pool_headroom)
                .saturating_mul(factor_num)
                / limit) as usize;
            capped = capped.min(scaled.max(1).min(half_cap));
        }
    }

    capped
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
}
