//! Centralized hardware-derived resource and scheduling policy (`Wave 36G`).
//!
//! Each subsystem keeps independent resource ownership and hard safety limits;
//! this module computes typed, validated operational defaults from host hardware,
//! deployment reservations, and bounded runtime debt signals rather than scattering
//! benchmark-specific constants across subsystems.

use s3v_query::snapshot::cpu_fairness::CpuFairnessPolicy;
use std::time::Duration;

/// Conservative minimum/maximum hard safety bounds shared across profiles.
pub const MIN_WAL_BATCH_HARD_CEILING: usize = 8;
pub const MAX_WAL_BATCH_HARD_CEILING: usize = 256;
pub const DEFAULT_WAL_BATCH_HARD_CEILING: usize = 64;
pub const DEFAULT_MAX_TAIL_BYTES: u64 = 16 * 1024 * 1024;
pub const DEFAULT_WAL_DEBT_BYTES_PER_BATCH: u64 = 64 * 1024;
pub const DEFAULT_SMALL_WAL_AGE_LIMIT: Duration = Duration::from_secs(180);
pub const DEFAULT_HIGH_PRESSURE_AGE_LIMIT: Duration = Duration::from_secs(15);

/// Relative debt weights for cost-based dirty-shard compaction candidate selection (`Wave 36I.6`).
const DIRTY_SCORE_WRITE_WEIGHT: u64 = 10;
const DIRTY_SCORE_DELETE_WEIGHT: u64 = 20;
const DIRTY_SCORE_AGE_WEIGHT_PER_SEC: u64 = 1;
const DIRTY_SCORE_MAX_AGE_SECS: u64 = 3_600;
const DIRTY_SCORE_RETRY_WEIGHT: u64 = 5;
const DIRTY_SCORE_MAX_RETRIES: u64 = 16;
const DIRTY_SCORE_URGENT_BONUS: u64 = 1_000_000;

/// Accumulated debt signals for ranking ready dirty shards during compaction selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DirtyShardDebt {
    pub writes: usize,
    pub deletes: usize,
    pub age: Duration,
    pub urgent: bool,
    pub retries: u32,
}

/// Host and deployment resource envelope used to derive subsystem policies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HardwareProfile {
    pub cpu_cores: usize,
    pub memory_limit_bytes: u64,
    pub background_ops_limit: usize,
    pub max_io_concurrency: usize,
    pub default_tenant_reserved: u32,
}

impl Default for HardwareProfile {
    fn default() -> Self {
        Self {
            cpu_cores: 8,
            memory_limit_bytes: 16 * 1024 * 1024 * 1024,
            background_ops_limit: 8,
            max_io_concurrency: 128,
            default_tenant_reserved: 16,
        }
    }
}

/// Debt- and write-amplification-aware compaction scheduling policy (`36G.3`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompactionPolicy {
    /// Ratio of `wal_batch_hard_ceiling` that triggers proactive compaction.
    pub wal_batch_limit_ratio: f64,
    /// Hard ceiling on retained WAL batches before proactive compaction is forced.
    pub wal_batch_hard_ceiling: usize,
    /// Byte debt equivalent to one WAL batch when estimating backlog pressure.
    pub wal_debt_bytes_per_batch: u64,
    /// Unindexed WAL byte threshold forcing immediate compaction.
    pub unindexed_wal_bytes_limit: u64,
    /// Total WAL tail byte threshold forcing immediate compaction.
    pub total_wal_bytes_limit: u64,
    /// Age threshold when a checkpoint already exists and WAL debt is tiny
    /// (prevents high write amplification on trickle workloads).
    pub small_wal_age_limit: Duration,
    /// Age threshold when no checkpoint exists or WAL debt is substantial.
    pub high_pressure_age_limit: Duration,
    /// Fraction of `unindexed_wal_bytes_limit` above which WAL debt is considered heavy.
    pub heavy_wal_bytes_ratio: f64,
    /// Derived concurrent dirty-shard compaction worker count.
    pub dirty_compaction_concurrency: usize,
}

impl Default for CompactionPolicy {
    fn default() -> Self {
        Self::from_hardware(HardwareProfile::default())
    }
}

impl CompactionPolicy {
    pub fn from_hardware(hw: HardwareProfile) -> Self {
        let cpu = hw.cpu_cores.max(1);
        let bg = hw.background_ops_limit.max(1);
        // Reserve 25% of background slots (at least 1 when bg >= 2) for non-compaction
        // maintenance (retirement draining, orphan cleanup, manifest GC).
        let bg_reserve = if bg >= 2 { (bg / 4).max(1) } else { 0 };
        let dirty_compaction_concurrency = bg.saturating_sub(bg_reserve).clamp(1, cpu.min(16));
        Self {
            wal_batch_limit_ratio: 0.5,
            wal_batch_hard_ceiling: DEFAULT_WAL_BATCH_HARD_CEILING,
            wal_debt_bytes_per_batch: DEFAULT_WAL_DEBT_BYTES_PER_BATCH,
            unindexed_wal_bytes_limit: DEFAULT_MAX_TAIL_BYTES / 4,
            total_wal_bytes_limit: DEFAULT_MAX_TAIL_BYTES / 2,
            small_wal_age_limit: DEFAULT_SMALL_WAL_AGE_LIMIT,
            high_pressure_age_limit: DEFAULT_HIGH_PRESSURE_AGE_LIMIT,
            heavy_wal_bytes_ratio: 0.25,
            dirty_compaction_concurrency,
        }
    }

    /// Derived proactive WAL batch trigger (`32` at default ceiling `64`, ratio `0.5`).
    pub fn wal_batch_trigger(&self) -> usize {
        let ceiling = self
            .wal_batch_hard_ceiling
            .clamp(MIN_WAL_BATCH_HARD_CEILING, MAX_WAL_BATCH_HARD_CEILING);
        let ratio = if self.wal_batch_limit_ratio.is_finite() {
            self.wal_batch_limit_ratio.clamp(0.1, 1.0)
        } else {
            0.5
        };
        ((ceiling as f64) * ratio).round().max(1.0) as usize
    }

    /// Evaluates whether proactive compaction should run given observed WAL debt.
    ///
    /// Tiny trickle writes against an already-materialized checkpoint use
    /// `small_wal_age_limit` instead of `high_pressure_age_limit`, preventing
    /// repeated full-checkpoint rewrites every 15s (e.g. `47×` soak amplification).
    #[allow(clippy::too_many_arguments)]
    pub fn should_checkpoint(
        &self,
        has_manifest: bool,
        flush: bool,
        min_batches: usize,
        unindexed_batches: usize,
        total_wal_batches: usize,
        unindexed_wal_bytes: u64,
        total_wal_bytes: u64,
        wal_age: Duration,
    ) -> bool {
        if !has_manifest || flush {
            return true;
        }
        let min_batches = min_batches.max(1);
        let debt_unit = self.wal_debt_bytes_per_batch.max(1);
        let byte_debt_batches = (unindexed_wal_bytes / debt_unit) as usize;
        if total_wal_batches >= self.wal_batch_trigger()
            || unindexed_wal_bytes >= self.unindexed_wal_bytes_limit
            || total_wal_bytes >= self.total_wal_bytes_limit
        {
            return true;
        }
        let heavy_bytes_threshold = ((self.unindexed_wal_bytes_limit as f64)
            * self.heavy_wal_bytes_ratio.clamp(0.05, 1.0))
        .round()
        .max(1.0) as u64;
        let heavy_debt = unindexed_batches >= (min_batches / 2).max(1)
            || unindexed_wal_bytes >= heavy_bytes_threshold;
        let age_limit = if heavy_debt {
            self.high_pressure_age_limit
        } else {
            self.small_wal_age_limit
        };
        let age_debt_batches = if age_limit.is_zero() {
            min_batches
        } else {
            let secs_per_batch = (age_limit.as_secs_f64() / (min_batches as f64)).max(1.0);
            (wal_age.as_secs_f64() / secs_per_batch) as usize
        };
        let effective_batches = unindexed_batches
            .saturating_add(byte_debt_batches)
            .saturating_add(age_debt_batches);
        effective_batches >= min_batches || wal_age >= age_limit
    }

    /// Computes a saturating priority score for a dirty shard (higher = compact sooner).
    ///
    /// Deletes carry 2x the weight of plain writes so tombstone-heavy shards reclaim space
    /// sooner. Age ramps linearly up to `DIRTY_SCORE_MAX_AGE_SECS` (or `small_wal_age_limit`
    /// if larger) to prevent starvation, retries add a modest bounded boost without starving
    /// normal high-debt shards, and urgent entries receive a heavy bonus alongside the
    /// queue's urgent-first selection invariant.
    pub(crate) fn dirty_shard_score(&self, debt: DirtyShardDebt) -> u64 {
        let writes = u64::try_from(debt.writes).unwrap_or(u64::MAX);
        let deletes = u64::try_from(debt.deletes).unwrap_or(u64::MAX);
        let max_age_secs = DIRTY_SCORE_MAX_AGE_SECS.max(self.small_wal_age_limit.as_secs());
        let age_secs = debt.age.as_secs().min(max_age_secs);
        let retries = u64::from(debt.retries).min(DIRTY_SCORE_MAX_RETRIES);

        let write_score = writes.saturating_mul(DIRTY_SCORE_WRITE_WEIGHT);
        let delete_score = deletes.saturating_mul(DIRTY_SCORE_DELETE_WEIGHT);
        let age_score = age_secs.saturating_mul(DIRTY_SCORE_AGE_WEIGHT_PER_SEC);
        let retry_score = retries.saturating_mul(DIRTY_SCORE_RETRY_WEIGHT);
        let urgent_score = if debt.urgent {
            DIRTY_SCORE_URGENT_BONUS
        } else {
            0
        };

        write_score
            .saturating_add(delete_score)
            .saturating_add(age_score)
            .saturating_add(retry_score)
            .saturating_add(urgent_score)
    }
}

/// Work-aware maintenance deadlines (`36G.2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaintenancePolicy {
    pub items_per_pass: usize,
    pub catalog_pages_per_pass: usize,
    pub indexing_item_timeout: Duration,
    pub cleanup_item_timeout: Duration,
    pub retirement_item_timeout: Duration,
    pub retirement_drain_safety_margin: Duration,
    pub pass_timeout: Duration,
}

impl Default for MaintenancePolicy {
    fn default() -> Self {
        Self::from_hardware(HardwareProfile::default())
    }
}

impl MaintenancePolicy {
    pub fn from_hardware(hw: HardwareProfile) -> Self {
        let items_per_pass = (hw.background_ops_limit.max(1) * 2).clamp(4, 32);
        let catalog_pages_per_pass = (items_per_pass * 3).clamp(12, 96);
        // Scale retirement budget generously for high-latency object stores so
        // incremental ticket draining finishes between tickets rather than timing out.
        let io_scale = if hw.max_io_concurrency <= 32 { 2 } else { 1 };
        let retirement_item_timeout = Duration::from_secs(60 * io_scale);
        let retirement_drain_safety_margin = Duration::from_secs(5);
        Self {
            items_per_pass,
            catalog_pages_per_pass,
            indexing_item_timeout: Duration::from_secs(30),
            cleanup_item_timeout: Duration::from_secs(30),
            retirement_item_timeout,
            retirement_drain_safety_margin,
            pass_timeout: Duration::from_secs(120 * io_scale),
        }
    }

    pub fn safety_margin_for(&self, item_timeout: Duration) -> Duration {
        if item_timeout >= Duration::from_secs(15) {
            self.retirement_drain_safety_margin.min(item_timeout / 4)
        } else {
            item_timeout / 4
        }
    }
}

/// Deadline-aware exponential backoff with deterministic FNV-1a jitter (`36G.4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WriteRetryPolicy {
    pub total_budget: Duration,
    pub initial_delay: Duration,
    pub max_delay: Duration,
    /// Backoff multiplier scaled by 100 (e.g. `180` = `1.8×`, `200` = `2.0×`).
    pub backoff_multiplier_x100: u32,
    /// Symmetric jitter in basis points (`2000` = `±20%`).
    pub jitter_bps: u32,
    /// Hard safety ceiling on retry attempts per shard chunk.
    pub max_attempts: usize,
}

impl Default for WriteRetryPolicy {
    fn default() -> Self {
        Self::from_hardware(HardwareProfile::default())
    }
}

impl WriteRetryPolicy {
    pub fn from_hardware(hw: HardwareProfile) -> Self {
        let budget_secs = if hw.background_ops_limit <= 2 { 20 } else { 15 };
        Self {
            total_budget: Duration::from_secs(budget_secs),
            initial_delay: Duration::from_millis(50),
            max_delay: Duration::from_secs(2),
            backoff_multiplier_x100: 185,
            jitter_bps: 2000,
            max_attempts: 24,
        }
    }

    /// Computes the next bounded delay for `attempt` (`0`-indexed) given `remaining`
    /// deadline budget. Returns `None` if `remaining` is exhausted or `attempt >= max_attempts`.
    pub fn delay_for_attempt(
        &self,
        attempt: usize,
        seed: u64,
        remaining: Duration,
    ) -> Option<Duration> {
        if self.total_budget.is_zero() || remaining.is_zero() || attempt >= self.max_attempts {
            return None;
        }
        let mult = u128::from(self.backoff_multiplier_x100.max(100));
        let max_ms = self.max_delay.as_millis().max(1);
        let mut base_ms = self.initial_delay.as_millis().max(1).min(max_ms);
        for _ in 0..attempt {
            base_ms = base_ms.saturating_mul(mult).saturating_div(100).min(max_ms);
            if base_ms >= max_ms {
                break;
            }
        }
        let jitter_bps = self.jitter_bps.min(5_000) as u64;
        let jittered_ms = if jitter_bps == 0 {
            base_ms as u64
        } else {
            let h = fnv1a_mix(seed ^ (attempt as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let span = (2 * jitter_bps) + 1;
            let offset_bps = (h % span) as i64 - (jitter_bps as i64);
            let num = (base_ms as i128) * (10_000 + i128::from(offset_bps));
            (num / 10_000).max(1) as u64
        };
        let cap_ms = (max_ms as u64).max(1);
        let delay = Duration::from_millis(jittered_ms.min(cap_ms));
        Some(delay.min(remaining))
    }

    /// Deterministic hash seed derived from `(request_id, shard_id)` for repeatable jitter.
    pub fn seed_for_shard(request_id: &str, shard_id: &str) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        for b in request_id.as_bytes() {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x0100_0000_01b3);
        for b in shard_id.as_bytes() {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h
    }
}

fn fnv1a_mix(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Continuous multi-tenant admission AIMD scaling policy (`36G.5`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdmissionScalingPolicy {
    /// Numerator of soft oversubscription factor applied to `downstream_cpu_parallelism`.
    pub soft_oversubscription_num: u32,
    /// Denominator of soft oversubscription factor.
    pub soft_oversubscription_den: u32,
    /// Minimum divisor for the hard `Capacity` floor (`p / total_active.max(div)`).
    pub hard_cap_min_divisor: u32,
    /// Fallback floor when `downstream_cpu_parallelism` is unknown.
    pub fallback_floor: u32,
}

impl Default for AdmissionScalingPolicy {
    fn default() -> Self {
        Self {
            soft_oversubscription_num: 3,
            soft_oversubscription_den: 1,
            hard_cap_min_divisor: 2,
            fallback_floor: 4,
        }
    }
}

impl AdmissionScalingPolicy {
    /// Computes `(cap_floor_cap, contended_floor_cap)` continuously across any number
    /// of active tenants and observed peer demand with no 2-tenant special cases.
    pub fn floor_caps(
        self,
        downstream_cpu_parallelism: Option<u32>,
        other_active_tenants: u32,
        other_active_requests: u32,
    ) -> (u32, u32) {
        let Some(p) = downstream_cpu_parallelism else {
            return (self.fallback_floor, self.fallback_floor);
        };
        let p = p.max(1);
        let total_active = other_active_tenants.saturating_add(1);
        let hard_div = total_active.max(self.hard_cap_min_divisor.max(1));
        let cap_floor_cap = (p / hard_div).max(1);
        let pod_soft_budget = p.saturating_mul(2);
        let peer_demand = other_active_requests.max(other_active_tenants);
        let available_soft = pod_soft_budget.saturating_sub(peer_demand);
        let soft_num =
            u64::from(p).saturating_mul(u64::from(self.soft_oversubscription_num.max(1)));
        let soft_den = u64::from(total_active.max(2))
            .saturating_mul(u64::from(self.soft_oversubscription_den.max(1)));
        let fair_soft = (soft_num / soft_den).max(1).min(u64::from(u32::MAX)) as u32;
        let contended_floor_cap = available_soft.min(fair_soft).max(cap_floor_cap);
        (cap_floor_cap, contended_floor_cap)
    }
}

/// Adaptive background I/O byte-rate and request-rate policy (`Wave 36I.4`).
///
/// Throttles maintenance uploads, reads, and deletions down toward `min_*`
/// under foreground pressure while guaranteeing minimum progress so compaction
/// and cleanup debt cannot starve indefinitely.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaintenanceIoPolicy {
    pub enabled: bool,
    pub base_upload_bytes_per_sec: u64,
    pub min_upload_bytes_per_sec: u64,
    pub base_ops_per_sec: u64,
    pub min_ops_per_sec: u64,
    pub burst_window: Duration,
}

impl Default for MaintenanceIoPolicy {
    fn default() -> Self {
        Self::from_hardware(HardwareProfile::default())
    }
}

impl MaintenanceIoPolicy {
    pub fn from_hardware(hw: HardwareProfile) -> Self {
        let scale = hw.background_ops_limit.clamp(1, 8) as u64;
        let base_upload_bytes_per_sec = 16 * 1024 * 1024 * scale;
        let min_upload_bytes_per_sec = (base_upload_bytes_per_sec / 8).max(4 * 1024 * 1024);
        let base_ops_per_sec = 32 * scale;
        let min_ops_per_sec = (base_ops_per_sec / 8).max(16);
        Self {
            enabled: true,
            base_upload_bytes_per_sec,
            min_upload_bytes_per_sec,
            base_ops_per_sec,
            min_ops_per_sec,
            burst_window: Duration::from_secs(1),
        }
    }

    /// Linearly interpolates `(bytes_per_sec, ops_per_sec)` between `base_*`
    /// (`pressure_bps == 0`) and `min_*` (`pressure_bps >= 10_000`).
    pub fn effective_rates(&self, pressure_bps: u32) -> (u64, u64) {
        let p = u128::from(pressure_bps.min(10_000));
        let lerp = |base: u64, min: u64| -> u64 {
            let floor = min.min(base);
            let span = u128::from(base.saturating_sub(floor));
            let reduction = (span * p) / 10_000;
            base.saturating_sub(reduction as u64).max(1)
        };
        (
            lerp(
                self.base_upload_bytes_per_sec,
                self.min_upload_bytes_per_sec,
            ),
            lerp(self.base_ops_per_sec, self.min_ops_per_sec),
        )
    }
}

/// Unified typed resource policy derived from deployment hardware and limits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResourcePolicy {
    pub hardware: HardwareProfile,
    pub compaction: CompactionPolicy,
    pub maintenance: MaintenancePolicy,
    pub maintenance_io: MaintenanceIoPolicy,
    pub write_retry: WriteRetryPolicy,
    pub cpu_fairness: CpuFairnessPolicy,
    pub admission: AdmissionScalingPolicy,
}

impl Default for ResourcePolicy {
    fn default() -> Self {
        Self::from_hardware(HardwareProfile::default())
    }
}

impl ResourcePolicy {
    pub fn from_hardware(hardware: HardwareProfile) -> Self {
        let mem_budget = usize::try_from(hardware.memory_limit_bytes / 1024).unwrap_or(usize::MAX);
        Self {
            hardware,
            compaction: CompactionPolicy::from_hardware(hardware),
            maintenance: MaintenancePolicy::from_hardware(hardware),
            maintenance_io: MaintenanceIoPolicy::from_hardware(hardware),
            write_retry: WriteRetryPolicy::from_hardware(hardware),
            cpu_fairness: CpuFairnessPolicy::from_memory_budget(mem_budget),
            admission: AdmissionScalingPolicy::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resource_policy_hardware_profiles_table() {
        let profiles = [
            (
                "tiny_2vcpu_2gib_bg2",
                HardwareProfile {
                    cpu_cores: 2,
                    memory_limit_bytes: 2 * 1024 * 1024 * 1024,
                    background_ops_limit: 2,
                    max_io_concurrency: 16,
                    default_tenant_reserved: 4,
                },
                1,
            ),
            (
                "small_4vcpu_8gib_bg4",
                HardwareProfile {
                    cpu_cores: 4,
                    memory_limit_bytes: 8 * 1024 * 1024 * 1024,
                    background_ops_limit: 4,
                    max_io_concurrency: 32,
                    default_tenant_reserved: 8,
                },
                3,
            ),
            (
                "prod_8vcpu_16gib_bg8",
                HardwareProfile {
                    cpu_cores: 8,
                    memory_limit_bytes: 16 * 1024 * 1024 * 1024,
                    background_ops_limit: 8,
                    max_io_concurrency: 128,
                    default_tenant_reserved: 16,
                },
                6,
            ),
            (
                "large_16vcpu_32gib_bg12",
                HardwareProfile {
                    cpu_cores: 16,
                    memory_limit_bytes: 32 * 1024 * 1024 * 1024,
                    background_ops_limit: 12,
                    max_io_concurrency: 256,
                    default_tenant_reserved: 24,
                },
                9,
            ),
            (
                "xlarge_32vcpu_64gib_bg16",
                HardwareProfile {
                    cpu_cores: 32,
                    memory_limit_bytes: 64 * 1024 * 1024 * 1024,
                    background_ops_limit: 16,
                    max_io_concurrency: 512,
                    default_tenant_reserved: 32,
                },
                12,
            ),
            (
                "degenerate_zero_inputs",
                HardwareProfile {
                    cpu_cores: 0,
                    memory_limit_bytes: 0,
                    background_ops_limit: 0,
                    max_io_concurrency: 0,
                    default_tenant_reserved: 0,
                },
                1,
            ),
        ];
        for (name, hw, expected_dirty_conc) in profiles {
            let p = ResourcePolicy::from_hardware(hw);
            assert_eq!(
                p.compaction.dirty_compaction_concurrency, expected_dirty_conc,
                "case={name}"
            );
            assert!(
                p.compaction.dirty_compaction_concurrency <= hw.background_ops_limit.max(1),
                "case={name}: dirty concurrency must never exceed background limit"
            );
            assert!(
                p.compaction.wal_batch_trigger() >= 1
                    && p.compaction.wal_batch_trigger() <= p.compaction.wal_batch_hard_ceiling,
                "case={name}"
            );
            assert!(p.cpu_fairness.max_named_tenants >= 16, "case={name}");
            assert!(
                p.cpu_fairness.max_overflow_members >= p.cpu_fairness.max_named_tenants,
                "case={name}"
            );
            assert!(
                p.maintenance.retirement_item_timeout
                    > p.maintenance
                        .safety_margin_for(p.maintenance.retirement_item_timeout),
                "case={name}"
            );
            let (b0, o0) = p.maintenance_io.effective_rates(0);
            let (b50, o50) = p.maintenance_io.effective_rates(5_000);
            let (b100, o100) = p.maintenance_io.effective_rates(10_000);
            assert_eq!(b0, p.maintenance_io.base_upload_bytes_per_sec, "{name}");
            assert_eq!(o0, p.maintenance_io.base_ops_per_sec, "{name}");
            assert!(
                b100 >= p.maintenance_io.min_upload_bytes_per_sec.min(b0)
                    && b100 <= b50
                    && b50 <= b0,
                "case={name}: bytes rates must decrease monotonically within bounds"
            );
            assert!(
                o100 >= p.maintenance_io.min_ops_per_sec.min(o0) && o100 <= o50 && o50 <= o0,
                "case={name}: op rates must decrease monotonically within bounds"
            );
        }
    }

    #[test]
    fn maintenance_io_policy_interpolation_table() {
        let policy = MaintenanceIoPolicy {
            enabled: true,
            base_upload_bytes_per_sec: 100 * 1024 * 1024,
            min_upload_bytes_per_sec: 20 * 1024 * 1024,
            base_ops_per_sec: 200,
            min_ops_per_sec: 40,
            burst_window: Duration::from_secs(1),
        };
        let cases = [
            ("idle", 0, 100 * 1024 * 1024, 200),
            ("half_pressure", 5_000, 60 * 1024 * 1024, 120),
            ("full_pressure", 10_000, 20 * 1024 * 1024, 40),
            ("clamped_above_max", 25_000, 20 * 1024 * 1024, 40),
        ];
        for (name, bps, exp_bytes, exp_ops) in cases {
            assert_eq!(
                policy.effective_rates(bps),
                (exp_bytes, exp_ops),
                "case={name}"
            );
        }
        // Degenerate min > base or zero rates must remain safe and >= 1.
        let degenerate = MaintenanceIoPolicy {
            enabled: true,
            base_upload_bytes_per_sec: 0,
            min_upload_bytes_per_sec: 1024,
            base_ops_per_sec: 10,
            min_ops_per_sec: 50,
            burst_window: Duration::from_secs(1),
        };
        assert_eq!(degenerate.effective_rates(10_000), (1, 10));
    }

    #[test]
    fn write_retry_storage_latency_profiles_table() {
        let profiles = [
            ("fast_s3_5ms_rtt", Duration::from_secs(5), 25, 10),
            ("standard_s3_50ms_rtt", Duration::from_secs(15), 50, 24),
            ("slow_s3_200ms_rtt", Duration::from_secs(25), 100, 24),
        ];
        for (name, budget, init_ms, max_attempts) in profiles {
            let policy = WriteRetryPolicy {
                total_budget: budget,
                initial_delay: Duration::from_millis(init_ms),
                max_delay: Duration::from_secs(2),
                backoff_multiplier_x100: 185,
                jitter_bps: 2000,
                max_attempts,
            };
            assert_eq!(
                policy.delay_for_attempt(0, 42, Duration::ZERO),
                None,
                "{name}"
            );
            assert_eq!(
                policy.delay_for_attempt(max_attempts, 42, budget),
                None,
                "{name}"
            );
            let mut rem = budget;
            let mut delays = Vec::new();
            let seed_a = WriteRetryPolicy::seed_for_shard("req-a", "shard-0");
            let seed_b = WriteRetryPolicy::seed_for_shard("req-b", "shard-0");
            for attempt in 0..max_attempts {
                let Some(d) = policy.delay_for_attempt(attempt, seed_a, rem) else {
                    break;
                };
                assert!(d <= rem, "{name}: delay must respect remaining deadline");
                assert!(
                    d <= policy.max_delay,
                    "{name}: delay must respect max_delay"
                );
                delays.push(d);
                rem = rem.saturating_sub(d);
            }
            assert!(
                !delays.is_empty(),
                "{name}: expected at least one retry delay"
            );
            assert_eq!(
                policy.delay_for_attempt(3, seed_a, budget),
                policy.delay_for_attempt(3, seed_a, budget),
                "{name}: deterministic seed must repeat"
            );
            // Distinct shard/request seeds should vary delay within jitter window.
            let any_diff = (0..6).any(|a| {
                policy.delay_for_attempt(a, seed_a, budget)
                    != policy.delay_for_attempt(a, seed_b, budget)
            });
            assert!(any_diff, "{name}: jitter must differentiate seeds");
        }
        let zero_budget = WriteRetryPolicy {
            total_budget: Duration::ZERO,
            ..WriteRetryPolicy::default()
        };
        assert_eq!(
            zero_budget.delay_for_attempt(0, 1, Duration::from_secs(1)),
            None
        );
    }

    #[test]
    fn compaction_debt_write_amplification_table() {
        let p = CompactionPolicy::default();
        // Tiny trickle writes against an existing checkpoint must NOT compact at 15s,
        // slashing write amplification >= 10x relative to the old fixed 15s timer.
        assert!(
            !p.should_checkpoint(
                true,
                false,
                16,
                1,
                1,
                30 * 1024,
                30 * 1024,
                Duration::from_secs(15),
            ),
            "trickle batch on materialized checkpoint must not compact at 15s"
        );
        assert!(
            !p.should_checkpoint(
                true,
                false,
                16,
                3,
                3,
                90 * 1024,
                90 * 1024,
                Duration::from_secs(60),
            ),
            "3 tiny batches must wait for small_wal_age_limit (180s)"
        );
        assert!(
            p.should_checkpoint(
                true,
                false,
                16,
                1,
                1,
                30 * 1024,
                30 * 1024,
                Duration::from_secs(180),
            ),
            "tiny batch must eventually compact at small_wal_age_limit"
        );
        // Heavy debt or missing manifest must still compact promptly.
        assert!(p.should_checkpoint(false, false, 16, 1, 1, 1024, 1024, Duration::ZERO));
        assert!(p.should_checkpoint(true, true, 16, 1, 1, 1024, 1024, Duration::ZERO));
        assert!(p.should_checkpoint(
            true,
            false,
            16,
            8,
            8,
            256 * 1024,
            256 * 1024,
            Duration::from_secs(15),
        ));
        assert!(p.should_checkpoint(
            true,
            false,
            16,
            2,
            p.wal_batch_trigger(),
            64 * 1024,
            64 * 1024,
            Duration::ZERO,
        ));
        assert!(p.should_checkpoint(
            true,
            false,
            16,
            1,
            1,
            p.unindexed_wal_bytes_limit,
            p.unindexed_wal_bytes_limit,
            Duration::ZERO,
        ));
    }

    #[test]
    fn dirty_shard_score_table() {
        let p = CompactionPolicy::default();
        let cases = [
            (
                "zero_empty",
                DirtyShardDebt {
                    writes: 0,
                    deletes: 0,
                    age: Duration::ZERO,
                    urgent: false,
                    retries: 0,
                },
                0,
            ),
            (
                "trickle_aged_30s",
                DirtyShardDebt {
                    writes: 1,
                    deletes: 0,
                    age: Duration::from_secs(30),
                    urgent: false,
                    retries: 0,
                },
                40,
            ),
            (
                "write_heavy_fresh",
                DirtyShardDebt {
                    writes: 16,
                    deletes: 0,
                    age: Duration::ZERO,
                    urgent: false,
                    retries: 0,
                },
                160,
            ),
            (
                "upsert_10",
                DirtyShardDebt {
                    writes: 10,
                    deletes: 0,
                    age: Duration::ZERO,
                    urgent: false,
                    retries: 0,
                },
                100,
            ),
            (
                "delete_10",
                DirtyShardDebt {
                    writes: 0,
                    deletes: 10,
                    age: Duration::ZERO,
                    urgent: false,
                    retries: 0,
                },
                200,
            ),
            (
                "mixed_10_upsert_10_delete",
                DirtyShardDebt {
                    writes: 10,
                    deletes: 10,
                    age: Duration::ZERO,
                    urgent: false,
                    retries: 0,
                },
                300,
            ),
            (
                "age_ramp_60s",
                DirtyShardDebt {
                    writes: 0,
                    deletes: 0,
                    age: Duration::from_secs(60),
                    urgent: false,
                    retries: 0,
                },
                60,
            ),
            (
                "age_at_cap",
                DirtyShardDebt {
                    writes: 0,
                    deletes: 0,
                    age: Duration::from_secs(DIRTY_SCORE_MAX_AGE_SECS),
                    urgent: false,
                    retries: 0,
                },
                DIRTY_SCORE_MAX_AGE_SECS,
            ),
            (
                "age_above_cap",
                DirtyShardDebt {
                    writes: 0,
                    deletes: 0,
                    age: Duration::from_secs(DIRTY_SCORE_MAX_AGE_SECS * 10),
                    urgent: false,
                    retries: 0,
                },
                DIRTY_SCORE_MAX_AGE_SECS,
            ),
            (
                "retry_modest_boost",
                DirtyShardDebt {
                    writes: 1,
                    deletes: 0,
                    age: Duration::ZERO,
                    urgent: false,
                    retries: 2,
                },
                20,
            ),
            (
                "retry_capped",
                DirtyShardDebt {
                    writes: 0,
                    deletes: 0,
                    age: Duration::ZERO,
                    urgent: false,
                    retries: 100,
                },
                DIRTY_SCORE_MAX_RETRIES * DIRTY_SCORE_RETRY_WEIGHT,
            ),
            (
                "urgent_bonus",
                DirtyShardDebt {
                    writes: 1,
                    deletes: 0,
                    age: Duration::ZERO,
                    urgent: true,
                    retries: 0,
                },
                DIRTY_SCORE_URGENT_BONUS + DIRTY_SCORE_WRITE_WEIGHT,
            ),
            (
                "overflow_saturates",
                DirtyShardDebt {
                    writes: usize::MAX,
                    deletes: usize::MAX,
                    age: Duration::MAX,
                    urgent: true,
                    retries: u32::MAX,
                },
                u64::MAX,
            ),
        ];
        for (name, debt, expected) in cases {
            assert_eq!(p.dirty_shard_score(debt), expected, "case={name}");
        }

        // Write-heavy fresh beats trickle; delete-heavy beats equal-count upsert;
        // urgent beats non-urgent high debt; capped retries never starve high debt.
        let trickle = p.dirty_shard_score(cases[1].1);
        let write_heavy = p.dirty_shard_score(cases[2].1);
        let upsert_10 = p.dirty_shard_score(cases[3].1);
        let delete_10 = p.dirty_shard_score(cases[4].1);
        let age_at_cap = p.dirty_shard_score(cases[7].1);
        let age_above_cap = p.dirty_shard_score(cases[8].1);
        let retry_capped = p.dirty_shard_score(cases[10].1);
        let urgent = p.dirty_shard_score(cases[11].1);

        assert!(write_heavy > trickle);
        assert!(delete_10 > upsert_10);
        assert_eq!(delete_10, upsert_10 * 2);
        assert_eq!(age_at_cap, age_above_cap);
        assert!(retry_capped < write_heavy);
        assert!(urgent > write_heavy);
    }
}
