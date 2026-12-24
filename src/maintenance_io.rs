//! Adaptive background I/O byte-rate and request-rate limiter (`Wave 36I.4`).
//!
//! Regulates background maintenance uploads, reads, and deletions using a
//! dual token bucket (bytes/sec and ops/sec) whose refill rates scale smoothly
//! down toward `min_*` under live foreground pressure while preserving minimum
//! maintenance progress so debt cannot starve indefinitely.

use crate::metrics::Metrics;
use crate::resource_policy::MaintenanceIoPolicy;
use parking_lot::Mutex;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;
use tokio::sync::Semaphore;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MaintenanceIoKind {
    Upload,
    Read,
    Delete,
}

impl MaintenanceIoKind {
    pub(crate) const fn as_label(self) -> &'static str {
        match self {
            Self::Upload => "upload",
            Self::Read => "read",
            Self::Delete => "delete",
        }
    }
}

struct IoBucketState {
    byte_tokens: f64,
    op_tokens: f64,
    last_bytes_rate: u64,
    last_ops_rate: u64,
    last_refill: tokio::time::Instant,
}

pub(crate) struct MaintenanceIoLimiter {
    policy: MaintenanceIoPolicy,
    metrics: Arc<Metrics>,
    operations: Option<(Arc<Semaphore>, usize)>,
    external_pressure_bps: AtomicU32,
    state: Mutex<IoBucketState>,
}

impl MaintenanceIoLimiter {
    pub(crate) fn new(
        policy: MaintenanceIoPolicy,
        metrics: Arc<Metrics>,
        operations: Option<(Arc<Semaphore>, usize)>,
    ) -> Self {
        let burst_secs = policy.burst_window.as_secs_f64().clamp(0.05, 10.0);
        let (base_bytes, base_ops) = policy.effective_rates(0);
        Self {
            policy,
            metrics,
            operations,
            external_pressure_bps: AtomicU32::new(0),
            state: Mutex::new(IoBucketState {
                byte_tokens: (base_bytes as f64) * burst_secs,
                op_tokens: (base_ops as f64) * burst_secs,
                last_bytes_rate: base_bytes,
                last_ops_rate: base_ops,
                last_refill: tokio::time::Instant::now(),
            }),
        }
    }

    pub(crate) fn current_pressure_bps(&self) -> u32 {
        let fg_bps = self
            .operations
            .as_ref()
            .and_then(|(sem, max_ops)| {
                if *max_ops == 0 {
                    return None;
                }
                let avail = sem.available_permits().min(*max_ops);
                let busy = max_ops.saturating_sub(avail) as u64;
                let bps = (busy.saturating_mul(10_000)) / (*max_ops as u64);
                Some(bps.min(10_000) as u32)
            })
            .unwrap_or(0);
        let ext_bps = self
            .external_pressure_bps
            .load(Ordering::Relaxed)
            .min(10_000);
        fg_bps.max(ext_bps)
    }

    pub(crate) async fn acquire(&self, kind: MaintenanceIoKind, ops: u64, bytes: u64) {
        let _ = self.acquire_with_deadline(kind, ops, bytes, None).await;
    }

    /// Reserves `(ops, bytes)` tokens from the dual bucket, sleeping outside the
    /// mutex until the tokens refill. If `deadline` is provided and waiting would
    /// exceed it, no tokens are deducted and `false` is returned immediately.
    pub(crate) async fn acquire_with_deadline(
        &self,
        kind: MaintenanceIoKind,
        ops: u64,
        bytes: u64,
        deadline: Option<tokio::time::Instant>,
    ) -> bool {
        if !self.policy.enabled {
            self.metrics
                .observe_maintenance_io(kind.as_label(), ops, bytes, Duration::ZERO);
            return true;
        }
        let burst_secs = self.policy.burst_window.as_secs_f64().clamp(0.05, 10.0);
        let pressure_bps = self.current_pressure_bps();
        let (eff_bytes, eff_ops) = self.policy.effective_rates(pressure_bps);
        let wait = {
            let mut state = self.state.lock();
            let now = tokio::time::Instant::now();
            let elapsed_secs = now
                .saturating_duration_since(state.last_refill)
                .as_secs_f64()
                .max(0.0);
            // Refill using the rate that was active over the elapsed interval so a
            // newly elevated pressure level never retroactively drains prior idle refill.
            let prev_max_bytes = (state.last_bytes_rate as f64) * burst_secs;
            let prev_max_ops = (state.last_ops_rate as f64) * burst_secs;
            let refilled_bytes = (state.byte_tokens
                + (state.last_bytes_rate as f64) * elapsed_secs)
                .min(prev_max_bytes);
            let refilled_ops =
                (state.op_tokens + (state.last_ops_rate as f64) * elapsed_secs).min(prev_max_ops);

            let charge_bytes = if bytes > 0 { bytes as f64 } else { 0.0 };
            let next_bytes = refilled_bytes - charge_bytes;
            let next_ops = refilled_ops - (ops as f64);

            let byte_wait_secs = if bytes > 0 && next_bytes < 0.0 {
                (-next_bytes) / (eff_bytes as f64)
            } else {
                0.0
            };
            let op_wait_secs = if ops > 0 && next_ops < 0.0 {
                (-next_ops) / (eff_ops as f64)
            } else {
                0.0
            };
            let raw_wait = byte_wait_secs.max(op_wait_secs);
            // Compute the exact unbounded wait before checking `deadline` so large
            // deficits are rejected cleanly instead of sleeping a truncated cap.
            let wait = if raw_wait <= 0.0 {
                Duration::ZERO
            } else if raw_wait.is_finite() {
                Duration::try_from_secs_f64(raw_wait).unwrap_or(Duration::MAX)
            } else {
                Duration::MAX
            };

            if deadline.is_some_and(|d| now.checked_add(wait).is_none_or(|wake| wake > d)) {
                state.byte_tokens = refilled_bytes;
                state.op_tokens = refilled_ops;
                state.last_bytes_rate = eff_bytes;
                state.last_ops_rate = eff_ops;
                state.last_refill = now;
                return false;
            }
            state.byte_tokens = next_bytes;
            state.op_tokens = next_ops;
            state.last_bytes_rate = eff_bytes;
            state.last_ops_rate = eff_ops;
            state.last_refill = now;
            wait
        };
        if !wait.is_zero() {
            tokio::time::sleep(wait).await;
        }
        self.metrics
            .observe_maintenance_io(kind.as_label(), ops, bytes, wait);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_policy(
        base_bytes: u64,
        min_bytes: u64,
        base_ops: u64,
        min_ops: u64,
    ) -> MaintenanceIoPolicy {
        MaintenanceIoPolicy {
            enabled: true,
            base_upload_bytes_per_sec: base_bytes,
            min_upload_bytes_per_sec: min_bytes,
            base_ops_per_sec: base_ops,
            min_ops_per_sec: min_ops,
            burst_window: Duration::from_secs(1),
        }
    }

    #[tokio::test(start_paused = true)]
    async fn limiter_scales_with_pressure_and_enforces_byte_and_op_rates() {
        let metrics = Arc::new(Metrics::default());
        let sem = Arc::new(Semaphore::new(4));
        let policy = test_policy(1_000, 200, 10, 2);
        let limiter = MaintenanceIoLimiter::new(policy, metrics.clone(), Some((sem.clone(), 4)));

        // Idle: 1_000 B/s burst allows immediate 1_000 B upload.
        let t0 = tokio::time::Instant::now();
        limiter.acquire(MaintenanceIoKind::Upload, 1, 1_000).await;
        assert_eq!(t0.elapsed(), Duration::ZERO);

        // Next 1_000 B at pressure=0 waits ~1s.
        limiter.acquire(MaintenanceIoKind::Upload, 1, 1_000).await;
        let d_idle = t0.elapsed();
        assert!(
            d_idle >= Duration::from_millis(990) && d_idle <= Duration::from_millis(1_010),
            "expected ~1s idle wait, got {d_idle:?}"
        );

        // Saturate foreground semaphore (100% pressure -> min rate 200 B/s, 2 ops/s).
        let _permits = sem.acquire_many(4).await.unwrap();
        assert_eq!(limiter.current_pressure_bps(), 10_000);
        let t1 = tokio::time::Instant::now();
        limiter.acquire(MaintenanceIoKind::Upload, 1, 400).await;
        let d_pressured = t1.elapsed();
        assert!(
            d_pressured >= Duration::from_millis(1_900)
                && d_pressured <= Duration::from_millis(2_100),
            "expected ~2s pressured wait for 400B @ 200B/s, got {d_pressured:?}"
        );

        // Op-rate pacing: previous 2s sleep refilled op_tokens to cap (2 ops).
        // Requesting 4 ops leaves a 2-op deficit @ 2 ops/s -> ~1s wait.
        let t2 = tokio::time::Instant::now();
        limiter.acquire(MaintenanceIoKind::Delete, 4, 0).await;
        let d_ops = t2.elapsed();
        assert!(
            d_ops >= Duration::from_millis(990) && d_ops <= Duration::from_millis(1_010),
            "expected ~1s op-paced wait for 2-op deficit @ 2 ops/s, got {d_ops:?}"
        );

        let rendered = metrics.render_prometheus_text().unwrap();
        assert!(rendered.contains("s3search_maintenance_io_ops_total{kind=\"upload\"} 3"));
        assert!(rendered.contains("s3search_maintenance_io_bytes_total{kind=\"upload\"} 2400"));
        assert!(rendered.contains("s3search_maintenance_io_throttled_total{kind=\"upload\"} 2"));
        assert!(rendered.contains("s3search_maintenance_io_ops_total{kind=\"delete\"} 4"));
        assert!(rendered.contains("s3search_maintenance_io_throttled_total{kind=\"delete\"} 1"));
    }

    #[tokio::test(start_paused = true)]
    async fn limiter_deadline_rollback_preserves_tokens_and_disabled_is_noop() {
        let metrics = Arc::new(Metrics::default());
        let limiter =
            MaintenanceIoLimiter::new(test_policy(1_000, 100, 10, 2), metrics.clone(), None);
        // Spend full 1_000 B burst.
        limiter.acquire(MaintenanceIoKind::Upload, 1, 1_000).await;
        // Request 5_000 B (needs 5s) with only 1s deadline -> must reject without deducting tokens.
        let t0 = tokio::time::Instant::now();
        let allowed = limiter
            .acquire_with_deadline(
                MaintenanceIoKind::Upload,
                1,
                5_000,
                Some(t0 + Duration::from_secs(1)),
            )
            .await;
        assert!(!allowed);
        assert_eq!(t0.elapsed(), Duration::ZERO);

        // A deficit exceeding 60s (120s) with a 90s deadline must reject immediately
        // without sleeping a truncated 60s cap or consuming tokens.
        let t_big = tokio::time::Instant::now();
        let allowed_big = limiter
            .acquire_with_deadline(
                MaintenanceIoKind::Upload,
                1,
                121_000,
                Some(t_big + Duration::from_secs(90)),
            )
            .await;
        assert!(!allowed_big);
        assert_eq!(t_big.elapsed(), Duration::ZERO);

        // Smaller request fitting within refilled 1s burst still succeeds after 1s advance.
        tokio::time::advance(Duration::from_secs(1)).await;
        let t1 = tokio::time::Instant::now();
        let allowed_small = limiter
            .acquire_with_deadline(
                MaintenanceIoKind::Upload,
                1,
                1_000,
                Some(t1 + Duration::from_millis(50)),
            )
            .await;
        assert!(allowed_small);
        assert_eq!(t1.elapsed(), Duration::ZERO);

        // Disabled policy is a pure no-op with zero throttle wait.
        let disabled = MaintenanceIoLimiter::new(
            MaintenanceIoPolicy {
                enabled: false,
                ..test_policy(1, 1, 1, 1)
            },
            metrics.clone(),
            None,
        );
        let t2 = tokio::time::Instant::now();
        assert!(
            disabled
                .acquire_with_deadline(MaintenanceIoKind::Upload, 1_000, 1_000_000_000, Some(t2),)
                .await
        );
        assert_eq!(t2.elapsed(), Duration::ZERO);
    }
}
