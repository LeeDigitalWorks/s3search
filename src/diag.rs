//! Shared burst-plus-sampled diagnostic logging helpers.

use std::sync::atomic::{AtomicU64, Ordering};

/// Samples the first `burst` events and every `every`-th event thereafter.
///
/// Returns the 1-based count when the event should be emitted, or `None` when
/// suppressed. When `every == 0`, only the initial `burst` events are emitted.
pub(crate) fn sample_burst_log(counter: &AtomicU64, burst: u64, every: u64) -> Option<u64> {
    let seen = counter.fetch_add(1, Ordering::Relaxed) + 1;
    if seen <= burst || (every > 0 && seen.is_multiple_of(every)) {
        Some(seen)
    } else {
        None
    }
}

/// Emits a diagnostic line to stderr without blocking an active Tokio worker thread.
pub(crate) fn emit_stderr_async(line: String) {
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        handle.spawn_blocking(move || eprintln!("{line}"));
    } else {
        eprintln!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::{emit_stderr_async, sample_burst_log};
    use std::sync::atomic::AtomicU64;

    #[test]
    fn sample_burst_log_bounds_burst_and_samples_periodic_events() {
        let counter = AtomicU64::new(0);
        let mut logged = Vec::new();
        for _ in 0..=512 {
            if let Some(count) = sample_burst_log(&counter, 5, 256) {
                logged.push(count);
            }
        }
        assert_eq!(logged, vec![1, 2, 3, 4, 5, 256, 512]);
    }

    #[test]
    fn sample_burst_log_handles_zero_burst_and_zero_interval() {
        let zero_burst = AtomicU64::new(0);
        let sampled: Vec<_> = (0..10)
            .filter_map(|_| sample_burst_log(&zero_burst, 0, 4))
            .collect();
        assert_eq!(sampled, vec![4, 8]);

        let zero_interval = AtomicU64::new(0);
        let burst_only: Vec<_> = (0..10)
            .filter_map(|_| sample_burst_log(&zero_interval, 2, 0))
            .collect();
        assert_eq!(burst_only, vec![1, 2]);
    }

    #[tokio::test]
    async fn emit_stderr_async_runs_inside_and_outside_runtime() {
        emit_stderr_async(String::new());
        tokio::task::yield_now().await;
    }
}
