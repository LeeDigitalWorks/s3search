//! Opt-in, request-scoped physical backend I/O observation hook.
//!
//! When no observer is installed in the current Tokio task, [`begin_get`] performs
//! a single task-local lookup and returns an inactive stack guard with zero heap
//! allocation, locking, or atomic operations.
use std::{future::Future, sync::Arc};

tokio::task_local! {
    static ACTIVE_PHYSICAL_IO: Arc<dyn PhysicalIoObserver>;
}

/// Receives callbacks strictly at backend object-store boundaries.
pub trait PhysicalIoObserver: Send + Sync {
    /// Record the start of an actual backend GET attempt for `key` and return an
    /// opaque family tag passed back to [`Self::add_get_bytes`] and [`Self::finish_get`].
    fn begin_get(&self, key: &str) -> u8;

    /// Record actual stored bytes received from the backend for a GET attempt.
    fn add_get_bytes(&self, tag: u8, bytes: u64);

    /// Record completion of a backend GET attempt (`succeeded == false` for errors or drops).
    fn finish_get(&self, tag: u8, succeeded: bool);

    /// Record a verified local disk-cache hit that avoided a backend GET.
    fn record_disk_cache_hit(&self, key: &str);
}

/// Execute `future` with `observer` installed for the current task.
pub async fn with_physical_io_observer<F: Future>(
    observer: Arc<dyn PhysicalIoObserver>,
    future: F,
) -> F::Output {
    ACTIVE_PHYSICAL_IO.scope(observer, future).await
}

/// Returns true when a task-local physical I/O observer is currently active.
#[inline]
pub fn is_physical_io_observer_active() -> bool {
    ACTIVE_PHYSICAL_IO.try_with(|_| ()).is_ok()
}

/// Stack-allocated guard tracking a single in-flight backend GET attempt.
///
/// Dropping an unfinished guard reports `succeeded = false`, ensuring cancelled
/// requests (such as losing hedged reads) remain counted as attempted GETs.
pub(super) struct BackendGetGuard {
    observer: Option<Arc<dyn PhysicalIoObserver>>,
    tag: u8,
    finished: bool,
}

impl BackendGetGuard {
    #[inline]
    pub(super) fn inactive() -> Self {
        Self {
            observer: None,
            tag: 0,
            finished: true,
        }
    }

    #[inline]
    pub(super) fn add_bytes(&self, bytes: u64) {
        if bytes > 0
            && let Some(observer) = &self.observer
        {
            observer.add_get_bytes(self.tag, bytes);
        }
    }

    #[inline]
    pub(super) fn finish(&mut self, succeeded: bool) {
        if !self.finished {
            self.finished = true;
            if let Some(observer) = &self.observer {
                observer.finish_get(self.tag, succeeded);
            }
        }
    }
}

impl Drop for BackendGetGuard {
    fn drop(&mut self) {
        if !self.finished
            && let Some(observer) = &self.observer
        {
            self.finished = true;
            observer.finish_get(self.tag, false);
        }
    }
}

#[inline]
pub(super) fn begin_get(key: &str) -> BackendGetGuard {
    let Ok(observer) = ACTIVE_PHYSICAL_IO.try_with(Arc::clone) else {
        return BackendGetGuard::inactive();
    };
    let tag = observer.begin_get(key);
    BackendGetGuard {
        observer: Some(observer),
        tag,
        finished: false,
    }
}

#[inline]
pub(super) fn record_disk_cache_hit(key: &str) {
    let _ = ACTIVE_PHYSICAL_IO.try_with(|observer| observer.record_disk_cache_hit(key));
}
