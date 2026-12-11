//! Logical ownership of completed canonical pages retained during a build.
//!
//! This excludes input records, the still-growing encoder page, centroid and
//! query buffers, allocator overhead and physical object/scratch accounting.
use crate::{Error, Result, metrics::Metrics};
use std::sync::Arc;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

pub(crate) const DEFAULT_PAGE_BUDGET_BYTES: u64 = s3v_format::layout::MAX_PACKED_CANONICAL_BYTES;
pub(crate) const MAX_PAGE_BUDGET_BYTES: u64 = 1024_u64.pow(4);
const BUDGET_ERROR: &str = "build canonical page bytes";
const GAUGE_LABEL: &str = "static build page budget gauge label";

#[derive(Clone)]
pub(crate) struct BuildPageBudget {
    permits: Arc<Semaphore>,
    capacity_bytes: u64,
    metrics: Arc<Metrics>,
}

pub(crate) struct PageReservation {
    permit: Option<OwnedSemaphorePermit>,
    bytes: usize,
    metrics: Arc<Metrics>,
}

impl BuildPageBudget {
    pub(crate) fn new(capacity_bytes: u64, metrics: Arc<Metrics>) -> Result<Self> {
        if !(1..=MAX_PAGE_BUDGET_BYTES).contains(&capacity_bytes) {
            return Err(Error::Invalid(
                "canonical page budget must be 1 byte..1 TiB".into(),
            ));
        }
        metrics.set_build_page_budget_gauge("capacity_bytes", capacity_bytes);
        Ok(Self {
            permits: Arc::new(Semaphore::new(capacity_bytes as usize)),
            capacity_bytes,
            metrics,
        })
    }

    /// Reserve bytes without queueing. The guard owns those permits until the
    /// retained page and its upload future have completed or been dropped.
    pub(crate) fn try_reserve(&self, bytes: usize) -> Result<PageReservation> {
        let result = u32::try_from(bytes)
            .ok()
            .and_then(|bytes| self.permits.clone().try_acquire_many_owned(bytes).ok());
        let Some(permit) = result else {
            self.metrics.observe_build_page_reservation("rejected");
            return Err(Error::Capacity(BUDGET_ERROR.into()));
        };
        self.metrics.observe_build_page_reservation("admitted");
        self.metrics
            .build_page_gauge("reserved_bytes")
            .expect(GAUGE_LABEL)
            .add(bytes as i64);
        Ok(PageReservation {
            permit: Some(permit),
            bytes,
            metrics: self.metrics.clone(),
        })
    }

    pub(crate) fn is_budget_error(error: &Error) -> bool {
        matches!(error, Error::Capacity(message) if message == BUDGET_ERROR)
    }

    pub(crate) fn capacity_bytes(&self) -> u64 {
        self.capacity_bytes
    }

    pub(crate) fn available_bytes(&self) -> usize {
        self.permits.available_permits()
    }

    #[cfg(test)]
    pub(crate) fn shares_budget_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.permits, &other.permits)
    }
}

#[cfg(test)]
impl Default for BuildPageBudget {
    fn default() -> Self {
        Self::new(DEFAULT_PAGE_BUDGET_BYTES, Arc::new(Metrics::default())).unwrap()
    }
}

impl Drop for PageReservation {
    fn drop(&mut self) {
        // Release admission before publishing the corresponding metric delta.
        // A transient gauge overstatement is preferable to understating charge.
        drop(self.permit.take());
        self.metrics
            .build_page_gauge("reserved_bytes")
            .expect(GAUGE_LABEL)
            .sub(self.bytes as i64);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reservations_are_bounded_by_exact_bytes_and_owned_until_drop() {
        let metrics = Arc::new(Metrics::default());
        for capacity in [0, MAX_PAGE_BUDGET_BYTES + 1, u64::MAX] {
            assert!(BuildPageBudget::new(capacity, metrics.clone()).is_err());
        }
        let budget = BuildPageBudget::new(10, metrics.clone()).unwrap();
        assert_eq!(budget.capacity_bytes(), 10);
        for bytes in [11, usize::MAX] {
            assert!(BuildPageBudget::is_budget_error(
                &budget.try_reserve(bytes).err().unwrap()
            ));
            assert_eq!(budget.available_bytes(), 10);
        }
        let zero = budget.try_reserve(0).unwrap();
        assert_eq!(budget.available_bytes(), 10);
        drop(zero);
        let first = budget.try_reserve(6).unwrap();
        assert_eq!(budget.available_bytes(), 4);
        let second = budget.clone().try_reserve(4).unwrap();
        assert!(budget.try_reserve(1).is_err());
        assert_eq!(budget.available_bytes(), 0);
        drop(first);
        assert_eq!(budget.available_bytes(), 6);
        drop(second);
        assert_eq!(budget.available_bytes(), 10);
    }

    #[test]
    fn reservation_metrics_publish_limits_and_release_all_accounting() {
        let metrics = Arc::new(Metrics::default());
        let budget = BuildPageBudget::new(64, metrics.clone()).unwrap();
        let first = budget.try_reserve(16).unwrap();
        assert!(budget.try_reserve(49).is_err());
        assert_eq!(
            metrics.build_page_gauge("reserved_bytes").unwrap().get(),
            16
        );
        assert_eq!(
            metrics.build_page_gauge("capacity_bytes").unwrap().get(),
            64
        );
        drop(first);
        assert_eq!(metrics.build_page_gauge("reserved_bytes").unwrap().get(), 0);
        let text = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
        assert!(text.contains("s3search_build_page_reservations_total{outcome=\"admitted\"} 1\n"));
        assert!(text.contains("s3search_build_page_reservations_total{outcome=\"rejected\"} 1\n"));
        assert!(!text.contains("tenant="));
    }
}
