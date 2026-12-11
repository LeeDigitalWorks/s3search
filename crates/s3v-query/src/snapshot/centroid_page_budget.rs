//! Estimated byte ownership for full-precision centroid scoring and its
//! query-wide posting identity checks.
//!
//! A scoring page is charged even on a cache hit. Cache residency, in-flight
//! reads/decoding, WAL/replay material, other candidate buffers, returned
//! record clones and allocator overhead are outside this scope. The charge
//! measures logical scratch, independent of allocator bytes and RSS.
use super::{
    SnapshotObserver,
    ann_query_workspace_budget::{AnnQueryWorkspaceOwnership, SharedAnnQueryWorkspaceBudget},
};
use crate::{QueryError as Error, Result};
use std::sync::Arc;
use tokio::sync::OwnedSemaphorePermit;

pub const DEFAULT_CENTROID_PAGE_SCRATCH_BYTES: usize = 256 * 1024 * 1024;
pub const MAX_CENTROID_PAGE_SCRATCH_BYTES: usize = 4 * 1024 * 1024 * 1024;
pub(super) const CENTROID_PAGE_SCRATCH_OVERHEAD: usize = 1024;

#[derive(Clone)]
pub struct SharedCentroidPageScratchBudget {
    owner: AnnQueryWorkspaceOwnership,
    observer: Arc<dyn SnapshotObserver>,
}

pub(super) struct CentroidPageScratchReservation {
    owner: SharedCentroidPageScratchBudget,
    permit: Option<OwnedSemaphorePermit>,
    bytes: i64,
}

impl SharedCentroidPageScratchBudget {
    pub fn new(observer: Arc<dyn SnapshotObserver>) -> Self {
        Self::with_capacity(DEFAULT_CENTROID_PAGE_SCRATCH_BYTES, observer)
            .expect("the default centroid page scratch limit is valid")
    }

    pub fn with_capacity(
        capacity_bytes: usize,
        observer: Arc<dyn SnapshotObserver>,
    ) -> Result<Self> {
        if capacity_bytes > MAX_CENTROID_PAGE_SCRATCH_BYTES {
            return Err(Error::Invalid(
                "centroid page scratch budget exceeds four GiB".into(),
            ));
        }
        observer.set_centroid_page_scratch_gauge("capacity_bytes", capacity_bytes);
        Ok(Self {
            owner: AnnQueryWorkspaceOwnership::independent(capacity_bytes),
            observer,
        })
    }

    /// Attach an explicitly co-configured shared owner. Scratch admission and
    /// exact reservation deltas remain separate; independent capacity is zero.
    pub fn with_shared_budget(
        owner: Arc<SharedAnnQueryWorkspaceBudget>,
        observer: Arc<dyn SnapshotObserver>,
    ) -> Self {
        observer.set_centroid_page_scratch_gauge("capacity_bytes", 0);
        Self {
            owner: AnnQueryWorkspaceOwnership::Shared(owner),
            observer,
        }
    }

    pub(super) fn try_reserve(&self, bytes: usize) -> Result<CentroidPageScratchReservation> {
        let permit = self.owner.try_acquire(bytes);
        let Some(permit) = permit else {
            self.observer.observe_centroid_page_scratch("rejected");
            return Err(Error::Capacity("centroid page scratch".into()));
        };
        let charge = i64::try_from(bytes).expect("page scratch reservations use u32 permits");
        self.observer.adjust_centroid_page_scratch_reserved(charge);
        self.observer.observe_centroid_page_scratch("admitted");
        Ok(CentroidPageScratchReservation {
            owner: self.clone(),
            permit: Some(permit),
            bytes: charge,
        })
    }

    /// The independent limit, or the whole shared limit when one is attached.
    pub fn capacity_bytes(&self) -> usize {
        self.owner.capacity_bytes()
    }

    /// Live charged bytes for this owner, including the other class when shared.
    pub fn reserved_bytes(&self) -> usize {
        self.owner.reserved_bytes()
    }

    pub fn has_shared_budget(&self) -> bool {
        self.owner.is_shared()
    }

    pub fn shares_ann_query_workspace_budget(&self, owner: &SharedAnnQueryWorkspaceBudget) -> bool {
        matches!(
            &self.owner,
            AnnQueryWorkspaceOwnership::Shared(current) if current.shares_with(owner)
        )
    }

    pub fn shares_budget_with(&self, other: &Self) -> bool {
        self.owner.shares_owner_with(&other.owner)
    }
}

impl Drop for CentroidPageScratchReservation {
    fn drop(&mut self) {
        // Publish this guard's own delta; never overwrite newer reservations
        // with a stale absolute snapshot. Cancellation may run this on a worker.
        drop(self.permit.take());
        self.owner
            .observer
            .adjust_centroid_page_scratch_reserved(-self.bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::snapshot::UnitObserver;
    use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};

    #[derive(Default)]
    struct Observer {
        capacity: AtomicUsize,
        reserved: AtomicI64,
        admitted: AtomicUsize,
        rejected: AtomicUsize,
        pause_release:
            std::sync::Mutex<Option<(std::sync::mpsc::Sender<()>, std::sync::mpsc::Receiver<()>)>>,
    }

    impl SnapshotObserver for Observer {
        fn observe_checkpoint_load(&self, _: &'static str) {}
        fn observe_centroid_page_lookup(&self, _: bool) {}
        fn observe_centroid_page_read(&self, _: usize) {}
        fn observe_compact_page_read(&self, _: &'static str) {}
        fn observe_filtered_page_lookup(&self, _: bool) {}
        fn observe_centroid_query_route(&self, _: &'static str) {}
        fn observe_centroid_page_scratch(&self, outcome: &'static str) {
            match outcome {
                "admitted" => self.admitted.fetch_add(1, Ordering::SeqCst),
                "rejected" => self.rejected.fetch_add(1, Ordering::SeqCst),
                _ => unreachable!(),
            };
        }
        fn set_centroid_page_scratch_gauge(&self, kind: &'static str, value: usize) {
            match kind {
                "capacity_bytes" => self.capacity.store(value, Ordering::SeqCst),
                _ => unreachable!(),
            }
        }
        fn adjust_centroid_page_scratch_reserved(&self, delta: i64) {
            if delta < 0 {
                let gate = self.pause_release.lock().unwrap().take();
                if let Some((paused, resume)) = gate {
                    paused.send(()).unwrap();
                    resume.recv().unwrap();
                }
            }
            self.reserved.fetch_add(delta, Ordering::SeqCst);
        }
    }

    #[test]
    fn reservations_have_exact_fit_rejection_and_exact_once_release() {
        let observer = Arc::new(Observer::default());
        let owner = SharedCentroidPageScratchBudget::with_capacity(12, observer.clone()).unwrap();
        assert_eq!(owner.capacity_bytes(), 12);
        assert_eq!(observer.capacity.load(Ordering::SeqCst), 12);
        let first = owner.try_reserve(6).unwrap();
        assert!(
            matches!(owner.try_reserve(7), Err(Error::Capacity(message)) if message == "centroid page scratch")
        );
        let second = owner.clone().try_reserve(6).unwrap();
        assert_eq!(owner.reserved_bytes(), 12);
        assert!(owner.shares_budget_with(&second.owner));
        drop(first);
        assert_eq!(owner.reserved_bytes(), 6);
        drop(second);
        assert_eq!(owner.reserved_bytes(), 0);
        assert_eq!(observer.reserved.load(Ordering::SeqCst), 0);
        assert_eq!(observer.admitted.load(Ordering::SeqCst), 2);
        assert_eq!(observer.rejected.load(Ordering::SeqCst), 1);
        assert!(matches!(
            owner.try_reserve(usize::MAX),
            Err(Error::Capacity(_))
        ));
        assert_eq!(owner.reserved_bytes(), 0);
        let empty = SharedCentroidPageScratchBudget::with_capacity(0, observer).unwrap();
        let zero = empty.try_reserve(0).unwrap();
        assert!(empty.try_reserve(1).is_err());
        drop(zero);
        assert_eq!(empty.reserved_bytes(), 0);
        assert!(
            SharedCentroidPageScratchBudget::with_capacity(
                MAX_CENTROID_PAGE_SCRATCH_BYTES + 1,
                Arc::new(UnitObserver),
            )
            .is_err()
        );
    }

    #[test]
    fn delayed_release_does_not_erase_a_newer_scratch_reservation() {
        let (paused, paused_receiver) = std::sync::mpsc::channel();
        let (resume, resume_receiver) = std::sync::mpsc::channel();
        let observer = Arc::new(Observer {
            pause_release: std::sync::Mutex::new(Some((paused, resume_receiver))),
            ..Observer::default()
        });
        let owner = SharedCentroidPageScratchBudget::with_capacity(6, observer.clone()).unwrap();
        let first = owner.try_reserve(6).unwrap();
        let dropping = std::thread::spawn(move || drop(first));
        paused_receiver
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("release must pause before applying its delta");
        assert_eq!(owner.reserved_bytes(), 0);
        let second = owner.try_reserve(6).unwrap();
        assert_eq!(observer.reserved.load(Ordering::SeqCst), 12);
        resume.send(()).unwrap();
        dropping.join().unwrap();
        assert_eq!(owner.reserved_bytes(), 6);
        assert_eq!(observer.reserved.load(Ordering::SeqCst), 6);
        drop(second);
        assert_eq!(owner.reserved_bytes(), 0);
        assert_eq!(observer.reserved.load(Ordering::SeqCst), 0);
    }
}
