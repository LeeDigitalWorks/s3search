//! Logical ownership of fresh full-precision centroid-page values.
//!
//! One reservation follows the owned records through the shared page `Arc`,
//! including cache eviction and outstanding weak-flight successors. It is not
//! the cache-resident estimate or a per-query scratch reservation. Raw object
//! bytes, framing inspection, map/container/allocator overhead, returned record
//! clones and physical RAM/RSS are outside this charge.

use super::{
    SnapshotObserver,
    decoded_value_budget::{DecodedValueOwnership, SharedDecodedValueBudget},
};
use crate::{QueryError as Error, Result};
use s3v_format::checkpoint::PackedRecordsStats;
use s3v_proto::VersionedDocument;
use std::{mem::size_of, sync::Arc};
use tokio::sync::OwnedSemaphorePermit;

pub const DEFAULT_DECODED_CENTROID_PAGE_BYTES: usize = 256 * 1024 * 1024;
pub const MAX_DECODED_CENTROID_PAGE_BYTES: usize = 4 * 1024 * 1024 * 1024;
pub(super) const DECODED_CENTROID_PAGE_ERROR: &str = "decoded centroid page";

#[derive(Clone)]
pub struct SharedDecodedCentroidPageBudget {
    owner: DecodedValueOwnership,
    observer: Arc<dyn SnapshotObserver>,
}

#[doc(hidden)]
pub struct DecodedCentroidPageReservation {
    owner: SharedDecodedCentroidPageBudget,
    permit: Option<OwnedSemaphorePermit>,
    bytes: i64,
}

fn checked_sum(bytes: impl IntoIterator<Item = usize>) -> Result<usize> {
    bytes.into_iter().try_fold(0usize, |total, bytes| {
        total
            .checked_add(bytes)
            .ok_or_else(|| Error::Invalid("decoded centroid page charge overflow".into()))
    })
}

pub(super) fn centroid_page_charge(stats: PackedRecordsStats, dimension: usize) -> Result<usize> {
    let inline_records = stats
        .record_count
        .checked_mul(size_of::<VersionedDocument>())
        .ok_or_else(|| Error::Invalid("decoded centroid page charge overflow".into()))?;
    // The bounded record-header representation conservatively covers decoded
    // document/metadata strings. There is no separate record-map key copy.
    let decoded_strings = stats
        .header_bytes
        .checked_mul(2)
        .ok_or_else(|| Error::Invalid("decoded centroid page charge overflow".into()))?;
    if !(1..=s3v_format::MAX_DIMENSION).contains(&dimension) {
        return Err(Error::Invalid(
            "decoded centroid dimension must be 1..=4096".into(),
        ));
    }
    let vectors = stats
        .record_count
        .checked_mul(dimension)
        .and_then(|elements| elements.checked_mul(size_of::<f32>()))
        .ok_or_else(|| Error::Invalid("decoded centroid page charge overflow".into()))?;
    checked_sum([inline_records, decoded_strings, vectors])
}

impl SharedDecodedCentroidPageBudget {
    pub fn new(observer: Arc<dyn SnapshotObserver>) -> Self {
        Self::with_capacity(DEFAULT_DECODED_CENTROID_PAGE_BYTES, observer)
            .expect("default decoded centroid page limit is valid")
    }

    pub fn with_capacity(
        capacity_bytes: usize,
        observer: Arc<dyn SnapshotObserver>,
    ) -> Result<Self> {
        if !(1..=MAX_DECODED_CENTROID_PAGE_BYTES).contains(&capacity_bytes) {
            return Err(Error::Invalid(
                "decoded centroid page budget must be 1 byte..4 GiB".into(),
            ));
        }
        observer.set_decoded_centroid_page_gauge("capacity_bytes", capacity_bytes);
        Ok(Self {
            owner: DecodedValueOwnership::independent(capacity_bytes),
            observer,
        })
    }

    /// Attach an explicitly co-configured shared owner. Per-type admission and
    /// exact reservation deltas remain separate; its independent capacity is zero.
    pub fn with_shared_budget(
        owner: Arc<SharedDecodedValueBudget>,
        observer: Arc<dyn SnapshotObserver>,
    ) -> Self {
        observer.set_decoded_centroid_page_gauge("capacity_bytes", 0);
        Self {
            owner: DecodedValueOwnership::Shared(owner),
            observer,
        }
    }

    #[doc(hidden)]
    pub fn retain_records(
        &self,
        stats: PackedRecordsStats,
        dimension: usize,
    ) -> Result<DecodedCentroidPageReservation> {
        self.try_reserve(centroid_page_charge(stats, dimension)?)
    }

    fn try_reserve(&self, bytes: usize) -> Result<DecodedCentroidPageReservation> {
        let permit = self.owner.try_acquire(bytes as u64);
        let Some(permit) = permit else {
            self.observer.observe_decoded_centroid_page("rejected");
            return Err(Error::Capacity(DECODED_CENTROID_PAGE_ERROR.into()));
        };
        let bytes = permit.num_permits();
        self.observer
            .adjust_decoded_centroid_page_reserved(bytes as i64);
        self.observer.observe_decoded_centroid_page("admitted");
        Ok(DecodedCentroidPageReservation {
            owner: self.clone(),
            permit: Some(permit),
            bytes: bytes as i64,
        })
    }

    /// The independent limit, or the whole shared limit when one is attached.
    pub fn capacity_bytes(&self) -> usize {
        self.owner.capacity_bytes()
    }

    /// Live charged bytes for this owner. For a shared owner this includes the
    /// other type's live values, making it the replacement/coordination fence.
    pub fn reserved_bytes(&self) -> usize {
        self.owner.reserved_bytes()
    }

    pub fn has_shared_budget(&self) -> bool {
        self.owner.is_shared()
    }

    pub fn shares_decoded_value_budget(&self, owner: &SharedDecodedValueBudget) -> bool {
        matches!(
            &self.owner,
            DecodedValueOwnership::Shared(current) if current.shares_with(owner)
        )
    }

    pub fn shares_budget_with(&self, other: &Self) -> bool {
        self.owner.shares_owner_with(&other.owner)
    }
}

impl Drop for DecodedCentroidPageReservation {
    fn drop(&mut self) {
        // Release this guard's exact charge, never a stale absolute snapshot.
        drop(self.permit.take());
        self.owner
            .observer
            .adjust_decoded_centroid_page_reserved(-self.bytes);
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
        fn observe_decoded_centroid_page(&self, outcome: &'static str) {
            match outcome {
                "admitted" => self.admitted.fetch_add(1, Ordering::SeqCst),
                "rejected" => self.rejected.fetch_add(1, Ordering::SeqCst),
                _ => unreachable!(),
            };
        }

        fn set_decoded_centroid_page_gauge(&self, kind: &'static str, value: usize) {
            match kind {
                "capacity_bytes" => self.capacity.store(value, Ordering::SeqCst),
                _ => unreachable!(),
            };
        }

        fn adjust_decoded_centroid_page_reserved(&self, delta: i64) {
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
    fn page_charge_and_reservations_are_checked_and_exact_once() {
        let stats = PackedRecordsStats {
            record_count: 2,
            header_bytes: 64,
        };
        let charge = 2 * size_of::<VersionedDocument>() + 128 + 2 * 2 * size_of::<f32>();
        assert_eq!(centroid_page_charge(stats, 2).unwrap(), charge);
        assert!(centroid_page_charge(stats, 0).is_err());
        assert!(centroid_page_charge(stats, s3v_format::MAX_DIMENSION + 1).is_err());
        assert!(
            centroid_page_charge(
                PackedRecordsStats {
                    header_bytes: usize::MAX,
                    ..stats
                },
                2,
            )
            .is_err()
        );

        let observer = Arc::new(Observer::default());
        let owner =
            SharedDecodedCentroidPageBudget::with_capacity(charge, observer.clone()).unwrap();
        assert_eq!(owner.capacity_bytes(), charge);
        assert!(owner.shares_budget_with(&owner.clone()));
        assert_eq!(observer.capacity.load(Ordering::SeqCst), charge);
        let guard = owner.retain_records(stats, 2).unwrap();
        assert_eq!(owner.reserved_bytes(), charge);
        assert!(matches!(
            owner.retain_records(stats, 2),
            Err(Error::Capacity(message)) if message == DECODED_CENTROID_PAGE_ERROR
        ));
        drop(guard);
        assert_eq!(owner.reserved_bytes(), 0);
        assert_eq!(observer.reserved.load(Ordering::SeqCst), 0);
        assert_eq!(observer.admitted.load(Ordering::SeqCst), 1);
        assert_eq!(observer.rejected.load(Ordering::SeqCst), 1);
        assert!(
            SharedDecodedCentroidPageBudget::with_capacity(0, Arc::new(UnitObserver),).is_err()
        );
    }

    #[test]
    fn older_release_cannot_overwrite_newer_reservation() {
        let observer = Arc::new(Observer::default());
        let owner = SharedDecodedCentroidPageBudget::with_capacity(12, observer.clone()).unwrap();
        let old = owner.try_reserve(12).unwrap();
        let (paused, paused_receiver) = std::sync::mpsc::channel();
        let (resume, resume_receiver) = std::sync::mpsc::channel();
        *observer.pause_release.lock().unwrap() = Some((paused, resume_receiver));
        let release = std::thread::spawn(move || drop(old));
        paused_receiver.recv().unwrap();
        let new = owner.try_reserve(12).unwrap();
        // The old positive delta is still visible while its negative delta is
        // paused, but its permits are already available for the new guard.
        assert_eq!(observer.reserved.load(Ordering::SeqCst), 24);
        assert_eq!(owner.reserved_bytes(), 12);
        resume.send(()).unwrap();
        release.join().unwrap();
        assert_eq!(observer.reserved.load(Ordering::SeqCst), 12);
        assert_eq!(owner.reserved_bytes(), 12);
        drop(new);
        assert_eq!(observer.reserved.load(Ordering::SeqCst), 0);
    }
}
