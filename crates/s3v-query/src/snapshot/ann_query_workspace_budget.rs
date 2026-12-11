//! Optional shared logical ownership of compact ANN workspace and per-query
//! centroid-page scratch. Composition must explicitly attach both value
//! classes; independent owners remain the default.
//!
//! This is a byte-permit owner, not an allocator, RSS measurement, cache budget,
//! decoder-transient budget or whole-query/process memory limit.

use crate::{QueryError as Error, Result};
use std::sync::Arc;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

pub const MAX_ANN_QUERY_WORKSPACE_BYTES: usize = 4 * 1024 * 1024 * 1024;

/// Shared capacity for explicitly co-configured ANN query-workspace facades.
/// It contains no type-specific reservation or reservation-delta observer.
#[derive(Clone, Debug)]
pub struct SharedAnnQueryWorkspaceBudget {
    capacity_bytes: usize,
    permits: Arc<Semaphore>,
}

impl SharedAnnQueryWorkspaceBudget {
    pub fn with_capacity(capacity_bytes: usize) -> Result<Self> {
        if !(1..=MAX_ANN_QUERY_WORKSPACE_BYTES).contains(&capacity_bytes) {
            return Err(Error::Invalid(
                "ANN query workspace budget must be 1 byte..4 GiB".into(),
            ));
        }
        Ok(Self {
            capacity_bytes,
            permits: Arc::new(Semaphore::new(capacity_bytes)),
        })
    }

    pub fn capacity_bytes(&self) -> usize {
        self.capacity_bytes
    }

    pub fn reserved_bytes(&self) -> usize {
        self.capacity_bytes
            .saturating_sub(self.permits.available_permits())
    }

    pub fn shares_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.permits, &other.permits)
    }
}

#[derive(Clone)]
pub(super) enum AnnQueryWorkspaceOwnership {
    Independent {
        capacity_bytes: usize,
        permits: Arc<Semaphore>,
    },
    Shared(Arc<SharedAnnQueryWorkspaceBudget>),
}

impl AnnQueryWorkspaceOwnership {
    pub(super) fn independent(capacity_bytes: usize) -> Self {
        Self::Independent {
            capacity_bytes,
            permits: Arc::new(Semaphore::new(capacity_bytes)),
        }
    }

    /// Acquire only the actual class charge. No operation-level outer permit is
    /// introduced, so worker and cache handoffs cannot consume the pool twice.
    pub(super) fn try_acquire(&self, bytes: usize) -> Option<OwnedSemaphorePermit> {
        let bytes = u32::try_from(bytes).ok()?;
        match self {
            Self::Independent { permits, .. } => permits.clone().try_acquire_many_owned(bytes).ok(),
            Self::Shared(owner) => owner.permits.clone().try_acquire_many_owned(bytes).ok(),
        }
    }

    pub(super) fn capacity_bytes(&self) -> usize {
        match self {
            Self::Independent { capacity_bytes, .. } => *capacity_bytes,
            Self::Shared(owner) => owner.capacity_bytes(),
        }
    }

    /// Per type for independent owners, aggregate across both types for a shared
    /// owner. This is a permit-occupancy fence, not observer-gauge arithmetic.
    pub(super) fn reserved_bytes(&self) -> usize {
        match self {
            Self::Independent {
                capacity_bytes,
                permits,
            } => capacity_bytes.saturating_sub(permits.available_permits()),
            Self::Shared(owner) => owner.reserved_bytes(),
        }
    }

    pub(super) fn is_shared(&self) -> bool {
        matches!(self, Self::Shared(_))
    }

    pub(super) fn shares_owner_with(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Independent { permits: left, .. }, Self::Independent { permits: right, .. }) => {
                Arc::ptr_eq(left, right)
            }
            (Self::Shared(left), Self::Shared(right)) => left.shares_with(right),
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::snapshot::{
        CompactPageKind, SharedCentroidPageScratchBudget, SharedCompactWorkspaceBudget,
        SnapshotObserver, UnitObserver, centroid_page_budget::CENTROID_PAGE_SCRATCH_OVERHEAD,
        compact_workspace::page_charge, record_charge,
    };
    use s3v_format::checkpoint::PackedRecordsStats;
    use s3v_proto::{Document, VersionedDocument};
    use std::{
        collections::BTreeMap,
        sync::atomic::{AtomicI64, AtomicUsize, Ordering},
    };

    #[derive(Default)]
    struct Observer {
        compact_capacity: AtomicUsize,
        scratch_capacity: AtomicUsize,
        compact_reserved: AtomicI64,
        scratch_reserved: AtomicI64,
        compact_admitted: AtomicUsize,
        compact_rejected: AtomicUsize,
        scratch_admitted: AtomicUsize,
        scratch_rejected: AtomicUsize,
    }

    impl SnapshotObserver for Observer {
        fn observe_checkpoint_load(&self, _: &'static str) {}
        fn observe_centroid_page_lookup(&self, _: bool) {}
        fn observe_centroid_page_read(&self, _: usize) {}
        fn observe_compact_page_read(&self, _: &'static str) {}
        fn observe_filtered_page_lookup(&self, _: bool) {}
        fn observe_centroid_query_route(&self, _: &'static str) {}
        fn set_compact_workspace_gauge(&self, kind: &'static str, value: usize) {
            assert_eq!(kind, "capacity_bytes");
            self.compact_capacity.store(value, Ordering::SeqCst);
        }
        fn adjust_compact_workspace_reserved(&self, delta: i64) {
            self.compact_reserved.fetch_add(delta, Ordering::SeqCst);
        }
        fn observe_compact_workspace(&self, outcome: &'static str) {
            match outcome {
                "admitted" => self.compact_admitted.fetch_add(1, Ordering::SeqCst),
                "rejected" => self.compact_rejected.fetch_add(1, Ordering::SeqCst),
                _ => unreachable!(),
            };
        }
        fn set_centroid_page_scratch_gauge(&self, kind: &'static str, value: usize) {
            assert_eq!(kind, "capacity_bytes");
            self.scratch_capacity.store(value, Ordering::SeqCst);
        }
        fn adjust_centroid_page_scratch_reserved(&self, delta: i64) {
            self.scratch_reserved.fetch_add(delta, Ordering::SeqCst);
        }
        fn observe_centroid_page_scratch(&self, outcome: &'static str) {
            match outcome {
                "admitted" => self.scratch_admitted.fetch_add(1, Ordering::SeqCst),
                "rejected" => self.scratch_rejected.fetch_add(1, Ordering::SeqCst),
                _ => unreachable!(),
            };
        }
    }

    fn charges() -> (PackedRecordsStats, usize, usize) {
        let stats = PackedRecordsStats {
            record_count: 1,
            header_bytes: 16,
        };
        let record = VersionedDocument {
            sequence: 1,
            document: Document {
                key: "record-0".into(),
                vector: vec![1.0, 0.0],
                text: None,
                metadata: BTreeMap::new(),
            },
        };
        (
            stats,
            page_charge(stats, 2, CompactPageKind::Canonical).unwrap(),
            CENTROID_PAGE_SCRATCH_OVERHEAD + record_charge(&record),
        )
    }

    #[test]
    fn shared_capacity_preserves_class_deltas_and_arc_lifetimes_in_both_orders() {
        for invalid in [0, MAX_ANN_QUERY_WORKSPACE_BYTES + 1, usize::MAX] {
            assert!(matches!(
                SharedAnnQueryWorkspaceBudget::with_capacity(invalid),
                Err(Error::Invalid(message)) if message == "ANN query workspace budget must be 1 byte..4 GiB"
            ));
        }
        let (stats, compact_charge, scratch_charge) = charges();
        for compact_first in [false, true] {
            let observer = Arc::new(Observer::default());
            let owner = Arc::new(
                SharedAnnQueryWorkspaceBudget::with_capacity(compact_charge + scratch_charge)
                    .unwrap(),
            );
            let independent =
                SharedCompactWorkspaceBudget::with_capacity(compact_charge, observer.clone())
                    .unwrap();
            let compact =
                SharedCompactWorkspaceBudget::with_shared_budget(owner.clone(), observer.clone());
            let scratch = SharedCentroidPageScratchBudget::with_shared_budget(
                owner.clone(),
                observer.clone(),
            );
            assert!(compact.has_shared_budget() && scratch.has_shared_budget());
            assert!(compact.shares_ann_query_workspace_budget(&owner));
            assert!(scratch.shares_ann_query_workspace_budget(&owner));
            assert!(!compact.shares_budget_with(&independent));
            assert!(owner.shares_with(&owner.clone()));
            assert!(
                !owner.shares_with(&SharedAnnQueryWorkspaceBudget::with_capacity(4096).unwrap())
            );
            // Shared constructors zero independent capacity only, even when an
            // independent constructor previously published its own capacity.
            assert_eq!(observer.compact_capacity.load(Ordering::SeqCst), 0);
            assert_eq!(observer.scratch_capacity.load(Ordering::SeqCst), 0);

            let (compact_held, scratch_held) = if compact_first {
                let compact = Arc::new(
                    compact
                        .retain_page_records(stats, 2, CompactPageKind::Canonical)
                        .unwrap(),
                );
                assert!(matches!(
                    scratch.try_reserve(scratch_charge * 2),
                    Err(Error::Capacity(message)) if message == "centroid page scratch"
                ));
                let scratch = Arc::new(scratch.try_reserve(scratch_charge).unwrap());
                (compact, scratch)
            } else {
                let scratch = Arc::new(scratch.try_reserve(scratch_charge).unwrap());
                assert!(matches!(
                    compact.try_reserve(compact_charge * 2),
                    Err(Error::Capacity(message)) if message == "compact ANN workspace"
                ));
                let compact = Arc::new(
                    compact
                        .retain_page_records(stats, 2, CompactPageKind::Canonical)
                        .unwrap(),
                );
                (compact, scratch)
            };
            assert_eq!(owner.reserved_bytes(), compact_charge + scratch_charge);
            assert_eq!(compact.reserved_bytes(), owner.reserved_bytes());
            assert_eq!(scratch.reserved_bytes(), owner.reserved_bytes());
            assert_eq!(compact.capacity_bytes(), owner.capacity_bytes());
            assert_eq!(scratch.capacity_bytes(), owner.capacity_bytes());
            assert_eq!(
                observer.compact_reserved.load(Ordering::SeqCst),
                compact_charge as i64
            );
            assert_eq!(
                observer.scratch_reserved.load(Ordering::SeqCst),
                scratch_charge as i64
            );

            if compact_first {
                let duplicate = compact_held.clone();
                drop(compact_held);
                assert_eq!(owner.reserved_bytes(), compact_charge + scratch_charge);
                drop(duplicate);
                assert_eq!(owner.reserved_bytes(), scratch_charge);
                assert_eq!(observer.compact_reserved.load(Ordering::SeqCst), 0);
                let recovered = compact
                    .retain_page_records(stats, 2, CompactPageKind::Canonical)
                    .unwrap();
                assert_eq!(owner.reserved_bytes(), compact_charge + scratch_charge);
                drop(recovered);
                drop(scratch_held);
                assert_eq!(observer.compact_admitted.load(Ordering::SeqCst), 2);
                assert_eq!(observer.scratch_admitted.load(Ordering::SeqCst), 1);
                assert_eq!(observer.compact_rejected.load(Ordering::SeqCst), 0);
                assert_eq!(observer.scratch_rejected.load(Ordering::SeqCst), 1);
            } else {
                let duplicate = scratch_held.clone();
                drop(scratch_held);
                assert_eq!(owner.reserved_bytes(), compact_charge + scratch_charge);
                drop(duplicate);
                assert_eq!(owner.reserved_bytes(), compact_charge);
                assert_eq!(observer.scratch_reserved.load(Ordering::SeqCst), 0);
                let recovered = scratch.try_reserve(scratch_charge).unwrap();
                assert_eq!(owner.reserved_bytes(), compact_charge + scratch_charge);
                drop(recovered);
                drop(compact_held);
                assert_eq!(observer.compact_admitted.load(Ordering::SeqCst), 1);
                assert_eq!(observer.scratch_admitted.load(Ordering::SeqCst), 2);
                assert_eq!(observer.compact_rejected.load(Ordering::SeqCst), 1);
                assert_eq!(observer.scratch_rejected.load(Ordering::SeqCst), 0);
            }
            assert_eq!(owner.reserved_bytes(), 0);
            assert_eq!(observer.compact_reserved.load(Ordering::SeqCst), 0);
            assert_eq!(observer.scratch_reserved.load(Ordering::SeqCst), 0);
        }
    }

    #[test]
    fn occupied_shared_capacity_admits_zero_charges_in_both_orders() {
        let (stats, compact_charge, scratch_charge) = charges();
        for compact_saturated in [false, true] {
            let observer = Arc::new(Observer::default());
            let capacity = if compact_saturated {
                compact_charge
            } else {
                scratch_charge
            };
            let owner = Arc::new(SharedAnnQueryWorkspaceBudget::with_capacity(capacity).unwrap());
            let compact =
                SharedCompactWorkspaceBudget::with_shared_budget(owner.clone(), observer.clone());
            let scratch = SharedCentroidPageScratchBudget::with_shared_budget(
                owner.clone(),
                observer.clone(),
            );
            let compact_held = compact_saturated.then(|| {
                compact
                    .retain_page_records(stats, 2, CompactPageKind::Canonical)
                    .unwrap()
            });
            let scratch_held =
                (!compact_saturated).then(|| scratch.try_reserve(scratch_charge).unwrap());
            assert_eq!(owner.reserved_bytes(), capacity);
            if compact_saturated {
                assert!(matches!(
                    scratch.try_reserve(scratch_charge),
                    Err(Error::Capacity(message)) if message == "centroid page scratch"
                ));
            } else {
                assert!(matches!(
                    compact.try_reserve(compact_charge),
                    Err(Error::Capacity(message)) if message == "compact ANN workspace"
                ));
            }
            let zero_stats = PackedRecordsStats {
                record_count: 0,
                header_bytes: 0,
            };
            let zero_charge = page_charge(zero_stats, 2, CompactPageKind::Canonical).unwrap();
            assert_eq!(zero_charge, 0);
            let zero_compact = compact
                .retain_page_records(zero_stats, 2, CompactPageKind::Canonical)
                .unwrap();
            let zero_scratch = scratch.try_reserve(0).unwrap();
            assert_eq!(owner.reserved_bytes(), capacity);
            drop(zero_compact);
            drop(zero_scratch);
            drop(compact_held);
            drop(scratch_held);
            assert_eq!(owner.reserved_bytes(), 0);
            assert_eq!(observer.compact_reserved.load(Ordering::SeqCst), 0);
            assert_eq!(observer.scratch_reserved.load(Ordering::SeqCst), 0);
            let (compact_admitted, scratch_admitted) =
                if compact_saturated { (2, 1) } else { (1, 2) };
            let (compact_rejected, scratch_rejected) =
                if compact_saturated { (0, 1) } else { (1, 0) };
            assert_eq!(
                observer.compact_admitted.load(Ordering::SeqCst),
                compact_admitted
            );
            assert_eq!(
                observer.scratch_admitted.load(Ordering::SeqCst),
                scratch_admitted
            );
            assert_eq!(
                observer.compact_rejected.load(Ordering::SeqCst),
                compact_rejected
            );
            assert_eq!(
                observer.scratch_rejected.load(Ordering::SeqCst),
                scratch_rejected
            );
        }
        let empty =
            SharedCentroidPageScratchBudget::with_capacity(0, Arc::new(UnitObserver)).unwrap();
        let zero = empty.try_reserve(0).unwrap();
        assert!(empty.try_reserve(1).is_err());
        drop(zero);
        assert_eq!(empty.reserved_bytes(), 0);
        assert!(!empty.has_shared_budget());
    }
}
