//! Optional shared logical ownership of fresh decoded-WAL and centroid-page values.
//!
//! This is a byte-permit owner, not an allocator, RSS measurement, cache budget,
//! decoder-transient budget or whole-process memory limit. Composition must
//! explicitly attach both value classes; independent owners remain the default.

use crate::{QueryError as Error, Result};
use std::sync::Arc;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

pub const MAX_DECODED_VALUE_BYTES: usize = 4 * 1024 * 1024 * 1024;

/// Shared capacity for explicitly co-configured decoded-value facades.
/// It contains no type-specific cache reservation or reservation-delta observer.
#[derive(Clone, Debug)]
pub struct SharedDecodedValueBudget {
    capacity_bytes: usize,
    permits: Arc<Semaphore>,
}

impl SharedDecodedValueBudget {
    pub fn with_capacity(capacity_bytes: usize) -> Result<Self> {
        if !(1..=MAX_DECODED_VALUE_BYTES).contains(&capacity_bytes) {
            return Err(Error::Invalid(
                "decoded value budget must be 1 byte..4 GiB".into(),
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
pub(super) enum DecodedValueOwnership {
    Independent {
        capacity_bytes: usize,
        permits: Arc<Semaphore>,
    },
    Shared(Arc<SharedDecodedValueBudget>),
}

impl DecodedValueOwnership {
    pub(super) fn independent(capacity_bytes: usize) -> Self {
        Self::Independent {
            capacity_bytes,
            permits: Arc::new(Semaphore::new(capacity_bytes)),
        }
    }

    /// Acquire only the value's actual charge. No operation-level outer permit
    /// is held, so materialization cannot consume the same pool twice or strand
    /// the aggregate reservation at a cache or query handoff.
    pub(super) fn try_acquire(&self, bytes: u64) -> Option<OwnedSemaphorePermit> {
        let bytes = usize::try_from(bytes)
            .ok()
            .and_then(|bytes| u32::try_from(bytes).ok())?;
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
    /// owner. This is a live-value/permit fence, not observer-gauge arithmetic.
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
        SharedDecodedCentroidPageBudget, SharedWalBatchBudget, UnitObserver,
        decoded_centroid_page::centroid_page_charge,
    };
    use s3v_format::checkpoint::PackedRecordsStats;
    use s3v_proto::{IndexId, WalBatch};

    fn batch() -> WalBatch {
        WalBatch {
            format_version: 1,
            index: IndexId {
                tenant: "synthetic".into(),
                index: "shared-values".into(),
            },
            schema_version: 1,
            request_id: "shared-values".into(),
            mutations: Vec::new(),
        }
    }

    #[test]
    fn shared_capacity_and_arc_lifetime_apply_across_both_value_types() {
        for invalid in [0, MAX_DECODED_VALUE_BYTES + 1, usize::MAX] {
            assert!(matches!(
                SharedDecodedValueBudget::with_capacity(invalid),
                Err(Error::Invalid(message)) if message == "decoded value budget must be 1 byte..4 GiB"
            ));
        }
        let stats = PackedRecordsStats {
            record_count: 1,
            header_bytes: 32,
        };
        let charge = centroid_page_charge(stats, 1).unwrap();
        for page_first in [false, true] {
            let owner = Arc::new(SharedDecodedValueBudget::with_capacity(charge * 2).unwrap());
            let observer = Arc::new(UnitObserver);
            let wal = SharedWalBatchBudget::with_shared_budget(owner.clone(), observer.clone());
            let page = SharedDecodedCentroidPageBudget::with_shared_budget(owner.clone(), observer);
            assert!(wal.has_shared_budget() && page.has_shared_budget());
            assert!(wal.shares_budget_with(&wal.clone()));
            assert!(page.shares_budget_with(&page.clone()));
            assert_eq!(wal.capacity_bytes(), charge * 2);
            assert_eq!(page.capacity_bytes(), charge * 2);

            let (pages, batches) = if page_first {
                let pages = Arc::new(page.retain_records(stats, 1).unwrap());
                assert!(matches!(
                    wal.retain(batch(), charge as u64 + 1),
                    Err(Error::Capacity(message)) if message == "decoded WAL batch bytes"
                ));
                let batches = Arc::new(wal.retain(batch(), charge as u64).unwrap());
                (pages, batches)
            } else {
                let batches = Arc::new(wal.retain(batch(), charge as u64).unwrap());
                let too_large = PackedRecordsStats {
                    header_bytes: stats.header_bytes + 1,
                    ..stats
                };
                assert!(matches!(
                    page.retain_records(too_large, 1),
                    Err(Error::Capacity(message)) if message == "decoded centroid page"
                ));
                let pages = Arc::new(page.retain_records(stats, 1).unwrap());
                (pages, batches)
            };
            assert_eq!(owner.reserved_bytes(), charge * 2);
            assert_eq!(wal.reserved_bytes(), charge * 2);
            assert_eq!(page.reserved_bytes(), charge * 2);
            assert!(matches!(
                page.retain_records(stats, 1),
                Err(Error::Capacity(message)) if message == "decoded centroid page"
            ));

            let other_pages = pages.clone();
            drop(pages);
            assert_eq!(owner.reserved_bytes(), charge * 2);
            drop(other_pages);
            assert_eq!(owner.reserved_bytes(), charge);
            let replacement = page.retain_records(stats, 1).unwrap();
            assert_eq!(owner.reserved_bytes(), charge * 2);
            drop(batches);
            assert_eq!(owner.reserved_bytes(), charge);
            drop(replacement);
            assert_eq!(owner.reserved_bytes(), 0);
            assert_eq!(page.reserved_bytes(), 0);
            assert_eq!(wal.reserved_bytes(), 0);
            assert_eq!(wal.retain(batch(), 0).unwrap().request_id, "shared-values");
        }
    }
}
