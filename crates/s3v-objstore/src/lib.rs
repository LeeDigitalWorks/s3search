#![forbid(unsafe_code)]
//! Bounded immutable objects and single-object conditional coordination.
//! Encryption and observability remain consumer-owned at the composition boundary.

mod cipher;
mod conditional;
mod error;
pub mod provider_timing;
mod storage;

pub use cipher::{CipherIdentity, ObjectCipher};
pub use conditional::{
    ConditionalAdmissionRejection, ConditionalOperation, ConditionalOperationBudget,
    ConditionalOperationObserver, ConditionalState, Versioned,
};
pub use error::{Error, Result};
pub use storage::{
    AdmissionRefusal, BlobStore, CheckpointDiskCacheLimits, CheckpointDiskCachePolicy,
    HedgeOutcome, ImmutableIoBudget, ImmutableIoWaitOutcome, IoContext, IoOwner, ORPHAN_GRACE,
    ORPHAN_GRACE_MS, ObjectStoreBlob, PreparedBlob, S3Config, StorageObserver, StorageReadObserver,
    VerifiedOrphanProof, bounded_wal_retirement, building_checkpoint_for, cpu_owner_label,
    current_io_owner, fenced_retirement_release, retirement_visit_id, trace_retirement_visit,
    with_checkpoint_build_index, with_fenced_retirement_release, with_io_owner, with_read_io_scope,
    with_snapshot_pending_wait, with_wal_retirement_index,
};
