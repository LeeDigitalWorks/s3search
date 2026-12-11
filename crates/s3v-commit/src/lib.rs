//! Atomic durable index-state transitions and conditional object coordination.
//! Consumer-specific quota, history and recovery sidecars remain at the composition boundary.
#![forbid(unsafe_code)]

#[cfg(test)]
mod closed_retirement_tests;
mod error;
mod grouped;
mod object;
#[cfg(test)]
mod object_tests;
mod slot_claim;
mod state;
#[cfg(test)]
mod state_tests;
mod verified;
#[cfg(test)]
mod verified_object_tests;

pub use error::{CommitError, Result};
pub use grouped::encode_queued_group_id;
pub use object::inventory::{
    SlotCutObservation, SlotJobObservation, SlotObjectObservation, SlotPhysicalInventory,
    SlotRecoveryArtifactKind, SlotRecoveryArtifactObservation, SlotRecoveryObservation,
    SlotRequestObservation, SlotRetirementPageObservation, SlotRootObservation,
    SlotTicketObservation,
};
pub use object::{
    Clock, ObjectMetadata, OpenWorkerAction, ReaderPinObserver, ReaderPinOperation, SystemClock,
    WriterTransfer, publication_trace_enabled, trace_publication, with_publication_base_reuse,
};
pub use s3v_format::queued_group::encode_manifest_group_id;
pub use slot_claim::{SlotClaim, SlotClaims, WriterLease};
pub use state::*;
pub use verified::{
    CheckpointRetentionInspector, ClosedRetirementInspector, ClosedRetirementObservation,
    SharedClosedRetirementInspector,
};

pub(crate) const WAL_BATCH_CAPACITY: &str = "committed WAL batch limit";
pub(crate) const WAL_BYTE_CAPACITY: &str = "committed WAL byte limit";
pub const CUT_MEMBER_CAPACITY: &str = "sealed cut membership limit; compaction required";
pub const SLOT_CONTROL_CONTENTION: &str = "slot control contention";
/// The prepared owner turn ended before submitting a control update.
pub const COMPACTION_OWNER_DEADLINE: &str = "compaction owner publication deadline";
pub const MAX_RETIREMENT_OBJECTS: usize = 2048;
pub const MAX_TREE_RETIREMENT_OBJECTS: usize = 64 * MAX_RETIREMENT_OBJECTS;
