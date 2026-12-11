use crate::model::{CommitToken, IndexId, ObjectRef, WalBatch};
use serde::{Deserialize, Serialize};

/// The slot wire format is distinct from WAL and snapshot schema versions.
pub const SLOT_FORMAT_VERSION: u32 = 1;
pub const REQUEST_RECORD_VERSION: u32 = 1;
pub const SLOT_ORDINAL_DIGITS: usize = 20;
pub const MAX_REQUEST_RECORD_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SlotKind {
    Data,
    Fence,
}

/// Physical immutability and reader adjudication require all of these fields.
/// None of them is a resume credential or a publication authorization token.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SlotHeader {
    pub slot_format_version: u32,
    pub index: IndexId,
    pub slot: u64,
    pub kind: SlotKind,
    pub epoch: u64,
    pub owner: String,
    pub attempt_id: String,
}

/// The immutable request plan fixes its slot and logical token before upload.
/// Header.kind is always Data; the codec checks that invariant.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SlotPlan {
    pub header: SlotHeader,
    pub schema_version: u32,
    pub request_id: String,
    pub batch_digest: String,
    pub token: CommitToken,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SlotData {
    pub plan: SlotPlan,
    pub batch: WalBatch,
}

/// Identity plus the actual immutable descriptor for another record's sealed
/// cut. This is not embedded in that cut's own body, so it creates no hash
/// cycle. Deployment still requires current-control and authenticated-content
/// verification; possessing this reference alone grants no authority.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(deny_unknown_fields)]
pub struct SlotCutIdentity {
    pub cut_id: String,
    pub terminal_slot: u64,
    pub compaction_generation: u64,
    pub object: ObjectRef,
}

/// The predecessor and resume evidence attached to a fence. An origin cut uses
/// zero slot/epoch and no nearest attempt. Every field is required on the wire.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SlotFrontier {
    pub cut_id: String,
    pub last_sealed_slot: u64,
    pub next_sequence: u64,
    pub nearest_fence_epoch: u64,
    #[serde(deserialize_with = "required_nearest_attempt")]
    pub nearest_attempt_id: Option<String>,
    pub compaction_generation: u64,
}

// An explicit null denotes origin. Serde otherwise treats an absent Option
// field as null, which would silently accept an incomplete frontier record.
fn required_nearest_attempt<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<String>, D::Error> {
    Option::<String>::deserialize(deserializer)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SlotFence {
    pub header: SlotHeader,
    pub predecessor_frontier: SlotFrontier,
}

/// The outer kind and header kind must agree during validation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(
    tag = "kind",
    content = "record",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum SlotRecord {
    Data(SlotData),
    Fence(SlotFence),
}

/// Conditional request state is stored separately from immutable slot data.
/// Transitioning to Committed requires sealed-control confirmation in the
/// coordinator; merely decoding this record is not that confirmation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
pub enum RequestDecision {
    Planned {
        plan: SlotPlan,
    },
    Committing {
        plan: SlotPlan,
        slot: ObjectRef,
        sealed_cut: SlotCutIdentity,
    },
    Committed {
        plan: SlotPlan,
        slot: ObjectRef,
        sealed_cut: SlotCutIdentity,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct RequestRecord {
    pub request_record_version: u32,
    pub index: IndexId,
    pub request_id: String,
    pub batch_digest: String,
    pub decision: RequestDecision,
}

impl RequestRecord {
    pub fn plan(&self) -> &SlotPlan {
        match &self.decision {
            RequestDecision::Planned { plan }
            | RequestDecision::Committing { plan, .. }
            | RequestDecision::Committed { plan, .. } => plan,
        }
    }
}
