//! Versioned slot-control and self-contained, uncompacted cut records.
//! These records carry no publication authority without conditional storage
//! and authenticated slot-content verification at the coordinator boundary.
use crate::{
    CommitToken, IndexId, IndexSchema, ManifestRef, ObjectRef, RequestRecord, ResourceRetirement,
    SlotCutIdentity, SlotFence, SlotFrontier, SlotPlan,
};
use serde::{Deserialize, Deserializer, Serialize, de};
use std::fmt;

/// All retirement publishers selecting this control implement post-selection grace.
pub const SLOT_CONTROL_VERSION: u32 = 1;
pub const SEALED_CUT_VERSION: u32 = 1;
pub const MAX_CUT_MEMBERS: usize = 256;
pub const MAX_CONTROL_BYTES: usize = 64 * 1024;
pub const SLOT_CLOSURE_OBSERVATION_VERSION: u32 = 1;
pub const SLOT_RECOVERY_CAPTURE_VERSION: u32 = 1;
/// Recovery archives reference immutable cut bodies instead of repeating the
/// selected cut in every request.
pub const SLOT_RECOVERY_ARCHIVE_VERSION: u32 = 1;
pub const SLOT_RECOVERY_HISTORY_VERSION: u32 = 1;
pub const SLOT_RECOVERY_CAPTURE_PAGE_BYTES: usize = 64 * 1024;
pub const SLOT_RECOVERY_CAPTURE_PAGES: usize = 128;
pub const SLOT_RECOVERY_HISTORY_PAGE_RECORDS: usize = 64;
pub const SLOT_RECOVERY_PROJECTION_VERSION: u32 = 1;
pub const SLOT_RECOVERY_ACTIVE_HOLDS: usize = 64;
pub const SLOT_RECOVERY_HISTORY_ENTRIES: u64 = 4096;
pub const SLOT_RECOVERY_CAPTURE_BYTES: u64 = 8 * 1024 * 1024;
pub const SLOT_RECOVERY_HISTORY_BYTES: u64 = 128 * 1024 * 1024;
pub const SLOT_INVENTORY_PAGE_SIZE: usize = 64;
/// Bounded slot-inventory resource cap supporting up to 1,024 shards per logical index.
pub const SLOT_INVENTORY_MAX_RESOURCES: usize = 1_024;
/// Bounded slot-inventory row cap (256 rows per resource at full shard capacity).
pub const SLOT_INVENTORY_MAX_ROWS: u64 = 262_144;
/// Bounded slot-inventory byte cap (64 KiB per resource at full shard capacity).
pub const SLOT_INVENTORY_MAX_BYTES: u64 = 64 * 1024 * 1024;
pub const SLOT_INVENTORY_TTL_MS: u64 = 30_000;
/// Absolute grace after the latest retained reader lease, retirement, or ticket
/// creation. It covers the 300s lease ceiling, a 30s request tail, 30s clock
/// skew, and one additional millisecond. Deletion never resets this deadline.
pub const RECLAIM_GRACE_MS: u64 = 360_001;

/// Authenticated native-slot resource metadata for a complete inventory.
#[derive(Debug, Default, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SlotInventoryUsage {
    pub rows: u64,
    pub bytes: u64,
}
impl SlotInventoryUsage {
    pub fn valid(&self) -> bool {
        self.rows <= SLOT_INVENTORY_MAX_ROWS && self.bytes <= SLOT_INVENTORY_MAX_BYTES
    }
    /// Charge one visited row and its actual metadata/body read accounting.
    /// Failure leaves the budget unchanged; callers retain the error outcome,
    /// rather than returning a partial inventory or raising the limit.
    pub fn try_charge_scan(&mut self, bytes: u64) -> bool {
        let Some(rows) = self.rows.checked_add(1) else {
            return false;
        };
        let Some(bytes) = self.bytes.checked_add(bytes) else {
            return false;
        };
        if rows > SLOT_INVENTORY_MAX_ROWS || bytes > SLOT_INVENTORY_MAX_BYTES {
            return false;
        }
        self.rows = rows;
        self.bytes = bytes;
        true
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SlotInventoryPage<T> {
    pub items: Vec<T>,
    pub next_after: Option<String>,
    pub usage: SlotInventoryUsage,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SlotInventoryResource {
    pub index: IndexId,
    pub schema: IndexSchema,
    pub cursor: u64,
    pub revision: u64,
    pub retirement: Option<ResourceRetirement>,
    pub quota_enrolled: bool,
    pub encryption_required: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SlotInventoryRequest {
    pub request_id: String,
    pub digest: String,
    pub token: CommitToken,
}
/// Slot-private recovery identity. The serving recovery contract translates
/// this explicitly rather than adding a dependency from commit to serving.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SlotRecoveryHold {
    pub point_id: String,
    pub index: IndexId,
    pub captured_cursor: u64,
    pub captured_revision: u64,
    pub released: bool,
    pub resource_retired: bool,
}

/// One ordered fragment of the serialized capture. The byte count is the
/// plaintext fragment length, independent of any ciphertext representation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SlotRecoveryPage {
    pub object: ObjectRef,
    pub serialized_bytes: u64,
}

/// Immutable descriptor for a paged capture. No restore authority follows from
/// possessing this record; a Root-owned hold is required as well.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SlotRecoveryCaptureManifest {
    pub manifest_version: u32,
    pub index: IndexId,
    pub point_id: String,
    pub source_root: SlotRootIdentity,
    pub serialized_capture_bytes: u64,
    pub pages: Vec<SlotRecoveryPage>,
}

/// A serialized Root observation and the capture's one-revision-later snapshot.
/// `source.lifecycle` remains pre-capture. `snapshot` is the lifecycle revision
/// registered with the Root and must agree with `hold`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SlotRecoveryCapture {
    pub capture_version: u32,
    pub hold: SlotRecoveryHold,
    pub source: SlotClosureObservation,
    pub snapshot: crate::LifecycleView,
}

/// One immutable, bounded page of released hold records. `previous` links to an
/// older complete page when this page rolls over; counters and byte budgets
/// remain cumulative and are revalidated on replay.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SlotRecoveryHistoryPage {
    pub history_version: u32,
    pub index: IndexId,
    pub previous: Option<ObjectRef>,
    pub records: Vec<SlotRecoveryRecord>,
    pub released_entries: u64,
    pub released_bytes: u64,
}

/// A compact Root-owned descriptor. The capture payload is immutable and paged;
/// it is deliberately not embedded in the 1 MiB Root projection.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SlotRecoveryRecord {
    pub hold: SlotRecoveryHold,
    pub source_root: SlotRootIdentity,
    pub archive: ObjectRef,
    /// Exact archived payload bytes before optional application encryption.
    /// Cut bodies referenced by request evidence are separately authenticated,
    /// not counted again as full expanded capture views.
    pub serialized_capture_bytes: u64,
}

/// Only the latest durable-release history descriptor lives in the Root.
/// Released history remains authoritative for replay and accounting, and must
/// not be discarded using terminal ticket/job eviction.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SlotRecoveryProjection {
    pub projection_version: u32,
    pub active: std::collections::BTreeMap<String, SlotRecoveryRecord>,
    pub released_history: Option<ObjectRef>,
    pub history_entries: u64,
    pub history_bytes: u64,
}

/// An authenticated, read-only observation of one selected slot Root.
///
/// This carries no lease or deletion authority. In particular, presence in
/// `requests` is evidence for planning, never permission to retire an object.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SlotClosureObservation {
    pub observation_version: u32,
    pub control: SlotControl,
    pub cut: SealedCut,
    pub lifecycle: crate::LifecycleView,
    pub resource_closed: bool,
    pub requests: Vec<SlotRequestEvidence>,
}

/// Request state paired with the exact authenticated cut proving its receipt.
/// `cut` is required for receipt-bearing decisions. A missing `record` on an
/// excluded member means the conditional request row was definitely absent;
/// read failures are errors and must not be converted into this empty state.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SlotRequestEvidence {
    pub member: CutMember,
    pub record: Option<RequestRecord>,
    pub cut: Option<SealedCut>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct WriterAttempt {
    pub epoch: u64,
    pub owner: String,
    pub attempt_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
pub enum SlotAllocation {
    Vacant {},
    Allocated { writer: WriterAttempt },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SlotControl {
    pub control_version: u32,
    pub index: IndexId,
    pub schema_version: u32,
    pub revision: u64,
    pub allocation: SlotAllocation,
    pub sealed_cut: SlotCutIdentity,
    /// Optional only for the standalone claim harness. The serving slot adapter
    /// requires an immutable Root projection bound to the selected sealed cut.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root: Option<SlotRootIdentity>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SlotRootIdentity {
    pub root_id: String,
    pub revision: u64,
    pub object: ObjectRef,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DataDisposition {
    Included,
    Excluded,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum CutMember {
    Fence {
        object: ObjectRef,
        fence: SlotFence,
    },
    Data {
        object: ObjectRef,
        plan: SlotPlan,
        disposition: DataDisposition,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CutBase {
    pub identity: SlotCutIdentity,
    pub frontier: SlotFrontier,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum CutBody {
    Origin {},
    Sealed {
        publisher: WriterAttempt,
        base: Box<CutBase>,
        #[serde(deserialize_with = "deserialize_members")]
        members: Vec<CutMember>,
        next_sequence: u64,
    },
    /// A checkpoint base plus its exact retained physical observations. The
    /// frontier carries compacted logical history, so recovery need not replay
    /// retired prefix objects or rebuild every predecessor cut.
    Compacted {
        publisher: WriterAttempt,
        base: Box<CutBase>,
        checkpoint: ManifestRef,
        wal_floor: u64,
        frontier: SlotFrontier,
        #[serde(deserialize_with = "deserialize_members")]
        members: Vec<CutMember>,
    },
    /// A bounded observed physical prefix. `admission` is the original cut and
    /// frontier that qualified this publisher's incoming fence, while `base` is
    /// the immediate selected predecessor. Unselected observations need not be
    /// retained, so the explicit frontier records the authenticated endpoint.
    /// The selected Root must still prove dense Included WAL from its WAL floor.
    Observed {
        publisher: WriterAttempt,
        base: Box<CutBase>,
        admission: Box<CutBase>,
        frontier: SlotFrontier,
        #[serde(deserialize_with = "deserialize_members")]
        members: Vec<CutMember>,
    },
    /// Generation-1 bulk-seeded checkpoint base with empty pre-seed WAL and
    /// at most the single nearest-fence anchor from its empty predecessor.
    BulkSeeded {
        publisher: WriterAttempt,
        base: Box<CutBase>,
        checkpoint: ManifestRef,
        wal_floor: u64,
        frontier: SlotFrontier,
        #[serde(deserialize_with = "deserialize_members")]
        members: Vec<CutMember>,
    },
}

/// The cut never contains its own ObjectRef. Its descriptor is held by control.
/// Version 1 deliberately supports only generation-zero, uncompacted history.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SealedCut {
    pub cut_version: u32,
    pub index: IndexId,
    pub schema_version: u32,
    pub cut_id: String,
    pub compaction_generation: u64,
    pub body: CutBody,
}

fn deserialize_members<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<CutMember>, D::Error> {
    struct Members;
    impl<'de> de::Visitor<'de> for Members {
        type Value = Vec<CutMember>;
        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a bounded array of cut members")
        }
        fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let mut members = Vec::new();
            while members.len() < MAX_CUT_MEMBERS {
                match seq.next_element()? {
                    Some(member) => members.push(member),
                    None => return Ok(members),
                }
            }
            if seq.next_element::<de::IgnoredAny>()?.is_some() {
                return Err(de::Error::custom("sealed cut member limit"));
            }
            Ok(members)
        }
    }
    deserializer.deserialize_seq(Members)
}
