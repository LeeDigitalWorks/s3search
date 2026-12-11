use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const FORMAT_VERSION: u32 = 1;
pub const MAX_BATCH_BYTES: usize = 1024 * 1024;
pub const MAX_MUTATIONS: usize = 256;
pub const MAX_WAL_BATCHES: usize = 256;
pub const MAX_TAIL_BYTES: u64 = 16 * 1024 * 1024;
pub const MAX_MANIFEST_GENERATIONS: u64 = 256;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[serde(deny_unknown_fields)]
pub struct IndexId {
    pub tenant: String,
    pub index: String,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum Metric {
    Cosine,
    Euclidean,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(deny_unknown_fields)]
pub struct IndexSchema {
    pub version: u32,
    pub dimension: usize,
    pub metric: Metric,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Document {
    pub key: String,
    pub vector: Vec<f32>,
    #[serde(default)]
    pub metadata: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub text: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Mutation {
    Upsert { document: Document },
    Delete { key: String },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct WalBatch {
    pub format_version: u32,
    pub index: IndexId,
    pub schema_version: u32,
    pub request_id: String,
    pub mutations: Vec<Mutation>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(deny_unknown_fields)]
pub struct ObjectRef {
    pub key: String,
    pub sha256: String,
    pub bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(deny_unknown_fields)]
pub struct CommitToken {
    pub first_sequence: u64,
    pub last_sequence: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(deny_unknown_fields)]
pub struct WalRef {
    pub object: ObjectRef,
    pub token: CommitToken,
    pub request_id: String,
    pub digest: String,
    /// Physical slot identity for slot-framed WAL. UUID-WAL omits this field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct WriterToken {
    pub owner: String,
    pub epoch: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(deny_unknown_fields)]
pub struct ManifestRef {
    pub format_version: u32,
    pub generation: u64,
    pub indexed_through: u64,
    pub object: ObjectRef,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(try_from = "SnapshotWire")]
pub struct Snapshot {
    pub wal_floor: u64,
    pub schema: IndexSchema,
    pub cursor: u64,
    pub wal: Vec<WalRef>,
    pub manifest: Option<ManifestRef>,
    /// The authenticated immutable membership selected by native slot control.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot_cut: Option<crate::SlotCutIdentity>,
}

#[derive(Deserialize)]
struct SnapshotWire {
    wal_floor: u64,
    schema: IndexSchema,
    cursor: u64,
    wal: Vec<WalRef>,
    // Unlike Option<ManifestRef>, Value requires an explicitly present field.
    manifest: serde_json::Value,
    #[serde(default)]
    slot_cut: Option<crate::SlotCutIdentity>,
}

impl TryFrom<SnapshotWire> for Snapshot {
    type Error = serde_json::Error;

    fn try_from(value: SnapshotWire) -> Result<Self, Self::Error> {
        let SnapshotWire {
            wal_floor,
            schema,
            cursor,
            wal,
            manifest,
            slot_cut,
        } = value;
        let manifest = serde_json::from_value(manifest)?;
        Ok(Self {
            wal_floor,
            schema,
            cursor,
            wal,
            manifest,
            slot_cut,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VersionedDocument {
    pub sequence: u64,
    pub document: Document,
}

// Lifecycle coordination remains additive. Snapshot frontiers are explicit on the wire.
pub const MAX_JOBS: usize = 64;
pub const MAX_PIN_SLOTS: usize = 128;
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum JobPhase {
    Queued,
    Running,
    Completed,
    Failed,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum JobFailure {
    ResourceRetired,
    GenerationConflict,
    InvalidOutput,
    Dependency,
    Capacity,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct JobBase {
    pub schema: IndexSchema,
    pub cursor: u64,
    pub manifest: Option<ManifestRef>,
    pub expected_generation: u64,
    /// Pins and jobs retain the exact sealed cut, not just a logical cursor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot_cut: Option<crate::SlotCutIdentity>,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct JobClaim {
    pub owner: String,
    pub epoch: u64,
    pub expires_at_ms: u64,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct JobRecord {
    pub job_id: String,
    pub phase: JobPhase,
    pub base: JobBase,
    pub claim: Option<JobClaim>,
    pub completed: Option<ManifestRef>,
    pub failure: Option<JobFailure>,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct JobToken {
    pub index: IndexId,
    pub job_id: String,
    pub owner: String,
    pub epoch: u64,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClaimedJob {
    pub record: JobRecord,
    pub token: JobToken,
    pub snapshot: Snapshot,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PinKind {
    Reader,
    Checkpoint,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PinToken {
    pub index: IndexId,
    pub pin_id: String,
    pub slot: u16,
    pub epoch: u64,
    pub kind: PinKind,
    pub expires_at_ms: u64,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotPin {
    pub token: PinToken,
    pub snapshot: Snapshot,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobView {
    pub record: JobRecord,
    pub snapshot: Option<Snapshot>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LifecycleView {
    pub revision: u64,
    pub pending_tickets: Vec<RetirementTicket>,
    pub current: Snapshot,
    pub retained_manifests: Vec<ManifestRef>,
    pub jobs: Vec<JobView>,
    pub pins: Vec<SnapshotPin>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct RetirementTicket {
    pub next_object: usize,
    pub kind: RetirementKind,
    pub ticket_id: String,
    pub index: IndexId,
    pub revision: u64,
    pub wal_floor: u64,
    pub generations: Vec<u64>,
    pub objects: Vec<ObjectRef>,
    pub completed: bool,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RetirementKind {
    WalCompaction,
    Manifests,
}

/// Permanent internal identity fence. Name reuse always allocates a different ID.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ResourceRetirement {
    pub index: IndexId,
    pub retired_at_ms: u64,
}
