//! Pure immutable object layout, scoped identity, and S3SW v1 envelope contracts.
//!
//! This module performs structural validation only. A returned [`Path`] or
//! [`ScopedContext`] is not a deletion, retirement-ticket, encryption-key, or
//! other authorization grant. Existing callers must retain their ticket,
//! lifecycle, key-management, and authorization workflows.

use bytes::Bytes;
use object_store::path::Path;
pub use s3v_proto::MAX_BATCH_BYTES;
use s3v_proto::{IndexId, ObjectRef};
use sha2::{Digest, Sha256};
use std::fmt;
use uuid::Uuid;

pub const MAX_RESOURCE_ID_BYTES: usize = 128;
pub const MAX_OBJECT_KEY_BYTES: usize = 1024;
pub const SHA256_HEX_BYTES: usize = 64;

pub const ENVELOPE_HEADER_BYTES: usize = 16;
pub const MAX_PLAINTEXT_OBJECT_BYTES: usize = MAX_BATCH_BYTES + ENVELOPE_HEADER_BYTES;
pub const MAX_OBJECT_BYTES: usize = MAX_BATCH_BYTES + 8192;
pub const MAX_PLAINTEXT_RANGES: usize = 1024;
const MAGIC: &[u8; 4] = b"S3SW";
const VERSION: u32 = 1;

pub const MAX_CANONICAL_BYTES: u64 = 16 * 1024 * 1024;
pub const MAX_RECORD_PAGES: usize = 32;
pub const MAX_TEXT_CHUNKS: usize = 128;
pub const MAX_ARCHIVE_FILES: usize = 128;
pub const MAX_CLUSTERS: usize = 64;
// Leave room for the manifest, canonical pages and text chunks in one ticket.
pub const MAX_CENTROID_PAGES: usize = 256 - 1 - MAX_RECORD_PAGES - MAX_TEXT_CHUNKS;
pub const MAX_CENTROID_BYTES: u64 = 2 * MAX_CANONICAL_BYTES;
pub const MAX_PACKED_RECORD_PAGES: usize = 1024;
pub const MAX_PACKED_CENTROID_PAGES: usize = 896;
pub const MAX_SCALED_FLAT_CLUSTERS: usize = 2048;
pub const MAX_SCALED_FLAT_DIMENSION: usize = crate::MAX_DIMENSION;
pub const MAX_SCALED_FLAT_PAGES: usize = 1024;
pub const MAX_SCALED_FLAT_BYTES: u64 = MAX_SCALED_FLAT_PAGES as u64 * MAX_BATCH_BYTES as u64;
pub const MAX_SCALED_CENTER_OBJECTS: usize =
    (MAX_SCALED_FLAT_CLUSTERS * MAX_SCALED_FLAT_DIMENSION * size_of::<f64>())
        .div_ceil(MAX_BATCH_BYTES);
pub const MAX_PACKED_CENTROID_BYTES: u64 =
    MAX_PACKED_CENTROID_PAGES as u64 * MAX_BATCH_BYTES as u64;
pub const MAX_PACKED_CANONICAL_BYTES: u64 = MAX_PACKED_RECORD_PAGES as u64 * MAX_BATCH_BYTES as u64;
pub const MAX_TREE_PACKED_RECORD_PAGES: usize = 65_536;
pub const MAX_TREE_CANONICAL_BYTES: u64 =
    MAX_TREE_PACKED_RECORD_PAGES as u64 * MAX_BATCH_BYTES as u64;
pub const MAX_RECORD_DIR_CHUNKS: usize = 128;
pub const MAX_CENTROID_DIR_CHUNKS: usize = 128;
pub const MAX_LEXICAL_PACK_SHARDS: usize = 128;
pub const MAX_HIERARCHICAL_L0_CLUSTERS: usize = 512;
pub const MAX_HIERARCHICAL_L1_PER_L0: usize = 128;
pub const MAX_HIERARCHICAL_L1_PAGES_PER_CLUSTER: usize = 1024;
pub const MAX_HIERARCHICAL_L0_CENTER_OBJECTS: usize =
    (MAX_HIERARCHICAL_L0_CLUSTERS * MAX_SCALED_FLAT_DIMENSION * size_of::<f32>())
        .div_ceil(MAX_BATCH_BYTES);
pub const MAX_HIERARCHICAL_L1_CENTER_OBJECTS: usize =
    (MAX_HIERARCHICAL_L1_PER_L0 * MAX_SCALED_FLAT_DIMENSION * size_of::<f32>())
        .div_ceil(MAX_BATCH_BYTES);
pub const MAX_HIERARCHICAL_TOTAL_PAGES: usize = MAX_TREE_PACKED_RECORD_PAGES;
pub const MAX_L1_DELTA_SEGMENTS: usize = 16;
pub const MAX_L1_DELTA_PAGES_PER_SEGMENT: usize = 256;
pub const MAX_GLOBAL_TREE_SHARD_REP_OBJECTS: usize = 256;

/// Layout failure categories needed by the root storage/error compatibility facade.
///
/// `Unauthorized` means a canonical object key is outside the exact supplied
/// tenant/index prefix. It does not make an authorization decision for a ticket.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LayoutError {
    Invalid(String),
    Corrupt(String),
    Capacity(String),
    Unauthorized,
}

impl fmt::Display for LayoutError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) | Self::Corrupt(message) | Self::Capacity(message) => {
                formatter.write_str(message)
            }
            Self::Unauthorized => formatter.write_str("authorization denied"),
        }
    }
}

impl std::error::Error for LayoutError {}

fn invalid(message: &'static str) -> LayoutError {
    LayoutError::Invalid(message.into())
}

fn corrupt(message: &'static str) -> LayoutError {
    LayoutError::Corrupt(message.into())
}

/// Validate one resource/request ID using the root query wrapper's exact rules.
pub fn validate_resource_id(value: &str) -> Result<(), LayoutError> {
    s3v_filter::validate_key(value).map_err(|error| LayoutError::Invalid(error.as_str().into()))?;
    if value.len() > MAX_RESOURCE_ID_BYTES {
        return Err(invalid("resource/request id exceeds 128 bytes"));
    }
    Ok(())
}

/// Accept bounded self-describing wide groups for physical writes. Tenant,
/// writer and HTTP member identifiers retain their ordinary resource bounds.
pub fn validate_write_id(value: &str) -> Result<(), LayoutError> {
    if value.starts_with(crate::queued_group::MANIFEST_GROUP_PREFIX) {
        if crate::queued_group::is_manifest_group_id(value) {
            return Ok(());
        }
        return Err(invalid("invalid manifest group request id"));
    }
    if value.len() > MAX_RESOURCE_ID_BYTES && crate::queued_group::decode(value).is_some() {
        return Ok(());
    }
    validate_resource_id(value)
}

/// Match `query::validate_id`, including tenant-before-index error precedence.
pub fn validate_index_id(id: &IndexId) -> Result<(), LayoutError> {
    validate_resource_id(&id.tenant)?;
    validate_resource_id(&id.index)
}

fn canonical_roundtrip(key: &str, path: Path) -> Result<Path, LayoutError> {
    if path.as_ref() != key {
        return Err(invalid("object key must be canonical"));
    }
    Ok(path)
}

fn validate_key_path_only(key: &str) -> Result<(), LayoutError> {
    if key.is_empty()
        || key.len() > MAX_OBJECT_KEY_BYTES
        || key.starts_with('/')
        || key.ends_with('/')
        || key
            .split('/')
            .any(|segment| segment.is_empty() || segment == "." || segment == "..")
        || key
            .bytes()
            .any(|byte| byte.is_ascii_control() || byte == b'\\')
    {
        return Err(invalid("invalid immutable object key"));
    }
    if key
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'/'))
    {
        return Ok(());
    }
    let path = Path::parse(key).map_err(|_| invalid("invalid immutable object key"))?;
    canonical_roundtrip(key, path)?;
    Ok(())
}

/// Validate an immutable key with the pinned `object_store` parser and canonical roundtrip.
///
/// The provider parser deliberately remains authoritative for UTF-8 and percent
/// sequences. The prechecks retain the original backslash/control/size grammar.
pub fn checked_path(key: &str) -> Result<Path, LayoutError> {
    if key.is_empty()
        || key.len() > MAX_OBJECT_KEY_BYTES
        || key.starts_with('/')
        || key.ends_with('/')
        || key
            .split('/')
            .any(|segment| segment.is_empty() || segment == "." || segment == "..")
        || key
            .bytes()
            .any(|byte| byte.is_ascii_control() || byte == b'\\')
    {
        return Err(invalid("invalid immutable object key"));
    }
    let path = Path::parse(key).map_err(|_| invalid("invalid immutable object key"))?;
    canonical_roundtrip(key, path)
}

pub(crate) fn canonical_uuid(value: &str) -> bool {
    Uuid::parse_str(value).ok().is_some_and(|uuid| {
        let mut buf = [0_u8; uuid::fmt::Hyphenated::LENGTH];
        uuid.as_hyphenated().encode_lower(&mut buf) == value
    })
}

fn canonical_number(value: &str, limit: usize) -> bool {
    !value.is_empty()
        && (value == "0" || (!value.starts_with('0') && value.bytes().all(|b| b.is_ascii_digit())))
        && value.parse::<usize>().is_ok_and(|number| number < limit)
}

fn split_fixed<const N: usize>(value: &str) -> Option<([&str; N], usize)> {
    let mut out = [""; N];
    let mut count = 0;
    for part in value.split('/') {
        if count >= N {
            return None;
        }
        out[count] = part;
        count += 1;
    }
    Some((out, count))
}

pub fn valid_sha256(value: &str) -> bool {
    value.len() == SHA256_HEX_BYTES
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn valid_scoped_relative_key(relative: &str) -> bool {
    let Some((parts, len)) = split_fixed::<8>(relative) else {
        return false;
    };
    match &parts[..len] {
        ["wal", uuid] => canonical_uuid(uuid),
        ["wal", "slots", ordinal] => canonical_slot_ordinal(ordinal).is_some(),
        ["slot-cuts", terminal_slot, cut] => {
            (*terminal_slot == "origin" || canonical_slot_ordinal(terminal_slot).is_some())
                && canonical_uuid(cut)
        }
        ["slot-roots", revision, root_id] => {
            canonical_root_revision(revision) && canonical_uuid(root_id)
        }
        // Recognition here is only path scope. "SlotRecovery" records and the
        // Root CAS decide retention; a valid path alone authorizes no deletion.
        ["slot-recovery", "captures" | "history" | "pages", digest] => valid_sha256(digest),
        ["slot-jobs" | "slot-tickets" | "slot-retirements", digest] => valid_sha256(digest),
        ["checkpoints", uuid, "manifest"] => canonical_uuid(uuid),
        ["checkpoints", uuid, "records", page] => {
            canonical_uuid(uuid) && canonical_number(page, MAX_RECORD_PAGES)
        }
        ["checkpoints", uuid, "candidate-bundles", page] => {
            canonical_uuid(uuid) && canonical_number(page, MAX_PACKED_CENTROID_PAGES)
        }
        ["checkpoints", uuid, "packed-records", page] => {
            canonical_uuid(uuid) && canonical_number(page, MAX_TREE_PACKED_RECORD_PAGES)
        }
        ["checkpoints", uuid, "record-dir", chunk] => {
            canonical_uuid(uuid) && canonical_number(chunk, MAX_RECORD_DIR_CHUNKS)
        }
        ["checkpoints", uuid, "centroid-dir", chunk] => {
            canonical_uuid(uuid) && canonical_number(chunk, MAX_CENTROID_DIR_CHUNKS)
        }
        ["checkpoints", uuid, "l0-centers", page] => {
            canonical_uuid(uuid) && canonical_number(page, MAX_HIERARCHICAL_L0_CENTER_OBJECTS)
        }
        ["checkpoints", uuid, "l0-filter-hints"] => canonical_uuid(uuid),
        ["checkpoints", uuid, "l1-dir" | "l1-filters", l0] => {
            canonical_uuid(uuid) && canonical_number(l0, MAX_HIERARCHICAL_L0_CLUSTERS)
        }
        ["checkpoints", uuid, "l1-centers", l0, page] => {
            canonical_uuid(uuid)
                && canonical_number(l0, MAX_HIERARCHICAL_L0_CLUSTERS)
                && canonical_number(page, MAX_HIERARCHICAL_L1_CENTER_OBJECTS)
        }
        [
            "checkpoints",
            uuid,
            "l1-postings" | "l1-rerank",
            l0,
            l1,
            page,
        ] => {
            canonical_uuid(uuid)
                && canonical_number(l0, MAX_HIERARCHICAL_L0_CLUSTERS)
                && canonical_number(l1, MAX_HIERARCHICAL_L1_PER_L0)
                && canonical_number(page, MAX_HIERARCHICAL_L1_PAGES_PER_CLUSTER)
        }
        ["checkpoints", uuid, "scaled-centers", page] => {
            canonical_uuid(uuid) && canonical_number(page, MAX_SCALED_CENTER_OBJECTS)
        }
        [
            "checkpoints",
            uuid,
            "scaled-postings" | "scaled-rerank",
            cluster,
            page,
        ] => {
            canonical_uuid(uuid)
                && canonical_number(cluster, MAX_SCALED_FLAT_CLUSTERS)
                && canonical_number(page, MAX_SCALED_FLAT_PAGES)
        }
        ["checkpoints", uuid, "centroids", cluster, page] => {
            canonical_uuid(uuid)
                && canonical_number(cluster, MAX_CLUSTERS)
                && canonical_number(page, MAX_CENTROID_PAGES)
        }
        [
            "checkpoints",
            uuid,
            "packed-centroids" | "compact-centroids" | "centroid-rerank",
            cluster,
            page,
        ] => {
            canonical_uuid(uuid)
                && canonical_number(cluster, MAX_CLUSTERS)
                && canonical_number(page, MAX_PACKED_CENTROID_PAGES)
        }
        ["checkpoints", uuid, "text", file, chunk] => {
            canonical_uuid(uuid)
                && canonical_number(file, MAX_ARCHIVE_FILES)
                && canonical_number(chunk, MAX_TEXT_CHUNKS)
        }
        ["checkpoints", uuid, "lexical", "members"] => canonical_uuid(uuid),
        ["checkpoints", uuid, "lexical", "members", chunk] => {
            canonical_uuid(uuid) && canonical_number(chunk, MAX_TEXT_CHUNKS)
        }
        ["checkpoints", uuid, "lexical", "files", file, chunk] => {
            canonical_uuid(uuid)
                && canonical_number(file, MAX_ARCHIVE_FILES)
                && canonical_number(chunk, MAX_TEXT_CHUNKS)
        }
        ["checkpoints", uuid, "lexical", "packs", shard, "members"] => {
            canonical_uuid(uuid) && canonical_number(shard, MAX_LEXICAL_PACK_SHARDS)
        }
        [
            "checkpoints",
            uuid,
            "lexical",
            "packs",
            shard,
            "members",
            chunk,
        ] => {
            canonical_uuid(uuid)
                && canonical_number(shard, MAX_LEXICAL_PACK_SHARDS)
                && canonical_number(chunk, MAX_TEXT_CHUNKS)
        }
        [
            "checkpoints",
            uuid,
            "lexical",
            "packs",
            shard,
            "files",
            file,
            chunk,
        ] => {
            canonical_uuid(uuid)
                && canonical_number(shard, MAX_LEXICAL_PACK_SHARDS)
                && canonical_number(file, MAX_ARCHIVE_FILES)
                && canonical_number(chunk, MAX_TEXT_CHUNKS)
        }
        ["checkpoints", uuid, "l1-deltas", segment, "records", page] => {
            canonical_uuid(uuid)
                && canonical_number(segment, MAX_L1_DELTA_SEGMENTS)
                && canonical_number(page, MAX_L1_DELTA_PAGES_PER_SEGMENT)
        }
        ["checkpoints", uuid, "l1-deltas", segment, "tombstones"] => {
            canonical_uuid(uuid) && canonical_number(segment, MAX_L1_DELTA_SEGMENTS)
        }
        _ => false,
    }
}

/// Validate one immutable object reference for the exact tenant/index scope.
///
/// This is the pure equivalent of root `storage::deletion_path`. Its successful
/// result carries no retirement authority; a valid ticket and lifecycle ordering
/// remain mandatory in the root caller. Error precedence is intentional:
/// index ID, canonical path, cross-scope `Unauthorized`, then grammar/reference.
pub fn scoped_retirement_path(id: &IndexId, reference: &ObjectRef) -> Result<Path, LayoutError> {
    validate_index_id(id)?;
    let path = checked_path(&reference.key)?;
    let relative = reference
        .key
        .strip_prefix("v1/tenants/")
        .and_then(|s| s.strip_prefix(id.tenant.as_str()))
        .and_then(|s| s.strip_prefix("/indexes/"))
        .and_then(|s| s.strip_prefix(id.index.as_str()))
        .and_then(|s| s.strip_prefix('/'))
        .ok_or(LayoutError::Unauthorized)?;
    let valid = valid_scoped_relative_key(relative);
    if !valid
        || reference.bytes < ENVELOPE_HEADER_BYTES as u64
        || reference.bytes > MAX_OBJECT_BYTES as u64
        || !valid_sha256(&reference.sha256)
    {
        return Err(invalid("invalid scoped retirement object reference"));
    }
    Ok(path)
}

/// Zero-allocation equivalent of [`KeyContext::validate`](../../s3search/crypto/struct.KeyContext.html)
/// for envelope encryption/decryption validation, preserving exact error precedence.
pub fn validate_encryption_object_key(id: &IndexId, key: &str) -> Result<(), LayoutError> {
    if valid_coordination_context(id, key) {
        return Ok(());
    }
    if let Some((tenant, logical_index)) = global_read_tree_key_scope(key)
        .or_else(|| group_directory_key_scope(key))
        .or_else(|| snapshot_freshness_key_scope(key))
        .or_else(|| rebalance_idempotency_key_scope(key))
    {
        validate_key_path_only(key)?;
        if tenant == id.tenant && logical_index == id.index {
            return Ok(());
        }
        return Err(LayoutError::Unauthorized);
    }
    validate_index_id(id)?;
    validate_key_path_only(key)?;
    let relative = key
        .strip_prefix("v1/tenants/")
        .and_then(|s| s.strip_prefix(id.tenant.as_str()))
        .and_then(|s| s.strip_prefix("/indexes/"))
        .and_then(|s| s.strip_prefix(id.index.as_str()))
        .and_then(|s| s.strip_prefix('/'))
        .ok_or(LayoutError::Unauthorized)?;
    if !valid_scoped_relative_key(relative) {
        return Err(invalid("invalid scoped retirement object reference"));
    }
    Ok(())
}

/// The scoped identity bound into encryption recipes and envelope authentication.
/// This plain descriptor is not a key-management or deletion authorization token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopedContext {
    pub index: IndexId,
    pub object_key: String,
}

/// Match root `storage::encryption_context` without adding retirement-family checks.
pub fn encryption_context(key: &str) -> Result<ScopedContext, LayoutError> {
    checked_path(key)?;
    let components: Vec<_> = key.split('/').collect();
    let valid = components.len() >= 2
        && components[0] == "v1"
        && components[1] == "tenants"
        && ((components.len() >= 7 && components[3] == "indexes")
            || (components.len() >= 6
                && components[3] == "global-trees"
                && valid_global_read_tree_key(key))
            || (components.len() >= 6
                && components[3] == "group-directories"
                && valid_group_directory_key(key)));
    if !valid {
        return Err(invalid("encrypted object requires a scoped logical key"));
    }
    let index = IndexId {
        tenant: components[2].into(),
        index: components[4].into(),
    };
    validate_index_id(&index)?;
    Ok(ScopedContext {
        index,
        object_key: key.into(),
    })
}

fn coordination_component(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_RESOURCE_ID_BYTES
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
}

/// Existing conditional-state namespace validation and error reason.
pub fn validate_coordination_namespace(namespace: &str) -> Result<(), LayoutError> {
    if !coordination_component(namespace) {
        return Err(invalid("invalid object coordination namespace"));
    }
    Ok(())
}

/// Typed spelling of supported conditional object kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CoordinationKind {
    Head,
    Catalog,
    Probe,
    Requests,
    SlotControl,
    WriterLease,
}

impl CoordinationKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Head => "head",
            Self::Catalog => "catalog",
            Self::Probe => "probe",
            Self::Requests => "requests",
            Self::SlotControl => "slot-control",
            Self::WriterLease => "writer-lease",
        }
    }

    /// Parse only the known durable path spellings; unknown kinds are not paths.
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "head" => Some(Self::Head),
            "catalog" => Some(Self::Catalog),
            "probe" => Some(Self::Probe),
            "requests" => Some(Self::Requests),
            "slot-control" => Some(Self::SlotControl),
            "writer-lease" => Some(Self::WriterLease),
            _ => None,
        }
    }
}

/// Match root `storage::conditional::valid_context` without constructing a descriptor.
pub fn valid_coordination_context(id: &IndexId, object_key: &str) -> bool {
    if validate_index_id(id).is_err() || validate_key_path_only(object_key).is_err() {
        return false;
    }
    let Some((parts, len)) = split_fixed::<8>(object_key) else {
        return false;
    };
    match &parts[..len] {
        [
            "s3search-coordination",
            "v1",
            namespace,
            tenant,
            kind,
            index,
        ] if CoordinationKind::parse(kind) != Some(CoordinationKind::Requests) => {
            coordination_component(namespace)
                && *tenant == id.tenant
                && *index == id.index
                && CoordinationKind::parse(kind).is_some()
        }
        [
            "s3search-coordination",
            "v1",
            namespace,
            tenant,
            "requests" | "request-members",
            index,
            digest,
        ] => {
            coordination_component(namespace)
                && *tenant == id.tenant
                && *index == id.index
                && valid_sha256(digest)
        }
        _ => false,
    }
}

/// Construct the exact head/catalog/probe path used by conditional state.
/// Unknown identities retain `invalid object coordination identity`; constructor
/// validation is separate from any ticket or conditional-write authorization.
pub fn coordination_context(
    namespace: &str,
    id: &IndexId,
    kind: CoordinationKind,
) -> Result<ScopedContext, LayoutError> {
    let object_key = format!(
        "s3search-coordination/v1/{}/{}/{}/{}",
        namespace,
        id.tenant,
        kind.as_str(),
        id.index
    );
    if !valid_coordination_context(id, &object_key) {
        return Err(invalid("invalid object coordination identity"));
    }
    Ok(ScopedContext {
        index: id.clone(),
        object_key,
    })
}

/// Every recognized immutable checkpoint child family and its ordinal meaning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CheckpointObject {
    Manifest,
    Records {
        page: usize,
    },
    CandidateBundles {
        page: usize,
    },
    PackedRecords {
        page: usize,
    },
    Centroids {
        cluster: usize,
        page: usize,
    },
    PackedCentroids {
        cluster: usize,
        page: usize,
    },
    ScaledCenters {
        page: usize,
    },
    ScaledPostings {
        cluster: usize,
        page: usize,
    },
    ScaledRerank {
        cluster: usize,
        page: usize,
    },
    CompactCentroids {
        cluster: usize,
        page: usize,
    },
    CentroidRerank {
        cluster: usize,
        page: usize,
    },
    Text {
        file: usize,
        chunk: usize,
    },
    RecordDir {
        chunk: usize,
    },
    CentroidDir {
        chunk: usize,
    },
    LexicalPackMembers {
        shard: usize,
    },
    LexicalPackMembersChunk {
        shard: usize,
        chunk: usize,
    },
    LexicalPackFile {
        shard: usize,
        file: usize,
        chunk: usize,
    },
    L0Centers {
        page: usize,
    },
    L1Dir {
        l0: usize,
    },
    L1Filters {
        l0: usize,
    },
    L1Centers {
        l0: usize,
        page: usize,
    },
    L1Postings {
        l0: usize,
        l1: usize,
        page: usize,
    },
    L1Rerank {
        l0: usize,
        l1: usize,
        page: usize,
    },
    L1DeltaRecords {
        segment: usize,
        page: usize,
    },
    L1DeltaTombstones {
        segment: usize,
    },
}

/// Format a scoped WAL key for a UUID selected by the root writer.
pub fn wal_key(id: &IndexId, wal: Uuid) -> Result<String, LayoutError> {
    validate_index_id(id)?;
    let key = format!("v1/tenants/{}/indexes/{}/wal/{}", id.tenant, id.index, wal);
    checked_path(&key)?;
    Ok(key)
}

// Slot-layout primitives. Constructing a path grants no publication or
// deletion authority. Actual immutable content and current control still need
// verification by the configured caller.

fn canonical_slot_ordinal(value: &str) -> Option<u64> {
    if value.len() != s3v_proto::SLOT_ORDINAL_DIGITS
        || !value.bytes().all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    let ordinal = value.parse::<u64>().ok()?;
    (ordinal > 0 && format!("{ordinal:020}") == value).then_some(ordinal)
}

fn canonical_root_revision(value: &str) -> bool {
    value
        .parse::<u64>()
        .ok()
        .is_some_and(|revision| format!("{revision:020}") == value)
}

/// Construct and validate a fixed-width physical slot key.
pub fn slot_key(id: &IndexId, slot: u64) -> Result<String, LayoutError> {
    validate_index_id(id)?;
    if slot == 0 {
        return Err(invalid("slot ordinal must be positive"));
    }
    let key = format!(
        "v1/tenants/{}/indexes/{}/wal/slots/{slot:020}",
        id.tenant, id.index
    );
    checked_path(&key)?;
    Ok(key)
}

/// Parse only a canonical positive, fixed-width slot ordinal in its exact scope.
pub fn slot_ordinal(id: &IndexId, object_key: &str) -> Result<u64, LayoutError> {
    validate_index_id(id)?;
    checked_path(object_key)?;
    let prefix = format!("v1/tenants/{}/indexes/{}/wal/slots/", id.tenant, id.index);
    let suffix = object_key
        .strip_prefix(&prefix)
        .ok_or(LayoutError::Unauthorized)?;
    canonical_slot_ordinal(suffix).ok_or_else(|| invalid("invalid slot ordinal or canonical path"))
}

/// Construct an immutable descriptor path for a sealed cut. The caller must
/// separately validate its actual ObjectRef and authenticated contents.
pub fn slot_cut_key(id: &IndexId, cut: &s3v_proto::SlotCutIdentity) -> Result<String, LayoutError> {
    slot_cut_object_key(id, cut.terminal_slot, &cut.cut_id)
}

/// Construct a positive cut key before its ObjectRef exists (no self-hash).
pub fn slot_cut_object_key(
    id: &IndexId,
    terminal_slot: u64,
    cut_id: &str,
) -> Result<String, LayoutError> {
    validate_index_id(id)?;
    if terminal_slot == 0 || !canonical_uuid(cut_id) {
        return Err(invalid("invalid sealed-cut identity"));
    }
    let key = format!(
        "v1/tenants/{}/indexes/{}/slot-cuts/{:020}/{}",
        id.tenant, id.index, terminal_slot, cut_id
    );
    checked_path(&key)?;
    Ok(key)
}

/// Address bounded terminal lifecycle receipts independently of the selected
/// aggregate root. These paths do not themselves grant replay or deletion
/// authority; the stored record and its selected root are both checked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotArchiveKind {
    Job,
    Ticket,
    RecoveryCapture,
    RecoveryPage,
    RecoveryHistory,
}

/// Address immutable retirement evidence by its canonical plaintext digest.
pub fn retirement_page_key(id: &IndexId, digest: &str) -> Result<String, LayoutError> {
    validate_index_id(id)?;
    if !valid_sha256(digest) {
        return Err(invalid("invalid retirement page digest"));
    }
    let key = format!(
        "v1/tenants/{}/indexes/{}/slot-retirements/{digest}",
        id.tenant, id.index
    );
    checked_path(&key)?;
    Ok(key)
}

pub fn validate_recovery_point_id(point_id: &str) -> Result<(), LayoutError> {
    if canonical_uuid(point_id) {
        Ok(())
    } else {
        Err(invalid("recovery point ID must be a canonical UUID"))
    }
}

pub fn recovery_capture_identity(point_id: &str, root_id: &str) -> Result<String, LayoutError> {
    validate_recovery_point_id(point_id)?;
    if !canonical_uuid(root_id) {
        return Err(invalid("invalid recovery capture identity"));
    }
    Ok(format!("{point_id}/{root_id}"))
}

pub fn recovery_capture_page_identity(
    point_id: &str,
    root_id: &str,
    ordinal: usize,
) -> Result<String, LayoutError> {
    if !(1..=s3v_proto::SLOT_RECOVERY_CAPTURE_PAGES).contains(&ordinal) {
        return Err(invalid("invalid recovery capture page ordinal"));
    }
    Ok(format!(
        "{}/{ordinal}",
        recovery_capture_identity(point_id, root_id)?
    ))
}

pub fn slot_archive_path(
    id: &IndexId,
    kind: SlotArchiveKind,
    identity: &str,
) -> Result<ScopedContext, LayoutError> {
    validate_index_id(id)?;
    match kind {
        SlotArchiveKind::Job => validate_resource_id(identity)?,
        SlotArchiveKind::Ticket if canonical_uuid(identity) => {}
        SlotArchiveKind::Ticket => return Err(invalid("invalid ticket archive identity")),
        SlotArchiveKind::RecoveryCapture => {
            let mut parts = identity.split('/');
            let valid = match (parts.next(), parts.next(), parts.next()) {
                (Some(point), Some(root), None) => {
                    recovery_capture_identity(point, root)? == identity
                }
                _ => false,
            };
            if !valid {
                return Err(invalid("invalid recovery capture identity"));
            }
        }
        SlotArchiveKind::RecoveryPage => {
            let mut parts = identity.split('/');
            let valid = match (parts.next(), parts.next(), parts.next(), parts.next()) {
                (Some(point), Some(root), Some(page), None) => {
                    let Ok(ordinal) = page.parse::<usize>() else {
                        return Err(invalid("invalid recovery page ordinal"));
                    };
                    recovery_capture_page_identity(point, root, ordinal)? == identity
                }
                _ => false,
            };
            if !valid {
                return Err(invalid("invalid recovery page identity"));
            }
        }
        SlotArchiveKind::RecoveryHistory => {
            if identity.parse::<u64>().ok().is_none_or(|count| {
                count == 0
                    || count > s3v_proto::SLOT_RECOVERY_HISTORY_ENTRIES
                    || count.to_string() != identity
            }) {
                return Err(invalid("invalid recovery history identity"));
            }
        }
    }
    let family = match kind {
        SlotArchiveKind::Job => "slot-jobs",
        SlotArchiveKind::Ticket => "slot-tickets",
        SlotArchiveKind::RecoveryCapture => "slot-recovery/captures",
        SlotArchiveKind::RecoveryPage => "slot-recovery/pages",
        SlotArchiveKind::RecoveryHistory => "slot-recovery/history",
    };
    let object_key = format!(
        "v1/tenants/{}/indexes/{}/{}/{}",
        id.tenant,
        id.index,
        family,
        checksum(identity.as_bytes())
    );
    checked_path(&object_key)?;
    Ok(ScopedContext {
        index: id.clone(),
        object_key,
    })
}

/// Scoped physical families for bounded recovery discovery. Listing these
/// prefixes does not establish publication or deletion authority.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotObjectFamily {
    Roots,
    Cuts,
    Slots,
    Jobs,
    Tickets,
    Retirements,
    Recovery,
}

/// Return a canonical listing prefix; unlike an object key, it ends in `/`.
pub fn slot_object_prefix(id: &IndexId, family: SlotObjectFamily) -> Result<String, LayoutError> {
    validate_index_id(id)?;
    let family = match family {
        SlotObjectFamily::Roots => "slot-roots",
        SlotObjectFamily::Cuts => "slot-cuts",
        SlotObjectFamily::Slots => "wal/slots",
        SlotObjectFamily::Jobs => "slot-jobs",
        SlotObjectFamily::Tickets => "slot-tickets",
        SlotObjectFamily::Retirements => "slot-retirements",
        SlotObjectFamily::Recovery => "slot-recovery",
    };
    let base = format!("v1/tenants/{}/indexes/{}/{family}", id.tenant, id.index);
    checked_path(&base)?;
    Ok(format!("{base}/"))
}

/// Immutable lifecycle projection selected by slot control. This is scoped
/// metadata, not a second mutable WAL/head authority.
pub fn slot_root_key(
    id: &IndexId,
    root: &s3v_proto::SlotRootIdentity,
) -> Result<String, LayoutError> {
    validate_index_id(id)?;
    if !canonical_uuid(&root.root_id) {
        return Err(invalid("invalid slot-root identity"));
    }
    let key = format!(
        "v1/tenants/{}/indexes/{}/slot-roots/{:020}/{}",
        id.tenant, id.index, root.revision, root.root_id
    );
    checked_path(&key)?;
    Ok(key)
}

/// Origin is an explicit immutable object, never physical WAL slot zero.
pub fn origin_cut_key(id: &IndexId, cut_id: &str) -> Result<String, LayoutError> {
    validate_index_id(id)?;
    if !canonical_uuid(cut_id) {
        return Err(invalid("invalid origin-cut identity"));
    }
    let key = format!(
        "v1/tenants/{}/indexes/{}/slot-cuts/origin/{cut_id}",
        id.tenant, id.index
    );
    checked_path(&key)?;
    Ok(key)
}

/// A conditional request-decision path derived from the validated full request
/// ID. The record repeats that full ID to detect and compare hash collisions.
pub fn request_coordination_context(
    namespace: &str,
    id: &IndexId,
    request_id: &str,
) -> Result<ScopedContext, LayoutError> {
    request_context(namespace, id, "requests", request_id)
}

/// Address a group's member locator independently from the physical receipt.
pub fn request_member_context(
    namespace: &str,
    id: &IndexId,
    request_id: &str,
) -> Result<ScopedContext, LayoutError> {
    request_context(namespace, id, "request-members", request_id)
}

fn request_context(
    namespace: &str,
    id: &IndexId,
    family: &str,
    request_id: &str,
) -> Result<ScopedContext, LayoutError> {
    validate_coordination_namespace(namespace)?;
    validate_index_id(id)?;
    if family == "requests" {
        validate_write_id(request_id)?;
    } else {
        validate_resource_id(request_id)?;
    }
    let digest = checksum(request_id.as_bytes());
    let object_key = format!(
        "s3search-coordination/v1/{namespace}/{}/{family}/{}/{digest}",
        id.tenant, id.index
    );
    checked_path(&object_key)?;
    if !valid_coordination_context(id, &object_key) {
        return Err(invalid("invalid request coordination identity"));
    }
    Ok(ScopedContext {
        index: id.clone(),
        object_key,
    })
}

/// Format a checkpoint prefix for a UUID selected by root checkpoint planning.
pub fn checkpoint_prefix(id: &IndexId, checkpoint: Uuid) -> Result<String, LayoutError> {
    validate_index_id(id)?;
    let prefix = format!(
        "v1/tenants/{}/indexes/{}/checkpoints/{}",
        id.tenant, id.index, checkpoint
    );
    checked_path(&format!("{prefix}/manifest"))?;
    Ok(prefix)
}

/// Preserve root planning's externally supplied checkpoint-prefix validation.
pub fn validate_checkpoint_prefix(id: &IndexId, prefix: &str) -> Result<(), LayoutError> {
    validate_index_id(id)?;
    let base = format!("v1/tenants/{}/indexes/{}/checkpoints/", id.tenant, id.index);
    let valid = prefix.strip_prefix(&base).is_some_and(canonical_uuid)
        && checked_path(&format!("{prefix}/manifest")).is_ok();
    if !valid {
        return Err(invalid("checkpoint prefix"));
    }
    Ok(())
}

fn checkpoint_ordinal(value: usize, limit: usize) -> Result<(), LayoutError> {
    if value >= limit {
        return Err(invalid("invalid checkpoint child ordinal"));
    }
    Ok(())
}

/// Construct one canonical child key without selecting a checkpoint or doing I/O.
pub fn checkpoint_object_key(
    id: &IndexId,
    checkpoint: Uuid,
    object: CheckpointObject,
) -> Result<String, LayoutError> {
    let suffix = match object {
        CheckpointObject::Manifest => "manifest".into(),
        CheckpointObject::Records { page } => {
            checkpoint_ordinal(page, MAX_RECORD_PAGES)?;
            format!("records/{page}")
        }
        CheckpointObject::CandidateBundles { page } => {
            checkpoint_ordinal(page, MAX_PACKED_CENTROID_PAGES)?;
            format!("candidate-bundles/{page}")
        }
        CheckpointObject::PackedRecords { page } => {
            checkpoint_ordinal(page, MAX_TREE_PACKED_RECORD_PAGES)?;
            format!("packed-records/{page}")
        }
        CheckpointObject::Centroids { cluster, page } => {
            checkpoint_ordinal(cluster, MAX_CLUSTERS)?;
            checkpoint_ordinal(page, MAX_CENTROID_PAGES)?;
            format!("centroids/{cluster}/{page}")
        }
        CheckpointObject::PackedCentroids { cluster, page } => {
            checkpoint_ordinal(cluster, MAX_CLUSTERS)?;
            checkpoint_ordinal(page, MAX_PACKED_CENTROID_PAGES)?;
            format!("packed-centroids/{cluster}/{page}")
        }
        CheckpointObject::ScaledCenters { page } => {
            checkpoint_ordinal(page, MAX_SCALED_CENTER_OBJECTS)?;
            format!("scaled-centers/{page}")
        }
        CheckpointObject::ScaledPostings { cluster, page } => {
            checkpoint_ordinal(cluster, MAX_SCALED_FLAT_CLUSTERS)?;
            checkpoint_ordinal(page, MAX_SCALED_FLAT_PAGES)?;
            format!("scaled-postings/{cluster}/{page}")
        }
        CheckpointObject::ScaledRerank { cluster, page } => {
            checkpoint_ordinal(cluster, MAX_SCALED_FLAT_CLUSTERS)?;
            checkpoint_ordinal(page, MAX_SCALED_FLAT_PAGES)?;
            format!("scaled-rerank/{cluster}/{page}")
        }
        CheckpointObject::CompactCentroids { cluster, page } => {
            checkpoint_ordinal(cluster, MAX_CLUSTERS)?;
            checkpoint_ordinal(page, MAX_PACKED_CENTROID_PAGES)?;
            format!("compact-centroids/{cluster}/{page}")
        }
        CheckpointObject::CentroidRerank { cluster, page } => {
            checkpoint_ordinal(cluster, MAX_CLUSTERS)?;
            checkpoint_ordinal(page, MAX_PACKED_CENTROID_PAGES)?;
            format!("centroid-rerank/{cluster}/{page}")
        }
        CheckpointObject::Text { file, chunk } => {
            checkpoint_ordinal(file, MAX_ARCHIVE_FILES)?;
            checkpoint_ordinal(chunk, MAX_TEXT_CHUNKS)?;
            format!("text/{file}/{chunk}")
        }
        CheckpointObject::RecordDir { chunk } => {
            checkpoint_ordinal(chunk, MAX_RECORD_DIR_CHUNKS)?;
            format!("record-dir/{chunk}")
        }
        CheckpointObject::CentroidDir { chunk } => {
            checkpoint_ordinal(chunk, MAX_CENTROID_DIR_CHUNKS)?;
            format!("centroid-dir/{chunk}")
        }
        CheckpointObject::LexicalPackMembers { shard } => {
            checkpoint_ordinal(shard, MAX_LEXICAL_PACK_SHARDS)?;
            format!("lexical/packs/{shard}/members")
        }
        CheckpointObject::LexicalPackMembersChunk { shard, chunk } => {
            checkpoint_ordinal(shard, MAX_LEXICAL_PACK_SHARDS)?;
            checkpoint_ordinal(chunk, MAX_TEXT_CHUNKS)?;
            format!("lexical/packs/{shard}/members/{chunk}")
        }
        CheckpointObject::LexicalPackFile { shard, file, chunk } => {
            checkpoint_ordinal(shard, MAX_LEXICAL_PACK_SHARDS)?;
            checkpoint_ordinal(file, MAX_ARCHIVE_FILES)?;
            checkpoint_ordinal(chunk, MAX_TEXT_CHUNKS)?;
            format!("lexical/packs/{shard}/files/{file}/{chunk}")
        }
        CheckpointObject::L0Centers { page } => {
            checkpoint_ordinal(page, MAX_HIERARCHICAL_L0_CENTER_OBJECTS)?;
            format!("l0-centers/{page}")
        }
        CheckpointObject::L1Dir { l0 } => {
            checkpoint_ordinal(l0, MAX_HIERARCHICAL_L0_CLUSTERS)?;
            format!("l1-dir/{l0}")
        }
        CheckpointObject::L1Filters { l0 } => {
            checkpoint_ordinal(l0, MAX_HIERARCHICAL_L0_CLUSTERS)?;
            format!("l1-filters/{l0}")
        }
        CheckpointObject::L1Centers { l0, page } => {
            checkpoint_ordinal(l0, MAX_HIERARCHICAL_L0_CLUSTERS)?;
            checkpoint_ordinal(page, MAX_HIERARCHICAL_L1_CENTER_OBJECTS)?;
            format!("l1-centers/{l0}/{page}")
        }
        CheckpointObject::L1Postings { l0, l1, page } => {
            checkpoint_ordinal(l0, MAX_HIERARCHICAL_L0_CLUSTERS)?;
            checkpoint_ordinal(l1, MAX_HIERARCHICAL_L1_PER_L0)?;
            checkpoint_ordinal(page, MAX_HIERARCHICAL_L1_PAGES_PER_CLUSTER)?;
            format!("l1-postings/{l0}/{l1}/{page}")
        }
        CheckpointObject::L1Rerank { l0, l1, page } => {
            checkpoint_ordinal(l0, MAX_HIERARCHICAL_L0_CLUSTERS)?;
            checkpoint_ordinal(l1, MAX_HIERARCHICAL_L1_PER_L0)?;
            checkpoint_ordinal(page, MAX_HIERARCHICAL_L1_PAGES_PER_CLUSTER)?;
            format!("l1-rerank/{l0}/{l1}/{page}")
        }
        CheckpointObject::L1DeltaRecords { segment, page } => {
            checkpoint_ordinal(segment, MAX_L1_DELTA_SEGMENTS)?;
            checkpoint_ordinal(page, MAX_L1_DELTA_PAGES_PER_SEGMENT)?;
            format!("l1-deltas/{segment}/records/{page}")
        }
        CheckpointObject::L1DeltaTombstones { segment } => {
            checkpoint_ordinal(segment, MAX_L1_DELTA_SEGMENTS)?;
            format!("l1-deltas/{segment}/tombstones")
        }
    };
    let key = format!("{}/{suffix}", checkpoint_prefix(id, checkpoint)?);
    checked_path(&key)?;
    Ok(key)
}

/// Child object within one snapshot of a global 2-level centroid read tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlobalReadTreeObject {
    Manifest,
    L0Centers { page: usize },
    ShardReps { page: usize },
}

/// Construct the mutable head pointer key for one logical index's global read tree.
pub fn global_read_tree_head_key(tenant: &str, logical_index: &str) -> Result<String, LayoutError> {
    validate_resource_id(tenant)?;
    validate_resource_id(logical_index)?;
    let key = format!("v1/tenants/{tenant}/global-trees/{logical_index}/head");
    checked_path(&key)?;
    Ok(key)
}

/// Construct one immutable child key for a published global read tree snapshot.
pub fn global_read_tree_object_key(
    tenant: &str,
    logical_index: &str,
    tree_uuid: Uuid,
    object: GlobalReadTreeObject,
) -> Result<String, LayoutError> {
    validate_resource_id(tenant)?;
    validate_resource_id(logical_index)?;
    let suffix = match object {
        GlobalReadTreeObject::Manifest => "manifest".into(),
        GlobalReadTreeObject::L0Centers { page } => {
            checkpoint_ordinal(page, MAX_HIERARCHICAL_L0_CENTER_OBJECTS)?;
            format!("l0-centers/{page}")
        }
        GlobalReadTreeObject::ShardReps { page } => {
            checkpoint_ordinal(page, MAX_GLOBAL_TREE_SHARD_REP_OBJECTS)?;
            format!("shard-reps/{page}")
        }
    };
    let key = format!("v1/tenants/{tenant}/global-trees/{logical_index}/{tree_uuid}/{suffix}");
    checked_path(&key)?;
    Ok(key)
}

fn global_read_tree_key_scope(key: &str) -> Option<(&str, &str)> {
    let (parts, len) = split_fixed::<8>(key)?;
    match &parts[..len] {
        [
            "v1",
            "tenants",
            tenant,
            "global-trees",
            logical_index,
            "head",
        ] if validate_resource_id(tenant).is_ok()
            && validate_resource_id(logical_index).is_ok() =>
        {
            Some((tenant, logical_index))
        }
        [
            "v1",
            "tenants",
            tenant,
            "global-trees",
            logical_index,
            tree_uuid,
            "manifest",
        ] if validate_resource_id(tenant).is_ok()
            && validate_resource_id(logical_index).is_ok()
            && canonical_uuid(tree_uuid) =>
        {
            Some((tenant, logical_index))
        }
        [
            "v1",
            "tenants",
            tenant,
            "global-trees",
            logical_index,
            tree_uuid,
            "l0-centers",
            page,
        ] if validate_resource_id(tenant).is_ok()
            && validate_resource_id(logical_index).is_ok()
            && canonical_uuid(tree_uuid)
            && canonical_number(page, MAX_HIERARCHICAL_L0_CENTER_OBJECTS) =>
        {
            Some((tenant, logical_index))
        }
        [
            "v1",
            "tenants",
            tenant,
            "global-trees",
            logical_index,
            tree_uuid,
            "shard-reps",
            page,
        ] if validate_resource_id(tenant).is_ok()
            && validate_resource_id(logical_index).is_ok()
            && canonical_uuid(tree_uuid)
            && canonical_number(page, MAX_GLOBAL_TREE_SHARD_REP_OBJECTS) =>
        {
            Some((tenant, logical_index))
        }
        _ => None,
    }
}

/// Validate a canonical global read tree key (`head`, `manifest`, `l0-centers/{page}`, or `shard-reps/{page}`).
pub fn validate_global_read_tree_key(key: &str) -> Result<(), LayoutError> {
    validate_key_path_only(key)?;
    if global_read_tree_key_scope(key).is_none() {
        return Err(invalid("invalid global read tree object key"));
    }
    Ok(())
}

/// Boolean helper matching [`validate_global_read_tree_key`].
pub fn valid_global_read_tree_key(key: &str) -> bool {
    validate_global_read_tree_key(key).is_ok()
}

/// Construct the mutable head pointer key for one logical index's group directory.
pub fn group_directory_head_key(tenant: &str, logical_index: &str) -> Result<String, LayoutError> {
    validate_resource_id(tenant)?;
    validate_resource_id(logical_index)?;
    let key = format!("v1/tenants/{tenant}/group-directories/{logical_index}/head");
    checked_path(&key)?;
    Ok(key)
}

/// Construct the immutable manifest key for a published group directory snapshot.
pub fn group_directory_manifest_key(
    tenant: &str,
    logical_index: &str,
    directory_uuid: Uuid,
) -> Result<String, LayoutError> {
    validate_resource_id(tenant)?;
    validate_resource_id(logical_index)?;
    let key =
        format!("v1/tenants/{tenant}/group-directories/{logical_index}/{directory_uuid}/manifest");
    checked_path(&key)?;
    Ok(key)
}

fn group_directory_key_scope(key: &str) -> Option<(&str, &str)> {
    let (parts, len) = split_fixed::<7>(key)?;
    match &parts[..len] {
        [
            "v1",
            "tenants",
            tenant,
            "group-directories",
            logical_index,
            "head",
        ] if validate_resource_id(tenant).is_ok()
            && validate_resource_id(logical_index).is_ok() =>
        {
            Some((tenant, logical_index))
        }
        [
            "v1",
            "tenants",
            tenant,
            "group-directories",
            logical_index,
            directory_uuid,
            "manifest",
        ] if validate_resource_id(tenant).is_ok()
            && validate_resource_id(logical_index).is_ok()
            && canonical_uuid(directory_uuid) =>
        {
            Some((tenant, logical_index))
        }
        _ => None,
    }
}

/// Validate a canonical group directory key (`head` or `{directory_uuid}/manifest`).
pub fn validate_group_directory_key(key: &str) -> Result<(), LayoutError> {
    validate_key_path_only(key)?;
    if group_directory_key_scope(key).is_none() {
        return Err(invalid("invalid group directory object key"));
    }
    Ok(())
}

/// Boolean helper matching [`validate_group_directory_key`].
pub fn valid_group_directory_key(key: &str) -> bool {
    validate_group_directory_key(key).is_ok()
}

fn snapshot_freshness_key_scope(key: &str) -> Option<(&str, &str)> {
    let (parts, len) = split_fixed::<9>(key)?;
    match &parts[..len] {
        [
            "v1",
            "tenants",
            tenant,
            "indexes",
            logical_index,
            "snapshot-freshness",
            "head",
        ] if validate_resource_id(tenant).is_ok()
            && validate_resource_id(logical_index).is_ok() =>
        {
            Some((tenant, logical_index))
        }
        [
            "v1",
            "tenants",
            tenant,
            "indexes",
            logical_index,
            "snapshot-freshness",
            "bitmaps",
            epoch_str,
            uuid,
        ] if validate_resource_id(tenant).is_ok()
            && validate_resource_id(logical_index).is_ok()
            && epoch_str.len() == 20
            && epoch_str.bytes().all(|b| b.is_ascii_digit())
            && epoch_str.parse::<u64>().is_ok_and(|epoch| epoch >= 1)
            && canonical_uuid(uuid) =>
        {
            Some((tenant, logical_index))
        }
        _ => None,
    }
}

fn rebalance_idempotency_key_scope(key: &str) -> Option<(&str, &str)> {
    let (parts, len) = split_fixed::<7>(key)?;
    match &parts[..len] {
        [
            "v1",
            "tenants",
            tenant,
            "indexes",
            logical_index,
            "rebalance-idempotency",
            write_id,
        ] if validate_resource_id(tenant).is_ok()
            && validate_resource_id(logical_index).is_ok()
            && validate_resource_id(write_id).is_ok() =>
        {
            Some((tenant, logical_index))
        }
        _ => None,
    }
}

/// Lowercase SHA-256 hex for encoded physical objects and plaintext digests.
pub fn checksum(bytes: &[u8]) -> String {
    crate::encode_hex_lower(&Sha256::digest(bytes))
}

/// Encode the unencrypted immutable S3SW v1 envelope.
///
/// Wire format: 4-byte magic + 4-byte LE version + 8-byte LE payload length +
/// exactly N payload bytes. The 16-byte header is included in the physical size.
pub fn encode_envelope(payload: &[u8]) -> Result<Bytes, LayoutError> {
    if payload.len() > MAX_BATCH_BYTES {
        return Err(LayoutError::Capacity("object payload exceeds 1 MiB".into()));
    }
    let mut encoded = Vec::with_capacity(ENVELOPE_HEADER_BYTES + payload.len());
    encoded.extend_from_slice(MAGIC);
    encoded.extend_from_slice(&VERSION.to_le_bytes());
    encoded.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    encoded.extend_from_slice(payload);
    Ok(Bytes::from(encoded))
}

/// Decode an S3SW v1 envelope after validating the complete header-plus-payload length.
/// This is the ordinary unencrypted envelope, not the separate encrypted-envelope logic.
pub fn decode_envelope(encoded: Bytes) -> Result<Bytes, LayoutError> {
    if encoded.len() < ENVELOPE_HEADER_BYTES || encoded.len() > MAX_PLAINTEXT_OBJECT_BYTES {
        return Err(corrupt("invalid envelope size"));
    }
    if &encoded[..4] != MAGIC {
        return Err(corrupt("invalid envelope magic"));
    }
    let version = u32::from_le_bytes(encoded[4..8].try_into().expect("checked header size"));
    if version != VERSION {
        return Err(corrupt("unsupported envelope version"));
    }
    let length = u64::from_le_bytes(encoded[8..16].try_into().expect("checked header size"));
    if length > MAX_BATCH_BYTES as u64 || length != (encoded.len() - ENVELOPE_HEADER_BYTES) as u64 {
        return Err(corrupt("invalid envelope payload length"));
    }
    Ok(encoded.slice(ENVELOPE_HEADER_BYTES..))
}

/// Validates a batch of plaintext byte ranges before I/O or slicing.
pub fn validate_plaintext_ranges(ranges: &[std::ops::Range<u64>]) -> Result<(), LayoutError> {
    if ranges.len() > MAX_PLAINTEXT_RANGES {
        return Err(invalid("plaintext range batch exceeds limit"));
    }
    let mut total = 0usize;
    for range in ranges {
        if range.start > range.end {
            return Err(corrupt("plaintext range start exceeds end"));
        }
        let span = usize::try_from(range.end - range.start)
            .map_err(|_| corrupt("plaintext range length overflow"))?;
        total = total
            .checked_add(span)
            .filter(|&sum| sum <= MAX_BATCH_BYTES)
            .ok_or_else(|| LayoutError::Capacity("plaintext range batch exceeds 1 MiB".into()))?;
    }
    Ok(())
}

/// Validates and slices requested plaintext byte ranges out of a decoded full payload.
pub fn slice_plaintext_ranges(
    plaintext: &Bytes,
    ranges: &[std::ops::Range<u64>],
) -> Result<Vec<Bytes>, LayoutError> {
    validate_plaintext_ranges(ranges)?;
    let len = plaintext.len() as u64;
    let mut out = Vec::with_capacity(ranges.len());
    for range in ranges {
        if range.end > len {
            return Err(corrupt("plaintext range out of bounds"));
        }
        let start =
            usize::try_from(range.start).map_err(|_| corrupt("plaintext range offset overflow"))?;
        let end =
            usize::try_from(range.end).map_err(|_| corrupt("plaintext range offset overflow"))?;
        out.push(plaintext.slice(start..end));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_roundtrip_retains_its_distinct_error() {
        // Path::parse strips a leading delimiter. The public prechecks reject that
        // spelling first; directly exercise the retained round-trip guard here.
        let parsed = Path::parse("/tenant/object").unwrap();
        assert_eq!(parsed.as_ref(), "tenant/object");
        assert_eq!(
            canonical_roundtrip("/tenant/object", parsed),
            Err(invalid("object key must be canonical"))
        );
    }

    #[test]
    fn scoped_retirement_path_accepts_chunked_lexical_members_and_rejects_bad_chunks() {
        let id = IndexId {
            tenant: "t1".into(),
            index: "idx".into(),
        };
        let uuid = "550e8400-e29b-41d4-a716-446655440000";
        let prefix = format!("v1/tenants/{}/indexes/{}", id.tenant, id.index);
        let make_ref = |suffix: &str| ObjectRef {
            key: format!("{prefix}/checkpoints/{uuid}/{suffix}"),
            sha256: "a".repeat(64),
            bytes: ENVELOPE_HEADER_BYTES as u64,
        };
        assert!(scoped_retirement_path(&id, &make_ref("lexical/members")).is_ok());
        assert!(scoped_retirement_path(&id, &make_ref("lexical/members/1")).is_ok());
        assert!(scoped_retirement_path(&id, &make_ref("lexical/members/31")).is_ok());
        assert!(scoped_retirement_path(&id, &make_ref("lexical/members/01")).is_err());
        assert!(scoped_retirement_path(&id, &make_ref("lexical/members/bad")).is_err());
        assert!(
            scoped_retirement_path(
                &id,
                &make_ref(&format!("lexical/members/{MAX_TEXT_CHUNKS}"))
            )
            .is_err()
        );
    }
}
