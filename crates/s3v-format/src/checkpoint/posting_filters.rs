#![forbid(unsafe_code)]
//! Persistent posting-aligned exact filter index (`S3PF\x01`).
//!
//! Stores compact per-cluster, row-aligned metadata encodings (presence bitmaps,
//! constants, bit-packed dictionaries, and numeric block min/max summaries)
//! bound to an exact checkpoint L0 layout digest. Readers evaluate filters into
//! three-state masks (`Rejected`, `Proven`, `Unresolved`) preserving the
//! soundness invariant `proven ⊆ exact ⊆ possible`.

use crate::FormatError;
use crate::checkpoint::envelope_ranges::{decode_hex_sha256, encode_hex_32};
use bytes::Bytes;
use s3v_filter::{
    Filter, MAX_ID_BYTES, MAX_METADATA_BYTES, compare_numbers, is_finite_scalar,
    matches_field_value, validate_key,
};
use s3v_proto::{IndexId, IndexSchema, MAX_BATCH_BYTES, Metric, ObjectRef, VersionedDocument};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};

/// 5-byte magic prefix identifying a posting-aligned filter index (`S3PF\x01`).
pub const POSTING_FILTER_MAGIC: &[u8; 5] = b"S3PF\x01";

/// Hard upper bound on an encoded posting filter index object (1 MiB).
pub const MAX_POSTING_FILTER_BYTES: usize = MAX_BATCH_BYTES;

/// Default target size budget for an encoded posting filter index (128 KiB).
pub const DEFAULT_POSTING_FILTER_TARGET_BYTES: usize = 128 * 1024;

/// Hard upper bound on indexed fields stored for one cluster.
pub const MAX_POSTING_FILTER_FIELDS_PER_CLUSTER: usize = 64;

/// Default encoder target for indexed fields per cluster.
pub const DEFAULT_MAX_INDEXED_FIELDS: usize = 16;

/// Hard upper bound on distinct values in a dictionary-encoded field.
pub const MAX_POSTING_FILTER_DICT_CARDINALITY: usize = 256;

/// Default number of contiguous cluster rows summarized per numeric block.
pub const POSTING_FILTER_NUMERIC_BLOCK_ROWS: usize = 64;

/// Hard upper bound on clusters described in one posting filter index.
pub const MAX_POSTING_FILTER_CLUSTERS: usize = 128;

/// Hard upper bound on posting pages per cluster.
pub const MAX_POSTING_FILTER_PAGES_PER_CLUSTER: usize = 1024;

/// Hard upper bound on rows covered by one posting page.
///
/// Caps per-page three-state bitmask allocations to 16 KiB per bitset (32 KiB total).
pub const MAX_POSTING_FILTER_ROWS_PER_PAGE: u32 = 131_072;

/// Hard upper bound on rows described by one cluster.
pub const MAX_POSTING_FILTER_ROWS_PER_CLUSTER: u32 =
    (MAX_POSTING_FILTER_PAGES_PER_CLUSTER as u32) * MAX_POSTING_FILTER_ROWS_PER_PAGE;

const MIN_TRACKED_CANDIDATE_FIELDS: usize = 128;
const MAX_TRACKED_CANDIDATE_FIELDS: usize = 1024;
const TRACKED_CANDIDATE_FIELDS_MULTIPLIER: usize = 16;

const LAYOUT_BINDING_DOMAIN: &[u8] = b"s3v-posting-filter-layout-v1\0";

const FILE_HEADER_BYTES: usize = 68;
const CLUSTER_ENTRY_BYTES: usize = 12;
const FIELD_ENTRY_BYTES: usize = 16;
const ENCODED_NUMBER_BYTES: usize = 9;
const NUMERIC_BLOCK_BYTES: usize = 22;

const ENCODING_PRESENCE: u8 = 1;
const ENCODING_CONSTANT: u8 = 2;
const ENCODING_DICTIONARY: u8 = 3;
const ENCODING_NUMERIC_BLOCKS: u8 = 4;

const PRESENCE_ALL_PRESENT: u8 = 0;
const PRESENCE_ALL_ABSENT: u8 = 1;
const PRESENCE_BITMAP: u8 = 2;

const NUMERIC_ALL_PRESENT: u8 = 0;
const NUMERIC_NONE: u8 = 1;
const NUMERIC_BITMAP: u8 = 2;

const SCALAR_TAG_NULL: u8 = 0;
const SCALAR_TAG_BOOL_FALSE: u8 = 1;
const SCALAR_TAG_BOOL_TRUE: u8 = 2;
const SCALAR_TAG_INT64: u8 = 3;
const SCALAR_TAG_UINT64: u8 = 4;
const SCALAR_TAG_FLOAT64: u8 = 5;
const SCALAR_TAG_STRING: u8 = 6;

const CARDINALITY_CHUNK_ROWS: usize = 4096;

mod hex_sha256_serde {
    use super::{decode_hex_sha256, encode_hex_32};
    use serde::{Deserialize, Deserializer, Serializer, de};

    pub fn serialize<S: Serializer>(bytes: &[u8; 32], serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&encode_hex_32(bytes))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<[u8; 32], D::Error> {
        let hex = String::deserialize(deserializer)?;
        decode_hex_sha256(&hex).ok_or_else(|| de::Error::custom("invalid 64-char hex sha256"))
    }
}

/// Persisted reference to one `S3PF\x01` posting-aligned filter index object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PostingFilterRef {
    pub object: ObjectRef,
    pub plaintext_bytes: u32,
    pub row_count: u32,
    #[serde(with = "hex_sha256_serde")]
    pub layout_sha256: [u8; 32],
}

/// Per-cluster posting layout bound into the `layout_sha256` digest.
#[derive(Debug, Clone, Copy)]
pub struct PostingFilterClusterBinding<'a> {
    pub row_count: u32,
    pub posting_pages: &'a [ObjectRef],
    pub posting_row_offsets: &'a [u32],
}

/// Complete immutable L0 posting layout bound into a posting filter index.
#[derive(Debug, Clone, Copy)]
pub struct PostingFilterLayoutBinding<'a> {
    pub index: &'a IndexId,
    pub schema: &'a IndexSchema,
    pub l0: usize,
    pub watermark: u64,
    pub clusters: &'a [PostingFilterClusterBinding<'a>],
}

/// Compute the canonical domain-separated SHA-256 binding digest for a posting filter index.
pub fn compute_posting_filter_layout_sha256(binding: &PostingFilterLayoutBinding<'_>) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(LAYOUT_BINDING_DOMAIN);
    hash_len_prefixed_str(&mut hasher, &binding.index.tenant);
    hash_len_prefixed_str(&mut hasher, &binding.index.index);
    hasher.update(binding.schema.version.to_le_bytes());
    hasher.update((binding.schema.dimension as u64).to_le_bytes());
    let metric_tag: u8 = match binding.schema.metric {
        Metric::Cosine => 0,
        Metric::Euclidean => 1,
    };
    hasher.update([metric_tag]);
    hasher.update((binding.l0 as u64).to_le_bytes());
    hasher.update(binding.watermark.to_le_bytes());
    hasher.update((binding.clusters.len() as u64).to_le_bytes());
    for cluster in binding.clusters {
        hasher.update(cluster.row_count.to_le_bytes());
        hasher.update((cluster.posting_pages.len() as u64).to_le_bytes());
        for page in cluster.posting_pages {
            hash_len_prefixed_str(&mut hasher, &page.key);
            hash_len_prefixed_str(&mut hasher, &page.sha256);
            hasher.update(page.bytes.to_le_bytes());
        }
        hasher.update((cluster.posting_row_offsets.len() as u64).to_le_bytes());
        for &offset in cluster.posting_row_offsets {
            hasher.update(offset.to_le_bytes());
        }
    }
    hasher.finalize().into()
}

fn hash_len_prefixed_str(hasher: &mut Sha256, value: &str) {
    hasher.update((value.len() as u64).to_le_bytes());
    hasher.update(value.as_bytes());
}

/// Input rows and posting-page start offsets for one cluster during encoding.
#[derive(Debug, Clone, Copy)]
pub struct PostingFilterClusterInput<'a> {
    pub rows: &'a [VersionedDocument],
    pub posting_row_offsets: &'a [u32],
}

/// Configurable size and encoding bounds for [`encode_posting_filter_index`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PostingFilterEncodeOptions {
    pub max_bytes: usize,
    pub max_fields_per_cluster: usize,
    pub max_dict_cardinality: usize,
    pub numeric_block_rows: usize,
}

impl Default for PostingFilterEncodeOptions {
    fn default() -> Self {
        Self {
            max_bytes: DEFAULT_POSTING_FILTER_TARGET_BYTES,
            max_fields_per_cluster: DEFAULT_MAX_INDEXED_FIELDS,
            max_dict_cardinality: MAX_POSTING_FILTER_DICT_CARDINALITY,
            numeric_block_rows: POSTING_FILTER_NUMERIC_BLOCK_ROWS,
        }
    }
}

/// Three-state per-row filter evaluation outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterProof {
    Rejected,
    Proven,
    Unresolved,
}

/// Cluster-wide aggregate three-state cardinality bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FilterCardinality {
    pub total_rows: u64,
    pub proven_rows: u64,
    pub possible_rows: u64,
}

impl FilterCardinality {
    pub const fn is_exact(&self) -> bool {
        self.proven_rows == self.possible_rows
    }

    pub const fn is_all_proven(&self) -> bool {
        self.proven_rows == self.total_rows
    }

    pub const fn is_all_rejected(&self) -> bool {
        self.possible_rows == 0
    }
}

/// Row-aligned three-state bitmask over a posting page or row slice.
///
/// Invariants:
/// - `possible.len() == row_count.div_ceil(64)` and `proven.len() == possible.len()`
/// - `proven[w] & !possible[w] == 0` for every word `w`
/// - Trailing bits above `row_count` in the final word are zero
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PostingFilterMask {
    pub row_count: usize,
    pub possible: Vec<u64>,
    pub proven: Vec<u64>,
}

impl PostingFilterMask {
    fn all_rejected(row_count: usize) -> Self {
        let words = row_count.div_ceil(64);
        Self {
            row_count,
            possible: vec![0; words],
            proven: vec![0; words],
        }
    }

    fn all_proven(row_count: usize) -> Self {
        let words = row_count.div_ceil(64);
        let mut possible = vec![u64::MAX; words];
        clear_tail_bits(&mut possible, row_count);
        let proven = possible.clone();
        Self {
            row_count,
            possible,
            proven,
        }
    }

    fn all_unresolved(row_count: usize) -> Self {
        let words = row_count.div_ceil(64);
        let mut possible = vec![u64::MAX; words];
        clear_tail_bits(&mut possible, row_count);
        Self {
            row_count,
            possible,
            proven: vec![0; words],
        }
    }

    fn and_assign(&mut self, other: &Self) {
        debug_assert_eq!(self.row_count, other.row_count);
        for (dst, &src) in self.possible.iter_mut().zip(&other.possible) {
            *dst &= src;
        }
        for (dst, &src) in self.proven.iter_mut().zip(&other.proven) {
            *dst &= src;
        }
    }

    fn or_assign(&mut self, other: &Self) {
        debug_assert_eq!(self.row_count, other.row_count);
        for (dst, &src) in self.possible.iter_mut().zip(&other.possible) {
            *dst |= src;
        }
        for (dst, &src) in self.proven.iter_mut().zip(&other.proven) {
            *dst |= src;
        }
    }

    pub fn possible_count(&self) -> usize {
        self.possible.iter().map(|w| w.count_ones() as usize).sum()
    }

    pub fn proven_count(&self) -> usize {
        self.proven.iter().map(|w| w.count_ones() as usize).sum()
    }

    pub fn is_exact(&self) -> bool {
        self.possible == self.proven
    }

    pub fn is_all_proven(&self) -> bool {
        self.proven_count() == self.row_count
    }

    pub fn is_all_rejected(&self) -> bool {
        self.possible.iter().all(|&w| w == 0)
    }

    pub fn row_proof(&self, row: usize) -> FilterProof {
        if row >= self.row_count {
            return FilterProof::Rejected;
        }
        let word = row / 64;
        let bit = 1u64 << (row % 64);
        if self.proven[word] & bit != 0 {
            FilterProof::Proven
        } else if self.possible[word] & bit != 0 {
            FilterProof::Unresolved
        } else {
            FilterProof::Rejected
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PresenceMode {
    AllPresent,
    AllAbsent,
    Bitmap,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NumericMode {
    AllPresentNumeric,
    NoneNumeric,
    Bitmap,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum EncodedNumber {
    Int64(i64),
    UInt64(u64),
    Float64(f64),
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum CanonicalScalar {
    Null,
    Bool(bool),
    NegInt(i64),
    PosInt(u64),
    Float(u64),
    String(String),
}

#[derive(Debug, Clone, Copy)]
struct PostingFilterCluster {
    row_count: u32,
    page_count: u32,
    boundary_start: u32,
    field_start: u32,
    field_end: u32,
}

#[derive(Debug, Clone, Copy)]
enum ParsedFieldEncoding {
    Presence {
        presence_mode: PresenceMode,
        presence_offset: u32,
    },
    Constant {
        presence_mode: PresenceMode,
        presence_offset: u32,
        value_offset: u32,
        value_end: u32,
    },
    Dictionary {
        presence_mode: PresenceMode,
        presence_offset: u32,
        dict_offset: u32,
        dict_len: u16,
        bits_per_code: u8,
        codes_offset: u32,
    },
    NumericBlocks {
        presence_mode: PresenceMode,
        presence_offset: u32,
        numeric_mode: NumericMode,
        numeric_offset: u32,
        block_rows: u16,
        block_count: u32,
        blocks_offset: u32,
    },
}

#[derive(Debug, Clone, Copy)]
struct PostingFilterField {
    name_offset: u32,
    name_len: u16,
    encoding: ParsedFieldEncoding,
}

/// Decoded, zero-copy-backed `S3PF\x01` posting-aligned exact filter index.
#[derive(Debug, Clone)]
pub struct PostingFilterIndex {
    bytes: Bytes,
    l0: u32,
    watermark: u64,
    layout_sha256: [u8; 32],
    row_count: u32,
    clusters: Vec<PostingFilterCluster>,
    posting_boundaries: Vec<u32>,
    fields: Vec<PostingFilterField>,
}

struct CandidateField {
    cluster_idx: usize,
    name: String,
    tier: u8,
    encoding_tag: u8,
    payload: Vec<u8>,
}

impl CandidateField {
    fn total_wire_bytes(&self) -> usize {
        FIELD_ENTRY_BYTES + self.name.len() + self.payload.len()
    }
}

/// Encode cluster metadata into a single `S3PF\x01` binary posting filter index.
///
/// Returns `Ok(None)` when there are no clusters, no eligible scalar fields, or
/// the byte budget cannot fit the header and at least one indexed field.
pub fn encode_posting_filter_index(
    l0: usize,
    watermark: u64,
    layout_sha256: [u8; 32],
    clusters: &[PostingFilterClusterInput<'_>],
    options: PostingFilterEncodeOptions,
) -> Result<Option<Bytes>, FormatError> {
    let l0_u32 = u32::try_from(l0)
        .map_err(|_| FormatError::Invalid("posting filter l0 ordinal overflows u32".into()))?;
    if clusters.len() > MAX_POSTING_FILTER_CLUSTERS {
        return Err(FormatError::Invalid(format!(
            "posting filter cluster count {} exceeds limit {}",
            clusters.len(),
            MAX_POSTING_FILTER_CLUSTERS
        )));
    }
    if clusters.is_empty() {
        return Ok(None);
    }

    let mut total_row_count: u32 = 0;
    let mut boundary_u32_count: usize = 0;
    for (cluster_idx, cluster) in clusters.iter().enumerate() {
        let row_count = u32::try_from(cluster.rows.len()).map_err(|_| {
            FormatError::Invalid(format!("cluster {cluster_idx} row count overflows u32"))
        })?;
        validate_input_posting_offsets(cluster_idx, row_count, cluster.posting_row_offsets)?;
        total_row_count = total_row_count.checked_add(row_count).ok_or_else(|| {
            FormatError::Invalid("posting filter total row count overflow".into())
        })?;
        if row_count > 0 {
            let entries = cluster
                .posting_row_offsets
                .len()
                .checked_add(1)
                .ok_or_else(|| {
                    FormatError::Invalid("posting filter boundary count overflow".into())
                })?;
            boundary_u32_count = boundary_u32_count.checked_add(entries).ok_or_else(|| {
                FormatError::Invalid("posting filter total boundary count overflow".into())
            })?;
        }
    }

    let max_bytes = options.max_bytes.min(MAX_POSTING_FILTER_BYTES);
    let max_fields_per_cluster = options
        .max_fields_per_cluster
        .min(MAX_POSTING_FILTER_FIELDS_PER_CLUSTER);
    let max_dict_cardinality = options
        .max_dict_cardinality
        .min(MAX_POSTING_FILTER_DICT_CARDINALITY);
    let numeric_block_rows = if options.numeric_block_rows == 0 {
        POSTING_FILTER_NUMERIC_BLOCK_ROWS
    } else {
        options.numeric_block_rows.min(u16::MAX as usize)
    };

    if max_fields_per_cluster == 0 {
        return Ok(None);
    }

    let cluster_dir_bytes = clusters
        .len()
        .checked_mul(CLUSTER_ENTRY_BYTES)
        .ok_or_else(|| FormatError::Invalid("cluster directory size overflow".into()))?;
    let boundaries_bytes = boundary_u32_count
        .checked_mul(size_of::<u32>())
        .ok_or_else(|| FormatError::Invalid("posting boundaries size overflow".into()))?;
    let base_bytes = FILE_HEADER_BYTES
        .checked_add(cluster_dir_bytes)
        .and_then(|v| v.checked_add(boundaries_bytes))
        .ok_or_else(|| FormatError::Invalid("posting filter header size overflow".into()))?;
    if base_bytes > max_bytes {
        return Ok(None);
    }
    let max_single_candidate_bytes = max_bytes - base_bytes;

    let mut all_candidates = Vec::new();
    for (cluster_idx, cluster) in clusters.iter().enumerate() {
        if cluster.rows.is_empty() {
            continue;
        }
        let mut cluster_candidates = build_cluster_candidates(
            cluster_idx,
            cluster.rows,
            max_fields_per_cluster,
            max_dict_cardinality,
            numeric_block_rows,
            max_single_candidate_bytes,
        );
        cluster_candidates.retain(|c| c.total_wire_bytes() <= max_single_candidate_bytes);
        cluster_candidates.sort_by(|a, b| {
            a.tier
                .cmp(&b.tier)
                .then_with(|| a.total_wire_bytes().cmp(&b.total_wire_bytes()))
                .then_with(|| a.name.cmp(&b.name))
        });
        cluster_candidates.truncate(max_fields_per_cluster);
        all_candidates.extend(cluster_candidates);
    }

    if all_candidates.is_empty() {
        return Ok(None);
    }

    all_candidates.sort_by(|a, b| {
        a.tier
            .cmp(&b.tier)
            .then_with(|| a.total_wire_bytes().cmp(&b.total_wire_bytes()))
            .then_with(|| a.name.cmp(&b.name))
            .then_with(|| a.cluster_idx.cmp(&b.cluster_idx))
    });

    let mut used_bytes = base_bytes;
    let mut selected_by_cluster: Vec<Vec<CandidateField>> =
        (0..clusters.len()).map(|_| Vec::new()).collect();
    let mut total_field_count: usize = 0;

    for candidate in all_candidates {
        let cost = candidate.total_wire_bytes();
        if let Some(next_used) = used_bytes.checked_add(cost)
            && next_used <= max_bytes
        {
            used_bytes = next_used;
            total_field_count += 1;
            selected_by_cluster[candidate.cluster_idx].push(candidate);
        }
    }

    if total_field_count == 0 {
        return Ok(None);
    }

    for cluster_fields in &mut selected_by_cluster {
        cluster_fields.sort_by(|a, b| a.name.cmp(&b.name));
    }

    let total_len = used_bytes;
    let total_len_u32 = u32::try_from(total_len)
        .map_err(|_| FormatError::Invalid("posting filter payload exceeds u32".into()))?;
    let cluster_count_u32 = u32::try_from(clusters.len())
        .map_err(|_| FormatError::Invalid("posting filter cluster count overflows u32".into()))?;
    let total_field_count_u32 = u32::try_from(total_field_count)
        .map_err(|_| FormatError::Invalid("posting filter field count overflows u32".into()))?;

    let field_dir_bytes = total_field_count
        .checked_mul(FIELD_ENTRY_BYTES)
        .ok_or_else(|| FormatError::Invalid("field directory size overflow".into()))?;
    let names_start = base_bytes
        .checked_add(field_dir_bytes)
        .ok_or_else(|| FormatError::Invalid("field names offset overflow".into()))?;
    let total_names_bytes: usize = selected_by_cluster
        .iter()
        .flat_map(|v| v.iter())
        .map(|f| f.name.len())
        .sum();
    let payloads_start = names_start
        .checked_add(total_names_bytes)
        .ok_or_else(|| FormatError::Invalid("field payloads offset overflow".into()))?;

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(POSTING_FILTER_MAGIC);
    out.extend_from_slice(&[0u8; 3]);
    out.extend_from_slice(&total_len_u32.to_le_bytes());
    out.extend_from_slice(&l0_u32.to_le_bytes());
    out.extend_from_slice(&watermark.to_le_bytes());
    out.extend_from_slice(&layout_sha256);
    out.extend_from_slice(&total_row_count.to_le_bytes());
    out.extend_from_slice(&cluster_count_u32.to_le_bytes());
    out.extend_from_slice(&total_field_count_u32.to_le_bytes());
    debug_assert_eq!(out.len(), FILE_HEADER_BYTES);

    for (cluster, fields) in clusters.iter().zip(&selected_by_cluster) {
        let row_count = cluster.rows.len() as u32;
        let page_count = cluster.posting_row_offsets.len() as u32;
        let field_count = fields.len() as u32;
        out.extend_from_slice(&row_count.to_le_bytes());
        out.extend_from_slice(&page_count.to_le_bytes());
        out.extend_from_slice(&field_count.to_le_bytes());
    }

    for cluster in clusters {
        if !cluster.rows.is_empty() {
            for &offset in cluster.posting_row_offsets {
                out.extend_from_slice(&offset.to_le_bytes());
            }
            out.extend_from_slice(&(cluster.rows.len() as u32).to_le_bytes());
        }
    }

    let mut name_cursor = names_start;
    let mut payload_cursor = payloads_start;
    for fields in &selected_by_cluster {
        for field in fields {
            let name_offset = u32::try_from(name_cursor)
                .map_err(|_| FormatError::Invalid("field name offset overflow".into()))?;
            let name_len = u16::try_from(field.name.len())
                .map_err(|_| FormatError::Invalid("field name length overflow".into()))?;
            let payload_offset = u32::try_from(payload_cursor)
                .map_err(|_| FormatError::Invalid("field payload offset overflow".into()))?;
            let payload_len = u32::try_from(field.payload.len())
                .map_err(|_| FormatError::Invalid("field payload length overflow".into()))?;

            out.extend_from_slice(&name_offset.to_le_bytes());
            out.extend_from_slice(&name_len.to_le_bytes());
            out.push(field.encoding_tag);
            out.push(0u8);
            out.extend_from_slice(&payload_offset.to_le_bytes());
            out.extend_from_slice(&payload_len.to_le_bytes());

            name_cursor += field.name.len();
            payload_cursor += field.payload.len();
        }
    }

    for fields in &selected_by_cluster {
        for field in fields {
            out.extend_from_slice(field.name.as_bytes());
        }
    }

    for fields in &selected_by_cluster {
        for field in fields {
            out.extend_from_slice(&field.payload);
        }
    }

    debug_assert_eq!(out.len(), total_len);
    Ok(Some(Bytes::from(out)))
}

fn validate_input_posting_offsets(
    cluster_idx: usize,
    row_count: u32,
    offsets: &[u32],
) -> Result<(), FormatError> {
    if row_count == 0 {
        if !offsets.is_empty() {
            return Err(FormatError::Invalid(format!(
                "empty cluster {cluster_idx} must not declare posting offsets"
            )));
        }
        return Ok(());
    }
    if offsets.is_empty() || offsets.len() > MAX_POSTING_FILTER_PAGES_PER_CLUSTER {
        return Err(FormatError::Invalid(format!(
            "cluster {cluster_idx} posting page count {} out of bounds",
            offsets.len()
        )));
    }
    if row_count > MAX_POSTING_FILTER_ROWS_PER_CLUSTER {
        return Err(FormatError::Invalid(format!(
            "cluster {cluster_idx} row count {row_count} exceeds limit {MAX_POSTING_FILTER_ROWS_PER_CLUSTER}"
        )));
    }
    let max_cluster_rows = u32::try_from(offsets.len())
        .ok()
        .and_then(|pages| pages.checked_mul(MAX_POSTING_FILTER_ROWS_PER_PAGE))
        .ok_or_else(|| {
            FormatError::Invalid(format!("cluster {cluster_idx} row capacity overflow"))
        })?;
    if row_count > max_cluster_rows {
        return Err(FormatError::Invalid(format!(
            "cluster {cluster_idx} row count {row_count} exceeds page capacity {max_cluster_rows}"
        )));
    }
    if offsets[0] != 0 {
        return Err(FormatError::Invalid(format!(
            "cluster {cluster_idx} first posting offset must be 0"
        )));
    }
    let mut prev = 0u32;
    for &offset in &offsets[1..] {
        if offset <= prev || offset >= row_count {
            return Err(FormatError::Invalid(format!(
                "cluster {cluster_idx} posting offsets must be strictly increasing below row_count"
            )));
        }
        let page_rows = offset.checked_sub(prev).ok_or_else(|| {
            FormatError::Invalid(format!("cluster {cluster_idx} posting page span underflow"))
        })?;
        if page_rows > MAX_POSTING_FILTER_ROWS_PER_PAGE {
            return Err(FormatError::Invalid(format!(
                "cluster {cluster_idx} posting page row count {page_rows} exceeds limit {MAX_POSTING_FILTER_ROWS_PER_PAGE}"
            )));
        }
        prev = offset;
    }
    let last_page_rows = row_count.checked_sub(prev).ok_or_else(|| {
        FormatError::Invalid(format!(
            "cluster {cluster_idx} terminal posting page span underflow"
        ))
    })?;
    if last_page_rows > MAX_POSTING_FILTER_ROWS_PER_PAGE {
        return Err(FormatError::Invalid(format!(
            "cluster {cluster_idx} terminal posting page row count {last_page_rows} exceeds limit {MAX_POSTING_FILTER_ROWS_PER_PAGE}"
        )));
    }
    Ok(())
}

fn is_eligible_field_entry(name: &str, value: &serde_json::Value) -> bool {
    validate_key(name).is_ok()
        && is_finite_scalar(value)
        && value.as_str().is_none_or(|s| s.len() <= MAX_METADATA_BYTES)
}

#[derive(Clone, Copy, Default)]
struct NumericBlockAccum {
    numeric_count: u16,
    min_num: Option<EncodedNumber>,
    max_num: Option<EncodedNumber>,
}

struct DenseFieldAccumulator<'a> {
    name: &'a str,
    aborted: bool,
    present_count: usize,
    presence_bitmap: Vec<u8>,
    dict_overflowed: bool,
    dict_wire_bytes: usize,
    dict_ids: BTreeMap<CanonicalScalar, u8>,
    temp_codes: Vec<u8>,
    numeric_count: usize,
    numeric_bitmap: Vec<u8>,
    numeric_blocks: Vec<NumericBlockAccum>,
}

fn canonical_scalar_wire_bytes(scalar: &CanonicalScalar) -> usize {
    match scalar {
        CanonicalScalar::Null | CanonicalScalar::Bool(_) => 1,
        CanonicalScalar::NegInt(_) | CanonicalScalar::PosInt(_) | CanonicalScalar::Float(_) => 9,
        CanonicalScalar::String(s) => 5 + s.len(),
    }
}

impl<'a> DenseFieldAccumulator<'a> {
    fn new(name: &'a str) -> Self {
        Self {
            name,
            aborted: false,
            present_count: 0,
            presence_bitmap: Vec::new(),
            dict_overflowed: false,
            dict_wire_bytes: 0,
            dict_ids: BTreeMap::new(),
            temp_codes: Vec::new(),
            numeric_count: 0,
            numeric_bitmap: Vec::new(),
            numeric_blocks: Vec::new(),
        }
    }

    fn abort(&mut self) {
        self.aborted = true;
        self.presence_bitmap = Vec::new();
        self.dict_wire_bytes = 0;
        self.dict_ids.clear();
        self.temp_codes = Vec::new();
        self.numeric_bitmap = Vec::new();
        self.numeric_blocks = Vec::new();
    }

    fn push_value(
        &mut self,
        row_idx: usize,
        row_count: usize,
        value: &serde_json::Value,
        max_dict_cardinality: usize,
        numeric_block_rows: usize,
        max_single_candidate_bytes: usize,
    ) {
        if self.aborted {
            return;
        }
        if !is_eligible_field_entry(self.name, value) {
            self.abort();
            return;
        }

        self.present_count += 1;
        if self.presence_bitmap.is_empty() {
            self.presence_bitmap.resize(row_count.div_ceil(8), 0u8);
        }
        self.presence_bitmap[row_idx / 8] |= 1u8 << (row_idx % 8);

        if !self.dict_overflowed {
            let Some(scalar) = canonical_scalar_from_json(value) else {
                self.abort();
                return;
            };
            if let Some(&temp_id) = self.dict_ids.get(&scalar) {
                if !self.temp_codes.is_empty() {
                    self.temp_codes[row_idx] = temp_id;
                }
            } else {
                let entry_wire_bytes = canonical_scalar_wire_bytes(&scalar);
                let next_dict_wire_bytes = self.dict_wire_bytes.saturating_add(entry_wire_bytes);
                let field_overhead = FIELD_ENTRY_BYTES + self.name.len() + 1;
                if self.dict_ids.len() >= max_dict_cardinality
                    || field_overhead.saturating_add(next_dict_wire_bytes)
                        > max_single_candidate_bytes
                {
                    self.dict_overflowed = true;
                    self.dict_wire_bytes = 0;
                    self.dict_ids.clear();
                    self.temp_codes = Vec::new();
                } else {
                    let Ok(next_id) = u8::try_from(self.dict_ids.len()) else {
                        self.dict_overflowed = true;
                        self.dict_wire_bytes = 0;
                        self.dict_ids.clear();
                        self.temp_codes = Vec::new();
                        return;
                    };
                    self.dict_wire_bytes = next_dict_wire_bytes;
                    self.dict_ids.insert(scalar, next_id);
                    if self.dict_ids.len() >= 2 {
                        if self.temp_codes.is_empty() {
                            // Every prior present row observed the first distinct value (temp_id 0).
                            self.temp_codes.resize(row_count, 0u8);
                        }
                        self.temp_codes[row_idx] = next_id;
                    }
                }
            }
        }

        if let Some(num) = value.as_number() {
            let Some(encoded) = encoded_number_from_json(num) else {
                self.abort();
                return;
            };
            self.numeric_count += 1;
            if self.numeric_bitmap.is_empty() {
                self.numeric_bitmap.resize(row_count.div_ceil(8), 0u8);
            }
            self.numeric_bitmap[row_idx / 8] |= 1u8 << (row_idx % 8);

            let block_idx = row_idx / numeric_block_rows;
            if self.numeric_blocks.len() <= block_idx {
                self.numeric_blocks
                    .resize(block_idx + 1, NumericBlockAccum::default());
            }
            let block = &mut self.numeric_blocks[block_idx];
            block.numeric_count += 1;
            block.min_num = Some(match block.min_num {
                Some(current)
                    if compare_encoded_numbers(encoded, current) != Some(Ordering::Less) =>
                {
                    current
                }
                _ => encoded,
            });
            block.max_num = Some(match block.max_num {
                Some(current)
                    if compare_encoded_numbers(encoded, current) != Some(Ordering::Greater) =>
                {
                    current
                }
                _ => encoded,
            });
        }
    }

    fn finalize(
        self,
        cluster_idx: usize,
        row_count: usize,
        max_dict_cardinality: usize,
        numeric_block_rows: usize,
    ) -> Option<CandidateField> {
        if self.aborted || self.present_count == 0 {
            return None;
        }

        let mut payload = Vec::new();
        if self.present_count == row_count {
            payload.push(PRESENCE_ALL_PRESENT);
        } else {
            payload.push(PRESENCE_BITMAP);
            payload.extend_from_slice(&self.presence_bitmap);
        }

        if !self.dict_overflowed && self.dict_ids.len() == 1 {
            let (only, _) = self.dict_ids.into_iter().next()?;
            encode_canonical_scalar(&mut payload, &only);
            return Some(CandidateField {
                cluster_idx,
                name: self.name.to_owned(),
                tier: 0,
                encoding_tag: ENCODING_CONSTANT,
                payload,
            });
        }

        if !self.dict_overflowed
            && self.dict_ids.len() >= 2
            && self.dict_ids.len() <= max_dict_cardinality
        {
            let dict_len = self.dict_ids.len();
            let bits_per_code = required_bits_per_code(dict_len as u16);
            let mut remap = [0u16; MAX_POSTING_FILTER_DICT_CARDINALITY];

            payload.extend_from_slice(&(dict_len as u16).to_le_bytes());
            payload.push(bits_per_code);
            for (canonical_code, (entry, temp_id)) in self.dict_ids.into_iter().enumerate() {
                encode_canonical_scalar(&mut payload, &entry);
                remap[usize::from(temp_id)] = canonical_code as u16;
            }

            let total_bits = row_count.checked_mul(usize::from(bits_per_code))?;
            let packed_bytes = total_bits.div_ceil(8);
            let codes_start = payload.len();
            payload.resize(codes_start + packed_bytes, 0u8);
            let codes_slice = &mut payload[codes_start..];
            let all_present = self.present_count == row_count;

            for row_idx in 0..row_count {
                let present = all_present
                    || (self.presence_bitmap[row_idx / 8] & (1u8 << (row_idx % 8))) != 0;
                let code = if present {
                    remap[usize::from(self.temp_codes[row_idx])]
                } else {
                    0u16
                };
                pack_code(codes_slice, row_idx, bits_per_code, code);
            }

            return Some(CandidateField {
                cluster_idx,
                name: self.name.to_owned(),
                tier: 1,
                encoding_tag: ENCODING_DICTIONARY,
                payload,
            });
        }

        if self.numeric_count > 0 {
            if self.numeric_count == self.present_count {
                payload.push(NUMERIC_ALL_PRESENT);
            } else {
                payload.push(NUMERIC_BITMAP);
                payload.extend_from_slice(&self.numeric_bitmap);
            }

            let block_rows_u16 = u16::try_from(numeric_block_rows).ok()?;
            let block_count = row_count.div_ceil(numeric_block_rows);
            payload.extend_from_slice(&block_rows_u16.to_le_bytes());
            payload.extend_from_slice(&(block_count as u32).to_le_bytes());

            for block_idx in 0..block_count {
                let start_row = block_idx * numeric_block_rows;
                let end_row = (start_row + numeric_block_rows).min(row_count);
                let chunk_len = (end_row - start_row) as u16;
                let block = self
                    .numeric_blocks
                    .get(block_idx)
                    .copied()
                    .unwrap_or_default();
                let min_val = block.min_num.unwrap_or(EncodedNumber::Int64(0));
                let max_val = block.max_num.unwrap_or(EncodedNumber::Int64(0));
                payload.extend_from_slice(&chunk_len.to_le_bytes());
                payload.extend_from_slice(&block.numeric_count.to_le_bytes());
                encode_number_bytes(&mut payload, min_val);
                encode_number_bytes(&mut payload, max_val);
            }

            return Some(CandidateField {
                cluster_idx,
                name: self.name.to_owned(),
                tier: 2,
                encoding_tag: ENCODING_NUMERIC_BLOCKS,
                payload,
            });
        }

        Some(CandidateField {
            cluster_idx,
            name: self.name.to_owned(),
            tier: 3,
            encoding_tag: ENCODING_PRESENCE,
            payload,
        })
    }
}

fn discover_candidate_field_names<'a>(
    rows: &'a [VersionedDocument],
    max_fields_per_cluster: usize,
) -> Vec<&'a str> {
    let tracked_cap = (max_fields_per_cluster * TRACKED_CANDIDATE_FIELDS_MULTIPLIER)
        .clamp(MIN_TRACKED_CANDIDATE_FIELDS, MAX_TRACKED_CANDIDATE_FIELDS);
    let selected_cap = (max_fields_per_cluster * 2).min(MAX_POSTING_FILTER_FIELDS_PER_CLUSTER);

    // Pass 1: bounded Misra-Gries frequent-items sketch over eligible scalar keys.
    let mut counts: BTreeMap<&'a str, usize> = BTreeMap::new();
    let mut invalid_names: BTreeSet<&'a str> = BTreeSet::new();
    let mut evicted_any = false;

    for row in rows {
        for (field, value) in &row.document.metadata {
            let name = field.as_str();
            if !is_eligible_field_entry(name, value) {
                counts.remove(name);
                if invalid_names.len() < tracked_cap {
                    invalid_names.insert(name);
                }
                continue;
            }
            if invalid_names.contains(name) {
                continue;
            }
            if let Some(count) = counts.get_mut(name) {
                *count += 1;
            } else if counts.len() < tracked_cap {
                counts.insert(name, 1);
            } else {
                evicted_any = true;
                counts.retain(|_, count| {
                    *count -= 1;
                    *count > 0
                });
            }
        }
    }

    let mut ranked: Vec<(&'a str, usize)> = counts
        .into_iter()
        .filter(|&(_, count)| !evicted_any || count > 1)
        .collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    ranked.truncate(selected_cap);

    let mut selected: Vec<&'a str> = ranked.into_iter().map(|(name, _)| name).collect();
    selected.sort_unstable();
    selected
}

fn build_cluster_candidates(
    cluster_idx: usize,
    rows: &[VersionedDocument],
    max_fields_per_cluster: usize,
    max_dict_cardinality: usize,
    numeric_block_rows: usize,
    max_single_candidate_bytes: usize,
) -> Vec<CandidateField> {
    let selected_names = discover_candidate_field_names(rows, max_fields_per_cluster);
    if selected_names.is_empty() {
        return Vec::new();
    }

    // Pass 2: single linear scan over rows building dense candidates only for selected fields.
    let row_count = rows.len();
    let mut accumulators: Vec<DenseFieldAccumulator<'_>> = selected_names
        .into_iter()
        .map(DenseFieldAccumulator::new)
        .collect();

    for (row_idx, row) in rows.iter().enumerate() {
        let meta = &row.document.metadata;
        if meta.len() < accumulators.len() {
            for (field, value) in meta {
                if let Ok(slot) = accumulators.binary_search_by(|acc| acc.name.cmp(field.as_str()))
                {
                    accumulators[slot].push_value(
                        row_idx,
                        row_count,
                        value,
                        max_dict_cardinality,
                        numeric_block_rows,
                        max_single_candidate_bytes,
                    );
                }
            }
        } else {
            for acc in &mut accumulators {
                if !acc.aborted
                    && let Some(value) = meta.get(acc.name)
                {
                    acc.push_value(
                        row_idx,
                        row_count,
                        value,
                        max_dict_cardinality,
                        numeric_block_rows,
                        max_single_candidate_bytes,
                    );
                }
            }
        }
    }

    let mut candidates = Vec::with_capacity(accumulators.len());
    for acc in accumulators {
        if let Some(candidate) = acc.finalize(
            cluster_idx,
            row_count,
            max_dict_cardinality,
            numeric_block_rows,
        ) && candidate.total_wire_bytes() <= max_single_candidate_bytes
        {
            candidates.push(candidate);
        }
    }
    candidates
}

struct RawFieldEntry {
    cluster_row_count: usize,
    name_offset: u32,
    name_len: u16,
    encoding_tag: u8,
    payload_offset: u32,
    payload_len: u32,
}

/// Decode and structurally validate a `S3PF\x01` posting filter index against its expected binding.
pub fn decode_posting_filter_index(
    bytes: Bytes,
    expected_l0: usize,
    expected_watermark: u64,
    expected_layout_sha256: [u8; 32],
) -> Result<PostingFilterIndex, FormatError> {
    if bytes.len() < FILE_HEADER_BYTES || bytes.len() > MAX_POSTING_FILTER_BYTES {
        return Err(corrupt("posting filter index size out of bounds"));
    }
    if &bytes[0..5] != POSTING_FILTER_MAGIC {
        return Err(corrupt("posting filter index invalid magic or version"));
    }
    if bytes[5..8] != [0, 0, 0] {
        return Err(corrupt(
            "posting filter index non-zero reserved header flags",
        ));
    }

    let total_len = read_u32_le(&bytes, 8)? as usize;
    if total_len != bytes.len() {
        return Err(corrupt("posting filter index total_len mismatch"));
    }

    let l0 = read_u32_le(&bytes, 12)?;
    let watermark = read_u64_le(&bytes, 16)?;
    let layout_sha256: [u8; 32] = bytes[24..56]
        .try_into()
        .map_err(|_| corrupt("posting filter index layout_sha256 slice failed"))?;

    if usize::try_from(l0).ok() != Some(expected_l0) {
        return Err(corrupt("posting filter index l0 mismatch"));
    }
    if watermark != expected_watermark {
        return Err(corrupt("posting filter index watermark mismatch"));
    }
    if layout_sha256 != expected_layout_sha256 {
        return Err(corrupt("posting filter index layout_sha256 mismatch"));
    }

    let total_row_count = read_u32_le(&bytes, 56)?;
    let cluster_count = read_u32_le(&bytes, 60)? as usize;
    let total_field_count = read_u32_le(&bytes, 64)? as usize;

    if cluster_count > MAX_POSTING_FILTER_CLUSTERS {
        return Err(corrupt("posting filter index cluster_count exceeds limit"));
    }
    let max_fields_total = cluster_count
        .checked_mul(MAX_POSTING_FILTER_FIELDS_PER_CLUSTER)
        .ok_or_else(|| corrupt("posting filter index field limit overflow"))?;
    if total_field_count > max_fields_total {
        return Err(corrupt(
            "posting filter index total_field_count exceeds limit",
        ));
    }

    let cluster_dir_len = cluster_count
        .checked_mul(CLUSTER_ENTRY_BYTES)
        .ok_or_else(|| corrupt("posting filter index cluster directory overflow"))?;
    let cluster_dir_end = FILE_HEADER_BYTES
        .checked_add(cluster_dir_len)
        .ok_or_else(|| corrupt("posting filter index cluster directory end overflow"))?;
    if cluster_dir_end > total_len {
        return Err(corrupt("posting filter index truncated cluster directory"));
    }

    let mut clusters = Vec::with_capacity(cluster_count);
    let mut sum_rows = 0u32;
    let mut sum_fields = 0usize;
    let mut boundary_u32_count = 0usize;

    for cluster_idx in 0..cluster_count {
        let entry_off = FILE_HEADER_BYTES
            .checked_add(
                cluster_idx
                    .checked_mul(CLUSTER_ENTRY_BYTES)
                    .ok_or_else(|| corrupt("cluster entry offset overflow"))?,
            )
            .ok_or_else(|| corrupt("cluster entry offset overflow"))?;
        let row_count = read_u32_le(&bytes, entry_off)?;
        let page_count = read_u32_le(&bytes, entry_off + 4)?;
        let field_count = read_u32_le(&bytes, entry_off + 8)?;

        if (page_count as usize) > MAX_POSTING_FILTER_PAGES_PER_CLUSTER {
            return Err(corrupt("posting filter index page_count exceeds limit"));
        }
        if row_count > MAX_POSTING_FILTER_ROWS_PER_CLUSTER {
            return Err(corrupt(
                "posting filter index cluster row_count exceeds limit",
            ));
        }
        let max_cluster_rows = page_count
            .checked_mul(MAX_POSTING_FILTER_ROWS_PER_PAGE)
            .ok_or_else(|| corrupt("posting filter index cluster row capacity overflow"))?;
        if row_count > max_cluster_rows {
            return Err(corrupt(
                "posting filter index cluster row_count exceeds page capacity",
            ));
        }
        if (field_count as usize) > MAX_POSTING_FILTER_FIELDS_PER_CLUSTER {
            return Err(corrupt(
                "posting filter index cluster field_count exceeds limit",
            ));
        }
        if row_count == 0 {
            if page_count != 0 || field_count != 0 {
                return Err(corrupt("empty cluster cannot have pages or fields"));
            }
        } else if page_count == 0 || page_count > row_count {
            return Err(corrupt("non-empty cluster page_count out of bounds"));
        }

        let boundary_start = u32::try_from(boundary_u32_count)
            .map_err(|_| corrupt("boundary_start overflows u32"))?;
        if row_count > 0 {
            let entries = (page_count as usize)
                .checked_add(1)
                .ok_or_else(|| corrupt("cluster boundary entry count overflow"))?;
            boundary_u32_count = boundary_u32_count
                .checked_add(entries)
                .ok_or_else(|| corrupt("total boundary count overflow"))?;
        }

        let field_start =
            u32::try_from(sum_fields).map_err(|_| corrupt("field_start overflows u32"))?;
        sum_fields = sum_fields
            .checked_add(field_count as usize)
            .ok_or_else(|| corrupt("sum_fields overflow"))?;
        let field_end =
            u32::try_from(sum_fields).map_err(|_| corrupt("field_end overflows u32"))?;
        sum_rows = sum_rows
            .checked_add(row_count)
            .ok_or_else(|| corrupt("sum_rows overflow"))?;

        clusters.push(PostingFilterCluster {
            row_count,
            page_count,
            boundary_start,
            field_start,
            field_end,
        });
    }

    if sum_rows != total_row_count {
        return Err(corrupt("posting filter index total_row_count mismatch"));
    }
    if sum_fields != total_field_count {
        return Err(corrupt("posting filter index total_field_count mismatch"));
    }

    let boundaries_bytes = boundary_u32_count
        .checked_mul(size_of::<u32>())
        .ok_or_else(|| corrupt("posting boundaries byte length overflow"))?;
    let boundaries_end = cluster_dir_end
        .checked_add(boundaries_bytes)
        .ok_or_else(|| corrupt("posting boundaries end overflow"))?;
    if boundaries_end > total_len {
        return Err(corrupt("posting filter index truncated posting boundaries"));
    }

    let mut posting_boundaries = Vec::with_capacity(boundary_u32_count);
    let mut b_cursor = cluster_dir_end;
    for cluster in &clusters {
        if cluster.row_count == 0 {
            continue;
        }
        let entries = (cluster.page_count as usize)
            .checked_add(1)
            .ok_or_else(|| corrupt("boundary count overflow"))?;
        let mut prev = 0u32;
        for idx in 0..entries {
            let val = read_u32_le(&bytes, b_cursor)?;
            b_cursor = b_cursor
                .checked_add(4)
                .ok_or_else(|| corrupt("boundary cursor overflow"))?;
            if idx == 0 {
                if val != 0 {
                    return Err(corrupt("cluster posting boundaries must start at 0"));
                }
            } else {
                if val <= prev {
                    return Err(corrupt(
                        "cluster posting boundaries must be strictly increasing",
                    ));
                }
                let page_rows = val
                    .checked_sub(prev)
                    .ok_or_else(|| corrupt("cluster posting page span underflow"))?;
                if page_rows > MAX_POSTING_FILTER_ROWS_PER_PAGE {
                    return Err(corrupt("cluster posting page row count exceeds limit"));
                }
            }
            if idx + 1 == entries && val != cluster.row_count {
                return Err(corrupt(
                    "cluster terminal posting boundary must equal cluster row_count",
                ));
            }
            prev = val;
            posting_boundaries.push(val);
        }
    }
    debug_assert_eq!(b_cursor, boundaries_end);

    let field_dir_bytes = total_field_count
        .checked_mul(FIELD_ENTRY_BYTES)
        .ok_or_else(|| corrupt("field directory size overflow"))?;
    let field_dir_end = boundaries_end
        .checked_add(field_dir_bytes)
        .ok_or_else(|| corrupt("field directory end overflow"))?;
    if field_dir_end > total_len {
        return Err(corrupt("posting filter index truncated field directory"));
    }

    let mut raw_entries = Vec::with_capacity(total_field_count);
    let mut name_cursor = field_dir_end;
    let mut dir_cursor = boundaries_end;

    for cluster in &clusters {
        let field_count = (cluster.field_end - cluster.field_start) as usize;
        let mut prev_name: Option<&str> = None;
        for _ in 0..field_count {
            let name_offset = read_u32_le(&bytes, dir_cursor)?;
            let name_len = read_u16_le(&bytes, dir_cursor + 4)?;
            let encoding_tag = bytes[dir_cursor + 6];
            let flags = bytes[dir_cursor + 7];
            let payload_offset = read_u32_le(&bytes, dir_cursor + 8)?;
            let payload_len = read_u32_le(&bytes, dir_cursor + 12)?;
            dir_cursor = dir_cursor
                .checked_add(FIELD_ENTRY_BYTES)
                .ok_or_else(|| corrupt("field directory cursor overflow"))?;

            if flags != 0 {
                return Err(corrupt("posting filter field entry has non-zero flags"));
            }
            if name_len == 0 || (name_len as usize) > MAX_ID_BYTES {
                return Err(corrupt("posting filter field name length out of bounds"));
            }
            if (name_offset as usize) != name_cursor {
                return Err(corrupt("posting filter field names must be contiguous"));
            }
            let name_end = name_cursor
                .checked_add(name_len as usize)
                .ok_or_else(|| corrupt("field name end overflow"))?;
            if name_end > total_len {
                return Err(corrupt("posting filter field name extends past buffer"));
            }
            let name_str = std::str::from_utf8(&bytes[name_cursor..name_end])
                .map_err(|_| corrupt("posting filter field name is invalid UTF-8"))?;
            validate_key(name_str)
                .map_err(|_| corrupt("posting filter field name failed key validation"))?;
            if let Some(prev) = prev_name
                && prev >= name_str
            {
                return Err(corrupt(
                    "posting filter cluster field names must be strictly sorted and unique",
                ));
            }
            prev_name = Some(name_str);
            name_cursor = name_end;

            raw_entries.push(RawFieldEntry {
                cluster_row_count: cluster.row_count as usize,
                name_offset,
                name_len,
                encoding_tag,
                payload_offset,
                payload_len,
            });
        }
    }

    let mut payload_cursor = name_cursor;
    let mut fields = Vec::with_capacity(total_field_count);
    for entry in raw_entries {
        if (entry.payload_offset as usize) != payload_cursor {
            return Err(corrupt("posting filter field payloads must be contiguous"));
        }
        let payload_end = payload_cursor
            .checked_add(entry.payload_len as usize)
            .ok_or_else(|| corrupt("field payload end overflow"))?;
        if payload_end > total_len {
            return Err(corrupt("posting filter field payload extends past buffer"));
        }

        let encoding = validate_and_parse_field_payload(
            &bytes,
            payload_cursor,
            payload_end,
            entry.encoding_tag,
            entry.cluster_row_count,
        )?;
        fields.push(PostingFilterField {
            name_offset: entry.name_offset,
            name_len: entry.name_len,
            encoding,
        });
        payload_cursor = payload_end;
    }

    if payload_cursor != total_len {
        return Err(corrupt("posting filter index has trailing bytes"));
    }

    Ok(PostingFilterIndex {
        bytes,
        l0,
        watermark,
        layout_sha256,
        row_count: total_row_count,
        clusters,
        posting_boundaries,
        fields,
    })
}

fn validate_and_parse_field_payload(
    bytes: &[u8],
    payload_start: usize,
    payload_end: usize,
    encoding_tag: u8,
    row_count: usize,
) -> Result<ParsedFieldEncoding, FormatError> {
    let mut cursor = payload_start;
    if cursor >= payload_end {
        return Err(corrupt("field payload truncated before presence mode"));
    }
    let presence_mode = parse_presence_mode(bytes[cursor])?;
    cursor = cursor
        .checked_add(1)
        .ok_or_else(|| corrupt("presence mode cursor overflow"))?;

    let bitmap_bytes = row_count.div_ceil(8);
    let presence_offset =
        u32::try_from(cursor).map_err(|_| corrupt("presence bitmap offset overflows u32"))?;
    if presence_mode == PresenceMode::Bitmap {
        let next = cursor
            .checked_add(bitmap_bytes)
            .ok_or_else(|| corrupt("presence bitmap length overflow"))?;
        if next > payload_end {
            return Err(corrupt("field payload truncated in presence bitmap"));
        }
        validate_bitmap_padding(&bytes[cursor..next], row_count)?;
        cursor = next;
    }

    match encoding_tag {
        ENCODING_PRESENCE => {
            if cursor != payload_end {
                return Err(corrupt("presence field payload has trailing bytes"));
            }
            Ok(ParsedFieldEncoding::Presence {
                presence_mode,
                presence_offset,
            })
        }
        ENCODING_CONSTANT => {
            let value_offset = u32::try_from(cursor)
                .map_err(|_| corrupt("constant value offset overflows u32"))?;
            let (_, next) = parse_encoded_scalar(bytes, cursor, payload_end)?;
            if next != payload_end {
                return Err(corrupt("constant field payload has trailing bytes"));
            }
            let value_end =
                u32::try_from(next).map_err(|_| corrupt("constant value end overflows u32"))?;
            Ok(ParsedFieldEncoding::Constant {
                presence_mode,
                presence_offset,
                value_offset,
                value_end,
            })
        }
        ENCODING_DICTIONARY => {
            let dict_header_end = cursor
                .checked_add(3)
                .ok_or_else(|| corrupt("dictionary header overflow"))?;
            if dict_header_end > payload_end {
                return Err(corrupt("dictionary field payload truncated in header"));
            }
            let dict_len = read_u16_le(bytes, cursor)?;
            let bits_per_code = bytes[cursor + 2];
            cursor = dict_header_end;

            if !(2..=(MAX_POSTING_FILTER_DICT_CARDINALITY as u16)).contains(&dict_len) {
                return Err(corrupt("dictionary cardinality out of bounds"));
            }
            if bits_per_code != required_bits_per_code(dict_len) {
                return Err(corrupt("dictionary bits_per_code mismatch"));
            }

            let dict_offset = u32::try_from(cursor)
                .map_err(|_| corrupt("dictionary entries offset overflows u32"))?;
            let mut seen = BTreeSet::new();
            for _ in 0..dict_len {
                let (scalar, next) = parse_encoded_scalar(bytes, cursor, payload_end)?;
                if !seen.insert(scalar) {
                    return Err(corrupt("dictionary contains duplicate scalar value"));
                }
                cursor = next;
            }

            let codes_offset = u32::try_from(cursor)
                .map_err(|_| corrupt("dictionary codes offset overflows u32"))?;
            let total_bits = row_count
                .checked_mul(usize::from(bits_per_code))
                .ok_or_else(|| corrupt("dictionary bit count overflow"))?;
            let packed_bytes = total_bits.div_ceil(8);
            let codes_end = cursor
                .checked_add(packed_bytes)
                .ok_or_else(|| corrupt("dictionary packed codes end overflow"))?;
            if codes_end != payload_end {
                return Err(corrupt("dictionary packed codes length mismatch"));
            }

            let codes = &bytes[cursor..codes_end];
            validate_bitmap_padding(codes, total_bits)?;

            let presence_slice = if presence_mode == PresenceMode::Bitmap {
                let start = presence_offset as usize;
                let end = start
                    .checked_add(bitmap_bytes)
                    .ok_or_else(|| corrupt("presence slice overflow"))?;
                Some(&bytes[start..end])
            } else {
                None
            };

            for row_idx in 0..row_count {
                let code = unpack_code(codes, row_idx, bits_per_code);
                if code >= dict_len {
                    return Err(corrupt("dictionary code exceeds dict_len"));
                }
                let present = row_is_present(presence_mode, presence_slice, row_idx);
                if !present && code != 0 {
                    return Err(corrupt("absent row in dictionary must have code 0"));
                }
            }

            Ok(ParsedFieldEncoding::Dictionary {
                presence_mode,
                presence_offset,
                dict_offset,
                dict_len,
                bits_per_code,
                codes_offset,
            })
        }
        ENCODING_NUMERIC_BLOCKS => {
            if cursor >= payload_end {
                return Err(corrupt("numeric blocks truncated before numeric_mode"));
            }
            let numeric_mode = parse_numeric_mode(bytes[cursor])?;
            cursor = cursor
                .checked_add(1)
                .ok_or_else(|| corrupt("numeric mode cursor overflow"))?;

            let numeric_offset = u32::try_from(cursor)
                .map_err(|_| corrupt("numeric bitmap offset overflows u32"))?;
            let numeric_slice = if numeric_mode == NumericMode::Bitmap {
                let next = cursor
                    .checked_add(bitmap_bytes)
                    .ok_or_else(|| corrupt("numeric bitmap length overflow"))?;
                if next > payload_end {
                    return Err(corrupt("numeric blocks truncated in numeric bitmap"));
                }
                validate_bitmap_padding(&bytes[cursor..next], row_count)?;
                let slice = &bytes[cursor..next];
                cursor = next;
                Some(slice)
            } else {
                None
            };

            let presence_slice = if presence_mode == PresenceMode::Bitmap {
                let start = presence_offset as usize;
                let end = start
                    .checked_add(bitmap_bytes)
                    .ok_or_else(|| corrupt("presence slice overflow"))?;
                Some(&bytes[start..end])
            } else {
                None
            };

            if let Some(num_bits) = numeric_slice {
                match presence_mode {
                    PresenceMode::AllPresent => {}
                    PresenceMode::AllAbsent => {
                        if num_bits.iter().any(|&b| b != 0) {
                            return Err(corrupt("numeric bitmap marks absent row as numeric"));
                        }
                    }
                    PresenceMode::Bitmap => {
                        let pres_bits = presence_slice.expect("bitmap slice checked");
                        for (&n_byte, &p_byte) in num_bits.iter().zip(pres_bits) {
                            if n_byte & !p_byte != 0 {
                                return Err(corrupt("numeric bitmap marks absent row as numeric"));
                            }
                        }
                    }
                }
            }

            let blocks_header_end = cursor
                .checked_add(6)
                .ok_or_else(|| corrupt("numeric blocks header overflow"))?;
            if blocks_header_end > payload_end {
                return Err(corrupt("numeric blocks truncated in block header"));
            }
            let block_rows = read_u16_le(bytes, cursor)?;
            let block_count = read_u32_le(bytes, cursor + 2)?;
            cursor = blocks_header_end;

            if block_rows == 0 {
                return Err(corrupt("numeric blocks block_rows must be non-zero"));
            }
            let expected_blocks = row_count.div_ceil(usize::from(block_rows));
            if (block_count as usize) != expected_blocks {
                return Err(corrupt("numeric blocks block_count mismatch"));
            }

            let blocks_offset = u32::try_from(cursor)
                .map_err(|_| corrupt("numeric blocks offset overflows u32"))?;
            let blocks_bytes = (block_count as usize)
                .checked_mul(NUMERIC_BLOCK_BYTES)
                .ok_or_else(|| corrupt("numeric blocks byte length overflow"))?;
            let blocks_end = cursor
                .checked_add(blocks_bytes)
                .ok_or_else(|| corrupt("numeric blocks end overflow"))?;
            if blocks_end != payload_end {
                return Err(corrupt("numeric blocks payload length mismatch"));
            }

            let block_rows_usize = usize::from(block_rows);
            for block_idx in 0..expected_blocks {
                let b_off = cursor
                    .checked_add(
                        block_idx
                            .checked_mul(NUMERIC_BLOCK_BYTES)
                            .ok_or_else(|| corrupt("block entry offset overflow"))?,
                    )
                    .ok_or_else(|| corrupt("block entry offset overflow"))?;
                let start_row = block_idx
                    .checked_mul(block_rows_usize)
                    .ok_or_else(|| corrupt("block start row overflow"))?;
                let end_row = start_row
                    .checked_add(block_rows_usize)
                    .map_or(row_count, |end| end.min(row_count));
                let expected_row_count = (end_row - start_row) as u16;

                let stored_row_count = read_u16_le(bytes, b_off)?;
                let stored_numeric_count = read_u16_le(bytes, b_off + 2)?;
                if stored_row_count != expected_row_count {
                    return Err(corrupt("numeric block row_count mismatch"));
                }
                if stored_numeric_count > stored_row_count {
                    return Err(corrupt("numeric block numeric_count exceeds row_count"));
                }

                let actual_numeric = count_numeric_rows_in_range(
                    presence_mode,
                    presence_slice,
                    numeric_mode,
                    numeric_slice,
                    start_row..end_row,
                );
                if usize::from(stored_numeric_count) != actual_numeric {
                    return Err(corrupt("numeric block numeric_count disagrees with bitmap"));
                }

                let min_num = parse_encoded_number(bytes, b_off + 4)?;
                let max_num = parse_encoded_number(bytes, b_off + 4 + ENCODED_NUMBER_BYTES)?;
                if stored_numeric_count == 0 {
                    if min_num != EncodedNumber::Int64(0) || max_num != EncodedNumber::Int64(0) {
                        return Err(corrupt(
                            "empty numeric block must store canonical zero bounds",
                        ));
                    }
                } else {
                    match compare_encoded_numbers(min_num, max_num) {
                        Some(Ordering::Equal) => {}
                        Some(Ordering::Less) if stored_numeric_count > 1 => {}
                        _ => {
                            return Err(corrupt("numeric block has invalid min/max bounds"));
                        }
                    }
                }
            }

            Ok(ParsedFieldEncoding::NumericBlocks {
                presence_mode,
                presence_offset,
                numeric_mode,
                numeric_offset,
                block_rows,
                block_count,
                blocks_offset,
            })
        }
        _ => Err(corrupt(
            "posting filter field unknown encoding discriminant",
        )),
    }
}

impl PostingFilterIndex {
    /// Resident heap bytes owned by this index (backing buffer + metadata tables).
    pub fn resident_bytes(&self) -> usize {
        self.bytes.len()
            + self.clusters.capacity() * size_of::<PostingFilterCluster>()
            + self.posting_boundaries.capacity() * size_of::<u32>()
            + self.fields.capacity() * size_of::<PostingFilterField>()
    }

    pub fn row_count(&self) -> u32 {
        self.row_count
    }

    pub fn cluster_count(&self) -> usize {
        self.clusters.len()
    }

    pub fn cluster_row_count(&self, cluster_idx: usize) -> Option<u32> {
        self.clusters.get(cluster_idx).map(|c| c.row_count)
    }

    pub fn cluster_page_count(&self, cluster_idx: usize) -> Option<usize> {
        self.clusters
            .get(cluster_idx)
            .map(|c| c.page_count as usize)
    }

    pub fn cluster_page_row_range(
        &self,
        cluster_idx: usize,
        page_idx: usize,
    ) -> Option<Range<usize>> {
        let cluster = self.clusters.get(cluster_idx)?;
        if page_idx >= cluster.page_count as usize {
            return None;
        }
        let idx = (cluster.boundary_start as usize).checked_add(page_idx)?;
        let start = *self.posting_boundaries.get(idx)? as usize;
        let end = *self.posting_boundaries.get(idx.checked_add(1)?)? as usize;
        Some(start..end)
    }

    pub fn l0(&self) -> usize {
        self.l0 as usize
    }

    pub fn watermark(&self) -> u64 {
        self.watermark
    }

    pub fn layout_sha256(&self) -> [u8; 32] {
        self.layout_sha256
    }

    /// Evaluate `filter` over one posting page of `cluster_idx`, returning a
    /// page-local three-state mask (`0..page_row_count`).
    pub fn evaluate_cluster_page_mask(
        &self,
        cluster_idx: usize,
        page_idx: usize,
        filter: &Filter,
    ) -> Result<PostingFilterMask, FormatError> {
        let range = self
            .cluster_page_row_range(cluster_idx, page_idx)
            .ok_or_else(|| {
                FormatError::Invalid(format!(
                    "posting filter cluster {cluster_idx} page {page_idx} out of bounds"
                ))
            })?;
        let cluster = self.clusters[cluster_idx];
        if range.start >= range.end
            || range.end > (cluster.row_count as usize)
            || range.len() > (MAX_POSTING_FILTER_ROWS_PER_PAGE as usize)
        {
            return Err(corrupt("posting filter page row range out of bounds"));
        }
        Ok(self.evaluate_cluster_row_range(&cluster, range, filter))
    }

    /// Evaluate `filter` across all rows of `cluster_idx` and return exact
    /// proven and possible row counts without retaining full-cluster bitmaps.
    pub fn evaluate_cluster_cardinality(
        &self,
        cluster_idx: usize,
        filter: &Filter,
    ) -> Result<FilterCardinality, FormatError> {
        let cluster = self.clusters.get(cluster_idx).ok_or_else(|| {
            FormatError::Invalid(format!(
                "posting filter cluster {cluster_idx} out of bounds"
            ))
        })?;
        let max_cluster_rows = cluster
            .page_count
            .checked_mul(MAX_POSTING_FILTER_ROWS_PER_PAGE)
            .ok_or_else(|| corrupt("posting filter cluster row capacity overflow"))?;
        if cluster.row_count > MAX_POSTING_FILTER_ROWS_PER_CLUSTER
            || cluster.row_count > max_cluster_rows
        {
            return Err(corrupt(
                "posting filter cluster row_count exceeds page capacity",
            ));
        }
        let total = cluster.row_count as usize;
        if total == 0 {
            return Ok(FilterCardinality::default());
        }

        let mut proven_rows = 0u64;
        let mut possible_rows = 0u64;
        let mut start = 0usize;
        while start < total {
            let end = start
                .checked_add(CARDINALITY_CHUNK_ROWS)
                .map_or(total, |next| next.min(total));
            let mask = self.evaluate_cluster_row_range(cluster, start..end, filter);
            proven_rows += mask.proven_count() as u64;
            possible_rows += mask.possible_count() as u64;
            start = end;
        }
        Ok(FilterCardinality {
            total_rows: total as u64,
            proven_rows,
            possible_rows,
        })
    }

    fn evaluate_cluster_row_range(
        &self,
        cluster: &PostingFilterCluster,
        rows: Range<usize>,
        filter: &Filter,
    ) -> PostingFilterMask {
        let len = rows.len();
        match filter {
            Filter::And { filters } => {
                let mut acc = PostingFilterMask::all_proven(len);
                for child in filters {
                    let child_mask = self.evaluate_cluster_row_range(cluster, rows.clone(), child);
                    acc.and_assign(&child_mask);
                    if acc.is_all_rejected() {
                        break;
                    }
                }
                acc
            }
            Filter::Or { filters } => {
                let mut acc = PostingFilterMask::all_rejected(len);
                for child in filters {
                    let child_mask = self.evaluate_cluster_row_range(cluster, rows.clone(), child);
                    acc.or_assign(&child_mask);
                    if acc.is_all_proven() {
                        break;
                    }
                }
                acc
            }
            _ => {
                let Some(field_name) = filter_leaf_field(filter) else {
                    return PostingFilterMask::all_unresolved(len);
                };
                let Some(field) = self.find_cluster_field(cluster, field_name) else {
                    return PostingFilterMask::all_unresolved(len);
                };
                self.evaluate_leaf_field(cluster.row_count as usize, field, rows, filter)
            }
        }
    }

    fn field_name(&self, field: &PostingFilterField) -> &str {
        let start = field.name_offset as usize;
        let end = start + usize::from(field.name_len);
        std::str::from_utf8(&self.bytes[start..end]).expect("validated UTF-8 field name")
    }

    fn find_cluster_field(
        &self,
        cluster: &PostingFilterCluster,
        target: &str,
    ) -> Option<&PostingFilterField> {
        let slice = &self.fields[cluster.field_start as usize..cluster.field_end as usize];
        slice
            .binary_search_by(|field| self.field_name(field).cmp(target))
            .ok()
            .map(|idx| &slice[idx])
    }

    fn presence_slice(
        &self,
        cluster_rows: usize,
        mode: PresenceMode,
        offset: u32,
    ) -> Option<&[u8]> {
        if mode == PresenceMode::Bitmap {
            let start = offset as usize;
            let end = start + cluster_rows.div_ceil(8);
            Some(&self.bytes[start..end])
        } else {
            None
        }
    }

    fn evaluate_leaf_field(
        &self,
        cluster_rows: usize,
        field: &PostingFilterField,
        rows: Range<usize>,
        filter: &Filter,
    ) -> PostingFilterMask {
        match field.encoding {
            ParsedFieldEncoding::Presence {
                presence_mode,
                presence_offset,
            } => {
                let p_slice = self.presence_slice(cluster_rows, presence_mode, presence_offset);
                evaluate_presence_leaf(presence_mode, p_slice, rows, filter)
            }
            ParsedFieldEncoding::Constant {
                presence_mode,
                presence_offset,
                value_offset,
                value_end,
            } => {
                let p_slice = self.presence_slice(cluster_rows, presence_mode, presence_offset);
                let (scalar, _) =
                    parse_encoded_scalar(&self.bytes, value_offset as usize, value_end as usize)
                        .expect("validated constant scalar");
                let value = canonical_scalar_to_json(&scalar);
                let present_match = matches_field_value(filter, Some(&value)).unwrap_or(false);
                let absent_match = matches_field_value(filter, None).unwrap_or(false);
                exact_mask_from_presence_pair(
                    presence_mode,
                    p_slice,
                    rows,
                    present_match,
                    absent_match,
                )
            }
            ParsedFieldEncoding::Dictionary {
                presence_mode,
                presence_offset,
                dict_offset,
                dict_len,
                bits_per_code,
                codes_offset,
            } => {
                let p_slice = self.presence_slice(cluster_rows, presence_mode, presence_offset);
                let absent_match = matches_field_value(filter, None).unwrap_or(false);
                let mut dict_match = [0u64; 4];
                let mut matched_dict_entries = 0u16;
                let mut cursor = dict_offset as usize;
                let codes_start = codes_offset as usize;
                for entry_idx in 0..dict_len {
                    let (scalar, next) = parse_encoded_scalar(&self.bytes, cursor, codes_start)
                        .expect("validated dictionary scalar");
                    cursor = next;
                    let value = canonical_scalar_to_json(&scalar);
                    if matches_field_value(filter, Some(&value)).unwrap_or(false) {
                        dict_match[(entry_idx / 64) as usize] |= 1u64 << (entry_idx % 64);
                        matched_dict_entries += 1;
                    }
                }

                if matched_dict_entries == dict_len {
                    return exact_mask_from_presence_pair(
                        presence_mode,
                        p_slice,
                        rows,
                        true,
                        absent_match,
                    );
                }
                if matched_dict_entries == 0 {
                    return exact_mask_from_presence_pair(
                        presence_mode,
                        p_slice,
                        rows,
                        false,
                        absent_match,
                    );
                }

                let total_bits = cluster_rows * usize::from(bits_per_code);
                let codes = &self.bytes[codes_start..codes_start + total_bits.div_ceil(8)];
                let len = rows.len();
                let mut mask = PostingFilterMask::all_rejected(len);
                for (local_idx, row_idx) in rows.enumerate() {
                    let is_match = if row_is_present(presence_mode, p_slice, row_idx) {
                        let code = unpack_code(codes, row_idx, bits_per_code);
                        (dict_match[(code / 64) as usize] & (1u64 << (code % 64))) != 0
                    } else {
                        absent_match
                    };
                    if is_match {
                        let w = local_idx / 64;
                        let bit = 1u64 << (local_idx % 64);
                        mask.possible[w] |= bit;
                        mask.proven[w] |= bit;
                    }
                }
                mask
            }
            ParsedFieldEncoding::NumericBlocks {
                presence_mode,
                presence_offset,
                numeric_mode,
                numeric_offset,
                block_rows,
                block_count,
                blocks_offset,
            } => {
                let p_slice = self.presence_slice(cluster_rows, presence_mode, presence_offset);
                let n_slice = if numeric_mode == NumericMode::Bitmap {
                    let start = numeric_offset as usize;
                    let end = start + cluster_rows.div_ceil(8);
                    Some(&self.bytes[start..end])
                } else {
                    None
                };
                let blocks_start = blocks_offset as usize;
                let blocks_end = blocks_start + (block_count as usize) * NUMERIC_BLOCK_BYTES;
                evaluate_numeric_blocks_leaf(
                    presence_mode,
                    p_slice,
                    numeric_mode,
                    n_slice,
                    usize::from(block_rows),
                    &self.bytes[blocks_start..blocks_end],
                    rows,
                    filter,
                )
            }
        }
    }
}

fn evaluate_presence_leaf(
    presence_mode: PresenceMode,
    p_slice: Option<&[u8]>,
    rows: Range<usize>,
    filter: &Filter,
) -> PostingFilterMask {
    if let Filter::Exists { exists, .. } = filter {
        return exact_mask_from_presence_pair(presence_mode, p_slice, rows, *exists, !*exists);
    }

    let absent_proof = match matches_field_value(filter, None) {
        Some(true) => FilterProof::Proven,
        Some(false) => FilterProof::Rejected,
        None => FilterProof::Unresolved,
    };
    let present_proof = match filter {
        Filter::In { values, .. } if values.is_empty() => FilterProof::Rejected,
        Filter::Nin { values, .. } if values.is_empty() => FilterProof::Proven,
        _ => FilterProof::Unresolved,
    };
    mask_from_presence_proofs(presence_mode, p_slice, rows, present_proof, absent_proof)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_numeric_blocks_leaf(
    presence_mode: PresenceMode,
    p_slice: Option<&[u8]>,
    numeric_mode: NumericMode,
    n_slice: Option<&[u8]>,
    block_rows: usize,
    blocks_bytes: &[u8],
    rows: Range<usize>,
    filter: &Filter,
) -> PostingFilterMask {
    if let Filter::Exists { exists, .. } = filter {
        return exact_mask_from_presence_pair(presence_mode, p_slice, rows, *exists, !*exists);
    }

    let absent_proof = match matches_field_value(filter, None) {
        Some(true) => FilterProof::Proven,
        Some(false) => FilterProof::Rejected,
        None => FilterProof::Unresolved,
    };

    let non_numeric_proof = match filter {
        Filter::NumericEq { .. }
        | Filter::Gt { .. }
        | Filter::Gte { .. }
        | Filter::Lt { .. }
        | Filter::Lte { .. } => FilterProof::Rejected,
        Filter::NumericNe { .. } => FilterProof::Proven,
        Filter::Eq { value, .. } => {
            if value.is_number() {
                FilterProof::Rejected
            } else {
                FilterProof::Unresolved
            }
        }
        Filter::Ne { value, .. } => {
            if value.is_number() {
                FilterProof::Proven
            } else {
                FilterProof::Unresolved
            }
        }
        Filter::In { values, .. } => {
            if values.iter().any(|v| !v.is_number()) {
                FilterProof::Unresolved
            } else {
                FilterProof::Rejected
            }
        }
        Filter::Nin { values, .. } => {
            if values.iter().any(|v| !v.is_number()) {
                FilterProof::Unresolved
            } else {
                FilterProof::Proven
            }
        }
        Filter::Exists { .. } | Filter::And { .. } | Filter::Or { .. } => FilterProof::Unresolved,
    };

    let len = rows.len();
    let mut mask = PostingFilterMask::all_rejected(len);
    let mut row_idx = rows.start;
    while row_idx < rows.end {
        let block_idx = row_idx / block_rows;
        let block_end = ((block_idx + 1) * block_rows).min(rows.end);
        let b_off = block_idx * NUMERIC_BLOCK_BYTES;
        let block_numeric_count =
            u16::from_le_bytes([blocks_bytes[b_off + 2], blocks_bytes[b_off + 3]]);

        let numeric_proof = if block_numeric_count == 0 {
            FilterProof::Rejected
        } else {
            let min_num =
                parse_encoded_number(blocks_bytes, b_off + 4).expect("validated block min");
            let max_num = parse_encoded_number(blocks_bytes, b_off + 4 + ENCODED_NUMBER_BYTES)
                .expect("validated block max");
            evaluate_numeric_interval_proof(min_num, max_num, filter)
        };

        for r in row_idx..block_end {
            let proof = if !row_is_present(presence_mode, p_slice, r) {
                absent_proof
            } else if row_is_numeric(presence_mode, p_slice, numeric_mode, n_slice, r) {
                numeric_proof
            } else {
                non_numeric_proof
            };
            let local_idx = r - rows.start;
            let w = local_idx / 64;
            let bit = 1u64 << (local_idx % 64);
            match proof {
                FilterProof::Rejected => {}
                FilterProof::Proven => {
                    mask.possible[w] |= bit;
                    mask.proven[w] |= bit;
                }
                FilterProof::Unresolved => {
                    mask.possible[w] |= bit;
                }
            }
        }
        row_idx = block_end;
    }
    mask
}

fn evaluate_numeric_interval_proof(
    min_num: EncodedNumber,
    max_num: EncodedNumber,
    filter: &Filter,
) -> FilterProof {
    let Some(min_json) = encoded_number_to_json(min_num) else {
        return FilterProof::Unresolved;
    };
    let Some(max_json) = encoded_number_to_json(max_num) else {
        return FilterProof::Unresolved;
    };

    match filter {
        Filter::Gt { value, .. } => {
            if value.as_f64().is_none_or(|f| !f.is_finite()) {
                return FilterProof::Rejected;
            }
            if compare_numbers(&min_json, value) == Some(Ordering::Greater) {
                FilterProof::Proven
            } else if matches!(
                compare_numbers(&max_json, value),
                Some(Ordering::Less | Ordering::Equal)
            ) {
                FilterProof::Rejected
            } else {
                FilterProof::Unresolved
            }
        }
        Filter::Gte { value, .. } => {
            if value.as_f64().is_none_or(|f| !f.is_finite()) {
                return FilterProof::Rejected;
            }
            if matches!(
                compare_numbers(&min_json, value),
                Some(Ordering::Greater | Ordering::Equal)
            ) {
                FilterProof::Proven
            } else if compare_numbers(&max_json, value) == Some(Ordering::Less) {
                FilterProof::Rejected
            } else {
                FilterProof::Unresolved
            }
        }
        Filter::Lt { value, .. } => {
            if value.as_f64().is_none_or(|f| !f.is_finite()) {
                return FilterProof::Rejected;
            }
            if compare_numbers(&max_json, value) == Some(Ordering::Less) {
                FilterProof::Proven
            } else if matches!(
                compare_numbers(&min_json, value),
                Some(Ordering::Greater | Ordering::Equal)
            ) {
                FilterProof::Rejected
            } else {
                FilterProof::Unresolved
            }
        }
        Filter::Lte { value, .. } => {
            if value.as_f64().is_none_or(|f| !f.is_finite()) {
                return FilterProof::Rejected;
            }
            if matches!(
                compare_numbers(&max_json, value),
                Some(Ordering::Less | Ordering::Equal)
            ) {
                FilterProof::Proven
            } else if compare_numbers(&min_json, value) == Some(Ordering::Greater) {
                FilterProof::Rejected
            } else {
                FilterProof::Unresolved
            }
        }
        Filter::NumericEq { value, .. } => {
            if value.as_f64().is_none_or(|f| !f.is_finite()) {
                return FilterProof::Rejected;
            }
            let cmp_min = compare_numbers(&min_json, value);
            let cmp_max = compare_numbers(&max_json, value);
            if cmp_min == Some(Ordering::Greater) || cmp_max == Some(Ordering::Less) {
                FilterProof::Rejected
            } else if cmp_min == Some(Ordering::Equal) && cmp_max == Some(Ordering::Equal) {
                FilterProof::Proven
            } else {
                FilterProof::Unresolved
            }
        }
        Filter::NumericNe { value, .. } => {
            if value.as_f64().is_none_or(|f| !f.is_finite()) {
                return FilterProof::Proven;
            }
            let cmp_min = compare_numbers(&min_json, value);
            let cmp_max = compare_numbers(&max_json, value);
            if cmp_min == Some(Ordering::Greater) || cmp_max == Some(Ordering::Less) {
                FilterProof::Proven
            } else if cmp_min == Some(Ordering::Equal) && cmp_max == Some(Ordering::Equal) {
                FilterProof::Rejected
            } else {
                FilterProof::Unresolved
            }
        }
        Filter::Eq { value, .. } => match value.as_number() {
            None => FilterProof::Rejected,
            Some(num) => {
                if !number_overlaps_interval(&min_json, &max_json, num) {
                    FilterProof::Rejected
                } else {
                    FilterProof::Unresolved
                }
            }
        },
        Filter::Ne { value, .. } => match value.as_number() {
            None => FilterProof::Proven,
            Some(num) => {
                if !number_overlaps_interval(&min_json, &max_json, num) {
                    FilterProof::Proven
                } else {
                    FilterProof::Unresolved
                }
            }
        },
        Filter::In { values, .. } => {
            let any_overlap = values
                .iter()
                .filter_map(serde_json::Value::as_number)
                .any(|num| number_overlaps_interval(&min_json, &max_json, num));
            if any_overlap {
                FilterProof::Unresolved
            } else {
                FilterProof::Rejected
            }
        }
        Filter::Nin { values, .. } => {
            let any_overlap = values
                .iter()
                .filter_map(serde_json::Value::as_number)
                .any(|num| number_overlaps_interval(&min_json, &max_json, num));
            if any_overlap {
                FilterProof::Unresolved
            } else {
                FilterProof::Proven
            }
        }
        Filter::Exists { .. } | Filter::And { .. } | Filter::Or { .. } => FilterProof::Unresolved,
    }
}

fn number_overlaps_interval(
    min_json: &serde_json::Number,
    max_json: &serde_json::Number,
    target: &serde_json::Number,
) -> bool {
    if target.as_f64().is_none_or(|f| !f.is_finite()) {
        return false;
    }
    let ge_min = matches!(
        compare_numbers(min_json, target),
        Some(Ordering::Less | Ordering::Equal)
    );
    let le_max = matches!(
        compare_numbers(max_json, target),
        Some(Ordering::Greater | Ordering::Equal)
    );
    ge_min && le_max
}

fn exact_mask_from_presence_pair(
    presence_mode: PresenceMode,
    p_slice: Option<&[u8]>,
    rows: Range<usize>,
    present_match: bool,
    absent_match: bool,
) -> PostingFilterMask {
    let present_proof = if present_match {
        FilterProof::Proven
    } else {
        FilterProof::Rejected
    };
    let absent_proof = if absent_match {
        FilterProof::Proven
    } else {
        FilterProof::Rejected
    };
    mask_from_presence_proofs(presence_mode, p_slice, rows, present_proof, absent_proof)
}

fn mask_from_presence_proofs(
    presence_mode: PresenceMode,
    p_slice: Option<&[u8]>,
    rows: Range<usize>,
    present_proof: FilterProof,
    absent_proof: FilterProof,
) -> PostingFilterMask {
    let len = rows.len();
    if present_proof == absent_proof {
        return mask_from_uniform_proof(len, present_proof);
    }
    match presence_mode {
        PresenceMode::AllPresent => mask_from_uniform_proof(len, present_proof),
        PresenceMode::AllAbsent => mask_from_uniform_proof(len, absent_proof),
        PresenceMode::Bitmap => {
            let mut mask = PostingFilterMask::all_rejected(len);
            for (local_idx, row_idx) in rows.enumerate() {
                let proof = if row_is_present(presence_mode, p_slice, row_idx) {
                    present_proof
                } else {
                    absent_proof
                };
                let w = local_idx / 64;
                let bit = 1u64 << (local_idx % 64);
                match proof {
                    FilterProof::Rejected => {}
                    FilterProof::Proven => {
                        mask.possible[w] |= bit;
                        mask.proven[w] |= bit;
                    }
                    FilterProof::Unresolved => {
                        mask.possible[w] |= bit;
                    }
                }
            }
            mask
        }
    }
}

fn mask_from_uniform_proof(row_count: usize, proof: FilterProof) -> PostingFilterMask {
    match proof {
        FilterProof::Rejected => PostingFilterMask::all_rejected(row_count),
        FilterProof::Proven => PostingFilterMask::all_proven(row_count),
        FilterProof::Unresolved => PostingFilterMask::all_unresolved(row_count),
    }
}

fn filter_leaf_field(filter: &Filter) -> Option<&str> {
    match filter {
        Filter::Eq { field, .. }
        | Filter::NumericEq { field, .. }
        | Filter::Ne { field, .. }
        | Filter::NumericNe { field, .. }
        | Filter::Gt { field, .. }
        | Filter::Gte { field, .. }
        | Filter::Lt { field, .. }
        | Filter::Lte { field, .. }
        | Filter::In { field, .. }
        | Filter::Nin { field, .. }
        | Filter::Exists { field, .. } => Some(field),
        Filter::And { .. } | Filter::Or { .. } => None,
    }
}

fn canonical_scalar_from_json(value: &serde_json::Value) -> Option<CanonicalScalar> {
    match value {
        serde_json::Value::Null => Some(CanonicalScalar::Null),
        serde_json::Value::Bool(b) => Some(CanonicalScalar::Bool(*b)),
        serde_json::Value::Number(n) => {
            if n.is_f64() {
                let f = n.as_f64()?;
                if !f.is_finite() {
                    return None;
                }
                let normalized = if f == 0.0 { 0.0 } else { f };
                Some(CanonicalScalar::Float(normalized.to_bits()))
            } else if let Some(u) = n.as_u64() {
                Some(CanonicalScalar::PosInt(u))
            } else {
                n.as_i64().map(CanonicalScalar::NegInt)
            }
        }
        serde_json::Value::String(s) => Some(CanonicalScalar::String(s.clone())),
        serde_json::Value::Array(_) | serde_json::Value::Object(_) => None,
    }
}

fn canonical_scalar_to_json(scalar: &CanonicalScalar) -> serde_json::Value {
    match scalar {
        CanonicalScalar::Null => serde_json::Value::Null,
        CanonicalScalar::Bool(b) => serde_json::Value::Bool(*b),
        CanonicalScalar::NegInt(i) => serde_json::Value::Number(serde_json::Number::from(*i)),
        CanonicalScalar::PosInt(u) => serde_json::Value::Number(serde_json::Number::from(*u)),
        CanonicalScalar::Float(bits) => {
            let f = f64::from_bits(*bits);
            serde_json::Value::Number(
                serde_json::Number::from_f64(f).expect("validated finite float"),
            )
        }
        CanonicalScalar::String(s) => serde_json::Value::String(s.clone()),
    }
}

fn encode_canonical_scalar(out: &mut Vec<u8>, scalar: &CanonicalScalar) {
    match scalar {
        CanonicalScalar::Null => out.push(SCALAR_TAG_NULL),
        CanonicalScalar::Bool(false) => out.push(SCALAR_TAG_BOOL_FALSE),
        CanonicalScalar::Bool(true) => out.push(SCALAR_TAG_BOOL_TRUE),
        CanonicalScalar::NegInt(i) => {
            out.push(SCALAR_TAG_INT64);
            out.extend_from_slice(&i.to_le_bytes());
        }
        CanonicalScalar::PosInt(u) => {
            if let Ok(i) = i64::try_from(*u) {
                out.push(SCALAR_TAG_INT64);
                out.extend_from_slice(&i.to_le_bytes());
            } else {
                out.push(SCALAR_TAG_UINT64);
                out.extend_from_slice(&u.to_le_bytes());
            }
        }
        CanonicalScalar::Float(bits) => {
            out.push(SCALAR_TAG_FLOAT64);
            out.extend_from_slice(&bits.to_le_bytes());
        }
        CanonicalScalar::String(s) => {
            out.push(SCALAR_TAG_STRING);
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }
    }
}

fn parse_encoded_scalar(
    bytes: &[u8],
    offset: usize,
    limit: usize,
) -> Result<(CanonicalScalar, usize), FormatError> {
    if offset >= limit {
        return Err(corrupt("encoded scalar truncated before tag"));
    }
    let tag = bytes[offset];
    let after_tag = offset
        .checked_add(1)
        .ok_or_else(|| corrupt("scalar offset overflow"))?;
    match tag {
        SCALAR_TAG_NULL => Ok((CanonicalScalar::Null, after_tag)),
        SCALAR_TAG_BOOL_FALSE => Ok((CanonicalScalar::Bool(false), after_tag)),
        SCALAR_TAG_BOOL_TRUE => Ok((CanonicalScalar::Bool(true), after_tag)),
        SCALAR_TAG_INT64 => {
            let end = after_tag
                .checked_add(8)
                .ok_or_else(|| corrupt("int64 scalar end overflow"))?;
            if end > limit {
                return Err(corrupt("int64 scalar truncated"));
            }
            let val = i64::from_le_bytes(
                bytes[after_tag..end]
                    .try_into()
                    .map_err(|_| corrupt("int64 scalar slice failed"))?,
            );
            let scalar = if val < 0 {
                CanonicalScalar::NegInt(val)
            } else {
                CanonicalScalar::PosInt(val as u64)
            };
            Ok((scalar, end))
        }
        SCALAR_TAG_UINT64 => {
            let end = after_tag
                .checked_add(8)
                .ok_or_else(|| corrupt("uint64 scalar end overflow"))?;
            if end > limit {
                return Err(corrupt("uint64 scalar truncated"));
            }
            let val = u64::from_le_bytes(
                bytes[after_tag..end]
                    .try_into()
                    .map_err(|_| corrupt("uint64 scalar slice failed"))?,
            );
            Ok((CanonicalScalar::PosInt(val), end))
        }
        SCALAR_TAG_FLOAT64 => {
            let end = after_tag
                .checked_add(8)
                .ok_or_else(|| corrupt("float64 scalar end overflow"))?;
            if end > limit {
                return Err(corrupt("float64 scalar truncated"));
            }
            let bits = u64::from_le_bytes(
                bytes[after_tag..end]
                    .try_into()
                    .map_err(|_| corrupt("float64 scalar slice failed"))?,
            );
            let f = f64::from_bits(bits);
            if !f.is_finite() {
                return Err(corrupt("float64 scalar must be finite"));
            }
            let normalized = if f == 0.0 { 0.0 } else { f };
            Ok((CanonicalScalar::Float(normalized.to_bits()), end))
        }
        SCALAR_TAG_STRING => {
            let len_end = after_tag
                .checked_add(4)
                .ok_or_else(|| corrupt("string scalar len overflow"))?;
            if len_end > limit {
                return Err(corrupt("string scalar length truncated"));
            }
            let len = read_u32_le(bytes, after_tag)? as usize;
            if len > MAX_METADATA_BYTES {
                return Err(corrupt("string scalar exceeds metadata limit"));
            }
            let str_end = len_end
                .checked_add(len)
                .ok_or_else(|| corrupt("string scalar end overflow"))?;
            if str_end > limit {
                return Err(corrupt("string scalar body truncated"));
            }
            let s = std::str::from_utf8(&bytes[len_end..str_end])
                .map_err(|_| corrupt("string scalar invalid UTF-8"))?;
            Ok((CanonicalScalar::String(s.to_owned()), str_end))
        }
        _ => Err(corrupt("unknown scalar tag")),
    }
}

fn encoded_number_from_json(number: &serde_json::Number) -> Option<EncodedNumber> {
    if number.is_f64() {
        let f = number.as_f64()?;
        if !f.is_finite() {
            return None;
        }
        let normalized = if f == 0.0 { 0.0 } else { f };
        Some(EncodedNumber::Float64(normalized))
    } else if let Some(i) = number.as_i64() {
        Some(EncodedNumber::Int64(i))
    } else {
        number.as_u64().map(EncodedNumber::UInt64)
    }
}

fn encoded_number_to_json(number: EncodedNumber) -> Option<serde_json::Number> {
    match number {
        EncodedNumber::Int64(i) => Some(serde_json::Number::from(i)),
        EncodedNumber::UInt64(u) => Some(serde_json::Number::from(u)),
        EncodedNumber::Float64(f) => serde_json::Number::from_f64(f),
    }
}

fn compare_encoded_numbers(left: EncodedNumber, right: EncodedNumber) -> Option<Ordering> {
    let l = encoded_number_to_json(left)?;
    let r = encoded_number_to_json(right)?;
    compare_numbers(&l, &r)
}

fn encode_number_bytes(out: &mut Vec<u8>, number: EncodedNumber) {
    match number {
        EncodedNumber::Int64(i) => {
            out.push(SCALAR_TAG_INT64);
            out.extend_from_slice(&i.to_le_bytes());
        }
        EncodedNumber::UInt64(u) => {
            out.push(SCALAR_TAG_UINT64);
            out.extend_from_slice(&u.to_le_bytes());
        }
        EncodedNumber::Float64(f) => {
            out.push(SCALAR_TAG_FLOAT64);
            out.extend_from_slice(&f.to_bits().to_le_bytes());
        }
    }
}

fn parse_encoded_number(bytes: &[u8], offset: usize) -> Result<EncodedNumber, FormatError> {
    let end = offset
        .checked_add(ENCODED_NUMBER_BYTES)
        .ok_or_else(|| corrupt("encoded number offset overflow"))?;
    if end > bytes.len() {
        return Err(corrupt("encoded number truncated"));
    }
    let tag = bytes[offset];
    let raw: [u8; 8] = bytes[offset + 1..end]
        .try_into()
        .map_err(|_| corrupt("encoded number payload slice failed"))?;
    match tag {
        SCALAR_TAG_INT64 => Ok(EncodedNumber::Int64(i64::from_le_bytes(raw))),
        SCALAR_TAG_UINT64 => Ok(EncodedNumber::UInt64(u64::from_le_bytes(raw))),
        SCALAR_TAG_FLOAT64 => {
            let f = f64::from_bits(u64::from_le_bytes(raw));
            if !f.is_finite() {
                return Err(corrupt("encoded number float64 must be finite"));
            }
            Ok(EncodedNumber::Float64(f))
        }
        _ => Err(corrupt("invalid encoded number tag")),
    }
}

fn parse_presence_mode(byte: u8) -> Result<PresenceMode, FormatError> {
    match byte {
        PRESENCE_ALL_PRESENT => Ok(PresenceMode::AllPresent),
        PRESENCE_ALL_ABSENT => Ok(PresenceMode::AllAbsent),
        PRESENCE_BITMAP => Ok(PresenceMode::Bitmap),
        _ => Err(corrupt("invalid presence mode discriminant")),
    }
}

fn parse_numeric_mode(byte: u8) -> Result<NumericMode, FormatError> {
    match byte {
        NUMERIC_ALL_PRESENT => Ok(NumericMode::AllPresentNumeric),
        NUMERIC_NONE => Ok(NumericMode::NoneNumeric),
        NUMERIC_BITMAP => Ok(NumericMode::Bitmap),
        _ => Err(corrupt("invalid numeric mode discriminant")),
    }
}

fn required_bits_per_code(dict_len: u16) -> u8 {
    debug_assert!(dict_len >= 2);
    ((dict_len - 1).ilog2() as u8) + 1
}

fn pack_code(codes: &mut [u8], row_idx: usize, bits_per_code: u8, code: u16) {
    let bits = usize::from(bits_per_code);
    let bit_pos = row_idx * bits;
    let byte_idx = bit_pos / 8;
    let bit_shift = bit_pos % 8;
    let shifted = code << bit_shift;
    codes[byte_idx] |= (shifted & 0xff) as u8;
    if bit_shift + bits > 8 {
        codes[byte_idx + 1] |= (shifted >> 8) as u8;
    }
}

fn unpack_code(codes: &[u8], row_idx: usize, bits_per_code: u8) -> u16 {
    let bits = usize::from(bits_per_code);
    let bit_pos = row_idx * bits;
    let byte_idx = bit_pos / 8;
    let bit_shift = bit_pos % 8;
    let lo = u16::from(codes[byte_idx]);
    let hi = if bit_shift + bits > 8 {
        u16::from(codes[byte_idx + 1])
    } else {
        0
    };
    let mask = (1u16 << bits) - 1;
    ((lo | (hi << 8)) >> bit_shift) & mask
}

fn row_is_present(mode: PresenceMode, slice: Option<&[u8]>, row_idx: usize) -> bool {
    match mode {
        PresenceMode::AllPresent => true,
        PresenceMode::AllAbsent => false,
        PresenceMode::Bitmap => {
            let bits = slice.expect("presence bitmap slice");
            (bits[row_idx / 8] & (1u8 << (row_idx % 8))) != 0
        }
    }
}

fn row_is_numeric(
    presence_mode: PresenceMode,
    p_slice: Option<&[u8]>,
    numeric_mode: NumericMode,
    n_slice: Option<&[u8]>,
    row_idx: usize,
) -> bool {
    match numeric_mode {
        NumericMode::AllPresentNumeric => row_is_present(presence_mode, p_slice, row_idx),
        NumericMode::NoneNumeric => false,
        NumericMode::Bitmap => {
            let bits = n_slice.expect("numeric bitmap slice");
            (bits[row_idx / 8] & (1u8 << (row_idx % 8))) != 0
        }
    }
}

fn count_numeric_rows_in_range(
    presence_mode: PresenceMode,
    p_slice: Option<&[u8]>,
    numeric_mode: NumericMode,
    n_slice: Option<&[u8]>,
    rows: Range<usize>,
) -> usize {
    match numeric_mode {
        NumericMode::NoneNumeric => 0,
        NumericMode::AllPresentNumeric => match presence_mode {
            PresenceMode::AllPresent => rows.len(),
            PresenceMode::AllAbsent => 0,
            PresenceMode::Bitmap => rows
                .filter(|&r| row_is_present(presence_mode, p_slice, r))
                .count(),
        },
        NumericMode::Bitmap => rows
            .filter(|&r| row_is_numeric(presence_mode, p_slice, numeric_mode, n_slice, r))
            .count(),
    }
}

fn validate_bitmap_padding(bitmap: &[u8], used_bits: usize) -> Result<(), FormatError> {
    let rem = used_bits % 8;
    if rem == 0 {
        return Ok(());
    }
    let Some(&last) = bitmap.last() else {
        return Err(corrupt("bitmap unexpectedly empty"));
    };
    let pad_mask = !((1u8 << rem) - 1);
    if last & pad_mask != 0 {
        return Err(corrupt("bitmap has non-zero trailing padding bits"));
    }
    Ok(())
}

fn clear_tail_bits(words: &mut [u64], row_count: usize) {
    let rem = row_count % 64;
    if rem != 0
        && let Some(last) = words.last_mut()
    {
        *last &= (1u64 << rem) - 1;
    }
}

fn read_u16_le(bytes: &[u8], offset: usize) -> Result<u16, FormatError> {
    let end = offset
        .checked_add(2)
        .ok_or_else(|| corrupt("u16 read offset overflow"))?;
    if end > bytes.len() {
        return Err(corrupt("truncated u16"));
    }
    Ok(u16::from_le_bytes([bytes[offset], bytes[offset + 1]]))
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32, FormatError> {
    let end = offset
        .checked_add(4)
        .ok_or_else(|| corrupt("u32 read offset overflow"))?;
    if end > bytes.len() {
        return Err(corrupt("truncated u32"));
    }
    Ok(u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ]))
}

fn read_u64_le(bytes: &[u8], offset: usize) -> Result<u64, FormatError> {
    let end = offset
        .checked_add(8)
        .ok_or_else(|| corrupt("u64 read offset overflow"))?;
    if end > bytes.len() {
        return Err(corrupt("truncated u64"));
    }
    Ok(u64::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
        bytes[offset + 4],
        bytes[offset + 5],
        bytes[offset + 6],
        bytes[offset + 7],
    ]))
}

fn corrupt(message: &str) -> FormatError {
    FormatError::Corrupt(message.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use s3v_proto::Document;
    use serde_json::{Number, Value, json};

    fn make_doc(idx: usize, metadata: BTreeMap<String, Value>) -> VersionedDocument {
        VersionedDocument {
            sequence: (idx as u64) + 1,
            document: Document {
                key: format!("doc-{idx:05}"),
                vector: vec![1.0, 0.0],
                text: None,
                metadata,
            },
        }
    }

    fn sample_index_id() -> IndexId {
        IndexId {
            tenant: "tenant-a".into(),
            index: "idx-main".into(),
        }
    }

    fn sample_schema() -> IndexSchema {
        IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Cosine,
        }
    }

    fn sample_object_ref(key: &str, bytes: u64) -> ObjectRef {
        ObjectRef {
            key: key.into(),
            sha256: "a".repeat(64),
            bytes,
        }
    }

    fn f64_num(value: f64) -> Number {
        Number::from_f64(value).expect("finite f64")
    }

    fn assert_mask_sound_against_exact(
        mask: &PostingFilterMask,
        rows: &[VersionedDocument],
        filter: &Filter,
        case_name: &str,
    ) {
        assert_eq!(mask.row_count, rows.len(), "{case_name}: row_count");
        assert_eq!(
            mask.possible.len(),
            rows.len().div_ceil(64),
            "{case_name}: possible words"
        );
        assert_eq!(
            mask.proven.len(),
            mask.possible.len(),
            "{case_name}: proven words"
        );
        for (w, (&possible, &proven)) in mask.possible.iter().zip(&mask.proven).enumerate() {
            assert_eq!(
                proven & !possible,
                0,
                "{case_name}: proven must be subset of possible at word {w}"
            );
        }
        let rem = rows.len() % 64;
        if rem != 0 {
            let tail_mask = !((1u64 << rem) - 1);
            assert_eq!(
                mask.possible.last().copied().unwrap_or(0) & tail_mask,
                0,
                "{case_name}: possible tail bits must be cleared"
            );
            assert_eq!(
                mask.proven.last().copied().unwrap_or(0) & tail_mask,
                0,
                "{case_name}: proven tail bits must be cleared"
            );
        }

        for (idx, row) in rows.iter().enumerate() {
            let exact = s3v_filter::matches(filter, &row.document.metadata);
            let proof = mask.row_proof(idx);
            match proof {
                FilterProof::Proven => {
                    assert!(
                        exact,
                        "{case_name}: false positive in Proven at row {idx} for filter {filter:?}"
                    );
                }
                FilterProof::Rejected => {
                    assert!(
                        !exact,
                        "{case_name}: false negative in Rejected at row {idx} for filter {filter:?}"
                    );
                }
                FilterProof::Unresolved => {}
            }
        }
    }

    #[test]
    fn posting_filter_ref_serializes_hex_sha256_and_rejects_unknown_fields() {
        let digest = [0xab; 32];
        let pref = PostingFilterRef {
            object: sample_object_ref(
                "v1/tenants/tenant-a/indexes/idx-main/checkpoints/11111111-1111-4111-8111-111111111111/l1-filters/0",
                512,
            ),
            plaintext_bytes: 496,
            row_count: 120,
            layout_sha256: digest,
        };
        let encoded = serde_json::to_string(&pref).expect("serialize");
        let hex = "ab".repeat(32);
        assert!(encoded.contains(&format!("\"layout_sha256\":\"{hex}\"")));
        let decoded: PostingFilterRef = serde_json::from_str(&encoded).expect("deserialize");
        assert_eq!(decoded, pref);

        let with_extra = encoded.replace("}", ",\"extra\":1}");
        assert!(serde_json::from_str::<PostingFilterRef>(&with_extra).is_err());

        let bad_hex = encoded.replace(&hex, "zz");
        assert!(serde_json::from_str::<PostingFilterRef>(&bad_hex).is_err());

        let array_digest = encoded.replace(&format!("\"{hex}\""), "[0,0,0]");
        assert!(serde_json::from_str::<PostingFilterRef>(&array_digest).is_err());
    }

    #[test]
    fn layout_sha256_is_canonical_and_sensitive_to_every_binding_field() {
        let index = sample_index_id();
        let schema = sample_schema();
        let pages_a = [sample_object_ref("k0", 100), sample_object_ref("k1", 200)];
        let offsets_a = [0u32, 32];
        let clusters = [PostingFilterClusterBinding {
            row_count: 64,
            posting_pages: &pages_a,
            posting_row_offsets: &offsets_a,
        }];
        let base = PostingFilterLayoutBinding {
            index: &index,
            schema: &schema,
            l0: 3,
            watermark: 99,
            clusters: &clusters,
        };
        let d_base = compute_posting_filter_layout_sha256(&base);
        assert_eq!(d_base, compute_posting_filter_layout_sha256(&base));

        // Ambiguous concatenation check: ("ab", "c") != ("a", "bc").
        let id_1 = IndexId {
            tenant: "ab".into(),
            index: "c".into(),
        };
        let id_2 = IndexId {
            tenant: "a".into(),
            index: "bc".into(),
        };
        let d1 = compute_posting_filter_layout_sha256(&PostingFilterLayoutBinding {
            index: &id_1,
            ..base
        });
        let d2 = compute_posting_filter_layout_sha256(&PostingFilterLayoutBinding {
            index: &id_2,
            ..base
        });
        assert_ne!(d1, d2);

        // Mutate metric, l0, watermark, offset, page sha256.
        let schema_euclid = IndexSchema {
            metric: Metric::Euclidean,
            ..schema.clone()
        };
        assert_ne!(
            d_base,
            compute_posting_filter_layout_sha256(&PostingFilterLayoutBinding {
                schema: &schema_euclid,
                ..base
            })
        );
        assert_ne!(
            d_base,
            compute_posting_filter_layout_sha256(&PostingFilterLayoutBinding { l0: 4, ..base })
        );
        assert_ne!(
            d_base,
            compute_posting_filter_layout_sha256(&PostingFilterLayoutBinding {
                watermark: 100,
                ..base
            })
        );
        let offsets_b = [0u32, 33];
        let clusters_b = [PostingFilterClusterBinding {
            row_count: 64,
            posting_pages: &pages_a,
            posting_row_offsets: &offsets_b,
        }];
        assert_ne!(
            d_base,
            compute_posting_filter_layout_sha256(&PostingFilterLayoutBinding {
                clusters: &clusters_b,
                ..base
            })
        );
    }

    #[test]
    fn differential_exact_and_sound_across_all_13_filter_variants_and_encodings() {
        // Build a rich cluster exercising Constant, Dictionary (mixed types & edge numbers),
        // NumericBlocks (> dict cardinality), Presence (high-cardinality strings), and omitted fields.
        let row_count = 130usize;
        let mut rows = Vec::with_capacity(row_count);
        for i in 0..row_count {
            let mut meta = BTreeMap::new();
            // Constant on present rows (present on 75% of rows).
            if i % 4 != 0 {
                meta.insert("const_str".into(), json!("fixed"));
            }
            // Constant all-present integer.
            meta.insert("const_int".into(), json!(7));

            // Dictionary mixing missing, null, bool, string, i64, u64, f64, 1 vs 1.0, 0 vs -0.0, 2^53 vs 2^53+1.
            match i % 14 {
                0 => {} // missing
                1 => {
                    meta.insert("mixed_dict".into(), Value::Null);
                }
                2 => {
                    meta.insert("mixed_dict".into(), json!(false));
                }
                3 => {
                    meta.insert("mixed_dict".into(), json!(true));
                }
                4 => {
                    meta.insert("mixed_dict".into(), json!("alpha"));
                }
                5 => {
                    meta.insert("mixed_dict".into(), json!(1));
                }
                6 => {
                    meta.insert("mixed_dict".into(), json!(1.0));
                }
                7 => {
                    meta.insert("mixed_dict".into(), json!(0));
                }
                8 => {
                    meta.insert("mixed_dict".into(), json!(-0.0));
                }
                9 => {
                    meta.insert("mixed_dict".into(), json!(9_007_199_254_740_992_u64));
                }
                10 => {
                    meta.insert("mixed_dict".into(), json!(9_007_199_254_740_993_u64));
                }
                11 => {
                    meta.insert("mixed_dict".into(), json!(i64::MAX));
                }
                12 => {
                    meta.insert("mixed_dict".into(), json!(u64::MAX));
                }
                _ => {
                    meta.insert("mixed_dict".into(), json!(i64::MIN));
                }
            }

            // NumericBlocks (> max_dict_cardinality = 8 in options below), all-numeric monotonic + edge values.
            meta.insert("shard".into(), json!(i as i64));

            // NumericBlocks with mixed numeric + string + missing rows.
            if i % 5 == 0 {
                // missing
            } else if i % 5 == 1 {
                meta.insert("mixed_num".into(), json!(format!("str-{i}")));
            } else if i % 3 == 0 {
                meta.insert("mixed_num".into(), json!((i as f64) + 0.5));
            } else {
                meta.insert("mixed_num".into(), json!(i as i64));
            }

            // High-cardinality string -> Presence encoding.
            if i % 2 == 0 {
                meta.insert("high_str".into(), json!(format!("unique-{i}")));
            }

            // Non-scalar field -> skipped from index -> stays Unresolved.
            meta.insert("unindexed_arr".into(), json!([i]));

            rows.push(make_doc(i, meta));
        }

        let offsets = [0u32, 7, 63, 64, 65, 129];
        let layout_sha = [0x42u8; 32];
        let options = PostingFilterEncodeOptions {
            max_bytes: MAX_POSTING_FILTER_BYTES,
            max_fields_per_cluster: MAX_POSTING_FILTER_FIELDS_PER_CLUSTER,
            max_dict_cardinality: 16,
            numeric_block_rows: 16,
        };
        let encoded = encode_posting_filter_index(
            2,
            555,
            layout_sha,
            &[PostingFilterClusterInput {
                rows: &rows,
                posting_row_offsets: &offsets,
            }],
            options,
        )
        .expect("encode")
        .expect("some bytes");

        let index = decode_posting_filter_index(encoded, 2, 555, layout_sha).expect("decode");
        assert_eq!(index.l0(), 2);
        assert_eq!(index.watermark(), 555);
        assert_eq!(index.layout_sha256(), layout_sha);
        assert_eq!(index.row_count(), row_count as u32);
        assert_eq!(index.cluster_count(), 1);
        assert_eq!(index.cluster_row_count(0), Some(row_count as u32));
        assert_eq!(index.cluster_page_count(0), Some(offsets.len()));
        assert_eq!(index.cluster_page_row_range(0, 0), Some(0..7));
        assert_eq!(index.cluster_page_row_range(0, 5), Some(129..130));
        assert_eq!(index.cluster_page_row_range(0, 6), None);
        assert!(index.resident_bytes() >= index.bytes.len());

        let cases: Vec<(&str, Filter, bool)> = vec![
            (
                "dict eq int 1",
                Filter::Eq {
                    field: "mixed_dict".into(),
                    value: json!(1),
                },
                true,
            ),
            (
                "dict eq float 1.0",
                Filter::Eq {
                    field: "mixed_dict".into(),
                    value: json!(1.0),
                },
                true,
            ),
            (
                "dict eq null",
                Filter::Eq {
                    field: "mixed_dict".into(),
                    value: Value::Null,
                },
                true,
            ),
            (
                "dict numeric_eq 1.0",
                Filter::NumericEq {
                    field: "mixed_dict".into(),
                    value: f64_num(1.0),
                },
                true,
            ),
            (
                "dict numeric_eq 0",
                Filter::NumericEq {
                    field: "mixed_dict".into(),
                    value: Number::from(0),
                },
                true,
            ),
            (
                "dict ne int 1",
                Filter::Ne {
                    field: "mixed_dict".into(),
                    value: json!(1),
                },
                true,
            ),
            (
                "dict numeric_ne 0.0",
                Filter::NumericNe {
                    field: "mixed_dict".into(),
                    value: f64_num(0.0),
                },
                true,
            ),
            (
                "dict gt 2^53.0",
                Filter::Gt {
                    field: "mixed_dict".into(),
                    value: f64_num(9_007_199_254_740_992.0),
                },
                true,
            ),
            (
                "dict gte i64::MAX",
                Filter::Gte {
                    field: "mixed_dict".into(),
                    value: Number::from(i64::MAX),
                },
                true,
            ),
            (
                "dict lt 1",
                Filter::Lt {
                    field: "mixed_dict".into(),
                    value: Number::from(1),
                },
                true,
            ),
            (
                "dict lte 1.0",
                Filter::Lte {
                    field: "mixed_dict".into(),
                    value: f64_num(1.0),
                },
                true,
            ),
            (
                "dict in mixed",
                Filter::In {
                    field: "mixed_dict".into(),
                    values: vec![json!(1.0), json!("alpha"), Value::Null, json!(u64::MAX)],
                },
                true,
            ),
            (
                "dict nin mixed",
                Filter::Nin {
                    field: "mixed_dict".into(),
                    values: vec![json!(0.0), json!(false)],
                },
                true,
            ),
            (
                "dict exists true",
                Filter::Exists {
                    field: "mixed_dict".into(),
                    exists: true,
                },
                true,
            ),
            (
                "dict exists false",
                Filter::Exists {
                    field: "mixed_dict".into(),
                    exists: false,
                },
                true,
            ),
            (
                "const partial eq",
                Filter::Eq {
                    field: "const_str".into(),
                    value: json!("fixed"),
                },
                true,
            ),
            (
                "const all-present numeric_eq",
                Filter::NumericEq {
                    field: "const_int".into(),
                    value: f64_num(7.0),
                },
                true,
            ),
            (
                "numeric blocks all-proven gte 0",
                Filter::Gte {
                    field: "shard".into(),
                    value: Number::from(0),
                },
                true,
            ),
            (
                "numeric blocks all-rejected gt 1000",
                Filter::Gt {
                    field: "shard".into(),
                    value: Number::from(1000),
                },
                true,
            ),
            (
                "numeric blocks partial overlap gte 20",
                Filter::Gte {
                    field: "shard".into(),
                    value: Number::from(20),
                },
                false,
            ),
            (
                "numeric blocks eq int vs float stays conservative",
                Filter::Eq {
                    field: "shard".into(),
                    value: json!(10.0),
                },
                false,
            ),
            (
                "numeric blocks ne out of range",
                Filter::Ne {
                    field: "shard".into(),
                    value: json!(999),
                },
                true,
            ),
            (
                "numeric blocks numeric_ne overlapping",
                Filter::NumericNe {
                    field: "shard".into(),
                    value: Number::from(50),
                },
                false,
            ),
            (
                "numeric blocks mixed numeric and strings lt 40",
                Filter::Lt {
                    field: "mixed_num".into(),
                    value: Number::from(40),
                },
                false,
            ),
            (
                "numeric blocks mixed in numeric only",
                Filter::In {
                    field: "mixed_num".into(),
                    values: vec![json!(5), json!(2000)],
                },
                false,
            ),
            (
                "numeric blocks mixed nin numeric only",
                Filter::Nin {
                    field: "mixed_num".into(),
                    values: vec![json!(2000), json!(3000)],
                },
                true,
            ),
            (
                "presence exists true",
                Filter::Exists {
                    field: "high_str".into(),
                    exists: true,
                },
                true,
            ),
            (
                "presence eq unresolved on present rows",
                Filter::Eq {
                    field: "high_str".into(),
                    value: json!("unique-0"),
                },
                false,
            ),
            (
                "unindexed field stays unresolved",
                Filter::Exists {
                    field: "unindexed_arr".into(),
                    exists: true,
                },
                false,
            ),
            (
                "unknown field stays unresolved",
                Filter::Eq {
                    field: "never_seen".into(),
                    value: json!("x"),
                },
                false,
            ),
            (
                "compound and combining dict + numeric + constant",
                Filter::And {
                    filters: vec![
                        Filter::Eq {
                            field: "const_str".into(),
                            value: json!("fixed"),
                        },
                        Filter::Gte {
                            field: "shard".into(),
                            value: Number::from(0),
                        },
                        Filter::In {
                            field: "mixed_dict".into(),
                            values: vec![json!(1.0), json!("alpha")],
                        },
                    ],
                },
                true,
            ),
            (
                "compound or combining presence + numeric + unindexed",
                Filter::Or {
                    filters: vec![
                        Filter::Eq {
                            field: "const_int".into(),
                            value: json!(7),
                        },
                        Filter::Eq {
                            field: "never_seen".into(),
                            value: json!("x"),
                        },
                    ],
                },
                true,
            ),
            (
                "empty and is all proven",
                Filter::And { filters: vec![] },
                true,
            ),
            (
                "empty or is all rejected",
                Filter::Or { filters: vec![] },
                true,
            ),
        ];

        for (case_name, filter, expect_exact) in cases {
            let mut sum_proven = 0u64;
            let mut sum_possible = 0u64;
            let mut exact_matches = 0u64;

            for page_idx in 0..offsets.len() {
                let range = index.cluster_page_row_range(0, page_idx).unwrap();
                let page_rows = &rows[range.clone()];
                let mask = index
                    .evaluate_cluster_page_mask(0, page_idx, &filter)
                    .expect("evaluate page");
                assert_mask_sound_against_exact(&mask, page_rows, &filter, case_name);
                if expect_exact {
                    assert!(
                        mask.is_exact(),
                        "{case_name}: expected exact mask on page {page_idx}"
                    );
                }
                sum_proven += mask.proven_count() as u64;
                sum_possible += mask.possible_count() as u64;
                exact_matches += page_rows
                    .iter()
                    .filter(|r| s3v_filter::matches(&filter, &r.document.metadata))
                    .count() as u64;
            }

            let card = index
                .evaluate_cluster_cardinality(0, &filter)
                .expect("cardinality");
            assert_eq!(card.total_rows, row_count as u64, "{case_name}");
            assert_eq!(card.proven_rows, sum_proven, "{case_name}");
            assert_eq!(card.possible_rows, sum_possible, "{case_name}");
            assert!(card.proven_rows <= exact_matches, "{case_name}");
            assert!(exact_matches <= card.possible_rows, "{case_name}");
            if expect_exact {
                assert!(card.is_exact(), "{case_name}: expected exact cardinality");
            }
        }
    }

    #[test]
    fn dictionary_bit_widths_1_through_8_and_edge_row_counts_are_exact() {
        for dict_len in [2usize, 3, 4, 5, 8, 9, 16, 17, 32, 33, 64, 65, 128, 129, 256] {
            let row_counts = if dict_len <= 16 {
                vec![1usize, 7, 63, 64, 65, 130]
            } else {
                vec![dict_len, dict_len + 7]
            };
            for row_count in row_counts {
                let mut rows = Vec::with_capacity(row_count);
                for i in 0..row_count {
                    let mut meta = BTreeMap::new();
                    if row_count == 1 || i < dict_len || i % 4 != 0 {
                        let val = i % dict_len;
                        meta.insert("bucket".into(), json!(val as i64));
                    }
                    rows.push(make_doc(i, meta));
                }
                let layout_sha = [0x11u8; 32];
                let encoded = encode_posting_filter_index(
                    0,
                    1,
                    layout_sha,
                    &[PostingFilterClusterInput {
                        rows: &rows,
                        posting_row_offsets: &[0],
                    }],
                    PostingFilterEncodeOptions::default(),
                )
                .expect("encode")
                .expect("non-empty");
                let index = decode_posting_filter_index(encoded, 0, 1, layout_sha).expect("decode");
                for target in [0i64, (dict_len / 2) as i64, (dict_len - 1) as i64, 999] {
                    let filter = Filter::Eq {
                        field: "bucket".into(),
                        value: json!(target),
                    };
                    let mask = index.evaluate_cluster_page_mask(0, 0, &filter).unwrap();
                    assert!(
                        mask.is_exact(),
                        "dict_len={dict_len} row_count={row_count} target={target}"
                    );
                    assert_mask_sound_against_exact(&mask, &rows, &filter, "dictionary bit width");
                }
            }
        }
    }

    #[test]
    fn numeric_blocks_prove_all_match_reject_all_miss_and_keep_overlap_unresolved() {
        let rows: Vec<VersionedDocument> = (0..128)
            .map(|i| make_doc(i, BTreeMap::from([("v".into(), json!(i as i64))])))
            .collect();
        let layout_sha = [0x22u8; 32];
        let opts = PostingFilterEncodeOptions {
            max_dict_cardinality: 4,
            numeric_block_rows: 64,
            ..Default::default()
        };
        let encoded = encode_posting_filter_index(
            0,
            10,
            layout_sha,
            &[PostingFilterClusterInput {
                rows: &rows,
                posting_row_offsets: &[0, 64],
            }],
            opts,
        )
        .unwrap()
        .unwrap();
        let index = decode_posting_filter_index(encoded, 0, 10, layout_sha).unwrap();

        // v >= 0: all proven across both blocks
        let all_proven = index
            .evaluate_cluster_cardinality(
                0,
                &Filter::Gte {
                    field: "v".into(),
                    value: Number::from(0),
                },
            )
            .unwrap();
        assert!(all_proven.is_all_proven());
        assert!(all_proven.is_exact());

        // v >= 200: all rejected
        let all_rejected = index
            .evaluate_cluster_cardinality(
                0,
                &Filter::Gte {
                    field: "v".into(),
                    value: Number::from(200),
                },
            )
            .unwrap();
        assert!(all_rejected.is_all_rejected());
        assert!(all_rejected.is_exact());

        // v >= 32: block 0 (0..63) unresolved, block 1 (64..127) all proven
        let partial_filter = Filter::Gte {
            field: "v".into(),
            value: Number::from(32),
        };
        let p0 = index
            .evaluate_cluster_page_mask(0, 0, &partial_filter)
            .unwrap();
        assert_eq!(p0.proven_count(), 0);
        assert_eq!(p0.possible_count(), 64);
        assert!(!p0.is_exact());

        let p1 = index
            .evaluate_cluster_page_mask(0, 1, &partial_filter)
            .unwrap();
        assert!(p1.is_all_proven());
        assert!(p1.is_exact());
    }

    #[test]
    fn budget_omission_is_deterministic_and_prefers_compact_fields() {
        let rows: Vec<VersionedDocument> = (0..64)
            .map(|i| {
                let mut meta = BTreeMap::new();
                meta.insert("a_const".into(), json!("k"));
                meta.insert("b_dict".into(), json!(i % 3));
                meta.insert("c_high_str".into(), json!(format!("long-value-{i:04}")));
                make_doc(i, meta)
            })
            .collect();
        let layout_sha = [0x33u8; 32];

        // Tiny budget below header returns Ok(None).
        let none_encoded = encode_posting_filter_index(
            0,
            1,
            layout_sha,
            &[PostingFilterClusterInput {
                rows: &rows,
                posting_row_offsets: &[0],
            }],
            PostingFilterEncodeOptions {
                max_bytes: 32,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(none_encoded.is_none());

        // Tight budget that fits header + cluster + boundaries + a_const only.
        // Header(68) + Cluster(12) + Boundaries(8) = 88 bytes.
        // a_const = FieldEntry(16) + name(7) + payload(1 + 1 + 4 + 1 = 7) = 30 bytes -> total 118.
        let tight_opts = PostingFilterEncodeOptions {
            max_bytes: 125,
            ..Default::default()
        };
        let b1 = encode_posting_filter_index(
            0,
            1,
            layout_sha,
            &[PostingFilterClusterInput {
                rows: &rows,
                posting_row_offsets: &[0],
            }],
            tight_opts,
        )
        .unwrap()
        .unwrap();
        let b2 = encode_posting_filter_index(
            0,
            1,
            layout_sha,
            &[PostingFilterClusterInput {
                rows: &rows,
                posting_row_offsets: &[0],
            }],
            tight_opts,
        )
        .unwrap()
        .unwrap();
        assert_eq!(b1, b2);
        assert!(b1.len() <= 125);

        let index = decode_posting_filter_index(b1, 0, 1, layout_sha).unwrap();
        let const_mask = index
            .evaluate_cluster_page_mask(
                0,
                0,
                &Filter::Eq {
                    field: "a_const".into(),
                    value: json!("k"),
                },
            )
            .unwrap();
        assert!(const_mask.is_all_proven());

        let omitted_mask = index
            .evaluate_cluster_page_mask(
                0,
                0,
                &Filter::Eq {
                    field: "b_dict".into(),
                    value: json!(0),
                },
            )
            .unwrap();
        assert_eq!(omitted_mask.proven_count(), 0);
        assert_eq!(omitted_mask.possible_count(), 64);
    }

    #[test]
    fn malformed_wire_inputs_fail_closed_with_corrupt() {
        // Build valid dictionary + numeric-blocks + constant fixture for targeted bit-flip mutations.
        let rows: Vec<VersionedDocument> = (0..10)
            .map(|i| {
                let mut meta = BTreeMap::new();
                if i % 2 == 0 {
                    meta.insert("a_dict".into(), json!(if i < 5 { "x" } else { "y" }));
                }
                meta.insert("b_num".into(), json!(i as f64));
                meta.insert("c_const".into(), json!(1.5));
                make_doc(i, meta)
            })
            .collect();
        let layout_sha = [0x55u8; 32];
        let valid = encode_posting_filter_index(
            1,
            77,
            layout_sha,
            &[PostingFilterClusterInput {
                rows: &rows,
                posting_row_offsets: &[0, 5],
            }],
            PostingFilterEncodeOptions {
                max_dict_cardinality: 4,
                numeric_block_rows: 5,
                ..Default::default()
            },
        )
        .unwrap()
        .unwrap();
        let parsed = decode_posting_filter_index(valid.clone(), 1, 77, layout_sha).unwrap();
        assert_eq!(parsed.fields.len(), 3);

        // Wrong binding checks.
        assert!(matches!(
            decode_posting_filter_index(valid.clone(), 2, 77, layout_sha),
            Err(FormatError::Corrupt(_))
        ));
        assert!(matches!(
            decode_posting_filter_index(valid.clone(), 1, 78, layout_sha),
            Err(FormatError::Corrupt(_))
        ));
        assert!(matches!(
            decode_posting_filter_index(valid.clone(), 1, 77, [0x99; 32]),
            Err(FormatError::Corrupt(_))
        ));

        // Truncated header and every prefix.
        for len in [0usize, 4, 5, 67, valid.len() - 1] {
            assert!(
                matches!(
                    decode_posting_filter_index(valid.slice(..len), 1, 77, layout_sha),
                    Err(FormatError::Corrupt(_))
                ),
                "prefix len={len} must fail"
            );
        }

        // Trailing byte.
        let mut with_trailing = valid.to_vec();
        with_trailing.push(0);
        assert!(matches!(
            decode_posting_filter_index(Bytes::from(with_trailing), 1, 77, layout_sha),
            Err(FormatError::Corrupt(_))
        ));

        // Bad magic & bad version & non-zero reserved flags.
        for (name, idx, val) in [
            ("bad magic", 0usize, b'X'),
            ("bad version", 4, 2),
            ("non-zero reserved flag 0", 5, 1),
            ("non-zero reserved flag 2", 7, 0x80),
        ] {
            let mut mutated = valid.to_vec();
            mutated[idx] = val;
            assert!(
                matches!(
                    decode_posting_filter_index(Bytes::from(mutated), 1, 77, layout_sha),
                    Err(FormatError::Corrupt(_))
                ),
                "case {name}"
            );
        }

        // Overflowed total_len, cluster_count, and payload_offset.
        let mut overflow_len = valid.to_vec();
        overflow_len[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            decode_posting_filter_index(Bytes::from(overflow_len), 1, 77, layout_sha),
            Err(FormatError::Corrupt(_))
        ));

        let mut huge_clusters = valid.to_vec();
        huge_clusters[60..64].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            decode_posting_filter_index(Bytes::from(huge_clusters), 1, 77, layout_sha),
            Err(FormatError::Corrupt(_))
        ));

        // Non-canonical / unsorted / duplicate field names and invalid UTF-8 / invalid key.
        let field0_name_off = parsed.fields[0].name_offset as usize;
        let field1_name_off = parsed.fields[1].name_offset as usize;
        let mut bad_utf8 = valid.to_vec();
        bad_utf8[field0_name_off] = 0xff;
        assert!(matches!(
            decode_posting_filter_index(Bytes::from(bad_utf8), 1, 77, layout_sha),
            Err(FormatError::Corrupt(_))
        ));

        let mut bad_key = valid.to_vec();
        bad_key[field0_name_off] = b'.';
        assert!(matches!(
            decode_posting_filter_index(Bytes::from(bad_key), 1, 77, layout_sha),
            Err(FormatError::Corrupt(_))
        ));

        let mut dup_or_unsorted = valid.to_vec();
        dup_or_unsorted[field0_name_off] = b'z';
        assert!(matches!(
            decode_posting_filter_index(Bytes::from(dup_or_unsorted), 1, 77, layout_sha),
            Err(FormatError::Corrupt(_))
        ));

        let mut dup_name = valid.to_vec();
        dup_name[field1_name_off] = b'a';
        // Make field1 ("b_num") lexicographically < field0 ("a_dict") or equal if same length.
        dup_name[field0_name_off..field0_name_off + 5].copy_from_slice(b"z_num");
        assert!(matches!(
            decode_posting_filter_index(Bytes::from(dup_name), 1, 77, layout_sha),
            Err(FormatError::Corrupt(_))
        ));

        // Dictionary: non-zero padding bit in presence bitmap, non-zero padding bit in packed codes,
        // non-zero code on absent row, and out-of-range dict code.
        if let ParsedFieldEncoding::Dictionary {
            presence_offset,
            codes_offset,
            ..
        } = parsed.fields[0].encoding
        {
            // Presence bitmap has 10 rows -> 2 bytes, upper 6 bits of byte 1 are padding.
            let mut bad_pres_pad = valid.to_vec();
            bad_pres_pad[presence_offset as usize + 1] |= 0x80;
            assert!(matches!(
                decode_posting_filter_index(Bytes::from(bad_pres_pad), 1, 77, layout_sha),
                Err(FormatError::Corrupt(_))
            ));

            // Packed codes for 10 rows * 1 bit = 10 bits -> upper 6 bits of byte 1 are padding.
            let mut bad_code_pad = valid.to_vec();
            bad_code_pad[codes_offset as usize + 1] |= 0x80;
            assert!(matches!(
                decode_posting_filter_index(Bytes::from(bad_code_pad), 1, 77, layout_sha),
                Err(FormatError::Corrupt(_))
            ));

            // Absent row (row 1) has code 1 instead of canonical 0.
            let mut bad_absent_code = valid.to_vec();
            bad_absent_code[codes_offset as usize] |= 1u8 << 1;
            assert!(matches!(
                decode_posting_filter_index(Bytes::from(bad_absent_code), 1, 77, layout_sha),
                Err(FormatError::Corrupt(_))
            ));
        } else {
            panic!("expected field 0 to be Dictionary");
        }

        // NumericBlocks: NaN min, Inf max, inverted min > max.
        if let ParsedFieldEncoding::NumericBlocks { blocks_offset, .. } = parsed.fields[1].encoding
        {
            let min_val_off = blocks_offset as usize + 4 + 1;
            let max_val_off = blocks_offset as usize + 4 + ENCODED_NUMBER_BYTES + 1;

            let mut nan_min = valid.to_vec();
            nan_min[min_val_off..min_val_off + 8]
                .copy_from_slice(&f64::NAN.to_bits().to_le_bytes());
            assert!(matches!(
                decode_posting_filter_index(Bytes::from(nan_min), 1, 77, layout_sha),
                Err(FormatError::Corrupt(_))
            ));

            let mut inf_max = valid.to_vec();
            inf_max[max_val_off..max_val_off + 8]
                .copy_from_slice(&f64::INFINITY.to_bits().to_le_bytes());
            assert!(matches!(
                decode_posting_filter_index(Bytes::from(inf_max), 1, 77, layout_sha),
                Err(FormatError::Corrupt(_))
            ));

            let mut inverted = valid.to_vec();
            let orig_min = valid[min_val_off..min_val_off + 8].to_vec();
            let orig_max = valid[max_val_off..max_val_off + 8].to_vec();
            inverted[min_val_off..min_val_off + 8].copy_from_slice(&orig_max);
            inverted[max_val_off..max_val_off + 8].copy_from_slice(&orig_min);
            assert!(matches!(
                decode_posting_filter_index(Bytes::from(inverted), 1, 77, layout_sha),
                Err(FormatError::Corrupt(_))
            ));
        } else {
            panic!("expected field 1 to be NumericBlocks");
        }

        // Constant: NaN float payload.
        if let ParsedFieldEncoding::Constant { value_offset, .. } = parsed.fields[2].encoding {
            let mut nan_const = valid.to_vec();
            let f_off = value_offset as usize + 1;
            nan_const[f_off..f_off + 8].copy_from_slice(&f64::NAN.to_bits().to_le_bytes());
            assert!(matches!(
                decode_posting_filter_index(Bytes::from(nan_const), 1, 77, layout_sha),
                Err(FormatError::Corrupt(_))
            ));
        } else {
            panic!("expected field 2 to be Constant");
        }

        // Out-of-range dict code with 3-entry dictionary (2 bits/code -> code 3 is invalid).
        let rows3: Vec<VersionedDocument> = (0..4)
            .map(|i| make_doc(i, BTreeMap::from([("k".into(), json!(i % 3))])))
            .collect();
        let valid3 = encode_posting_filter_index(
            0,
            1,
            layout_sha,
            &[PostingFilterClusterInput {
                rows: &rows3,
                posting_row_offsets: &[0],
            }],
            PostingFilterEncodeOptions::default(),
        )
        .unwrap()
        .unwrap();
        let parsed3 = decode_posting_filter_index(valid3.clone(), 0, 1, layout_sha).unwrap();
        if let ParsedFieldEncoding::Dictionary { codes_offset, .. } = parsed3.fields[0].encoding {
            let mut bad_code = valid3.to_vec();
            bad_code[codes_offset as usize] |= 0b11; // row 0 code = 3 >= dict_len(3)
            assert!(matches!(
                decode_posting_filter_index(Bytes::from(bad_code), 0, 1, layout_sha),
                Err(FormatError::Corrupt(_))
            ));
        } else {
            panic!("expected Dictionary");
        }
    }

    #[test]
    fn empty_cluster_and_multi_cluster_indexes_evaluate_cleanly() {
        let cluster0 = vec![make_doc(0, BTreeMap::from([("t".into(), json!("a"))]))];
        let cluster1: Vec<VersionedDocument> = vec![];
        let cluster2 = vec![
            make_doc(1, BTreeMap::from([("t".into(), json!("b"))])),
            make_doc(2, BTreeMap::from([("t".into(), json!("c"))])),
        ];
        let layout_sha = [0x77u8; 32];
        let encoded = encode_posting_filter_index(
            0,
            5,
            layout_sha,
            &[
                PostingFilterClusterInput {
                    rows: &cluster0,
                    posting_row_offsets: &[0],
                },
                PostingFilterClusterInput {
                    rows: &cluster1,
                    posting_row_offsets: &[],
                },
                PostingFilterClusterInput {
                    rows: &cluster2,
                    posting_row_offsets: &[0, 1],
                },
            ],
            PostingFilterEncodeOptions::default(),
        )
        .unwrap()
        .unwrap();

        let index = decode_posting_filter_index(encoded, 0, 5, layout_sha).unwrap();
        assert_eq!(index.cluster_count(), 3);
        assert_eq!(index.cluster_row_count(1), Some(0));
        assert_eq!(index.cluster_page_row_range(1, 0), None);
        let filter = Filter::Eq {
            field: "t".into(),
            value: json!("b"),
        };
        let empty_card = index.evaluate_cluster_cardinality(1, &filter).unwrap();
        assert_eq!(empty_card, FilterCardinality::default());
        assert!(empty_card.is_all_rejected());
        assert!(empty_card.is_all_proven());

        let c2_card = index.evaluate_cluster_cardinality(2, &filter).unwrap();
        assert_eq!(
            c2_card,
            FilterCardinality {
                total_rows: 2,
                proven_rows: 1,
                possible_rows: 1,
            }
        );
        assert!(index.evaluate_cluster_cardinality(3, &filter).is_err());
        assert!(index.evaluate_cluster_page_mask(1, 0, &filter).is_err());
    }

    #[test]
    fn decoder_rejects_structural_section_and_boundary_corruption() {
        let rows: Vec<VersionedDocument> = (0..10)
            .map(|i| {
                let mut meta = BTreeMap::new();
                if i % 2 == 0 {
                    meta.insert("f_num".into(), json!(i as i64));
                }
                make_doc(i, meta)
            })
            .collect();
        let layout_sha = [0x88u8; 32];
        let valid = encode_posting_filter_index(
            0,
            9,
            layout_sha,
            &[PostingFilterClusterInput {
                rows: &rows,
                posting_row_offsets: &[0, 5],
            }],
            PostingFilterEncodeOptions {
                max_dict_cardinality: 2,
                numeric_block_rows: 5,
                ..Default::default()
            },
        )
        .unwrap()
        .unwrap();

        // Cluster dir at 68..80; boundaries at 80..92 ([0, 5, 10]); field dir at 92..108.
        let boundary_off = FILE_HEADER_BYTES + CLUSTER_ENTRY_BYTES;
        let field_dir_off = boundary_off + 3 * 4;

        // First boundary != 0.
        let mut bad_b0 = valid.to_vec();
        bad_b0[boundary_off..boundary_off + 4].copy_from_slice(&1u32.to_le_bytes());
        assert!(matches!(
            decode_posting_filter_index(Bytes::from(bad_b0), 0, 9, layout_sha),
            Err(FormatError::Corrupt(_))
        ));

        // Non-increasing boundary (0, 5, 5).
        let mut bad_b_inc = valid.to_vec();
        bad_b_inc[boundary_off + 8..boundary_off + 12].copy_from_slice(&5u32.to_le_bytes());
        assert!(matches!(
            decode_posting_filter_index(Bytes::from(bad_b_inc), 0, 9, layout_sha),
            Err(FormatError::Corrupt(_))
        ));

        // Terminal boundary != row_count.
        let mut bad_b_end = valid.to_vec();
        bad_b_end[boundary_off + 8..boundary_off + 12].copy_from_slice(&9u32.to_le_bytes());
        assert!(matches!(
            decode_posting_filter_index(Bytes::from(bad_b_end), 0, 9, layout_sha),
            Err(FormatError::Corrupt(_))
        ));

        // Non-zero field flags byte.
        let mut bad_flags = valid.to_vec();
        bad_flags[field_dir_off + 7] = 1;
        assert!(matches!(
            decode_posting_filter_index(Bytes::from(bad_flags), 0, 9, layout_sha),
            Err(FormatError::Corrupt(_))
        ));

        // Unknown encoding discriminant.
        let mut bad_enc = valid.to_vec();
        bad_enc[field_dir_off + 6] = 99;
        assert!(matches!(
            decode_posting_filter_index(Bytes::from(bad_enc), 0, 9, layout_sha),
            Err(FormatError::Corrupt(_))
        ));

        // Non-contiguous payload_offset (shifted by +1) and overflowed payload_offset.
        let mut bad_off = valid.to_vec();
        let orig_off = u32::from_le_bytes(
            bad_off[field_dir_off + 8..field_dir_off + 12]
                .try_into()
                .unwrap(),
        );
        bad_off[field_dir_off + 8..field_dir_off + 12]
            .copy_from_slice(&(orig_off + 1).to_le_bytes());
        assert!(matches!(
            decode_posting_filter_index(Bytes::from(bad_off), 0, 9, layout_sha),
            Err(FormatError::Corrupt(_))
        ));

        let mut overflow_off = valid.to_vec();
        overflow_off[field_dir_off + 8..field_dir_off + 12]
            .copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            decode_posting_filter_index(Bytes::from(overflow_off), 0, 9, layout_sha),
            Err(FormatError::Corrupt(_))
        ));

        // Total row count mismatch in header.
        let mut bad_total_rows = valid.to_vec();
        bad_total_rows[56..60].copy_from_slice(&11u32.to_le_bytes());
        assert!(matches!(
            decode_posting_filter_index(Bytes::from(bad_total_rows), 0, 9, layout_sha),
            Err(FormatError::Corrupt(_))
        ));

        // Oversized buffer > MAX_POSTING_FILTER_BYTES fails closed.
        let oversized = Bytes::from(vec![0u8; MAX_POSTING_FILTER_BYTES + 1]);
        assert!(matches!(
            decode_posting_filter_index(oversized, 0, 9, layout_sha),
            Err(FormatError::Corrupt(_))
        ));
    }

    #[test]
    fn decoder_is_no_panic_on_arbitrary_bytes_and_mutated_valid_payloads() {
        let rows: Vec<VersionedDocument> = (0..12)
            .map(|i| {
                let mut meta = BTreeMap::new();
                meta.insert("c".into(), json!("ok"));
                meta.insert("d".into(), json!(i % 3));
                meta.insert("n".into(), json!(i as i64));
                make_doc(i, meta)
            })
            .collect();
        let layout_sha = [0xaa; 32];
        let valid = encode_posting_filter_index(
            0,
            1,
            layout_sha,
            &[PostingFilterClusterInput {
                rows: &rows,
                posting_row_offsets: &[0, 6],
            }],
            PostingFilterEncodeOptions {
                max_dict_cardinality: 4,
                numeric_block_rows: 4,
                ..Default::default()
            },
        )
        .unwrap()
        .unwrap();

        // Single-byte mutations across the entire valid wire image must never panic.
        for pos in 0..valid.len() {
            let mut mutated = valid.to_vec();
            mutated[pos] ^= 0x5a;
            let _ = decode_posting_filter_index(Bytes::from(mutated), 0, 1, layout_sha);
        }

        // Deterministic pseudo-random fuzz inputs across lengths must never panic.
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        for len in [0usize, 1, 5, 67, 68, 80, 128, 256, 1024] {
            let mut buf = vec![0u8; len];
            for byte in &mut buf {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                *byte = state as u8;
            }
            if len >= FILE_HEADER_BYTES {
                buf[0..5].copy_from_slice(POSTING_FILTER_MAGIC);
                buf[5..8].copy_from_slice(&[0, 0, 0]);
                buf[8..12].copy_from_slice(&(len as u32).to_le_bytes());
                buf[12..16].copy_from_slice(&0u32.to_le_bytes());
                buf[16..24].copy_from_slice(&1u64.to_le_bytes());
                buf[24..56].copy_from_slice(&layout_sha);
            }
            let _ = decode_posting_filter_index(Bytes::from(buf), 0, 1, layout_sha);
        }
    }

    fn build_zero_field_wire_blob(
        layout_sha256: [u8; 32],
        row_count: u32,
        boundaries: &[u32],
    ) -> Bytes {
        let page_count = (boundaries.len().saturating_sub(1)) as u32;
        let total_len = FILE_HEADER_BYTES + CLUSTER_ENTRY_BYTES + boundaries.len() * 4;
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(POSTING_FILTER_MAGIC);
        out.extend_from_slice(&[0u8; 3]);
        out.extend_from_slice(&(total_len as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&layout_sha256);
        out.extend_from_slice(&row_count.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        debug_assert_eq!(out.len(), FILE_HEADER_BYTES);
        out.extend_from_slice(&row_count.to_le_bytes());
        out.extend_from_slice(&page_count.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        for &boundary in boundaries {
            out.extend_from_slice(&boundary.to_le_bytes());
        }
        debug_assert_eq!(out.len(), total_len);
        Bytes::from(out)
    }

    #[test]
    fn bounded_encoder_handles_many_disjoint_fields_and_retains_shared_filters() {
        let row_count = 4_096usize;
        let disjoint_per_row = 32usize;
        let mut rows = Vec::with_capacity(row_count);
        for row_idx in 0..row_count {
            let mut meta = BTreeMap::new();
            meta.insert("cluster".into(), json!(format!("c-{}", row_idx % 8)));
            meta.insert("shard".into(), json!((row_idx % 32) as i64));
            for j in 0..disjoint_per_row {
                meta.insert(format!("f_{row_idx}_{j}"), json!(j as i64));
            }
            rows.push(make_doc(row_idx, meta));
        }

        let offsets = [0u32, 1024, 2048, 3072];
        let layout_sha = [0x61u8; 32];
        let options = PostingFilterEncodeOptions::default();

        let encoded_a = encode_posting_filter_index(
            0,
            42,
            layout_sha,
            &[PostingFilterClusterInput {
                rows: &rows,
                posting_row_offsets: &offsets,
            }],
            options,
        )
        .expect("encode")
        .expect("non-empty index");
        let encoded_b = encode_posting_filter_index(
            0,
            42,
            layout_sha,
            &[PostingFilterClusterInput {
                rows: &rows,
                posting_row_offsets: &offsets,
            }],
            options,
        )
        .expect("encode repeat")
        .expect("non-empty index");
        assert_eq!(encoded_a, encoded_b);

        let index = decode_posting_filter_index(encoded_a, 0, 42, layout_sha).expect("decode");
        assert_eq!(index.fields.len(), 2);

        let shared_cases = [
            (
                "cluster eq",
                Filter::Eq {
                    field: "cluster".into(),
                    value: json!("c-3"),
                },
            ),
            (
                "shard eq",
                Filter::Eq {
                    field: "shard".into(),
                    value: json!(17),
                },
            ),
            (
                "shard gte",
                Filter::Gte {
                    field: "shard".into(),
                    value: Number::from(24),
                },
            ),
            (
                "compound cluster and shard",
                Filter::And {
                    filters: vec![
                        Filter::In {
                            field: "cluster".into(),
                            values: vec![json!("c-1"), json!("c-5")],
                        },
                        Filter::Lt {
                            field: "shard".into(),
                            value: Number::from(10),
                        },
                    ],
                },
            ),
        ];

        for (case_name, filter) in shared_cases {
            let mut exact_total = 0u64;
            for page_idx in 0..offsets.len() {
                let range = index.cluster_page_row_range(0, page_idx).unwrap();
                let page_rows = &rows[range];
                let mask = index
                    .evaluate_cluster_page_mask(0, page_idx, &filter)
                    .expect("evaluate page");
                assert!(
                    mask.is_exact(),
                    "{case_name}: page {page_idx} must be exact"
                );
                assert_mask_sound_against_exact(&mask, page_rows, &filter, case_name);
                exact_total += page_rows
                    .iter()
                    .filter(|r| s3v_filter::matches(&filter, &r.document.metadata))
                    .count() as u64;
            }
            let card = index
                .evaluate_cluster_cardinality(0, &filter)
                .expect("cardinality");
            assert!(card.is_exact(), "{case_name}: cardinality must be exact");
            assert_eq!(card.proven_rows, exact_total, "{case_name}");
            assert_eq!(card.possible_rows, exact_total, "{case_name}");
        }

        for disjoint_name in ["f_0_0", "f_2048_15", "f_4095_31"] {
            let filter = Filter::Eq {
                field: disjoint_name.into(),
                value: json!(0),
            };
            for page_idx in 0..offsets.len() {
                let range = index.cluster_page_row_range(0, page_idx).unwrap();
                let mask = index
                    .evaluate_cluster_page_mask(0, page_idx, &filter)
                    .expect("evaluate disjoint field");
                assert_eq!(
                    mask.proven_count(),
                    0,
                    "{disjoint_name} must be omitted (unresolved)"
                );
                assert_eq!(
                    mask.possible_count(),
                    range.len(),
                    "{disjoint_name} must leave all rows unresolved"
                );
            }
        }
    }

    #[test]
    fn bounded_encoder_excludes_fields_with_non_scalar_rows_even_when_invalid_set_saturates() {
        let row_count = 300usize;
        let mut rows = Vec::with_capacity(row_count);
        for row_idx in 0..row_count {
            let mut meta = BTreeMap::new();
            meta.insert("good_shared".into(), json!(row_idx % 4));
            if row_idx == 0 {
                for j in 0..(MAX_TRACKED_CANDIDATE_FIELDS + 32) {
                    meta.insert(format!("bad_fill_{j:04}"), json!([j]));
                }
                meta.insert("z_early_bad".into(), json!([1, 2]));
            } else {
                meta.insert("z_early_bad".into(), json!("ok"));
            }
            if row_idx + 1 == row_count {
                meta.insert("z_late_bad".into(), json!({"nested": true}));
            } else {
                meta.insert("z_late_bad".into(), json!("ok"));
            }
            rows.push(make_doc(row_idx, meta));
        }

        let layout_sha = [0x62u8; 32];
        let encoded = encode_posting_filter_index(
            0,
            7,
            layout_sha,
            &[PostingFilterClusterInput {
                rows: &rows,
                posting_row_offsets: &[0],
            }],
            PostingFilterEncodeOptions::default(),
        )
        .expect("encode")
        .expect("non-empty index");

        let index = decode_posting_filter_index(encoded, 0, 7, layout_sha).expect("decode");
        assert_eq!(index.fields.len(), 1);

        let good_filter = Filter::Eq {
            field: "good_shared".into(),
            value: json!(2),
        };
        let good_mask = index
            .evaluate_cluster_page_mask(0, 0, &good_filter)
            .expect("good mask");
        assert!(good_mask.is_exact());
        assert_mask_sound_against_exact(&good_mask, &rows, &good_filter, "good_shared");

        for bad_field in ["z_early_bad", "z_late_bad"] {
            let filter = Filter::Eq {
                field: bad_field.into(),
                value: json!("ok"),
            };
            let mask = index
                .evaluate_cluster_page_mask(0, 0, &filter)
                .expect("bad mask");
            assert_eq!(mask.proven_count(), 0, "{bad_field} must not be indexed");
            assert_eq!(
                mask.possible_count(),
                row_count,
                "{bad_field} must remain unresolved"
            );
        }
    }

    #[test]
    fn decoder_and_evaluator_reject_impossible_posting_page_row_spans() {
        let layout_sha = [0x63u8; 32];

        // 88-byte structurally valid-looking blob claiming [0, u32::MAX].
        let huge_blob = build_zero_field_wire_blob(layout_sha, u32::MAX, &[0, u32::MAX]);
        assert_eq!(huge_blob.len(), 88);
        assert!(matches!(
            decode_posting_filter_index(huge_blob, 0, 1, layout_sha),
            Err(FormatError::Corrupt(_))
        ));

        // 88-byte blob claiming one row above MAX_POSTING_FILTER_ROWS_PER_PAGE.
        let over_limit = MAX_POSTING_FILTER_ROWS_PER_PAGE + 1;
        let over_blob = build_zero_field_wire_blob(layout_sha, over_limit, &[0, over_limit]);
        assert_eq!(over_blob.len(), 88);
        assert!(matches!(
            decode_posting_filter_index(over_blob, 0, 1, layout_sha),
            Err(FormatError::Corrupt(_))
        ));

        // Multi-page cluster where total row_count fits in 2 pages, but page 0 span exceeds limit.
        let skewed_blob = build_zero_field_wire_blob(
            layout_sha,
            MAX_POSTING_FILTER_ROWS_PER_PAGE + 2,
            &[
                0,
                MAX_POSTING_FILTER_ROWS_PER_PAGE + 1,
                MAX_POSTING_FILTER_ROWS_PER_PAGE + 2,
            ],
        );
        assert!(matches!(
            decode_posting_filter_index(skewed_blob, 0, 1, layout_sha),
            Err(FormatError::Corrupt(_))
        ));

        // Exact boundary [0, MAX_POSTING_FILTER_ROWS_PER_PAGE] decodes and evaluates cleanly.
        let exact_blob = build_zero_field_wire_blob(
            layout_sha,
            MAX_POSTING_FILTER_ROWS_PER_PAGE,
            &[0, MAX_POSTING_FILTER_ROWS_PER_PAGE],
        );
        assert_eq!(exact_blob.len(), 88);
        let exact_index =
            decode_posting_filter_index(exact_blob, 0, 1, layout_sha).expect("exact limit valid");
        let probe_filter = Filter::Eq {
            field: "missing".into(),
            value: json!("v"),
        };
        let mask = exact_index
            .evaluate_cluster_page_mask(0, 0, &probe_filter)
            .expect("evaluate exact limit page");
        assert_eq!(mask.row_count, MAX_POSTING_FILTER_ROWS_PER_PAGE as usize);
        assert_eq!(mask.proven_count(), 0);
        assert_eq!(
            mask.possible_count(),
            MAX_POSTING_FILTER_ROWS_PER_PAGE as usize
        );

        // Input span validator rejects impossible spans and accepts exact limit.
        assert!(matches!(
            validate_input_posting_offsets(0, MAX_POSTING_FILTER_ROWS_PER_PAGE + 1, &[0]),
            Err(FormatError::Invalid(_))
        ));
        assert!(matches!(
            validate_input_posting_offsets(
                0,
                MAX_POSTING_FILTER_ROWS_PER_PAGE + 2,
                &[0, MAX_POSTING_FILTER_ROWS_PER_PAGE + 1]
            ),
            Err(FormatError::Invalid(_))
        ));
        assert!(matches!(
            validate_input_posting_offsets(0, MAX_POSTING_FILTER_ROWS_PER_PAGE + 2, &[0, 1]),
            Err(FormatError::Invalid(_))
        ));
        assert!(validate_input_posting_offsets(0, MAX_POSTING_FILTER_ROWS_PER_PAGE, &[0]).is_ok());

        // Defensive evaluator checks refuse oversized spans even if constructed directly.
        let synthetic_corrupt = PostingFilterIndex {
            bytes: Bytes::new(),
            l0: 0,
            watermark: 1,
            layout_sha256: layout_sha,
            row_count: u32::MAX,
            clusters: vec![PostingFilterCluster {
                row_count: u32::MAX,
                page_count: 1,
                boundary_start: 0,
                field_start: 0,
                field_end: 0,
            }],
            posting_boundaries: vec![0, u32::MAX],
            fields: Vec::new(),
        };
        assert!(matches!(
            synthetic_corrupt.evaluate_cluster_page_mask(0, 0, &probe_filter),
            Err(FormatError::Corrupt(_))
        ));
        assert!(matches!(
            synthetic_corrupt.evaluate_cluster_cardinality(0, &probe_filter),
            Err(FormatError::Corrupt(_))
        ));
    }

    #[test]
    fn encoder_discards_oversized_dictionary_candidates_early_and_preserves_compact_fields() {
        // 200 distinct 1 KiB strings (~200 KiB dictionary) exceeds a 32 KiB sidecar budget,
        // while compact `cluster` + `shard` fields fit cleanly across multiple clusters.
        let mut cluster_docs = Vec::new();
        for cluster_idx in 0..4usize {
            let mut rows = Vec::with_capacity(200);
            for row_idx in 0..200usize {
                let huge = format!("c{cluster_idx}-r{row_idx:04}-{}", "x".repeat(1024));
                let mut meta = BTreeMap::new();
                meta.insert("blob_label".into(), json!(huge));
                meta.insert("cluster".into(), json!(format!("grp-{}", row_idx % 4)));
                meta.insert("shard".into(), json!(cluster_idx as i64));
                rows.push(make_doc(cluster_idx * 200 + row_idx, meta));
            }
            cluster_docs.push(rows);
        }
        let inputs: Vec<PostingFilterClusterInput<'_>> = cluster_docs
            .iter()
            .map(|rows| PostingFilterClusterInput {
                rows,
                posting_row_offsets: &[0],
            })
            .collect();
        let layout_sha = [0x42; 32];
        let options = PostingFilterEncodeOptions {
            max_bytes: 32 * 1024,
            ..PostingFilterEncodeOptions::default()
        };
        let encoded = encode_posting_filter_index(0, 1, layout_sha, &inputs, options)
            .expect("encode")
            .expect("compact fields must encode");
        assert!(encoded.len() <= 32 * 1024);

        let decoded = decode_posting_filter_index(encoded, 0, 1, layout_sha).expect("decode index");
        for cluster_idx in 0..4usize {
            let eq_cluster = Filter::Eq {
                field: "cluster".into(),
                value: json!("grp-1"),
            };
            let mask = decoded
                .evaluate_cluster_page_mask(cluster_idx, 0, &eq_cluster)
                .expect("eval cluster");
            assert!(mask.is_exact());
            assert_eq!(mask.proven_count(), 50);

            // Oversized dictionary fell back to Presence-only (or omitted), so Eq on blob_label
            // stays conservatively Unresolved while Exists stays exact!
            let eq_blob = Filter::Eq {
                field: "blob_label".into(),
                value: json!("nope"),
            };
            let blob_mask = decoded
                .evaluate_cluster_page_mask(cluster_idx, 0, &eq_blob)
                .expect("eval blob");
            assert_eq!(blob_mask.proven_count(), 0);
            assert_eq!(blob_mask.possible_count(), 200);
        }
    }
}
