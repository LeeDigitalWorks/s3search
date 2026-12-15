#![forbid(unsafe_code)]

//! Columnar metadata-free rerank page codec (`S3VR\x01`).
//!
//! Layout:
//! `[magic "S3VR\x01" | header_dir_len:u32 | header_dir | key_offsets | sorted_keys | sequences | vectors (F32 or IEEE-754 F16) | metadata_offsets | metadata_blob]`
//!
//! Separation of keys/sequences, fixed-stride vectors, and variable-length metadata allows
//! range-reading readers (over plaintext or `S3SE` byte-range decryption) to fetch only
//! candidate vectors for exact reranking and never fetch or parse metadata until final
//! `top_k` winners are selected.

use super::{RecordPageRange, Result, corrupt};
use crate::{FormatError, MAX_DIMENSION, MAX_METADATA_FIELDS, MAX_TEXT_BYTES, json_encoded_len};
use bytes::Bytes;
use s3v_filter::{MAX_METADATA_BYTES, is_finite_scalar, validate_key};
use s3v_proto::{Document, IndexId, IndexSchema, MAX_BATCH_BYTES, VersionedDocument};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};

/// 5-byte magic prefix identifying a columnar rerank page (`S3VR\x01`).
pub const COLUMNAR_RERANK_MAGIC: &[u8; 5] = b"S3VR\x01";

/// 5-byte magic prefix identifying a colocated cluster block (`S3CB\x01`).
pub const COLOCATED_BLOCK_MAGIC: &[u8; 5] = b"S3CB\x01";

const MAGIC_AND_LEN_BYTES: usize = COLUMNAR_RERANK_MAGIC.len() + size_of::<u32>();
const COLOCATED_HEADER_BYTES: usize = COLOCATED_BLOCK_MAGIC.len() + 2 * size_of::<u32>();
const MAX_HEADER_DIR_BYTES: usize = 64 * 1024;

/// Vector coordinate precision stored in the `vectors` column of a columnar rerank page.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VectorStoragePrecision {
    /// IEEE-754 binary32 little-endian (`4` bytes per coordinate).
    F32,
    /// IEEE-754 binary16 little-endian (`2` bytes per coordinate, pure safe-Rust codec).
    F16,
}

impl VectorStoragePrecision {
    /// Returns the number of stored bytes per vector coordinate (`4` for `F32`, `2` for `F16`).
    #[inline]
    pub const fn bytes_per_element(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
        }
    }
}

/// Pure safe-Rust IEEE-754 binary32 -> binary16 conversion with round-to-nearest-even.
#[inline]
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 255 {
        if mant == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7e00 | ((mant >> 13) as u16);
    }

    let h_exp = exp - 112; // (exp - 127) + 15
    if h_exp >= 31 {
        return sign | 0x7c00;
    }

    if h_exp <= 0 {
        if h_exp < -10 {
            return sign;
        }
        let sig = mant | 0x0080_0000;
        let shift = (14 - h_exp) as u32;
        let half_bit = 1_u32 << (shift - 1);
        let rem_mask = (1_u32 << shift) - 1;
        let rem = sig & rem_mask;
        let quot = sig >> shift;
        let round_up = rem > half_bit || (rem == half_bit && (quot & 1) != 0);
        let rounded = quot + u32::from(round_up);
        return sign | (rounded as u16);
    }

    let rem = mant & 0x1fff;
    let quot = mant >> 13;
    let round_up = rem > 0x1000 || (rem == 0x1000 && (quot & 1) != 0);
    let combined = ((h_exp as u32) << 10) + quot + u32::from(round_up);
    sign | (combined as u16)
}

/// Pure safe-Rust IEEE-754 binary16 -> binary32 exact conversion.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let shift = mant.leading_zeros() - 21;
        let f_mant = ((mant << shift) & 0x03ff) << 13;
        let f_exp = (127 - 14 - shift) << 23;
        return f32::from_bits(sign | f_exp | f_mant);
    }

    if exp == 31 {
        if mant == 0 {
            return f32::from_bits(sign | 0x7f80_0000);
        }
        return f32::from_bits(sign | 0x7fc0_0000 | (mant << 13));
    }

    let f_exp = (exp + 112) << 23;
    let f_mant = mant << 13;
    f32::from_bits(sign | f_exp | f_mant)
}

/// Per-row optional text and structured metadata stored in the `metadata_blob` column.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ColumnarRowMetadata {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    pub metadata: BTreeMap<String, serde_json::Value>,
}

/// Parsed and structurally validated directory header for a columnar rerank page.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ColumnarRerankHeader {
    pub index: IndexId,
    pub schema: IndexSchema,
    pub cursor: u64,
    pub precision: VectorStoragePrecision,
    pub row_count: u32,
    pub total_bytes: u64,
    pub key_offsets_offset: u64,
    pub key_offsets_len: u64,
    pub sorted_keys_offset: u64,
    pub sorted_keys_len: u64,
    pub sequences_offset: u64,
    pub sequences_len: u64,
    pub vectors_offset: u64,
    pub vectors_len: u64,
    pub metadata_offsets_offset: u64,
    pub metadata_offsets_len: u64,
    pub metadata_blob_offset: u64,
    pub metadata_blob_len: u64,
}

impl ColumnarRerankHeader {
    /// Returns the minimum prefix byte length required to parse `header_dir`,
    /// inspecting only the 9-byte `[magic | header_dir_len]` lead-in.
    pub fn peek_header_bytes(prefix: &[u8]) -> Result<usize> {
        if prefix.len() < MAGIC_AND_LEN_BYTES {
            return Err(corrupt("truncated columnar rerank page prefix"));
        }
        if &prefix[..COLUMNAR_RERANK_MAGIC.len()] != COLUMNAR_RERANK_MAGIC {
            return Err(corrupt("invalid columnar rerank page magic"));
        }
        let dir_len = u32::from_le_bytes([prefix[5], prefix[6], prefix[7], prefix[8]]) as usize;
        if dir_len == 0 || dir_len > MAX_HEADER_DIR_BYTES {
            return Err(corrupt("invalid columnar rerank header directory length"));
        }
        MAGIC_AND_LEN_BYTES
            .checked_add(dir_len)
            .ok_or_else(|| corrupt("columnar rerank header length overflow"))
    }

    /// Parses and validates a `ColumnarRerankHeader` from either a full page or any
    /// prefix covering at least `[magic | header_dir_len | header_dir]`.
    pub fn parse_prefix(prefix: &[u8]) -> Result<Self> {
        let header_end = Self::peek_header_bytes(prefix)?;
        let dir_bytes = prefix
            .get(MAGIC_AND_LEN_BYTES..header_end)
            .ok_or_else(|| corrupt("truncated columnar rerank header directory"))?;
        let header: Self = serde_json::from_slice(dir_bytes)
            .map_err(|_| corrupt("invalid columnar rerank header directory JSON"))?;
        header.validate_layout(header_end as u64)?;
        Ok(header)
    }

    /// Parses a prefix and verifies its checkpoint scope `(id, schema, cursor)`.
    pub fn parse_prefix_for_scope(
        prefix: &[u8],
        id: &IndexId,
        schema: &IndexSchema,
        cursor: u64,
    ) -> Result<Self> {
        let header = Self::parse_prefix(prefix)?;
        if header.index != *id || header.schema != *schema || header.cursor != cursor {
            return Err(corrupt("columnar rerank page scope mismatch"));
        }
        Ok(header)
    }

    /// Validates internal structural invariants of a caller-supplied or deserialized header.
    pub fn validate(&self) -> Result<()> {
        if self.key_offsets_offset < MAGIC_AND_LEN_BYTES as u64 {
            return Err(corrupt("columnar rerank header start precedes magic"));
        }
        self.validate_layout(self.key_offsets_offset)
    }

    /// Projects the compact manifest metadata for this page starting at `first_cluster_row`.
    pub fn page_meta(&self, first_cluster_row: u32) -> ColumnarRerankPageMeta {
        ColumnarRerankPageMeta {
            row_count: self.row_count,
            first_cluster_row,
            precision: self.precision,
            sequences_offset: self.sequences_offset,
            vectors_offset: self.vectors_offset,
            metadata_offsets_offset: self.metadata_offsets_offset,
            metadata_blob_offset: self.metadata_blob_offset,
            metadata_blob_len: self.metadata_blob_len,
            total_plaintext_bytes: self.total_bytes,
        }
    }

    fn validate_layout(&self, expected_start: u64) -> Result<()> {
        crate::validate_schema(&self.schema)
            .map_err(|_| corrupt("columnar rerank page invalid schema"))?;
        let rows = u64::from(self.row_count);
        if rows == 0 {
            return Err(corrupt("empty columnar rerank page"));
        }
        let offsets_entries = rows
            .checked_add(1)
            .ok_or_else(|| corrupt("columnar rerank row count overflow"))?;
        let expected_offsets_len = offsets_entries
            .checked_mul(size_of::<u32>() as u64)
            .ok_or_else(|| corrupt("columnar rerank offsets length overflow"))?;
        let expected_sequences_len = rows
            .checked_mul(size_of::<u64>() as u64)
            .ok_or_else(|| corrupt("columnar rerank sequences length overflow"))?;
        let row_vec_bytes = (self.schema.dimension as u64)
            .checked_mul(self.precision.bytes_per_element() as u64)
            .ok_or_else(|| corrupt("columnar rerank vector stride overflow"))?;
        let expected_vectors_len = rows
            .checked_mul(row_vec_bytes)
            .ok_or_else(|| corrupt("columnar rerank vectors length overflow"))?;

        if self.key_offsets_offset != expected_start || self.key_offsets_len != expected_offsets_len
        {
            return Err(corrupt("columnar rerank key_offsets layout mismatch"));
        }
        let expected_sorted_keys_offset = self
            .key_offsets_offset
            .checked_add(self.key_offsets_len)
            .ok_or_else(|| corrupt("columnar rerank sorted_keys offset overflow"))?;
        if self.sorted_keys_offset != expected_sorted_keys_offset {
            return Err(corrupt("columnar rerank sorted_keys layout mismatch"));
        }
        let expected_sequences_offset =
            self.sorted_keys_offset
                .checked_add(self.sorted_keys_len)
                .ok_or_else(|| corrupt("columnar rerank sequences offset overflow"))?;
        if self.sequences_offset != expected_sequences_offset
            || self.sequences_len != expected_sequences_len
        {
            return Err(corrupt("columnar rerank sequences layout mismatch"));
        }
        let expected_vectors_offset = self
            .sequences_offset
            .checked_add(self.sequences_len)
            .ok_or_else(|| corrupt("columnar rerank vectors offset overflow"))?;
        if self.vectors_offset != expected_vectors_offset
            || self.vectors_len != expected_vectors_len
        {
            return Err(corrupt("columnar rerank vectors layout mismatch"));
        }
        let expected_meta_offsets_offset = self
            .vectors_offset
            .checked_add(self.vectors_len)
            .ok_or_else(|| corrupt("columnar rerank metadata_offsets offset overflow"))?;
        if self.metadata_offsets_offset != expected_meta_offsets_offset
            || self.metadata_offsets_len != expected_offsets_len
        {
            return Err(corrupt("columnar rerank metadata_offsets layout mismatch"));
        }
        let expected_meta_blob_offset = self
            .metadata_offsets_offset
            .checked_add(self.metadata_offsets_len)
            .ok_or_else(|| corrupt("columnar rerank metadata_blob offset overflow"))?;
        if self.metadata_blob_offset != expected_meta_blob_offset {
            return Err(corrupt("columnar rerank metadata_blob layout mismatch"));
        }
        let expected_total = self
            .metadata_blob_offset
            .checked_add(self.metadata_blob_len)
            .ok_or_else(|| corrupt("columnar rerank total_bytes overflow"))?;
        if self.total_bytes != expected_total || self.total_bytes > MAX_BATCH_BYTES as u64 {
            return Err(corrupt(
                "columnar rerank total_bytes mismatch or out of bounds",
            ));
        }
        if self.sorted_keys_len > u64::from(u32::MAX)
            || self.metadata_blob_len > u64::from(u32::MAX)
        {
            return Err(corrupt("columnar rerank section exceeds u32 offset range"));
        }
        Ok(())
    }

    /// Returns the byte stride of a single encoded vector row.
    #[inline]
    pub fn vector_row_bytes(&self) -> u64 {
        (self.schema.dimension as u64) * (self.precision.bytes_per_element() as u64)
    }

    /// Returns the exact contiguous byte range covering `[key_offsets | sorted_keys | sequences]`.
    #[inline]
    pub fn keys_and_sequences_range(&self) -> Range<u64> {
        self.key_offsets_offset..(self.sequences_offset + self.sequences_len)
    }

    /// Returns the byte range of the `key_offsets` table.
    #[inline]
    pub fn key_offsets_range(&self) -> Range<u64> {
        self.key_offsets_offset..(self.key_offsets_offset + self.key_offsets_len)
    }

    /// Returns the byte range of the `sorted_keys` UTF-8 blob.
    #[inline]
    pub fn sorted_keys_range(&self) -> Range<u64> {
        self.sorted_keys_offset..(self.sorted_keys_offset + self.sorted_keys_len)
    }

    /// Returns the byte range of the `sequences` `u64` array.
    #[inline]
    pub fn sequences_range(&self) -> Range<u64> {
        self.sequences_offset..(self.sequences_offset + self.sequences_len)
    }

    /// Returns the byte range of the entire `vectors` column.
    #[inline]
    pub fn vectors_range(&self) -> Range<u64> {
        self.vectors_offset..(self.vectors_offset + self.vectors_len)
    }

    /// Returns the exact byte range of vector row `row_idx` inside the page.
    pub fn vector_row_range(&self, row_idx: usize) -> Result<Range<u64>> {
        vector_row_range_parts(
            self.row_count,
            self.vectors_offset,
            self.vectors_len,
            self.schema.dimension,
            self.precision,
            row_idx,
        )
    }

    /// Returns the exact byte ranges for each candidate index in `indices`, preserving order.
    pub fn vector_rows_ranges(&self, indices: &[usize]) -> Result<Vec<Range<u64>>> {
        let mut ranges = Vec::with_capacity(indices.len());
        for &idx in indices {
            ranges.push(self.vector_row_range(idx)?);
        }
        Ok(ranges)
    }

    /// Returns the byte range of the `metadata_offsets` table (`(row_count + 1) * 4` bytes).
    #[inline]
    pub fn metadata_offsets_range(&self) -> Range<u64> {
        self.metadata_offsets_offset..(self.metadata_offsets_offset + self.metadata_offsets_len)
    }

    /// Returns the 8-byte `[start_u32, end_u32]` range inside `metadata_offsets` for `row_idx`.
    pub fn metadata_offset_entry_range(&self, row_idx: usize) -> Result<Range<u64>> {
        metadata_offset_entry_range_parts(
            self.row_count,
            self.metadata_offsets_offset,
            self.metadata_blob_offset,
            row_idx,
        )
    }

    /// Resolves the exact byte range of `row_idx`'s metadata JSON slice within the page
    /// given the full `metadata_offsets` section bytes.
    pub fn metadata_row_range(
        &self,
        row_idx: usize,
        metadata_offsets: &[u8],
    ) -> Result<Range<u64>> {
        metadata_row_range_parts(
            self.row_count,
            self.metadata_offsets_len,
            self.metadata_blob_offset,
            self.metadata_blob_len,
            row_idx,
            metadata_offsets,
        )
    }

    /// Resolves the exact byte range of a row's metadata JSON slice within the page
    /// given its 8-byte `[start_u32, end_u32]` entry fetched via `metadata_offset_entry_range`.
    pub fn metadata_row_range_from_entry(&self, entry_bytes: &[u8]) -> Result<Range<u64>> {
        metadata_row_range_from_entry_parts(
            self.metadata_blob_offset,
            self.metadata_blob_len,
            entry_bytes,
        )
    }

    /// Returns the byte range of the entire `metadata_blob` section.
    #[inline]
    pub fn metadata_blob_range(&self) -> Range<u64> {
        self.metadata_blob_offset..(self.metadata_blob_offset + self.metadata_blob_len)
    }
}

/// Compact per-page offset directory stored in cluster manifests so selective byte-range
/// readers can fetch candidate sequences, vectors, and metadata without reading or parsing
/// the `S3VR\x01` page header or `sorted_keys` directory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ColumnarRerankPageMeta {
    pub row_count: u32,
    pub first_cluster_row: u32,
    pub precision: VectorStoragePrecision,
    pub sequences_offset: u64,
    pub vectors_offset: u64,
    pub metadata_offsets_offset: u64,
    pub metadata_blob_offset: u64,
    pub metadata_blob_len: u64,
    pub total_plaintext_bytes: u64,
}

impl ColumnarRerankPageMeta {
    /// Validates structural offsets, overflow bounds, and total plaintext byte limit.
    pub fn validate(&self, dimension: usize, max_block_bytes: u64) -> Result<()> {
        if !(1..=MAX_DIMENSION).contains(&dimension) {
            return Err(corrupt("columnar rerank meta invalid dimension"));
        }
        let rows = u64::from(self.row_count);
        if rows == 0 {
            return Err(corrupt("empty columnar rerank page meta"));
        }
        let offsets_entries = rows
            .checked_add(1)
            .ok_or_else(|| corrupt("columnar rerank meta row count overflow"))?;
        let expected_offsets_len = offsets_entries
            .checked_mul(size_of::<u32>() as u64)
            .ok_or_else(|| corrupt("columnar rerank meta offsets length overflow"))?;
        let min_sequences_offset = (MAGIC_AND_LEN_BYTES as u64)
            .checked_add(expected_offsets_len)
            .ok_or_else(|| corrupt("columnar rerank meta header offset overflow"))?;
        if self.sequences_offset < min_sequences_offset {
            return Err(corrupt(
                "columnar rerank meta sequences_offset out of bounds",
            ));
        }

        let expected_sequences_len = rows
            .checked_mul(size_of::<u64>() as u64)
            .ok_or_else(|| corrupt("columnar rerank meta sequences length overflow"))?;
        let expected_vectors_offset = self
            .sequences_offset
            .checked_add(expected_sequences_len)
            .ok_or_else(|| corrupt("columnar rerank meta vectors_offset overflow"))?;
        if self.vectors_offset != expected_vectors_offset {
            return Err(corrupt("columnar rerank meta vectors layout mismatch"));
        }

        let row_vec_bytes = (dimension as u64)
            .checked_mul(self.precision.bytes_per_element() as u64)
            .ok_or_else(|| corrupt("columnar rerank meta vector stride overflow"))?;
        let expected_vectors_len = rows
            .checked_mul(row_vec_bytes)
            .ok_or_else(|| corrupt("columnar rerank meta vectors length overflow"))?;
        let expected_meta_offsets_offset = self
            .vectors_offset
            .checked_add(expected_vectors_len)
            .ok_or_else(|| corrupt("columnar rerank meta metadata_offsets offset overflow"))?;
        if self.metadata_offsets_offset != expected_meta_offsets_offset {
            return Err(corrupt(
                "columnar rerank meta metadata_offsets layout mismatch",
            ));
        }

        let expected_meta_blob_offset = self
            .metadata_offsets_offset
            .checked_add(expected_offsets_len)
            .ok_or_else(|| corrupt("columnar rerank meta metadata_blob offset overflow"))?;
        if self.metadata_blob_offset != expected_meta_blob_offset {
            return Err(corrupt(
                "columnar rerank meta metadata_blob layout mismatch",
            ));
        }
        if self.metadata_blob_len > u64::from(u32::MAX) {
            return Err(corrupt(
                "columnar rerank meta blob exceeds u32 offset range",
            ));
        }
        let expected_total = self
            .metadata_blob_offset
            .checked_add(self.metadata_blob_len)
            .ok_or_else(|| corrupt("columnar rerank meta total_plaintext_bytes overflow"))?;
        if self.total_plaintext_bytes != expected_total
            || self.total_plaintext_bytes > max_block_bytes
        {
            return Err(corrupt(
                "columnar rerank meta total_plaintext_bytes mismatch or out of bounds",
            ));
        }
        Ok(())
    }

    /// Returns the exact 8-byte range of `sequences[row_idx]` inside the page.
    pub fn sequence_row_range(&self, row_idx: usize) -> Result<Range<u64>> {
        if row_idx >= self.row_count as usize {
            return Err(FormatError::Invalid(format!(
                "columnar rerank sequence row_idx {row_idx} out of bounds for {} rows",
                self.row_count
            )));
        }
        let rel = (row_idx as u64)
            .checked_mul(size_of::<u64>() as u64)
            .ok_or_else(|| corrupt("columnar rerank sequence row offset overflow"))?;
        let start = self
            .sequences_offset
            .checked_add(rel)
            .ok_or_else(|| corrupt("columnar rerank sequence row start overflow"))?;
        let end = start
            .checked_add(size_of::<u64>() as u64)
            .ok_or_else(|| corrupt("columnar rerank sequence row end overflow"))?;
        if end > self.vectors_offset {
            return Err(corrupt(
                "columnar rerank sequence row out of section bounds",
            ));
        }
        Ok(start..end)
    }

    /// Returns the exact byte range of vector row `row_idx` inside the page.
    pub fn vector_row_range(&self, row_idx: usize, dimension: usize) -> Result<Range<u64>> {
        if !(1..=MAX_DIMENSION).contains(&dimension) {
            return Err(corrupt("invalid columnar vector dimension"));
        }
        let vectors_len = self
            .metadata_offsets_offset
            .checked_sub(self.vectors_offset)
            .ok_or_else(|| corrupt("columnar rerank meta vectors section invalid"))?;
        vector_row_range_parts(
            self.row_count,
            self.vectors_offset,
            vectors_len,
            dimension,
            self.precision,
            row_idx,
        )
    }

    /// Returns the byte range of the `metadata_offsets` table (`(row_count + 1) * 4` bytes).
    #[inline]
    pub fn metadata_offsets_range(&self) -> Range<u64> {
        let len =
            (u64::from(self.row_count).saturating_add(1)).saturating_mul(size_of::<u32>() as u64);
        self.metadata_offsets_offset..self.metadata_offsets_offset.saturating_add(len)
    }

    /// Returns the 8-byte `[start_u32, end_u32]` range inside `metadata_offsets` for `row_idx`.
    pub fn metadata_offset_entry_range(&self, row_idx: usize) -> Result<Range<u64>> {
        metadata_offset_entry_range_parts(
            self.row_count,
            self.metadata_offsets_offset,
            self.metadata_blob_offset,
            row_idx,
        )
    }

    /// Resolves the exact byte range of `row_idx`'s metadata JSON slice within the page
    /// given the full `metadata_offsets` section bytes.
    pub fn metadata_row_range(&self, row_idx: usize, meta_offsets: &[u8]) -> Result<Range<u64>> {
        let expected_len = u64::from(self.row_count)
            .checked_add(1)
            .and_then(|n| n.checked_mul(size_of::<u32>() as u64))
            .ok_or_else(|| corrupt("columnar rerank metadata_offsets length overflow"))?;
        metadata_row_range_parts(
            self.row_count,
            expected_len,
            self.metadata_blob_offset,
            self.metadata_blob_len,
            row_idx,
            meta_offsets,
        )
    }

    /// Resolves the exact byte range of a row's metadata JSON slice within the page
    /// given its 8-byte `[start_u32, end_u32]` entry fetched via `metadata_offset_entry_range`.
    pub fn metadata_row_range_from_entry(&self, entry_slice: &[u8]) -> Result<Range<u64>> {
        metadata_row_range_from_entry_parts(
            self.metadata_blob_offset,
            self.metadata_blob_len,
            entry_slice,
        )
    }
}

fn vector_row_range_parts(
    row_count: u32,
    vectors_offset: u64,
    vectors_len: u64,
    dimension: usize,
    precision: VectorStoragePrecision,
    row_idx: usize,
) -> Result<Range<u64>> {
    if row_idx >= row_count as usize {
        return Err(FormatError::Invalid(format!(
            "columnar rerank vector row_idx {row_idx} out of bounds for {row_count} rows",
        )));
    }
    let stride = (dimension as u64)
        .checked_mul(precision.bytes_per_element() as u64)
        .ok_or_else(|| corrupt("columnar rerank vector stride overflow"))?;
    let rel = (row_idx as u64)
        .checked_mul(stride)
        .ok_or_else(|| corrupt("columnar rerank vector row offset overflow"))?;
    let start = vectors_offset
        .checked_add(rel)
        .ok_or_else(|| corrupt("columnar rerank vector row start overflow"))?;
    let end = start
        .checked_add(stride)
        .ok_or_else(|| corrupt("columnar rerank vector row end overflow"))?;
    let section_end = vectors_offset
        .checked_add(vectors_len)
        .ok_or_else(|| corrupt("columnar rerank vectors section end overflow"))?;
    if end > section_end {
        return Err(corrupt("columnar rerank vector row out of section bounds"));
    }
    Ok(start..end)
}

fn metadata_offset_entry_range_parts(
    row_count: u32,
    metadata_offsets_offset: u64,
    metadata_blob_offset: u64,
    row_idx: usize,
) -> Result<Range<u64>> {
    if row_idx >= row_count as usize {
        return Err(FormatError::Invalid(format!(
            "columnar rerank metadata row_idx {row_idx} out of bounds for {row_count} rows",
        )));
    }
    let rel = (row_idx as u64)
        .checked_mul(size_of::<u32>() as u64)
        .ok_or_else(|| corrupt("columnar rerank metadata entry offset overflow"))?;
    let start = metadata_offsets_offset
        .checked_add(rel)
        .ok_or_else(|| corrupt("columnar rerank metadata entry start overflow"))?;
    let end = start
        .checked_add(8)
        .ok_or_else(|| corrupt("columnar rerank metadata entry end overflow"))?;
    if end > metadata_blob_offset {
        return Err(corrupt(
            "columnar rerank metadata entry out of section bounds",
        ));
    }
    Ok(start..end)
}

fn metadata_row_range_parts(
    row_count: u32,
    metadata_offsets_len: u64,
    metadata_blob_offset: u64,
    metadata_blob_len: u64,
    row_idx: usize,
    metadata_offsets: &[u8],
) -> Result<Range<u64>> {
    if metadata_offsets.len() as u64 != metadata_offsets_len {
        return Err(corrupt(
            "columnar rerank metadata_offsets slice length mismatch",
        ));
    }
    if row_idx >= row_count as usize {
        return Err(FormatError::Invalid(format!(
            "columnar rerank metadata row_idx {row_idx} out of bounds for {row_count} rows",
        )));
    }
    let pos = row_idx
        .checked_mul(size_of::<u32>())
        .ok_or_else(|| corrupt("columnar rerank metadata offset index overflow"))?;
    let end_pos = pos
        .checked_add(8)
        .ok_or_else(|| corrupt("columnar rerank metadata offset end index overflow"))?;
    let entry = metadata_offsets
        .get(pos..end_pos)
        .ok_or_else(|| corrupt("truncated columnar rerank metadata_offsets"))?;
    metadata_row_range_from_entry_parts(metadata_blob_offset, metadata_blob_len, entry)
}

fn metadata_row_range_from_entry_parts(
    metadata_blob_offset: u64,
    metadata_blob_len: u64,
    entry_bytes: &[u8],
) -> Result<Range<u64>> {
    if entry_bytes.len() != 8 {
        return Err(corrupt(
            "invalid columnar rerank metadata offset entry length",
        ));
    }
    let rel_start = u64::from(u32::from_le_bytes([
        entry_bytes[0],
        entry_bytes[1],
        entry_bytes[2],
        entry_bytes[3],
    ]));
    let rel_end = u64::from(u32::from_le_bytes([
        entry_bytes[4],
        entry_bytes[5],
        entry_bytes[6],
        entry_bytes[7],
    ]));
    if rel_start > rel_end || rel_end > metadata_blob_len {
        return Err(corrupt("columnar rerank metadata row offset out of bounds"));
    }
    let start = metadata_blob_offset
        .checked_add(rel_start)
        .ok_or_else(|| corrupt("columnar rerank metadata row start overflow"))?;
    let end = metadata_blob_offset
        .checked_add(rel_end)
        .ok_or_else(|| corrupt("columnar rerank metadata row end overflow"))?;
    Ok(start..end)
}

/// Encodes sorted, validated checkpoint records into a columnar rerank page (`S3VR\x01`)
/// bounded by `MAX_BATCH_BYTES`.
pub fn encode_columnar_rerank_page(
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    precision: VectorStoragePrecision,
    records: &[VersionedDocument],
) -> Result<Bytes> {
    encode_columnar_rerank_page_with_limit(id, schema, cursor, precision, records, MAX_BATCH_BYTES)
}

fn f16_overflows_any(records: &[VersionedDocument]) -> bool {
    records.iter().any(|record| {
        record
            .document
            .vector
            .iter()
            .any(|&v| (f32_to_f16(v) & 0x7c00) == 0x7c00)
    })
}

/// Encodes sorted, validated checkpoint records into one or more columnar rerank pages (`S3VR\x01`),
/// each bounded by `max_page_bytes` (`1..=MAX_BATCH_BYTES`), returning `(page_bytes, RecordPageRange)`.
pub fn encode_columnar_rerank_pages_with_limit<'a>(
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    precision: VectorStoragePrecision,
    records: impl IntoIterator<Item = &'a VersionedDocument>,
    max_page_bytes: usize,
) -> Result<Vec<(Bytes, RecordPageRange)>> {
    Ok(encode_columnar_rerank_pages_with_meta(
        id,
        schema,
        cursor,
        precision,
        records,
        max_page_bytes,
    )?
    .into_iter()
    .map(|(page, range, _meta)| (page, range))
    .collect())
}

/// Encodes sorted, validated checkpoint records into one or more columnar rerank pages (`S3VR\x01`),
/// each bounded by `max_page_bytes` (`1..=MAX_BATCH_BYTES`), returning `(page_bytes, RecordPageRange, ColumnarRerankPageMeta)`.
pub fn encode_columnar_rerank_pages_with_meta<'a>(
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    precision: VectorStoragePrecision,
    records: impl IntoIterator<Item = &'a VersionedDocument>,
    max_page_bytes: usize,
) -> Result<Vec<(Bytes, RecordPageRange, ColumnarRerankPageMeta)>> {
    crate::validate_schema(schema)?;
    if !(1..=MAX_BATCH_BYTES).contains(&max_page_bytes) {
        return Err(FormatError::Invalid(
            "invalid columnar rerank page byte limit".into(),
        ));
    }
    let all: Vec<VersionedDocument> = records.into_iter().cloned().collect();
    if all.is_empty() {
        return Ok(Vec::new());
    }
    let per_row_non_vec = size_of::<u32>() + size_of::<u64>() + size_of::<u32>();
    // Conservative header JSON + initial offset sentinel reservation.
    let base_overhead = MAGIC_AND_LEN_BYTES + 1024 + 2 * size_of::<u32>();
    let mut out = Vec::new();
    let mut start = 0usize;
    while start < all.len() {
        let mut end = start;
        let mut est_bytes = base_overhead;
        let mut page_precision = precision;
        while end < all.len() {
            if page_precision == VectorStoragePrecision::F16 && f16_overflows_any(&all[end..=end]) {
                page_precision = VectorStoragePrecision::F32;
                let promoted_extra = (end - start) * schema.dimension * 2;
                est_bytes = est_bytes.saturating_add(promoted_extra);
            }
            let doc = &all[end].document;
            let row_meta = ColumnarRowMetadata {
                text: doc.text.clone(),
                metadata: doc.metadata.clone(),
            };
            let meta_len = serde_json::to_vec(&row_meta)?.len();
            let row_est = per_row_non_vec
                + schema.dimension * page_precision.bytes_per_element()
                + doc.key.len()
                + meta_len;
            if end > start && est_bytes + row_est > max_page_bytes {
                break;
            }
            est_bytes += row_est;
            end += 1;
        }
        let (encoded, header) = loop {
            match encode_columnar_rerank_page_with_header_limit(
                id,
                schema,
                cursor,
                precision,
                &all[start..end],
                max_page_bytes,
            ) {
                Ok(pair) => break pair,
                Err(FormatError::Capacity(_)) if end - start > 1 => {
                    end -= 1;
                }
                Err(err) => return Err(err),
            }
        };
        let first_cluster_row = u32::try_from(start).map_err(|_| {
            FormatError::Capacity("columnar rerank cluster row offset exceeds u32".into())
        })?;
        let meta = header.page_meta(first_cluster_row);
        let first = all[start].document.key.clone();
        let last = all[end - 1].document.key.clone();
        let range = RecordPageRange::new(first, last, encoded.len() as u64);
        out.push((encoded, range, meta));
        start = end;
    }
    Ok(out)
}

/// Encodes sorted, validated checkpoint records into a columnar rerank page (`S3VR\x01`)
/// bounded by `max_page_bytes` (`1..=MAX_BATCH_BYTES`).
pub fn encode_columnar_rerank_page_with_limit(
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    precision: VectorStoragePrecision,
    records: &[VersionedDocument],
    max_page_bytes: usize,
) -> Result<Bytes> {
    let (page, _) = encode_columnar_rerank_page_with_header_limit(
        id,
        schema,
        cursor,
        precision,
        records,
        max_page_bytes,
    )?;
    Ok(page)
}

fn encode_columnar_rerank_page_with_header_limit(
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    precision: VectorStoragePrecision,
    records: &[VersionedDocument],
    max_page_bytes: usize,
) -> Result<(Bytes, ColumnarRerankHeader)> {
    crate::validate_schema(schema)?;
    if !(1..=MAX_BATCH_BYTES).contains(&max_page_bytes) {
        return Err(FormatError::Invalid(
            "invalid columnar rerank page byte limit".into(),
        ));
    }
    if records.is_empty() {
        return Err(FormatError::Invalid(
            "columnar rerank page requires at least one record".into(),
        ));
    }
    let row_count = u32::try_from(records.len())
        .map_err(|_| FormatError::Capacity("columnar rerank row count exceeds u32".into()))?;
    // Auto-promote F16 pages containing out-of-range coordinates (|v| > 65504.0) to F32
    // so non-finite +/-Inf or NaN values are never emitted into an F16 vector column.
    let effective_precision =
        if precision == VectorStoragePrecision::F16 && f16_overflows_any(records) {
            VectorStoragePrecision::F32
        } else {
            precision
        };

    let mut key_offsets = Vec::with_capacity((records.len() + 1) * size_of::<u32>());
    let mut sorted_keys = Vec::new();
    let mut sequences = Vec::with_capacity(records.len() * size_of::<u64>());
    let vec_stride = schema
        .dimension
        .checked_mul(effective_precision.bytes_per_element())
        .ok_or_else(|| FormatError::Capacity("columnar rerank vector stride overflow".into()))?;
    let total_vec_bytes = records
        .len()
        .checked_mul(vec_stride)
        .ok_or_else(|| FormatError::Capacity("columnar rerank vectors length overflow".into()))?;
    let mut vectors = Vec::with_capacity(total_vec_bytes);
    let mut metadata_offsets = Vec::with_capacity((records.len() + 1) * size_of::<u32>());
    let mut metadata_blob = Vec::new();

    let mut seen_sequences = BTreeSet::new();
    let mut prev_key: Option<&str> = None;

    key_offsets.extend_from_slice(&0_u32.to_le_bytes());
    metadata_offsets.extend_from_slice(&0_u32.to_le_bytes());

    for record in records {
        crate::validate_record(schema, cursor, record)?;
        let doc = &record.document;
        if let Some(prev) = prev_key
            && prev >= doc.key.as_str()
        {
            return Err(FormatError::Invalid(
                "columnar rerank records must have strictly sorted unique keys".into(),
            ));
        }
        prev_key = Some(doc.key.as_str());
        if !seen_sequences.insert(record.sequence) {
            return Err(FormatError::Invalid(
                "columnar rerank records must have unique sequences".into(),
            ));
        }

        sorted_keys.extend_from_slice(doc.key.as_bytes());
        let key_end = u32::try_from(sorted_keys.len())
            .map_err(|_| FormatError::Capacity("columnar rerank keys exceed u32".into()))?;
        key_offsets.extend_from_slice(&key_end.to_le_bytes());
        sequences.extend_from_slice(&record.sequence.to_le_bytes());

        match effective_precision {
            VectorStoragePrecision::F32 => {
                for &v in &doc.vector {
                    vectors.extend_from_slice(&v.to_le_bytes());
                }
            }
            VectorStoragePrecision::F16 => {
                let mut f16_norm_sq = 0.0_f64;
                for &v in &doc.vector {
                    let h = f32_to_f16(v);
                    let decoded = f16_to_f32(h);
                    if !decoded.is_finite() {
                        return Err(FormatError::Invalid(
                            "vector coordinate overflows IEEE-754 f16".into(),
                        ));
                    }
                    f16_norm_sq += f64::from(decoded) * f64::from(decoded);
                    vectors.extend_from_slice(&h.to_le_bytes());
                }
                if schema.metric == s3v_proto::Metric::Cosine && f16_norm_sq == 0.0 {
                    return Err(FormatError::Invalid(
                        "cosine vector underflows to zero norm in IEEE-754 f16".into(),
                    ));
                }
            }
        }

        let row_meta = ColumnarRowMetadata {
            text: doc.text.clone(),
            metadata: doc.metadata.clone(),
        };
        let encoded_meta = serde_json::to_vec(&row_meta)?;
        metadata_blob.extend_from_slice(&encoded_meta);
        let meta_end = u32::try_from(metadata_blob.len())
            .map_err(|_| FormatError::Capacity("columnar rerank metadata exceeds u32".into()))?;
        metadata_offsets.extend_from_slice(&meta_end.to_le_bytes());
    }

    // Solve fixed-point length for JSON header_dir (offsets depend on header_dir.len()).
    let mut header_dir_len_guess = 0_usize;
    let (header_dir_bytes, header) = loop {
        let start = (MAGIC_AND_LEN_BYTES + header_dir_len_guess) as u64;
        let key_offsets_offset = start;
        let key_offsets_len = key_offsets.len() as u64;
        let sorted_keys_offset = key_offsets_offset + key_offsets_len;
        let sorted_keys_len = sorted_keys.len() as u64;
        let sequences_offset = sorted_keys_offset + sorted_keys_len;
        let sequences_len = sequences.len() as u64;
        let vectors_offset = sequences_offset + sequences_len;
        let vectors_len = vectors.len() as u64;
        let metadata_offsets_offset = vectors_offset + vectors_len;
        let metadata_offsets_len = metadata_offsets.len() as u64;
        let metadata_blob_offset = metadata_offsets_offset + metadata_offsets_len;
        let metadata_blob_len = metadata_blob.len() as u64;
        let total_bytes = metadata_blob_offset + metadata_blob_len;

        let header = ColumnarRerankHeader {
            index: id.clone(),
            schema: schema.clone(),
            cursor,
            precision: effective_precision,
            row_count,
            total_bytes,
            key_offsets_offset,
            key_offsets_len,
            sorted_keys_offset,
            sorted_keys_len,
            sequences_offset,
            sequences_len,
            vectors_offset,
            vectors_len,
            metadata_offsets_offset,
            metadata_offsets_len,
            metadata_blob_offset,
            metadata_blob_len,
        };
        let serialized = serde_json::to_vec(&header)?;
        if serialized.len() == header_dir_len_guess {
            break (serialized, header);
        }
        header_dir_len_guess = serialized.len();
    };

    if header_dir_bytes.len() > MAX_HEADER_DIR_BYTES {
        return Err(FormatError::Capacity(
            "columnar rerank header directory exceeds bound".into(),
        ));
    }
    let total_len = MAGIC_AND_LEN_BYTES
        + header_dir_bytes.len()
        + key_offsets.len()
        + sorted_keys.len()
        + sequences.len()
        + vectors.len()
        + metadata_offsets.len()
        + metadata_blob.len();
    if total_len > max_page_bytes {
        return Err(FormatError::Capacity(
            "columnar rerank page exceeds byte limit".into(),
        ));
    }

    let mut page = Vec::with_capacity(total_len);
    page.extend_from_slice(COLUMNAR_RERANK_MAGIC);
    page.extend_from_slice(&(header_dir_bytes.len() as u32).to_le_bytes());
    page.extend_from_slice(&header_dir_bytes);
    page.extend_from_slice(&key_offsets);
    page.extend_from_slice(&sorted_keys);
    page.extend_from_slice(&sequences);
    page.extend_from_slice(&vectors);
    page.extend_from_slice(&metadata_offsets);
    page.extend_from_slice(&metadata_blob);
    debug_assert_eq!(page.len(), total_len);
    Ok((Bytes::from(page), header))
}

/// Encodes a colocated cluster block (`S3CB\x01`) packing compact postings and columnar rerank bytes.
pub fn encode_colocated_cluster_block(
    postings: &[u8],
    rerank: &[u8],
    max_bytes: usize,
) -> Result<Bytes> {
    if postings.is_empty() || rerank.is_empty() {
        return Err(FormatError::Invalid(
            "colocated cluster block sections must be non-empty".into(),
        ));
    }
    let postings_len = u32::try_from(postings.len())
        .map_err(|_| FormatError::Capacity("colocated cluster block postings exceed u32".into()))?;
    let rerank_len = u32::try_from(rerank.len())
        .map_err(|_| FormatError::Capacity("colocated cluster block rerank exceeds u32".into()))?;
    let total_len = COLOCATED_HEADER_BYTES
        .checked_add(postings.len())
        .and_then(|n| n.checked_add(rerank.len()))
        .ok_or_else(|| {
            FormatError::Capacity("colocated cluster block total length overflow".into())
        })?;
    if total_len > max_bytes {
        return Err(FormatError::Capacity(
            "colocated cluster block exceeds byte limit".into(),
        ));
    }
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(COLOCATED_BLOCK_MAGIC);
    out.extend_from_slice(&postings_len.to_le_bytes());
    out.extend_from_slice(&rerank_len.to_le_bytes());
    out.extend_from_slice(postings);
    out.extend_from_slice(rerank);
    debug_assert_eq!(out.len(), total_len);
    Ok(Bytes::from(out))
}

/// Decodes and validates a colocated cluster block (`S3CB\x01`), returning the byte ranges
/// `(postings_range, rerank_range)` within `payload`.
pub fn decode_colocated_cluster_block(payload: &[u8]) -> Result<(Range<usize>, Range<usize>)> {
    if payload.len() < COLOCATED_HEADER_BYTES {
        return Err(corrupt("truncated colocated cluster block header"));
    }
    if &payload[..COLOCATED_BLOCK_MAGIC.len()] != COLOCATED_BLOCK_MAGIC {
        return Err(corrupt("invalid colocated cluster block magic"));
    }
    let postings_len = usize::try_from(u32::from_le_bytes([
        payload[5], payload[6], payload[7], payload[8],
    ]))
    .map_err(|_| corrupt("colocated cluster block postings length overflow"))?;
    let rerank_len = usize::try_from(u32::from_le_bytes([
        payload[9],
        payload[10],
        payload[11],
        payload[12],
    ]))
    .map_err(|_| corrupt("colocated cluster block rerank length overflow"))?;
    if postings_len == 0 || rerank_len == 0 {
        return Err(corrupt(
            "colocated cluster block section length must be non-zero",
        ));
    }
    let postings_end = COLOCATED_HEADER_BYTES
        .checked_add(postings_len)
        .ok_or_else(|| corrupt("colocated cluster block postings offset overflow"))?;
    let total_len = postings_end
        .checked_add(rerank_len)
        .ok_or_else(|| corrupt("colocated cluster block total length overflow"))?;
    if payload.len() != total_len {
        return Err(corrupt("colocated cluster block length mismatch"));
    }
    Ok((
        COLOCATED_HEADER_BYTES..postings_end,
        postings_end..total_len,
    ))
}

/// Decodes a single vector row slice fetched via `ColumnarRerankHeader::vector_row_range`
/// into `out`, clearing `out` upfront and clearing `out` on any decode error.
pub fn decode_columnar_vector_into(
    slice: &[u8],
    dimension: usize,
    precision: VectorStoragePrecision,
    out: &mut Vec<f32>,
) -> Result<()> {
    out.clear();
    if !(1..=MAX_DIMENSION).contains(&dimension) {
        return Err(corrupt("invalid columnar vector dimension"));
    }
    let expected = dimension
        .checked_mul(precision.bytes_per_element())
        .ok_or_else(|| corrupt("columnar vector slice size overflow"))?;
    if slice.len() != expected {
        return Err(corrupt("columnar vector slice length mismatch"));
    }
    out.reserve(dimension);
    match precision {
        VectorStoragePrecision::F32 => decode_f32_slice_into(slice, out),
        VectorStoragePrecision::F16 => decode_f16_slice_into(slice, out),
    }
}

#[inline]
fn decode_f32_slice_into(slice: &[u8], out: &mut Vec<f32>) -> Result<()> {
    let (chunks, rem) = slice.as_chunks::<32>();
    for chunk in chunks {
        let words = [
            u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
            u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
            u32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
            u32::from_le_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]),
            u32::from_le_bytes([chunk[16], chunk[17], chunk[18], chunk[19]]),
            u32::from_le_bytes([chunk[20], chunk[21], chunk[22], chunk[23]]),
            u32::from_le_bytes([chunk[24], chunk[25], chunk[26], chunk[27]]),
            u32::from_le_bytes([chunk[28], chunk[29], chunk[30], chunk[31]]),
        ];
        let mut non_finite = 0_u32;
        for &bits in &words {
            non_finite |= u32::from((bits & 0x7f80_0000) == 0x7f80_0000);
        }
        if non_finite != 0 {
            out.clear();
            return Err(corrupt(
                "non-finite f32 coordinate in columnar vector slice",
            ));
        }
        let vals = words.map(f32::from_bits);
        out.extend_from_slice(&vals);
    }

    let (rem_words, tail) = rem.as_chunks::<4>();
    debug_assert!(tail.is_empty());
    for word in rem_words {
        let bits = u32::from_le_bytes(*word);
        if (bits & 0x7f80_0000) == 0x7f80_0000 {
            out.clear();
            return Err(corrupt(
                "non-finite f32 coordinate in columnar vector slice",
            ));
        }
        out.push(f32::from_bits(bits));
    }
    Ok(())
}

#[inline]
fn decode_f16_slice_into(slice: &[u8], out: &mut Vec<f32>) -> Result<()> {
    let (chunks, rem) = slice.as_chunks::<16>();
    for chunk in chunks {
        let lanes = [
            u16::from_le_bytes([chunk[0], chunk[1]]),
            u16::from_le_bytes([chunk[2], chunk[3]]),
            u16::from_le_bytes([chunk[4], chunk[5]]),
            u16::from_le_bytes([chunk[6], chunk[7]]),
            u16::from_le_bytes([chunk[8], chunk[9]]),
            u16::from_le_bytes([chunk[10], chunk[11]]),
            u16::from_le_bytes([chunk[12], chunk[13]]),
            u16::from_le_bytes([chunk[14], chunk[15]]),
        ];
        let mut special = 0_u16;
        for &raw in &lanes {
            // True iff binary16 exponent is 0 (zero/subnormal) or 31 (Inf/NaN).
            special |= u16::from((raw & 0x7c00).wrapping_sub(0x0400) >= 0x7800);
        }
        if special == 0 {
            let vals = lanes.map(|raw| {
                f32::from_bits(
                    (u32::from(raw & 0x8000) << 16)
                        | ((u32::from(raw & 0x7fff) + (112 << 10)) << 13),
                )
            });
            out.extend_from_slice(&vals);
        } else {
            let mut vals = [0.0_f32; 8];
            for (dst, &raw) in vals.iter_mut().zip(&lanes) {
                let value = f16_to_f32(raw);
                if !value.is_finite() {
                    out.clear();
                    return Err(corrupt(
                        "non-finite f16 coordinate in columnar vector slice",
                    ));
                }
                *dst = value;
            }
            out.extend_from_slice(&vals);
        }
    }

    let (rem_words, tail) = rem.as_chunks::<2>();
    debug_assert!(tail.is_empty());
    for word in rem_words {
        let raw = u16::from_le_bytes(*word);
        let value = f16_to_f32(raw);
        if !value.is_finite() {
            out.clear();
            return Err(corrupt(
                "non-finite f16 coordinate in columnar vector slice",
            ));
        }
        out.push(value);
    }
    Ok(())
}

/// Decodes a single vector row slice fetched via `ColumnarRerankHeader::vector_row_range`.
pub fn decode_columnar_vector_slice(
    slice: &[u8],
    dimension: usize,
    precision: VectorStoragePrecision,
) -> Result<Vec<f32>> {
    if !(1..=MAX_DIMENSION).contains(&dimension) {
        return Err(corrupt("invalid columnar vector dimension"));
    }
    let mut out = Vec::with_capacity(dimension);
    decode_columnar_vector_into(slice, dimension, precision, &mut out)?;
    Ok(out)
}

/// Decodes and validates a single row's metadata JSON slice fetched via
/// `ColumnarRerankHeader::metadata_row_range`.
pub fn decode_columnar_metadata_slice(slice: &[u8]) -> Result<ColumnarRowMetadata> {
    if slice.is_empty() || slice.len() > MAX_BATCH_BYTES {
        return Err(corrupt("invalid columnar metadata slice size"));
    }
    let row: ColumnarRowMetadata =
        serde_json::from_slice(slice).map_err(|_| corrupt("invalid columnar metadata row JSON"))?;
    if row.text.as_ref().is_some_and(|t| t.len() > MAX_TEXT_BYTES) {
        return Err(corrupt("columnar metadata row text exceeds 64 KiB"));
    }
    if row.metadata.len() > MAX_METADATA_FIELDS {
        return Err(corrupt("columnar metadata row exceeds 32 fields"));
    }
    for (field, value) in &row.metadata {
        validate_key(field).map_err(|_| corrupt("invalid columnar metadata field key"))?;
        if !is_finite_scalar(value) {
            return Err(corrupt("columnar metadata value must be finite scalar"));
        }
        if value.as_str().is_some_and(|s| s.len() > MAX_METADATA_BYTES) {
            return Err(corrupt("columnar metadata scalar too large"));
        }
    }
    let encoded_meta_len =
        json_encoded_len(&row.metadata).map_err(|_| corrupt("columnar metadata JSON size"))?;
    if encoded_meta_len > MAX_METADATA_BYTES {
        return Err(corrupt("columnar metadata exceeds 16 KiB encoded"));
    }
    Ok(row)
}

/// Decodes the contiguous `[key_offsets | sorted_keys | sequences]` slice fetched via
/// `ColumnarRerankHeader::keys_and_sequences_range`.
pub fn decode_columnar_keys_and_sequences(
    header: &ColumnarRerankHeader,
    slice: &[u8],
) -> Result<Vec<(String, u64)>> {
    header.validate()?;
    let range = header.keys_and_sequences_range();
    let expected_len = usize::try_from(
        range
            .end
            .checked_sub(range.start)
            .ok_or_else(|| corrupt("columnar keys_and_sequences range invalid"))?,
    )
    .map_err(|_| corrupt("columnar keys_and_sequences length overflow"))?;
    if slice.len() != expected_len {
        return Err(corrupt("columnar keys_and_sequences slice length mismatch"));
    }
    let key_offsets_len = usize::try_from(header.key_offsets_len)
        .map_err(|_| corrupt("columnar key_offsets length overflow"))?;
    let sorted_keys_len = usize::try_from(header.sorted_keys_len)
        .map_err(|_| corrupt("columnar sorted_keys length overflow"))?;
    let keys_end = key_offsets_len
        .checked_add(sorted_keys_len)
        .ok_or_else(|| corrupt("columnar keys section offset overflow"))?;
    let key_offsets_bytes = slice
        .get(..key_offsets_len)
        .ok_or_else(|| corrupt("columnar key_offsets slice out of bounds"))?;
    let sorted_keys_bytes = slice
        .get(key_offsets_len..keys_end)
        .ok_or_else(|| corrupt("columnar sorted_keys slice out of bounds"))?;
    let sequences_bytes = slice
        .get(keys_end..)
        .ok_or_else(|| corrupt("columnar sequences slice out of bounds"))?;

    let rows = header.row_count as usize;
    let mut result = Vec::with_capacity(rows);
    let first_off_bytes = key_offsets_bytes
        .get(..4)
        .ok_or_else(|| corrupt("truncated columnar key_offsets"))?;
    let mut prev_offset = u32::from_le_bytes([
        first_off_bytes[0],
        first_off_bytes[1],
        first_off_bytes[2],
        first_off_bytes[3],
    ]);
    if prev_offset != 0 {
        return Err(corrupt("columnar key_offsets must start at 0"));
    }
    let mut prev_key: Option<String> = None;
    let mut seen_seq = BTreeSet::new();

    for row_idx in 0..rows {
        let next_pos = (row_idx + 1)
            .checked_mul(4)
            .ok_or_else(|| corrupt("columnar key_offsets index overflow"))?;
        let next_off_bytes = key_offsets_bytes
            .get(next_pos..next_pos + 4)
            .ok_or_else(|| corrupt("truncated columnar key_offsets entry"))?;
        let next_offset = u32::from_le_bytes([
            next_off_bytes[0],
            next_off_bytes[1],
            next_off_bytes[2],
            next_off_bytes[3],
        ]);
        if next_offset < prev_offset || (next_offset as usize) > sorted_keys_bytes.len() {
            return Err(corrupt("columnar key_offsets monotonic bounds violated"));
        }
        let key_bytes = sorted_keys_bytes
            .get(prev_offset as usize..next_offset as usize)
            .ok_or_else(|| corrupt("columnar key slice out of bounds"))?;
        let key = std::str::from_utf8(key_bytes)
            .map_err(|_| corrupt("columnar key is not valid UTF-8"))?;
        validate_key(key).map_err(|_| corrupt("invalid key in columnar rerank page"))?;
        if let Some(prev) = prev_key.as_deref()
            && prev >= key
        {
            return Err(corrupt("columnar keys are not strictly sorted"));
        }
        prev_key = Some(key.to_owned());
        prev_offset = next_offset;

        let seq_pos = row_idx
            .checked_mul(8)
            .ok_or_else(|| corrupt("columnar sequence index overflow"))?;
        let seq_bytes = sequences_bytes
            .get(seq_pos..seq_pos + 8)
            .ok_or_else(|| corrupt("truncated columnar sequence entry"))?;
        let seq = u64::from_le_bytes([
            seq_bytes[0],
            seq_bytes[1],
            seq_bytes[2],
            seq_bytes[3],
            seq_bytes[4],
            seq_bytes[5],
            seq_bytes[6],
            seq_bytes[7],
        ]);
        if seq == 0 || seq > header.cursor || !seen_seq.insert(seq) {
            return Err(corrupt(
                "invalid or duplicate sequence in columnar rerank page",
            ));
        }
        result.push((key.to_owned(), seq));
    }
    if (prev_offset as usize) != sorted_keys_bytes.len() {
        return Err(corrupt(
            "columnar key_offsets final offset does not match sorted_keys_len",
        ));
    }
    Ok(result)
}

/// Decodes a complete columnar rerank page (`S3VR\x01`) into validated `VersionedDocument` records.
pub fn decode_columnar_rerank_page(
    payload: &[u8],
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
) -> Result<Vec<VersionedDocument>> {
    if payload.len() > MAX_BATCH_BYTES {
        return Err(corrupt("columnar rerank page exceeds 1 MiB"));
    }
    let header = ColumnarRerankHeader::parse_prefix_for_scope(payload, id, schema, cursor)?;
    if payload.len() as u64 != header.total_bytes {
        return Err(corrupt("columnar rerank payload length mismatch"));
    }
    let ks_range = header.keys_and_sequences_range();
    let keys_and_seqs = decode_columnar_keys_and_sequences(
        &header,
        &payload[ks_range.start as usize..ks_range.end as usize],
    )?;

    let meta_offsets_range = header.metadata_offsets_range();
    let meta_offsets = &payload[meta_offsets_range.start as usize..meta_offsets_range.end as usize];
    let first_meta_off = u32::from_le_bytes([
        meta_offsets[0],
        meta_offsets[1],
        meta_offsets[2],
        meta_offsets[3],
    ]);
    if first_meta_off != 0 {
        return Err(corrupt("columnar metadata_offsets must start at 0"));
    }
    let mut prev_meta_end = 0_u64;

    let mut records = Vec::with_capacity(keys_and_seqs.len());
    for (row_idx, (key, sequence)) in keys_and_seqs.into_iter().enumerate() {
        let vec_range = header.vector_row_range(row_idx)?;
        let vector = decode_columnar_vector_slice(
            &payload[vec_range.start as usize..vec_range.end as usize],
            header.schema.dimension,
            header.precision,
        )?;
        let meta_range = header.metadata_row_range(row_idx, meta_offsets)?;
        let rel_start = meta_range.start - header.metadata_blob_offset;
        let rel_end = meta_range.end - header.metadata_blob_offset;
        if rel_start != prev_meta_end {
            return Err(corrupt("columnar metadata_offsets gap or overlap"));
        }
        prev_meta_end = rel_end;

        let row_meta = decode_columnar_metadata_slice(
            &payload[meta_range.start as usize..meta_range.end as usize],
        )?;
        let record = VersionedDocument {
            sequence,
            document: Document {
                key,
                vector,
                text: row_meta.text,
                metadata: row_meta.metadata,
            },
        };
        crate::validate_record(schema, cursor, &record)
            .map_err(|_| corrupt("columnar rerank decoded record failed validation"))?;
        records.push(record);
    }
    if prev_meta_end != header.metadata_blob_len {
        return Err(corrupt("columnar metadata_offsets final offset mismatch"));
    }
    Ok(records)
}

#[cfg(test)]
mod tests {
    use super::*;
    use s3v_proto::{FORMAT_VERSION, Metric};
    use serde_json::json;

    fn test_scope(dimension: usize) -> (IndexId, IndexSchema, u64) {
        (
            IndexId {
                tenant: "tenant-col".into(),
                index: "idx-rerank".into(),
            },
            IndexSchema {
                version: FORMAT_VERSION,
                dimension,
                metric: Metric::Euclidean,
            },
            10_000,
        )
    }

    fn sample_records(count: usize, dim: usize) -> Vec<VersionedDocument> {
        (0..count)
            .map(|i| {
                let vector: Vec<f32> = (0..dim)
                    .map(|d| (((i * 31 + d * 17) % 200) as f32 - 100.0) * 0.0125)
                    .collect();
                VersionedDocument {
                    sequence: (i as u64) + 10,
                    document: Document {
                        key: format!("doc-{i:04}"),
                        vector,
                        text: (i % 2 == 0).then(|| format!("summary for document {i}")),
                        metadata: BTreeMap::from([
                            (
                                "tier".into(),
                                json!(if i % 3 == 0 { "gold" } else { "std" }),
                            ),
                            ("rank".into(), json!(i as i64)),
                        ]),
                    },
                }
            })
            .collect()
    }

    #[test]
    fn ieee754_binary16_encode_decode_matches_exact_bit_patterns_and_rounding() {
        let exact_cases: &[(&str, f32, u16)] = &[
            ("pos_zero", 0.0_f32, 0x0000),
            ("neg_zero", -0.0_f32, 0x8000),
            ("one", 1.0_f32, 0x3c00),
            ("neg_two", -2.0_f32, 0xc000),
            ("max_normal", 65504.0_f32, 0x7bff),
            ("overflow_tie_even_to_inf", 65520.0_f32, 0x7c00),
            ("min_normal", 2.0_f32.powi(-14), 0x0400),
            ("min_subnormal", 2.0_f32.powi(-24), 0x0001),
            (
                "half_min_subnormal_ties_even_zero",
                2.0_f32.powi(-25),
                0x0000,
            ),
            (
                "above_half_min_subnormal_rounds_up",
                2.0_f32.powi(-25) * 1.5,
                0x0001,
            ),
            ("pos_inf", f32::INFINITY, 0x7c00),
            ("neg_inf", f32::NEG_INFINITY, 0xfc00),
        ];
        for (name, input, expected_bits) in exact_cases {
            let got = f32_to_f16(*input);
            assert_eq!(got, *expected_bits, "encode case={name}");
        }
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());

        // Exhaustive round-trip over all 65,536 binary16 bit patterns.
        for raw in 0_u16..=u16::MAX {
            let as_f32 = f16_to_f32(raw);
            let back = f32_to_f16(as_f32);
            if as_f32.is_nan() {
                assert!(f16_to_f32(back).is_nan(), "NaN raw={raw:#06x}");
            } else {
                assert_eq!(back, raw, "roundtrip raw={raw:#06x} f32={as_f32}");
            }
        }
    }

    #[test]
    fn columnar_rerank_roundtrip_f32_and_f16_and_selective_byte_range_parity() {
        let (id, schema, cursor) = test_scope(32);
        let records = sample_records(24, 32);

        let table: &[(&str, VectorStoragePrecision, f32)] = &[
            ("f32_exact", VectorStoragePrecision::F32, 0.0),
            ("f16_tolerance", VectorStoragePrecision::F16, 1.5e-3),
        ];

        for (name, precision, max_tol) in table {
            let page = encode_columnar_rerank_page(&id, &schema, cursor, *precision, &records)
                .unwrap_or_else(|e| panic!("encode {name} failed: {e}"));

            // Parse header from just the exact header prefix (never reading vectors/metadata).
            let header_bytes = ColumnarRerankHeader::peek_header_bytes(&page).unwrap();
            let header = ColumnarRerankHeader::parse_prefix_for_scope(
                &page[..header_bytes],
                &id,
                &schema,
                cursor,
            )
            .unwrap();
            assert_eq!(header.row_count as usize, records.len(), "case={name}");
            assert_eq!(header.precision, *precision, "case={name}");
            assert_eq!(header.total_bytes as usize, page.len(), "case={name}");

            // Full decode matches original records within precision tolerance.
            let full_decoded = decode_columnar_rerank_page(&page, &id, &schema, cursor).unwrap();
            assert_eq!(full_decoded.len(), records.len(), "case={name}");
            for (orig, dec) in records.iter().zip(&full_decoded) {
                assert_eq!(dec.sequence, orig.sequence, "case={name}");
                assert_eq!(dec.document.key, orig.document.key, "case={name}");
                assert_eq!(dec.document.text, orig.document.text, "case={name}");
                assert_eq!(dec.document.metadata, orig.document.metadata, "case={name}");
                for (&a, &b) in orig.document.vector.iter().zip(&dec.document.vector) {
                    assert!(
                        (a - b).abs() <= *max_tol,
                        "case={name}: a={a} b={b} tol={max_tol}"
                    );
                }
            }

            // Selective byte-range decode for keys/sequences, candidate vectors, and winner metadata
            // must match full decode bit-for-bit.
            let ks_range = header.keys_and_sequences_range();
            let ks = decode_columnar_keys_and_sequences(
                &header,
                &page[ks_range.start as usize..ks_range.end as usize],
            )
            .unwrap();
            assert_eq!(ks.len(), records.len());

            let candidate_indices = [0_usize, 5, 13, 23];
            let vec_ranges = header.vector_rows_ranges(&candidate_indices).unwrap();
            for (&row_idx, range) in candidate_indices.iter().zip(&vec_ranges) {
                let vec_slice = &page[range.start as usize..range.end as usize];
                let decoded_vec =
                    decode_columnar_vector_slice(vec_slice, schema.dimension, *precision).unwrap();
                assert_eq!(
                    decoded_vec, full_decoded[row_idx].document.vector,
                    "case={name} row={row_idx}"
                );
            }

            let meta_offsets_range = header.metadata_offsets_range();
            let meta_offsets =
                &page[meta_offsets_range.start as usize..meta_offsets_range.end as usize];
            for &row_idx in &candidate_indices {
                let meta_range = header.metadata_row_range(row_idx, meta_offsets).unwrap();
                let entry_range = header.metadata_offset_entry_range(row_idx).unwrap();
                let meta_range_from_entry = header
                    .metadata_row_range_from_entry(
                        &page[entry_range.start as usize..entry_range.end as usize],
                    )
                    .unwrap();
                assert_eq!(meta_range, meta_range_from_entry);

                let row_meta = decode_columnar_metadata_slice(
                    &page[meta_range.start as usize..meta_range.end as usize],
                )
                .unwrap();
                assert_eq!(row_meta.text, full_decoded[row_idx].document.text);
                assert_eq!(row_meta.metadata, full_decoded[row_idx].document.metadata);
            }
        }
    }

    #[test]
    fn columnar_rerank_rejects_truncated_corrupt_overflow_and_header_payload_gaps() {
        let (id, schema, cursor) = test_scope(4);
        let records = sample_records(3, 4);
        let page = encode_columnar_rerank_page(
            &id,
            &schema,
            cursor,
            VectorStoragePrecision::F32,
            &records,
        )
        .unwrap();
        let header_end = ColumnarRerankHeader::peek_header_bytes(&page).unwrap();
        let base_header = ColumnarRerankHeader::parse_prefix(&page).unwrap();

        // Truncated prefixes.
        for len in [0_usize, 4, 5, 8, 9, header_end - 1] {
            assert!(
                matches!(
                    ColumnarRerankHeader::parse_prefix(&page[..len]),
                    Err(FormatError::Corrupt(_))
                ),
                "expected Corrupt for truncated prefix len={len}"
            );
        }

        // Wrong magic.
        let mut bad_magic = page.to_vec();
        bad_magic[4] = 0x02;
        assert!(matches!(
            ColumnarRerankHeader::parse_prefix(&bad_magic),
            Err(FormatError::Corrupt(_))
        ));

        // Corrupt header directory cases: header-plus-payload gap, section gap/overlap,
        // overflow total_bytes, zero rows, and total_bytes > MAX_BATCH_BYTES.
        let mut gap_after_header = base_header.clone();
        gap_after_header.key_offsets_offset += 4;
        gap_after_header.sorted_keys_offset += 4;
        gap_after_header.sequences_offset += 4;
        gap_after_header.vectors_offset += 4;
        gap_after_header.metadata_offsets_offset += 4;
        gap_after_header.metadata_blob_offset += 4;
        gap_after_header.total_bytes += 4;

        let mut vectors_gap = base_header.clone();
        vectors_gap.vectors_offset += 8;
        vectors_gap.metadata_offsets_offset += 8;
        vectors_gap.metadata_blob_offset += 8;
        vectors_gap.total_bytes += 8;

        let mut overflow_total = base_header.clone();
        overflow_total.metadata_blob_len = u64::MAX;
        overflow_total.total_bytes = u64::MAX;

        let mut zero_rows = base_header.clone();
        zero_rows.row_count = 0;

        let mut exceeds_batch = base_header.clone();
        exceeds_batch.metadata_blob_len = (MAX_BATCH_BYTES as u64) + 1;
        exceeds_batch.total_bytes =
            exceeds_batch.metadata_blob_offset + exceeds_batch.metadata_blob_len;

        let mutated_headers: &[(&str, ColumnarRerankHeader)] = &[
            ("gap_after_header", gap_after_header),
            ("vectors_gap", vectors_gap),
            ("overflow_total", overflow_total),
            ("zero_rows", zero_rows),
            ("exceeds_batch", exceeds_batch),
        ];

        for (name, mutated) in mutated_headers {
            let dir_json = serde_json::to_vec(mutated).unwrap();
            let mut buf = Vec::new();
            buf.extend_from_slice(COLUMNAR_RERANK_MAGIC);
            buf.extend_from_slice(&(dir_json.len() as u32).to_le_bytes());
            buf.extend_from_slice(&dir_json);
            assert!(
                matches!(
                    ColumnarRerankHeader::parse_prefix(&buf),
                    Err(FormatError::Corrupt(_))
                ),
                "expected Corrupt for mutated header case={name}"
            );
        }

        // Truncated full page body rejected.
        assert!(matches!(
            decode_columnar_rerank_page(&page[..page.len() - 1], &id, &schema, cursor),
            Err(FormatError::Corrupt(_))
        ));

        // Out-of-bounds row index rejected.
        assert!(matches!(
            base_header.vector_row_range(3),
            Err(FormatError::Invalid(_))
        ));
        assert!(matches!(
            base_header.metadata_offset_entry_range(3),
            Err(FormatError::Invalid(_))
        ));

        // Non-finite vector coordinate in F32 & F16 slices rejected.
        let mut nan_f32 = Vec::new();
        for v in [1.0_f32, f32::NAN, 0.0, 0.5] {
            nan_f32.extend_from_slice(&v.to_le_bytes());
        }
        assert!(matches!(
            decode_columnar_vector_slice(&nan_f32, 4, VectorStoragePrecision::F32),
            Err(FormatError::Corrupt(_))
        ));

        let mut inf_f16 = Vec::new();
        for bits in [0x3c00_u16, 0x7c00, 0x0000, 0x3c00] {
            inf_f16.extend_from_slice(&bits.to_le_bytes());
        }
        assert!(matches!(
            decode_columnar_vector_slice(&inf_f16, 4, VectorStoragePrecision::F16),
            Err(FormatError::Corrupt(_))
        ));

        // Unsorted keys rejected on encode; F16 overflow auto-promotes to F32.
        let mut unsorted = records.clone();
        unsorted.swap(0, 1);
        assert!(matches!(
            encode_columnar_rerank_page(
                &id,
                &schema,
                cursor,
                VectorStoragePrecision::F32,
                &unsorted
            ),
            Err(FormatError::Invalid(_))
        ));
        let mut f16_overflow = records.clone();
        f16_overflow[0].document.vector[0] = 100_000.0_f32;
        let promoted = encode_columnar_rerank_page(
            &id,
            &schema,
            cursor,
            VectorStoragePrecision::F16,
            &f16_overflow,
        )
        .unwrap();
        let promoted_header = ColumnarRerankHeader::parse_prefix(&promoted).unwrap();
        assert_eq!(promoted_header.precision, VectorStoragePrecision::F32);
        let decoded_promoted =
            decode_columnar_rerank_page(&promoted, &id, &schema, cursor).unwrap();
        assert_eq!(decoded_promoted[0].document.vector[0], 100_000.0_f32);
    }

    #[test]
    fn f16_encode_rejects_cosine_vector_that_underflows_to_zero_norm() {
        let (id, mut schema, cursor) = test_scope(2);
        schema.metric = Metric::Cosine;
        let underflow_records = vec![VersionedDocument {
            sequence: 1,
            document: Document {
                key: "doc-underflow".into(),
                vector: vec![1e-10_f32, 0.0_f32],
                text: None,
                metadata: BTreeMap::new(),
            },
        }];
        assert!(matches!(
            encode_columnar_rerank_page(
                &id,
                &schema,
                cursor,
                VectorStoragePrecision::F16,
                &underflow_records
            ),
            Err(FormatError::Invalid(_))
        ));
    }

    #[test]
    fn decode_columnar_keys_and_sequences_rejects_forged_unvalidated_header_without_panicking() {
        let (id, schema, cursor) = test_scope(4);
        let forged = ColumnarRerankHeader {
            index: id,
            schema,
            cursor,
            precision: VectorStoragePrecision::F32,
            row_count: 1,
            total_bytes: 128,
            key_offsets_offset: 64,
            key_offsets_len: 12, // inconsistent with 8-byte aggregate range below
            sorted_keys_offset: 76,
            sorted_keys_len: 0,
            sequences_offset: 64,
            sequences_len: 8,
            vectors_offset: 80,
            vectors_len: 16,
            metadata_offsets_offset: 96,
            metadata_offsets_len: 8,
            metadata_blob_offset: 104,
            metadata_blob_len: 24,
        };
        let bogus_slice = [0_u8; 8];
        assert!(matches!(
            decode_columnar_keys_and_sequences(&forged, &bogus_slice),
            Err(FormatError::Corrupt(_))
        ));
    }

    #[test]
    fn columnar_rerank_pages_with_meta_and_range_helpers_roundtrip_and_validate() {
        let (id, schema, cursor) = test_scope(16);
        let records = sample_records(20, 16);
        let pages = encode_columnar_rerank_pages_with_meta(
            &id,
            &schema,
            cursor,
            VectorStoragePrecision::F16,
            &records,
            2048,
        )
        .unwrap();
        assert!(pages.len() >= 2, "expected multi-page split");

        let mut expected_first_row = 0_u32;
        for (page_bytes, range, meta) in &pages {
            let header =
                ColumnarRerankHeader::parse_prefix_for_scope(page_bytes, &id, &schema, cursor)
                    .unwrap();
            assert_eq!(*meta, header.page_meta(expected_first_row));
            assert_eq!(range.plaintext_bytes(), page_bytes.len() as u64);
            meta.validate(schema.dimension, MAX_BATCH_BYTES as u64)
                .unwrap();

            // Serde round-trip and deny_unknown_fields check.
            let encoded_meta = serde_json::to_string(meta).unwrap();
            let decoded_meta: ColumnarRerankPageMeta = serde_json::from_str(&encoded_meta).unwrap();
            assert_eq!(decoded_meta, *meta);
            let mut obj: serde_json::Map<String, serde_json::Value> =
                serde_json::from_str(&encoded_meta).unwrap();
            obj.insert("unexpected".into(), json!(1));
            assert!(
                serde_json::from_value::<ColumnarRerankPageMeta>(serde_json::Value::Object(obj))
                    .is_err()
            );

            let meta_offsets_range = meta.metadata_offsets_range();
            assert_eq!(meta_offsets_range, header.metadata_offsets_range());
            let meta_offsets =
                &page_bytes[meta_offsets_range.start as usize..meta_offsets_range.end as usize];
            let ks_range = header.keys_and_sequences_range();
            let keys_and_seqs = decode_columnar_keys_and_sequences(
                &header,
                &page_bytes[ks_range.start as usize..ks_range.end as usize],
            )
            .unwrap();

            for (row_idx, (_key, expected_seq)) in keys_and_seqs.iter().enumerate() {
                let seq_range = meta.sequence_row_range(row_idx).unwrap();
                let seq_bytes = &page_bytes[seq_range.start as usize..seq_range.end as usize];
                let seq = u64::from_le_bytes(seq_bytes.try_into().unwrap());
                assert_eq!(seq, *expected_seq);

                let vec_range = meta.vector_row_range(row_idx, schema.dimension).unwrap();
                assert_eq!(vec_range, header.vector_row_range(row_idx).unwrap());

                let entry_range = meta.metadata_offset_entry_range(row_idx).unwrap();
                assert_eq!(
                    entry_range,
                    header.metadata_offset_entry_range(row_idx).unwrap()
                );
                let row_range = meta.metadata_row_range(row_idx, meta_offsets).unwrap();
                let row_range_from_entry = meta
                    .metadata_row_range_from_entry(
                        &page_bytes[entry_range.start as usize..entry_range.end as usize],
                    )
                    .unwrap();
                assert_eq!(row_range, row_range_from_entry);
                assert_eq!(
                    row_range,
                    header.metadata_row_range(row_idx, meta_offsets).unwrap()
                );
            }
            expected_first_row += meta.row_count;
        }
        assert_eq!(expected_first_row as usize, records.len());

        // Table-driven malformed ColumnarRerankPageMeta validation cases.
        let valid_meta = pages[0].2.clone();
        let mut zero_rows = valid_meta.clone();
        zero_rows.row_count = 0;
        let mut bad_seq_off = valid_meta.clone();
        bad_seq_off.sequences_offset = 4;
        let mut bad_vec_off = valid_meta.clone();
        bad_vec_off.vectors_offset += 4;
        let mut bad_meta_off = valid_meta.clone();
        bad_meta_off.metadata_offsets_offset += 4;
        let mut bad_blob_off = valid_meta.clone();
        bad_blob_off.metadata_blob_offset += 4;
        let mut huge_blob_len = valid_meta.clone();
        huge_blob_len.metadata_blob_len = u64::from(u32::MAX) + 1;
        huge_blob_len.total_plaintext_bytes =
            huge_blob_len.metadata_blob_offset + huge_blob_len.metadata_blob_len;
        let mut mismatch_total = valid_meta.clone();
        mismatch_total.total_plaintext_bytes += 1;

        let bad_cases: &[(&str, ColumnarRerankPageMeta, usize, u64)] = &[
            ("zero_dim", valid_meta.clone(), 0, MAX_BATCH_BYTES as u64),
            (
                "oversized_dim",
                valid_meta.clone(),
                MAX_DIMENSION + 1,
                MAX_BATCH_BYTES as u64,
            ),
            ("zero_rows", zero_rows, 16, MAX_BATCH_BYTES as u64),
            ("bad_seq_off", bad_seq_off, 16, MAX_BATCH_BYTES as u64),
            ("bad_vec_off", bad_vec_off, 16, MAX_BATCH_BYTES as u64),
            ("bad_meta_off", bad_meta_off, 16, MAX_BATCH_BYTES as u64),
            ("bad_blob_off", bad_blob_off, 16, MAX_BATCH_BYTES as u64),
            ("huge_blob_len", huge_blob_len, 16, u64::MAX),
            ("mismatch_total", mismatch_total, 16, MAX_BATCH_BYTES as u64),
            (
                "exceeds_max_block_bytes",
                valid_meta.clone(),
                16,
                valid_meta.total_plaintext_bytes - 1,
            ),
        ];
        for (name, candidate, dim, max_bytes) in bad_cases {
            assert!(
                matches!(
                    candidate.validate(*dim, *max_bytes),
                    Err(FormatError::Corrupt(_))
                ),
                "expected Corrupt for meta case={name}"
            );
        }
    }

    #[test]
    fn colocated_cluster_block_codec_roundtrip_and_malformed_table() {
        let postings = b"compact-postings-payload";
        let rerank = b"S3VR\x01rerank-page-payload";
        let exact_len = COLOCATED_HEADER_BYTES + postings.len() + rerank.len();
        let block = encode_colocated_cluster_block(postings, rerank, exact_len).unwrap();
        let (p_range, r_range) = decode_colocated_cluster_block(&block).unwrap();
        assert_eq!(&block[p_range], postings);
        assert_eq!(&block[r_range], rerank);

        // Encode boundary checks.
        assert!(matches!(
            encode_colocated_cluster_block(&[], rerank, 1024),
            Err(FormatError::Invalid(_))
        ));
        assert!(matches!(
            encode_colocated_cluster_block(postings, &[], 1024),
            Err(FormatError::Invalid(_))
        ));
        assert!(matches!(
            encode_colocated_cluster_block(postings, rerank, exact_len - 1),
            Err(FormatError::Capacity(_))
        ));

        let mut bad_magic = block.to_vec();
        bad_magic[4] = 0x02;

        let mut zero_postings = block.to_vec();
        zero_postings[5..9].copy_from_slice(&0_u32.to_le_bytes());

        let mut zero_rerank = block.to_vec();
        zero_rerank[9..13].copy_from_slice(&0_u32.to_le_bytes());

        let mut overflow_lens = block.to_vec();
        overflow_lens[5..9].copy_from_slice(&u32::MAX.to_le_bytes());
        overflow_lens[9..13].copy_from_slice(&u32::MAX.to_le_bytes());

        let mut trailing_bytes = block.to_vec();
        trailing_bytes.push(0xaa);

        let malformed: &[(&str, &[u8])] = &[
            ("empty", &[]),
            ("truncated_4", &block[..4]),
            ("truncated_5", &block[..5]),
            ("truncated_12", &block[..12]),
            ("bad_magic", &bad_magic),
            ("zero_postings_len", &zero_postings),
            ("zero_rerank_len", &zero_rerank),
            ("length_overflow", &overflow_lens),
            ("truncated_body", &block[..block.len() - 1]),
            ("trailing_bytes", &trailing_bytes),
        ];
        for (name, payload) in malformed {
            assert!(
                matches!(
                    decode_colocated_cluster_block(payload),
                    Err(FormatError::Corrupt(_))
                ),
                "expected Corrupt for S3CB case={name}"
            );
        }
    }

    fn next_splitmix(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn uniform_f64(state: &mut u64) -> f64 {
        let bits = next_splitmix(state) >> 11;
        (bits as f64 + 0.5) / ((1_u64 << 53) as f64)
    }

    fn standard_normal_f32(state: &mut u64) -> f32 {
        let u1 = uniform_f64(state).max(1e-12);
        let u2 = uniform_f64(state);
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        (r * theta.cos()) as f32
    }

    fn normalize_vec(v: &mut [f32]) {
        let norm = v
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            .sqrt();
        if norm > 0.0 {
            for x in v {
                *x = (f64::from(*x) / norm) as f32;
            }
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum EvalMetric {
        Cosine,
        Euclidean,
        DotProduct,
    }

    fn eval_metric_distance(metric: EvalMetric, a: &[f32], b: &[f32]) -> f64 {
        match metric {
            EvalMetric::Euclidean => a
                .iter()
                .zip(b)
                .map(|(&x, &y)| {
                    let d = f64::from(x) - f64::from(y);
                    d * d
                })
                .sum(),
            EvalMetric::DotProduct => -a
                .iter()
                .zip(b)
                .map(|(&x, &y)| f64::from(x) * f64::from(y))
                .sum::<f64>(),
            EvalMetric::Cosine => {
                let mut dot = 0.0_f64;
                let mut na = 0.0_f64;
                let mut nb = 0.0_f64;
                for (&x, &y) in a.iter().zip(b) {
                    let fx = f64::from(x);
                    let fy = f64::from(y);
                    dot += fx * fy;
                    na += fx * fx;
                    nb += fy * fy;
                }
                1.0 - dot / (na.sqrt() * nb.sqrt())
            }
        }
    }

    fn top_k_indices(
        metric: EvalMetric,
        query: &[f32],
        corpus: &[Vec<f32>],
        k: usize,
    ) -> Vec<usize> {
        let mut scored: Vec<(f64, usize)> = corpus
            .iter()
            .enumerate()
            .map(|(idx, vec)| (eval_metric_distance(metric, query, vec), idx))
            .collect();
        scored.sort_by(|(da, ia), (db, ib)| da.total_cmp(db).then_with(|| ia.cmp(ib)));
        scored.into_iter().take(k).map(|(_, idx)| idx).collect()
    }

    fn recall_at_k(truth: &[usize], approx: &[usize]) -> f64 {
        let hits = approx.iter().filter(|idx| truth.contains(idx)).count();
        hits as f64 / truth.len() as f64
    }

    #[test]
    fn f16_vs_f32_multi_distribution_recall_parity_and_out_of_range_auto_promotion() {
        let distributions = ["uniform_unit_sphere", "gaussian_mixture"];
        let dimensions = [128_usize, 768, 1536, 4096];
        let eval_metrics = [
            EvalMetric::Cosine,
            EvalMetric::Euclidean,
            EvalMetric::DotProduct,
        ];
        let num_docs = 48_usize;
        let num_queries = 12_usize;
        let k = 10_usize;
        let mut rng = 0x517c_c1b7_2722_0a95_u64;

        for &dist_name in &distributions {
            for &dim in &dimensions {
                let mut docs = Vec::with_capacity(num_docs);
                if dist_name == "uniform_unit_sphere" {
                    for _ in 0..num_docs {
                        let mut v: Vec<f32> =
                            (0..dim).map(|_| standard_normal_f32(&mut rng)).collect();
                        normalize_vec(&mut v);
                        docs.push(v);
                    }
                } else {
                    let num_centers = 6_usize;
                    let centers: Vec<Vec<f32>> = (0..num_centers)
                        .map(|_| {
                            (0..dim)
                                .map(|_| standard_normal_f32(&mut rng) * 0.5)
                                .collect()
                        })
                        .collect();
                    for i in 0..num_docs {
                        let center = &centers[i % num_centers];
                        let v: Vec<f32> = center
                            .iter()
                            .map(|&c| c + standard_normal_f32(&mut rng) * 0.15)
                            .collect();
                        docs.push(v);
                    }
                }

                let queries: Vec<Vec<f32>> = (0..num_queries)
                    .map(|q| {
                        let anchor = &docs[(q * 3) % num_docs];
                        let mut qv: Vec<f32> = anchor
                            .iter()
                            .map(|&x| x * 0.85 + standard_normal_f32(&mut rng) * 0.15)
                            .collect();
                        if dist_name == "uniform_unit_sphere" {
                            normalize_vec(&mut qv);
                        }
                        qv
                    })
                    .collect();

                let records: Vec<VersionedDocument> = docs
                    .iter()
                    .enumerate()
                    .map(|(i, vec)| VersionedDocument {
                        sequence: (i as u64) + 1,
                        document: Document {
                            key: format!("doc-{i:04}"),
                            vector: vec.clone(),
                            text: None,
                            metadata: BTreeMap::new(),
                        },
                    })
                    .collect();

                for &eval_metric in &eval_metrics {
                    let schema_metric = match eval_metric {
                        EvalMetric::Cosine => Metric::Cosine,
                        EvalMetric::Euclidean | EvalMetric::DotProduct => Metric::Euclidean,
                    };
                    let id = IndexId {
                        tenant: "tenant-parity".into(),
                        index: "idx-parity".into(),
                    };
                    let schema = IndexSchema {
                        version: FORMAT_VERSION,
                        dimension: dim,
                        metric: schema_metric,
                    };
                    let cursor = num_docs as u64;

                    let pages_f32 = encode_columnar_rerank_pages_with_meta(
                        &id,
                        &schema,
                        cursor,
                        VectorStoragePrecision::F32,
                        &records,
                        MAX_BATCH_BYTES,
                    )
                    .unwrap();
                    let pages_f16 = encode_columnar_rerank_pages_with_meta(
                        &id,
                        &schema,
                        cursor,
                        VectorStoragePrecision::F16,
                        &records,
                        MAX_BATCH_BYTES,
                    )
                    .unwrap();

                    let mut decoded_f32 = Vec::with_capacity(num_docs);
                    for (bytes, _, meta) in &pages_f32 {
                        assert_eq!(meta.precision, VectorStoragePrecision::F32);
                        for rec in decode_columnar_rerank_page(bytes, &id, &schema, cursor).unwrap()
                        {
                            decoded_f32.push(rec.document.vector);
                        }
                    }
                    let mut decoded_f16 = Vec::with_capacity(num_docs);
                    for (bytes, _, meta) in &pages_f16 {
                        assert_eq!(meta.precision, VectorStoragePrecision::F16);
                        for rec in decode_columnar_rerank_page(bytes, &id, &schema, cursor).unwrap()
                        {
                            decoded_f16.push(rec.document.vector);
                        }
                    }

                    let mut sum_recall_f32 = 0.0_f64;
                    let mut sum_recall_f16 = 0.0_f64;
                    for q in &queries {
                        let truth = top_k_indices(eval_metric, q, &docs, k);
                        let top_f32 = top_k_indices(eval_metric, q, &decoded_f32, k);
                        let top_f16 = top_k_indices(eval_metric, q, &decoded_f16, k);
                        sum_recall_f32 += recall_at_k(&truth, &top_f32);
                        sum_recall_f16 += recall_at_k(&truth, &top_f16);
                    }
                    let recall_f32 = sum_recall_f32 / num_queries as f64;
                    let recall_f16 = sum_recall_f16 / num_queries as f64;
                    assert!(
                        (recall_f16 - recall_f32).abs() <= 0.01,
                        "dist={dist_name} dim={dim} metric={eval_metric:?} recall_f32={recall_f32} recall_f16={recall_f16}"
                    );
                }
            }
        }

        // Out-of-range |v| = 70000.0 auto-promotes affected page to F32 while keeping normal pages F16.
        let (id, schema, cursor) = test_scope(8);
        let mut mixed_records = sample_records(12, 8);
        mixed_records[0].document.vector[0] = 70_000.0_f32;
        mixed_records[1].document.vector[1] = -70_000.0_f32;
        let single = encode_columnar_rerank_page_with_limit(
            &id,
            &schema,
            cursor,
            VectorStoragePrecision::F16,
            &mixed_records[..2],
            MAX_BATCH_BYTES,
        )
        .unwrap();
        let single_header = ColumnarRerankHeader::parse_prefix(&single).unwrap();
        assert_eq!(single_header.precision, VectorStoragePrecision::F32);
        let decoded_single = decode_columnar_rerank_page(&single, &id, &schema, cursor).unwrap();
        assert_eq!(decoded_single[0].document.vector[0], 70_000.0_f32);
        assert_eq!(decoded_single[1].document.vector[1], -70_000.0_f32);

        let multi = encode_columnar_rerank_pages_with_meta(
            &id,
            &schema,
            cursor,
            VectorStoragePrecision::F16,
            &mixed_records,
            1800,
        )
        .unwrap();
        assert!(multi.len() >= 2);
        assert_eq!(multi[0].2.precision, VectorStoragePrecision::F32);
        assert_eq!(multi[1].2.precision, VectorStoragePrecision::F16);
    }

    #[test]
    fn decode_columnar_vector_f16_exhaustive_u16_parity_and_rejection() {
        let mut finite_raw = Vec::with_capacity(63_488);
        let mut normal_raw = Vec::with_capacity(61_440);
        let mut non_finite_raw = Vec::with_capacity(2_048);

        for raw in 0_u16..=u16::MAX {
            let expected = f16_to_f32(raw);
            if expected.is_finite() {
                finite_raw.push(raw);
                if (raw & 0x7c00) != 0 {
                    normal_raw.push(raw);
                }
            } else {
                non_finite_raw.push(raw);
            }
        }
        assert_eq!(finite_raw.len(), 63_488);
        assert_eq!(normal_raw.len(), 61_440);
        assert_eq!(non_finite_raw.len(), 2_048);

        // 1. Verify all 61,440 normal F16 values in pure-normal 8-lane chunks (fast path).
        let mut out = Vec::new();
        for group in normal_raw.chunks_exact(8) {
            let mut bytes = [0_u8; 16];
            for (idx, &raw) in group.iter().enumerate() {
                bytes[idx * 2..idx * 2 + 2].copy_from_slice(&raw.to_le_bytes());
            }
            decode_columnar_vector_into(&bytes, 8, VectorStoragePrecision::F16, &mut out).unwrap();
            assert_eq!(out.len(), 8);
            for (idx, &raw) in group.iter().enumerate() {
                assert_eq!(
                    out[idx].to_bits(),
                    f16_to_f32(raw).to_bits(),
                    "fast-path bit mismatch raw={raw:#06x}"
                );
            }
            let alloc_decoded =
                decode_columnar_vector_slice(&bytes, 8, VectorStoragePrecision::F16).unwrap();
            assert_eq!(
                alloc_decoded
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }

        // 2. Verify every finite u16 (zeros, subnormals, normals) across chunk lanes 0..8 and tail.
        let mut chunk_bytes = [0_u8; 16];
        let mut tail_bytes = [0_u8; 18]; // dim = 9: 8-lane chunk + 1 tail lane
        for (idx, &raw) in finite_raw.iter().enumerate() {
            let expected_bits = f16_to_f32(raw).to_bits();
            let lane = idx % 8;

            for lane_i in 0..8 {
                let v = if lane_i == lane { raw } else { 0x3c00_u16 };
                chunk_bytes[lane_i * 2..lane_i * 2 + 2].copy_from_slice(&v.to_le_bytes());
            }
            out.extend_from_slice(&[999.0_f32; 3]);
            decode_columnar_vector_into(&chunk_bytes, 8, VectorStoragePrecision::F16, &mut out)
                .unwrap();
            assert_eq!(out.len(), 8);
            assert_eq!(
                out[lane].to_bits(),
                expected_bits,
                "chunk lane={lane} mismatch raw={raw:#06x}"
            );

            // Tail position (index 8 of dim = 9) preceded by a normal 8-lane chunk.
            for lane_i in 0..8 {
                tail_bytes[lane_i * 2..lane_i * 2 + 2].copy_from_slice(&0x3c00_u16.to_le_bytes());
            }
            tail_bytes[16..18].copy_from_slice(&raw.to_le_bytes());
            decode_columnar_vector_into(&tail_bytes, 9, VectorStoragePrecision::F16, &mut out)
                .unwrap();
            assert_eq!(out.len(), 9);
            assert_eq!(
                out[8].to_bits(),
                expected_bits,
                "tail mismatch raw={raw:#06x}"
            );
        }

        // 3. Explicit boundary IEEE-754 binary16 bit patterns across every lane 0..8 and tail.
        let boundary_cases: &[(&str, u16, u32)] = &[
            ("pos_zero", 0x0000, 0x0000_0000),
            ("neg_zero", 0x8000, 0x8000_0000),
            ("min_pos_subnormal", 0x0001, 2.0_f32.powi(-24).to_bits()),
            (
                "max_pos_subnormal",
                0x03ff,
                (1023.0_f32 * 2.0_f32.powi(-24)).to_bits(),
            ),
            ("min_neg_subnormal", 0x8001, (-2.0_f32.powi(-24)).to_bits()),
            (
                "max_neg_subnormal",
                0x83ff,
                (-1023.0_f32 * 2.0_f32.powi(-24)).to_bits(),
            ),
            ("min_pos_normal", 0x0400, 2.0_f32.powi(-14).to_bits()),
            ("max_pos_normal", 0x7bff, 65504.0_f32.to_bits()),
            ("min_neg_normal", 0x8400, (-2.0_f32.powi(-14)).to_bits()),
            ("max_neg_normal", 0xfbff, (-65504.0_f32).to_bits()),
        ];
        for &(name, raw, expected_bits) in boundary_cases {
            assert_eq!(f16_to_f32(raw).to_bits(), expected_bits, "case={name}");
            for pos in 0..9 {
                let mut bytes = [0_u8; 18];
                for lane_i in 0..9 {
                    let v = if lane_i == pos { raw } else { 0x3c00_u16 };
                    bytes[lane_i * 2..lane_i * 2 + 2].copy_from_slice(&v.to_le_bytes());
                }
                decode_columnar_vector_into(&bytes, 9, VectorStoragePrecision::F16, &mut out)
                    .unwrap();
                assert_eq!(out[pos].to_bits(), expected_bits, "case={name} pos={pos}");
                let slice_vec =
                    decode_columnar_vector_slice(&bytes, 9, VectorStoragePrecision::F16).unwrap();
                assert_eq!(
                    slice_vec[pos].to_bits(),
                    expected_bits,
                    "slice case={name} pos={pos}"
                );
            }
        }

        // 4. Reject every non-finite u16 (Inf, -Inf, quiet/signaling NaN) at every lane 0..8 and tail.
        for &bad_raw in &non_finite_raw {
            for pos in 0..9 {
                // Include a valid first chunk (dim = 17) when testing later chunk/tail to verify
                // partial decoded prefix is cleared on error.
                let mut bytes = [0_u8; 34];
                for lane_i in 0..17 {
                    let v = if lane_i == pos + 8 {
                        bad_raw
                    } else {
                        0x3c00_u16
                    };
                    bytes[lane_i * 2..lane_i * 2 + 2].copy_from_slice(&v.to_le_bytes());
                }
                out.clear();
                out.extend_from_slice(&[42.0_f32; 5]);
                let err =
                    decode_columnar_vector_into(&bytes, 17, VectorStoragePrecision::F16, &mut out)
                        .unwrap_err();
                assert!(
                    matches!(err, FormatError::Corrupt(ref msg) if msg == "checkpoint non-finite f16 coordinate in columnar vector slice"),
                    "unexpected error for bad_raw={bad_raw:#06x} pos={pos}: {err:?}"
                );
                assert!(
                    out.is_empty(),
                    "out must be cleared on F16 error bad_raw={bad_raw:#06x} pos={pos}"
                );
                assert!(matches!(
                    decode_columnar_vector_slice(&bytes, 17, VectorStoragePrecision::F16),
                    Err(FormatError::Corrupt(_))
                ));
            }
        }
    }

    #[test]
    fn decode_columnar_vector_table_driven_f32_and_f16_contracts() {
        let dims = [1_usize, 7, 8, 9, 13, 128, 768, 1536, 4096];
        let mut reused_out = vec![123.456_f32; 33];

        for &dim in &dims {
            // F32: normal + negative zero + positive zero + F32 subnormal.
            let f32_vals: Vec<f32> = (0..dim)
                .map(|i| match i % 11 {
                    0 => 0.0_f32,
                    1 => -0.0_f32,
                    2 => f32::from_bits(0x0000_0001), // min positive subnormal
                    3 => f32::from_bits(0x807f_ffff), // max negative subnormal
                    _ => ((i as f32) - (dim as f32) * 0.5) * 0.03125,
                })
                .collect();
            let mut f32_bytes = Vec::with_capacity(dim * 4);
            for &v in &f32_vals {
                f32_bytes.extend_from_slice(&v.to_le_bytes());
            }

            decode_columnar_vector_into(
                &f32_bytes,
                dim,
                VectorStoragePrecision::F32,
                &mut reused_out,
            )
            .unwrap();
            assert_eq!(reused_out.len(), dim, "f32 len dim={dim}");
            for (i, (&got, &want)) in reused_out.iter().zip(&f32_vals).enumerate() {
                assert_eq!(got.to_bits(), want.to_bits(), "f32 dim={dim} idx={i}");
            }
            let f32_alloc =
                decode_columnar_vector_slice(&f32_bytes, dim, VectorStoragePrecision::F32).unwrap();
            assert_eq!(
                f32_alloc.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                f32_vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );

            // F16: normal + zeros + F16 subnormals.
            let f16_raw: Vec<u16> = (0..dim)
                .map(|i| match i % 13 {
                    0 => 0x0000,
                    1 => 0x8000,
                    2 => 0x0001,
                    3 => 0x83ff,
                    4 => 0x0400,
                    5 => 0xfbff,
                    _ => {
                        let v = ((i % 200) as f32 - 100.0) * 0.0625;
                        f32_to_f16(v)
                    }
                })
                .collect();
            let mut f16_bytes = Vec::with_capacity(dim * 2);
            for &raw in &f16_raw {
                f16_bytes.extend_from_slice(&raw.to_le_bytes());
            }

            decode_columnar_vector_into(
                &f16_bytes,
                dim,
                VectorStoragePrecision::F16,
                &mut reused_out,
            )
            .unwrap();
            assert_eq!(reused_out.len(), dim, "f16 len dim={dim}");
            for (i, (&got, &raw)) in reused_out.iter().zip(&f16_raw).enumerate() {
                assert_eq!(
                    got.to_bits(),
                    f16_to_f32(raw).to_bits(),
                    "f16 dim={dim} idx={i}"
                );
            }
            let f16_alloc =
                decode_columnar_vector_slice(&f16_bytes, dim, VectorStoragePrecision::F16).unwrap();
            assert_eq!(
                f16_alloc.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                f16_raw
                    .iter()
                    .map(|&r| f16_to_f32(r).to_bits())
                    .collect::<Vec<_>>()
            );
        }

        // Pre-populated buffer shrinks cleanly when decoding smaller vector.
        let one_f32 = 3.25_f32.to_le_bytes();
        decode_columnar_vector_into(&one_f32, 1, VectorStoragePrecision::F32, &mut reused_out)
            .unwrap();
        assert_eq!(reused_out.len(), 1);
        assert_eq!(reused_out[0].to_bits(), 3.25_f32.to_bits());

        // Table-driven invalid dimension and slice length mismatch cases.
        let error_cases: &[(&str, &[u8], usize, VectorStoragePrecision)] = &[
            ("zero_dim_f32", &[], 0, VectorStoragePrecision::F32),
            ("zero_dim_f16", &[], 0, VectorStoragePrecision::F16),
            (
                "oversized_dim",
                &one_f32,
                MAX_DIMENSION + 1,
                VectorStoragePrecision::F32,
            ),
            (
                "usize_max_dim_overflow",
                &one_f32,
                usize::MAX,
                VectorStoragePrecision::F32,
            ),
            (
                "short_slice_f32",
                &one_f32[..3],
                1,
                VectorStoragePrecision::F32,
            ),
            ("long_slice_f32", &[0_u8; 8], 1, VectorStoragePrecision::F32),
            (
                "short_slice_f16",
                &[0_u8; 1],
                1,
                VectorStoragePrecision::F16,
            ),
            ("long_slice_f16", &[0_u8; 4], 1, VectorStoragePrecision::F16),
        ];
        for &(name, slice, dim, precision) in error_cases {
            reused_out.clear();
            reused_out.extend_from_slice(&[77.0_f32; 4]);
            assert!(
                matches!(
                    decode_columnar_vector_into(slice, dim, precision, &mut reused_out),
                    Err(FormatError::Corrupt(_))
                ),
                "expected Corrupt for into case={name}"
            );
            assert!(
                reused_out.is_empty(),
                "expected cleared out for case={name}"
            );
            assert!(
                matches!(
                    decode_columnar_vector_slice(slice, dim, precision),
                    Err(FormatError::Corrupt(_))
                ),
                "expected Corrupt for slice case={name}"
            );
        }

        // Non-finite F32 at every chunk lane 0..8 (after a valid 8-lane prefix) and tail positions.
        let non_finite_f32_bits: &[(&str, u32)] = &[
            ("pos_inf", f32::INFINITY.to_bits()),
            ("neg_inf", f32::NEG_INFINITY.to_bits()),
            ("quiet_nan", f32::NAN.to_bits()),
            ("signaling_nan", 0x7f80_0001),
            ("neg_payload_nan", 0xffff_ffff),
        ];
        for &(kind, bad_bits) in non_finite_f32_bits {
            // dim = 19: chunk0 (0..8 valid), chunk1 (8..16), tail (16..19)
            for pos in 8..19 {
                let mut bytes = [0_u8; 19 * 4];
                for i in 0..19 {
                    let bits = if i == pos {
                        bad_bits
                    } else {
                        (1.0_f32 + i as f32).to_bits()
                    };
                    bytes[i * 4..i * 4 + 4].copy_from_slice(&bits.to_le_bytes());
                }
                reused_out.clear();
                reused_out.extend_from_slice(&[5.0_f32; 3]);
                let err = decode_columnar_vector_into(
                    &bytes,
                    19,
                    VectorStoragePrecision::F32,
                    &mut reused_out,
                )
                .unwrap_err();
                assert!(
                    matches!(err, FormatError::Corrupt(ref msg) if msg == "checkpoint non-finite f32 coordinate in columnar vector slice"),
                    "unexpected error kind={kind} pos={pos}: {err:?}"
                );
                assert!(
                    reused_out.is_empty(),
                    "out not cleared kind={kind} pos={pos}"
                );
                assert!(matches!(
                    decode_columnar_vector_slice(&bytes, 19, VectorStoragePrecision::F32),
                    Err(FormatError::Corrupt(_))
                ));
            }
        }
    }

    fn baseline_scalar_decode_into(
        slice: &[u8],
        dimension: usize,
        precision: VectorStoragePrecision,
        out: &mut Vec<f32>,
    ) -> Result<()> {
        out.clear();
        if !(1..=MAX_DIMENSION).contains(&dimension) {
            return Err(corrupt("invalid columnar vector dimension"));
        }
        let expected = dimension
            .checked_mul(precision.bytes_per_element())
            .ok_or_else(|| corrupt("columnar vector slice size overflow"))?;
        if slice.len() != expected {
            return Err(corrupt("columnar vector slice length mismatch"));
        }
        out.reserve(dimension);
        match precision {
            VectorStoragePrecision::F32 => {
                for chunk in slice.chunks_exact(4) {
                    let value = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    if !value.is_finite() {
                        out.clear();
                        return Err(corrupt(
                            "non-finite f32 coordinate in columnar vector slice",
                        ));
                    }
                    out.push(value);
                }
            }
            VectorStoragePrecision::F16 => {
                for chunk in slice.chunks_exact(2) {
                    let raw = u16::from_le_bytes([chunk[0], chunk[1]]);
                    let value = f16_to_f32(raw);
                    if !value.is_finite() {
                        out.clear();
                        return Err(corrupt(
                            "non-finite f16 coordinate in columnar vector slice",
                        ));
                    }
                    out.push(value);
                }
            }
        }
        Ok(())
    }

    fn baseline_scalar_decode_slice(
        slice: &[u8],
        dimension: usize,
        precision: VectorStoragePrecision,
    ) -> Result<Vec<f32>> {
        let mut out = Vec::with_capacity(dimension);
        baseline_scalar_decode_into(slice, dimension, precision, &mut out)?;
        Ok(out)
    }

    #[test]
    #[ignore = "release microbenchmark comparing scalar vs chunked columnar vector decode"]
    fn columnar_vector_decode_microbench() {
        use std::{hint::black_box, time::Instant};

        let dims = [128_usize, 768, 1536, 4096];
        let patterns = [("all_normal", false), ("mixed_zero_subnormal", true)];

        println!(
            "{:<6} {:<20} {:>5} {:>10} {:>12} {:>12} {:>12} {:>12} {:>8} {:>8}",
            "prec",
            "pattern",
            "dim",
            "iters",
            "base_slice",
            "opt_slice",
            "base_into",
            "opt_into",
            "sp_slc",
            "sp_into"
        );

        for &precision in &[VectorStoragePrecision::F16, VectorStoragePrecision::F32] {
            for &(pattern_name, mixed) in &patterns {
                for &dim in &dims {
                    let mut raw_bytes = Vec::with_capacity(dim * precision.bytes_per_element());
                    for i in 0..dim {
                        let v = if mixed && i % 16 == 0 {
                            0.0_f32
                        } else if mixed && i % 16 == 5 {
                            if precision == VectorStoragePrecision::F16 {
                                f16_to_f32(0x0003)
                            } else {
                                f32::from_bits(0x0000_0003)
                            }
                        } else {
                            let val = (((i * 29 + 7) % 100) as f32 + 1.0) * 0.03125;
                            if i % 2 == 0 { val } else { -val }
                        };
                        match precision {
                            VectorStoragePrecision::F32 => {
                                raw_bytes.extend_from_slice(&v.to_le_bytes())
                            }
                            VectorStoragePrecision::F16 => {
                                raw_bytes.extend_from_slice(&f32_to_f16(v).to_le_bytes())
                            }
                        }
                    }

                    // Parity check before timing.
                    let mut buf_base = Vec::with_capacity(dim);
                    let mut buf_opt = Vec::with_capacity(dim);
                    baseline_scalar_decode_into(&raw_bytes, dim, precision, &mut buf_base).unwrap();
                    decode_columnar_vector_into(&raw_bytes, dim, precision, &mut buf_opt).unwrap();
                    assert_eq!(
                        buf_base.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        buf_opt.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                    );

                    let iters: usize = match dim {
                        128 => 500_000,
                        768 => 100_000,
                        1536 => 50_000,
                        _ => 20_000,
                    };

                    // Warmup.
                    for _ in 0..1000 {
                        baseline_scalar_decode_into(
                            black_box(&raw_bytes),
                            dim,
                            precision,
                            &mut buf_base,
                        )
                        .unwrap();
                        black_box(&buf_base);
                        decode_columnar_vector_into(
                            black_box(&raw_bytes),
                            dim,
                            precision,
                            &mut buf_opt,
                        )
                        .unwrap();
                        black_box(&buf_opt);
                    }

                    let t0 = Instant::now();
                    for _ in 0..iters {
                        let v = baseline_scalar_decode_slice(black_box(&raw_bytes), dim, precision)
                            .unwrap();
                        black_box(v);
                    }
                    let base_slice_ns = t0.elapsed().as_nanos() as f64 / iters as f64;

                    let t1 = Instant::now();
                    for _ in 0..iters {
                        let v = decode_columnar_vector_slice(black_box(&raw_bytes), dim, precision)
                            .unwrap();
                        black_box(v);
                    }
                    let opt_slice_ns = t1.elapsed().as_nanos() as f64 / iters as f64;

                    let t2 = Instant::now();
                    for _ in 0..iters {
                        baseline_scalar_decode_into(
                            black_box(&raw_bytes),
                            dim,
                            precision,
                            &mut buf_base,
                        )
                        .unwrap();
                        black_box(&buf_base);
                    }
                    let base_into_ns = t2.elapsed().as_nanos() as f64 / iters as f64;

                    let t3 = Instant::now();
                    for _ in 0..iters {
                        decode_columnar_vector_into(
                            black_box(&raw_bytes),
                            dim,
                            precision,
                            &mut buf_opt,
                        )
                        .unwrap();
                        black_box(&buf_opt);
                    }
                    let opt_into_ns = t3.elapsed().as_nanos() as f64 / iters as f64;

                    println!(
                        "{:<6} {:<20} {:>5} {:>10} {:>9.1} ns {:>9.1} ns {:>9.1} ns {:>9.1} ns {:>7.2}x {:>7.2}x",
                        format!("{precision:?}"),
                        pattern_name,
                        dim,
                        iters,
                        base_slice_ns,
                        opt_slice_ns,
                        base_into_ns,
                        opt_into_ns,
                        base_slice_ns / opt_slice_ns,
                        base_into_ns / opt_into_ns,
                    );
                }
            }
        }
    }
}
