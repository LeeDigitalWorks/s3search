#![forbid(unsafe_code)]
//! Canonical schema, vector, document and checkpoint-record validation.
//!
//! These are pure domain checks over [`s3v_proto`] types. Key and metadata
//! scalar rules are shared with [`s3v_filter`]; this crate owns no storage,
//! query, batch-preparation or caller-specific corruption mapping.

use s3v_filter::{MAX_METADATA_BYTES, is_finite_scalar, validate_key};
use s3v_proto::{Document, FORMAT_VERSION, IndexSchema, Metric, VersionedDocument};
use std::fmt;

pub mod checkpoint;
pub mod control;
pub mod layout;
pub mod queued_group;
pub mod sharding;
pub mod slot;

pub use checkpoint::columnar_rerank::{
    COLOCATED_BLOCK_MAGIC, COLUMNAR_RERANK_MAGIC, ColumnarRerankHeader, ColumnarRerankPageMeta,
    ColumnarRowMetadata, VectorStoragePrecision, decode_colocated_cluster_block,
    decode_columnar_keys_and_sequences, decode_columnar_metadata_slice,
    decode_columnar_rerank_page, decode_columnar_vector_into, decode_columnar_vector_slice,
    encode_colocated_cluster_block, encode_columnar_rerank_page,
    encode_columnar_rerank_page_with_limit, encode_columnar_rerank_pages_with_limit,
    encode_columnar_rerank_pages_with_meta, f16_to_f32, f32_to_f16,
};
pub use checkpoint::envelope_ranges::{
    ENVELOPE_RANGE_DESCRIPTOR_VERSION, EnvelopeRangeDescriptor, MAX_ENVELOPE_RANGE_HEADER_BYTES,
    decode_hex_sha256, decode_lower_hex_sha256, encode_hex_32,
};
pub use checkpoint::posting_filters::{
    DEFAULT_MAX_INDEXED_FIELDS, DEFAULT_POSTING_FILTER_TARGET_BYTES, FilterCardinality,
    FilterProof, MAX_POSTING_FILTER_BYTES, MAX_POSTING_FILTER_CLUSTERS,
    MAX_POSTING_FILTER_DICT_CARDINALITY, MAX_POSTING_FILTER_FIELDS_PER_CLUSTER,
    MAX_POSTING_FILTER_PAGES_PER_CLUSTER, POSTING_FILTER_MAGIC, POSTING_FILTER_NUMERIC_BLOCK_ROWS,
    PostingFilterClusterBinding, PostingFilterClusterInput, PostingFilterEncodeOptions,
    PostingFilterIndex, PostingFilterLayoutBinding, PostingFilterMask, PostingFilterRef,
    compute_posting_filter_layout_sha256, decode_posting_filter_index, encode_posting_filter_index,
};
pub use sharding::{
    DEFAULT_VIRTUAL_PARTITIONS, EXRABITQ_CODE_HEADER_BYTES, INLINE_SHARD_BITSET_BITS,
    MAX_LOGICAL_SHARDS, MAX_VIRTUAL_PARTITIONS, PartitionMove, RABITQ_1BIT_CODE_HEADER_BYTES,
    RebalancePlan, ScaleLayoutEstimate, ScaleLayoutSpec, ShardBitSet, ShardBitSetOnes,
    ShardRouting, TENANT_CATALOG_RESOURCE_LIMIT, VirtualPartitionMap, bucket_index_for_index,
    compact_vector_code_bytes, estimate_scale_layout, shard_for_key, shard_for_key_bytes,
    shard_for_key_with_routing, shard_idempotency_token,
};

pub const MAX_DIMENSION: usize = 4096;
pub const MAX_TEXT_BYTES: usize = 64 * 1024;
pub const MAX_METADATA_FIELDS: usize = 32;

/// Byte length of the standard compact JSON encoding, without retaining the body.
pub fn json_encoded_len<T: serde::Serialize + ?Sized>(value: &T) -> serde_json::Result<usize> {
    struct Length(usize);
    impl std::io::Write for Length {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0 = self
                .0
                .checked_add(bytes.len())
                .ok_or_else(|| std::io::Error::other("encoded JSON size overflow"))?;
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut length = Length(0);
    serde_json::to_writer(&mut length, value)?;
    Ok(length.0)
}

/// Canonical validation failure, retaining either the raw reason or JSON source.
#[derive(Debug)]
pub enum ValidationError {
    Invalid(String),
    Json(serde_json::Error),
}

impl fmt::Display for ValidationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) => formatter.write_str(message),
            Self::Json(error) => fmt::Display::fmt(error, formatter),
        }
    }
}

impl std::error::Error for ValidationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Invalid(_) => None,
            Self::Json(error) => Some(error),
        }
    }
}

impl From<serde_json::Error> for ValidationError {
    fn from(error: serde_json::Error) -> Self {
        Self::Json(error)
    }
}

/// Checkpoint encoding and syntactic decoding failures.
///
/// `Corrupt` retains the checkpoint codec's original error-string contract.
/// Semantic checks over a collection of decoded pages remain with the caller.
#[derive(Debug)]
pub enum FormatError {
    Invalid(String),
    Corrupt(String),
    Capacity(String),
    Json(serde_json::Error),
}

impl fmt::Display for FormatError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) | Self::Corrupt(message) | Self::Capacity(message) => {
                formatter.write_str(message)
            }
            Self::Json(error) => fmt::Display::fmt(error, formatter),
        }
    }
}

impl std::error::Error for FormatError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Json(error) => Some(error),
            Self::Invalid(_) | Self::Corrupt(_) | Self::Capacity(_) => None,
        }
    }
}

impl From<serde_json::Error> for FormatError {
    fn from(error: serde_json::Error) -> Self {
        Self::Json(error)
    }
}

impl From<ValidationError> for FormatError {
    fn from(error: ValidationError) -> Self {
        match error {
            ValidationError::Invalid(message) => Self::Invalid(message),
            ValidationError::Json(error) => Self::Json(error),
        }
    }
}

fn invalid(message: &str) -> ValidationError {
    ValidationError::Invalid(message.into())
}

fn validate_shared_key(key: &str) -> Result<(), ValidationError> {
    validate_key(key).map_err(|error| invalid(error.as_str()))
}

pub fn validate_schema(schema: &IndexSchema) -> Result<(), ValidationError> {
    if schema.version != FORMAT_VERSION {
        return Err(invalid("unsupported schema version"));
    }
    if !(1..=MAX_DIMENSION).contains(&schema.dimension) {
        return Err(invalid("dimension must be 1..=4096"));
    }
    Ok(())
}

pub fn validate_vector(schema: &IndexSchema, vector: &[f32]) -> Result<(), ValidationError> {
    validate_schema(schema)?;
    if vector.len() != schema.dimension {
        return Err(invalid("vector dimension mismatch"));
    }
    if vector.iter().any(|v| !v.is_finite()) {
        return Err(invalid("vector must be finite"));
    }
    if schema.metric == Metric::Cosine && vector.iter().all(|v| *v == 0.0) {
        return Err(invalid("cosine vector must have nonzero norm"));
    }
    Ok(())
}

pub fn validate_document(schema: &IndexSchema, document: &Document) -> Result<(), ValidationError> {
    validate_shared_key(&document.key)?;
    validate_vector(schema, &document.vector)?;
    if document
        .text
        .as_ref()
        .is_some_and(|s| s.len() > MAX_TEXT_BYTES)
    {
        return Err(invalid("text exceeds 64 KiB"));
    }
    if document.metadata.len() > MAX_METADATA_FIELDS {
        return Err(invalid("metadata exceeds 32 fields"));
    }
    for (field, value) in &document.metadata {
        validate_shared_key(field)?;
        if !is_finite_scalar(value) {
            return Err(invalid("metadata values must be finite JSON scalars"));
        }
        // Bound scalar strings before encoding; escaped JSON has a separate byte limit.
        if value.as_str().is_some_and(|v| v.len() > MAX_METADATA_BYTES) {
            return Err(invalid("metadata scalar too large"));
        }
    }
    if json_encoded_len(&document.metadata)? > MAX_METADATA_BYTES {
        return Err(invalid("metadata exceeds 16 KiB encoded"));
    }
    Ok(())
}

/// Check the checkpoint cursor before validating the document, in that order.
pub fn validate_record(
    schema: &IndexSchema,
    cursor: u64,
    record: &VersionedDocument,
) -> Result<(), ValidationError> {
    if record.sequence == 0 || record.sequence > cursor {
        return Err(invalid(
            "canonical record sequence exceeds checkpoint cursor",
        ));
    }
    validate_document(schema, &record.document)
}

/// Lowercase hexadecimal encoding for digest byte slices.
pub fn encode_hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::encode_hex_lower;
    use sha2::{Digest, Sha256};

    #[test]
    fn encode_hex_lower_matches_rfc_and_sha256_vector() {
        assert_eq!(encode_hex_lower(&[]), "");
        assert_eq!(
            encode_hex_lower(&[0x00, 0x0f, 0x10, 0xab, 0xff]),
            "000f10abff"
        );
        assert_eq!(
            encode_hex_lower(&Sha256::digest(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
