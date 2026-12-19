//! Durable canonical JSON and packed-vector checkpoint page codecs.
//!
//! These routines encode and syntactically decode individual pages. Ordering,
//! sequence uniqueness, range-content agreement and other aggregate checkpoint
//! checks stay with the checkpoint reader.

use s3v_filter::Filter;
use s3v_proto::{IndexId, MAX_BATCH_BYTES, VersionedDocument};
use serde::{Deserialize, Serialize};

use crate::FormatError;

mod canonical_pages;
pub mod columnar_rerank;
pub mod envelope_ranges;
mod packed_vectors;
pub mod posting_filters;

pub use canonical_pages::{
    CanonicalPageStats, decode_canonical_page, encode_canonical_pages, inspect_canonical_page,
};
pub use columnar_rerank::{
    COLOCATED_BLOCK_MAGIC, COLUMNAR_RERANK_MAGIC, ColumnarRerankHeader, ColumnarRerankPageMeta,
    ColumnarRowMetadata, VectorStoragePrecision, decode_colocated_cluster_block,
    decode_columnar_keys_and_sequences, decode_columnar_metadata_slice,
    decode_columnar_rerank_page, decode_columnar_vector_into, decode_columnar_vector_slice,
    encode_colocated_cluster_block, encode_columnar_rerank_page,
    encode_columnar_rerank_page_with_limit, encode_columnar_rerank_pages_with_limit,
    encode_columnar_rerank_pages_with_meta, f16_to_f32, f32_to_f16,
};
pub use envelope_ranges::{
    ENVELOPE_RANGE_DESCRIPTOR_VERSION, EnvelopeRangeDescriptor, MAX_ENVELOPE_RANGE_HEADER_BYTES,
    decode_hex_sha256, decode_lower_hex_sha256, encode_hex_32,
};
pub use packed_vectors::{
    PackedRecordsStats, decode_packed_records, decode_packed_selected_keys,
    decode_packed_selected_keys_with_admit, encode_packed_pages, encode_packed_pages_with_limit,
    encode_packed_pages_with_limit_and_emit, encode_packed_record_frame, inspect_packed_records,
    packed_page_prefix, packed_page_prefix_bytes, packed_record_frame_bytes,
};
pub use posting_filters::{
    DEFAULT_MAX_INDEXED_FIELDS, DEFAULT_POSTING_FILTER_TARGET_BYTES, FilterCardinality,
    FilterProof, MAX_POSTING_FILTER_BYTES, MAX_POSTING_FILTER_CLUSTERS,
    MAX_POSTING_FILTER_DICT_CARDINALITY, MAX_POSTING_FILTER_FIELDS_PER_CLUSTER,
    MAX_POSTING_FILTER_PAGES_PER_CLUSTER, POSTING_FILTER_MAGIC, POSTING_FILTER_NUMERIC_BLOCK_ROWS,
    PostingFilterClusterBinding, PostingFilterClusterInput, PostingFilterEncodeOptions,
    PostingFilterIndex, PostingFilterLayoutBinding, PostingFilterMask, PostingFilterRef,
    compute_posting_filter_layout_sha256, decode_posting_filter_index, encode_posting_filter_index,
};

pub const MAX_CANONICAL_BYTES: u64 = 16 * 1024 * 1024;
pub const MAX_RECORD_PAGES: usize = 32;

pub(crate) type Result<T> = std::result::Result<T, FormatError>;

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecordPageRange {
    first: String,
    last: String,
    plaintext_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    filter_bits: Option<PageFilter>,
}

impl RecordPageRange {
    /// Construct a range without a filter summary, as used by canonical pages
    /// and retained-page boundaries.
    pub fn new(first: String, last: String, plaintext_bytes: u64) -> Self {
        Self {
            first,
            last,
            plaintext_bytes,
            filter_bits: None,
        }
    }

    fn with_filter(
        first: String,
        last: String,
        plaintext_bytes: u64,
        filter_bits: PageFilter,
    ) -> Self {
        Self {
            first,
            last,
            plaintext_bytes,
            filter_bits: Some(filter_bits),
        }
    }

    pub fn first(&self) -> &str {
        &self.first
    }

    pub fn last(&self) -> &str {
        &self.last
    }

    pub fn plaintext_bytes(&self) -> u64 {
        self.plaintext_bytes
    }

    /// Account for an encoded payload selected by the checkpoint writer.
    pub fn set_plaintext_bytes(&mut self, plaintext_bytes: u64) {
        self.plaintext_bytes = plaintext_bytes;
    }

    /// An absent summary is unknown and therefore conservatively may match.
    pub fn may_match(&self, filter: &Filter) -> bool {
        self.filter_bits
            .as_ref()
            .is_none_or(|bits| bits.may_match(filter))
    }

    pub fn filter_bits(&self) -> Option<&PageFilter> {
        self.filter_bits.as_ref()
    }

    pub fn filter_summary(&self) -> Option<[u64; 4]> {
        self.filter_bits.as_ref().map(PageFilter::summary_words)
    }

    pub fn set_filter_bits(&mut self, filter_bits: Option<PageFilter>) {
        self.filter_bits = filter_bits;
    }

    pub fn key_buffer_bytes(&self) -> usize {
        self.first.capacity().saturating_add(self.last.capacity())
    }
}

/// A fixed-size Bloom filter over the page's metadata equality terms.
/// The bit array remains private so callers cannot forge a summary.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PageFilter([u64; 4]);

impl PageFilter {
    pub fn summary_words(&self) -> [u64; 4] {
        self.0
    }

    pub fn from_records<'a>(records: impl IntoIterator<Item = &'a VersionedDocument>) -> Self {
        let mut summary = Self::default();
        for record in records {
            summary.insert(record);
        }
        summary
    }

    pub fn union_assign(&mut self, other: &Self) {
        for (dst, src) in self.0.iter_mut().zip(other.0) {
            *dst |= src;
        }
    }

    fn positions(term: u64) -> [usize; 3] {
        [term as u8, (term >> 8) as u8, (term >> 16) as u8].map(usize::from)
    }

    pub fn insert_term(&mut self, term: u64) {
        for bit in Self::positions(term) {
            self.0[bit / 64] |= 1 << (bit % 64);
        }
    }

    fn insert(&mut self, record: &VersionedDocument) {
        for (field, value) in &record.document.metadata {
            self.insert_term(term(field, value));
        }
    }

    pub fn may_match(&self, filter: &Filter) -> bool {
        use Filter::*;
        let contains = |field: &str, value: &serde_json::Value| {
            Self::positions(term(field, value))
                .into_iter()
                .all(|bit| self.0[bit / 64] & (1 << (bit % 64)) != 0)
        };
        match filter {
            Eq { field, value } => contains(field, value),
            NumericEq { field, value } => {
                contains(field, &serde_json::Value::Number(value.clone()))
            }
            In { field, values } => values.iter().any(|value| contains(field, value)),
            Ne { .. }
            | NumericNe { .. }
            | Gt { .. }
            | Gte { .. }
            | Lt { .. }
            | Lte { .. }
            | Nin { .. }
            | Exists { .. } => true,
            And { filters } => filters.iter().all(|filter| self.may_match(filter)),
            Or { filters } => filters.iter().any(|filter| self.may_match(filter)),
        }
    }
}

/// Precompiled query filter over [`PageFilter`] Bloom summaries.
///
/// Precomputes SHA-256 term bitmasks once per query and folds nested
/// boolean identities so per-page pruning uses only bitwise checks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompiledPageFilter {
    AlwaysTrue,
    Never,
    Mask([u64; 4]),
    And(Vec<CompiledPageFilter>),
    Or(Vec<CompiledPageFilter>),
}

impl CompiledPageFilter {
    fn term_mask(field: &str, value: &serde_json::Value) -> [u64; 4] {
        let mut mask = [0u64; 4];
        for bit in PageFilter::positions(term(field, value)) {
            mask[bit / 64] |= 1u64 << (bit % 64);
        }
        mask
    }

    pub fn compile(filter: &Filter) -> Self {
        match filter {
            Filter::Eq { field, value } => Self::Mask(Self::term_mask(field, value)),
            Filter::NumericEq { field, value } => Self::Mask(Self::term_mask(
                field,
                &serde_json::Value::Number(value.clone()),
            )),
            Filter::In { field, values } => {
                let mut masks: Vec<[u64; 4]> = Vec::new();
                for value in values {
                    let mask = Self::term_mask(field, value);
                    if !masks.contains(&mask) {
                        masks.push(mask);
                    }
                }
                match masks.len() {
                    0 => Self::Never,
                    1 => Self::Mask(masks[0]),
                    _ => Self::Or(masks.into_iter().map(Self::Mask).collect()),
                }
            }
            Filter::Ne { .. }
            | Filter::NumericNe { .. }
            | Filter::Gt { .. }
            | Filter::Gte { .. }
            | Filter::Lt { .. }
            | Filter::Lte { .. }
            | Filter::Nin { .. }
            | Filter::Exists { .. } => Self::AlwaysTrue,
            Filter::And { filters } => Self::compile_and(filters),
            Filter::Or { filters } => Self::compile_or(filters),
        }
    }

    fn compile_and(filters: &[Filter]) -> Self {
        let mut combined_mask = [0u64; 4];
        let mut has_mask = false;
        let mut rest = Vec::new();
        for filter in filters {
            match Self::compile(filter) {
                Self::Never => return Self::Never,
                Self::AlwaysTrue => {}
                Self::Mask(mask) => {
                    has_mask = true;
                    for (dst, src) in combined_mask.iter_mut().zip(mask) {
                        *dst |= src;
                    }
                }
                Self::And(children) => {
                    for child in children {
                        match child {
                            Self::Never => return Self::Never,
                            Self::AlwaysTrue => {}
                            Self::Mask(mask) => {
                                has_mask = true;
                                for (dst, src) in combined_mask.iter_mut().zip(mask) {
                                    *dst |= src;
                                }
                            }
                            other => rest.push(other),
                        }
                    }
                }
                other @ Self::Or(_) => rest.push(other),
            }
        }
        if rest.is_empty() {
            if has_mask {
                Self::Mask(combined_mask)
            } else {
                Self::AlwaysTrue
            }
        } else if !has_mask && rest.len() == 1 {
            rest.pop().expect("single child")
        } else {
            let mut out = Vec::with_capacity(rest.len() + usize::from(has_mask));
            if has_mask {
                out.push(Self::Mask(combined_mask));
            }
            out.extend(rest);
            Self::And(out)
        }
    }

    fn compile_or(filters: &[Filter]) -> Self {
        let mut rest = Vec::new();
        for filter in filters {
            match Self::compile(filter) {
                Self::AlwaysTrue => return Self::AlwaysTrue,
                Self::Never => {}
                Self::Or(children) => {
                    for child in children {
                        match child {
                            Self::AlwaysTrue => return Self::AlwaysTrue,
                            Self::Never => {}
                            other => rest.push(other),
                        }
                    }
                }
                other => rest.push(other),
            }
        }
        match rest.len() {
            0 => Self::Never,
            1 => rest.pop().expect("single child"),
            _ => Self::Or(rest),
        }
    }

    pub fn is_always_true(&self) -> bool {
        matches!(self, Self::AlwaysTrue)
    }

    pub fn is_never(&self) -> bool {
        matches!(self, Self::Never)
    }

    pub fn may_match(&self, bits: &PageFilter) -> bool {
        match self {
            Self::AlwaysTrue => true,
            Self::Never => false,
            Self::Mask(mask) => {
                (bits.0[0] & mask[0] == mask[0])
                    && (bits.0[1] & mask[1] == mask[1])
                    && (bits.0[2] & mask[2] == mask[2])
                    && (bits.0[3] & mask[3] == mask[3])
            }
            Self::And(filters) => filters.iter().all(|filter| filter.may_match(bits)),
            Self::Or(filters) => filters.iter().any(|filter| filter.may_match(bits)),
        }
    }
}

/// Deterministic metadata term hash shared by page and cluster summaries.
/// Coarse numeric collisions are deliberate; the document predicate resolves them.
pub fn term(field: &str, value: &serde_json::Value) -> u64 {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    hash.update((field.len() as u64).to_le_bytes());
    hash.update(field.as_bytes());
    if let Some(number) = value.as_f64() {
        // A coarse numeric key deliberately collides when conversion rounds
        // distinct integers. The document predicate resolves these matches.
        let normalized = if number == 0.0 { 0.0 } else { number };
        hash.update(b"number");
        hash.update(normalized.to_le_bytes());
    } else {
        hash.update(value.to_string().as_bytes());
    }
    u64::from_le_bytes(hash.finalize()[..8].try_into().expect("hash prefix"))
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecordPage {
    format_version: u32,
    index: IndexId,
    schema_version: u32,
    indexed_through: u64,
    records: Vec<VersionedDocument>,
}

impl RecordPage {
    pub fn records(&self) -> &[VersionedDocument] {
        &self.records
    }

    pub fn into_records(self) -> Vec<VersionedDocument> {
        self.records
    }
}

fn corrupt(message: &str) -> FormatError {
    FormatError::Corrupt(format!("checkpoint {message}"))
}

fn decode<'de, T: Deserialize<'de>>(payload: &'de [u8]) -> Result<T> {
    if payload.len() > MAX_BATCH_BYTES {
        return Err(corrupt("payload exceeds 1 MiB"));
    }
    serde_json::from_slice(payload).map_err(|_| corrupt("invalid JSON encoding"))
}

#[cfg(test)]
mod tests {
    use super::{CompiledPageFilter, PageFilter, RecordPageRange, term};
    use crate::{FormatError, ValidationError};
    use s3v_filter::Filter;
    use s3v_proto::{Document, VersionedDocument};
    use serde_json::json;
    use std::{collections::BTreeMap, error::Error as _};

    #[test]
    fn ranges_preserve_serde_layout_absent_summary_and_unknown_field_rejection() {
        let range = RecordPageRange::new("first".into(), "last".into(), 17);
        assert_eq!(
            serde_json::to_string(&range).unwrap(),
            r#"{"first":"first","last":"last","plaintext_bytes":17}"#
        );
        let decoded: RecordPageRange =
            serde_json::from_str(r#"{"first":"first","last":"last","plaintext_bytes":17}"#)
                .unwrap();
        assert!(decoded == range);
        assert!(decoded.filter_bits().is_none());
        assert!(
            serde_json::from_str::<RecordPageRange>(
                r#"{"first":"first","last":"last","plaintext_bytes":17,"unexpected":null}"#
            )
            .is_err()
        );
        assert!(decoded.may_match(&Filter::Eq {
            field: "absent".into(),
            value: json!(1),
        }));
    }

    #[test]
    fn page_summaries_preserve_numeric_matches_and_conservative_composition() {
        let record = VersionedDocument {
            sequence: 1,
            document: Document {
                key: "key".into(),
                vector: vec![1.0],
                text: None,
                metadata: BTreeMap::from([("n".into(), json!(42))]),
            },
        };
        let summary = PageFilter::from_records([&record]);
        let numeric = Filter::NumericEq {
            field: "n".into(),
            value: serde_json::Number::from_f64(42.0).unwrap(),
        };
        let absent = Filter::Eq {
            field: "n".into(),
            value: json!("absent"),
        };
        assert!(summary.may_match(&numeric));
        assert!(summary.may_match(&Filter::Or {
            filters: vec![absent.clone(), numeric.clone()],
        }));
        assert!(!summary.may_match(&Filter::And {
            filters: vec![absent.clone(), numeric],
        }));
        assert!(!PageFilter::default().may_match(&absent));
        assert!(summary.may_match(&Filter::And { filters: vec![] }));
        assert!(!summary.may_match(&Filter::Or { filters: vec![] }));
        assert_eq!(term("n", &json!(-0.0)), term("n", &json!(0)));
        assert_eq!(
            term("n", &json!(9_007_199_254_740_992_u64)),
            term("n", &json!(9_007_199_254_740_992.0))
        );
        assert_eq!(term("n", &json!(42)), 0x2bdbd10b5644001d);
    }

    #[test]
    fn page_summaries_never_reject_an_exact_record_match() {
        let terms = [
            ("flag", json!(true)),
            ("text", json!("text")),
            ("nil", json!(null)),
            ("integral", json!(1)),
            ("decimal", json!(1.0)),
            ("n", json!(-4)),
            ("large", json!(9_007_199_254_740_992_u64)),
            ("rounded", json!(9_007_199_254_740_993_u64)),
        ];
        let mut leaves: Vec<_> = terms
            .iter()
            .map(|&(field, ref value)| Filter::Eq {
                field: field.into(),
                value: value.clone(),
            })
            .collect();
        leaves.push(Filter::Eq {
            field: "absent".into(),
            value: json!(null),
        });
        leaves.extend(terms.iter().filter_map(|&(field, ref value)| {
            value.as_number().map(|number| Filter::NumericEq {
                field: field.into(),
                value: number.clone(),
            })
        }));
        let mut filters = leaves.clone();
        for left in &leaves {
            for right in &leaves {
                filters.push(Filter::And {
                    filters: vec![left.clone(), right.clone()],
                });
                filters.push(Filter::Or {
                    filters: vec![left.clone(), right.clone()],
                });
            }
        }
        filters.extend([
            Filter::And {
                filters: Vec::new(),
            },
            Filter::Or {
                filters: Vec::new(),
            },
        ]);
        let mut exact_matches = 0;
        for mask in 0_u32..1 << terms.len() {
            let records: Vec<_> = terms
                .iter()
                .enumerate()
                .filter(|(ordinal, _)| mask & (1 << ordinal) != 0)
                .map(|(ordinal, &(field, ref value))| VersionedDocument {
                    sequence: ordinal as u64 + 1,
                    document: Document {
                        key: format!("row-{ordinal}"),
                        vector: vec![ordinal as f32],
                        text: None,
                        metadata: BTreeMap::from([(field.into(), value.clone())]),
                    },
                })
                .collect();
            let summary = PageFilter::from_records(&records);
            for filter in &filters {
                if records
                    .iter()
                    .any(|record| s3v_filter::matches(filter, &record.document.metadata))
                {
                    exact_matches += 1;
                    assert!(
                        summary.may_match(filter),
                        "page summary rejected a true match for mask {mask}: {filter:?}"
                    );
                }
            }
        }
        assert!(exact_matches > terms.len());
        assert!(
            RecordPageRange::new("first".into(), "last".into(), 17).may_match(&Filter::Eq {
                field: "unknown".into(),
                value: json!(null),
            })
        );
    }

    #[test]
    fn format_errors_preserve_categories_json_source_and_checkpoint_corruption() {
        let original = serde_json::from_str::<serde_json::Value>("{").unwrap_err();
        let error = FormatError::from(ValidationError::Json(original));
        assert!(error.source().is_some());
        assert!(matches!(error, FormatError::Json(_)));
        let invalid = FormatError::from(ValidationError::Invalid("bad record".into()));
        assert_eq!(invalid.to_string(), "bad record");
        assert!(invalid.source().is_none());
        let error = super::decode::<serde_json::Value>(b"{").unwrap_err();
        assert!(error.source().is_none());
        assert!(matches!(
            error,
            FormatError::Corrupt(message) if message == "checkpoint invalid JSON encoding"
        ));
    }

    #[test]
    fn page_summaries_prune_in_sets_and_preserve_range_negation_exists() {
        let record = VersionedDocument {
            sequence: 1,
            document: Document {
                key: "key".into(),
                vector: vec![1.0],
                text: None,
                metadata: BTreeMap::from([("tier".into(), json!("gold")), ("n".into(), json!(42))]),
            },
        };
        let summary = PageFilter::from_records([&record]);
        assert!(summary.may_match(&Filter::In {
            field: "tier".into(),
            values: vec![json!("bronze"), json!("gold")],
        }));
        assert!(summary.may_match(&Filter::In {
            field: "n".into(),
            values: vec![json!(42.0)],
        }));
        assert!(!PageFilter::default().may_match(&Filter::In {
            field: "tier".into(),
            values: vec![json!("gold")],
        }));
        for conservative in [
            Filter::Ne {
                field: "tier".into(),
                value: json!("gold"),
            },
            Filter::NumericNe {
                field: "n".into(),
                value: serde_json::Number::from(42),
            },
            Filter::Gt {
                field: "missing".into(),
                value: serde_json::Number::from(1),
            },
            Filter::Gte {
                field: "missing".into(),
                value: serde_json::Number::from(1),
            },
            Filter::Lt {
                field: "missing".into(),
                value: serde_json::Number::from(1),
            },
            Filter::Lte {
                field: "missing".into(),
                value: serde_json::Number::from(1),
            },
            Filter::Nin {
                field: "tier".into(),
                values: vec![json!("gold")],
            },
            Filter::Exists {
                field: "missing".into(),
                exists: true,
            },
        ] {
            assert!(
                summary.may_match(&conservative),
                "page summary must remain conservative for {conservative:?}"
            );
        }
    }

    #[test]
    fn compiled_page_filter_matches_page_filter_across_all_variants_and_identities() {
        let records = [
            VersionedDocument {
                sequence: 1,
                document: Document {
                    key: "k1".into(),
                    vector: vec![1.0],
                    text: None,
                    metadata: BTreeMap::from([
                        ("tier".into(), json!("gold")),
                        ("zero".into(), json!(0)),
                        ("large".into(), json!(9_007_199_254_740_992_u64)),
                        ("rounded".into(), json!(9_007_199_254_740_993_u64)),
                        ("flag".into(), json!(true)),
                    ]),
                },
            },
            VersionedDocument {
                sequence: 2,
                document: Document {
                    key: "k2".into(),
                    vector: vec![2.0],
                    text: None,
                    metadata: BTreeMap::from([
                        ("tier".into(), json!("silver")),
                        ("neg".into(), json!(-12.5)),
                        ("nil".into(), json!(null)),
                    ]),
                },
            },
        ];

        let summaries = [
            PageFilter::default(),
            PageFilter::from_records([&records[0]]),
            PageFilter::from_records([&records[1]]),
            PageFilter::from_records(records.iter()),
        ];

        let eq_gold = Filter::Eq {
            field: "tier".into(),
            value: json!("gold"),
        };
        let eq_absent = Filter::Eq {
            field: "tier".into(),
            value: json!("platinum"),
        };
        let eq_neg_zero = Filter::Eq {
            field: "zero".into(),
            value: json!(-0.0),
        };
        let num_zero = Filter::NumericEq {
            field: "zero".into(),
            value: serde_json::Number::from_f64(0.0).unwrap(),
        };
        let eq_large = Filter::Eq {
            field: "large".into(),
            value: json!(9_007_199_254_740_992_u64),
        };
        let eq_rounded = Filter::NumericEq {
            field: "rounded".into(),
            value: serde_json::Number::from_f64(9_007_199_254_740_992.0).unwrap(),
        };
        let empty_in = Filter::In {
            field: "tier".into(),
            values: Vec::new(),
        };
        let in_set = Filter::In {
            field: "tier".into(),
            values: vec![json!("bronze"), json!("gold")],
        };
        let in_zero = Filter::In {
            field: "zero".into(),
            values: vec![json!(-0.0), json!(0)],
        };
        let empty_and = Filter::And {
            filters: Vec::new(),
        };
        let empty_or = Filter::Or {
            filters: Vec::new(),
        };
        let conservative_leaves = [
            Filter::Ne {
                field: "tier".into(),
                value: json!("gold"),
            },
            Filter::NumericNe {
                field: "zero".into(),
                value: serde_json::Number::from(0),
            },
            Filter::Gt {
                field: "zero".into(),
                value: serde_json::Number::from(1),
            },
            Filter::Gte {
                field: "zero".into(),
                value: serde_json::Number::from(1),
            },
            Filter::Lt {
                field: "zero".into(),
                value: serde_json::Number::from(1),
            },
            Filter::Lte {
                field: "zero".into(),
                value: serde_json::Number::from(1),
            },
            Filter::Nin {
                field: "tier".into(),
                values: vec![json!("gold")],
            },
            Filter::Exists {
                field: "missing".into(),
                exists: false,
            },
        ];

        assert!(CompiledPageFilter::compile(&empty_and).is_always_true());
        assert!(CompiledPageFilter::compile(&empty_or).is_never());
        assert!(CompiledPageFilter::compile(&empty_in).is_never());
        for leaf in &conservative_leaves {
            assert!(CompiledPageFilter::compile(leaf).is_always_true());
        }

        // Algebraic identity simplifications.
        let always_and = Filter::And {
            filters: vec![eq_gold.clone(), conservative_leaves[0].clone()],
        };
        assert_eq!(
            CompiledPageFilter::compile(&always_and),
            CompiledPageFilter::compile(&eq_gold)
        );
        let never_and = Filter::And {
            filters: vec![eq_gold.clone(), empty_in.clone()],
        };
        assert!(CompiledPageFilter::compile(&never_and).is_never());
        let always_or = Filter::Or {
            filters: vec![eq_gold.clone(), conservative_leaves[2].clone()],
        };
        assert!(CompiledPageFilter::compile(&always_or).is_always_true());
        let never_or = Filter::Or {
            filters: vec![eq_gold.clone(), empty_or.clone()],
        };
        assert_eq!(
            CompiledPageFilter::compile(&never_or),
            CompiledPageFilter::compile(&eq_gold)
        );
        // Equivalent signed-zero values deduplicate to a single Mask.
        assert_eq!(
            CompiledPageFilter::compile(&in_zero),
            CompiledPageFilter::compile(&eq_neg_zero)
        );

        let mut all_filters = vec![
            eq_gold.clone(),
            eq_absent.clone(),
            eq_neg_zero.clone(),
            num_zero.clone(),
            eq_large.clone(),
            eq_rounded.clone(),
            empty_in.clone(),
            in_set.clone(),
            in_zero.clone(),
            empty_and,
            empty_or,
            always_and,
            never_and,
            always_or,
            never_or,
        ];
        all_filters.extend(conservative_leaves.iter().cloned());

        let base = vec![
            eq_gold.clone(),
            eq_absent.clone(),
            num_zero,
            empty_in,
            in_set,
            conservative_leaves[0].clone(),
            conservative_leaves[7].clone(),
        ];
        for a in &base {
            for b in &base {
                all_filters.push(Filter::And {
                    filters: vec![a.clone(), b.clone()],
                });
                all_filters.push(Filter::Or {
                    filters: vec![a.clone(), b.clone()],
                });
                all_filters.push(Filter::And {
                    filters: vec![
                        a.clone(),
                        Filter::Or {
                            filters: vec![b.clone(), eq_large.clone()],
                        },
                    ],
                });
                all_filters.push(Filter::Or {
                    filters: vec![
                        a.clone(),
                        Filter::And {
                            filters: vec![b.clone(), eq_rounded.clone()],
                        },
                    ],
                });
            }
        }

        for filter in &all_filters {
            let compiled = CompiledPageFilter::compile(filter);
            for summary in &summaries {
                assert_eq!(
                    compiled.may_match(summary),
                    summary.may_match(filter),
                    "compiled mismatch for {filter:?}"
                );
            }
        }
    }

    #[test]
    fn page_filter_union_assign_preserves_zero_false_negatives_across_pages() {
        let p0 = [VersionedDocument {
            sequence: 1,
            document: Document {
                key: "a".into(),
                vector: vec![1.0],
                text: None,
                metadata: BTreeMap::from([("region".into(), json!("us")), ("n".into(), json!(10))]),
            },
        }];
        let p1 = [VersionedDocument {
            sequence: 2,
            document: Document {
                key: "b".into(),
                vector: vec![2.0],
                text: None,
                metadata: BTreeMap::from([
                    ("region".into(), json!("eu")),
                    ("large".into(), json!(9_007_199_254_740_993_u64)),
                ]),
            },
        }];
        let p2 = [VersionedDocument {
            sequence: 3,
            document: Document {
                key: "c".into(),
                vector: vec![3.0],
                text: None,
                metadata: BTreeMap::from([
                    ("zero".into(), json!(-0.0)),
                    ("ok".into(), json!(true)),
                ]),
            },
        }];

        let mut agg = PageFilter::default();
        for page in [&p0[..], &p1[..], &p2[..]] {
            let pf = PageFilter::from_records(page);
            agg.union_assign(&pf);
        }

        let matching_filters = [
            Filter::Eq {
                field: "region".into(),
                value: json!("us"),
            },
            Filter::Eq {
                field: "region".into(),
                value: json!("eu"),
            },
            Filter::NumericEq {
                field: "n".into(),
                value: serde_json::Number::from_f64(10.0).unwrap(),
            },
            Filter::NumericEq {
                field: "large".into(),
                value: serde_json::Number::from_f64(9_007_199_254_740_992.0).unwrap(),
            },
            Filter::Eq {
                field: "zero".into(),
                value: json!(0),
            },
            Filter::And {
                filters: vec![
                    Filter::Eq {
                        field: "region".into(),
                        value: json!("us"),
                    },
                    Filter::Eq {
                        field: "ok".into(),
                        value: json!(true),
                    },
                ],
            },
            Filter::Or {
                filters: vec![
                    Filter::Eq {
                        field: "region".into(),
                        value: json!("ap"),
                    },
                    Filter::Eq {
                        field: "region".into(),
                        value: json!("eu"),
                    },
                ],
            },
        ];

        for filter in &matching_filters {
            let compiled = CompiledPageFilter::compile(filter);
            assert!(
                agg.may_match(filter),
                "aggregate PageFilter dropped matching filter {filter:?}"
            );
            assert!(
                compiled.may_match(&agg),
                "CompiledPageFilter dropped matching filter {filter:?}"
            );
        }
    }

    #[test]
    fn page_filter_insert_term_matches_from_records() {
        let docs = vec![
            VersionedDocument {
                sequence: 1,
                document: s3v_proto::Document {
                    key: "a".into(),
                    vector: vec![1.0],
                    text: None,
                    metadata: BTreeMap::from([
                        ("region".into(), json!("us")),
                        ("ok".into(), json!(true)),
                        ("count".into(), json!(7)),
                        ("zero".into(), json!(-0.0)),
                    ]),
                },
            },
            VersionedDocument {
                sequence: 2,
                document: s3v_proto::Document {
                    key: "b".into(),
                    vector: vec![2.0],
                    text: None,
                    metadata: BTreeMap::from([
                        ("region".into(), json!("eu")),
                        ("ratio".into(), json!(1.5)),
                    ]),
                },
            },
        ];
        let from_records = PageFilter::from_records(&docs);
        let mut from_terms = PageFilter::default();
        for doc in &docs {
            for (field, value) in &doc.document.metadata {
                from_terms.insert_term(term(field, value));
            }
        }
        assert_eq!(from_terms, from_records);
        assert_eq!(from_terms.summary_words(), from_records.summary_words());
    }
}
