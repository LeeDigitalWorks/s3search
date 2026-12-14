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
mod packed_vectors;

pub use canonical_pages::{
    CanonicalPageStats, decode_canonical_page, encode_canonical_pages, inspect_canonical_page,
};
pub use columnar_rerank::{
    COLOCATED_BLOCK_MAGIC, COLUMNAR_RERANK_MAGIC, ColumnarRerankHeader, ColumnarRerankPageMeta,
    ColumnarRowMetadata, VectorStoragePrecision, decode_colocated_cluster_block,
    decode_columnar_keys_and_sequences, decode_columnar_metadata_slice,
    decode_columnar_rerank_page, decode_columnar_vector_slice, encode_colocated_cluster_block,
    encode_columnar_rerank_page, encode_columnar_rerank_page_with_limit,
    encode_columnar_rerank_pages_with_limit, encode_columnar_rerank_pages_with_meta, f16_to_f32,
    f32_to_f16,
};
pub use packed_vectors::{
    PackedRecordsStats, decode_packed_records, decode_packed_selected_keys,
    decode_packed_selected_keys_with_admit, encode_packed_pages, encode_packed_pages_with_limit,
    encode_packed_pages_with_limit_and_emit, encode_packed_record_frame, inspect_packed_records,
    packed_page_prefix, packed_page_prefix_bytes, packed_record_frame_bytes,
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
        self.filter_bits.as_ref().map(|bits| bits.0)
    }

    pub fn set_filter_bits(&mut self, filter_bits: Option<PageFilter>) {
        self.filter_bits = filter_bits;
    }
}

/// A fixed-size Bloom filter over the page's metadata equality terms.
/// The bit array remains private so callers cannot forge a summary.
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PageFilter([u64; 4]);

impl PageFilter {
    pub fn from_records<'a>(records: impl IntoIterator<Item = &'a VersionedDocument>) -> Self {
        let mut summary = Self::default();
        for record in records {
            summary.insert(record);
        }
        summary
    }

    fn positions(term: u64) -> [usize; 3] {
        [term as u8, (term >> 8) as u8, (term >> 16) as u8].map(usize::from)
    }

    fn insert(&mut self, record: &VersionedDocument) {
        for (field, value) in &record.document.metadata {
            for bit in Self::positions(term(field, value)) {
                self.0[bit / 64] |= 1 << (bit % 64);
            }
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
    use super::{PageFilter, RecordPageRange, term};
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
}
