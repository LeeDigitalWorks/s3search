//! Canonical JSON record-page encoding and syntactic decoding.

use super::{MAX_CANONICAL_BYTES, MAX_RECORD_PAGES, RecordPage, RecordPageRange, Result, decode};
use crate::FormatError;
use bytes::Bytes;
use s3v_proto::{FORMAT_VERSION, IndexId, IndexSchema, MAX_BATCH_BYTES, VersionedDocument};
use std::collections::{BTreeMap, BTreeSet};

pub fn encode_canonical_pages(
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    records: &BTreeMap<String, VersionedDocument>,
    boundaries: &[RecordPageRange],
) -> Result<Vec<(Bytes, RecordPageRange)>> {
    let page = RecordPage {
        format_version: FORMAT_VERSION,
        index: id.clone(),
        schema_version: schema.version,
        indexed_through: cursor,
        records: Vec::new(),
    };
    let base = serde_json::to_vec(&page)?;
    let split = base.len() - 2; // Final records array is empty: replace its closing `]}`.
    let prefix = &base[..split];
    let mut pages = Vec::new();
    let mut current = prefix.to_vec();
    let mut count = 0usize;
    let mut total = 0u64;
    let mut first = "";
    let mut last = "";
    let mut sequences = BTreeSet::new();
    // The final interval is open-ended so appends can fill a partial page.
    let mut boundaries = boundaries
        .iter()
        .take(boundaries.len().saturating_sub(1))
        .peekable();
    for (key, record) in records {
        if key != &record.document.key || !sequences.insert(record.sequence) {
            return Err(FormatError::Invalid(
                "canonical record key/sequence mismatch".into(),
            ));
        }
        crate::validate_record(schema, cursor, record)?;
        let encoded = serde_json::to_vec(record)?;
        if prefix.len() + encoded.len() + 2 > MAX_BATCH_BYTES {
            return Err(FormatError::Capacity(
                "canonical record cannot fit one page".into(),
            ));
        }
        let mut crossed_boundary = false;
        while boundaries.next_if(|range| &range.last < key).is_some() {
            crossed_boundary = true;
        }
        if (crossed_boundary && count > 0)
            || current.len() + encoded.len() + usize::from(count > 0) + 2 > MAX_BATCH_BYTES
        {
            current.extend_from_slice(b"]}");
            total += current.len() as u64;
            if total > MAX_CANONICAL_BYTES || pages.len() >= MAX_RECORD_PAGES {
                return Err(FormatError::Capacity(
                    "canonical checkpoint pages/bytes".into(),
                ));
            }
            let plaintext_bytes = current.len() as u64;
            pages.push((
                Bytes::from(current),
                RecordPageRange::new(first.into(), last.into(), plaintext_bytes),
            ));
            current = prefix.to_vec();
            count = 0;
        }
        if count > 0 {
            current.push(b',');
        } else {
            first = key;
        }
        last = key;
        current.extend_from_slice(&encoded);
        count += 1;
    }
    if count > 0 {
        current.extend_from_slice(b"]}");
        total += current.len() as u64;
        if total > MAX_CANONICAL_BYTES || pages.len() >= MAX_RECORD_PAGES {
            return Err(FormatError::Capacity(
                "canonical checkpoint pages/bytes".into(),
            ));
        }
        let plaintext_bytes = current.len() as u64;
        pages.push((
            Bytes::from(current),
            RecordPageRange::new(first.into(), last.into(), plaintext_bytes),
        ));
    }
    Ok(pages)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CanonicalPageStats {
    pub record_count: usize,
    pub encoded_bytes: usize,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct CanonicalPageFraming {
    format_version: u32,
    index: IndexId,
    schema_version: u32,
    indexed_through: u64,
    #[serde(deserialize_with = "count_records")]
    records: usize,
}

fn count_records<'de, D>(deserializer: D) -> std::result::Result<usize, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct Counter;
    impl<'de> serde::de::Visitor<'de> for Counter {
        type Value = usize;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a canonical record array")
        }

        fn visit_seq<A>(self, mut records: A) -> std::result::Result<usize, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            let mut count = 0usize;
            while records.next_element::<serde::de::IgnoredAny>()?.is_some() {
                count = count
                    .checked_add(1)
                    .ok_or_else(|| serde::de::Error::custom("canonical record count overflow"))?;
            }
            Ok(count)
        }
    }
    deserializer.deserialize_seq(Counter)
}

struct CanonicalPageScope<'a> {
    format_version: u32,
    index: &'a IndexId,
    schema_version: u32,
    indexed_through: u64,
    record_count: usize,
}

fn validate_canonical_scope(
    scope: CanonicalPageScope<'_>,
    id: &IndexId,
    schema: &IndexSchema,
    indexed_through: u64,
) -> Result<()> {
    if scope.format_version != FORMAT_VERSION
        || scope.index != id
        || scope.schema_version != schema.version
        || scope.indexed_through != indexed_through
        || scope.record_count == 0
    {
        return Err(super::corrupt("record page identity/version or empty page"));
    }
    Ok(())
}

/// Validate canonical JSON syntax, outer scope and record-array completeness.
///
/// Records are consumed as ignored JSON values, not materialized documents.
/// Their fields and document semantics require the subsequent full decoder.
pub fn inspect_canonical_page(
    payload: &[u8],
    id: &IndexId,
    schema: &IndexSchema,
    indexed_through: u64,
) -> Result<CanonicalPageStats> {
    let page: CanonicalPageFraming = decode(payload)?;
    validate_canonical_scope(
        CanonicalPageScope {
            format_version: page.format_version,
            index: &page.index,
            schema_version: page.schema_version,
            indexed_through: page.indexed_through,
            record_count: page.records,
        },
        id,
        schema,
        indexed_through,
    )?;
    Ok(CanonicalPageStats {
        record_count: page.records,
        encoded_bytes: payload.len(),
    })
}

pub fn decode_canonical_page(
    payload: &[u8],
    id: &IndexId,
    schema: &IndexSchema,
    indexed_through: u64,
) -> Result<RecordPage> {
    let page: RecordPage = decode(payload)?;
    validate_canonical_scope(
        CanonicalPageScope {
            format_version: page.format_version,
            index: &page.index,
            schema_version: page.schema_version,
            indexed_through: page.indexed_through,
            record_count: page.records.len(),
        },
        id,
        schema,
        indexed_through,
    )?;
    Ok(page)
}

#[cfg(test)]
mod tests {
    use super::{CanonicalPageStats, encode_canonical_pages, inspect_canonical_page};
    use crate::{FormatError, checkpoint::RecordPageRange};
    use s3v_proto::{
        Document, FORMAT_VERSION, IndexId, IndexSchema, MAX_BATCH_BYTES, Metric, VersionedDocument,
    };
    use serde_json::json;
    use std::collections::BTreeMap;

    fn fixture() -> (IndexId, IndexSchema, VersionedDocument) {
        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let record = VersionedDocument {
            sequence: 1,
            document: Document {
                key: "key".into(),
                vector: vec![1.0, -0.0],
                text: Some("example".into()),
                metadata: BTreeMap::from([("tag".into(), json!("x"))]),
            },
        };
        (id, schema, record)
    }

    // Compare framing/count inspection against the complete existing decoder.
    // Document field/type semantics are the intentional exception.
    fn decode_canonical_page(
        payload: &[u8],
        id: &IndexId,
        schema: &IndexSchema,
        indexed_through: u64,
    ) -> Result<super::RecordPage, FormatError> {
        let inspected = inspect_canonical_page(payload, id, schema, indexed_through);
        let decoded = super::decode_canonical_page(payload, id, schema, indexed_through);
        match (&inspected, &decoded) {
            (Ok(stats), Ok(page)) => {
                assert_eq!(stats.record_count, page.records().len());
                assert_eq!(stats.encoded_bytes, payload.len());
            }
            (Ok(_), Err(FormatError::Corrupt(message))) => assert_eq!(
                message, "checkpoint invalid JSON encoding",
                "summary omissions are limited to document field/type semantics"
            ),
            (Ok(stats), Err(error)) => {
                panic!("inspection stat {stats:?} should not mask outer framing error {error}")
            }
            (Err(summary), Err(decoded)) => {
                assert_eq!(summary.to_string(), decoded.to_string());
            }
            (Err(summary), Ok(_)) => panic!("inspection rejected a decodable page: {summary}"),
        }
        decoded
    }

    #[test]
    fn canonical_inspection_counts_complete_records_and_defers_document_types() {
        let (id, schema, record) = fixture();
        let mut other = record.clone();
        other.sequence = 2;
        other.document.key = "other".into();
        let records = BTreeMap::from([("key".into(), record), ("other".into(), other)]);
        let page = encode_canonical_pages(&id, &schema, 2, &records, &[])
            .unwrap()
            .remove(0)
            .0;
        let stats = inspect_canonical_page(&page, &id, &schema, 2).unwrap();
        assert_eq!(
            stats,
            CanonicalPageStats {
                record_count: 2,
                encoded_bytes: page.len(),
            }
        );
        assert_eq!(
            decode_canonical_page(&page, &id, &schema, 2)
                .unwrap()
                .records()
                .len(),
            2
        );
        for end in 0..page.len() {
            assert!(
                decode_canonical_page(&page[..end], &id, &schema, 2).is_err(),
                "prefix {end} of {} unexpectedly decoded",
                page.len()
            );
        }

        let missing_key = br#"{"format_version":1,"index":{"tenant":"tenant","index":"index"},"schema_version":1,"indexed_through":1,"records":[{"sequence":1,"document":{"vector":[1.0,-0.0]}}]}"#;
        assert_eq!(
            inspect_canonical_page(missing_key, &id, &schema, 1).unwrap(),
            CanonicalPageStats {
                record_count: 1,
                encoded_bytes: missing_key.len(),
            }
        );
        assert!(matches!(
            decode_canonical_page(missing_key, &id, &schema, 1),
            Err(FormatError::Corrupt(message)) if message == "checkpoint invalid JSON encoding"
        ));
    }

    #[test]
    fn canonical_page_golden_bytes_and_empty_input_round_trip() {
        let (id, schema, record) = fixture();
        let expected = r#"{"format_version":1,"index":{"tenant":"tenant","index":"index"},"schema_version":1,"indexed_through":1,"records":[{"sequence":1,"document":{"key":"key","vector":[1.0,-0.0],"metadata":{"tag":"x"},"text":"example"}}]}"#;
        let pages = encode_canonical_pages(
            &id,
            &schema,
            1,
            &BTreeMap::from([("key".into(), record.clone())]),
            &[],
        )
        .unwrap();
        assert_eq!(pages.len(), 1);
        assert_eq!(pages[0].0.as_ref(), expected.as_bytes());
        assert_eq!(pages[0].1.first(), "key");
        assert_eq!(pages[0].1.last(), "key");
        assert_eq!(pages[0].1.plaintext_bytes(), expected.len() as u64);
        assert!(pages[0].1.filter_bits().is_none());
        assert_eq!(pages[0].0.len(), expected.len());
        let decoded = decode_canonical_page(&pages[0].0, &id, &schema, 1).unwrap();
        assert_eq!(decoded.records(), std::slice::from_ref(&record));
        assert!(
            encode_canonical_pages(&id, &schema, 1, &BTreeMap::new(), &[])
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn canonical_identity_empty_and_legacy_document_defaults_are_preserved() {
        let (id, schema, record) = fixture();
        let records = BTreeMap::from([("key".into(), record)]);
        let encoded = &encode_canonical_pages(&id, &schema, 1, &records, &[]).unwrap()[0].0;
        let mut wrong_schema = schema.clone();
        wrong_schema.version += 1;
        let wrong_id = IndexId {
            tenant: "other".into(),
            ..id.clone()
        };
        for (other_id, other_schema, cursor) in [
            (wrong_id, schema.clone(), 1),
            (id.clone(), wrong_schema, 1),
            (id.clone(), schema.clone(), 2),
        ] {
            assert!(matches!(
                decode_canonical_page(encoded, &other_id, &other_schema, cursor),
                Err(FormatError::Corrupt(message)) if message == "checkpoint record page identity/version or empty page"
            ));
        }
        let without_defaults = expected_legacy_page();
        let decoded = decode_canonical_page(without_defaults.as_bytes(), &id, &schema, 1).unwrap();
        assert!(decoded.records()[0].document.metadata.is_empty());
        assert_eq!(decoded.records()[0].document.text, None);
        let empty = r#"{"format_version":1,"index":{"tenant":"tenant","index":"index"},"schema_version":1,"indexed_through":1,"records":[]}"#;
        assert!(matches!(
            decode_canonical_page(empty.as_bytes(), &id, &schema, 1),
            Err(FormatError::Corrupt(message)) if message == "checkpoint record page identity/version or empty page"
        ));
    }

    fn expected_legacy_page() -> &'static str {
        r#"{"format_version":1,"index":{"tenant":"tenant","index":"index"},"schema_version":1,"indexed_through":1,"records":[{"sequence":1,"document":{"key":"key","vector":[1.0,0.0]}}]}"#
    }

    #[test]
    fn canonical_boundaries_and_page_budget_precede_final_publication() {
        let (id, schema, first) = fixture();
        let make_records = |count| {
            (0..count)
                .map(|i| {
                    let key = format!("key_{i:02}");
                    let mut record = first.clone();
                    record.sequence = i as u64 + 1;
                    record.document.key = key.clone();
                    record.document.metadata.clear();
                    record.document.text = None;
                    (key, record)
                })
                .collect::<BTreeMap<_, _>>()
        };
        let boundaries = |records: &BTreeMap<String, VersionedDocument>| {
            records
                .keys()
                .map(|key| RecordPageRange::new(key.clone(), key.clone(), 1))
                .collect::<Vec<_>>()
        };
        let at_limit = make_records(32);
        let pages =
            encode_canonical_pages(&id, &schema, 32, &at_limit, &boundaries(&at_limit)).unwrap();
        assert_eq!(pages.len(), 32);
        assert!(pages.iter().all(|(page, range)| {
            page.len() as u64 == range.plaintext_bytes()
                && range.first() == range.last()
                && range.filter_bits().is_none()
        }));
        let over_limit = make_records(33);
        assert!(matches!(
            encode_canonical_pages(&id, &schema, 33, &over_limit, &boundaries(&over_limit)),
            Err(FormatError::Capacity(message)) if message == "canonical checkpoint pages/bytes"
        ));
    }

    #[test]
    fn canonical_encoding_rejects_sequence_collision_and_out_of_map_key() {
        let (id, schema, record) = fixture();
        let mut second = record.clone();
        second.document.key = "other".into();
        let records = BTreeMap::from([("key".into(), record.clone()), ("other".into(), second)]);
        assert!(matches!(
            encode_canonical_pages(&id, &schema, 1, &records, &[]),
            Err(FormatError::Invalid(message)) if message == "canonical record key/sequence mismatch"
        ));
        let mismatched = BTreeMap::from([("wrong".into(), record)]);
        assert!(matches!(
            encode_canonical_pages(&id, &schema, 1, &mismatched, &[]),
            Err(FormatError::Invalid(message)) if message == "canonical record key/sequence mismatch"
        ));
    }

    #[test]
    fn canonical_decode_size_and_malformed_input_remains_corruption() {
        let (id, schema, _) = fixture();
        let oversized = vec![b' '; MAX_BATCH_BYTES + 1];
        assert!(matches!(
            decode_canonical_page(&oversized, &id, &schema, 1),
            Err(FormatError::Corrupt(message)) if message == "checkpoint payload exceeds 1 MiB"
        ));
        assert!(matches!(
            decode_canonical_page(b"{", &id, &schema, 1),
            Err(FormatError::Corrupt(message)) if message == "checkpoint invalid JSON encoding"
        ));
        let unknown = br#"{"format_version":1,"index":{"tenant":"tenant","index":"index"},"schema_version":1,"indexed_through":1,"records":[],"unknown":null}"#;
        assert!(matches!(
            decode_canonical_page(unknown, &id, &schema, 1),
            Err(FormatError::Corrupt(message)) if message == "checkpoint invalid JSON encoding"
        ));
    }
}
