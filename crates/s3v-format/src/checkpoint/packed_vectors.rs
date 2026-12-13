//! Packed float32 checkpoint pages.

use super::{PageFilter, RecordPageRange, Result, decode};
use crate::FormatError;
use bytes::{Buf, Bytes};
use s3v_proto::{Document, IndexId, IndexSchema, MAX_BATCH_BYTES, VersionedDocument};
use serde::{Deserialize, Serialize};
use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
};

const MAGIC: &[u8] = b"S3VP\x01";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PageScope {
    index: IndexId,
    schema: IndexSchema,
    cursor: u64,
}

#[derive(Serialize)]
struct RecordHeader<'a> {
    sequence: u64,
    key: &'a str,
    text: Option<&'a str>,
    metadata: &'a BTreeMap<String, serde_json::Value>,
}

#[derive(Deserialize)]
struct SelectedKeyHeader<'a> {
    #[serde(borrow)]
    key: Cow<'a, str>,
}

impl<'a> From<&'a VersionedDocument> for RecordHeader<'a> {
    fn from(record: &'a VersionedDocument) -> Self {
        let doc = &record.document;
        Self {
            sequence: record.sequence,
            key: &doc.key,
            text: doc.text.as_deref(),
            metadata: &doc.metadata,
        }
    }
}

pub fn packed_page_prefix(id: &IndexId, schema: &IndexSchema, cursor: u64) -> Result<Vec<u8>> {
    let scope = serde_json::to_vec(&PageScope {
        index: id.clone(),
        schema: schema.clone(),
        cursor,
    })?;
    let mut prefix = MAGIC.to_vec();
    prefix.extend_from_slice(&(scope.len() as u32).to_le_bytes());
    prefix.extend_from_slice(&scope);
    Ok(prefix)
}

/// Size of the packed page framing for this checkpoint identity.
pub fn packed_page_prefix_bytes(id: &IndexId, schema: &IndexSchema, cursor: u64) -> Result<usize> {
    Ok(packed_page_prefix(id, schema, cursor)?.len())
}

/// Size of one framed record, before page framing. The caller validates the record.
pub fn packed_record_frame_bytes(record: &VersionedDocument) -> Result<usize> {
    let header = serde_json::to_vec(&RecordHeader::from(record))?;
    Ok(4 + header.len() + std::mem::size_of_val(record.document.vector.as_slice()))
}

/// Encode one validated record for appending to a packed page.
pub fn encode_packed_record_frame(record: &VersionedDocument) -> Result<Vec<u8>> {
    let header = serde_json::to_vec(&RecordHeader::from(record))?;
    let mut frame =
        Vec::with_capacity(4 + header.len() + size_of_val(record.document.vector.as_slice()));
    append_record_frame(&mut frame, &header, &record.document.vector);
    Ok(frame)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OwnedRecordHeader {
    sequence: u64,
    key: String,
    text: Option<String>,
    metadata: BTreeMap<String, serde_json::Value>,
}

fn append_record_frame(page: &mut Vec<u8>, header: &[u8], vector: &[f32]) {
    page.reserve(4 + header.len() + std::mem::size_of_val(vector));
    page.extend_from_slice(&(header.len() as u32).to_le_bytes());
    page.extend_from_slice(header);
    for value in vector {
        page.extend_from_slice(&value.to_le_bytes());
    }
}

pub fn encode_packed_pages<'a>(
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    records: impl IntoIterator<Item = &'a VersionedDocument>,
) -> Result<Vec<(Bytes, RecordPageRange)>> {
    encode_packed_pages_with_limit(id, schema, cursor, records, MAX_BATCH_BYTES)
}

pub fn encode_packed_pages_with_limit<'a>(
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    records: impl IntoIterator<Item = &'a VersionedDocument>,
    max_page_bytes: usize,
) -> Result<Vec<(Bytes, RecordPageRange)>> {
    let mut pages = Vec::new();
    encode_packed_pages_with_limit_and_emit(
        id,
        schema,
        cursor,
        records,
        max_page_bytes,
        |bytes, range| {
            pages.push((bytes, range));
            Ok::<(), FormatError>(())
        },
    )?;
    Ok(pages)
}

/// Emit every completed page before retaining another in a result vector.
///
/// The emitter may reject a page or attach ownership of its exact byte length.
/// The current page being assembled and its input records remain outside that
/// ownership. Earlier pages stay delivered if a later record or emitter fails.
pub fn encode_packed_pages_with_limit_and_emit<'a, E>(
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    records: impl IntoIterator<Item = &'a VersionedDocument>,
    max_page_bytes: usize,
    mut emit: impl FnMut(Bytes, RecordPageRange) -> std::result::Result<(), E>,
) -> std::result::Result<(), E>
where
    E: From<FormatError>,
{
    if !(1..=MAX_BATCH_BYTES).contains(&max_page_bytes) {
        return Err(FormatError::Invalid("invalid packed checkpoint page limit".into()).into());
    }
    let prefix = packed_page_prefix(id, schema, cursor)?;
    let mut page = prefix.clone();
    let mut first = "";
    let mut last = "";
    let mut filter_bits = PageFilter::default();
    let finish = |bytes: Vec<u8>, first: &str, last: &str, filter_bits| {
        let range = RecordPageRange::with_filter(
            first.into(),
            last.into(),
            bytes.len() as u64,
            filter_bits,
        );
        (Bytes::from(bytes), range)
    };
    for record in records {
        crate::validate_record(schema, cursor, record).map_err(FormatError::from)?;
        let doc = &record.document;
        let header = serde_json::to_vec(&RecordHeader::from(record)).map_err(FormatError::from)?;
        let frame_bytes = 4 + header.len() + doc.vector.len() * size_of::<f32>();
        if prefix.len() + frame_bytes > max_page_bytes {
            return Err(
                FormatError::Capacity("packed checkpoint record exceeds page".into()).into(),
            );
        }
        if page.len() + frame_bytes > max_page_bytes {
            let (bytes, range) = finish(
                std::mem::replace(&mut page, prefix.clone()),
                first,
                last,
                std::mem::take(&mut filter_bits),
            );
            emit(bytes, range)?;
        }
        if page.len() == prefix.len() {
            first = &doc.key;
        }
        last = &doc.key;
        filter_bits.insert(record);
        append_record_frame(&mut page, &header, &doc.vector);
    }
    if page.len() > prefix.len() {
        let (bytes, range) = finish(page, first, last, filter_bits);
        emit(bytes, range)?;
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PackedRecordsStats {
    pub record_count: usize,
    pub header_bytes: usize,
}

fn parse_packed_body<'a>(
    payload: &'a [u8],
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
) -> Result<(&'a [u8], usize)> {
    if !payload.starts_with(MAGIC) {
        return Err(super::corrupt("invalid packed vector page format"));
    }
    if payload.len() > MAX_BATCH_BYTES {
        return Err(super::corrupt("packed vector page exceeds 1 MiB"));
    }
    let mut rest = &payload[MAGIC.len()..];
    validate_scope(take_header(&mut rest)?, id, schema, cursor)?;
    if rest.is_empty() {
        return Err(super::corrupt("empty packed vector page"));
    }
    let vector_bytes = schema
        .dimension
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| super::corrupt("packed vector size overflow"))?;
    Ok((rest, vector_bytes))
}

/// Validate packed framing and scope without materializing any documents.
///
/// The count and summed record-header lengths bound a subsequent decoded page's
/// string/vector payload. This does not validate record-header JSON or document
/// semantics; full decoding and canonical validation are still required.
pub fn inspect_packed_records(
    payload: &[u8],
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
) -> Result<PackedRecordsStats> {
    let (mut rest, vector_bytes) = parse_packed_body(payload, id, schema, cursor)?;
    let mut record_count = 0usize;
    let mut header_bytes = 0usize;
    while !rest.is_empty() {
        let header = take_header(&mut rest)?;
        let (_, remaining) = rest
            .split_at_checked(vector_bytes)
            .ok_or_else(|| super::corrupt("truncated packed vector"))?;
        rest = remaining;
        record_count = record_count
            .checked_add(1)
            .ok_or_else(|| super::corrupt("packed record count overflow"))?;
        header_bytes = header_bytes
            .checked_add(header.len())
            .ok_or_else(|| super::corrupt("packed record header size overflow"))?;
    }
    Ok(PackedRecordsStats {
        record_count,
        header_bytes,
    })
}

/// Decode only the packed representation. This does not accept legacy JSON.
pub fn decode_packed_records(
    payload: &[u8],
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
) -> Result<Vec<VersionedDocument>> {
    let (mut rest, vector_bytes) = parse_packed_body(payload, id, schema, cursor)?;
    let est_record_bytes = size_of::<u32>() + 24 + vector_bytes;
    let mut records = Vec::with_capacity(rest.len() / est_record_bytes.max(1));
    while !rest.is_empty() {
        let header = take_header(&mut rest)?;
        let (vector, remaining) = rest
            .split_at_checked(vector_bytes)
            .ok_or_else(|| super::corrupt("truncated packed vector"))?;
        rest = remaining;
        records.push(decode_record_header(
            header,
            decode_coordinates(vector).collect(),
        )?);
    }
    Ok(records)
}

#[inline]
fn parse_json_u64(bytes: &[u8]) -> Option<(u64, &[u8])> {
    let mut len = 0_usize;
    let mut value = 0_u64;
    while len < bytes.len() && bytes[len].is_ascii_digit() {
        // Reject JSON leading zeros like `01`; `0` alone has len == 1.
        if len == 1 && bytes[0] == b'0' {
            return None;
        }
        value = value
            .checked_mul(10)?
            .checked_add(u64::from(bytes[len] - b'0'))?;
        len += 1;
    }
    (len > 0).then_some((value, &bytes[len..]))
}

#[inline]
fn parse_unescaped_json_str(bytes: &[u8]) -> Option<(&str, &[u8])> {
    let mut end = 0_usize;
    while end < bytes.len() {
        let byte = bytes[end];
        if byte == b'"' {
            let s = std::str::from_utf8(&bytes[..end]).ok()?;
            return Some((s, &bytes[end + 1..]));
        }
        if byte == b'\\' || byte < 0x20 {
            return None;
        }
        end += 1;
    }
    None
}

/// Parse the canonical `RecordHeader` prefix (`{"sequence":<u64>,"key":"<unescaped>",...}`)
/// without heap allocation, returning `(sequence, key, remaining_suffix)`.
#[inline]
fn parse_canonical_seq_and_key(header: &[u8]) -> Option<(u64, &str, &[u8])> {
    let rest = header.strip_prefix(b"{\"sequence\":")?;
    let (seq, rest) = parse_json_u64(rest)?;
    let rest = rest.strip_prefix(b",\"key\":\"")?;
    let (key, suffix) = parse_unescaped_json_str(rest)?;
    Some((seq, key, suffix))
}

/// Zero-alloc fast-path parser for pure-vector `RecordHeader` slices
/// (`{"sequence":N,"key":"...","text":null,"metadata":{}}`,
/// `{"sequence":N,"key":"...","metadata":{}}`, or `{"key":"...","sequence":N,"metadata":{}}`).
/// Falls back to `serde_json` on escapes, text, non-empty metadata, whitespace, or unexpected tokens.
#[inline]
fn fast_decode_pure_vector_header(header: &[u8]) -> Option<(u64, &str)> {
    let (seq, key, suffix) = if let Some(parsed) = parse_canonical_seq_and_key(header) {
        parsed
    } else {
        let rest = header.strip_prefix(b"{\"key\":\"")?;
        let (key, rest) = parse_unescaped_json_str(rest)?;
        let rest = rest.strip_prefix(b",\"sequence\":")?;
        let (seq, suffix) = parse_json_u64(rest)?;
        (seq, key, suffix)
    };
    (suffix == b",\"text\":null,\"metadata\":{}}" || suffix == b",\"metadata\":{}}")
        .then_some((seq, key))
}

/// Extract the raw unescaped `"key"` field from a canonical `RecordHeader` JSON slice
/// (`{"sequence":<u64>,"key":"<KEY>",...}`) without invoking `serde_json`.
/// Returns `None` when whitespace, custom field order, escapes (`\`), or non-standard JSON
/// appears so callers fall back cleanly to `serde_json::from_slice`.
#[inline]
fn fast_extract_record_key(header: &[u8]) -> Option<&str> {
    let (_, key, suffix) = parse_canonical_seq_and_key(header)?;
    let next = suffix.first().copied()?;
    if (next == b',' || next == b'}') && header.ends_with(b"}") {
        Some(key)
    } else {
        None
    }
}

/// Stream a packed page, compute [`PackedRecordsStats`] across every frame,
/// run `admit` before materializing any selected documents, and decode full
/// documents/vectors only for `selected_keys`.
pub fn decode_packed_selected_keys_with_admit<T, E>(
    payload: &[u8],
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    selected_keys: &BTreeSet<&str>,
    admit: impl FnOnce(PackedRecordsStats) -> std::result::Result<T, E>,
) -> std::result::Result<(Vec<VersionedDocument>, T), E>
where
    E: From<FormatError>,
{
    let (mut rest, vector_bytes) = parse_packed_body(payload, id, schema, cursor)?;
    let mut record_count = 0usize;
    let mut header_bytes = 0usize;
    let mut selected = Vec::with_capacity(selected_keys.len());
    while !rest.is_empty() {
        let header = take_header(&mut rest)?;
        let (vector, remaining) = rest
            .split_at_checked(vector_bytes)
            .ok_or_else(|| super::corrupt("truncated packed vector"))?;
        rest = remaining;
        record_count = record_count
            .checked_add(1)
            .ok_or_else(|| super::corrupt("packed record count overflow"))?;
        header_bytes = header_bytes
            .checked_add(header.len())
            .ok_or_else(|| super::corrupt("packed record header size overflow"))?;
        if !selected_keys.is_empty() {
            let is_selected = match fast_extract_record_key(header) {
                Some(key) => selected_keys.contains(key),
                None => {
                    let peek: SelectedKeyHeader<'_> = decode(header)?;
                    selected_keys.contains(peek.key.as_ref())
                }
            };
            if is_selected {
                selected.push((header, vector));
            }
        }
    }
    let admitted = admit(PackedRecordsStats {
        record_count,
        header_bytes,
    })?;
    let mut records = Vec::with_capacity(selected.len());
    for (header, vector) in selected {
        records.push(decode_record_header(
            header,
            decode_coordinates(vector).collect(),
        )?);
    }
    Ok((records, admitted))
}

/// Stream a packed page and decode full documents/vectors only for `selected_keys`.
/// Validates every frame boundary and vector length across the entire page.
pub fn decode_packed_selected_keys(
    payload: &[u8],
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    selected_keys: &BTreeSet<&str>,
) -> Result<Vec<VersionedDocument>> {
    decode_packed_selected_keys_with_admit::<(), FormatError>(
        payload,
        id,
        schema,
        cursor,
        selected_keys,
        |_| Ok(()),
    )
    .map(|(records, ())| records)
}

fn validate_scope(payload: &[u8], id: &IndexId, schema: &IndexSchema, cursor: u64) -> Result<()> {
    let scope: PageScope = decode(payload)?;
    if scope.index != *id || scope.schema != *schema || scope.cursor != cursor {
        return Err(super::corrupt("packed vector page scope"));
    }
    Ok(())
}

// Wire format: repeated 4-byte LE JSON-header length + header + dimension*4 LE f32 bytes.
fn decode_coordinates(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
    bytes
        .chunks_exact(size_of::<f32>())
        .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("four bytes")))
}

fn decode_record_header(header: &[u8], vector: Vec<f32>) -> Result<VersionedDocument> {
    if let Some((sequence, key)) = fast_decode_pure_vector_header(header) {
        return Ok(VersionedDocument {
            sequence,
            document: Document {
                key: key.to_owned(),
                text: None,
                metadata: BTreeMap::new(),
                vector,
            },
        });
    }
    let header: OwnedRecordHeader = decode(header)?;
    Ok(VersionedDocument {
        sequence: header.sequence,
        document: Document {
            key: header.key,
            text: header.text,
            metadata: header.metadata,
            vector,
        },
    })
}

fn take_header<'a>(rest: &mut &'a [u8]) -> Result<&'a [u8]> {
    if rest.len() < 4 {
        return Err(super::corrupt("truncated packed header length"));
    }
    let length = rest.get_u32_le() as usize;
    // Bounds check includes the four bytes already consumed before slicing.
    let (header, remaining) = rest
        .split_at_checked(length)
        .ok_or_else(|| super::corrupt("truncated packed header"))?;
    *rest = remaining;
    Ok(header)
}

#[cfg(test)]
mod tests {
    use super::{
        MAGIC, PackedRecordsStats, PageScope, RecordHeader, decode_coordinates,
        encode_packed_pages, encode_packed_pages_with_limit,
        encode_packed_pages_with_limit_and_emit, inspect_packed_records, take_header,
    };
    use crate::{
        FormatError,
        checkpoint::{RecordPageRange, decode_canonical_page, encode_canonical_pages},
    };
    use s3v_proto::{
        Document, FORMAT_VERSION, IndexId, IndexSchema, MAX_BATCH_BYTES, Metric, VersionedDocument,
    };
    use serde_json::json;
    use std::collections::BTreeMap;

    fn fixture(dimension: usize) -> (IndexId, IndexSchema, VersionedDocument) {
        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension,
            metric: Metric::Euclidean,
        };
        let record = VersionedDocument {
            sequence: 1,
            document: Document {
                key: "key".into(),
                text: Some("example".into()),
                metadata: BTreeMap::from([("tag".into(), json!("x"))]),
                vector: vec![1.0; dimension],
            },
        };
        (id, schema, record)
    }

    fn prefix(id: &IndexId, schema: &IndexSchema, cursor: u64) -> Vec<u8> {
        let scope = serde_json::to_vec(&PageScope {
            index: id.clone(),
            schema: schema.clone(),
            cursor,
        })
        .unwrap();
        let mut page = MAGIC.to_vec();
        page.extend_from_slice(&(scope.len() as u32).to_le_bytes());
        page.extend_from_slice(&scope);
        page
    }

    fn assert_corrupt<T>(result: Result<T, FormatError>, expected: &str) {
        assert!(matches!(
            result,
            Err(FormatError::Corrupt(message)) if message == expected
        ));
    }

    // Differentially check the read-only summary against the complete decoder.
    // Header-JSON semantics are the intentional exception to error agreement.
    fn decode_packed_records(
        payload: &[u8],
        id: &IndexId,
        schema: &IndexSchema,
        cursor: u64,
    ) -> Result<Vec<VersionedDocument>, FormatError> {
        let inspected = inspect_packed_records(payload, id, schema, cursor);
        let decoded = super::decode_packed_records(payload, id, schema, cursor);
        match (&inspected, &decoded) {
            (Ok(stats), Ok(records)) => assert_eq!(stats.record_count, records.len()),
            (Ok(_), Err(FormatError::Corrupt(message))) => assert_eq!(
                message, "checkpoint invalid JSON encoding",
                "summary omissions are limited to record-header JSON"
            ),
            (Ok(_), Err(error)) => panic!("summary accepted a framing error: {error}"),
            (Err(summary), Err(decoded)) => {
                assert_eq!(summary.to_string(), decoded.to_string());
            }
            (Err(summary), Ok(_)) => panic!("summary rejected a decodable page: {summary}"),
        }
        decoded
    }

    #[test]
    fn minimal_frame_inspection_defers_document_semantics_to_full_decoding() {
        let (id, schema, _) = fixture(1);
        let header = br#"{"sequence":1,"key":"","text":null,"metadata":{}}"#;
        let mut page = prefix(&id, &schema, 1);
        page.extend_from_slice(&(header.len() as u32).to_le_bytes());
        page.extend_from_slice(header);
        page.extend_from_slice(&1.0f32.to_le_bytes());
        let stats = inspect_packed_records(&page, &id, &schema, 1).unwrap();
        assert_eq!(
            stats,
            PackedRecordsStats {
                record_count: 1,
                header_bytes: header.len(),
            }
        );
        let records = decode_packed_records(&page, &id, &schema, 1).unwrap();
        assert_eq!(records.len(), 1);
        assert!(records[0].document.key.is_empty());
        assert_eq!(records[0].document.vector, [1.0]);

        // A complete zero-length document header is valid framing but invalid
        // JSON. Inspection must not claim that the full decoder would accept it.
        let mut zero_header = prefix(&id, &schema, 1);
        zero_header.extend_from_slice(&0u32.to_le_bytes());
        zero_header.extend_from_slice(&1.0f32.to_le_bytes());
        assert_eq!(
            inspect_packed_records(&zero_header, &id, &schema, 1).unwrap(),
            PackedRecordsStats {
                record_count: 1,
                header_bytes: 0,
            }
        );
        assert_corrupt(
            decode_packed_records(&zero_header, &id, &schema, 1),
            "checkpoint invalid JSON encoding",
        );
    }

    #[test]
    fn packed_pages_preserve_float_bits_and_reject_truncation() {
        let (id, schema, mut record) = fixture(4);
        record.document.vector = vec![0.0, -0.0, f32::MAX, f32::from_bits(1)];
        let pages = encode_packed_pages(&id, &schema, 2, [&record]).unwrap();
        let page = &pages[0].0;
        let decoded = decode_packed_records(page, &id, &schema, 2).unwrap();
        assert_eq!(decoded.as_slice(), std::slice::from_ref(&record));
        assert!(
            decoded[0]
                .document
                .vector
                .iter()
                .zip(&record.document.vector)
                .all(|(actual, expected)| actual.to_bits() == expected.to_bits())
        );
        for end in 0..page.len() {
            assert!(
                decode_packed_records(&page[..end], &id, &schema, 2).is_err(),
                "prefix {end} of {} unexpectedly decoded",
                page.len()
            );
        }
        assert_corrupt(
            decode_packed_records(page, &id, &schema, 3),
            "checkpoint packed vector page scope",
        );
    }

    #[test]
    fn packed_page_limit_keeps_complete_records_and_ranges() {
        let (id, schema, mut first) = fixture(2);
        first.document.key = "first".into();
        first.document.text = None;
        first.document.metadata = BTreeMap::new();
        let mut second = first.clone();
        second.sequence = 2;
        second.document.key = "other".into();
        let defaults = encode_packed_pages(&id, &schema, 2, [&first, &second]).unwrap();
        assert_eq!(defaults.len(), 1);
        let limit = encode_packed_pages(&id, &schema, 2, [&first]).unwrap()[0]
            .0
            .len();
        let split =
            encode_packed_pages_with_limit(&id, &schema, 2, [&first, &second], limit).unwrap();
        assert_eq!(split.len(), 2);
        for ((payload, range), record) in split.iter().zip([&first, &second]) {
            assert_eq!(payload.len(), limit);
            assert_eq!(range.first(), record.document.key);
            assert_eq!(range.last(), record.document.key);
            assert_eq!(range.plaintext_bytes(), limit as u64);
            assert!(range.filter_bits().is_some());
            assert_eq!(
                decode_packed_records(payload, &id, &schema, 2).unwrap(),
                std::slice::from_ref(record)
            );
        }
        assert!(matches!(
            encode_packed_pages_with_limit(&id, &schema, 2, [&first], limit - 1),
            Err(FormatError::Capacity(message)) if message == "packed checkpoint record exceeds page"
        ));
        for invalid in [0, MAX_BATCH_BYTES + 1] {
            assert!(matches!(
                encode_packed_pages_with_limit(&id, &schema, 2, [&first], invalid),
                Err(FormatError::Invalid(message)) if message == "invalid packed checkpoint page limit"
            ));
        }
    }

    #[test]
    fn packed_golden_bytes_preserve_scope_header_and_float_encoding() {
        let (id, schema, mut record) = fixture(2);
        record.document.vector = vec![1.0, f32::from_bits(1)];
        let page = encode_packed_pages(&id, &schema, 2, [&record]).unwrap();
        let scope = br#"{"index":{"tenant":"tenant","index":"index"},"schema":{"version":1,"dimension":2,"metric":"euclidean"},"cursor":2}"#;
        let header = br#"{"sequence":1,"key":"key","text":"example","metadata":{"tag":"x"}}"#;
        let mut expected = MAGIC.to_vec();
        expected.extend_from_slice(&(scope.len() as u32).to_le_bytes());
        expected.extend_from_slice(scope);
        expected.extend_from_slice(&(header.len() as u32).to_le_bytes());
        expected.extend_from_slice(header);
        expected.extend_from_slice(&1.0f32.to_le_bytes());
        expected.extend_from_slice(&f32::from_bits(1).to_le_bytes());
        assert_eq!(page[0].0.as_ref(), expected.as_slice());
        assert_eq!(
            inspect_packed_records(&expected, &id, &schema, 2).unwrap(),
            PackedRecordsStats {
                record_count: 1,
                header_bytes: header.len(),
            }
        );
        assert_eq!(
            decode_packed_records(&expected, &id, &schema, 2).unwrap(),
            vec![record]
        );
    }

    #[test]
    fn canonical_json_keeps_its_own_identity_checks_and_is_rejected_by_packed_decode() {
        let (id, schema, record) = fixture(2);
        let records = BTreeMap::from([("key".into(), record.clone())]);
        let canonical = encode_canonical_pages(&id, &schema, 1, &records, &[])
            .unwrap()
            .remove(0)
            .0;
        assert_eq!(
            decode_canonical_page(canonical.as_ref(), &id, &schema, 1)
                .unwrap()
                .records,
            vec![record],
            "canonical pages remain a separate current format"
        );
        assert_corrupt(
            decode_packed_records(&canonical, &id, &schema, 1),
            "checkpoint invalid packed vector page format",
        );
        let wrong_id = IndexId {
            tenant: "wrong".into(),
            ..id.clone()
        };
        let mut wrong_schema = schema.clone();
        wrong_schema.version += 1;
        for (other_id, other_schema, cursor) in [
            (wrong_id, schema.clone(), 1),
            (id.clone(), wrong_schema, 1),
            (id.clone(), schema.clone(), 2),
        ] {
            assert_corrupt(
                decode_canonical_page(canonical.as_ref(), &other_id, &other_schema, cursor),
                "checkpoint record page identity/version or empty page",
            );
            assert_corrupt(
                decode_packed_records(&canonical, &other_id, &other_schema, cursor),
                "checkpoint invalid packed vector page format",
            );
        }
        let canonical_defaults = br#"{"format_version":1,"index":{"tenant":"tenant","index":"index"},"schema_version":1,"indexed_through":1,"records":[{"sequence":1,"document":{"key":"key","vector":[1.0,2.0]}}]}"#;
        let decoded = decode_canonical_page(canonical_defaults, &id, &schema, 1).unwrap();
        assert!(decoded.records[0].document.metadata.is_empty());
        assert_eq!(decoded.records[0].document.text, None);
        assert!(decoded.records[0].document.key == "key" && decoded.records[0].sequence == 1);
        let empty = br#"{"format_version":1,"index":{"tenant":"tenant","index":"index"},"schema_version":1,"indexed_through":1,"records":[]}"#;
        assert_corrupt(
            decode_canonical_page(empty, &id, &schema, 1),
            "checkpoint record page identity/version or empty page",
        );
        assert_corrupt(
            decode_canonical_page(canonical_defaults, &id, &schema, 2),
            "checkpoint record page identity/version or empty page",
        );
    }

    #[test]
    fn packed_scope_and_empty_pages_preserve_corruption_messages() {
        let (id, schema, record) = fixture(2);
        let page = encode_packed_pages(&id, &schema, 2, [&record])
            .unwrap()
            .remove(0)
            .0;
        assert_corrupt(
            decode_packed_records(&prefix(&id, &schema, 2), &id, &schema, 2),
            "checkpoint empty packed vector page",
        );
        assert!(
            encode_packed_pages(&id, &schema, 2, std::iter::empty())
                .unwrap()
                .is_empty()
        );
        let wrong_id = IndexId {
            tenant: "wrong".into(),
            ..id.clone()
        };
        let mut wrong_schema = schema.clone();
        wrong_schema.metric = Metric::Cosine;
        for (other_id, other_schema, cursor) in [
            (wrong_id, schema.clone(), 2),
            (id.clone(), wrong_schema, 2),
            (id.clone(), schema.clone(), 3),
        ] {
            assert_corrupt(
                decode_packed_records(&page, &other_id, &other_schema, cursor),
                "checkpoint packed vector page scope",
            );
        }
        assert_corrupt(
            decode_packed_records(&page[..8], &id, &schema, 2),
            "checkpoint truncated packed header length",
        );
    }

    #[test]
    fn header_length_validation_precedes_slicing_at_offset_and_overflow_boundaries() {
        for input in [&b""[..], &b"\0"[..], &b"\0\0\0"[..]] {
            let mut rest = input;
            assert_corrupt(
                take_header(&mut rest).map(|_| ()),
                "checkpoint truncated packed header length",
            );
            assert_eq!(rest, input);
        }
        for declared in [u32::MAX, 8] {
            // Header payload fits only if the already-consumed four-byte length
            // is erroneously excluded from the total available buffer.
            let mut input = declared.to_le_bytes().to_vec();
            input.extend_from_slice(&[0; 6]);
            let mut rest = input.as_slice();
            assert_corrupt(
                take_header(&mut rest).map(|_| ()),
                "checkpoint truncated packed header",
            );
            assert_eq!(rest.len(), 6);
        }
        let mut exact = 8u32.to_le_bytes().to_vec();
        exact.extend_from_slice(b"12345678tail");
        let mut rest = exact.as_slice();
        assert_eq!(take_header(&mut rest).unwrap(), b"12345678");
        assert_eq!(rest, b"tail");
        let mut zero = 0u32.to_le_bytes().to_vec();
        zero.extend_from_slice(b"tail");
        let mut rest = zero.as_slice();
        assert_eq!(take_header(&mut rest).unwrap(), b"");
        assert_eq!(rest, b"tail");
        for length in 0..65 {
            let bytes = (0..length).map(|i| i as u8).collect::<Vec<_>>();
            let mut rest = bytes.as_slice();
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    take_header(&mut rest)
                }))
                .is_ok()
            );
        }
    }

    #[test]
    fn packed_page_emission_preserves_bytes_and_stops_at_rejection() {
        let (id, schema, first) = fixture(2);
        let mut second = first.clone();
        second.sequence = 2;
        second.document.key = "other".into();
        let expected = encode_packed_pages(&id, &schema, 2, [&first, &second]).unwrap();
        let mut emitted = Vec::new();
        encode_packed_pages_with_limit_and_emit(
            &id,
            &schema,
            2,
            [&first, &second],
            MAX_BATCH_BYTES,
            |bytes, range| {
                emitted.push((bytes, range));
                Ok::<(), FormatError>(())
            },
        )
        .unwrap();
        assert!(emitted == expected);

        let mut third = second.clone();
        third.sequence = 3;
        third.document.key = "third".into();
        let first_limit = encode_packed_pages(&id, &schema, 3, [&first, &second]).unwrap()[0]
            .0
            .len();
        let mut emitted = Vec::new();
        let error = encode_packed_pages_with_limit_and_emit(
            &id,
            &schema,
            3,
            [&first, &second, &third],
            first_limit,
            |bytes, range| {
                emitted.push((bytes, range));
                Err(FormatError::Capacity("test page budget".into()))
            },
        )
        .unwrap_err();
        assert!(
            matches!(error, FormatError::Capacity(ref message) if message == "test page budget"),
            "unexpected emission error: {error}"
        );
        assert_eq!(emitted.len(), 1);
        assert_eq!(emitted[0].0.len(), first_limit);

        let mut called = false;
        encode_packed_pages_with_limit_and_emit(
            &id,
            &schema,
            2,
            std::iter::empty(),
            MAX_BATCH_BYTES,
            |_, _| {
                called = true;
                Ok::<(), FormatError>(())
            },
        )
        .unwrap();
        assert!(!called);
    }

    #[test]
    fn packed_lengths_short_vectors_and_trailing_bytes_fail_before_allocation() {
        let (id, schema, record) = fixture(2);
        let page = encode_packed_pages(&id, &schema, 1, [&record])
            .unwrap()
            .remove(0)
            .0;
        let scope_length = u32::from_le_bytes(page[5..9].try_into().unwrap()) as usize;
        let record_length_offset = 9 + scope_length;
        let mut maximum_scope = MAGIC.to_vec();
        maximum_scope.extend_from_slice(&u32::MAX.to_le_bytes());
        assert_corrupt(
            decode_packed_records(&maximum_scope, &id, &schema, 1),
            "checkpoint truncated packed header",
        );
        let mut maximum_header = page.to_vec();
        maximum_header[record_length_offset..record_length_offset + 4]
            .copy_from_slice(&u32::MAX.to_le_bytes());
        assert_corrupt(
            decode_packed_records(&maximum_header, &id, &schema, 1),
            "checkpoint truncated packed header",
        );
        for removed in 1..=size_of::<f32>() * 2 {
            assert_corrupt(
                decode_packed_records(&page[..page.len() - removed], &id, &schema, 1),
                "checkpoint truncated packed vector",
            );
        }
        for trailing in 1..4 {
            let mut invalid = page.to_vec();
            invalid.extend_from_slice(&[0; 3][..trailing]);
            assert_corrupt(
                decode_packed_records(&invalid, &id, &schema, 1),
                "checkpoint truncated packed header length",
            );
        }
        for trailing in 1..=size_of::<f32>() * 3 {
            let mut invalid = page.to_vec();
            invalid.extend(std::iter::repeat_n(0, trailing));
            assert!(decode_packed_records(&invalid, &id, &schema, 1).is_err());
        }
        let mut oversized = page.to_vec();
        oversized.resize(MAX_BATCH_BYTES + 1, 0);
        assert_corrupt(
            decode_packed_records(&oversized, &id, &schema, 1),
            "checkpoint packed vector page exceeds 1 MiB",
        );
        let mut oversized_non_packed = vec![0; MAX_BATCH_BYTES + 1];
        oversized_non_packed[0] = b'{';
        assert_corrupt(
            decode_packed_records(&oversized_non_packed, &id, &schema, 1),
            "checkpoint invalid packed vector page format",
        );
    }

    #[test]
    fn packed_dimension_overflow_and_header_validation_do_not_allocate_or_slice() {
        let (id, mut schema, _) = fixture(2);
        schema.dimension = usize::MAX;
        let mut page = prefix(&id, &schema, 1);
        page.push(0);
        assert_corrupt(
            decode_packed_records(&page, &id, &schema, 1),
            "checkpoint packed vector size overflow",
        );

        let (id, schema, _) = fixture(2);
        let header = serde_json::to_vec(&json!({"sequence": 1, "key": "key"})).unwrap();
        let mut page = prefix(&id, &schema, 1);
        page.extend_from_slice(&(header.len() as u32).to_le_bytes());
        page.extend_from_slice(&header);
        page.extend_from_slice(&[0; 8]);
        assert_corrupt(
            decode_packed_records(&page, &id, &schema, 1),
            "checkpoint invalid JSON encoding",
        );
    }

    #[test]
    fn raw_page_decoding_leaves_aggregate_validation_to_the_reader() {
        let (id, schema, _) = fixture(1);
        let metadata = BTreeMap::new();
        let mut header_bytes = 0;
        let mut page = prefix(&id, &schema, 1);
        for (sequence, key, bits) in [
            (0, "later", f32::NAN.to_bits()),
            (0, "earlier", f32::INFINITY.to_bits()),
        ] {
            let header = serde_json::to_vec(&RecordHeader {
                sequence,
                key,
                text: None,
                metadata: &metadata,
            })
            .unwrap();
            header_bytes += header.len();
            page.extend_from_slice(&(header.len() as u32).to_le_bytes());
            page.extend_from_slice(&header);
            page.extend_from_slice(&bits.to_le_bytes());
        }
        assert_eq!(
            inspect_packed_records(&page, &id, &schema, 1).unwrap(),
            PackedRecordsStats {
                record_count: 2,
                header_bytes,
            }
        );
        let records = decode_packed_records(&page, &id, &schema, 1).unwrap();
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].document.key, "later");
        assert_eq!(records[1].document.key, "earlier");
        assert!(records.iter().all(|record| record.sequence == 0));
        assert!(records[0].document.vector[0].is_nan());
        assert!(records[1].document.vector[0].is_infinite());
    }

    #[test]
    fn all_format_decoders_are_no_panic_on_arbitrary_bytes() {
        let (id, schema, _) = fixture(2);
        for length in [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 31, 32, 63, 64, 127, 128, 255, 256, 511, 1024,
        ] {
            for seed in 0..24usize {
                let mut bytes = (0..length)
                    .map(|index: usize| (index.wrapping_mul(131).wrapping_add(seed * 29)) as u8)
                    .collect::<Vec<_>>();
                if seed % 3 == 0 && bytes.len() >= MAGIC.len() {
                    bytes[..MAGIC.len()].copy_from_slice(MAGIC);
                }
                let result = std::panic::catch_unwind(|| {
                    let _ = crate::checkpoint::decode_canonical_page(&bytes, &id, &schema, 1);
                    let _ = crate::checkpoint::inspect_canonical_page(&bytes, &id, &schema, 1);
                    let _ = decode_packed_records(&bytes, &id, &schema, 1);
                    let selected = std::collections::BTreeSet::from(["key"]);
                    let _ = super::decode_packed_selected_keys(&bytes, &id, &schema, 1, &selected);
                });
                assert!(result.is_ok(), "panic at length {length}, seed {seed}");
            }
        }
        for length in 0..17 {
            assert_eq!(
                decode_coordinates(&(0..length).map(|i| i as u8).collect::<Vec<_>>()).count(),
                length / 4
            );
        }
    }

    #[test]
    fn range_mutators_keep_serialized_filter_field_optional() {
        let mut range = RecordPageRange::new("a".into(), "a".into(), 1);
        assert_eq!(range.filter_summary(), None);
        range.set_filter_bits(Some(Default::default()));
        assert_eq!(range.filter_summary(), Some([0; 4]));
        range.set_plaintext_bytes(10);
        assert_eq!(range.plaintext_bytes(), 10);
        range.set_filter_bits(None);
        assert_eq!(range.filter_summary(), None);
    }

    #[test]
    fn decode_packed_selected_keys_filters_cleanly_and_rejects_truncations() {
        let (id, schema, base) = fixture(4);
        let mut recs = Vec::new();
        for (i, key) in ["alpha", "beta-2", "gamma"].into_iter().enumerate() {
            let mut r = base.clone();
            r.sequence = (i + 1) as u64;
            r.document.key = key.into();
            r.document.vector = vec![(i as f32) + 1.0; 4];
            recs.push(r);
        }
        let pages = encode_packed_pages(&id, &schema, 5, &recs).unwrap();
        assert_eq!(pages.len(), 1);
        let page = &pages[0].0;

        // Selecting a subset decodes only those records.
        let selected = std::collections::BTreeSet::from(["beta-2", "gamma"]);
        let filtered =
            super::decode_packed_selected_keys(page, &id, &schema, 5, &selected).unwrap();
        assert_eq!(filtered.len(), 2);
        assert_eq!(filtered[0].document.key, "beta-2");
        assert_eq!(filtered[0].document.vector, vec![2.0; 4]);
        assert_eq!(filtered[1].document.key, "gamma");
        assert_eq!(filtered[1].document.vector, vec![3.0; 4]);

        // Empty selection validates all frames and returns zero records.
        let empty = std::collections::BTreeSet::new();
        assert!(
            super::decode_packed_selected_keys(page, &id, &schema, 5, &empty)
                .unwrap()
                .is_empty()
        );

        // Truncating any byte off a record boundary fails closed; cutting at an exact
        // record boundary decodes only the selected subset within that prefix.
        let boundary_1 = encode_packed_pages(&id, &schema, 5, &recs[..1]).unwrap()[0]
            .0
            .len();
        let boundary_2 = encode_packed_pages(&id, &schema, 5, &recs[..2]).unwrap()[0]
            .0
            .len();
        for end in 0..page.len() {
            if end == boundary_1 || end == boundary_2 {
                let expected: Vec<String> = recs[..if end == boundary_1 { 1 } else { 2 }]
                    .iter()
                    .filter(|r| selected.contains(r.document.key.as_str()))
                    .map(|r| r.document.key.clone())
                    .collect();
                let prefix_keys: Vec<String> =
                    super::decode_packed_selected_keys(&page[..end], &id, &schema, 5, &selected)
                        .unwrap()
                        .into_iter()
                        .map(|r| r.document.key)
                        .collect();
                assert_eq!(prefix_keys, expected);
            } else {
                assert!(
                    super::decode_packed_selected_keys(&page[..end], &id, &schema, 5, &selected)
                        .is_err(),
                    "accepted truncated page at {end}"
                );
            }
        }

        // Non-zero subslice offset inside a larger buffer still parses and validates cleanly.
        let mut padded = vec![0xaa_u8; 7];
        padded.extend_from_slice(page);
        let subslice = &padded[7..];
        let from_offset =
            super::decode_packed_selected_keys(subslice, &id, &schema, 5, &selected).unwrap();
        assert_eq!(from_offset, filtered);

        // Non-canonical JSON field ordering or escaped keys fall back cleanly to serde_json.
        assert_eq!(
            super::fast_extract_record_key(br#"{"sequence":7,"key":"doc-1","text":null}"#),
            Some("doc-1")
        );
        assert_eq!(
            super::fast_extract_record_key(br#"{"key":"doc-1","sequence":7}"#),
            None
        );
        assert_eq!(
            super::fast_extract_record_key(br#"{"sequence":7,"key":"doc-\"1\"","text":null}"#),
            None
        );
        let prefix = super::packed_page_prefix(&id, &schema, 5).unwrap();
        let custom_header = br#"{"key":"custom-key","sequence":42,"text":null,"metadata":{}}"#;
        let mut custom_page = prefix;
        custom_page.extend_from_slice(&(custom_header.len() as u32).to_le_bytes());
        custom_page.extend_from_slice(custom_header);
        for v in [9.0_f32; 4] {
            custom_page.extend_from_slice(&v.to_le_bytes());
        }
        let sel_custom = std::collections::BTreeSet::from(["custom-key"]);
        let got_custom =
            super::decode_packed_selected_keys(&custom_page, &id, &schema, 5, &sel_custom).unwrap();
        assert_eq!(got_custom.len(), 1);
        assert_eq!(got_custom[0].document.key, "custom-key");
        assert_eq!(got_custom[0].sequence, 42);
    }

    #[test]
    fn fast_decode_pure_vector_header_matches_serde_fallback_across_all_shapes() {
        let (id, schema, _) = fixture(2);
        let encode_page = |headers: &[&[u8]]| -> Vec<u8> {
            let mut page = prefix(&id, &schema, 1);
            for header in headers {
                page.extend_from_slice(&(header.len() as u32).to_le_bytes());
                page.extend_from_slice(header);
                for v in [1.5_f32, -2.25_f32] {
                    page.extend_from_slice(&v.to_le_bytes());
                }
            }
            page
        };
        let serde_decode = |header: &[u8]| -> Result<VersionedDocument, FormatError> {
            let parsed: super::OwnedRecordHeader = super::decode(header)?;
            Ok(VersionedDocument {
                sequence: parsed.sequence,
                document: Document {
                    key: parsed.key,
                    text: parsed.text,
                    metadata: parsed.metadata,
                    vector: vec![1.5_f32, -2.25_f32],
                },
            })
        };

        // Valid pure-vector headers that hit the zero-alloc fast path.
        let max_seq_header = format!(
            r#"{{"sequence":{},"key":"café-🚀","text":null,"metadata":{{}}}}"#,
            u64::MAX
        );
        let fast_cases: Vec<(&str, &[u8])> = vec![
            (
                "zero_sequence_empty_key",
                br#"{"sequence":0,"key":"","text":null,"metadata":{}}"#,
            ),
            (
                "typical_pure_vector",
                br#"{"sequence":42,"key":"doc-42","text":null,"metadata":{}}"#,
            ),
            ("u64_max_utf8_key", max_seq_header.as_bytes()),
            (
                "key_first_with_empty_metadata",
                br#"{"key":"doc-k1","sequence":17,"metadata":{}}"#,
            ),
            (
                "seq_first_omitted_null_text",
                br#"{"sequence":18,"key":"doc-k2","metadata":{}}"#,
            ),
            (
                "key_first_with_null_text",
                br#"{"key":"doc-k3","sequence":19,"text":null,"metadata":{}}"#,
            ),
        ];
        for (name, header) in &fast_cases {
            assert!(
                super::fast_decode_pure_vector_header(header).is_some(),
                "{name}: expected fast path hit"
            );
            let page = encode_page(&[header]);
            let actual = decode_packed_records(&page, &id, &schema, 1).unwrap();
            let expected = vec![serde_decode(header).unwrap()];
            assert_eq!(actual, expected, "{name}: fast path vs serde parity");
        }

        // Valid headers that must fall back cleanly to serde_json with identical output.
        let fallback_valid_cases: Vec<(&str, &[u8])> = vec![
            (
                "escaped_key",
                br#"{"sequence":7,"key":"doc-\"quoted\"\\slash","text":null,"metadata":{}}"#,
            ),
            (
                "non_empty_text",
                br#"{"sequence":8,"key":"doc-8","text":"hello","metadata":{}}"#,
            ),
            (
                "non_empty_metadata",
                br#"{"sequence":9,"key":"doc-9","text":null,"metadata":{"tag":"x","n":1}}"#,
            ),
            (
                "reordered_metadata_before_seq",
                br#"{"metadata":{},"key":"doc-10","sequence":10}"#,
            ),
            (
                "whitespace",
                br#"{"sequence": 11, "key": "doc-11", "text": null, "metadata": {}}"#,
            ),
            (
                "trailing_whitespace",
                br#"{"sequence":12,"key":"doc-12","text":null,"metadata":{}} "#,
            ),
        ];
        for (name, header) in &fallback_valid_cases {
            assert_eq!(
                super::fast_decode_pure_vector_header(header),
                None,
                "{name}: expected fallback to serde_json"
            );
            let page = encode_page(&[header]);
            let actual = decode_packed_records(&page, &id, &schema, 1).unwrap();
            let expected = vec![serde_decode(header).unwrap()];
            assert_eq!(actual, expected, "{name}: fallback parity");
        }

        // Malformed headers that must fail identically (fail-closed) to serde_json.
        let malformed_cases: Vec<(&str, &[u8])> = vec![
            ("empty", b""),
            (
                "leading_zero_seq",
                br#"{"sequence":01,"key":"k","text":null,"metadata":{}}"#,
            ),
            (
                "u64_overflow",
                br#"{"sequence":18446744073709551616,"key":"k","text":null,"metadata":{}}"#,
            ),
            (
                "negative_seq",
                br#"{"sequence":-1,"key":"k","text":null,"metadata":{}}"#,
            ),
            ("missing_metadata_key_first", br#"{"key":"k","sequence":1}"#),
            ("missing_metadata_seq_first", br#"{"sequence":1,"key":"k"}"#),
            (
                "extra_field",
                br#"{"sequence":1,"key":"k","text":null,"metadata":{},"extra":1}"#,
            ),
            (
                "trailing_garbage",
                br#"{"sequence":1,"key":"k","text":null,"metadata":{}}x"#,
            ),
            (
                "unescaped_control_char",
                b"{\"sequence\":1,\"key\":\"a\nb\",\"text\":null,\"metadata\":{}}",
            ),
            (
                "invalid_utf8_key",
                b"{\"sequence\":1,\"key\":\"\xff\",\"text\":null,\"metadata\":{}}",
            ),
            (
                "truncated",
                br#"{"sequence":1,"key":"k","text":null,"metadata":{"#,
            ),
        ];
        for (name, header) in &malformed_cases {
            assert_eq!(
                super::fast_decode_pure_vector_header(header),
                None,
                "{name}: malformed header must never take fast path"
            );
            assert!(
                serde_decode(header).is_err(),
                "{name}: expected serde_json error"
            );
            let page = encode_page(&[header]);
            assert_corrupt(
                decode_packed_records(&page, &id, &schema, 1),
                "checkpoint invalid JSON encoding",
            );
        }
    }

    #[test]
    fn decode_packed_selected_keys_with_admit_inspects_stats_and_filters_in_single_pass() {
        use super::{BTreeSet, decode_packed_selected_keys_with_admit};
        let (id, schema, first) = fixture(2);
        let mut second = first.clone();
        second.sequence = 2;
        second.document.key = "second".into();
        second.document.vector = vec![3.0, 4.0];
        let mut third = first.clone();
        third.sequence = 3;
        third.document.key = "third".into();
        third.document.vector = vec![5.0, 6.0];

        let pages = encode_packed_pages(&id, &schema, 3, [&first, &second, &third]).unwrap();
        assert_eq!(pages.len(), 1);
        let payload = &pages[0].0;
        let selected: BTreeSet<&str> = [first.document.key.as_str(), "third"].into_iter().collect();

        let (decoded, observed_stats) = decode_packed_selected_keys_with_admit(
            payload,
            &id,
            &schema,
            3,
            &selected,
            |stats| -> std::result::Result<PackedRecordsStats, FormatError> { Ok(stats) },
        )
        .unwrap();
        assert_eq!(observed_stats.record_count, 3);
        assert!(observed_stats.header_bytes > 0);
        assert_eq!(decoded.len(), 2);
        assert_eq!(decoded[0].document.key, first.document.key);
        assert_eq!(decoded[1].document.key, "third");

        let denied = decode_packed_selected_keys_with_admit(
            payload,
            &id,
            &schema,
            3,
            &selected,
            |_| -> std::result::Result<(), FormatError> {
                Err(FormatError::Capacity("admit rejected".into()))
            },
        );
        assert!(matches!(denied, Err(FormatError::Capacity(_))));
    }
}
