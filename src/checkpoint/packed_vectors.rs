use super::*;

#[cfg(test)]
pub(super) fn encode_pages<'a>(
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    records: impl IntoIterator<Item = &'a VersionedDocument>,
) -> Result<Vec<(Bytes, RecordPageRange)>> {
    s3v_format::checkpoint::encode_packed_pages(id, schema, cursor, records).map_err(Error::from)
}

pub(super) fn encode_pages_with_limit<'a>(
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    records: impl IntoIterator<Item = &'a VersionedDocument>,
    max_page_bytes: usize,
) -> Result<Vec<(Bytes, RecordPageRange)>> {
    s3v_format::checkpoint::encode_packed_pages_with_limit(
        id,
        schema,
        cursor,
        records,
        max_page_bytes,
    )
    .map_err(Error::from)
}

pub(super) fn encode_pages_emitting<'a>(
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    records: impl IntoIterator<Item = &'a VersionedDocument>,
    emit: impl FnMut(Bytes, RecordPageRange) -> Result<()>,
) -> Result<()> {
    s3v_format::checkpoint::encode_packed_pages_with_limit_and_emit(
        id,
        schema,
        cursor,
        records,
        MAX_BATCH_BYTES,
        emit,
    )
}

pub(super) fn inspect_packed_records(
    payload: &[u8],
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
) -> Result<s3v_format::checkpoint::PackedRecordsStats> {
    s3v_format::checkpoint::inspect_packed_records(payload, id, schema, cursor).map_err(Error::from)
}

pub(super) fn decode_packed_records(
    payload: &[u8],
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
) -> Result<Vec<VersionedDocument>> {
    s3v_format::checkpoint::decode_packed_records(payload, id, schema, cursor).map_err(Error::from)
}

pub(super) fn decode_packed_selected_keys(
    payload: &[u8],
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    selected_keys: &std::collections::BTreeSet<&str>,
) -> Result<Vec<VersionedDocument>> {
    s3v_format::checkpoint::decode_packed_selected_keys(payload, id, schema, cursor, selected_keys)
        .map_err(Error::from)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Document, Metric};

    #[test]
    fn packed_pages_preserve_float_bits_and_reject_truncation() {
        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 4,
            metric: Metric::Euclidean,
        };
        let record = VersionedDocument {
            sequence: 1,
            document: Document {
                key: "key".into(),
                text: Some("example".into()),
                metadata: BTreeMap::from([("tag".into(), serde_json::json!("x"))]),
                vector: vec![0.0, -0.0, f32::MAX, f32::from_bits(1)],
            },
        };
        let pages = encode_pages(&id, &schema, 2, [&record]).unwrap();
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
        assert!(decode_packed_records(&page[..page.len() - 1], &id, &schema, 2).is_err());
        assert!(decode_packed_records(page, &id, &schema, 3).is_err());
    }

    #[test]
    fn packed_page_limit_keeps_complete_records_and_ranges() {
        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let first = VersionedDocument {
            sequence: 1,
            document: Document {
                key: "first".into(),
                text: None,
                metadata: BTreeMap::new(),
                vector: vec![1.0, 2.0],
            },
        };
        let mut second = first.clone();
        second.sequence = 2;
        second.document.key = "other".into();
        let defaults = encode_pages(&id, &schema, 2, [&first, &second]).unwrap();
        assert_eq!(defaults.len(), 1);
        let limit = encode_pages(&id, &schema, 2, [&first]).unwrap()[0].0.len();
        let split = encode_pages_with_limit(&id, &schema, 2, [&first, &second], limit).unwrap();
        assert_eq!(split.len(), 2);
        for ((payload, range), record) in split.iter().zip([&first, &second]) {
            assert_eq!(payload.len(), limit);
            assert_eq!(range.first(), record.document.key);
            assert_eq!(range.last(), record.document.key);
            assert_eq!(range.plaintext_bytes(), limit as u64);
            assert_eq!(
                decode_packed_records(payload, &id, &schema, 2).unwrap(),
                std::slice::from_ref(record)
            );
        }
        assert!(matches!(
            encode_pages_with_limit(&id, &schema, 2, [&first], limit - 1),
            Err(Error::Capacity(_))
        ));
        for invalid in [0, MAX_BATCH_BYTES + 1] {
            assert!(matches!(
                encode_pages_with_limit(&id, &schema, 2, [&first], invalid),
                Err(Error::Invalid(_))
            ));
        }
    }
}
