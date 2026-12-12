use std::collections::BTreeMap;
use std::fmt::Debug;

use s3v_ingest::{IngestError, prepare_batch, validate_mutations};
use s3v_proto::{
    Document, FORMAT_VERSION, IndexId, IndexSchema, MAX_BATCH_BYTES, MAX_MUTATIONS, Metric,
    Mutation, WalBatch,
};
use serde_json::{Number, Value, json};
use sha2::{Digest, Sha256};

const INVALID_KEY_REASON: &str = "id must contain 1..=256 ASCII letters, digits, '_' or '-'";

fn id() -> IndexId {
    IndexId {
        tenant: "tenant-a".into(),
        index: "index-a".into(),
    }
}

fn schema(dimension: usize) -> IndexSchema {
    IndexSchema {
        version: FORMAT_VERSION,
        dimension,
        metric: Metric::Euclidean,
    }
}

fn delete(key: &str) -> Mutation {
    Mutation::Delete { key: key.into() }
}

fn upsert(document: Document) -> Mutation {
    Mutation::Upsert { document }
}

fn document(key: &str, vector: Vec<f32>) -> Document {
    Document {
        key: key.into(),
        vector,
        metadata: BTreeMap::new(),
        text: None,
    }
}

fn assert_invalid<T: Debug>(result: Result<T, IngestError>, expected: &str) {
    match result {
        Err(IngestError::Invalid(actual)) => {
            assert_eq!(actual, expected);
            assert_eq!(IngestError::Invalid(actual).to_string(), expected);
        }
        other => panic!("expected invalid input {expected:?}, got {other:?}"),
    }
}

#[test]
fn prepare_batch_preserves_exact_upsert_delete_json_and_digest() {
    let original = vec![
        upsert(Document {
            key: "doc-1".into(),
            vector: vec![1.0, -0.0, 3.5],
            metadata: BTreeMap::from([
                ("active".into(), json!(true)),
                ("note".into(), json!("hello\nworld")),
                ("rank".into(), json!(7)),
            ]),
            text: Some("snapshot".into()),
        }),
        delete("doc-1"),
    ];
    let expected = concat!(
        r#"{"format_version":1,"index":{"tenant":"tenant-a","index":"index-a"},"#,
        r#""schema_version":1,"request_id":"request-1","mutations":["#,
        r#"{"op":"upsert","document":{"key":"doc-1","vector":[1.0,-0.0,3.5],"#,
        r#""metadata":{"active":true,"note":"hello\nworld","rank":7},"text":"snapshot"}},"#,
        r#"{"op":"delete","key":"doc-1"}]}"#
    );
    let expected_digest = "b8cbe1dfc83615238a82ceb754745de0417688577549471adcffd7958e645d9b";

    let prepared = prepare_batch(&id(), &schema(3), "request-1", original).unwrap();
    let (batch, payload, digest) = prepared.into_parts();

    assert_eq!(payload.len(), 299);
    assert_eq!(payload, expected.as_bytes());
    assert_eq!(digest, expected_digest);
    assert_eq!(
        digest,
        s3v_format::encode_hex_lower(&Sha256::digest(&payload))
    );
    assert_eq!(batch.format_version, FORMAT_VERSION);
    assert_eq!(batch.index, id());
    assert_eq!(batch.schema_version, FORMAT_VERSION);
    assert_eq!(batch.request_id, "request-1");
    let decoded: WalBatch = serde_json::from_slice(&payload).unwrap();
    assert_eq!(decoded, batch);
    assert_eq!(decoded.mutations.len(), 2);
}

#[test]
fn prepare_batch_keeps_ordered_duplicate_mutations_without_coalescing() {
    let mutations = vec![delete("key-1"), delete("key-1")];
    let expected = concat!(
        r#"{"format_version":1,"index":{"tenant":"tenant-a","index":"index-a"},"#,
        r#""schema_version":1,"request_id":"request-1","mutations":["#,
        r#"{"op":"delete","key":"key-1"},{"op":"delete","key":"key-1"}]}"#
    );

    let (batch, payload, digest) = prepare_batch(&id(), &schema(1), "request-1", mutations.clone())
        .unwrap()
        .into_parts();

    assert_eq!(payload.len(), 186);
    assert_eq!(payload, expected.as_bytes());
    assert_eq!(
        digest,
        "500e5e07c7c25b07ec45b2bbac02a02a28b8d1ff5cace5274d51f66d4ef04830"
    );
    assert_eq!(batch.mutations, mutations);

    let mixed = vec![
        upsert(document("key-1", vec![1.0])),
        upsert(document("key-1", vec![2.0])),
        delete("key-1"),
        upsert(document("key-1", vec![3.0])),
    ];
    let (batch, _, _) = prepare_batch(&id(), &schema(1), "request-2", mixed.clone())
        .unwrap()
        .into_parts();
    assert_eq!(batch.mutations, mixed);
}

#[test]
fn prepare_batch_round_trips_binary_text_metadata_and_float_edges() {
    let vector = vec![f32::MIN, -0.0, f32::from_bits(1), f32::MAX];
    let largest_float: Number = serde_json::from_str("1.7976931348623157e308").unwrap();
    let original = document("document-binary", vector.clone());
    let text = "line one\nnul:\0 tab:\t snowman:\u{2603}";
    let expected_document = Document {
        metadata: BTreeMap::from([
            ("i64_min".into(), Value::Number(Number::from(i64::MIN))),
            ("largest_float".into(), Value::Number(largest_float.clone())),
            ("negative_zero".into(), json!(-0.0)),
            ("u64_max".into(), Value::Number(Number::from(u64::MAX))),
        ]),
        text: Some(text.into()),
        ..original
    };

    let (batch, payload, _) = prepare_batch(
        &id(),
        &schema(4),
        "request-floats",
        vec![upsert(expected_document.clone())],
    )
    .unwrap()
    .into_parts();
    let decoded: WalBatch = serde_json::from_slice(&payload).unwrap();
    assert_eq!(decoded, batch);

    let Mutation::Upsert { document: actual } = &decoded.mutations[0] else {
        panic!("expected upsert");
    };
    assert_eq!(actual, &expected_document);
    assert_eq!(actual.text.as_deref(), Some(text));
    assert_eq!(
        actual
            .vector
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        vector.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(actual.metadata["u64_max"], json!(u64::MAX));
    assert_eq!(actual.metadata["i64_min"], json!(i64::MIN));
    assert_eq!(actual.metadata["largest_float"].as_f64(), Some(f64::MAX));

    let json = String::from_utf8(payload).unwrap();
    assert!(json.contains("\"u64_max\":18446744073709551615"));
    assert!(json.contains("\"i64_min\":-9223372036854775808"));
    assert!(json.contains(&format!(
        "\"largest_float\":{}",
        serde_json::to_string(&largest_float).unwrap()
    )));
}

#[test]
fn validate_mutations_checks_schema_before_batch_count() {
    let mut unsupported = schema(1);
    unsupported.version = FORMAT_VERSION + 1;
    assert_invalid(
        validate_mutations(&unsupported, &[]),
        "unsupported schema version",
    );
    assert_invalid(
        validate_mutations(&schema(0), &[delete("key")]),
        "dimension must be 1..=4096",
    );
}

#[test]
fn validate_mutations_enforces_original_count_boundaries() {
    for count in [1, MAX_MUTATIONS - 1, MAX_MUTATIONS] {
        let mutations = vec![delete("key"); count];
        validate_mutations(&schema(1), &mutations).unwrap();
    }
    for count in [0, MAX_MUTATIONS + 1] {
        let mutations = vec![delete("key"); count];
        assert_invalid(
            validate_mutations(&schema(1), &mutations),
            "batch must have 1..=256 mutations",
        );
    }
}

#[test]
fn validate_mutations_forwards_raw_document_and_key_reasons() {
    assert_invalid(
        validate_mutations(&schema(1), &[delete("")]),
        INVALID_KEY_REASON,
    );
    assert_invalid(
        validate_mutations(
            &schema(1),
            &[delete("key"), upsert(document("next", vec![1.0, 2.0]))],
        ),
        "vector dimension mismatch",
    );
    assert_invalid(
        validate_mutations(
            &schema(1),
            &[delete("key"), upsert(document("bad/key", vec![1.0]))],
        ),
        INVALID_KEY_REASON,
    );
}

#[test]
fn validate_mutations_rejects_each_nonfinite_vector_value() {
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_invalid(
            validate_mutations(&schema(1), &[upsert(document("key", vec![value]))]),
            "vector must be finite",
        );
    }
}

#[test]
fn validate_mutations_rejects_encoded_mutation_list_over_one_mib() {
    let document = Document {
        text: Some("t".repeat(64 * 1024)),
        ..document("key", vec![1.0])
    };
    let mutations = vec![upsert(document); 17];
    assert!(serde_json::to_vec(&mutations).unwrap().len() > MAX_BATCH_BYTES);
    assert_invalid(
        validate_mutations(&schema(1), &mutations),
        "mutations exceed 1 MiB encoded",
    );
    assert_invalid(
        prepare_batch(&id(), &schema(1), "request", mutations),
        "mutations exceed 1 MiB encoded",
    );
}

#[test]
fn prepare_batch_rejects_wal_wrapper_that_crosses_batch_limit() {
    let mut mutations: Vec<_> = (0..16)
        .map(|index| {
            let text_len = if index < 15 { 64 * 1024 } else { 0 };
            upsert(Document {
                text: Some("t".repeat(text_len)),
                ..document(&format!("document-{index}"), vec![1.0])
            })
        })
        .collect();
    let unpadded_len = serde_json::to_vec(&mutations).unwrap().len();
    let final_text_len = MAX_BATCH_BYTES - 1 - unpadded_len;
    assert!(final_text_len <= 64 * 1024);
    let Mutation::Upsert { document } = &mut mutations[15] else {
        panic!("expected upsert");
    };
    document.text = Some("t".repeat(final_text_len));
    assert_eq!(
        serde_json::to_vec(&mutations).unwrap().len(),
        MAX_BATCH_BYTES - 1
    );
    validate_mutations(&schema(1), &mutations).unwrap();

    assert_invalid(
        prepare_batch(&id(), &schema(1), "request-limit", mutations),
        "serialized WAL exceeds batch limit",
    );
}

#[test]
fn ingest_error_retains_the_underlying_serde_json_error() {
    let json_error = serde_json::from_slice::<Value>(b"{").unwrap_err();
    let expected_line = json_error.line();
    let expected_column = json_error.column();
    let error = IngestError::from(s3v_format::ValidationError::Json(json_error));
    match error {
        IngestError::Json(error) => {
            assert_eq!(error.line(), expected_line);
            assert_eq!(error.column(), expected_column);
        }
        other => panic!("expected JSON error, got {other:?}"),
    }
}

#[test]
#[ignore = "bounded WAL preparation timing"]
fn timed_wal_preparation() {
    use std::{hint::black_box, time::Instant};
    let schema = schema(128);
    let id = id();
    for n in [4, 128] {
        let mutations: Vec<_> = (0..n)
            .map(|row| {
                upsert(document(
                    &format!("row-{row}"),
                    (0..128).map(|d| (d * 3 + row) as f32 / 37.0).collect(),
                ))
            })
            .collect();
        let (_, expected, digest) = prepare_batch(&id, &schema, "prepare", mutations.clone())
            .unwrap()
            .into_parts();
        let mut per_batch = Vec::new();
        for _ in 0..9 {
            let count = 8192 / n;
            // Construct inputs outside the timer. Each owned batch follows the normal API.
            let inputs = vec![mutations.clone(); count];
            let start = Instant::now();
            for input in inputs {
                let prepared = prepare_batch(&id, &schema, "prepare", black_box(input)).unwrap();
                let (_, bytes, actual) = prepared.into_parts();
                assert_eq!(bytes.len(), expected.len());
                assert_eq!(actual, digest);
            }
            per_batch.push(start.elapsed().as_nanos() / count as u128);
        }
        per_batch.sort_unstable();
        println!(
            "wal_prepare vectors={n} bytes={} sha256={digest} blocks=9 median_ns={} min_ns={} max_ns={}",
            expected.len(),
            per_batch[4],
            per_batch[0],
            per_batch[8]
        );
    }
}
