use s3v_format::{
    MAX_DIMENSION, MAX_METADATA_FIELDS, MAX_TEXT_BYTES, ValidationError, validate_document,
    validate_record, validate_schema, validate_vector,
};
use s3v_proto::{Document, FORMAT_VERSION, IndexSchema, Metric, VersionedDocument};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::error::Error as _;

fn schema(metric: Metric) -> IndexSchema {
    IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric,
    }
}

fn document(key: &str, vector: Vec<f32>) -> Document {
    Document {
        key: key.into(),
        vector,
        metadata: BTreeMap::new(),
        text: None,
    }
}

fn record(sequence: u64, document: Document) -> VersionedDocument {
    VersionedDocument { sequence, document }
}

fn assert_result(name: &str, result: Result<(), ValidationError>, expected: Option<&str>) {
    match (result, expected) {
        (Ok(()), None) => {}
        (Err(ValidationError::Invalid(reason)), Some(expected)) => {
            assert_eq!(reason, expected, "{name}");
        }
        (Ok(()), Some(expected)) => panic!("{name}: expected invalid input {expected:?}"),
        (Err(error), None) => panic!("{name}: expected success, got {error:?}"),
        (Err(error), Some(expected)) => {
            panic!("{name}: expected invalid input {expected:?}, got {error:?}");
        }
    }
}

#[test]
fn canonical_constants_preserve_public_bounds() {
    assert_eq!(MAX_DIMENSION, 4096usize);
    assert_eq!(MAX_TEXT_BYTES, 64 * 1024usize);
    assert_eq!(MAX_METADATA_FIELDS, 32usize);
}

#[test]
fn schema_validation_checks_version_then_dimension_bounds() {
    for (name, dimension, expected) in [
        ("minimum", 1, None),
        ("typical", 2, None),
        ("below_maximum", MAX_DIMENSION - 1, None),
        ("maximum", MAX_DIMENSION, None),
        ("zero", 0, Some("dimension must be 1..=4096")),
        (
            "above_maximum",
            MAX_DIMENSION + 1,
            Some("dimension must be 1..=4096"),
        ),
    ] {
        assert_result(
            name,
            validate_schema(&IndexSchema {
                dimension,
                ..schema(Metric::Cosine)
            }),
            expected,
        );
    }

    for version in [0, FORMAT_VERSION + 1, u32::MAX] {
        assert_result(
            "unsupported version",
            validate_schema(&IndexSchema {
                version,
                ..schema(Metric::Euclidean)
            }),
            Some("unsupported schema version"),
        );
    }
    assert_result(
        "version precedes dimension",
        validate_schema(&IndexSchema {
            version: FORMAT_VERSION + 1,
            dimension: 0,
            metric: Metric::Cosine,
        }),
        Some("unsupported schema version"),
    );
}

#[test]
fn vector_validation_preserves_dimension_float_and_norm_rules() {
    for (name, metric, vector, expected) in [
        ("typical", Metric::Cosine, vec![1., 2.], None),
        (
            "empty",
            Metric::Cosine,
            vec![],
            Some("vector dimension mismatch"),
        ),
        (
            "short",
            Metric::Cosine,
            vec![1.],
            Some("vector dimension mismatch"),
        ),
        (
            "long",
            Metric::Cosine,
            vec![1., 2., 3.],
            Some("vector dimension mismatch"),
        ),
        (
            "zero_cosine",
            Metric::Cosine,
            vec![0., -0.],
            Some("cosine vector must have nonzero norm"),
        ),
        ("zero_euclidean", Metric::Euclidean, vec![0., -0.], None),
        (
            "tiny_finite",
            Metric::Cosine,
            vec![f32::from_bits(1), 0.],
            None,
        ),
        (
            "large_finite",
            Metric::Cosine,
            vec![f32::MAX, f32::MAX],
            None,
        ),
        (
            "nan",
            Metric::Cosine,
            vec![f32::NAN, 1.],
            Some("vector must be finite"),
        ),
        (
            "positive_infinity",
            Metric::Cosine,
            vec![f32::INFINITY, 1.],
            Some("vector must be finite"),
        ),
        (
            "negative_infinity",
            Metric::Cosine,
            vec![1., f32::NEG_INFINITY],
            Some("vector must be finite"),
        ),
        (
            "dimension_precedes_float",
            Metric::Cosine,
            vec![f32::NAN],
            Some("vector dimension mismatch"),
        ),
    ] {
        assert_result(name, validate_vector(&schema(metric), &vector), expected);
    }

    let mut maximum = vec![0.; MAX_DIMENSION];
    maximum[MAX_DIMENSION - 1] = 1.;
    assert_result(
        "maximum dimension",
        validate_vector(
            &IndexSchema {
                dimension: MAX_DIMENSION,
                ..schema(Metric::Cosine)
            },
            &maximum,
        ),
        None,
    );
    assert_result(
        "schema before vector",
        validate_vector(
            &IndexSchema {
                dimension: 0,
                ..schema(Metric::Euclidean)
            },
            &[],
        ),
        Some("dimension must be 1..=4096"),
    );
}

#[test]
fn document_validation_accepts_minimal_and_typical_values() {
    let mut typical = document("A-9_", vec![1., 0.]);
    typical.text = Some(String::new());
    typical.metadata = BTreeMap::from([
        ("null".into(), json!(null)),
        ("bool".into(), json!(true)),
        ("integer".into(), json!(i64::MIN)),
        ("unsigned".into(), json!(u64::MAX)),
        ("float".into(), json!(4.25)),
        ("string".into(), json!("four")),
    ]);

    for (name, document, metric) in [
        ("minimal", document("a", vec![1., 0.]), Metric::Cosine),
        ("typical", typical, Metric::Cosine),
        (
            "maximum_key",
            document(&"a".repeat(256), vec![0., 0.]),
            Metric::Euclidean,
        ),
    ] {
        assert_result(name, validate_document(&schema(metric), &document), None);
    }
}

#[test]
fn document_validation_reuses_path_safe_key_rules() {
    for (name, key) in [
        ("empty", ""),
        ("relative_path", "../x"),
        ("slash", "a/b"),
        ("dot", "a.b"),
        ("non_ascii", "é"),
        ("space", "a b"),
        ("backslash", "a\\b"),
        ("newline", "a\nb"),
        ("too_long", &"a".repeat(257)),
    ] {
        assert_result(
            name,
            validate_document(&schema(Metric::Cosine), &document(key, vec![1., 0.])),
            Some("id must contain 1..=256 ASCII letters, digits, '_' or '-'"),
        );
    }

    for (name, field) in [
        ("empty_metadata_key", ""),
        ("metadata_path", "a/b"),
        ("metadata_key_too_long", &"a".repeat(257)),
    ] {
        let mut document = document("a", vec![1., 0.]);
        document.metadata.insert(field.into(), json!(1));
        assert_result(
            name,
            validate_document(&schema(Metric::Cosine), &document),
            Some("id must contain 1..=256 ASCII letters, digits, '_' or '-'"),
        );
    }
}

#[test]
fn document_validation_enforces_text_byte_boundaries() {
    for (name, length, expected) in [
        ("below_limit", MAX_TEXT_BYTES - 1, None),
        ("at_limit", MAX_TEXT_BYTES, None),
        (
            "above_limit",
            MAX_TEXT_BYTES + 1,
            Some("text exceeds 64 KiB"),
        ),
    ] {
        let mut document = document("a", vec![1., 0.]);
        document.text = Some("t".repeat(length));
        assert_result(
            name,
            validate_document(&schema(Metric::Cosine), &document),
            expected,
        );
    }

    let mut unicode = document("a", vec![1., 0.]);
    unicode.text = Some("é".repeat(MAX_TEXT_BYTES / 2));
    assert_eq!(unicode.text.as_ref().unwrap().len(), MAX_TEXT_BYTES);
    assert_result(
        "utf8_at_limit",
        validate_document(&schema(Metric::Cosine), &unicode),
        None,
    );
    unicode.text.as_mut().unwrap().push('a');
    assert_result(
        "utf8_above_limit",
        validate_document(&schema(Metric::Cosine), &unicode),
        Some("text exceeds 64 KiB"),
    );
}

#[test]
fn document_validation_enforces_metadata_field_and_scalar_bounds() {
    for count in [31, MAX_METADATA_FIELDS] {
        let mut document = document("a", vec![1., 0.]);
        document.metadata = (0..count)
            .map(|i| (format!("field{i}"), json!(i)))
            .collect();
        assert_result(
            "metadata count at or below limit",
            validate_document(&schema(Metric::Cosine), &document),
            None,
        );
    }

    let mut too_many = document("a", vec![1., 0.]);
    too_many.metadata = (0..MAX_METADATA_FIELDS + 1)
        .map(|i| (format!("field{i}"), json!(i)))
        .collect();
    assert_result(
        "metadata count above limit",
        validate_document(&schema(Metric::Cosine), &too_many),
        Some("metadata exceeds 32 fields"),
    );

    for (name, value) in [
        ("array", json!([1])),
        ("empty_array", json!([])),
        ("object", json!({"x": 1})),
        ("empty_object", json!({})),
    ] {
        let mut document = document("a", vec![1., 0.]);
        document.metadata.insert("field".into(), value);
        assert_result(
            name,
            validate_document(&schema(Metric::Cosine), &document),
            Some("metadata values must be finite JSON scalars"),
        );
    }
}

#[test]
fn document_validation_separates_raw_and_encoded_metadata_bounds() {
    // The encoded object {"field":"..."} adds 12 bytes of key/quote punctuation.
    for (name, length, expected) in [
        ("below_encoded_limit", 16 * 1024 - 13, None),
        ("at_encoded_limit", 16 * 1024 - 12, None),
        (
            "above_encoded_limit",
            16 * 1024 - 11,
            Some("metadata exceeds 16 KiB encoded"),
        ),
        (
            "at_raw_limit",
            16 * 1024,
            Some("metadata exceeds 16 KiB encoded"),
        ),
        (
            "above_raw_limit",
            16 * 1024 + 1,
            Some("metadata scalar too large"),
        ),
    ] {
        let mut document = document("a", vec![1., 0.]);
        document
            .metadata
            .insert("field".into(), json!("a".repeat(length)));
        assert_result(
            name,
            validate_document(&schema(Metric::Cosine), &document),
            expected,
        );
    }

    let mut escaped = document("a", vec![1., 0.]);
    escaped
        .metadata
        .insert("field".into(), json!("\n".repeat(8192)));
    assert_result(
        "escaped_json_has_separate_limit",
        validate_document(&schema(Metric::Cosine), &escaped),
        Some("metadata exceeds 16 KiB encoded"),
    );
}

#[test]
fn document_validation_preserves_failure_order() {
    let mut key_before_schema = document("", vec![f32::NAN]);
    key_before_schema.text = Some("t".repeat(MAX_TEXT_BYTES + 1));
    assert_result(
        "key before schema",
        validate_document(
            &IndexSchema {
                version: FORMAT_VERSION + 1,
                dimension: 0,
                metric: Metric::Cosine,
            },
            &key_before_schema,
        ),
        Some("id must contain 1..=256 ASCII letters, digits, '_' or '-'"),
    );

    let mut schema_before_text = document("a", vec![0., 0.]);
    schema_before_text.text = Some("t".repeat(MAX_TEXT_BYTES + 1));
    assert_result(
        "schema before text and norm",
        validate_document(
            &IndexSchema {
                version: FORMAT_VERSION + 1,
                dimension: 2,
                metric: Metric::Cosine,
            },
            &schema_before_text,
        ),
        Some("unsupported schema version"),
    );

    let mut vector_before_text = document("a", vec![f32::NAN]);
    vector_before_text.text = Some("t".repeat(MAX_TEXT_BYTES + 1));
    assert_result(
        "dimension before text and float",
        validate_document(&schema(Metric::Cosine), &vector_before_text),
        Some("vector dimension mismatch"),
    );

    let mut text_before_count = document("a", vec![1., 0.]);
    text_before_count.text = Some("t".repeat(MAX_TEXT_BYTES + 1));
    text_before_count.metadata = (0..MAX_METADATA_FIELDS + 1)
        .map(|i| (format!("field{i}"), json!(i)))
        .collect();
    assert_result(
        "text before metadata count",
        validate_document(&schema(Metric::Cosine), &text_before_count),
        Some("text exceeds 64 KiB"),
    );

    let mut count_before_entry = document("a", vec![1., 0.]);
    count_before_entry.metadata = (0..MAX_METADATA_FIELDS + 1)
        .map(|i| (format!("field{i}"), json!([i])))
        .collect();
    assert_result(
        "count before metadata entries",
        validate_document(&schema(Metric::Cosine), &count_before_entry),
        Some("metadata exceeds 32 fields"),
    );

    let mut key_before_value = document("a", vec![1., 0.]);
    key_before_value.metadata.insert("!".into(), json!([1]));
    assert_result(
        "metadata key before scalar",
        validate_document(&schema(Metric::Cosine), &key_before_value),
        Some("id must contain 1..=256 ASCII letters, digits, '_' or '-'"),
    );
}

#[test]
fn record_validation_checks_sequence_before_document() {
    for (name, schema, cursor, record, expected) in [
        (
            "at_cursor",
            schema(Metric::Cosine),
            1,
            record(1, document("a", vec![1., 0.])),
            None,
        ),
        (
            "below_cursor",
            schema(Metric::Cosine),
            u64::MAX,
            record(1, document("a", vec![1., 0.])),
            None,
        ),
        (
            "maximum_at_cursor",
            schema(Metric::Cosine),
            u64::MAX,
            record(u64::MAX, document("a", vec![1., 0.])),
            None,
        ),
        (
            "zero_sequence",
            schema(Metric::Cosine),
            1,
            record(0, document("", vec![])),
            Some("canonical record sequence exceeds checkpoint cursor"),
        ),
        (
            "zero_cursor",
            schema(Metric::Cosine),
            0,
            record(1, document("", vec![])),
            Some("canonical record sequence exceeds checkpoint cursor"),
        ),
        (
            "above_cursor",
            schema(Metric::Cosine),
            1,
            record(2, document("", vec![])),
            Some("canonical record sequence exceeds checkpoint cursor"),
        ),
        (
            "sequence_before_schema",
            IndexSchema {
                version: FORMAT_VERSION + 1,
                ..schema(Metric::Cosine)
            },
            1,
            record(2, document("", vec![])),
            Some("canonical record sequence exceeds checkpoint cursor"),
        ),
        (
            "document_after_sequence",
            schema(Metric::Cosine),
            1,
            record(1, document("", vec![])),
            Some("id must contain 1..=256 ASCII letters, digits, '_' or '-'"),
        ),
        (
            "schema_after_valid_sequence",
            IndexSchema {
                version: FORMAT_VERSION + 1,
                ..schema(Metric::Cosine)
            },
            1,
            record(1, document("", vec![])),
            Some("id must contain 1..=256 ASCII letters, digits, '_' or '-'"),
        ),
    ] {
        assert_result(name, validate_record(&schema, cursor, &record), expected);
    }
}

#[test]
fn error_variants_retain_raw_reason_and_original_json_source() {
    let error = ValidationError::Invalid("dimension must be 1..=4096".into());
    assert_eq!(error.to_string(), "dimension must be 1..=4096");
    assert!(error.source().is_none());

    let original = serde_json::from_str::<Value>("{").unwrap_err();
    let expected_display = original.to_string();
    let expected_line = original.line();
    let expected_column = original.column();
    let expected_category = original.classify();
    let error = ValidationError::from(original);
    assert_eq!(error.to_string(), expected_display);
    assert!(error.source().is_some());
    match error {
        ValidationError::Json(source) => {
            assert_eq!(source.to_string(), expected_display);
            assert_eq!(source.line(), expected_line);
            assert_eq!(source.column(), expected_column);
            assert_eq!(source.classify(), expected_category);
        }
        other => panic!("expected JSON source, got {other:?}"),
    }
}

#[test]
fn counted_json_bytes_match_canonical_utf8_and_escaping() {
    let value = json!({
        "nested": [[null, false, -0.0], {"quoted": "a\"b\n\t\\c", "unicode":"λ🙂"}],
        "large": u64::MAX,
    });
    assert_eq!(
        s3v_format::json_encoded_len(&value).unwrap(),
        serde_json::to_vec(&value).unwrap().len()
    );
}
