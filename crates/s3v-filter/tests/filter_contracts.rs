use s3v_filter::{
    Filter, MAX_FILTER_DEPTH, MAX_FILTER_LIST_LEN, MAX_FILTER_NODES, MAX_ID_BYTES,
    MAX_METADATA_BYTES, is_finite_scalar, matches, validate_filter, validate_key,
};
use serde_json::{Number, Value, json};
use std::collections::BTreeMap;

fn eq() -> Filter {
    Filter::Eq {
        field: "field".into(),
        value: json!(1),
    }
}

fn nested_at_depth(depth: usize) -> Filter {
    let mut filter = eq();
    for _ in 1..depth {
        filter = Filter::And {
            filters: vec![filter],
        };
    }
    filter
}

fn assert_invalid(filter: &Filter, expected: &'static str) {
    let error = validate_filter(filter).expect_err("filter must be invalid");
    assert_eq!(error.as_str(), expected);
    assert_eq!(error.to_string(), expected);
    assert!(!error.to_string().starts_with("invalid input: "));
}

#[test]
fn wire_format_preserves_tag_layout_variants_and_unknown_field_rejection() {
    assert_eq!(MAX_FILTER_LIST_LEN, 64);
    for filter in [
        Filter::Eq {
            field: "rank".into(),
            value: json!(3),
        },
        Filter::NumericEq {
            field: "rank".into(),
            value: Number::from_f64(3.5).unwrap(),
        },
        Filter::Ne {
            field: "tier".into(),
            value: json!("free"),
        },
        Filter::NumericNe {
            field: "rank".into(),
            value: Number::from_f64(2.5).unwrap(),
        },
        Filter::Gt {
            field: "rank".into(),
            value: Number::from(1),
        },
        Filter::Gte {
            field: "rank".into(),
            value: Number::from_f64(1.5).unwrap(),
        },
        Filter::Lt {
            field: "rank".into(),
            value: Number::from(10),
        },
        Filter::Lte {
            field: "rank".into(),
            value: Number::from_f64(9.5).unwrap(),
        },
        Filter::In {
            field: "tier".into(),
            values: vec![json!("gold"), json!(1)],
        },
        Filter::Nin {
            field: "tier".into(),
            values: vec![json!("blocked"), Value::Null],
        },
        Filter::Exists {
            field: "tier".into(),
            exists: true,
        },
        Filter::And {
            filters: vec![eq(), nested_at_depth(2)],
        },
        Filter::Or {
            filters: vec![eq(), nested_at_depth(2)],
        },
    ] {
        let encoded = serde_json::to_value(&filter).unwrap();
        let expected = match filter {
            Filter::Eq { .. } => "eq",
            Filter::NumericEq { .. } => "numeric_eq",
            Filter::Ne { .. } => "ne",
            Filter::NumericNe { .. } => "numeric_ne",
            Filter::Gt { .. } => "gt",
            Filter::Gte { .. } => "gte",
            Filter::Lt { .. } => "lt",
            Filter::Lte { .. } => "lte",
            Filter::In { .. } => "in",
            Filter::Nin { .. } => "nin",
            Filter::Exists { .. } => "exists",
            Filter::And { .. } => "and",
            Filter::Or { .. } => "or",
        };
        assert_eq!(encoded["op"], json!(expected));
        assert_eq!(serde_json::from_value::<Filter>(encoded).unwrap(), filter);
    }
    assert_eq!(
        serde_json::to_string(&Filter::NumericEq {
            field: "rank".into(),
            value: Number::from_f64(1.5).unwrap(),
        })
        .unwrap(),
        r#"{"op":"numeric_eq","field":"rank","value":1.5}"#
    );
    assert_eq!(
        serde_json::to_string(&Filter::And {
            filters: vec![Filter::Or {
                filters: vec![eq()]
            }],
        })
        .unwrap(),
        r#"{"op":"and","filters":[{"op":"or","filters":[{"op":"eq","field":"field","value":1}]}]}"#
    );

    for invalid in [
        json!({"field":"rank","value":1}),
        json!({"op":"EQ","field":"rank","value":1}),
        json!({"op":"numericEq","field":"rank","value":1}),
        json!({"op":"eq","field":"rank","value":1,"extra":true}),
        json!({"op":"and","filters":[{"op":"eq","field":"rank","value":1,"extra":true}]}),
        json!({"op":"or","children":[]}),
        json!({"op":"numeric_eq","field":"rank","value":null}),
    ] {
        assert!(
            serde_json::from_value::<Filter>(invalid.clone()).is_err(),
            "invalid wire representation must fail: {invalid}"
        );
    }
}

#[test]
fn key_and_scalar_predicates_bound_document_and_filter_inputs() {
    assert_eq!(MAX_ID_BYTES, 256);
    for (key, valid) in [
        ("", false),
        ("a", true),
        ("A-9_", true),
        ("../x", false),
        ("a/b", false),
        ("a.b", false),
        ("é", false),
        ("a b", false),
        ("\0", false),
    ] {
        assert_eq!(validate_key(key).is_ok(), valid, "key {key:?}");
    }
    for length in [MAX_ID_BYTES - 1, MAX_ID_BYTES] {
        validate_key(&"a".repeat(length)).unwrap();
    }
    let error = validate_key(&"a".repeat(MAX_ID_BYTES + 1)).unwrap_err();
    assert_eq!(
        error.as_str(),
        "id must contain 1..=256 ASCII letters, digits, '_' or '-'"
    );
    for (value, expected) in [
        (Value::Null, true),
        (json!(true), true),
        (json!("text"), true),
        (json!(0), true),
        (json!(u64::MAX), true),
        (json!(1.5), true),
        (json!([1]), false),
        (json!({"nested":1}), false),
    ] {
        assert_eq!(is_finite_scalar(&value), expected, "value {value}");
    }

    for (length, valid) in [(MAX_METADATA_BYTES, true), (MAX_METADATA_BYTES + 1, false)] {
        let result = validate_filter(&Filter::Eq {
            field: "field".into(),
            value: json!("x".repeat(length)),
        });
        assert_eq!(result.is_ok(), valid, "scalar length {length}");
        if !valid {
            assert_eq!(result.unwrap_err().as_str(), "filter scalar too large");
        }
    }
}

#[test]
fn empty_compounds_and_invalid_leaves_report_raw_domain_reasons() {
    for filter in [
        Filter::And { filters: vec![] },
        Filter::Or { filters: vec![] },
    ] {
        assert_invalid(&filter, "filter boolean requires bounded nonempty children");
    }
    for (value, reason) in [
        (json!([]), "filter equality requires scalar"),
        (json!({}), "filter equality requires scalar"),
    ] {
        assert_invalid(
            &Filter::Eq {
                field: "field".into(),
                value,
            },
            reason,
        );
    }
    for filter in [
        Filter::Eq {
            field: "a.b".into(),
            value: json!(1),
        },
        Filter::NumericEq {
            field: "a/b".into(),
            value: Number::from(1),
        },
    ] {
        assert_invalid(
            &filter,
            "id must contain 1..=256 ASCII letters, digits, '_' or '-'",
        );
    }
    for compound in [
        Filter::And {
            filters: vec![eq()],
        },
        Filter::Or {
            filters: vec![eq()],
        },
    ] {
        validate_filter(&compound).unwrap();
    }
    validate_filter(&Filter::Eq {
        field: "field".into(),
        value: Value::Null,
    })
    .unwrap();
    validate_filter(&Filter::NumericEq {
        field: "field".into(),
        value: Number::from_f64(-0.0).unwrap(),
    })
    .unwrap();
}

#[test]
fn compound_depth_and_total_node_boundaries_are_unchanged() {
    assert_eq!((MAX_FILTER_DEPTH, MAX_FILTER_NODES), (8, 64));
    for depth in 1..=MAX_FILTER_DEPTH {
        validate_filter(&nested_at_depth(depth)).unwrap();
    }
    assert_invalid(
        &nested_at_depth(MAX_FILTER_DEPTH + 1),
        "filter exceeds depth or node limit",
    );
    for children in [MAX_FILTER_NODES - 2, MAX_FILTER_NODES - 1] {
        validate_filter(&Filter::And {
            filters: vec![eq(); children],
        })
        .unwrap();
        validate_filter(&Filter::Or {
            filters: vec![eq(); children],
        })
        .unwrap();
    }
    for filter in [
        Filter::And {
            filters: vec![eq(); MAX_FILTER_NODES],
        },
        Filter::And {
            filters: vec![eq(); MAX_FILTER_NODES + 1],
        },
    ] {
        assert_invalid(&filter, "filter boolean requires bounded nonempty children");
    }
}

#[test]
fn matching_distinguishes_missing_null_and_native_numeric_equality() {
    let metadata = BTreeMap::from([
        ("null".to_owned(), Value::Null),
        ("number".to_owned(), json!(1)),
    ]);
    for filter in [
        Filter::Eq {
            field: "missing".into(),
            value: Value::Null,
        },
        Filter::NumericEq {
            field: "missing".into(),
            value: Number::from(0),
        },
        Filter::NumericEq {
            field: "null".into(),
            value: Number::from(0),
        },
        Filter::Eq {
            field: "number".into(),
            value: json!(1.0),
        },
    ] {
        assert!(!matches(&filter, &metadata), "filter {filter:?}");
    }
    assert!(matches(
        &Filter::Eq {
            field: "null".into(),
            value: Value::Null,
        },
        &metadata
    ));
    assert!(matches(
        &eq(),
        &BTreeMap::from([("field".into(), json!(1))])
    ));

    let matching = Filter::Eq {
        field: "null".into(),
        value: Value::Null,
    };
    let missing = Filter::Eq {
        field: "missing".into(),
        value: Value::Null,
    };
    assert!(matches(
        &Filter::And {
            filters: vec![matching.clone(), matching.clone()],
        },
        &metadata
    ));
    assert!(!matches(
        &Filter::And {
            filters: vec![matching.clone(), missing.clone()],
        },
        &metadata
    ));
    assert!(matches(
        &Filter::Or {
            filters: vec![missing.clone(), matching.clone()],
        },
        &metadata
    ));
    assert!(!matches(
        &Filter::Or {
            filters: vec![missing.clone(), missing],
        },
        &metadata
    ));
    assert!(!matches(&eq(), &BTreeMap::new()));
}

#[test]
fn numeric_equality_preserves_integer_precision_and_half_open_float_bounds() {
    let two_to_64 = 18_446_744_073_709_551_616.0_f64;
    let below_two_to_64 = f64::from_bits(two_to_64.to_bits() - 1);
    assert_eq!(below_two_to_64 as u64, u64::MAX - 2_047);
    // A decimal halfway between adjacent f64s can round onto i64::MIN.
    // Construct the actual next float below it instead of that ambiguous decimal.
    assert_eq!(-9_223_372_036_854_776_832.0, i64::MIN as f64);
    let below_signed_min = f64::from_bits((i64::MIN as f64).to_bits() + 1);
    assert!(below_signed_min < i64::MIN as f64);
    for (name, left, right, expected) in [
        ("one", json!(1), json!(1.0), true),
        ("negative", json!(-1), json!(-1.0), true),
        ("signed_unsigned", json!(1i64), json!(1u64), true),
        (
            "signed_max_integer",
            json!(i64::MAX),
            json!(i64::MAX as u64),
            true,
        ),
        (
            "unsigned_max_integer",
            json!(u64::MAX),
            json!(u64::MAX),
            true,
        ),
        ("negative_zero_integer", json!(0), json!(-0.0), true),
        ("negative_zero_unsigned", json!(0u64), json!(-0.0), true),
        ("fractional", json!(1), json!(1.5), false),
        (
            "large_exact",
            json!(9_007_199_254_740_992u64),
            json!(9_007_199_254_740_992.0),
            true,
        ),
        (
            "large_adjacent",
            json!(9_007_199_254_740_993u64),
            json!(9_007_199_254_740_992.0),
            false,
        ),
        (
            "signed_max_rounded",
            json!(i64::MAX),
            json!(9_223_372_036_854_775_808.0),
            false,
        ),
        (
            "signed_min",
            json!(i64::MIN),
            json!(-9_223_372_036_854_775_808.0),
            true,
        ),
        (
            "below_signed_min",
            json!(i64::MIN),
            json!(below_signed_min),
            false,
        ),
        (
            "unsigned_max_rounded",
            json!(u64::MAX),
            json!(18_446_744_073_709_551_616.0),
            false,
        ),
        (
            "largest_float_below_unsigned_bound",
            json!(u64::MAX - 2_047),
            json!(below_two_to_64),
            true,
        ),
        (
            "large_unsigned_exact",
            json!(1u64 << 63),
            json!(9_223_372_036_854_775_808.0),
            true,
        ),
        ("negative_unsigned", json!(u64::MAX), json!(-1), false),
    ] {
        for (actual, wanted) in [(&left, &right), (&right, &left)] {
            let metadata = BTreeMap::from([("number".into(), actual.clone())]);
            let filter = Filter::NumericEq {
                field: "number".into(),
                value: wanted.as_number().unwrap().clone(),
            };
            validate_filter(&filter).unwrap();
            assert_eq!(matches(&filter, &metadata), expected, "{name}");
        }
    }
}

#[test]
fn invalid_or_nonfinite_json_numbers_are_rejected_before_validation() {
    for float in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(Number::from_f64(float).is_none());
        let encoded = json!({
            "op":"numeric_eq",
            "field":"number",
            "value": Number::from_f64(float),
        });
        assert!(serde_json::from_value::<Filter>(encoded).is_err());
    }
    for source in ["NaN", "Infinity", "-Infinity", "1e400"] {
        assert!(
            serde_json::from_str::<Value>(source).is_err(),
            "unsupported JSON number {source}"
        );
    }
}
