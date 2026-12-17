use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{cmp::Ordering, collections::BTreeMap, fmt};

pub const MAX_ID_BYTES: usize = 256;
pub const MAX_METADATA_BYTES: usize = 16 * 1024;
pub const MAX_FILTER_DEPTH: usize = 8;
pub const MAX_FILTER_NODES: usize = 64;
pub const MAX_FILTER_LIST_LEN: usize = 64;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Filter {
    Eq {
        field: String,
        value: Value,
    },
    /// Numeric equality for adapters whose contract equates integer and float encodings.
    NumericEq {
        field: String,
        value: serde_json::Number,
    },
    Ne {
        field: String,
        value: Value,
    },
    NumericNe {
        field: String,
        value: serde_json::Number,
    },
    Gt {
        field: String,
        value: serde_json::Number,
    },
    Gte {
        field: String,
        value: serde_json::Number,
    },
    Lt {
        field: String,
        value: serde_json::Number,
    },
    Lte {
        field: String,
        value: serde_json::Number,
    },
    In {
        field: String,
        values: Vec<Value>,
    },
    Nin {
        field: String,
        values: Vec<Value>,
    },
    Exists {
        field: String,
        exists: bool,
    },
    And {
        filters: Vec<Filter>,
    },
    Or {
        filters: Vec<Filter>,
    },
}

/// Raw domain-validation reason, without the API's `invalid input: ` prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValidationError(&'static str);

impl ValidationError {
    pub const fn as_str(self) -> &'static str {
        self.0
    }
}

impl fmt::Display for ValidationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.0)
    }
}

impl std::error::Error for ValidationError {}

fn invalid(message: &'static str) -> ValidationError {
    ValidationError(message)
}

/// Resource, request, document and metadata-field keys share this predicate.
pub fn validate_key(key: &str) -> Result<(), ValidationError> {
    if key.is_empty()
        || key.len() > MAX_ID_BYTES
        || !key
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(invalid(
            "id must contain 1..=256 ASCII letters, digits, '_' or '-'",
        ));
    }
    Ok(())
}

/// Document metadata and ordinary filter equality share scalar admissibility.
pub fn is_finite_scalar(value: &Value) -> bool {
    match value {
        Value::Null | Value::Bool(_) | Value::String(_) => true,
        Value::Number(n) => n.as_f64().is_some_and(f64::is_finite),
        Value::Array(_) | Value::Object(_) => false,
    }
}

fn validate_scalar(value: &Value, scalar_reason: &'static str) -> Result<(), ValidationError> {
    if !is_finite_scalar(value) {
        return Err(invalid(scalar_reason));
    }
    if value.as_str().is_some_and(|v| v.len() > MAX_METADATA_BYTES) {
        return Err(invalid("filter scalar too large"));
    }
    Ok(())
}

fn validate_finite_number(value: &serde_json::Number) -> Result<(), ValidationError> {
    if value.as_f64().is_none_or(|number| !number.is_finite()) {
        return Err(invalid("numeric filter requires finite value"));
    }
    Ok(())
}

pub fn validate_filter(filter: &Filter) -> Result<(), ValidationError> {
    let mut stack = vec![(filter, 1usize)];
    let mut nodes = 0;
    while let Some((filter, depth)) = stack.pop() {
        nodes += 1;
        if nodes > MAX_FILTER_NODES || depth > MAX_FILTER_DEPTH {
            return Err(invalid("filter exceeds depth or node limit"));
        }
        match filter {
            Filter::Eq { field, value } | Filter::Ne { field, value } => {
                validate_key(field)?;
                validate_scalar(value, "filter equality requires scalar")?;
            }
            Filter::NumericEq { field, value }
            | Filter::NumericNe { field, value }
            | Filter::Gt { field, value }
            | Filter::Gte { field, value }
            | Filter::Lt { field, value }
            | Filter::Lte { field, value } => {
                validate_key(field)?;
                validate_finite_number(value)?;
            }
            Filter::In { field, values } | Filter::Nin { field, values } => {
                validate_key(field)?;
                if values.is_empty() || values.len() > MAX_FILTER_LIST_LEN {
                    return Err(invalid("filter list requires bounded nonempty scalars"));
                }
                for value in values {
                    validate_scalar(value, "filter list requires scalars")?;
                }
            }
            Filter::Exists { field, .. } => {
                validate_key(field)?;
            }
            Filter::And { filters } | Filter::Or { filters } => {
                if filters.is_empty()
                    || filters.len() > MAX_FILTER_NODES
                    || nodes + stack.len() + filters.len() > MAX_FILTER_NODES
                {
                    return Err(invalid("filter boolean requires bounded nonempty children"));
                }
                stack.extend(filters.iter().map(|f| (f, depth + 1)));
            }
        }
    }
    Ok(())
}

fn leaf_field(filter: &Filter) -> Option<&str> {
    match filter {
        Filter::Eq { field, .. }
        | Filter::NumericEq { field, .. }
        | Filter::Ne { field, .. }
        | Filter::NumericNe { field, .. }
        | Filter::Gt { field, .. }
        | Filter::Gte { field, .. }
        | Filter::Lt { field, .. }
        | Filter::Lte { field, .. }
        | Filter::In { field, .. }
        | Filter::Nin { field, .. }
        | Filter::Exists { field, .. } => Some(field),
        Filter::And { .. } | Filter::Or { .. } => None,
    }
}

/// Evaluate a leaf filter against one optional field value.
///
/// Returns `None` for compound `And` / `Or` filters, and `Some(bool)` for
/// every leaf filter variant with exact parity to [`matches`].
pub fn matches_field_value(filter: &Filter, actual: Option<&Value>) -> Option<bool> {
    match filter {
        Filter::Eq { value, .. } => Some(actual == Some(value)),
        Filter::NumericEq { value, .. } => Some(
            actual
                .and_then(Value::as_number)
                .is_some_and(|number| numbers_equal(number, value)),
        ),
        Filter::Ne { value, .. } => Some(actual != Some(value)),
        Filter::NumericNe { value, .. } => Some(
            !actual
                .and_then(Value::as_number)
                .is_some_and(|number| numbers_equal(number, value)),
        ),
        Filter::Gt { value, .. } => Some(matches!(
            compare_optional_number(actual, value),
            Some(Ordering::Greater)
        )),
        Filter::Gte { value, .. } => Some(matches!(
            compare_optional_number(actual, value),
            Some(Ordering::Greater | Ordering::Equal)
        )),
        Filter::Lt { value, .. } => Some(matches!(
            compare_optional_number(actual, value),
            Some(Ordering::Less)
        )),
        Filter::Lte { value, .. } => Some(matches!(
            compare_optional_number(actual, value),
            Some(Ordering::Less | Ordering::Equal)
        )),
        Filter::In { values, .. } => Some(actual.is_some_and(|actual| {
            values
                .iter()
                .any(|expected| scalar_equals(actual, expected))
        })),
        Filter::Nin { values, .. } => Some(actual.is_none_or(|actual| {
            !values
                .iter()
                .any(|expected| scalar_equals(actual, expected))
        })),
        Filter::Exists { exists, .. } => Some(actual.is_some() == *exists),
        Filter::And { .. } | Filter::Or { .. } => None,
    }
}

pub fn matches(filter: &Filter, metadata: &BTreeMap<String, Value>) -> bool {
    match filter {
        Filter::And { filters } => filters.iter().all(|f| matches(f, metadata)),
        Filter::Or { filters } => filters.iter().any(|f| matches(f, metadata)),
        _ => {
            let field = leaf_field(filter).expect("non-compound filter has a field");
            matches_field_value(filter, metadata.get(field)).expect("leaf filter evaluates")
        }
    }
}

fn compare_optional_number(
    actual: Option<&Value>,
    expected: &serde_json::Number,
) -> Option<Ordering> {
    actual
        .and_then(Value::as_number)
        .and_then(|number| compare_numbers(number, expected))
}

/// Compare two JSON scalar values, equating numerically equal numbers across integer and float encodings.
pub fn scalar_equals(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (Value::Number(l), Value::Number(r)) => numbers_equal(l, r),
        _ => left == right,
    }
}

fn numbers_equal(left: &serde_json::Number, right: &serde_json::Number) -> bool {
    compare_numbers(left, right) == Some(Ordering::Equal)
}

fn exact_integer(number: &serde_json::Number) -> Option<i128> {
    if number.is_f64() {
        None
    } else {
        number
            .as_i64()
            .map(i128::from)
            .or_else(|| number.as_u64().map(i128::from))
    }
}

// Compare numbers exactly across i64, u64, and finite f64 without rounding 64-bit integers.
pub fn compare_numbers(left: &serde_json::Number, right: &serde_json::Number) -> Option<Ordering> {
    match (exact_integer(left), exact_integer(right)) {
        (Some(l), Some(r)) => Some(l.cmp(&r)),
        (Some(l), None) => compare_int_float(l, right.as_f64()?),
        (None, Some(r)) => compare_int_float(r, left.as_f64()?).map(Ordering::reverse),
        (None, None) => {
            let l = left.as_f64()?;
            let r = right.as_f64()?;
            if !l.is_finite() || !r.is_finite() {
                return None;
            }
            l.partial_cmp(&r)
        }
    }
}

fn compare_int_float(integer: i128, float: f64) -> Option<Ordering> {
    const MIN_I64_F64: f64 = -9_223_372_036_854_775_808.0;
    const TWO_POW_64_F64: f64 = 18_446_744_073_709_551_616.0;
    if !float.is_finite() {
        return None;
    }
    if float < MIN_I64_F64 {
        return Some(Ordering::Greater);
    }
    if float >= TWO_POW_64_F64 {
        return Some(Ordering::Less);
    }
    let truncated = float.trunc() as i128;
    match integer.cmp(&truncated) {
        Ordering::Greater => Some(Ordering::Greater),
        Ordering::Less => Some(Ordering::Less),
        Ordering::Equal => {
            let frac = float.fract();
            if frac == 0.0 {
                Some(Ordering::Equal)
            } else if frac > 0.0 {
                Some(Ordering::Less)
            } else {
                Some(Ordering::Greater)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Number, json};

    #[test]
    fn nonfinite_and_fractional_float_comparisons_fail_closed() {
        for float in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1.5, -1.5] {
            for integer in [i128::from(i64::MIN), 0, i128::from(u64::MAX)] {
                assert_ne!(
                    compare_int_float(integer, float),
                    Some(Ordering::Equal),
                    "integer {integer} must not equal {float}"
                );
            }
        }
    }

    #[test]
    fn compare_numbers_preserves_64bit_integer_precision_against_floats() {
        let two_pow_53 = Number::from(9_007_199_254_740_992_u64);
        let two_pow_53_plus_1 = Number::from(9_007_199_254_740_993_u64);
        let two_pow_53_f64 = Number::from_f64(9_007_199_254_740_992.0).unwrap();
        let i64_max = Number::from(i64::MAX);
        let i64_max_f64 = Number::from_f64(i64::MAX as f64).unwrap();
        let u64_max = Number::from(u64::MAX);
        let u64_max_f64 = Number::from_f64(u64::MAX as f64).unwrap();

        for (name, left, right, expected) in [
            (
                "2^53 == 2^53.0",
                &two_pow_53,
                &two_pow_53_f64,
                Some(Ordering::Equal),
            ),
            (
                "2^53+1 > 2^53.0",
                &two_pow_53_plus_1,
                &two_pow_53_f64,
                Some(Ordering::Greater),
            ),
            (
                "i64::MAX < i64::MAX as f64 (2^63)",
                &i64_max,
                &i64_max_f64,
                Some(Ordering::Less),
            ),
            (
                "u64::MAX < u64::MAX as f64 (2^64)",
                &u64_max,
                &u64_max_f64,
                Some(Ordering::Less),
            ),
            (
                "i64::MIN == -2^63.0",
                &Number::from(i64::MIN),
                &Number::from_f64(-9_223_372_036_854_775_808.0).unwrap(),
                Some(Ordering::Equal),
            ),
            (
                "0 == -0.0",
                &Number::from(0),
                &Number::from_f64(-0.0).unwrap(),
                Some(Ordering::Equal),
            ),
            (
                "-1 > -1.5",
                &Number::from(-1),
                &Number::from_f64(-1.5).unwrap(),
                Some(Ordering::Greater),
            ),
            (
                "-2 < -1.5",
                &Number::from(-2),
                &Number::from_f64(-1.5).unwrap(),
                Some(Ordering::Less),
            ),
            (
                "i64::MIN < u64::MAX",
                &Number::from(i64::MIN),
                &u64_max,
                Some(Ordering::Less),
            ),
            (
                "subnormal > 0",
                &Number::from_f64(f64::MIN_POSITIVE / 2.0).unwrap(),
                &Number::from(0),
                Some(Ordering::Greater),
            ),
            (
                "huge float > u64::MAX",
                &Number::from_f64(1e30).unwrap(),
                &u64_max,
                Some(Ordering::Greater),
            ),
            (
                "huge neg float < i64::MIN",
                &Number::from_f64(-1e30).unwrap(),
                &Number::from(i64::MIN),
                Some(Ordering::Less),
            ),
        ] {
            assert_eq!(compare_numbers(left, right), expected, "{name}");
            assert_eq!(
                compare_numbers(right, left),
                expected.map(Ordering::reverse),
                "{name} (reversed)"
            );
        }
    }

    #[test]
    fn extended_filter_operators_match_table_driven_cases() {
        let doc = BTreeMap::from([
            ("tier".into(), json!("gold")),
            ("score".into(), json!(10)),
            ("big".into(), json!(9_007_199_254_740_993_u64)),
            ("tag".into(), json!("alpha")),
            ("flag".into(), json!(false)),
            ("nil".into(), Value::Null),
        ]);

        let f64_num = |v: f64| Number::from_f64(v).unwrap();
        for (name, filter, expected) in [
            (
                "ne string hit",
                Filter::Ne {
                    field: "tier".into(),
                    value: json!("silver"),
                },
                true,
            ),
            (
                "ne string miss",
                Filter::Ne {
                    field: "tier".into(),
                    value: json!("gold"),
                },
                false,
            ),
            (
                "ne missing field is true",
                Filter::Ne {
                    field: "missing".into(),
                    value: json!("gold"),
                },
                true,
            ),
            (
                "numeric_ne float equal",
                Filter::NumericNe {
                    field: "score".into(),
                    value: f64_num(10.0),
                },
                false,
            ),
            (
                "numeric_ne float diff",
                Filter::NumericNe {
                    field: "score".into(),
                    value: f64_num(10.5),
                },
                true,
            ),
            (
                "numeric_ne type mismatch is true",
                Filter::NumericNe {
                    field: "tier".into(),
                    value: Number::from(10),
                },
                true,
            ),
            (
                "numeric_ne missing is true",
                Filter::NumericNe {
                    field: "missing".into(),
                    value: Number::from(10),
                },
                true,
            ),
            (
                "gt exact true",
                Filter::Gt {
                    field: "score".into(),
                    value: f64_num(9.5),
                },
                true,
            ),
            (
                "gt equal false",
                Filter::Gt {
                    field: "score".into(),
                    value: f64_num(10.0),
                },
                false,
            ),
            (
                "gt big int > 2^53.0",
                Filter::Gt {
                    field: "big".into(),
                    value: f64_num(9_007_199_254_740_992.0),
                },
                true,
            ),
            (
                "gte equal true",
                Filter::Gte {
                    field: "score".into(),
                    value: f64_num(10.0),
                },
                true,
            ),
            (
                "lt true",
                Filter::Lt {
                    field: "score".into(),
                    value: f64_num(10.5),
                },
                true,
            ),
            (
                "lt equal false",
                Filter::Lt {
                    field: "score".into(),
                    value: Number::from(10),
                },
                false,
            ),
            (
                "lte equal true",
                Filter::Lte {
                    field: "score".into(),
                    value: f64_num(10.0),
                },
                true,
            ),
            (
                "gt non-numeric false",
                Filter::Gt {
                    field: "tier".into(),
                    value: Number::from(0),
                },
                false,
            ),
            (
                "lt missing false",
                Filter::Lt {
                    field: "missing".into(),
                    value: Number::from(100),
                },
                false,
            ),
            (
                "in string hit",
                Filter::In {
                    field: "tag".into(),
                    values: vec![json!("beta"), json!("alpha")],
                },
                true,
            ),
            (
                "in numeric float equates int",
                Filter::In {
                    field: "score".into(),
                    values: vec![json!(5), json!(10.0)],
                },
                true,
            ),
            (
                "in null hit",
                Filter::In {
                    field: "nil".into(),
                    values: vec![Value::Null],
                },
                true,
            ),
            (
                "in missing false",
                Filter::In {
                    field: "missing".into(),
                    values: vec![Value::Null, json!(1)],
                },
                false,
            ),
            (
                "nin miss on int==float",
                Filter::Nin {
                    field: "score".into(),
                    values: vec![json!(10.0)],
                },
                false,
            ),
            (
                "nin hit on other values",
                Filter::Nin {
                    field: "score".into(),
                    values: vec![json!(9), json!(11)],
                },
                true,
            ),
            (
                "nin missing is true",
                Filter::Nin {
                    field: "missing".into(),
                    values: vec![json!("x"), Value::Null],
                },
                true,
            ),
            (
                "exists true present null",
                Filter::Exists {
                    field: "nil".into(),
                    exists: true,
                },
                true,
            ),
            (
                "exists false present flag",
                Filter::Exists {
                    field: "flag".into(),
                    exists: false,
                },
                false,
            ),
            (
                "exists true missing",
                Filter::Exists {
                    field: "missing".into(),
                    exists: true,
                },
                false,
            ),
            (
                "exists false missing",
                Filter::Exists {
                    field: "missing".into(),
                    exists: false,
                },
                true,
            ),
        ] {
            assert_eq!(matches(&filter, &doc), expected, "case {name}");
        }
    }

    #[test]
    fn extended_filter_validation_enforces_lists_scalars_and_bounds() {
        for (name, filter, valid) in [
            (
                "in at limit",
                Filter::In {
                    field: "k".into(),
                    values: (0..MAX_FILTER_LIST_LEN).map(|i| json!(i)).collect(),
                },
                true,
            ),
            (
                "in empty",
                Filter::In {
                    field: "k".into(),
                    values: vec![],
                },
                false,
            ),
            (
                "nin empty",
                Filter::Nin {
                    field: "k".into(),
                    values: vec![],
                },
                false,
            ),
            (
                "in over limit",
                Filter::In {
                    field: "k".into(),
                    values: (0..=MAX_FILTER_LIST_LEN).map(|i| json!(i)).collect(),
                },
                false,
            ),
            (
                "nin non-scalar item",
                Filter::Nin {
                    field: "k".into(),
                    values: vec![json!(1), json!({"nested": 1})],
                },
                false,
            ),
            (
                "ne non-scalar",
                Filter::Ne {
                    field: "k".into(),
                    value: json!([1, 2]),
                },
                false,
            ),
            (
                "exists invalid field",
                Filter::Exists {
                    field: "bad.field".into(),
                    exists: true,
                },
                false,
            ),
            (
                "gt oversized infinity bound simulated via extreme float string check",
                Filter::Gt {
                    field: "k".into(),
                    value: Number::from_f64(f64::MAX).unwrap(),
                },
                true,
            ),
        ] {
            assert_eq!(validate_filter(&filter).is_ok(), valid, "case {name}");
        }
        assert!(!is_finite_scalar(&json!([])));
        assert!(
            serde_json::from_str::<Filter>(r#"{"op":"gt","field":"k","value":1e400}"#).is_err()
        );
    }

    #[test]
    fn matches_field_value_returns_none_for_compounds_and_matches_leaves_exactly() {
        let compound_and = Filter::And {
            filters: vec![Filter::Exists {
                field: "k".into(),
                exists: true,
            }],
        };
        let compound_or = Filter::Or {
            filters: vec![Filter::Exists {
                field: "k".into(),
                exists: false,
            }],
        };
        assert_eq!(matches_field_value(&compound_and, None), None);
        assert_eq!(matches_field_value(&compound_or, Some(&json!(1))), None);

        let f64_num = |v: f64| Number::from_f64(v).unwrap();
        let samples = [
            None,
            Some(Value::Null),
            Some(json!(false)),
            Some(json!(true)),
            Some(json!("alpha")),
            Some(json!(0)),
            Some(json!(-0.0)),
            Some(json!(1)),
            Some(json!(1.0)),
            Some(json!(i64::MIN)),
            Some(json!(i64::MAX)),
            Some(json!(u64::MAX)),
            Some(json!(9_007_199_254_740_992_u64)),
            Some(json!(9_007_199_254_740_993_u64)),
        ];
        let leaf_filters = [
            Filter::Eq {
                field: "k".into(),
                value: json!(1),
            },
            Filter::Eq {
                field: "k".into(),
                value: json!(1.0),
            },
            Filter::Eq {
                field: "k".into(),
                value: Value::Null,
            },
            Filter::NumericEq {
                field: "k".into(),
                value: f64_num(1.0),
            },
            Filter::Ne {
                field: "k".into(),
                value: json!(1),
            },
            Filter::NumericNe {
                field: "k".into(),
                value: f64_num(0.0),
            },
            Filter::Gt {
                field: "k".into(),
                value: f64_num(9_007_199_254_740_992.0),
            },
            Filter::Gte {
                field: "k".into(),
                value: Number::from(1),
            },
            Filter::Lt {
                field: "k".into(),
                value: Number::from(1),
            },
            Filter::Lte {
                field: "k".into(),
                value: f64_num(1.0),
            },
            Filter::In {
                field: "k".into(),
                values: vec![json!(1.0), json!("alpha"), Value::Null],
            },
            Filter::Nin {
                field: "k".into(),
                values: vec![json!(1.0), json!(false)],
            },
            Filter::Exists {
                field: "k".into(),
                exists: true,
            },
            Filter::Exists {
                field: "k".into(),
                exists: false,
            },
        ];

        for sample in &samples {
            let mut metadata = BTreeMap::new();
            if let Some(value) = sample {
                metadata.insert("k".to_string(), value.clone());
            }
            for filter in &leaf_filters {
                assert_eq!(
                    matches_field_value(filter, sample.as_ref()),
                    Some(matches(filter, &metadata)),
                    "parity mismatch for sample={sample:?} filter={filter:?}"
                );
            }
        }

        assert!(scalar_equals(&json!(1), &json!(1.0)));
        assert!(scalar_equals(&json!(0), &json!(-0.0)));
        assert!(!scalar_equals(
            &json!(9_007_199_254_740_993_u64),
            &json!(9_007_199_254_740_992.0)
        ));
        assert!(!scalar_equals(&json!(1), &json!("1")));
    }
}
