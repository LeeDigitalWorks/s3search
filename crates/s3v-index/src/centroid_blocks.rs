//! Pure centroid-directory identity, summaries, and full-precision planning.
use crate::{Centroids, Error, MIN_RECORDS, Result, compact_candidates};
use bytes::Bytes;
use s3v_filter::{Filter, compare_numbers};
use s3v_format::{FormatError, checkpoint::RecordPageRange};
use s3v_proto::{IndexId, IndexSchema, ObjectRef, VersionedDocument};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

pub const MAX_PAGES: usize = s3v_format::layout::MAX_CENTROID_PAGES;
pub const MAX_BYTES: u64 = s3v_format::layout::MAX_CENTROID_BYTES;
pub const MAX_FILTER_TERMS: usize = 128;
pub const MAX_FILTER_HINT_FIELDS: usize = 64;

fn is_false(value: &bool) -> bool {
    !*value
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClusterFieldHint {
    pub present_count: u64,
    #[serde(default)]
    pub numeric_count: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_number: Option<serde_json::Number>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_number: Option<serde_json::Number>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClusterFilterHints {
    pub row_count: u64,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub fields: BTreeMap<String, ClusterFieldHint>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub fields_truncated: bool,
}

fn is_finite_json_number(number: &serde_json::Number) -> bool {
    number.as_i64().is_some()
        || number.as_u64().is_some()
        || number.as_f64().is_some_and(f64::is_finite)
}

impl ClusterFilterHints {
    pub fn observe_metadata(&mut self, metadata: &BTreeMap<String, serde_json::Value>) {
        self.row_count = self.row_count.saturating_add(1);
        for (field, value) in metadata {
            let hint = if let Some(existing) = self.fields.get_mut(field) {
                existing
            } else if self.fields.len() >= MAX_FILTER_HINT_FIELDS {
                self.fields_truncated = true;
                continue;
            } else {
                self.fields.entry(field.clone()).or_default()
            };
            hint.present_count = hint.present_count.saturating_add(1);
            if let Some(number) = value.as_number()
                && is_finite_json_number(number)
            {
                hint.numeric_count = hint.numeric_count.saturating_add(1);
                if hint
                    .min_number
                    .as_ref()
                    .is_none_or(|min| compare_numbers(number, min) == Some(Ordering::Less))
                {
                    hint.min_number = Some(number.clone());
                }
                if hint
                    .max_number
                    .as_ref()
                    .is_none_or(|max| compare_numbers(number, max) == Some(Ordering::Greater))
                {
                    hint.max_number = Some(number.clone());
                }
            }
        }
    }

    pub fn is_valid(&self) -> bool {
        if self.fields.len() > MAX_FILTER_HINT_FIELDS {
            return false;
        }
        for (name, hint) in &self.fields {
            if name.is_empty()
                || name.len() > s3v_filter::MAX_METADATA_BYTES
                || hint.present_count == 0
                || hint.present_count > self.row_count
                || hint.numeric_count > hint.present_count
            {
                return false;
            }
            if hint.numeric_count == 0 {
                if hint.min_number.is_some() || hint.max_number.is_some() {
                    return false;
                }
            } else {
                let (Some(min), Some(max)) = (&hint.min_number, &hint.max_number) else {
                    return false;
                };
                if !is_finite_json_number(min)
                    || !is_finite_json_number(max)
                    || matches!(compare_numbers(min, max), None | Some(Ordering::Greater))
                {
                    return false;
                }
            }
        }
        true
    }
}

pub fn summarize_hints<'a>(
    records: impl IntoIterator<Item = &'a VersionedDocument>,
) -> ClusterFilterHints {
    let mut hints = ClusterFilterHints::default();
    for record in records {
        hints.observe_metadata(&record.document.metadata);
    }
    hints
}

pub fn eligible(schema: &IndexSchema, record_count: usize) -> bool {
    record_count >= MIN_RECORDS && schema.dimension <= 256
}

pub fn eligible_for_compact(
    schema: &IndexSchema,
    record_count: usize,
    encoding: compact_candidates::Encoding,
) -> bool {
    record_count >= MIN_RECORDS && encoding.supported(schema)
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cluster {
    pub center: Vec<f64>,
    pub pages: Vec<ObjectRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encoding: Option<compact_candidates::Encoding>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rerank_pages: Vec<ObjectRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filter_terms: Option<Vec<u64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filter_hints: Option<ClusterFilterHints>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub colocated_rerank: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub columnar_rerank_meta: Vec<s3v_format::ColumnarRerankPageMeta>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub posting_row_offsets: Vec<u32>,
}

pub struct PlannedCluster {
    pub center: Vec<f64>,
    pub pages: Vec<Bytes>,
    pub rerank_pages: Vec<Bytes>,
    pub filter_terms: Option<Vec<u64>>,
    pub filter_hints: Option<ClusterFilterHints>,
}

pub type PlannedClusters = Vec<PlannedCluster>;

pub use s3v_format::checkpoint::term;

/// Summarize exact metadata terms, returning `None` when pruning is uncertain.
pub fn summarize<'a>(records: impl IntoIterator<Item = &'a VersionedDocument>) -> Option<Vec<u64>> {
    let mut terms = BTreeSet::new();
    for record in records {
        for (field, value) in &record.document.metadata {
            terms.insert(term(field, value));
            if terms.len() > MAX_FILTER_TERMS {
                return None;
            }
        }
    }
    Some(terms.into_iter().collect())
}

impl Cluster {
    /// An absent or overflowing summary always permits candidates.
    pub fn may_match(&self, filter: &Filter) -> bool {
        if self.filter_terms.is_none() && self.filter_hints.is_none() {
            return true;
        }
        match filter {
            Filter::And { filters } => filters.iter().all(|filter| self.may_match(filter)),
            Filter::Or { filters } => filters.iter().any(|filter| self.may_match(filter)),
            _ => self.may_match_terms(filter) && self.may_match_hints(filter),
        }
    }

    /// Provable upper bound on rows in this cluster matching `filter` when
    /// typed cardinality hints exist, or `None` when unknown.
    pub fn eligible_rows_upper_bound(&self, filter: &Filter) -> Option<u64> {
        let hints = self.filter_hints.as_ref()?;
        if !self.may_match(filter) {
            return Some(0);
        }
        let bound = match filter {
            Filter::And { filters } => filters
                .iter()
                .filter_map(|child| self.eligible_rows_upper_bound(child))
                .min()
                .unwrap_or(hints.row_count),
            Filter::Or { filters } => filters.iter().try_fold(0u64, |acc, child| {
                Some(
                    acc.saturating_add(self.eligible_rows_upper_bound(child)?)
                        .min(hints.row_count),
                )
            })?,
            Filter::Exists {
                field,
                exists: true,
            } => field_hint_bound(hints, field, |hint| hint.present_count),
            Filter::Exists {
                field,
                exists: false,
            } => match hints.fields.get(field) {
                Some(hint) => hints.row_count.saturating_sub(hint.present_count),
                None => hints.row_count,
            },
            Filter::Gt { field, .. }
            | Filter::Gte { field, .. }
            | Filter::Lt { field, .. }
            | Filter::Lte { field, .. }
            | Filter::NumericEq { field, .. } => {
                field_hint_bound(hints, field, |hint| hint.numeric_count)
            }
            Filter::Eq { field, value } => field_hint_bound(hints, field, |hint| {
                if value.is_number() {
                    hint.numeric_count
                } else {
                    hint.present_count.saturating_sub(hint.numeric_count)
                }
            }),
            Filter::In { field, values } => {
                let has_num = values.iter().any(|v| v.is_number());
                let has_non_num = values.iter().any(|v| !v.is_number());
                field_hint_bound(hints, field, |hint| match (has_num, has_non_num) {
                    (true, true) => hint.present_count,
                    (true, false) => hint.numeric_count,
                    (false, true) => hint.present_count.saturating_sub(hint.numeric_count),
                    (false, false) => 0,
                })
            }
            Filter::Ne { .. } | Filter::NumericNe { .. } | Filter::Nin { .. } => hints.row_count,
        };
        Some(bound.min(hints.row_count))
    }

    fn may_match_terms(&self, filter: &Filter) -> bool {
        use Filter::*;
        let Some(terms) = &self.filter_terms else {
            return true;
        };
        match filter {
            Eq { field, value } => terms.binary_search(&term(field, value)).is_ok(),
            NumericEq { field, value } => terms
                .binary_search(&term(field, &serde_json::Value::Number(value.clone())))
                .is_ok(),
            In { field, values } => values
                .iter()
                .any(|value| terms.binary_search(&term(field, value)).is_ok()),
            Ne { .. }
            | NumericNe { .. }
            | Gt { .. }
            | Gte { .. }
            | Lt { .. }
            | Lte { .. }
            | Nin { .. }
            | Exists { .. }
            | And { .. }
            | Or { .. } => true,
        }
    }

    fn may_match_hints(&self, filter: &Filter) -> bool {
        let Some(hints) = &self.filter_hints else {
            return true;
        };
        if hints.row_count == 0 {
            return false;
        }
        let lookup = |field: &str| -> Option<Option<&ClusterFieldHint>> {
            match hints.fields.get(field) {
                Some(hint) => Some(Some(hint)),
                None if hints.fields_truncated => None,
                None => Some(None),
            }
        };
        match filter {
            Filter::Exists { field, exists } => match lookup(field) {
                None => true,
                Some(None) => !*exists,
                Some(Some(hint)) => {
                    if *exists {
                        hint.present_count > 0
                    } else {
                        hint.present_count < hints.row_count
                    }
                }
            },
            Filter::Gt { field, value } => match lookup(field) {
                None => true,
                Some(None) => false,
                Some(Some(hint)) => hint.max_number.as_ref().is_some_and(|max| {
                    matches!(compare_numbers(max, value), None | Some(Ordering::Greater))
                }),
            },
            Filter::Gte { field, value } => match lookup(field) {
                None => true,
                Some(None) => false,
                Some(Some(hint)) => hint.max_number.as_ref().is_some_and(|max| {
                    matches!(
                        compare_numbers(max, value),
                        None | Some(Ordering::Greater | Ordering::Equal)
                    )
                }),
            },
            Filter::Lt { field, value } => match lookup(field) {
                None => true,
                Some(None) => false,
                Some(Some(hint)) => hint.min_number.as_ref().is_some_and(|min| {
                    matches!(compare_numbers(min, value), None | Some(Ordering::Less))
                }),
            },
            Filter::Lte { field, value } => match lookup(field) {
                None => true,
                Some(None) => false,
                Some(Some(hint)) => hint.min_number.as_ref().is_some_and(|min| {
                    matches!(
                        compare_numbers(min, value),
                        None | Some(Ordering::Less | Ordering::Equal)
                    )
                }),
            },
            Filter::NumericEq { field, value } => match lookup(field) {
                None => true,
                Some(None) => false,
                Some(Some(hint)) => hint_number_in_range(hint, value),
            },
            Filter::Eq { field, value } => match lookup(field) {
                None => true,
                Some(None) => false,
                Some(Some(hint)) => hint_scalar_may_match(hint, value),
            },
            Filter::In { field, values } => match lookup(field) {
                None => !values.is_empty(),
                Some(None) => false,
                Some(Some(hint)) => values.iter().any(|v| hint_scalar_may_match(hint, v)),
            },
            Filter::NumericNe { field, value } => match lookup(field) {
                None | Some(None) => true,
                Some(Some(hint)) => {
                    if hint.present_count < hints.row_count
                        || hint.numeric_count < hint.present_count
                    {
                        return true;
                    }
                    let (Some(min), Some(max)) = (&hint.min_number, &hint.max_number) else {
                        return true;
                    };
                    !(compare_numbers(min, value) == Some(Ordering::Equal)
                        && compare_numbers(max, value) == Some(Ordering::Equal))
                }
            },
            Filter::Ne { .. } | Filter::Nin { .. } | Filter::And { .. } | Filter::Or { .. } => true,
        }
    }
}

fn field_hint_bound(
    hints: &ClusterFilterHints,
    field: &str,
    compute: impl FnOnce(&ClusterFieldHint) -> u64,
) -> u64 {
    match hints.fields.get(field) {
        Some(hint) => compute(hint),
        None if hints.fields_truncated => hints.row_count,
        None => 0,
    }
}

fn hint_number_in_range(hint: &ClusterFieldHint, target: &serde_json::Number) -> bool {
    let (Some(min), Some(max)) = (&hint.min_number, &hint.max_number) else {
        return false;
    };
    !matches!(compare_numbers(target, min), Some(Ordering::Less))
        && !matches!(compare_numbers(target, max), Some(Ordering::Greater))
}

fn hint_scalar_may_match(hint: &ClusterFieldHint, value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::Number(num) => hint_number_in_range(hint, num),
        _ => hint.present_count > hint.numeric_count,
    }
}

fn encode_pages<'a>(
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    records: impl IntoIterator<Item = &'a VersionedDocument>,
) -> Result<Vec<(Bytes, RecordPageRange)>> {
    s3v_format::checkpoint::encode_packed_pages(id, schema, cursor, records).map_err(Error::from)
}

fn is_capacity(error: &Error) -> bool {
    matches!(
        error,
        Error::Capacity(_) | Error::Format(FormatError::Capacity(_))
    )
}

pub fn plan(
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    records: &BTreeMap<String, VersionedDocument>,
) -> Result<Option<PlannedClusters>> {
    plan_with_limits(id, schema, cursor, records, MAX_PAGES, MAX_BYTES)
}

pub fn plan_packed(
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    records: &BTreeMap<String, VersionedDocument>,
) -> Result<Option<PlannedClusters>> {
    if !eligible(schema, records.len()) {
        return Ok(None);
    }
    plan_with_limits(
        id,
        schema,
        cursor,
        records,
        s3v_format::layout::MAX_PACKED_CENTROID_PAGES,
        s3v_format::layout::MAX_PACKED_CENTROID_BYTES,
    )
}

fn plan_with_limits(
    id: &IndexId,
    schema: &IndexSchema,
    cursor: u64,
    records: &BTreeMap<String, VersionedDocument>,
    max_pages: usize,
    max_bytes: u64,
) -> Result<Option<PlannedClusters>> {
    let index = Centroids::build(schema, records)?;
    let mut clusters = Vec::new();
    let mut page_count = 0;
    let mut bytes = 0;
    let (centers, keys) = index.into_parts();
    for (center, keys) in centers.into_iter().zip(keys) {
        if keys.is_empty() {
            continue;
        }
        let cluster_records = keys.iter().map(|key| &records[key]);
        let pages = match encode_pages(id, schema, cursor, cluster_records.clone()) {
            Ok(pages) => pages,
            Err(error) if is_capacity(&error) => return Ok(None),
            Err(error) => return Err(error),
        };
        page_count += pages.len();
        bytes += pages.iter().map(|(page, _)| page.len()).sum::<usize>();
        if page_count > max_pages || bytes as u64 > max_bytes {
            return Ok(None);
        }
        clusters.push(PlannedCluster {
            center,
            pages: pages.into_iter().map(|(page, _)| page).collect(),
            rerank_pages: Vec::new(),
            filter_terms: summarize(cluster_records.clone()),
            filter_hints: Some(summarize_hints(cluster_records)),
        });
    }
    Ok(Some(clusters))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn summaries_preserve_numeric_matches_and_admit_uncertain_conjunctions() {
        let cluster = Cluster {
            center: vec![],
            encoding: None,
            rerank_pages: Vec::new(),
            pages: vec![],
            filter_terms: Some(vec![term("n", &json!(9_007_199_254_740_992_u64))]),
            filter_hints: None,
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
        };
        let numeric = Filter::NumericEq {
            field: "n".into(),
            value: json!(9_007_199_254_740_992.0).as_number().unwrap().clone(),
        };
        let absent = Filter::Eq {
            field: "n".into(),
            value: json!("absent"),
        };
        assert!(cluster.may_match(&numeric));
        assert!(cluster.may_match(&Filter::Or {
            filters: vec![absent.clone(), numeric.clone()]
        }));
        assert!(!cluster.may_match(&Filter::And {
            filters: vec![absent.clone(), numeric]
        }));
        assert!(
            Cluster {
                filter_terms: None,
                ..cluster
            }
            .may_match(&absent)
        );
        assert_eq!(term("n", &json!(-0.0)), term("n", &json!(0)));
    }

    #[test]
    fn cluster_summaries_never_reject_an_exact_record_match() {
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
        let unknown = |terms| Cluster {
            center: Vec::new(),
            encoding: None,
            rerank_pages: Vec::new(),
            pages: Vec::new(),
            filter_terms: terms,
            filter_hints: None,
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
        };
        let unknown = unknown(None);
        for filter in &filters {
            assert!(unknown.may_match(filter), "unknown summary pruned a filter");
        }
        let mut exact_matches = 0;
        for mask in 0_u32..1 << terms.len() {
            let records: Vec<_> = terms
                .iter()
                .enumerate()
                .filter(|(ordinal, _)| mask & (1 << ordinal) != 0)
                .map(|(ordinal, &(field, ref value))| VersionedDocument {
                    sequence: ordinal as u64 + 1,
                    document: s3v_proto::Document {
                        key: format!("row-{ordinal}"),
                        vector: vec![ordinal as f32],
                        text: None,
                        metadata: BTreeMap::from([(field.into(), value.clone())]),
                    },
                })
                .collect();
            let cluster = Cluster {
                filter_terms: summarize(&records),
                ..unknown.clone()
            };
            for filter in &filters {
                if records
                    .iter()
                    .any(|record| s3v_filter::matches(filter, &record.document.metadata))
                {
                    exact_matches += 1;
                    assert!(
                        cluster.may_match(filter),
                        "cluster summary rejected a true match for mask {mask}: {filter:?}"
                    );
                }
            }
        }
        assert!(exact_matches > terms.len());
    }

    #[test]
    fn summary_overflow_disables_pruning_for_the_whole_cluster() {
        let records: Vec<_> = (0..=MAX_FILTER_TERMS)
            .map(|i| VersionedDocument {
                sequence: i as u64 + 1,
                document: s3v_proto::Document {
                    key: i.to_string(),
                    vector: vec![1.0],
                    text: None,
                    metadata: BTreeMap::from([("n".into(), json!(i))]),
                },
            })
            .collect();
        assert_eq!(
            summarize(&records[..MAX_FILTER_TERMS]).unwrap().len(),
            MAX_FILTER_TERMS
        );
        assert!(summarize(&records).is_none());
    }

    #[test]
    fn cluster_summaries_prune_in_sets_and_preserve_range_negation_exists() {
        let cluster = Cluster {
            center: vec![],
            encoding: None,
            rerank_pages: Vec::new(),
            pages: vec![],
            filter_terms: Some(vec![term("tier", &json!("gold")), term("n", &json!(10))]),
            filter_hints: None,
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
        };
        assert!(cluster.may_match(&Filter::In {
            field: "tier".into(),
            values: vec![json!("silver"), json!("gold")],
        }));
        assert!(cluster.may_match(&Filter::In {
            field: "n".into(),
            values: vec![json!(10.0)],
        }));
        assert!(!cluster.may_match(&Filter::In {
            field: "tier".into(),
            values: vec![json!("bronze"), json!("platinum")],
        }));
        for conservative in [
            Filter::Ne {
                field: "tier".into(),
                value: json!("gold"),
            },
            Filter::NumericNe {
                field: "n".into(),
                value: serde_json::Number::from(10),
            },
            Filter::Gt {
                field: "missing".into(),
                value: serde_json::Number::from(5),
            },
            Filter::Gte {
                field: "missing".into(),
                value: serde_json::Number::from(5),
            },
            Filter::Lt {
                field: "missing".into(),
                value: serde_json::Number::from(5),
            },
            Filter::Lte {
                field: "missing".into(),
                value: serde_json::Number::from(5),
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
                cluster.may_match(&conservative),
                "cluster pruning must remain conservative for {conservative:?}"
            );
        }
    }

    #[test]
    fn filter_hints_prune_ranges_existence_and_overflow_with_zero_false_negatives() {
        let records: Vec<_> = (0..140)
            .map(|i| {
                let mut metadata = BTreeMap::from([
                    ("score".into(), json!(i as i64 * 10)),
                    ("tag".into(), json!(format!("t-{i}"))),
                ]);
                if i % 2 == 0 {
                    metadata.insert("even".into(), json!(true));
                }
                if i == 0 {
                    metadata.insert("big".into(), json!(9_007_199_254_740_993_u64));
                }
                VersionedDocument {
                    sequence: i as u64 + 1,
                    document: s3v_proto::Document {
                        key: format!("doc-{i:03}"),
                        vector: vec![i as f32],
                        text: None,
                        metadata,
                    },
                }
            })
            .collect();
        // >128 distinct terms overflows exact filter_terms -> None, while filter_hints survives!
        assert!(summarize(&records).is_none());
        let hints = summarize_hints(&records);
        assert!(hints.is_valid());
        assert_eq!(hints.row_count, 140);
        assert!(!hints.fields_truncated);

        let cluster = Cluster {
            center: vec![0.0],
            pages: vec![],
            encoding: None,
            rerank_pages: Vec::new(),
            filter_terms: None,
            filter_hints: Some(hints.clone()),
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
        };

        // Backward-compatible serde roundtrip & legacy JSON omit.
        let encoded = serde_json::to_value(&cluster).unwrap();
        let roundtrip: Cluster = serde_json::from_value(encoded).unwrap();
        assert_eq!(roundtrip.filter_hints, Some(hints));
        let legacy: Cluster = serde_json::from_value(json!({
            "center": [0.0],
            "pages": [],
        }))
        .unwrap();
        assert!(legacy.filter_hints.is_none());

        // Range pruning (`score` is in 0..=1390).
        assert!(!cluster.may_match(&Filter::Gt {
            field: "score".into(),
            value: serde_json::Number::from(1390),
        }));
        assert!(cluster.may_match(&Filter::Gte {
            field: "score".into(),
            value: serde_json::Number::from(1390),
        }));
        assert!(!cluster.may_match(&Filter::Lt {
            field: "score".into(),
            value: serde_json::Number::from(0),
        }));
        assert!(cluster.may_match(&Filter::Lte {
            field: "score".into(),
            value: serde_json::Number::from(0),
        }));
        assert!(!cluster.may_match(&Filter::NumericEq {
            field: "score".into(),
            value: serde_json::Number::from(2000),
        }));
        assert!(cluster.may_match(&Filter::NumericEq {
            field: "score".into(),
            value: serde_json::Number::from(500),
        }));
        assert!(!cluster.may_match(&Filter::Eq {
            field: "score".into(),
            value: json!("not-a-number"),
        }));

        // Cross-type 64-bit integer precision: 2^53+1 > 2^53+0 (`9007199254740992.0`).
        assert!(cluster.may_match(&Filter::Gt {
            field: "big".into(),
            value: json!(9_007_199_254_740_992.0).as_number().unwrap().clone(),
        }));

        // Existence & cardinality upper bounds.
        assert!(!cluster.may_match(&Filter::Exists {
            field: "missing".into(),
            exists: true,
        }));
        assert!(cluster.may_match(&Filter::Exists {
            field: "missing".into(),
            exists: false,
        }));
        let even_exists = Filter::Exists {
            field: "even".into(),
            exists: true,
        };
        assert_eq!(cluster.eligible_rows_upper_bound(&even_exists), Some(70));
        let always_exists = Filter::Exists {
            field: "score".into(),
            exists: false,
        };
        assert!(!cluster.may_match(&always_exists));
        assert_eq!(cluster.eligible_rows_upper_bound(&always_exists), Some(0));

        // Exhaustive invariant: may_match never rejects a filter satisfied by any record.
        let probe_filters = [
            Filter::Gt {
                field: "score".into(),
                value: serde_json::Number::from(1385),
            },
            Filter::Gt {
                field: "score".into(),
                value: serde_json::Number::from(1390),
            },
            Filter::Lt {
                field: "score".into(),
                value: serde_json::Number::from(5),
            },
            Filter::NumericEq {
                field: "big".into(),
                value: serde_json::Number::from(9_007_199_254_740_993_u64),
            },
            Filter::Exists {
                field: "even".into(),
                exists: true,
            },
            Filter::Exists {
                field: "even".into(),
                exists: false,
            },
            Filter::Exists {
                field: "missing".into(),
                exists: true,
            },
            Filter::In {
                field: "score".into(),
                values: vec![json!(-1), json!(100)],
            },
            Filter::In {
                field: "score".into(),
                values: vec![json!(-1), json!(5000)],
            },
        ];
        for filter in &probe_filters {
            let any_match = records
                .iter()
                .any(|r| s3v_filter::matches(filter, &r.document.metadata));
            if any_match {
                assert!(cluster.may_match(filter), "false negative on {filter:?}");
            }
        }
    }

    #[test]
    fn plan_packed_emits_filter_hints_natively_while_stripped_cluster_omits_field() {
        let id = IndexId {
            tenant: "t".into(),
            index: "i".into(),
        };
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: s3v_proto::Metric::Euclidean,
        };
        let records: BTreeMap<String, VersionedDocument> = (0..crate::MIN_RECORDS)
            .map(|i| {
                let key = format!("doc-{i:04}");
                (
                    key.clone(),
                    VersionedDocument {
                        sequence: i as u64 + 1,
                        document: s3v_proto::Document {
                            key,
                            vector: vec![(i % 17) as f32, (i % 7) as f32],
                            text: None,
                            metadata: BTreeMap::from([("score".into(), json!(i))]),
                        },
                    },
                )
            })
            .collect();

        let planned = plan_packed(&id, &schema, records.len() as u64, &records)
            .unwrap()
            .unwrap();
        assert!(planned.iter().all(|c| {
            c.filter_hints
                .as_ref()
                .is_some_and(ClusterFilterHints::is_valid)
        }));
        let stripped = Cluster {
            center: planned[0].center.clone(),
            pages: Vec::new(),
            encoding: None,
            rerank_pages: Vec::new(),
            filter_terms: planned[0].filter_terms.clone(),
            filter_hints: None,
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
        };
        let stripped_json = serde_json::to_string(&stripped).unwrap();
        assert!(!stripped_json.contains("filter_hints"));
        assert!(!stripped_json.contains("colocated_rerank"));
        assert!(!stripped_json.contains("columnar_rerank_meta"));
        assert!(!stripped_json.contains("posting_row_offsets"));
        assert!(
            serde_json::from_str::<Cluster>(&stripped_json)
                .unwrap()
                .filter_hints
                .is_none()
        );
    }

    #[test]
    fn cluster_manifest_extensions_roundtrip_and_preserve_legacy_compatibility() {
        let legacy: Cluster = serde_json::from_value(json!({
            "center": [0.25, -0.75],
            "pages": [],
        }))
        .unwrap();
        assert!(!legacy.colocated_rerank);
        assert!(legacy.columnar_rerank_meta.is_empty());
        assert!(legacy.posting_row_offsets.is_empty());
        let legacy_json = serde_json::to_string(&legacy).unwrap();
        assert!(!legacy_json.contains("colocated_rerank"));
        assert!(!legacy_json.contains("columnar_rerank_meta"));
        assert!(!legacy_json.contains("posting_row_offsets"));

        let extended = Cluster {
            center: vec![0.25, -0.75],
            pages: Vec::new(),
            encoding: None,
            rerank_pages: Vec::new(),
            filter_terms: None,
            filter_hints: None,
            colocated_rerank: true,
            columnar_rerank_meta: vec![s3v_format::ColumnarRerankPageMeta {
                row_count: 4,
                first_cluster_row: 0,
                precision: s3v_format::VectorStoragePrecision::F16,
                sequences_offset: 120,
                vectors_offset: 152,
                metadata_offsets_offset: 168,
                metadata_blob_offset: 188,
                metadata_blob_len: 64,
                total_plaintext_bytes: 252,
            }],
            posting_row_offsets: vec![0, 4],
        };
        let encoded = serde_json::to_string(&extended).unwrap();
        let decoded: Cluster = serde_json::from_str(&encoded).unwrap();
        assert!(decoded.colocated_rerank);
        assert_eq!(decoded.columnar_rerank_meta, extended.columnar_rerank_meta);
        assert_eq!(decoded.posting_row_offsets, extended.posting_row_offsets);
    }
}
