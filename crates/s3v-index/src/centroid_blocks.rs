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

    /// Merge valid, non-truncated filter hints across multiple summaries (clusters or L0 partitions).
    ///
    /// Fails closed (returns `None`) if any item lacks hints, has invalid or truncated hints,
    /// overflows counts, exceeds `MAX_FILTER_HINT_FIELDS`, or contains incomparable numbers.
    pub fn merge_from_hints<'a>(
        items: impl IntoIterator<Item = Option<&'a ClusterFilterHints>>,
    ) -> Option<Self> {
        let mut merged = Self::default();
        for item in items {
            let hints = item?;
            if !hints.is_valid() || hints.fields_truncated {
                return None;
            }
            merged.row_count = merged.row_count.checked_add(hints.row_count)?;
            for (field, ch) in &hints.fields {
                if !merged.fields.contains_key(field)
                    && merged.fields.len() >= MAX_FILTER_HINT_FIELDS
                {
                    return None;
                }
                let dst = merged.fields.entry(field.clone()).or_default();
                dst.present_count = dst.present_count.checked_add(ch.present_count)?;
                dst.numeric_count = dst.numeric_count.checked_add(ch.numeric_count)?;
                if ch.numeric_count > 0 {
                    let cmin = ch.min_number.as_ref()?;
                    let cmax = ch.max_number.as_ref()?;
                    match &dst.min_number {
                        None => dst.min_number = Some(cmin.clone()),
                        Some(dmin) => match compare_numbers(cmin, dmin)? {
                            Ordering::Less => dst.min_number = Some(cmin.clone()),
                            Ordering::Equal | Ordering::Greater => {}
                        },
                    }
                    match &dst.max_number {
                        None => dst.max_number = Some(cmax.clone()),
                        Some(dmax) => match compare_numbers(cmax, dmax)? {
                            Ordering::Greater => dst.max_number = Some(cmax.clone()),
                            Ordering::Equal | Ordering::Less => {}
                        },
                    }
                }
            }
        }
        merged.is_valid().then_some(merged)
    }

    /// Merge valid, non-truncated cluster filter hints across clusters.
    ///
    /// Fails closed (returns `None`) if any cluster lacks hints, has invalid or truncated hints,
    /// overflows counts, exceeds `MAX_FILTER_HINT_FIELDS`, or contains incomparable numbers.
    pub fn merge_from_clusters<'a>(
        clusters: impl IntoIterator<Item = &'a Cluster>,
    ) -> Option<Self> {
        Self::merge_from_hints(clusters.into_iter().map(|c| c.filter_hints.as_ref()))
    }

    /// Estimate resident heap bytes owned by this summary, conservatively upper-bounding
    /// `BTreeMap` allocation (`B = 6`, min half-full occupancy `5`, internal child pointers)
    /// plus key heap buffers.
    pub fn heap_bytes(&self) -> usize {
        let n = self.fields.len();
        if n == 0 {
            return 0;
        }
        const BTREE_NODE_CAPACITY: usize = 11;
        const BTREE_MIN_OCCUPANCY: usize = 5;
        const BTREE_NODE_CHILDREN: usize = 12;
        const BTREE_NODE_OVERHEAD: usize = 64;
        let entry_bytes = size_of::<String>().saturating_add(size_of::<ClusterFieldHint>());
        let leaf_bytes =
            BTREE_NODE_OVERHEAD.saturating_add(BTREE_NODE_CAPACITY.saturating_mul(entry_bytes));
        let internal_bytes =
            leaf_bytes.saturating_add(BTREE_NODE_CHILDREN.saturating_mul(size_of::<usize>()));
        let node_bytes = if n <= BTREE_NODE_CAPACITY {
            leaf_bytes
        } else {
            let leaves = n.div_ceil(BTREE_MIN_OCCUPANCY);
            let mut internals = 0usize;
            let mut level = leaves;
            while level > 1 {
                let next = level.div_ceil(BTREE_MIN_OCCUPANCY + 1);
                internals = internals.saturating_add(next);
                level = next;
            }
            leaves
                .saturating_mul(leaf_bytes)
                .saturating_add(internals.saturating_mul(internal_bytes))
        };
        let string_heap = self
            .fields
            .keys()
            .fold(0usize, |acc, k| acc.saturating_add(k.capacity()));
        node_bytes.saturating_add(string_heap)
    }

    /// Recursively test whether rows summarized by these hints may satisfy `filter`.
    pub fn may_match_filter(&self, filter: &Filter) -> bool {
        if self.row_count == 0 {
            return false;
        }
        match filter {
            Filter::And { filters } => filters.iter().all(|f| self.may_match_filter(f)),
            Filter::Or { filters } => filters.iter().any(|f| self.may_match_filter(f)),
            _ => self.may_match_leaf(filter),
        }
    }

    fn may_match_leaf(&self, filter: &Filter) -> bool {
        if self.row_count == 0 {
            return false;
        }
        let lookup = |field: &str| -> Option<Option<&ClusterFieldHint>> {
            match self.fields.get(field) {
                Some(hint) => Some(Some(hint)),
                None if self.fields_truncated => None,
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
                        hint.present_count < self.row_count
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
                    if hint.present_count < self.row_count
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rerank_range_descriptors: Vec<Option<s3v_format::EnvelopeRangeDescriptor>>,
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

    /// Returns `true` only when valid filter hints prove every row in this cluster matches `filter`.
    pub fn definitely_matches_all(&self, filter: &Filter) -> bool {
        let Some(hints) = &self.filter_hints else {
            return false;
        };
        if hints.row_count == 0 || !hints.is_valid() {
            return false;
        }
        match filter {
            Filter::And { filters } => filters.iter().all(|f| self.definitely_matches_all(f)),
            Filter::Or { filters } => filters.iter().any(|f| self.definitely_matches_all(f)),
            Filter::Exists { field, exists } => {
                if *exists {
                    hints
                        .fields
                        .get(field)
                        .is_some_and(|h| h.present_count == hints.row_count)
                } else {
                    !hints.fields_truncated && !hints.fields.contains_key(field)
                }
            }
            Filter::Gte { field, value } => all_rows_numeric_hint(hints, field).is_some_and(|h| {
                h.min_number.as_ref().is_some_and(|min| {
                    matches!(
                        compare_numbers(min, value),
                        Some(Ordering::Greater | Ordering::Equal)
                    )
                })
            }),
            Filter::Gt { field, value } => all_rows_numeric_hint(hints, field).is_some_and(|h| {
                h.min_number
                    .as_ref()
                    .is_some_and(|min| compare_numbers(min, value) == Some(Ordering::Greater))
            }),
            Filter::Lte { field, value } => all_rows_numeric_hint(hints, field).is_some_and(|h| {
                h.max_number.as_ref().is_some_and(|max| {
                    matches!(
                        compare_numbers(max, value),
                        Some(Ordering::Less | Ordering::Equal)
                    )
                })
            }),
            Filter::Lt { field, value } => all_rows_numeric_hint(hints, field).is_some_and(|h| {
                h.max_number
                    .as_ref()
                    .is_some_and(|max| compare_numbers(max, value) == Some(Ordering::Less))
            }),
            Filter::NumericEq { field, value } => {
                all_rows_numeric_hint(hints, field).is_some_and(|h| {
                    h.min_number
                        .as_ref()
                        .is_some_and(|min| compare_numbers(min, value) == Some(Ordering::Equal))
                        && h.max_number
                            .as_ref()
                            .is_some_and(|max| compare_numbers(max, value) == Some(Ordering::Equal))
                })
            }
            Filter::NumericNe { field, value } => match hints.fields.get(field) {
                None => !hints.fields_truncated,
                Some(h) => {
                    h.numeric_count == 0
                        || h.max_number
                            .as_ref()
                            .is_some_and(|max| compare_numbers(max, value) == Some(Ordering::Less))
                        || h.min_number.as_ref().is_some_and(|min| {
                            compare_numbers(min, value) == Some(Ordering::Greater)
                        })
                }
            },
            Filter::In { field, values } => all_rows_numeric_hint(hints, field).is_some_and(|h| {
                h.min_number
                    .as_ref()
                    .zip(h.max_number.as_ref())
                    .is_some_and(|(min, max)| {
                        compare_numbers(min, max) == Some(Ordering::Equal)
                            && values.iter().any(|v| {
                                v.as_number().is_some_and(|n| {
                                    compare_numbers(min, n) == Some(Ordering::Equal)
                                })
                            })
                    })
            }),
            Filter::Nin { field, values } => {
                if values.is_empty() {
                    return true;
                }
                match hints.fields.get(field) {
                    None => !hints.fields_truncated,
                    Some(h) => {
                        if h.numeric_count == 0 && values.iter().all(serde_json::Value::is_number) {
                            true
                        } else if all_rows_numeric_hint(hints, field).is_some() {
                            values.iter().all(|v| {
                                v.as_number().is_none_or(|n| {
                                    h.max_number.as_ref().is_some_and(|max| {
                                        compare_numbers(max, n) == Some(Ordering::Less)
                                    }) || h.min_number.as_ref().is_some_and(|min| {
                                        compare_numbers(min, n) == Some(Ordering::Greater)
                                    })
                                })
                            })
                        } else {
                            false
                        }
                    }
                }
            }
            Filter::Eq { .. } | Filter::Ne { .. } => false,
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
        self.filter_hints
            .as_ref()
            .is_none_or(|hints| hints.may_match_leaf(filter))
    }
}

fn all_rows_numeric_hint<'a>(
    hints: &'a ClusterFilterHints,
    field: &str,
) -> Option<&'a ClusterFieldHint> {
    hints
        .fields
        .get(field)
        .filter(|h| h.present_count == hints.row_count && h.numeric_count == hints.row_count)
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
            rerank_range_descriptors: Vec::new(),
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
            rerank_range_descriptors: Vec::new(),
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
            rerank_range_descriptors: Vec::new(),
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
            rerank_range_descriptors: Vec::new(),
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
            rerank_range_descriptors: Vec::new(),
        };
        let stripped_json = serde_json::to_string(&stripped).unwrap();
        assert!(!stripped_json.contains("filter_hints"));
        assert!(!stripped_json.contains("colocated_rerank"));
        assert!(!stripped_json.contains("columnar_rerank_meta"));
        assert!(!stripped_json.contains("posting_row_offsets"));
        assert!(!stripped_json.contains("rerank_range_descriptors"));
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
        assert!(legacy.rerank_range_descriptors.is_empty());
        let legacy_json = serde_json::to_string(&legacy).unwrap();
        assert!(!legacy_json.contains("colocated_rerank"));
        assert!(!legacy_json.contains("columnar_rerank_meta"));
        assert!(!legacy_json.contains("posting_row_offsets"));
        assert!(!legacy_json.contains("rerank_range_descriptors"));

        let descriptor = s3v_format::EnvelopeRangeDescriptor::from_verified_header(
            512,
            252,
            [0x33; 32],
            Bytes::from_static(b"S3SE-header-bytes"),
        )
        .unwrap();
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
            rerank_range_descriptors: vec![Some(descriptor), None],
        };
        let encoded = serde_json::to_string(&extended).unwrap();
        let decoded: Cluster = serde_json::from_str(&encoded).unwrap();
        assert!(decoded.colocated_rerank);
        assert_eq!(decoded.columnar_rerank_meta, extended.columnar_rerank_meta);
        assert_eq!(decoded.posting_row_offsets, extended.posting_row_offsets);
        assert_eq!(
            decoded.rerank_range_descriptors,
            extended.rerank_range_descriptors
        );
    }

    #[test]
    fn definitely_matches_all_handles_all_operators_and_edge_cases() {
        fn make_cluster(hints: Option<ClusterFilterHints>) -> Cluster {
            Cluster {
                center: vec![0.0],
                pages: Vec::new(),
                encoding: None,
                rerank_pages: Vec::new(),
                filter_terms: None,
                filter_hints: hints,
                colocated_rerank: false,
                columnar_rerank_meta: Vec::new(),
                posting_row_offsets: Vec::new(),
                rerank_range_descriptors: Vec::new(),
            }
        }

        fn doc_row(id: usize, metadata: BTreeMap<String, serde_json::Value>) -> VersionedDocument {
            VersionedDocument {
                sequence: id as u64 + 1,
                document: s3v_proto::Document {
                    key: format!("doc-{id}"),
                    vector: vec![id as f32],
                    text: None,
                    metadata,
                },
            }
        }

        let num = serde_json::Number::from;
        let f64_num = |v: f64| serde_json::Number::from_f64(v).unwrap();

        // Standard cluster with uniform, ranged, partial, mixed numeric+string, and 64-bit integer fields.
        let standard_rows = vec![
            doc_row(
                0,
                BTreeMap::from([
                    ("const_i".into(), json!(1)),
                    ("score".into(), json!(10)),
                    ("partial".into(), json!(100)),
                    ("mixed".into(), json!(5)),
                    ("str_only".into(), json!("alpha")),
                    ("partial_str".into(), json!("beta")),
                    ("big".into(), json!(9_007_199_254_740_993_u64)),
                ]),
            ),
            doc_row(
                1,
                BTreeMap::from([
                    ("const_i".into(), json!(1)),
                    ("score".into(), json!(20)),
                    ("mixed".into(), json!("non-numeric")),
                    ("str_only".into(), json!("gamma")),
                    ("big".into(), json!(9_007_199_254_740_993_u64)),
                ]),
            ),
        ];
        let standard_hints = summarize_hints(&standard_rows);
        assert!(standard_hints.is_valid());
        let standard_cluster = make_cluster(Some(standard_hints));

        let standard_cases: &[(&str, Filter, bool)] = &[
            // Exists
            (
                "exists true on full field",
                Filter::Exists {
                    field: "score".into(),
                    exists: true,
                },
                true,
            ),
            (
                "exists true on mixed field",
                Filter::Exists {
                    field: "mixed".into(),
                    exists: true,
                },
                true,
            ),
            (
                "exists true on partial field",
                Filter::Exists {
                    field: "partial".into(),
                    exists: true,
                },
                false,
            ),
            (
                "exists true on missing field",
                Filter::Exists {
                    field: "absent".into(),
                    exists: true,
                },
                false,
            ),
            (
                "exists false on absent non-truncated",
                Filter::Exists {
                    field: "absent".into(),
                    exists: false,
                },
                true,
            ),
            (
                "exists false on partial field",
                Filter::Exists {
                    field: "partial".into(),
                    exists: false,
                },
                false,
            ),
            (
                "exists false on full field",
                Filter::Exists {
                    field: "score".into(),
                    exists: false,
                },
                false,
            ),
            // Gt / Gte / Lt / Lte
            (
                "gt below min",
                Filter::Gt {
                    field: "score".into(),
                    value: num(9),
                },
                true,
            ),
            (
                "gt equal min",
                Filter::Gt {
                    field: "score".into(),
                    value: num(10),
                },
                false,
            ),
            (
                "gte equal min",
                Filter::Gte {
                    field: "score".into(),
                    value: num(10),
                },
                true,
            ),
            (
                "gte above min",
                Filter::Gte {
                    field: "score".into(),
                    value: num(11),
                },
                false,
            ),
            (
                "lt above max",
                Filter::Lt {
                    field: "score".into(),
                    value: num(21),
                },
                true,
            ),
            (
                "lt equal max",
                Filter::Lt {
                    field: "score".into(),
                    value: num(20),
                },
                false,
            ),
            (
                "lte equal max",
                Filter::Lte {
                    field: "score".into(),
                    value: num(20),
                },
                true,
            ),
            (
                "lte below max",
                Filter::Lte {
                    field: "score".into(),
                    value: num(19),
                },
                false,
            ),
            // Missing or mixed numeric+string must return false for range & NumericEq
            (
                "gte on partial numeric field",
                Filter::Gte {
                    field: "partial".into(),
                    value: num(100),
                },
                false,
            ),
            (
                "gte on mixed numeric+string field",
                Filter::Gte {
                    field: "mixed".into(),
                    value: num(5),
                },
                false,
            ),
            (
                "lte on string-only field",
                Filter::Lte {
                    field: "str_only".into(),
                    value: num(100),
                },
                false,
            ),
            (
                "gt on absent field",
                Filter::Gt {
                    field: "absent".into(),
                    value: num(0),
                },
                false,
            ),
            // NumericEq vs Eq (including 1 vs 1.0 and 64-bit integer precision)
            (
                "numeric_eq int matches int",
                Filter::NumericEq {
                    field: "const_i".into(),
                    value: num(1),
                },
                true,
            ),
            (
                "numeric_eq float 1.0 matches int 1",
                Filter::NumericEq {
                    field: "const_i".into(),
                    value: f64_num(1.0),
                },
                true,
            ),
            (
                "numeric_eq misses when min != max",
                Filter::NumericEq {
                    field: "score".into(),
                    value: num(10),
                },
                false,
            ),
            (
                "numeric_eq misses when value differs",
                Filter::NumericEq {
                    field: "const_i".into(),
                    value: num(2),
                },
                false,
            ),
            (
                "numeric_eq misses on partial field",
                Filter::NumericEq {
                    field: "partial".into(),
                    value: num(100),
                },
                false,
            ),
            (
                "numeric_eq misses on mixed field",
                Filter::NumericEq {
                    field: "mixed".into(),
                    value: num(5),
                },
                false,
            ),
            (
                "numeric_eq preserves 64-bit precision (2^53+1 != 2^53.0)",
                Filter::NumericEq {
                    field: "big".into(),
                    value: f64_num(9_007_199_254_740_992.0),
                },
                false,
            ),
            (
                "numeric_eq matches exact 64-bit int",
                Filter::NumericEq {
                    field: "big".into(),
                    value: serde_json::Number::from(9_007_199_254_740_993_u64),
                },
                true,
            ),
            (
                "eq is conservative even for identical int",
                Filter::Eq {
                    field: "const_i".into(),
                    value: json!(1),
                },
                false,
            ),
            (
                "eq 1.0 vs int 1 is conservative",
                Filter::Eq {
                    field: "const_i".into(),
                    value: json!(1.0),
                },
                false,
            ),
            // Conservative operators
            (
                "ne is conservative",
                Filter::Ne {
                    field: "const_i".into(),
                    value: json!(99),
                },
                false,
            ),
            (
                "in constant int matches exact value",
                Filter::In {
                    field: "const_i".into(),
                    values: vec![json!(1)],
                },
                true,
            ),
            (
                "in constant int matches float 1.0 equivalence",
                Filter::In {
                    field: "const_i".into(),
                    values: vec![json!(2), json!(1.0)],
                },
                true,
            ),
            (
                "in misses when min != max",
                Filter::In {
                    field: "score".into(),
                    values: vec![json!(10), json!(20)],
                },
                false,
            ),
            (
                "in misses on partial field",
                Filter::In {
                    field: "partial".into(),
                    values: vec![json!(100)],
                },
                false,
            ),
            (
                "in misses on mixed field",
                Filter::In {
                    field: "mixed".into(),
                    values: vec![json!(5)],
                },
                false,
            ),
            (
                "in preserves 64-bit precision (2^53+1 != 2^53.0)",
                Filter::In {
                    field: "big".into(),
                    values: vec![json!(9_007_199_254_740_992.0)],
                },
                false,
            ),
            (
                "in matches exact 64-bit int",
                Filter::In {
                    field: "big".into(),
                    values: vec![json!(9_007_199_254_740_993_u64)],
                },
                true,
            ),
            (
                "in misses on string-only field",
                Filter::In {
                    field: "str_only".into(),
                    values: vec![json!("a")],
                },
                false,
            ),
            (
                "in misses on absent field",
                Filter::In {
                    field: "absent".into(),
                    values: vec![json!(1)],
                },
                false,
            ),
            (
                "in empty values always false",
                Filter::In {
                    field: "const_i".into(),
                    values: vec![],
                },
                false,
            ),
            (
                "nin empty values always true",
                Filter::Nin {
                    field: "const_i".into(),
                    values: vec![],
                },
                true,
            ),
            (
                "nin on absent non-truncated field",
                Filter::Nin {
                    field: "absent".into(),
                    values: vec![json!(1), json!("x")],
                },
                true,
            ),
            (
                "nin on string-only field with numeric values",
                Filter::Nin {
                    field: "str_only".into(),
                    values: vec![json!(1), json!(2.5)],
                },
                true,
            ),
            (
                "nin on partial string field with numeric values",
                Filter::Nin {
                    field: "partial_str".into(),
                    values: vec![json!(1)],
                },
                true,
            ),
            (
                "nin on string-only field with string value returns false",
                Filter::Nin {
                    field: "str_only".into(),
                    values: vec![json!("a")],
                },
                false,
            ),
            (
                "nin on full numeric field with out-of-range numbers and string",
                Filter::Nin {
                    field: "score".into(),
                    values: vec![json!(9), json!(21), json!("x")],
                },
                true,
            ),
            (
                "nin on constant numeric field outside value",
                Filter::Nin {
                    field: "const_i".into(),
                    values: vec![json!(99)],
                },
                true,
            ),
            (
                "nin on full numeric field with in-range value returns false",
                Filter::Nin {
                    field: "score".into(),
                    values: vec![json!(15)],
                },
                false,
            ),
            (
                "nin on constant numeric field with float 1.0 returns false",
                Filter::Nin {
                    field: "const_i".into(),
                    values: vec![json!(1.0)],
                },
                false,
            ),
            (
                "nin preserves 64-bit precision (2^53.0 != 2^53+1)",
                Filter::Nin {
                    field: "big".into(),
                    values: vec![json!(9_007_199_254_740_992.0)],
                },
                true,
            ),
            (
                "nin misses exact 64-bit int match",
                Filter::Nin {
                    field: "big".into(),
                    values: vec![json!(9_007_199_254_740_993_u64)],
                },
                false,
            ),
            (
                "nin on partial numeric field returns false even out of range",
                Filter::Nin {
                    field: "partial".into(),
                    values: vec![json!(999)],
                },
                false,
            ),
            (
                "nin on mixed field returns false even out of range",
                Filter::Nin {
                    field: "mixed".into(),
                    values: vec![json!(999)],
                },
                false,
            ),
            // NumericNe
            (
                "numeric_ne on absent non-truncated field",
                Filter::NumericNe {
                    field: "absent".into(),
                    value: num(1),
                },
                true,
            ),
            (
                "numeric_ne on string-only full field (numeric_count == 0)",
                Filter::NumericNe {
                    field: "str_only".into(),
                    value: num(1),
                },
                true,
            ),
            (
                "numeric_ne on partial string field (numeric_count == 0)",
                Filter::NumericNe {
                    field: "partial_str".into(),
                    value: num(1),
                },
                true,
            ),
            (
                "numeric_ne below min on full numeric field",
                Filter::NumericNe {
                    field: "score".into(),
                    value: num(9),
                },
                true,
            ),
            (
                "numeric_ne above max on partial numeric field",
                Filter::NumericNe {
                    field: "partial".into(),
                    value: num(101),
                },
                true,
            ),
            (
                "numeric_ne below min on mixed field",
                Filter::NumericNe {
                    field: "mixed".into(),
                    value: num(4),
                },
                true,
            ),
            (
                "numeric_ne inside range returns false",
                Filter::NumericNe {
                    field: "score".into(),
                    value: num(15),
                },
                false,
            ),
            (
                "numeric_ne at endpoint returns false",
                Filter::NumericNe {
                    field: "score".into(),
                    value: num(10),
                },
                false,
            ),
            (
                "numeric_ne float 1.0 equals int 1 returns false",
                Filter::NumericNe {
                    field: "const_i".into(),
                    value: f64_num(1.0),
                },
                false,
            ),
            // And / Or including empty children
            (
                "empty and on valid non-empty cluster",
                Filter::And {
                    filters: Vec::new(),
                },
                true,
            ),
            (
                "empty or on valid non-empty cluster",
                Filter::Or {
                    filters: Vec::new(),
                },
                false,
            ),
            (
                "and where all children definitely match",
                Filter::And {
                    filters: vec![
                        Filter::Gte {
                            field: "score".into(),
                            value: num(10),
                        },
                        Filter::Lte {
                            field: "score".into(),
                            value: num(20),
                        },
                        Filter::NumericEq {
                            field: "const_i".into(),
                            value: f64_num(1.0),
                        },
                    ],
                },
                true,
            ),
            (
                "and where one child does not definitely match",
                Filter::And {
                    filters: vec![
                        Filter::Gte {
                            field: "score".into(),
                            value: num(10),
                        },
                        Filter::Eq {
                            field: "const_i".into(),
                            value: json!(1),
                        },
                    ],
                },
                false,
            ),
            (
                "or where one branch definitely matches",
                Filter::Or {
                    filters: vec![
                        Filter::Eq {
                            field: "const_i".into(),
                            value: json!(99),
                        },
                        Filter::NumericEq {
                            field: "const_i".into(),
                            value: f64_num(1.0),
                        },
                    ],
                },
                true,
            ),
            (
                "or where neither branch alone definitely matches all rows",
                Filter::Or {
                    filters: vec![
                        Filter::Lt {
                            field: "score".into(),
                            value: num(15),
                        },
                        Filter::Gte {
                            field: "score".into(),
                            value: num(15),
                        },
                    ],
                },
                false,
            ),
        ];

        for (name, filter, expected) in standard_cases {
            let actual = standard_cluster.definitely_matches_all(filter);
            assert_eq!(actual, *expected, "standard case: {name}");
            if actual {
                assert!(
                    standard_rows
                        .iter()
                        .all(|r| s3v_filter::matches(filter, &r.document.metadata)),
                    "soundness violation against s3v_filter::matches for {name}: {filter:?}"
                );
            }
        }

        // Truncated hints (fields_truncated = true): > MAX_FILTER_HINT_FIELDS distinct fields.
        let mut trunc_meta_0 = BTreeMap::new();
        let mut trunc_meta_1 = BTreeMap::new();
        for idx in 0..=MAX_FILTER_HINT_FIELDS {
            let field = format!("f_{idx:03}");
            trunc_meta_0.insert(field.clone(), json!(idx));
            trunc_meta_1.insert(field, json!(idx));
        }
        let trunc_rows = vec![doc_row(0, trunc_meta_0), doc_row(1, trunc_meta_1)];
        let trunc_hints = summarize_hints(&trunc_rows);
        assert!(trunc_hints.fields_truncated);
        assert!(trunc_hints.is_valid());
        let trunc_cluster = make_cluster(Some(trunc_hints));

        for (name, filter, expected) in [
            (
                "truncated exists false on unrecorded field",
                Filter::Exists {
                    field: "f_064".into(),
                    exists: false,
                },
                false,
            ),
            (
                "truncated numeric_ne on unrecorded field",
                Filter::NumericNe {
                    field: "f_064".into(),
                    value: num(64),
                },
                false,
            ),
            (
                "truncated exists true on recorded field",
                Filter::Exists {
                    field: "f_000".into(),
                    exists: true,
                },
                true,
            ),
            (
                "truncated numeric_eq on recorded field",
                Filter::NumericEq {
                    field: "f_000".into(),
                    value: num(0),
                },
                true,
            ),
        ] {
            let actual = trunc_cluster.definitely_matches_all(&filter);
            assert_eq!(actual, expected, "truncated case: {name}");
            if actual {
                assert!(
                    trunc_rows
                        .iter()
                        .all(|r| s3v_filter::matches(&filter, &r.document.metadata)),
                    "truncated soundness violation for {name}"
                );
            }
        }

        // Absent hints, row_count == 0, and invalid hints must always return false.
        let invalid_present_gt_rows = ClusterFilterHints {
            row_count: 1,
            fields: BTreeMap::from([(
                "score".into(),
                ClusterFieldHint {
                    present_count: 2,
                    numeric_count: 1,
                    min_number: Some(num(10)),
                    max_number: Some(num(10)),
                },
            )]),
            fields_truncated: false,
        };
        assert!(!invalid_present_gt_rows.is_valid());

        let invalid_min_gt_max = ClusterFilterHints {
            row_count: 2,
            fields: BTreeMap::from([(
                "score".into(),
                ClusterFieldHint {
                    present_count: 2,
                    numeric_count: 2,
                    min_number: Some(num(20)),
                    max_number: Some(num(10)),
                },
            )]),
            fields_truncated: false,
        };
        assert!(!invalid_min_gt_max.is_valid());

        let invalid_numeric_without_bounds = ClusterFilterHints {
            row_count: 1,
            fields: BTreeMap::from([(
                "score".into(),
                ClusterFieldHint {
                    present_count: 1,
                    numeric_count: 1,
                    min_number: None,
                    max_number: None,
                },
            )]),
            fields_truncated: false,
        };
        assert!(!invalid_numeric_without_bounds.is_valid());

        let degenerate_clusters = [
            ("absent filter_hints", make_cluster(None)),
            (
                "row_count == 0",
                make_cluster(Some(ClusterFilterHints::default())),
            ),
            (
                "present_count > row_count",
                make_cluster(Some(invalid_present_gt_rows)),
            ),
            (
                "min_number > max_number",
                make_cluster(Some(invalid_min_gt_max)),
            ),
            (
                "numeric_count > 0 without bounds",
                make_cluster(Some(invalid_numeric_without_bounds)),
            ),
        ];
        let degenerate_filters = [
            Filter::And {
                filters: Vec::new(),
            },
            Filter::Or {
                filters: Vec::new(),
            },
            Filter::Exists {
                field: "score".into(),
                exists: true,
            },
            Filter::Exists {
                field: "score".into(),
                exists: false,
            },
            Filter::NumericNe {
                field: "score".into(),
                value: num(1),
            },
            Filter::NumericEq {
                field: "score".into(),
                value: num(10),
            },
            Filter::Gte {
                field: "score".into(),
                value: num(10),
            },
            Filter::In {
                field: "score".into(),
                values: vec![json!(10)],
            },
            Filter::Nin {
                field: "score".into(),
                values: vec![json!(99)],
            },
        ];
        // Truncated hints cannot prove absence for Nin either.
        let truncated_hints = ClusterFilterHints {
            row_count: 1,
            fields: BTreeMap::new(),
            fields_truncated: true,
        };
        assert!(
            !make_cluster(Some(truncated_hints)).definitely_matches_all(&Filter::Nin {
                field: "absent".into(),
                values: vec![json!(1)],
            })
        );

        for (cluster_name, cluster) in &degenerate_clusters {
            for filter in &degenerate_filters {
                assert!(
                    !cluster.definitely_matches_all(filter),
                    "{cluster_name} must return false for {filter:?}"
                );
            }
        }
    }

    #[test]
    fn cluster_filter_hints_merge_and_may_match_table() {
        let make_hints = |rows: &[BTreeMap<String, serde_json::Value>]| {
            let mut h = ClusterFilterHints::default();
            for meta in rows {
                h.observe_metadata(meta);
            }
            h
        };
        let make_cluster_with_hints = |hints: Option<ClusterFilterHints>| Cluster {
            center: vec![0.0],
            pages: Vec::new(),
            encoding: None,
            rerank_pages: Vec::new(),
            filter_terms: None,
            filter_hints: hints,
            colocated_rerank: false,
            columnar_rerank_meta: Vec::new(),
            posting_row_offsets: Vec::new(),
            rerank_range_descriptors: Vec::new(),
        };
        let doc = |pairs: Vec<(&str, serde_json::Value)>| {
            pairs
                .into_iter()
                .map(|(k, v)| (k.to_owned(), v))
                .collect::<BTreeMap<_, _>>()
        };

        // Empty cluster list merges to valid zero-row summary.
        let empty = ClusterFilterHints::merge_from_clusters(std::iter::empty()).expect("empty");
        assert_eq!(empty.row_count, 0);
        assert_eq!(empty.heap_bytes(), 0);
        assert!(!empty.may_match_filter(&Filter::Exists {
            field: "cluster".into(),
            exists: false,
        }));

        // Conservative node-aware heap accounting including internal nodes & child pointers.
        let entry_bytes = size_of::<String>() + size_of::<ClusterFieldHint>();
        let leaf_bytes = 64 + 11 * entry_bytes;
        let internal_bytes = leaf_bytes + 12 * size_of::<usize>();
        let one_field = make_hints(&[doc(vec![("a", json!(1))])]);
        let one_key_cap: usize = one_field.fields.keys().map(|k| k.capacity()).sum();
        assert_eq!(one_field.heap_bytes(), leaf_bytes + one_key_cap);

        let mut twelve_meta = BTreeMap::new();
        for i in 0..12 {
            twelve_meta.insert(format!("f{i}"), json!(i));
        }
        let twelve_fields = make_hints(&[twelve_meta]);
        let twelve_key_cap: usize = twelve_fields.fields.keys().map(|k| k.capacity()).sum();
        assert!(
            twelve_fields.heap_bytes() >= 2 * leaf_bytes + internal_bytes + twelve_key_cap,
            "12-entry BTreeMap must account for at least 2 leaves + 1 internal root"
        );

        let mut full_meta = BTreeMap::new();
        for i in 0..MAX_FILTER_HINT_FIELDS {
            full_meta.insert(format!("k{i}"), json!(i));
        }
        let full_fields = make_hints(&[full_meta]);
        let full_key_cap: usize = full_fields.fields.keys().map(|k| k.capacity()).sum();
        // 64 entries at min occupancy 5 -> 13 leaves, ceil(13/6)=3 + ceil(3/6)=1 internal nodes.
        assert_eq!(
            full_fields.heap_bytes(),
            13 * leaf_bytes + 4 * internal_bytes + full_key_cap
        );

        // Disjoint + overlapping numeric ranges, mixed string+number, and field absent in one cluster.
        let c1_rows = vec![
            doc(vec![("cluster", json!(0)), ("tag", json!("a"))]),
            doc(vec![("cluster", json!(2)), ("mixed", json!(5))]),
        ];
        let c2_rows = vec![
            doc(vec![("cluster", json!(10)), ("only_c2", json!(1))]),
            doc(vec![("cluster", json!(12)), ("mixed", json!("s"))]),
        ];
        let all_rows: Vec<_> = c1_rows.iter().chain(c2_rows.iter()).cloned().collect();
        let c1 = make_cluster_with_hints(Some(make_hints(&c1_rows)));
        let c2 = make_cluster_with_hints(Some(make_hints(&c2_rows)));
        let merged = ClusterFilterHints::merge_from_clusters([&c1, &c2]).expect("merge valid");
        assert_eq!(merged.row_count, 4);
        assert!(merged.heap_bytes() > 0);
        assert_eq!(
            merged.fields["cluster"]
                .min_number
                .as_ref()
                .and_then(|n| n.as_i64()),
            Some(0)
        );
        assert_eq!(
            merged.fields["cluster"]
                .max_number
                .as_ref()
                .and_then(|n| n.as_i64()),
            Some(12)
        );
        assert_eq!(merged.fields["only_c2"].present_count, 1);
        assert_eq!(merged.fields["mixed"].present_count, 2);
        assert_eq!(merged.fields["mixed"].numeric_count, 1);

        let filters = [
            (
                "gt_above_max",
                Filter::Gt {
                    field: "cluster".into(),
                    value: json!(12).as_number().unwrap().clone(),
                },
                false,
            ),
            (
                "gte_at_max",
                Filter::Gte {
                    field: "cluster".into(),
                    value: json!(12).as_number().unwrap().clone(),
                },
                true,
            ),
            (
                "lt_below_min",
                Filter::Lt {
                    field: "cluster".into(),
                    value: json!(0).as_number().unwrap().clone(),
                },
                false,
            ),
            (
                "lte_at_min",
                Filter::Lte {
                    field: "cluster".into(),
                    value: json!(0).as_number().unwrap().clone(),
                },
                true,
            ),
            (
                "num_eq_in_range",
                Filter::NumericEq {
                    field: "cluster".into(),
                    value: json!(5).as_number().unwrap().clone(),
                },
                true,
            ),
            (
                "num_eq_out_range",
                Filter::NumericEq {
                    field: "cluster".into(),
                    value: json!(13).as_number().unwrap().clone(),
                },
                false,
            ),
            (
                "num_ne_varies",
                Filter::NumericNe {
                    field: "cluster".into(),
                    value: json!(0).as_number().unwrap().clone(),
                },
                true,
            ),
            (
                "eq_absent_field",
                Filter::Eq {
                    field: "missing".into(),
                    value: json!(1),
                },
                false,
            ),
            (
                "in_one_present",
                Filter::In {
                    field: "cluster".into(),
                    values: vec![json!(99), json!(12)],
                },
                true,
            ),
            (
                "in_none_in_range",
                Filter::In {
                    field: "cluster".into(),
                    values: vec![json!(99), json!(-1)],
                },
                false,
            ),
            (
                "exists_only_c2_true",
                Filter::Exists {
                    field: "only_c2".into(),
                    exists: true,
                },
                true,
            ),
            (
                "exists_only_c2_false",
                Filter::Exists {
                    field: "only_c2".into(),
                    exists: false,
                },
                true,
            ),
            (
                "exists_cluster_false",
                Filter::Exists {
                    field: "cluster".into(),
                    exists: false,
                },
                false,
            ),
            (
                "exists_missing_false",
                Filter::Exists {
                    field: "missing".into(),
                    exists: false,
                },
                true,
            ),
            (
                "mixed_eq_string",
                Filter::Eq {
                    field: "mixed".into(),
                    value: json!("x"),
                },
                true,
            ),
            (
                "mixed_gt_num",
                Filter::Gt {
                    field: "mixed".into(),
                    value: json!(5).as_number().unwrap().clone(),
                },
                false,
            ),
            (
                "and_one_false",
                Filter::And {
                    filters: vec![
                        Filter::Gte {
                            field: "cluster".into(),
                            value: json!(0).as_number().unwrap().clone(),
                        },
                        Filter::Gt {
                            field: "cluster".into(),
                            value: json!(12).as_number().unwrap().clone(),
                        },
                    ],
                },
                false,
            ),
            (
                "or_one_true",
                Filter::Or {
                    filters: vec![
                        Filter::Gt {
                            field: "cluster".into(),
                            value: json!(12).as_number().unwrap().clone(),
                        },
                        Filter::Eq {
                            field: "only_c2".into(),
                            value: json!(1),
                        },
                    ],
                },
                true,
            ),
        ];
        for (name, filter, expected) in &filters {
            let actual = merged.may_match_filter(filter);
            assert_eq!(actual, *expected, "case {name}");
            let any_match = all_rows
                .iter()
                .any(|meta| s3v_filter::matches(filter, meta));
            if any_match {
                assert!(actual, "case {name}: false negative against matching row");
            }
        }

        // Fail-closed cases: missing hints, invalid hints, truncated cluster, > MAX_FILTER_HINT_FIELDS, count overflow.
        let missing = make_cluster_with_hints(None);
        assert!(ClusterFilterHints::merge_from_clusters([&c1, &missing]).is_none());

        let invalid = make_cluster_with_hints(Some(ClusterFilterHints {
            row_count: 1,
            fields: BTreeMap::from([(
                "bad".into(),
                ClusterFieldHint {
                    present_count: 2,
                    numeric_count: 0,
                    min_number: None,
                    max_number: None,
                },
            )]),
            fields_truncated: false,
        }));
        assert!(ClusterFilterHints::merge_from_clusters([&c1, &invalid]).is_none());

        let truncated = make_cluster_with_hints(Some(ClusterFilterHints {
            row_count: 1,
            fields: BTreeMap::new(),
            fields_truncated: true,
        }));
        assert!(ClusterFilterHints::merge_from_clusters([&c1, &truncated]).is_none());

        let mut f1 = BTreeMap::new();
        let mut f2 = BTreeMap::new();
        for i in 0..MAX_FILTER_HINT_FIELDS {
            f1.insert(
                format!("a{i}"),
                ClusterFieldHint {
                    present_count: 1,
                    numeric_count: 0,
                    min_number: None,
                    max_number: None,
                },
            );
        }
        f2.insert(
            "overflow".into(),
            ClusterFieldHint {
                present_count: 1,
                numeric_count: 0,
                min_number: None,
                max_number: None,
            },
        );
        let full_a = make_cluster_with_hints(Some(ClusterFilterHints {
            row_count: 1,
            fields: f1,
            fields_truncated: false,
        }));
        let extra_b = make_cluster_with_hints(Some(ClusterFilterHints {
            row_count: 1,
            fields: f2,
            fields_truncated: false,
        }));
        assert!(ClusterFilterHints::merge_from_clusters([&full_a, &extra_b]).is_none());

        let max_rows_a = make_cluster_with_hints(Some(ClusterFilterHints {
            row_count: u64::MAX,
            fields: BTreeMap::new(),
            fields_truncated: false,
        }));
        let one_row_b = make_cluster_with_hints(Some(ClusterFilterHints {
            row_count: 1,
            fields: BTreeMap::new(),
            fields_truncated: false,
        }));
        assert!(ClusterFilterHints::merge_from_clusters([&max_rows_a, &one_row_b]).is_none());
    }

    #[test]
    fn merge_from_hints_table() {
        let h_single = ClusterFilterHints {
            row_count: 3,
            fields: BTreeMap::from([(
                "shard".into(),
                ClusterFieldHint {
                    present_count: 3,
                    numeric_count: 3,
                    min_number: Some(serde_json::json!(10).as_number().unwrap().clone()),
                    max_number: Some(serde_json::json!(10).as_number().unwrap().clone()),
                },
            )]),
            fields_truncated: false,
        };
        let h_other = ClusterFilterHints {
            row_count: 5,
            fields: BTreeMap::from([(
                "shard".into(),
                ClusterFieldHint {
                    present_count: 4,
                    numeric_count: 4,
                    min_number: Some(serde_json::json!(2).as_number().unwrap().clone()),
                    max_number: Some(serde_json::json!(20).as_number().unwrap().clone()),
                },
            )]),
            fields_truncated: false,
        };
        let h_truncated = ClusterFilterHints {
            row_count: 1,
            fields: BTreeMap::new(),
            fields_truncated: true,
        };
        let h_invalid_count = ClusterFilterHints {
            row_count: 1,
            fields: BTreeMap::from([(
                "bad".into(),
                ClusterFieldHint {
                    present_count: 2,
                    numeric_count: 0,
                    min_number: None,
                    max_number: None,
                },
            )]),
            fields_truncated: false,
        };
        let h_invalid_range = ClusterFilterHints {
            row_count: 2,
            fields: BTreeMap::from([(
                "bad".into(),
                ClusterFieldHint {
                    present_count: 2,
                    numeric_count: 2,
                    min_number: Some(serde_json::json!(9).as_number().unwrap().clone()),
                    max_number: Some(serde_json::json!(3).as_number().unwrap().clone()),
                },
            )]),
            fields_truncated: false,
        };
        let mut max_fields = BTreeMap::new();
        for i in 0..MAX_FILTER_HINT_FIELDS {
            max_fields.insert(
                format!("f{i}"),
                ClusterFieldHint {
                    present_count: 1,
                    numeric_count: 0,
                    min_number: None,
                    max_number: None,
                },
            );
        }
        let h_full = ClusterFilterHints {
            row_count: 1,
            fields: max_fields,
            fields_truncated: false,
        };
        let h_extra_field = ClusterFilterHints {
            row_count: 1,
            fields: BTreeMap::from([(
                "overflow".into(),
                ClusterFieldHint {
                    present_count: 1,
                    numeric_count: 0,
                    min_number: None,
                    max_number: None,
                },
            )]),
            fields_truncated: false,
        };
        let h_overflow_rows = ClusterFilterHints {
            row_count: u64::MAX,
            fields: BTreeMap::new(),
            fields_truncated: false,
        };
        let h_one_row = ClusterFilterHints {
            row_count: 1,
            fields: BTreeMap::new(),
            fields_truncated: false,
        };

        let expected_union = ClusterFilterHints {
            row_count: 8,
            fields: BTreeMap::from([(
                "shard".into(),
                ClusterFieldHint {
                    present_count: 7,
                    numeric_count: 7,
                    min_number: Some(serde_json::json!(2).as_number().unwrap().clone()),
                    max_number: Some(serde_json::json!(20).as_number().unwrap().clone()),
                },
            )]),
            fields_truncated: false,
        };

        struct MergeHintsCase<'a> {
            name: &'a str,
            input: Vec<Option<&'a ClusterFilterHints>>,
            expected: Option<ClusterFilterHints>,
        }
        let cases = [
            MergeHintsCase {
                name: "empty",
                input: vec![],
                expected: Some(ClusterFilterHints::default()),
            },
            MergeHintsCase {
                name: "single_valid",
                input: vec![Some(&h_single)],
                expected: Some(h_single.clone()),
            },
            MergeHintsCase {
                name: "multi_range_union",
                input: vec![Some(&h_single), Some(&h_other)],
                expected: Some(expected_union),
            },
            MergeHintsCase {
                name: "missing_item",
                input: vec![Some(&h_single), None],
                expected: None,
            },
            MergeHintsCase {
                name: "truncated_item",
                input: vec![Some(&h_single), Some(&h_truncated)],
                expected: None,
            },
            MergeHintsCase {
                name: "invalid_present_count",
                input: vec![Some(&h_single), Some(&h_invalid_count)],
                expected: None,
            },
            MergeHintsCase {
                name: "invalid_min_gt_max",
                input: vec![Some(&h_single), Some(&h_invalid_range)],
                expected: None,
            },
            MergeHintsCase {
                name: "exceeds_max_fields",
                input: vec![Some(&h_full), Some(&h_extra_field)],
                expected: None,
            },
            MergeHintsCase {
                name: "row_count_overflow",
                input: vec![Some(&h_overflow_rows), Some(&h_one_row)],
                expected: None,
            },
        ];

        for case in cases {
            assert_eq!(
                ClusterFilterHints::merge_from_hints(case.input),
                case.expected,
                "case {}",
                case.name
            );
        }
    }
}
