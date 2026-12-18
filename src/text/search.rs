#[cfg(feature = "lexical-search")]
use super::field_postings::{
    BaseFieldPostings, FieldPostings, count_excluded_pairs, lookup_doc_pair, sum_excluded_pairs,
};
use super::{
    BRANCH_CANDIDATES, Error, HybridHit, MAX_RRF_CONSTANT, MAX_TEXT_FIELD_NAME_BYTES,
    MAX_TEXT_FIELD_WEIGHT, MAX_TEXT_FIELDS, MIN_TEXT_FIELD_WEIGHT, RRF_CONSTANT, Result, TextHit,
    corrupt,
};
#[cfg(feature = "lexical-search")]
use super::{MAX_QUERY_BYTES, MAX_QUERY_TERMS, TextIndex};
#[cfg(feature = "lexical-search")]
use crate::model::{IndexSchema, VersionedDocument};
use crate::query::{self, Filter, SearchHit};
#[cfg(feature = "lexical-search")]
use serde_json::Value;
#[cfg(feature = "lexical-search")]
use std::cmp::Ordering;
use std::collections::BTreeMap;
#[cfg(feature = "lexical-search")]
use std::collections::{BTreeSet, BinaryHeap};
#[cfg(feature = "lexical-search")]
use tantivy::{
    TantivyDocument, Term,
    collector::TopDocs,
    query::{BooleanQuery, ConstScoreQuery, EnableScoring, Occur, Query, TermQuery},
    schema::{Field, IndexRecordOption, Value as TantivyValue},
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FusionStrategy {
    Rrf { k: usize },
    Linear { alpha: f64 },
}

#[derive(Debug, Clone, Copy)]
pub struct HybridSearchOptions<'a> {
    pub query_vector: &'a [f32],
    pub text_query: &'a str,
    pub top_k: usize,
    pub filter: Option<&'a Filter>,
    pub fusion: FusionStrategy,
    pub text_fields: Option<&'a BTreeMap<String, f64>>,
}

pub fn validate_text_fields(fields: &BTreeMap<String, f64>) -> Result<()> {
    if !(1..=MAX_TEXT_FIELDS).contains(&fields.len()) {
        return Err(Error::Invalid(
            "text_fields must contain between 1 and 16 entries".into(),
        ));
    }
    for (name, &weight) in fields {
        if name.is_empty() || name.len() > MAX_TEXT_FIELD_NAME_BYTES {
            return Err(Error::Invalid(
                "text_fields key must be 1..=128 bytes".into(),
            ));
        }
        if !weight.is_finite() || !(MIN_TEXT_FIELD_WEIGHT..=MAX_TEXT_FIELD_WEIGHT).contains(&weight)
        {
            return Err(Error::Invalid(
                "text_fields weight must be finite and between 0.01 and 100.0".into(),
            ));
        }
    }
    Ok(())
}

impl Default for FusionStrategy {
    fn default() -> Self {
        Self::Rrf { k: RRF_CONSTANT }
    }
}

pub fn validate_fusion_strategy(strategy: FusionStrategy) -> Result<()> {
    match strategy {
        FusionStrategy::Rrf { k } => {
            if !(1..=MAX_RRF_CONSTANT).contains(&k) {
                return Err(Error::Invalid(
                    "RRF constant k must be between 1 and 10000".into(),
                ));
            }
        }
        FusionStrategy::Linear { alpha } => {
            if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
                return Err(Error::Invalid(
                    "linear fusion alpha must be finite and between 0.0 and 1.0".into(),
                ));
            }
        }
    }
    Ok(())
}

#[cfg(feature = "lexical-search")]
impl TextIndex {
    pub fn search(
        &self,
        query_text: &str,
        top_k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<TextHit>> {
        static EMPTY: BTreeSet<String> = BTreeSet::new();
        self.search_excluding(query_text, top_k, filter, &EMPTY)
    }

    pub fn search_excluding(
        &self,
        query_text: &str,
        top_k: usize,
        filter: Option<&Filter>,
        excluded_keys: &BTreeSet<String>,
    ) -> Result<Vec<TextHit>> {
        self.search_excluding_inner(query_text, top_k, filter, excluded_keys, true)
    }

    pub fn search_excluding_without_pushdown(
        &self,
        query_text: &str,
        top_k: usize,
        filter: Option<&Filter>,
        excluded_keys: &BTreeSet<String>,
    ) -> Result<Vec<TextHit>> {
        self.search_excluding_inner(query_text, top_k, filter, excluded_keys, false)
    }

    fn build_text_query(&self, terms: &BTreeSet<String>) -> BooleanQuery {
        let clauses = terms
            .iter()
            .map(|term| {
                (
                    Occur::Should,
                    Box::new(TermQuery::new(
                        Term::from_field_text(self.text, term),
                        IndexRecordOption::WithFreqs,
                    )) as Box<dyn Query>,
                )
            })
            .collect();
        BooleanQuery::new(clauses)
    }

    fn search_excluding_inner(
        &self,
        query_text: &str,
        top_k: usize,
        filter: Option<&Filter>,
        excluded_keys: &BTreeSet<String>,
        allow_pushdown: bool,
    ) -> Result<Vec<TextHit>> {
        validate_query(query_text, top_k, filter)?;
        let terms = analyzed_terms(query_text)?;
        let searcher = self.reader.searcher();
        if allow_pushdown
            && self.single_sorted_segment
            && excluded_keys.is_empty()
            && s3v_query::snapshot::current_shard_key_ownership().is_none()
        {
            let exact_pushed = filter.and_then(|f| {
                self.metadata
                    .and_then(|mf| build_pushdown_filter_query(mf, f, true))
            });
            if filter.is_none() || exact_pushed.is_some() {
                let text_query = self.build_text_query(&terms);
                let wand_query: Box<dyn Query> = match exact_pushed {
                    Some(pushed) => Box::new(BooleanQuery::new(vec![
                        (Occur::Must, Box::new(text_query)),
                        (Occur::Must, Box::new(ConstScoreQuery::new(pushed, 0.0))),
                    ])),
                    None => Box::new(text_query),
                };
                let top_docs = searcher
                    .search(&*wand_query, &TopDocs::with_limit(top_k).order_by_score())
                    .map_err(|_| corrupt("Tantivy WAND search failed"))?;
                let mut hits = Vec::with_capacity(top_docs.len());
                let mut mismatch = false;
                for (score, addr) in top_docs {
                    if addr.segment_ord != 0 {
                        mismatch = true;
                        break;
                    }
                    let Some(member) = self.members.get(addr.doc_id as usize) else {
                        return Err(corrupt("invalid Tantivy WAND document"));
                    };
                    if !score.is_finite() || score < 0.0 {
                        return Err(corrupt("invalid Tantivy WAND score"));
                    }
                    if filter.is_some_and(|f| !query::matches(f, &member.metadata)) {
                        mismatch = true;
                        break;
                    }
                    hits.push(TextHit {
                        key: member.key.clone(),
                        score: f64::from(score),
                        sequence: member.sequence,
                    });
                }
                if !mismatch {
                    hits.sort_by(|a, b| {
                        b.score.total_cmp(&a.score).then_with(|| a.key.cmp(&b.key))
                    });
                    return Ok(hits);
                }
            }
        }
        let text_query = self.build_text_query(&terms);
        let query: Box<dyn Query> = if allow_pushdown
            && let Some(metadata_field) = self.metadata
            && let Some(pushed) = filter.and_then(|f| pushdown_filter_query(metadata_field, f))
        {
            Box::new(BooleanQuery::new(vec![
                (Occur::Must, Box::new(text_query)),
                (Occur::Must, Box::new(ConstScoreQuery::new(pushed, 0.0))),
            ]))
        } else {
            Box::new(text_query)
        };
        let weight = query
            .weight(EnableScoring::enabled_from_searcher(&searcher))
            .map_err(|_| corrupt("Tantivy scoring failed"))?;
        let skip_empty = excluded_keys.is_empty();
        let mut heap: BinaryHeap<MinHeapHit> = BinaryHeap::with_capacity(top_k);
        for segment in searcher.segment_readers() {
            let ordinals = segment
                .fast_fields()
                .u64("ordinal")
                .map_err(|_| corrupt("Tantivy ordinal field missing"))?;
            let mut bad = false;
            weight
                .for_each(segment, &mut |doc_id, score| {
                    let Some(position) = ordinals.first(doc_id) else {
                        bad = true;
                        return;
                    };
                    let Some(member) = usize::try_from(position)
                        .ok()
                        .and_then(|position| self.members.get(position))
                    else {
                        bad = true;
                        return;
                    };
                    if !score.is_finite() || score < 0. {
                        bad = true;
                        return;
                    }
                    if (!skip_empty && excluded_keys.contains(&member.key))
                        || !s3v_query::snapshot::shard_owns_key(&member.key)
                        || filter.is_some_and(|f| !query::matches(f, &member.metadata))
                    {
                        return;
                    }
                    let score = f64::from(score);
                    if heap.len() >= top_k
                        && let Some(worst) = heap.peek()
                    {
                        let beats_worst = score
                            .total_cmp(&worst.0.score)
                            .then_with(|| worst.0.key.as_str().cmp(member.key.as_str()));
                        if beats_worst != Ordering::Greater {
                            return;
                        }
                        heap.pop();
                    }
                    heap.push(MinHeapHit(TextHit {
                        key: member.key.clone(),
                        score,
                        sequence: member.sequence,
                    }));
                })
                .map_err(|_| corrupt("Tantivy postings failed"))?;
            if bad {
                return Err(corrupt("invalid Tantivy scored document"));
            }
        }
        let mut hits: Vec<TextHit> = heap.into_iter().map(|entry| entry.0).collect();
        hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.key.cmp(&b.key)));
        Ok(hits)
    }

    pub fn score_tail_with_base_stats(
        &self,
        query_text: &str,
        top_k: usize,
        filter: Option<&Filter>,
        superseded: &BTreeSet<String>,
        live_tail: &BTreeMap<String, VersionedDocument>,
    ) -> Result<Vec<TextHit>> {
        validate_query(query_text, top_k, filter)?;
        if live_tail.is_empty() {
            return Ok(Vec::new());
        }
        let terms = analyzed_terms(query_text)?;
        let term_list: Vec<String> = terms.into_iter().collect();

        let searcher = self.reader.searcher();
        let n_base = searcher.num_docs();
        let mut excluded_indices: Vec<u32> = superseded
            .iter()
            .filter_map(|key| {
                self.members
                    .binary_search_by(|member| member.key.as_str().cmp(key.as_str()))
                    .ok()
                    .and_then(|idx| u32::try_from(idx).ok())
            })
            .collect();
        excluded_indices.sort_unstable();
        excluded_indices.dedup();
        let superseded_in_base = excluded_indices.len() as u64;
        let n_total = n_base.saturating_sub(superseded_in_base) + live_tail.len() as u64;

        let mut analyzer = default_analyzer()?;
        let mut tail_df = vec![0u64; term_list.len()];
        let mut tail_total_tokens = 0u64;
        struct TailDocStats<'a> {
            record: &'a VersionedDocument,
            doc_len: u64,
            term_freqs: Vec<u64>,
            passes_filter: bool,
        }
        let mut parsed_tail = Vec::with_capacity(live_tail.len());
        for record in live_tail.values() {
            let mut doc_len = 0u64;
            let mut tfs = vec![0u64; term_list.len()];
            if let Some(text) = record.document.text.as_deref() {
                let mut stream = analyzer.token_stream(text);
                while stream.advance() {
                    doc_len = doc_len.saturating_add(1);
                    let tok = stream.token().text.as_str();
                    if let Ok(idx) = term_list.binary_search_by(|term| term.as_str().cmp(tok)) {
                        if tfs[idx] == 0 {
                            tail_df[idx] = tail_df[idx].saturating_add(1);
                        }
                        tfs[idx] = tfs[idx].saturating_add(1);
                    }
                }
            }
            tail_total_tokens = tail_total_tokens.saturating_add(doc_len);
            let passes_filter = filter.is_none_or(|f| query::matches(f, &record.document.metadata));
            parsed_tail.push(TailDocStats {
                record,
                doc_len,
                term_freqs: tfs,
                passes_filter,
            });
        }

        let base_text_postings = self.field_postings.fields.get("text");
        let excluded_tokens = base_text_postings
            .map_or(0, |fp| sum_excluded_pairs(&fp.doc_lens, &excluded_indices))
            .min(self.total_tokens);
        let base_active_tokens = self.total_tokens.saturating_sub(excluded_tokens);
        let avgdl = ((base_active_tokens.saturating_add(tail_total_tokens)) as f64
            / n_total.max(1) as f64)
            .max(1.0);
        const K1: f64 = 1.2;
        const B: f64 = 0.75;

        let mut idfs = Vec::with_capacity(term_list.len());
        for (idx, term) in term_list.iter().enumerate() {
            let base_df = searcher
                .doc_freq(&Term::from_field_text(self.text, term))
                .map_err(|_| corrupt("Tantivy doc_freq failed"))?;
            let excluded_df = base_text_postings
                .and_then(|fp| fp.terms.get(term.as_str()))
                .map_or(0, |postings| {
                    count_excluded_pairs(postings, &excluded_indices)
                })
                .min(base_df);
            let active_base_df = base_df.saturating_sub(excluded_df);
            let df_total = active_base_df.saturating_add(tail_df[idx]).min(n_total);
            let idf =
                (1.0 + ((n_total as f64 - df_total as f64 + 0.5) / (df_total as f64 + 0.5))).ln();
            idfs.push(idf);
        }

        let mut hits = Vec::with_capacity(parsed_tail.len().min(top_k));
        for doc in parsed_tail {
            if !doc.passes_filter || !s3v_query::snapshot::shard_owns_key(&doc.record.document.key)
            {
                continue;
            }
            let mut score = 0.0_f64;
            let mut matched = false;
            for (idx, &tf) in doc.term_freqs.iter().enumerate() {
                if tf == 0 {
                    continue;
                }
                matched = true;
                let tf_f = tf as f64;
                let norm = K1 * (1.0 - B + B * (doc.doc_len as f64 / avgdl));
                score += idfs[idx] * (tf_f * (K1 + 1.0) / (tf_f + norm));
            }
            if matched {
                hits.push(TextHit {
                    key: doc.record.document.key.clone(),
                    score,
                    sequence: doc.record.sequence,
                });
            }
        }
        hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.key.cmp(&b.key)));
        hits.truncate(top_k);
        Ok(hits)
    }

    pub fn search_weighted_fields(
        &self,
        query_text: &str,
        text_fields: &BTreeMap<String, f64>,
        top_k: usize,
        filter: Option<&Filter>,
        excluded_keys: &BTreeSet<String>,
    ) -> Result<Vec<TextHit>> {
        static EMPTY_TAIL: BTreeMap<String, VersionedDocument> = BTreeMap::new();
        let (base_hits, _) = self.score_weighted_fields_corpus(
            query_text,
            text_fields,
            top_k,
            filter,
            excluded_keys,
            &EMPTY_TAIL,
            false,
        )?;
        Ok(base_hits)
    }

    pub fn score_tail_weighted_fields(
        &self,
        query_text: &str,
        text_fields: &BTreeMap<String, f64>,
        top_k: usize,
        filter: Option<&Filter>,
        superseded: &BTreeSet<String>,
        live_tail: &BTreeMap<String, VersionedDocument>,
    ) -> Result<Vec<TextHit>> {
        if live_tail.is_empty() {
            return Ok(Vec::new());
        }
        let (_, tail_hits) = self.score_weighted_fields_corpus(
            query_text,
            text_fields,
            top_k,
            filter,
            superseded,
            live_tail,
            true,
        )?;
        Ok(tail_hits)
    }

    pub(super) fn stored_text_by_ordinal(&self) -> Result<Vec<Option<String>>> {
        let mut texts = vec![None; self.members.len()];
        let searcher = self.reader.searcher();
        for (segment_ord, segment) in searcher.segment_readers().iter().enumerate() {
            let ordinals = segment
                .fast_fields()
                .u64("ordinal")
                .map_err(|_| corrupt("Tantivy ordinal field missing"))?;
            for doc_id in 0..segment.max_doc() {
                let Some(position) = ordinals.first(doc_id) else {
                    return Err(corrupt("Tantivy ordinal missing"));
                };
                let idx = usize::try_from(position)
                    .ok()
                    .filter(|&p| p < self.members.len())
                    .ok_or_else(|| corrupt("Tantivy ordinal out of range"))?;
                let stored: TantivyDocument = searcher
                    .doc(tantivy::DocAddress::new(segment_ord as u32, doc_id))
                    .map_err(|_| corrupt("invalid Tantivy stored document"))?;
                texts[idx] = stored
                    .get_first(self.text)
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned);
            }
        }
        Ok(texts)
    }

    #[allow(clippy::too_many_arguments)]
    fn score_weighted_fields_corpus(
        &self,
        query_text: &str,
        text_fields: &BTreeMap<String, f64>,
        top_k: usize,
        filter: Option<&Filter>,
        excluded_keys: &BTreeSet<String>,
        live_tail: &BTreeMap<String, VersionedDocument>,
        score_tail: bool,
    ) -> Result<(Vec<TextHit>, Vec<TextHit>)> {
        validate_query(query_text, top_k, filter)?;
        validate_text_fields(text_fields)?;
        let term_list: Vec<String> = analyzed_terms(query_text)?.into_iter().collect();
        let field_entries: Vec<(&str, f64)> = text_fields
            .iter()
            .map(|(name, &weight)| (name.as_str(), weight))
            .collect();
        self.score_weighted_fields_from_postings(
            &self.field_postings,
            &term_list,
            &field_entries,
            top_k,
            filter,
            excluded_keys,
            live_tail,
            score_tail,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn score_weighted_fields_from_postings(
        &self,
        base_postings: &BaseFieldPostings,
        term_list: &[String],
        field_entries: &[(&str, f64)],
        top_k: usize,
        filter: Option<&Filter>,
        excluded_keys: &BTreeSet<String>,
        live_tail: &BTreeMap<String, VersionedDocument>,
        score_tail: bool,
    ) -> Result<(Vec<TextHit>, Vec<TextHit>)> {
        let mut excluded_indices: Vec<u32> = excluded_keys
            .iter()
            .filter_map(|key| {
                self.members
                    .binary_search_by(|member| member.key.as_str().cmp(key.as_str()))
                    .ok()
                    .and_then(|idx| u32::try_from(idx).ok())
            })
            .collect();
        excluded_indices.sort_unstable();
        excluded_indices.dedup();

        let mut field_df = vec![vec![0u64; term_list.len()]; field_entries.len()];
        let mut field_total_tokens = vec![0u64; field_entries.len()];

        for (field_idx, (field_name, _)) in field_entries.iter().enumerate() {
            if let Some(fp) = base_postings.fields.get(*field_name) {
                let excluded_tokens = sum_excluded_pairs(&fp.doc_lens, &excluded_indices);
                field_total_tokens[field_idx] = fp.total_tokens.saturating_sub(excluded_tokens);
                for (term_idx, term) in term_list.iter().enumerate() {
                    if let Some(postings) = fp.terms.get(term.as_str()) {
                        let excluded_df = count_excluded_pairs(postings, &excluded_indices);
                        field_df[field_idx][term_idx] =
                            (postings.len() as u64).saturating_sub(excluded_df);
                    }
                }
            }
        }

        struct TailDocEntry<'a> {
            key: &'a str,
            sequence: u64,
            passes_filter: bool,
            field_tfs: Vec<(u64, Vec<u64>)>,
        }
        let mut tail_docs = Vec::with_capacity(live_tail.len());
        if !live_tail.is_empty() {
            let mut analyzer = default_analyzer()?;
            for record in live_tail.values() {
                let passes_filter = if score_tail {
                    filter.is_none_or(|f| query::matches(f, &record.document.metadata))
                } else {
                    false
                };
                let mut field_tfs = Vec::with_capacity(field_entries.len());
                for (field_idx, (field_name, _)) in field_entries.iter().enumerate() {
                    let raw = if *field_name == "text" {
                        record.document.text.as_deref()
                    } else {
                        record
                            .document
                            .metadata
                            .get(*field_name)
                            .and_then(Value::as_str)
                    };
                    let mut len = 0u64;
                    let mut tfs = vec![0u64; term_list.len()];
                    if let Some(value) = raw {
                        let mut stream = analyzer.token_stream(value);
                        while stream.advance() {
                            len = len.saturating_add(1);
                            let tok = stream.token().text.as_str();
                            if let Ok(idx) =
                                term_list.binary_search_by(|term| term.as_str().cmp(tok))
                            {
                                if tfs[idx] == 0 {
                                    field_df[field_idx][idx] =
                                        field_df[field_idx][idx].saturating_add(1);
                                }
                                tfs[idx] = tfs[idx].saturating_add(1);
                            }
                        }
                    }
                    field_total_tokens[field_idx] =
                        field_total_tokens[field_idx].saturating_add(len);
                    field_tfs.push((len, tfs));
                }
                if score_tail {
                    tail_docs.push(TailDocEntry {
                        key: &record.document.key,
                        sequence: record.sequence,
                        passes_filter,
                        field_tfs,
                    });
                }
            }
        }

        let active_base = self.members.len().saturating_sub(excluded_indices.len());
        let n_total = active_base.saturating_add(live_tail.len()).max(1) as f64;
        const K1: f64 = 1.2;
        const B: f64 = 0.75;
        let avgdl: Vec<f64> = field_total_tokens
            .iter()
            .map(|&total| (total as f64 / n_total).max(1.0))
            .collect();
        let idfs: Vec<Vec<f64>> = field_df
            .iter()
            .map(|dfs| {
                dfs.iter()
                    .map(|&df| (1.0 + ((n_total - df as f64 + 0.5) / (df as f64 + 0.5))).ln())
                    .collect()
            })
            .collect();

        if score_tail {
            let mut tail_hits = Vec::new();
            for doc in tail_docs {
                if !doc.passes_filter || !s3v_query::snapshot::shard_owns_key(doc.key) {
                    continue;
                }
                let mut total_score = 0.0_f64;
                let mut matched = false;
                for (field_idx, &(_, weight)) in field_entries.iter().enumerate() {
                    let (doc_len, ref tfs) = doc.field_tfs[field_idx];
                    if doc_len == 0 {
                        continue;
                    }
                    let norm = K1 * (1.0 - B + B * (doc_len as f64 / avgdl[field_idx]));
                    for (term_idx, &tf) in tfs.iter().enumerate() {
                        if tf == 0 {
                            continue;
                        }
                        matched = true;
                        let tf_f = tf as f64;
                        total_score += weight
                            * idfs[field_idx][term_idx]
                            * (tf_f * (K1 + 1.0) / (tf_f + norm));
                    }
                }
                if matched {
                    tail_hits.push(TextHit {
                        key: doc.key.to_owned(),
                        score: total_score,
                        sequence: doc.sequence,
                    });
                }
            }
            tail_hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.key.cmp(&b.key)));
            tail_hits.truncate(top_k);
            return Ok((Vec::new(), tail_hits));
        }

        let field_refs: Vec<Option<&FieldPostings>> = field_entries
            .iter()
            .map(|(name, _)| base_postings.fields.get(*name))
            .collect();
        let mut per_doc: BTreeMap<u32, Vec<(usize, usize, u32)>> = BTreeMap::new();
        for (field_idx, fp_opt) in field_refs.iter().enumerate() {
            let Some(fp) = fp_opt else {
                continue;
            };
            for (term_idx, term) in term_list.iter().enumerate() {
                let Some(postings) = fp.terms.get(term.as_str()) else {
                    continue;
                };
                for &(doc_idx, tf) in postings {
                    if !excluded_indices.is_empty()
                        && excluded_indices.binary_search(&doc_idx).is_ok()
                    {
                        continue;
                    }
                    per_doc
                        .entry(doc_idx)
                        .or_default()
                        .push((field_idx, term_idx, tf));
                }
            }
        }

        let mut heap: BinaryHeap<MinHeapHit> = BinaryHeap::with_capacity(top_k);
        for (doc_idx, matches) in per_doc {
            let member = &self.members[doc_idx as usize];
            if !s3v_query::snapshot::shard_owns_key(&member.key)
                || filter.is_some_and(|f| !query::matches(f, &member.metadata))
            {
                continue;
            }
            let mut total_score = 0.0_f64;
            let mut cached_field: Option<(usize, f64)> = None;
            for (field_idx, term_idx, tf) in matches {
                let norm = match cached_field {
                    Some((prev_idx, prev_norm)) if prev_idx == field_idx => prev_norm,
                    _ => {
                        let doc_len = field_refs[field_idx]
                            .map_or(0, |fp| lookup_doc_pair(&fp.doc_lens, doc_idx));
                        if doc_len == 0 {
                            continue;
                        }
                        let norm = K1 * (1.0 - B + B * (f64::from(doc_len) / avgdl[field_idx]));
                        cached_field = Some((field_idx, norm));
                        norm
                    }
                };
                let tf_f = f64::from(tf);
                total_score += field_entries[field_idx].1
                    * idfs[field_idx][term_idx]
                    * (tf_f * (K1 + 1.0) / (tf_f + norm));
            }
            if heap.len() >= top_k
                && let Some(worst) = heap.peek()
            {
                let beats_worst = total_score
                    .total_cmp(&worst.0.score)
                    .then_with(|| worst.0.key.as_str().cmp(member.key.as_str()));
                if beats_worst != Ordering::Greater {
                    continue;
                }
                heap.pop();
            }
            heap.push(MinHeapHit(TextHit {
                key: member.key.clone(),
                score: total_score,
                sequence: member.sequence,
            }));
        }
        let mut base_hits: Vec<TextHit> = heap.into_iter().map(|entry| entry.0).collect();
        base_hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.key.cmp(&b.key)));
        Ok((base_hits, Vec::new()))
    }
}

#[cfg(feature = "lexical-search")]
struct MinHeapHit(TextHit);

#[cfg(feature = "lexical-search")]
impl PartialEq for MinHeapHit {
    fn eq(&self, other: &Self) -> bool {
        self.0.score.total_cmp(&other.0.score) == Ordering::Equal && self.0.key == other.0.key
    }
}

#[cfg(feature = "lexical-search")]
impl Eq for MinHeapHit {}

#[cfg(feature = "lexical-search")]
impl PartialOrd for MinHeapHit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[cfg(feature = "lexical-search")]
impl Ord for MinHeapHit {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap pops the greatest element; order the worst hit as greatest:
        // lower score first, then lexicographically greater key on ties.
        other
            .0
            .score
            .total_cmp(&self.0.score)
            .then_with(|| self.0.key.cmp(&other.0.key))
    }
}

#[cfg(feature = "lexical-search")]
fn exact_f64_integer(f: f64) -> Option<i128> {
    const MIN_I64_F64: f64 = -9_223_372_036_854_775_808.0;
    const TWO_POW_64_F64: f64 = 18_446_744_073_709_551_616.0;
    if !f.is_finite() || f.fract() != 0.0 || !(MIN_I64_F64..TWO_POW_64_F64).contains(&f) {
        return None;
    }
    Some(f.trunc() as i128)
}

#[cfg(feature = "lexical-search")]
fn exact_json_integer(number: &serde_json::Number) -> Option<i128> {
    if let Some(i) = number.as_i64() {
        return Some(i128::from(i));
    }
    if let Some(u) = number.as_u64() {
        return Some(i128::from(u));
    }
    number.as_f64().and_then(exact_f64_integer)
}

#[cfg(feature = "lexical-search")]
fn push_json_number_terms(
    field: Field,
    json_path: &str,
    number: &serde_json::Number,
    queries: &mut Vec<Box<dyn Query>>,
) {
    let base = Term::from_field_json_path(field, json_path, false);
    let mut push_term = |term: Term| {
        queries.push(Box::new(TermQuery::new(term, IndexRecordOption::Basic)));
    };
    if let Some(exact) = exact_json_integer(number) {
        if let Ok(i) = i64::try_from(exact) {
            let mut t = base.clone();
            t.append_type_and_fast_value(i);
            push_term(t);
        }
        if let Ok(u) = u64::try_from(exact) {
            let mut t = base.clone();
            t.append_type_and_fast_value(u);
            push_term(t);
        }
        let f = exact as f64;
        if exact_f64_integer(f) == Some(exact) {
            let mut t = base.clone();
            t.append_type_and_fast_value(f);
            push_term(t);
            if exact == 0 {
                let mut neg_zero = base.clone();
                neg_zero.append_type_and_fast_value(-0.0_f64);
                push_term(neg_zero);
            }
        }
        return;
    }
    if let Some(f) = number.as_f64()
        && f.is_finite()
    {
        let mut t = base;
        t.append_type_and_fast_value(f);
        push_term(t);
    }
}

#[cfg(feature = "lexical-search")]
fn push_json_scalar_terms(
    field: Field,
    json_path: &str,
    value: &Value,
    queries: &mut Vec<Box<dyn Query>>,
) -> bool {
    match value {
        Value::String(text) => {
            let mut term = Term::from_field_json_path(field, json_path, false);
            term.append_type_and_str(text);
            queries.push(Box::new(TermQuery::new(term, IndexRecordOption::Basic)));
            true
        }
        Value::Bool(flag) => {
            let mut term = Term::from_field_json_path(field, json_path, false);
            term.append_type_and_fast_value(*flag);
            queries.push(Box::new(TermQuery::new(term, IndexRecordOption::Basic)));
            true
        }
        Value::Number(number) => {
            let before = queries.len();
            push_json_number_terms(field, json_path, number, queries);
            queries.len() > before
        }
        Value::Null | Value::Array(_) | Value::Object(_) => false,
    }
}

#[cfg(feature = "lexical-search")]
fn queries_union(mut queries: Vec<Box<dyn Query>>) -> Option<Box<dyn Query>> {
    match queries.len() {
        0 => None,
        1 => queries.pop(),
        _ => Some(Box::new(BooleanQuery::union(queries))),
    }
}

#[cfg(feature = "lexical-search")]
fn pushdown_filter_query(metadata_field: Field, filter: &Filter) -> Option<Box<dyn Query>> {
    build_pushdown_filter_query(metadata_field, filter, false)
}

#[cfg(feature = "lexical-search")]
fn build_pushdown_filter_query(
    metadata_field: Field,
    filter: &Filter,
    require_complete: bool,
) -> Option<Box<dyn Query>> {
    match filter {
        Filter::Eq { field, value } => {
            let mut queries = Vec::new();
            if !push_json_scalar_terms(metadata_field, field, value, &mut queries) {
                return None;
            }
            queries_union(queries)
        }
        Filter::NumericEq { field, value } => {
            let mut queries = Vec::new();
            push_json_number_terms(metadata_field, field, value, &mut queries);
            queries_union(queries)
        }
        Filter::In { field, values } => {
            let mut queries = Vec::with_capacity(values.len());
            for value in values {
                if !push_json_scalar_terms(metadata_field, field, value, &mut queries) {
                    return None;
                }
            }
            queries_union(queries)
        }
        Filter::And { filters } => {
            let mut clauses = Vec::new();
            for child in filters {
                match build_pushdown_filter_query(metadata_field, child, require_complete) {
                    Some(q) => clauses.push((Occur::Must, q)),
                    None if require_complete => return None,
                    None => {}
                }
            }
            match clauses.len() {
                0 => None,
                1 => clauses.pop().map(|(_, q)| q),
                _ => Some(Box::new(BooleanQuery::new(clauses))),
            }
        }
        Filter::Or { filters } => {
            let mut queries = Vec::with_capacity(filters.len());
            for child in filters {
                queries.push(build_pushdown_filter_query(
                    metadata_field,
                    child,
                    require_complete,
                )?);
            }
            queries_union(queries)
        }
        // Leave negations, existence checks, and cross-type numeric range bounds
        // to the authoritative post-filter predicate to guarantee zero false negatives.
        Filter::Ne { .. }
        | Filter::NumericNe { .. }
        | Filter::Gt { .. }
        | Filter::Gte { .. }
        | Filter::Lt { .. }
        | Filter::Lte { .. }
        | Filter::Nin { .. }
        | Filter::Exists { .. } => None,
    }
}

#[cfg(feature = "lexical-search")]
pub(super) fn default_analyzer() -> Result<tantivy::tokenizer::TextAnalyzer> {
    tantivy::tokenizer::TokenizerManager::default()
        .get("default")
        .ok_or_else(|| Error::Dependency("standard tokenizer missing".into()))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ShardLexicalStats {
    pub doc_count: u64,
    pub total_tokens: u64,
}

/// Merge and calibrate per-shard BM25 `TextHit` lists into one deterministic
/// top-`top_k` slice ordered by descending calibrated score, then ascending key,
/// preserving the winning caller-supplied shard index (`usize`) for each hit.
///
/// Equal shard populations and equal average document lengths produce a `1.0`
/// calibration factor so balanced hash shards preserve exact raw BM25 order.
pub fn merge_sharded_lexical_hits_with_source(
    shard_hits: Vec<(usize, ShardLexicalStats, Vec<TextHit>)>,
    top_k: usize,
) -> Vec<(usize, TextHit)> {
    if top_k == 0 || shard_hits.is_empty() {
        return Vec::new();
    }
    let non_empty_shards = shard_hits
        .iter()
        .filter(|(_, stats, _)| stats.doc_count > 0)
        .count();
    let total_docs: u64 = shard_hits.iter().map(|(_, s, _)| s.doc_count).sum();
    let total_tokens: u64 = shard_hits.iter().map(|(_, s, _)| s.total_tokens).sum();
    let avg_shard_docs = if non_empty_shards > 0 {
        (total_docs as f64 / non_empty_shards as f64).max(1.0)
    } else {
        0.0
    };
    let global_avgdl = if total_docs > 0 && total_tokens > 0 {
        total_tokens as f64 / total_docs as f64
    } else {
        0.0
    };

    let mut by_key: BTreeMap<String, (usize, TextHit)> = BTreeMap::new();
    for (shard_idx, stats, hits) in shard_hits {
        let scale = if non_empty_shards > 1 && stats.doc_count > 0 {
            let idf_scale =
                ((1.0 + avg_shard_docs).ln() / (1.0 + stats.doc_count as f64).ln()).clamp(0.5, 2.0);
            let len_scale = if global_avgdl > 0.0 && stats.total_tokens > 0 {
                let shard_avgdl = stats.total_tokens as f64 / stats.doc_count as f64;
                (0.25 + 0.75 * (shard_avgdl / global_avgdl)).clamp(0.75, 1.25)
            } else {
                1.0
            };
            idf_scale * len_scale
        } else {
            1.0
        };
        for mut hit in hits {
            if !hit.score.is_finite() || hit.score < 0.0 {
                continue;
            }
            hit.score *= scale;
            if !hit.score.is_finite() {
                continue;
            }
            match by_key.get(&hit.key) {
                Some((_, prev))
                    if (prev.sequence > hit.sequence)
                        || (prev.sequence == hit.sequence
                            && prev.score.total_cmp(&hit.score).is_ge()) => {}
                _ => {
                    by_key.insert(hit.key.clone(), (shard_idx, hit));
                }
            }
        }
    }
    let mut merged: Vec<(usize, TextHit)> = by_key.into_values().collect();
    merged.sort_by(|a, b| {
        b.1.score
            .total_cmp(&a.1.score)
            .then_with(|| a.1.key.cmp(&b.1.key))
    });
    merged.truncate(top_k);
    merged
}

/// Merge and calibrate per-shard BM25 `TextHit` lists into one deterministic
/// top-`top_k` slice ordered by descending calibrated score, then ascending key.
///
/// Equal shard populations and equal average document lengths produce a `1.0`
/// calibration factor so balanced hash shards preserve exact raw BM25 order.
pub fn merge_sharded_lexical_hits(
    shard_hits: Vec<(ShardLexicalStats, Vec<TextHit>)>,
    top_k: usize,
) -> Vec<TextHit> {
    merge_sharded_lexical_hits_with_source(
        shard_hits
            .into_iter()
            .enumerate()
            .map(|(idx, (stats, hits))| (idx, stats, hits))
            .collect(),
        top_k,
    )
    .into_iter()
    .map(|(_, hit)| hit)
    .collect()
}

#[cfg(feature = "lexical-search")]
pub fn merge_lexical_hits(
    base_hits: Vec<TextHit>,
    tail_hits: Vec<TextHit>,
    top_k: usize,
) -> Vec<TextHit> {
    let mut by_key: BTreeMap<String, TextHit> = BTreeMap::new();
    for hit in base_hits {
        by_key.insert(hit.key.clone(), hit);
    }
    for hit in tail_hits {
        by_key.insert(hit.key.clone(), hit);
    }
    let mut merged: Vec<TextHit> = by_key.into_values().collect();
    merged.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.key.cmp(&b.key)));
    merged.truncate(top_k);
    merged
}

#[cfg(feature = "lexical-search")]
pub(super) fn analyzed_terms(query_text: &str) -> Result<BTreeSet<String>> {
    let mut analyzer = default_analyzer()?;
    let mut stream = analyzer.token_stream(query_text);
    let mut terms = BTreeSet::new();
    let mut count = 0;
    while stream.advance() {
        count += 1;
        if count > MAX_QUERY_TERMS {
            return Err(Error::Invalid(
                "text query exceeds 64 analyzed terms".into(),
            ));
        }
        terms.insert(stream.token().text.clone());
    }
    if terms.is_empty() {
        return Err(Error::Invalid(
            "text query requires an analyzed term".into(),
        ));
    }
    Ok(terms)
}
#[cfg(feature = "lexical-search")]
pub fn validate_query(query_text: &str, top_k: usize, filter: Option<&Filter>) -> Result<()> {
    if query_text.len() > MAX_QUERY_BYTES || !(1..=query::MAX_TOP_K).contains(&top_k) {
        return Err(Error::Invalid(
            "text query exceeds byte or top-k bounds".into(),
        ));
    }
    if let Some(filter) = filter {
        query::validate_filter(filter)?;
    }
    analyzed_terms(query_text)?;
    Ok(())
}
#[cfg(feature = "lexical-search")]
pub fn lexical_search(
    schema: &IndexSchema,
    records: &BTreeMap<String, VersionedDocument>,
    query_text: &str,
    top_k: usize,
    filter: Option<&Filter>,
) -> Result<Vec<TextHit>> {
    validate_query(query_text, top_k, filter)?;
    TextIndex::build(schema, records)?.search(query_text, top_k, filter)
}
#[cfg(feature = "lexical-search")]
pub fn hybrid_search(
    schema: &IndexSchema,
    records: &BTreeMap<String, VersionedDocument>,
    vector: &[f32],
    query_text: &str,
    top_k: usize,
    filter: Option<&Filter>,
) -> Result<Vec<HybridHit>> {
    validate_query(query_text, top_k, filter)?;
    query::validate_vector(schema, vector)?;
    let lexical = lexical_search(schema, records, query_text, BRANCH_CANDIDATES, filter)?;
    let vectors = query::exact_search(schema, records, vector, BRANCH_CANDIDATES, filter)?;
    fuse(&lexical, &vectors, top_k)
}
pub fn fuse(lexical: &[TextHit], vectors: &[SearchHit], top_k: usize) -> Result<Vec<HybridHit>> {
    fuse_with_strategy(lexical, vectors, top_k, FusionStrategy::default())
}

pub fn fuse_with_strategy(
    lexical: &[TextHit],
    vectors: &[SearchHit],
    top_k: usize,
    strategy: FusionStrategy,
) -> Result<Vec<HybridHit>> {
    validate_fusion_strategy(strategy)?;
    if !(1..=query::MAX_TOP_K).contains(&top_k)
        || lexical.len() > BRANCH_CANDIDATES
        || vectors.len() > BRANCH_CANDIDATES
    {
        return Err(Error::Invalid("hybrid candidate or top-k bounds".into()));
    }
    let mut max_lexical = 0.0_f64;
    for hit in lexical {
        if !hit.score.is_finite() || hit.score < 0.0 {
            return Err(corrupt("lexical branch contains invalid score"));
        }
        max_lexical = max_lexical.max(hit.score);
    }
    let mut max_vector_sim = 0.0_f64;
    for hit in vectors {
        if !hit.distance.is_finite() {
            return Err(corrupt("vector branch contains non-finite distance"));
        }
        let sim = 1.0 / (1.0 + hit.distance.max(0.0));
        max_vector_sim = max_vector_sim.max(sim);
    }
    let mut hits: BTreeMap<String, HybridHit> = BTreeMap::new();
    let entries = lexical
        .iter()
        .enumerate()
        .map(|(i, h)| {
            let delta = match strategy {
                FusionStrategy::Rrf { k } => 1.0 / (k + i + 1) as f64,
                FusionStrategy::Linear { alpha } => {
                    let lex_norm = if max_lexical > 0.0 {
                        h.score / max_lexical
                    } else {
                        0.0
                    };
                    (1.0 - alpha) * lex_norm
                }
            };
            (true, &h.key, h.sequence, i + 1, delta, h.score, None)
        })
        .chain(vectors.iter().enumerate().map(|(i, h)| {
            let sim = 1.0 / (1.0 + h.distance.max(0.0));
            let delta = match strategy {
                FusionStrategy::Rrf { k } => 1.0 / (k + i + 1) as f64,
                FusionStrategy::Linear { alpha } => {
                    let vec_norm = if max_vector_sim > 0.0 {
                        sim / max_vector_sim
                    } else {
                        0.0
                    };
                    alpha * vec_norm
                }
            };
            (
                false,
                &h.key,
                h.sequence,
                i + 1,
                delta,
                sim,
                Some(h.distance),
            )
        }));
    for (branch, key, sequence, rank, delta, branch_score, distance) in entries {
        query::validate_key(key)?;
        let hit = hits.entry(key.clone()).or_insert_with(|| HybridHit {
            key: key.clone(),
            score: 0.,
            sequence,
            lexical_rank: None,
            vector_rank: None,
            vector_score: None,
            lexical_score: None,
            vector_distance: None,
        });
        if hit.sequence != sequence || sequence == 0 {
            return Err(corrupt("hybrid branches disagree on record version"));
        }
        let branch_rank = if branch {
            &mut hit.lexical_rank
        } else {
            &mut hit.vector_rank
        };
        if branch_rank.is_some() {
            return Err(corrupt("hybrid branch contains duplicate key"));
        }
        *branch_rank = Some(rank);
        if branch {
            hit.lexical_score = Some(branch_score);
        } else {
            hit.vector_score = Some(branch_score);
            hit.vector_distance = distance;
        }
        hit.score += delta;
    }
    let mut hits: Vec<_> = hits.into_values().collect();
    hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.key.cmp(&b.key)));
    hits.truncate(top_k);
    Ok(hits)
}

#[cfg(test)]
mod sharded_lexical_tests {
    use super::*;

    #[test]
    fn balanced_shards_preserve_exact_bm25_scores_and_deterministic_tie_break() {
        let stats = ShardLexicalStats {
            doc_count: 500,
            total_tokens: 10_000,
        };
        let merged = merge_sharded_lexical_hits(
            vec![
                (
                    stats,
                    vec![
                        TextHit {
                            key: "b-key".into(),
                            score: 3.5,
                            sequence: 2,
                        },
                        TextHit {
                            key: "c-key".into(),
                            score: 1.2,
                            sequence: 1,
                        },
                    ],
                ),
                (
                    stats,
                    vec![TextHit {
                        key: "a-key".into(),
                        score: 3.5,
                        sequence: 3,
                    }],
                ),
            ],
            2,
        );
        assert_eq!(merged.len(), 2);
        assert_eq!(merged[0].key, "a-key");
        assert_eq!(merged[1].key, "b-key");
        assert!((merged[0].score - 3.5).abs() < 1e-12);
        assert!((merged[1].score - 3.5).abs() < 1e-12);
    }

    #[test]
    fn skewed_small_shard_idf_is_calibrated_and_empty_or_zero_top_k_handled() {
        assert!(merge_sharded_lexical_hits(vec![], 10).is_empty());
        let s0 = (
            ShardLexicalStats {
                doc_count: 10,
                total_tokens: 100,
            },
            vec![TextHit {
                key: "small-shard-rare".into(),
                score: 2.0,
                sequence: 1,
            }],
        );
        let s1 = (
            ShardLexicalStats {
                doc_count: 1_000,
                total_tokens: 10_000,
            },
            vec![TextHit {
                key: "large-shard-hit".into(),
                score: 3.2,
                sequence: 2,
            }],
        );
        assert!(merge_sharded_lexical_hits(vec![s0.clone(), s1.clone()], 0).is_empty());
        let merged = merge_sharded_lexical_hits(vec![s0, s1], 10);
        assert_eq!(merged.len(), 2);
        assert_eq!(
            merged[0].key, "small-shard-rare",
            "small-shard IDF boost should prevent population skew from burying equal relevance"
        );
    }

    #[test]
    fn merge_sharded_lexical_hits_with_source_tracks_winning_shard_and_ties() {
        let stats = ShardLexicalStats {
            doc_count: 100,
            total_tokens: 1_000,
        };
        let merged = merge_sharded_lexical_hits_with_source(
            vec![
                (
                    3,
                    stats,
                    vec![
                        TextHit {
                            key: "dup-seq".into(),
                            score: 2.0,
                            sequence: 5,
                        },
                        TextHit {
                            key: "equal-tie".into(),
                            score: 3.0,
                            sequence: 4,
                        },
                    ],
                ),
                (
                    7,
                    stats,
                    vec![
                        TextHit {
                            key: "dup-seq".into(),
                            score: 1.5,
                            sequence: 9,
                        },
                        TextHit {
                            key: "equal-tie".into(),
                            score: 3.0,
                            sequence: 4,
                        },
                        TextHit {
                            key: "higher-score-same-seq".into(),
                            score: 4.5,
                            sequence: 2,
                        },
                    ],
                ),
                (
                    1,
                    stats,
                    vec![TextHit {
                        key: "higher-score-same-seq".into(),
                        score: 2.5,
                        sequence: 2,
                    }],
                ),
            ],
            10,
        );
        assert_eq!(merged.len(), 3);
        assert_eq!(merged[0].0, 7);
        assert_eq!(merged[0].1.key, "higher-score-same-seq");
        assert_eq!(merged[1].0, 3);
        assert_eq!(merged[1].1.key, "equal-tie");
        assert_eq!(merged[2].0, 7);
        assert_eq!(merged[2].1.key, "dup-seq");
        assert_eq!(merged[2].1.sequence, 9);
    }
}
