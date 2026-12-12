use super::{Error, Result, corrupt};
use std::cmp::Ordering;
use std::collections::BTreeMap;

pub(super) const FIELD_POSTINGS_FILE: &str = ".s3search_field_postings.zst";
pub(super) const FIELD_POSTINGS_MAGIC: &[u8; 4] = b"S3FP";
const FIELD_POSTINGS_FORMAT_VERSION: u8 = 1;
const MAX_FIELD_POSTINGS_RAW_BYTES: usize = 64 * 1024 * 1024;

#[cfg(feature = "lexical-search")]
#[derive(Debug, Clone, Default)]
pub(super) struct FieldPostings {
    pub(super) total_tokens: u64,
    pub(super) doc_lens: Vec<(u32, u32)>,
    pub(super) terms: BTreeMap<String, Vec<(u32, u32)>>,
}

#[cfg(feature = "lexical-search")]
#[derive(Debug, Clone)]
pub(super) struct BaseFieldPostings {
    pub(super) num_docs: u32,
    pub(super) fields: BTreeMap<String, FieldPostings>,
}

#[cfg(feature = "lexical-search")]
impl BaseFieldPostings {
    pub(super) fn estimated_bytes(&self) -> usize {
        self.fields
            .iter()
            .map(|(name, fp)| {
                64 + name.capacity()
                    + fp.doc_lens.capacity() * std::mem::size_of::<(u32, u32)>()
                    + fp.terms
                        .iter()
                        .map(|(term, postings)| {
                            48 + term.capacity()
                                + postings.capacity() * std::mem::size_of::<(u32, u32)>()
                        })
                        .sum::<usize>()
            })
            .sum()
    }

    pub(super) fn encode_zstd(&self) -> Result<Vec<u8>> {
        let mut raw = Vec::new();
        raw.extend_from_slice(FIELD_POSTINGS_MAGIC);
        raw.push(FIELD_POSTINGS_FORMAT_VERSION);
        push_varint(&mut raw, u64::from(self.num_docs));
        push_varint(&mut raw, self.fields.len() as u64);
        for (name, fp) in &self.fields {
            push_bytes(&mut raw, name.as_bytes());
            push_varint(&mut raw, fp.total_tokens);
            push_delta_pairs(&mut raw, &fp.doc_lens)?;
            push_varint(&mut raw, fp.terms.len() as u64);
            for (term, postings) in &fp.terms {
                push_bytes(&mut raw, term.as_bytes());
                push_delta_pairs(&mut raw, postings)?;
            }
        }
        zstd::bulk::compress(&raw, 3)
            .map_err(|_| corrupt("failed to compress lexical field postings"))
    }

    pub(super) fn decode_zstd(compressed: &[u8], expected_docs: usize) -> Result<Self> {
        use std::io::Read;
        let mut decoder = zstd::stream::read::Decoder::new(compressed)
            .map_err(|_| corrupt("invalid lexical field postings compression"))?;
        let mut raw = Vec::new();
        decoder
            .by_ref()
            .take(MAX_FIELD_POSTINGS_RAW_BYTES as u64 + 1)
            .read_to_end(&mut raw)
            .map_err(|_| corrupt("corrupt lexical field postings stream"))?;
        if raw.len() > MAX_FIELD_POSTINGS_RAW_BYTES {
            return Err(corrupt("oversized lexical field postings payload"));
        }
        let mut cursor = 0usize;
        let magic = take_slice(&raw, &mut cursor, FIELD_POSTINGS_MAGIC.len())?;
        if magic != FIELD_POSTINGS_MAGIC {
            return Err(corrupt("invalid lexical field postings magic"));
        }
        let version = take_slice(&raw, &mut cursor, 1)?[0];
        if version != FIELD_POSTINGS_FORMAT_VERSION {
            return Err(corrupt("unsupported lexical field postings version"));
        }
        let num_docs_u64 = take_varint(&raw, &mut cursor)?;
        let num_docs = u32::try_from(num_docs_u64)
            .map_err(|_| corrupt("lexical field postings doc count overflow"))?;
        if num_docs as usize != expected_docs {
            return Err(corrupt("lexical field postings doc count mismatch"));
        }
        let field_count = usize::try_from(take_varint(&raw, &mut cursor)?)
            .map_err(|_| corrupt("lexical field postings field count overflow"))?;
        let mut fields = BTreeMap::new();
        for _ in 0..field_count {
            let name = take_utf8(&raw, &mut cursor)?;
            let total_tokens = take_varint(&raw, &mut cursor)?;
            let doc_lens = take_delta_pairs(&raw, &mut cursor, num_docs)?;
            let sum_tokens = doc_lens
                .iter()
                .try_fold(0u64, |acc, &(_, len)| acc.checked_add(u64::from(len)))
                .ok_or_else(|| corrupt("lexical field postings token overflow"))?;
            if sum_tokens != total_tokens {
                return Err(corrupt("lexical field postings token count mismatch"));
            }
            let term_count = usize::try_from(take_varint(&raw, &mut cursor)?)
                .map_err(|_| corrupt("lexical field postings term count overflow"))?;
            let mut terms = BTreeMap::new();
            for _ in 0..term_count {
                let term = take_utf8(&raw, &mut cursor)?;
                let postings = take_delta_pairs(&raw, &mut cursor, num_docs)?;
                if terms.insert(term, postings).is_some() {
                    return Err(corrupt("duplicate term in lexical field postings"));
                }
            }
            if fields
                .insert(
                    name,
                    FieldPostings {
                        total_tokens,
                        doc_lens,
                        terms,
                    },
                )
                .is_some()
            {
                return Err(corrupt("duplicate field in lexical field postings"));
            }
        }
        if cursor != raw.len() {
            return Err(corrupt("trailing bytes in lexical field postings"));
        }
        Ok(Self { num_docs, fields })
    }
}

#[cfg(feature = "lexical-search")]
fn push_varint(out: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        out.push(((value as u8) & 0x7f) | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

#[cfg(feature = "lexical-search")]
fn push_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    push_varint(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

#[cfg(feature = "lexical-search")]
fn push_delta_pairs(out: &mut Vec<u8>, pairs: &[(u32, u32)]) -> Result<()> {
    push_varint(out, pairs.len() as u64);
    let mut prev_next = 0u32;
    for &(doc_idx, val) in pairs {
        if val == 0 || doc_idx < prev_next {
            return Err(corrupt("unsorted or zero lexical field posting"));
        }
        push_varint(out, u64::from(doc_idx - prev_next));
        push_varint(out, u64::from(val));
        prev_next = doc_idx
            .checked_add(1)
            .ok_or_else(|| corrupt("lexical posting index overflow"))?;
    }
    Ok(())
}

#[cfg(feature = "lexical-search")]
fn take_slice<'a>(buf: &'a [u8], cursor: &mut usize, len: usize) -> Result<&'a [u8]> {
    let end = cursor
        .checked_add(len)
        .filter(|&end| end <= buf.len())
        .ok_or_else(|| corrupt("truncated lexical field postings"))?;
    let slice = &buf[*cursor..end];
    *cursor = end;
    Ok(slice)
}

#[cfg(feature = "lexical-search")]
fn take_varint(buf: &[u8], cursor: &mut usize) -> Result<u64> {
    let mut result = 0u64;
    let mut shift = 0u32;
    loop {
        let byte = take_slice(buf, cursor, 1)?[0];
        let low = u64::from(byte & 0x7f);
        if shift >= 64 || (shift == 63 && low > 1) {
            return Err(corrupt("lexical field postings varint overflow"));
        }
        result |= low << shift;
        if (byte & 0x80) == 0 {
            return Ok(result);
        }
        shift += 7;
    }
}

#[cfg(feature = "lexical-search")]
fn take_utf8(buf: &[u8], cursor: &mut usize) -> Result<String> {
    let len = usize::try_from(take_varint(buf, cursor)?)
        .map_err(|_| corrupt("lexical field postings string length overflow"))?;
    let bytes = take_slice(buf, cursor, len)?;
    std::str::from_utf8(bytes)
        .map(str::to_owned)
        .map_err(|_| corrupt("invalid UTF-8 in lexical field postings"))
}

#[cfg(feature = "lexical-search")]
fn take_delta_pairs(buf: &[u8], cursor: &mut usize, num_docs: u32) -> Result<Vec<(u32, u32)>> {
    let count = usize::try_from(take_varint(buf, cursor)?)
        .map_err(|_| corrupt("lexical field postings pair count overflow"))?;
    if count > num_docs as usize {
        return Err(corrupt("lexical field postings exceed document count"));
    }
    let mut pairs = Vec::with_capacity(count);
    let mut next_min = 0u64;
    for _ in 0..count {
        let delta = take_varint(buf, cursor)?;
        let val = u32::try_from(take_varint(buf, cursor)?)
            .map_err(|_| corrupt("lexical field postings value overflow"))?;
        let doc_idx_u64 = next_min
            .checked_add(delta)
            .ok_or_else(|| corrupt("lexical field postings doc index overflow"))?;
        let doc_idx = u32::try_from(doc_idx_u64)
            .ok()
            .filter(|&idx| idx < num_docs)
            .ok_or_else(|| corrupt("lexical field postings doc index out of range"))?;
        if val == 0 {
            return Err(corrupt("lexical field postings zero value"));
        }
        pairs.push((doc_idx, val));
        next_min = doc_idx_u64 + 1;
    }
    Ok(pairs)
}

#[cfg(feature = "lexical-search")]
pub(super) fn index_field_tokens(
    postings: &mut BTreeMap<String, FieldPostings>,
    analyzer: &mut tantivy::tokenizer::TextAnalyzer,
    field_name: &str,
    doc_idx: u32,
    raw: &str,
) -> Result<u64> {
    let mut stream = analyzer.token_stream(raw);
    let mut doc_len = 0u64;
    let mut term_counts: BTreeMap<String, u32> = BTreeMap::new();
    while stream.advance() {
        doc_len = doc_len.saturating_add(1);
        let tok = stream.token().text.as_str();
        if let Some(count) = term_counts.get_mut(tok) {
            *count = count.saturating_add(1);
        } else {
            term_counts.insert(tok.to_owned(), 1);
        }
    }
    if doc_len > 0 {
        let doc_len_u32 = u32::try_from(doc_len)
            .map_err(|_| Error::Capacity("document token count overflow".into()))?;
        let entry = postings.entry(field_name.to_owned()).or_default();
        entry.total_tokens = entry.total_tokens.saturating_add(doc_len);
        entry.doc_lens.push((doc_idx, doc_len_u32));
        for (term, tf) in term_counts {
            entry.terms.entry(term).or_default().push((doc_idx, tf));
        }
    }
    Ok(doc_len)
}

#[cfg(feature = "lexical-search")]
pub(super) fn lookup_doc_pair(pairs: &[(u32, u32)], doc_idx: u32) -> u32 {
    pairs
        .binary_search_by_key(&doc_idx, |&(idx, _)| idx)
        .map_or(0, |pos| pairs[pos].1)
}

#[cfg(feature = "lexical-search")]
pub(super) fn sum_excluded_pairs(pairs: &[(u32, u32)], excluded: &[u32]) -> u64 {
    if excluded.is_empty() || pairs.is_empty() {
        return 0;
    }
    let mut sum = 0u64;
    if excluded.len() <= 16 {
        for &doc_idx in excluded {
            sum = sum.saturating_add(u64::from(lookup_doc_pair(pairs, doc_idx)));
        }
        return sum;
    }
    let (mut i, mut j) = (0usize, 0usize);
    while i < pairs.len() && j < excluded.len() {
        match pairs[i].0.cmp(&excluded[j]) {
            Ordering::Less => i += 1,
            Ordering::Greater => j += 1,
            Ordering::Equal => {
                sum = sum.saturating_add(u64::from(pairs[i].1));
                i += 1;
                j += 1;
            }
        }
    }
    sum
}

#[cfg(feature = "lexical-search")]
pub(super) fn count_excluded_pairs(pairs: &[(u32, u32)], excluded: &[u32]) -> u64 {
    if excluded.is_empty() || pairs.is_empty() {
        return 0;
    }
    let mut count = 0u64;
    if excluded.len() <= 16 {
        for &doc_idx in excluded {
            if pairs
                .binary_search_by_key(&doc_idx, |&(idx, _)| idx)
                .is_ok()
            {
                count += 1;
            }
        }
        return count;
    }
    let (mut i, mut j) = (0usize, 0usize);
    while i < pairs.len() && j < excluded.len() {
        match pairs[i].0.cmp(&excluded[j]) {
            Ordering::Less => i += 1,
            Ordering::Greater => j += 1,
            Ordering::Equal => {
                count += 1;
                i += 1;
                j += 1;
            }
        }
    }
    count
}
