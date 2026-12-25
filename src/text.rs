//! Immutable Tantivy BM25 files and bounded, snapshot-local reciprocal rank fusion.
#[cfg(feature = "lexical-search")]
use crate::model::*;
#[cfg(feature = "lexical-search")]
use crate::query::{self, Filter};
use crate::{Error, Result};
#[cfg(feature = "lexical-search")]
use disk_directory::{
    DEFAULT_LEXICAL_TENANT, DiskDirectory, StagePackOutcome, TextDirectory,
    detach_failed_pack_if_unchanged, ensure_staged_pack_dir_with_limit_if,
};
#[cfg(all(test, feature = "lexical-search"))]
use disk_directory::{
    LEXICAL_PACK_MARKER_FILE, dir_total_bytes, dir_tree_bytes, ensure_staged_pack_dir_with_limit,
    tenant_lexical_dir,
};
#[cfg(feature = "lexical-search")]
type OpenedValidatedTextIndex = (
    Index,
    TextDirectory,
    IndexReader,
    TextFields,
    BaseFieldPostings,
);
#[cfg(feature = "lexical-search")]
use field_postings::{BaseFieldPostings, FIELD_POSTINGS_FILE, FieldPostings, index_field_tokens};
#[cfg(feature = "lexical-search")]
use search::{analyzed_terms, default_analyzer};
use serde::{Deserialize, Serialize};
#[cfg(feature = "lexical-search")]
use serde_json::Value;
#[cfg(feature = "lexical-search")]
use sha2::{Digest, Sha256};
#[cfg(feature = "lexical-search")]
use std::collections::{BTreeMap, BTreeSet};
#[cfg(feature = "lexical-search")]
use std::path::{Path, PathBuf};
#[cfg(feature = "lexical-search")]
use std::sync::Arc;
#[cfg(feature = "lexical-search")]
use tantivy::{
    Index, IndexReader, TantivyDocument, Term,
    directory::{Directory, RamDirectory},
    doc,
    indexer::NoMergePolicy,
    schema::{
        FAST, Field, IndexRecordOption, JsonObjectOptions, OwnedValue, STORED, STRING, Schema,
        TEXT, TextFieldIndexing, Value as TantivyValue,
    },
};

mod disk_directory;
#[cfg(feature = "lexical-search")]
mod field_postings;
mod search;
#[cfg(test)]
mod tests;

#[cfg(feature = "lexical-search")]
pub use disk_directory::DEFAULT_LEXICAL_CACHE_MAX_BYTES;
#[cfg(all(test, feature = "lexical-search"))]
pub(crate) use disk_directory::{
    install_stage_before_rename_hook_for_test, wait_for_lexical_cache_purges_for_test,
    wait_for_staging_workers_idle_for_test,
};
pub(crate) use disk_directory::{purge_tenant_lexical_cache, schedule_lexical_cache_fence};
pub use search::{
    FusionStrategy, HybridSearchOptions, ShardLexicalStats, fuse, fuse_with_strategy,
    merge_sharded_lexical_hits, merge_sharded_lexical_hits_with_source, validate_fusion_strategy,
    validate_text_fields,
};
#[cfg(feature = "lexical-search")]
pub use search::{hybrid_search, lexical_search, merge_lexical_hits, validate_query};

pub const MAX_ARCHIVE_BYTES: usize = 32 * 1024 * 1024;
pub const MAX_ARCHIVE_FILES: usize = 128;
pub const MAX_CORPUS_BYTES: usize = 32 * 1024 * 1024;
pub const MAX_CORPUS_RECORDS: usize = 65536;
pub const MAX_TEXT_FIELDS: usize = 16;
pub const MAX_TEXT_FIELD_NAME_BYTES: usize = 128;
pub const MIN_TEXT_FIELD_WEIGHT: f64 = 0.01;
pub const MAX_TEXT_FIELD_WEIGHT: f64 = 100.0;
#[cfg(feature = "lexical-search")]
pub const MAX_QUERY_BYTES: usize = 4096;
#[cfg(feature = "lexical-search")]
pub const MAX_QUERY_TERMS: usize = 64;
pub const BRANCH_CANDIDATES: usize = 100;
pub const RRF_CONSTANT: usize = 60;
pub const MAX_RRF_CONSTANT: usize = 10_000;

#[cfg(feature = "lexical-search")]
const ARCHIVE_FORMAT_VERSION: u32 = 1;
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct TextFile {
    pub name: String,
    pub bytes: Vec<u8>,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct TextArchive {
    pub format_version: u32,
    pub files: Vec<TextFile>,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TextHit {
    pub key: String,
    pub score: f64,
    pub sequence: u64,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct HybridHit {
    pub key: String,
    pub score: f64,
    pub sequence: u64,
    pub lexical_rank: Option<usize>,
    pub vector_rank: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vector_score: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lexical_score: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vector_distance: Option<f64>,
}

fn corrupt(message: &str) -> Error {
    Error::Corrupt(message.into())
}
#[cfg(feature = "lexical-search")]
fn dependency(source: tantivy::TantivyError) -> Error {
    Error::TextIndex { source }
}
#[cfg(feature = "lexical-search")]
struct TextFields {
    schema: Schema,
    key: Field,
    sequence: Field,
    ordinal: Field,
    text: Field,
    digest: Field,
    metadata: Option<Field>,
}

#[cfg(feature = "lexical-search")]
fn fields_v1() -> TextFields {
    let mut schema = Schema::builder();
    let key = schema.add_text_field("key", STRING | STORED);
    let sequence = schema.add_u64_field("sequence", STORED);
    let ordinal = schema.add_u64_field("ordinal", STORED | FAST);
    let text = schema.add_text_field("text", TEXT | STORED);
    let digest = schema.add_text_field("canonical_digest", STORED);
    TextFields {
        schema: schema.build(),
        key,
        sequence,
        ordinal,
        text,
        digest,
        metadata: None,
    }
}

#[cfg(feature = "lexical-search")]
fn fields_v2() -> TextFields {
    let mut schema = Schema::builder();
    let key = schema.add_text_field("key", STRING | STORED);
    let sequence = schema.add_u64_field("sequence", STORED);
    let ordinal = schema.add_u64_field("ordinal", STORED | FAST);
    let text = schema.add_text_field("text", TEXT | STORED);
    let digest = schema.add_text_field("canonical_digest", STORED);
    let metadata_opts = JsonObjectOptions::default().set_indexing_options(
        TextFieldIndexing::default()
            .set_tokenizer("raw")
            .set_index_option(IndexRecordOption::Basic),
    );
    let metadata = schema.add_json_field("metadata", metadata_opts);
    TextFields {
        schema: schema.build(),
        key,
        sequence,
        ordinal,
        text,
        digest,
        metadata: Some(metadata),
    }
}

#[cfg(feature = "lexical-search")]
fn resolve_schema_fields(schema: &Schema) -> Result<TextFields> {
    let v2 = fields_v2();
    if schema == &v2.schema {
        return Ok(v2);
    }
    let v1 = fields_v1();
    if schema == &v1.schema {
        return Ok(v1);
    }
    Err(corrupt("Tantivy schema mismatch"))
}

#[cfg(feature = "lexical-search")]
fn json_value_to_tantivy_owned(value: &Value) -> OwnedValue {
    // Convert strings literally (never coerce RFC3339 strings into Date) so
    // pushdown Term::append_type_and_str always matches indexed JSON metadata.
    match value {
        Value::Null => OwnedValue::Null,
        Value::Bool(b) => OwnedValue::Bool(*b),
        Value::Number(n) => {
            if let Some(v) = n.as_i64() {
                OwnedValue::I64(v)
            } else if let Some(v) = n.as_u64() {
                OwnedValue::U64(v)
            } else if let Some(v) = n.as_f64() {
                OwnedValue::F64(v)
            } else {
                OwnedValue::Null
            }
        }
        Value::String(s) => OwnedValue::Str(s.clone()),
        Value::Array(items) => {
            OwnedValue::Array(items.iter().map(json_value_to_tantivy_owned).collect())
        }
        Value::Object(map) => OwnedValue::Object(
            map.iter()
                .map(|(k, v)| (k.clone(), json_value_to_tantivy_owned(v)))
                .collect(),
        ),
    }
}
/// Canonical SHA-256 stored per document in [`TextIndex::build`] and checked by
/// [`TextIndex::open`] (`verify_membership`). Hashes the full [`VersionedDocument`]
/// (including vector) so opening a canonical checkpoint pack fails closed if any
/// canonical vector, text, metadata, or sequence diverges from the Tantivy pack.
#[cfg(feature = "lexical-search")]
fn canonical_digest(schema: &IndexSchema, record: &VersionedDocument) -> Result<String> {
    Ok(s3v_format::encode_hex_lower(&Sha256::digest(
        serde_json::to_vec(&(schema, record))?,
    )))
}
#[cfg(feature = "lexical-search")]
fn encode_lexical_record(
    schema: &IndexSchema,
    key: &str,
    sequence: u64,
    metadata: &BTreeMap<String, Value>,
    text: &Option<String>,
) -> Result<Vec<u8>> {
    Ok(serde_json::to_vec(&(
        schema, key, sequence, metadata, text,
    ))?)
}
/// Vector-free SHA-256 digest used by [`TextIndex::build_from_lexical_docs`] for
/// persisted `lexical_pack` / Format 16 `lexical_packs`, where only `(schema, key,
/// sequence, metadata, text)` exist and packs are opened via
/// [`TextIndex::open_from_members_for_tenant`].
#[cfg(feature = "lexical-search")]
fn lexical_record_digest(
    schema: &IndexSchema,
    key: &str,
    sequence: u64,
    metadata: &BTreeMap<String, Value>,
    text: &Option<String>,
) -> Result<(usize, String)> {
    let encoded = encode_lexical_record(schema, key, sequence, metadata, text)?;
    let len = encoded.len();
    Ok((len, s3v_format::encode_hex_lower(&Sha256::digest(&encoded))))
}
#[cfg(feature = "lexical-search")]
fn validate_lexical_doc(doc: &LexicalDoc) -> Result<()> {
    if doc
        .text
        .as_ref()
        .is_some_and(|s| s.len() > s3v_format::MAX_TEXT_BYTES)
    {
        return Err(corrupt("invalid lexical document text"));
    }
    if doc.metadata.len() > s3v_format::MAX_METADATA_FIELDS {
        return Err(corrupt("invalid lexical document metadata"));
    }
    for (field, value) in &doc.metadata {
        query::validate_key(field).map_err(|_| corrupt("invalid lexical metadata key"))?;
        if !s3v_filter::is_finite_scalar(value)
            || value
                .as_str()
                .is_some_and(|v| v.len() > s3v_filter::MAX_METADATA_BYTES)
        {
            return Err(corrupt("invalid lexical metadata value"));
        }
    }
    if s3v_format::json_encoded_len(&doc.metadata)
        .map_err(|_| corrupt("invalid lexical metadata encoding"))?
        > s3v_filter::MAX_METADATA_BYTES
    {
        return Err(corrupt("invalid lexical metadata size"));
    }
    Ok(())
}
#[cfg(feature = "lexical-search")]
fn validate_records(
    schema: &IndexSchema,
    records: &BTreeMap<String, VersionedDocument>,
) -> Result<()> {
    validate_records_with_limit(schema, records, MAX_CORPUS_BYTES)
}
#[cfg(feature = "lexical-search")]
fn validate_records_with_limit(
    schema: &IndexSchema,
    records: &BTreeMap<String, VersionedDocument>,
    max_bytes: usize,
) -> Result<()> {
    query::validate_schema(schema)?;
    if records.len() > MAX_CORPUS_RECORDS {
        return Err(Error::Capacity("text corpus exceeds record limit".into()));
    }
    let mut size = 0usize;
    for (key, record) in records {
        query::validate_document(schema, &record.document)
            .map_err(|_| corrupt("invalid canonical text record"))?;
        if key != &record.document.key || record.sequence == 0 {
            return Err(corrupt("canonical text identity mismatch"));
        }
        let lexical_bytes = encode_lexical_record(
            schema,
            &record.document.key,
            record.sequence,
            &record.document.metadata,
            &record.document.text,
        )?
        .len();
        size = size
            .checked_add(lexical_bytes)
            .ok_or_else(|| Error::Capacity("text corpus byte overflow".into()))?;
        if size > max_bytes {
            return Err(Error::Capacity("text corpus exceeds 32 MiB".into()));
        }
    }
    Ok(())
}
#[cfg(feature = "lexical-search")]
fn is_valid_archive_filename(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && name != "."
        && name != ".."
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

#[cfg(feature = "lexical-search")]
pub fn validate_archive(archive: &TextArchive) -> Result<()> {
    if archive.format_version != ARCHIVE_FORMAT_VERSION
        || archive.files.is_empty()
        || archive.files.len() > MAX_ARCHIVE_FILES
    {
        return Err(corrupt("unsupported or oversized Tantivy archive"));
    }
    let mut names = BTreeSet::new();
    let mut size = 0usize;
    for file in &archive.files {
        if !is_valid_archive_filename(&file.name) || !names.insert(file.name.as_str()) {
            return Err(corrupt("invalid or duplicate Tantivy archive filename"));
        }
        size = size
            .checked_add(file.bytes.len())
            .ok_or_else(|| corrupt("Tantivy archive byte overflow"))?;
        if size > MAX_ARCHIVE_BYTES {
            return Err(corrupt("Tantivy archive exceeds 32 MiB"));
        }
    }
    if !names.contains("meta.json") || !names.contains(".managed.json") {
        return Err(corrupt("Tantivy archive metadata missing"));
    }
    Ok(())
}

#[cfg(feature = "lexical-search")]
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct LexicalMember {
    pub key: String,
    pub sequence: u64,
    pub metadata: BTreeMap<String, Value>,
}
#[cfg(feature = "lexical-search")]
#[derive(Debug, Clone)]
pub struct LexicalDoc {
    pub key: String,
    pub sequence: u64,
    pub metadata: BTreeMap<String, Value>,
    pub text: Option<String>,
}
#[cfg(feature = "lexical-search")]
struct LexicalBuildEntry<'a> {
    key: &'a str,
    sequence: u64,
    metadata: &'a BTreeMap<String, Value>,
    text: Option<&'a str>,
    digest: String,
}
/// Holds one immutable corpus; no writer survives build/open and there is no reload.
#[cfg(feature = "lexical-search")]
pub struct TextIndex {
    index: Index,
    reader: IndexReader,
    directory: TextDirectory,
    members: Vec<LexicalMember>,
    total_tokens: u64,
    text: Field,
    metadata: Option<Field>,
    single_sorted_segment: bool,
    field_postings: BaseFieldPostings,
    extra_shards: Vec<Arc<TextIndex>>,
}

#[cfg(feature = "lexical-search")]
fn compute_single_sorted_segment(reader: &IndexReader, member_count: usize) -> Result<bool> {
    let searcher = reader.searcher();
    let segments = searcher.segment_readers();
    if segments.is_empty() {
        return Ok(member_count == 0);
    }
    if segments.len() > 1 {
        return Ok(false);
    }
    let segment = &segments[0];
    if segment.num_docs() != segment.max_doc() || segment.num_docs() as usize != member_count {
        return Ok(false);
    }
    let ordinals = segment
        .fast_fields()
        .u64("ordinal")
        .map_err(|_| corrupt("Tantivy ordinal field missing"))?;
    for doc_id in 0..segment.max_doc() {
        if ordinals.first(doc_id) != Some(u64::from(doc_id)) {
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(feature = "lexical-search")]
impl TextIndex {
    pub fn from_records_members(
        records: &BTreeMap<String, VersionedDocument>,
    ) -> Vec<LexicalMember> {
        records
            .values()
            .map(|r| LexicalMember {
                key: r.document.key.clone(),
                sequence: r.sequence,
                metadata: r.document.metadata.clone(),
            })
            .collect()
    }

    pub fn members(&self) -> &[LexicalMember] {
        &self.members
    }

    pub fn total_tokens(&self) -> u64 {
        self.total_tokens
    }

    pub fn corpus_stats(&self) -> ShardLexicalStats {
        let mut doc_count = self.members.len() as u64;
        let mut total_tokens = self.total_tokens;
        for shard in &self.extra_shards {
            doc_count = doc_count.saturating_add(shard.members.len() as u64);
            total_tokens = total_tokens.saturating_add(shard.total_tokens);
        }
        ShardLexicalStats {
            doc_count,
            total_tokens,
        }
    }

    /// Computes live shard document and token counts across base packs plus `live_tail`.
    ///
    /// Base `LexicalMember` entries do not store per-document token counts, so when base
    /// keys are superseded, remaining base tokens are scaled proportionally by
    /// `remaining_base_docs / base_docs` before adding exact `live_tail` token counts.
    pub fn live_corpus_stats(
        &self,
        superseded: &BTreeSet<String>,
        live_tail: &BTreeMap<String, VersionedDocument>,
    ) -> ShardLexicalStats {
        let base = self.corpus_stats();
        let mut superseded_base_docs = count_superseded_members(self, superseded);
        for shard in &self.extra_shards {
            superseded_base_docs =
                superseded_base_docs.saturating_add(count_superseded_members(shard, superseded));
        }
        let remaining_base_docs = base.doc_count.saturating_sub(superseded_base_docs);
        let remaining_base_tokens = if superseded_base_docs == 0 {
            base.total_tokens
        } else if base.doc_count > 0 {
            ((u128::from(base.total_tokens) * u128::from(remaining_base_docs))
                / u128::from(base.doc_count)) as u64
        } else {
            0
        };
        ShardLexicalStats {
            doc_count: remaining_base_docs.saturating_add(live_tail.len() as u64),
            total_tokens: remaining_base_tokens.saturating_add(count_document_tokens(live_tail)),
        }
    }

    /// Zero-clone layered view over a shared cached delta overlay superseded set
    /// plus request-local WAL deletes and upserts.
    pub fn live_corpus_stats_layered(
        &self,
        superseded: &LayeredSuperseded<'_>,
        live_tail: &LayeredTail<'_>,
    ) -> ShardLexicalStats {
        let base = self.corpus_stats();
        let mut superseded_base_docs = count_superseded_members_layered(self, superseded);
        for shard in &self.extra_shards {
            superseded_base_docs = superseded_base_docs
                .saturating_add(count_superseded_members_layered(shard, superseded));
        }
        let remaining_base_docs = base.doc_count.saturating_sub(superseded_base_docs);
        let remaining_base_tokens = if superseded_base_docs == 0 {
            base.total_tokens
        } else if base.doc_count > 0 {
            ((u128::from(base.total_tokens) * u128::from(remaining_base_docs))
                / u128::from(base.doc_count)) as u64
        } else {
            0
        };
        let (tail_docs, tail_tokens) = count_document_tokens_iter(live_tail.values());
        ShardLexicalStats {
            doc_count: remaining_base_docs.saturating_add(tail_docs),
            total_tokens: remaining_base_tokens.saturating_add(tail_tokens),
        }
    }

    pub fn export_lexical_docs(&self) -> Result<BTreeMap<String, LexicalDoc>> {
        let texts = self.stored_text_by_ordinal()?;
        let mut docs = BTreeMap::new();
        for (member, text) in self.members.iter().zip(texts) {
            docs.insert(
                member.key.clone(),
                LexicalDoc {
                    key: member.key.clone(),
                    sequence: member.sequence,
                    metadata: member.metadata.clone(),
                    text,
                },
            );
        }
        Ok(docs)
    }

    pub fn build(
        schema: &IndexSchema,
        records: &BTreeMap<String, VersionedDocument>,
    ) -> Result<Self> {
        validate_records(schema, records)?;
        let mut entries = Vec::with_capacity(records.len());
        for record in records.values() {
            entries.push(LexicalBuildEntry {
                key: record.document.key.as_str(),
                sequence: record.sequence,
                metadata: &record.document.metadata,
                text: record.document.text.as_deref(),
                digest: canonical_digest(schema, record)?,
            });
        }
        Self::build_from_entries(schema, entries)
    }

    pub fn build_from_lexical_docs(
        schema: &IndexSchema,
        docs: &BTreeMap<String, LexicalDoc>,
    ) -> Result<Self> {
        query::validate_schema(schema)?;
        if docs.len() > MAX_CORPUS_RECORDS {
            return Err(Error::Capacity("text corpus exceeds record limit".into()));
        }
        let mut size = 0usize;
        let mut entries = Vec::with_capacity(docs.len());
        for (key, doc) in docs {
            query::validate_key(key).map_err(|_| corrupt("invalid lexical document key"))?;
            if key != &doc.key || doc.sequence == 0 {
                return Err(corrupt("lexical document identity mismatch"));
            }
            validate_lexical_doc(doc)?;
            let (encoded_len, digest) =
                lexical_record_digest(schema, &doc.key, doc.sequence, &doc.metadata, &doc.text)?;
            size = size
                .checked_add(encoded_len)
                .ok_or_else(|| Error::Capacity("text corpus byte overflow".into()))?;
            if size > MAX_CORPUS_BYTES {
                return Err(Error::Capacity("text corpus exceeds 32 MiB".into()));
            }
            entries.push(LexicalBuildEntry {
                key: doc.key.as_str(),
                sequence: doc.sequence,
                metadata: &doc.metadata,
                text: doc.text.as_deref(),
                digest,
            });
        }
        Self::build_from_entries(schema, entries)
    }

    fn build_from_entries(
        schema: &IndexSchema,
        entries: Vec<LexicalBuildEntry<'_>>,
    ) -> Result<Self> {
        Self::build_from_entries_with_fields(schema, entries, fields_v2())
    }

    fn build_from_entries_with_fields(
        schema: &IndexSchema,
        entries: Vec<LexicalBuildEntry<'_>>,
        text_fields: TextFields,
    ) -> Result<Self> {
        let ram_directory = RamDirectory::create();
        let index = Index::create(
            ram_directory.clone(),
            text_fields.schema,
            Default::default(),
        )
        .map_err(dependency)?;
        let mut writer = index
            .writer_with_num_threads::<TantivyDocument>(1, 20_000_000)
            .map_err(dependency)?;
        writer.set_merge_policy(Box::new(NoMergePolicy));
        let mut analyzer = default_analyzer()?;
        let mut total_tokens = 0u64;
        let num_docs = u32::try_from(entries.len())
            .map_err(|_| Error::Capacity("text corpus exceeds document index bounds".into()))?;
        let mut raw_postings: BTreeMap<String, FieldPostings> = BTreeMap::new();
        let mut members = Vec::with_capacity(entries.len());
        for (position, entry) in entries.into_iter().enumerate() {
            let doc_idx = position as u32;
            if let Some(raw) = entry.text {
                let tokens =
                    index_field_tokens(&mut raw_postings, &mut analyzer, "text", doc_idx, raw)?;
                total_tokens = total_tokens.saturating_add(tokens);
            }
            for (field_name, value) in entry.metadata {
                if field_name != "text"
                    && let Some(raw) = value.as_str()
                {
                    index_field_tokens(&mut raw_postings, &mut analyzer, field_name, doc_idx, raw)?;
                }
            }
            let mut document = doc!(
                text_fields.key => entry.key,
                text_fields.sequence => entry.sequence,
                text_fields.ordinal => position as u64,
                text_fields.text => entry.text.unwrap_or_default(),
                text_fields.digest => entry.digest,
            );
            if let Some(metadata_field) = text_fields.metadata
                && !entry.metadata.is_empty()
            {
                let obj: BTreeMap<String, OwnedValue> = entry
                    .metadata
                    .iter()
                    .map(|(k, v)| (k.clone(), json_value_to_tantivy_owned(v)))
                    .collect();
                document.add_object(metadata_field, obj);
            }
            writer.add_document(document).map_err(dependency)?;
            members.push(LexicalMember {
                key: entry.key.to_owned(),
                sequence: entry.sequence,
                metadata: entry.metadata.clone(),
            });
        }
        let mut commit = writer.prepare_commit().map_err(dependency)?;
        commit.set_payload(&serde_json::to_string(schema)?);
        commit.commit().map_err(dependency)?;
        writer.wait_merging_threads().map_err(dependency)?;
        let field_postings = BaseFieldPostings {
            num_docs,
            fields: raw_postings,
        };
        let compressed = field_postings.encode_zstd()?;
        ram_directory
            .atomic_write(Path::new(FIELD_POSTINGS_FILE), &compressed)
            .map_err(|_| corrupt("failed to write lexical field postings"))?;
        let reader = index
            .reader_builder()
            .reload_policy(tantivy::ReloadPolicy::Manual)
            .try_into()
            .map_err(dependency)?;
        let single_sorted_segment = compute_single_sorted_segment(&reader, members.len())?;
        let result = Self {
            index,
            reader,
            directory: TextDirectory::Ram(ram_directory),
            members,
            total_tokens,
            text: text_fields.text,
            metadata: text_fields.metadata,
            single_sorted_segment,
            field_postings,
            extra_shards: Vec::new(),
        };
        // Check native-file capacity before accepting a built index.
        result.archive()?;
        Ok(result)
    }

    fn open_index_on_directory<D: Directory + Clone>(
        schema: &IndexSchema,
        tantivy_dir: D,
        text_dir: TextDirectory,
    ) -> Result<(
        Index,
        TextDirectory,
        IndexReader,
        TextFields,
        BaseFieldPostings,
    )> {
        let index = Index::open(tantivy_dir).map_err(|_| corrupt("invalid Tantivy archive"))?;
        let text_fields = resolve_schema_fields(&index.schema())?;
        if index
            .load_metas()
            .map_err(|_| corrupt("invalid Tantivy metadata"))?
            .payload
            .as_deref()
            != Some(serde_json::to_string(schema)?.as_str())
        {
            return Err(corrupt("Tantivy canonical schema mismatch"));
        }
        if !index
            .validate_checksum()
            .map_err(|_| corrupt("invalid Tantivy segment checksum"))?
            .is_empty()
        {
            return Err(corrupt("Tantivy segment checksum mismatch"));
        }
        let reader = index
            .reader_builder()
            .reload_policy(tantivy::ReloadPolicy::Manual)
            .try_into()
            .map_err(|error| {
                let _: tantivy::TantivyError = error;
                corrupt("invalid Tantivy reader")
            })?;
        let num_docs = usize::try_from(reader.searcher().num_docs())
            .map_err(|_| corrupt("Tantivy corpus doc count overflow"))?;
        if !text_dir
            .exists(Path::new(FIELD_POSTINGS_FILE))
            .map_err(|_| corrupt("cannot inspect Tantivy field postings"))?
        {
            return Err(corrupt("missing Tantivy field postings"));
        }
        let compressed = text_dir
            .atomic_read(Path::new(FIELD_POSTINGS_FILE))
            .map_err(|_| corrupt("cannot read Tantivy field postings"))?;
        let field_postings = BaseFieldPostings::decode_zstd(&compressed, num_docs)?;
        Ok((index, text_dir, reader, text_fields, field_postings))
    }

    fn open_validated_index_with_cache_dir_if(
        schema: &IndexSchema,
        archive: &TextArchive,
        cache_dir: Option<&Path>,
        tenant: &str,
        max_cache_bytes: u64,
        should_stage: &dyn Fn() -> bool,
        should_commit: &dyn Fn() -> bool,
    ) -> Result<Option<OpenedValidatedTextIndex>> {
        if !should_commit() {
            return Ok(None);
        }
        validate_archive(archive)?;
        if let Some(root) = cache_dir {
            match ensure_staged_pack_dir_with_limit_if(
                root,
                tenant,
                archive,
                max_cache_bytes,
                should_stage,
            ) {
                StagePackOutcome::Staged(staged) => {
                    if !should_commit() {
                        return Ok(None);
                    }
                    let disk = DiskDirectory::open(staged.path.clone());
                    match Self::open_index_on_directory(
                        schema,
                        disk.clone(),
                        TextDirectory::Disk(disk),
                    ) {
                        Ok(opened) => return Ok(Some(opened)),
                        Err(_) => {
                            detach_failed_pack_if_unchanged(root, staged);
                        }
                    }
                }
                StagePackOutcome::AbortedByFence => {
                    if !should_commit() {
                        return Ok(None);
                    }
                }
                StagePackOutcome::SkippedBudgetOrIo => {}
            }
        }
        if !should_commit() {
            return Ok(None);
        }
        let directory = RamDirectory::create();
        for file in &archive.files {
            directory
                .atomic_write(Path::new(&file.name), &file.bytes)
                .map_err(|_| corrupt("cannot restore Tantivy file"))?;
        }
        Self::open_index_on_directory(schema, directory.clone(), TextDirectory::Ram(directory))
            .map(Some)
    }

    fn open_validated_index_with_cache_dir(
        schema: &IndexSchema,
        archive: &TextArchive,
        cache_dir: Option<&Path>,
        tenant: &str,
        max_cache_bytes: u64,
    ) -> Result<OpenedValidatedTextIndex> {
        Self::open_validated_index_with_cache_dir_if(
            schema,
            archive,
            cache_dir,
            tenant,
            max_cache_bytes,
            &|| true,
            &|| true,
        )?
        .ok_or_else(|| corrupt("unconditional text index open aborted"))
    }

    pub fn open(
        schema: &IndexSchema,
        records: &BTreeMap<String, VersionedDocument>,
        archive: &TextArchive,
    ) -> Result<Self> {
        validate_records(schema, records)
            .map_err(|_| corrupt("invalid archived canonical records"))?;
        let (index, directory, _, text_fields, field_postings) =
            Self::open_validated_index_with_cache_dir(
                schema,
                archive,
                None,
                DEFAULT_LEXICAL_TENANT,
                DEFAULT_LEXICAL_CACHE_MAX_BYTES,
            )?;
        let result = Self::from_index(
            index,
            directory,
            &text_fields,
            field_postings,
            records,
            true,
        )?;
        result.verify_membership(schema, &text_fields, records)?;
        Ok(result)
    }

    pub fn open_from_members(
        schema: &IndexSchema,
        members: Vec<LexicalMember>,
        total_tokens: u64,
        archive: &TextArchive,
    ) -> Result<Self> {
        Self::open_from_members_with_cache_dir(schema, members, total_tokens, archive, None)
    }

    pub fn open_from_members_with_cache_dir(
        schema: &IndexSchema,
        members: Vec<LexicalMember>,
        total_tokens: u64,
        archive: &TextArchive,
        cache_dir: Option<&Path>,
    ) -> Result<Self> {
        Self::open_from_members_for_tenant(
            schema,
            members,
            total_tokens,
            archive,
            cache_dir,
            DEFAULT_LEXICAL_TENANT,
            DEFAULT_LEXICAL_CACHE_MAX_BYTES,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_from_members_for_tenant_if(
        schema: &IndexSchema,
        members: Vec<LexicalMember>,
        total_tokens: u64,
        archive: &TextArchive,
        cache_dir: Option<&Path>,
        tenant: &str,
        max_cache_bytes: u64,
        should_stage: &dyn Fn() -> bool,
        should_commit: &dyn Fn() -> bool,
    ) -> Result<Option<Self>> {
        if !should_commit() {
            return Ok(None);
        }
        query::validate_schema(schema)?;
        if members.len() > MAX_CORPUS_RECORDS {
            return Err(Error::Capacity("text corpus exceeds record limit".into()));
        }
        let mut previous: Option<&str> = None;
        for member in &members {
            query::validate_key(&member.key).map_err(|_| corrupt("invalid lexical member key"))?;
            if member.sequence == 0 {
                return Err(corrupt("invalid lexical member sequence"));
            }
            if previous.is_some_and(|prev| prev >= member.key.as_str()) {
                return Err(corrupt("lexical members are not sorted uniquely"));
            }
            previous = Some(member.key.as_str());
        }
        let Some((index, directory, reader, text_fields, field_postings)) =
            Self::open_validated_index_with_cache_dir_if(
                schema,
                archive,
                cache_dir,
                tenant,
                max_cache_bytes,
                should_stage,
                should_commit,
            )?
        else {
            return Ok(None);
        };
        if !should_commit() {
            return Ok(None);
        }
        let searcher = reader.searcher();
        if searcher.num_docs() != members.len() as u64 {
            return Err(corrupt("Tantivy corpus membership count mismatch"));
        }
        let mut seen = vec![false; members.len()];
        let mut single_sorted_segment = searcher.segment_readers().len() <= 1;
        for (segment_ord, segment) in searcher.segment_readers().iter().enumerate() {
            if segment.num_docs() != segment.max_doc() {
                return Err(corrupt("immutable Tantivy corpus contains deleted records"));
            }
            let ordinals = segment
                .fast_fields()
                .u64("ordinal")
                .map_err(|_| corrupt("Tantivy ordinal field missing"))?;
            for doc_id in 0..segment.max_doc() {
                let stored: TantivyDocument = searcher
                    .doc(tantivy::DocAddress::new(segment_ord as u32, doc_id))
                    .map_err(|_| corrupt("invalid Tantivy stored document"))?;
                let stored_key = stored
                    .get_first(text_fields.key)
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| corrupt("Tantivy key missing"))?;
                let position = stored
                    .get_first(text_fields.ordinal)
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| corrupt("Tantivy ordinal missing"))?;
                let idx = usize::try_from(position)
                    .ok()
                    .filter(|&p| p < members.len())
                    .ok_or_else(|| corrupt("Tantivy ordinal out of range"))?;
                if position != u64::from(doc_id) {
                    single_sorted_segment = false;
                }
                if ordinals.first(doc_id) != Some(position)
                    || seen[idx]
                    || members[idx].key != stored_key
                    || stored
                        .get_first(text_fields.sequence)
                        .and_then(|v| v.as_u64())
                        != Some(members[idx].sequence)
                {
                    return Err(corrupt("Tantivy member alignment mismatch"));
                }
                seen[idx] = true;
            }
        }
        Ok(Some(Self {
            index,
            reader,
            directory,
            members,
            total_tokens,
            text: text_fields.text,
            metadata: text_fields.metadata,
            single_sorted_segment,
            field_postings,
            extra_shards: Vec::new(),
        }))
    }

    pub fn open_from_members_for_tenant(
        schema: &IndexSchema,
        members: Vec<LexicalMember>,
        total_tokens: u64,
        archive: &TextArchive,
        cache_dir: Option<&Path>,
        tenant: &str,
        max_cache_bytes: u64,
    ) -> Result<Self> {
        Self::open_from_members_for_tenant_if(
            schema,
            members,
            total_tokens,
            archive,
            cache_dir,
            tenant,
            max_cache_bytes,
            &|| true,
            &|| true,
        )?
        .ok_or_else(|| corrupt("unconditional text index open aborted"))
    }
    fn from_index(
        index: Index,
        directory: TextDirectory,
        text_fields: &TextFields,
        field_postings: BaseFieldPostings,
        records: &BTreeMap<String, VersionedDocument>,
        persisted: bool,
    ) -> Result<Self> {
        let reader = index
            .reader_builder()
            .reload_policy(tantivy::ReloadPolicy::Manual)
            .try_into()
            .map_err(|error| {
                if persisted {
                    let _: tantivy::TantivyError = error;
                    corrupt("invalid Tantivy reader")
                } else {
                    dependency(error)
                }
            })?;
        let single_sorted_segment = compute_single_sorted_segment(&reader, records.len())?;
        let mut analyzer = default_analyzer()?;
        let mut total_tokens = 0u64;
        let members = records
            .values()
            .map(|r| {
                if let Some(text) = r.document.text.as_deref() {
                    let mut stream = analyzer.token_stream(text);
                    while stream.advance() {
                        total_tokens = total_tokens.saturating_add(1);
                    }
                }
                LexicalMember {
                    key: r.document.key.clone(),
                    sequence: r.sequence,
                    metadata: r.document.metadata.clone(),
                }
            })
            .collect();
        Ok(Self {
            index,
            reader,
            directory,
            members,
            total_tokens,
            text: text_fields.text,
            metadata: text_fields.metadata,
            single_sorted_segment,
            field_postings,
            extra_shards: Vec::new(),
        })
    }
    fn verify_membership(
        &self,
        schema: &IndexSchema,
        text_fields: &TextFields,
        records: &BTreeMap<String, VersionedDocument>,
    ) -> Result<()> {
        let searcher = self.reader.searcher();
        if searcher.num_docs() != records.len() as u64 {
            return Err(corrupt("Tantivy corpus membership count mismatch"));
        }
        let mut seen = BTreeSet::new();
        for (segment_ord, segment) in searcher.segment_readers().iter().enumerate() {
            if segment.num_docs() != segment.max_doc() {
                return Err(corrupt("immutable Tantivy corpus contains deleted records"));
            }
            for doc_id in 0..segment.max_doc() {
                let stored: TantivyDocument = searcher
                    .doc(tantivy::DocAddress::new(segment_ord as u32, doc_id))
                    .map_err(|_| corrupt("invalid Tantivy stored document"))?;
                let stored_key = stored
                    .get_first(text_fields.key)
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| corrupt("Tantivy key missing"))?;
                let record = records
                    .get(stored_key)
                    .ok_or_else(|| corrupt("unexpected Tantivy document"))?;
                let position = stored
                    .get_first(text_fields.ordinal)
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| corrupt("Tantivy ordinal missing"))?;
                let member = self
                    .members
                    .get(position as usize)
                    .ok_or_else(|| corrupt("Tantivy ordinal out of range"))?;
                if member.key != stored_key
                    || !seen.insert(stored_key.to_string())
                    || stored
                        .get_first(text_fields.sequence)
                        .and_then(|v| v.as_u64())
                        != Some(record.sequence)
                    || stored.get_first(text_fields.text).and_then(|v| v.as_str())
                        != Some(record.document.text.as_deref().unwrap_or_default())
                    || stored
                        .get_first(text_fields.digest)
                        .and_then(|v| v.as_str())
                        != Some(canonical_digest(schema, record)?.as_str())
                    || segment
                        .fast_fields()
                        .u64("ordinal")
                        .map_err(|_| corrupt("Tantivy ordinal field missing"))?
                        .first(doc_id)
                        != Some(position)
                {
                    return Err(corrupt("Tantivy canonical membership mismatch"));
                }
            }
        }
        Ok(())
    }
    pub fn archive(&self) -> Result<TextArchive> {
        let mut names = self.index.directory().list_managed_files();
        names.insert(PathBuf::from("meta.json"));
        names.insert(PathBuf::from(".managed.json"));
        names.insert(PathBuf::from(FIELD_POSTINGS_FILE));
        if names.len() > MAX_ARCHIVE_FILES || self.directory.total_mem_bytes() > MAX_ARCHIVE_BYTES {
            return Err(Error::Capacity(
                "Tantivy archive exceeds file or byte limit".into(),
            ));
        }
        let mut files = Vec::with_capacity(names.len());
        for name in names {
            let name = name
                .to_str()
                .ok_or_else(|| corrupt("non-UTF8 Tantivy filename"))?;
            let bytes = self
                .directory
                .atomic_read(Path::new(name))
                .map_err(|_| corrupt("Tantivy managed file missing"))?;
            files.push(TextFile {
                name: name.into(),
                bytes,
            });
        }
        files.sort_by(|a, b| a.name.cmp(&b.name));
        let archive = TextArchive {
            format_version: ARCHIVE_FORMAT_VERSION,
            files,
        };
        validate_archive(&archive)?;
        Ok(archive)
    }

    pub fn is_disk_backed(&self) -> bool {
        self.directory.is_disk_backed() && self.extra_shards.iter().all(|s| s.is_disk_backed())
    }

    pub fn has_persistent_field_postings(&self) -> bool {
        true
    }

    pub fn estimated_bytes(&self) -> usize {
        let mut total = 1024
            + self.directory.total_mem_bytes()
            + self.field_postings.estimated_bytes()
            + self.members.capacity() * std::mem::size_of::<LexicalMember>()
            + self
                .members
                .iter()
                .map(|member| member.key.capacity() + member.metadata.len() * 128)
                .sum::<usize>();
        for shard in &self.extra_shards {
            total = total.saturating_add(shard.estimated_bytes());
        }
        total
    }

    /// Combines one or more opened lexical packs into a single [`TextIndex`] view.
    /// When `packs.len() == 1`, returns the pack unmodified with zero overhead.
    pub fn from_packs(packs: Vec<Self>) -> Result<Self> {
        let mut iter = packs.into_iter();
        let mut first = iter
            .next()
            .ok_or_else(|| corrupt("empty lexical checkpoint packs"))?;
        let mut extra = std::mem::take(&mut first.extra_shards);
        for mut pack in iter {
            let nested = std::mem::take(&mut pack.extra_shards);
            extra.push(Arc::new(pack));
            extra.extend(nested);
        }
        first.extra_shards = extra;
        Ok(first)
    }

    pub fn shard_count(&self) -> usize {
        1 + self.extra_shards.len()
    }

    fn shard_refs(&self) -> Vec<&TextIndex> {
        let mut refs = Vec::with_capacity(self.shard_count());
        refs.push(self);
        refs.extend(self.extra_shards.iter().map(Arc::as_ref));
        refs
    }

    pub fn search_multi(
        &self,
        query_text: &str,
        top_k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<TextHit>> {
        static EMPTY: BTreeSet<String> = BTreeSet::new();
        self.search_excluding_multi(query_text, top_k, filter, &EMPTY)
    }

    pub fn search_excluding_multi(
        &self,
        query_text: &str,
        top_k: usize,
        filter: Option<&Filter>,
        excluded_keys: &BTreeSet<String>,
    ) -> Result<Vec<TextHit>> {
        if self.extra_shards.is_empty() {
            return self.search_excluding(query_text, top_k, filter, excluded_keys);
        }
        search_shards_excluding(&self.shard_refs(), query_text, top_k, filter, excluded_keys)
    }

    pub fn search_weighted_fields_multi(
        &self,
        query_text: &str,
        text_fields: &BTreeMap<String, f64>,
        top_k: usize,
        filter: Option<&Filter>,
        excluded_keys: &BTreeSet<String>,
    ) -> Result<Vec<TextHit>> {
        if self.extra_shards.is_empty() {
            return self.search_weighted_fields(
                query_text,
                text_fields,
                top_k,
                filter,
                excluded_keys,
            );
        }
        search_shards_weighted_fields(
            &self.shard_refs(),
            query_text,
            text_fields,
            top_k,
            filter,
            excluded_keys,
        )
    }

    pub fn score_tail_with_base_stats_multi(
        &self,
        query_text: &str,
        top_k: usize,
        filter: Option<&Filter>,
        superseded: &BTreeSet<String>,
        live_tail: &BTreeMap<String, VersionedDocument>,
    ) -> Result<Vec<TextHit>> {
        if self.extra_shards.is_empty() {
            return self
                .score_tail_with_base_stats(query_text, top_k, filter, superseded, live_tail);
        }
        score_tail_across_shards(
            &self.shard_refs(),
            query_text,
            top_k,
            filter,
            superseded,
            live_tail,
        )
    }

    pub fn score_tail_weighted_fields_multi(
        &self,
        query_text: &str,
        text_fields: &BTreeMap<String, f64>,
        top_k: usize,
        filter: Option<&Filter>,
        superseded: &BTreeSet<String>,
        live_tail: &BTreeMap<String, VersionedDocument>,
    ) -> Result<Vec<TextHit>> {
        if self.extra_shards.is_empty() {
            return self.score_tail_weighted_fields(
                query_text,
                text_fields,
                top_k,
                filter,
                superseded,
                live_tail,
            );
        }
        score_tail_weighted_across_shards(
            &self.shard_refs(),
            query_text,
            text_fields,
            top_k,
            filter,
            superseded,
            live_tail,
        )
    }

    pub fn search_excluding_layered_multi(
        &self,
        query_text: &str,
        top_k: usize,
        filter: Option<&Filter>,
        excluded_keys: &LayeredSuperseded<'_>,
    ) -> Result<Vec<TextHit>> {
        validate_query(query_text, top_k, filter)?;
        let shards = self.shard_refs();
        let mut merged = Vec::new();
        for shard in shards {
            let shard_hits =
                search_shard_excluding_layered(shard, query_text, top_k, filter, excluded_keys)?;
            merged = merge_lexical_hits(merged, shard_hits, top_k);
        }
        Ok(merged)
    }

    pub fn search_weighted_fields_layered_multi(
        &self,
        query_text: &str,
        text_fields: &BTreeMap<String, f64>,
        top_k: usize,
        filter: Option<&Filter>,
        excluded_keys: &LayeredSuperseded<'_>,
    ) -> Result<Vec<TextHit>> {
        validate_query(query_text, top_k, filter)?;
        validate_text_fields(text_fields)?;
        let shards = self.shard_refs();
        let mut merged = Vec::new();
        for shard in shards {
            let shard_hits = search_shard_weighted_fields_layered(
                shard,
                query_text,
                text_fields,
                top_k,
                filter,
                excluded_keys,
            )?;
            merged = merge_lexical_hits(merged, shard_hits, top_k);
        }
        Ok(merged)
    }

    pub fn score_tail_with_base_stats_layered_multi(
        &self,
        query_text: &str,
        top_k: usize,
        filter: Option<&Filter>,
        superseded: &LayeredSuperseded<'_>,
        live_tail: &LayeredTail<'_>,
    ) -> Result<Vec<TextHit>> {
        score_tail_across_shards_layered(
            &self.shard_refs(),
            query_text,
            top_k,
            filter,
            superseded,
            live_tail,
        )
    }

    pub fn score_tail_weighted_fields_layered_multi(
        &self,
        query_text: &str,
        text_fields: &BTreeMap<String, f64>,
        top_k: usize,
        filter: Option<&Filter>,
        superseded: &LayeredSuperseded<'_>,
        live_tail: &LayeredTail<'_>,
    ) -> Result<Vec<TextHit>> {
        score_tail_weighted_across_shards_layered(
            &self.shard_refs(),
            query_text,
            text_fields,
            top_k,
            filter,
            superseded,
            live_tail,
        )
    }
}

/// Zero-clone union of a shared cached delta superseded set plus request-local
/// WAL deletes and upserts. Precedence: any key present in any layer is
/// excluded from base index scoring and corpus statistics.
#[cfg(feature = "lexical-search")]
#[derive(Clone, Copy)]
pub struct LayeredSuperseded<'a> {
    base_superseded: &'a BTreeSet<String>,
    wal_superseded: &'a BTreeSet<String>,
    wal_live_tail: &'a BTreeMap<String, VersionedDocument>,
}

#[cfg(feature = "lexical-search")]
impl<'a> LayeredSuperseded<'a> {
    pub fn new(
        base_superseded: &'a BTreeSet<String>,
        wal_superseded: &'a BTreeSet<String>,
        wal_live_tail: &'a BTreeMap<String, VersionedDocument>,
    ) -> Self {
        Self {
            base_superseded,
            wal_superseded,
            wal_live_tail,
        }
    }

    pub fn contains(&self, key: &str) -> bool {
        self.base_superseded.contains(key)
            || self.wal_superseded.contains(key)
            || self.wal_live_tail.contains_key(key)
    }

    pub fn is_empty(&self) -> bool {
        self.base_superseded.is_empty()
            && self.wal_superseded.is_empty()
            && self.wal_live_tail.is_empty()
    }

    fn approx_len(&self) -> usize {
        self.base_superseded
            .len()
            .saturating_add(self.wal_superseded.len())
            .saturating_add(self.wal_live_tail.len())
    }

    fn iter_keys(&self) -> impl Iterator<Item = &'a str> {
        self.base_superseded
            .iter()
            .map(String::as_str)
            .chain(self.wal_superseded.iter().map(String::as_str))
            .chain(self.wal_live_tail.keys().map(String::as_str))
    }
}

/// Zero-clone layered tail view over a shared cached delta upsert map with
/// request-local WAL deletes and upserts. Precedence:
/// `wal_live_tail` > `wal_superseded` (tombstone) > `base_tail`.
#[cfg(feature = "lexical-search")]
#[derive(Clone, Copy)]
pub struct LayeredTail<'a> {
    base_tail: &'a BTreeMap<String, VersionedDocument>,
    wal_superseded: &'a BTreeSet<String>,
    wal_live_tail: &'a BTreeMap<String, VersionedDocument>,
}

#[cfg(feature = "lexical-search")]
impl<'a> LayeredTail<'a> {
    pub fn new(
        base_tail: &'a BTreeMap<String, VersionedDocument>,
        wal_superseded: &'a BTreeSet<String>,
        wal_live_tail: &'a BTreeMap<String, VersionedDocument>,
    ) -> Self {
        Self {
            base_tail,
            wal_superseded,
            wal_live_tail,
        }
    }

    pub fn get(&self, key: &str) -> Option<&'a VersionedDocument> {
        if let Some(doc) = self.wal_live_tail.get(key) {
            return Some(doc);
        }
        if self.wal_superseded.contains(key) {
            return None;
        }
        self.base_tail.get(key)
    }

    pub fn is_empty(&self) -> bool {
        self.wal_live_tail.is_empty()
            && !self
                .base_tail
                .keys()
                .any(|key| !self.wal_superseded.contains(key))
    }

    pub fn values(&self) -> impl Iterator<Item = &'a VersionedDocument> {
        let wal_superseded = self.wal_superseded;
        let wal_live_tail = self.wal_live_tail;
        self.base_tail
            .iter()
            .filter(move |(key, _)| {
                !wal_superseded.contains(*key) && !wal_live_tail.contains_key(*key)
            })
            .map(|(_, doc)| doc)
            .chain(self.wal_live_tail.values())
    }
}

/// Multi-shard Tantivy wrapper executing BM25 queries across Format 16 `lexical_packs`
/// and merging per-shard hits deterministically via [`merge_lexical_hits`].
#[cfg(feature = "lexical-search")]
#[derive(Clone)]
pub struct MultiPackTextIndex {
    shards: Vec<Arc<TextIndex>>,
}

#[cfg(feature = "lexical-search")]
impl MultiPackTextIndex {
    pub fn from_shards(shards: Vec<Arc<TextIndex>>) -> Result<Self> {
        if shards.is_empty() {
            return Err(corrupt("empty lexical checkpoint packs"));
        }
        let mut flat = Vec::with_capacity(shards.len());
        for shard in shards {
            let nested = shard.extra_shards.clone();
            flat.push(shard);
            flat.extend(nested);
        }
        Ok(Self { shards: flat })
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    pub fn total_docs(&self) -> usize {
        self.shards.iter().map(|s| s.members.len()).sum()
    }

    pub fn total_tokens(&self) -> u64 {
        self.shards
            .iter()
            .fold(0u64, |acc, s| acc.saturating_add(s.total_tokens))
    }

    pub fn is_disk_backed(&self) -> bool {
        self.shards.iter().all(|s| s.directory.is_disk_backed())
    }

    pub fn estimated_bytes(&self) -> usize {
        self.shards
            .iter()
            .fold(0usize, |acc, s| acc.saturating_add(s.estimated_bytes()))
    }

    fn shard_refs(&self) -> Vec<&TextIndex> {
        self.shards.iter().map(Arc::as_ref).collect()
    }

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
        if self.shards.len() == 1 {
            return self.shards[0].search_excluding_multi(query_text, top_k, filter, excluded_keys);
        }
        search_shards_excluding(&self.shard_refs(), query_text, top_k, filter, excluded_keys)
    }

    pub fn search_weighted_fields(
        &self,
        query_text: &str,
        text_fields: &BTreeMap<String, f64>,
        top_k: usize,
        filter: Option<&Filter>,
        excluded_keys: &BTreeSet<String>,
    ) -> Result<Vec<TextHit>> {
        if self.shards.len() == 1 {
            return self.shards[0].search_weighted_fields_multi(
                query_text,
                text_fields,
                top_k,
                filter,
                excluded_keys,
            );
        }
        search_shards_weighted_fields(
            &self.shard_refs(),
            query_text,
            text_fields,
            top_k,
            filter,
            excluded_keys,
        )
    }

    pub fn score_tail_with_base_stats(
        &self,
        query_text: &str,
        top_k: usize,
        filter: Option<&Filter>,
        superseded: &BTreeSet<String>,
        live_tail: &BTreeMap<String, VersionedDocument>,
    ) -> Result<Vec<TextHit>> {
        if self.shards.len() == 1 {
            return self.shards[0].score_tail_with_base_stats_multi(
                query_text, top_k, filter, superseded, live_tail,
            );
        }
        score_tail_across_shards(
            &self.shard_refs(),
            query_text,
            top_k,
            filter,
            superseded,
            live_tail,
        )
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
        if self.shards.len() == 1 {
            return self.shards[0].score_tail_weighted_fields_multi(
                query_text,
                text_fields,
                top_k,
                filter,
                superseded,
                live_tail,
            );
        }
        score_tail_weighted_across_shards(
            &self.shard_refs(),
            query_text,
            text_fields,
            top_k,
            filter,
            superseded,
            live_tail,
        )
    }
}

#[cfg(feature = "lexical-search")]
fn search_shards_excluding(
    shards: &[&TextIndex],
    query_text: &str,
    top_k: usize,
    filter: Option<&Filter>,
    excluded_keys: &BTreeSet<String>,
) -> Result<Vec<TextHit>> {
    validate_query(query_text, top_k, filter)?;
    let mut merged = Vec::new();
    for shard in shards {
        let shard_hits = shard.search_excluding(query_text, top_k, filter, excluded_keys)?;
        merged = merge_lexical_hits(merged, shard_hits, top_k);
    }
    Ok(merged)
}

#[cfg(feature = "lexical-search")]
fn search_shards_weighted_fields(
    shards: &[&TextIndex],
    query_text: &str,
    text_fields: &BTreeMap<String, f64>,
    top_k: usize,
    filter: Option<&Filter>,
    excluded_keys: &BTreeSet<String>,
) -> Result<Vec<TextHit>> {
    validate_query(query_text, top_k, filter)?;
    validate_text_fields(text_fields)?;
    let mut merged = Vec::new();
    for shard in shards {
        let shard_hits =
            shard.search_weighted_fields(query_text, text_fields, top_k, filter, excluded_keys)?;
        merged = merge_lexical_hits(merged, shard_hits, top_k);
    }
    Ok(merged)
}

#[cfg(feature = "lexical-search")]
fn count_superseded_members(shard: &TextIndex, superseded: &BTreeSet<String>) -> u64 {
    if superseded.is_empty() || shard.members.is_empty() {
        return 0;
    }
    if superseded.len() <= shard.members.len() {
        superseded
            .iter()
            .filter(|key| {
                shard
                    .members
                    .binary_search_by(|member| member.key.cmp(*key))
                    .is_ok()
            })
            .count() as u64
    } else {
        shard
            .members
            .iter()
            .filter(|member| superseded.contains(&member.key))
            .count() as u64
    }
}

#[cfg(feature = "lexical-search")]
fn count_document_tokens(records: &BTreeMap<String, VersionedDocument>) -> u64 {
    if records.is_empty() {
        return 0;
    }
    let Ok(mut analyzer) = default_analyzer() else {
        return 0;
    };
    let mut total = 0u64;
    for record in records.values() {
        if let Some(text) = record.document.text.as_deref() {
            let mut stream = analyzer.token_stream(text);
            while stream.advance() {
                total = total.saturating_add(1);
            }
        }
    }
    total
}

/// Computes exact shard lexical stats from a materialized record map.
#[cfg(feature = "lexical-search")]
pub fn records_corpus_stats(records: &BTreeMap<String, VersionedDocument>) -> ShardLexicalStats {
    ShardLexicalStats {
        doc_count: records.len() as u64,
        total_tokens: count_document_tokens(records),
    }
}

#[cfg(feature = "lexical-search")]
fn excluded_indices_for_shard(shard: &TextIndex, keys: &BTreeSet<String>) -> Vec<u32> {
    let mut excluded: Vec<u32> = keys
        .iter()
        .filter_map(|key| {
            shard
                .members
                .binary_search_by(|member| member.key.as_str().cmp(key.as_str()))
                .ok()
                .and_then(|idx| u32::try_from(idx).ok())
        })
        .collect();
    excluded.sort_unstable();
    excluded.dedup();
    excluded
}

#[cfg(feature = "lexical-search")]
fn score_tail_across_shards(
    shards: &[&TextIndex],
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
    let term_list: Vec<String> = analyzed_terms(query_text)?.into_iter().collect();

    let mut n_base = 0u64;
    let mut superseded_in_base = 0u64;
    let mut base_active_tokens = 0u64;
    let mut active_base_df = vec![0u64; term_list.len()];
    for shard in shards {
        let searcher = shard.reader.searcher();
        n_base = n_base.saturating_add(searcher.num_docs());
        let excluded_indices = excluded_indices_for_shard(shard, superseded);
        superseded_in_base = superseded_in_base.saturating_add(excluded_indices.len() as u64);
        let base_text_postings = shard.field_postings.fields.get("text");
        let excluded_tokens = base_text_postings
            .map_or(0, |fp| {
                field_postings::sum_excluded_pairs(&fp.doc_lens, &excluded_indices)
            })
            .min(shard.total_tokens);
        base_active_tokens =
            base_active_tokens.saturating_add(shard.total_tokens.saturating_sub(excluded_tokens));
        for (idx, term) in term_list.iter().enumerate() {
            let base_df = searcher
                .doc_freq(&Term::from_field_text(shard.text, term))
                .map_err(|_| corrupt("Tantivy doc_freq failed"))?;
            let excluded_df = base_text_postings
                .and_then(|fp| fp.terms.get(term.as_str()))
                .map_or(0, |postings| {
                    field_postings::count_excluded_pairs(postings, &excluded_indices)
                })
                .min(base_df);
            active_base_df[idx] =
                active_base_df[idx].saturating_add(base_df.saturating_sub(excluded_df));
        }
    }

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

    let avgdl = ((base_active_tokens.saturating_add(tail_total_tokens)) as f64
        / n_total.max(1) as f64)
        .max(1.0);
    const K1: f64 = 1.2;
    const B: f64 = 0.75;
    let idfs: Vec<f64> = active_base_df
        .into_iter()
        .zip(tail_df)
        .map(|(base_df, t_df)| {
            let df_total = base_df.saturating_add(t_df).min(n_total);
            (1.0 + ((n_total as f64 - df_total as f64 + 0.5) / (df_total as f64 + 0.5))).ln()
        })
        .collect();

    let mut hits = Vec::with_capacity(parsed_tail.len().min(top_k));
    for doc in parsed_tail {
        if !doc.passes_filter || !s3v_query::snapshot::shard_owns_key(&doc.record.document.key) {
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

#[cfg(feature = "lexical-search")]
fn score_tail_weighted_across_shards(
    shards: &[&TextIndex],
    query_text: &str,
    text_fields: &BTreeMap<String, f64>,
    top_k: usize,
    filter: Option<&Filter>,
    superseded: &BTreeSet<String>,
    live_tail: &BTreeMap<String, VersionedDocument>,
) -> Result<Vec<TextHit>> {
    validate_query(query_text, top_k, filter)?;
    validate_text_fields(text_fields)?;
    if live_tail.is_empty() {
        return Ok(Vec::new());
    }
    let term_list: Vec<String> = analyzed_terms(query_text)?.into_iter().collect();
    let field_entries: Vec<(&str, f64)> = text_fields
        .iter()
        .map(|(name, &weight)| (name.as_str(), weight))
        .collect();

    let mut active_base = 0usize;
    let mut field_df = vec![vec![0u64; term_list.len()]; field_entries.len()];
    let mut field_total_tokens = vec![0u64; field_entries.len()];
    for shard in shards {
        let excluded_indices = excluded_indices_for_shard(shard, superseded);
        active_base =
            active_base.saturating_add(shard.members.len().saturating_sub(excluded_indices.len()));
        for (field_idx, (field_name, _)) in field_entries.iter().enumerate() {
            if let Some(fp) = shard.field_postings.fields.get(*field_name) {
                let excluded_tokens =
                    field_postings::sum_excluded_pairs(&fp.doc_lens, &excluded_indices);
                field_total_tokens[field_idx] = field_total_tokens[field_idx]
                    .saturating_add(fp.total_tokens.saturating_sub(excluded_tokens));
                for (term_idx, term) in term_list.iter().enumerate() {
                    if let Some(postings) = fp.terms.get(term.as_str()) {
                        let excluded_df =
                            field_postings::count_excluded_pairs(postings, &excluded_indices);
                        field_df[field_idx][term_idx] = field_df[field_idx][term_idx]
                            .saturating_add((postings.len() as u64).saturating_sub(excluded_df));
                    }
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
    let mut analyzer = default_analyzer()?;
    for record in live_tail.values() {
        let passes_filter = filter.is_none_or(|f| query::matches(f, &record.document.metadata));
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
                    if let Ok(idx) = term_list.binary_search_by(|term| term.as_str().cmp(tok)) {
                        if tfs[idx] == 0 {
                            field_df[field_idx][idx] = field_df[field_idx][idx].saturating_add(1);
                        }
                        tfs[idx] = tfs[idx].saturating_add(1);
                    }
                }
            }
            field_total_tokens[field_idx] = field_total_tokens[field_idx].saturating_add(len);
            field_tfs.push((len, tfs));
        }
        tail_docs.push(TailDocEntry {
            key: &record.document.key,
            sequence: record.sequence,
            passes_filter,
            field_tfs,
        });
    }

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
                total_score +=
                    weight * idfs[field_idx][term_idx] * (tf_f * (K1 + 1.0) / (tf_f + norm));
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
    Ok(tail_hits)
}

#[cfg(feature = "lexical-search")]
fn count_document_tokens_iter<'a>(
    records: impl Iterator<Item = &'a VersionedDocument>,
) -> (u64, u64) {
    let mut analyzer = default_analyzer().ok();
    let mut docs = 0u64;
    let mut total = 0u64;
    for record in records {
        docs = docs.saturating_add(1);
        if let (Some(text), Some(analyzer)) = (record.document.text.as_deref(), analyzer.as_mut()) {
            let mut stream = analyzer.token_stream(text);
            while stream.advance() {
                total = total.saturating_add(1);
            }
        }
    }
    (docs, total)
}

#[cfg(feature = "lexical-search")]
fn count_superseded_members_layered(shard: &TextIndex, superseded: &LayeredSuperseded<'_>) -> u64 {
    if superseded.is_empty() || shard.members.is_empty() {
        return 0;
    }
    if superseded.approx_len() <= shard.members.len() {
        excluded_indices_for_shard_layered(shard, superseded).len() as u64
    } else {
        shard
            .members
            .iter()
            .filter(|member| superseded.contains(&member.key))
            .count() as u64
    }
}

#[cfg(feature = "lexical-search")]
fn excluded_indices_for_shard_layered(shard: &TextIndex, keys: &LayeredSuperseded<'_>) -> Vec<u32> {
    let mut excluded: Vec<u32> = keys
        .iter_keys()
        .filter_map(|key| {
            shard
                .members
                .binary_search_by(|member| member.key.as_str().cmp(key))
                .ok()
                .and_then(|idx| u32::try_from(idx).ok())
        })
        .collect();
    excluded.sort_unstable();
    excluded.dedup();
    excluded
}

#[cfg(feature = "lexical-search")]
struct LayeredMinHeapHit(TextHit);

#[cfg(feature = "lexical-search")]
impl PartialEq for LayeredMinHeapHit {
    fn eq(&self, other: &Self) -> bool {
        self.0.score.total_cmp(&other.0.score) == std::cmp::Ordering::Equal
            && self.0.key == other.0.key
    }
}

#[cfg(feature = "lexical-search")]
impl Eq for LayeredMinHeapHit {}

#[cfg(feature = "lexical-search")]
impl PartialOrd for LayeredMinHeapHit {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

#[cfg(feature = "lexical-search")]
impl Ord for LayeredMinHeapHit {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other
            .0
            .score
            .total_cmp(&self.0.score)
            .then_with(|| self.0.key.cmp(&other.0.key))
    }
}

#[cfg(feature = "lexical-search")]
fn search_shard_excluding_layered(
    shard: &TextIndex,
    query_text: &str,
    top_k: usize,
    filter: Option<&Filter>,
    excluded_keys: &LayeredSuperseded<'_>,
) -> Result<Vec<TextHit>> {
    use tantivy::query::{BooleanQuery, EnableScoring, Occur, Query, TermQuery};

    let terms = analyzed_terms(query_text)?;
    let searcher = shard.reader.searcher();
    let clauses = terms
        .iter()
        .map(|term| {
            (
                Occur::Should,
                Box::new(TermQuery::new(
                    Term::from_field_text(shard.text, term),
                    IndexRecordOption::WithFreqs,
                )) as Box<dyn Query>,
            )
        })
        .collect();
    let text_query = BooleanQuery::new(clauses);
    let weight = text_query
        .weight(EnableScoring::enabled_from_searcher(&searcher))
        .map_err(|_| corrupt("Tantivy scoring failed"))?;
    let skip_empty = excluded_keys.is_empty();
    let mut heap: std::collections::BinaryHeap<LayeredMinHeapHit> =
        std::collections::BinaryHeap::with_capacity(top_k);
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
                    .and_then(|pos| shard.members.get(pos))
                else {
                    bad = true;
                    return;
                };
                if !score.is_finite() || score < 0.0 {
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
                    if beats_worst != std::cmp::Ordering::Greater {
                        return;
                    }
                    heap.pop();
                }
                heap.push(LayeredMinHeapHit(TextHit {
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

#[cfg(feature = "lexical-search")]
fn search_shard_weighted_fields_layered(
    shard: &TextIndex,
    query_text: &str,
    text_fields: &BTreeMap<String, f64>,
    top_k: usize,
    filter: Option<&Filter>,
    excluded_keys: &LayeredSuperseded<'_>,
) -> Result<Vec<TextHit>> {
    let term_list: Vec<String> = analyzed_terms(query_text)?.into_iter().collect();
    let field_entries: Vec<(&str, f64)> = text_fields
        .iter()
        .map(|(name, &weight)| (name.as_str(), weight))
        .collect();
    let excluded_indices = excluded_indices_for_shard_layered(shard, excluded_keys);
    let mut field_df = vec![vec![0u64; term_list.len()]; field_entries.len()];
    let mut field_total_tokens = vec![0u64; field_entries.len()];
    for (field_idx, (field_name, _)) in field_entries.iter().enumerate() {
        if let Some(fp) = shard.field_postings.fields.get(*field_name) {
            let excluded_tokens =
                field_postings::sum_excluded_pairs(&fp.doc_lens, &excluded_indices);
            field_total_tokens[field_idx] = fp.total_tokens.saturating_sub(excluded_tokens);
            for (term_idx, term) in term_list.iter().enumerate() {
                if let Some(postings) = fp.terms.get(term.as_str()) {
                    let excluded_df =
                        field_postings::count_excluded_pairs(postings, &excluded_indices);
                    field_df[field_idx][term_idx] =
                        (postings.len() as u64).saturating_sub(excluded_df);
                }
            }
        }
    }
    let active_base = shard.members.len().saturating_sub(excluded_indices.len());
    let n_total = active_base.max(1) as f64;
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

    let field_refs: Vec<Option<&FieldPostings>> = field_entries
        .iter()
        .map(|(name, _)| shard.field_postings.fields.get(*name))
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
                if !excluded_indices.is_empty() && excluded_indices.binary_search(&doc_idx).is_ok()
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

    let mut heap: std::collections::BinaryHeap<LayeredMinHeapHit> =
        std::collections::BinaryHeap::with_capacity(top_k);
    for (doc_idx, matches) in per_doc {
        let member = &shard.members[doc_idx as usize];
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
                    let doc_len = field_refs[field_idx].map_or(0, |fp| {
                        field_postings::lookup_doc_pair(&fp.doc_lens, doc_idx)
                    });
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
            if beats_worst != std::cmp::Ordering::Greater {
                continue;
            }
            heap.pop();
        }
        heap.push(LayeredMinHeapHit(TextHit {
            key: member.key.clone(),
            score: total_score,
            sequence: member.sequence,
        }));
    }
    let mut base_hits: Vec<TextHit> = heap.into_iter().map(|entry| entry.0).collect();
    base_hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.key.cmp(&b.key)));
    Ok(base_hits)
}

#[cfg(feature = "lexical-search")]
fn score_tail_across_shards_layered(
    shards: &[&TextIndex],
    query_text: &str,
    top_k: usize,
    filter: Option<&Filter>,
    superseded: &LayeredSuperseded<'_>,
    live_tail: &LayeredTail<'_>,
) -> Result<Vec<TextHit>> {
    validate_query(query_text, top_k, filter)?;
    if live_tail.is_empty() {
        return Ok(Vec::new());
    }
    let term_list: Vec<String> = analyzed_terms(query_text)?.into_iter().collect();

    let mut n_base = 0u64;
    let mut superseded_in_base = 0u64;
    let mut base_active_tokens = 0u64;
    let mut active_base_df = vec![0u64; term_list.len()];
    for shard in shards {
        let searcher = shard.reader.searcher();
        n_base = n_base.saturating_add(searcher.num_docs());
        let excluded_indices = excluded_indices_for_shard_layered(shard, superseded);
        superseded_in_base = superseded_in_base.saturating_add(excluded_indices.len() as u64);
        let base_text_postings = shard.field_postings.fields.get("text");
        let excluded_tokens = base_text_postings
            .map_or(0, |fp| {
                field_postings::sum_excluded_pairs(&fp.doc_lens, &excluded_indices)
            })
            .min(shard.total_tokens);
        base_active_tokens =
            base_active_tokens.saturating_add(shard.total_tokens.saturating_sub(excluded_tokens));
        for (idx, term) in term_list.iter().enumerate() {
            let base_df = searcher
                .doc_freq(&Term::from_field_text(shard.text, term))
                .map_err(|_| corrupt("Tantivy doc_freq failed"))?;
            let excluded_df = base_text_postings
                .and_then(|fp| fp.terms.get(term.as_str()))
                .map_or(0, |postings| {
                    field_postings::count_excluded_pairs(postings, &excluded_indices)
                })
                .min(base_df);
            active_base_df[idx] =
                active_base_df[idx].saturating_add(base_df.saturating_sub(excluded_df));
        }
    }

    let mut analyzer = default_analyzer()?;
    let mut tail_df = vec![0u64; term_list.len()];
    let mut tail_total_tokens = 0u64;
    struct TailDocStats<'a> {
        record: &'a VersionedDocument,
        doc_len: u64,
        term_freqs: Vec<u64>,
        passes_filter: bool,
    }
    let mut parsed_tail = Vec::new();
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

    let n_total = n_base.saturating_sub(superseded_in_base) + parsed_tail.len() as u64;
    let avgdl = ((base_active_tokens.saturating_add(tail_total_tokens)) as f64
        / n_total.max(1) as f64)
        .max(1.0);
    const K1: f64 = 1.2;
    const B: f64 = 0.75;
    let idfs: Vec<f64> = active_base_df
        .into_iter()
        .zip(tail_df)
        .map(|(base_df, t_df)| {
            let df_total = base_df.saturating_add(t_df).min(n_total);
            (1.0 + ((n_total as f64 - df_total as f64 + 0.5) / (df_total as f64 + 0.5))).ln()
        })
        .collect();

    let mut hits = Vec::with_capacity(parsed_tail.len().min(top_k));
    for doc in parsed_tail {
        if !doc.passes_filter || !s3v_query::snapshot::shard_owns_key(&doc.record.document.key) {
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

#[cfg(feature = "lexical-search")]
fn score_tail_weighted_across_shards_layered(
    shards: &[&TextIndex],
    query_text: &str,
    text_fields: &BTreeMap<String, f64>,
    top_k: usize,
    filter: Option<&Filter>,
    superseded: &LayeredSuperseded<'_>,
    live_tail: &LayeredTail<'_>,
) -> Result<Vec<TextHit>> {
    validate_query(query_text, top_k, filter)?;
    validate_text_fields(text_fields)?;
    if live_tail.is_empty() {
        return Ok(Vec::new());
    }
    let term_list: Vec<String> = analyzed_terms(query_text)?.into_iter().collect();
    let field_entries: Vec<(&str, f64)> = text_fields
        .iter()
        .map(|(name, &weight)| (name.as_str(), weight))
        .collect();

    let mut active_base = 0usize;
    let mut field_df = vec![vec![0u64; term_list.len()]; field_entries.len()];
    let mut field_total_tokens = vec![0u64; field_entries.len()];
    for shard in shards {
        let excluded_indices = excluded_indices_for_shard_layered(shard, superseded);
        active_base =
            active_base.saturating_add(shard.members.len().saturating_sub(excluded_indices.len()));
        for (field_idx, (field_name, _)) in field_entries.iter().enumerate() {
            if let Some(fp) = shard.field_postings.fields.get(*field_name) {
                let excluded_tokens =
                    field_postings::sum_excluded_pairs(&fp.doc_lens, &excluded_indices);
                field_total_tokens[field_idx] = field_total_tokens[field_idx]
                    .saturating_add(fp.total_tokens.saturating_sub(excluded_tokens));
                for (term_idx, term) in term_list.iter().enumerate() {
                    if let Some(postings) = fp.terms.get(term.as_str()) {
                        let excluded_df =
                            field_postings::count_excluded_pairs(postings, &excluded_indices);
                        field_df[field_idx][term_idx] = field_df[field_idx][term_idx]
                            .saturating_add((postings.len() as u64).saturating_sub(excluded_df));
                    }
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
    let mut tail_docs = Vec::new();
    let mut analyzer = default_analyzer()?;
    for record in live_tail.values() {
        let passes_filter = filter.is_none_or(|f| query::matches(f, &record.document.metadata));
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
                    if let Ok(idx) = term_list.binary_search_by(|term| term.as_str().cmp(tok)) {
                        if tfs[idx] == 0 {
                            field_df[field_idx][idx] = field_df[field_idx][idx].saturating_add(1);
                        }
                        tfs[idx] = tfs[idx].saturating_add(1);
                    }
                }
            }
            field_total_tokens[field_idx] = field_total_tokens[field_idx].saturating_add(len);
            field_tfs.push((len, tfs));
        }
        tail_docs.push(TailDocEntry {
            key: &record.document.key,
            sequence: record.sequence,
            passes_filter,
            field_tfs,
        });
    }

    let n_total = active_base.saturating_add(tail_docs.len()).max(1) as f64;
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
                total_score +=
                    weight * idfs[field_idx][term_idx] * (tf_f * (K1 + 1.0) / (tf_f + norm));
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
    Ok(tail_hits)
}

#[cfg(all(test, feature = "lexical-search"))]
mod multi_pack_tests {
    use super::*;
    use crate::query::Filter;

    fn schema() -> IndexSchema {
        IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        }
    }

    fn doc(
        key: &str,
        seq: u64,
        tier: &str,
        title: &str,
        text: &str,
        vec: Vec<f32>,
    ) -> VersionedDocument {
        VersionedDocument {
            sequence: seq,
            document: Document {
                key: key.into(),
                vector: vec,
                metadata: BTreeMap::from([
                    ("tier".into(), Value::String(tier.into())),
                    ("title".into(), Value::String(title.into())),
                ]),
                text: Some(text.into()),
            },
        }
    }

    #[test]
    fn canonical_and_lexical_record_digests_preserve_contracts() {
        let s = schema();
        let rec = doc(
            "doc-1",
            1,
            "pro",
            "alpha",
            "rust vector search",
            vec![1.0, 0.0],
        );
        let mut records = BTreeMap::from([("doc-1".into(), rec.clone())]);

        let built = TextIndex::build(&s, &records).unwrap();
        let built_archive = built.archive().unwrap();
        assert!(TextIndex::open(&s, &records, &built_archive).is_ok());

        // canonical_digest covers vectors on TextIndex::open.
        records.get_mut("doc-1").unwrap().document.vector = vec![0.0, 1.0];
        assert!(matches!(
            TextIndex::open(&s, &records, &built_archive),
            Err(Error::Corrupt(_))
        ));

        // lexical_record_digest produces the exact vector-free digest used by build_from_lexical_docs
        // and rejects oversized text or invalid metadata.
        let lex_docs = built.export_lexical_docs().unwrap();
        let lex_built = TextIndex::build_from_lexical_docs(&s, &lex_docs).unwrap();
        let lex_reopened = TextIndex::open_from_members(
            &s,
            lex_built.members().to_vec(),
            lex_built.total_tokens(),
            &lex_built.archive().unwrap(),
        )
        .unwrap();
        assert_eq!(
            lex_reopened.search("rust", 5, None).unwrap(),
            built.search("rust", 5, None).unwrap()
        );
        let (_, expected_lex_digest) = lexical_record_digest(
            &s,
            &rec.document.key,
            rec.sequence,
            &rec.document.metadata,
            &rec.document.text,
        )
        .unwrap();
        let searcher = lex_built.reader.searcher();
        let fields = super::resolve_schema_fields(&lex_built.index.schema()).unwrap();
        let stored: TantivyDocument = searcher.doc(tantivy::DocAddress::new(0, 0)).unwrap();
        assert_eq!(
            stored.get_first(fields.digest).and_then(|v| v.as_str()),
            Some(expected_lex_digest.as_str())
        );

        let mut bad_docs = lex_docs.clone();
        bad_docs.get_mut("doc-1").unwrap().text = Some("a".repeat(s3v_format::MAX_TEXT_BYTES + 1));
        assert!(matches!(
            TextIndex::build_from_lexical_docs(&s, &bad_docs),
            Err(Error::Corrupt(_))
        ));
    }

    #[test]
    fn multi_pack_search_filtered_weighted_and_wal_tail_merge_deterministically() {
        let s = schema();
        let shard0_records = BTreeMap::from([
            (
                "a".into(),
                doc(
                    "a",
                    1,
                    "pro",
                    "fast engine",
                    "vector search fast",
                    vec![1.0, 0.0],
                ),
            ),
            (
                "b".into(),
                doc(
                    "b",
                    2,
                    "free",
                    "cold node",
                    "object storage",
                    vec![0.0, 1.0],
                ),
            ),
        ]);
        let shard1_records = BTreeMap::from([
            (
                "c".into(),
                doc(
                    "c",
                    3,
                    "pro",
                    "vector index",
                    "vector search index",
                    vec![1.0, 1.0],
                ),
            ),
            (
                "d".into(),
                doc("d", 4, "pro", "legacy doc", "fast vector", vec![0.5, 0.5]),
            ),
        ]);

        let p0 = TextIndex::build(&s, &shard0_records).unwrap();
        let p1 = TextIndex::build(&s, &shard1_records).unwrap();
        let expected_single = merge_lexical_hits(
            p0.search("vector search", 3, None).unwrap(),
            p1.search("vector search", 3, None).unwrap(),
            3,
        );

        let multi = MultiPackTextIndex::from_shards(vec![Arc::new(p0), Arc::new(p1)]).unwrap();
        assert_eq!(multi.shard_count(), 2);
        assert_eq!(multi.total_docs(), 4);
        assert_eq!(
            multi.search("vector search", 3, None).unwrap(),
            expected_single
        );

        let p0_owned = TextIndex::build(&s, &shard0_records).unwrap();
        let p1_owned = TextIndex::build(&s, &shard1_records).unwrap();
        let packed = TextIndex::from_packs(vec![p0_owned, p1_owned]).unwrap();
        assert_eq!(packed.shard_count(), 2);
        assert_eq!(
            packed.search_multi("vector search", 3, None).unwrap(),
            expected_single
        );

        let filter = Filter::Eq {
            field: "tier".into(),
            value: Value::String("pro".into()),
        };
        let fields = BTreeMap::from([("title".into(), 3.0), ("text".into(), 1.0)]);
        let superseded = BTreeSet::from(["a".into(), "d".into()]);
        let live_tail = BTreeMap::from([(
            "a".into(),
            doc(
                "a",
                5,
                "pro",
                "vector boost",
                "vector search",
                vec![1.0, 0.0],
            ),
        )]);

        let base_hits = packed
            .search_weighted_fields_multi("vector", &fields, 5, Some(&filter), &superseded)
            .unwrap();
        assert_eq!(
            base_hits.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
            vec!["c"]
        );
        let tail_hits = packed
            .score_tail_weighted_fields_multi(
                "vector",
                &fields,
                5,
                Some(&filter),
                &superseded,
                &live_tail,
            )
            .unwrap();
        let merged = merge_lexical_hits(base_hits, tail_hits, 5);
        assert_eq!(
            merged
                .iter()
                .map(|h| h.key.as_str())
                .collect::<BTreeSet<_>>(),
            BTreeSet::from(["a", "c"])
        );
        assert_eq!(merged.iter().find(|h| h.key == "a").unwrap().sequence, 5);

        let plain_base = packed
            .search_excluding_multi("fast", 5, Some(&filter), &superseded)
            .unwrap();
        assert!(plain_base.is_empty());
        let plain_tail = packed
            .score_tail_with_base_stats_multi("vector", 5, Some(&filter), &superseded, &live_tail)
            .unwrap();
        assert_eq!(plain_tail.len(), 1);
        assert_eq!(plain_tail[0].key, "a");
    }

    #[test]
    fn corpus_stats_sums_multi_pack_extra_shards_accurately() {
        let s = schema();
        let empty = TextIndex::build(&s, &BTreeMap::new()).unwrap();
        assert_eq!(empty.corpus_stats(), ShardLexicalStats::default());
        assert_eq!(
            records_corpus_stats(&BTreeMap::new()),
            ShardLexicalStats::default()
        );

        let p0_records = BTreeMap::from([
            (
                "a".into(),
                doc("a", 1, "pro", "t", "vector search fast", vec![1.0, 0.0]),
            ),
            (
                "b".into(),
                doc("b", 2, "pro", "t", "object storage", vec![0.0, 1.0]),
            ),
        ]);
        let p1_records = BTreeMap::from([
            (
                "c".into(),
                doc("c", 3, "pro", "t", "vector search index", vec![1.0, 1.0]),
            ),
            (
                "d".into(),
                doc("d", 4, "pro", "t", "fast vector", vec![0.5, 0.5]),
            ),
        ]);
        let p2_records = BTreeMap::from([(
            "e".into(),
            doc(
                "e",
                5,
                "pro",
                "t",
                "rust lexical bm25 engine",
                vec![0.2, 0.8],
            ),
        )]);

        let p0 = TextIndex::build(&s, &p0_records).unwrap();
        assert_eq!(
            p0.corpus_stats(),
            ShardLexicalStats {
                doc_count: 2,
                total_tokens: 5,
            }
        );

        let p1 = TextIndex::build(&s, &p1_records).unwrap();
        let p2 = TextIndex::build(&s, &p2_records).unwrap();
        let packed = TextIndex::from_packs(vec![p0, p1, p2]).unwrap();
        assert_eq!(packed.shard_count(), 3);
        assert_eq!(
            packed.corpus_stats(),
            ShardLexicalStats {
                doc_count: 5,
                total_tokens: 14,
            }
        );

        let mut all_records = p0_records;
        all_records.extend(p1_records);
        all_records.extend(p2_records);
        assert_eq!(records_corpus_stats(&all_records), packed.corpus_stats());
    }

    #[test]
    fn live_corpus_stats_handles_inserts_overwrites_and_deletes_without_sequence_drift() {
        let s = schema();
        let pack0 = BTreeMap::from([
            (
                "a".into(),
                doc("a", 1, "pro", "t", "alpha beta gamma", vec![1.0, 0.0]),
            ),
            (
                "b".into(),
                doc("b", 2, "pro", "t", "delta epsilon zeta", vec![0.0, 1.0]),
            ),
        ]);
        let pack1 = BTreeMap::from([
            (
                "c".into(),
                doc("c", 3, "pro", "t", "eta theta iota", vec![1.0, 1.0]),
            ),
            (
                "d".into(),
                doc("d", 4, "pro", "t", "kappa lambda mu", vec![0.5, 0.5]),
            ),
        ]);
        let base = TextIndex::from_packs(vec![
            TextIndex::build(&s, &pack0).unwrap(),
            TextIndex::build(&s, &pack1).unwrap(),
        ])
        .unwrap();

        assert_eq!(
            base.live_corpus_stats(&BTreeSet::new(), &BTreeMap::new()),
            ShardLexicalStats {
                doc_count: 4,
                total_tokens: 12,
            }
        );

        // Inserts with high WAL sequence numbers add exact doc and token counts.
        let mut no_text_doc = doc("f", 10_000, "pro", "t", "", vec![0.1, 0.2]);
        no_text_doc.document.text = None;
        let inserts = BTreeMap::from([
            (
                "e".into(),
                doc(
                    "e",
                    5_000,
                    "pro",
                    "t",
                    "new wal tail document",
                    vec![0.2, 0.3],
                ),
            ),
            ("f".into(), no_text_doc),
        ]);
        assert_eq!(
            base.live_corpus_stats(&BTreeSet::new(), &inserts),
            ShardLexicalStats {
                doc_count: 6,
                total_tokens: 16,
            }
        );

        // Overwrites + deletes ignore superseded keys absent from base and do not drift with sequence.
        let superseded = BTreeSet::from([
            "a".to_string(),
            "b".to_string(),
            "wal-only-deleted".to_string(),
        ]);
        let low_seq_tail = BTreeMap::from([(
            "a".into(),
            doc(
                "a",
                10,
                "pro",
                "t",
                "updated five token text value",
                vec![1.0, 0.0],
            ),
        )]);
        let high_seq_tail = BTreeMap::from([(
            "a".into(),
            doc(
                "a",
                999_999,
                "pro",
                "t",
                "updated five token text value",
                vec![1.0, 0.0],
            ),
        )]);
        let expected = ShardLexicalStats {
            doc_count: 3,
            total_tokens: 11,
        };
        assert_eq!(base.live_corpus_stats(&superseded, &low_seq_tail), expected);
        assert_eq!(
            base.live_corpus_stats(&superseded, &high_seq_tail),
            expected
        );
    }

    #[test]
    fn score_tail_across_shards_skips_unowned_keys_before_truncation() {
        let s = schema();
        let pack0 = BTreeMap::from([(
            "owned-base".into(),
            doc("owned-base", 1, "pro", "t", "alpha", vec![1.0, 0.0]),
        )]);
        let pack1 = BTreeMap::from([(
            "other-base".into(),
            doc("other-base", 2, "pro", "t", "beta", vec![0.0, 1.0]),
        )]);
        let multi = TextIndex::from_packs(vec![
            TextIndex::build(&s, &pack0).unwrap(),
            TextIndex::build(&s, &pack1).unwrap(),
        ])
        .unwrap();

        let vpm = Arc::new(
            s3v_format::VirtualPartitionMap::uniform(2, 64, s3v_format::ShardRouting::KeyHash)
                .unwrap(),
        );
        let owned_key = (0..1000)
            .map(|i| format!("owned-{i}"))
            .find(|k| vpm.shard_for_key(k) == 0)
            .unwrap();
        let unowned_key = (0..1000)
            .map(|i| format!("unowned-{i}"))
            .find(|k| vpm.shard_for_key(k) == 1)
            .unwrap();
        let live_tail = BTreeMap::from([
            (
                unowned_key.clone(),
                doc(
                    &unowned_key,
                    10,
                    "pro",
                    "t",
                    "needle needle needle needle",
                    vec![1.0, 0.0],
                ),
            ),
            (
                owned_key.clone(),
                doc(&owned_key, 11, "pro", "t", "needle", vec![0.5, 0.5]),
            ),
        ]);
        let empty = BTreeSet::new();
        let weights = BTreeMap::from([("text".to_string(), 1.0)]);
        let ownership = s3v_query::snapshot::ShardKeyOwnership::new(vpm, 0);

        s3v_query::snapshot::with_shard_key_ownership_sync(Some(ownership), || {
            let hits = multi
                .score_tail_with_base_stats_multi("needle", 1, None, &empty, &live_tail)
                .unwrap();
            assert_eq!(
                hits.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
                vec![owned_key.as_str()]
            );

            let weighted = multi
                .score_tail_weighted_fields_multi("needle", &weights, 1, None, &empty, &live_tail)
                .unwrap();
            assert_eq!(
                weighted.iter().map(|h| h.key.as_str()).collect::<Vec<_>>(),
                vec![owned_key.as_str()]
            );
        });
    }
}
