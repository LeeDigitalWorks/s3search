//! Native Agent Memory Engine built cleanly atop [`NativeApi`].
//!
//! Stores typed, temporally bounded memories inside standard `s3search`
//! namespaces (`Document` + Direct-WAL + `lexical_pack` + Tantivy pushdown)
//! using reserved `_mem_*` metadata fields while emitting KV-cache-friendly
//! `stable_prefix_memories` / `dynamic_suffix_memories`, cryptographic
//! `prefix_digest`, and cache-affinity `routing_affinity_key` headers for
//! vLLM, SGLang, and LMCache inference routers.
use super::native::{
    DEFAULT_INDEX_NAME, NamespaceRef, NativeApi, NativeDeleteRequest, NativeGetRequest,
    NativeQueryBatchItem, NativeQueryHit, NativeQueryMode, NativeQueryOptions, NativeQueryRequest,
    NativeUpsertRequest,
};
use crate::{
    Error, Result,
    engine::{Principal, ReadConsistency, validate_read_consistency},
    model::{Document, Metric},
    query::{self, Filter, MAX_ID_BYTES, MAX_TOP_K},
    text::FusionStrategy,
};
use s3v_filter::is_finite_scalar;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    time::{SystemTime, UNIX_EPOCH},
};

pub const MAX_MEMORY_UPSERT: usize = 100;
pub const MAX_MEMORY_TEXT_BYTES: usize = 64 * 1024;
pub const MAX_PINNED_LIMIT: usize = 64;
pub const DEFAULT_PINNED_LIMIT: usize = 16;
pub const DEFAULT_EPISODIC_TOP_K: usize = 10;
/// `2^53 - 1`: maximum integer represented losslessly in both `i64` and JSON `f64`.
pub const NO_EXPIRY_MS: i64 = 9_007_199_254_740_991;
pub const RESERVED_METADATA_PREFIX: &str = "_mem_";

const META_KIND: &str = "_mem_kind";
const META_ACTIVE: &str = "_mem_active";
const META_AGENT_ID: &str = "_mem_agent_id";
const META_USER_ID: &str = "_mem_user_id";
const META_SESSION_ID: &str = "_mem_session_id";
const META_CREATED_AT_MS: &str = "_mem_created_at_ms";
const META_VALID_AT_MS: &str = "_mem_valid_at_ms";
const META_EXPIRES_AT_MS: &str = "_mem_expires_at_ms";
const META_SUPERSEDED_BY: &str = "_mem_superseded_by";
const META_INVALIDATED_AT_MS: &str = "_mem_invalidated_at_ms";
const META_IMPORTANCE: &str = "_mem_importance";

fn corrupt(message: &str) -> Error {
    Error::Corrupt(message.into())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryKind {
    Pinned,
    #[default]
    Episodic,
}

impl MemoryKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Pinned => "pinned",
            Self::Episodic => "episodic",
        }
    }

    fn parse(raw: &str) -> Result<Self> {
        match raw {
            "pinned" => Ok(Self::Pinned),
            "episodic" => Ok(Self::Episodic),
            _ => Err(corrupt("invalid stored _mem_kind metadata")),
        }
    }
}

#[derive(Debug, Clone)]
pub struct MemoryInput {
    pub id: String,
    pub kind: MemoryKind,
    pub text: String,
    pub vector: Vec<f32>,
    pub agent_id: String,
    pub user_id: Option<String>,
    pub session_id: Option<String>,
    pub created_at_ms: Option<i64>,
    pub valid_at_ms: Option<i64>,
    pub expires_at_ms: Option<i64>,
    pub importance: f64,
    pub metadata: BTreeMap<String, Value>,
}

#[derive(Debug, Clone)]
pub struct MemoryUpsertRequest {
    pub namespace: NamespaceRef,
    pub memories: Vec<MemoryInput>,
    pub idempotency_key: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MemoryRecord {
    pub id: String,
    pub kind: MemoryKind,
    pub active: bool,
    pub text: String,
    pub agent_id: String,
    pub user_id: Option<String>,
    pub session_id: Option<String>,
    pub created_at_ms: i64,
    pub valid_at_ms: i64,
    pub expires_at_ms: Option<i64>,
    pub superseded_by: Option<String>,
    pub invalidated_at_ms: Option<i64>,
    pub importance: f64,
    pub metadata: BTreeMap<String, Value>,
    pub vector: Option<Vec<f32>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MemoryRecallHit {
    pub record: MemoryRecord,
    pub score: f64,
    pub distance: Option<f64>,
    pub effective_score: f64,
}

#[derive(Debug, Clone)]
pub struct MemoryRecallRequest {
    pub namespace: NamespaceRef,
    pub agent_id: Option<String>,
    pub user_id: Option<String>,
    pub session_id: Option<String>,
    pub mode: Option<NativeQueryMode>,
    pub query_vector: Option<Vec<f32>>,
    pub text_query: Option<String>,
    pub text_fields: Option<BTreeMap<String, f64>>,
    pub top_k: usize,
    pub pinned_limit: usize,
    pub as_of_ms: Option<i64>,
    pub half_life_ms: Option<f64>,
    pub filter: Option<Filter>,
    pub fusion: FusionStrategy,
    pub consistency: ReadConsistency,
    pub include_vector: bool,
    pub include_metadata: bool,
}

#[derive(Debug, Clone)]
pub struct MemoryRecallResponse {
    pub mode: NativeQueryMode,
    pub metric: Metric,
    pub consistency: ReadConsistency,
    pub snapshot_age_ms: u64,
    pub as_of_ms: i64,
    pub prefix_digest: String,
    pub routing_affinity_key: String,
    pub stable_prefix_memories: Vec<MemoryRecallHit>,
    pub dynamic_suffix_memories: Vec<MemoryRecallHit>,
}

#[derive(Debug, Clone)]
pub struct MemorySupersedeRequest {
    pub namespace: NamespaceRef,
    pub target_id: String,
    pub replacement: MemoryInput,
    pub invalidated_at_ms: Option<i64>,
    pub idempotency_key: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemorySupersedeResponse {
    pub superseded_id: String,
    pub replacement_id: String,
    pub invalidated_at_ms: i64,
}

#[derive(Debug, Clone)]
pub struct MemoryFetchRequest {
    pub namespace: NamespaceRef,
    pub ids: Vec<String>,
    pub include_vector: bool,
    pub include_metadata: bool,
}

#[derive(Debug, Clone)]
pub struct MemoryDeleteRequest {
    pub namespace: NamespaceRef,
    pub ids: Vec<String>,
    pub idempotency_key: Option<String>,
}

pub struct MemoryApi {
    native: NativeApi,
}

impl MemoryApi {
    pub fn new(api: std::sync::Arc<super::Api>) -> Self {
        Self {
            native: NativeApi::new(api),
        }
    }

    pub fn from_native(native: NativeApi) -> Self {
        Self { native }
    }

    pub fn native(&self) -> &NativeApi {
        &self.native
    }

    pub async fn upsert_memories(
        &self,
        principal: &Principal,
        request: MemoryUpsertRequest,
    ) -> Result<usize> {
        let limits = self.native.limits();
        if request.memories.is_empty() || request.memories.len() > limits.max_memory_upsert {
            return Err(Error::Invalid(format!(
                "memories upsert requires 1..={} items",
                limits.max_memory_upsert
            )));
        }
        let now_ms = current_unix_ms();
        let mut documents = Vec::with_capacity(request.memories.len());
        for memory in request.memories {
            documents.push(memory_input_to_document(
                memory,
                now_ms,
                limits.max_memory_text_bytes,
            )?);
        }
        let upserted = documents.len();
        Box::pin(self.native.upsert(
            principal,
            NativeUpsertRequest {
                namespace: request.namespace,
                documents,
                idempotency_key: request.idempotency_key,
            },
        ))
        .await?;
        Ok(upserted)
    }

    pub async fn recall_memories(
        &self,
        principal: &Principal,
        request: MemoryRecallRequest,
    ) -> Result<MemoryRecallResponse> {
        validate_read_consistency(request.consistency)?;
        if !(1..=MAX_TOP_K).contains(&request.top_k) {
            return Err(Error::Invalid("top_k must be between 1 and 100".into()));
        }
        let limits = self.native.limits();
        if request.pinned_limit > limits.max_pinned_limit {
            return Err(Error::Invalid(format!(
                "pinned_limit must be between 0 and {}",
                limits.max_pinned_limit
            )));
        }
        if let Some(hl) = request.half_life_ms
            && (!hl.is_finite() || hl <= 0.0)
        {
            return Err(Error::Invalid("half_life_ms must be finite and > 0".into()));
        }
        let as_of_ms = request.as_of_ms.unwrap_or_else(current_unix_ms);
        validate_timestamp_ms("as_of_ms", as_of_ms)?;
        if let Some(ref agent_id) = request.agent_id {
            validate_scope_id("agent_id", agent_id)?;
        }
        if let Some(ref user_id) = request.user_id {
            validate_scope_id("user_id", user_id)?;
        }
        if let Some(ref session_id) = request.session_id {
            validate_scope_id("session_id", session_id)?;
        }
        if let Some(ref user_filter) = request.filter {
            query::validate_filter(user_filter)?;
            reject_reserved_filter_fields(user_filter)?;
        }

        let effective_mode = match (
            request.mode,
            request.query_vector.is_some(),
            request.text_query.is_some(),
        ) {
            (Some(mode), _, _) => mode,
            (None, true, true) => NativeQueryMode::Hybrid,
            (None, true, false) => NativeQueryMode::Vector,
            (None, false, true) => NativeQueryMode::Lexical,
            (None, false, false) => {
                return Err(Error::Invalid(
                    "memories:recall requires query_vector and/or text_query".into(),
                ));
            }
        };

        let base_filters = build_base_filters(
            as_of_ms,
            request.agent_id.as_deref(),
            request.user_id.as_deref(),
            request.session_id.as_deref(),
        );
        let episodic_filter =
            build_kind_filter(&base_filters, MemoryKind::Episodic, request.filter.as_ref());
        let episodic_fetch_k = if request.half_life_ms.is_some() {
            request.top_k.saturating_mul(2).min(MAX_TOP_K)
        } else {
            request.top_k
        };
        let episodic_req = NativeQueryRequest {
            namespace: request.namespace.clone(),
            mode: effective_mode,
            vector: request.query_vector.clone(),
            text_query: request.text_query.clone(),
            top_k: episodic_fetch_k,
            filter: Some(episodic_filter),
            fusion: request.fusion,
            include_vector: request.include_vector,
            include_metadata: true,
            include_text: true,
        };

        let pinned_req = if request.pinned_limit > 0 {
            let pinned_mode = if request.query_vector.is_some() {
                NativeQueryMode::Vector
            } else {
                NativeQueryMode::Lexical
            };
            let pinned_filter = build_kind_filter(&base_filters, MemoryKind::Pinned, None);
            Some(NativeQueryRequest {
                namespace: request.namespace.clone(),
                mode: pinned_mode,
                vector: request.query_vector.clone(),
                text_query: (pinned_mode == NativeQueryMode::Lexical)
                    .then(|| request.text_query.clone())
                    .flatten(),
                top_k: request.pinned_limit,
                filter: Some(pinned_filter),
                fusion: FusionStrategy::default(),
                include_vector: request.include_vector,
                include_metadata: true,
                include_text: true,
            })
        } else {
            None
        };

        let (pinned_raw, episodic_raw, metric, snapshot_age_ms) =
            match (pinned_req, request.consistency) {
                (Some(pinned), consistency) => {
                    let batch = Box::pin(self.native.query_batch(
                        principal,
                        &request.namespace,
                        vec![
                            NativeQueryBatchItem {
                                request: pinned,
                                text_fields: None,
                                facets: Vec::new(),
                            },
                            NativeQueryBatchItem {
                                request: episodic_req,
                                text_fields: request.text_fields,
                                facets: Vec::new(),
                            },
                        ],
                        consistency,
                    ))
                    .await?;
                    let mut iter = batch.results.into_iter();
                    let pinned_res = iter.next().expect("pinned batch result");
                    let episodic_res = iter.next().expect("episodic batch result");
                    (
                        pinned_res.hits,
                        episodic_res.hits,
                        episodic_res.metric,
                        batch.snapshot_age_ms,
                    )
                }
                (None, consistency) => {
                    let episodic_res = Box::pin(self.native.query_with_options(
                        principal,
                        episodic_req,
                        NativeQueryOptions {
                            text_fields: request.text_fields,
                            consistency,
                            facets: Vec::new(),
                            explain: false,
                        },
                    ))
                    .await?;
                    (
                        Vec::new(),
                        episodic_res.hits,
                        episodic_res.metric,
                        episodic_res.snapshot_age_ms,
                    )
                }
            };

        let mut stable_prefix_memories: Vec<MemoryRecallHit> = pinned_raw
            .into_iter()
            .map(|hit| {
                native_hit_to_memory_hit(
                    hit,
                    NativeQueryMode::Vector,
                    as_of_ms,
                    None,
                    request.include_metadata,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        // Strict deterministic sort order keeps LLM prompt prefixes identical across turns.
        stable_prefix_memories.sort_by(|a, b| {
            a.record
                .created_at_ms
                .cmp(&b.record.created_at_ms)
                .then_with(|| a.record.id.cmp(&b.record.id))
        });
        let prefix_ids: BTreeSet<String> = stable_prefix_memories
            .iter()
            .map(|item| item.record.id.clone())
            .collect();

        let prefix_digest = compute_prefix_digest(&stable_prefix_memories);
        let routing_affinity_key = compute_routing_affinity_key(
            principal.tenant(),
            &request.namespace.namespace,
            request.agent_id.as_deref(),
            request.user_id.as_deref(),
            &prefix_digest,
        );

        let mut dynamic_suffix_memories: Vec<MemoryRecallHit> = episodic_raw
            .into_iter()
            .filter(|hit| !prefix_ids.contains(&hit.key))
            .map(|hit| {
                native_hit_to_memory_hit(
                    hit,
                    effective_mode,
                    as_of_ms,
                    request.half_life_ms,
                    request.include_metadata,
                )
            })
            .collect::<Result<Vec<_>>>()?;

        if request.half_life_ms.is_some() {
            dynamic_suffix_memories.sort_by(|a, b| {
                b.effective_score
                    .total_cmp(&a.effective_score)
                    .then_with(|| a.record.id.cmp(&b.record.id))
            });
        }
        dynamic_suffix_memories.truncate(request.top_k);

        Ok(MemoryRecallResponse {
            mode: effective_mode,
            metric,
            consistency: request.consistency,
            snapshot_age_ms,
            as_of_ms,
            prefix_digest,
            routing_affinity_key,
            stable_prefix_memories,
            dynamic_suffix_memories,
        })
    }

    pub async fn supersede_memory(
        &self,
        principal: &Principal,
        request: MemorySupersedeRequest,
    ) -> Result<MemorySupersedeResponse> {
        query::validate_key(&request.target_id)?;
        query::validate_key(&request.replacement.id)?;
        if request.replacement.id == request.target_id {
            return Err(Error::Invalid(
                "replacement memory id must differ from target_id".into(),
            ));
        }
        let now_ms = current_unix_ms();
        let invalidated_at_ms = request.invalidated_at_ms.unwrap_or(now_ms);
        validate_timestamp_ms("invalidated_at_ms", invalidated_at_ms)?;

        let existing = Box::pin(self.native.get(
            principal,
            NativeGetRequest {
                namespace: request.namespace.clone(),
                keys: vec![request.target_id.clone()],
                include_vector: true,
                include_metadata: true,
                include_text: true,
            },
        ))
        .await?;
        let Some(mut old_doc) = existing.into_iter().next() else {
            return Err(Error::NotFound);
        };
        if old_doc.vector.is_empty() {
            return Err(corrupt("target memory lacks vector payload"));
        }
        old_doc
            .metadata
            .insert(META_ACTIVE.to_owned(), Value::Bool(false));
        old_doc.metadata.insert(
            META_SUPERSEDED_BY.to_owned(),
            Value::String(request.replacement.id.clone()),
        );
        old_doc.metadata.insert(
            META_INVALIDATED_AT_MS.to_owned(),
            Value::from(invalidated_at_ms),
        );

        let replacement_id = request.replacement.id.clone();
        let new_doc = memory_input_to_document(
            request.replacement,
            invalidated_at_ms,
            self.native.limits().max_memory_text_bytes,
        )?;

        Box::pin(self.native.upsert(
            principal,
            NativeUpsertRequest {
                namespace: request.namespace,
                documents: vec![old_doc, new_doc],
                idempotency_key: request.idempotency_key,
            },
        ))
        .await?;

        Ok(MemorySupersedeResponse {
            superseded_id: request.target_id,
            replacement_id,
            invalidated_at_ms,
        })
    }

    pub async fn fetch_memories(
        &self,
        principal: &Principal,
        request: MemoryFetchRequest,
    ) -> Result<Vec<MemoryRecord>> {
        let docs = Box::pin(self.native.get(
            principal,
            NativeGetRequest {
                namespace: request.namespace,
                keys: request.ids,
                include_vector: request.include_vector,
                include_metadata: true,
                include_text: true,
            },
        ))
        .await?;
        docs.into_iter()
            .map(|doc| {
                let vector = request.include_vector.then_some(doc.vector);
                document_parts_to_memory_record(
                    doc.key,
                    doc.metadata,
                    doc.text,
                    vector,
                    request.include_metadata,
                )
            })
            .collect()
    }

    pub async fn delete_memories(
        &self,
        principal: &Principal,
        request: MemoryDeleteRequest,
    ) -> Result<()> {
        self.native
            .delete(
                principal,
                NativeDeleteRequest {
                    namespace: request.namespace,
                    keys: request.ids,
                    idempotency_key: request.idempotency_key,
                },
            )
            .await
    }
}

pub fn default_namespace_ref(namespace: String) -> NamespaceRef {
    NamespaceRef {
        namespace,
        index: DEFAULT_INDEX_NAME.to_owned(),
    }
}

fn current_unix_ms() -> i64 {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0_u128, |d| d.as_millis());
    i64::try_from(millis)
        .unwrap_or(NO_EXPIRY_MS)
        .clamp(0, NO_EXPIRY_MS)
}

fn validate_scope_id(field: &str, value: &str) -> Result<()> {
    if value.is_empty() || value.len() > MAX_ID_BYTES || value.contains('\0') {
        return Err(Error::Invalid(format!(
            "{field} must be 1..={MAX_ID_BYTES} bytes without NUL"
        )));
    }
    Ok(())
}

fn validate_timestamp_ms(field: &str, value: i64) -> Result<()> {
    if !(0..=NO_EXPIRY_MS).contains(&value) {
        return Err(Error::Invalid(format!(
            "{field} must be between 0 and {NO_EXPIRY_MS}"
        )));
    }
    Ok(())
}

fn reject_reserved_filter_fields(filter: &Filter) -> Result<()> {
    let mut stack = vec![filter];
    while let Some(current) = stack.pop() {
        let field = match current {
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
            | Filter::Exists { field, .. } => Some(field.as_str()),
            Filter::And { filters } | Filter::Or { filters } => {
                stack.extend(filters.iter());
                None
            }
        };
        if let Some(name) = field
            && name.starts_with(RESERVED_METADATA_PREFIX)
        {
            return Err(Error::Invalid(
                "user filter cannot target reserved _mem_* fields".into(),
            ));
        }
    }
    Ok(())
}

fn memory_input_to_document(
    input: MemoryInput,
    now_ms: i64,
    max_text_bytes: usize,
) -> Result<Document> {
    query::validate_key(&input.id)?;
    validate_scope_id("agent_id", &input.agent_id)?;
    if input.text.trim().is_empty() || input.text.len() > max_text_bytes {
        return Err(Error::Invalid(format!(
            "memory text must be non-empty and <= {max_text_bytes} bytes"
        )));
    }
    if input.vector.is_empty() || input.vector.iter().any(|v| !v.is_finite()) {
        return Err(Error::Invalid(
            "memory vector must be non-empty and finite".into(),
        ));
    }
    if let Some(ref user_id) = input.user_id {
        validate_scope_id("user_id", user_id)?;
    }
    if let Some(ref session_id) = input.session_id {
        validate_scope_id("session_id", session_id)?;
    }
    let created_at_ms = input.created_at_ms.unwrap_or(now_ms);
    validate_timestamp_ms("created_at_ms", created_at_ms)?;
    let valid_at_ms = input.valid_at_ms.unwrap_or(created_at_ms);
    validate_timestamp_ms("valid_at_ms", valid_at_ms)?;
    let expires_at_ms = input.expires_at_ms.unwrap_or(NO_EXPIRY_MS);
    validate_timestamp_ms("expires_at_ms", expires_at_ms)?;
    if expires_at_ms <= valid_at_ms {
        return Err(Error::Invalid(
            "expires_at_ms must be greater than valid_at_ms".into(),
        ));
    }
    if !input.importance.is_finite() || !(0.01..=100.0).contains(&input.importance) {
        return Err(Error::Invalid(
            "importance must be finite and in 0.01..=100.0".into(),
        ));
    }

    let mut metadata = BTreeMap::new();
    for (key, value) in input.metadata {
        query::validate_key(&key)?;
        if key.starts_with(RESERVED_METADATA_PREFIX) {
            return Err(Error::Invalid(
                "metadata keys starting with _mem_ are reserved".into(),
            ));
        }
        if !is_finite_scalar(&value) {
            return Err(Error::Invalid(
                "memory metadata values must be finite JSON scalars".into(),
            ));
        }
        metadata.insert(key, value);
    }

    metadata.insert(
        META_KIND.to_owned(),
        Value::String(input.kind.as_str().to_owned()),
    );
    metadata.insert(META_ACTIVE.to_owned(), Value::Bool(true));
    metadata.insert(META_AGENT_ID.to_owned(), Value::String(input.agent_id));
    metadata.insert(
        META_USER_ID.to_owned(),
        Value::String(input.user_id.unwrap_or_default()),
    );
    metadata.insert(
        META_SESSION_ID.to_owned(),
        Value::String(input.session_id.unwrap_or_default()),
    );
    metadata.insert(META_CREATED_AT_MS.to_owned(), Value::from(created_at_ms));
    metadata.insert(META_VALID_AT_MS.to_owned(), Value::from(valid_at_ms));
    metadata.insert(META_EXPIRES_AT_MS.to_owned(), Value::from(expires_at_ms));
    metadata.insert(META_SUPERSEDED_BY.to_owned(), Value::String(String::new()));
    metadata.insert(META_INVALIDATED_AT_MS.to_owned(), Value::from(0_i64));
    metadata.insert(META_IMPORTANCE.to_owned(), Value::from(input.importance));

    Ok(Document {
        key: input.id,
        vector: input.vector,
        metadata,
        text: Some(input.text),
    })
}

fn build_base_filters(
    as_of_ms: i64,
    agent_id: Option<&str>,
    user_id: Option<&str>,
    session_id: Option<&str>,
) -> Vec<Filter> {
    let as_of_num = serde_json::Number::from(as_of_ms as u64);
    let mut filters = vec![
        Filter::Eq {
            field: META_ACTIVE.to_owned(),
            value: Value::Bool(true),
        },
        Filter::Lte {
            field: META_VALID_AT_MS.to_owned(),
            value: as_of_num.clone(),
        },
        Filter::Gt {
            field: META_EXPIRES_AT_MS.to_owned(),
            value: as_of_num,
        },
    ];
    if let Some(agent_id) = agent_id {
        filters.push(Filter::Eq {
            field: META_AGENT_ID.to_owned(),
            value: Value::String(agent_id.to_owned()),
        });
    }
    if let Some(user_id) = user_id {
        filters.push(Filter::Eq {
            field: META_USER_ID.to_owned(),
            value: Value::String(user_id.to_owned()),
        });
    }
    if let Some(session_id) = session_id {
        filters.push(Filter::Eq {
            field: META_SESSION_ID.to_owned(),
            value: Value::String(session_id.to_owned()),
        });
    }
    filters
}

fn build_kind_filter(base: &[Filter], kind: MemoryKind, extra: Option<&Filter>) -> Filter {
    let mut filters = base.to_vec();
    filters.push(Filter::Eq {
        field: META_KIND.to_owned(),
        value: Value::String(kind.as_str().to_owned()),
    });
    if let Some(extra) = extra {
        match extra {
            Filter::And { filters: children } => filters.extend(children.iter().cloned()),
            other => filters.push(other.clone()),
        }
    }
    Filter::And { filters }
}

fn native_hit_to_memory_hit(
    hit: NativeQueryHit,
    mode: NativeQueryMode,
    as_of_ms: i64,
    half_life_ms: Option<f64>,
    include_metadata: bool,
) -> Result<MemoryRecallHit> {
    let metadata = hit
        .metadata
        .ok_or_else(|| corrupt("memory hit missing metadata"))?;
    let score = hit.score;
    let distance = hit.distance;
    let vector_score = hit.vector_score;
    let record =
        document_parts_to_memory_record(hit.key, metadata, hit.text, hit.vector, include_metadata)?;
    let base_relevance = match mode {
        NativeQueryMode::Vector => {
            vector_score.unwrap_or_else(|| 1.0 / (1.0 + distance.unwrap_or(0.0).max(0.0)))
        }
        NativeQueryMode::Lexical | NativeQueryMode::Hybrid => score.max(0.0),
    };
    let effective_score = match half_life_ms {
        Some(hl) => {
            let age_ms = (as_of_ms - record.created_at_ms).max(0) as f64;
            let decay = 0.5_f64.powf(age_ms / hl);
            base_relevance * decay * record.importance
        }
        None => base_relevance,
    };
    Ok(MemoryRecallHit {
        record,
        score,
        distance,
        effective_score,
    })
}

fn document_parts_to_memory_record(
    id: String,
    mut metadata: BTreeMap<String, Value>,
    text: Option<String>,
    vector: Option<Vec<f32>>,
    include_user_metadata: bool,
) -> Result<MemoryRecord> {
    let kind_raw = metadata
        .remove(META_KIND)
        .and_then(|v| v.as_str().map(str::to_owned))
        .ok_or_else(|| corrupt("missing _mem_kind metadata"))?;
    let kind = MemoryKind::parse(&kind_raw)?;
    let active = metadata
        .remove(META_ACTIVE)
        .and_then(|v| v.as_bool())
        .ok_or_else(|| corrupt("missing _mem_active metadata"))?;
    let agent_id = metadata
        .remove(META_AGENT_ID)
        .and_then(|v| v.as_str().map(str::to_owned))
        .filter(|s| !s.is_empty())
        .ok_or_else(|| corrupt("missing _mem_agent_id metadata"))?;
    let user_id = metadata
        .remove(META_USER_ID)
        .and_then(|v| v.as_str().map(str::to_owned))
        .filter(|s| !s.is_empty());
    let session_id = metadata
        .remove(META_SESSION_ID)
        .and_then(|v| v.as_str().map(str::to_owned))
        .filter(|s| !s.is_empty());
    let created_at_ms = metadata
        .remove(META_CREATED_AT_MS)
        .and_then(|v| v.as_i64())
        .ok_or_else(|| corrupt("missing _mem_created_at_ms metadata"))?;
    let valid_at_ms = metadata
        .remove(META_VALID_AT_MS)
        .and_then(|v| v.as_i64())
        .ok_or_else(|| corrupt("missing _mem_valid_at_ms metadata"))?;
    let expires_raw = metadata
        .remove(META_EXPIRES_AT_MS)
        .and_then(|v| v.as_i64())
        .ok_or_else(|| corrupt("missing _mem_expires_at_ms metadata"))?;
    let expires_at_ms = (expires_raw < NO_EXPIRY_MS).then_some(expires_raw);
    let superseded_by = metadata
        .remove(META_SUPERSEDED_BY)
        .and_then(|v| v.as_str().map(str::to_owned))
        .filter(|s| !s.is_empty());
    let invalidated_raw = metadata
        .remove(META_INVALIDATED_AT_MS)
        .and_then(|v| v.as_i64())
        .unwrap_or(0);
    let invalidated_at_ms = (invalidated_raw > 0).then_some(invalidated_raw);
    let importance = metadata
        .remove(META_IMPORTANCE)
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite())
        .unwrap_or(1.0);

    // Strip any forward-compatible internal `_mem_*` keys before returning user metadata.
    metadata.retain(|key, _| !key.starts_with(RESERVED_METADATA_PREFIX));
    let user_metadata = if include_user_metadata {
        metadata
    } else {
        BTreeMap::new()
    };

    Ok(MemoryRecord {
        id,
        kind,
        active,
        text: text.unwrap_or_default(),
        agent_id,
        user_id,
        session_id,
        created_at_ms,
        valid_at_ms,
        expires_at_ms,
        superseded_by,
        invalidated_at_ms,
        importance,
        metadata: user_metadata,
        vector,
    })
}

fn compute_prefix_digest(memories: &[MemoryRecallHit]) -> String {
    let mut hasher = Sha256::new();
    hasher.update((memories.len() as u64).to_le_bytes());
    for hit in memories {
        let rec = &hit.record;
        hasher.update((rec.id.len() as u64).to_le_bytes());
        hasher.update(rec.id.as_bytes());
        hasher.update(rec.created_at_ms.to_le_bytes());
        hasher.update((rec.text.len() as u64).to_le_bytes());
        hasher.update(rec.text.as_bytes());
    }
    hex_lower(&hasher.finalize())
}

fn compute_routing_affinity_key(
    tenant: &str,
    namespace: &str,
    agent_id: Option<&str>,
    user_id: Option<&str>,
    prefix_digest: &str,
) -> String {
    let mut hasher = Sha256::new();
    for field in [
        tenant,
        namespace,
        agent_id.unwrap_or(""),
        user_id.unwrap_or(""),
        prefix_digest,
    ] {
        hasher.update((field.len() as u64).to_le_bytes());
        hasher.update(field.as_bytes());
    }
    let full = hex_lower(&hasher.finalize());
    full[..32].to_owned()
}

fn hex_lower(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        api::{Api, ApiConfig},
        catalog::ObjectCatalog,
        engine::Engine,
        metadata::object::ObjectMetadata,
        model::{FORMAT_VERSION, IndexSchema},
        storage::ObjectStoreBlob,
    };
    use object_store::memory::InMemory;
    use std::sync::Arc;

    #[tokio::test]
    async fn memory_api_prefix_stability_supersession_ttl_and_decay() {
        let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
        let metadata = Arc::new(ObjectMetadata::new(store.clone(), "mem-test", None).unwrap());
        let catalog = Arc::new(
            ObjectCatalog::new(store.clone(), "mem-test", None, metadata.clone()).unwrap(),
        );
        let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
        let engine = Arc::new(Engine::new(metadata, blobs).with_checkpoint_cache(8 * 1024 * 1024));
        let api = Arc::new(
            Api::new(
                engine,
                catalog,
                ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "123456789012".into(),
                    writer_owner: "mem-writer".into(),
                },
            )
            .unwrap(),
        );
        let mem = MemoryApi::new(api);
        let principal = Principal::local("tenant-mem".into()).unwrap();
        let ns = default_namespace_ref("agent-mem".into());

        mem.native()
            .create_namespace(
                &principal,
                &ns,
                &IndexSchema {
                    version: FORMAT_VERSION,
                    dimension: 4,
                    metric: Metric::Cosine,
                },
            )
            .await
            .unwrap();

        let err = mem
            .upsert_memories(
                &principal,
                MemoryUpsertRequest {
                    namespace: ns.clone(),
                    memories: vec![MemoryInput {
                        id: "bad-reserved".into(),
                        kind: MemoryKind::Pinned,
                        text: "should fail".into(),
                        vector: vec![1.0, 0.0, 0.0, 0.0],
                        agent_id: "planner".into(),
                        user_id: Some("alice".into()),
                        session_id: None,
                        created_at_ms: Some(1_000),
                        valid_at_ms: Some(1_000),
                        expires_at_ms: None,
                        importance: 1.0,
                        metadata: BTreeMap::from([(
                            "_mem_custom".into(),
                            Value::String("x".into()),
                        )]),
                    }],
                    idempotency_key: None,
                },
            )
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Invalid(_)));

        let items = vec![
            MemoryInput {
                id: "pin-b".into(),
                kind: MemoryKind::Pinned,
                text: "User works in Pacific time".into(),
                vector: vec![0.0, 1.0, 0.0, 0.0],
                agent_id: "planner".into(),
                user_id: Some("alice".into()),
                session_id: None,
                created_at_ms: Some(2_000),
                valid_at_ms: Some(1_000),
                expires_at_ms: None,
                importance: 1.0,
                metadata: BTreeMap::from([("source".into(), Value::String("profile".into()))]),
            },
            MemoryInput {
                id: "pin-a".into(),
                kind: MemoryKind::Pinned,
                text: "User prefers concise Rust examples".into(),
                vector: vec![1.0, 0.0, 0.0, 0.0],
                agent_id: "planner".into(),
                user_id: Some("alice".into()),
                session_id: None,
                created_at_ms: Some(1_000),
                valid_at_ms: Some(1_000),
                expires_at_ms: None,
                importance: 1.0,
                metadata: BTreeMap::new(),
            },
            MemoryInput {
                id: "ep-old".into(),
                kind: MemoryKind::Episodic,
                text: "Discussed deployment in sfo3 yesterday".into(),
                vector: vec![0.99, 0.05, 0.0, 0.0],
                agent_id: "planner".into(),
                user_id: Some("alice".into()),
                session_id: Some("s1".into()),
                created_at_ms: Some(1_000),
                valid_at_ms: Some(1_000),
                expires_at_ms: None,
                importance: 1.0,
                metadata: BTreeMap::new(),
            },
            MemoryInput {
                id: "ep-new".into(),
                kind: MemoryKind::Episodic,
                text: "Switched deployment region check today".into(),
                vector: vec![0.95, 0.1, 0.0, 0.0],
                agent_id: "planner".into(),
                user_id: Some("alice".into()),
                session_id: Some("s2".into()),
                created_at_ms: Some(10_000),
                valid_at_ms: Some(1_000),
                expires_at_ms: None,
                importance: 1.0,
                metadata: BTreeMap::new(),
            },
            MemoryInput {
                id: "ep-expired".into(),
                kind: MemoryKind::Episodic,
                text: "Temporary maintenance token".into(),
                vector: vec![1.0, 0.0, 0.0, 0.0],
                agent_id: "planner".into(),
                user_id: Some("alice".into()),
                session_id: None,
                created_at_ms: Some(1_000),
                valid_at_ms: Some(1_000),
                expires_at_ms: Some(5_000),
                importance: 1.0,
                metadata: BTreeMap::new(),
            },
            MemoryInput {
                id: "ep-future".into(),
                kind: MemoryKind::Episodic,
                text: "Scheduled future reminder".into(),
                vector: vec![1.0, 0.0, 0.0, 0.0],
                agent_id: "planner".into(),
                user_id: Some("alice".into()),
                session_id: None,
                created_at_ms: Some(1_000),
                valid_at_ms: Some(20_000),
                expires_at_ms: None,
                importance: 1.0,
                metadata: BTreeMap::new(),
            },
        ];
        assert_eq!(
            mem.upsert_memories(
                &principal,
                MemoryUpsertRequest {
                    namespace: ns.clone(),
                    memories: items,
                    idempotency_key: None,
                },
            )
            .await
            .unwrap(),
            6
        );

        let recall_1 = mem
            .recall_memories(
                &principal,
                MemoryRecallRequest {
                    namespace: ns.clone(),
                    agent_id: Some("planner".into()),
                    user_id: Some("alice".into()),
                    session_id: None,
                    mode: Some(NativeQueryMode::Vector),
                    query_vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                    text_query: None,
                    text_fields: None,
                    top_k: 5,
                    pinned_limit: 8,
                    as_of_ms: Some(10_000),
                    half_life_ms: Some(2_000.0),
                    filter: None,
                    fusion: FusionStrategy::default(),
                    consistency: ReadConsistency::Strong,
                    include_vector: false,
                    include_metadata: true,
                },
            )
            .await
            .unwrap();

        // Pinned prefix is ordered strictly by (created_at_ms ASC, id ASC).
        let prefix_ids: Vec<&str> = recall_1
            .stable_prefix_memories
            .iter()
            .map(|h| h.record.id.as_str())
            .collect();
        assert_eq!(prefix_ids, vec!["pin-a", "pin-b"]);
        assert_eq!(
            recall_1.stable_prefix_memories[1]
                .record
                .metadata
                .get("source"),
            Some(&Value::String("profile".into()))
        );
        // Expired and future items are excluded, and half_life_ms puts ep-new before ep-old.
        let suffix_ids: Vec<&str> = recall_1
            .dynamic_suffix_memories
            .iter()
            .map(|h| h.record.id.as_str())
            .collect();
        assert_eq!(suffix_ids, vec!["ep-new", "ep-old"]);

        // Completely different query vector yields identical stable_prefix_memories, prefix_digest, and routing_affinity_key!
        let recall_2 = mem
            .recall_memories(
                &principal,
                MemoryRecallRequest {
                    namespace: ns.clone(),
                    agent_id: Some("planner".into()),
                    user_id: Some("alice".into()),
                    session_id: None,
                    mode: Some(NativeQueryMode::Vector),
                    query_vector: Some(vec![0.0, 1.0, 0.0, 0.0]),
                    text_query: None,
                    text_fields: None,
                    top_k: 5,
                    pinned_limit: 8,
                    as_of_ms: Some(10_000),
                    half_life_ms: None,
                    filter: None,
                    fusion: FusionStrategy::default(),
                    consistency: ReadConsistency::Strong,
                    include_vector: false,
                    include_metadata: true,
                },
            )
            .await
            .unwrap();
        assert_eq!(
            recall_1.prefix_digest, recall_2.prefix_digest,
            "KV prefix digest must remain invariant when pinned memories do not change"
        );
        assert_eq!(
            recall_1.routing_affinity_key, recall_2.routing_affinity_key,
            "routing_affinity_key must remain invariant across queries"
        );

        // Atomic supersession of pin-b rotates prefix_digest & hides pin-b from recall while preserving audit record on fetch.
        let sup = mem
            .supersede_memory(
                &principal,
                MemorySupersedeRequest {
                    namespace: ns.clone(),
                    target_id: "pin-b".into(),
                    replacement: MemoryInput {
                        id: "pin-c".into(),
                        kind: MemoryKind::Pinned,
                        text: "User moved to Eastern time".into(),
                        vector: vec![0.0, 1.0, 0.0, 0.0],
                        agent_id: "planner".into(),
                        user_id: Some("alice".into()),
                        session_id: None,
                        created_at_ms: Some(11_000),
                        valid_at_ms: Some(11_000),
                        expires_at_ms: None,
                        importance: 1.0,
                        metadata: BTreeMap::new(),
                    },
                    invalidated_at_ms: Some(11_000),
                    idempotency_key: None,
                },
            )
            .await
            .unwrap();
        assert_eq!(sup.superseded_id, "pin-b");
        assert_eq!(sup.replacement_id, "pin-c");

        let recall_after = mem
            .recall_memories(
                &principal,
                MemoryRecallRequest {
                    namespace: ns.clone(),
                    agent_id: Some("planner".into()),
                    user_id: Some("alice".into()),
                    session_id: None,
                    mode: Some(NativeQueryMode::Vector),
                    query_vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                    text_query: None,
                    text_fields: None,
                    top_k: 5,
                    pinned_limit: 8,
                    as_of_ms: Some(12_000),
                    half_life_ms: None,
                    filter: None,
                    fusion: FusionStrategy::default(),
                    consistency: ReadConsistency::Strong,
                    include_vector: false,
                    include_metadata: true,
                },
            )
            .await
            .unwrap();
        let after_prefix_ids: Vec<&str> = recall_after
            .stable_prefix_memories
            .iter()
            .map(|h| h.record.id.as_str())
            .collect();
        assert_eq!(after_prefix_ids, vec!["pin-a", "pin-c"]);
        assert_ne!(recall_after.prefix_digest, recall_1.prefix_digest);

        let fetched = mem
            .fetch_memories(
                &principal,
                MemoryFetchRequest {
                    namespace: ns,
                    ids: vec!["pin-b".into(), "pin-c".into()],
                    include_vector: false,
                    include_metadata: true,
                },
            )
            .await
            .unwrap();
        assert_eq!(fetched.len(), 2);
        assert!(!fetched[0].active);
        assert_eq!(fetched[0].superseded_by.as_deref(), Some("pin-c"));
        assert!(fetched[1].active);
    }

    #[tokio::test]
    async fn eventual_recall_shares_single_snapshot_cut_between_pinned_and_episodic() {
        let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
        let metadata = Arc::new(ObjectMetadata::new(store.clone(), "mem-eventual", None).unwrap());
        let catalog = Arc::new(
            ObjectCatalog::new(store.clone(), "mem-eventual", None, metadata.clone()).unwrap(),
        );
        let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
        let engine = Arc::new(Engine::new(metadata, blobs).with_checkpoint_cache(8 * 1024 * 1024));
        let api = Arc::new(
            Api::new(
                engine.clone(),
                catalog,
                ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "123456789012".into(),
                    writer_owner: "memory-eventual-test".into(),
                },
            )
            .unwrap(),
        );
        let mem = MemoryApi::new(api);
        let principal = Principal::local("mem-eventual".into()).unwrap();
        let ns = default_namespace_ref("mem-eventual-ns".into());
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        mem.native()
            .create_namespace(&principal, &ns, &schema)
            .await
            .unwrap();

        mem.upsert_memories(
            &principal,
            MemoryUpsertRequest {
                namespace: ns.clone(),
                memories: vec![
                    MemoryInput {
                        id: "pin-v1".into(),
                        kind: MemoryKind::Pinned,
                        text: "Pinned v1".into(),
                        vector: vec![1.0, 0.0, 0.0, 0.0],
                        agent_id: "planner".into(),
                        user_id: Some("alice".into()),
                        session_id: None,
                        created_at_ms: Some(1_000),
                        valid_at_ms: Some(1_000),
                        expires_at_ms: None,
                        importance: 1.0,
                        metadata: BTreeMap::new(),
                    },
                    MemoryInput {
                        id: "epi-v1".into(),
                        kind: MemoryKind::Episodic,
                        text: "Episodic v1".into(),
                        vector: vec![1.0, 0.0, 0.0, 0.0],
                        agent_id: "planner".into(),
                        user_id: Some("alice".into()),
                        session_id: None,
                        created_at_ms: Some(1_000),
                        valid_at_ms: Some(1_000),
                        expires_at_ms: None,
                        importance: 1.0,
                        metadata: BTreeMap::new(),
                    },
                ],
                idempotency_key: None,
            },
        )
        .await
        .unwrap();

        let recall_req = MemoryRecallRequest {
            namespace: ns.clone(),
            agent_id: Some("planner".into()),
            user_id: Some("alice".into()),
            session_id: None,
            mode: Some(NativeQueryMode::Vector),
            query_vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
            text_query: None,
            text_fields: None,
            top_k: 5,
            pinned_limit: 8,
            as_of_ms: Some(10_000),
            half_life_ms: None,
            filter: None,
            fusion: FusionStrategy::default(),
            consistency: ReadConsistency::Eventual {
                max_staleness_ms: 5_000,
            },
            include_vector: false,
            include_metadata: true,
        };

        // First eventual recall warms eventual_snapshot_cache on cut 1.
        let cut1 = mem
            .recall_memories(&principal, recall_req.clone())
            .await
            .unwrap();
        assert_eq!(
            cut1.stable_prefix_memories
                .iter()
                .map(|h| h.record.id.as_str())
                .collect::<Vec<_>>(),
            vec!["pin-v1"]
        );
        assert_eq!(
            cut1.dynamic_suffix_memories
                .iter()
                .map(|h| h.record.id.as_str())
                .collect::<Vec<_>>(),
            vec!["epi-v1"]
        );

        // Write cut 2 containing both pin-v2 and epi-v2.
        mem.upsert_memories(
            &principal,
            MemoryUpsertRequest {
                namespace: ns.clone(),
                memories: vec![
                    MemoryInput {
                        id: "pin-v2".into(),
                        kind: MemoryKind::Pinned,
                        text: "Pinned v2".into(),
                        vector: vec![0.9, 0.1, 0.0, 0.0],
                        agent_id: "planner".into(),
                        user_id: Some("alice".into()),
                        session_id: None,
                        created_at_ms: Some(2_000),
                        valid_at_ms: Some(2_000),
                        expires_at_ms: None,
                        importance: 1.0,
                        metadata: BTreeMap::new(),
                    },
                    MemoryInput {
                        id: "epi-v2".into(),
                        kind: MemoryKind::Episodic,
                        text: "Episodic v2".into(),
                        vector: vec![0.9, 0.1, 0.0, 0.0],
                        agent_id: "planner".into(),
                        user_id: Some("alice".into()),
                        session_id: None,
                        created_at_ms: Some(2_000),
                        valid_at_ms: Some(2_000),
                        expires_at_ms: None,
                        importance: 1.0,
                        metadata: BTreeMap::new(),
                    },
                ],
                idempotency_key: None,
            },
        )
        .await
        .unwrap();

        // Warm eventual recall stays coherently on cut 1 across both pinned and episodic legs.
        let cached = mem
            .recall_memories(&principal, recall_req.clone())
            .await
            .unwrap();
        assert_eq!(
            cached
                .stable_prefix_memories
                .iter()
                .map(|h| h.record.id.as_str())
                .collect::<Vec<_>>(),
            vec!["pin-v1"]
        );
        assert_eq!(
            cached
                .dynamic_suffix_memories
                .iter()
                .map(|h| h.record.id.as_str())
                .collect::<Vec<_>>(),
            vec!["epi-v1"]
        );

        // After invalidating the tenant cache, both pinned and episodic advance to cut 2 together.
        engine.evict_tenant_cache(principal.tenant());
        let cut2 = mem.recall_memories(&principal, recall_req).await.unwrap();
        assert_eq!(
            cut2.stable_prefix_memories
                .iter()
                .map(|h| h.record.id.as_str())
                .collect::<Vec<_>>(),
            vec!["pin-v1", "pin-v2"]
        );
        assert_eq!(
            cut2.dynamic_suffix_memories
                .iter()
                .map(|h| h.record.id.as_str())
                .collect::<Vec<_>>(),
            vec!["epi-v1", "epi-v2"]
        );
    }
}
