//! Typed Native Namespace / Search API boundary built over shared [`Api`] plumbing.
//!
//! Kept independent of AWS S3 Vectors HTTP/JSON wire shapes, ARN prefixes, and field names.
use super::{
    Api, Failure, catalog_error_to_engine_error as catalog_error, validate_idempotency_token,
    write_request_identity,
};
use crate::{
    Error, Result,
    catalog::{
        BucketScopeFilter, Catalog, CatalogError, IndexRecord, ListRequest,
        MAX_NON_FILTERABLE_METADATA_KEYS, ShardRouting, validate_bucket_name, validate_index_name,
    },
    engine::{Engine, Principal, ReadConsistency, VectorReadStage, validate_read_consistency},
    metering::{
        CONSISTENCY_EVENTUAL, CONSISTENCY_STRONG, SURFACE_NATIVE, UsageEvent,
        deterministic_event_id,
    },
    model::{Document, IndexSchema, MAX_MUTATIONS, Metric, Mutation, Snapshot},
    query::{self, Filter},
    text::{FusionStrategy, validate_text_fields},
};
use futures::FutureExt;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    sync::Arc,
};
use uuid::Uuid;

pub const DEFAULT_INDEX_NAME: &str = "default";
pub const MAX_QUERY_BATCH: usize = 16;
pub const MAX_FACET_FIELDS: usize = 8;
pub const MAX_FACET_BUCKETS_PER_FIELD: usize = 32;
pub const DEFAULT_LIST_NAMESPACES_LIMIT: usize = 50;
pub const MAX_LIST_NAMESPACES_LIMIT: usize = 100;

/// Operational request and response limits for the Native HTTP and Agent Memory APIs.
///
/// AWS S3 Vectors compatibility limits stay fixed in code per the S3 Vectors specification.
/// Published benchmarks correspond to shipped default profiles; self-hosted operators may
/// adjust these bounds without throughput or latency guarantees.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeApiLimits {
    pub max_query_batch: usize,
    pub default_list_namespaces_limit: usize,
    pub max_list_namespaces_limit: usize,
    pub max_facet_fields: usize,
    pub max_facet_buckets_per_field: usize,
    pub max_memory_upsert: usize,
    pub max_memory_text_bytes: usize,
    pub max_pinned_limit: usize,
    pub default_pinned_limit: usize,
    pub default_episodic_top_k: usize,
    pub default_eventual_max_staleness_ms: u64,
}

impl Default for NativeApiLimits {
    fn default() -> Self {
        Self {
            max_query_batch: MAX_QUERY_BATCH,
            default_list_namespaces_limit: DEFAULT_LIST_NAMESPACES_LIMIT,
            max_list_namespaces_limit: MAX_LIST_NAMESPACES_LIMIT,
            max_facet_fields: MAX_FACET_FIELDS,
            max_facet_buckets_per_field: MAX_FACET_BUCKETS_PER_FIELD,
            max_memory_upsert: super::memory::MAX_MEMORY_UPSERT,
            max_memory_text_bytes: super::memory::MAX_MEMORY_TEXT_BYTES,
            max_pinned_limit: super::memory::MAX_PINNED_LIMIT,
            default_pinned_limit: super::memory::DEFAULT_PINNED_LIMIT,
            default_episodic_top_k: super::memory::DEFAULT_EPISODIC_TOP_K,
            default_eventual_max_staleness_ms: crate::engine::DEFAULT_EVENTUAL_MAX_STALENESS_MS,
        }
    }
}

impl NativeApiLimits {
    pub fn validate(&self) -> Result<()> {
        if !(1..=64).contains(&self.max_query_batch) {
            return Err(Error::Invalid(
                "native_api.max_query_batch must be 1..=64".into(),
            ));
        }
        if !(1..=500).contains(&self.default_list_namespaces_limit) {
            return Err(Error::Invalid(
                "native_api.default_list_namespaces_limit must be 1..=500".into(),
            ));
        }
        if !(1..=500).contains(&self.max_list_namespaces_limit) {
            return Err(Error::Invalid(
                "native_api.max_list_namespaces_limit must be 1..=500".into(),
            ));
        }
        if self.default_list_namespaces_limit > self.max_list_namespaces_limit {
            return Err(Error::Invalid(
                "native_api.default_list_namespaces_limit must not exceed native_api.max_list_namespaces_limit".into(),
            ));
        }
        if !(1..=32).contains(&self.max_facet_fields) {
            return Err(Error::Invalid(
                "native_api.max_facet_fields must be 1..=32".into(),
            ));
        }
        if !(1..=256).contains(&self.max_facet_buckets_per_field) {
            return Err(Error::Invalid(
                "native_api.max_facet_buckets_per_field must be 1..=256".into(),
            ));
        }
        if !(1..=500).contains(&self.max_memory_upsert) {
            return Err(Error::Invalid(
                "native_api.max_memory_upsert must be 1..=500".into(),
            ));
        }
        if !(1_024..=1_048_576).contains(&self.max_memory_text_bytes) {
            return Err(Error::Invalid(
                "native_api.max_memory_text_bytes must be 1024..=1048576".into(),
            ));
        }
        if !(1..=256).contains(&self.max_pinned_limit) {
            return Err(Error::Invalid(
                "native_api.max_pinned_limit must be 1..=256".into(),
            ));
        }
        if self.default_pinned_limit > self.max_pinned_limit {
            return Err(Error::Invalid(
                "native_api.default_pinned_limit must not exceed native_api.max_pinned_limit"
                    .into(),
            ));
        }
        if !(1..=query::MAX_TOP_K).contains(&self.default_episodic_top_k) {
            return Err(Error::Invalid(
                "native_api.default_episodic_top_k must be 1..=100".into(),
            ));
        }
        if !(crate::engine::MIN_EVENTUAL_MAX_STALENESS_MS
            ..=crate::engine::MAX_EVENTUAL_MAX_STALENESS_MS)
            .contains(&self.default_eventual_max_staleness_ms)
        {
            return Err(Error::Invalid(
                "native_api.default_eventual_max_staleness_ms must be 100..=30000".into(),
            ));
        }
        Ok(())
    }
}

pub fn lexical_search_enabled() -> bool {
    cfg!(feature = "lexical-search")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NamespaceRef {
    pub namespace: String,
    pub index: String,
}

#[derive(Debug, Clone)]
pub struct NativeUpsertRequest {
    pub namespace: NamespaceRef,
    pub documents: Vec<Document>,
    pub idempotency_key: Option<String>,
}

#[derive(Debug, Clone)]
pub struct NativeDeleteRequest {
    pub namespace: NamespaceRef,
    pub keys: Vec<String>,
    pub idempotency_key: Option<String>,
}

#[derive(Debug, Clone)]
pub struct NativeGetRequest {
    pub namespace: NamespaceRef,
    pub keys: Vec<String>,
    pub include_vector: bool,
    pub include_metadata: bool,
    pub include_text: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeQueryMode {
    Vector,
    Lexical,
    Hybrid,
}

#[derive(Debug, Clone)]
pub struct NativeQueryRequest {
    pub namespace: NamespaceRef,
    pub mode: NativeQueryMode,
    pub vector: Option<Vec<f32>>,
    pub text_query: Option<String>,
    pub top_k: usize,
    pub filter: Option<Filter>,
    pub fusion: FusionStrategy,
    pub include_vector: bool,
    pub include_metadata: bool,
    pub include_text: bool,
}

#[derive(Debug, Clone, Default)]
pub struct NativeQueryOptions {
    pub text_fields: Option<BTreeMap<String, f64>>,
    pub consistency: ReadConsistency,
    pub facets: Vec<String>,
    pub explain: bool,
}

#[derive(Debug, Clone)]
pub struct NativeQueryBatchItem {
    pub request: NativeQueryRequest,
    pub text_fields: Option<BTreeMap<String, f64>>,
    pub facets: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FacetBucket {
    pub value: Value,
    pub count: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NativeQueryHit {
    pub key: String,
    pub score: f64,
    pub distance: Option<f64>,
    pub lexical_rank: Option<usize>,
    pub vector_rank: Option<usize>,
    pub vector_score: Option<f64>,
    pub lexical_score: Option<f64>,
    pub vector: Option<Vec<f32>>,
    pub metadata: Option<BTreeMap<String, Value>>,
    pub text: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NativeQueryResponse {
    pub mode: NativeQueryMode,
    pub metric: Metric,
    pub consistency: ReadConsistency,
    pub snapshot_age_ms: u64,
    pub hits: Vec<NativeQueryHit>,
    pub facets: BTreeMap<String, Vec<FacetBucket>>,
    pub explain: Option<Box<s3v_query::snapshot::QueryExplain>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NativeQueryBatchResponse {
    pub consistency: ReadConsistency,
    pub snapshot_age_ms: u64,
    pub results: Vec<NativeQueryResponse>,
}

#[derive(Debug, Clone)]
pub struct NativeSearchRequest {
    pub namespace: NamespaceRef,
    pub vector: Vec<f32>,
    pub top_k: usize,
    pub filter: Option<Filter>,
    pub include_metadata: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NativeSearchHit {
    pub key: String,
    pub distance: f64,
    pub metadata: Option<BTreeMap<String, Value>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NativeSearchResponse {
    pub hits: Vec<NativeSearchHit>,
    pub metric: Metric,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheWarmStatus {
    Accepted,
    AlreadyWarm,
    InFlight,
    Skipped,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheWarmHintResult {
    pub namespace: String,
    pub status: CacheWarmStatus,
    pub shard_count: usize,
    pub shards_scheduled: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FreshnessPublishResult {
    pub namespace: String,
    pub epoch: u64,
    pub shard_count: usize,
    pub active_shards: usize,
    pub clean_shards: usize,
    pub updated_at_ms: u64,
}

#[derive(Default)]
pub(super) struct QueryMeterStats {
    pub(super) scanned_vectors: u64,
    pub(super) lexical_docs_scored: u64,
    pub(super) queried_bytes: u64,
    pub(super) physical_gets: Option<u64>,
    pub(super) storage_bytes_read: Option<u64>,
    pub(super) cache_hits: Option<u64>,
    pub(super) reranked_rows: Option<u64>,
}

fn consistency_label(consistency: ReadConsistency) -> &'static str {
    match consistency {
        ReadConsistency::Strong => CONSISTENCY_STRONG,
        ReadConsistency::Eventual { .. } => CONSISTENCY_EVENTUAL,
    }
}

pub struct NativeApi {
    api: Arc<Api>,
    engine: Arc<Engine>,
    catalog: Arc<dyn Catalog>,
    limits: NativeApiLimits,
}

impl NativeApi {
    pub const DEFAULT_INDEX_NAME: &str = DEFAULT_INDEX_NAME;

    pub fn new(api: Arc<Api>) -> Self {
        let engine = api.engine.clone();
        let catalog = api.catalog.clone();
        Self {
            api,
            engine,
            catalog,
            limits: NativeApiLimits::default(),
        }
    }

    pub fn with_limits(mut self, limits: NativeApiLimits) -> Self {
        self.limits = limits;
        self
    }

    pub fn limits(&self) -> NativeApiLimits {
        self.limits
    }

    pub async fn create_namespace(
        &self,
        principal: &Principal,
        namespace: &NamespaceRef,
        schema: &IndexSchema,
    ) -> Result<IndexRecord> {
        self.create_namespace_with_metadata_config(principal, namespace, schema, Vec::new())
            .await
    }

    pub async fn create_namespace_with_metadata_config(
        &self,
        principal: &Principal,
        namespace: &NamespaceRef,
        schema: &IndexSchema,
        non_filterable_metadata_keys: Vec<String>,
    ) -> Result<IndexRecord> {
        self.create_namespace_with_shards(
            principal,
            namespace,
            schema,
            non_filterable_metadata_keys,
            None,
        )
        .await
    }

    pub async fn create_namespace_with_shards(
        &self,
        principal: &Principal,
        namespace: &NamespaceRef,
        schema: &IndexSchema,
        non_filterable_metadata_keys: Vec<String>,
        shard_count: Option<usize>,
    ) -> Result<IndexRecord> {
        self.create_namespace_with_options(
            principal,
            namespace,
            schema,
            non_filterable_metadata_keys,
            shard_count,
            ShardRouting::KeyHash,
        )
        .await
    }

    pub async fn create_namespace_with_options(
        &self,
        principal: &Principal,
        namespace: &NamespaceRef,
        schema: &IndexSchema,
        non_filterable_metadata_keys: Vec<String>,
        shard_count: Option<usize>,
        shard_routing: ShardRouting,
    ) -> Result<IndexRecord> {
        self.create_namespace_inner(
            principal,
            namespace,
            schema,
            non_filterable_metadata_keys,
            shard_count,
            None,
            shard_routing,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn create_namespace_with_virtual_partitions(
        &self,
        principal: &Principal,
        namespace: &NamespaceRef,
        schema: &IndexSchema,
        non_filterable_metadata_keys: Vec<String>,
        shard_count: usize,
        virtual_partitions: usize,
        shard_routing: ShardRouting,
    ) -> Result<IndexRecord> {
        self.create_namespace_inner(
            principal,
            namespace,
            schema,
            non_filterable_metadata_keys,
            Some(shard_count),
            Some(virtual_partitions),
            shard_routing,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn create_namespace_inner(
        &self,
        principal: &Principal,
        namespace: &NamespaceRef,
        schema: &IndexSchema,
        non_filterable_metadata_keys: Vec<String>,
        shard_count: Option<usize>,
        virtual_partitions: Option<usize>,
        shard_routing: ShardRouting,
    ) -> Result<IndexRecord> {
        let _permit = self
            .api
            .operations
            .try_acquire()
            .map_err(|_| Error::Capacity("request concurrency exceeded".into()))?;
        validate_namespace(namespace)?;
        query::validate_schema(schema)?;
        validate_non_filterable_keys(&non_filterable_metadata_keys)?;
        let effective_shards = match shard_count {
            Some(count) => {
                s3v_format::sharding::validate_logical_shard_count(count).map_err(Error::Invalid)?
            }
            None => self.api.default_index_shards,
        };
        match self
            .catalog
            .create_bucket(principal.tenant(), &namespace.namespace)
            .await
        {
            Ok(_) | Err(CatalogError::Conflict) => {}
            Err(error) => return Err(catalog_error(error)),
        }
        if let Some(vp_count) = virtual_partitions {
            self.catalog
                .create_sharded_index_with_virtual_partitions(
                    principal.tenant(),
                    &namespace.namespace,
                    &namespace.index,
                    schema,
                    non_filterable_metadata_keys,
                    effective_shards,
                    vp_count,
                    shard_routing,
                )
                .await
                .map_err(catalog_error)
        } else if effective_shards > 1 || shard_routing != ShardRouting::KeyHash {
            self.catalog
                .create_sharded_index_with_routing(
                    principal.tenant(),
                    &namespace.namespace,
                    &namespace.index,
                    schema,
                    non_filterable_metadata_keys,
                    effective_shards,
                    shard_routing,
                )
                .await
                .map_err(catalog_error)
        } else {
            self.catalog
                .create_index_with_metadata_config(
                    principal.tenant(),
                    &namespace.namespace,
                    &namespace.index,
                    schema,
                    non_filterable_metadata_keys,
                )
                .await
                .map_err(catalog_error)
        }
    }

    pub async fn get_namespace(
        &self,
        principal: &Principal,
        namespace: &NamespaceRef,
    ) -> Result<IndexRecord> {
        let _permit = self
            .api
            .operations
            .try_acquire()
            .map_err(|_| Error::Capacity("request concurrency exceeded".into()))?;
        validate_namespace(namespace)?;
        self.catalog
            .get_index(principal.tenant(), &namespace.namespace, &namespace.index)
            .await
            .map_err(catalog_error)
    }

    /// Authoritatively samples every shard's current committed cut and publishes
    /// (or reconciles) a versioned [`FreshnessHead`] and `ChangedShardBitmap` for
    /// `namespace`. Shards with uncompacted WAL entries are marked active so
    /// readers always fall back to authoritative snapshot selection for them.
    pub async fn publish_freshness_authority(
        &self,
        principal: &Principal,
        namespace: &NamespaceRef,
    ) -> Result<FreshnessPublishResult> {
        use futures::{StreamExt, TryStreamExt};
        if !self.api.freshness_authority_enabled() {
            return Err(Error::Invalid(
                "freshness authority is disabled on this server".into(),
            ));
        }
        let _op_permit = self
            .api
            .operations
            .try_acquire()
            .map_err(|_| Error::Capacity("request concurrency exceeded".into()))?;
        validate_namespace(namespace)?;
        let initial_record = self
            .catalog
            .get_index(principal.tenant(), &namespace.namespace, &namespace.index)
            .await
            .map_err(catalog_error)?;
        // Hold both API and engine admission permits across the entire durable authority
        // mutation, writer-fencing, snapshot-sampling, and replacement phase.
        let _engine_permit = self.engine.admit_operation()?;

        // Lock order: rebalance_fences (read) -> freshness_write_fences (write).
        let rebalance_fence = self.api.rebalance_fence(
            &initial_record.id.tenant,
            &initial_record.bucket,
            &initial_record.name,
        );
        let _rebalance_guard = rebalance_fence.read_owned().await;
        let record = self
            .api
            .resolve_fenced_record(&rebalance_fence, &initial_record)
            .await?;
        let freshness_fence =
            self.api
                .freshness_write_fence(&record.id.tenant, &record.bucket, &record.name)?;
        let _pub_write_guard = freshness_fence.write_owned().await;

        if !record.is_sharded() {
            return Err(Error::Invalid(
                "freshness authority requires a sharded index".into(),
            ));
        }
        let shards = record.effective_shards();
        if shards.is_empty() {
            return Err(Error::Invalid("index has no shards".into()));
        }
        let binding = super::Api::freshness_binding_for_record(&record);
        let incarnation = super::Api::freshness_incarnation_for_record(&record);
        let blobs = self.engine.blob_store();
        let (mut base_head, mut base_etag) =
            match crate::checkpoint::snapshot_freshness::load_freshness_head(
                blobs,
                &binding.tenant,
                &binding.logical_index,
            )
            .await?
            {
                Some((existing, version))
                    if existing.binding == binding && existing.index_incarnation == incarnation =>
                {
                    let etag = version.filter(|tag| !tag.is_empty()).ok_or_else(|| {
                        Error::Corrupt("freshness head missing ETag for CAS publish".into())
                    })?;
                    (existing, etag)
                }
                Some((existing, version)) if existing.index_incarnation != incarnation => {
                    let old_etag = version.filter(|tag| !tag.is_empty()).ok_or_else(|| {
                        Error::Corrupt("freshness head missing ETag for incarnation reset".into())
                    })?;
                    crate::checkpoint::snapshot_freshness::reset_freshness_authority_for_new_incarnation(
                        blobs,
                        existing.epoch,
                        &old_etag,
                        &binding,
                        &incarnation,
                        self.api.now_ms(),
                    )
                    .await?;
                    let (reloaded, reloaded_ver) =
                        crate::checkpoint::snapshot_freshness::load_freshness_head(
                            blobs,
                            &binding.tenant,
                            &binding.logical_index,
                        )
                        .await?
                        .ok_or(Error::GenerationConflict)?;
                    if reloaded.binding != binding || reloaded.index_incarnation != incarnation {
                        return Err(Error::GenerationConflict);
                    }
                    let etag = reloaded_ver.filter(|tag| !tag.is_empty()).ok_or_else(|| {
                        Error::Corrupt("freshness head missing ETag for CAS publish".into())
                    })?;
                    (reloaded, etag)
                }
                Some((existing, _)) => {
                    match (
                        existing.binding.partition_map_version,
                        binding.partition_map_version,
                    ) {
                        (Some(old_ver), Some(new_ver)) if old_ver < new_ver => {}
                        _ => return Err(Error::Fenced),
                    }
                    crate::checkpoint::snapshot_freshness::transition_freshness_authority_for_topology(
                        blobs,
                        &existing.binding,
                        &binding,
                        &incarnation,
                        self.api.now_ms(),
                    )
                    .await?;
                    let (reloaded, reloaded_ver) =
                        crate::checkpoint::snapshot_freshness::load_freshness_head(
                            blobs,
                            &binding.tenant,
                            &binding.logical_index,
                        )
                        .await?
                        .ok_or(Error::GenerationConflict)?;
                    if reloaded.binding != binding || reloaded.index_incarnation != incarnation {
                        return Err(Error::GenerationConflict);
                    }
                    let etag = reloaded_ver.filter(|tag| !tag.is_empty()).ok_or_else(|| {
                        Error::Corrupt("freshness head missing ETag for CAS publish".into())
                    })?;
                    (reloaded, etag)
                }
                None => {
                    let all_active = vec![(0u64, 0u64, true); shards.len()];
                    let barrier_ms = self.api.now_ms();
                    crate::checkpoint::snapshot_freshness::publish_initial_freshness_authority(
                        blobs,
                        &binding,
                        &incarnation,
                        &all_active,
                        barrier_ms,
                    )
                    .await?;
                    let (existing, version) =
                        crate::checkpoint::snapshot_freshness::load_freshness_head(
                            blobs,
                            &binding.tenant,
                            &binding.logical_index,
                        )
                        .await?
                        .ok_or(Error::GenerationConflict)?;
                    if existing.binding != binding || existing.index_incarnation != incarnation {
                        return Err(Error::GenerationConflict);
                    }
                    let etag = version.filter(|tag| !tag.is_empty()).ok_or_else(|| {
                        Error::Corrupt("freshness head missing ETag for CAS publish".into())
                    })?;
                    (existing, etag)
                }
            };

        let base_bitmap = crate::checkpoint::snapshot_freshness::load_freshness_bitmap(
            blobs,
            &binding,
            base_head.epoch,
            &base_head.bitmap_ref,
        )
        .await?;

        // Fence any stale cross-process writer holding an older writer token on active shards
        // before strong-sampling their committed state using the already-held engine permit.
        let fanout = self.engine.max_operations().clamp(1, 32);
        let active_targets: Vec<crate::model::IndexId> = base_bitmap
            .active_writer_mask()
            .iter_ones()
            .filter_map(|idx| shards.get(idx).cloned())
            .collect();
        if !active_targets.is_empty() {
            let (fenced_head, fenced_etag) =
                crate::checkpoint::snapshot_freshness::cas_begin_freshness_publish_fence(
                    blobs,
                    &binding,
                    &incarnation,
                    base_head.epoch,
                    &base_etag,
                    &base_bitmap,
                    self.api.now_ms(),
                )
                .await?;
            base_head = fenced_head;
            base_etag = fenced_etag;
            let writer_owner = self.api.config.writer_owner.clone();
            let min_fence_epoch =
                (record.write_fence_epoch > 0).then_some(record.write_fence_epoch);
            let api = Arc::clone(&self.api);
            futures::stream::iter(active_targets.into_iter().map(|shard_id| {
                let engine = Arc::clone(&self.engine);
                let api = Arc::clone(&api);
                let principal = principal.clone();
                let writer_owner = writer_owner.clone();
                async move {
                    let predecessor = api
                        .writer_predecessor(&shard_id)
                        .map_err(|_| Error::Dependency("writer routing unavailable".into()))?;
                    let _ = engine
                        .resolve_publication_writer_with_fence_admitted(
                            &principal,
                            &shard_id,
                            &writer_owner,
                            predecessor.as_ref(),
                            min_fence_epoch,
                        )
                        .await?;
                    Ok::<_, Error>(())
                }
            }))
            .buffer_unordered(fanout)
            .try_collect::<Vec<_>>()
            .await?;
        }

        let targets: Vec<(usize, crate::model::IndexId)> =
            shards.iter().cloned().enumerate().collect();
        let cuts_by_idx: Vec<(usize, u64, u64, bool)> =
            futures::stream::iter(targets.into_iter().map(|(idx, shard_id)| {
                let engine = Arc::clone(&self.engine);
                let principal = principal.clone();
                async move {
                    let (snapshot, _) = engine
                        .select_query_snapshot_admitted(
                            &principal,
                            &shard_id,
                            ReadConsistency::Strong,
                        )
                        .await?;
                    let (generation, cursor, is_active) = match snapshot.manifest.as_ref() {
                        Some(manifest) => {
                            let watermark = manifest.indexed_through;
                            let has_newer_wal = snapshot.cursor > watermark
                                || snapshot
                                    .wal
                                    .iter()
                                    .any(|entry| entry.token.last_sequence > watermark);
                            (manifest.generation, snapshot.cursor, has_newer_wal)
                        }
                        None => (0, snapshot.cursor, true),
                    };
                    Ok::<_, Error>((idx, generation, cursor, is_active))
                }
            }))
            .buffer_unordered(fanout)
            .try_collect()
            .await?;

        let mut shard_cuts = vec![(0u64, 0u64, true); shards.len()];
        let mut active_shards = 0usize;
        let mut clean_shards = 0usize;
        for (idx, generation, cursor, is_active) in cuts_by_idx {
            shard_cuts[idx] = (generation, cursor, is_active);
            if is_active {
                active_shards += 1;
            } else {
                clean_shards += 1;
            }
        }
        #[cfg(test)]
        super::sharded::maybe_pause_before_freshness_publish_cas_for_test().await;
        let now_ms = self.api.now_ms();
        let head = crate::checkpoint::snapshot_freshness::cas_replace_freshness_authority(
            blobs,
            &binding,
            &incarnation,
            base_head.epoch,
            &base_etag,
            &shard_cuts,
            now_ms,
        )
        .await?;
        self.api
            .index_freshness_cache
            .invalidate_index(&record.id.tenant, &record.id.index);
        self.api
            .clear_freshness_absent(&record.id.tenant, &record.id.index);
        let _ = crate::checkpoint::snapshot_freshness::gc_unreferenced_freshness_bitmaps(
            blobs,
            &binding.tenant,
            &binding.logical_index,
            now_ms,
            crate::storage::ORPHAN_GRACE_MS,
            64,
        )
        .await;
        Ok(FreshnessPublishResult {
            namespace: namespace.namespace.clone(),
            epoch: head.epoch,
            shard_count: shards.len(),
            active_shards,
            clean_shards,
            updated_at_ms: head.updated_at_ms,
        })
    }

    pub async fn hint_cache_warm(
        &self,
        principal: &Principal,
        namespace: &NamespaceRef,
    ) -> Result<CacheWarmHintResult> {
        let _permit = self
            .api
            .operations
            .try_acquire()
            .map_err(|_| Error::Capacity("request concurrency exceeded".into()))?;
        validate_namespace(namespace)?;
        self.api
            .hint_cache_warm_lookup_and_trigger_catalog(
                principal.tenant(),
                &namespace.namespace,
                &namespace.index,
            )
            .await
            .map_err(catalog_error)
    }

    pub async fn list_namespaces(
        &self,
        principal: &Principal,
        prefix: Option<&str>,
        max_results: usize,
        next_token: Option<&str>,
    ) -> Result<(Vec<IndexRecord>, Option<String>)> {
        self.list_namespaces_scoped(
            principal,
            prefix,
            max_results,
            next_token,
            BucketScopeFilter::default(),
        )
        .await
    }

    pub async fn list_namespaces_scoped(
        &self,
        principal: &Principal,
        prefix: Option<&str>,
        max_results: usize,
        next_token: Option<&str>,
        filter: BucketScopeFilter<'_>,
    ) -> Result<(Vec<IndexRecord>, Option<String>)> {
        let _permit = self
            .api
            .operations
            .try_acquire()
            .map_err(|_| Error::Capacity("request concurrency exceeded".into()))?;
        if !(1..=self.limits.max_list_namespaces_limit).contains(&max_results) {
            return Err(Error::Invalid(format!(
                "max_results must be 1..={}",
                self.limits.max_list_namespaces_limit
            )));
        }
        let prefix = prefix.unwrap_or("");
        if prefix.len() > 63 || next_token.is_some_and(|token| token.len() > 4096) {
            return Err(Error::Invalid(
                "prefix or pagination token exceeds limit".into(),
            ));
        }
        let page = self
            .catalog
            .list_buckets_scoped(
                principal.tenant(),
                ListRequest {
                    prefix,
                    max_results,
                    next_token,
                },
                filter,
            )
            .await
            .map_err(catalog_error)?;
        const LIST_NAMESPACES_CONCURRENCY: usize = 8;
        let tenant = principal.tenant();
        let page_len = page.items.len();
        let mut ordered: Vec<Option<crate::catalog::IndexRecord>> = vec![None; page_len];
        {
            use futures::{StreamExt, TryStreamExt};
            let mut fetches = futures::stream::iter(page.items.into_iter().enumerate().map(
                |(idx, bucket)| async move {
                    match self
                        .catalog
                        .get_index(tenant, &bucket.name, DEFAULT_INDEX_NAME)
                        .await
                    {
                        Ok(record) => Ok((idx, Some(record))),
                        Err(CatalogError::NotFound) => Ok((idx, None)),
                        Err(error) => Err(catalog_error(error)),
                    }
                },
            ))
            .buffer_unordered(LIST_NAMESPACES_CONCURRENCY);
            while let Some((idx, record)) = fetches.try_next().await? {
                ordered[idx] = record;
            }
        }
        let items: Vec<crate::catalog::IndexRecord> = ordered.into_iter().flatten().collect();
        Ok((items, page.next_token))
    }

    pub async fn delete_namespace(
        &self,
        principal: &Principal,
        namespace: &NamespaceRef,
    ) -> Result<()> {
        let _permit = self
            .api
            .operations
            .try_acquire()
            .map_err(|_| Error::Capacity("request concurrency exceeded".into()))?;
        validate_namespace(namespace)?;
        let prior_shards = self
            .api
            .lookup_read_index(principal.tenant(), &namespace.namespace, &namespace.index)
            .await
            .ok()
            .map(|record| record.effective_shards().to_vec())
            .unwrap_or_default();
        self.catalog
            .delete_index(principal.tenant(), &namespace.namespace, &namespace.index)
            .await
            .map_err(catalog_error)?;
        self.api.invalidate_cached_index(
            principal.tenant(),
            &namespace.namespace,
            &namespace.index,
        );
        for id in prior_shards {
            self.api
                .invalidate_cached_global_tree(principal.tenant(), &id.index);
            self.engine.evict_index_cache(&id);
        }
        match self
            .catalog
            .delete_bucket(principal.tenant(), &namespace.namespace)
            .await
        {
            Ok(()) | Err(CatalogError::Conflict | CatalogError::NotFound) => Ok(()),
            Err(error) => Err(catalog_error(error)),
        }
    }

    pub async fn upsert(&self, principal: &Principal, request: NativeUpsertRequest) -> Result<()> {
        let _permit = self
            .api
            .operations
            .try_acquire()
            .map_err(|_| Error::Capacity("request concurrency exceeded".into()))?;
        validate_namespace(&request.namespace)?;
        if request.documents.is_empty() || request.documents.len() > super::MAX_PUT_VECTORS_COUNT {
            return Err(Error::Invalid("upsert requires 1..=500 documents".into()));
        }
        if let Some(token) = &request.idempotency_key {
            validate_idempotency_token(token).map_err(failure_to_error)?;
        }
        let mut unique = BTreeSet::new();
        let mut mutations = Vec::with_capacity(request.documents.len());
        for document in request.documents {
            query::validate_key(&document.key)?;
            if !unique.insert(document.key.clone()) {
                return Err(Error::Invalid(
                    "duplicate vector key in upsert batch".into(),
                ));
            }
            mutations.push(Mutation::Upsert { document });
        }
        let record = self
            .api
            .write_index(
                principal.tenant(),
                &request.namespace.namespace,
                &request.namespace.index,
            )
            .await
            .map_err(failure_to_error)?;
        let server_id = Uuid::new_v4().to_string();
        let (write_id, fresh_server_id) = write_request_identity(
            &record.id,
            "NativeUpsert",
            request.idempotency_key.as_deref(),
            &server_id,
        );
        if record.uses_sharded_routing() {
            let (written_bytes, written_vectors) =
                Box::pin(super::sharded::write_mutations_sharded(
                    &self.api,
                    principal,
                    &record,
                    &write_id,
                    mutations,
                    fresh_server_id,
                    true,
                ))
                .await
                .map_err(super::group_commit::WriteError::into_engine_error)?;
            self.api.record_usage(UsageEvent {
                event_id: deterministic_event_id(
                    &format!("{}:{}:{}", record.id.tenant, record.id.index, write_id),
                    "upsert",
                    0,
                ),
                timestamp_ms: self.api.now_ms(),
                tenant_id: record.id.tenant.clone(),
                index_id: Some(record.id.index.clone()),
                api_surface: SURFACE_NATIVE,
                operation: "upsert",
                status_code: 200,
                written_bytes,
                written_vectors,
                queried_bytes: 0,
                scanned_vectors: 0,
                lexical_docs_scored: 0,
                consistency: CONSISTENCY_STRONG,
                storage_logical_bytes: None,
                physical_gets: None,
                storage_bytes_read: None,
                cache_hits: None,
                reranked_rows: None,
            });
            return Ok(());
        }
        let chunks = super::s3vectors::plan_mutation_chunks(&record.schema, &mutations)?;
        let min_fence_epoch = (record.write_fence_epoch > 0).then_some(record.write_fence_epoch);
        if chunks.len() == 1 {
            let (_, bytes) = chunks[0];
            let written_vectors = mutations.len() as u64;
            self.api
                .write_fenced_engine(
                    principal,
                    &record.id,
                    &write_id,
                    mutations,
                    Some(bytes),
                    fresh_server_id,
                    min_fence_epoch,
                    None,
                )
                .await?;
            self.api.record_usage(UsageEvent {
                event_id: deterministic_event_id(
                    &format!("{}:{}:{}", record.id.tenant, record.id.index, write_id),
                    "upsert",
                    0,
                ),
                timestamp_ms: self.api.now_ms(),
                tenant_id: record.id.tenant.clone(),
                index_id: Some(record.id.index.clone()),
                api_surface: SURFACE_NATIVE,
                operation: "upsert",
                status_code: 200,
                written_bytes: bytes as u64,
                written_vectors,
                queried_bytes: 0,
                scanned_vectors: 0,
                lexical_docs_scored: 0,
                consistency: CONSISTENCY_STRONG,
                storage_logical_bytes: None,
                physical_gets: None,
                storage_bytes_read: None,
                cache_hits: None,
                reranked_rows: None,
            });
            return Ok(());
        }
        for (chunk_idx, (range, bytes)) in chunks.into_iter().enumerate() {
            let chunk_write_id = super::s3vectors::chunk_request_id(&write_id, chunk_idx);
            let written_vectors = range.len() as u64;
            self.api
                .write_fenced_engine(
                    principal,
                    &record.id,
                    &chunk_write_id,
                    mutations[range].to_vec(),
                    Some(bytes),
                    fresh_server_id,
                    min_fence_epoch,
                    None,
                )
                .await?;
            self.api.record_usage(UsageEvent {
                event_id: deterministic_event_id(
                    &format!(
                        "{}:{}:{}",
                        record.id.tenant, record.id.index, chunk_write_id
                    ),
                    "upsert",
                    chunk_idx,
                ),
                timestamp_ms: self.api.now_ms(),
                tenant_id: record.id.tenant.clone(),
                index_id: Some(record.id.index.clone()),
                api_surface: SURFACE_NATIVE,
                operation: "upsert",
                status_code: 200,
                written_bytes: bytes as u64,
                written_vectors,
                queried_bytes: 0,
                scanned_vectors: 0,
                lexical_docs_scored: 0,
                consistency: CONSISTENCY_STRONG,
                storage_logical_bytes: None,
                physical_gets: None,
                storage_bytes_read: None,
                cache_hits: None,
                reranked_rows: None,
            });
        }
        Ok(())
    }

    pub async fn delete(&self, principal: &Principal, request: NativeDeleteRequest) -> Result<()> {
        let _permit = self
            .api
            .operations
            .try_acquire()
            .map_err(|_| Error::Capacity("request concurrency exceeded".into()))?;
        validate_namespace(&request.namespace)?;
        validate_unique_keys(&request.keys, super::MAX_DELETE_VECTORS_COUNT)?;
        if let Some(token) = &request.idempotency_key {
            validate_idempotency_token(token).map_err(failure_to_error)?;
        }
        let record = self
            .api
            .write_index(
                principal.tenant(),
                &request.namespace.namespace,
                &request.namespace.index,
            )
            .await
            .map_err(failure_to_error)?;
        let server_id = Uuid::new_v4().to_string();
        let (write_id, fresh_server_id) = write_request_identity(
            &record.id,
            "NativeDelete",
            request.idempotency_key.as_deref(),
            &server_id,
        );
        if record.uses_sharded_routing() {
            let delete_mutations = request
                .keys
                .into_iter()
                .map(|key| Mutation::Delete { key })
                .collect();
            let (_, written_vectors) = Box::pin(super::sharded::write_mutations_sharded(
                &self.api,
                principal,
                &record,
                &write_id,
                delete_mutations,
                fresh_server_id,
                false,
            ))
            .await
            .map_err(super::group_commit::WriteError::into_engine_error)?;
            self.api.record_usage(UsageEvent {
                event_id: deterministic_event_id(
                    &format!("{}:{}:{}", record.id.tenant, record.id.index, write_id),
                    "delete",
                    0,
                ),
                timestamp_ms: self.api.now_ms(),
                tenant_id: record.id.tenant.clone(),
                index_id: Some(record.id.index.clone()),
                api_surface: SURFACE_NATIVE,
                operation: "delete",
                status_code: 200,
                written_bytes: 0,
                written_vectors,
                queried_bytes: 0,
                scanned_vectors: 0,
                lexical_docs_scored: 0,
                consistency: CONSISTENCY_STRONG,
                storage_logical_bytes: None,
                physical_gets: None,
                storage_bytes_read: None,
                cache_hits: None,
                reranked_rows: None,
            });
            return Ok(());
        }
        let min_fence_epoch = (record.write_fence_epoch > 0).then_some(record.write_fence_epoch);
        if request.keys.len() <= MAX_MUTATIONS {
            let written_vectors = request.keys.len() as u64;
            self.api
                .write_fenced_engine(
                    principal,
                    &record.id,
                    &write_id,
                    request
                        .keys
                        .into_iter()
                        .map(|key| Mutation::Delete { key })
                        .collect(),
                    None,
                    fresh_server_id,
                    min_fence_epoch,
                    None,
                )
                .await?;
            self.api.record_usage(UsageEvent {
                event_id: deterministic_event_id(
                    &format!("{}:{}:{}", record.id.tenant, record.id.index, write_id),
                    "delete",
                    0,
                ),
                timestamp_ms: self.api.now_ms(),
                tenant_id: record.id.tenant.clone(),
                index_id: Some(record.id.index.clone()),
                api_surface: SURFACE_NATIVE,
                operation: "delete",
                status_code: 200,
                written_bytes: 0,
                written_vectors,
                queried_bytes: 0,
                scanned_vectors: 0,
                lexical_docs_scored: 0,
                consistency: CONSISTENCY_STRONG,
                storage_logical_bytes: None,
                physical_gets: None,
                storage_bytes_read: None,
                cache_hits: None,
                reranked_rows: None,
            });
            return Ok(());
        }
        for (chunk_idx, chunk) in request.keys.chunks(MAX_MUTATIONS).enumerate() {
            let chunk_write_id = super::s3vectors::chunk_request_id(&write_id, chunk_idx);
            let written_vectors = chunk.len() as u64;
            self.api
                .write_fenced_engine(
                    principal,
                    &record.id,
                    &chunk_write_id,
                    chunk
                        .iter()
                        .cloned()
                        .map(|key| Mutation::Delete { key })
                        .collect(),
                    None,
                    fresh_server_id,
                    min_fence_epoch,
                    None,
                )
                .await?;
            self.api.record_usage(UsageEvent {
                event_id: deterministic_event_id(
                    &format!(
                        "{}:{}:{}",
                        record.id.tenant, record.id.index, chunk_write_id
                    ),
                    "delete",
                    chunk_idx,
                ),
                timestamp_ms: self.api.now_ms(),
                tenant_id: record.id.tenant.clone(),
                index_id: Some(record.id.index.clone()),
                api_surface: SURFACE_NATIVE,
                operation: "delete",
                status_code: 200,
                written_bytes: 0,
                written_vectors,
                queried_bytes: 0,
                scanned_vectors: 0,
                lexical_docs_scored: 0,
                consistency: CONSISTENCY_STRONG,
                storage_logical_bytes: None,
                physical_gets: None,
                storage_bytes_read: None,
                cache_hits: None,
                reranked_rows: None,
            });
        }
        Ok(())
    }

    pub async fn get(
        &self,
        principal: &Principal,
        request: NativeGetRequest,
    ) -> Result<Vec<Document>> {
        let _permit = self
            .api
            .operations
            .try_acquire()
            .map_err(|_| Error::Capacity("request concurrency exceeded".into()))?;
        validate_namespace(&request.namespace)?;
        validate_unique_keys(&request.keys, 100)?;
        let (mut record, from_cache) = self
            .lookup_read_index(principal.tenant(), &request.namespace)
            .await?;
        let mut stage = VectorReadStage::default();
        let records = if from_cache {
            match tokio::try_join!(
                self.get_records_for_record(principal, &record, &request.keys, &mut stage),
                self.verify_index_unchanged(principal.tenant(), &record),
            ) {
                Ok((records, ())) => records,
                Err(error @ (Error::NotFound | Error::Corrupt(_))) => {
                    let (fresh, changed) = self
                        .refresh_read_index(principal.tenant(), &request.namespace, &record)
                        .await?;
                    if matches!(error, Error::Corrupt(_)) && !changed {
                        return Err(error);
                    }
                    record = fresh;
                    self.get_records_for_record(principal, &record, &request.keys, &mut stage)
                        .await?
                }
                Err(error) => return Err(error),
            }
        } else {
            self.get_records_for_record(principal, &record, &request.keys, &mut stage)
                .await?
        };
        let queried_bytes: u64 = request
            .keys
            .iter()
            .filter_map(|key| records.get(key))
            .map(|entry| crate::quota::document_bytes(&entry.document).unwrap_or(0))
            .sum();
        let request_id = Uuid::new_v4().to_string();
        self.api.record_usage(UsageEvent {
            event_id: deterministic_event_id(
                &format!("{}:{}:{}", record.id.tenant, record.id.index, request_id),
                "get",
                0,
            ),
            timestamp_ms: self.api.now_ms(),
            tenant_id: record.id.tenant.clone(),
            index_id: Some(record.id.index.clone()),
            api_surface: SURFACE_NATIVE,
            operation: "get",
            status_code: 200,
            written_bytes: 0,
            written_vectors: 0,
            queried_bytes,
            scanned_vectors: request.keys.len() as u64,
            lexical_docs_scored: 0,
            consistency: CONSISTENCY_STRONG,
            storage_logical_bytes: None,
            physical_gets: None,
            storage_bytes_read: None,
            cache_hits: None,
            reranked_rows: None,
        });
        Ok(request
            .keys
            .iter()
            .filter_map(|key| records.get(key))
            .map(|entry| Document {
                key: entry.document.key.clone(),
                vector: if request.include_vector {
                    entry.document.vector.clone()
                } else {
                    Vec::new()
                },
                metadata: if request.include_metadata {
                    entry.document.metadata.clone()
                } else {
                    BTreeMap::new()
                },
                text: if request.include_text {
                    entry.document.text.clone()
                } else {
                    None
                },
            })
            .collect())
    }

    pub async fn search(
        &self,
        principal: &Principal,
        request: NativeSearchRequest,
    ) -> Result<NativeSearchResponse> {
        let _permit = self
            .api
            .operations
            .try_acquire()
            .map_err(|_| Error::Capacity("request concurrency exceeded".into()))?;
        validate_namespace(&request.namespace)?;
        if !(1..=query::MAX_TOP_K).contains(&request.top_k) {
            return Err(Error::Invalid("top_k must be 1..=100".into()));
        }
        if let Some(filter) = &request.filter {
            query::validate_filter(filter)?;
        }
        let (mut record, from_cache) = self
            .lookup_read_index(principal.tenant(), &request.namespace)
            .await?;
        validate_query_against_record(
            &record,
            Some(&request.vector),
            request.filter.as_ref(),
            &[],
        )?;
        let mut stage = VectorReadStage::default();
        let (result_hits, records) = if from_cache {
            match tokio::try_join!(
                self.search_for_record(principal, &record, &request, &mut stage),
                self.verify_index_unchanged(principal.tenant(), &record),
            ) {
                Ok((res, ())) => res,
                Err(error @ (Error::NotFound | Error::Corrupt(_))) => {
                    let (fresh, changed) = self
                        .refresh_read_index(principal.tenant(), &request.namespace, &record)
                        .await?;
                    if matches!(error, Error::Corrupt(_)) && !changed {
                        return Err(error);
                    }
                    record = fresh;
                    validate_query_against_record(
                        &record,
                        Some(&request.vector),
                        request.filter.as_ref(),
                        &[],
                    )?;
                    self.search_for_record(principal, &record, &request, &mut stage)
                        .await?
                }
                Err(error) => return Err(error),
            }
        } else {
            self.search_for_record(principal, &record, &request, &mut stage)
                .await?
        };
        let mut hits = Vec::with_capacity(result_hits.len());
        for hit in result_hits {
            if !hit.distance.is_finite() {
                return Err(Error::Invalid("computed distance is non-finite".into()));
            }
            let metadata = if request.include_metadata {
                let doc = records
                    .get(&hit.key)
                    .ok_or_else(|| Error::Corrupt("query member missing".into()))?;
                Some(doc.document.metadata.clone())
            } else {
                None
            };
            hits.push(NativeSearchHit {
                key: hit.key,
                distance: hit.distance,
                metadata,
            });
        }
        Ok(NativeSearchResponse {
            hits,
            metric: record.schema.metric,
        })
    }

    pub async fn query(
        &self,
        principal: &Principal,
        request: NativeQueryRequest,
    ) -> Result<NativeQueryResponse> {
        self.query_with_options(principal, request, NativeQueryOptions::default())
            .await
    }

    pub async fn query_with_options(
        &self,
        principal: &Principal,
        request: NativeQueryRequest,
        options: NativeQueryOptions,
    ) -> Result<NativeQueryResponse> {
        let _permit = self
            .api
            .operations
            .try_acquire()
            .map_err(|_| Error::Capacity("request concurrency exceeded".into()))?;
        validate_single_query(
            &request,
            options.text_fields.as_ref(),
            &options.facets,
            self.limits.max_facet_fields,
        )?;
        validate_read_consistency(options.consistency)?;
        let (mut record, from_cache) = self
            .lookup_read_index(principal.tenant(), &request.namespace)
            .await?;
        validate_query_against_record(
            &record,
            request.vector.as_deref(),
            request.filter.as_ref(),
            &options.facets,
        )?;
        let consistency = options.consistency;
        let request_hedge_budget =
            super::sharded::new_request_hedge_budget(&self.engine, consistency);
        let mut verify_catalog = from_cache;
        let (response, meter_stats) = loop {
            let attempt_result = if options.explain {
                self.execute_query_with_options_explain(
                    principal,
                    &record,
                    request.clone(),
                    options.clone(),
                    verify_catalog,
                    &request_hedge_budget,
                )
                .await
            } else {
                self.execute_query_with_options_attempt(
                    principal,
                    &record,
                    request.clone(),
                    options.clone(),
                    verify_catalog,
                    &request_hedge_budget,
                )
                .await
            };
            match attempt_result {
                Ok(outcome) => break outcome,
                Err(error @ (Error::NotFound | Error::Corrupt(_))) if verify_catalog => {
                    verify_catalog = false;
                    let (fresh, changed) = self
                        .refresh_read_index(principal.tenant(), &request.namespace, &record)
                        .await?;
                    if matches!(error, Error::Corrupt(_)) && !changed {
                        return Err(error);
                    }
                    record = fresh;
                    validate_query_against_record(
                        &record,
                        request.vector.as_deref(),
                        request.filter.as_ref(),
                        &options.facets,
                    )?;
                }
                Err(error) => return Err(error),
            }
        };
        let request_id = Uuid::new_v4().to_string();
        self.api.record_usage(UsageEvent {
            event_id: deterministic_event_id(
                &format!("{}:{}:{}", record.id.tenant, record.id.index, request_id),
                "query",
                0,
            ),
            timestamp_ms: self.api.now_ms(),
            tenant_id: record.id.tenant.clone(),
            index_id: Some(record.id.index.clone()),
            api_surface: SURFACE_NATIVE,
            operation: "query",
            status_code: 200,
            written_bytes: 0,
            written_vectors: 0,
            queried_bytes: meter_stats.queried_bytes,
            scanned_vectors: meter_stats.scanned_vectors,
            lexical_docs_scored: meter_stats.lexical_docs_scored,
            consistency: consistency_label(consistency),
            storage_logical_bytes: None,
            physical_gets: meter_stats.physical_gets,
            storage_bytes_read: meter_stats.storage_bytes_read,
            cache_hits: meter_stats.cache_hits,
            reranked_rows: meter_stats.reranked_rows,
        });
        Ok(response)
    }

    pub async fn query_batch(
        &self,
        principal: &Principal,
        namespace: &NamespaceRef,
        items: Vec<NativeQueryBatchItem>,
        consistency: ReadConsistency,
    ) -> Result<NativeQueryBatchResponse> {
        let _permit = self
            .api
            .operations
            .try_acquire()
            .map_err(|_| Error::Capacity("request concurrency exceeded".into()))?;
        validate_namespace(namespace)?;
        validate_read_consistency(consistency)?;
        if !(1..=self.limits.max_query_batch).contains(&items.len()) {
            return Err(Error::Invalid(format!(
                "query batch requires between 1 and {} queries",
                self.limits.max_query_batch
            )));
        }
        for item in &items {
            if &item.request.namespace != namespace {
                return Err(Error::Invalid("batch item namespace mismatch".into()));
            }
            validate_single_query(
                &item.request,
                item.text_fields.as_ref(),
                &item.facets,
                self.limits.max_facet_fields,
            )?;
        }
        let (mut record, from_cache) = self
            .lookup_read_index(principal.tenant(), namespace)
            .await?;
        for item in &items {
            validate_query_against_record(
                &record,
                item.request.vector.as_deref(),
                item.request.filter.as_ref(),
                &item.facets,
            )?;
        }
        let request_hedge_budget =
            super::sharded::new_request_hedge_budget(&self.engine, consistency);
        let (outcomes, snapshot_age_ms) = if from_cache {
            match self
                .execute_query_batch_attempt(
                    principal,
                    &record,
                    items.clone(),
                    consistency,
                    true,
                    &request_hedge_budget,
                )
                .await
            {
                Ok(outcome) => outcome,
                Err(error @ (Error::NotFound | Error::Corrupt(_))) => {
                    let (fresh, changed) = self
                        .refresh_read_index(principal.tenant(), namespace, &record)
                        .await?;
                    if matches!(error, Error::Corrupt(_)) && !changed {
                        return Err(error);
                    }
                    record = fresh;
                    for item in &items {
                        validate_query_against_record(
                            &record,
                            item.request.vector.as_deref(),
                            item.request.filter.as_ref(),
                            &item.facets,
                        )?;
                    }
                    self.execute_query_batch_attempt(
                        principal,
                        &record,
                        items,
                        consistency,
                        false,
                        &request_hedge_budget,
                    )
                    .await?
                }
                Err(error) => return Err(error),
            }
        } else {
            self.execute_query_batch_attempt(
                principal,
                &record,
                items,
                consistency,
                false,
                &request_hedge_budget,
            )
            .await?
        };
        let batch_request_id = Uuid::new_v4().to_string();
        let timestamp_ms = self.api.now_ms();
        let mut results = Vec::with_capacity(outcomes.len());
        for (item_idx, (response, stats)) in outcomes.into_iter().enumerate() {
            self.api.record_usage(UsageEvent {
                event_id: deterministic_event_id(
                    &format!(
                        "{}:{}:{}",
                        record.id.tenant, record.id.index, batch_request_id
                    ),
                    "query_batch",
                    item_idx,
                ),
                timestamp_ms,
                tenant_id: record.id.tenant.clone(),
                index_id: Some(record.id.index.clone()),
                api_surface: SURFACE_NATIVE,
                operation: "query_batch",
                status_code: 200,
                written_bytes: 0,
                written_vectors: 0,
                queried_bytes: stats.queried_bytes,
                scanned_vectors: stats.scanned_vectors,
                lexical_docs_scored: stats.lexical_docs_scored,
                consistency: consistency_label(consistency),
                storage_logical_bytes: None,
                physical_gets: None,
                storage_bytes_read: None,
                cache_hits: None,
                reranked_rows: None,
            });
            results.push(response);
        }
        Ok(NativeQueryBatchResponse {
            consistency,
            snapshot_age_ms,
            results,
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_query_on_snapshot(
        &self,
        record: &IndexRecord,
        snapshot: Snapshot,
        consistency: ReadConsistency,
        snapshot_age_ms: u64,
        request: NativeQueryRequest,
        text_fields: Option<BTreeMap<String, f64>>,
        facet_fields: Vec<String>,
    ) -> Result<(NativeQueryResponse, QueryMeterStats)> {
        let need_facets = !facet_fields.is_empty();
        let need_docs = request.include_vector
            || request.include_metadata
            || request.include_text
            || need_facets;
        let (hits, facets, stats) = match request.mode {
            NativeQueryMode::Vector => {
                let vector = request
                    .vector
                    .as_deref()
                    .expect("validated vector query input");
                let mut stage = VectorReadStage::default();
                let (result, records) = s3v_query::snapshot::with_skip_matched_records(
                    !need_docs,
                    self.engine
                        .query_vector_documents_on_snapshot(
                            &record.id,
                            snapshot,
                            vector,
                            request.top_k,
                            request.filter.as_ref(),
                            &mut stage,
                        )
                        .boxed(),
                )
                .boxed()
                .await?;
                let scanned_vectors = records.len().max(result.hits.len()) as u64;
                let mut returned_bytes = 0u64;
                let mut hits = Vec::with_capacity(result.hits.len());
                for (idx, hit) in result.hits.into_iter().enumerate() {
                    if !hit.distance.is_finite() {
                        return Err(Error::Invalid("computed distance is non-finite".into()));
                    }
                    if let Some(entry) = records.get(&hit.key) {
                        returned_bytes = returned_bytes.saturating_add(
                            crate::quota::document_bytes(&entry.document).unwrap_or(0),
                        );
                    }
                    let doc = if need_docs {
                        Some(
                            records
                                .get(&hit.key)
                                .ok_or_else(|| Error::Corrupt("query member missing".into()))?,
                        )
                    } else {
                        None
                    };
                    hits.push(NativeQueryHit {
                        key: hit.key,
                        score: hit.distance,
                        distance: Some(hit.distance),
                        lexical_rank: None,
                        vector_rank: Some(idx + 1),
                        vector_score: Some(1.0 / (1.0 + hit.distance.max(0.0))),
                        lexical_score: None,
                        vector: doc
                            .filter(|_| request.include_vector)
                            .map(|d| d.document.vector.clone()),
                        metadata: doc
                            .filter(|_| request.include_metadata)
                            .map(|d| d.document.metadata.clone()),
                        text: doc
                            .filter(|_| request.include_text)
                            .and_then(|d| d.document.text.clone()),
                    });
                }
                let facets_started = s3v_query::snapshot::explain::start_timer();
                let facets = compute_facets(
                    &facet_fields,
                    self.limits.max_facet_buckets_per_field,
                    &hits,
                    |key| records.get(key),
                )?;
                if let Some(started) = facets_started {
                    s3v_query::snapshot::explain::record_facet_compute_us(
                        s3v_query::snapshot::explain::saturating_u64_us(
                            started.elapsed().as_micros(),
                        ),
                    );
                }
                (
                    hits,
                    facets,
                    QueryMeterStats {
                        scanned_vectors,
                        lexical_docs_scored: 0,
                        queried_bytes: (vector.len() as u64)
                            .saturating_mul(4)
                            .saturating_add(returned_bytes),
                        ..QueryMeterStats::default()
                    },
                )
            }
            NativeQueryMode::Lexical => {
                #[cfg(not(feature = "lexical-search"))]
                {
                    let _ = (text_fields, &facet_fields);
                    return Err(Error::Unsupported(
                        "lexical search is disabled in this build",
                    ));
                }
                #[cfg(feature = "lexical-search")]
                {
                    let text_query = request
                        .text_query
                        .as_deref()
                        .expect("validated lexical query input");
                    let (result, hydrated) = self
                        .engine
                        .lexical_snapshot_observed(
                            &record.id,
                            snapshot,
                            text_query,
                            request.top_k,
                            request.filter.as_ref(),
                            text_fields.as_ref(),
                            need_docs,
                        )
                        .await?;
                    let lexical_docs_scored = result.hits.len() as u64;
                    let doc_bytes: u64 = hydrated
                        .values()
                        .map(|entry| crate::quota::document_bytes(&entry.document).unwrap_or(0))
                        .sum();
                    let hits: Vec<NativeQueryHit> = result
                        .hits
                        .into_iter()
                        .enumerate()
                        .map(|(idx, hit)| {
                            let doc = hydrated.get(&hit.key);
                            NativeQueryHit {
                                key: hit.key,
                                score: hit.score,
                                distance: None,
                                lexical_rank: Some(idx + 1),
                                vector_rank: None,
                                vector_score: None,
                                lexical_score: Some(hit.score),
                                vector: doc
                                    .filter(|_| request.include_vector)
                                    .map(|d| d.document.vector.clone()),
                                metadata: doc
                                    .filter(|_| request.include_metadata)
                                    .map(|d| d.document.metadata.clone()),
                                text: doc
                                    .filter(|_| request.include_text)
                                    .and_then(|d| d.document.text.clone()),
                            }
                        })
                        .collect();
                    let facets_started = s3v_query::snapshot::explain::start_timer();
                    let facets = compute_facets(
                        &facet_fields,
                        self.limits.max_facet_buckets_per_field,
                        &hits,
                        |key| hydrated.get(key),
                    )?;
                    if let Some(started) = facets_started {
                        s3v_query::snapshot::explain::record_facet_compute_us(
                            s3v_query::snapshot::explain::saturating_u64_us(
                                started.elapsed().as_micros(),
                            ),
                        );
                    }
                    (
                        hits,
                        facets,
                        QueryMeterStats {
                            scanned_vectors: 0,
                            lexical_docs_scored,
                            queried_bytes: (text_query.len() as u64).saturating_add(doc_bytes),
                            ..QueryMeterStats::default()
                        },
                    )
                }
            }
            NativeQueryMode::Hybrid => {
                #[cfg(not(feature = "lexical-search"))]
                {
                    let _ = (text_fields, &facet_fields);
                    return Err(Error::Unsupported(
                        "hybrid search is disabled in this build",
                    ));
                }
                #[cfg(feature = "lexical-search")]
                {
                    let vector = request
                        .vector
                        .as_deref()
                        .expect("validated hybrid vector input");
                    let text_query = request
                        .text_query
                        .as_deref()
                        .expect("validated hybrid text input");
                    let opts = crate::text::HybridSearchOptions {
                        query_vector: vector,
                        text_query,
                        top_k: request.top_k,
                        filter: request.filter.as_ref(),
                        fusion: request.fusion,
                        text_fields: text_fields.as_ref(),
                    };
                    let (result, hydrated) = s3v_query::snapshot::with_skip_matched_records(
                        !need_docs,
                        self.engine
                            .hybrid_snapshot_observed(&record.id, snapshot, opts, need_docs)
                            .boxed(),
                    )
                    .boxed()
                    .await?;
                    let doc_bytes: u64 = hydrated
                        .values()
                        .map(|entry| crate::quota::document_bytes(&entry.document).unwrap_or(0))
                        .sum();
                    let scanned_vectors = result
                        .hits
                        .iter()
                        .filter(|hit| hit.vector_rank.is_some())
                        .count() as u64;
                    let lexical_docs_scored = result
                        .hits
                        .iter()
                        .filter(|hit| hit.lexical_rank.is_some())
                        .count() as u64;
                    let hits: Vec<NativeQueryHit> = result
                        .hits
                        .into_iter()
                        .map(|hit| {
                            let doc = hydrated.get(&hit.key);
                            NativeQueryHit {
                                key: hit.key,
                                score: hit.score,
                                distance: hit.vector_distance,
                                lexical_rank: hit.lexical_rank,
                                vector_rank: hit.vector_rank,
                                vector_score: hit.vector_score,
                                lexical_score: hit.lexical_score,
                                vector: doc
                                    .filter(|_| request.include_vector)
                                    .map(|d| d.document.vector.clone()),
                                metadata: doc
                                    .filter(|_| request.include_metadata)
                                    .map(|d| d.document.metadata.clone()),
                                text: doc
                                    .filter(|_| request.include_text)
                                    .and_then(|d| d.document.text.clone()),
                            }
                        })
                        .collect();
                    let facets_started = s3v_query::snapshot::explain::start_timer();
                    let facets = compute_facets(
                        &facet_fields,
                        self.limits.max_facet_buckets_per_field,
                        &hits,
                        |key| hydrated.get(key),
                    )?;
                    if let Some(started) = facets_started {
                        s3v_query::snapshot::explain::record_facet_compute_us(
                            s3v_query::snapshot::explain::saturating_u64_us(
                                started.elapsed().as_micros(),
                            ),
                        );
                    }
                    (
                        hits,
                        facets,
                        QueryMeterStats {
                            scanned_vectors,
                            lexical_docs_scored,
                            queried_bytes: (vector.len() as u64)
                                .saturating_mul(4)
                                .saturating_add(text_query.len() as u64)
                                .saturating_add(doc_bytes),
                            ..QueryMeterStats::default()
                        },
                    )
                }
            }
        };
        Ok((
            NativeQueryResponse {
                mode: request.mode,
                metric: record.schema.metric,
                consistency,
                snapshot_age_ms,
                hits,
                facets,
                explain: None,
            },
            stats,
        ))
    }

    async fn get_records_for_record(
        &self,
        principal: &Principal,
        record: &IndexRecord,
        keys: &[String],
        stage: &mut VectorReadStage,
    ) -> Result<BTreeMap<String, crate::model::VersionedDocument>> {
        if record.uses_sharded_routing() {
            super::sharded::get_vectors_sharded(&self.api, principal, record, keys, stage).await
        } else {
            let snapshot = self
                .engine
                .read_vector_keys(principal, &record.id, keys, stage)
                .await?;
            Ok(snapshot.records)
        }
    }

    async fn search_for_record(
        &self,
        principal: &Principal,
        record: &IndexRecord,
        request: &NativeSearchRequest,
        stage: &mut VectorReadStage,
    ) -> Result<(
        Vec<query::SearchHit>,
        BTreeMap<String, crate::model::VersionedDocument>,
    )> {
        let skip_matched = !request.include_metadata;
        if record.uses_sharded_routing() {
            let (hits, records, _) = s3v_query::snapshot::with_skip_matched_records(
                skip_matched,
                super::sharded::query_vectors_sharded(
                    &self.api,
                    principal,
                    record,
                    &request.vector,
                    request.top_k,
                    request.filter.as_ref(),
                    None,
                    stage,
                )
                .boxed(),
            )
            .await?;
            Ok((hits, records))
        } else {
            let (result, records) = s3v_query::snapshot::with_skip_matched_records(
                skip_matched,
                self.engine.query_vector_documents(
                    principal,
                    &record.id,
                    &request.vector,
                    request.top_k,
                    request.filter.as_ref(),
                    stage,
                ),
            )
            .await?;
            let owned_records = records
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            Ok((result.hits, owned_records))
        }
    }

    #[inline(never)]
    fn execute_query_with_options_explain<'a>(
        &'a self,
        principal: &'a Principal,
        record: &'a IndexRecord,
        request: NativeQueryRequest,
        options: NativeQueryOptions,
        verify_catalog: bool,
        request_hedge_budget: &'a std::sync::atomic::AtomicUsize,
    ) -> futures::future::BoxFuture<'a, Result<(NativeQueryResponse, QueryMeterStats)>> {
        Box::pin(async move {
            let collector = Arc::new(s3v_query::snapshot::QueryExplainCollector::new());
            let attempt = Box::pin(async move {
                self.execute_query_with_options_attempt(
                    principal,
                    record,
                    request,
                    options,
                    verify_catalog,
                    request_hedge_budget,
                )
                .await
            });
            let (mut response, mut meter_stats) =
                crate::storage::query::scope_explain(Arc::clone(&collector), attempt).await?;
            let explain = collector.finish();
            meter_stats.physical_gets = Some(explain.observed.io.physical_gets);
            meter_stats.storage_bytes_read = Some(explain.observed.io.stored_bytes_read);
            meter_stats.cache_hits = Some(
                explain
                    .observed
                    .cache_hits
                    .total()
                    .saturating_add(explain.observed.io.disk_cache_hits),
            );
            meter_stats.reranked_rows = Some(explain.observed.reranked_rows);
            response.explain = Some(Box::new(explain));
            Ok((response, meter_stats))
        })
    }

    async fn execute_query_with_options_attempt(
        &self,
        principal: &Principal,
        record: &IndexRecord,
        request: NativeQueryRequest,
        options: NativeQueryOptions,
        verify_catalog: bool,
        request_hedge_budget: &std::sync::atomic::AtomicUsize,
    ) -> Result<(NativeQueryResponse, QueryMeterStats)> {
        const MAX_SHARDED_READ_RETRIES: usize = 3;
        let verify_strong = verify_catalog && options.consistency == ReadConsistency::Strong;
        let initial_fence = record.uses_sharded_routing().then(|| {
            self.api
                .rebalance_fence(&record.id.tenant, &record.bucket, &record.name)
        });
        if let Some(fence) = initial_fence {
            let deadline = crate::engine::vector_read_deadline();
            let mut accumulated_stats = QueryMeterStats::default();
            for retry in 0..=MAX_SHARDED_READ_RETRIES {
                let _rebalance_guard = fence.read_owned().await;
                let resolved_record = self.api.resolve_fenced_record(&fence, record).await?;
                let record = resolved_record.as_ref();
                if request.mode == NativeQueryMode::Vector {
                    let vector = request
                        .vector
                        .as_deref()
                        .expect("validated vector query input");
                    let mut freshness_proof: Option<
                        Arc<crate::checkpoint::snapshot_freshness::VerifiedIndexFreshnessProof>,
                    > = None;
                    let eligibility = match options.consistency {
                        ReadConsistency::Eventual { max_staleness_ms } => {
                            if let Some(active_filter) = request.filter.as_ref() {
                                freshness_proof = self
                                    .api
                                    .peek_fresh_index_freshness_proof(record, max_staleness_ms);
                                if let Some(warm_res) = self.api.resolve_warm_filter_eligibility(
                                    record,
                                    max_staleness_ms,
                                    active_filter,
                                ) {
                                    s3v_query::snapshot::explain::record_eligibility_source(
                                        "warm_view",
                                    );
                                    if warm_res.needs_refresh
                                        && !self.api.freshness_authority_enabled()
                                    {
                                        self.api.maybe_schedule_warm_snapshot_refresh(
                                            record,
                                            max_staleness_ms,
                                        );
                                    }
                                    if record.effective_shards().len()
                                        >= super::GROUP_DIRECTORY_MIN_SHARDS
                                        && (warm_res.dir_needs_upgrade
                                            || (warm_res.needs_refresh
                                                && !self.api.freshness_authority_enabled()))
                                    {
                                        let validated_proof_arc =
                                            freshness_proof.as_ref().and_then(|p| {
                                                (p.binding
                                                    == super::Api::freshness_binding_for_record(
                                                        record,
                                                    )
                                                    && p.incarnation
                                                        == super::Api::freshness_incarnation_for_record(
                                                            record,
                                                        ))
                                                .then(|| Arc::clone(p))
                                            });
                                        self.api
                                            .maybe_refresh_group_directory_from_resident_cache_with_proof(
                                                record,
                                                max_staleness_ms,
                                                validated_proof_arc,
                                            );
                                    }
                                    Some(warm_res.eligibility)
                                } else {
                                    let (proof_res, fallback_reason) = if self
                                        .api
                                        .freshness_authority_enabled()
                                        && record.effective_shards().len()
                                            >= super::GROUP_DIRECTORY_MIN_SHARDS
                                    {
                                        if let Some(proof) = self
                                            .api
                                            .refresh_index_freshness_proof(record, max_staleness_ms)
                                            .await
                                        {
                                            let (res, reason) = self
                                                .api
                                                .resolve_warm_filter_eligibility_with_proof_detailed(
                                                    record,
                                                    max_staleness_ms,
                                                    active_filter,
                                                    &proof,
                                                );
                                            freshness_proof = Some(proof);
                                            (res, reason)
                                        } else {
                                            (None, None)
                                        }
                                    } else {
                                        (None, None)
                                    };
                                    let validated_proof_arc =
                                        freshness_proof.as_ref().and_then(|p| {
                                            (p.binding
                                                == super::Api::freshness_binding_for_record(record)
                                                && p.incarnation
                                                    == super::Api::freshness_incarnation_for_record(
                                                        record,
                                                    ))
                                            .then(|| Arc::clone(p))
                                        });
                                    if let Some(res) = proof_res {
                                        s3v_query::snapshot::explain::record_eligibility_source(
                                            "proof_view",
                                        );
                                        if res.dir_needs_upgrade
                                            && self.api.group_directory_enabled()
                                            && record.effective_shards().len()
                                                >= super::GROUP_DIRECTORY_MIN_SHARDS
                                        {
                                            self.api
                                                .maybe_refresh_group_directory_from_resident_cache_with_proof(
                                                    record,
                                                    max_staleness_ms,
                                                    validated_proof_arc,
                                                );
                                        }
                                        Some(res.eligibility)
                                    } else {
                                        if let Some(reason) = fallback_reason {
                                            s3v_query::snapshot::explain::record_proof_eligibility_fallback_reason(
                                                reason,
                                            );
                                        }
                                        let cached_group_dir = self.api.cached_group_directory(
                                            &record.id.tenant,
                                            &record.id.index,
                                        );
                                        let group_binding = cached_group_dir.as_ref().map(|_| {
                                            super::Api::group_directory_binding_for_record(record)
                                        });
                                        let validated_proof = validated_proof_arc.as_deref();
                                        s3v_query::snapshot::explain::record_eligibility_source(
                                            if validated_proof.is_some() {
                                                "proof_fallback"
                                            } else {
                                                "cache_fallback"
                                            },
                                        );
                                        let elig = super::sharded::ShardFilterEligibility::from_eventual_cache_with_group_directory_with_proof(
                                            &self.engine,
                                            record.effective_shards(),
                                            max_staleness_ms,
                                            Some(active_filter),
                                            cached_group_dir
                                                .as_deref()
                                                .zip(group_binding.as_ref()),
                                            validated_proof,
                                        );
                                        if self.api.group_directory_enabled()
                                            && record.effective_shards().len()
                                                >= super::GROUP_DIRECTORY_MIN_SHARDS
                                            && self.api.cached_group_directory_needs_refresh(
                                                record,
                                                cached_group_dir.as_deref(),
                                            )
                                        {
                                            self.api
                                                .maybe_refresh_group_directory_from_resident_cache_with_proof(
                                                    record,
                                                    max_staleness_ms,
                                                    validated_proof_arc,
                                                );
                                        }
                                        elig
                                    }
                                }
                            } else {
                                if self.api.freshness_authority_enabled()
                                    && record.effective_shards().len()
                                        >= super::GROUP_DIRECTORY_MIN_SHARDS
                                {
                                    freshness_proof = match self
                                        .api
                                        .peek_fresh_index_freshness_proof(record, max_staleness_ms)
                                    {
                                        Some(proof) => Some(proof),
                                        None => {
                                            self.api
                                                .refresh_index_freshness_proof(
                                                    record,
                                                    max_staleness_ms,
                                                )
                                                .await
                                        }
                                    };
                                }
                                None
                            }
                        }
                        ReadConsistency::Strong => None,
                    };
                    if eligibility
                        .as_ref()
                        .is_some_and(super::sharded::ShardFilterEligibility::is_empty)
                    {
                        if options.consistency == ReadConsistency::Strong
                            && record.virtual_partition_map.is_some()
                            && self
                                .api
                                .revalidate_sharded_read_routing(record)
                                .await?
                                .is_some()
                        {
                            if retry < MAX_SHARDED_READ_RETRIES {
                                drop(_rebalance_guard);
                                continue;
                            }
                            return Err(Error::Fenced);
                        }
                        if let Some(elig) = eligibility.as_ref() {
                            s3v_query::snapshot::explain::record_eligible_shards(
                                elig.eligible_count(),
                            );
                            s3v_query::snapshot::explain::record_pruned_empty_shards(
                                elig.skipped_count(),
                            );
                        }
                        return Ok((
                            NativeQueryResponse {
                                mode: request.mode,
                                metric: record.schema.metric,
                                consistency: options.consistency,
                                snapshot_age_ms: eligibility.as_ref().map_or(
                                    0,
                                    super::sharded::ShardFilterEligibility::skipped_max_age_ms,
                                ),
                                hits: Vec::new(),
                                facets: BTreeMap::new(),
                                explain: None,
                            },
                            QueryMeterStats {
                                scanned_vectors: accumulated_stats.scanned_vectors,
                                lexical_docs_scored: accumulated_stats.lexical_docs_scored,
                                queried_bytes: accumulated_stats
                                    .queried_bytes
                                    .saturating_add((vector.len() as u64).saturating_mul(4)),
                                ..QueryMeterStats::default()
                            },
                        ));
                    }
                    let plan_started = s3v_query::snapshot::explain::start_timer();
                    let (routed_indices, routed_tree) =
                        super::sharded::resolve_global_tree_routes_with_eligibility(
                            &self.api,
                            record,
                            vector,
                            request.filter.is_some(),
                            eligibility.as_ref(),
                        )
                        .await?;
                    if let Some(started) = plan_started {
                        s3v_query::snapshot::explain::record_routing_plan_us(
                            s3v_query::snapshot::explain::saturating_u64_us(
                                started.elapsed().as_micros(),
                            ),
                        );
                    }
                    if routed_indices.is_some() {
                        s3v_query::snapshot::explain::record_global_tree_used();
                    }
                    let select_started = s3v_query::snapshot::explain::start_timer();
                    let select_fut =
                        super::sharded::select_sharded_query_snapshots_for_with_freshness_proof(
                            &self.engine,
                            principal,
                            record,
                            options.consistency,
                            routed_indices.as_deref(),
                            freshness_proof.as_deref(),
                        );
                    let (selected_snapshots, snapshot_age_ms) = if options.consistency
                        == ReadConsistency::Strong
                        && record.virtual_partition_map.is_some()
                    {
                        let selected = select_fut.await?;
                        if self
                            .api
                            .revalidate_sharded_read_routing(record)
                            .await?
                            .is_some()
                        {
                            if retry < MAX_SHARDED_READ_RETRIES {
                                drop(_rebalance_guard);
                                continue;
                            }
                            return Err(Error::Fenced);
                        }
                        selected
                    } else if verify_strong {
                        let (selected, ()) = tokio::try_join!(
                            select_fut,
                            self.verify_index_unchanged(principal.tenant(), record),
                        )?;
                        selected
                    } else {
                        select_fut.await?
                    };
                    if let Some(started) = select_started {
                        s3v_query::snapshot::explain::record_snapshot_select_us(
                            s3v_query::snapshot::explain::saturating_u64_us(
                                started.elapsed().as_micros(),
                            ),
                        );
                    }
                    let initial_selected_count = selected_snapshots.len();
                    let need_post_expand_revalidate = options.consistency
                        == ReadConsistency::Strong
                        && record.virtual_partition_map.is_some()
                        && request.filter.is_some();
                    if !need_post_expand_revalidate {
                        let (response, meter_stats, _) =
                            super::sharded::execute_native_vector_query_sharded_with_eligibility_and_budget(
                                &self.api,
                                principal,
                                record,
                                routed_indices,
                                routed_tree,
                                selected_snapshots,
                                options.consistency,
                                snapshot_age_ms,
                                eligibility,
                                freshness_proof.as_deref(),
                                request,
                                options.facets,
                                self.limits.max_facet_buckets_per_field,
                                request_hedge_budget,
                                deadline,
                            )
                            .boxed()
                            .await?;
                        accumulated_stats.scanned_vectors = accumulated_stats
                            .scanned_vectors
                            .saturating_add(meter_stats.scanned_vectors);
                        accumulated_stats.lexical_docs_scored = accumulated_stats
                            .lexical_docs_scored
                            .saturating_add(meter_stats.lexical_docs_scored);
                        accumulated_stats.queried_bytes = accumulated_stats
                            .queried_bytes
                            .saturating_add(meter_stats.queried_bytes);
                        return Ok((response, accumulated_stats));
                    }
                    let (response, meter_stats, probed_indices) =
                        super::sharded::execute_native_vector_query_sharded_with_eligibility_and_budget(
                            &self.api,
                            principal,
                            record,
                            routed_indices,
                            routed_tree,
                            selected_snapshots,
                            options.consistency,
                            snapshot_age_ms,
                            eligibility,
                            freshness_proof.as_deref(),
                            request.clone(),
                            options.facets.clone(),
                            self.limits.max_facet_buckets_per_field,
                            request_hedge_budget,
                            deadline,
                        )
                        .boxed()
                        .await?;
                    accumulated_stats.scanned_vectors = accumulated_stats
                        .scanned_vectors
                        .saturating_add(meter_stats.scanned_vectors);
                    accumulated_stats.lexical_docs_scored = accumulated_stats
                        .lexical_docs_scored
                        .saturating_add(meter_stats.lexical_docs_scored);
                    accumulated_stats.queried_bytes = accumulated_stats
                        .queried_bytes
                        .saturating_add(meter_stats.queried_bytes);
                    if probed_indices.len() > initial_selected_count
                        && self
                            .api
                            .revalidate_sharded_read_routing(record)
                            .await?
                            .is_some()
                    {
                        if retry < MAX_SHARDED_READ_RETRIES {
                            drop(_rebalance_guard);
                            continue;
                        }
                        return Err(Error::Fenced);
                    }
                    return Ok((response, accumulated_stats));
                }

                let select_fut = super::sharded::select_sharded_query_snapshots(
                    &self.engine,
                    principal,
                    record,
                    options.consistency,
                );
                let (snapshots, snapshot_age_ms) = if options.consistency == ReadConsistency::Strong
                    && record.virtual_partition_map.is_some()
                {
                    let selected = select_fut.await?;
                    if self
                        .api
                        .revalidate_sharded_read_routing(record)
                        .await?
                        .is_some()
                    {
                        if retry < MAX_SHARDED_READ_RETRIES {
                            drop(_rebalance_guard);
                            continue;
                        }
                        return Err(Error::Fenced);
                    }
                    selected
                } else if verify_strong {
                    let (selected, ()) = tokio::try_join!(
                        select_fut,
                        self.verify_index_unchanged(principal.tenant(), record),
                    )?;
                    selected
                } else {
                    select_fut.await?
                };
                let _engine_permit = self.engine.admit_operation()?;
                return super::sharded::execute_native_query_sharded_with_budget(
                    &self.api,
                    record,
                    &snapshots,
                    options.consistency,
                    snapshot_age_ms,
                    request,
                    options.text_fields,
                    options.facets,
                    self.limits.max_facet_buckets_per_field,
                    request_hedge_budget,
                )
                .boxed()
                .await;
            }
            return Err(Error::Fenced);
        }

        let select_started = s3v_query::snapshot::explain::start_timer();
        let select_fut =
            self.engine
                .select_query_snapshot(principal, &record.id, options.consistency);
        let (snapshot, snapshot_age_ms) = if verify_strong {
            let (selected, ()) = tokio::try_join!(
                select_fut,
                self.verify_index_unchanged(principal.tenant(), record),
            )?;
            selected
        } else {
            select_fut.await?
        };
        if let Some(started) = select_started {
            s3v_query::snapshot::explain::record_snapshot_select_us(
                s3v_query::snapshot::explain::saturating_u64_us(started.elapsed().as_micros()),
            );
        }
        s3v_query::snapshot::explain::record_eligible_shards(1);
        s3v_query::snapshot::explain::record_probed_shards(1);
        let admit_started = s3v_query::snapshot::explain::start_timer();
        let _engine_permit = self.engine.admit_operation()?;
        if let Some(started) = admit_started {
            s3v_query::snapshot::explain::record_admit_wait_us(
                s3v_query::snapshot::explain::saturating_u64_us(started.elapsed().as_micros()),
            );
        }
        if s3v_query::snapshot::explain::is_active() {
            s3v_query::snapshot::explain::scope_shard(
                0,
                0,
                self.execute_query_on_snapshot(
                    record,
                    snapshot,
                    options.consistency,
                    snapshot_age_ms,
                    request,
                    options.text_fields,
                    options.facets,
                )
                .boxed(),
            )
            .boxed()
            .await
        } else {
            self.execute_query_on_snapshot(
                record,
                snapshot,
                options.consistency,
                snapshot_age_ms,
                request,
                options.text_fields,
                options.facets,
            )
            .await
        }
    }

    async fn execute_query_batch_attempt(
        &self,
        principal: &Principal,
        record: &IndexRecord,
        items: Vec<NativeQueryBatchItem>,
        consistency: ReadConsistency,
        verify_catalog: bool,
        request_hedge_budget: &std::sync::atomic::AtomicUsize,
    ) -> Result<(Vec<(NativeQueryResponse, QueryMeterStats)>, u64)> {
        const MAX_SHARDED_READ_RETRIES: usize = 3;
        let item_count = items.len();
        let verify_strong = verify_catalog && consistency == ReadConsistency::Strong;
        if record.uses_sharded_routing() {
            let fence = self
                .api
                .rebalance_fence(&record.id.tenant, &record.bucket, &record.name);
            let mut active_record = None;
            let mut selected_batch = None;
            let mut active_guard = None;
            for retry in 0..=MAX_SHARDED_READ_RETRIES {
                let guard = fence.read_owned().await;
                let resolved = self.api.resolve_fenced_record(&fence, record).await?;
                let select_fut = super::sharded::select_sharded_query_snapshots(
                    &self.engine,
                    principal,
                    resolved.as_ref(),
                    consistency,
                );
                let selected = if consistency == ReadConsistency::Strong
                    && resolved.virtual_partition_map.is_some()
                {
                    let chosen = select_fut.await?;
                    if self
                        .api
                        .revalidate_sharded_read_routing(resolved.as_ref())
                        .await?
                        .is_some()
                    {
                        if retry < MAX_SHARDED_READ_RETRIES {
                            drop(guard);
                            continue;
                        }
                        return Err(Error::Fenced);
                    }
                    chosen
                } else if verify_strong {
                    let (chosen, ()) = tokio::try_join!(
                        select_fut,
                        self.verify_index_unchanged(principal.tenant(), resolved.as_ref()),
                    )?;
                    chosen
                } else {
                    select_fut.await?
                };
                active_guard = Some(guard);
                active_record = Some(resolved);
                selected_batch = Some(selected);
                break;
            }
            let _rebalance_guard = active_guard.ok_or(Error::Fenced)?;
            let resolved_record = active_record.ok_or(Error::Fenced)?;
            let record = resolved_record.as_ref();
            let (snapshots, snapshot_age_ms) = selected_batch.ok_or(Error::Fenced)?;
            let _engine_permit = self.engine.admit_operation()?;
            let target_concurrency = (self.engine.cpu_tasks() / 2)
                .clamp(1, self.limits.max_query_batch)
                .min(items.len());
            let mut extra_api_permits = Vec::with_capacity(target_concurrency.saturating_sub(1));
            let mut extra_engine_permits = Vec::with_capacity(target_concurrency.saturating_sub(1));
            for _ in 1..target_concurrency {
                let Ok(api_extra) = self.api.operations.try_acquire() else {
                    break;
                };
                let Ok(engine_extra) = self.engine.admit_operation() else {
                    drop(api_extra);
                    break;
                };
                extra_api_permits.push(api_extra);
                extra_engine_permits.push(engine_extra);
            }
            let batch_concurrency = 1 + extra_engine_permits.len();
            let read_ctx = crate::storage::query::ReadContext::capture();
            let mut outcomes: Vec<Option<(NativeQueryResponse, QueryMeterStats)>> =
                (0..item_count).map(|_| None).collect();
            {
                use futures::{StreamExt, TryStreamExt};
                let mut stream =
                    futures::stream::iter(items.into_iter().enumerate().map(|(idx, item)| {
                        let cuts = &snapshots;
                        let item_ctx = read_ctx.clone();
                        let hedge_budget = request_hedge_budget;
                        async move {
                            let outcome = item_ctx
                                .scope(super::sharded::execute_native_query_sharded_with_budget(
                                    &self.api,
                                    record,
                                    cuts,
                                    consistency,
                                    snapshot_age_ms,
                                    item.request,
                                    item.text_fields,
                                    item.facets,
                                    self.limits.max_facet_buckets_per_field,
                                    hedge_budget,
                                ))
                                .await?;
                            Ok::<_, Error>((idx, outcome))
                        }
                    }))
                    .buffer_unordered(batch_concurrency);
                while let Some((idx, outcome)) = stream.try_next().await? {
                    outcomes[idx] = Some(outcome);
                }
            }
            let outcomes: Vec<(NativeQueryResponse, QueryMeterStats)> = outcomes
                .into_iter()
                .map(|slot| slot.expect("every batch item completed"))
                .collect();
            drop(extra_engine_permits);
            drop(extra_api_permits);
            return Ok((outcomes, snapshot_age_ms));
        }

        let select_fut = self
            .engine
            .select_query_snapshot(principal, &record.id, consistency);
        let (snapshot, snapshot_age_ms) = if verify_strong {
            let (selected, ()) = tokio::try_join!(
                select_fut,
                self.verify_index_unchanged(principal.tenant(), record),
            )?;
            selected
        } else {
            select_fut.await?
        };
        let _engine_permit = self.engine.admit_operation()?;
        let target_concurrency = (self.engine.cpu_tasks() / 2)
            .clamp(1, self.limits.max_query_batch)
            .min(items.len());
        let mut extra_api_permits = Vec::with_capacity(target_concurrency.saturating_sub(1));
        let mut extra_engine_permits = Vec::with_capacity(target_concurrency.saturating_sub(1));
        for _ in 1..target_concurrency {
            let Ok(api_extra) = self.api.operations.try_acquire() else {
                break;
            };
            let Ok(engine_extra) = self.engine.admit_operation() else {
                drop(api_extra);
                break;
            };
            extra_api_permits.push(api_extra);
            extra_engine_permits.push(engine_extra);
        }
        let batch_concurrency = 1 + extra_engine_permits.len();
        let read_ctx = crate::storage::query::ReadContext::capture();
        let mut outcomes: Vec<Option<(NativeQueryResponse, QueryMeterStats)>> =
            (0..item_count).map(|_| None).collect();
        {
            use futures::{StreamExt, TryStreamExt};
            let mut stream =
                futures::stream::iter(items.into_iter().enumerate().map(|(idx, item)| {
                    let cut = snapshot.clone();
                    let item_ctx = read_ctx.clone();
                    async move {
                        let outcome = item_ctx
                            .scope(self.execute_query_on_snapshot(
                                record,
                                cut,
                                consistency,
                                snapshot_age_ms,
                                item.request,
                                item.text_fields,
                                item.facets,
                            ))
                            .await?;
                        Ok::<_, Error>((idx, outcome))
                    }
                }))
                .buffer_unordered(batch_concurrency);
            while let Some((idx, outcome)) = stream.try_next().await? {
                outcomes[idx] = Some(outcome);
            }
        }
        let outcomes: Vec<(NativeQueryResponse, QueryMeterStats)> = outcomes
            .into_iter()
            .map(|slot| slot.expect("every batch item completed"))
            .collect();
        drop(extra_engine_permits);
        drop(extra_api_permits);
        Ok((outcomes, snapshot_age_ms))
    }

    async fn lookup_read_index(
        &self,
        tenant: &str,
        namespace: &NamespaceRef,
    ) -> Result<(Arc<IndexRecord>, bool)> {
        self.api
            .lookup_read_index_with_hit_catalog(tenant, &namespace.namespace, &namespace.index)
            .await
            .map_err(catalog_error)
    }

    async fn refresh_read_index(
        &self,
        tenant: &str,
        namespace: &NamespaceRef,
        stale: &IndexRecord,
    ) -> Result<(Arc<IndexRecord>, bool)> {
        self.api
            .refresh_cached_read_index_catalog(
                tenant,
                &namespace.namespace,
                &namespace.index,
                stale,
            )
            .await
            .map_err(catalog_error)
    }

    async fn verify_index_unchanged(&self, tenant: &str, record: &IndexRecord) -> Result<()> {
        self.api.verify_index_unchanged_strong(tenant, record).await
    }
}

fn validate_single_query(
    request: &NativeQueryRequest,
    text_fields: Option<&BTreeMap<String, f64>>,
    facets: &[String],
    max_facet_fields: usize,
) -> Result<()> {
    validate_namespace(&request.namespace)?;
    if !(1..=query::MAX_TOP_K).contains(&request.top_k) {
        return Err(Error::Invalid("top_k must be 1..=100".into()));
    }
    if let Some(filter) = &request.filter {
        query::validate_filter(filter)?;
    }
    validate_facet_fields(facets, max_facet_fields)?;
    if let Some(fields) = text_fields {
        if matches!(request.mode, NativeQueryMode::Vector) {
            return Err(Error::Invalid(
                "vector query does not accept text_fields".into(),
            ));
        }
        validate_text_fields(fields)?;
    }
    match request.mode {
        NativeQueryMode::Vector => {
            if request.vector.is_none() {
                return Err(Error::Invalid("vector query requires vector".into()));
            }
            if request
                .text_query
                .as_deref()
                .is_some_and(|query| !query.trim().is_empty())
            {
                return Err(Error::Invalid(
                    "vector query does not accept text_query".into(),
                ));
            }
        }
        NativeQueryMode::Lexical => {
            #[cfg(not(feature = "lexical-search"))]
            {
                return Err(Error::Unsupported(
                    "lexical search is disabled in this build",
                ));
            }
            #[cfg(feature = "lexical-search")]
            {
                if request.vector.is_some() {
                    return Err(Error::Invalid(
                        "lexical query does not accept vector".into(),
                    ));
                }
                if request
                    .text_query
                    .as_deref()
                    .is_none_or(|query| query.trim().is_empty())
                {
                    return Err(Error::Invalid(
                        "lexical query requires non-empty text_query".into(),
                    ));
                }
            }
        }
        NativeQueryMode::Hybrid => {
            #[cfg(not(feature = "lexical-search"))]
            {
                return Err(Error::Unsupported(
                    "hybrid search is disabled in this build",
                ));
            }
            #[cfg(feature = "lexical-search")]
            {
                if request.vector.is_none() {
                    return Err(Error::Invalid("hybrid query requires vector".into()));
                }
                if request
                    .text_query
                    .as_deref()
                    .is_none_or(|query| query.trim().is_empty())
                {
                    return Err(Error::Invalid(
                        "hybrid query requires non-empty text_query".into(),
                    ));
                }
                crate::text::validate_fusion_strategy(request.fusion)?;
            }
        }
    }
    Ok(())
}

fn validate_facet_fields(facets: &[String], max_facet_fields: usize) -> Result<()> {
    if facets.len() > max_facet_fields {
        return Err(Error::Invalid(format!(
            "facets must contain at most {max_facet_fields} fields"
        )));
    }
    let mut unique = BTreeSet::new();
    for field in facets {
        if field.is_empty() || field.len() > 128 {
            return Err(Error::Invalid(
                "facet field name must be 1..=128 bytes".into(),
            ));
        }
        query::validate_key(field)?;
        if !unique.insert(field.as_str()) {
            return Err(Error::Invalid("duplicate field in facets".into()));
        }
    }
    Ok(())
}

pub(super) fn compute_facets<'a>(
    facet_fields: &[String],
    max_buckets_per_field: usize,
    hits: &[NativeQueryHit],
    lookup: impl Fn(&str) -> Option<&'a crate::model::VersionedDocument>,
) -> Result<BTreeMap<String, Vec<FacetBucket>>> {
    let mut out = BTreeMap::new();
    if facet_fields.is_empty() {
        return Ok(out);
    }
    for field in facet_fields {
        let mut counts: HashMap<String, (Value, u64)> = HashMap::new();
        for hit in hits {
            let Some(doc) = lookup(&hit.key) else {
                continue;
            };
            let Some(value) = doc.document.metadata.get(field) else {
                continue;
            };
            let canonical = serde_json::to_string(value)
                .map_err(|_| Error::Corrupt("failed to serialize facet value".into()))?;
            counts
                .entry(canonical)
                .and_modify(|(_, count)| *count += 1)
                .or_insert_with(|| (value.clone(), 1));
        }
        let mut buckets: Vec<(String, FacetBucket)> = counts
            .into_iter()
            .map(|(canonical, (value, count))| (canonical, FacetBucket { value, count }))
            .collect();
        buckets.sort_by(|a, b| b.1.count.cmp(&a.1.count).then_with(|| a.0.cmp(&b.0)));
        buckets.truncate(max_buckets_per_field);
        out.insert(
            field.clone(),
            buckets.into_iter().map(|(_, bucket)| bucket).collect(),
        );
    }
    Ok(out)
}

fn validate_query_against_record(
    record: &IndexRecord,
    vector: Option<&[f32]>,
    filter: Option<&Filter>,
    facets: &[String],
) -> Result<()> {
    if let Some(filter) = filter
        && !record.non_filterable_metadata_keys.is_empty()
        && super::s3vectors::filter_uses_non_filterable(
            filter,
            &record.non_filterable_metadata_keys,
        )
    {
        return Err(Error::Invalid(
            "filter references a non-filterable metadata key".into(),
        ));
    }
    if !facets.is_empty()
        && !record.non_filterable_metadata_keys.is_empty()
        && facets
            .iter()
            .any(|field| record.non_filterable_metadata_keys.contains(field))
    {
        return Err(Error::Invalid(
            "facet references a non-filterable metadata key".into(),
        ));
    }
    if let Some(vector) = vector {
        query::validate_vector(&record.schema, vector)?;
    }
    Ok(())
}

fn validate_non_filterable_keys(keys: &[String]) -> Result<()> {
    if keys.len() > MAX_NON_FILTERABLE_METADATA_KEYS {
        return Err(Error::Invalid(
            "non_filterable_metadata_keys must contain at most 10 keys".into(),
        ));
    }
    let mut unique = BTreeSet::new();
    for key in keys {
        if key.len() > 63 {
            return Err(Error::Invalid("metadata key exceeds 63 bytes".into()));
        }
        query::validate_key(key)?;
        if !unique.insert(key.as_str()) {
            return Err(Error::Invalid(
                "duplicate key in non_filterable_metadata_keys".into(),
            ));
        }
    }
    Ok(())
}

fn validate_namespace(namespace: &NamespaceRef) -> Result<()> {
    validate_bucket_name(&namespace.namespace).map_err(catalog_error)?;
    validate_index_name(&namespace.index).map_err(catalog_error)?;
    Ok(())
}

fn validate_unique_keys(keys: &[String], limit: usize) -> Result<()> {
    if keys.is_empty() || keys.len() > limit {
        return Err(Error::Invalid("key batch exceeds supported limit".into()));
    }
    let mut unique = BTreeSet::new();
    for key in keys {
        query::validate_key(key)?;
        if !unique.insert(key.as_str()) {
            return Err(Error::Invalid("duplicate vector key in batch".into()));
        }
    }
    Ok(())
}

fn failure_to_error(failure: Failure) -> Error {
    match failure.status {
        400 => Error::Invalid(failure.message.into()),
        403 => Error::Unauthorized,
        404 => Error::NotFound,
        408 => Error::UnknownOutcome,
        409 => Error::GenerationConflict,
        429 => Error::Capacity(failure.message.into()),
        503 => Error::Dependency(failure.message.into()),
        _ => Error::Corrupt(failure.message.into()),
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod shard_count_tests {
    use super::*;
    use crate::{
        api::ApiConfig,
        catalog::{BucketRecord, CatalogResult, MemoryCatalog, Page},
        metadata::memory::MemoryMetadata,
        model::FORMAT_VERSION,
        storage::ObjectStoreBlob,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct SpyCatalog {
        inner: MemoryCatalog,
        create_calls: AtomicUsize,
    }

    impl SpyCatalog {
        fn new(metadata: Arc<MemoryMetadata>) -> Self {
            Self {
                inner: MemoryCatalog::new(metadata),
                create_calls: AtomicUsize::new(0),
            }
        }
    }

    #[async_trait::async_trait]
    impl Catalog for SpyCatalog {
        async fn create_bucket(&self, tenant: &str, name: &str) -> CatalogResult<BucketRecord> {
            self.create_calls.fetch_add(1, Ordering::SeqCst);
            self.inner.create_bucket(tenant, name).await
        }

        async fn get_bucket(&self, tenant: &str, name: &str) -> CatalogResult<BucketRecord> {
            self.inner.get_bucket(tenant, name).await
        }

        async fn list_buckets(
            &self,
            tenant: &str,
            request: ListRequest<'_>,
        ) -> CatalogResult<Page<BucketRecord>> {
            self.inner.list_buckets(tenant, request).await
        }

        async fn create_index(
            &self,
            tenant: &str,
            bucket: &str,
            name: &str,
            schema: &IndexSchema,
        ) -> CatalogResult<IndexRecord> {
            self.create_calls.fetch_add(1, Ordering::SeqCst);
            self.inner.create_index(tenant, bucket, name, schema).await
        }

        async fn create_index_with_metadata_config(
            &self,
            tenant: &str,
            bucket: &str,
            name: &str,
            schema: &IndexSchema,
            non_filterable_metadata_keys: Vec<String>,
        ) -> CatalogResult<IndexRecord> {
            self.create_calls.fetch_add(1, Ordering::SeqCst);
            self.inner
                .create_index_with_metadata_config(
                    tenant,
                    bucket,
                    name,
                    schema,
                    non_filterable_metadata_keys,
                )
                .await
        }

        async fn create_sharded_index(
            &self,
            tenant: &str,
            bucket: &str,
            name: &str,
            schema: &IndexSchema,
            non_filterable_metadata_keys: Vec<String>,
            shard_count: usize,
        ) -> CatalogResult<IndexRecord> {
            self.create_calls.fetch_add(1, Ordering::SeqCst);
            self.inner
                .create_sharded_index(
                    tenant,
                    bucket,
                    name,
                    schema,
                    non_filterable_metadata_keys,
                    shard_count,
                )
                .await
        }

        async fn create_sharded_index_with_routing(
            &self,
            tenant: &str,
            bucket: &str,
            name: &str,
            schema: &IndexSchema,
            non_filterable_metadata_keys: Vec<String>,
            shard_count: usize,
            shard_routing: ShardRouting,
        ) -> CatalogResult<IndexRecord> {
            self.create_calls.fetch_add(1, Ordering::SeqCst);
            self.inner
                .create_sharded_index_with_routing(
                    tenant,
                    bucket,
                    name,
                    schema,
                    non_filterable_metadata_keys,
                    shard_count,
                    shard_routing,
                )
                .await
        }

        async fn get_index(
            &self,
            tenant: &str,
            bucket: &str,
            name: &str,
        ) -> CatalogResult<IndexRecord> {
            self.inner.get_index(tenant, bucket, name).await
        }

        async fn list_indexes(
            &self,
            tenant: &str,
            bucket: &str,
            request: ListRequest<'_>,
        ) -> CatalogResult<Page<IndexRecord>> {
            self.inner.list_indexes(tenant, bucket, request).await
        }
    }

    fn native_spy_fixture() -> (NativeApi, Arc<SpyCatalog>) {
        let metadata = Arc::new(MemoryMetadata::new());
        let catalog = Arc::new(SpyCatalog::new(metadata.clone()));
        let blobs = Arc::new(ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let engine = Arc::new(Engine::new(metadata, blobs));
        let api = Arc::new(
            Api::new(
                engine,
                catalog.clone(),
                ApiConfig {
                    region: "us-east-1".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "native-shard-count-test".into(),
                },
            )
            .unwrap(),
        );
        (NativeApi::new(api), catalog)
    }

    #[tokio::test]
    async fn native_create_namespace_shard_count_validation_and_boundaries() {
        let (native, catalog) = native_spy_fixture();
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 4,
            metric: Metric::Cosine,
        };
        let bad_tenant = Principal::local("nat-bad-shards".into()).unwrap();

        for invalid_count in [0usize, s3v_format::sharding::MAX_LOGICAL_SHARDS + 1] {
            let err = native
                .create_namespace_with_options(
                    &bad_tenant,
                    &NamespaceRef {
                        namespace: "ns-bad".into(),
                        index: format!("idx-{invalid_count}"),
                    },
                    &schema,
                    Vec::new(),
                    Some(invalid_count),
                    ShardRouting::KeyHash,
                )
                .await
                .unwrap_err();
            match err {
                Error::Invalid(message) => {
                    assert_eq!(
                        message,
                        s3v_format::sharding::INVALID_LOGICAL_SHARD_COUNT_MESSAGE,
                        "shard_count={invalid_count}"
                    );
                }
                other => panic!("expected Error::Invalid for {invalid_count}, got {other:?}"),
            }
        }

        assert_eq!(
            catalog.create_calls.load(Ordering::SeqCst),
            0,
            "rejected shard_count must not allocate buckets or shards"
        );
        let buckets = catalog
            .list_buckets(bad_tenant.tenant(), ListRequest::default())
            .await
            .unwrap();
        assert!(
            buckets.items.is_empty(),
            "rejected shard_count must not publish namespace state"
        );

        for valid_count in [511usize, 512, 513, 768, 1024, 2048, 4095, 4096] {
            let principal = Principal::local(format!("nat-ok-{valid_count}")).unwrap();
            let ns = NamespaceRef {
                namespace: "ns-ok".into(),
                index: format!("idx-{valid_count}"),
            };
            let record = native
                .create_namespace_with_options(
                    &principal,
                    &ns,
                    &schema,
                    Vec::new(),
                    Some(valid_count),
                    ShardRouting::HashTag,
                )
                .await
                .unwrap();
            assert_eq!(record.shard_count(), valid_count);
            assert_eq!(record.effective_shards().len(), valid_count);

            let fetched = native.get_namespace(&principal, &ns).await.unwrap();
            assert_eq!(fetched.shard_count(), valid_count);
        }
    }
}
