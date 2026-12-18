//! Compatibility facade for the native tenant catalog and memory history inventory.
mod object;
use crate::{
    metadata::{Clock, Metadata, SystemClock},
    model::{IndexId, IndexSchema},
};
use async_trait::async_trait;
#[cfg(test)]
use hmac::{Hmac, KeyInit, Mac};
pub use object::ObjectCatalog;
pub use s3v_catalog::{
    BucketRecord, BucketScopeFilter, Catalog, CatalogError, CatalogResult,
    CommittedRebalanceReceipt, IndexRecord, LISTING_TTL_MS, ListRequest, MAX_BUCKET_POLICY_BYTES,
    MAX_CATALOG_ITEMS, MAX_NON_FILTERABLE_METADATA_KEYS, MAX_PAGE_SIZE, MAX_RESOURCE_TAGS,
    MAX_RETIRED_PENDING, MAX_TAG_KEY_CHARS, MAX_TAG_VALUE_CHARS, Page, PartitionMove,
    PendingRebalance, PendingRebalancePhase, RebalancePlan, RebalanceStaging, ShardRouting,
    TagTarget, VirtualPartitionMap, validate_bucket_name, validate_index_name, validate_tenant,
};
use s3v_catalog::{
    apply_tags, check_drained, expected_id, list_valid, next_revision, remove_tags, resume,
    retired_scope, schema_valid, scope, scoped_bucket_list_scope, secret, token, uuid_valid,
    validate_bucket_policy, validate_non_filterable_metadata_keys, validate_shard_count,
    validate_tag_keys, validate_tag_target, validate_tags,
};
use serde::{Deserialize, Serialize};
#[cfg(test)]
use sha2::Sha256;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};
use tokio::sync::Mutex;

pub const MAX_MEMORY_RESOURCE_HISTORY: usize = 4096;
fn engine_error(error: crate::Error) -> CatalogError {
    match error {
        crate::Error::Invalid(message) => CatalogError::Invalid(message),
        crate::Error::PolicyDenied => CatalogError::PolicyDenied,
        crate::Error::QuotaExceeded(kind) => CatalogError::QuotaExceeded(kind),
        crate::Error::UnknownOutcome => CatalogError::UnknownOutcome,
        crate::Error::Corrupt(_) => CatalogError::Corrupt,
        crate::Error::AlreadyExists => CatalogError::Conflict,
        crate::Error::NotFound => CatalogError::NotFound,
        other => CatalogError::Dependency(Box::new(other)),
    }
}
fn clock_now(clock: &dyn Clock) -> CatalogResult<u64> {
    clock.now_ms().map_err(engine_error)
}
#[derive(Default)]
struct TenantState {
    history: crate::history::HistoryUsage,
    history_rows: BTreeMap<Vec<u8>, usize>,
    deleted_indexes: BTreeMap<String, IndexRecord>,
    retired_pending: BTreeMap<String, IndexRecord>,
    deleted_buckets: BTreeMap<String, BucketRecord>,
    revision: u64,
    buckets: BTreeMap<String, BucketRecord>,
    indexes: BTreeMap<(String, String), StoredIndex>,
}
impl TenantState {
    fn charge<K: Serialize, V: Serialize>(
        &mut self,
        class: crate::history::HistoryClass,
        key: &K,
        value: &V,
    ) -> CatalogResult<()> {
        let key = serde_json::to_vec(key).map_err(|_| CatalogError::Corrupt)?;
        let value = serde_json::to_vec(value).map_err(|_| CatalogError::Corrupt)?;
        let delta = match self.history_rows.get(&key) {
            Some(old) => value.len().saturating_sub(*old),
            None => key
                .len()
                .checked_add(value.len())
                .ok_or(CatalogError::Capacity)?,
        };
        self.history
            .reserve(class, delta as u64)
            .map_err(engine_error)?;
        self.history_rows.insert(key, value.len());
        Ok(())
    }
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StoredIndex {
    #[serde(default)]
    deleting: bool,
    record: IndexRecord,
    active: bool,
}
pub struct MemoryCatalog {
    state: Mutex<BTreeMap<String, TenantState>>,
    metadata: Arc<dyn Metadata>,
    clock: Arc<dyn Clock>,
    key: [u8; 32],
}
impl MemoryCatalog {
    pub fn new(metadata: Arc<dyn Metadata>) -> Self {
        Self::with_clock(metadata, Arc::new(SystemClock))
    }
    pub fn with_clock(metadata: Arc<dyn Metadata>, clock: Arc<dyn Clock>) -> Self {
        Self {
            state: Mutex::new(BTreeMap::new()),
            metadata,
            clock,
            key: secret(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn create_index_with_shards(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        schema: &IndexSchema,
        non_filterable_metadata_keys: Vec<String>,
        shard_count: usize,
        shard_routing: ShardRouting,
    ) -> CatalogResult<IndexRecord> {
        validate_tenant(tenant)?;
        validate_bucket_name(bucket)?;
        validate_index_name(name)?;
        schema_valid(schema)?;
        validate_non_filterable_metadata_keys(&non_filterable_metadata_keys)?;
        validate_shard_count(shard_count)?;
        let effective_shards = shard_count.max(1);
        let mut states = self.state.lock().await;
        let state = states.get_mut(tenant).ok_or(CatalogError::NotFound)?;
        if !state.buckets.contains_key(bucket) {
            return Err(CatalogError::NotFound);
        }
        let key = (bucket.into(), name.into());
        if let Some(prior) = state.indexes.get(&key) {
            if prior.deleting
                || &prior.record.schema != schema
                || prior.record.non_filterable_metadata_keys != non_filterable_metadata_keys
                || prior.record.shard_count() != effective_shards
                || prior.record.shard_routing != shard_routing
            {
                return Err(CatalogError::Conflict);
            }
            if prior.active {
                return Ok(prior.record.clone());
            }
        } else {
            if state.indexes.keys().filter(|(b, _)| b == bucket).count() >= MAX_CATALOG_ITEMS {
                return Err(CatalogError::Capacity);
            }
            let (id, shard_ids) = if effective_shards == 1 {
                (
                    IndexId {
                        tenant: tenant.into(),
                        index: uuid::Uuid::new_v4().simple().to_string(),
                    },
                    Vec::new(),
                )
            } else {
                let ids = s3v_catalog::ObjectCatalog::balanced_shard_ids(tenant, effective_shards);
                (ids[0].clone(), ids)
            };
            let candidate = StoredIndex {
                deleting: false,
                record: IndexRecord {
                    bucket: bucket.into(),
                    name: name.into(),
                    id,
                    shard_ids,
                    shard_buckets: Vec::new(),
                    shard_routing,
                    virtual_partition_map: None,
                    write_fence_epoch: 0,
                    last_committed_rebalance: None,
                    schema: schema.clone(),
                    created_at_ms: clock_now(self.clock.as_ref())?,
                    non_filterable_metadata_keys,
                    tags: BTreeMap::new(),
                },
                active: false,
            };
            state.charge(
                crate::history::HistoryClass::Main,
                &("index", &candidate.record.id.index),
                &candidate,
            )?;
            state.indexes.insert(key.clone(), candidate);
        }
        let record = state
            .indexes
            .get(&key)
            .ok_or(CatalogError::Corrupt)?
            .record
            .clone();
        for shard_id in record.effective_shards() {
            if self
                .metadata
                .resource_retirement(shard_id)
                .await
                .is_ok_and(|r| r.is_some())
            {
                return Err(CatalogError::Conflict);
            }
            self.metadata
                .create_index(shard_id, schema)
                .await
                .map_err(engine_error)?;
        }
        let revision = next_revision(state.revision)?;
        state
            .indexes
            .get_mut(&key)
            .ok_or(CatalogError::Corrupt)?
            .active = true;
        state.revision = revision;
        Ok(record)
    }
}
#[async_trait]
impl Catalog for MemoryCatalog {
    async fn list_retired_indexes(
        &self,
        tenant: &str,
        request: ListRequest<'_>,
    ) -> CatalogResult<Page<IndexRecord>> {
        validate_tenant(tenant)?;
        list_valid(request, false)?;
        let states = self.state.lock().await;
        let empty = TenantState::default();
        let state = states.get(tenant).unwrap_or(&empty);
        let hash = retired_scope("memory", tenant, request.prefix);
        let after = resume(&self.key, state.revision, &hash, request.next_token)?;
        let mut items: Vec<_> = state
            .retired_pending
            .iter()
            .filter(|(id, _)| {
                id.starts_with(request.prefix) && after.as_ref().is_none_or(|a| *id > a)
            })
            .take(request.max_results + 1)
            .map(|(_, r)| r.clone())
            .collect();
        let more = items.len() > request.max_results;
        if more {
            items.pop();
        }
        let next_token = if more {
            items
                .last()
                .map(|r| token(&self.key, state.revision, &hash, &r.id.index))
        } else {
            None
        };
        Ok(Page { items, next_token })
    }
    async fn complete_index_retirement(
        &self,
        tenant: &str,
        expected: &IndexId,
    ) -> CatalogResult<()> {
        validate_tenant(tenant)?;
        expected_id(tenant, expected)?;
        let mut states = self.state.lock().await;
        let state = states.get_mut(tenant).ok_or(CatalogError::NotFound)?;
        if !state.deleted_indexes.contains_key(&expected.index) {
            return Err(CatalogError::NotFound);
        }
        if !state.retired_pending.contains_key(&expected.index) {
            return Ok(());
        }
        let view = self
            .metadata
            .retired_lifecycle_view(expected)
            .await
            .map_err(engine_error)?;
        check_drained(&view)?;
        let revision = next_revision(state.revision)?;
        state.retired_pending.remove(&expected.index);
        state.revision = revision;
        Ok(())
    }

    async fn guarded_delete_index(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        expected: &IndexId,
    ) -> CatalogResult<()> {
        validate_tenant(tenant)?;
        validate_bucket_name(bucket)?;
        validate_index_name(name)?;
        expected_id(tenant, expected)?;
        let mut states = self.state.lock().await;
        let state = states.get_mut(tenant).ok_or(CatalogError::NotFound)?;
        if let Some(prior) = state.deleted_indexes.get(&expected.index) {
            return if prior.id == *expected && prior.bucket == bucket && prior.name == name {
                Ok(())
            } else {
                Err(CatalogError::Conflict)
            };
        }
        let key = (bucket.to_owned(), name.to_owned());
        let prior = state
            .indexes
            .get(&key)
            .ok_or(CatalogError::NotFound)?
            .record
            .clone();
        if prior.id != *expected {
            return Err(CatalogError::Conflict);
        }
        let reservation = state.indexes.get(&key).ok_or(CatalogError::Corrupt)?;
        if !reservation.deleting {
            let reserved: usize = state
                .indexes
                .values()
                .filter(|r| r.deleting)
                .map(|r| r.record.shard_count())
                .sum();
            let adding = prior.shard_count();
            if state.retired_pending.len() + reserved + adding > MAX_RETIRED_PENDING
                || state.deleted_indexes.len() + reserved + adding > MAX_MEMORY_RESOURCE_HISTORY
            {
                return Err(CatalogError::Capacity);
            }
        }
        let revision = next_revision(state.revision)?;
        let shard_records: Vec<IndexRecord> = prior
            .effective_shards()
            .iter()
            .map(|shard_id| {
                let mut shard_record = prior.clone();
                shard_record.id = shard_id.clone();
                shard_record.shard_ids.clear();
                shard_record
            })
            .collect();
        for shard_record in &shard_records {
            state.charge(
                crate::history::HistoryClass::Privileged,
                &("deleted_index", &shard_record.id.index),
                shard_record,
            )?;
            state.charge(
                crate::history::HistoryClass::Privileged,
                &("retired_pending", &shard_record.id.index),
                shard_record,
            )?;
        }
        // Hold the name reservation through the fence. Cancelled/ambiguous retirement
        // leaves a hidden row; same-ID delete can reconcile before safe name reuse.
        let reserved = state.indexes.get_mut(&key).ok_or(CatalogError::Corrupt)?;
        if !reserved.deleting {
            state.revision = revision;
        }
        reserved.active = false;
        reserved.deleting = true;
        for shard_id in prior.effective_shards() {
            self.metadata
                .retire_resource(shard_id)
                .await
                .map_err(engine_error)?;
        }
        state.indexes.remove(&key);
        for shard_record in shard_records {
            state
                .retired_pending
                .insert(shard_record.id.index.clone(), shard_record.clone());
            state
                .deleted_indexes
                .insert(shard_record.id.index.clone(), shard_record);
        }
        state.revision = revision;
        Ok(())
    }
    async fn guarded_delete_bucket(
        &self,
        tenant: &str,
        name: &str,
        expected: &str,
    ) -> CatalogResult<()> {
        validate_tenant(tenant)?;
        validate_bucket_name(name)?;
        uuid_valid(expected)?;
        let mut states = self.state.lock().await;
        let state = states.get_mut(tenant).ok_or(CatalogError::NotFound)?;
        if let Some(prior) = state.deleted_buckets.get(expected) {
            return if prior.name == name {
                Ok(())
            } else {
                Err(CatalogError::Conflict)
            };
        }
        if state.deleted_buckets.len() >= MAX_MEMORY_RESOURCE_HISTORY {
            return Err(CatalogError::Capacity);
        }
        let prior = state
            .buckets
            .get(name)
            .ok_or(CatalogError::NotFound)?
            .clone();
        if prior.id != expected {
            return Err(CatalogError::Conflict);
        }
        if state.indexes.keys().any(|(b, _)| b == name) {
            return Err(CatalogError::Conflict);
        }
        let revision = next_revision(state.revision)?;
        state.charge(
            crate::history::HistoryClass::Privileged,
            &("deleted_bucket", expected),
            &prior,
        )?;
        state.buckets.remove(name);
        state.deleted_buckets.insert(expected.into(), prior);
        state.revision = revision;
        Ok(())
    }

    async fn create_bucket(&self, tenant: &str, name: &str) -> CatalogResult<BucketRecord> {
        validate_tenant(tenant)?;
        validate_bucket_name(name)?;
        let mut states = self.state.lock().await;
        let state = states.entry(tenant.into()).or_default();
        if let Some(prior) = state.buckets.get(name) {
            return Ok(prior.clone());
        }
        if state.buckets.len() >= MAX_CATALOG_ITEMS {
            return Err(CatalogError::Capacity);
        }
        let revision = next_revision(state.revision)?;
        let record = BucketRecord {
            name: name.into(),
            id: uuid::Uuid::new_v4().simple().to_string(),
            created_at_ms: clock_now(self.clock.as_ref())?,
            policy: None,
            tags: BTreeMap::new(),
        };
        state.charge(
            crate::history::HistoryClass::Main,
            &("bucket", &record.id),
            &record,
        )?;
        state.buckets.insert(name.into(), record.clone());
        state.revision = revision;
        Ok(record)
    }
    async fn get_bucket(&self, tenant: &str, name: &str) -> CatalogResult<BucketRecord> {
        validate_tenant(tenant)?;
        validate_bucket_name(name)?;
        self.state
            .lock()
            .await
            .get(tenant)
            .and_then(|s| s.buckets.get(name))
            .cloned()
            .ok_or(CatalogError::NotFound)
    }
    async fn list_buckets(
        &self,
        tenant: &str,
        request: ListRequest<'_>,
    ) -> CatalogResult<Page<BucketRecord>> {
        self.list_buckets_scoped(tenant, request, BucketScopeFilter::default())
            .await
    }
    async fn list_buckets_scoped(
        &self,
        tenant: &str,
        request: ListRequest<'_>,
        filter: BucketScopeFilter<'_>,
    ) -> CatalogResult<Page<BucketRecord>> {
        validate_tenant(tenant)?;
        list_valid(request, false)?;
        let states = self.state.lock().await;
        let empty = TenantState::default();
        let state = states.get(tenant).unwrap_or(&empty);
        let hash = scoped_bucket_list_scope("memory", tenant, request.prefix, filter);
        let after = resume(&self.key, state.revision, &hash, request.next_token)?;
        let mut items: Vec<_> = state
            .buckets
            .values()
            .filter(|r| {
                filter.matches(&r.name)
                    && r.name.starts_with(request.prefix)
                    && after.as_ref().is_none_or(|after| r.name > *after)
            })
            .take(request.max_results + 1)
            .cloned()
            .collect();
        let more = items.len() > request.max_results;
        if more {
            items.pop();
        }
        let next_token = if more {
            items
                .last()
                .map(|r| token(&self.key, state.revision, &hash, &r.name))
        } else {
            None
        };
        Ok(Page { items, next_token })
    }
    async fn create_index(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        schema: &IndexSchema,
    ) -> CatalogResult<IndexRecord> {
        self.create_index_with_metadata_config(tenant, bucket, name, schema, Vec::new())
            .await
    }
    async fn create_index_with_metadata_config(
        &self,
        tenant: &str,
        bucket: &str,
        name: &str,
        schema: &IndexSchema,
        non_filterable_metadata_keys: Vec<String>,
    ) -> CatalogResult<IndexRecord> {
        self.create_index_with_shards(
            tenant,
            bucket,
            name,
            schema,
            non_filterable_metadata_keys,
            1,
            ShardRouting::KeyHash,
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
        self.create_index_with_shards(
            tenant,
            bucket,
            name,
            schema,
            non_filterable_metadata_keys,
            shard_count,
            ShardRouting::KeyHash,
        )
        .await
    }
    #[allow(clippy::too_many_arguments)]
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
        self.create_index_with_shards(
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
        validate_tenant(tenant)?;
        validate_bucket_name(bucket)?;
        validate_index_name(name)?;
        let states = self.state.lock().await;
        let state = states.get(tenant).ok_or(CatalogError::NotFound)?;
        if !state.buckets.contains_key(bucket) {
            return Err(CatalogError::NotFound);
        }
        state
            .indexes
            .get(&(bucket.into(), name.into()))
            .filter(|r| r.active)
            .map(|r| r.record.clone())
            .ok_or(CatalogError::NotFound)
    }
    async fn list_indexes(
        &self,
        tenant: &str,
        bucket: &str,
        request: ListRequest<'_>,
    ) -> CatalogResult<Page<IndexRecord>> {
        validate_tenant(tenant)?;
        validate_bucket_name(bucket)?;
        list_valid(request, true)?;
        let states = self.state.lock().await;
        let state = states.get(tenant).ok_or(CatalogError::NotFound)?;
        if !state.buckets.contains_key(bucket) {
            return Err(CatalogError::NotFound);
        }
        let hash = scope("memory", tenant, Some(bucket), request.prefix);
        let after = resume(&self.key, state.revision, &hash, request.next_token)?;
        let mut items: Vec<_> = state
            .indexes
            .values()
            .filter(|r| {
                r.active
                    && r.record.bucket == bucket
                    && r.record.name.starts_with(request.prefix)
                    && after.as_ref().is_none_or(|a| r.record.name > *a)
            })
            .take(request.max_results + 1)
            .map(|r| r.record.clone())
            .collect();
        let more = items.len() > request.max_results;
        if more {
            items.pop();
        }
        let next_token = if more {
            items
                .last()
                .map(|r| token(&self.key, state.revision, &hash, &r.name))
        } else {
            None
        };
        Ok(Page { items, next_token })
    }
    async fn put_bucket_policy(
        &self,
        tenant: &str,
        bucket: &str,
        policy: String,
    ) -> CatalogResult<()> {
        validate_tenant(tenant)?;
        validate_bucket_name(bucket)?;
        validate_bucket_policy(&policy)?;
        let mut states = self.state.lock().await;
        let state = states.get_mut(tenant).ok_or(CatalogError::NotFound)?;
        let existing = state.buckets.get(bucket).ok_or(CatalogError::NotFound)?;
        if existing.policy.as_deref() == Some(policy.as_str()) {
            return Ok(());
        }
        let revision = next_revision(state.revision)?;
        let mut updated = existing.clone();
        updated.policy = Some(policy);
        state.charge(
            crate::history::HistoryClass::Main,
            &("bucket", &updated.id),
            &updated,
        )?;
        state.buckets.insert(bucket.into(), updated);
        state.revision = revision;
        Ok(())
    }
    async fn get_bucket_policy(&self, tenant: &str, bucket: &str) -> CatalogResult<Option<String>> {
        validate_tenant(tenant)?;
        validate_bucket_name(bucket)?;
        self.state
            .lock()
            .await
            .get(tenant)
            .and_then(|s| s.buckets.get(bucket))
            .map(|b| b.policy.clone())
            .ok_or(CatalogError::NotFound)
    }
    async fn delete_bucket_policy(&self, tenant: &str, bucket: &str) -> CatalogResult<()> {
        validate_tenant(tenant)?;
        validate_bucket_name(bucket)?;
        let mut states = self.state.lock().await;
        let state = states.get_mut(tenant).ok_or(CatalogError::NotFound)?;
        let existing = state.buckets.get(bucket).ok_or(CatalogError::NotFound)?;
        if existing.policy.is_none() {
            return Ok(());
        }
        let revision = next_revision(state.revision)?;
        let mut updated = existing.clone();
        updated.policy = None;
        state.charge(
            crate::history::HistoryClass::Main,
            &("bucket", &updated.id),
            &updated,
        )?;
        state.buckets.insert(bucket.into(), updated);
        state.revision = revision;
        Ok(())
    }
    async fn tag_resource(
        &self,
        tenant: &str,
        target: TagTarget<'_>,
        tags: BTreeMap<String, String>,
    ) -> CatalogResult<()> {
        validate_tenant(tenant)?;
        validate_tag_target(target)?;
        validate_tags(&tags)?;
        let mut states = self.state.lock().await;
        let state = states.get_mut(tenant).ok_or(CatalogError::NotFound)?;
        match target {
            TagTarget::Bucket(bucket) => {
                let existing = state.buckets.get(bucket).ok_or(CatalogError::NotFound)?;
                let mut updated = existing.clone();
                if !apply_tags(&mut updated.tags, &tags)? {
                    return Ok(());
                }
                let revision = next_revision(state.revision)?;
                state.charge(
                    crate::history::HistoryClass::Main,
                    &("bucket", &updated.id),
                    &updated,
                )?;
                state.buckets.insert(bucket.into(), updated);
                state.revision = revision;
            }
            TagTarget::Index { bucket, index } => {
                let key = (bucket.into(), index.into());
                let existing = state
                    .indexes
                    .get(&key)
                    .filter(|i| i.active)
                    .ok_or(CatalogError::NotFound)?;
                let mut updated = existing.clone();
                if !apply_tags(&mut updated.record.tags, &tags)? {
                    return Ok(());
                }
                let revision = next_revision(state.revision)?;
                state.charge(
                    crate::history::HistoryClass::Main,
                    &("index", &updated.record.id.index),
                    &updated,
                )?;
                state.indexes.insert(key, updated);
                state.revision = revision;
            }
        }
        Ok(())
    }
    async fn untag_resource(
        &self,
        tenant: &str,
        target: TagTarget<'_>,
        tag_keys: &[String],
    ) -> CatalogResult<()> {
        validate_tenant(tenant)?;
        validate_tag_target(target)?;
        validate_tag_keys(tag_keys)?;
        let mut states = self.state.lock().await;
        let state = states.get_mut(tenant).ok_or(CatalogError::NotFound)?;
        match target {
            TagTarget::Bucket(bucket) => {
                let existing = state.buckets.get(bucket).ok_or(CatalogError::NotFound)?;
                let mut updated = existing.clone();
                if !remove_tags(&mut updated.tags, tag_keys) {
                    return Ok(());
                }
                let revision = next_revision(state.revision)?;
                state.charge(
                    crate::history::HistoryClass::Main,
                    &("bucket", &updated.id),
                    &updated,
                )?;
                state.buckets.insert(bucket.into(), updated);
                state.revision = revision;
            }
            TagTarget::Index { bucket, index } => {
                let key = (bucket.into(), index.into());
                let existing = state
                    .indexes
                    .get(&key)
                    .filter(|i| i.active)
                    .ok_or(CatalogError::NotFound)?;
                let mut updated = existing.clone();
                if !remove_tags(&mut updated.record.tags, tag_keys) {
                    return Ok(());
                }
                let revision = next_revision(state.revision)?;
                state.charge(
                    crate::history::HistoryClass::Main,
                    &("index", &updated.record.id.index),
                    &updated,
                )?;
                state.indexes.insert(key, updated);
                state.revision = revision;
            }
        }
        Ok(())
    }
    async fn list_tags_for_resource(
        &self,
        tenant: &str,
        target: TagTarget<'_>,
    ) -> CatalogResult<BTreeMap<String, String>> {
        validate_tenant(tenant)?;
        validate_tag_target(target)?;
        let states = self.state.lock().await;
        let state = states.get(tenant).ok_or(CatalogError::NotFound)?;
        match target {
            TagTarget::Bucket(bucket) => state
                .buckets
                .get(bucket)
                .map(|b| b.tags.clone())
                .ok_or(CatalogError::NotFound),
            TagTarget::Index { bucket, index } => state
                .indexes
                .get(&(bucket.into(), index.into()))
                .filter(|i| i.active)
                .map(|i| i.record.tags.clone())
                .ok_or(CatalogError::NotFound),
        }
    }
}

// Recovery inventory is separate from user pagination: permanent UUID receipts
// remain roots after retirement completion and name reuse.
fn inventory_record(record: &IndexRecord, tenant: &str) -> CatalogResult<()> {
    s3v_catalog::inventory_record(record, tenant)
}
struct CatalogInventoryBuilder {
    resources: BTreeMap<String, crate::recovery::inventory::CatalogResourceInventory>,
}
impl CatalogInventoryBuilder {
    fn new() -> Self {
        Self {
            resources: BTreeMap::new(),
        }
    }
    fn insert(
        &mut self,
        tenant: &str,
        record: IndexRecord,
        retired: bool,
        cleanup_pending: bool,
    ) -> CatalogResult<()> {
        inventory_record(&record, tenant)?;
        if self.resources.contains_key(&record.id.index) {
            return Err(CatalogError::Corrupt);
        }
        if self.resources.len() == crate::recovery::inventory::MAX_INVENTORY_RESOURCES {
            return Err(CatalogError::Capacity);
        }
        self.resources.insert(
            record.id.index.clone(),
            crate::recovery::inventory::CatalogResourceInventory {
                record,
                retired,
                cleanup_pending,
            },
        );
        Ok(())
    }
    fn pending(&mut self, tenant: &str, record: &IndexRecord) -> CatalogResult<()> {
        inventory_record(record, tenant)?;
        let resource = self
            .resources
            .get_mut(&record.id.index)
            .ok_or(CatalogError::Corrupt)?;
        if !resource.retired || resource.record != *record {
            return Err(CatalogError::Corrupt);
        }
        resource.cleanup_pending = true;
        Ok(())
    }
    fn finish(self, tenant: &str) -> crate::recovery::inventory::CatalogInventory {
        crate::recovery::inventory::CatalogInventory {
            tenant: tenant.into(),
            resources: self.resources.into_values().collect(),
        }
    }
}
fn catalog_inventory_hash<T: Serialize>(rows: &T) -> CatalogResult<String> {
    use sha2::{Digest, Sha256};
    Ok(s3v_format::encode_hex_lower(&Sha256::digest(
        serde_json::to_vec(rows).map_err(|_| CatalogError::Corrupt)?,
    )))
}
impl MemoryCatalog {
    async fn recovery_catalog_complete(
        &self,
        tenant: &str,
    ) -> CatalogResult<(crate::recovery::inventory::CatalogInventory, String)> {
        validate_tenant(tenant)?;
        let states = self.state.lock().await;
        let Some(state) = states.get(tenant) else {
            return Ok((
                CatalogInventoryBuilder::new().finish(tenant),
                catalog_inventory_hash(&serde_json::json!([]))?,
            ));
        };
        let mut budget = crate::recovery::inventory::InventoryBudget::default();
        // Memory accounting is canonical serialized row identity+value. FDB uses
        // actual stored bytes, including authenticated frame/encryption overhead.
        budget
            .charge_serialized(&state.revision)
            .map_err(engine_error)?;
        let mut bucket_ids = BTreeSet::new();
        for (name, record) in &state.buckets {
            budget
                .charge_serialized(&("bucket", name, record))
                .map_err(engine_error)?;
            if name != &record.name
                || validate_bucket_name(name).is_err()
                || uuid_valid(&record.id).is_err()
                || !bucket_ids.insert(record.id.clone())
            {
                return Err(CatalogError::Corrupt);
            }
        }
        for (id, record) in &state.deleted_buckets {
            budget
                .charge_serialized(&("deleted_bucket", id, record))
                .map_err(engine_error)?;
            if id != &record.id
                || validate_bucket_name(&record.name).is_err()
                || uuid_valid(id).is_err()
                || !bucket_ids.insert(id.clone())
            {
                return Err(CatalogError::Corrupt);
            }
        }
        let mut builder = CatalogInventoryBuilder::new();
        for (id, record) in &state.deleted_indexes {
            budget
                .charge_serialized(&("deleted_index", id, record))
                .map_err(engine_error)?;
            if id != &record.id.index {
                return Err(CatalogError::Corrupt);
            }
            builder.insert(tenant, record.clone(), true, false)?;
        }
        for ((bucket, name), stored) in &state.indexes {
            budget
                .charge_serialized(&("index", bucket, name, stored))
                .map_err(engine_error)?;
            if bucket != &stored.record.bucket
                || name != &stored.record.name
                || !state.buckets.contains_key(bucket)
                || (stored.active && stored.deleting)
            {
                return Err(CatalogError::Corrupt);
            }
            if !stored.active && !stored.deleting {
                return Err(CatalogError::Conflict);
            }
            builder.insert(
                tenant,
                stored.record.clone(),
                stored.deleting,
                stored.deleting,
            )?;
        }
        for (id, record) in &state.retired_pending {
            budget
                .charge_serialized(&("retired_pending", id, record))
                .map_err(engine_error)?;
            if id != &record.id.index {
                return Err(CatalogError::Corrupt);
            }
            builder.pending(tenant, record)?;
        }
        let records: Vec<_> = state.indexes.iter().collect();
        let digest = catalog_inventory_hash(&serde_json::json!({
            "revision": state.revision, "buckets": state.buckets,
            "deleted_buckets": state.deleted_buckets, "deleted_indexes": state.deleted_indexes,
            "retired_pending": state.retired_pending, "indexes": records
        }))?;
        Ok((builder.finish(tenant), digest))
    }
}
#[async_trait]
impl crate::recovery::inventory::RecoveryCatalogInventory for MemoryCatalog {
    async fn inventory_catalog(
        &self,
        tenant: &str,
    ) -> CatalogResult<crate::recovery::inventory::CatalogInventory> {
        Ok(self.recovery_catalog_complete(tenant).await?.0)
    }
    async fn inventory_catalog_sha256(&self, tenant: &str) -> CatalogResult<String> {
        Ok(self.recovery_catalog_complete(tenant).await?.1)
    }
}

// Protected-profile tokens are tenant-key AEAD ciphertext, not readable MAC payloads.
#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    proptest! {
     #[test]
     fn arbitrary_signed_token_payload_never_panics(payload in proptest::collection::vec(any::<u8>(),0..140)) {
        let key = [7u8; 32];
        let hash = scope("test", "tenant", None, "");
        let mut bytes = payload;
        let mut mac = Hmac::<Sha256>::new_from_slice(&key).unwrap();
        mac.update(&bytes);
        bytes.extend_from_slice(&mac.finalize().into_bytes());
        let token: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
        let _ = resume(&key, 1, &hash, Some(&token));
     }
    }
    #[tokio::test]
    async fn retired_tokens_do_not_alias_indexes_in_a_bucket_named_retired() {
        let c = MemoryCatalog::new(Arc::new(crate::metadata::memory::MemoryMetadata::new()));
        c.create_bucket("tenant", "retired").await.unwrap();
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: crate::model::Metric::Euclidean,
        };
        for name in ["alpha", "beta", "gamma", "delta"] {
            c.create_index("tenant", "retired", name, &schema)
                .await
                .unwrap();
        }
        for name in ["alpha", "beta"] {
            let record = c.get_index("tenant", "retired", name).await.unwrap();
            c.guarded_delete_index("tenant", "retired", name, &record.id)
                .await
                .unwrap();
        }
        let retired = c
            .list_retired_indexes(
                "tenant",
                ListRequest {
                    max_results: 1,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        let token = retired.next_token.unwrap();
        assert!(
            matches!(
                c.list_indexes(
                    "tenant",
                    "retired",
                    ListRequest {
                        max_results: 1,
                        next_token: Some(&token),
                        ..Default::default()
                    }
                )
                .await,
                Err(CatalogError::Invalid(_))
            ),
            "retired token must not authenticate as an ordinary index token"
        );
        let indexes = c
            .list_indexes(
                "tenant",
                "retired",
                ListRequest {
                    max_results: 1,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        let token = indexes.next_token.unwrap();
        assert!(
            matches!(
                c.list_retired_indexes(
                    "tenant",
                    ListRequest {
                        max_results: 1,
                        next_token: Some(&token),
                        ..Default::default()
                    }
                )
                .await,
                Err(CatalogError::Invalid(_))
            ),
            "ordinary index token must not authenticate as a retired token"
        );
    }
    #[test]
    fn signed_tokens_bind_revision_scope_and_resume_name() {
        let key = [7u8; 32];
        let hash = scope("test", "tenant", Some("bucket"), "prefix");
        let t = token(&key, 9, &hash, "index.name");
        assert_eq!(
            resume(&key, 9, &hash, Some(&t)).unwrap(),
            Some("index.name".into())
        );
        assert!(matches!(
            resume(&key, 10, &hash, Some(&t)),
            Err(CatalogError::StalePage)
        ));
        assert!(matches!(
            resume(
                &key,
                9,
                &scope("test", "other", Some("bucket"), "prefix"),
                Some(&t)
            ),
            Err(CatalogError::Invalid(_))
        ));
    }
}

#[cfg(test)]
mod recovery_inventory_tests {
    use super::*;
    use crate::recovery::inventory::{
        InventoryBudget, MAX_INVENTORY_BYTES, MAX_INVENTORY_ROWS, RecoveryCatalogInventory,
    };
    fn schema() -> IndexSchema {
        IndexSchema {
            version: 1,
            dimension: 2,
            metric: crate::model::Metric::Cosine,
        }
    }
    #[tokio::test]
    async fn hidden_retirement_and_invalid_reservation_states() {
        let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::new());
        let catalog = MemoryCatalog::new(metadata.clone());
        catalog.create_bucket("synthetic", "bucket").await.unwrap();
        let record = catalog
            .create_index("synthetic", "bucket", "index", &schema())
            .await
            .unwrap();
        {
            let mut states = catalog.state.lock().await;
            let stored = states
                .get_mut("synthetic")
                .unwrap()
                .indexes
                .get_mut(&("bucket".into(), "index".into()))
                .unwrap();
            stored.active = false;
            stored.deleting = true;
        }
        let view = catalog.inventory_catalog("synthetic").await.unwrap();
        assert_eq!(view.resources.len(), 1);
        assert!(view.resources[0].retired && view.resources[0].cleanup_pending);
        assert!(
            metadata
                .resource_retirement(&record.id)
                .await
                .unwrap()
                .is_none(),
            "inventory does not invent a completed coordinator fence"
        );
        {
            let mut states = catalog.state.lock().await;
            let stored = states
                .get_mut("synthetic")
                .unwrap()
                .indexes
                .get_mut(&("bucket".into(), "index".into()))
                .unwrap();
            stored.deleting = false;
        }
        assert!(
            matches!(
                catalog.inventory_catalog("synthetic").await,
                Err(CatalogError::Conflict)
            ),
            "incomplete create cannot silently disappear"
        );
    }
    #[tokio::test]
    async fn memory_malformed_identity_and_unmatched_pending_fail_closed() {
        let catalog = MemoryCatalog::new(Arc::new(crate::metadata::memory::MemoryMetadata::new()));
        catalog.create_bucket("synthetic", "bucket").await.unwrap();
        let first = catalog
            .create_index("synthetic", "bucket", "first", &schema())
            .await
            .unwrap();
        let second = catalog
            .create_index("synthetic", "bucket", "second", &schema())
            .await
            .unwrap();
        {
            let mut states = catalog.state.lock().await;
            let stored = states
                .get_mut("synthetic")
                .unwrap()
                .indexes
                .get_mut(&("bucket".into(), "second".into()))
                .unwrap();
            stored.record.id = first.id.clone();
        }
        assert!(matches!(
            catalog.inventory_catalog("synthetic").await,
            Err(CatalogError::Corrupt)
        ));
        {
            let mut states = catalog.state.lock().await;
            let tenant = states.get_mut("synthetic").unwrap();
            tenant
                .indexes
                .get_mut(&("bucket".into(), "second".into()))
                .unwrap()
                .record = second.clone();
            tenant
                .retired_pending
                .insert(first.id.index.clone(), first.clone());
        }
        assert!(
            matches!(
                catalog.inventory_catalog("synthetic").await,
                Err(CatalogError::Corrupt)
            ),
            "pending must match a retired root, not an active index"
        );
        {
            let mut states = catalog.state.lock().await;
            let tenant = states.get_mut("synthetic").unwrap();
            tenant.retired_pending.clear();
            tenant
                .indexes
                .get_mut(&("bucket".into(), "second".into()))
                .unwrap()
                .record
                .name = "other".into();
        }
        assert!(
            matches!(
                catalog.inventory_catalog("synthetic").await,
                Err(CatalogError::Corrupt)
            ),
            "map name must match stored record"
        );
    }
    #[test]
    fn full_scan_budget_boundaries() {
        for count in [
            MAX_INVENTORY_ROWS - 1,
            MAX_INVENTORY_ROWS,
            MAX_INVENTORY_ROWS + 1,
        ] {
            let mut budget = InventoryBudget::default();
            let mut result = Ok(());
            for _ in 0..count {
                result = budget.charge_bytes(0);
                if result.is_err() {
                    break;
                }
            }
            assert_eq!(
                result.is_ok(),
                count <= MAX_INVENTORY_ROWS,
                "row count {count}"
            );
        }
        for count in [
            MAX_INVENTORY_BYTES - 1,
            MAX_INVENTORY_BYTES,
            MAX_INVENTORY_BYTES + 1,
        ] {
            assert_eq!(
                InventoryBudget::default().charge_bytes(count).is_ok(),
                count <= MAX_INVENTORY_BYTES,
                "physical byte count {count}"
            );
        }
    }
    #[tokio::test]
    async fn memory_catalog_enforces_non_filterable_keys_policies_tags_and_limits() {
        let catalog = MemoryCatalog::new(Arc::new(crate::metadata::memory::MemoryMetadata::new()));
        let tenant = "tenant";
        catalog.create_bucket(tenant, "bucket").await.unwrap();

        let schema = IndexSchema {
            version: crate::model::FORMAT_VERSION,
            dimension: 2,
            metric: crate::model::Metric::Euclidean,
        };
        let created = catalog
            .create_index_with_metadata_config(
                tenant,
                "bucket",
                "index",
                &schema,
                vec!["payload".into()],
            )
            .await
            .unwrap();
        assert_eq!(created.non_filterable_metadata_keys, vec!["payload"]);
        assert!(matches!(
            catalog
                .create_index_with_metadata_config(
                    tenant,
                    "bucket",
                    "index",
                    &schema,
                    vec!["other".into()]
                )
                .await,
            Err(CatalogError::Conflict)
        ));

        let policy = r#"{"Version":"2012-10-17"}"#.to_string();
        catalog
            .put_bucket_policy(tenant, "bucket", policy.clone())
            .await
            .unwrap();
        assert_eq!(
            catalog.get_bucket_policy(tenant, "bucket").await.unwrap(),
            Some(policy)
        );
        catalog
            .delete_bucket_policy(tenant, "bucket")
            .await
            .unwrap();
        assert_eq!(
            catalog.get_bucket_policy(tenant, "bucket").await.unwrap(),
            None
        );

        let full_tags: BTreeMap<String, String> = (0..MAX_RESOURCE_TAGS)
            .map(|i| (format!("k-{i}"), format!("v-{i}")))
            .collect();
        catalog
            .tag_resource(tenant, TagTarget::Bucket("bucket"), full_tags)
            .await
            .unwrap();
        assert!(matches!(
            catalog
                .tag_resource(
                    tenant,
                    TagTarget::Bucket("bucket"),
                    BTreeMap::from([("overflow".into(), "1".into())])
                )
                .await,
            Err(CatalogError::Invalid(_))
        ));
        catalog
            .untag_resource(tenant, TagTarget::Bucket("bucket"), &["k-0".into()])
            .await
            .unwrap();
        assert_eq!(
            catalog
                .list_tags_for_resource(tenant, TagTarget::Bucket("bucket"))
                .await
                .unwrap()
                .len(),
            MAX_RESOURCE_TAGS - 1
        );
        assert!(matches!(
            catalog
                .list_tags_for_resource(
                    tenant,
                    TagTarget::Index {
                        bucket: "bucket",
                        index: "missing"
                    }
                )
                .await,
            Err(CatalogError::NotFound)
        ));
    }

    #[tokio::test]
    async fn memory_catalog_sharded_index_retires_all_shards_and_allows_bucket_delete() {
        let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
        let catalog = MemoryCatalog::new(metadata.clone());
        let tenant = "tenant";
        catalog.create_bucket(tenant, "bucket").await.unwrap();
        let created = catalog
            .create_sharded_index(tenant, "bucket", "sharded", &schema(), Vec::new(), 8)
            .await
            .unwrap();
        assert_eq!(created.shard_count(), 8);
        assert!(created.is_sharded());
        assert_eq!(created.id, created.shard_ids[0]);
        assert_eq!(
            catalog
                .get_index(tenant, "bucket", "sharded")
                .await
                .unwrap(),
            created
        );
        for shard_id in created.effective_shards() {
            assert!(metadata.create_index(shard_id, &schema()).await.is_ok());
            assert!(metadata.retired_lifecycle_view(shard_id).await.is_err());
        }
        catalog
            .delete_index(tenant, "bucket", "sharded")
            .await
            .unwrap();
        let retired = catalog
            .list_retired_indexes(tenant, ListRequest::default())
            .await
            .unwrap();
        assert_eq!(retired.items.len(), 8);
        for shard_id in created.effective_shards() {
            assert!(metadata.retired_lifecycle_view(shard_id).await.is_ok());
            catalog
                .complete_index_retirement(tenant, shard_id)
                .await
                .unwrap();
        }
        catalog.delete_bucket(tenant, "bucket").await.unwrap();
    }

    #[tokio::test]
    async fn memory_catalog_sharded_index_balances_16_shards_across_4_buckets() {
        let metadata = Arc::new(crate::metadata::memory::MemoryMetadata::default());
        let catalog = MemoryCatalog::new(metadata);
        catalog.create_bucket("tenant", "bucket").await.unwrap();
        let created = catalog
            .create_sharded_index("tenant", "bucket", "bal16", &schema(), Vec::new(), 16)
            .await
            .unwrap();
        let mut counts = vec![0usize; 4];
        for shard in created.effective_shards() {
            counts[s3v_format::bucket_index_for_index(&shard.index, 4)] += 1;
        }
        assert_eq!(counts, vec![4, 4, 4, 4]);
    }
}
